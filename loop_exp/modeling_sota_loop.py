"""SotaLoopForCausalLM: Looped Transformer SOTA 2026 (HF AutoModelForCausalLM compatible).

Bloque Loop Puro SOTA (activo siempre):
  - Loop por bloque 2 + 4xK + 2 (K=2 por defecto, embeddings atados)
  - Rotate the Loop (arXiv:2610.14030, Blockwise Conformal Injection G=2 estático)
  - Block AttnRes (Moonshot/Kimi 2026): atención softmax en profundidad sobre [e, h_1, ..., h_K]
  - Value Residual (v0 mix por cabeza KV, estilo ResFormer)
  - GQA-6 (12/6) + QK-Norm + XSA (Exclusive Self-Attention) + Gated Attention (arXiv:2505.06708) + SwiGLU(2048)

Extensión competitiva opcional (`use_copy_lex=True`):
  - SmearGate (mezcla causal con token anterior, reinicio en <eos>)
  - BigramHashInput (tabla hash causal 65.536 x 64, reinicio en <eos>)
  - CausalCopyHead (Pointer-Generator causal intra-documento, devuelve log-probs exactas en FP32)
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast


class SotaLoopConfig(PretrainedConfig):
    model_type = "sota_loop"

    def __init__(
        self,
        vocab_size: int = 16384,
        hidden_size: int = 768,
        num_attention_heads: int = 12,
        num_key_value_heads: int = 6,
        intermediate_size: int = 2048,
        n_prelude: int = 2,
        n_core: int = 4,
        n_coda: int = 2,
        num_loops: int = 2,
        num_groups: int = 2,
        use_attnres: bool = True,
        use_v_res: bool = True,
        use_gated_attn: bool = True,
        use_xsa: bool = True,
        use_copy_lex: bool = False,
        bigram_buckets: int = 65536,
        bigram_dim: int = 64,
        copy_dim: int = 128,
        max_position_embeddings: int = 1000,
        rope_theta: float = 10000.0,
        rms_norm_eps: float = 1e-6,
        tie_word_embeddings: bool = True,
        bos_token_id: int = 0,
        eos_token_id: int = 1,
        **kwargs,
    ) -> None:
        super().__init__(
            tie_word_embeddings=tie_word_embeddings,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            **kwargs,
        )
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.intermediate_size = intermediate_size
        self.n_prelude = n_prelude
        self.n_core = n_core
        self.n_coda = n_coda
        self.num_loops = num_loops
        self.num_groups = num_groups
        self.use_attnres = use_attnres
        self.use_v_res = use_v_res
        self.use_gated_attn = use_gated_attn
        self.use_xsa = use_xsa
        self.use_copy_lex = use_copy_lex
        self.bigram_buckets = bigram_buckets
        self.bigram_dim = bigram_dim
        self.copy_dim = copy_dim
        self.max_position_embeddings = max_position_embeddings
        self.rope_theta = rope_theta
        self.rms_norm_eps = rms_norm_eps


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        return (x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight


def rope_cache(length: int, head_dim: int, device: torch.device | str, base: float = 10000.0):
    inv = 1.0 / base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim)
    ang = torch.outer(torch.arange(length, device=device).float(), inv)
    ang = torch.cat([ang, ang], -1)
    return ang.cos(), ang.sin()


def rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    a, b = x.chunk(2, -1)
    return x * cos + torch.cat([-b, a], -1) * sin


def apply_xsa(attn_out: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Exclusive Self-Attention: resta la proyección paralela al vector V propio por cabeza."""
    v_hat = F.normalize(v.float(), dim=-1, eps=1e-6).to(attn_out.dtype)
    proj = (attn_out * v_hat).sum(dim=-1, keepdim=True) * v_hat
    return attn_out - proj


class ConformalLoopInjection(nn.Module):
    """Blockwise conformal transition operator (Algorithm 1, arXiv:2610.14030, G=2 estático)."""

    def __init__(self, width: int, num_groups: int = 2) -> None:
        super().__init__()
        assert width % 2 == 0
        rot_pairs = width // 2
        assert rot_pairs % num_groups == 0
        self.width = width
        self.num_groups = num_groups
        self.rot_pairs = rot_pairs
        self.pairs_per_group = rot_pairs // num_groups

        self.gamma_log = nn.Parameter(torch.empty(num_groups))
        self.rot_dt_log = nn.Parameter(torch.empty(num_groups))
        self.rot_omega = nn.Parameter(torch.empty(rot_pairs))
        self.B = nn.Linear(width, width, bias=False)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        if self.gamma_log.device.type == "meta":
            return
        if self.num_groups == 1:
            nn.init.constant_(self.gamma_log, -2.0)
            nn.init.constant_(self.rot_dt_log, -0.7)
        else:
            with torch.no_grad():
                self.gamma_log.copy_(torch.linspace(-2.5, -1.2, self.num_groups, device=self.gamma_log.device))
                self.rot_dt_log.copy_(torch.linspace(-1.0, -0.4, self.num_groups, device=self.rot_dt_log.device))
        with torch.no_grad():
            freq = torch.linspace(-0.15, 0.15, self.pairs_per_group, device=self.rot_omega.device).repeat(
                self.num_groups
            )
            self.rot_omega.copy_(freq)
        nn.init.normal_(self.B.weight, 0.0, 0.02 / math.sqrt(self.width))

    def _group_expand(self, v: torch.Tensor) -> torch.Tensor:
        return v.repeat_interleave(2 * self.pairs_per_group)

    def _decay(self) -> torch.Tensor:
        gam = F.softplus(self.gamma_log.float())
        dtg = F.softplus(self.rot_dt_log.float())
        return self._group_expand(torch.exp(-gam * dtg))

    def _dt(self) -> torch.Tensor:
        dtg = F.softplus(self.rot_dt_log.float())
        return self._group_expand(dtg)

    def _rotate(self, x: torch.Tensor) -> torch.Tensor:
        dtg = F.softplus(self.rot_dt_log.float()).repeat_interleave(self.pairs_per_group)
        theta = self.rot_omega.float() * dtg
        cos = torch.cos(theta).to(x.dtype)
        sin = torch.sin(theta).to(x.dtype)
        xr = x.reshape(*x.shape[:-1], self.rot_pairs, 2)
        x0, x1 = xr[..., 0], xr[..., 1]
        return torch.stack([x0 * cos - x1 * sin, x0 * sin + x1 * cos], dim=-1).reshape(x.shape)

    def forward(self, x_t: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        decay = self._decay().to(x_t.dtype)
        dt = self._dt().to(x_t.dtype)
        return self._rotate(x_t) * decay + dt * self.B(e)

    @torch.no_grad()
    def stats(self) -> dict[str, list[float] | float]:
        gam = F.softplus(self.gamma_log.float())
        dtg = F.softplus(self.rot_dt_log.float())
        c_g = torch.exp(-gam * dtg)
        theta = self.rot_omega.float() * dtg.repeat_interleave(self.pairs_per_group)
        return {
            "c_g": [round(v, 4) for v in c_g.tolist()],
            "dt_g": [round(v, 4) for v in dtg.tolist()],
            "theta_abs": round(theta.abs().mean().item(), 4),
        }


class DepthAttnRes(nn.Module):
    """Block AttnRes (Kimi / Moonshot AI 2026) en el eje de profundidad del loop.

    Combina dinámicamente el historial de estados [e, h_1, ..., h_K] mediante atención softmax
    con un query aprendible (zero-init para arranque suave).
    """

    def __init__(self, width: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.norm = RMSNorm(width, eps)
        self.query = nn.Parameter(torch.zeros(width))

    def forward(self, states: list[torch.Tensor]) -> torch.Tensor:
        # stacked: [S, B, T, D]
        stacked = torch.stack(states, dim=0)
        keys = self.norm(stacked).float()
        # logits: [S, B, T]
        logits = torch.einsum("d,sbtd->sbt", self.query.float(), keys) / math.sqrt(keys.shape[-1])
        weights = F.softmax(logits, dim=0).unsqueeze(-1).to(stacked.dtype)
        return (weights * stacked).sum(dim=0)


class SmearGate(nn.Module):
    """Mezcla causal por canal con el token anterior, con reinicio en <eos>."""

    def __init__(self, width: int, eos_token_id: int = 1) -> None:
        super().__init__()
        self.eos_token_id = eos_token_id
        self.gate = nn.Parameter(torch.full((width,), -2.0))

    def reset_parameters(self) -> None:
        if self.gate.device.type == "meta":
            return
        with torch.no_grad():
            self.gate.fill_(-2.0)

    def forward(self, x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        prev_x = F.pad(x[:, :-1, :], (0, 0, 1, 0), value=0.0)
        prev_tok = F.pad(idx[:, :-1], (1, 0), value=self.eos_token_id)
        valid = (prev_tok != self.eos_token_id) & (idx != self.eos_token_id)
        valid[:, 0] = False
        g = torch.sigmoid(self.gate).to(x.dtype)
        return x + g * prev_x * valid.unsqueeze(-1).to(x.dtype)


class BigramHashInput(nn.Module):
    """Tabla hash causal de bigramas (token_{t-1}, token_t) con reinicio en <eos>."""

    def __init__(
        self,
        width: int,
        buckets: int = 65536,
        bigram_dim: int = 64,
        eos_token_id: int = 1,
    ) -> None:
        super().__init__()
        assert buckets > 0 and (buckets & (buckets - 1)) == 0
        self.buckets = buckets
        self.bigram_dim = bigram_dim
        self.eos_token_id = eos_token_id
        self.table = nn.Embedding(buckets, bigram_dim)
        self.proj = nn.Linear(bigram_dim, width, bias=False)
        self.gate = nn.Parameter(torch.full((width,), -1.0))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        if self.table.weight.device.type == "meta":
            return
        nn.init.normal_(self.table.weight, 0.0, 0.02)
        nn.init.normal_(self.proj.weight, 0.0, 0.01)
        with torch.no_grad():
            self.gate.fill_(-1.0)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        prev = F.pad(idx[:, :-1], (1, 0), value=self.eos_token_id)
        valid = (prev != self.eos_token_id) & (idx != self.eos_token_id)
        valid[:, 0] = False
        h = ((prev.to(torch.int64) * 1_000_003) ^ (idx.to(torch.int64) * 9_176 + 1_315_423_911)) & (self.buckets - 1)
        b_emb = self.table(h)
        out = self.proj(b_emb) * torch.sigmoid(self.gate).to(b_emb.dtype)
        return out * valid.unsqueeze(-1).to(out.dtype)


class CausalCopyHead(nn.Module):
    """Cabeza Pointer-Generator causal intra-documento (log-probs exactas en FP32)."""

    def __init__(self, width: int, copy_dim: int = 128, eos_token_id: int = 1, eps: float = 1e-6) -> None:
        super().__init__()
        self.copy_dim = copy_dim
        self.eos_token_id = eos_token_id
        self.q_proj = nn.Linear(width, copy_dim, bias=False)
        self.k_proj = nn.Linear(width, copy_dim, bias=False)
        self.q_norm = RMSNorm(copy_dim, eps=eps)
        self.k_norm = RMSNorm(copy_dim, eps=eps)
        self.gate_proj = nn.Linear(width, 1, bias=True)
        self.scale = nn.Parameter(torch.tensor(1.5))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        if self.q_proj.weight.device.type == "meta":
            return
        nn.init.normal_(self.q_proj.weight, 0.0, 0.02)
        nn.init.normal_(self.k_proj.weight, 0.0, 0.02)
        nn.init.zeros_(self.gate_proj.weight)
        nn.init.constant_(self.gate_proj.bias, -2.0)
        with torch.no_grad():
            self.scale.fill_(1.5)

    def forward(
        self,
        h_final: torch.Tensor,
        logits_vocab: torch.Tensor,
        idx: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = h_final.shape
        device = h_final.device

        q = self.q_norm(self.q_proj(h_final)).float()
        k = self.k_norm(self.k_proj(h_final)).float()
        scores = torch.matmul(q, k.transpose(-1, -2)) * (self.scale.float() / math.sqrt(self.copy_dim))

        is_eos = idx == self.eos_token_id
        doc_id = torch.cumsum(F.pad(is_eos[:, :-1].to(torch.long), (1, 0), value=0), dim=1)
        pos = torch.arange(seq_len, device=device)
        causal = pos.unsqueeze(0) <= pos.unsqueeze(1)
        same_doc = doc_id.unsqueeze(2) == doc_id.unsqueeze(1)
        not_eos_src = (~is_eos).unsqueeze(1)
        valid = causal.unsqueeze(0) & same_doc & not_eos_src
        if attention_mask is not None:
            valid = valid & attention_mask[:, :seq_len].bool().unsqueeze(1)

        has_valid = valid.any(dim=-1, keepdim=True)
        masked_scores = scores.masked_fill(~valid, -1e9)
        attn_w = F.softmax(masked_scores, dim=-1) * valid.float()

        p_vocab = F.softmax(logits_vocab.float(), dim=-1)
        p_copy = torch.zeros_like(p_vocab)
        src_ids = idx.unsqueeze(1).expand(bsz, seq_len, seq_len)
        p_copy.scatter_add_(dim=-1, index=src_ids, src=attn_w)

        gate = torch.sigmoid(self.gate_proj(h_final).float()) * has_valid.float()
        p_final = (1.0 - gate) * p_vocab + gate * p_copy
        return torch.log(p_final.clamp_min(1e-30))


class SotaModernBlock(nn.Module):
    def __init__(
        self,
        width: int,
        heads: int,
        kv_heads: int,
        mlp: int,
        eps: float = 1e-6,
        use_v_res: bool = True,
        use_gated_attn: bool = True,
        use_xsa: bool = True,
    ) -> None:
        super().__init__()
        self.heads = heads
        self.kv_heads = kv_heads
        self.head_dim = width // heads
        self.use_v_res = use_v_res
        self.use_xsa = use_xsa
        self.ln1 = RMSNorm(width, eps)
        self.ln2 = RMSNorm(width, eps)
        self.q_proj = nn.Linear(width, heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(width, kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(width, kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(heads * self.head_dim, width, bias=False)
        self.gate_attn = nn.Linear(width, heads * self.head_dim, bias=False) if use_gated_attn else None
        self.q_norm = RMSNorm(self.head_dim, eps)
        self.k_norm = RMSNorm(self.head_dim, eps)
        self.gate_proj = nn.Linear(width, mlp, bias=False)
        self.up_proj = nn.Linear(width, mlp, bias=False)
        self.down_proj = nn.Linear(mlp, width, bias=False)
        if use_v_res:
            self.v_mix = nn.Parameter(torch.full((1, kv_heads, 1, 1), -2.0))

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        v0: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, t, c = x.shape
        h = self.ln1(x)
        q = self.q_norm(self.q_proj(h).view(b, t, self.heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(self.k_proj(h).view(b, t, self.kv_heads, self.head_dim)).transpose(1, 2)
        v = self.v_proj(h).view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
        v_raw = v
        if self.use_v_res and v0 is not None:
            alpha = torch.sigmoid(self.v_mix).to(v.dtype)
            v = (1.0 - alpha) * v + alpha * v0
        q, k = rotate(q, cos, sin).to(v.dtype), rotate(k, cos, sin).to(v.dtype)
        if self.kv_heads != self.heads:
            rep = self.heads // self.kv_heads
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        if self.use_xsa:
            a = apply_xsa(a, v)
        a_flat = a.transpose(1, 2).reshape(b, t, c)
        if self.gate_attn is not None:
            a_flat = a_flat * torch.sigmoid(self.gate_attn(h))
        x = x + self.o_proj(a_flat)
        h2 = self.ln2(x)
        x = x + self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))
        return x, v_raw


class SotaLoopForCausalLM(PreTrainedModel):
    config_class = SotaLoopConfig
    _tied_weights_keys = ["lm_head.weight"]

    def __init__(self, config: SotaLoopConfig) -> None:
        super().__init__(config)
        w, h, kvh, mlp, eps = (
            config.hidden_size,
            config.num_attention_heads,
            config.num_key_value_heads,
            config.intermediate_size,
            config.rms_norm_eps,
        )
        self.emb = nn.Embedding(config.vocab_size, w)
        if config.use_copy_lex:
            self.smear = SmearGate(w, eos_token_id=config.eos_token_id)
            self.bigram = BigramHashInput(
                w, buckets=config.bigram_buckets, bigram_dim=config.bigram_dim, eos_token_id=config.eos_token_id
            )
        else:
            self.smear = None
            self.bigram = None

        self.prelude = nn.ModuleList(
            SotaModernBlock(
                w, h, kvh, mlp, eps,
                use_v_res=(config.use_v_res and i > 0),
                use_gated_attn=config.use_gated_attn,
                use_xsa=config.use_xsa,
            )
            for i in range(config.n_prelude)
        )
        self.injection = ConformalLoopInjection(w, num_groups=config.num_groups)
        self.core = nn.ModuleList(
            SotaModernBlock(
                w, h, kvh, mlp, eps,
                use_v_res=config.use_v_res,
                use_gated_attn=config.use_gated_attn,
                use_xsa=config.use_xsa,
            )
            for _ in range(config.n_core)
        )
        self.coda_attnres = DepthAttnRes(w, eps) if config.use_attnres else None
        self.coda = nn.ModuleList(
            SotaModernBlock(
                w, h, kvh, mlp, eps,
                use_v_res=config.use_v_res,
                use_gated_attn=config.use_gated_attn,
                use_xsa=config.use_xsa,
            )
            for _ in range(config.n_coda)
        )
        self.ln = RMSNorm(w, eps)
        self.lm_head = nn.Linear(w, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.emb.weight
        self.copy_head = (
            CausalCopyHead(w, copy_dim=config.copy_dim, eos_token_id=config.eos_token_id, eps=eps)
            if config.use_copy_lex
            else None
        )

        cos, sin = rope_cache(config.max_position_embeddings, w // h, "cpu", config.rope_theta)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self._init_all()

    def _init_all(self) -> None:
        if self.emb.weight.device.type == "meta":
            return
        eff_layers = self.config.n_prelude + self.config.n_core * self.config.num_loops + self.config.n_coda
        res_std = 0.02 / math.sqrt(2 * eff_layers)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, 0.0, 0.02)
        for name, p in self.named_parameters():
            if name.endswith(("o_proj.weight", "down_proj.weight")):
                nn.init.normal_(p, 0.0, res_std)
            elif name.endswith("v_mix"):
                nn.init.constant_(p, -2.0)
        self.injection.reset_parameters()
        if self.coda_attnres is not None:
            nn.init.zeros_(self.coda_attnres.query)
        if self.smear is not None:
            self.smear.reset_parameters()
        if self.bigram is not None:
            self.bigram.reset_parameters()
        if self.copy_head is not None:
            self.copy_head.reset_parameters()
        if self.config.tie_word_embeddings:
            self.lm_head.weight = self.emb.weight

    def get_input_embeddings(self) -> nn.Embedding:
        return self.emb

    def set_input_embeddings(self, value: nn.Embedding) -> None:
        self.emb = value

    def get_output_embeddings(self) -> nn.Linear:
        return self.lm_head

    def set_output_embeddings(self, value: nn.Linear) -> None:
        self.lm_head = value

    def forward_logits(
        self,
        input_ids: torch.Tensor,
        num_loops: int | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        k_use = self.config.num_loops if num_loops is None else num_loops
        t = input_ids.shape[1]
        if self.cos.is_meta or self.cos.device != input_ids.device or self.cos.shape[0] < t:
            max_len = max(self.config.max_position_embeddings, t)
            cos_all, sin_all = rope_cache(
                max_len,
                self.config.hidden_size // self.config.num_attention_heads,
                input_ids.device,
                self.config.rope_theta,
            )
            self.cos = cos_all
            self.sin = sin_all
        cos, sin = self.cos[:t], self.sin[:t]

        e = self.emb(input_ids)
        if self.smear is not None:
            e = self.smear(e, input_ids)
        if self.bigram is not None:
            e = e + self.bigram(input_ids)

        v0: torch.Tensor | None = None
        for i, block in enumerate(self.prelude):
            e, v_raw = block(e, cos, sin, v0=v0)
            if i == 0:
                v0 = v_raw

        h = e
        depth_states: list[torch.Tensor] = [e]
        for k in range(k_use):
            if k > 0:
                h = self.injection(h, e)
            for block in self.core:
                h, _ = block(h, cos, sin, v0=v0)
            depth_states.append(h)

        if self.coda_attnres is not None:
            h = self.coda_attnres(depth_states)

        for block in self.coda:
            h, _ = block(h, cos, sin, v0=v0)

        h_final = self.ln(h)
        logits_vocab = self.lm_head(h_final)
        if self.copy_head is not None:
            return self.copy_head(h_final, logits_vocab, input_ids, attention_mask=attention_mask)
        return logits_vocab

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        num_loops: int | None = None,
        **kwargs,
    ) -> CausalLMOutputWithPast:
        logits = self.forward_logits(input_ids, num_loops=num_loops, attention_mask=attention_mask)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits[:, :-1].float().flatten(0, 1), labels[:, 1:].flatten())
        return CausalLMOutputWithPast(loss=loss, logits=logits)


def n_params(model: SotaLoopForCausalLM) -> int:
    return sum(p.numel() for p in set(model.parameters()))


def n_executed_params(model: SotaLoopForCausalLM, avg_loops: float) -> int:
    head_p = 0 if model.config.tie_word_embeddings else model.lm_head.weight.numel()
    emb_ln = model.emb.weight.numel() + head_p + sum(p.numel() for p in model.ln.parameters())
    pre_p = sum(p.numel() for p in model.prelude.parameters())
    core_p = sum(p.numel() for p in model.core.parameters())
    inj_p = sum(p.numel() for p in model.injection.parameters())
    attnres_p = sum(p.numel() for p in model.coda_attnres.parameters()) if model.coda_attnres is not None else 0
    coda_p = sum(p.numel() for p in model.coda.parameters())
    # En copy_lex: SmearGate + proyección BigramHash (tabla de lookup = 0 FLOPs) + CausalCopyHead
    lex_p = 0
    if model.smear is not None:
        lex_p += sum(p.numel() for p in model.smear.parameters())
    if model.bigram is not None:
        lex_p += model.bigram.proj.weight.numel() + model.bigram.gate.numel()
    if model.copy_head is not None:
        lex_p += sum(p.numel() for p in model.copy_head.parameters())
    inj_calls = max(avg_loops - 1.0, 0.0)
    return int(round(emb_ln + pre_p + avg_loops * core_p + inj_calls * inj_p + attnres_p + coda_p + lex_p))
