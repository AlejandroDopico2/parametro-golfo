#!/usr/bin/env python3
"""Entrena SotaLoopForCausalLM con receta SOTA de Minigolfo:
  - Lote pequeño (batch=24, microbatch=12 -> ~20.700 pasos en 500M tokens)
  - Muon (lr=0.012, wd=0.04, momentum warmup 0.85->0.95 en 100 pasos, escala Moonlight)
  - AdamW por grupos (emb=0.008, copy/bigram=0.002, norms/gates/rot=0.004, beta2=0.99)
  - Calendario wsd_linear (warmup=50 pasos, cooldown lineal 45%, floor=0.02)
  - WeightEMA (min_alpha=0.005) -> guarda ck_100 y ck_100_ema
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from transformers import PreTrainedTokenizerFast

from modeling_sota_loop import (
    SotaLoopConfig,
    SotaLoopForCausalLM,
    n_executed_params,
    n_params,
)

ROOT = Path(__file__).resolve().parent.parent
DATASET = "rubenfb23/parametro-golfo-train"
REVISION = "afaac338583a34e7437504a26f2bfb12f7424285"
STAGES = {
    "minigolfo": {"flops_budget": 6 * 97_638_912 * 499_968_000, "max_tokens": 500_000_000, "ficheros": 1},
    "golfo": {"flops_budget": 6 * 97_638_912 * 2_000_000_000, "max_tokens": 2_000_000_000, "ficheros": 4},
}
VOCAB, CTX, SEED = 16384, 1000, 101
CLIP = 1.0
CHECKPOINTS = (0.10, 0.25, 0.50, 0.75, 1.00)


def zeropower_via_newtonschulz5(g: torch.Tensor, steps: int = 5) -> torch.Tensor:
    a, b, c = (3.4445, -4.7750, 2.0315)
    x = g.bfloat16() if g.is_cuda else g.float()
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.transpose(0, 1)
    x = x / x.norm().clamp(min=1e-7)
    for _ in range(steps):
        a_mat = x @ x.transpose(0, 1)
        b_mat = b * a_mat + c * (a_mat @ a_mat)
        x = a * x + b_mat @ x
    if transposed:
        x = x.transpose(0, 1)
    return x.to(g.dtype)


class MuonMoonlight(torch.optim.Optimizer):
    """Muon con escala RMS de Moonlight (`0.2 * sqrt(max(m, n))`) y Nesterov."""

    def __init__(self, params, lr: float = 0.012, momentum: float = 0.95, wd: float = 0.04, ns_steps: int = 5) -> None:
        super().__init__(params, dict(lr=lr, momentum=momentum, wd=wd, ns_steps=ns_steps))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr, beta, wd, ns = group["lr"], group["momentum"], group["wd"], group["ns_steps"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                st = self.state[p]
                if "buf" not in st:
                    st["buf"] = torch.zeros_like(p)
                buf = st["buf"]
                buf.mul_(beta).add_(g)
                upd = g.add(buf, alpha=beta)
                orth = zeropower_via_newtonschulz5(upd, steps=ns)
                scale = 0.2 * math.sqrt(max(p.shape[0], p.shape[1]))
                if wd > 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(orth, alpha=-lr * scale)


class WeightEMA:
    """Promedio móvil exponencial de pesos (`alpha = max(1/step, min_alpha)`)."""

    def __init__(self, model: torch.nn.Module, min_alpha: float = 0.005) -> None:
        self.min_alpha = float(min_alpha)
        self.step_count = 0
        self.shadow: dict[str, torch.Tensor] = {
            k: v.detach().clone().float() for k, v in model.state_dict().items()
        }

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        self.step_count += 1
        alpha = max(1.0 / self.step_count, self.min_alpha)
        for k, v in model.state_dict().items():
            self.shadow[k].lerp_(v.detach().float(), alpha)

    def apply_to(self, model: torch.nn.Module) -> dict[str, torch.Tensor]:
        backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        with torch.no_grad():
            ema_sd = {k: self.shadow[k].to(v.dtype) for k, v in model.state_dict().items()}
            model.load_state_dict(ema_sd)
        return backup


def load_rows(stage: str) -> np.ndarray:
    parts = []
    for i in range(STAGES[stage]["ficheros"]):
        path = hf_hub_download(
            DATASET, f"data/train-{i:05d}-of-00004.parquet", repo_type="dataset", revision=REVISION
        )
        col = pq.read_table(path, columns=["tokens"]).column("tokens").combine_chunks()
        parts.append(col.flatten().to_numpy().reshape(-1, CTX + 1))
    return np.concatenate(parts) if len(parts) > 1 else parts[0]


def wsd_linear_scale(step: int, total: int, warmup_steps: int, cooldown_ratio: float, floor: float) -> float:
    if step < warmup_steps:
        return (step + 1) / max(warmup_steps, 1)
    cooldown_steps = max(int(round(total * cooldown_ratio)), 1)
    decay_start = max(total - cooldown_steps, warmup_steps)
    if step < decay_start:
        return 1.0
    progress = (step - decay_start) / max(total - decay_start - 1, 1)
    return floor + (1.0 - floor) * max(0.0, 1.0 - progress)


def save_hf(net: SotaLoopForCausalLM, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    net.config.auto_map = {
        "AutoConfig": "modeling_sota_loop.SotaLoopConfig",
        "AutoModelForCausalLM": "modeling_sota_loop.SotaLoopForCausalLM",
    }
    net.save_pretrained(out)
    shutil.copy2(Path(__file__).resolve().parent / "modeling_sota_loop.py", out / "modeling_sota_loop.py")
    tok = ROOT / "tokenizer/spanislm-16k-baseline/tokenizer.json"
    PreTrainedTokenizerFast(
        tokenizer_file=str(tok),
        bos_token="<bos>",
        eos_token="<eos>",
        clean_up_tokenization_spaces=False,
    ).save_pretrained(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--etapa", choices=list(STAGES), default="minigolfo")
    ap.add_argument("--salida", type=Path, required=True)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--microbatch", type=int, default=12)
    ap.add_argument("--pasos", type=int)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--prelude", type=int, default=2)
    ap.add_argument("--core", type=int, default=4)
    ap.add_argument("--coda", type=int, default=2)
    ap.add_argument("--loops", type=int, default=2)
    ap.add_argument("--groups", type=int, default=2)
    ap.add_argument("--kv-heads", type=int, default=6)
    ap.add_argument("--mlp", type=int, default=2048)
    ap.add_argument("--untied", action="store_true", help="Desacopla emb y lm_head")
    ap.add_argument("--copy-lex", action="store_true", help="Activa SmearGate + BigramHash + CausalCopyHead")
    ap.add_argument("--muon-lr", type=float, default=0.012)
    ap.add_argument("--emb-lr", type=float, default=0.008)
    ap.add_argument("--head-lr", type=float, default=0.002)
    ap.add_argument("--norm-lr", type=float, default=0.004)
    ap.add_argument("--muon-wd", type=float, default=0.04)
    ap.add_argument("--warmup-steps", type=int, default=50)
    ap.add_argument("--cooldown-ratio", type=float, default=0.45)
    ap.add_argument("--floor", type=float, default=0.02)
    ap.add_argument("--ema-alpha", type=float, default=0.005)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    assert args.batch % args.microbatch == 0

    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    cfg = SotaLoopConfig(
        vocab_size=VOCAB,
        hidden_size=768,
        num_attention_heads=12,
        num_key_value_heads=args.kv_heads,
        intermediate_size=args.mlp,
        n_prelude=args.prelude,
        n_core=args.core,
        n_coda=args.coda,
        num_loops=args.loops,
        num_groups=args.groups,
        use_attnres=True,
        use_v_res=True,
        use_gated_attn=True,
        use_xsa=True,
        use_copy_lex=args.copy_lex,
        max_position_embeddings=CTX,
        tie_word_embeddings=not args.untied,
    )
    net = SotaLoopForCausalLM(cfg).cuda()

    unique_p = n_params(net)
    exec_p = n_executed_params(net, float(args.loops))
    stage_cfg = STAGES[args.etapa]
    if args.pasos is not None:
        total = args.pasos
    else:
        # Margen conservador para atención causal de CopyHead (~1.3e14 FLOPs) si copy_lex está activo
        budget = stage_cfg["flops_budget"] - (150_000_000_000_000 if args.copy_lex else 0)
        max_tokens = budget // (6 * exec_p)
        total = min(max_tokens, stage_cfg["max_tokens"]) // (args.batch * CTX)

    rows = load_rows(args.etapa)
    assert len(rows) >= total * args.batch
    print(
        f"[SotaLoop+Muon | copy_lex={args.copy_lex}] {args.prelude}+{args.core}x{args.loops}+{args.coda} "
        f"(G={args.groups}, GQA 12/{args.kv_heads}, mlp={args.mlp}) | "
        f"unique={unique_p:,} | exec={exec_p:,} | batch={args.batch} | "
        f"steps={total} ({total * args.batch * CTX:,} tokens)",
        flush=True,
    )

    fwd_fn = net.forward_logits if args.no_compile else torch.compile(net.forward_logits)

    # Partición limpia de parámetros (sin duplicar lm_head atado):
    # - Muon: matrices 2D de bloques + injection.B
    # - AdamW emb: emb.weight + bigram.table.weight (lr=emb_lr, wd=0)
    # - AdamW head: copy_head.* + bigram.proj.weight (lr=head_lr, wd=0.01 en 2D / 0 en 1D)
    # - AdamW norm/rest: norms, v_mix, rot scalars, attnres.query, smear/bigram gates (lr=norm_lr, wd=0)
    muon_params, emb_params, head_2d, norm_params = [], [], [], []
    seen: set[int] = set()
    for name, p in net.named_parameters():
        if id(p) in seen:
            continue
        seen.add(id(p))
        if name in ("emb.weight", "bigram.table.weight"):
            emb_params.append(p)
        elif name == "lm_head.weight" or name.startswith("copy_head.") or name == "bigram.proj.weight":
            if p.ndim >= 2:
                head_2d.append(p)
            else:
                norm_params.append(p)
        elif p.ndim == 2:
            muon_params.append(p)
        else:
            norm_params.append(p)
    assert len(seen) == len(set(net.parameters()))

    opt_muon = MuonMoonlight(muon_params, lr=args.muon_lr, momentum=0.85, wd=args.muon_wd)
    adam_groups = [
        {"params": emb_params, "lr": args.emb_lr, "base_lr": args.emb_lr, "weight_decay": 0.0},
        {"params": norm_params, "lr": args.norm_lr, "base_lr": args.norm_lr, "weight_decay": 0.0},
    ]
    if head_2d:
        adam_groups.append({"params": head_2d, "lr": args.head_lr, "base_lr": args.head_lr, "weight_decay": 0.01})
    opt_adam = torch.optim.AdamW(adam_groups, betas=(0.9, 0.99), fused=True)

    ema = WeightEMA(net, min_alpha=args.ema_alpha)

    out = args.salida
    out.mkdir(parents=True, exist_ok=True)
    start, elapsed, resume = 0, 0.0, out / "resume.pt"
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=True)
        assert state["total"] == total
        net.load_state_dict(state["model"])
        opt_muon.load_state_dict(state["opt_muon"])
        opt_adam.load_state_dict(state["opt_adam"])
        ema.step_count = state["ema_step"]
        for k, v in state["ema_shadow"].items():
            ema.shadow[k].copy_(v.cuda())
        start, elapsed = state["step"], state["elapsed"]

    cuts = {round(total * f): round(f * 100) for f in CHECKPOINTS}
    t0 = mark = time.time()
    window, steps_in_window = torch.zeros((), device="cuda"), 0
    log_every = 100

    with open(out / "log.jsonl", "a", encoding="utf-8") as log:
        for step in range(start, total):
            batch = torch.from_numpy(rows[step * args.batch : (step + 1) * args.batch].astype(np.int64))
            scale = wsd_linear_scale(step, total, args.warmup_steps, args.cooldown_ratio, args.floor)
            mom = 0.85 + 0.10 * min(step / 100.0, 1.0)
            for g in opt_muon.param_groups:
                g["lr"] = args.muon_lr * scale
                g["momentum"] = mom
            for g in opt_adam.param_groups:
                g["lr"] = g["base_lr"] * scale
            opt_muon.zero_grad(set_to_none=True)
            opt_adam.zero_grad(set_to_none=True)

            for chunk in batch.split(args.microbatch):
                chunk = chunk.cuda(non_blocking=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = fwd_fn(chunk[:, :-1], args.loops)
                    loss = F.cross_entropy(logits.float().flatten(0, 1), chunk[:, 1:].flatten())
                (loss * len(chunk) / len(batch)).backward()
                window += loss.detach() * len(chunk) / len(batch)

            torch.nn.utils.clip_grad_norm_(net.parameters(), CLIP)
            opt_muon.step()
            opt_adam.step()
            ema.update(net)

            done, steps_in_window = step + 1, steps_in_window + 1
            if done % log_every == 0 or done == total:
                mean = window.item() / steps_in_window
                if not math.isfinite(mean):
                    raise RuntimeError(f"pérdida no finita en el paso {done}")
                tps = steps_in_window * args.batch * CTX / (time.time() - mark)
                line = {
                    "paso": done,
                    "tokens": done * args.batch * CTX,
                    "perdida": round(mean, 4),
                    "lr_scale": round(scale, 4),
                    "rot": net.injection.stats(),
                    "tokens_por_s": round(tps),
                }
                print(json.dumps(line), file=log, flush=True)
                print(line, flush=True)
                window, steps_in_window, mark = torch.zeros((), device="cuda"), 0, time.time()

            if done in cuts:
                save_hf(net, out / f"ck_{cuts[done]:03d}")
                if cuts[done] == 100:
                    backup = ema.apply_to(net)
                    save_hf(net, out / "ck_100_ema")
                    net.load_state_dict(backup)
                torch.save(
                    {
                        "model": net.state_dict(),
                        "opt_muon": opt_muon.state_dict(),
                        "opt_adam": opt_adam.state_dict(),
                        "ema_step": ema.step_count,
                        "ema_shadow": {k: v.cpu() for k, v in ema.shadow.items()},
                        "step": done,
                        "total": total,
                        "elapsed": elapsed + time.time() - t0,
                    },
                    resume,
                )
                print("checkpoint", done * args.batch * CTX, flush=True)

    seconds = elapsed + time.time() - t0
    tokens = total * args.batch * CTX
    summary = {
        "etapa": args.etapa,
        "parcial": args.pasos is not None,
        "semilla": args.seed,
        "optimizador": "muon+wsd_linear+ema",
        "copy_lex": args.copy_lex,
        "untied": args.untied,
        "arquitectura": f"sota_loop_{args.prelude}+{args.core}x{args.loops}+{args.coda}_G{args.groups}_gqa{args.kv_heads}_mlp{args.mlp}",
        "parametros_totales": unique_p,
        "parametros_ejecutados": exec_p,
        "batch": args.batch,
        "tokens": tokens,
        "flops_6nd_ejecutados": 6 * exec_p * tokens,
        "rot_final": net.injection.stats(),
        "gpu": torch.cuda.get_device_name(0),
        "segundos": round(seconds),
        "horas_gpu": round(seconds / 3600, 2),
        "tokens_por_s": round(tokens / seconds),
        "vram_max_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
    }
    (out / "resumen.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(summary, flush=True)


if __name__ == "__main__":
    main()
