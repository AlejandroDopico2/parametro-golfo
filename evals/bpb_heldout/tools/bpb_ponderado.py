#!/usr/bin/env python3
"""BPB ponderado (0,4 es; 0,2 ca, gl y eu) a partir del JSON de resultados de lm-eval.

Uso:  python evals/bpb_heldout/tools/bpb_ponderado.py CARPETA_O_JSON
Si recibe una carpeta, toma el results_*.json mas reciente. Rechaza las ejecuciones con --limit.
"""
import json
import sys
from pathlib import Path

PESOS = {"es": 0.4, "ca": 0.2, "gl": 0.2, "eu": 0.2}


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    p = Path(sys.argv[1])
    if p.is_dir():
        found = sorted(p.rglob("results_*.json"), key=lambda f: f.name)
        if not found:
            sys.exit(f"No hay results_*.json en {p}")
        p = found[-1]
    r = json.loads(p.read_text(encoding="utf-8"))
    if r.get("config", {}).get("limit") is not None:
        sys.exit("Ejecucion parcial (--limit). No es una puntuacion.")
    bpb = {l: r["results"][f"spanislm_bpb_{l}"]["bits_per_byte,none"] for l in PESOS}
    for lang, x in bpb.items():
        print(f"{lang}: {x:.4f}")
    print(f"ponderado: {sum(PESOS[l] * bpb[l] for l in PESOS):.4f}")


if __name__ == "__main__":
    main()
