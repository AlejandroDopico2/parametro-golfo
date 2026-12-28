r"""Compara el BPB ponderado de Minigolfo y Golfo para una semilla.

Desde la raíz, indica los JSON de lm-eval de cada variante en el mismo orden:
python evals/bpb_heldout/tools/comparar_rankings.py \
    --par base mini/base.json golfo/base.json \
    --par otra mini/otra.json golfo/otra.json

Usa el mismo examen y semilla y comprueba los checkpoints antes de comparar.
El programa solo conoce las parejas que indiques. Un cambio positivo indica
puestos ganados en Golfo. Los empates comparten puesto (1, 1, 3).
"""
import argparse
import json
import math
from pathlib import Path

from bpb_ponderado import PESOS


def puntuacion(ruta):
    datos = json.loads(Path(ruta).read_text(encoding="utf-8"))
    if datos.get("config", {}).get("limit") is not None:
        raise ValueError(f"{ruta}: evaluación parcial (--limit)")
    total = 0.0
    for lengua, peso in PESOS.items():
        tarea = f"spanislm_bpb_{lengua}"
        valor = datos["results"][tarea]["bits_per_byte,none"]
        if type(valor) not in (int, float) or not math.isfinite(valor) or valor < 0:
            raise ValueError(f"{ruta}: BPB inválido para {lengua}")
        total += peso * valor
    return total


def puestos(valores):
    orden = sorted(valores.values())
    return {nombre: orden.index(valor) + 1 for nombre, valor in valores.items()}


def comparar(pares):
    mini, golfo = {}, {}
    for nombre, a, b in pares:
        if nombre in mini:
            raise ValueError(f"Variante repetida: {nombre}")
        if Path(a).samefile(b):
            raise ValueError(f"{nombre}: se ha usado el mismo fichero dos veces")
        mini[nombre], golfo[nombre] = puntuacion(a), puntuacion(b)
    if len(mini) < 2:
        raise ValueError("Se necesitan al menos dos variantes")
    m, g = puestos(mini), puestos(golfo)
    return [(n, mini[n], golfo[n], m[n], g[n], m[n] - g[n])
            for n in sorted(mini, key=lambda n: (m[n], n))]


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--par", nargs=3, action="append", required=True,
                        metavar=("VARIANTE", "MINI", "GOLFO"))
    args = parser.parse_args()
    try:
        filas = comparar(args.par)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        parser.error(f"No se pudo comparar: {error}")
    print("Variante\tBPB Mini\tBPB Golfo\tPuesto Mini\tPuesto Golfo\tCambio")
    for nombre, a, b, m, g, cambio in filas:
        print(nombre, f"{a:.8f}", f"{b:.8f}", m, g, cambio, sep="\t")


if __name__ == "__main__":
    main()
