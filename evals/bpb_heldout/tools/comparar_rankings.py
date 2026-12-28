r"""Compara variantes para una semilla con los JSON de lm-eval (examen v1.2).

python evals/bpb_heldout/tools/comparar_rankings.py \
    --trio base base/mini.json base/golfo25.json base/golfo100.json \
    --trio otra otra/mini.json otra/golfo25.json otra/golfo100.json

Con solo los dos finales, usa --par NOMBRE MINI GOLFO por variante.
Comprueba antes que coinciden examen, semilla de entrenamiento y cortes de
tokens. El JSON de evaluación por sí solo no acredita esos datos.
Un cambio positivo indica puestos ganados entre los dos finales.
Incluye las variantes descartadas en Mini. La pérdida se calcula respecto al
mejor Golfo observado entre las variantes aportadas, por separado en cada
lengua y en el agregado. Si empatan en Mini se informa de cada posible elección.
"""
import argparse
import json
from decimal import Decimal
from itertools import combinations
from pathlib import Path

from bpb_ponderado import PESOS

MINI = "Mini 100%"
CORTE = "Golfo 25%"
FINAL = "Golfo 100%"
DOCUMENTOS = {"es": 159, "ca": 117, "gl": 138, "eu": 186}


def puntuaciones(ruta):
    datos = json.loads(Path(ruta).read_text(encoding="utf-8"), parse_float=Decimal)
    if datos.get("config", {}).get("limit") is not None:
        raise ValueError(f"{ruta}: evaluación parcial (--limit)")
    bpb = {}
    for lengua in PESOS:
        tarea = f"spanislm_bpb_{lengua}"
        if "n-samples" in datos:
            n = datos["n-samples"][tarea]["effective"]
            if n != DOCUMENTOS[lengua]:
                raise ValueError(f"{ruta}: recuento inesperado para {lengua}")
        valor = datos["results"][tarea]["bits_per_byte,none"]
        if type(valor) not in (int, Decimal) or not Decimal(valor).is_finite() or valor < 0:
            raise ValueError(f"{ruta}: BPB inválido para {lengua}")
        bpb[lengua] = Decimal(valor)
    bpb["global"] = sum(Decimal(str(p)) * bpb[l] for l, p in PESOS.items())
    return bpb


def puestos(valores):
    """Los empates comparten puesto (1, 1, 3). Menor BPB es mejor."""
    orden = sorted(valores.values())
    return {nombre: orden.index(valor) + 1 for nombre, valor in valores.items()}


def inversiones(antes, despues):
    """Devuelve parejas en el orden inicial. Un empate no es una inversión."""
    orden = sorted(antes, key=lambda n: (antes[n], n))
    return [(a, b) for a, b in combinations(orden, 2)
            if antes[a] < antes[b] and despues[a] > despues[b]]


def perdidas(mini, golfo):
    mejor_mini, mejor_golfo = min(mini.values()), min(golfo.values())
    return {n: golfo[n] - mejor_golfo for n in mini if mini[n] == mejor_mini}


def cargar(filas, cortes):
    datos = {c: {} for c in cortes}
    usados = set()
    for nombre, *rutas in filas:
        if nombre in datos[MINI]:
            raise ValueError(f"Variante repetida: {nombre}")
        for corte, ruta in zip(cortes, rutas, strict=True):
            archivo = Path(ruta).resolve()
            if archivo in usados:
                raise ValueError(f"Fichero repetido: {ruta}")
            usados.add(archivo)
            datos[corte][nombre] = puntuaciones(archivo)
    if len(datos[MINI]) < 2:
        raise ValueError("Se necesitan al menos dos variantes")
    return datos


def informe(datos):
    for lengua in ("global", *PESOS):
        valores = {c: {n: bpb[lengua] for n, bpb in filas.items()}
                   for c, filas in datos.items()}
        ranking = {c: puestos(v) for c, v in valores.items()}
        print(f"\n[{lengua}]")
        print("Variante", *(f"BPB {c}" for c in datos),
              *(f"Puesto {c}" for c in datos), "Cambio final", sep="\t")
        for n in sorted(valores[MINI], key=lambda n: (ranking[MINI][n], n)):
            print(n, *(valores[c][n] for c in datos), *(ranking[c][n] for c in datos),
                  ranking[MINI][n] - ranking[FINAL][n], sep="\t")
        for a, b in combinations(datos, 2):
            pares = inversiones(valores[a], valores[b])
            print(f"Inversiones {a} → {b} ({len(pares)})")
            for primero, segundo in pares:
                print(f"  {segundo} adelanta a {primero}")
        for nombre, perdida in sorted(perdidas(valores[MINI], valores[FINAL]).items()):
            print(f"Pérdida al elegir {nombre} en Mini: {perdida} BPB")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    grupo = parser.add_mutually_exclusive_group(required=True)
    grupo.add_argument("--par", nargs=3, action="append", metavar=("NOMBRE", "MINI", "GOLFO"))
    grupo.add_argument("--trio", nargs=4, action="append",
                       metavar=("NOMBRE", "MINI", "GOLFO25", "GOLFO100"))
    args = parser.parse_args()
    cortes = (MINI, CORTE, FINAL) if args.trio else (MINI, FINAL)
    try:
        datos = cargar(args.trio or args.par, cortes)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        parser.error(f"No se pudo comparar: {error}")
    informe(datos)


if __name__ == "__main__":
    main()
