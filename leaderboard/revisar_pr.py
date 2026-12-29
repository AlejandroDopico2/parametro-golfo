"""Avisos de formato para la PR. La clasificación se calcula aparte en main."""
import json
import os
import re
import subprocess
from pathlib import Path

from comun import CORTES, SEMANA, comprobar
from propuestas import experimento


def revisar(pr):
    rutas = pr["rutas"]
    carpetas = {"/".join(r.split("/")[:4]) for r in rutas if r.startswith("leaderboard/envios/")}
    if carpetas:
        if len(carpetas) != 1 or any(not r.startswith("leaderboard/envios/") for r in rutas):
            return "Separa el código del envío. Cada PR de envío debe añadir solo una carpeta."
        carpeta = Path(carpetas.pop())
        if len(carpeta.parts) != 4 or not carpeta.is_dir():
            return "Usa leaderboard/envios/SEMANA/nombre/ para tu envío."
        archivos = ["envio.json", *(f"bpb/{c}.json" for c in CORTES)]
        faltan = [a for a in archivos if not (carpeta / a).is_file()]
        if faltan:
            return "Genera con leaderboard/preparar_envio.py los archivos que faltan: " + ", ".join(faltan)
        d = comprobar(carpeta)
        if not SEMANA.fullmatch(carpeta.parent.name) or d.get("semana") != carpeta.parent.name:
            return "Corrige semana en envio.json para que coincida con la carpeta."
        if d.get("base") != "baseline" and d.get("base") not in [
                str(p.relative_to("leaderboard/envios")) for p in Path("leaderboard/envios").glob("*/*") if p != carpeta]:
            return "Indica como base baseline o la carpeta de un envío anterior."
        return None

    datos = experimento(pr)
    if datos:
        avisos = []
        if datos["faltan"]:
            archivos = ", ".join(f"results_{c}.json" for c in datos["faltan"])
            avisos.append(f"El BPB final cuenta. Para completar la evaluación añade {archivos}.")
        if not re.search(r"(?im)^[- *]*autores[^\n]*:[ *]*@?[a-z0-9]", pr["body"]):
            avisos.append("Se usará el autor de la PR. Indica todos los participantes en una línea Autores: @usuario1, @usuario2.")
        return " ".join(avisos) or None
    elif re.search(r"(?i)\d+[.,]\d+\s*BPB|BPB\s*[:=]?\s*\d+[.,]\d+", pr["title"] + "\n" + pr["body"]) or any(
            re.search(r"(^|/)(results_)?ck_\d{3}\.json$", r) for r in rutas):
        return "Falta la evaluación final. Añade results_ck_100.json o enlaza la publicación de GitHub que lo contiene."


if __name__ == "__main__":
    evento = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())["pull_request"]
    # HEAD es el merge de prueba de GitHub y su primer padre es la base de la PR.
    rutas = subprocess.check_output(["git", "diff", "--name-only", "--diff-filter=d", "-z", "HEAD^1", "HEAD"])
    try:
        aviso = revisar(dict(rutas=os.fsdecode(rutas).split("\0")[:-1], number=evento["number"],
                             author=evento["user"], title=evento["title"], body=evento["body"] or "",
                             headRefOid=evento["head"]["sha"]))
    except (ValueError, KeyError, TypeError, AttributeError, OverflowError, RecursionError) as error:
        aviso = f"Revisa los JSON con el validador de la guía. {error}"
    if aviso:
        seguro = aviso.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
        print(f"::warning title=Minigolfo::{seguro} Guía: https://github.com/cervanteslabs/parametro-golfo/blob/main/leaderboard/README.md")
