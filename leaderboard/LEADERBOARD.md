# Leaderboard de minigolfo

Generado con `python leaderboard/generar.py`. No lo edites a mano. BPB del último checkpoint en el examen v1.2, donde cuanto más bajo, mejor.

«Δ base» es la diferencia con el envío sobre el que parte cada uno, así que mide lo que aportan sus cambios. «Reentrenado» significa que quien mantiene el proyecto ha repetido el entrenamiento y le ha salido un resultado parecido. El baseline tiene una sola semilla y todavía no sabemos qué diferencia de BPB se debe al azar.

## Referencia

Todavía no hay envíos.

| # | Envío | BPB | ES | CA | GL | EU | Δ base | Qué aporta | Parámetros | FLOPs | Pesos | Reentrenado |
|---:|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---|:---:|
| 1 | [baseline](referencia/baseline/envio.json) (referencia) | **1,1688** | 1,0491 | 1,1735 | 1,2297 | 1,3424 |  | Modelo de referencia, un GPT denso de 12 capas | 97,6 M | 2,929e17 | [HF](https://huggingface.co/rubenfb23/parametro-golfo-baseline/tree/c189f59ea71dba6ea6024bca417bad80d575182a) | sí |
