# Leaderboard de minigolfo

Mejor marca histórica por persona. Cuenta el BPB ponderado del último checkpoint en el examen v1.2. Cuanto más bajo, mejor. La referencia queda fuera del ranking. [Cómo participar](README.md).

«Δ base» es la diferencia con el envío sobre el que parte cada uno, así que mide lo que aportan sus cambios. «Reentrenado» significa que quien mantiene el proyecto ha repetido el entrenamiento y le ha salido un resultado parecido. El baseline tiene una sola semilla y todavía no sabemos qué diferencia de BPB se debe al azar.

## Clasificación histórica

| # | Participante | Envío | BPB | Mejora frente al baseline | Estado |
|---:|---|---|---:|---:|---|
| 1 | [EduardGilM](https://github.com/EduardGilM) | [cauce-lexico](https://github.com/cervanteslabs/parametro-golfo/pull/48) | **1,0387** | +11,13 % | Provisional |

## Todos los envíos

| # | Envío | Estado | BPB | ES | CA | GL | EU | Δ base | Qué aporta | Parámetros | FLOPs | Pesos | Reentrenado |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---|:---:|
| 1 | [cauce-lexico](https://github.com/cervanteslabs/parametro-golfo/pull/48) | Provisional | **1,0387** | 0,9351 | 1,0358 | 1,0909 | 1,1964 | — | [Evaluación final](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-lexico-s101/results_ck_100.json) | — | — | — | no |
| 2 | [cauce-libre](https://github.com/cervanteslabs/parametro-golfo/pull/44) | Provisional | **1,0461** | 0,9425 | 1,0414 | 1,0998 | 1,2043 | — | [Evaluación final](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-libre-s101/results_ck_100.json) | — | — | — | no |
| 3 | [cauce-pares](https://github.com/cervanteslabs/parametro-golfo/pull/47) | Provisional | **1,0626** | 0,9562 | 1,0606 | 1,1174 | 1,2229 | — | [Evaluación final](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-pares-s101/results_ck_100.json) | — | — | — | no |
| 4 | [hnet](https://github.com/cervanteslabs/parametro-golfo/pull/36) | Provisional | **1,0698** | 0,9625 | 1,0689 | 1,1251 | 1,2299 | — | [Evaluación final](https://github.com/EduardGilM/parametro-golfo/releases/download/hnet-minigolfo-s101/results_ck_100.json) | — | — | — | no |
| 5 | [cauce](https://github.com/cervanteslabs/parametro-golfo/pull/37) | Provisional | **1,0765** | 0,9688 | 1,0750 | 1,1316 | 1,2383 | — | [Evaluación final](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-minigolfo-s101/results_ck_100.json) | — | — | — | no |
| 6 | [dpcnet-5to1](https://github.com/cervanteslabs/parametro-golfo/pull/41) | Provisional (1/5 cortes) | **1,1367** | 1,0185 | 1,1344 | 1,1995 | 1,3127 | — | [Evaluación final](https://github.com/EduardGilM/parametro-golfo/releases/download/dpcnet-5to1-minigolfo-s101/results_ck_100.json) | — | — | — | no |

## Referencia

| # | Envío | Estado | BPB | ES | CA | GL | EU | Δ base | Qué aporta | Parámetros | FLOPs | Pesos | Reentrenado |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---|:---:|
| — | [baseline](referencia/baseline/envio.json) (referencia) | — | **1,1688** | 1,0491 | 1,1735 | 1,2297 | 1,3424 |  | Modelo de referencia, un GPT denso de 12 capas | 97,6 M | 2,929e17 | [HF](https://huggingface.co/rubenfb23/parametro-golfo-baseline/tree/c189f59ea71dba6ea6024bca417bad80d575182a) | — |
