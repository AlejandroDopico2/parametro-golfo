# Parámetro golfo

Competición interna de SpaniSLM para comparar arquitecturas de preentrenamiento con el mismo presupuesto de cómputo, los mismos datos y la misma evaluación. Hay dos ediciones: el **minigolfo**, corto, para arrancar y coordinarnos, y el **golfo**, con el presupuesto completo.

Las reglas salen del hilo PARAMETRO MINIGOLFO de #data-evals (resumen de pjs del 26-12 a las 20:14, confirmado por SASa a las 21:21). Lo que sigue abierto está al final, en [Pendiente](#pendiente).

## Presupuesto

| | Minigolfo | Golfo |
|---|---|---|
| FLOPs de entrenamiento | ~3×10¹⁷ | ~1,2×10¹⁸ |
| Referencia a 100M parámetros | 500M tokens | 2.000M tokens |

El golfo es 6 × 100M parámetros × 2.000M tokens (Chinchilla). El minigolfo es un cuarto.

Se puede usar cualquier tamaño de modelo mientras no se pase del presupuesto de FLOPs.

## Datos

- Entrenamiento: FineWeb-2 y FineWiki, en español, catalán, gallego y euskera, con la proporción de Rubén.
- El baseline usa 70 % ES, 10 % CA, 10 % GL y 10 % EU.
- Todos usan el mismo tokenizador de referencia y el mismo orden de datos, para que las comparaciones sean controladas.

## Evaluación

**Clasificación: solo BPB** (bits por byte), calculado por separado en es, ca, gl y eu y combinado con pesos 0,4 / 0,2 / 0,2 / 0,2.

- El BPB se mide sobre un texto de prueba que no sale de FineWeb-2 ni de FineWiki, descontaminado y congelado antes de empezar. Ese texto junta los boletines oficiales que preparó SASa y artículos de Wikipedia en es, ca, gl y eu creados desde octubre de 2025 (posteriores al volcado de FineWiki, agosto de 2025), cruzados por 13-gramas con FineWiki y con una muestra de FineWeb-2. `manifest.json` lleva el sha256 de cada archivo y de cada documento.
- IberoBench (tareas de loglikelihood) y COPA se ejecutan en cada run, pero **no cuentan** para la clasificación en ninguna de las dos ediciones. Se usan siempre 0-shot, con la misma seed y los mismos prompts.
- En el golfo, la clasificación será el BPB más las tareas de IberoBench que den señal en las pruebas de Rubén.

## Checkpoints

Se guardan al 10, 25, 50, 75 y 100 % del presupuesto de FLOPs. A 100M parámetros eso equivale a:

| Edición | Checkpoints |
|---|---|
| Minigolfo | 50M, 125M, 250M, 375M y 500M tokens |
| Golfo | 200M, 500M, 1.000M, 1.500M y 2.000M tokens |

El BPB se evalúa en todos los checkpoints y COPA al 25, 50 y 100 %. Con eso se puede ver cuándo se estabiliza el ranking, qué arquitecturas aprenden más rápido y si el minigolfo predice los ganadores del golfo.

## Qué entregar con cada run

- Código, configuración y checkpoints.
- Tokens/s, horas de GPU y VRAM máxima.
- BPB frente a FLOPs y BPB frente a parámetros totales.

Las mejores propuestas se repiten con tres semillas, y algunas de las que pierdan en el minigolfo se replican en el golfo.

## Baseline

GPT estándar de 100M parámetros:

- 12 capas, ancho 768 y 12 cabezas.
- RoPE, contexto de 1.000 tokens y vocabulario de 16k.
- Datos 70/10/10/10 y 2.000M tokens.
- Métrica: BPB.

## Pendiente

- **Tokens del baseline.** Pone 2.000M, que es el presupuesto del golfo. Falta saber si hay un baseline de minigolfo a 500M.
- **Pesos del BPB frente a la mezcla.** Los pesos 0,4/0,2/0,2/0,2 no siguen la mezcla 70/10/10/10.
- **Cómo se cuentan los FLOPs con loop o MoE.** La propuesta es 6 × parámetros que se ejecutan por token (los activos en un MoE, y cada pasada del loop) × tokens. AlexDopico está de acuerdo.
- **Schedule de learning rate del baseline.** Conviene guardar el checkpoint de antes de la caída del LR para poder probar caídas con otras mezclas.
- **Tokenizador de referencia.** champikch está probando variantes de 16k.
- **Encuesta generalista/especialista** (#team, cierra el 27-12 por la noche). Si sale especialista, Plo propone revisar los datos del minigolfo antes de lanzarlo.

## Licencias

Código Apache-2.0 y reports CC-BY-4.0, como dice la propuesta del proyecto. Los artículos de Wikipedia del texto de prueba son CC BY-SA 4.0 y cada documento lleva en `source` el enlace a su revisión.
