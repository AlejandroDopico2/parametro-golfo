# Parámetro golfo

Competición de SpaniSLM para comparar arquitecturas con el mismo cómputo, los mismos datos y la misma evaluación. El **minigolfo** es corto, para arrancar; el **golfo** usa el presupuesto completo.

## Reglas

| | Minigolfo | Golfo |
|---|---|---|
| FLOPs | ~3×10¹⁷ | ~1,2×10¹⁸ (6 × 100M × 2.000M) |
| Tokens a 100M parámetros | 500M | 2.000M |
| Checkpoints (10/25/50/75/100 %) | 50M, 125M, 250M, 375M, 500M | 200M, 500M, 1.000M, 1.500M, 2.000M |
| Clasificación | BPB | BPB + tareas de IberoBench con señal |

- Cualquier tamaño de modelo vale si no pasa de los FLOPs.
- Datos: FineWeb-2 y FineWiki en es/ca/gl/eu. El baseline usa 70/10/10/10.
- Mismo tokenizador y mismo orden de datos para todos.
- BPB por idioma, combinado con pesos 0,4 es y 0,2 ca/gl/eu, en todos los checkpoints. COPA al 25, 50 y 100 %.
- IberoBench y COPA se sacan siempre (0-shot, misma seed y prompts) pero en el minigolfo no cuentan.

## Texto de prueba

No sale de FineWeb-2 ni de FineWiki: boletines oficiales (SASa) y artículos de Wikipedia creados desde octubre de 2025, descontaminados por 13-gramas y congelados con sha256 en `manifest.json`.

## Qué entregar con cada run

Código, config y checkpoints; tokens/s, horas de GPU y VRAM máxima; BPB frente a FLOPs y frente a parámetros totales. Las mejores propuestas se repiten con 3 semillas.

## Baseline

GPT de 100M: 12 capas, ancho 768, 12 cabezas, RoPE, contexto 1.000, vocabulario 16k, 2.000M tokens.

## Pendiente (decide Rubén)

- Si el minigolfo tiene baseline a 500M tokens.
- Pesos del BPB: 0,4/0,2 o los de la mezcla (0,7/0,1).
- FLOPs con loop o MoE: propuesta de contar 6 × parámetros ejecutados por token × tokens.
- Schedule de LR del baseline y tokenizador de referencia.

## Licencias

Código Apache-2.0, reports CC-BY-4.0. El texto de Wikipedia es CC BY-SA 4.0.
