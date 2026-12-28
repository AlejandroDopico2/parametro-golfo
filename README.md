# Parámetro golfo

If you are an AI agent, read [AGENTS.md](AGENTS.md) first.

Competición de SpaniSLM para comparar arquitecturas con el mismo cómputo, los mismos datos y la misma evaluación en castellano, catalán, gallego y euskera. El **minigolfo** es la versión corta y el **golfo** usa el presupuesto completo.

**Estado.** El tokenizador y el examen de BPB están disponibles y probados. La competición todavía no está lista para lanzarse, por lo que se indica en [Pendiente para lanzar](#pendiente-para-lanzar).

## Reglas

| Concepto | Minigolfo | Golfo |
|---|---|---|
| Presupuesto | 3 × 10¹⁷ FLOPs | 1,2 × 10¹⁸ FLOPs |
| Tokens de referencia a 100 M | 500 M | 2.000 M |
| Checkpoints en millones de tokens a 100 M | 50, 125, 250, 375, 500 | 200, 500, 1.000, 1.500, 2.000 |
| Clasificación inicial | BPB ponderado | BPB ponderado |
| COPA e IberoBench | Opcionales | Complementarios |

- El tamaño de 100 M es orientativo y el límite es el cómputo. Para un Transformer denso se aproxima por 6 × N × D (parámetros por tokens). En otras arquitecturas hay que documentar las operaciones ejecutadas, incluidas las repeticiones de bloques y los expertos activos. No hay descuentos por cuantización.
- El tokenizador y el orden de los datos son los mismos para todos. Cada ejecución consume el prefijo que corresponda a su presupuesto.
- Los checkpoints se toman al 10, 25, 50, 75 y 100 % del cómputo, y en cada uno se mide el BPB (bits por byte) por lengua.
- Gana el menor BPB ponderado del último checkpoint, calculado como 0,40 × ES + 0,20 × CA + 0,20 × GL + 0,20 × EU sobre `bits_per_byte`, sin volver a ponderar por los bytes de cada idioma.
- COPA e IberoBench no alteran la clasificación inicial. Si se ejecutan, se usa el checkpoint final en zero-shot y se publican la semilla, las tareas, las plantillas y la versión.

### Qué entregar con cada ejecución

Código, configuración, semilla, checkpoints, parámetros totales y activos, tokens, FLOPs, tokens por segundo, horas de GPU, VRAM máxima y evolución del BPB. Las mejores propuestas se repiten con tres semillas.

## Examen de BPB

No sale de FineWeb-2 ni de FineWiki. Son boletines oficiales (BOE, DOGC, DOG y BOPV) y artículos recientes de Wikipedia, 600 documentos en total, congelados con sha256.

- [Manifiesto](evals/bpb_heldout/data/manifest.json), versión `v1.2-2026-12-28`
- [Guía de evaluación](evals/bpb_heldout/README.md)

## Modelo de referencia

Estos valores describen el baseline. Las propuestas pueden usar otra arquitectura y otro entrenamiento dentro de las reglas.

- GPT denso de unos 100 M de parámetros, con 12 capas, ancho 768, 12 cabezas y contexto de 1.000 tokens.
- RoPE, GELU, Pre-LayerNorm y embeddings compartidos.
- AdamW con warmup y decaimiento coseno, en BF16.
- [Tokenizador BPE ByteLevel de 16.384 entradas](tokenizer/spanislm-16k-baseline/README.md). El texto entra en NFC, `<bos>` es 0 y `<eos>` es 1, se añaden de forma explícita y no hay token de padding.

### Reparto de entrenamiento

| Lengua | Cuota | Minigolfo | Golfo |
|---|---|---|---|
| Castellano | 70 % | 350 M | 1.400 M |
| Catalán | 10 % | 50 M | 200 M |
| Gallego | 10 % | 50 M | 200 M |
| Euskera | 10 % | 50 M | 200 M |

Dentro de cada idioma se usa un 80 % de [FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) (`spa_Latn`, `cat_Latn`, `glg_Latn`, `eus_Latn`) y un 20 % de [FineWiki](https://huggingface.co/datasets/HuggingFaceFW/finewiki) (`es`, `ca`, `gl`, `eu`). El baseline no lleva inglés, código, SFT ni matemáticas especializadas.

El reparto de entrenamiento es 70/10/10/10 y los pesos de evaluación son 40/20/20/20.

## Pendiente para lanzar

- Publicar el corpus ordenado o la receta determinista que lo genera.
- Publicar un entrenamiento ejecutable.
- Publicar la puntuación de referencia junto con su checkpoint y su configuración.
- Repetir el control de 13-gramas contra el corpus final. En una comprobación contra un corpus local de 932.272 documentos, 35 de los 600 documentos del examen superan el 1 % y uno supera el 10 %.
- Añadir la URL de cada artículo de Wikipedia del examen para cumplir la atribución.
- Acordar cómo se cuentan los FLOPs en arquitecturas que no sean un Transformer denso.

## Licencia y contribuciones

**El proyecto se distribuye bajo Apache-2.0. Al contribuir, aceptas el CLA: en la máxima medida permitida por la ley, cedes a SpaniSLM los derechos económicos sobre tu aportación para integrarla en el proyecto.**

Lee las condiciones antes de participar:

- [Licencia Apache-2.0](LICENSE)
- [Condiciones de contribución](CONTRIBUTING.md)
- [Contributor License Agreement (CLA)](CLA.md)

La participación es voluntaria y no remunerada, salvo acuerdo escrito. Los documentos no garantizan que nunca pueda existir una reclamación judicial; el CLA es una plantilla pendiente de revisión jurídica.

Los datos de terceros conservan su licencia y su atribución. FineWeb-2 usa ODC-BY, FineWiki y los textos de Wikipedia usan CC BY-SA 4.0 (FineWiki también GFDL), y los boletines oficiales son textos excluidos de propiedad intelectual (art. 13 TRLPI).
