# Guía para agentes

Lee antes las [reglas](README.md). Todos los comandos se ejecutan desde la raíz del repositorio y se han probado con Python 3.12 en Linux con GPU NVIDIA.

## Preparar el entorno

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install 'lm_eval[hf]==0.4.13' 'transformers>=4.57,<5' 'datasets<4.5' torch
```

Con transformers 5 la evaluación intenta descargar un kernel de activación y puede fallar, así que mantén la versión 4.

## Verificar el tokenizador y el examen

```bash
python tokenizer/spanislm-16k-baseline/verify.py
python evals/bpb_heldout/tools/verify_bpb_heldout.py
```

El primero debe imprimir `Tokenizador verificado` y el segundo `RESULTADO: ok`.

## Datos

El examen de BPB está en `evals/bpb_heldout/data/` y no necesita preparación. No se puede usar para entrenar.

Todavía no hay en este repositorio ni un corpus de entrenamiento ordenado ni el código que lo genera o entrena el baseline. No inventes esos comandos ni des una puntuación oficial.

## Evaluar un checkpoint

El checkpoint tiene que ser un modelo causal de Hugging Face guardado junto con el tokenizador oficial.

`prefix_token_id` es el token que precede a cada documento y debe ser el que el modelo vio en su entrenamiento. El baseline termina cada documento en `<eos>` y no usa `<bos>`, así que le corresponde `prefix_token_id=1`. Sin ese argumento lm-eval antepone `<bos>`.

```bash
lm_eval --model hf --model_args pretrained=RUTA_DEL_MODELO,prefix_token_id=1 \
  --tasks spanislm_bpb_heldout --include_path evals/bpb_heldout/tasks \
  --batch_size auto --output_path resultados/NOMBRE
python evals/bpb_heldout/tools/bpb_ponderado.py resultados/NOMBRE
```

Para probar que todo carga, añade `--limit 2` al primer comando y usa otra carpeta de salida. Una prueba parcial no es una puntuación y `bpb_ponderado.py` la rechaza.

lm-eval parte los documentos largos en ventanas sin solape del tamaño de `max_position_embeddings`.

## Qué se puede cambiar

Puedes cambiar la arquitectura, el tamaño y el entrenamiento (optimizador y schedule incluidos) dentro del presupuesto de FLOPs.

Permanecen fijos:

- El tokenizador.
- Los datos de entrenamiento y su orden.
- El examen, sus tareas y los pesos 0,4/0,2/0,2/0,2.
- El presupuesto y los checkpoints.

## Resultados

Guarda las salidas en `resultados/`, que Git ignora. Para compartir una ejecución, adjunta en tu pull request el JSON de lm-eval, la configuración y lo que pide el README.

No subas a Git credenciales, corpus completos ni checkpoints.
