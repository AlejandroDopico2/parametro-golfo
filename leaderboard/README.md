# Competición semanal de minigolfo

Cada semana se comparan propuestas de minigolfo con el mismo cómputo, los mismos datos y el mismo examen. La tabla está en [LEADERBOARD.md](LEADERBOARD.md). Lo que mejor funcione se combinará después para lanzar el golfo.

## Reglas

- La semana va de lunes a domingo y se numera como semana ISO (por ejemplo `2026-S53`). Cuenta la PR abierta antes del domingo a las 23:59, hora peninsular.
- Se aplican las [reglas del proyecto](../README.md#reglas), con 3 × 10¹⁷ FLOPs, el [dataset común](../README.md#datos) en su orden y el tokenizador oficial. El examen no se usa para entrenar ni para elegir datos.
- Cada envío va en su propia PR y solo añade su carpeta. No edites `LEADERBOARD.md`.
- Cada envío parte de una base (el baseline u otro envío ya fusionado) y dice qué cambia. Conviene un cambio por envío, porque así se sabe cuánto aporta cada uno.
- Los pesos se publican en Hugging Face, en safetensors y con una carpeta por checkpoint (`ck_010` … `ck_100`), y el código se enlaza a un commit concreto.
- Las PR se revisan y se fusionan a mano.

## Cómo enviar

1. Entrena y evalúa los cinco checkpoints, cada uno en su carpeta.

```bash
RUN=resultados/baseline/minigolfo/mi-idea-s101
python evals/bpb_heldout/tools/evaluar_ejecucion.py $RUN --salida resultados/eval-mi-idea
```

2. Crea la carpeta del envío.

```bash
python leaderboard/preparar_envio.py --nombre mi-idea --run $RUN --eval resultados/eval-mi-idea
```

3. Completa los campos `RELLENAR` de `envio.json` y compruébalo.

```bash
python leaderboard/generar.py --comprobar leaderboard/envios/SEMANA/mi-idea
```

4. Abre la PR con la [plantilla de envío](../.github/PULL_REQUEST_TEMPLATE/envio.md). En el navegador se carga añadiendo `?quick_pull=1&template=envio.md` a la URL de comparación de tu rama.

Si no usas `baseline/train.py`, no habrá `resumen.json` y esos campos se rellenan a mano. Las arquitecturas que no son un Transformer denso explican en `como_se_cuentan_los_flops` qué operaciones han contado.

## Para quien mantiene el proyecto

1. Revisa la PR. Debe tocar solo su carpeta.
2. Vuelve a evaluar sus pesos, porque los JSON del envío se pueden editar a mano. El script descarga el checkpoint final, lo evalúa con el tokenizador oficial y compara. Con `--todos` revisa los cinco.

```bash
python leaderboard/verificar.py leaderboard/envios/SEMANA/nombre
```

   Si el modelo trae código propio, el script se detiene. Léelo en la revisión declarada y repite con `--codigo-revisado`, sabiendo que se ejecuta en tu máquina sin aislamiento.

3. Si coincide, fusiona a mano.
4. Regenera la tabla con `python leaderboard/generar.py` y súbela.
5. Antes de dar por bueno el primer puesto de la semana, repite su entrenamiento. Si sale un resultado parecido, añade `"SEMANA/nombre"` a `verificados.json` y regenera la tabla.

`verificar.py` no comprueba con qué datos ni con cuánto cómputo se entrenó el modelo, que solo se ve leyendo el código y reentrenando.

El código de un envío es de terceros, así que léelo antes de ejecutarlo.
