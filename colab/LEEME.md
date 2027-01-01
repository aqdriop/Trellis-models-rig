# Guía de Colab v0.3.0 · TRELLIS + UniRig

## Antes de ejecutar

Abre `TRELLIS_AutoRig_Colab.ipynb` en Google Colab y asigna una GPU NVIDIA. El paquete usa el TRELLIS original. Microsoft publica 16 GB de VRAM como mínimo y una Tesla T4 gratuita de 14,56 GiB queda por debajo; aunque el usuario reportó una generación T4 exitosa con v0.2.0, cualquier nueva sesión puede sufrir OOM. TRELLIS.2-4B, que publica 24 GB como mínimo, no es el modelo seleccionado.

No hace falta API de pago, suscripción ni servidor público Gradio. La interfaz Gradio se conserva solo para uso local opcional.

## Persistir cache y resultados en Drive

En la celda 1 activa `PERSIST_TO_DRIVE` y pulsa Autorizar cuando Colab lo pida. Puedes cambiar `DRIVE_FOLDER`. Se monta `MyDrive/Trellis-models-rig` (o la carpeta escogida) y se crean `cache/` y `results/`.

Los caches de Hugging Face, PyTorch y `uv`, incluidos checkpoints solicitados por UniRig, se redirigen bajo `cache/`. Generaciones y archivos ZIP permanecen bajo `results/`. Sin Drive, se usan rutas temporales bajo `/content` y se borran al reiniciar el runtime.

Drive no conserva el proceso ni los entornos virtuales; `/content/trellis-venv`, `/content/unirig-venv`, Blender y los checkouts vuelven a requerir preparación al iniciar una sesión nueva. La caché puede reducir descargas, pero guarda varios GB y puede llenarse.

## Instalar el modo adecuado

La celda 2 instala por defecto `all`:

- `all`: TRELLIS, UniRig y Blender.
- `trellis`: solo generación TRELLIS y Blender.
- `unirig`: solo UniRig y Blender; no clona, instala ni importa TRELLIS.

Kaolin 0.17.0 se instala dentro del Python de TRELLIS desde `https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-2.4.0_cu121.html`; el instalador verifica la importación con `/content/trellis-venv/bin/python`. UniRig usa `/content/unirig-venv/bin/python`. Esta es la ruta del symlink intencional: el wrapper no la sigue con `.resolve()`. Sus subprocesses reciben `UNIRIG_PYTHON`, `VIRTUAL_ENV` y el `PATH` del venv.

La primera preparación descarga dependencias, compila extensiones CUDA e instala Blender; puede tardar mucho. Los mensajes y errores se escriben también en `/content/setup_logs/`.

## Celda 3: generación desde imágenes

Sube PNG, JPG o WEBP. Mantén la casilla **Enable Auto-Rigging** para solicitar UniRig; si el rig falla, se conserva el GLB TRELLIS o FBX estático, sin inventar una armature. Desactívala si solo quieres generación/exportación.

| Perfil | Pasos | Resolución de textura inicial | Simplificación inicial |
|---|---:|---:|---:|
| Rápido (`rapido`) | 8 | 512 px | 0,75 |
| Equilibrado (`equilibrado`) | 12 | 1024 px | 0,95 |
| Alta calidad (`alta_calidad`) | 16 | 2048 px | 0,99 |

Equilibrado es un punto de partida para juegos, no una garantía de rendimiento o calidad. Alta calidad eleva pasos y resolución y conserva más geometría; puede agotar la memoria T4 y no realiza un restaurado o redibujo facial dedicado. El reintento de OOM es limitado, y puede reducir pasos o resolución a 512 px. Revisa el manifest para saber lo que se usó realmente.

El perfil `roblox` configura el FBX, reduce polígonos según el ratio elegido (0,9 por defecto) y escala a la altura indicada (5,5 unidades Blender por defecto). La opción `SMOOTH_NORMALS` afecta solo normales de sombreado: no altera las coordenadas de vértices. No repara geometría ni mejora facciones.

## Celda 4: rigging independiente

Carga GLB/FBX ya modelados y selecciona `standard` o `roblox`. Esta celda comprueba el Python 3.11 de UniRig, CUDA, `huggingface_hub`, el checkout y Blender. Si no están disponibles, ejecuta `setup_colab.sh --mode unirig` y **no instala TRELLIS**.

Para FBX, añade en la misma carga sus imágenes externas (mantén carpetas relativas cuando Colab las preserve). El runner stages los sidecars y los verifica en la exportación. Para GLB con skin/texturas, el control estructural comprueba skin, joints, pesos y que no desaparezca la textura; no sustituye inspección visual. UniRig puede descargar checkpoints oficiales al cache de HF. No declares una inferencia validada hasta ejecutar de verdad descarga, skeleton, skinning/merge y export en la sesión.

UniRig produce un **esqueleto genérico**. El preset Roblox no reordena huesos ni retargetea a R15. Debes comprobar escala, orientación, materiales, pesos y deformación dentro de Roblox Studio; no se garantiza compatibilidad R15.

## Diagnóstico / estado de validación

El setup incluye preflight de entornos, import de Kaolin, `huggingface_hub`, GPU y componentes disponibles. Las pruebas unitarias verifican estas decisiones con entornos simulados. En esta entrega no se ha ejecutado aquí una T4, ni Blender real, ni descarga de checkpoints UniRig, ni la integración Roblox. Un test verde no prueba esos componentes.

Descarga cada ZIP antes de cerrar Colab. Si una fase CUDA falla por OOM, prueba el perfil Rápido, baja la resolución de entrada o reinicia el runtime. Si UniRig falla, conserva la salida no riggeada y adjunta el log de `/content/setup_logs/` junto con el manifest al reportar el fallo.
