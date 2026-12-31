# Guía del paquete de TRELLIS y UniRig para Colab

Este ZIP contiene las fuentes necesarias para ejecutar el cuaderno: notebook, instalador, requisitos, app opcional, wrappers Python, scripts de generación/rigging/FBX y configuraciones T4. **No es solo el cuaderno y esta guía.** Los pesos no se redistribuyen; se descargan de Microsoft TRELLIS y VAST-AI/UniRig durante el uso.

## Inicio rápido

1. Abre `TRELLIS_AutoRig_Colab.ipynb` en Google Colab.
2. Selecciona un runtime con GPU NVIDIA.
3. Ejecuta las celdas 1 y 2 una vez. El repositorio se clona en `/content/Trellis-models-rig`, y el código oficial TRELLIS en `/content/TRELLIS`.
4. En la celda 3 marca o desmarca **Enable Auto-Rigging**, sube una o varias imágenes y descarga el ZIP final.
5. Para procesar otra tanda durante la misma sesión, repite solo la celda 3: no reinstala paquetes.

El cuaderno usa procesos locales dentro de Colab y descarga los archivos con `google.colab.files`. **No lanza Gradio, un túnel ni un servidor público.** `app.py` se incluye como interfaz Gradio opcional para uso local y no es necesario para el flujo del cuaderno.

## Elección del modelo

- TRELLIS.2-4B requiere oficialmente al menos 24 GB de VRAM; se descarta para una Tesla T4.
- TRELLIS original publica un mínimo de 16 GB. Una T4 suele informar unos 15 GiB, por lo que queda por debajo del requisito; la generación se intenta en modo conservador pero no está garantizada.
- UniRig se ejecuta en un entorno separado. Se desactivan los kernels Flash no compatibles con T4 y se usa SDPA de PyTorch. Los checkpoints se descargan bajo demanda con el helper oficial de UniRig.

No se ha completado una prueba end-to-end en Colab/T4, ni se ha confirmado desde esta sesión la disponibilidad de ambos checkpoints. Si falta el checkpoint de skinning o una dependencia CUDA, se conserva el GLB sin rig y se muestran los registros. No se crea un esqueleto aproximado como fallback.

## Contenido del ZIP

- `TRELLIS_AutoRig_Colab.ipynb`, `LEEME.md`, `README.md`
- `colab/setup_colab.sh`, `colab/requirements-colab.in`, `colab/requirements-colab.lock`, `colab/requirements-unirig.txt`
- `colab/compat/flash_attn/` (fallback limitado de `MHA` sobre PyTorch SDPA para UniRig; no es FlashAttention general)
- `colab/unirig_configs/` (configuraciones ajustadas para el runtime T4)
- `app.py`, `rigging.py`, `requirements.txt`
- `scripts/generate_colab.py`, `scripts/rig_unirig.py`, `scripts/export_fbx.py`, `scripts/auto_rig_glb.py`, `scripts/build_colab_zip.py`

## Resultados

- `*_trellis.glb`: malla texturizada sin rig.
- `*_rigged.glb` y `*_rigged.fbx`: solo cuando UniRig predice y combina correctamente esqueleto y pesos.
- `*_static.fbx`: sin esqueleto si se desactiva Auto-Rigging o si UniRig falla.
- `manifest.json`: estado de cada entrada y archivos verificados.

El GLB conserva el material texturizado de TRELLIS. El exportador FBX de Blender intenta empaquetar imágenes, aunque la compatibilidad de texturas depende del material y del importador de destino. No se promete compatibilidad validada con Roblox Studio; comprueba el rig, escala, ejes, jerarquía y materiales en Blender antes de publicarlo.

## Rutas y registros

- Proyecto de integración: `/content/Trellis-models-rig`
- Código TRELLIS: `/content/TRELLIS`
- Logs de instalación: `/content/setup_logs`
- Resultados: `/content/trellis-results`
- Intermedios/logs UniRig de una ejecución fallida: `/content/trellis-rig-work`

La memoria y los discos de Colab son temporales. Guarda el ZIP descargado fuera de la sesión. Consulta `README.md` para detalles técnicos y pruebas locales.
