# TRELLIS + UniRig · imagen a 3D para Colab

Proyecto de integración abierto en Python para generar modelos 3D texturizados desde imágenes, con exportación GLB/FBX y opción de predicción de esqueleto y pesos de skinning mediante UniRig. El flujo prioritario está en el cuaderno de Colab y ejecuta instalación, generación, empaquetado y descarga desde celdas normales; **no inicia un servidor público Gradio**.

## Elección del modelo y límites de VRAM

- **TRELLIS.2-4B no es una opción razonable para Tesla T4**: Microsoft publica un requisito de al menos 24 GB de VRAM.
- **El cuaderno usa el TRELLIS original oficial** y sus pesos oficiales. Su documentación publica un mínimo de 16 GB. Una T4 que informa 15 GiB queda por debajo del mínimo: el flujo avisa, reduce pasos y simplifica exportación si hay OOM, pero no se afirma que vaya a terminar en Colab gratuito.
- El instalador detecta GPU, memoria y compute capability; rechaza GPUs con menos de 8 GiB y arquitecturas Blackwell no cubiertas por el stack fijado. La inferencia intenta una recuperación limitada de memoria y deja los errores en el registro.
- La limpieza de fondo y el recorte usan el preprocesado del pipeline oficial de TRELLIS. El texturizado usa su exportación multi-vista y un tamaño configurable; no se incluye un restaurador facial dedicado ni se garantiza identidad fotográfica.

## Qué genera

Para cada imagen procesada, el cuaderno crea una carpeta de resultados y un ZIP descargable:

- `*_trellis.glb`: GLB texturizado sin rig, si la generación tuvo éxito.
- `*_rigged.glb` y `*_rigged.fbx`: únicamente si UniRig produjo un esqueleto y pesos y el merge creó un GLB verificable.
- `*_static.fbx`: FBX sin esqueleto cuando no se solicita rig o UniRig no termina.
- `manifest.json`: estado por imagen, GPU detectada y archivos presentes.

El FBX se importa y exporta mediante Blender en modo headless; el script intenta copiar e incrustar imágenes. La importación final depende también de las particularidades del material/texturas del modelo y del software de destino. Si falla el rig, se conserva el GLB sin rig: no se sustituye silenciosamente por un rig geométrico aproximado.

## UniRig: integración experimental

El código de UniRig se clona desde su repositorio oficial en un commit fijado; sus checkpoints se solicitan en tiempo de ejecución mediante el helper oficial de descarga de `VAST-AI/UniRig`. No se copian pesos al proyecto ni al ZIP. El flujo usa dos entornos Python separados (TRELLIS 3.10 y UniRig 3.11), PyTorch/CUDA fijados y configuraciones T4 que sustituyen FlashAttention por SDPA de PyTorch, preservando las proyecciones MHA necesarias para cargar los checkpoints.

**Límite importante:** se inspeccionaron el código, los scripts oficiales y las configuraciones, pero no se completó una inferencia de punta a punta ni se verificaron los checkpoints en una sesión real de Colab/T4. La página/model card consultada y los resultados del repositorio difieren respecto al checkpoint de skinning. Por eso el instalador no declara la integración validada; el rigging muestra errores explícitos y conserva la salida sin rig cuando un checkpoint o fase falla.

## Archivos principales

- `colab/TRELLIS_AutoRig_Colab.ipynb`: flujo de tres celdas; la casilla se llama exactamente **Enable Auto-Rigging**.
- `colab/setup_colab.sh`: prepara CUDA, dos entornos Python, extensiones, código oficial y Blender; es reutilizable dentro de la misma sesión.
- `colab/requirements-colab.in` y `colab/requirements-colab.lock`: dependencias bloqueadas para TRELLIS.
- `colab/requirements-unirig.txt`: dependencias Python de inferencia UniRig; `flash_attn` se omite por la incompatibilidad con T4.
- `colab/compat/flash_attn/modules/mha.py`: subconjunto de `MHA` sobre PyTorch SDPA para las llamadas de UniRig; no implementa la API general de FlashAttention.
- `colab/unirig_configs/`: configuraciones de UniRig con bajo consumo y Flash desactivado.
- `scripts/generate_colab.py`: generación por lotes, exportación, control OOM y archivo ZIP.
- `scripts/rig_unirig.py`: orquestación de los scripts oficiales de predicción y merge de UniRig.
- `scripts/export_fbx.py`: exportación FBX con Blender.
- `scripts/auto_rig_glb.py`: CLI compatible que delega en UniRig; no genera una armature geométrica.
- `rigging.py`: wrappers Python para rigging y exportación.
- `app.py`: interfaz Gradio opcional para uso local; no forma parte del flujo de Colab.
- `scripts/build_colab_zip.py`: empaquetador reproducible que incluye notebook, instalador, dependencias, app y scripts.

El ZIP y sus dependencias no contienen pesos ni el código clonado de TRELLIS/UniRig. El cuaderno obtiene el repositorio de integración desde Git y el instalador obtiene proyectos y pesos de sus fuentes oficiales.

## Uso en Colab

1. Abre `colab/TRELLIS_AutoRig_Colab.ipynb` en Colab y elige **Entorno de ejecución → Cambiar tipo de entorno de ejecución → GPU**.
2. Ejecuta las celdas 1 y 2 en orden. El checkout del proyecto queda en `/content/Trellis-models-rig`; TRELLIS, en `/content/TRELLIS`.
3. En la celda 3, activa o desactiva **Enable Auto-Rigging**, sube una o varias imágenes y espera el proceso.
4. Descarga el ZIP de resultados que el cuaderno presenta. Para procesar más imágenes en la misma sesión, vuelve a ejecutar solo la celda 3.

Una nueva sesión de Colab requiere reinstalar. Los resultados y checkpoints cacheados se borran al cerrar o reiniciar el runtime; descarga el ZIP antes de salir. Si ocurre un OOM, reduce resolución/textura, libera o reinicia el runtime y vuelve a intentarlo. No se afirma que una sesión T4 gratuita pueda completar la generación.

## Uso local opcional

`app.py` conserva una interfaz Gradio local para quien ya tenga un checkout y entorno TRELLIS compatible. No se inicia desde el cuaderno de Colab. Para exportar FBX se necesita Blender; para activar la predicción UniRig deben configurarse `UNIRIG_ROOT` y `UNIRIG_PYTHON` apuntando al checkout y entorno UniRig. Este repositorio no proporciona una ruta de inferencia para GPU AMD/CPU ni afirma que el equipo local del usuario pueda ejecutar TRELLIS.

```bash
python -m pip install -r requirements.txt
TRELLIS_ROOT=/ruta/a/TRELLIS python app.py
```

El wrapper Python puede usarse sin la interfaz:

```python
from rigging import auto_rig_glb, export_fbx

auto_rig_glb("modelo.glb", "modelo_rigged.glb")
export_fbx("modelo_rigged.glb", "modelo_rigged.fbx")
```

## ZIP del portal y pruebas

El ZIP descargable del portal se conserva en `portal/downloads/trellis-autorig-colab.zip`. Para regenerarlo junto con el manifiesto tras cambiar las fuentes:

```bash
python scripts/build_colab_zip.py
python scripts/build_colab_zip.py --check
```

La versión de paquete está en `scripts/build_colab_zip.py`; el cuaderno debe usar el mismo `REPO_REF`. La etiqueta de GitHub solo será navegable cuando se publique la release correspondiente.

Pruebas locales, sin GPU, red, Blender ni Colab real:

```bash
python -m unittest discover -s tests -v
```

Estas pruebas validan estructura, scripts, helpers, configuración y empaquetado simulado; **no sustituyen una prueba end-to-end en Colab/T4 ni validan artefactos en Blender/Roblox Studio**.
