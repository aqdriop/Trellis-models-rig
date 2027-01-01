# TRELLIS + UniRig · imagen a 3D para Colab · v0.3.0

Integración abierta en Python para generar modelos 3D texturizados desde imágenes, exportar GLB/FBX y predecir esqueleto/pesos de deformación con UniRig. El flujo de Colab funciona desde celdas, sin un servidor público Gradio. El ZIP incluye cuaderno, instalador, dependencias y scripts.

## Historial de pruebas y límites

- **Informe real de v0.2.0 aportado por el usuario:** Google Colab gratuito con Tesla T4 de 14,56 GiB generó un personaje humano texturizado y exportó GLB y FBX. UniRig falló porque se inició el intérprete base y no encontró `huggingface_hub`.
- **v0.3.0:** se corrige la instalación/verificación de Kaolin y la ruta del intérprete UniRig, se añade rigging independiente, persistencia opcional en Drive y perfiles. Estas nuevas rutas **no se han ejecutado realmente aquí en una T4**. Las pruebas CPU/simuladas no demuestran descarga de checkpoints, inferencia, texturas o exportación final.
- Microsoft publica 16 GB como mínimo para TRELLIS original; 14,56 GiB queda por debajo. El éxito que el usuario reportó en v0.2.0 no garantiza que v0.3.0 —ni una siguiente sesión— termine. TRELLIS.2-4B indica al menos 24 GB y no se selecciona para T4.

## Instalación y entornos

`colab/setup_colab.sh` fija PyTorch 2.4.0 + CUDA 12.1 y ofrece estos modos:

```bash
bash colab/setup_colab.sh --mode all      # TRELLIS + UniRig + Blender
bash colab/setup_colab.sh --mode trellis  # TRELLIS + Blender
bash colab/setup_colab.sh --mode unirig   # UniRig + Blender; no instala ni clona TRELLIS
```

- **Kaolin:** instala `kaolin==0.17.0` desde el índice de ruedas NVIDIA compatible con torch 2.4.0/cu121, usando `/content/trellis-venv/bin/python`. La comprobación importa Kaolin y registra `sys.executable` en ese mismo entorno.
- **UniRig:** conserva literalmente el path `/content/unirig-venv/bin/python`, sin resolver el enlace simbólico. Comprueba `sys.prefix`, `huggingface_hub` y el entorno antes de inferir; los subprocesos directos usan ese Python y los scripts oficiales lo encuentran primero en `PATH`. Las dependencias y checkpoints siguen siendo oficiales.
- **Rig independiente:** la celda 4 acepta GLB o FBX ya existentes. Si UniRig no está preparado, solicita solamente `--mode unirig`; no carga ni instala TRELLIS.

Los scripts de esqueleto, skinning y merge quedan cubiertos por pruebas simuladas. No se ha demostrado en v0.3.0 la descarga efectiva de checkpoints ni una inferencia real. Si UniRig falla, no se genera un rig geométrico de sustitución.

## Perfiles de calidad de generación

La celda 3 permite elegir:

| Perfil | Pasos iniciales | Textura | `simplify` inicial | Objetivo |
|---|---:|---:|---:|---|
| Rápido (`rapido`) | 8 | 512 px | 0,75 | Menos coste/VRAM |
| Equilibrado (`equilibrado`) | 12 | 1024 px | 0,95 | Punto de partida para videojuegos |
| Alta calidad (`alta_calidad`) | 16 | 2048 px | 0,99 | Más resolución y menos simplificación |

Si una fase agota memoria, el generador hace un reintento conservador y puede bajar pasos o textura a 512 px. Más resolución/pasos no inventan detalle facial que no esté en la entrada. **Alta calidad puede no caber en una T4** y no tiene garantía de completarse.

El suavizado opcional de normales en FBX cambia el sombreado, no las posiciones de los vértices; no añade subdivisión. El perfil Roblox sí aplica una reducción de polígonos configurable, que puede afectar detalles y debe revisarse.

## Persistencia opcional en Google Drive

En la celda 1 activa `PERSIST_TO_DRIVE` y autoriza el montaje de `MyDrive`. Se guardan en Drive:

- caché de Hugging Face (incluye los checkpoints UniRig descargados),
- caché de PyTorch y de ruedas/paquetes de `uv`,
- resultados generados y ZIP de salida.

Los entornos virtuales, el toolkit CUDA y los checkouts de código permanecen en el disco temporal de Colab. Por tanto Drive evita repetir algunas descargas y conserva resultados, pero **no mantiene el runtime ni elimina necesariamente reinstalación/recompilación** al empezar una sesión nueva.

## Roblox Studio: perfil y alcance

El perfil de exportación `roblox` configura un FBX con altura objetivo en unidades Blender (por defecto 5,5), reducción moderada de polígonos (por defecto conserva 90 %), ejes de exportación Y-up y empaquetado/copia de texturas cuando Blender las reconoce. Incluye la armature y los pesos que ya existan en el GLB de entrada.

UniRig produce un **esqueleto genérico**. El perfil no lo renombra ni retargetea a la jerarquía/nombres de un humanoide **R15**, y no se afirma que sea importable como personaje R15 directamente. La escala, materiales, jerarquía, pesos y deformación deben validarse manualmente en Roblox Studio. No se ha hecho esa prueba real.

## Salidas

- `*_trellis.glb`: resultado texturizado sin rig.
- `*_rigged.glb` y `*_rigged.fbx`: cuando UniRig completa esqueleto/skinning/merge y Blender exporta.
- `*_static.fbx`: exportación sin armature si se desactiva Auto-Rigging o falla UniRig.
- `manifest.json`: estado por modelo, perfil, textura final, GPU y archivos.

En el rigging independiente, un FBX puede depender de archivos laterales; sube también sus texturas. El runner crea enlaces temporales a esos recursos para que Blender pueda encontrarlos. Para GLB, la validación comprueba skin, joints, `JOINTS_0`/`WEIGHTS_0` y, si la entrada contiene texturas, que sigan existiendo texturas/imágenes en el resultado. Esto es una comprobación estructural, no una revisión visual de fidelidad.

## Archivos principales

- `colab/TRELLIS_AutoRig_Colab.ipynb`: celdas para generación y rigging independiente; conserva exactamente **Enable Auto-Rigging**.
- `colab/setup_colab.sh`: instalación en modos `all`, `trellis` o `unirig`; incluye Kaolin y verificaciones de entorno.
- `colab/requirements-colab.lock`, `colab/requirements-unirig.txt`: dependencias fijadas.
- `colab/compat/flash_attn/`: fallback MHA limitado sobre PyTorch SDPA para la T4.
- `colab/unirig_configs/`: configuraciones UniRig de bajo consumo.
- `scripts/generate_colab.py`: perfiles, generación por lotes, OOM, GLB/FBX y ZIP.
- `scripts/rig_unirig.py`: orquesta las fases oficiales de UniRig con entrada GLB/FBX.
- `scripts/rig_model_colab.py`: rigging independiente sin importar TRELLIS.
- `scripts/export_fbx.py`: Blender, texturas, normales y perfil Roblox.
- `rigging.py`: wrappers de UniRig y Blender; conserva el path del venv sin resolver symlinks.
- `app.py`: interfaz Gradio local opcional, no usada por el cuaderno.
- `scripts/build_colab_zip.py`: ZIP de proyecto reproducible.

Los pesos y checkouts externos no se redistribuyen; se descargan de las fuentes oficiales. No hay APIs de pago ni suscripciones en el flujo.

## Uso en Colab

1. Abre `colab/TRELLIS_AutoRig_Colab.ipynb` en un runtime con GPU.
2. Ejecuta la celda 1. La persistencia Drive es opcional.
3. En la celda 2 elige `all` para generar y riggear, o `unirig` para usar únicamente la celda 4 con modelos existentes.
4. Celda 3: sube imágenes, elige perfil y conserva o desmarca **Enable Auto-Rigging**. Celda 4: sube GLB/FBX existentes y descarga sus variantes riggeadas.
5. Revisa los estados del manifest y descarga el ZIP. En modo Roblox comprueba la salida en Studio; el perfil no certifica R15.

Rutas típicas: `/content/Trellis-models-rig`, `/content/TRELLIS`, `/content/unirig-venv` y `/content/trellis-venv`. Los logs de setup están en `/content/setup_logs`; los intermedios de UniRig fallido en `/content/trellis-rig-work`.

## Uso local opcional

`app.py` sigue siendo una interfaz Gradio local opcional para un entorno compatible. Para UniRig configura `UNIRIG_ROOT` y `UNIRIG_PYTHON` apuntando al checkout y al Python del venv. No se promete compatibilidad con AMD/CPU.

```python
from rigging import auto_rig_glb, export_fbx

auto_rig_glb("modelo.glb", "modelo_rigged.glb")
export_fbx("modelo_rigged.glb", "modelo_rigged.fbx", profile="roblox", smooth_normals=True)
```

## ZIP, versión y pruebas

La fuente del ZIP es `portal/downloads/trellis-autorig-colab.zip`. Tras actualizar fuentes:

```bash
python scripts/build_colab_zip.py
python scripts/build_colab_zip.py --check
```

La versión está en `scripts/build_colab_zip.py`; el notebook usa la misma `REPO_REF`. La URL de Colab y la descarga se fijan al tag `v0.3.0` del manifiesto.

Pruebas locales:

```bash
python -m unittest discover -s tests -v
```

Las nuevas pruebas cubren Kaolin/target virtualenv, conservación lexical del intérprete UniRig, modo independiente, perfiles, opciones de exportación y estructura del notebook mediante mocks. No sustituyen una ejecución real de GPU, descarga de checkpoints, Blender ni Roblox Studio.
