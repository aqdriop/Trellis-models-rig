# TRELLIS + UniRig · generación 3D para Colab · v0.4.0

Cuaderno de Google Colab para generar GLB texturizados con el TRELLIS original de Microsoft, riggear con UniRig y exportar GLB/FBX mediante Blender. El flujo no necesita APIs de pago ni inicia un servidor público de Gradio. UniRig predice un esqueleto **genérico**; no se presenta como Roblox R15.

## Resultados reales comunicados por el usuario

Estos datos proceden de ejecuciones del usuario en Colab/Tesla T4. **No se han reproducido independientemente en esta rama** y no describen una validación de la implementación nueva:

- El perfil alto anterior generó un GLB de 13.292 triángulos antes de la simplificación y 2.492 después, con `simplify=0.99`. En TRELLIS ese valor elimina el 99 % de las caras y conserva aproximadamente el 1 %: la interpretación anterior del parámetro era incorrecta.
- Usar `--data_name raw_data.npz` permitió al usuario completar el skinning UniRig y exportar el FBX.
- El merge oficial terminó con código 139. Un merge externo en Blender, según el usuario, produjo un personaje con 52 huesos y todos los vértices ponderados.
- Otro proceso T4 generó el GLB y luego terminó con código `-9`, antes de completar rigging/exportación.

La suite local prueba el encaminamiento y los informes con mocks, no ejecuta una T4, checkpoints UniRig ni Blender real. Por tanto, el nuevo fallback espacial, las deformaciones, el detalle de cara/manos y la salida en Studio siguen pendientes de comprobación real.

## Cambios de v0.4.0

- Corrige la semántica de TRELLIS: `simplify` es la fracción de caras **eliminadas**. `0.00` conserva todas y `0.99` elimina casi todo. Los perfiles son Rápido (`0.75`), Equilibrado (`0.35`) y Alta calidad (`0.05`).
- Añade controles personalizados para 1–64 pasos, textura 512/1024/2048/4096 y simplificación 0–0.95. Alta calidad conserva aproximadamente el 95 % de las caras antes de otros filtros, pero no garantiza detalle artístico.
- La fase de skinning UniRig usa `--data_name raw_data.npz`, el archivo que se produce al extraer la malla desde el FBX del esqueleto.
- Si el merge oficial falla (incluido código 139) o el GLB no supera los chequeos estructurales, se intenta Blender externo. Importa el GLB original y el FBX riggeado, alinea escala/centros, valida correspondencia espacial antes de transferir hasta cuatro influencias cercanas, conserva la malla/UV/materiales/texturas originales, suaviza normales y reimporta el GLB para revisar el resultado. Si la correspondencia es insuficiente o quedan vértices sin influencia, falla de forma cerrada.
- La auditoría del GLB registra huesos con/sin influencia, vértices ponderados, UV, imágenes y texturas. El fallback añade probes mecánicos para articulaciones reconocibles como hombros, codos, rodillas y muñecas; un movimiento detectado **no** es una inspección visual ni certifica una deformación anatómica correcta. Si huesos de mano/dedos no reciben influencia directa, se muestra una advertencia.
- Separamos generación TRELLIS, rigging UniRig y exportación Blender en fases/procesos. Se guardan GLB intermedios y manifest para reanudar la fase pendiente; un proceso muerto a mitad de una inferencia no puede continuar desde el interior de esa inferencia.
- El FBX se reimporta y audita para comprobar armature/huesos, pesos, UV e imágenes cuando correspondan; sus texturas se copian/embeben con Blender.

### Cara y manos

Para favorecer el detalle existente, usa una imagen grande, nítida y bien iluminada donde la cara y las manos se vean sin quedar cortadas; el perfil Alta calidad reduce la simplificación global. El pipeline no detecta regiones de cara/manos, no ejecuta un restaurador facial y no puede inventar dedos o detalle ausente. La calidad de esas zonas depende de la imagen y de la geometría que TRELLIS genere.

## Google Colab, T4 y dependencias

Colab gratuito/Tesla T4 es un objetivo de mejor esfuerzo. La documentación del TRELLIS original publica 16 GB de VRAM como mínimo; una T4 con aproximadamente 14,56 GiB queda por debajo y puede sufrir OOM o terminar el proceso. El control de reintentos puede reducir pasos o textura. TRELLIS.2-4B requiere al menos 24 GB y no se selecciona para T4.

`colab/setup_colab.sh` ofrece:

```bash
bash colab/setup_colab.sh --mode all      # TRELLIS + UniRig + Blender
bash colab/setup_colab.sh --mode trellis  # TRELLIS + Blender
bash colab/setup_colab.sh --mode unirig   # UniRig + Blender; no instala ni importa TRELLIS
```

Se conservan Kaolin 0.17.0 dentro del entorno TRELLIS compatible con PyTorch 2.4.0/CUDA 12.1 y el Python aislado `/content/unirig-venv/bin/python` de UniRig. La ruta de ese symlink se mantiene sin resolver. No se incorporan servicios de pago.

La persistencia opcional en Drive guarda caché y resultados, no los procesos ni los entornos virtuales; una sesión nueva puede necesitar reinstalar/compilar dependencias. Revisa el ZIP/manifest antes de cerrar Colab.

## Rig, Roblox y límites de validación

- `*_trellis.glb`: resultado generado sin rig.
- `*_rigged.glb` / `*_rigged.fbx`: solo cuando las fases estructurales necesarias se completan.
- `*_static.fbx`: FBX sin armature si se desactiva Auto-Rigging o el rig no se completa.
- `manifest.json`: parámetros efectivos, estado por fase y métricas disponibles.

El perfil de exportación `roblox` puede escalar la altura y reducir polígonos del FBX, pero no cambia la jerarquía UniRig ni retargetea a R15. Deben comprobarse orientación, materiales, pesos y deformaciones manualmente en Roblox Studio. Ningún test de esta rama demuestra compatibilidad R15.

## Archivos principales

- `colab/TRELLIS_AutoRig_Colab.ipynb`: flujo por fases, perfiles, parámetros y reanudación.
- `colab/setup_colab.sh`: instalación compatible con T4 y modos `all`/`trellis`/`unirig`.
- `scripts/generate_colab.py`: generación y guardado de GLB intermedios.
- `scripts/finalize_colab.py`: rigging/exportación y reanudación a partir del manifest.
- `scripts/rig_unirig.py`: skinning UniRig, `raw_data.npz`, validación y elección de fallback.
- `scripts/merge_unirig_blender.py`: transferencia espacial de pesos en Blender externo.
- `scripts/spatial_weights.py`: validación geométrica e informes de influencia sin dependencia de Blender.
- `scripts/export_fbx.py`: exportación/reimportación y auditoría FBX.
- `scripts/rig_model_colab.py`: rigging independiente para GLB/FBX existentes, sin cargar TRELLIS.

Los checkpoints y repositorios de terceros se obtienen de sus fuentes; no se incluyen en el ZIP.

## ZIP, enlaces y pruebas

- [Abrir el cuaderno v0.4.0 en Colab](https://colab.research.google.com/github/aqdriop/Trellis-models-rig/blob/v0.4.0/colab/TRELLIS_AutoRig_Colab.ipynb)
- [Descargar ZIP v0.4.0](https://github.com/aqdriop/Trellis-models-rig/raw/v0.4.0/portal/downloads/trellis-autorig-colab.zip)
- [Release v0.4.0](https://github.com/aqdriop/Trellis-models-rig/releases/tag/v0.4.0)

Para reconstruir y verificar el paquete versionado:

```bash
python scripts/build_colab_zip.py
python scripts/build_colab_zip.py --check
```

Pruebas locales:

```bash
python -m unittest discover -s tests -v
```

Los tests CPU/mocks pueden verificar comandos, manifests y validaciones estructurales simuladas; no equivalen a una ejecución real en GPU, Blender, deformaciones visuales o Roblox Studio.
