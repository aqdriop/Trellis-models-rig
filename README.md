# TRELLIS + UniRig · personajes 3D para Colab · v0.5.0

Cuaderno de Google Colab para generar personajes con TRELLIS original, reproyectar texturas en Blender externo, riggear con UniRig y exportar GLB/FBX. Incluye un modo independiente para mejorar un GLB/FBX existente —también riggeado— sin cargar TRELLIS ni volver a generar geometría. No requiere APIs de pago ni abre un servidor público de Gradio. UniRig predice un esqueleto genérico; **no se afirma compatibilidad Roblox R15**.

## Resultado real que comunicó el usuario en Colab/Tesla T4

En una prueba real del flujo v0.4.0, el usuario reportó una unión externa en Blender con **37.407 triángulos, 25.979 vértices, 52 huesos y los 52 con influencia**, el **100 % de los vértices con pesos normalizados**, textura embebida de **2048 × 2048** y GLB/FBX reimportados y comprobados en Blender. También informó un `NameError: _tail` y que Blender rechazó otra exportación por 42 vértices sin pesos.

Estos son resultados de la ejecución del usuario, no una corrida reproducida en esta rama ni una promesa de obtener las mismas métricas con cualquier personaje. v0.5.0 agrega `_tail`, reparación local validada, límite de cuatro influencias y validación de pesos tras reimportar. La proyección fotográfica nueva requiere todavía revisión visual en Colab/T4 y Blender real.

## Sistema de textura v0.5.0

El control **TEXTURE_MODE** ofrece:

- **Original**: conserva la textura oficial de TRELLIS sin reproyección.
- **Híbrido**: proyecta la fotografía frontal sobre las superficies visibles y deja la textura TRELLIS en zonas no visibles. Blender ajusta una cámara ortográfica a la geometría y usa máscara de sujeto/alpha, orientación de superficie y z-buffer para reducir proyección sobre la espalda o superficies tapadas. Una máscara suave funde la foto con el color original.
- **Multivista**: lo mismo, con imágenes adicionales del mismo personaje. Para la celda independiente, usa nombres como `personaje__front.png`, `personaje__left.png`, `personaje__right.png` y `personaje__back.png`.

La resolución del bake híbrido/multivista se configura en **1024, 2048 o 4096 px**. Se proyecta sobre las UV existentes; el sistema no las genera ni las reordena. Blender interpreta la foto como sRGB y escribe la textura horneada con gestión de color para evitar doble gamma. La orientación frontal automática es una heurística basada en dimensiones y aspecto de silueta; se puede forzar `--front-axis` si el modelo usa otro convenio.

Cada ejecución guarda renders de comparación antes/después. La oclusión se evalúa con z-buffer renderizado en Blender. La máscara de sujeto automática aprovecha alpha o diferencia de fondo y funciona mejor con una foto nítida, frontal, de cuerpo/cara visible y fondo uniforme; no es un segmentador semántico. Los controles de exposición/saturación son ajustes neutros por defecto. La proyección conserva el color de la foto en la zona cubierta; no restaura píxeles de identidad que falten en la imagen o en la geometría.

`REPAIR_ISOLATED_DARK_SPECKS` es opt-in. Solo reemplaza puntos negros aislados de Base Color rodeados por vecinos claros; evita borrar áreas oscuras grandes, pelo, ropa, ojos y rasgos finos. Está desactivado por defecto.

### Mejorar un modelo existente

La celda 5 acepta un GLB o FBX y la imagen original, también para personajes ya riggeados. Proyecta el color sin regenerar malla y reimporta el archivo para revisar huesos, UV, imágenes y pesos. El modo `texture` instala solo Blender externo para CPU; no instala ni carga TRELLIS/UniRig, no usa CUDA y no consulta una GPU.

### Reparación de geometría opcional

Las opciones son independientes: cerrar pequeños agujeros según un límite de perímetro, recalcular normales, detectar degenerados y sombrear suave preservando aristas con cambios bruscos. El cierre de agujeros añade caras a UV existentes; no añade vértices ni rehace la malla. No se usan remesh, weld ni operaciones de colapso, para conservar separación de dedos y la topología original. Los agujeros grandes no se cierran automáticamente. Las opciones de detección no borran geometría.

## Rig automático y exportación

- El wrapper define `_tail` de forma segura para que un fallo de UniRig no se convierta en un `NameError` secundario.
- El merge alinea centros/dimensiones, verifica correspondencia espacial y transfiere pesos del FBX de UniRig a la malla original.
- Los vértices que no tengan influencia directa reciben interpolación solo de vecinos ponderados dentro de un radio espacial validado. La salida conserva como máximo cuatro influencias principales y las normaliza.
- Antes y después de exportar se reimporta y comprueba que no falten pesos, que sumen uno dentro de tolerancia y que no haya más de cuatro influencias. Se auditan también huesos, UV y texturas.
- El fallback no elimina GLB intermedios válidos ante un error de fase; registra estados y permite reanudar generación, texturizado, rig y export por separado.

El rig de UniRig sigue siendo genérico. El preset Roblox puede cambiar escala/reducción de exportación, pero **no** convierte la jerarquía a R15 ni certifica compatibilidad con Roblox Studio.

## Colab/T4 y persistencia

Colab gratuito/Tesla T4 es un objetivo de mejor esfuerzo para TRELLIS. El notebook no solicita GPU por defecto: selecciona T4/GPU en el tipo de runtime solo para TRELLIS o UniRig; la celda independiente de textura funciona en runtime CPU y Blender no carga TRELLIS, CUDA ni utiliza GPU. La T4 dispone de menos VRAM que los 16 GB publicados como mínimo para TRELLIS original y puede agotar memoria o finalizar interrumpida. La proyección y el bake se ejecutan en Blender CPU separado.

En Drive se pueden conservar pesos, cachés de modelos y resultados. Los entornos, operaciones de instalación y `uv` permanecen en disco local. En particular, `UV_CACHE_DIR=/content/uv-cache` evita errores de creación de locks sobre Google Drive/FUSE. Reiniciar Colab puede requerir preparar de nuevo Blender y los entornos temporales.

```bash
bash colab/setup_colab.sh --mode all      # TRELLIS + UniRig + Blender
bash colab/setup_colab.sh --mode trellis  # generación TRELLIS + Blender
bash colab/setup_colab.sh --mode unirig   # UniRig + Blender; sin TRELLIS
bash colab/setup_colab.sh --mode texture # solo Blender CPU; sin GPU/CUDA/TRELLIS/UniRig
```

Se mantiene Kaolin 0.17.0 en el entorno TRELLIS compatible con PyTorch 2.4.0/CUDA 12.1 y un Python aislado para UniRig. No se incorporan servicios por suscripción.

## ZIP, cuaderno y comprobaciones

- [Abrir el cuaderno v0.5.0 en Colab](https://colab.research.google.com/github/aqdriop/Trellis-models-rig/blob/v0.5.0/colab/TRELLIS_AutoRig_Colab.ipynb)
- [Descargar ZIP v0.5.0](https://github.com/aqdriop/Trellis-models-rig/raw/v0.5.0/portal/downloads/trellis-autorig-colab.zip)
- [Release v0.5.0](https://github.com/aqdriop/Trellis-models-rig/releases/tag/v0.5.0)

Los enlaces fijados a `v0.5.0` quedarán activos cuando se publique el tag/release. Para reconstruir y verificar el paquete:

```bash
python scripts/build_colab_zip.py
python scripts/build_colab_zip.py --check
python -m unittest discover -s tests -v
```

Los tests CPU/mocks comprueban parámetros, manifests, interpolación de pesos, opciones de cámara y manejo de fallos. No sustituyen una ejecución T4 ni la inspección visual real del bake. No se afirma compatibilidad R15 sin verificarla en Roblox Studio.

## Archivos clave

- `colab/TRELLIS_AutoRig_Colab.ipynb`: generación por fases, reproyección híbrida y celda independiente para GLB/FBX.
- `colab/setup_colab.sh`: instalación por modos, incluido Blender-only sin GPU.
- `scripts/generate_colab.py` / `scripts/finalize_colab.py`: generación, persistencia de imagen fuente, texturizado opcional y reanudación.
- `scripts/improve_textures.py`: orquestador Blender externo y packaging de resultados.
- `scripts/texture_project_blender.py`: cámaras, máscaras, z-buffer, bake CPU, reparación opcional y reimportación.
- `scripts/texture_projection.py`: reglas puras de modos, ejes, cámaras y validación de rutas.
- `scripts/rig_unirig.py`: runner UniRig, diagnósticos y fallback.
- `scripts/merge_unirig_blender.py` / `scripts/spatial_weights.py`: transferencia de pesos espaciales y validación.
- `scripts/export_fbx.py`: reparación/normalización de pesos y auditoría tras reimportar.
