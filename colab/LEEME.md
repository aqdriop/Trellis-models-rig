# Guía de Colab v0.5.0 · TRELLIS + Blender CPU + UniRig

## Resultados reales que comunicó el usuario

En Colab con Tesla T4 y Blender, el usuario reportó para el flujo de unión anterior: **37.407 triángulos, 25.979 vértices, 52 huesos (52/52 con influencia), el 100 % de vértices con pesos normalizados, textura de 2048 × 2048 embebida**, y GLB/FBX reimportados y comprobados en Blender. También reportó un `NameError: _tail` y una exportación rechazada por 42 vértices sin pesos.

Son resultados de la prueba del usuario, no una reproducción ejecutada por esta rama ni garantía para otros modelos. v0.5.0 añade `_tail`, interpolación local limitada y validación normalizada de hasta cuatro influencias antes/después de exportar. La proyección de fotografías y su resultado facial no se han podido validar visualmente aquí; revisa los previews que genera el notebook.

## Requisitos y T4

Abre `TRELLIS_AutoRig_Colab.ipynb`. El notebook no solicita una GPU por defecto: para TRELLIS/UniRig selecciona manualmente una T4/GPU en Runtime → Change runtime type. La celda 5 de textura es CPU-only y puede ejecutarse con runtime CPU. TRELLIS original documenta 16 GB de VRAM como mínimo; la Tesla T4 de Colab queda por debajo y la ejecución es best-effort. Puede agotar VRAM/RAM o ser interrumpida. Las fases guardadas permiten continuar sin repetir fases completas ya válidas.

No se necesitan APIs de pago, suscripciones ni Gradio público. La celda de texturizado independiente y el bake Blender son CPU-only: no cargan TRELLIS, UniRig ni CUDA.

## Drive y `uv`

En la celda 1 activa `PERSIST_TO_DRIVE` si quieres conservar resultados, modelos/cachés y pesos descargados en Drive. Los directorios de instalación, entornos virtuales y Blender permanecen en `/content`.

Google Drive/FUSE puede rechazar locks del cache de `uv`. Esta versión fija permanentemente `UV_CACHE_DIR=/content/uv-cache` en disco local; los resultados y pesos pueden seguir en Drive. No muevas `UV_CACHE_DIR` a Drive. Al reiniciar el runtime, las rutas locales pueden requerir reinstalación.

## Instalación por modo

La celda 2 y `colab/setup_colab.sh` ofrecen:

- `all`: TRELLIS, UniRig y Blender.
- `trellis`: TRELLIS y Blender.
- `unirig`: UniRig y Blender para modelos existentes, sin instalar TRELLIS.
- `texture`: **solo Blender**. No requiere `nvidia-smi`, no comprueba GPU y no instala CUDA, TRELLIS o UniRig.

La ruta de texturizado se puede usar en CPU. Descarga Blender 4.5 fijado por el instalador y conserva registros en `/content/setup_logs`.

## Celda 3: generación, textura y reanudación

Sube PNG/JPG/WEBP. Cada foto genera un modelo independiente; la imagen fuente se conserva en el directorio de resultados para la fase de texturizado y posterior reanudación. La celda permite **Original** (textura TRELLIS) o **Híbrido** (proyección Blender CPU). La resolución de la textura proyectada se elige entre **1024, 2048 y 4096 px**. Para multivista o para usar un GLB/FBX existente, utiliza la celda 5.

TRELLIS genera primero un GLB intermedio y guarda su manifest. Luego se ejecutan texturizado, UniRig y exportación en procesos/fases separados. Si una fase falla, se conserva el GLB anterior, se registra el error y se puede reanudar.

| Perfil TRELLIS | Pasos | Textura inicial | `simplify` (caras eliminadas) |
|---|---:|---:|---:|
| Rápido | 8 | 512 px | 0,75 |
| Equilibrado | 12 | 1024 px | 0,35 |
| Alta calidad | 16 | 2048 px | 0,05 |

Un valor bajo de `simplify` conserva más geometría. La resolución de proyección híbrida es independiente de la resolución TRELLIS inicial. La T4 puede no disponer de memoria suficiente para todas las combinaciones.

Activa `RESUME_LAST_RUN` y vuelve a subir las mismas imágenes. Deja `RUN_ID` vacío para usar `last_run_id.txt` o proporciona un ID anterior. Se reutilizan GLB completos solo cuando coinciden hash y firma de generación. Un proceso muerto en mitad de inferencia TRELLIS debe repetir esa inferencia; un proceso muerto durante una fase posterior puede reusar los intermedios persistidos.

### Cómo funciona Híbrido

Blender externo importa el GLB, sin volver a cargar TRELLIS; usa Cycles en CPU para producir z-buffer y hornear el color sobre la parametrización UV existente. Ajusta una cámara ortográfica a dimensiones/aspecto de la silueta, aplica una máscara derivada de alpha o fondo, dirección de normales y profundidad. Esto limita la foto a superficies visibles y deja la textura TRELLIS bajo las zonas no proyectadas, con una transición suave.

El eje frontal automático es una heurística. Si la geometría usa una orientación no esperada, prueba `FRONT_AXIS` (`+X`, `-X`, `+Y`, `-Y`). La segmentación no es semántica: fondo liso/alpha, iluminación pareja, cara frontal clara y encuadre similar al modelo mejoran el ajuste. Se guardan `*_before.png`, `*_after.png` y `*_comparison.png` para comparar el resultado.

Para multivista, sube una foto frontal y las vistas opcionales del mismo personaje, con etiquetas `__front`, `__left`, `__right`, `__back`. Cada vista se alinea al mismo modelo, tiene máscara de sujeto y oclusión propia. No se inventan vistas no proporcionadas.

La conversión de color usa el espacio sRGB de la imagen al muestrear y hornear. Exposición y saturación tienen valores neutros por defecto. La opción **Repair isolated dark specks** está desactivada inicialmente; solo cambia puntos negros aislados rodeados por píxeles claros en Base Color, no áreas oscuras conectadas. Inspecciona el preview antes de usarla con ojos/pelo/detalles pequeños.

## Celda 4: rigging existente sin TRELLIS

Sube uno o más modelos GLB/FBX y sus sidecars de textura si el FBX los necesita. El modo `unirig` no instala TRELLIS. Para mejorar textura de un personaje ya riggeado, utiliza la celda 5; esa función no ejecuta UniRig ni regenera geometría.

## Celda 5: texturizar GLB/FBX existente y reparar geometría

Sube **exactamente un GLB o FBX** y su foto original. Los tres modos son:

- `original`: copia el archivo tal cual si no se eligen reparaciones;
- `hybrid`: una imagen frontal;
- `multiview`: frente y opcionalmente vistas `left/right/back` con sufijos de archivo documentados arriba.

La salida conserva el tipo GLB/FBX, la armature/los nombres de huesos y las UV. La función hornea sobre Base Color; no vuelve a generar geometría. Se reimporta la salida y se comprueban pesos (ningún vértice vacío, normalizados a uno, máximo cuatro), huesos, UV y texturas. Si la entrada tiene rig válido con 42 vértices vacíos locales, intenta interpolarlos con vecinos ponderados cercanos y aborta si están fuera del radio validado.

Las opciones geométricas son independientes:

- **Close small holes**: cierra solo ciclos de borde no-manifold con perímetro bajo el límite indicado; no añade vértices. Es opt-in y puede afectar aperturas pequeñas; revisa el resultado.
- **Repair normals**: recalcula orientación consistente de caras.
- **Detect degenerate geometry**: informa aristas/caras degeneradas, no las elimina.
- **Smooth normals**: modifica sombreado y preserva aristas de ángulo pronunciado; no suaviza ni desplaza vértices.
- **Repair isolated dark specks**: corrección muy conservadora y opcional en Base Color.

No se hace weld, voxel remesh ni colapso de bordes, para no unir dedos separados. El cierre de agujeros preserva caras y UV existentes tanto como permite el material; revisa preview y el informe, ya que un agujero no tiene por definición UV de cara y una geometría con topología/UV atípica puede requerir corrección manual. Si una validación falla, el archivo fuente permanece intacto y el ZIP conserva el diagnóstico y los intermedios escritos.

## Rig automático y exportación

La fase de skinning usa `--data_name raw_data.npz`. Si falla el merge oficial o la salida no valida, Blender externo alinea centros/dimensiones, comprueba correspondencia espacial y transfiere pesos de FBX UniRig a la malla original. Las asignaciones se reducen a las cuatro influencias más fuertes y se normalizan. Si un vértice queda vacío, se usa interpolación local únicamente con vecinos ponderados dentro de radio; si el radio/correspondencia no pasa, se cancela la exportación en vez de inventar pesos lejanos.

La reimportación GLB/FBX comprueba huesos, UV/texturas, porcentaje de vértices ponderados, suma de pesos y límite de influencias. El informe puede avisar de huesos de dedos sin influencia. Los probes de articulaciones son comprobaciones mecánicas, no sustituyen una pose animada ni revisión artística.

UniRig predice un esqueleto **genérico**. Ni la transferencia espacial ni el preset Roblox certifican R15 o compatibilidad con Studio; eso requiere comprobación manual.

## Artefactos

- `*_trellis.glb`: salida original de TRELLIS, siempre conservada.
- `*_hybrid.glb` / `*_multiview.glb`: versión reproyectada cuando Blender pasa validación.
- `*_rigged.glb` / `*_rigged.fbx`: rig y exportación cuando pasan las fases respectivas.
- `*_static.fbx`: salida sin armature cuando el rig no se solicita o falla.
- `manifest.json`, summaries, logs y previews: parámetros, estados, hash, UV/huesos/pesos y comparación visual.

## Validación

Los tests locales CPU/mocks cubren cámara/opciones, límites de interpolación, manifiestos, reanudación, manejo de fallos y modos de instalación. No prueban una T4 real, la calidad facial/identidad, Blender real, animación en Roblox Studio ni R15. Los resultados reales de T4 descritos al inicio son del usuario; no se presentan como ejecución reproducida en esta rama.
