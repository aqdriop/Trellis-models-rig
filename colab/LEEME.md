# Guía de Colab v0.4.0 · TRELLIS + UniRig

## Antes de ejecutar

Abre `TRELLIS_AutoRig_Colab.ipynb` en Google Colab y selecciona una GPU NVIDIA. El flujo usa TRELLIS original: Microsoft documenta 16 GB de VRAM como mínimo y una Tesla T4 gratuita de aproximadamente 14,56 GiB queda por debajo. Puede funcionar, pero es best-effort y puede sufrir OOM o terminar con el proceso interrumpido. TRELLIS.2-4B requiere 24 GB y no forma parte de esta ruta.

No hace falta API de pago, suscripción ni servidor público Gradio. La interfaz Gradio del repositorio es solo para uso local opcional.

## Qué se observó en T4 (datos reportados, no reproducidos aquí)

El usuario comunicó que una configuración anterior generó 13.292 triángulos antes y 2.492 después con `simplify=0.99`; en TRELLIS eso significa eliminar el 99 % y conservar aproximadamente 1 %. También reportó que `--data_name raw_data.npz` permitió completar el skinning/exportación FBX, que un merge externo de Blender produjo 52 huesos con todos los vértices ponderados y que otro proceso terminó con `-9` tras generar el GLB.

Estos resultados no son una validación de v0.4.0. El nuevo fallback Blender y las comprobaciones añadidas no se ejecutaron aquí en una T4 ni con Blender real. Los tests locales usan datos sintéticos/mocks.

## Persistir caché y resultados en Drive

En la celda 1 activa `PERSIST_TO_DRIVE` y autoriza el montaje. `DRIVE_FOLDER` elige la carpeta; se crean `cache/` y `results/`. Los caches de Hugging Face, PyTorch y `uv`, incluidos checkpoints UniRig cuando se descarguen, se dirigen bajo `cache/`.

Drive conserva archivos, no el proceso ni los entornos. `/content/trellis-venv`, `/content/unirig-venv`, Blender y los checkouts pueden requerir preparación al empezar otra sesión. Sin Drive, los resultados quedan en `/content` y se borran al reiniciar el runtime.

## Instalar el modo adecuado

La celda 2 ofrece:

- `all`: TRELLIS, UniRig y Blender.
- `trellis`: generación TRELLIS y Blender, sin UniRig.
- `unirig`: solo UniRig y Blender para riggear GLB/FBX existentes; no clona ni instala TRELLIS.

Kaolin 0.17.0 se instala en el Python aislado de TRELLIS desde el índice NVIDIA compatible con PyTorch 2.4.0/CUDA 12.1 y se verifica importándolo en ese mismo entorno. UniRig usa `/content/unirig-venv/bin/python`; el wrapper conserva esa ruta del symlink sin aplicar `.resolve()` y pasa `UNIRIG_PYTHON`, `VIRTUAL_ENV` y `PATH` a los subprocesses.

La primera instalación puede tardar por dependencias, compilación CUDA y Blender. Revisa `/content/setup_logs/` si falla.

## Celda 3: generación, rig y exportación por fases

Sube PNG, JPG o WEBP. Puedes mantener **Enable Auto-Rigging** para pedir UniRig o desactivarlo para exportar solo el GLB y un FBX estático. El cuaderno primero genera el GLB en un proceso TRELLIS; después, otro proceso ejecuta UniRig y un proceso Blender independiente exporta/valida. Los intermedios se guardan junto al manifest.

| Perfil | Pasos | Textura inicial | `simplify` (caras eliminadas) |
|---|---:|---:|---:|
| Rápido (`rapido`) | 8 | 512 px | 0,75 |
| Equilibrado (`equilibrado`) | 12 | 1024 px | 0,35 |
| Alta calidad (`alta_calidad`) | 16 | 2048 px | 0,05 |

`0.00` no elimina caras; `0.99` elimina el 99 %. Un valor menor deja más geometría. Se puede activar `CUSTOMIZE_PROFILE` y definir pasos 1–64, textura 512/1024/2048/4096 y eliminación 0–0,95. Alta calidad conserva aproximadamente 95 % de las caras antes de otros filtros y aumenta textura/pasos; no garantiza que la T4 tenga memoria suficiente.

Para favorecer cara y manos, usa una entrada clara y grande donde estén visibles, sin recortes. La simplificación baja conserva más detalle global, pero el pipeline no detecta regiones de cara/manos ni restaura facciones: no puede producir detalle o dedos que no estén en la imagen/geometría.

Si TRELLIS agota memoria, los reintentos son limitados y pueden reducir pasos o reexportar textura a 512 px. El manifest registra la resolución utilizada. Si el proceso se interrumpe en mitad de una inferencia, esa inferencia se vuelve a ejecutar; los GLB ya completados se pueden reutilizar.

### Reanudar

Activa `RESUME_LAST_RUN` y vuelve a subir las mismas imágenes. Deja `RUN_ID` vacío para usar `last_run_id.txt` o pega un ID anterior. Se reutilizan GLB completos cuyo hash de entrada, parámetros y semilla coincidan; las fases de rig/export se recuperan desde los artefactos validados que dejó el manifest.

## Fallback UniRig/Blender y exportación

La fase de skinning pasa `--data_name raw_data.npz`, según el resultado T4 reportado por el usuario. Si el merge oficial falla —incluido código 139— o su GLB no pasa los chequeos estructurales, se intenta un Blender externo. Ese fallback:

1. importa el GLB original texturizado y el FBX de skinning UniRig;
2. alinea escala y centros;
3. comprueba distancias/cobertura espacial antes de transferir pesos, y se cancela si la correspondencia no es suficiente;
4. conserva la malla original, UV, materiales e imágenes, transfiere hasta cuatro influencias cercanas y suaviza normales;
5. exporta GLB y lo reimporta para revisar armature, pesos, UV e imágenes.

Después `export_fbx.py` crea el FBX con texturas copiadas/embebidas y lo reimporta para auditar huesos, vértices ponderados, UV e imágenes. Los probes de hombros, codos, rodillas y muñecas son chequeos mecánicos de pose por nombres reconocibles, no evaluación visual. Si la malla o el skinning no permiten influencia en dedos, el manifest muestra una advertencia; no se garantiza animación individual.

UniRig genera un **esqueleto genérico**. El preset Roblox puede ajustar la exportación, pero no retargetea ni certifica una jerarquía R15. La compatibilidad y deformación final requieren revisión manual, incluida Roblox Studio.

## Resultados

- `*_trellis.glb`: modelo texturizado sin rig.
- `*_rigged.glb`: malla original unida al esqueleto UniRig cuando la fase pasa validación.
- `*_rigged.fbx`: exportación FBX validada cuando rig y export terminan.
- `*_static.fbx`: exportación sin armature si el rig no se solicita o falla.
- `manifest.json`, `*.rig_summary.json`, logs/intermedios: estado por fase, métricas estructurales, método de merge, causa del fallback y probes disponibles.

Para modelos GLB/FBX existentes, la celda 4 usa el modo `unirig`, sin cargar TRELLIS. En FBX con texturas externas, súbelas junto al modelo y conserva rutas/carpetas cuando sea posible.

## Estado de validación

Los tests de CPU/mocks cubren perfiles, semilla/reanudación, comandos de `raw_data.npz`, fallos simulados del merge, umbrales y validaciones de formato. **No** prueban una inferencia T4, la descarga real de checkpoints, el fallback en Blender, deformaciones visuales ni Roblox Studio. Los resultados T4 anteriores son reportes del usuario y se mantienen claramente separados de esas pruebas.
