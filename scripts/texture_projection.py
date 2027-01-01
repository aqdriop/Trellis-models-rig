"""Reglas puras para configurar la proyección de fotos sobre UV existentes.

El trabajo de escena/render se ejecuta en ``texture_project_blender.py``. Este
módulo no importa Blender, CUDA, Pillow ni NumPy y permite probar las decisiones
geométricas desde el Python de Colab/CI.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable

VALID_MODES = {"original", "hybrid", "multiview"}
VALID_RESOLUTIONS = {1024, 2048, 4096}
VALID_AXES = {"+X", "-X", "+Y", "-Y", "+Z", "-Z"}
VALID_VIEWS = {"front", "left", "right", "back"}
_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
_MODEL_SUFFIXES = {".glb", ".fbx"}


def axis_vector(axis: str) -> tuple[float, float, float]:
    """Convierte ``+X``/``-Y`` en vector unitario de coordenadas de mundo."""
    value = str(axis).strip().upper()
    if value not in VALID_AXES:
        raise ValueError(f"Eje no válido: {axis!r}; usa +X, -X, +Y, -Y, +Z o -Z.")
    index = "XYZ".index(value[1])
    vector = [0.0, 0.0, 0.0]
    vector[index] = 1.0 if value[0] == "+" else -1.0
    return tuple(vector)


def choose_up_axis(extents: Iterable[float]) -> str:
    """Elige el eje vertical por mayor dimensión; en empate prefiere Z, Y, X."""
    values = tuple(float(value) for value in extents)
    if len(values) != 3 or any(not math.isfinite(value) or value <= 0 for value in values):
        raise ValueError("extents debe contener tres dimensiones positivas y finitas.")
    order = (2, 1, 0)
    index = max(order, key=lambda axis: values[axis])
    return "+" + "XYZ"[index]


def choose_front_axis(
    extents: Iterable[float],
    *,
    image_aspect: float | None = None,
    up_axis: str | None = None,
    requested: str = "auto",
) -> str:
    """Escoge uno de los dos ejes horizontales cuya silueta encaja con la foto.

    El signo positivo es el desempate determinista; el usuario puede forzar un eje
    con ``requested`` si el modelo tiene otro convenio de orientación. ``image_aspect``
    es el ancho/alto de la silueta detectada, no necesariamente el de la imagen entera.
    """
    values = tuple(float(value) for value in extents)
    if len(values) != 3 or any(not math.isfinite(value) or value <= 0 for value in values):
        raise ValueError("extents debe contener tres dimensiones positivas y finitas.")
    vertical = str(up_axis or choose_up_axis(values)).strip().upper()
    if vertical not in VALID_AXES or vertical[1] not in "XYZ":
        raise ValueError("up_axis debe ser uno de los ejes +X, -X, +Y, -Y, +Z o -Z.")
    vertical_index = "XYZ".index(vertical[1])
    if requested != "auto":
        front = str(requested).strip().upper()
        axis_vector(front)
        if "XYZ".index(front[1]) == vertical_index:
            raise ValueError("El eje frontal no puede coincidir con el eje vertical.")
        return front
    horizontal = [index for index in range(3) if index != vertical_index]
    if image_aspect is not None:
        image_aspect = float(image_aspect)
        if not math.isfinite(image_aspect) or image_aspect <= 0:
            raise ValueError("image_aspect debe ser positivo y finito.")
        best = min(
            horizontal,
            key=lambda index: abs(math.log((values[index] / values[vertical_index]) / image_aspect)),
        )
    else:
        # Con una foto frontal ancha, el eje ancho del cuerpo suele ser el frontal.
        best = max(horizontal, key=lambda index: values[index])
    return "+" + "XYZ"[best]


def projection_frame(
    *,
    projected_width: float,
    projected_height: float,
    image_width: int,
    image_height: int,
    foreground_bbox: tuple[float, float, float, float] | None = None,
) -> dict[str, float]:
    """Calcula escala uniforme y centro para ajustar el modelo al sujeto de la foto.

    ``foreground_bbox`` usa coordenadas normalizadas top-left (x0, y0, x1, y1).
    La textura original solo cubre el sujeto visible y el resto de sus UV se conserva.
    """
    width = float(projected_width)
    height = float(projected_height)
    if not all(math.isfinite(value) and value > 0 for value in (width, height)):
        raise ValueError("Las dimensiones proyectadas deben ser positivas y finitas.")
    if int(image_width) < 1 or int(image_height) < 1:
        raise ValueError("image_width e image_height deben ser positivos.")
    if foreground_bbox is None:
        x0, y0, x1, y1 = 0.0, 0.0, 1.0, 1.0
    else:
        if len(foreground_bbox) != 4:
            raise ValueError("foreground_bbox debe ser (x0, y0, x1, y1).")
        x0, y0, x1, y1 = (float(value) for value in foreground_bbox)
        if not all(math.isfinite(value) for value in (x0, y0, x1, y1)):
            raise ValueError("foreground_bbox contiene valores no finitos.")
        if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
            raise ValueError("foreground_bbox debe quedar dentro de [0, 1] y tener área positiva.")
    foreground_width = x1 - x0
    foreground_height = y1 - y0
    units_per_pixel = max(
        width / (foreground_width * int(image_width)),
        height / (foreground_height * int(image_height)),
    )
    return {
        "world_units_per_pixel": units_per_pixel,
        "view_width": units_per_pixel * int(image_width),
        "view_height": units_per_pixel * int(image_height),
        "center_u": (x0 + x1) * 0.5,
        "center_v": 1.0 - (y0 + y1) * 0.5,
        "foreground_width": foreground_width,
        "foreground_height": foreground_height,
    }


def validate_texture_options(
    *,
    mode: str,
    resolution: int,
    model_path: str | Path,
    image_paths: Iterable[str | Path] = (),
) -> tuple[Path, list[Path]]:
    """Valida rutas/modo/resolución antes de lanzar Blender externo."""
    mode = str(mode).strip().lower()
    if mode not in VALID_MODES:
        raise ValueError("mode debe ser original, hybrid o multiview.")
    if int(resolution) not in VALID_RESOLUTIONS:
        raise ValueError("resolution debe ser 1024, 2048 o 4096.")
    model = Path(model_path).expanduser().resolve()
    if not model.is_file() or model.suffix.lower() not in _MODEL_SUFFIXES:
        raise ValueError(f"El modelo debe ser un GLB/FBX existente: {model}")
    images = [Path(value).expanduser().resolve() for value in image_paths]
    if mode == "original" and images:
        raise ValueError("El modo original no acepta imágenes de proyección.")
    if mode == "hybrid" and len(images) != 1:
        raise ValueError("El modo hybrid requiere exactamente una imagen frontal.")
    if mode == "multiview" and not images:
        raise ValueError("El modo multiview requiere al menos una imagen frontal.")
    for image in images:
        if not image.is_file() or image.suffix.lower() not in _IMAGE_SUFFIXES:
            raise ValueError(f"La vista debe ser una imagen existente PNG/JPG/WEBP/BMP: {image}")
    return model, images


def classify_view_filename(path: str | Path) -> str | None:
    """Lee etiquetas opcionales ``personaje__front.png``, ``personaje__left.png``, etc."""
    stem = Path(path).stem.lower()
    for separator in ("__", "-"):
        if separator in stem:
            suffix = stem.rsplit(separator, 1)[-1]
            if suffix in VALID_VIEWS:
                return suffix
    return None
