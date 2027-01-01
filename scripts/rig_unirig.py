#!/usr/bin/env python3
"""Riggea un GLB con el código y checkpoints oficiales de UniRig.

Este orquestador llama a las fases oficiales (preparación/extracción, predicción de
esqueleto, skinning y merge). En T4 usa las configuraciones SDPA incluidas en este
proyecto; no genera una armature geométrica de respaldo si UniRig falla.
"""

from __future__ import annotations

import argparse
import base64
import binascii
import json
from collections import deque
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Iterable, Iterator, Optional
from urllib.parse import unquote, unquote_to_bytes, urlsplit

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.spatial_weights import bone_influence_report
CONFIG_SOURCE = PROJECT_ROOT / "colab" / "unirig_configs"
COMPAT_DIR = PROJECT_ROOT / "colab" / "compat"
CONFIG_FILES = {
    "data_t4.yaml": "configs/data/trellis_colab_t4_data.yaml",
    "model_t4_ar.yaml": "configs/model/trellis_colab_t4_ar.yaml",
    "model_t4_skin.yaml": "configs/model/trellis_colab_t4_skin.yaml",
    "task_t4_skeleton.yaml": "configs/task/trellis_colab_t4_skeleton.yaml",
    "task_t4_skin.yaml": "configs/task/trellis_colab_t4_skin.yaml",
}


class UniRigRunError(RuntimeError):
    """Error accionable de preparación o inferencia de UniRig."""


def _absolute_preserving_symlinks(path: str | Path) -> Path:
    """Normaliza `..` sin seguir el enlace de Python de un entorno virtual."""
    return Path(os.path.abspath(os.path.expandvars(os.path.expanduser(str(path)))))


def _read_glb_parts(path: str | Path) -> tuple[dict, bytes]:
    source = Path(path)
    try:
        with source.open("rb") as handle:
            header = handle.read(12)
            if len(header) != 12:
                raise UniRigRunError("GLB truncado: falta la cabecera.")
            magic, version, declared_length = struct.unpack("<4sII", header)
            if magic != b"glTF" or version != 2:
                raise UniRigRunError("La salida no es un GLB 2.0 válido.")
            if declared_length != source.stat().st_size or declared_length < 20:
                raise UniRigRunError("La longitud declarada del GLB no coincide con el archivo.")
            document = None
            binary = b""
            position = 12
            while position < declared_length:
                chunk_header = handle.read(8)
                if len(chunk_header) != 8:
                    raise UniRigRunError("GLB truncado: falta una cabecera de chunk.")
                chunk_length, chunk_type = struct.unpack("<I4s", chunk_header)
                position += 8
                if chunk_length > declared_length - position:
                    raise UniRigRunError("Un chunk GLB excede la longitud declarada.")
                payload = handle.read(chunk_length)
                if len(payload) != chunk_length:
                    raise UniRigRunError("GLB truncado: un chunk está incompleto.")
                position += chunk_length
                if chunk_type == b"JSON" and document is None:
                    document = json.loads(payload.decode("utf-8").rstrip(" "))
                elif chunk_type == b"BIN\x00":
                    binary = payload
            if not isinstance(document, dict):
                raise UniRigRunError("El GLB no contiene un chunk JSON glTF válido.")
            return document, binary
    except UniRigRunError:
        raise
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, struct.error) as exc:
        raise UniRigRunError(f"No se pudo leer el GLB: {exc}") from exc


def _read_glb_document(path: str | Path) -> dict:
    return _read_glb_parts(path)[0]


def _uri_bytes(model_path: Path, uri: str) -> bytes | None:
    parsed = urlsplit(uri)
    if parsed.scheme == "data":
        try:
            header, payload = uri.split(",", 1)
            return base64.b64decode(payload, validate=True) if ";base64" in header else unquote_to_bytes(payload)
        except (ValueError, binascii.Error):
            return None
    if parsed.scheme:
        return None
    candidate = model_path.parent / unquote(parsed.path)
    try:
        return candidate.read_bytes() if candidate.is_file() else None
    except OSError:
        return None


def _buffer_bytes(model_path: Path, document: dict, binary: bytes, buffer_index: int) -> bytes | None:
    buffers = document.get("buffers") or []
    if not isinstance(buffer_index, int) or not 0 <= buffer_index < len(buffers):
        return None
    buffer = buffers[buffer_index]
    if not isinstance(buffer, dict):
        return None
    uri = buffer.get("uri")
    if isinstance(uri, str):
        return _uri_bytes(model_path, uri)
    return binary if buffer_index == 0 and binary else None


def _iter_accessor_rows(model_path: Path, document: dict, binary: bytes, index: int) -> Iterator[tuple[int | float, ...]]:
    accessors = document.get("accessors") or []
    views = document.get("bufferViews") or []
    if not isinstance(index, int) or not 0 <= index < len(accessors):
        raise UniRigRunError(f"El GLB referencia un accessor inválido: {index!r}.")
    accessor = accessors[index]
    if not isinstance(accessor, dict) or "sparse" in accessor:
        raise UniRigRunError("El GLB usa un accessor de skinning mal formado o sparse no soportado.")
    view_index = accessor.get("bufferView")
    if not isinstance(view_index, int) or not 0 <= view_index < len(views):
        raise UniRigRunError("El accessor de skinning no referencia un bufferView válido.")
    view = views[view_index]
    data = _buffer_bytes(model_path, document, binary, view.get("buffer", 0))
    if data is None:
        raise UniRigRunError("No se pudo leer el buffer binario de joints/weights del GLB.")
    component_types = {5121: ("B", 1), 5123: ("H", 2), 5125: ("I", 4), 5126: ("f", 4)}
    component = component_types.get(accessor.get("componentType"))
    widths = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}
    width = widths.get(accessor.get("type"))
    count = accessor.get("count")
    if component is None or width is None or not isinstance(count, int) or count < 0:
        raise UniRigRunError("El accessor de skinning tiene formato o tamaño no admitido.")
    fmt, component_size = component
    element_size = component_size * width
    stride = view.get("byteStride", element_size)
    start = int(view.get("byteOffset", 0)) + int(accessor.get("byteOffset", 0))
    if not isinstance(stride, int) or stride < element_size or start < 0:
        raise UniRigRunError("El bufferView de skinning tiene offsets/stride inválidos.")
    if count and start + (count - 1) * stride + element_size > len(data):
        raise UniRigRunError("El accessor de skinning excede los datos del buffer GLB.")
    pattern = "<" + fmt * width
    for row in range(count):
        yield struct.unpack_from(pattern, data, start + row * stride)


def _iter_texture_indices(value) -> Iterator[int]:
    if isinstance(value, dict):
        for key, child in value.items():
            if str(key).lower().endswith("texture") and isinstance(child, dict):
                index = child.get("index")
                if isinstance(index, int) and not isinstance(index, bool):
                    yield index
            yield from _iter_texture_indices(child)
    elif isinstance(value, list):
        for child in value:
            yield from _iter_texture_indices(child)


def _image_has_payload(model_path: Path, document: dict, binary: bytes, image: dict) -> bool:
    uri = image.get("uri")
    if isinstance(uri, str):
        payload = _uri_bytes(model_path, uri)
        return bool(payload)
    view_index = image.get("bufferView")
    views = document.get("bufferViews") or []
    if not isinstance(view_index, int) or not 0 <= view_index < len(views):
        return False
    view = views[view_index]
    if not isinstance(view, dict):
        return False
    data = _buffer_bytes(model_path, document, binary, view.get("buffer", 0))
    start = int(view.get("byteOffset", 0))
    length = int(view.get("byteLength", 0))
    return data is not None and start >= 0 and length > 0 and start + length <= len(data)


def _source_has_textures(path: Path) -> bool:
    if path.suffix.lower() == ".glb":
        try:
            document, binary = _read_glb_parts(path)
        except UniRigRunError:
            return False  # UniRig reportará el formato real al importar el modelo.
        images = document.get("images") or []
        return any(isinstance(image, dict) and _image_has_payload(path, document, binary, image) for image in images)
    texture_suffixes = {".png", ".jpg", ".jpeg", ".tga", ".bmp", ".webp", ".tif", ".tiff"}
    try:
        return any(item.is_file() and item.suffix.lower() in texture_suffixes for item in path.parent.rglob("*"))
    except OSError:
        return False


def _inspect_rigged_glb(
    path: str | Path,
    *,
    require_texture: bool = False,
    require_uv: bool | None = None,
) -> tuple[dict, dict]:
    model_path = Path(path)
    document, binary = _read_glb_parts(model_path)
    require_uv = require_texture if require_uv is None else bool(require_uv)
    skins = document.get("skins") or []
    meshes = document.get("meshes") or []
    nodes = document.get("nodes") or []
    if not all(isinstance(value, list) for value in (skins, meshes, nodes)):
        raise UniRigRunError("El GLB contiene arrays glTF mal formados para nodes/meshes/skins.")
    if not skins or not meshes:
        raise UniRigRunError("El GLB de salida no declara un skin o una malla glTF.")

    images = document.get("images") or []
    textures = document.get("textures") or []
    materials = document.get("materials") or []
    if not all(isinstance(value, list) for value in (images, textures, materials)):
        raise UniRigRunError("El GLB contiene arrays glTF mal formados para imágenes/texturas/materiales.")
    valid_images = {
        index for index, image in enumerate(images)
        if isinstance(image, dict) and _image_has_payload(model_path, document, binary, image)
    }
    valid_texture_indices = set()
    for texture_index, texture in enumerate(textures):
        if not isinstance(texture, dict):
            continue
        source_index = texture.get("source")
        if source_index is None:
            extensions = texture.get("extensions") or {}
            basisu = extensions.get("KHR_texture_basisu", {}) if isinstance(extensions, dict) else {}
            source_index = basisu.get("source") if isinstance(basisu, dict) else None
        if isinstance(source_index, int) and not isinstance(source_index, bool) and source_index in valid_images:
            valid_texture_indices.add(texture_index)
    used_materials = set()
    for mesh in meshes:
        primitives = mesh.get("primitives") or [] if isinstance(mesh, dict) else []
        for primitive in primitives:
            material_index = primitive.get("material") if isinstance(primitive, dict) else None
            if material_index is None:
                continue
            if not isinstance(material_index, int) or isinstance(material_index, bool) or not 0 <= material_index < len(materials):
                raise UniRigRunError("Una primitiva glTF referencia un material inválido.")
            used_materials.add(material_index)
    textured_materials = {
        material_index
        for material_index in used_materials
        if isinstance(materials[material_index], dict)
        and any(index in valid_texture_indices for index in _iter_texture_indices(materials[material_index]))
    }
    if require_texture and not textured_materials:
        raise UniRigRunError("La entrada tenía texturas, pero el GLB riggeado no conserva un material que use una imagen/textura válida.")

    valid_skins = {
        index: skin for index, skin in enumerate(skins)
        if isinstance(skin, dict)
        and isinstance(skin.get("joints"), list)
        and skin["joints"]
        and all(isinstance(joint, int) and 0 <= joint < len(nodes) for joint in skin["joints"])
    }
    if not valid_skins:
        raise UniRigRunError("El GLB no contiene skins con joints válidos.")

    skinned_primitives = 0
    uv_primitives = 0
    vertex_count = 0
    weighted_vertex_count = 0
    zero_weight_vertex_count = 0
    all_bone_nodes: set[int] = set()
    weighted_bone_nodes: set[int] = set()
    accessors = document.get("accessors") or []
    for node in nodes:
        if not isinstance(node, dict) or node.get("skin") not in valid_skins:
            continue
        mesh_index = node.get("mesh")
        if not isinstance(mesh_index, int) or not 0 <= mesh_index < len(meshes):
            continue
        skin_joints = valid_skins[node["skin"]]["joints"]
        all_bone_nodes.update(skin_joints)
        mesh = meshes[mesh_index]
        primitives = mesh.get("primitives") or [] if isinstance(mesh, dict) else []
        for primitive in primitives:
            attrs = primitive.get("attributes") if isinstance(primitive, dict) else None
            if not isinstance(attrs, dict):
                continue
            pos_index = attrs.get("POSITION")
            joint_sets = [(attrs.get("JOINTS_0"), attrs.get("WEIGHTS_0")), (attrs.get("JOINTS_1"), attrs.get("WEIGHTS_1"))]
            joint_sets = [(joint, weight) for joint, weight in joint_sets if joint is not None or weight is not None]
            if not joint_sets or any(joint is None or weight is None for joint, weight in joint_sets):
                raise UniRigRunError("El GLB riggeado no declara pares completos JOINTS_0/WEIGHTS_0 o JOINTS_n/WEIGHTS_n.")
            if not isinstance(pos_index, int) or not 0 <= pos_index < len(accessors):
                raise UniRigRunError("La malla riggeada no referencia un accessor POSITION válido.")
            expected_count = accessors[pos_index].get("count")
            if not isinstance(expected_count, int) or expected_count < 1:
                raise UniRigRunError("La malla riggeada tiene cero vértices o un accessor POSITION inválido.")
            joint_iterators = []
            weight_iterators = []
            weight_normalization = []
            for joint_index, weight_index in joint_sets:
                if not isinstance(joint_index, int) or not isinstance(weight_index, int):
                    raise UniRigRunError("JOINTS_n/WEIGHTS_n deben apuntar a accessors válidos.")
                if not (0 <= joint_index < len(accessors) and 0 <= weight_index < len(accessors)):
                    raise UniRigRunError("JOINTS_n/WEIGHTS_n apuntan fuera de la lista de accessors.")
                joint_accessor = accessors[joint_index]
                weight_accessor = accessors[weight_index]
                if not isinstance(joint_accessor, dict) or not isinstance(weight_accessor, dict):
                    raise UniRigRunError("Los accessors JOINTS_n/WEIGHTS_n tienen formato inválido.")
                if joint_accessor.get("count") != expected_count or weight_accessor.get("count") != expected_count:
                    raise UniRigRunError("Los accessors JOINTS/WEIGHTS no coinciden con el número de vértices.")
                if joint_accessor.get("type") != "VEC4" or weight_accessor.get("type") != "VEC4":
                    raise UniRigRunError("JOINTS_n y WEIGHTS_n deben usar accessors VEC4.")
                joint_component = joint_accessor.get("componentType")
                if joint_component not in {5121, 5123} or joint_accessor.get("normalized", False):
                    raise UniRigRunError("JOINTS_n debe usar enteros unsigned byte/short sin normalizar.")
                weight_component = weight_accessor.get("componentType")
                if weight_component not in {5121, 5123, 5126}:
                    raise UniRigRunError("WEIGHTS_n debe usar float o unsigned byte/short normalizados.")
                if weight_component in {5121, 5123} and not weight_accessor.get("normalized", False):
                    raise UniRigRunError("Los WEIGHTS_n enteros deben declararse normalizados en glTF.")
                joint_iterators.append(_iter_accessor_rows(model_path, document, binary, joint_index))
                weight_iterators.append(_iter_accessor_rows(model_path, document, binary, weight_index))
                divisor = {5121: 255.0, 5123: 65535.0}.get(weight_component, 1.0)
                weight_normalization.append(divisor if weight_accessor.get("normalized", False) else 1.0)
            uv_index = attrs.get("TEXCOORD_0")
            if uv_index is not None:
                if not isinstance(uv_index, int) or not 0 <= uv_index < len(accessors) or accessors[uv_index].get("count") != expected_count:
                    raise UniRigRunError("TEXCOORD_0 no coincide con el número de vértices.")
                uv_primitives += 1
            elif require_uv:
                raise UniRigRunError("El GLB tenía texturas, pero la malla riggeada no conserva TEXCOORD_0/UV.")
            for vertex_index in range(expected_count):
                total = 0.0
                for joint_rows, weight_rows, divisor in zip(joint_iterators, weight_iterators, weight_normalization):
                    joint_values = next(joint_rows)
                    weight_values = next(weight_rows)
                    if len(joint_values) != len(weight_values):
                        raise UniRigRunError("Los vectores JOINTS_n/WEIGHTS_n tienen anchos incompatibles.")
                    for joint_value, weight_value in zip(joint_values, weight_values):
                        weight = float(weight_value) / divisor
                        joint_local = int(joint_value)
                        if not 0 <= joint_local < len(skin_joints) or not math.isfinite(weight) or weight < 0:
                            raise UniRigRunError("El GLB contiene índices de hueso o pesos inválidos.")
                        if weight > 0:
                            weighted_bone_nodes.add(skin_joints[joint_local])
                            total += weight
                if total > 1e-8:
                    if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=0.05):
                        raise UniRigRunError(f"El vértice {vertex_index} tiene pesos que suman {total:.6g}, fuera de tolerancia.")
                    weighted_vertex_count += 1
                else:
                    zero_weight_vertex_count += 1
            vertex_count += expected_count
            skinned_primitives += 1
    if skinned_primitives == 0:
        raise UniRigRunError("El GLB no tiene una malla enlazada a un skin con JOINTS_0/WEIGHTS_0 válidos.")
    if zero_weight_vertex_count:
        raise UniRigRunError(f"El GLB riggeado tiene {zero_weight_vertex_count} vértices sin influencia de huesos.")

    all_names = [str(nodes[index].get("name", f"joint_{index}")) for index in sorted(all_bone_nodes)]
    weighted_names = [str(nodes[index].get("name", f"joint_{index}")) for index in sorted(weighted_bone_nodes)]
    influence = bone_influence_report(all_names, weighted_names)
    summary = {
        "bone_count": len(all_names),
        "weighted_bone_count": len(influence["weighted_bones"]),
        "weighted_bones": influence["weighted_bones"],
        "unweighted_bones": influence["unweighted_bones"],
        "unweighted_hand_or_digit_bones": influence["unweighted_hand_or_digit_bones"],
        "vertex_count": vertex_count,
        "weighted_vertex_count": weighted_vertex_count,
        "zero_weight_vertex_count": zero_weight_vertex_count,
        "uv_primitive_count": uv_primitives,
        "material_count": len(materials),
        "textured_material_count": len(textured_materials),
        "texture_count": len(valid_texture_indices),
        "image_count": len(valid_images),
        "all_vertices_weighted": zero_weight_vertex_count == 0,
    }
    if influence["unweighted_hand_or_digit_bones"]:
        summary["hand_warning"] = "Hay huesos de mano/dedos sin influencia directa; no se puede garantizar animación individual de esos dedos."
    return document, summary


def validate_rigged_glb(
    path: str | Path,
    *,
    require_texture: bool = False,
    require_uv: bool | None = None,
) -> dict:
    """Valida bones, JOINTS/WEIGHTS por vértice y UV/textura cuando se requieren."""
    return _inspect_rigged_glb(path, require_texture=require_texture, require_uv=require_uv)[0]


def summarize_rigged_glb(path: str | Path, *, require_texture: bool = False) -> dict:
    """Devuelve recuentos estructurales comprobados del GLB riggeado."""
    return _inspect_rigged_glb(path, require_texture=require_texture)[1]


def _tail(path: str | Path, lines: int = 40) -> str:
    """Lee las últimas líneas de un log sin fallar al informar otro error.

    Esta función siempre existe en el runner: si el log no se pudo crear o
    desapareció al limpiar un job, el error original sigue siendo visible.
    """
    try:
        with Path(path).open("r", encoding="utf-8", errors="replace") as handle:
            return "".join(deque(handle, maxlen=max(1, int(lines)))).rstrip()
    except (OSError, TypeError, ValueError):
        return ""


def _stream_command(command: Iterable[str], *, cwd: Path, env: dict[str, str], log_path: Path) -> None:
    command = [str(part) for part in command]
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print("\n[UniRig] $ " + " ".join(command), flush=True)
    start = time.time()
    try:
        with log_path.open("w", encoding="utf-8", errors="replace") as log:
            process = subprocess.Popen(
                command,
                cwd=str(cwd),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                errors="replace",
                bufsize=1,
                start_new_session=(os.name == "posix"),
            )
            assert process.stdout is not None
            try:
                for line in process.stdout:
                    log.write(line)
                    log.flush()
                    print(line, end="", flush=True)
                code = process.wait()
            except BaseException:
                if process.poll() is None:
                    if os.name == "posix":
                        import signal

                        try:
                            os.killpg(process.pid, signal.SIGTERM)
                            process.wait(timeout=10)
                        except Exception:
                            try:
                                os.killpg(process.pid, signal.SIGKILL)
                            except Exception:
                                pass
                    else:
                        process.terminate()
                raise
    except OSError as exc:
        raise UniRigRunError(f"No se pudo iniciar el comando de UniRig: {exc}") from exc
    if code != 0:
        details = _tail(log_path)
        suffix = f"\nÚltimas líneas del registro ({log_path}):\n{details}" if details else ""
        lowered = details.lower()
        if "out of memory" in lowered or "cuda oom" in lowered:
            raise UniRigRunError(
                "UniRig agotó la VRAM de la GPU. El GLB sin rig sigue disponible; "
                "prueba con una malla de menor complejidad o vuelve a ejecutar en una GPU con más memoria."
                + suffix
            )
        raise UniRigRunError(f"UniRig terminó con código {code}.{suffix}")
    print(f"[UniRig] Fase completada en {time.time() - start:.1f} s.", flush=True)


def _install_configs(unirig_root: Path) -> None:
    for source_name, destination_name in CONFIG_FILES.items():
        source = CONFIG_SOURCE / source_name
        if not source.is_file():
            raise UniRigRunError(f"Falta la configuración del proyecto: {source}")
        destination = unirig_root / destination_name
        destination.parent.mkdir(parents=True, exist_ok=True)
        data = source.read_bytes()
        if not destination.is_file() or destination.read_bytes() != data:
            destination.write_bytes(data)


def _check_environment(python: Path, unirig_root: Path) -> None:
    if not python.is_file():
        raise UniRigRunError(
            f"No se encontró el Python del entorno UniRig: {python}. "
            "Ejecuta primero la celda de instalación del cuaderno."
        )
    if not (unirig_root / "run.py").is_file():
        raise UniRigRunError(
            f"UNIRIG_ROOT no contiene el repositorio oficial UniRig: {unirig_root}. "
            "Ejecuta primero la instalación del cuaderno."
        )


def _resolve_blender_executable() -> str:
    configured = os.environ.get("BLENDER_BIN") or os.environ.get("BLENDER")
    candidate = Path(configured).expanduser() if configured else None
    if candidate is not None and candidate.is_file():
        return str(candidate)
    if configured:
        located = shutil.which(configured)
        if located:
            return located
    if candidate is None:
        fallback = Path("/content/blender/blender")
        if fallback.is_file():
            return str(fallback)
        located = shutil.which("blender")
        if located:
            return located
    raise UniRigRunError("No se encontró el Blender externo para el fallback del merge. Define BLENDER_BIN.")


def rig_glb(
    input_path: str | Path,
    output_path: str | Path,
    *,
    unirig_root: str | Path | None = None,
    unirig_python: str | Path | None = None,
    seed: int = 12345,
    keep_work: bool = False,
) -> Path:
    source = Path(input_path).expanduser().resolve()
    destination = Path(output_path).expanduser().resolve()
    root = Path(unirig_root or os.environ.get("UNIRIG_ROOT", "/content/UniRig")).expanduser().resolve()
    python_value = unirig_python or os.environ.get("UNIRIG_PYTHON") or root.parent / "unirig-venv" / "bin" / "python"
    python = _absolute_preserving_symlinks(python_value)

    if not source.is_file() or source.suffix.lower() not in {".glb", ".fbx"}:
        raise UniRigRunError(f"La entrada debe ser un GLB o FBX existente: {source}")
    if destination.suffix.lower() != ".glb" or source == destination:
        raise UniRigRunError("La salida debe ser un archivo .glb distinto del original.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.unlink(missing_ok=True)
    summary_path = destination.with_name(destination.stem + ".rig_summary.json")
    summary_path.unlink(missing_ok=True)
    _check_environment(python, root)
    _install_configs(root)

    # Las rutas de entrada/salida de los scripts oficiales se acortan para evitar
    # espacios. En FBX se crean enlaces a los sidecar originales para que Blender
    # siga encontrando texturas relativas sin duplicar los archivos en Colab.
    work_parent = Path(os.environ.get("TRELLIS_RIG_WORK", "/content/trellis-rig-work"))
    work_parent.mkdir(parents=True, exist_ok=True)
    job_dir = Path(tempfile.mkdtemp(prefix="unirig-", dir=str(work_parent)))
    input_dir = job_dir / "input"
    skeleton_dir = job_dir / "skeleton"
    skin_dir = job_dir / "skin"
    input_dir.mkdir()
    skeleton_dir.mkdir()
    skin_dir.mkdir()
    input_suffix = source.suffix.lower()
    job_input = input_dir / ("model" + input_suffix)
    skeleton_fbx = skeleton_dir / "model.fbx"
    skin_fbx = skin_dir / "model_skin.fbx"
    log_dir = job_dir / "logs"

    preserve_work = bool(keep_work)
    try:
        # Staging conserva también sidecars de FBX y URI externos de GLB; las
        # subcarpetas se enlazan sin copiar texturas grandes al área temporal.
        for sidecar in source.parent.iterdir():
            if sidecar == source:
                continue
            link = input_dir / sidecar.name
            try:
                link.symlink_to(sidecar, target_is_directory=sidecar.is_dir())
            except FileExistsError:
                pass
        if input_suffix == ".fbx":
            job_input.symlink_to(source)
        else:
            shutil.copy2(source, job_input)
        env = os.environ.copy()
        existing_pythonpath = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = os.pathsep.join(
            part for part in (str(COMPAT_DIR), str(root), existing_pythonpath) if part
        )
        env["UNIRIG_PYTHON"] = str(python)
        env["VIRTUAL_ENV"] = str(python.parent.parent)
        env["PATH"] = os.pathsep.join((str(python.parent), env.get("PATH", "")))
        env["PYTHONUNBUFFERED"] = "1"
        env["TOKENIZERS_PARALLELISM"] = "false"
        env["HF_HUB_DISABLE_TELEMETRY"] = "1"
        env["UNIRIG_ROOT"] = str(root)
        env["UNIRIG_PYTHON"] = str(python)
        env["OMP_NUM_THREADS"] = env.get("OMP_NUM_THREADS", "4")

        # Impide que un enlace /bin/python se resuelva a otro intérprete y falle
        # después por paquetes ausentes (por ejemplo huggingface_hub).
        _stream_command(
            [
                str(python),
                "-c",
                (
                    "import os, sys, huggingface_hub; "
                    "expected=os.path.abspath(os.path.dirname(os.path.dirname(os.environ['UNIRIG_PYTHON']))); "
                    "actual=os.path.abspath(sys.prefix); "
                    "print('UniRig Python:', sys.executable, '| prefix:', sys.prefix, '| huggingface_hub:', huggingface_hub.__version__); "
                    "assert actual == expected, f'Python fuera de unirig-venv: {actual} != {expected}'"
                ),
            ],
            cwd=root,
            env=env,
            log_path=log_dir / "environment.log",
        )

        # Descarga/verifica los dos checkpoints oficiales antes de normalizar la malla.
        # UniRig los mantiene en la caché HF seleccionada por HF_HOME.
        _stream_command(
            [
                str(python),
                "-c",
                (
                    "from pathlib import Path; from src.inference.download import download; "
                    "names=('experiments/skeleton/articulation-xl_quantization_256/model.ckpt', "
                    "'experiments/skin/articulation-xl/model.ckpt'); "
                    "paths=[Path(download(n)) for n in names]; "
                    "missing=[str(p) for p in paths if not p.is_file()]; "
                    "print('Checkpoints UniRig listos:', *paths); "
                    "raise SystemExit('No se pudieron obtener checkpoints oficiales UniRig: '+', '.join(missing) if missing else 0)"
                ),
            ],
            cwd=root,
            env=env,
            log_path=log_dir / "checkpoints.log",
        )
        _stream_command(
            [
                "bash",
                "launch/inference/generate_skeleton.sh",
                "--config",
                "configs/data/trellis_colab_t4_data.yaml",
                "--input",
                job_input,
                "--output",
                skeleton_fbx,
                "--skeleton_task",
                "configs/task/trellis_colab_t4_skeleton.yaml",
                "--seed",
                str(int(seed)),
                "--faces_target_count",
                "50000",
            ],
            cwd=root,
            env=env,
            log_path=log_dir / "skeleton.log",
        )
        if not skeleton_fbx.is_file() or skeleton_fbx.stat().st_size == 0:
            raise UniRigRunError("UniRig no creó el FBX con el esqueleto predicho.")

        _stream_command(
            [
                "bash",
                "launch/inference/generate_skin.sh",
                "--config",
                "configs/data/trellis_colab_t4_data.yaml",
                "--input",
                skeleton_fbx,
                "--output",
                skin_fbx,
                "--skin_task",
                "configs/task/trellis_colab_t4_skin.yaml",
                "--seed",
                str(int(seed)),
                "--faces_target_count",
                "50000",
                "--data_name",
                "raw_data.npz",
            ],
            cwd=root,
            env=env,
            log_path=log_dir / "skinning.log",
        )
        if not skin_fbx.is_file() or skin_fbx.stat().st_size == 0:
            raise UniRigRunError("UniRig no creó el FBX con los pesos de skinning predichos.")

        require_textures = _source_has_textures(source)
        official_merge_error = None
        fallback_report: dict = {}
        try:
            _stream_command(
                [
                    str(python),
                    "-m",
                    "src.inference.merge",
                    "--require_suffix=glb",
                    "--num_runs=1",
                    "--id=0",
                    "--source",
                    skin_fbx,
                    "--target",
                    job_input,
                    "--output",
                    destination,
                ],
                cwd=root,
                env=env,
                log_path=log_dir / "merge.log",
            )
            if not destination.is_file() or destination.stat().st_size == 0:
                raise UniRigRunError("El merge oficial terminó sin crear un GLB no vacío.")
            validate_rigged_glb(destination, require_texture=require_textures)
        except Exception as exc:
            official_merge_error = exc
            destination.unlink(missing_ok=True)
            print(
                "[UniRig] El merge oficial falló o no superó la validación; se intentará Blender externo "
                f"con transferencia espacial segura. Motivo: {type(exc).__name__}: {exc}",
                flush=True,
            )
            blender = _resolve_blender_executable()
            fallback_summary = job_dir / "blender_merge_summary.json"
            try:
                _stream_command(
                    [
                        blender,
                        "--background",
                        "--factory-startup",
                        "--python",
                        PROJECT_ROOT / "scripts" / "merge_unirig_blender.py",
                        "--",
                        "--source",
                        job_input,
                        "--rigged-fbx",
                        skin_fbx,
                        "--output",
                        destination,
                        "--summary",
                        fallback_summary,
                        "--max-distance-ratio",
                        "0.04",
                        "--smooth-normals",
                    ],
                    cwd=root,
                    env=env,
                    log_path=log_dir / "blender_merge.log",
                )
                if not destination.is_file() or destination.stat().st_size == 0:
                    raise UniRigRunError("El fallback Blender terminó sin crear el GLB riggeado.")
                validate_rigged_glb(destination, require_texture=require_textures)
                if not fallback_summary.is_file():
                    raise UniRigRunError("El fallback Blender no escribió su informe de correspondencia/deformación.")
                fallback_report = json.loads(fallback_summary.read_text(encoding="utf-8"))
            except Exception as fallback_error:
                raise UniRigRunError(
                    "Fallaron tanto el merge oficial como el fallback espacial de Blender. "
                    f"Merge oficial: {type(official_merge_error).__name__}: {official_merge_error}. "
                    f"Fallback Blender: {type(fallback_error).__name__}: {fallback_error}"
                ) from fallback_error

        summary = summarize_rigged_glb(destination, require_texture=require_textures)
        print(
            "[UniRig] GLB validado: "
            f"{summary['bone_count']} huesos, {summary['weighted_bone_count']} con influencia, "
            f"{summary['weighted_vertex_count']}/{summary['vertex_count']} vértices ponderados, "
            f"{summary['uv_primitive_count']} primitivas con UV, {summary['texture_count']} texturas.",
            flush=True,
        )
        summary["merge_method"] = "blender_spatial_fallback" if official_merge_error else "unirig_official"
        summary["official_merge_fallback_reason"] = (
            f"{type(official_merge_error).__name__}: {official_merge_error}" if official_merge_error else None
        )
        if fallback_report:
            summary["spatial_correspondence"] = fallback_report.get("correspondence")
            summary["deformation_checks"] = fallback_report.get("deformation_checks", {})
            summary["fallback_report"] = fallback_report
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        if summary.get("unweighted_hand_or_digit_bones"):
            print("[UniRig] Advertencia de manos/dedos: " + ", ".join(summary["unweighted_hand_or_digit_bones"]), flush=True)
        return destination
    except Exception:
        destination.unlink(missing_ok=True)
        preserve_work = True
        raise
    finally:
        if not preserve_work:
            shutil.rmtree(job_dir, ignore_errors=True)
        else:
            print(f"[UniRig] Intermedios y registros conservados en {job_dir}", flush=True)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Modelo existente GLB o FBX, con texturas si las tiene")
    parser.add_argument("--output", required=True, help="GLB con esqueleto y skinning")
    parser.add_argument("--unirig-root", default=None)
    parser.add_argument("--unirig-python", default=None)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--keep-work", action="store_true")
    args = parser.parse_args(argv)
    try:
        result = rig_glb(
            args.input,
            args.output,
            unirig_root=args.unirig_root,
            unirig_python=args.unirig_python,
            seed=args.seed,
            keep_work=args.keep_work,
        )
    except UniRigRunError as exc:
        print(f"Error UniRig: {exc}", file=sys.stderr)
        return 1
    print(f"GLB riggeado guardado: {result}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
