#!/usr/bin/env python3
"""Generación local por lotes con los pesos oficiales de Microsoft TRELLIS.

Se ejecuta dentro del entorno ``trellis-venv`` creado por colab/setup_colab.sh.
No inicia Gradio ni abre un servidor. La salida incluye GLB texturizado, FBX y,
si se solicita y UniRig está disponible, variantes riggeadas con su esqueleto.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import re
import struct
import sys
import shutil
import traceback
import zipfile
from pathlib import Path
from typing import Any, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rigging import auto_rig_glb, export_fbx  # noqa: E402

OFFICIAL_TRELLIS_MODEL = "microsoft/TRELLIS-image-large"
QUALITY_PROFILES = {
    # TRELLIS interpreta simplify como la fracción de caras ELIMINADAS, no conservadas.
    # Los perfiles de más calidad usan un valor menor y dejan más geometría.
    "rapido": {"steps": 8, "texture_size": 512, "simplify": 0.75},
    "equilibrado": {"steps": 12, "texture_size": 1024, "simplify": 0.35},
    "alta_calidad": {"steps": 16, "texture_size": 2048, "simplify": 0.05},
}


def resolve_quality_profile(profile: str) -> dict[str, Any]:
    try:
        values = QUALITY_PROFILES[profile]
    except KeyError as exc:
        raise ValueError(
            "profile debe ser rapido, equilibrado o alta_calidad."
        ) from exc
    return dict(values)


def _is_oom(exc: BaseException, torch: Any) -> bool:
    cuda_oom = getattr(torch.cuda, "OutOfMemoryError", ())
    return (isinstance(cuda_oom, type) and isinstance(exc, cuda_oom)) or "out of memory" in str(exc).lower()


def _clear_cuda(torch: Any, pipeline: Any | None = None) -> None:
    if pipeline is not None:
        try:
            pipeline.cpu()
        except Exception:
            pass
    gc.collect()
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:
        pass


def _safe_stem(path: Path) -> str:
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", path.stem).strip("._-")
    return name[:80] or "modelo"


def _write_manifest(output_dir: Path, manifest: dict[str, Any]) -> Path:
    manifest_path = output_dir / "manifest.json"
    temporary = manifest_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(manifest_path)
    return manifest_path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_complete_glb(path: Path) -> bool:
    """Fast container check used before resuming from a persisted GLB."""
    try:
        size = path.stat().st_size
        if size < 20:
            return False
        with path.open("rb") as handle:
            header = handle.read(12)
        magic, version, declared_length = struct.unpack("<4sII", header)
        return magic == b"glTF" and version == 2 and declared_length == size
    except (OSError, struct.error):
        return False


def _upsert_item(manifest: dict[str, Any], item: dict[str, Any]) -> None:
    key = (item.get("input_index"), item.get("input_name"), item.get("input_sha256"))
    items = manifest.setdefault("items", [])
    for index, existing in enumerate(items):
        if isinstance(existing, dict) and (
            existing.get("input_index"), existing.get("input_name"), existing.get("input_sha256")
        ) == key:
            items[index] = item
            return
    items.append(item)


def _write_archive(output_dir: Path, archive_path: Path, manifest: dict[str, Any]) -> Path:
    _write_manifest(output_dir, manifest)
    readme = output_dir / "LEEME_RESULTADOS.txt"
    readme.write_text(
        "Resultados de TRELLIS / UniRig\n\n"
        "- *_trellis.glb: malla texturizada sin rig.\n"
        "- *_rigged.glb y *_rigged.fbx: solo si UniRig terminó y se verificaron sus archivos.\n"
        "- *_static.fbx: FBX sin esqueleto, si el rig no se solicitó o no pudo terminar.\n"
        "- UniRig predice un esqueleto genérico; no se convierte ni se certifica como Roblox R15.\n\n"
        "Consulta manifest.json para ver el estado de cada imagen. El FBX copia/embebe las texturas "
        "mediante el exportador de Blender; GLB mantiene los materiales en el propio archivo.\n",
        encoding="utf-8",
    )
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    archive_path.unlink(missing_ok=True)
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(output_dir.rglob("*")):
            if path.is_file() and path != archive_path:
                archive.write(path, path.relative_to(output_dir).as_posix())
    return archive_path


def _load_runtime(model_name: str):
    import torch
    from trellis.pipelines import TrellisImageTo3DPipeline
    from trellis.utils import postprocessing_utils

    if not torch.cuda.is_available():
        raise RuntimeError(
            "PyTorch no detecta una GPU CUDA. Selecciona GPU en Colab y ejecuta de nuevo la instalación."
        )
    device_name = torch.cuda.get_device_name(0)
    properties = torch.cuda.get_device_properties(0)
    total_bytes = int(properties.total_memory)
    free_bytes, _reported_total = torch.cuda.mem_get_info(0)
    total_gib = total_bytes / (1024**3)
    free_gib = free_bytes / (1024**3)
    capability = torch.cuda.get_device_capability(0)
    print(
        f"GPU: {device_name} | {total_gib:.2f} GiB totales | {free_gib:.2f} GiB libres | "
        f"compute capability {capability[0]}.{capability[1]}",
        flush=True,
    )
    if total_bytes < 8 * 1024**3:
        raise RuntimeError(
            "La GPU tiene menos de 8 GiB de VRAM. No se intentará cargar el checkpoint en una tarjeta inferior."
        )
    if total_bytes < 16 * 1024**3:
        print(
            "AVISO: la documentación oficial de TRELLIS original indica 16 GB; "
            "la T4 de Colab tiene aproximadamente 15 GiB. Se continuará en modo de bajo consumo, "
            "pero la inferencia no está garantizada y puede terminar por CUDA OOM.",
            flush=True,
        )
    if total_bytes < 24 * 1024**3:
        print(
            "Selección de modelo: TRELLIS original. TRELLIS.2-4B requiere oficialmente al menos "
            "24 GB de VRAM y no tiene una variante T4 oficial; no se intentará descargarlo ni cargarlo.",
            flush=True,
        )

    try:
        pipeline = TrellisImageTo3DPipeline.from_pretrained(model_name)
        pipeline.cuda()
    except Exception as exc:
        _clear_cuda(torch)
        if _is_oom(exc, torch):
            raise RuntimeError(
                "CUDA OOM al cargar TRELLIS. Se borró la caché temporal de CUDA; libera la GPU "
                "reiniciando la sesión de Colab e inténtalo una vez más."
            ) from exc
        raise
    return torch, pipeline, postprocessing_utils, device_name, total_bytes


def _run_pipeline(pipeline: Any, image: Image.Image, *, seed: int, torch: Any, name: str, steps: int = 12):
    prepared = pipeline.preprocess_image(image)
    last_error: Optional[BaseException] = None
    retry_steps = max(1, int(steps * 2 / 3))
    step_counts = (int(steps), retry_steps) if retry_steps < int(steps) else (int(steps),)
    for attempt, current_steps in enumerate(step_counts, start=1):
        try:
            print(f"[{name}] Generación TRELLIS: pasos {current_steps}/{current_steps}, seed {seed}.", flush=True)
            return pipeline.run(
                prepared,
                seed=int(seed),
                formats=["gaussian", "mesh"],
                preprocess_image=False,
                sparse_structure_sampler_params={"steps": current_steps, "cfg_strength": 7.5},
                slat_sampler_params={"steps": current_steps, "cfg_strength": 3.0},
            )
        except Exception as exc:
            last_error = exc
            if not _is_oom(exc, torch) or attempt == len(step_counts):
                raise
            print(
                f"[{name}] CUDA OOM con {current_steps} pasos; se limpia la memoria y se reintenta con {step_counts[attempt]} pasos.",
                flush=True,
            )
            _clear_cuda(torch, pipeline)
            pipeline.cuda()
    raise RuntimeError(f"No se pudo generar {name}: {last_error}")


def _export_glb_with_retry(
    postprocessing_utils: Any,
    gaussian: Any,
    mesh: Any,
    target: Path,
    *,
    simplify: float,
    texture_size: int,
    fill_holes: bool,
    torch: Any,
) -> int:
    sizes = [texture_size]
    if texture_size > 512:
        sizes.append(512)
    last_error: Optional[BaseException] = None
    for index, size in enumerate(sizes):
        target.unlink(missing_ok=True)
        try:
            print(
                f"Exportación GLB: textura {size}px; fill_holes={fill_holes if size == texture_size else False}.",
                flush=True,
            )
            glb = postprocessing_utils.to_glb(
                gaussian,
                mesh,
                simplify=float(simplify),
                fill_holes=bool(fill_holes if index == 0 else False),
                texture_size=int(size),
                verbose=False,
            )
            glb.export(str(target))
            if not _is_complete_glb(target):
                raise RuntimeError("TRELLIS terminó sin crear un contenedor GLB 2.0 completo.")
            return size
        except Exception as exc:
            last_error = exc
            target.unlink(missing_ok=True)
            if not _is_oom(exc, torch) or index + 1 >= len(sizes):
                raise
            print(
                "CUDA OOM durante la exportación de textura; se libera caché y se reintenta una vez a 512 px.",
                flush=True,
            )
            _clear_cuda(torch)
    raise RuntimeError(f"No se pudo exportar el GLB: {last_error}")


def generate_batch(
    inputs: list[str | Path],
    output_dir: str | Path,
    *,
    model_name: str = OFFICIAL_TRELLIS_MODEL,
    seed: int = 0,
    profile: str = "equilibrado",
    steps: Optional[int] = None,
    texture_size: Optional[int] = None,
    simplify: Optional[float] = None,
    auto_rigging: bool = True,
    keep_unirig_work: bool = False,
    export_profile: str = "standard",
    smooth_normals: bool = False,
    export_target_height: Optional[float] = None,
    export_decimate_ratio: Optional[float] = None,
) -> tuple[Path, dict[str, Any]]:
    if not inputs:
        raise ValueError("Selecciona al menos una imagen.")
    if model_name != OFFICIAL_TRELLIS_MODEL:
        raise ValueError(
            "Esta ruta fija los pesos oficiales microsoft/TRELLIS-image-large. "
            "TRELLIS.2-4B requiere oficialmente al menos 24 GB y no se selecciona para T4."
        )
    settings = resolve_quality_profile(profile)
    texture_size = int(settings["texture_size"] if texture_size is None else texture_size)
    simplify = float(settings["simplify"] if simplify is None else simplify)
    steps = int(settings["steps"] if steps is None else steps)
    if texture_size not in (512, 1024, 2048, 4096):
        raise ValueError("texture_size debe ser 512, 1024, 2048 o 4096.")
    if not 1 <= steps <= 64:
        raise ValueError("steps debe estar entre 1 y 64.")
    if not 0.0 <= simplify <= 0.95:
        raise ValueError("simplify es la fracción de caras eliminadas y debe estar entre 0.00 y 0.95.")
    if export_profile not in {"standard", "roblox"}:
        raise ValueError("export_profile debe ser standard o roblox.")
    from PIL import Image

    source_paths = [Path(path).expanduser().resolve() for path in inputs]
    for path in source_paths:
        if not path.is_file():
            raise FileNotFoundError(f"No existe la imagen: {path}")
        if path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}:
            raise ValueError(f"Formato de imagen no admitido: {path.name}")

    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    run_manifest: dict[str, Any] = {
        "model": model_name,
        "official_weights": model_name == OFFICIAL_TRELLIS_MODEL,
        "seed_base": int(seed),
        "quality_profile": profile,
        "steps_requested": steps,
        "texture_size_requested": int(texture_size),
        "simplify_removal_ratio": float(simplify),
        "simplify_retained_ratio": float(1.0 - simplify),
        "export_profile": export_profile,
        "smooth_normals": bool(smooth_normals),
        "roblox_profile_note": "UniRig produce un esqueleto genérico; no se convierte ni se certifica como R15.",
        "auto_rigging_requested": bool(auto_rigging),
        "items": [],
        "runtime_validation": "No se afirma una validación en GPU física; el proceso registra el dispositivo detectado.",
    }
    torch, pipeline, postprocessing_utils, device_name, total_bytes = _load_runtime(model_name)
    run_manifest["gpu"] = device_name
    run_manifest["gpu_vram_gib"] = round(total_bytes / (1024**3), 3)
    run_manifest["backend"] = "TRELLIS original"
    fill_holes = total_bytes >= 24 * 1024**3
    if total_bytes < 24 * 1024**3:
        print(
            "Modo conservador: no se ejecuta el relleno GPU intensivo de agujeros durante el bake.",
            flush=True,
        )

    try:
        for index, image_path in enumerate(source_paths, start=1):
            label = f"{index:02d}_{_safe_stem(image_path)}"
            seed_for_item = int(seed) + index - 1
            item: dict[str, Any] = {
                "input_name": image_path.name,
                "seed": seed_for_item,
                "generation_status": "pending",
                "rigging_status": "no solicitado" if not auto_rigging else "pendiente",
                "files": [],
            }
            print(f"\n===== {label} ({index}/{len(source_paths)}) =====", flush=True)
            outputs = gaussian = mesh = image = None
            try:
                with Image.open(image_path) as opened:
                    opened.load()
                    image = opened.copy()
                outputs = _run_pipeline(
                    pipeline,
                    image,
                    seed=seed_for_item,
                    torch=torch,
                    name=label,
                    steps=steps,
                )
                gaussian = outputs["gaussian"][0]
                mesh = outputs["mesh"][0]
                # Los modelos de TRELLIS ya no se necesitan para el bake; moverlos a CPU
                # reserva VRAM para renderizado y texturas sin descargar/reinstalar pesos.
                _clear_cuda(torch, pipeline)
                unrigged_glb = output / f"{label}_trellis.glb"
                actual_texture = _export_glb_with_retry(
                    postprocessing_utils,
                    gaussian,
                    mesh,
                    unrigged_glb,
                    simplify=float(simplify),
                    texture_size=int(texture_size),
                    fill_holes=fill_holes,
                    torch=torch,
                )
                item["generation_status"] = "ok"
                item["texture_size_used"] = actual_texture
                item["files"].append(unrigged_glb.name)

                final_glb = unrigged_glb
                if auto_rigging:
                    rigged_glb = output / f"{label}_rigged.glb"
                    try:
                        auto_rig_glb(
                            unrigged_glb,
                            rigged_glb,
                            seed=seed_for_item,
                            keep_work=keep_unirig_work,
                        )
                        final_glb = rigged_glb
                        item["rigging_status"] = "ok: UniRig"
                        item["files"].append(rigged_glb.name)
                    except Exception as exc:
                        item["rigging_status"] = f"falló: {type(exc).__name__}: {exc}"
                        print(
                            f"[{label}] UniRig no completó el rig; se conserva el GLB sin rig. "
                            "No se generará una armature aproximada.",
                            flush=True,
                        )

                fbx_suffix = "_rigged.fbx" if final_glb != unrigged_glb else "_static.fbx"
                fbx_path = output / f"{label}{fbx_suffix}"
                try:
                    export_fbx(
                        final_glb,
                        fbx_path,
                        profile=export_profile,
                        smooth_normals=smooth_normals,
                        target_height=export_target_height,
                        decimate_ratio=export_decimate_ratio,
                    )
                    item["files"].append(fbx_path.name)
                    item["fbx_status"] = "ok: Blender; texturas copiadas/embebidas"
                except Exception as exc:
                    item["fbx_status"] = f"falló: {type(exc).__name__}: {exc}"
                    print(f"[{label}] No se pudo crear FBX: {exc}", flush=True)

                item["final_glb"] = final_glb.name
                item["glb_status"] = "GLB verificado: archivo no vacío"
                del gaussian, mesh, outputs, image
                _clear_cuda(torch, pipeline)
            except Exception as exc:
                item["generation_status"] = f"falló: {type(exc).__name__}: {exc}"
                traceback.print_exc()
                del gaussian, mesh, outputs, image
                _clear_cuda(torch, pipeline)
            run_manifest["items"].append(item)
            # Reutiliza el mismo pipeline y la caché de checkpoints para la siguiente imagen.
            if index < len(source_paths):
                try:
                    pipeline.cuda()
                except Exception as exc:
                    if _is_oom(exc, torch):
                        reason = "falló: no se pudo reservar VRAM para otro modelo; libera la GPU o inicia una sesión nueva"
                    else:
                        reason = f"falló al reutilizar el pipeline: {type(exc).__name__}: {exc}"
                    print(
                        "No se pudo preparar TRELLIS para la siguiente imagen. Se empaquetan los resultados válidos "
                        "y se marcan las restantes sin volver a cargar pesos.",
                        flush=True,
                    )
                    for remaining_index, remaining_path in enumerate(source_paths[index:], start=index + 1):
                        run_manifest["items"].append(
                            {
                                "input_name": remaining_path.name,
                                "seed": int(seed) + remaining_index - 1,
                                "generation_status": reason,
                                "rigging_status": "no iniciado",
                                "files": [],
                            }
                        )
                    break
    finally:
        _clear_cuda(torch, pipeline)
        del pipeline
        gc.collect()

    successful = [item for item in run_manifest["items"] if item["generation_status"] == "ok"]
    if not successful:
        raise RuntimeError(
            "Ninguna imagen llegó a producir un GLB. Revisa el error mostrado y la memoria disponible."
        )
    archive_path = output.parent / f"{output.name}.zip"
    _write_archive(output, archive_path, run_manifest)
    print(f"\nPaquete de resultados: {archive_path}", flush=True)
    return archive_path, run_manifest


def generate_only_batch(
    inputs: list[str | Path],
    output_dir: str | Path,
    *,
    model_name: str = OFFICIAL_TRELLIS_MODEL,
    seed: int = 0,
    profile: str = "equilibrado",
    steps: Optional[int] = None,
    texture_size: Optional[int] = None,
    simplify: Optional[float] = None,
    resume: bool = False,
) -> tuple[Path, dict[str, Any]]:
    """Genera y persiste GLB intermedios; termina el proceso TRELLIS antes de rig/export.

    ``resume=True`` reutiliza solamente los GLB cuyo SHA-256 de entrada y firma de
    parámetros coincidan, de modo que un OOM/SIGKILL posterior no obliga a regenerarlos.
    """
    if not inputs:
        raise ValueError("Selecciona al menos una imagen.")
    if model_name != OFFICIAL_TRELLIS_MODEL:
        raise ValueError("Solo se admite el checkpoint oficial microsoft/TRELLIS-image-large.")
    settings = resolve_quality_profile(profile)
    steps = int(settings["steps"] if steps is None else steps)
    texture_size = int(settings["texture_size"] if texture_size is None else texture_size)
    simplify = float(settings["simplify"] if simplify is None else simplify)
    if not 1 <= steps <= 64:
        raise ValueError("steps debe estar entre 1 y 64.")
    if texture_size not in (512, 1024, 2048, 4096):
        raise ValueError("texture_size debe ser 512, 1024, 2048 o 4096.")
    if not 0.0 <= simplify <= 0.95:
        raise ValueError("simplify es la fracción de caras eliminadas y debe estar entre 0.00 y 0.95.")

    from PIL import Image

    source_paths = [Path(path).expanduser().resolve() for path in inputs]
    for path in source_paths:
        if not path.is_file() or path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}:
            raise ValueError(f"La entrada debe ser una imagen existente PNG/JPG/WEBP/BMP: {path}")
    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest.json"
    previous: dict[str, Any] = {}
    if resume and manifest_path.is_file():
        try:
            previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"No se puede reanudar: manifest.json no es legible ({exc}).") from exc
    if resume and not isinstance(previous, dict):
        raise ValueError("No se puede reanudar: la raíz de manifest.json debe ser un objeto JSON.")
    raw_previous_items = previous.get("items", []) if resume else []
    if resume and not isinstance(raw_previous_items, list):
        raise ValueError("No se puede reanudar: manifest.json debe contener una lista items.")
    previous_items = list(raw_previous_items)
    source_records = [
        (index, source, _sha256(source))
        for index, source in enumerate(source_paths, start=1)
    ]
    source_image_dir = output / "input_images"
    source_image_dir.mkdir(parents=True, exist_ok=True)
    source_image_files = {}
    for index, source, digest in source_records:
        label = f"{index:02d}_{_safe_stem(source)}"
        stored_source = source_image_dir / f"{label}{source.suffix.lower()}"
        if source.resolve() != stored_source.resolve():
            shutil.copy2(source, stored_source)
        source_image_files[(index, source.name, digest)] = stored_source.relative_to(output).as_posix()
    current_keys = {(index, source.name, digest) for index, source, digest in source_records}
    previous_items = [
        item for item in previous_items
        if isinstance(item, dict)
        and (item.get("input_index"), item.get("input_name"), item.get("input_sha256")) in current_keys
    ]
    for item in previous_items:
        key = (item.get("input_index"), item.get("input_name"), item.get("input_sha256"))
        if key in source_image_files:
            item["source_image_file"] = source_image_files[key]
    run_manifest: dict[str, Any] = {
        "model": model_name,
        "official_weights": True,
        "seed_base": int(seed),
        "quality_profile": profile,
        "steps_requested": steps,
        "texture_size_requested": texture_size,
        "simplify_removal_ratio": simplify,
        "simplify_retained_ratio": 1.0 - simplify,
        "pipeline_mode": "generación TRELLIS aislada; rigging/export en procesos posteriores",
        "resume_requested": bool(resume),
        "runtime_validation": "Cada dispositivo se registra en la salida; no se infiere validación física a partir de este manifest.",
        "items": previous_items,
    }
    signature_data = {
        "model": model_name,
        "seed_base": int(seed),
        "profile": profile,
        "steps": steps,
        "texture_size": texture_size,
        "simplify_removal_ratio": simplify,
    }
    signature = hashlib.sha256(json.dumps(signature_data, sort_keys=True).encode()).hexdigest()
    pending: list[tuple[int, Path, str, str]] = []
    for index, source, digest in source_records:
        prior = next(
            (
                item for item in previous_items
                if item.get("input_index") == index and item.get("input_name") == source.name
                and item.get("input_sha256") == digest
                and item.get("generation_signature") == signature and item.get("generation_status") == "ok"
                and _is_complete_glb(output / str(item.get("trellis_glb", "")))
            ),
            None,
        )
        if prior is not None:
            print(f"[{source.name}] Se reutiliza GLB generado previamente (resume).", flush=True)
            continue
        label = f"{index:02d}_{_safe_stem(source)}"
        pending.append((index, source, digest, label))
    for index, source, digest, _label in pending:
        _upsert_item(run_manifest, {
            "input_index": index,
            "input_name": source.name,
            "input_sha256": digest,
            "seed": int(seed) + index - 1,
            "generation_signature": signature,
            "source_image_file": source_image_files[(index, source.name, digest)],
            "generation_status": "pendiente: TRELLIS todavía no ha producido un GLB completo",
            "rigging_status": "no iniciado",
            "fbx_status": "no iniciado",
            "files": [source_image_files[(index, source.name, digest)]],
        })
    _write_manifest(output, run_manifest)

    if pending:
        torch, pipeline, postprocessing_utils, device_name, total_bytes = _load_runtime(model_name)
        run_manifest["gpu"] = device_name
        run_manifest["gpu_vram_gib"] = round(total_bytes / (1024**3), 3)
        run_manifest["backend"] = "TRELLIS original"
        fill_holes = total_bytes >= 24 * 1024**3
        if total_bytes < 24 * 1024**3:
            print("Modo T4 conservador: se omite el relleno GPU intensivo de agujeros.", flush=True)
        try:
            for position, (index, source, digest, label) in enumerate(pending):
                item: dict[str, Any] = {
                    "input_index": index,
                    "input_name": source.name,
                    "input_sha256": digest,
                    "seed": int(seed) + index - 1,
                    "generation_signature": signature,
                    "source_image_file": source_image_files[(index, source.name, digest)],
                    "generation_status": "pendiente",
                    "rigging_status": "pendiente en proceso separado",
                    "fbx_status": "pendiente en proceso separado",
                    "files": [],
                }
                outputs = gaussian = mesh = image = None
                try:
                    with Image.open(source) as opened:
                        opened.load()
                        image = opened.copy()
                    outputs = _run_pipeline(
                        pipeline, image, seed=item["seed"], torch=torch, name=label, steps=steps
                    )
                    gaussian = outputs["gaussian"][0]
                    mesh = outputs["mesh"][0]
                    _clear_cuda(torch, pipeline)
                    glb_path = output / f"{label}_trellis.glb"
                    actual_texture = _export_glb_with_retry(
                        postprocessing_utils,
                        gaussian,
                        mesh,
                        glb_path,
                        simplify=simplify,
                        texture_size=texture_size,
                        fill_holes=fill_holes,
                        torch=torch,
                    )
                    item.update({
                        "generation_status": "ok",
                        "texture_size_used": actual_texture,
                        "trellis_glb": glb_path.name,
                        "files": [glb_path.name, source_image_files[(index, source.name, digest)]],
                    })
                    print(f"[{label}] GLB intermedio guardado en {glb_path}.", flush=True)
                except Exception as exc:
                    item["generation_status"] = f"falló: {type(exc).__name__}: {exc}"
                    traceback.print_exc()
                finally:
                    del gaussian, mesh, outputs, image
                    _clear_cuda(torch, pipeline)
                _upsert_item(run_manifest, item)
                _write_manifest(output, run_manifest)
                if position + 1 < len(pending):
                    try:
                        pipeline.cuda()
                    except Exception as exc:
                        reason = f"falló al reservar GPU para la siguiente imagen: {type(exc).__name__}: {exc}"
                        for rest_index, rest_source, rest_digest, _rest_label in pending[position + 1:]:
                            _upsert_item(run_manifest, {
                                "input_index": rest_index,
                                "input_name": rest_source.name,
                                "input_sha256": rest_digest,
                                "seed": int(seed) + rest_index - 1,
                                "generation_signature": signature,
                                "generation_status": reason,
                                "rigging_status": "no iniciado",
                                "fbx_status": "no iniciado",
                                "files": [],
                            })
                        _write_manifest(output, run_manifest)
                        break
        finally:
            _clear_cuda(torch, pipeline)
            del pipeline
            gc.collect()

    archive_path = output.parent / f"{output.name}.zip"
    _write_archive(output, archive_path, run_manifest)
    print(f"Paquete de intermedios: {archive_path}", flush=True)
    return archive_path, run_manifest


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", nargs="+", required=True, help="Una o varias imágenes locales")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model", default=OFFICIAL_TRELLIS_MODEL)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--profile", choices=tuple(QUALITY_PROFILES), default="equilibrado")
    parser.add_argument("--steps", type=int, default=None, help="Pasos de muestreo, 1–64; por defecto, el perfil")
    parser.add_argument("--texture-size", type=int, choices=(512, 1024, 2048, 4096), default=None)
    parser.add_argument("--simplify", type=float, default=None, help="Fracción de caras que TRELLIS elimina: 0 conserva; valores altos simplifican más")
    parser.add_argument("--export-profile", choices=("standard", "roblox"), default="standard")
    parser.add_argument("--smooth-normals", action="store_true", help="Suaviza solo las normales; no mueve vértices")
    parser.add_argument("--export-target-height", type=float, default=None)
    parser.add_argument("--export-decimate-ratio", type=float, default=None)
    parser.add_argument("--auto-rig", action="store_true", help="Predice esqueleto genérico y skinning con UniRig")
    parser.add_argument("--keep-unirig-work", action="store_true", help="Conserva intermedios de UniRig para depurar")
    parser.add_argument("--generate-only", action="store_true", help="Guarda GLB/manifest y termina antes de UniRig o Blender")
    parser.add_argument("--resume", action="store_true", help="Reutiliza los GLB completos del mismo run y parámetros")
    args = parser.parse_args(argv)
    try:
        if args.generate_only:
            archive, manifest = generate_only_batch(
                args.input,
                args.output_dir,
                model_name=args.model,
                seed=args.seed,
                profile=args.profile,
                steps=args.steps,
                texture_size=args.texture_size,
                simplify=args.simplify,
                resume=args.resume,
            )
            print(f"ZIP de intermedios: {archive}")
            print(f"Entradas registradas: {len(manifest['items'])}")
            return 0
        archive, manifest = generate_batch(
            args.input,
            args.output_dir,
            model_name=args.model,
            seed=args.seed,
            profile=args.profile,
            steps=args.steps,
            texture_size=args.texture_size,
            simplify=args.simplify,
            auto_rigging=args.auto_rig,
            keep_unirig_work=args.keep_unirig_work,
            export_profile=args.export_profile,
            smooth_normals=args.smooth_normals,
            export_target_height=args.export_target_height,
            export_decimate_ratio=args.export_decimate_ratio,
        )
    except Exception as exc:
        print(f"Error de generación: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(f"ZIP de salida: {archive}")
    print(f"Modelos procesados: {len(manifest['items'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
