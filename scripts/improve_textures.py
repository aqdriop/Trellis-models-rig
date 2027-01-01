#!/usr/bin/env python3
"""Mejora texturas GLB/FBX con Blender externo, sin cargar TRELLIS ni CUDA.

Uso típico:
  python scripts/improve_textures.py --input personaje.glb --image personaje.png \
      --mode hybrid --resolution 2048 --output-dir resultados

La salida y los informes se escriben en una carpeta independiente; el original no
se modifica. Cada ejecución conserva estado/logs, vistas antes/después y valida la
salida reimportándola en Blender antes de marcarla como correcta.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any, Iterable

from scripts.texture_projection import (
    VALID_AXES,
    VALID_RESOLUTIONS,
    VALID_VIEWS,
    validate_texture_options,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BLENDER_SCRIPT = PROJECT_ROOT / "scripts" / "texture_project_blender.py"


class TextureImprovementError(RuntimeError):
    """Fallo accionable que conserva logs/estado en el directorio de resultados."""


def safe_stem(path: Path) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", path.stem).strip("._-")[:80] or "modelo"


def _view_pair(value: str | tuple[str, str | Path]) -> tuple[str, Path]:
    if isinstance(value, tuple):
        label, path = value
    else:
        if "=" not in value:
            raise ValueError("Cada vista adicional debe escribirse LABEL=RUTA.")
        label, path = value.split("=", 1)
    label = str(label).strip().lower()
    path = Path(path).expanduser().resolve()
    if label not in VALID_VIEWS or label == "front":
        raise ValueError("Las vistas adicionales deben etiquetarse left, right o back.")
    if not path.is_file():
        raise FileNotFoundError(f"No existe la vista {label}: {path}")
    return label, path


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _archive_result(output_dir: Path, archive_path: Path) -> Path:
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = archive_path.with_suffix(archive_path.suffix + ".tmp")
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(output_dir.rglob("*")):
            if path.is_file() and path != archive_path and path != temporary:
                archive.write(path, path.relative_to(output_dir).as_posix())
    temporary.replace(archive_path)
    return archive_path


def _copy_atomic(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".partial")
    shutil.copy2(source, temporary)
    temporary.replace(destination)


def improve_textures(
    model_path: str | Path,
    output_dir: str | Path,
    *,
    mode: str = "hybrid",
    image_path: str | Path | None = None,
    views: Iterable[str | tuple[str, str | Path]] = (),
    resolution: int = 2048,
    front_axis: str = "auto",
    up_axis: str = "auto",
    exposure: float = 0.0,
    saturation: float = 1.0,
    repair_specks: bool = False,
    close_small_holes: bool = False,
    hole_perimeter_ratio: float = 0.025,
    repair_normals: bool = False,
    detect_degenerate: bool = False,
    smooth_normals: bool = False,
    blender_bin: str | Path | None = None,
    timeout: int = 3600,
    work_root: str | Path | None = None,
    create_archive: bool = True,
) -> tuple[Path, dict[str, Any]]:
    """Ejecuta una fase independiente de textura/geometría y guarda un ZIP de estado."""
    mode = str(mode).strip().lower()
    extras = [_view_pair(value) for value in views]
    primary = Path(image_path).expanduser().resolve() if image_path is not None else None
    requested_images = ([primary] if primary is not None else []) + [path for _label, path in extras]
    model, validated = validate_texture_options(
        mode=mode, resolution=resolution, model_path=model_path, image_paths=requested_images
    )
    if mode in {"hybrid", "multiview"} and primary is None:
        raise ValueError(f"El modo {mode} requiere una imagen frontal.")
    if mode == "multiview":
        labels = [label for label, _path in extras]
        if len(labels) != len(set(labels)):
            raise ValueError("No se puede especificar dos veces la misma etiqueta de vista.")
    elif extras:
        raise ValueError("Las vistas extra solo se aceptan en modo multiview.")
    front_axis = str(front_axis).strip()
    up_axis = str(up_axis).strip()
    if front_axis.lower() != "auto" and front_axis.upper() not in VALID_AXES:
        raise ValueError("front_axis debe ser auto o uno de +X/-X/+Y/-Y/+Z/-Z.")
    if up_axis.lower() != "auto" and up_axis.upper() not in VALID_AXES:
        raise ValueError("up_axis debe ser auto o uno de +X/-X/+Y/-Y/+Z/-Z.")
    if int(resolution) not in VALID_RESOLUTIONS:
        raise ValueError("resolution debe ser 1024, 2048 o 4096.")
    if int(timeout) <= 0:
        raise ValueError("timeout debe ser positivo.")

    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    label = safe_stem(model)
    suffix = model.suffix.lower()
    result_model = output / f"{label}_{mode}{suffix}"
    if result_model.resolve() == model:
        raise ValueError("El resultado coincidiría con el original; usa otra carpeta de salida.")
    summary_path = output / f"{label}_{mode}_summary.json"
    before_preview = output / f"{label}_{mode}_before.png"
    after_preview = output / f"{label}_{mode}_after.png"
    comparison_preview = output / f"{label}_{mode}_comparison.png"
    log_path = output / f"{label}_{mode}_blender.log"
    manifest_path = output / "manifest.json"
    archive_path = output.parent / f"{output.name}.zip"
    geometry_options = any((close_small_holes, repair_normals, detect_degenerate, smooth_normals))
    run_manifest: dict[str, Any] = {
        "task": "texturizado/reparación Blender independiente; TRELLIS no se cargó",
        "mode": mode,
        "resolution": int(resolution),
        "source_model": model.name,
        "source_image": primary.name if primary else None,
        "additional_views": [{"label": view, "image": path.name} for view, path in extras],
        "status": "running",
        "files": [],
        "geometry_options": {
            "close_small_holes": bool(close_small_holes),
            "hole_perimeter_ratio": float(hole_perimeter_ratio),
            "repair_normals": bool(repair_normals),
            "detect_degenerate": bool(detect_degenerate),
            "smooth_normals": bool(smooth_normals),
            "repair_isolated_dark_specks": bool(repair_specks),
        },
    }
    _write_json(manifest_path, run_manifest)

    if mode == "original" and not geometry_options and not repair_specks:
        _copy_atomic(model, result_model)
        summary = {
            "status": "ok",
            "mode": "original",
            "note": "No se aplicó proyección; se copió el archivo fuente sin modificarlo.",
            "geometry_changed": False,
            "TRELLIS_loaded": False,
        }
        _write_json(summary_path, summary)
        run_manifest.update({"status": "ok", "output_model": result_model.name, "files": [result_model.name, summary_path.name]})
        _write_json(manifest_path, run_manifest)
        return (_archive_result(output, archive_path) if create_archive else output), run_manifest

    local_root = Path(work_root or os.environ.get("TRELLIS_RIG_WORK") or tempfile.gettempdir()).expanduser().resolve()
    local_root.mkdir(parents=True, exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix="trellis-texture-", dir=local_root))
    staged_output = scratch / result_model.name
    staged_summary = scratch / summary_path.name
    staged_before = scratch / before_preview.name
    staged_after = scratch / after_preview.name
    staged_comparison = scratch / comparison_preview.name
    command = [
        str(blender_bin or os.environ.get("BLENDER_BIN") or "blender"),
        "--background", "--factory-startup", "--python", str(BLENDER_SCRIPT), "--",
        "--input", str(model), "--output", str(staged_output), "--mode", mode,
        "--resolution", str(int(resolution)), "--front-axis", front_axis,
        "--up-axis", up_axis, "--exposure", str(float(exposure)),
        "--saturation", str(float(saturation)), "--summary", str(staged_summary),
        "--before-preview", str(staged_before), "--after-preview", str(staged_after),
        "--comparison-preview", str(staged_comparison),
    ]
    if primary is not None:
        command.extend(("--image", str(primary)))
    for view, path in extras:
        command.extend(("--view", f"{view}={path}"))
    for enabled, flag in (
        (repair_specks, "--repair-specks"),
        (close_small_holes, "--close-small-holes"),
        (repair_normals, "--repair-normals"),
        (detect_degenerate, "--detect-degenerate"),
        (smooth_normals, "--smooth-normals"),
    ):
        if enabled:
            command.append(flag)
    if close_small_holes:
        command.extend(("--hole-perimeter-ratio", str(float(hole_perimeter_ratio))))
    env = dict(os.environ)
    # Blender projection, depth and bake are explicitly CPU-only; never allocate TRELLIS/T4 memory.
    env["CUDA_VISIBLE_DEVICES"] = ""
    started = time.time()
    try:
        result = subprocess.run(command, cwd=str(PROJECT_ROOT), env=env, capture_output=True,
                                text=True, errors="replace", timeout=int(timeout), check=False)
        log_text = (result.stdout or "") + ("\n" + result.stderr if result.stderr else "")
        log_path.write_text(log_text, encoding="utf-8", errors="replace")
        if result.returncode != 0:
            raise TextureImprovementError(
                f"Blender terminó con código {result.returncode}; el original queda intacto. Log: {log_path}"
            )
        if not staged_output.is_file() or staged_output.stat().st_size == 0 or not staged_summary.is_file():
            raise TextureImprovementError("Blender terminó sin modelo e informe reimportados válidos.")
        _copy_atomic(staged_output, result_model)
        _copy_atomic(staged_summary, summary_path)
        for staged, destination in ((staged_before, before_preview), (staged_after, after_preview),
                                    (staged_comparison, comparison_preview)):
            if staged.is_file():
                _copy_atomic(staged, destination)
        report = json.loads(summary_path.read_text(encoding="utf-8"))
        run_manifest.update({
            "status": "ok",
            "output_model": result_model.name,
            "summary": summary_path.name,
            "duration_seconds": round(time.time() - started, 3),
            "blender_executable": str(blender_bin or os.environ.get("BLENDER_BIN") or "blender"),
            "render_device": "CPU",
            "TRELLIS_loaded": False,
            "files": [result_model.name, summary_path.name, log_path.name]
            + [path.name for path in (before_preview, after_preview, comparison_preview) if path.is_file()],
            "reimport_validation": report.get("reimported_after", {}),
        })
        _write_json(manifest_path, run_manifest)
        return (_archive_result(output, archive_path) if create_archive else output), run_manifest
    except (OSError, subprocess.TimeoutExpired, TextureImprovementError, json.JSONDecodeError) as exc:
        if not log_path.is_file():
            details = getattr(exc, "stderr", None) or getattr(exc, "stdout", None) or str(exc)
            if isinstance(details, bytes):
                details = details.decode("utf-8", errors="replace")
            log_path.write_text(str(details), encoding="utf-8", errors="replace")
        run_manifest.update({
            "status": "failed",
            "error": f"{type(exc).__name__}: {exc}",
            "log": log_path.name,
            "local_intermediate_dir": str(scratch),
            "note": "El modelo original y cualquier salida anterior se conservaron; revisa log e intermedios.",
        })
        for staged in (staged_output, staged_summary, staged_before, staged_after, staged_comparison):
            if staged.is_file():
                try:
                    _copy_atomic(staged, output / "intermediates" / staged.name)
                except OSError:
                    pass
        _write_json(manifest_path, run_manifest)
        archive = _archive_result(output, archive_path) if create_archive else output
        raise TextureImprovementError(f"Fase de texturizado fallida; diagnóstico conservado en {archive}. {exc}") from exc


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--mode", choices=("original", "hybrid", "multiview"), default="hybrid")
    parser.add_argument("--image", default=None, help="Imagen frontal en hybrid/multiview")
    parser.add_argument("--view", action="append", default=[], help="Vista extra LABEL=PATH (left/right/back)")
    parser.add_argument("--resolution", type=int, choices=sorted(VALID_RESOLUTIONS), default=2048)
    parser.add_argument("--front-axis", default="auto")
    parser.add_argument("--up-axis", default="auto")
    parser.add_argument("--exposure", type=float, default=0.0)
    parser.add_argument("--saturation", type=float, default=1.0)
    parser.add_argument("--repair-specks", action="store_true")
    parser.add_argument("--close-small-holes", action="store_true")
    parser.add_argument("--hole-perimeter-ratio", type=float, default=0.025)
    parser.add_argument("--repair-normals", action="store_true")
    parser.add_argument("--detect-degenerate", action="store_true")
    parser.add_argument("--smooth-normals", action="store_true")
    parser.add_argument("--blender", default=None)
    parser.add_argument("--timeout", type=int, default=3600)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        archive, manifest = improve_textures(
            args.input, args.output_dir, mode=args.mode, image_path=args.image,
            views=args.view, resolution=args.resolution, front_axis=args.front_axis,
            up_axis=args.up_axis, exposure=args.exposure, saturation=args.saturation,
            repair_specks=args.repair_specks, close_small_holes=args.close_small_holes,
            hole_perimeter_ratio=args.hole_perimeter_ratio, repair_normals=args.repair_normals,
            detect_degenerate=args.detect_degenerate, smooth_normals=args.smooth_normals,
            blender_bin=args.blender, timeout=args.timeout,
        )
    except Exception as exc:
        print(f"Error de texturizado: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(f"ZIP de resultados: {archive}")
    print(f"Estado: {manifest['status']} · modo {manifest['mode']} · CPU")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
