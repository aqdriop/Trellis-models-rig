#!/usr/bin/env python3
"""Rigging independiente de TRELLIS para modelos GLB/FBX existentes.

Usa exclusivamente el wrapper de UniRig y Blender. No importa ni carga TRELLIS.
El FBX se exporta desde el GLB riggeado y el perfil Roblox no convierte el esqueleto
genérico de UniRig a R15.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import zipfile
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rigging import auto_rig_glb, export_fbx  # noqa: E402
from scripts.rig_unirig import _source_has_textures, summarize_rigged_glb  # noqa: E402

SUPPORTED_INPUTS = {".glb", ".fbx"}


def safe_stem(path: Path) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", path.stem).strip("._-")[:80] or "modelo"


def write_archive(output_dir: Path, archive_path: Path, manifest: dict[str, Any]) -> Path:
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (output_dir / "LEEME_RESULTADOS.txt").write_text(
        "Resultados del rigging independiente con UniRig.\n\n"
        "*_rigged.glb y *_rigged.fbx solo se crean si UniRig completó esqueleto, skinning y merge.\n"
        "El perfil Roblox exporta FBX optimizado de forma conservadora, pero mantiene el esqueleto\n"
        "genérico UniRig: no lo convierte ni certifica como rig humanoide R15.\n",
        encoding="utf-8",
    )
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    archive_path.unlink(missing_ok=True)
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(output_dir.rglob("*")):
            if path.is_file() and path != archive_path:
                archive.write(path, path.relative_to(output_dir).as_posix())
    return archive_path


def rig_batch(
    inputs: list[str | Path],
    output_dir: str | Path,
    *,
    seed: int = 12345,
    profile: str = "standard",
    smooth_normals: bool = False,
    target_height: float | None = None,
    decimate_ratio: float | None = None,
    keep_work: bool = False,
) -> tuple[Path, dict[str, Any]]:
    if not inputs:
        raise ValueError("Selecciona al menos un modelo GLB o FBX.")
    if profile not in {"standard", "roblox"}:
        raise ValueError("profile debe ser standard o roblox.")
    source_paths = [Path(value).expanduser().resolve() for value in inputs]
    for source in source_paths:
        if not source.is_file() or source.suffix.lower() not in SUPPORTED_INPUTS:
            raise ValueError(f"La entrada debe ser un archivo GLB o FBX existente: {source}")

    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "task": "rigging independiente; no se cargó TRELLIS",
        "profile": profile,
        "smooth_normals": bool(smooth_normals),
        "target_height_blender_units": target_height,
        "decimate_ratio": decimate_ratio,
        "skeleton_note": "UniRig genérico; no hay conversión ni certificación R15.",
        "items": [],
    }
    for index, source in enumerate(source_paths, start=1):
        label = f"{index:02d}_{safe_stem(source)}"
        rigged_glb = output / f"{label}_rigged.glb"
        rigged_fbx = output / f"{label}_rigged.fbx"
        item: dict[str, Any] = {
            "input": str(source),
            "rigging_status": "pendiente",
            "export_status": "pendiente",
            "files": [],
        }
        try:
            auto_rig_glb(source, rigged_glb, seed=int(seed) + index - 1, keep_work=keep_work)
            requires_texture = _source_has_textures(source)
            metrics = summarize_rigged_glb(rigged_glb, require_texture=requires_texture)
            report_path = rigged_glb.with_name(rigged_glb.stem + ".rig_summary.json")
            if report_path.is_file():
                try:
                    details = json.loads(report_path.read_text(encoding="utf-8"))
                    metrics.update({key: details[key] for key in ("merge_method", "official_merge_fallback_reason", "spatial_correspondence", "deformation_checks") if key in details})
                except (OSError, json.JSONDecodeError):
                    pass
            item["rigging_metrics"] = metrics
            item["rigging_status"] = "ok: UniRig; bones/pesos/UV/texturas estructuralmente comprobados"
            if metrics.get("unweighted_hand_or_digit_bones"):
                item["hand_warning"] = "Huesos de mano/dedos sin influencia: " + ", ".join(metrics["unweighted_hand_or_digit_bones"])
            item["files"].append(rigged_glb.name)
            if report_path.is_file():
                item["files"].append(report_path.name)
        except Exception as exc:  # cada modelo deja su estado; los demás siguen
            item["rigging_status"] = f"falló: {type(exc).__name__}: {exc}"
            item["export_status"] = "no iniciado"
            print(f"[{label}] {item['rigging_status']}", file=sys.stderr, flush=True)
            manifest["items"].append(item)
            continue
        try:
            export_fbx(
                rigged_glb,
                rigged_fbx,
                profile=profile,
                smooth_normals=smooth_normals,
                target_height=target_height,
                decimate_ratio=decimate_ratio,
            )
            item["export_status"] = "ok: Blender; imágenes empaquetadas cuando el importador las reconoce"
            item["files"].append(rigged_fbx.name)
        except Exception as exc:
            item["export_status"] = f"falló: {type(exc).__name__}: {exc}"
            print(f"[{label}] {item['export_status']}", file=sys.stderr, flush=True)
        manifest["items"].append(item)

    archive_path = output.parent / f"{output.name}.zip"
    write_archive(output, archive_path, manifest)
    if not any(item["rigging_status"].startswith("ok:") for item in manifest["items"]):
        raise RuntimeError(f"UniRig no riggeó ningún modelo. Se conserva el diagnóstico en {archive_path}")
    return archive_path, manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", nargs="+", required=True, help="Modelos GLB/FBX existentes")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--profile", choices=("standard", "roblox"), default="standard")
    parser.add_argument("--smooth-normals", action="store_true")
    parser.add_argument("--target-height", type=float, default=None)
    parser.add_argument("--decimate-ratio", type=float, default=None)
    parser.add_argument("--keep-work", action="store_true")
    args = parser.parse_args(argv)
    try:
        archive, manifest = rig_batch(
            args.input,
            args.output_dir,
            seed=args.seed,
            profile=args.profile,
            smooth_normals=args.smooth_normals,
            target_height=args.target_height,
            decimate_ratio=args.decimate_ratio,
            keep_work=args.keep_work,
        )
    except Exception as exc:
        print(f"Error de rigging: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(f"ZIP de resultados: {archive}")
    print(f"Modelos recibidos: {len(manifest['items'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
