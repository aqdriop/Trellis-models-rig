#!/usr/bin/env python3
"""Continúa desde GLB ya generados: UniRig y Blender en procesos independientes.

Cada cambio de fase se escribe atómicamente en manifest.json y se vuelve a empaquetar.
Si el runtime se interrumpe, volver a ejecutar con el mismo output-dir reutiliza los
GLB/rig/FBX validados y continúa desde el último artefacto disponible.
"""

from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rigging import AutoRigError, auto_rig_glb, export_fbx  # noqa: E402
from scripts.rig_unirig import summarize_rigged_glb  # noqa: E402


def _write_manifest(output: Path, manifest: dict[str, Any]) -> None:
    target = output / "manifest.json"
    temporary = output / "manifest.json.tmp"
    temporary.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(target)


def _write_archive(output: Path, manifest: dict[str, Any]) -> Path:
    _write_manifest(output, manifest)
    archive_path = output.parent / f"{output.name}.zip"
    archive_path.unlink(missing_ok=True)
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(output.rglob("*")):
            if path.is_file() and path != archive_path and not path.name.endswith(".tmp"):
                archive.write(path, path.relative_to(output).as_posix())
    return archive_path


def _load_rig_report(path: Path, *, require_texture: bool) -> dict[str, Any]:
    metrics = summarize_rigged_glb(path, require_texture=require_texture)
    report_path = path.with_name(path.stem + ".rig_summary.json")
    if report_path.is_file():
        try:
            details = json.loads(report_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            details = {}
        if isinstance(details, dict):
            metrics.update({key: details[key] for key in ("merge_method", "official_merge_fallback_reason", "spatial_correspondence", "deformation_checks") if key in details})
    return metrics


def finalize_run(
    output_dir: str | Path,
    *,
    auto_rig: bool = True,
    seed: int = 0,
    profile: str = "standard",
    smooth_normals: bool = False,
    target_height: float | None = None,
    decimate_ratio: float | None = None,
) -> tuple[Path, dict[str, Any]]:
    output = Path(output_dir).expanduser().resolve()
    manifest_path = output / "manifest.json"
    if not output.is_dir() or not manifest_path.is_file():
        raise FileNotFoundError(f"No se encontró output-dir con manifest de generación: {output}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    items = manifest.get("items")
    if not isinstance(items, list):
        raise ValueError("manifest.json debe contener una lista items.")
    export_signature = {
        "profile": profile,
        "smooth_normals": bool(smooth_normals),
        "target_height": target_height,
        "decimate_ratio": decimate_ratio,
    }
    rig_signature = {"auto_rig": bool(auto_rig), "seed": int(seed)}
    for item in items:
        if not isinstance(item, dict) or item.get("generation_status") != "ok":
            continue
        trellis_name = item.get("trellis_glb") or item.get("final_glb")
        if not trellis_name:
            candidates = sorted(output.glob("*_trellis.glb"))
            if len(candidates) == 1:
                trellis_name = candidates[0].name
            else:
                item["finalization_status"] = "no se pudo resolver el GLB de entrada"
                _write_archive(output, manifest)
                continue
        trellis_glb = output / str(trellis_name)
        if not trellis_glb.is_file() or trellis_glb.stat().st_size == 0:
            item["finalization_status"] = f"falta el GLB intermedio: {trellis_glb.name}"
            _write_archive(output, manifest)
            continue
        base = trellis_glb.name.removesuffix("_trellis.glb")
        final_glb = trellis_glb
        rigged_glb = output / f"{base}_rigged.glb"
        if auto_rig:
            already_valid = False
            if item.get("rigging_status", "").startswith("ok:") and rigged_glb.is_file():
                try:
                    already_valid = bool(_load_rig_report(rigged_glb, require_texture=True))
                except Exception:
                    already_valid = False
            elif rigged_glb.is_file():
                try:
                    metrics = _load_rig_report(rigged_glb, require_texture=True)
                    item["rigging_metrics"] = metrics
                    item["rigging_status"] = "ok: artefacto UniRig recuperado tras interrupción y validado"
                    item["rigging_signature"] = rig_signature
                    if metrics.get("unweighted_hand_or_digit_bones"):
                        item["hand_warning"] = "Huesos de mano/dedos sin influencia: " + ", ".join(metrics["unweighted_hand_or_digit_bones"])
                    else:
                        item.pop("hand_warning", None)
                    item["files"] = sorted(set(item.get("files", [])) | {rigged_glb.name})
                    already_valid = True
                    _write_archive(output, manifest)
                except Exception:
                    already_valid = False
            if already_valid and item.get("rigging_signature") == rig_signature:
                final_glb = rigged_glb
            else:
                try:
                    auto_rig_glb(trellis_glb, rigged_glb, seed=int(item.get("seed", seed)), keep_work=False)
                    metrics = _load_rig_report(rigged_glb, require_texture=True)
                    item["rigging_metrics"] = metrics
                    item["rigging_status"] = "ok: UniRig; bones/pesos/UV/textura comprobados"
                    item["rigging_signature"] = rig_signature
                    item["files"] = sorted(set(item.get("files", [])) | {rigged_glb.name})
                    final_glb = rigged_glb
                    if metrics.get("unweighted_hand_or_digit_bones"):
                        item["hand_warning"] = "Huesos de mano/dedos sin influencia: " + ", ".join(metrics["unweighted_hand_or_digit_bones"])
                    else:
                        item.pop("hand_warning", None)
                    _write_archive(output, manifest)
                except Exception as exc:
                    item["rigging_status"] = f"falló: {type(exc).__name__}: {exc}"
                    item["rigging_metrics"] = {}
                    item["final_glb"] = trellis_glb.name
                    print(f"[{item.get('input_name', trellis_glb.name)}] UniRig falló; se conserva el GLB original.", file=sys.stderr, flush=True)
                    _write_archive(output, manifest)
        else:
            item["rigging_status"] = "no solicitado"
            item["final_glb"] = trellis_glb.name
            final_glb = trellis_glb
            _write_archive(output, manifest)

        item["final_glb"] = final_glb.name
        fbx_suffix = "_rigged.fbx" if final_glb == rigged_glb else "_static.fbx"
        fbx_path = output / f"{base}{fbx_suffix}"
        if item.get("fbx_status", "").startswith("ok:") and item.get("export_signature") == export_signature and fbx_path.is_file():
            item["finalization_status"] = "completado; se reutilizaron artefactos validados"
            continue
        try:
            export_fbx(
                final_glb,
                fbx_path,
                profile=profile,
                smooth_normals=smooth_normals,
                target_height=target_height,
                decimate_ratio=decimate_ratio,
            )
            item["fbx_status"] = "ok: Blender reimportó y verificó huesos/pesos/UV/texturas aplicables"
            item["export_signature"] = export_signature
            item["files"] = sorted(set(item.get("files", [])) | {fbx_path.name})
        except Exception as exc:
            item["fbx_status"] = f"falló: {type(exc).__name__}: {exc}"
        item["finalization_status"] = "completado" if item["fbx_status"].startswith("ok:") else "parcial; revisa el estado FBX"
        _write_archive(output, manifest)
    manifest["finalization"] = {
        "auto_rig": bool(auto_rig),
        "seed": int(seed),
        "export": export_signature,
        "process_isolation": "generation, UniRig y Blender son procesos separados",
    }
    archive_path = _write_archive(output, manifest)
    return archive_path, manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--auto-rig", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--profile", choices=("standard", "roblox"), default="standard")
    parser.add_argument("--smooth-normals", action="store_true")
    parser.add_argument("--target-height", type=float, default=None)
    parser.add_argument("--decimate-ratio", type=float, default=None)
    args = parser.parse_args(argv)
    try:
        archive, manifest = finalize_run(
            args.output_dir,
            auto_rig=args.auto_rig,
            seed=args.seed,
            profile=args.profile,
            smooth_normals=args.smooth_normals,
            target_height=args.target_height,
            decimate_ratio=args.decimate_ratio,
        )
    except Exception as exc:
        print(f"Error al finalizar generación: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    failed = sum(
        1 for item in manifest.get("items", [])
        if item.get("generation_status") != "ok" or str(item.get("fbx_status", "")).startswith("falló:")
    )
    print(f"ZIP guardado: {archive}; entradas con fases no completadas: {failed}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
