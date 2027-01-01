#!/usr/bin/env python3
"""Generación local por lotes con los pesos oficiales de Microsoft TRELLIS.

Se ejecuta dentro del entorno ``trellis-venv`` creado por colab/setup_colab.sh.
No inicia Gradio ni abre un servidor. La salida incluye GLB texturizado, FBX y,
si se solicita y UniRig está disponible, variantes riggeadas con su esqueleto.
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import sys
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
    # `simplify` más cerca de 1 conserva más geometría; cada perfil puede bajar
    # una vez los pasos y la textura si la T4 no dispone de VRAM suficiente.
    "rapido": {"steps": 8, "texture_size": 512, "simplify": 0.75},
    "equilibrado": {"steps": 12, "texture_size": 1024, "simplify": 0.95},
    "alta_calidad": {"steps": 16, "texture_size": 2048, "simplify": 0.99},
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


def _write_archive(output_dir: Path, archive_path: Path, manifest: dict[str, Any]) -> Path:
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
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
    retry_steps = max(6, int(steps * 2 / 3))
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
            if not target.is_file() or target.stat().st_size == 0:
                raise RuntimeError("TRELLIS terminó la conversión sin crear el GLB.")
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
    steps = int(settings["steps"])
    if texture_size not in (512, 1024, 2048):
        raise ValueError("texture_size debe ser 512, 1024 o 2048.")
    if not 0.5 <= simplify <= 0.99:
        raise ValueError("simplify debe estar entre 0.50 y 0.99.")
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
        "simplify": float(simplify),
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


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", nargs="+", required=True, help="Una o varias imágenes locales")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model", default=OFFICIAL_TRELLIS_MODEL)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--profile", choices=tuple(QUALITY_PROFILES), default="equilibrado")
    parser.add_argument("--texture-size", type=int, choices=(512, 1024, 2048), default=None)
    parser.add_argument("--simplify", type=float, default=None)
    parser.add_argument("--export-profile", choices=("standard", "roblox"), default="standard")
    parser.add_argument("--smooth-normals", action="store_true", help="Suaviza solo las normales; no mueve vértices")
    parser.add_argument("--export-target-height", type=float, default=None)
    parser.add_argument("--export-decimate-ratio", type=float, default=None)
    parser.add_argument("--auto-rig", action="store_true", help="Predice esqueleto genérico y skinning con UniRig")
    parser.add_argument("--keep-unirig-work", action="store_true", help="Conserva intermedios de UniRig para depurar")
    args = parser.parse_args(argv)
    try:
        archive, manifest = generate_batch(
            args.input,
            args.output_dir,
            model_name=args.model,
            seed=args.seed,
            profile=args.profile,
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
