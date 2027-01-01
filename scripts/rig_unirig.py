#!/usr/bin/env python3
"""Riggea un GLB con el código y checkpoints oficiales de UniRig.

Este orquestador llama a las fases oficiales (preparación/extracción, predicción de
esqueleto, skinning y merge). En T4 usa las configuraciones SDPA incluidas en este
proyecto; no genera una armature geométrica de respaldo si UniRig falla.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Iterable, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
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


def _read_glb_document(path: str | Path) -> dict:
    source = Path(path)
    try:
        with source.open("rb") as handle:
            header = handle.read(12)
            if len(header) != 12:
                raise UniRigRunError("GLB truncado: falta la cabecera.")
            magic, version, declared_length = struct.unpack("<4sII", header)
            if magic != b"glTF" or version != 2:
                raise UniRigRunError("La salida no es un GLB 2.0 válido.")
            chunk_header = handle.read(8)
            if len(chunk_header) != 8:
                raise UniRigRunError("GLB truncado: falta el chunk JSON.")
            chunk_length, chunk_type = struct.unpack("<I4s", chunk_header)
            if chunk_type != b"JSON" or chunk_length > declared_length - 20:
                raise UniRigRunError("El GLB no contiene un chunk JSON válido.")
            payload = handle.read(chunk_length)
            if len(payload) != chunk_length:
                raise UniRigRunError("GLB truncado: el chunk JSON está incompleto.")
            document = json.loads(payload.decode("utf-8").rstrip(" "))
            if not isinstance(document, dict):
                raise UniRigRunError("El chunk JSON del GLB no es un objeto glTF.")
            return document
    except UniRigRunError:
        raise
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, struct.error) as exc:
        raise UniRigRunError(f"No se pudo leer el GLB: {exc}") from exc


def _source_has_textures(path: Path) -> bool:
    if path.suffix.lower() == ".glb":
        try:
            document = _read_glb_document(path)
        except UniRigRunError:
            return False  # UniRig reportará el formato real al importar el modelo.
        return bool(document.get("textures") or document.get("images"))
    texture_suffixes = {".png", ".jpg", ".jpeg", ".tga", ".bmp", ".webp", ".tif", ".tiff"}
    try:
        return any(item.is_file() and item.suffix.lower() in texture_suffixes for item in path.parent.rglob("*"))
    except OSError:
        return False


def validate_rigged_glb(path: str | Path, *, require_texture: bool = False) -> dict:
    """Comprueba skinning glTF y, si se solicita, que sobrevivan sus texturas."""
    document = _read_glb_document(path)
    if require_texture and not (document.get("textures") or document.get("images")):
        raise UniRigRunError("La entrada tenía texturas, pero el GLB riggeado no conserva imágenes/texturas glTF.")
    skins = document.get("skins") or []
    meshes = document.get("meshes") or []
    nodes = document.get("nodes") or []
    if not all(isinstance(value, list) for value in (skins, meshes, nodes)):
        raise UniRigRunError("El GLB contiene arrays glTF mal formados para nodes/meshes/skins.")
    if not skins or not meshes:
        raise UniRigRunError("El GLB de salida no declara un skin o una malla glTF.")
    valid_skin_indices = {
        index
        for index, skin in enumerate(skins)
        if isinstance(skin, dict)
        and isinstance(skin.get("joints"), list)
        and skin["joints"]
        and all(isinstance(joint, int) and 0 <= joint < len(nodes) for joint in skin["joints"])
    }
    for node in nodes:
        if not isinstance(node, dict):
            continue
        skin_index = node.get("skin")
        mesh_index = node.get("mesh")
        if skin_index not in valid_skin_indices or not isinstance(mesh_index, int) or not 0 <= mesh_index < len(meshes):
            continue
        mesh = meshes[mesh_index]
        primitives = (mesh.get("primitives") or []) if isinstance(mesh, dict) else []
        if any(
            isinstance(primitive, dict)
            and isinstance(primitive.get("attributes"), dict)
            and {"JOINTS_0", "WEIGHTS_0"}.issubset(primitive["attributes"].keys())
            for primitive in primitives
        ):
            return document
    raise UniRigRunError(
        "El GLB no tiene un nodo de malla enlazado a un skin con joints y atributos JOINTS_0/WEIGHTS_0."
    )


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
        if input_suffix == ".fbx":
            for sidecar in source.parent.iterdir():
                if sidecar == source:
                    continue
                link = input_dir / sidecar.name
                try:
                    link.symlink_to(sidecar, target_is_directory=sidecar.is_dir())
                except FileExistsError:
                    pass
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
                "predict_skeleton.npz",
            ],
            cwd=root,
            env=env,
            log_path=log_dir / "skinning.log",
        )
        if not skin_fbx.is_file() or skin_fbx.stat().st_size == 0:
            raise UniRigRunError("UniRig no creó el FBX con los pesos de skinning predichos.")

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
            raise UniRigRunError(
                "El paso merge de UniRig terminó sin crear un GLB riggeado verificable. "
                "No se ha generado un rig aproximado."
            )
        validate_rigged_glb(destination, require_texture=_source_has_textures(source))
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
