"""Wrappers para el rigging con UniRig y la exportación FBX con Blender.

No se crean esqueletos geométricos aproximados. Si UniRig no está instalado o falla,
se conserva el GLB original y se comunica el error al llamador.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Optional, Union

PathLike = Union[str, os.PathLike[str]]
PROJECT_ROOT = Path(__file__).resolve().parent
UNIRIG_SCRIPT = PROJECT_ROOT / "scripts" / "rig_unirig.py"
FBX_SCRIPT = PROJECT_ROOT / "scripts" / "export_fbx.py"
DEFAULT_TIMEOUT_SECONDS = 45 * 60


class AutoRigError(RuntimeError):
    """Raised when UniRig cannot produce a skinned GLB."""


def _output_tail(stdout: object, stderr: object, limit: int = 35) -> str:
    parts = []
    for value in (stdout, stderr):
        if isinstance(value, bytes):
            value = value.decode("utf-8", errors="replace")
        if value:
            parts.extend(str(value).splitlines())
    return "\n".join(parts[-limit:])


def _resolve_unirig() -> tuple[str, Path]:
    root_value = os.environ.get("UNIRIG_ROOT")
    python_value = os.environ.get("UNIRIG_PYTHON")
    if not root_value:
        raise AutoRigError(
            "El auto-rigging requiere UniRig. En Colab, ejecuta primero la instalación "
            "de TRELLIS + UniRig; localmente define UNIRIG_ROOT y UNIRIG_PYTHON."
        )
    root = Path(os.path.expandvars(os.path.expanduser(root_value))).resolve()
    if not (root / "run.py").is_file():
        raise AutoRigError(f"UNIRIG_ROOT no contiene el checkout oficial de UniRig: {root}")
    if python_value:
        candidate = Path(os.path.expandvars(os.path.expanduser(python_value))).resolve()
        if not candidate.is_file():
            raise AutoRigError(f"No se encontró UNIRIG_PYTHON: {candidate}")
        return str(candidate), root
    located = shutil.which("python")
    if located and Path(located).resolve().parent == (root.parent / "unirig-venv" / "bin").resolve():
        return located, root
    raise AutoRigError(
        "No se encontró el Python aislado de UniRig. Define UNIRIG_PYTHON con la ruta "
        "a unirig-venv/bin/python."
    )


def _resolve_blender(executable: Optional[str] = None) -> str:
    configured = executable or os.environ.get("BLENDER_BIN") or os.environ.get("BLENDER")
    if configured:
        candidate = os.path.expandvars(os.path.expanduser(configured))
        candidate_path = Path(candidate)
        if candidate_path.is_file():
            return str(candidate_path.resolve())
        located = shutil.which(candidate)
        if located:
            return located
        raise AutoRigError(
            f"No se encontró Blender en {candidate!r}. Define BLENDER_BIN con la ruta "
            "al ejecutable de Blender o añade blender a PATH."
        )
    located = shutil.which("blender")
    if located:
        return located
    raise AutoRigError("No se encontró Blender. Instálalo o define BLENDER_BIN.")


def _run_checked(command, *, timeout, failure_label: str) -> subprocess.CompletedProcess:
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout,
            check=False,
            env=os.environ.copy(),
        )
    except subprocess.TimeoutExpired as exc:
        tail = _output_tail(exc.stdout, exc.stderr)
        details = f"\nSalida reciente:\n{tail}" if tail else ""
        raise AutoRigError(f"{failure_label}: se agotó el límite de {timeout} segundos.{details}") from exc
    except OSError as exc:
        raise AutoRigError(f"{failure_label}: no se pudo iniciar el proceso: {exc}") from exc
    if result.returncode != 0:
        tail = _output_tail(result.stdout, result.stderr)
        details = f"\nSalida reciente:\n{tail}" if tail else ""
        raise AutoRigError(f"{failure_label}: el proceso terminó con código {result.returncode}.{details}")
    return result


def auto_rig_glb(
    input_path: PathLike,
    output_path: PathLike,
    *,
    timeout: Optional[float] = DEFAULT_TIMEOUT_SECONDS,
    seed: int = 12345,
    keep_work: bool = False,
) -> Path:
    """Predice esqueleto y pesos de skinning con los checkpoints oficiales UniRig.

    El código UniRig requiere un entorno Python separado (Python 3.11 en el setup de
    Colab). El wrapper no ofrece una armature geométrica de fallback.
    """
    source = Path(input_path).expanduser().resolve()
    destination = Path(output_path).expanduser().resolve()
    if not source.is_file() or source.suffix.lower() != ".glb":
        raise AutoRigError(f"La entrada debe ser un GLB existente: {source}")
    if destination.suffix.lower() != ".glb" or source == destination:
        raise AutoRigError("La salida debe ser un .glb distinto del archivo de entrada.")
    if not UNIRIG_SCRIPT.is_file():
        raise AutoRigError(f"No se encontró el orquestador de UniRig: {UNIRIG_SCRIPT}")
    if timeout is not None and timeout <= 0:
        raise ValueError("timeout debe ser positivo o None")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.unlink(missing_ok=True)
    python, root = _resolve_unirig()
    command = [
        python,
        str(UNIRIG_SCRIPT),
        "--input",
        str(source),
        "--output",
        str(destination),
        "--unirig-root",
        str(root),
        "--seed",
        str(int(seed)),
    ]
    if keep_work:
        command.append("--keep-work")
    try:
        result = _run_checked(command, timeout=timeout, failure_label="UniRig")
    except Exception:
        destination.unlink(missing_ok=True)
        raise
    if not destination.is_file() or destination.stat().st_size == 0:
        destination.unlink(missing_ok=True)
        tail = _output_tail(result.stdout, result.stderr)
        details = f"\nSalida reciente:\n{tail}" if tail else ""
        raise AutoRigError(f"UniRig no creó un GLB riggeado verificable.{details}")
    return destination


def export_fbx(
    input_path: PathLike,
    output_path: PathLike,
    *,
    blender_executable: Optional[str] = None,
    timeout: Optional[float] = 5 * 60,
) -> Path:
    """Exporta un GLB (riggeado o no) a FBX con texturas copiadas/embebidas."""
    source = Path(input_path).expanduser().resolve()
    destination = Path(output_path).expanduser().resolve()
    if not source.is_file() or source.suffix.lower() != ".glb":
        raise AutoRigError(f"La entrada para FBX debe ser un GLB existente: {source}")
    if destination.suffix.lower() != ".fbx":
        raise AutoRigError(f"La salida debe ser un archivo .fbx: {destination}")
    if not FBX_SCRIPT.is_file():
        raise AutoRigError(f"No se encontró el script de exportación FBX: {FBX_SCRIPT}")
    if timeout is not None and timeout <= 0:
        raise ValueError("timeout debe ser positivo o None")
    blender = _resolve_blender(blender_executable)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.unlink(missing_ok=True)
    command = [
        blender,
        "--background",
        "--factory-startup",
        "--python",
        str(FBX_SCRIPT),
        "--",
        "--input",
        str(source),
        "--output",
        str(destination),
    ]
    try:
        _run_checked(command, timeout=timeout, failure_label="Exportación FBX")
    except Exception:
        destination.unlink(missing_ok=True)
        raise
    if not destination.is_file() or destination.stat().st_size == 0:
        destination.unlink(missing_ok=True)
        raise AutoRigError("Blender terminó sin crear un FBX de salida no vacío.")
    return destination
