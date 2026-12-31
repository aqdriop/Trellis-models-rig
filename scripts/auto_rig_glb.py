#!/usr/bin/env python3
"""CLI de compatibilidad para predecir rigging con UniRig.

Este nombre se conserva por compatibilidad con llamadas históricas. Ya no crea una
armature aproximada mediante la caja envolvente ni se ejecuta dentro de Blender:
llama al wrapper Python ``rigging.auto_rig_glb`` y exige el entorno UniRig configurado.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rigging import AutoRigError, auto_rig_glb  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="GLB texturizado de TRELLIS")
    parser.add_argument("--output", required=True, help="GLB con esqueleto/pesos UniRig")
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--keep-work", action="store_true")
    args = parser.parse_args(argv)
    try:
        result = auto_rig_glb(args.input, args.output, seed=args.seed, keep_work=args.keep_work)
    except AutoRigError as exc:
        print(f"Error UniRig: {exc}", file=sys.stderr)
        return 1
    print(f"GLB riggeado guardado: {result}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
