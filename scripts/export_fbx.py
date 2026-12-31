#!/usr/bin/env python3
"""Exporta un GLB a FBX usando Blender en segundo plano, copiando/embebiendo texturas."""

import argparse
import sys
import traceback
from pathlib import Path

import bpy


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    return parser.parse_args(argv)


def export(input_path: str | Path, output_path: str | Path) -> Path:
    source = Path(input_path).expanduser().resolve()
    destination = Path(output_path).expanduser().resolve()
    if not source.is_file() or source.suffix.lower() != ".glb":
        raise ValueError(f"La entrada debe ser un GLB existente: {source}")
    if destination.suffix.lower() != ".fbx":
        raise ValueError(f"La salida debe terminar en .fbx: {destination}")
    if source == destination:
        raise ValueError("La entrada y la salida no pueden ser el mismo archivo.")

    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.unlink(missing_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.preferences.addon_enable(module="io_scene_fbx")
    result = bpy.ops.import_scene.gltf(filepath=str(source))
    if "FINISHED" not in result:
        raise RuntimeError(f"Blender no pudo importar el GLB: {result}")

    meshes = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
    armatures = [obj for obj in bpy.context.scene.objects if obj.type == "ARMATURE"]
    if not meshes:
        raise RuntimeError("El GLB importado no contiene objetos de tipo MESH.")

    # El GLB suele traer imágenes empacadas; empaquetamos también las que Blender
    # haya dejado como rutas para que FBX no dependa de una carpeta temporal.
    for image in bpy.data.images:
        if image.source == "FILE" and not image.packed_file:
            try:
                image.pack()
            except Exception as exc:  # noqa: BLE001 - se continúa para reportar el nombre
                print(f"[fbx] Aviso: no se pudo empaquetar {image.name}: {exc}")

    for obj in bpy.context.selected_objects:
        obj.select_set(False)
    export_objects = meshes + armatures
    for obj in export_objects:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = armatures[0] if armatures else meshes[0]
    bpy.context.view_layer.update()

    result = bpy.ops.export_scene.fbx(
        filepath=str(destination),
        use_selection=True,
        object_types={"MESH", "ARMATURE"},
        use_mesh_modifiers=True,
        use_armature_deform_only=True,
        add_leaf_bones=False,
        bake_anim=False,
        apply_unit_scale=True,
        axis_forward="-Z",
        axis_up="Y",
        path_mode="COPY",
        embed_textures=True,
    )
    if "FINISHED" not in result:
        raise RuntimeError(f"El exportador FBX de Blender no terminó correctamente: {result}")
    if not destination.is_file() or destination.stat().st_size == 0:
        raise RuntimeError("Blender no creó un FBX de salida no vacío.")
    print(f"TRELLIS_FBX_OK {destination}")
    return destination


def main():
    args = parse_args()
    try:
        export(args.input, args.output)
    except Exception:
        traceback.print_exc()
        raise SystemExit(1)


if __name__ == "__main__":
    main()
