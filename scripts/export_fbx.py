#!/usr/bin/env python3
"""Exporta un GLB a FBX con Blender, preservando imágenes y skinning.

El perfil `roblox` escala la altura a unidades de escena configurables, añade una
reducción moderada de polígonos y mantiene armature/pesos. No renombra ni convierte
el esqueleto genérico UniRig a un rig Roblox R15.
"""

import argparse
import sys
import traceback
from pathlib import Path

import bpy
from mathutils import Matrix, Vector


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--profile", choices=("standard", "roblox"), default="standard")
    parser.add_argument("--smooth-normals", action="store_true")
    parser.add_argument("--target-height", type=float, default=None, help="Altura en unidades Blender (no una conversión Roblox verificada)")
    parser.add_argument("--decimate-ratio", type=float, default=None, help="Proporción de caras que se conserva, entre 0.1 y 1")
    return parser.parse_args(argv)


def _world_height(meshes) -> float:
    points = [obj.matrix_world @ Vector(corner) for obj in meshes for corner in obj.bound_box]
    if not points:
        return 0.0
    return max(point.z for point in points) - min(point.z for point in points)


def _scale_rigged_objects(meshes, armatures, target_height: float) -> float:
    """Escala uniformemente mesh y armature en espacio mundial, sin tocar sus vértices locales."""
    height = _world_height(meshes)
    if height <= 1e-8:
        raise RuntimeError("No se pudo medir la altura del modelo para aplicar el perfil Roblox.")
    factor = float(target_height) / height
    scale_matrix = Matrix.Diagonal((factor, factor, factor, 1.0))
    export_objects = meshes + armatures
    world_matrices = {obj: obj.matrix_world.copy() for obj in export_objects}
    for obj, matrix in world_matrices.items():
        obj.matrix_world = scale_matrix @ matrix
    bpy.context.view_layer.update()
    return factor


def _apply_export_options(meshes, armatures, *, profile, smooth_normals, target_height, decimate_ratio):
    if profile not in {"standard", "roblox"}:
        raise ValueError("profile debe ser standard o roblox.")
    if profile == "roblox":
        if target_height is None:
            target_height = 5.5
        if decimate_ratio is None:
            decimate_ratio = 0.9
        scale_factor = _scale_rigged_objects(meshes, armatures, target_height)
        print(f"[fbx] Perfil Roblox: altura Blender={target_height:g}, escala uniforme={scale_factor:.6g}.")
    if target_height is not None and float(target_height) <= 0:
        raise ValueError("target_height debe ser positivo.")
    if decimate_ratio is not None and not 0.1 <= float(decimate_ratio) <= 1.0:
        raise ValueError("decimate_ratio debe estar entre 0.1 y 1.0.")
    if decimate_ratio is not None and float(decimate_ratio) < 1.0:
        for index, obj in enumerate(meshes, start=1):
            modifier = obj.modifiers.new(name=f"RobloxDecimate{index}", type="DECIMATE")
            modifier.decimate_type = "COLLAPSE"
            modifier.ratio = float(decimate_ratio)
    if smooth_normals:
        # Cambia solamente la interpolación de normales; no añade subdivisión ni
        # mueve vértices, por lo que no deforma la geometría facial.
        for obj in meshes:
            for polygon in obj.data.polygons:
                polygon.use_smooth = True
        print("[fbx] Sombreado suave activado; las posiciones de vértices no se modifican.")


def export(
    input_path: str | Path,
    output_path: str | Path,
    *,
    profile: str = "standard",
    smooth_normals: bool = False,
    target_height: float | None = None,
    decimate_ratio: float | None = None,
) -> Path:
    source = Path(input_path).expanduser().resolve()
    destination = Path(output_path).expanduser().resolve()
    if not source.is_file() or source.suffix.lower() != ".glb":
        raise ValueError(f"La entrada debe ser un GLB existente: {source}")
    if destination.suffix.lower() != ".fbx":
        raise ValueError(f"La salida debe terminar en .fbx: {destination}")
    if source == destination:
        raise ValueError("La entrada y la salida no pueden ser el mismo archivo.")
    if profile not in {"standard", "roblox"}:
        raise ValueError("profile debe ser standard o roblox.")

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

    _apply_export_options(
        meshes,
        armatures,
        profile=profile,
        smooth_normals=bool(smooth_normals),
        target_height=target_height,
        decimate_ratio=decimate_ratio,
    )

    # El GLB suele traer imágenes empacadas; empaquetamos también las que Blender
    # haya dejado como rutas para que el FBX no dependa de una carpeta temporal.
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
        global_scale=1.0,
        axis_forward="-Z",
        axis_up="Y",
        path_mode="COPY",
        embed_textures=True,
    )
    if "FINISHED" not in result:
        raise RuntimeError(f"El exportador FBX de Blender no terminó correctamente: {result}")
    if not destination.is_file() or destination.stat().st_size == 0:
        raise RuntimeError("Blender no creó un FBX de salida no vacío.")
    print(f"TRELLIS_FBX_OK profile={profile} {destination}")
    return destination


def main():
    args = parse_args()
    try:
        export(
            args.input,
            args.output,
            profile=args.profile,
            smooth_normals=args.smooth_normals,
            target_height=args.target_height,
            decimate_ratio=args.decimate_ratio,
        )
    except Exception:
        traceback.print_exc()
        raise SystemExit(1)


if __name__ == "__main__":
    main()
