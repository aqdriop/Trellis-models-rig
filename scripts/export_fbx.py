#!/usr/bin/env python3
"""Exporta un GLB a FBX con Blender, preservando imágenes y skinning.

El perfil `roblox` escala la altura a unidades de escena configurables, añade una
reducción moderada de polígonos y mantiene armature/pesos. No renombra ni convierte
el esqueleto genérico UniRig a un rig Roblox R15.
"""

import argparse
import math
import sys
import traceback
from pathlib import Path

import bpy
from mathutils import Matrix, Vector
from mathutils.kdtree import KDTree

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.spatial_weights import blend_neighbor_weights, validate_vertex_weights  # noqa: E402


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


def _hierarchy_depth(obj) -> int:
    depth = 0
    parent = obj.parent
    visited = set()
    while parent is not None and parent not in visited:
        visited.add(parent)
        depth += 1
        parent = parent.parent
    return depth


def _scale_rigged_objects(meshes, armatures, target_height: float) -> float:
    """Escala uniformemente mesh y armature en espacio mundial, sin tocar sus vértices locales."""
    height = _world_height(meshes)
    if height <= 1e-8:
        raise RuntimeError("No se pudo medir la altura del modelo para aplicar el perfil Roblox.")
    factor = float(target_height) / height
    scale_matrix = Matrix.Diagonal((factor, factor, factor, 1.0))
    export_objects = meshes + armatures
    targets = {obj: scale_matrix @ obj.matrix_world.copy() for obj in export_objects}
    # Preserve the intended world transforms for parented meshes/armatures: move
    # hierarchy roots first, then place children at their captured target matrices.
    for obj in sorted(export_objects, key=_hierarchy_depth):
        obj.matrix_world = targets[obj]
    bpy.context.view_layer.update()
    return factor


def _scene_texture_count() -> int:
    return sum(
        1
        for material in bpy.data.materials
        if material.use_nodes
        for node in material.node_tree.nodes
        if node.type == "TEX_IMAGE" and node.image is not None
    )


def _scene_textured_material_count() -> int:
    return sum(
        1
        for material in bpy.data.materials
        if material.use_nodes and any(
            node.type == "TEX_IMAGE" and node.image is not None
            for node in material.node_tree.nodes
        )
    )


def _repair_and_normalize_skin(meshes, armatures, *, max_influences=4, max_distance_ratio=0.04):
    """Rellena pesos ausentes por interpolación local y normaliza como máximo cuatro.

    El límite espacial evita propagar pesos a través de huecos grandes. Las
    influencias existentes de cada malla se conservan salvo las que exceden el
    límite de cuatro, que se truncan por peso antes de normalizar.
    """
    bone_names = {bone.name for armature in armatures for bone in armature.data.bones}
    if not armatures or not bone_names:
        return {"repaired_vertices": 0, "weight_audit": None}
    points = [obj.matrix_world @ vertex.co for obj in meshes for vertex in obj.data.vertices]
    if not points:
        raise RuntimeError("No hay vértices para reparar pesos.")
    minimum = Vector((min(p.x for p in points), min(p.y for p in points), min(p.z for p in points)))
    maximum = Vector((max(p.x for p in points), max(p.y for p in points), max(p.z for p in points)))
    model_scale = max((maximum - minimum).x, (maximum - minimum).y, (maximum - minimum).z)
    if not math.isfinite(model_scale) or model_scale <= 1e-8:
        raise RuntimeError("No se pudo medir el modelo para interpolar pesos ausentes.")
    repair_radius = model_scale * float(max_distance_ratio)

    rows_by_object = []
    weighted_points = []
    weighted_values = []
    for obj in meshes:
        group_names = {group.index: group.name for group in obj.vertex_groups}
        rows = []
        for vertex in obj.data.vertices:
            weights = {}
            for assignment in vertex.groups:
                name = group_names.get(assignment.group)
                value = float(assignment.weight)
                if name in bone_names and value > 1e-8 and math.isfinite(value):
                    weights[name] = value
            rows.append(weights)
            if weights:
                weighted_points.append(obj.matrix_world @ vertex.co)
                weighted_values.append(weights)
        rows_by_object.append((obj, rows))
    if any(not row for _obj, rows in rows_by_object for row in rows) and not weighted_points:
        raise RuntimeError("La armature existe, pero no hay ningún vértice con pesos válidos para interpolar.")
    tree = None
    if weighted_points:
        tree = KDTree(len(weighted_points))
        for index, point in enumerate(weighted_points):
            tree.insert(point, index)
        tree.balance()

    repaired = 0
    audit_rows = []
    for obj, rows in rows_by_object:
        groups = {group.name: group for group in obj.vertex_groups if group.name in bone_names}
        for vertex, weights in zip(obj.data.vertices, rows):
            if not weights:
                neighbors = tree.find_n(obj.matrix_world @ vertex.co, min(4, len(weighted_values)))
                neighbors = [row for row in neighbors if float(row[2]) <= repair_radius]
                weights = blend_neighbor_weights(
                    [(float(distance), weighted_values[index]) for _point, index, distance in neighbors],
                    max_influences=max_influences,
                )
                if not weights:
                    raise RuntimeError(
                        f"No se pudo reparar localmente el vértice {vertex.index} de {obj.name}; "
                        f"el vecino ponderado está fuera del radio {repair_radius:.6g}."
                    )
                repaired += 1
            selected = sorted(weights.items(), key=lambda pair: (-pair[1], pair[0]))[: int(max_influences)]
            total = sum(value for _name, value in selected)
            if not math.isfinite(total) or total <= 0:
                raise RuntimeError(f"Pesos inválidos en el vértice {vertex.index} de {obj.name}.")
            normalized = {name: value / total for name, value in selected}
            selected_names = set(normalized)
            for assignment in list(vertex.groups):
                group_name = next((name for name, group in groups.items() if group.index == assignment.group), None)
                if group_name in bone_names and group_name not in selected_names:
                    groups[group_name].remove([vertex.index])
            for name, value in normalized.items():
                group = groups.get(name)
                if group is None:
                    group = obj.vertex_groups.new(name=name)
                    groups[name] = group
                group.add([vertex.index], float(value), "REPLACE")
            audit_rows.append(list(normalized.values()))
    audit = validate_vertex_weights(audit_rows, max_influences=max_influences, tolerance=1e-4)
    if not audit["weights_valid"]:
        raise RuntimeError(f"No se pudieron normalizar todas las influencias antes de exportar: {audit}")
    return {
        "repaired_vertices": repaired,
        "repair_radius": repair_radius,
        "weight_audit": audit,
    }


def _verify_exported_fbx(path: Path, *, require_skin: bool, require_uv: bool, require_texture: bool) -> dict:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.preferences.addon_enable(module="io_scene_fbx")
    result = bpy.ops.import_scene.fbx(filepath=str(path))
    if "FINISHED" not in result:
        raise RuntimeError(f"No se pudo reimportar el FBX para validarlo: {result}")
    meshes = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
    armatures = [obj for obj in bpy.context.scene.objects if obj.type == "ARMATURE"]
    vertex_count = sum(len(obj.data.vertices) for obj in meshes)
    weighted_vertices = 0
    weighted_groups = set()
    weight_rows = []
    uv_layers = sum(len(obj.data.uv_layers) for obj in meshes)
    bone_names = {bone.name for armature in armatures for bone in armature.data.bones}
    for obj in meshes:
        groups = {group.index: group.name for group in obj.vertex_groups}
        for vertex in obj.data.vertices:
            influences = [
                assignment for assignment in vertex.groups
                if assignment.weight > 1e-8 and groups.get(assignment.group) in bone_names
            ]
            if influences:
                weighted_vertices += 1
                weighted_groups.update(groups[assignment.group] for assignment in influences)
            weight_rows.append([float(assignment.weight) for assignment in influences])
    weight_audit = validate_vertex_weights(weight_rows, max_influences=4, tolerance=1e-4) if require_skin else None
    images = [image for image in bpy.data.images if image.source in {"FILE", "GENERATED"}]
    materials = list(bpy.data.materials)
    textured_material_count = _scene_textured_material_count()
    if not meshes:
        raise RuntimeError("El FBX reimportado no contiene geometría.")
    if require_skin and not armatures:
        raise RuntimeError("El FBX perdió la armature requerida.")
    if require_skin and vertex_count != weighted_vertices:
        raise RuntimeError(f"El FBX reimportado tiene {vertex_count - weighted_vertices} vértices sin pesos.")
    if require_skin and weight_audit and not weight_audit["weights_valid"]:
        raise RuntimeError(
            "El FBX reimportado tiene pesos inválidos: "
            f"{weight_audit['non_normalized_vertex_count']} vértices no normalizados y "
            f"{weight_audit['over_limit_vertex_count']} con más de cuatro influencias."
        )
    if require_skin and not bone_names:
        raise RuntimeError("El FBX reimportado contiene una armature vacía.")
    if require_uv and uv_layers == 0:
        raise RuntimeError("El FBX perdió las UV de la entrada.")
    if require_texture and (not images or textured_material_count == 0):
        raise RuntimeError("El FBX reimportado no conserva imágenes accesibles en un material texturizado.")
    unweighted_bones = sorted(bone_names - weighted_groups)
    metrics = {
        "bone_count": len(bone_names),
        "weighted_bone_count": len(bone_names & weighted_groups),
        "unweighted_bones": unweighted_bones,
        "vertex_count": vertex_count,
        "weighted_vertex_count": weighted_vertices,
        "zero_weight_vertex_count": vertex_count - weighted_vertices,
        "weights_normalized": bool(weight_audit["weights_valid"]) if weight_audit else None,
        "max_influences_observed": weight_audit["max_influences_observed"] if weight_audit else 0,
        "weight_sum_min": weight_audit["weight_sum_min"] if weight_audit else 0.0,
        "weight_sum_max": weight_audit["weight_sum_max"] if weight_audit else 0.0,
        "uv_layer_count": uv_layers,
        "material_count": len(materials),
        "textured_material_count": textured_material_count,
        "image_count": len(images),
        "skin_verified": bool(armatures) and vertex_count == weighted_vertices if require_skin else False,
    }
    print("TRELLIS_FBX_AUDIT " + str(metrics))
    return metrics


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
    source_has_uv = any(len(obj.data.uv_layers) > 0 for obj in meshes)
    source_has_textures = _scene_texture_count() > 0
    source_has_skin = bool(armatures)

    _apply_export_options(
        meshes,
        armatures,
        profile=profile,
        smooth_normals=bool(smooth_normals),
        target_height=target_height,
        decimate_ratio=decimate_ratio,
    )
    skin_repair = _repair_and_normalize_skin(meshes, armatures) if source_has_skin else None
    if skin_repair:
        print(
            "[fbx] Reparación/pesos previos a exportación: "
            f"reparados={skin_repair['repaired_vertices']}, "
            f"normalizados={skin_repair['weight_audit']['vertex_count']}, "
            f"máximo={skin_repair['weight_audit']['max_influences_observed']} influencias."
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
    audit = _verify_exported_fbx(
        destination,
        require_skin=source_has_skin,
        require_uv=source_has_uv,
        require_texture=source_has_textures,
    )
    if audit["unweighted_bones"]:
        print("[fbx] Huesos sin influencia directa: " + ", ".join(audit["unweighted_bones"]))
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
