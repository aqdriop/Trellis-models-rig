#!/usr/bin/env python3
"""Une el GLB original con el FBX skinned de UniRig dentro de Blender externo.

Este es un fallback de `src.inference.merge`, no un generador de rig. Reusa la
armature y los pesos oficiales de UniRig y conserva la malla, UV y materiales del
modelo original. Antes de transferir pesos valida la distancia entre superficies.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import traceback
from pathlib import Path

import bpy
from mathutils import Matrix, Vector
from mathutils.kdtree import KDTree

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.spatial_weights import (  # noqa: E402
    blend_neighbor_weights,
    bone_influence_report,
    validate_correspondence,
    validate_vertex_weights,
)


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="GLB/FBX original con UV/materiales/texturas")
    parser.add_argument("--rigged-fbx", required=True, help="FBX de skinning generado por UniRig")
    parser.add_argument("--output", required=True, help="GLB con malla original y rig UniRig")
    parser.add_argument("--summary", required=True, help="JSON de correspondencia, pesos y deformaciones")
    parser.add_argument("--max-distance-ratio", type=float, default=0.04)
    parser.add_argument("--neighbors", type=int, default=4)
    parser.add_argument("--smooth-normals", action="store_true")
    return parser.parse_args(argv)


def _import_model(path: Path) -> None:
    suffix = path.suffix.lower()
    if suffix == ".glb":
        result = bpy.ops.import_scene.gltf(filepath=str(path))
    elif suffix == ".fbx":
        result = bpy.ops.import_scene.fbx(filepath=str(path))
    else:
        raise RuntimeError(f"Formato no admitido en Blender: {path.suffix}")
    if "FINISHED" not in result:
        raise RuntimeError(f"Blender no pudo importar {path}: {result}")


def _world_points(meshes):
    return [obj.matrix_world @ vertex.co for obj in meshes for vertex in obj.data.vertices]


def _bounds(points):
    if not points:
        raise RuntimeError("La malla no contiene vértices para alinear.")
    minimum = Vector((min(point.x for point in points), min(point.y for point in points), min(point.z for point in points)))
    maximum = Vector((max(point.x for point in points), max(point.y for point in points), max(point.z for point in points)))
    extent = maximum - minimum
    scale = max(extent.x, extent.y, extent.z)
    if scale <= 1e-8:
        raise RuntimeError("La geometría tiene una extensión nula.")
    return minimum, maximum, scale


def _hierarchy_depth(obj):
    depth = 0
    parent = obj.parent
    visited = set()
    while parent is not None and parent not in visited:
        visited.add(parent)
        depth += 1
        parent = parent.parent
    return depth


def _align_rig(source_meshes, rig_meshes, rig_armature):
    source_min, source_max, source_scale = _bounds(_world_points(source_meshes))
    rig_min, rig_max, rig_scale = _bounds(_world_points(rig_meshes))
    factor = source_scale / rig_scale
    source_center = (source_min + source_max) * 0.5
    rig_center = (rig_min + rig_max) * 0.5
    transform = Matrix.Translation(source_center - rig_center * factor) @ Matrix.Scale(factor, 4)
    targets = {obj: transform @ obj.matrix_world.copy() for obj in [rig_armature, *rig_meshes]}
    # Set parent objects first and restore each child's intended world matrix. Doing
    # this in arbitrary order would apply the scale twice to parented FBX meshes.
    for obj in sorted(targets, key=_hierarchy_depth):
        obj.matrix_world = targets[obj]
    bpy.context.view_layer.update()
    return source_scale


def _vertex_bone_weights(obj, vertex, group_names, bone_names):
    values = {}
    for assignment in vertex.groups:
        name = group_names.get(assignment.group)
        weight = float(assignment.weight)
        if name in bone_names and math.isfinite(weight) and weight > 1e-8:
            values[name] = weight
    return values


def _build_tree(rig_meshes, bone_names):
    count = sum(len(obj.data.vertices) for obj in rig_meshes)
    if count < 1:
        raise RuntimeError("El FBX de UniRig no contiene vértices con pesos.")
    tree = KDTree(count)
    lookup = [None] * count
    weighted_points = []
    weighted_lookup = []
    index = 0
    for obj in rig_meshes:
        groups = {group.index: group.name for group in obj.vertex_groups}
        for vertex in obj.data.vertices:
            point = obj.matrix_world @ vertex.co
            tree.insert(point, index)
            lookup[index] = (obj, vertex, groups, bone_names)
            values = _vertex_bone_weights(obj, vertex, groups, bone_names)
            if values:
                weighted_points.append(point.copy())
                weighted_lookup.append(values)
            index += 1
    tree.balance()
    if not weighted_points:
        raise RuntimeError("El FBX de UniRig tiene geometría, pero ningún vértice contiene pesos de huesos válidos.")
    weighted_tree = KDTree(len(weighted_points))
    for weighted_index, point in enumerate(weighted_points):
        weighted_tree.insert(point, weighted_index)
    weighted_tree.balance()
    return tree, lookup, weighted_tree, weighted_lookup


def _neighbor_weights(neighbors, lookup):
    result = []
    for _coordinate, index, distance in neighbors:
        obj, vertex, group_names, bone_names = lookup[index]
        result.append((float(distance), _vertex_bone_weights(obj, vertex, group_names, bone_names)))
    return result


def _transfer_weights(
    source_meshes,
    tree,
    lookup,
    weighted_tree,
    weighted_lookup,
    armature,
    neighbors,
    scale,
    max_distance_ratio,
):
    bone_names = {bone.name for bone in armature.data.bones}
    source_points = _world_points(source_meshes)
    nearest_distances = [float(tree.find(point)[2]) for point in source_points]
    correspondence = validate_correspondence(
        nearest_distances,
        model_scale=scale,
        max_distance_ratio=max_distance_ratio,
    )

    # First collect and validate every assignment before replacing any source groups.
    # If the 42-ish zero-influence vertices seen in real FBX imports occur, their
    # weights are interpolated only from nearby, already validated UniRig vertices.
    repair_radius = float(scale) * float(max_distance_ratio)
    prepared = []
    repaired_vertices = 0
    max_repair_distance = 0.0
    zero_weight_vertices = 0
    total_vertices = 0
    assigned_rows = []
    for obj in source_meshes:
        object_weights = []
        for vertex in obj.data.vertices:
            world = obj.matrix_world @ vertex.co
            nearby = tree.find_n(world, min(int(neighbors), len(lookup)))
            nearby = [row for row in nearby if float(row[2]) <= repair_radius]
            merged = blend_neighbor_weights(_neighbor_weights(nearby, lookup), max_influences=4)
            if not merged:
                fallback = weighted_tree.find_n(world, min(int(neighbors), len(weighted_lookup)))
                fallback = [row for row in fallback if float(row[2]) <= repair_radius]
                merged = blend_neighbor_weights(
                    [(float(distance), weighted_lookup[index]) for _coordinate, index, distance in fallback],
                    max_influences=4,
                )
                if merged:
                    repaired_vertices += 1
                    max_repair_distance = max(max_repair_distance, min(float(row[2]) for row in fallback))
            if not merged:
                zero_weight_vertices += 1
                object_weights.append({})
                assigned_rows.append([])
            else:
                object_weights.append(merged)
                assigned_rows.append(list(merged.values()))
            total_vertices += 1
        prepared.append((obj, object_weights))
    if zero_weight_vertices:
        raise RuntimeError(
            f"La transferencia dejó {zero_weight_vertices} vértices sin pesos incluso tras interpolación local "
            f"validada (radio máximo {repair_radius:.6g}); no se exporta."
        )
    weight_audit = validate_vertex_weights(assigned_rows, max_influences=4, tolerance=1e-4)
    if not weight_audit["weights_valid"]:
        raise RuntimeError(f"La transferencia no produjo pesos normalizados de hasta cuatro influencias: {weight_audit}")

    weighted_bones = set()
    for obj, object_weights in prepared:
        for group in list(obj.vertex_groups):
            obj.vertex_groups.remove(group)
        groups = {name: obj.vertex_groups.new(name=name) for name in sorted(bone_names)}
        for vertex, weights in zip(obj.data.vertices, object_weights):
            for name, weight in weights.items():
                groups[name].add([vertex.index], float(weight), "REPLACE")
                weighted_bones.add(name)

    for obj in source_meshes:
        for modifier in list(obj.modifiers):
            if modifier.type == "ARMATURE":
                obj.modifiers.remove(modifier)
        modifier = obj.modifiers.new(name="UniRigArmature", type="ARMATURE")
        modifier.object = armature
    report = bone_influence_report(bone_names, weighted_bones)
    report.update({
        "interpolated_vertices": repaired_vertices,
        "max_interpolation_distance": max_repair_distance,
        "interpolation_radius": repair_radius,
        "weight_audit": weight_audit,
    })
    return correspondence, report, total_vertices, zero_weight_vertices


def _evaluated_coords(meshes):
    depsgraph = bpy.context.evaluated_depsgraph_get()
    result = []
    for obj in meshes:
        evaluated = obj.evaluated_get(depsgraph)
        mesh = evaluated.to_mesh()
        try:
            result.append([evaluated.matrix_world @ vertex.co for vertex in mesh.vertices])
        finally:
            evaluated.to_mesh_clear()
    return result


def _max_motion(before, after):
    return max(
        (after_obj[index] - before_obj[index]).length
        for before_obj, after_obj in zip(before, after)
        for index in range(min(len(before_obj), len(after_obj)))
    ) if before else 0.0


def _deformation_checks(armature, meshes, weighted_names):
    patterns = {
        "shoulders": re.compile(r"shoulder|clavicle|collar|upper.?arm", re.I),
        "elbows": re.compile(r"elbow|forearm|lower.?arm", re.I),
        "knees": re.compile(r"knee|calf|shin|lower.?leg", re.I),
        "wrists": re.compile(r"wrist|hand", re.I),
    }
    checks = {}
    for region, pattern in patterns.items():
        candidates = [bone.name for bone in armature.data.bones if pattern.search(bone.name)]
        weighted = [name for name in candidates if name in weighted_names]
        if not candidates:
            checks[region] = {"status": "no_detectado", "bones": [], "note": "No se reconoció el nombre anatómico; no se afirma deformación."}
            continue
        if not weighted:
            checks[region] = {"status": "sin_influencia_directa", "bones": candidates, "note": "No hay pesos directos en los huesos identificados."}
            continue
        before = _evaluated_coords(meshes)
        bone = armature.pose.bones[weighted[0]]
        saved = bone.matrix_basis.copy()
        saved_mode = bone.rotation_mode
        max_displacement = 0.0
        try:
            bone.rotation_mode = "XYZ"
            for axis in range(3):
                bone.matrix_basis = saved.copy()
                rotation = list(bone.rotation_euler)
                rotation[axis] += math.radians(12.0)
                bone.rotation_euler = rotation
                bpy.context.view_layer.update()
                max_displacement = max(max_displacement, _max_motion(before, _evaluated_coords(meshes)))
                if max_displacement > 1e-6:
                    break
        finally:
            bone.rotation_mode = saved_mode
            bone.matrix_basis = saved
            bpy.context.view_layer.update()
        checks[region] = {
            "status": "movimiento_detectado" if max_displacement > 1e-6 else "sin_movimiento_detectable",
            "bones": weighted,
            "max_vertex_displacement": max_displacement,
            "note": "Chequeo mecánico de pose de 12 grados; no sustituye revisión visual/anatómica.",
        }
    return checks


def _scene_summary(meshes, armatures, *, source_had_textures, require_uv):
    vertices = sum(len(obj.data.vertices) for obj in meshes)
    weighted_vertices = 0
    weighted_groups = set()
    uv_layers = 0
    bone_names = {bone.name for armature in armatures for bone in armature.data.bones}
    weight_rows = []
    for obj in meshes:
        uv_layers += len(obj.data.uv_layers)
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
    weight_audit = validate_vertex_weights(weight_rows, max_influences=4, tolerance=1e-4) if armatures else {
        "vertex_count": vertices,
        "zero_weight_vertex_count": vertices,
        "over_limit_vertex_count": 0,
        "non_normalized_vertex_count": 0,
        "max_influences_observed": 0,
        "weight_sum_min": 0.0,
        "weight_sum_max": 0.0,
        "weights_valid": False,
    }
    influence = bone_influence_report(bone_names, weighted_groups)
    materials = {
        material.as_pointer(): material
        for obj in meshes for material in obj.data.materials if material is not None
    }
    textured_material_count = sum(
        1 for material in materials.values()
        if material.use_nodes and any(
            node.type == "TEX_IMAGE" and node.image is not None
            for node in material.node_tree.nodes
        )
    )
    image_count = len([image for image in bpy.data.images if image.source in {"FILE", "GENERATED"}])
    if not meshes:
        raise RuntimeError("El GLB/FBX exportado no contiene mallas.")
    if armatures and weighted_vertices != vertices:
        raise RuntimeError(f"La reimportación detectó {vertices - weighted_vertices} vértices sin pesos de huesos.")
    if armatures and not weight_audit["weights_valid"]:
        raise RuntimeError(
            "La reimportación detectó pesos no válidos: "
            f"{weight_audit['non_normalized_vertex_count']} no normalizados, "
            f"{weight_audit['over_limit_vertex_count']} con más de cuatro influencias."
        )
    if armatures and not bone_names:
        raise RuntimeError("La salida contiene armature vacía.")
    if require_uv and uv_layers == 0:
        raise RuntimeError("La exportación perdió todas las capas UV de la malla texturizada.")
    if source_had_textures and (image_count == 0 or textured_material_count == 0):
        raise RuntimeError("La exportación GLB perdió imágenes o materiales texturizados de la entrada.")
    return {
        "bone_count": len(bone_names),
        "weighted_bone_count": len(influence["weighted_bones"]),
        "weighted_bones": influence["weighted_bones"],
        "unweighted_bones": influence["unweighted_bones"],
        "unweighted_hand_or_digit_bones": influence["unweighted_hand_or_digit_bones"],
        "vertex_count": vertices,
        "weighted_vertex_count": weighted_vertices,
        "zero_weight_vertex_count": vertices - weighted_vertices,
        "weights_normalized": bool(weight_audit["weights_valid"]) if armatures else None,
        "max_influences_observed": weight_audit["max_influences_observed"],
        "weight_sum_min": weight_audit["weight_sum_min"],
        "weight_sum_max": weight_audit["weight_sum_max"],
        "uv_layer_count": uv_layers,
        "material_count": len(materials),
        "textured_material_count": textured_material_count,
        "image_count": image_count,
    }


def merge(source: str | Path, rigged_fbx: str | Path, output: str | Path, summary_path: str | Path, *, max_distance_ratio=0.04, neighbors=4, smooth_normals=True) -> dict:
    source = Path(source).expanduser().resolve()
    rigged_fbx = Path(rigged_fbx).expanduser().resolve()
    output = Path(output).expanduser().resolve()
    summary_path = Path(summary_path).expanduser().resolve()
    if not source.is_file() or not rigged_fbx.is_file():
        raise FileNotFoundError("Falta el modelo original o el FBX skinned de UniRig.")
    if int(neighbors) < 1 or int(neighbors) > 8:
        raise ValueError("neighbors debe estar entre 1 y 8.")
    if output.suffix.lower() != ".glb":
        raise ValueError("La salida del fallback debe ser .glb.")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.unlink(missing_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    _import_model(source)
    source_objects = list(bpy.context.scene.objects)
    source_meshes = [obj for obj in source_objects if obj.type == "MESH"]
    if not source_meshes:
        raise RuntimeError("El modelo original no contiene una malla para preservar.")
    source_uv_layers = sum(len(obj.data.uv_layers) for obj in source_meshes)
    source_images = list(bpy.data.images)
    source_had_textures = bool(source_images) or any(
        node.type == "TEX_IMAGE" and node.image is not None
        for material in bpy.data.materials if material.use_nodes
        for node in material.node_tree.nodes
    )
    _import_model(rigged_fbx)
    imported_objects = [obj for obj in bpy.context.scene.objects if obj not in source_objects]
    rig_armatures = [obj for obj in imported_objects if obj.type == "ARMATURE"]
    rig_meshes = [obj for obj in imported_objects if obj.type == "MESH" and obj.vertex_groups]
    if not rig_armatures or not rig_meshes:
        raise RuntimeError("El FBX de UniRig no contiene armature y malla con grupos de pesos.")
    armature = max(rig_armatures, key=lambda obj: len(obj.data.bones))
    source_scale = _align_rig(source_meshes, rig_meshes, armature)
    tree, lookup, weighted_tree, weighted_lookup = _build_tree(
        rig_meshes, {bone.name for bone in armature.data.bones}
    )
    correspondence, influence, vertex_count, zero_vertices = _transfer_weights(
        source_meshes,
        tree,
        lookup,
        weighted_tree,
        weighted_lookup,
        armature,
        neighbors,
        source_scale,
        max_distance_ratio,
    )
    deformation_checks = _deformation_checks(armature, source_meshes, set(influence["weighted_bones"]))
    for key, check in deformation_checks.items():
        if check["status"] not in {"movimiento_detectado", "no_detectado"}:
            print(f"[merge] Advertencia de deformación {key}: {check['status']}.")
    if influence["unweighted_hand_or_digit_bones"]:
        print(
            "[merge] Advertencia: huesos de manos/dedos sin influencia directa: "
            + ", ".join(influence["unweighted_hand_or_digit_bones"])
            + ". La geometría/pesos disponibles quizá no permitan animarlos individualmente."
        )
    for obj in source_meshes:
        for polygon in obj.data.polygons:
            polygon.use_smooth = bool(smooth_normals)
    for image in source_images:
        if image.source == "FILE" and not image.packed_file:
            image.pack()
    bpy.context.view_layer.update()
    for obj in bpy.context.selected_objects:
        obj.select_set(False)
    export_objects = [*source_meshes, armature]
    for obj in export_objects:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = armature
    result = bpy.ops.export_scene.gltf(
        filepath=str(output),
        export_format="GLB",
        use_selection=True,
        export_apply=False,
        export_texcoords=True,
        export_normals=True,
        export_skins=True,
        export_materials="EXPORT",
        export_animations=False,
    )
    if "FINISHED" not in result or not output.is_file() or output.stat().st_size == 0:
        raise RuntimeError(f"Blender no creó el GLB combinado: {result}")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    _import_model(output)
    final_meshes = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
    final_armatures = [obj for obj in bpy.context.scene.objects if obj.type == "ARMATURE"]
    exported = _scene_summary(
        final_meshes,
        final_armatures,
        source_had_textures=source_had_textures,
        require_uv=source_uv_layers > 0,
    )
    if not final_armatures or exported["weighted_vertex_count"] != exported["vertex_count"]:
        raise RuntimeError("La reimportación del GLB no confirmó armature y pesos en todos los vértices.")
    report = {
        "merge_method": "external_blender_spatial_weight_transfer",
        "source_name": source.name,
        "rigged_fbx_name": rigged_fbx.name,
        "correspondence": correspondence,
        "deformation_checks": deformation_checks,
        "source_uv_layers": source_uv_layers,
        "source_had_textures": source_had_textures,
        "transferred_vertices": vertex_count,
        "zero_weight_vertices": zero_vertices,
        "output": exported,
        "note": "Los chequeos son estructurales y de movimiento de pose; no validan visualmente anatomía ni compatibilidad Roblox R15.",
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("BLENDER_SPATIAL_MERGE_OK " + json.dumps(report, ensure_ascii=False), flush=True)
    return report


def main():
    args = parse_args()
    try:
        merge(
            args.source,
            args.rigged_fbx,
            args.output,
            args.summary,
            max_distance_ratio=args.max_distance_ratio,
            neighbors=args.neighbors,
            smooth_normals=args.smooth_normals,
        )
    except Exception:
        traceback.print_exc()
        raise SystemExit(1)


if __name__ == "__main__":
    main()
