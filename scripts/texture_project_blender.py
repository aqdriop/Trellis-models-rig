#!/usr/bin/env python3
"""Proyecta fotografías en UV existentes desde Blender background (solo CPU).

No carga TRELLIS, PyTorch ni UniRig. Usa cámara ortográfica, máscara de sujeto,
normal de superficie y z-buffer renderizado para limitar la proyección a las
superficies realmente visibles. La textura original se mezcla debajo y se conserva
fuera de la vista. Las UV y la topología se mantienen salvo cierres de agujeros
pequeños solicitados expresamente.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import traceback
from pathlib import Path

import bpy
import bmesh
import numpy as np
from mathutils import Vector

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.spatial_weights import validate_vertex_weights  # noqa: E402
from scripts.texture_projection import (  # noqa: E402
    VALID_AXES,
    VALID_RESOLUTIONS,
    VALID_VIEWS,
    axis_vector,
    choose_front_axis,
    choose_up_axis,
    projection_frame,
)


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--mode", choices=("original", "hybrid", "multiview"), required=True)
    parser.add_argument("--image", default=None, help="Imagen frontal para hybrid/multiview")
    parser.add_argument("--view", action="append", default=[], metavar="LABEL=PATH", help="Vista multiview adicional")
    parser.add_argument("--resolution", type=int, choices=sorted(VALID_RESOLUTIONS), default=2048)
    parser.add_argument("--front-axis", default="auto", help="auto, +X, -X, +Y o -Y")
    parser.add_argument("--up-axis", default="auto", help="auto, +X, +Y o +Z")
    parser.add_argument("--exposure", type=float, default=0.0)
    parser.add_argument("--saturation", type=float, default=1.0)
    parser.add_argument("--repair-specks", action="store_true")
    parser.add_argument("--close-small-holes", action="store_true")
    parser.add_argument("--hole-perimeter-ratio", type=float, default=0.025)
    parser.add_argument("--repair-normals", action="store_true")
    parser.add_argument("--detect-degenerate", action="store_true")
    parser.add_argument("--smooth-normals", action="store_true")
    parser.add_argument("--summary", required=True)
    parser.add_argument("--before-preview", required=True)
    parser.add_argument("--after-preview", required=True)
    parser.add_argument("--comparison-preview", required=True)
    return parser.parse_args(argv)


def _vector(value):
    return Vector(tuple(float(component) for component in value))


def _load_model(path: Path) -> None:
    suffix = path.suffix.lower()
    if suffix == ".glb":
        result = bpy.ops.import_scene.gltf(filepath=str(path))
    elif suffix == ".fbx":
        try:
            bpy.ops.preferences.addon_enable(module="io_scene_fbx")
        except Exception:
            pass
        result = bpy.ops.import_scene.fbx(filepath=str(path))
    else:
        raise RuntimeError(f"Formato no admitido: {path.suffix}; usa GLB o FBX.")
    if "FINISHED" not in result:
        raise RuntimeError(f"Blender no pudo importar {path}: {result}")


def _exporter_addons():
    for module in ("io_scene_gltf2", "io_scene_fbx"):
        try:
            bpy.ops.preferences.addon_enable(module=module)
        except Exception:
            # En Blender 4.5 el importador GLB puede estar registrado como extensión.
            pass


def _all_points(meshes):
    return [obj.matrix_world @ vertex.co for obj in meshes for vertex in obj.data.vertices]


def _bounds(points):
    if not points:
        raise RuntimeError("El modelo no contiene vértices.")
    minimum = Vector((min(p.x for p in points), min(p.y for p in points), min(p.z for p in points)))
    maximum = Vector((max(p.x for p in points), max(p.y for p in points), max(p.z for p in points)))
    extents = maximum - minimum
    if max(extents) <= 1e-8:
        raise RuntimeError("El modelo tiene dimensiones nulas.")
    return minimum, maximum, extents


def _read_pixels(image):
    count = int(image.size[0]) * int(image.size[1]) * 4
    values = np.empty(count, dtype=np.float32)
    image.pixels.foreach_get(values)
    return values.reshape((int(image.size[1]), int(image.size[0]), 4))


def _box_blur(mask, rounds=2):
    result = mask.astype(np.float32, copy=True)
    for _ in range(rounds):
        padded = np.pad(result, 2, mode="edge")
        height, width = result.shape
        accum = np.zeros_like(result)
        for y in range(5):
            for x in range(5):
                accum += padded[y:y + height, x:x + width]
        result = accum / 25.0
    return np.clip(result, 0.0, 1.0)


def _subject_mask(image):
    """Genera una máscara suave de sujeto desde alpha o el color de las esquinas."""
    pixels = _read_pixels(image)
    rgb = pixels[:, :, :3]
    alpha = np.clip(pixels[:, :, 3], 0.0, 1.0)
    height, width = alpha.shape
    alpha_range = float(alpha.max() - alpha.min()) if alpha.size else 0.0
    if alpha.min() < 0.98 and alpha_range > 0.05:
        raw = (alpha > 0.02).astype(np.float32) * alpha
    else:
        patch = max(1, min(height, width) // 30)
        corners = np.concatenate((
            rgb[:patch, :patch].reshape(-1, 3),
            rgb[:patch, -patch:].reshape(-1, 3),
            rgb[-patch:, :patch].reshape(-1, 3),
            rgb[-patch:, -patch:].reshape(-1, 3),
        ), axis=0)
        background = np.median(corners, axis=0)
        distance = np.sqrt(np.sum((rgb - background) ** 2, axis=2))
        border = np.concatenate((distance[:patch, :].reshape(-1), distance[-patch:, :].reshape(-1),
                                 distance[:, :patch].reshape(-1), distance[:, -patch:].reshape(-1)))
        noise = float(np.percentile(border, 90)) if border.size else 0.0
        threshold = max(0.075, noise * 2.2)
        raw = (distance > threshold).astype(np.float32)
    coverage = float(np.mean(raw > 0.5)) if raw.size else 0.0
    if coverage < 0.002 or coverage > 0.995:
        # No hay fondo separable (o la foto ocupa todo el encuadre); no inventar un recorte.
        raw = np.ones((height, width), dtype=np.float32)
        coverage = 1.0
    blurred = _box_blur(raw, rounds=2)
    selected = np.argwhere(blurred > 0.5)
    if selected.size:
        min_y, min_x = selected.min(axis=0)
        max_y, max_x = selected.max(axis=0)
        bbox = (float(min_x / width), float(1.0 - (max_y + 1) / height),
                float((max_x + 1) / width), float(1.0 - min_y / height))
    else:
        bbox = (0.0, 0.0, 1.0, 1.0)
    # Las máscaras de muestreo se reducen para limitar memoria; la foto conserva
    # su resolución completa y la máscara se interpola linealmente al proyectar.
    out_width = min(width, 2048)
    out_height = max(1, round(height * out_width / width))
    out_height = min(out_height, 2048)
    x_indices = np.linspace(0, width - 1, out_width).astype(np.int32)
    y_indices = np.linspace(0, height - 1, out_height).astype(np.int32)
    small = blurred[y_indices[:, None], x_indices[None, :]]
    return small, bbox, {"foreground_coverage": coverage, "foreground_bbox": list(bbox)}


def _make_mask_image(name, values):
    height, width = values.shape
    image = bpy.data.images.new(name, width=width, height=height, alpha=False, float_buffer=True)
    rgba = np.empty((height, width, 4), dtype=np.float32)
    rgba[:, :, :3] = values[:, :, None]
    rgba[:, :, 3] = 1.0
    image.pixels.foreach_set(rgba.reshape(-1))
    image.colorspace_settings.name = "Non-Color"
    image.pack()
    return image


def _view_spec(label, image_path, primary_front, up):
    if label == "front":
        front = primary_front
    elif label == "back":
        front = -primary_front
    else:
        right = up.cross(primary_front).normalized()
        front = right if label == "left" else -right
    return {"label": label, "path": Path(image_path), "front": front.normalized(), "up": up.normalized()}


def _projection_views(meshes, primary_image_path, extra_views, front_axis, up_axis):
    points = _all_points(meshes)
    _minimum, _maximum, global_extents = _bounds(points)
    extents_tuple = tuple(float(value) for value in global_extents)
    first_image = bpy.data.images.load(str(primary_image_path), check_existing=False)
    _first_mask, first_bbox, first_mask_report = _subject_mask(first_image)
    first_width, first_height = map(int, first_image.size)
    first_aspect = ((first_bbox[2] - first_bbox[0]) * first_width) / max(
        1e-8, (first_bbox[3] - first_bbox[1]) * first_height
    )
    if up_axis == "auto":
        up_name = choose_up_axis(extents_tuple)
    else:
        up_name = up_axis.upper()
        axis_vector(up_name)
    if front_axis == "auto":
        front_name = choose_front_axis(extents_tuple, image_aspect=first_aspect, up_axis=up_name)
    else:
        front_name = front_axis.upper()
        axis_vector(front_name)
    if front_name[1] == up_name[1]:
        raise RuntimeError("El eje frontal y el vertical no pueden coincidir.")
    up = _vector(axis_vector(up_name)).normalized()
    front = _vector(axis_vector(front_name)).normalized()
    specs = [_view_spec("front", primary_image_path, front, up)]
    for label, path in extra_views:
        if label in {"front", "top", "bottom"}:
            raise ValueError(f"La vista adicional {label!r} no es compatible; usa left, right o back.")
        specs.append(_view_spec(label, path, front, up))
    # Derive image masks, per-view camera fits, and model bounds in each basis.
    projections = []
    for spec in specs:
        image = first_image if spec["label"] == "front" and spec["path"] == Path(primary_image_path) else bpy.data.images.load(str(spec["path"]), check_existing=False)
        mask, bbox, mask_report = _subject_mask(image)
        right = spec["up"].cross(spec["front"]).normalized()
        projections_in_basis = {
            "right": [float(point.dot(right)) for point in points],
            "up": [float(point.dot(spec["up"])) for point in points],
            "front": [float(point.dot(spec["front"])) for point in points],
        }
        x_min, x_max = min(projections_in_basis["right"]), max(projections_in_basis["right"])
        y_min, y_max = min(projections_in_basis["up"]), max(projections_in_basis["up"])
        z_min, z_max = min(projections_in_basis["front"]), max(projections_in_basis["front"])
        center = right * ((x_min + x_max) * 0.5) + spec["up"] * ((y_min + y_max) * 0.5) + spec["front"] * ((z_min + z_max) * 0.5)
        frame = projection_frame(
            projected_width=max(x_max - x_min, 1e-8),
            projected_height=max(y_max - y_min, 1e-8),
            image_width=int(image.size[0]),
            image_height=int(image.size[1]),
            foreground_bbox=bbox,
        )
        depth_size = z_max - z_min
        distance = depth_size * 0.5 + max(frame["view_width"], frame["view_height"]) * 1.5
        camera_data = bpy.data.cameras.new(f"ProjectionCamera_{spec['label']}")
        camera_data.type = "ORTHO"
        camera_data.ortho_scale = frame["view_width"]
        camera_data.clip_start = max(1e-4, distance * 1e-5)
        camera_data.clip_end = distance * 4.0 + depth_size + 10.0
        camera = bpy.data.objects.new(f"ProjectionCamera_{spec['label']}", camera_data)
        bpy.context.scene.collection.objects.link(camera)
        camera.location = center + spec["front"] * distance
        camera.rotation_euler = (-spec["front"]).to_track_quat("-Z", "Y").to_euler()
        bpy.context.view_layer.update()
        spec.update({
            "image": image,
            "mask_image": _make_mask_image(f"subject_mask_{spec['label']}", mask),
            "mask_report": mask_report,
            "right": right,
            "center": center,
            "frame": frame,
            "distance": distance,
            "camera": camera,
            "depth_size": depth_size,
        })
        projections.append(spec)
        if image != first_image:
            # image pixels are held by Blender while shader nodes use the image.
            pass
    report = {
        "front_axis": front_name,
        "up_axis": up_name,
        "axis_selection": "auto por dimensiones y aspecto de la silueta" if front_axis == "auto" else "eje indicado por el usuario",
        "views": [
            {"label": spec["label"], "image": spec["path"].name, **spec["mask_report"], "frame": spec["frame"]}
            for spec in projections
        ],
        "front_mask": first_mask_report,
    }
    return projections, report


def _set_cpu_render(scene):
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 8
    scene.cycles.preview_samples = 4
    scene.render.threads_mode = "AUTO"
    try:
        scene.view_settings.view_transform = "Standard"
    except Exception:
        pass


def _create_preview_lights(scene, center, front, up, scale):
    world = scene.world or bpy.data.worlds.new("TexturePreviewWorld")
    scene.world = world
    world.use_nodes = True
    background = world.node_tree.nodes.get("Background")
    if background:
        background.inputs["Color"].default_value = (0.16, 0.16, 0.16, 1.0)
        background.inputs["Strength"].default_value = 0.45
    right = up.cross(front).normalized()
    for name, offset, energy, size in (
        ("ProjectionKey", front * 2.2 + up * 0.8 - right * 0.7, 900.0, 1.2),
        ("ProjectionFill", front * 1.8 + up * 0.1 + right * 1.1, 450.0, 1.8),
    ):
        data = bpy.data.lights.new(name, type="AREA")
        data.energy = energy
        data.shape = "DISK"
        data.size = max(scale * size, 0.1)
        light = bpy.data.objects.new(name, data)
        scene.collection.objects.link(light)
        light.location = center + offset * max(scale, 1.0)
        light.rotation_euler = (center - light.location).to_track_quat("-Z", "Y").to_euler()


def _render_depth(scene, projection, work_dir, resolution):
    camera = projection["camera"]
    scene.camera = camera
    image = projection["image"]
    aspect = int(image.size[0]) / max(1, int(image.size[1]))
    max_side = min(int(resolution), 2048)
    if aspect >= 1.0:
        render_x = max_side
        render_y = max(1, round(max_side / aspect))
    else:
        render_y = max_side
        render_x = max(1, round(max_side * aspect))
    scene.render.resolution_x = render_x
    scene.render.resolution_y = render_y
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.image_settings.color_depth = "32"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.filepath = str(work_dir / f"depth_{projection['label']}.exr")
    scene.render.use_file_extension = True
    scene.view_layers[0].use_pass_z = True
    scene.use_nodes = True
    tree = scene.node_tree
    tree.nodes.clear()
    render_layers = tree.nodes.new("CompositorNodeRLayers")
    composite = tree.nodes.new("CompositorNodeComposite")
    depth_socket = render_layers.outputs.get("Depth") or render_layers.outputs.get("Z")
    if depth_socket is None:
        raise RuntimeError("Blender no ofrece el pase de profundidad Z para esta escena.")
    tree.links.new(depth_socket, composite.inputs["Image"])
    bpy.ops.render.render(write_still=True)
    depth_path = Path(scene.render.filepath)
    if not depth_path.is_file():
        candidate = depth_path.with_suffix(".exr")
        if candidate.is_file():
            depth_path = candidate
        else:
            raise RuntimeError(f"Blender no guardó el z-buffer de oclusión: {depth_path}")
    depth_image = bpy.data.images.load(str(depth_path), check_existing=False)
    depth_image.colorspace_settings.name = "Non-Color"
    depth_image.pack()
    return depth_image


def _math_node(nodes, links, operation, first, second=None):
    node = nodes.new("ShaderNodeMath")
    node.operation = operation
    if hasattr(first, "node"):
        links.new(first, node.inputs[0])
    else:
        node.inputs[0].default_value = float(first)
    if second is not None:
        if hasattr(second, "node"):
            links.new(second, node.inputs[1])
        else:
            node.inputs[1].default_value = float(second)
    return node.outputs[0]


def _dot_node(nodes, links, vector_socket, vector):
    node = nodes.new("ShaderNodeVectorMath")
    node.operation = "DOT_PRODUCT"
    links.new(vector_socket, node.inputs[0])
    node.inputs[1].default_value = tuple(vector)
    value_socket = node.outputs.get("Value")
    return value_socket if value_socket is not None else node.outputs[1]


def _map_range(nodes, links, value, lower, upper):
    node = nodes.new("ShaderNodeMapRange")
    node.interpolation_type = "SMOOTHERSTEP"
    node.clamp = True
    node.inputs["From Min"].default_value = float(lower)
    node.inputs["From Max"].default_value = float(upper)
    node.inputs["To Min"].default_value = 0.0
    node.inputs["To Max"].default_value = 1.0
    links.new(value, node.inputs["Value"])
    return node.outputs["Result"]


def _projection_nodes(material, projections, depth_images, exposure, saturation):
    tree = material.node_tree
    nodes, links = tree.nodes, tree.links
    original_node_pointers = {node.as_pointer() for node in nodes}
    geometry = nodes.new("ShaderNodeNewGeometry")
    position_delta = nodes.new("ShaderNodeVectorMath")
    position_delta.operation = "SUBTRACT"
    links.new(geometry.outputs["Position"], position_delta.inputs[0])
    weighted_colors = []
    weights = []
    for projection in projections:
        frame = projection["frame"]
        center = projection["center"]
        front = projection["front"]
        right = projection["right"]
        up = projection["up"]
        screen_delta = nodes.new("ShaderNodeVectorMath")
        screen_delta.operation = "SUBTRACT"
        links.new(geometry.outputs["Position"], screen_delta.inputs[0])
        screen_delta.inputs[1].default_value = tuple(center)
        delta = screen_delta.outputs[0]
        u = _math_node(nodes, links, "MULTIPLY", _dot_node(nodes, links, delta, right), 1.0 / frame["view_width"])
        u = _math_node(nodes, links, "ADD", u, frame["center_u"])
        v = _math_node(nodes, links, "MULTIPLY", _dot_node(nodes, links, delta, up), 1.0 / frame["view_height"])
        v = _math_node(nodes, links, "ADD", v, frame["center_v"])
        vector = nodes.new("ShaderNodeCombineXYZ")
        links.new(u, vector.inputs["X"])
        links.new(v, vector.inputs["Y"])
        photo = nodes.new("ShaderNodeTexImage")
        photo.image = projection["image"]
        photo.interpolation = "Linear"
        photo.extension = "CLIP"
        links.new(vector.outputs["Vector"], photo.inputs["Vector"])
        correction = nodes.new("ShaderNodeHueSaturation")
        correction.inputs["Hue"].default_value = 0.5
        correction.inputs["Saturation"].default_value = float(saturation)
        correction.inputs["Value"].default_value = float(2.0 ** float(exposure))
        correction.inputs["Fac"].default_value = 1.0
        links.new(photo.outputs["Color"], correction.inputs["Color"])

        mask_texture = nodes.new("ShaderNodeTexImage")
        mask_texture.image = projection["mask_image"]
        mask_texture.interpolation = "Linear"
        mask_texture.extension = "CLIP"
        links.new(vector.outputs["Vector"], mask_texture.inputs["Vector"])
        mask_channels = nodes.new("ShaderNodeSeparateColor")
        mask_channels.mode = "RGB"
        links.new(mask_texture.outputs["Color"], mask_channels.inputs["Color"])
        mask = _math_node(nodes, links, "MULTIPLY", photo.outputs["Alpha"], mask_channels.outputs["Red"])

        facing = _dot_node(nodes, links, geometry.outputs["Normal"], front)
        facing_mask = _map_range(nodes, links, facing, 0.04, 0.65)
        mask = _math_node(nodes, links, "MULTIPLY", mask, facing_mask)

        depth_texture = nodes.new("ShaderNodeTexImage")
        depth_texture.image = depth_images[projection["label"]]
        depth_texture.interpolation = "Closest"
        depth_texture.extension = "CLIP"
        links.new(vector.outputs["Vector"], depth_texture.inputs["Vector"])
        depth_channels = nodes.new("ShaderNodeSeparateColor")
        depth_channels.mode = "RGB"
        links.new(depth_texture.outputs["Color"], depth_channels.inputs["Color"])
        camera_location = projection["camera"].location
        to_camera_ray = -front
        ray_delta = nodes.new("ShaderNodeVectorMath")
        ray_delta.operation = "SUBTRACT"
        links.new(geometry.outputs["Position"], ray_delta.inputs[0])
        ray_delta.inputs[1].default_value = tuple(camera_location)
        current_depth = _dot_node(nodes, links, ray_delta.outputs[0], to_camera_ray)
        tolerance = max(projection["depth_size"] * 0.002, projection["frame"]["view_width"] / 2048.0 * 2.0, 1e-4)
        depth_difference = _math_node(nodes, links, "SUBTRACT", depth_channels.outputs["Red"], current_depth)
        depth_mask = _map_range(nodes, links, depth_difference, -tolerance, tolerance)
        mask = _math_node(nodes, links, "MULTIPLY", mask, depth_mask)
        weighted = nodes.new("ShaderNodeMixRGB")
        weighted.blend_type = "MIX"
        weighted.inputs["Color1"].default_value = (0.0, 0.0, 0.0, 1.0)
        links.new(mask, weighted.inputs["Fac"])
        links.new(correction.outputs["Color"], weighted.inputs["Color2"])
        weighted_colors.append(weighted.outputs["Color"])
        weights.append(mask)

    if not weighted_colors:
        raise RuntimeError("No hay vistas de foto para construir el material híbrido.")
    color_sum = weighted_colors[0]
    weight_sum = weights[0]
    for color, weight in zip(weighted_colors[1:], weights[1:]):
        add_color = nodes.new("ShaderNodeMixRGB")
        add_color.blend_type = "ADD"
        add_color.inputs["Fac"].default_value = 1.0
        links.new(color_sum, add_color.inputs["Color1"])
        links.new(color, add_color.inputs["Color2"])
        color_sum = add_color.outputs["Color"]
        weight_sum = _math_node(nodes, links, "ADD", weight_sum, weight)
    denominator = _math_node(nodes, links, "MAXIMUM", weight_sum, 1e-5)
    separate = nodes.new("ShaderNodeSeparateColor")
    separate.mode = "RGB"
    links.new(color_sum, separate.inputs["Color"])
    combine = nodes.new("ShaderNodeCombineColor")
    combine.mode = "RGB"
    for name, output in (("Red", "Red"), ("Green", "Green"), ("Blue", "Blue")):
        channel = _math_node(nodes, links, "DIVIDE", separate.outputs[output], denominator)
        links.new(channel, combine.inputs[name])
    coverage = _math_node(nodes, links, "MINIMUM", weight_sum, 1.0)
    temporary_nodes = [node for node in nodes if node.as_pointer() not in original_node_pointers]
    return combine.outputs["Color"], coverage, temporary_nodes


def _find_principled(material):
    if not material.use_nodes:
        material.use_nodes = True
    tree = material.node_tree
    principled = next((node for node in tree.nodes if node.type == "BSDF_PRINCIPLED"), None)
    output = next((node for node in tree.nodes if node.type == "OUTPUT_MATERIAL"), None)
    if principled is None:
        principled = tree.nodes.new("ShaderNodeBsdfPrincipled")
        principled.inputs["Base Color"].default_value = tuple(material.diffuse_color)
    if output is None:
        output = tree.nodes.new("ShaderNodeOutputMaterial")
    if not any(link.to_node == output and link.to_socket == output.inputs["Surface"] for link in tree.links):
        tree.links.new(principled.outputs["BSDF"], output.inputs["Surface"])
    return principled, output


def _target_material(obj, slot_index, projections, depth_images, resolution, exposure, saturation):
    original = obj.material_slots[slot_index].material
    if original is None:
        original = bpy.data.materials.new(f"{obj.name}_material_{slot_index}")
        original.diffuse_color = (0.65, 0.65, 0.65, 1.0)
    material = original.copy()
    material.name = f"{original.name}_hybrid_{obj.name}_{slot_index}"
    obj.material_slots[slot_index].material = material
    material.use_nodes = True
    tree = material.node_tree
    nodes, links = tree.nodes, tree.links
    principled, output = _find_principled(material)
    base_socket = principled.inputs.get("Base Color")
    if base_socket is None:
        raise RuntimeError(f"El material {material.name} no tiene entrada Base Color.")
    original_base_link = next((link.from_socket for link in links if link.to_socket == base_socket), None)
    original_surface_link = next((link.from_socket for link in links if link.to_socket == output.inputs["Surface"]), principled.outputs.get("BSDF"))
    original_base_value = tuple(base_socket.default_value)
    projected_color, coverage, temporary_nodes = _projection_nodes(
        material, projections, depth_images, exposure, saturation
    )
    mix = nodes.new("ShaderNodeMixRGB")
    mix.blend_type = "MIX"
    links.new(coverage, mix.inputs["Fac"])
    if original_base_link is not None:
        links.new(original_base_link, mix.inputs["Color1"])
    else:
        mix.inputs["Color1"].default_value = original_base_value
    links.new(projected_color, mix.inputs["Color2"])
    emission = nodes.new("ShaderNodeEmission")
    links.new(mix.outputs["Color"], emission.inputs["Color"])
    for link in list(links):
        if link.to_socket == output.inputs["Surface"]:
            links.remove(link)
    links.new(emission.outputs["Emission"], output.inputs["Surface"])

    target = bpy.data.images.new(
        f"{obj.name}_{slot_index}_hybrid_{resolution}", width=resolution, height=resolution, alpha=True
    )
    target.colorspace_settings.name = "sRGB"
    target_node = nodes.new("ShaderNodeTexImage")
    target_node.image = target
    target_node.select = True
    for node in nodes:
        if node != target_node:
            node.select = False
    nodes.active = target_node
    return {
        "material": material,
        "principled": principled,
        "output": output,
        "original_base_link": original_base_link,
        "original_surface_link": original_surface_link,
        "target": target,
        "target_node": target_node,
        "emission": emission,
        "mix": mix,
        "projection_nodes": list(temporary_nodes),
    }


def _bake_textures(meshes, projections, depth_images, resolution, exposure, saturation, output_dir):
    targets = []
    for obj in meshes:
        if not obj.data.uv_layers:
            raise RuntimeError(f"La malla {obj.name} no tiene UV; se aborta para no inventar ni cambiar sus UV.")
        if not obj.material_slots:
            default = bpy.data.materials.new(f"{obj.name}_photo_projection")
            obj.data.materials.append(default)
        for slot_index in range(len(obj.material_slots)):
            targets.append(_target_material(
                obj, slot_index, projections, depth_images, resolution, exposure, saturation
            ))
    scene = bpy.context.scene
    _set_cpu_render(scene)
    scene.render.bake.use_pass_color = True
    scene.render.bake.use_pass_direct = False
    scene.render.bake.use_pass_indirect = False
    scene.render.bake.margin = 12
    bpy.ops.object.select_all(action="DESELECT")
    for obj in meshes:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    bpy.context.view_layer.update()
    result = bpy.ops.object.bake(type="EMIT", use_clear=True, margin=12)
    if "FINISHED" not in result:
        raise RuntimeError(f"El bake CPU de Blender no terminó: {result}")
    texture_dir = output_dir / "texture_images"
    texture_dir.mkdir(parents=True, exist_ok=True)
    for index, item in enumerate(targets, start=1):
        target = item["target"]
        image_path = texture_dir / f"projection_{index:03d}_{target.name[:48]}.png"
        target.filepath_raw = str(image_path)
        target.file_format = "PNG"
        target.save()
        target.pack()
        tree = item["material"].node_tree
        links = tree.links
        for link in list(links):
            if link.to_socket == item["output"].inputs["Surface"]:
                links.remove(link)
            if link.to_socket == item["principled"].inputs["Base Color"]:
                links.remove(link)
        links.new(item["original_surface_link"], item["output"].inputs["Surface"])
        links.new(item["target_node"].outputs["Color"], item["principled"].inputs["Base Color"])
        # Keep only the baked image node plus the original material graph.
        for node in (item["emission"], item["mix"], *item["projection_nodes"]):
            try:
                tree.nodes.remove(node)
            except Exception:
                pass
        item["target_node"].select = True
        tree.nodes.active = item["target_node"]
    return {
        "target_image_count": len(targets),
        "resolution": int(resolution),
        "texture_images": [str(item["target"].name) for item in targets],
    }


def _base_color_images(material):
    if material is None or not material.use_nodes:
        return set()
    principled = next((node for node in material.node_tree.nodes if node.type == "BSDF_PRINCIPLED"), None)
    if principled is None:
        return set()
    result = {}
    pending = [link.from_node for link in material.node_tree.links if link.to_socket == principled.inputs.get("Base Color")]
    visited_nodes = set()
    while pending:
        node = pending.pop()
        node_key = node.as_pointer()
        if node_key in visited_nodes:
            continue
        visited_nodes.add(node_key)
        if node.type == "TEX_IMAGE" and node.image is not None:
            result[node.image.as_pointer()] = node.image
        for socket in node.inputs:
            pending.extend(link.from_node for link in material.node_tree.links if link.to_socket == socket)
    return list(result.values())


def _repair_isolated_dark_specks(meshes):
    """Repara solo píxeles negros aislados en Base Color; no borra zonas oscuras."""
    visited = set()
    repaired = 0
    for obj in meshes:
        for material in obj.data.materials:
            for image in _base_color_images(material):
                if image.as_pointer() in visited or image.size[0] < 3 or image.size[1] < 3:
                    continue
                visited.add(image.as_pointer())
                pixels = _read_pixels(image)
                rgb = pixels[:, :, :3]
                luminance = rgb[:, :, 0] * 0.2126 + rgb[:, :, 1] * 0.7152 + rgb[:, :, 2] * 0.0722
                padded_lum = np.pad(luminance, 1, mode="edge")
                rgb_pad = np.pad(rgb, ((1, 1), (1, 1), (0, 0)), mode="edge")
                bright_neighbors = np.zeros(luminance.shape, dtype=np.uint8)
                neighbor_sum = np.zeros_like(rgb)
                neighbor_count = np.zeros(luminance.shape, dtype=np.float32)
                height, width = luminance.shape
                for dy in range(3):
                    for dx in range(3):
                        if dy == 1 and dx == 1:
                            continue
                        sample_lum = padded_lum[dy:dy + height, dx:dx + width]
                        valid = sample_lum > 0.08
                        bright_neighbors += valid.astype(np.uint8)
                        sample_rgb = rgb_pad[dy:dy + height, dx:dx + width]
                        neighbor_sum += sample_rgb * valid[:, :, None]
                        neighbor_count += valid.astype(np.float32)
                candidates = (luminance < 0.012) & (bright_neighbors >= 7) & (neighbor_count > 0)
                if not np.any(candidates):
                    continue
                repaired += int(np.count_nonzero(candidates))
                rgb[candidates] = neighbor_sum[candidates] / neighbor_count[candidates, None]
                pixels[:, :, :3] = rgb
                image.pixels.foreach_set(pixels.reshape(-1))
    return repaired


def _boundary_components(bm):
    edges = [edge for edge in bm.edges if edge.is_boundary]
    by_vertex = {}
    for edge in edges:
        by_vertex.setdefault(edge.verts[0], []).append(edge)
        by_vertex.setdefault(edge.verts[1], []).append(edge)
    remaining = set(edges)
    while remaining:
        seed = remaining.pop()
        component = {seed}
        stack = [seed]
        while stack:
            edge = stack.pop()
            for vertex in edge.verts:
                for neighbor in by_vertex.get(vertex, ()):
                    if neighbor in remaining:
                        remaining.remove(neighbor)
                        component.add(neighbor)
                        stack.append(neighbor)
        yield component


def _repair_geometry(meshes, global_scale, args):
    result = {"closed_holes": 0, "hole_edges_filled": 0, "degenerate_edges": 0,
              "degenerate_faces": 0, "normals_recalculated": False, "smooth_normals": False,
              "topology_policy": "no vertex welding/remesh; finger separation is not collapsed"}
    if not (args.detect_degenerate or args.close_small_holes or args.repair_normals or args.smooth_normals):
        return result
    for obj in meshes:
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        if args.detect_degenerate:
            edge_threshold = max(global_scale * 1e-8, 1e-12)
            area_threshold = max(global_scale * global_scale * 1e-12, 1e-16)
            result["degenerate_edges"] += sum((obj.matrix_world.to_3x3() @ edge.verts[0].co - obj.matrix_world.to_3x3() @ edge.verts[1].co).length <= edge_threshold for edge in bm.edges)
            result["degenerate_faces"] += sum(face.calc_area() <= area_threshold for face in bm.faces)
        if args.close_small_holes:
            uv_layer = bm.loops.layers.uv.active
            for component in list(_boundary_components(bm)):
                degrees = {}
                perimeter = 0.0
                for edge in component:
                    for vertex in edge.verts:
                        degrees[vertex] = degrees.get(vertex, 0) + 1
                    p0 = obj.matrix_world @ edge.verts[0].co
                    p1 = obj.matrix_world @ edge.verts[1].co
                    perimeter += (p1 - p0).length
                if len(component) < 3 or any(degree != 2 for degree in degrees.values()):
                    continue
                if perimeter > global_scale * float(args.hole_perimeter_ratio):
                    continue
                neighbor_faces = {face for edge in component for face in edge.link_faces}
                material_index = min((face.material_index for face in neighbor_faces), default=0)
                uv_by_vertex = {}
                if uv_layer is not None:
                    for edge in component:
                        for loop in edge.link_loops:
                            uv_by_vertex.setdefault(loop.vert, []).append(loop[uv_layer].uv.copy())
                            uv_by_vertex.setdefault(loop.link_loop_next.vert, []).append(loop.link_loop_next[uv_layer].uv.copy())
                try:
                    filled = bmesh.ops.holes_fill(bm, edges=list(component), sides=0).get("faces", [])
                except Exception:
                    continue
                if not filled:
                    continue
                for face in filled:
                    face.material_index = material_index
                    if uv_layer is not None:
                        for loop in face.loops:
                            values = uv_by_vertex.get(loop.vert, ())
                            if values:
                                loop[uv_layer].uv = sum(values, Vector((0.0, 0.0))) / len(values)
                result["closed_holes"] += len(filled)
                result["hole_edges_filled"] += len(component)
        if args.repair_normals:
            bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
            result["normals_recalculated"] = True
        if args.smooth_normals:
            bm.normal_update()
            for face in bm.faces:
                face.smooth = True
            sharp_angle = math.radians(55.0)
            for edge in bm.edges:
                if len(edge.link_faces) == 2:
                    try:
                        edge.smooth = edge.link_faces[0].normal.angle(edge.link_faces[1].normal) <= sharp_angle
                    except ValueError:
                        edge.smooth = False
            result["smooth_normals"] = True
        if args.close_small_holes or args.repair_normals or args.smooth_normals:
            bm.to_mesh(obj.data)
            obj.data.update()
        bm.free()
    return result


def _preview(scene, camera, path, image_aspect, scale):
    scene.camera = camera
    _set_cpu_render(scene)
    width = 640
    height = max(1, round(width / max(image_aspect, 0.25)))
    height = min(height, 960)
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.filepath = str(path)
    scene.render.use_file_extension = True
    scene.render.image_settings.color_depth = "8"
    scene.cycles.samples = 12
    bpy.ops.render.render(write_still=True)
    if not Path(path).is_file():
        raise RuntimeError(f"No se pudo escribir la previsualización: {path}")
    return width, height


def _save_comparison(before_path, after_path, comparison_path):
    before = bpy.data.images.load(str(before_path), check_existing=False)
    after = bpy.data.images.load(str(after_path), check_existing=False)
    if tuple(before.size) != tuple(after.size):
        raise RuntimeError("Las imágenes de comparación tienen dimensiones distintas.")
    left = _read_pixels(before)
    right = _read_pixels(after)
    joined = np.concatenate((left, right), axis=1)
    image = bpy.data.images.new("TextureBeforeAfter", width=joined.shape[1], height=joined.shape[0], alpha=True)
    image.pixels.foreach_set(joined.reshape(-1))
    image.filepath_raw = str(comparison_path)
    image.file_format = "PNG"
    image.save()
    return {"width_each": int(before.size[0]), "height": int(before.size[1]), "layout": "antes izquierda, después derecha"}


def _scene_metrics(meshes, armatures, require_uv, strict_weights=False):
    vertex_count = sum(len(obj.data.vertices) for obj in meshes)
    face_count = sum(len(obj.data.polygons) for obj in meshes)
    uv_layer_count = sum(len(obj.data.uv_layers) for obj in meshes)
    bone_names = {bone.name for armature in armatures for bone in armature.data.bones}
    weight_rows = []
    weighted_bones = set()
    image_dimensions = []
    for image in bpy.data.images:
        if image.source in {"FILE", "GENERATED"}:
            image_dimensions.append([int(image.size[0]), int(image.size[1])])
    weighted_vertices = 0
    for obj in meshes:
        groups = {group.index: group.name for group in obj.vertex_groups}
        for vertex in obj.data.vertices:
            influences = [assignment for assignment in vertex.groups
                          if assignment.weight > 1e-8 and groups.get(assignment.group) in bone_names]
            if influences:
                weighted_vertices += 1
                weighted_bones.update(groups[item.group] for item in influences)
            weight_rows.append([float(item.weight) for item in influences])
    weight_audit = validate_vertex_weights(weight_rows, max_influences=4, tolerance=1e-4) if armatures else None
    if not meshes:
        raise RuntimeError("La reimportación no contiene mallas.")
    if require_uv and uv_layer_count == 0:
        raise RuntimeError("La reimportación perdió las UV de entrada.")
    if armatures and strict_weights:
        if weighted_vertices != vertex_count:
            raise RuntimeError(f"La reimportación dejó {vertex_count - weighted_vertices} vértices sin pesos de huesos.")
        if not weight_audit["weights_valid"]:
            raise RuntimeError(f"La reimportación tiene pesos no normalizados o más de cuatro influencias: {weight_audit}")
    return {
        "mesh_count": len(meshes),
        "vertex_count": vertex_count,
        "triangle_count": sum(len(polygon.vertices) - 2 for obj in meshes for polygon in obj.data.polygons),
        "face_count": face_count,
        "uv_layer_count": uv_layer_count,
        "bone_count": len(bone_names),
        "weighted_bone_count": len(weighted_bones),
        "weighted_vertex_count": weighted_vertices,
        "zero_weight_vertex_count": vertex_count - weighted_vertices,
        "weights_normalized": bool(weight_audit["weights_valid"]) if weight_audit else None,
        "max_influences_observed": weight_audit["max_influences_observed"] if weight_audit else 0,
        "weight_sum_min": weight_audit["weight_sum_min"] if weight_audit else 0.0,
        "weight_sum_max": weight_audit["weight_sum_max"] if weight_audit else 0.0,
        "image_dimensions": image_dimensions,
    }


def _export_model(objects, output_path):
    _exporter_addons()
    bpy.ops.object.select_all(action="DESELECT")
    for obj in objects:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = next((obj for obj in objects if obj.type == "ARMATURE"), objects[0])
    bpy.context.view_layer.update()
    suffix = output_path.suffix.lower()
    if suffix == ".glb":
        result = bpy.ops.export_scene.gltf(
            filepath=str(output_path), export_format="GLB", use_selection=True,
            export_texcoords=True, export_normals=True, export_skins=True,
            export_animations=True, export_materials="EXPORT", export_image_format="AUTO",
            export_cameras=False,
        )
    elif suffix == ".fbx":
        for image in bpy.data.images:
            if image.source in {"FILE", "GENERATED"} and not image.packed_file:
                try:
                    image.pack()
                except Exception:
                    pass
        result = bpy.ops.export_scene.fbx(
            filepath=str(output_path), use_selection=True, object_types={"MESH", "ARMATURE"},
            use_mesh_modifiers=True, use_armature_deform_only=True, add_leaf_bones=False,
            bake_anim=True, apply_unit_scale=True, global_scale=1.0,
            axis_forward="-Z", axis_up="Y", path_mode="COPY", embed_textures=True,
        )
    else:
        raise ValueError("La salida debe ser .glb o .fbx.")
    if "FINISHED" not in result or not output_path.is_file() or output_path.stat().st_size == 0:
        raise RuntimeError(f"Blender no exportó una salida válida: {result}")


def _reimport_and_validate(path, before, require_uv, target_resolution):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    _load_model(path)
    meshes = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
    armatures = [obj for obj in bpy.context.scene.objects if obj.type == "ARMATURE"]
    after = _scene_metrics(meshes, armatures, require_uv=require_uv, strict_weights=bool(armatures))
    if before["bone_names"]:
        after_names = {bone.name for armature in armatures for bone in armature.data.bones}
        if after_names != before["bone_names"]:
            missing = sorted(before["bone_names"] - after_names)
            added = sorted(after_names - before["bone_names"])
            raise RuntimeError(f"La reimportación cambió los huesos; faltan={missing}, añadidos={added}.")
    if before["uv_layer_count"] and after["uv_layer_count"] < before["uv_layer_count"]:
        raise RuntimeError("La reimportación redujo el número de capas UV originales.")
    if after["bone_count"] and not after["weights_normalized"]:
        raise RuntimeError("La reimportación no confirmó pesos completos, normalizados y de hasta cuatro influencias.")
    if target_resolution and not any(dim == [target_resolution, target_resolution] for dim in after["image_dimensions"]):
        raise RuntimeError(f"La reimportación no encontró ninguna textura {target_resolution}×{target_resolution}.")
    after["bone_names_preserved"] = after["bone_count"] == 0 or after["bone_count"] == len(before["bone_names"])
    after["uv_layers_preserved_or_increased"] = after["uv_layer_count"] >= before["uv_layer_count"]
    return after


def _prepare_views(args):
    extra = []
    labels = set()
    for spec in args.view:
        if "=" not in spec:
            raise ValueError("--view requiere LABEL=PATH.")
        label, value = spec.split("=", 1)
        label = label.strip().lower()
        path = Path(value).expanduser().resolve()
        if label not in VALID_VIEWS or label == "front":
            raise ValueError("Las vistas adicionales deben etiquetarse left, right o back.")
        if label in labels:
            raise ValueError(f"La vista {label} se ha especificado más de una vez.")
        if not path.is_file():
            raise FileNotFoundError(f"No existe la imagen de vista {path}")
        labels.add(label)
        extra.append((label, path))
    if args.mode == "original" and (args.image or extra):
        raise ValueError("El modo original no acepta fotos de proyección.")
    if args.mode in {"hybrid", "multiview"} and not args.image:
        raise ValueError(f"El modo {args.mode} requiere --image.")
    if args.mode == "hybrid" and extra:
        raise ValueError("El modo hybrid acepta solo una vista frontal; usa multiview para vistas extra.")
    if args.mode == "multiview" and not Path(args.image).is_file():
        raise FileNotFoundError(f"No existe la imagen frontal {args.image}")
    if args.front_axis != "auto" and args.front_axis.upper() not in VALID_AXES:
        raise ValueError("front-axis debe ser auto o un eje firmado.")
    if args.up_axis != "auto" and args.up_axis.upper() not in VALID_AXES:
        raise ValueError("up-axis debe ser auto o un eje firmado.")
    if not -2.0 <= float(args.exposure) <= 2.0:
        raise ValueError("exposure debe estar entre -2 y +2 EV.")
    if not 0.0 <= float(args.saturation) <= 2.0:
        raise ValueError("saturation debe estar entre 0 y 2.")
    if not 0.005 <= float(args.hole_perimeter_ratio) <= 0.2:
        raise ValueError("hole-perimeter-ratio debe estar entre 0.005 y 0.2.")
    return extra


def improve(args):
    source = Path(args.input).expanduser().resolve()
    output = Path(args.output).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"No existe el modelo de entrada: {source}")
    if source.suffix.lower() not in {".glb", ".fbx"} or source.suffix.lower() != output.suffix.lower():
        raise ValueError("La salida debe conservar la extensión GLB/FBX del modelo de entrada.")
    if source == output:
        raise ValueError("El modelo original se conserva; la salida debe tener otra ruta.")
    if int(args.resolution) not in VALID_RESOLUTIONS:
        raise ValueError("La resolución debe ser 1024, 2048 o 4096.")
    extra = _prepare_views(args)
    if args.mode != "original" and not Path(args.image).is_file():
        raise FileNotFoundError(f"No existe la imagen {args.image}")
    summary_path = Path(args.summary).expanduser().resolve()
    before_path = Path(args.before_preview).expanduser().resolve()
    after_path = Path(args.after_preview).expanduser().resolve()
    comparison_path = Path(args.comparison_preview).expanduser().resolve()
    for path in (output, summary_path, before_path, after_path, comparison_path):
        path.parent.mkdir(parents=True, exist_ok=True)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    _load_model(source)
    source_objects = list(bpy.context.scene.objects)
    meshes = [obj for obj in source_objects if obj.type == "MESH"]
    armatures = [obj for obj in source_objects if obj.type == "ARMATURE"]
    if not meshes:
        raise RuntimeError("El archivo GLB/FBX no contiene mallas.")
    original_uv_names = {obj.name: [layer.name for layer in obj.data.uv_layers] for obj in meshes}
    source_metrics = _scene_metrics(meshes, armatures, require_uv=False)
    source_bones = {bone.name for armature in armatures for bone in armature.data.bones}
    source_snapshot = {
        "mesh_count": len(meshes),
        "vertex_count": source_metrics["vertex_count"],
        "triangle_count": source_metrics["triangle_count"],
        "uv_layer_count": source_metrics["uv_layer_count"],
        "bone_names": source_bones,
    }

    projections = []
    camera_report = {"front_axis": None, "up_axis": None, "views": []}
    preview_camera = None
    preview_aspect = 1.0
    model_center = Vector((0.0, 0.0, 0.0))
    model_scale = 1.0
    if args.mode != "original":
        projections, camera_report = _projection_views(
            meshes, Path(args.image).expanduser().resolve(), extra, args.front_axis, args.up_axis
        )
        preview_camera = projections[0]["camera"]
        preview_aspect = int(projections[0]["image"].size[0]) / max(1, int(projections[0]["image"].size[1]))
        model_center = projections[0]["center"]
        model_scale = max(projections[0]["frame"]["view_width"], projections[0]["frame"]["view_height"])
        _create_preview_lights(bpy.context.scene, model_center, projections[0]["front"], projections[0]["up"], model_scale)
        _preview(bpy.context.scene, preview_camera, before_path, preview_aspect, model_scale)
    else:
        points = _all_points(meshes)
        minimum, maximum, extents = _bounds(points)
        model_center = (minimum + maximum) * 0.5
        model_scale = max(extents)
        camera_data = bpy.data.cameras.new("OriginalPreviewCamera")
        camera_data.type = "ORTHO"
        camera_data.ortho_scale = max(extents.x, extents.y, 1e-3) * 1.2
        preview_camera = bpy.data.objects.new("OriginalPreviewCamera", camera_data)
        bpy.context.scene.collection.objects.link(preview_camera)
        preview_camera.location = model_center + Vector((0.0, -model_scale * 2.0, 0.0))
        preview_camera.rotation_euler = Vector((0.0, 1.0, 0.0)).to_track_quat("-Z", "Y").to_euler()
        _create_preview_lights(bpy.context.scene, model_center, Vector((0.0, -1.0, 0.0)), Vector((0.0, 0.0, 1.0)), model_scale)
        _preview(bpy.context.scene, preview_camera, before_path, preview_aspect, model_scale)

    geometry_report = _repair_geometry(meshes, model_scale, args)
    specks_repaired = _repair_isolated_dark_specks(meshes) if args.repair_specks else 0
    depth_images = {}
    texture_report = {"target_image_count": 0, "resolution": None, "texture_images": []}
    scratch = output.parent / (output.stem + "_texture_work")
    scratch.mkdir(parents=True, exist_ok=True)
    if args.mode != "original":
        scene = bpy.context.scene
        _set_cpu_render(scene)
        for projection in projections:
            depth_images[projection["label"]] = _render_depth(scene, projection, scratch, args.resolution)
        scene.use_nodes = False
        texture_report = _bake_textures(
            meshes, projections, depth_images, int(args.resolution), float(args.exposure),
            float(args.saturation), scratch,
        )
    if armatures:
        # Normaliza/limita cuatro pesos y repara vacíos cercanos antes de exportar.
        from scripts.export_fbx import _repair_and_normalize_skin
        skin_repair = _repair_and_normalize_skin(meshes, armatures)
    else:
        skin_repair = {"repaired_vertices": 0, "weight_audit": None}

    if args.mode != "original":
        _preview(bpy.context.scene, preview_camera, after_path, preview_aspect, model_scale)
    else:
        # El modo Original no modifica texturas; la segunda imagen documenta el paso geométrico opcional.
        _preview(bpy.context.scene, preview_camera, after_path, preview_aspect, model_scale)
    comparison_report = _save_comparison(before_path, after_path, comparison_path)

    current_meshes = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
    current_armatures = [obj for obj in bpy.context.scene.objects if obj.type == "ARMATURE"]
    local_metrics = _scene_metrics(
        current_meshes, current_armatures,
        require_uv=source_snapshot["uv_layer_count"] > 0,
        strict_weights=bool(current_armatures),
    )
    if local_metrics["vertex_count"] != source_snapshot["vertex_count"]:
        raise RuntimeError("La operación alteró la cantidad de vértices; se conserva el modelo original.")
    if local_metrics["bone_count"] != len(source_bones):
        raise RuntimeError("La operación cambió la cantidad de huesos antes de exportar.")
    if {obj.name: [layer.name for layer in obj.data.uv_layers] for obj in current_meshes} != original_uv_names:
        # El importador puede renombrar objetos en una colisión, pero no se permite
        # modificar/borrar capas UV en el flujo de texturizado.
        uv_count_now = sum(len(obj.data.uv_layers) for obj in current_meshes)
        if uv_count_now < source_snapshot["uv_layer_count"]:
            raise RuntimeError("La operación eliminó capas UV originales.")
    for image in bpy.data.images:
        if image.source in {"FILE", "GENERATED"} and not image.packed_file:
            try:
                image.pack()
            except Exception:
                pass

    output.parent.mkdir(parents=True, exist_ok=True)
    _export_model(source_objects, output)
    final_metrics = _reimport_and_validate(
        output,
        source_snapshot,
        require_uv=source_snapshot["uv_layer_count"] > 0,
        target_resolution=int(args.resolution) if args.mode != "original" else None,
    )
    report = {
        "status": "ok",
        "mode": args.mode,
        "input": source.name,
        "output": output.name,
        "resolution": int(args.resolution) if args.mode != "original" else None,
        "projection": camera_report,
        "geometry_repair": geometry_report,
        "isolated_dark_specks_repaired": specks_repaired,
        "skin_repair_before_export": skin_repair,
        "source": {key: value for key, value in source_snapshot.items() if key != "bone_names"},
        "source_bone_count": len(source_bones),
        "local_after": local_metrics,
        "reimported_after": final_metrics,
        "texture": texture_report,
        "comparison": {
            "before": before_path.name,
            "after": after_path.name,
            "side_by_side": comparison_path.name,
            **comparison_report,
        },
        "uv_policy": "UVs originales conservadas; bake de color sobre la misma parametrización UV.",
        "render_policy": "Blender background/Cycles CPU; TRELLIS, CUDA y GPU no se cargan.",
        "limitations": [
            "La alineación automática estima ejes por dimensiones y aspecto de silueta; las fotos con encuadre/fondo extremos pueden requerir front-axis manual.",
            "La máscara automática funciona mejor con fondo liso o alpha; no es un segmentador semántico de personas.",
            "La validación estructural/reimportación no equivale a evaluación artística de identidad, anatomía, animación o Roblox Studio.",
        ],
    }
    summary_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("TEXTURE_PROJECTION_OK " + json.dumps(report, ensure_ascii=False), flush=True)
    return report


def main():
    args = parse_args()
    try:
        improve(args)
    except Exception:
        traceback.print_exc()
        raise SystemExit(1)


if __name__ == "__main__":
    main()
