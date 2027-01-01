"""Funciones puras para validar correspondencia y transferir pesos por cercanía.

El llamador Blender aporta vecinos de superficie obtenidos con mathutils.kdtree;
este módulo no depende de Blender y permite probar los umbrales sin GPU.
"""

from __future__ import annotations

import math
from typing import Iterable, Mapping


def validate_correspondence(
    distances: Iterable[float],
    *,
    model_scale: float,
    max_distance_ratio: float = 0.04,
    required_coverage: float = 0.95,
) -> dict[str, float | int | bool]:
    """Falla de forma cerrada si las mallas importadas no coinciden suficientemente.

    ``distances`` contiene la distancia de cada vértice texturizado al punto más
    cercano de la malla UniRig, ya después de alinear centros y escala uniforme.
    """
    values = [float(value) for value in distances]
    if not values:
        raise ValueError("No hay vértices para validar la correspondencia espacial.")
    if not math.isfinite(model_scale) or model_scale <= 0:
        raise ValueError("model_scale debe ser positivo y finito.")
    if not math.isfinite(max_distance_ratio) or not 0 < max_distance_ratio <= 0.25:
        raise ValueError("max_distance_ratio debe estar entre 0 y 0.25.")
    if not 0.5 <= required_coverage <= 1.0:
        raise ValueError("required_coverage debe estar entre 0.5 y 1.")
    if any(not math.isfinite(value) or value < 0 for value in values):
        raise ValueError("La lista de distancias contiene valores inválidos.")
    ordered = sorted(values)
    threshold = model_scale * max_distance_ratio
    p95 = ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)]
    coverage = sum(value <= threshold for value in values) / len(values)
    report: dict[str, float | int | bool] = {
        "vertex_count": len(values),
        "model_scale": float(model_scale),
        "max_distance_ratio": float(max_distance_ratio),
        "threshold": threshold,
        "mean_distance": sum(values) / len(values),
        "p95_distance": p95,
        "max_distance": max(values),
        "coverage_at_threshold": coverage,
        "passed": p95 <= threshold and coverage >= required_coverage,
    }
    if not report["passed"]:
        raise ValueError(
            "Correspondencia geométrica insuficiente: "
            f"p95={p95:.6g}, cobertura={coverage:.1%}, umbral={threshold:.6g}; "
            "se cancela la transferencia de pesos para evitar un rig incorrecto."
        )
    return report


def blend_neighbor_weights(
    neighbors: Iterable[tuple[float, Mapping[str, float]]],
    *,
    max_influences: int = 4,
) -> dict[str, float]:
    """Combina localmente los pesos de vértices cercanos y devuelve pesos normalizados.

    Si hay uno o más vecinos coincidentes (distancia casi cero), solo se mezclan
    esos vecinos exactos. En los demás casos se usa ponderación inversa a distancia,
    se conservan como máximo cuatro huesos y la suma queda normalizada a uno.
    """
    if not 1 <= int(max_influences) <= 8:
        raise ValueError("max_influences debe estar entre 1 y 8.")
    rows = []
    for distance, weights in neighbors:
        distance = float(distance)
        if not math.isfinite(distance) or distance < 0:
            raise ValueError("Distancia de vecino inválida.")
        clean = {
            str(name): float(value)
            for name, value in weights.items()
            if math.isfinite(float(value)) and float(value) > 0
        }
        if clean:
            rows.append((distance, clean))
    exact = [row for row in rows if row[0] <= 1e-8]
    if exact:
        rows = exact
    if not rows:
        return {}
    totals: dict[str, float] = {}
    for distance, weights in rows:
        factor = 1.0 if exact else 1.0 / max(distance, 1e-8)
        for bone, value in weights.items():
            totals[bone] = totals.get(bone, 0.0) + value * factor
    selected = sorted(totals.items(), key=lambda pair: (-pair[1], pair[0]))[: int(max_influences)]
    total = sum(value for _, value in selected)
    if not math.isfinite(total) or total <= 0:
        return {}
    return {bone: value / total for bone, value in selected}


def validate_vertex_weights(
    rows: Iterable[Iterable[float]],
    *,
    max_influences: int = 4,
    tolerance: float = 1e-4,
) -> dict[str, float | int | bool]:
    """Comprueba que cada vértice tenga hasta N pesos finitos que sumen uno.

    ``rows`` contiene solo las influencias que apuntan a huesos de la armature.
    Esta misma regla se usa antes de exportar y al reimportar GLB/FBX.
    """
    if not 1 <= int(max_influences) <= 8:
        raise ValueError("max_influences debe estar entre 1 y 8.")
    if not math.isfinite(float(tolerance)) or not 0 < float(tolerance) <= 0.05:
        raise ValueError("tolerance debe estar entre 0 y 0.05.")
    sums = []
    zero_vertices = 0
    over_limit_vertices = 0
    non_normalized_vertices = 0
    max_observed = 0
    for row in rows:
        values = [float(value) for value in row]
        if any(not math.isfinite(value) or value < 0 for value in values):
            raise ValueError("Se encontró un peso negativo o no finito.")
        weights = [value for value in values if value > 1e-8]
        max_observed = max(max_observed, len(weights))
        if not weights:
            zero_vertices += 1
            continue
        if len(weights) > int(max_influences):
            over_limit_vertices += 1
        total = sum(weights)
        sums.append(total)
        if abs(total - 1.0) > float(tolerance):
            non_normalized_vertices += 1
    count = zero_vertices + len(sums)
    return {
        "vertex_count": count,
        "zero_weight_vertex_count": zero_vertices,
        "over_limit_vertex_count": over_limit_vertices,
        "non_normalized_vertex_count": non_normalized_vertices,
        "max_influences_observed": max_observed,
        "weight_sum_min": min(sums) if sums else 0.0,
        "weight_sum_max": max(sums) if sums else 0.0,
        "weights_valid": count > 0 and zero_vertices == 0 and over_limit_vertices == 0 and non_normalized_vertices == 0,
    }


def bone_influence_report(bone_names: Iterable[str], weighted_names: Iterable[str]) -> dict[str, list[str]]:
    """Identifica huesos sin influencia y avisa de dedos/manos sin pesos directos."""
    names = sorted({str(name) for name in bone_names})
    weighted = {str(name) for name in weighted_names}
    unweighted = [name for name in names if name not in weighted]
    digit_tokens = ("hand", "wrist", "finger", "thumb", "index", "middle", "ring", "pinky", "little", "digit")
    unweighted_digits = [name for name in unweighted if any(token in name.lower() for token in digit_tokens)]
    return {
        "weighted_bones": sorted(name for name in names if name in weighted),
        "unweighted_bones": unweighted,
        "unweighted_hand_or_digit_bones": unweighted_digits,
    }
