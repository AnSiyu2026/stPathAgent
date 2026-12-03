from __future__ import annotations

import hashlib
import math
from typing import Any

from pathology_agent.data_structures import validate_roi_schema


def compute_iou(coords_a: list[int], coords_b: list[int]) -> float:
    ax1, ay1, ax2, ay2 = coords_a
    bx1, by1, bx2, by2 = coords_b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    intersection = inter_w * inter_h

    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - intersection
    if union <= 0:
        return 0.0
    return float(intersection / union)


def is_duplicate_roi(new_roi: dict[str, Any], existing_rois: list[dict[str, Any]], threshold: float) -> bool:
    new_coords = new_roi["image"]["coords"]
    slide_id = new_roi["image"].get("slide_id")
    return any(
        roi["image"].get("slide_id") == slide_id
        and compute_iou(new_coords, roi["image"]["coords"]) > threshold
        for roi in existing_rois
    )


def make_roi(
    coords: list[int],
    scale: str,
    patch_path: str,
    source: str,
    query: str,
    signature: dict,
    caption: str,
    slide_id: str | None = None,
) -> dict[str, Any]:
    roi = {
        "image": {
            "coords": [int(value) for value in coords],
            "scale": scale,
            "patch_path": patch_path,
        },
        "source": source,
        "query": query,
        "Signature": {str(key): float(value) for key, value in signature.items()},
        "caption": caption,
    }
    if slide_id is not None:
        roi["image"]["slide_id"] = slide_id
    validate_roi_schema(roi)
    return roi


def patch_id_from_info(patch_info: dict[str, Any]) -> str:
    if "patch_id" in patch_info:
        return str(patch_info["patch_id"])
    coords = ",".join(str(int(value)) for value in patch_info["coords"])
    raw = f"{patch_info['scale']}|{coords}|{patch_info.get('patch_path', '')}"
    if patch_info.get("slide_id"):
        raw = f"{patch_info['slide_id']}|{raw}"
    digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]
    return f"{patch_info['scale']}:{digest}"


def attach_patch_ids(patches_by_scale: dict[str, list[dict[str, Any]]]) -> dict[str, list[dict[str, Any]]]:
    for scale, patches in patches_by_scale.items():
        for idx, patch in enumerate(patches):
            patch.setdefault("scale", scale)
            patch.setdefault("patch_id", patch_id_from_info(patch) if "coords" in patch else f"{scale}:{idx:06d}")
    return patches_by_scale


def aggregate_signature_for_patch(
    patch_info: dict[str, Any],
    patches_by_scale: dict[str, list[dict[str, Any]]],
    signature_scores: dict[str, dict[str, float]],
    reference_scale: str = "20x",
    include_distribution_stats: bool = False,
    top_fraction: float = 0.2,
    percentile: float = 90.0,
    allow_overlap_fallback: bool = True,
) -> dict[str, float]:
    direct_signature = signature_scores.get(patch_id_from_info(patch_info), {})
    if direct_signature:
        return {str(key): float(value) for key, value in direct_signature.items()}

    target_coords = _normalized_coords(patch_info.get("coords"))
    if target_coords is None:
        return {}

    reference_patches = [
        patch for patch in patches_by_scale.get(reference_scale, [])
        if patch.get("slide_id") == patch_info.get("slide_id")
    ]
    contained_signatures = _collect_reference_signatures(
        target_coords=target_coords,
        reference_patches=reference_patches,
        signature_scores=signature_scores,
        require_center_inside=True,
    )
    if contained_signatures:
        return _aggregate_signatures(contained_signatures, include_distribution_stats, top_fraction, percentile)
    if not allow_overlap_fallback:
        return {}

    overlapping_signatures = _collect_reference_signatures(
        target_coords=target_coords,
        reference_patches=reference_patches,
        signature_scores=signature_scores,
        require_center_inside=False,
    )
    return _aggregate_signatures(overlapping_signatures, include_distribution_stats, top_fraction, percentile)


def _collect_reference_signatures(
    target_coords: list[int],
    reference_patches: list[dict[str, Any]],
    signature_scores: dict[str, dict[str, float]],
    require_center_inside: bool,
) -> list[dict[str, float]]:
    signatures: list[dict[str, float]] = []
    for reference_patch in reference_patches:
        reference_coords = _normalized_coords(reference_patch.get("coords"))
        if reference_coords is None:
            continue
        if require_center_inside:
            if not _center_inside(reference_coords, target_coords):
                continue
        elif compute_iou(reference_coords, target_coords) <= 0.0:
            continue
        signature = signature_scores.get(patch_id_from_info(reference_patch), {})
        if signature:
            signatures.append({str(key): float(value) for key, value in signature.items()})
    return signatures


def _aggregate_signatures(
    signatures: list[dict[str, float]],
    include_distribution_stats: bool,
    top_fraction: float,
    percentile: float,
) -> dict[str, float]:
    if not signatures:
        return {}
    keys = sorted({key for signature in signatures for key in signature})
    aggregated: dict[str, float] = {}
    for key in keys:
        values = sorted(float(signature[key]) for signature in signatures if key in signature)
        if not values:
            continue
        mean_value = float(sum(values) / len(values))
        aggregated[key] = mean_value
        if include_distribution_stats:
            safe_top_fraction = min(max(float(top_fraction), 0.0), 1.0)
            top_count = max(1, int(math.ceil(len(values) * safe_top_fraction)))
            top_values = values[-top_count:]
            percentile_label = _percentile_label(percentile)
            top_label = _top_fraction_label(safe_top_fraction)
            aggregated[f"{key}_max"] = float(values[-1])
            aggregated[f"{key}_{percentile_label}"] = _percentile(values, percentile)
            aggregated[f"{key}_{top_label}_mean"] = float(sum(top_values) / len(top_values))
    return aggregated


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    if len(values) == 1:
        return float(values[0])
    clipped = min(max(float(percentile), 0.0), 100.0)
    position = (len(values) - 1) * clipped / 100.0
    lower = int(position)
    upper = min(lower + 1, len(values) - 1)
    weight = position - lower
    return float(values[lower] * (1.0 - weight) + values[upper] * weight)


def _percentile_label(percentile: float) -> str:
    return f"p{int(round(min(max(float(percentile), 0.0), 100.0)))}"


def _top_fraction_label(top_fraction: float) -> str:
    return f"top{int(round(min(max(float(top_fraction), 0.0), 1.0) * 100.0))}"


def _normalized_coords(coords: Any) -> list[int] | None:
    if not isinstance(coords, list) or len(coords) != 4:
        return None
    return [int(value) for value in coords]


def _center_inside(inner_coords: list[int], outer_coords: list[int]) -> bool:
    x1, y1, x2, y2 = inner_coords
    ox1, oy1, ox2, oy2 = outer_coords
    center_x = (x1 + x2) / 2.0
    center_y = (y1 + y2) / 2.0
    return ox1 <= center_x < ox2 and oy1 <= center_y < oy2


def find_patch_by_selection(
    selection: dict[str, Any],
    patches_by_scale: dict[str, list[dict[str, Any]]],
) -> dict[str, Any] | None:
    patch_id = selection.get("patch_id")
    slide_id = selection.get("slide_id")
    if patch_id is not None:
        matches = [
            patch for patches in patches_by_scale.values() for patch in patches
            if patch_id_from_info(patch) == str(patch_id)
            and (slide_id is None or patch.get("slide_id") == slide_id)
        ]
        return matches[0] if len(matches) == 1 else None
    scale = selection.get("scale")
    coords = selection.get("coords")
    if not scale or not isinstance(coords, list) or len(coords) != 4:
        return None
    patches = patches_by_scale.get(scale, [])
    if slide_id is not None:
        patches = [patch for patch in patches if patch.get("slide_id") == slide_id]
    elif len({patch.get("slide_id") for patch in patches}) > 1:
        # Coordinates alone do not identify a region in a multi-slide case.
        return None
    for patch in patches:
        if [int(value) for value in patch.get("coords", [])] == [int(value) for value in coords]:
            return patch
    best_patch = None
    best_iou = 0.0
    for patch in patches:
        patch_coords = patch.get("coords")
        if not patch_coords:
            continue
        iou = compute_iou([int(value) for value in coords], [int(value) for value in patch_coords])
        if iou > best_iou:
            best_iou = iou
            best_patch = patch
    return best_patch if best_iou >= 0.99 else None
