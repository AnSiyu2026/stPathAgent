from __future__ import annotations

import csv
import json
import math
from collections import deque
from itertools import combinations
from pathlib import Path
from typing import Any

from pathology_agent.io_utils import ensure_dir, save_json
from pathology_agent.roi_utils import patch_id_from_info


def build_wsi_signature_summary(
    signature_scores: dict[str, dict[str, float]],
    patches_by_scale: dict[str, list[dict[str, Any]]],
    config: dict[str, Any],
) -> dict[str, Any]:
    summary_config = config.get("wsi_signature_summary", {})
    reference_scale = str(summary_config.get("reference_scale", _default_reference_scale(config)))
    reference_patches = patches_by_scale.get(reference_scale, [])

    records: list[dict[str, Any]] = []
    for patch in reference_patches:
        patch_id = patch_id_from_info(patch)
        signature = signature_scores.get(patch_id, {})
        coords = patch.get("coords")
        if signature and isinstance(coords, list) and len(coords) == 4:
            records.append(
                {
                    "patch_id": patch_id,
                    "coords": [int(value) for value in coords],
                    "Signature": {str(key): float(value) for key, value in signature.items()},
                }
            )
            if "array_position" in patch:
                records[-1]["array_position"] = patch["array_position"]
            if "slide_id" in patch:
                records[-1]["slide_id"] = patch["slide_id"]

    if not records:
        return {
            "reference_scale": reference_scale,
            "total_signature_patches": 0,
            "signatures": {},
            "signature_topology": _not_computed_topology("no_signature_patches"),
            "immune_hot": _not_computed_region("no_signature_patches"),
            "immune_cold": _not_computed_region("no_signature_patches"),
        }

    signature_names = sorted({name for record in records for name in record["Signature"]})
    signature_distribution = {
        name: _distribution([record["Signature"][name] for record in records if name in record["Signature"]])
        for name in signature_names
    }

    hotspot_thresholds = {
        str(key): float(value)
        for key, value in summary_config.get("hotspot_signature_thresholds", {}).items()
    }
    cold_thresholds = {
        str(key): float(value)
        for key, value in summary_config.get("immune_cold_signature_thresholds", {}).items()
    }

    signature_topology = _build_signature_topology(
        records=records,
        signature_names=signature_names,
        summary_config=summary_config,
        dynamic_signatures_enabled=bool(config.get("signature_designer", {}).get("enabled", False)),
    )

    return {
        "reference_scale": reference_scale,
        "total_signature_patches": len(records),
        "signatures": signature_distribution,
        "signature_topology": signature_topology,
        "immune_hot": _configured_region_summary(records, hotspot_thresholds, comparison="ge"),
        "immune_cold": _configured_region_summary(records, cold_thresholds, comparison="le"),
    }


def save_wsi_signature_summary_outputs(
    summary: dict[str, Any],
    output_dir: str | Path,
    basename: str = "wsi_signature_summary",
) -> None:
    output_path = Path(output_dir)
    ensure_dir(output_path)
    save_json(summary, output_path / f"{basename}.json")
    _write_summary_csv(summary, output_path / f"{basename}.csv")


def _default_reference_scale(config: dict[str, Any]) -> str:
    stpath_scales = config.get("stpath", {}).get("scales")
    if isinstance(stpath_scales, list) and stpath_scales:
        return str(stpath_scales[0])
    return "20x"


def _distribution(values: list[float]) -> dict[str, float]:
    sorted_values = sorted(float(value) for value in values)
    return {
        "min": _round(sorted_values[0]),
        "p50": _round(_percentile(sorted_values, 50)),
        "p75": _round(_percentile(sorted_values, 75)),
        "p90": _round(_percentile(sorted_values, 90)),
        "p95": _round(_percentile(sorted_values, 95)),
        "p99": _round(_percentile(sorted_values, 99)),
        "max": _round(sorted_values[-1]),
    }


def _percentile(sorted_values: list[float], percentile: float) -> float:
    if len(sorted_values) == 1:
        return sorted_values[0]
    position = (len(sorted_values) - 1) * percentile / 100.0
    lower = int(position)
    upper = min(lower + 1, len(sorted_values) - 1)
    weight = position - lower
    return sorted_values[lower] * (1.0 - weight) + sorted_values[upper] * weight


def _records_matching_thresholds(
    records: list[dict[str, Any]],
    thresholds: dict[str, float],
    comparison: str,
) -> list[dict[str, Any]]:
    if not thresholds:
        return []
    matched = []
    for record in records:
        signature = record["Signature"]
        if comparison == "ge":
            keep = all(float(signature.get(name, float("-inf"))) >= threshold for name, threshold in thresholds.items())
        elif comparison == "le":
            keep = all(float(signature.get(name, float("inf"))) <= threshold for name, threshold in thresholds.items())
        else:
            raise ValueError(f"Unsupported threshold comparison: {comparison}")
        if keep:
            matched.append(record)
    return matched


def _configured_region_summary(
    records: list[dict[str, Any]],
    thresholds: dict[str, float],
    comparison: str,
) -> dict[str, Any]:
    if not thresholds:
        threshold_key = (
            "hotspot_signature_thresholds"
            if comparison == "ge"
            else "immune_cold_signature_thresholds"
        )
        return _not_computed_region(f"{threshold_key}_not_configured")

    available_names = {name for record in records for name in record["Signature"]}
    missing_names = sorted(set(thresholds) - available_names)
    if missing_names:
        return _not_computed_region(
            "configured_signature_names_not_available",
            definition=thresholds,
            missing_signatures=missing_names,
        )

    matched_records = _records_matching_thresholds(records, thresholds, comparison=comparison)
    component_sizes = _component_sizes(matched_records)
    largest_component = component_sizes[0] if component_sizes else 0
    return {
        "status": "computed",
        "reason": None,
        "definition": thresholds,
        "comparison": comparison,
        "patch_count": len(matched_records),
        "patch_fraction": _fraction(len(matched_records), len(records)),
        "component_count": len(component_sizes),
        "largest_component_patch_count": largest_component,
        "largest_component_fraction_of_all": _fraction(largest_component, len(records)),
        "largest_component_fraction_of_hot": _fraction(largest_component, len(matched_records)),
        "top_component_patch_counts": component_sizes[:10],
    }


def _not_computed_region(
    reason: str,
    definition: dict[str, float] | None = None,
    missing_signatures: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "status": "not_computed",
        "reason": reason,
        "definition": definition or {},
        "missing_signatures": missing_signatures or [],
        "patch_count": None,
        "patch_fraction": None,
        "component_count": None,
        "largest_component_patch_count": None,
        "largest_component_fraction_of_all": None,
        "largest_component_fraction_of_hot": None,
        "top_component_patch_counts": [],
    }


def _build_signature_topology(
    records: list[dict[str, Any]],
    signature_names: list[str],
    summary_config: dict[str, Any],
    dynamic_signatures_enabled: bool,
) -> dict[str, Any]:
    topology_config = summary_config.get("signature_topology", {})
    if not isinstance(topology_config, dict):
        return _not_computed_topology("invalid_signature_topology_config")

    enabled_value = topology_config.get("enabled", "auto")
    if isinstance(enabled_value, str) and enabled_value.strip().lower() == "auto":
        enabled = dynamic_signatures_enabled
    else:
        enabled = bool(enabled_value)
    if not enabled:
        return _not_computed_topology("disabled")

    min_patches = max(2, int(topology_config.get("min_patches", 16)))
    if len(records) < min_patches:
        return _not_computed_topology(
            "insufficient_signature_patches",
            details={"available_patches": len(records), "minimum_patches": min_patches},
        )

    hotspot_percentile = float(topology_config.get("hotspot_percentile", 90.0))
    if not 0.0 < hotspot_percentile < 100.0:
        raise ValueError("wsi_signature_summary.signature_topology.hotspot_percentile must be between 0 and 100")

    absolute_thresholds_raw = topology_config.get("absolute_thresholds", {})
    absolute_thresholds = (
        {str(name): float(value) for name, value in absolute_thresholds_raw.items()}
        if isinstance(absolute_thresholds_raw, dict)
        else {}
    )
    adjacency, edges = _build_spatial_adjacency(records)
    topology_by_signature: dict[str, dict[str, Any]] = {}
    hotspot_indices: dict[str, set[int]] = {}

    for signature_name in signature_names:
        values_by_index = {
            index: float(record["Signature"][signature_name])
            for index, record in enumerate(records)
            if signature_name in record["Signature"]
        }
        if len(values_by_index) < min_patches:
            topology_by_signature[signature_name] = {
                "status": "not_computed",
                "reason": "insufficient_signature_values",
                "available_patch_count": len(values_by_index),
            }
            continue

        values = list(values_by_index.values())
        configured_threshold = absolute_thresholds.get(signature_name)
        if configured_threshold is None and max(values) - min(values) <= 1e-12:
            topology_by_signature[signature_name] = {
                "status": "not_computed",
                "reason": "constant_signature_values",
                "available_patch_count": len(values_by_index),
            }
            continue

        if configured_threshold is not None:
            selected = {
                index for index, value in values_by_index.items() if value >= configured_threshold
            }
            threshold = configured_threshold
            threshold_source = "configured_absolute"
            tie_limited = False
        else:
            selected, threshold, tie_limited = _ranked_hotspot_indices(
                records,
                values_by_index,
                hotspot_percentile,
            )
            threshold_source = "within_slide_ranked_percentile"

        component_sizes = _component_sizes_for_indices(selected, adjacency)
        largest_component = component_sizes[0] if component_sizes else 0
        singleton_patches = sum(size for size in component_sizes if size == 1)
        hot_count = len(selected)
        topology_by_signature[signature_name] = {
            "status": "computed",
            "reason": None,
            "available_patch_count": len(values_by_index),
            "threshold": _round(threshold),
            "threshold_source": threshold_source,
            "hotspot_percentile": hotspot_percentile if configured_threshold is None else None,
            "threshold_tie_limited": tie_limited,
            "patch_count": hot_count,
            "patch_fraction": _fraction(hot_count, len(values_by_index)),
            "component_count": len(component_sizes),
            "component_count_per_100_hot_patches": _rate(len(component_sizes), hot_count, 100.0),
            "largest_component_patch_count": largest_component,
            "largest_component_fraction_of_all": _fraction(largest_component, len(values_by_index)),
            "largest_component_fraction_of_hot": _fraction(largest_component, hot_count),
            "singleton_patch_fraction_of_hot": _fraction(singleton_patches, hot_count),
            "top_component_patch_counts": component_sizes[:10],
            "morans_i": _morans_i(values_by_index, edges),
        }
        hotspot_indices[signature_name] = selected

    include_colocalization = bool(topology_config.get("include_pairwise_colocalization", True))
    max_pairs = max(0, int(topology_config.get("max_pairs", 28)))
    colocalization = (
        _pairwise_colocalization(hotspot_indices, adjacency, max_pairs=max_pairs)
        if include_colocalization and max_pairs > 0
        else {}
    )
    computed_count = sum(
        1 for stats in topology_by_signature.values() if stats.get("status") == "computed"
    )
    return {
        "status": "computed" if computed_count else "not_computed",
        "reason": None if computed_count else "no_variable_signatures",
        "method": {
            "default_threshold_source": "within_slide_ranked_percentile",
            "hotspot_percentile": hotspot_percentile,
            "label_free": True,
            "interpretation": "Relative hotspot geometry only; use whole-slide distributions for absolute abundance.",
        },
        "reference_patch_count": len(records),
        "adjacency_edge_count": len(edges),
        "computed_signature_count": computed_count,
        "signatures": topology_by_signature,
        "pairwise_colocalization": colocalization,
    }


def _not_computed_topology(
    reason: str,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "status": "not_computed",
        "reason": reason,
        "method": {},
        "signatures": {},
        "pairwise_colocalization": {},
    }
    if details:
        result.update(details)
    return result


def _ranked_hotspot_indices(
    records: list[dict[str, Any]],
    values_by_index: dict[int, float],
    hotspot_percentile: float,
) -> tuple[set[int], float, bool]:
    hotspot_fraction = (100.0 - hotspot_percentile) / 100.0
    hotspot_count = max(1, int(math.ceil(len(values_by_index) * hotspot_fraction)))
    ranked = sorted(
        values_by_index,
        key=lambda index: (-values_by_index[index], str(records[index]["patch_id"])),
    )
    selected = set(ranked[:hotspot_count])
    threshold = min(values_by_index[index] for index in selected)
    tie_limited = any(
        index not in selected and abs(value - threshold) <= 1e-12
        for index, value in values_by_index.items()
    )
    return selected, threshold, tie_limited


def _pairwise_colocalization(
    hotspot_indices: dict[str, set[int]],
    adjacency: list[set[int]],
    max_pairs: int,
) -> dict[str, dict[str, Any]]:
    output: dict[str, dict[str, Any]] = {}
    valid_names = sorted(name for name, indices in hotspot_indices.items() if indices)
    for signature_a, signature_b in list(combinations(valid_names, 2))[:max_pairs]:
        indices_a = hotspot_indices[signature_a]
        indices_b = hotspot_indices[signature_b]
        overlap = indices_a & indices_b
        union = indices_a | indices_b
        touching_a = sum(
            1 for index in indices_a if any(neighbor in indices_b for neighbor in adjacency[index])
        )
        touching_b = sum(
            1 for index in indices_b if any(neighbor in indices_a for neighbor in adjacency[index])
        )
        pair_name = f"{signature_a}__{signature_b}"
        output[pair_name] = {
            "status": "computed",
            "signature_a": signature_a,
            "signature_b": signature_b,
            "hotspot_jaccard": _fraction(len(overlap), len(union)),
            "hotspot_overlap_fraction_of_smaller": _fraction(
                len(overlap), min(len(indices_a), len(indices_b))
            ),
            "neighbor_contact_mean": _round(
                (
                    _fraction(touching_a, len(indices_a))
                    + _fraction(touching_b, len(indices_b))
                )
                / 2.0
            ),
        }
    return output


def _morans_i(values_by_index: dict[int, float], edges: list[tuple[int, int]]) -> float | None:
    if len(values_by_index) < 2:
        return None
    mean_value = sum(values_by_index.values()) / len(values_by_index)
    centered = {index: value - mean_value for index, value in values_by_index.items()}
    denominator = sum(value * value for value in centered.values())
    if denominator <= 1e-12:
        return None
    valid_edges = [edge for edge in edges if edge[0] in centered and edge[1] in centered]
    if not valid_edges:
        return None
    numerator = sum(centered[left] * centered[right] for left, right in valid_edges)
    return _round(len(centered) * numerator / (len(valid_edges) * denominator))


def _component_sizes(records: list[dict[str, Any]]) -> list[int]:
    if not records:
        return []
    adjacency, _ = _build_spatial_adjacency(records)
    return _component_sizes_for_indices(set(range(len(records))), adjacency)


def _build_spatial_adjacency(
    records: list[dict[str, Any]],
) -> tuple[list[set[int]], list[tuple[int, int]]]:
    if not records:
        return [], []
    slide_groups: dict[str | None, list[int]] = {}
    for index, record in enumerate(records):
        slide_groups.setdefault(record.get("slide_id"), []).append(index)
    if len(slide_groups) > 1:
        # Build each graph in the native slide grid, then form a disconnected union.
        adjacency = [set() for _ in records]
        edges = []
        for indices in slide_groups.values():
            _, local_edges = _build_spatial_adjacency([records[index] for index in indices])
            for local_left, local_right in local_edges:
                left, right = indices[local_left], indices[local_right]
                adjacency[left].add(right)
                adjacency[right].add(left)
                edges.append((left, right))
        return adjacency, edges
    if any("array_position" in record for record in records):
        if not all("array_position" in record for record in records):
            raise ValueError("Cannot mix ST array positions with inferred patch-grid positions")
        positions = {tuple(record["array_position"]): index for index, record in enumerate(records)}
        if len(positions) != len(records):
            raise ValueError("Duplicate ST array positions")
        adjacency = [set() for _ in records]
        edges = []
        for (x, y), left in positions.items():
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    right = positions.get((x + dx, y + dy))
                    if right is not None and right > left:
                        adjacency[left].add(right)
                        adjacency[right].add(left)
                        edges.append((left, right))
        return adjacency, edges
    widths = sorted(max(1, record["coords"][2] - record["coords"][0]) for record in records)
    heights = sorted(max(1, record["coords"][3] - record["coords"][1]) for record in records)
    median_width = widths[len(widths) // 2]
    median_height = heights[len(heights) // 2]
    centers = [_center(record["coords"]) for record in records]
    buckets: dict[tuple[int, int], list[int]] = {}
    for index, (center_x, center_y) in enumerate(centers):
        bucket = (math.floor(center_x / median_width), math.floor(center_y / median_height))
        buckets.setdefault(bucket, []).append(index)

    adjacency: list[set[int]] = [set() for _ in records]
    edges: list[tuple[int, int]] = []
    for left, (left_x, left_y) in enumerate(centers):
        bucket_x = math.floor(left_x / median_width)
        bucket_y = math.floor(left_y / median_height)
        for offset_x in range(-2, 3):
            for offset_y in range(-2, 3):
                for right in buckets.get((bucket_x + offset_x, bucket_y + offset_y), []):
                    if right <= left:
                        continue
                    right_x, right_y = centers[right]
                    if (
                        abs(left_x - right_x) <= median_width * 1.1
                        and abs(left_y - right_y) <= median_height * 1.1
                    ):
                        adjacency[left].add(right)
                        adjacency[right].add(left)
                        edges.append((left, right))
    return adjacency, edges


def _component_sizes_for_indices(
    selected_indices: set[int],
    adjacency: list[set[int]],
) -> list[int]:
    if not selected_indices:
        return []

    seen: set[int] = set()
    sizes: list[int] = []
    for start in sorted(selected_indices):
        if start in seen:
            continue
        queue: deque[int] = deque([start])
        seen.add(start)
        size = 0
        while queue:
            current = queue.popleft()
            size += 1
            for neighbor in adjacency[current]:
                if neighbor in selected_indices and neighbor not in seen:
                    seen.add(neighbor)
                    queue.append(neighbor)
        sizes.append(size)
    return sorted(sizes, reverse=True)


def _center(coords: list[int]) -> tuple[float, float]:
    return ((coords[0] + coords[2]) / 2.0, (coords[1] + coords[3]) / 2.0)


def _fraction(numerator: int, denominator: int) -> float:
    if denominator <= 0:
        return 0.0
    return _round(float(numerator) / float(denominator))


def _rate(numerator: int, denominator: int, multiplier: float) -> float:
    if denominator <= 0:
        return 0.0
    return _round(float(numerator) / float(denominator) * multiplier)


def _round(value: float) -> float:
    return round(float(value), 6)


def _write_summary_csv(summary: dict[str, Any], path: Path) -> None:
    fieldnames = [
        "section",
        "name",
        "reference_scale",
        "total_signature_patches",
        "min",
        "p50",
        "p75",
        "p90",
        "p95",
        "p99",
        "max",
        "status",
        "reason",
        "threshold",
        "threshold_source",
        "hotspot_percentile",
        "patch_count",
        "patch_fraction",
        "component_count",
        "component_count_per_100_hot_patches",
        "largest_component_patch_count",
        "largest_component_fraction_of_all",
        "largest_component_fraction_of_hot",
        "singleton_patch_fraction_of_hot",
        "morans_i",
        "signature_a",
        "signature_b",
        "hotspot_jaccard",
        "hotspot_overlap_fraction_of_smaller",
        "neighbor_contact_mean",
        "definition_json",
    ]
    ensure_dir(path.parent)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(_summary_csv_rows(summary))


def _summary_csv_rows(summary: dict[str, Any]) -> list[dict[str, Any]]:
    reference_scale = summary.get("reference_scale", "")
    total_signature_patches = summary.get("total_signature_patches", 0)
    rows: list[dict[str, Any]] = []

    signatures = summary.get("signatures", {})
    if isinstance(signatures, dict):
        for name, stats in sorted(signatures.items()):
            if not isinstance(stats, dict):
                continue
            rows.append(
                {
                    "section": "signature",
                    "name": name,
                    "reference_scale": reference_scale,
                    "total_signature_patches": total_signature_patches,
                    "min": stats.get("min", ""),
                    "p50": stats.get("p50", ""),
                    "p75": stats.get("p75", ""),
                    "p90": stats.get("p90", ""),
                    "p95": stats.get("p95", ""),
                    "p99": stats.get("p99", ""),
                    "max": stats.get("max", ""),
                    "definition_json": "",
                }
            )

    for section in ["immune_hot", "immune_cold"]:
        stats = summary.get(section, {})
        if not isinstance(stats, dict):
            continue
        rows.append(
            {
                "section": section,
                "name": section,
                "reference_scale": reference_scale,
                "total_signature_patches": total_signature_patches,
                "status": stats.get("status", ""),
                "reason": stats.get("reason", ""),
                "patch_count": stats.get("patch_count", ""),
                "patch_fraction": stats.get("patch_fraction", ""),
                "component_count": stats.get("component_count", ""),
                "largest_component_patch_count": stats.get("largest_component_patch_count", ""),
                "largest_component_fraction_of_all": stats.get("largest_component_fraction_of_all", ""),
                "largest_component_fraction_of_hot": stats.get("largest_component_fraction_of_hot", ""),
                "definition_json": json.dumps(stats.get("definition", {}), ensure_ascii=True, sort_keys=True),
            }
        )

    topology = summary.get("signature_topology", {})
    if isinstance(topology, dict):
        topology_method = topology.get("method", {})
        topology_signatures = topology.get("signatures", {})
        if isinstance(topology_signatures, dict):
            for name, stats in sorted(topology_signatures.items()):
                if not isinstance(stats, dict):
                    continue
                rows.append(
                    {
                        "section": "signature_topology",
                        "name": name,
                        "reference_scale": reference_scale,
                        "total_signature_patches": total_signature_patches,
                        "status": stats.get("status", ""),
                        "reason": stats.get("reason", ""),
                        "threshold": stats.get("threshold", ""),
                        "threshold_source": stats.get("threshold_source", ""),
                        "hotspot_percentile": stats.get("hotspot_percentile", ""),
                        "patch_count": stats.get("patch_count", ""),
                        "patch_fraction": stats.get("patch_fraction", ""),
                        "component_count": stats.get("component_count", ""),
                        "component_count_per_100_hot_patches": stats.get(
                            "component_count_per_100_hot_patches", ""
                        ),
                        "largest_component_patch_count": stats.get("largest_component_patch_count", ""),
                        "largest_component_fraction_of_all": stats.get(
                            "largest_component_fraction_of_all", ""
                        ),
                        "largest_component_fraction_of_hot": stats.get(
                            "largest_component_fraction_of_hot", ""
                        ),
                        "singleton_patch_fraction_of_hot": stats.get(
                            "singleton_patch_fraction_of_hot", ""
                        ),
                        "morans_i": stats.get("morans_i", ""),
                        "definition_json": json.dumps(topology_method, ensure_ascii=True, sort_keys=True),
                    }
                )
        pairwise = topology.get("pairwise_colocalization", {})
        if isinstance(pairwise, dict):
            for name, stats in sorted(pairwise.items()):
                if not isinstance(stats, dict):
                    continue
                rows.append(
                    {
                        "section": "signature_colocalization",
                        "name": name,
                        "reference_scale": reference_scale,
                        "total_signature_patches": total_signature_patches,
                        "status": stats.get("status", ""),
                        "signature_a": stats.get("signature_a", ""),
                        "signature_b": stats.get("signature_b", ""),
                        "hotspot_jaccard": stats.get("hotspot_jaccard", ""),
                        "hotspot_overlap_fraction_of_smaller": stats.get(
                            "hotspot_overlap_fraction_of_smaller", ""
                        ),
                        "neighbor_contact_mean": stats.get("neighbor_contact_mean", ""),
                        "definition_json": json.dumps(topology_method, ensure_ascii=True, sort_keys=True),
                    }
                )
    return rows
