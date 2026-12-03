"""Training-case metadata and numerical features for diagnostic policy learning."""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any


NUMERIC_STATS = ("min", "p50", "p75", "p90", "p95", "p99", "max")


def build_feature_vector(record: dict[str, Any]) -> dict[str, float]:
    features: dict[str, float] = {}
    summary = record.get("wsi_signature_summary")
    if isinstance(summary, dict):
        signatures = summary.get("signatures", {})
        if isinstance(signatures, dict):
            for signature_name, stats in signatures.items():
                if not isinstance(stats, dict):
                    continue
                for stat_name in NUMERIC_STATS:
                    value = _safe_float(stats.get(stat_name))
                    if value is not None:
                        features[f"wsi.{signature_name}.{stat_name}"] = value
        for section in ("immune_hot", "immune_cold"):
            stats = summary.get(section, {})
            if not isinstance(stats, dict):
                continue
            for key in (
                "patch_count",
                "patch_fraction",
                "component_count",
                "largest_component_patch_count",
                "largest_component_fraction_of_all",
                "largest_component_fraction_of_hot",
            ):
                value = _safe_float(stats.get(key))
                if value is not None:
                    features[f"wsi.{section}.{key}"] = value

        topology = summary.get("signature_topology", {})
        if isinstance(topology, dict) and topology.get("status") == "computed":
            topology_signatures = topology.get("signatures", {})
            if isinstance(topology_signatures, dict):
                for signature_name, stats in topology_signatures.items():
                    if not isinstance(stats, dict) or stats.get("status") != "computed":
                        continue
                    for key in (
                        "patch_fraction",
                        "component_count_per_100_hot_patches",
                        "largest_component_fraction_of_all",
                        "largest_component_fraction_of_hot",
                        "singleton_patch_fraction_of_hot",
                        "morans_i",
                    ):
                        value = _safe_float(stats.get(key))
                        if value is not None:
                            features[f"wsi.{signature_name}.topology_{key}"] = value

            pairwise = topology.get("pairwise_colocalization", {})
            if isinstance(pairwise, dict):
                for pair_name, stats in pairwise.items():
                    if not isinstance(stats, dict) or stats.get("status") != "computed":
                        continue
                    for key in (
                        "hotspot_jaccard",
                        "hotspot_overlap_fraction_of_smaller",
                        "neighbor_contact_mean",
                    ):
                        value = _safe_float(stats.get(key))
                        if value is not None:
                            features[f"spatial_pair.{pair_name}.{key}"] = value

    rois = record.get("rois", [])
    if isinstance(rois, list):
        _add_roi_features(features, rois)
    return features


def compact_rois(rois: Any) -> list[dict[str, Any]]:
    if not isinstance(rois, list):
        return []
    compact = []
    for idx, roi in enumerate(rois):
        if not isinstance(roi, dict):
            continue
        image = roi.get("image") if isinstance(roi.get("image"), dict) else {}
        signature = roi.get("Signature") if isinstance(roi.get("Signature"), dict) else {}
        compact.append(
            {
                "roi_id": f"ROI_{idx + 1:04d}",
                "source": roi.get("source", ""),
                "query": _short_text(roi.get("query"), 180),
                "caption": _short_text(roi.get("caption"), 320),
                "scale": image.get("scale", ""),
                "coords": image.get("coords", []),
                "Signature": {str(key): float(value) for key, value in signature.items() if _safe_float(value) is not None},
            }
        )
    return compact


def load_wsi_signature_summary(case_dir: Path) -> dict[str, Any]:
    for rel_path in (
        "final/wsi_signature_summary.json",
        "stpath/wsi_signature_summary.json",
    ):
        path = case_dir / rel_path
        if not path.exists():
            continue
        try:
            with path.open("r", encoding="utf-8") as handle:
                summary = json.load(handle)
            if isinstance(summary, dict):
                return summary
        except Exception:
            continue
    return {}


def load_case_metadata(case_dir: Path) -> dict[str, Any]:
    for filename in ("question_metadata.json", "case_metadata.json"):
        path = case_dir / filename
        if not path.exists():
            continue
        try:
            with path.open("r", encoding="utf-8") as handle:
                metadata = json.load(handle)
            if isinstance(metadata, dict):
                return metadata
        except Exception:
            continue
    return {}


def task_key_from_text(task_text: str) -> str:
    text = str(task_text or "")
    match = re.search(r"^Task type:\s*(.+?)\s*$", text, flags=re.IGNORECASE | re.MULTILINE)
    if match:
        return _normalize_task_key(match.group(1))
    match = re.search(r"^Task:\s*(.+?)\s*$", text, flags=re.IGNORECASE | re.MULTILINE)
    if match:
        return _normalize_task_key(match.group(1))
    return _normalize_task_key(text.splitlines()[0] if text.splitlines() else text)


def _add_roi_features(features: dict[str, float], rois: list[dict[str, Any]]) -> None:
    signature_values: dict[str, list[float]] = {}
    source_counts = Counter()
    scale_counts = Counter()
    for roi in rois:
        if not isinstance(roi, dict):
            continue
        source_counts[str(roi.get("source", "")).lower() or "unknown"] += 1
        scale = str(roi.get("scale") or roi.get("image", {}).get("scale") or "")
        scale_counts[scale or "unknown"] += 1
        signature = roi.get("Signature")
        if not isinstance(signature, dict):
            continue
        for key, value in signature.items():
            numeric = _safe_float(value)
            if numeric is not None:
                signature_values.setdefault(str(key), []).append(numeric)

    features["roi.count"] = float(len(rois))
    for source, count in source_counts.items():
        features[f"roi.source.{source}.fraction"] = count / max(1, len(rois))
    for scale, count in scale_counts.items():
        features[f"roi.scale.{scale}.fraction"] = count / max(1, len(rois))
    for name, values in signature_values.items():
        values = sorted(values)
        features[f"roi.{name}.mean"] = sum(values) / len(values)
        features[f"roi.{name}.max"] = values[-1]
        features[f"roi.{name}.p90"] = _percentile(values, 90)


def _safe_float(value: Any) -> float | None:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(numeric) or math.isinf(numeric):
        return None
    return numeric


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    if len(values) == 1:
        return float(values[0])
    position = (len(values) - 1) * percentile / 100.0
    lower = int(position)
    upper = min(lower + 1, len(values) - 1)
    weight = position - lower
    return float(values[lower] * (1.0 - weight) + values[upper] * weight)


def _normalize_task_key(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(value).strip().lower()).strip("_")


def _short_text(value: Any, max_chars: int = 640) -> str:
    text = " ".join(str(value or "").split())
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3] + "..."
