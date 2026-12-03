from __future__ import annotations

import json
import logging
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any


NUMERIC_STATS = ("min", "p50", "p75", "p90", "p95", "p99", "max")


class ExperienceMemory:
    """Lightweight training-set case memory for final-answer calibration."""

    def __init__(self, config: dict[str, Any]):
        self.config = config.get("experience_memory", {})
        self.enabled = bool(self.config.get("enabled", False))
        self.memory_path = self.config.get("memory_path")
        self.top_k = int(self.config.get("top_k", 8))
        self.max_similar_cases = int(self.config.get("max_similar_cases", 5))
        self.min_similarity = float(self.config.get("min_similarity", 0.0))
        self.task_match = bool(self.config.get("task_match", True))
        self.normalize = bool(self.config.get("normalize", True))
        self.logger = logging.getLogger("pathology_agent.experience_memory")

        self.records: list[dict[str, Any]] = []
        self.feature_stats: dict[str, tuple[float, float]] = {}
        if self.enabled:
            self._load()

    def retrieve(
        self,
        task: str,
        rois: list[dict[str, Any]],
        wsi_signature_summary: dict[str, Any] | None,
    ) -> dict[str, Any]:
        if not self.enabled:
            return {"enabled": False, "available": False, "reason": "experience_memory.enabled=false"}
        if not self.records:
            return {
                "enabled": True,
                "available": False,
                "memory_path": self.memory_path,
                "reason": "No usable training experience records were loaded.",
            }

        task_key = task_key_from_text(task)
        candidates = [
            record for record in self.records
            if not self.task_match or not task_key or record.get("task_key") == task_key
        ]
        if not candidates:
            return {
                "enabled": True,
                "available": False,
                "memory_path": self.memory_path,
                "task_key": task_key,
                "records_total": len(self.records),
                "records_task_matched": 0,
                "reason": "No memory records matched the current task.",
            }

        query_features = build_feature_vector(
            {
                "task": task,
                "rois": rois,
                "wsi_signature_summary": wsi_signature_summary or {},
            }
        )
        if self.normalize:
            query_features = self._normalize_features(query_features)

        scored: list[tuple[float, dict[str, Any]]] = []
        for record in candidates:
            features = record.get("_normalized_features") if self.normalize else record.get("features", {})
            similarity = cosine_similarity(query_features, features if isinstance(features, dict) else {})
            if similarity >= self.min_similarity:
                scored.append((similarity, record))
        scored.sort(key=lambda item: item[0], reverse=True)
        nearest = scored[: self.top_k]
        if not nearest:
            return {
                "enabled": True,
                "available": False,
                "memory_path": self.memory_path,
                "task_key": task_key,
                "records_total": len(self.records),
                "records_task_matched": len(candidates),
                "reason": "No memory records passed min_similarity.",
            }

        distribution = _label_distribution([record for _, record in nearest])
        similar_cases = [
            {
                "case_id": record.get("case_id"),
                "label": record.get("label"),
                "label_value": record.get("label_value"),
                "similarity": round(float(similarity), 6),
                "matched_signals": top_matched_signals(
                    query_features,
                    record.get("_normalized_features") if self.normalize else record.get("features", {}),
                    max_items=int(self.config.get("max_matched_signals", 8)),
                ),
            }
            for similarity, record in nearest[: self.max_similar_cases]
        ]
        predicted_label, predicted_fraction = next(iter(distribution["by_label_value"].items()))
        advice = (
            f"Nearest training-set cases favor {predicted_label} "
            f"({predicted_fraction:.3f} of top-{len(nearest)} matches). "
            "Use this as a cohort-calibrated prior for ambiguous cases, but do not override strong direct ROI and WSI evidence."
        )

        return {
            "enabled": True,
            "available": True,
            "memory_path": self.memory_path,
            "task_key": task_key,
            "records_total": len(self.records),
            "records_task_matched": len(candidates),
            "top_k": len(nearest),
            "nearest_case_distribution": distribution,
            "similar_cases": similar_cases,
            "calibration_advice": {
                "predicted_prior_label_value": predicted_label,
                "confidence": round(float(predicted_fraction), 6),
                "advice": advice,
            },
        }

    def _load(self) -> None:
        if not self.memory_path:
            self.logger.warning("experience_memory.enabled=true but memory_path is not configured")
            return
        path = Path(str(self.memory_path)).expanduser()
        if not path.exists():
            self.logger.warning("Experience memory file does not exist: %s", path)
            return

        loaded = []
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                text = line.strip()
                if not text:
                    continue
                try:
                    record = json.loads(text)
                except json.JSONDecodeError as exc:
                    self.logger.warning("Skipping malformed memory line %s in %s: %s", line_number, path, exc)
                    continue
                if not isinstance(record, dict):
                    continue
                features = record.get("features")
                if not isinstance(features, dict):
                    features = build_feature_vector(record)
                    record["features"] = features
                if not features:
                    continue
                loaded.append(record)

        self.records = loaded
        self.memory_path = str(path)
        self.feature_stats = feature_normalization_stats([record["features"] for record in self.records])
        if self.normalize:
            for record in self.records:
                record["_normalized_features"] = normalize_features(record["features"], self.feature_stats)
        self.logger.info("Loaded experience memory records=%s path=%s", len(self.records), path)

    def _normalize_features(self, features: dict[str, float]) -> dict[str, float]:
        return normalize_features(features, self.feature_stats) if self.feature_stats else features


def make_memory_record(
    case_dir: str | Path,
    result: dict[str, Any],
    metadata: dict[str, Any] | None = None,
    source: str | None = None,
) -> dict[str, Any] | None:
    metadata = metadata or {}
    row = metadata.get("row") if isinstance(metadata.get("row"), dict) else {}
    task_text = str(metadata.get("task_text") or result.get("task") or row.get("Task") or "")
    label = str(row.get("Answer") or "").strip()
    label_value = str(row.get("AnswerLabel") or "").strip()
    if not label_value and label:
        label_value = str(row.get(label, "")).strip() or label
    if not label_value:
        return None

    case_path = Path(case_dir)
    summary = load_wsi_signature_summary(case_path)
    record = {
        "schema_version": 1,
        "source": source or "",
        "case_id": str(row.get("Slide") or row.get("case_id") or row.get("ID") or case_path.name),
        "case_dir": str(case_path),
        "task_key": task_key_from_text(task_text),
        "task": task_text,
        "label": label,
        "label_value": label_value,
        "options": {letter: str(row.get(letter, "")).strip() for letter in ("A", "B", "C", "D") if row.get(letter)},
        "final_answer": result.get("final_answer"),
        "status": result.get("status"),
        "reasoning": _short_text(result.get("reasoning")),
        "wsi_signature_summary": summary,
        "rois": compact_rois(result.get("rois", [])),
    }
    record["features"] = build_feature_vector(record)
    return record if record["features"] else None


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


def feature_normalization_stats(feature_vectors: list[dict[str, float]]) -> dict[str, tuple[float, float]]:
    values_by_key: dict[str, list[float]] = {}
    for features in feature_vectors:
        for key, value in features.items():
            values_by_key.setdefault(key, []).append(float(value))
    stats = {}
    for key, values in values_by_key.items():
        mean = sum(values) / len(values)
        variance = sum((value - mean) ** 2 for value in values) / max(1, len(values) - 1)
        std = math.sqrt(variance) if variance > 0 else 1.0
        stats[key] = (mean, std)
    return stats


def normalize_features(features: dict[str, float], stats: dict[str, tuple[float, float]]) -> dict[str, float]:
    normalized = {}
    for key, value in features.items():
        mean, std = stats.get(key, (0.0, 1.0))
        normalized[key] = (float(value) - mean) / std
    return normalized


def cosine_similarity(left: dict[str, float], right: dict[str, float]) -> float:
    if not left or not right:
        return 0.0
    keys = set(left) | set(right)
    numerator = sum(float(left.get(key, 0.0)) * float(right.get(key, 0.0)) for key in keys)
    left_norm = math.sqrt(sum(float(left.get(key, 0.0)) ** 2 for key in keys))
    right_norm = math.sqrt(sum(float(right.get(key, 0.0)) ** 2 for key in keys))
    if left_norm <= 0.0 or right_norm <= 0.0:
        return 0.0
    return float(numerator / (left_norm * right_norm))


def top_matched_signals(left: dict[str, float], right: dict[str, float], max_items: int = 8) -> list[str]:
    if not isinstance(right, dict):
        return []
    contributions = []
    for key in set(left) & set(right):
        contribution = float(left[key]) * float(right[key])
        if contribution > 0:
            contributions.append((contribution, key))
    contributions.sort(reverse=True)
    return [key for _, key in contributions[:max(0, max_items)]]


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


def _label_distribution(records: list[dict[str, Any]]) -> dict[str, Any]:
    by_value = Counter(str(record.get("label_value") or record.get("label") or "") for record in records)
    by_value.pop("", None)
    total = sum(by_value.values()) or 1
    ordered_value = dict(sorted(((key, value / total) for key, value in by_value.items()), key=lambda item: item[1], reverse=True))

    by_letter = Counter(str(record.get("label") or "") for record in records)
    by_letter.pop("", None)
    total_letter = sum(by_letter.values()) or 1
    ordered_letter = dict(sorted(((key, value / total_letter) for key, value in by_letter.items()), key=lambda item: item[1], reverse=True))
    return {"by_label_value": ordered_value, "by_label": ordered_letter}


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
