from __future__ import annotations

import logging
from typing import Any

from pathology_agent.context_utils import conflict_filtering_enabled
from pathology_agent.data_structures import LLMJSONError
from pathology_agent.direct_patch import ensure_patch_image
from pathology_agent.io_utils import format_signature
from pathology_agent.roi_utils import (
    find_patch_by_selection,
    is_duplicate_roi,
    make_roi,
    patch_id_from_info,
)


class STAgent:
    def __init__(self, stpath, pathor1, llm, config):
        self.stpath = stpath
        self.pathor1 = pathor1
        self.llm = llm
        self.config = config
        self.logger = logging.getLogger("pathology_agent.st_agent")

    def search(
        self,
        task: str,
        patches_by_scale: dict[str, list[dict[str, Any]]],
        signature_scores: dict[str, dict[str, float]],
        existing_rois: list[dict[str, Any]],
        missing_evidence: list[str],
        iteration: int,
    ) -> list[dict[str, Any]]:
        """
        Run LLM 1 ROI selection, Patho-R1 captioning, and LLM 2 conflict filtering.
        """
        max_new = int(self.config.get("retrieval", {}).get("max_new_rois_per_iteration", 10))
        iou_threshold = float(self.config.get("retrieval", {}).get("iou_threshold", 0.5))
        evidence_mode = str(self.config.get("evidence", {}).get("mode", "full")).strip().lower()
        use_morphology_evidence = evidence_mode != "st_only"
        use_conflict_filtering = conflict_filtering_enabled(self.config)
        if use_morphology_evidence and not use_conflict_filtering:
            self.logger.info("LLM 2 conflict filtering disabled; retaining ST signatures and Patho-R1 captions")
        catalog = _signature_catalog(patches_by_scale, signature_scores, self.config)
        self.logger.info("LLM 1 Signature catalog candidates=%s total_signature_patches=%s", len(catalog), len(signature_scores))

        try:
            selection_result = self.llm.select_st_rois(
                task=task,
                signature_scores=catalog,
                existing_rois=existing_rois,
                missing_evidence=missing_evidence,
                iteration=iteration,
            )
        except LLMJSONError as exc:
            self.logger.error("LLM 1 ST ROI selection failed at iteration %s: %s", iteration, exc)
            return []

        selections = selection_result.get("selected_rois", [])
        if not isinstance(selections, list):
            self.logger.error("LLM 1 selected_rois is not a list; skipping ST agent iteration")
            return []

        kept: list[dict[str, Any]] = []
        duplicate_count = 0
        conflict_count = 0
        missing_patch_count = 0
        candidate_count = len(selections)

        for selection in selections:
            if len(kept) >= max_new:
                break
            patch = find_patch_by_selection(selection, patches_by_scale)
            if patch is None:
                missing_patch_count += 1
                self.logger.warning("LLM 1 selected ROI that does not match a patch: %s", selection)
                continue

            patch_id = patch_id_from_info(patch)
            signature = signature_scores.get(patch_id, {})
            provisional_roi = make_roi(
                coords=patch["coords"],
                scale=patch["scale"],
                patch_path=patch["patch_path"],
                source="ST agent",
                query=selection.get("query", "Signature-driven ROI selection"),
                signature=signature,
                caption="",
                slide_id=patch.get("slide_id"),
            )
            if is_duplicate_roi(provisional_roi, existing_rois + kept, iou_threshold):
                duplicate_count += 1
                continue

            caption = ""
            if use_morphology_evidence:
                try:
                    ensure_patch_image(patch)
                    caption = self.pathor1.describe_patch(patch["patch_path"], task=task)
                except Exception as exc:
                    self.logger.error("Patho-R1 failed for ST ROI patch %s: %s", patch["patch_path"], exc)
                    continue

            if use_morphology_evidence and use_conflict_filtering:
                try:
                    conflict_result = self.llm.judge_st_conflict(task=task, signature=signature, caption=caption)
                except LLMJSONError as exc:
                    self.logger.error("LLM 2 conflict check failed; discarding ROI %s: %s", patch_id, exc)
                    conflict_count += 1
                    continue

                if bool(conflict_result.get("conflict", True)):
                    conflict_count += 1
                    self.logger.info("ST ROI discarded by LLM 2 conflict check: %s", conflict_result.get("reason", ""))
                    continue

            roi = make_roi(
                coords=patch["coords"],
                scale=patch["scale"],
                patch_path=patch["patch_path"],
                source="ST agent",
                query=selection.get("query", "Signature-driven ROI selection"),
                signature=signature,
                caption=caption,
                slide_id=patch.get("slide_id"),
            )
            kept.append(roi)
            self.logger.info(
                "ST ROI kept patch_id=%s scale=%s coords=%s query=%r signature=%s caption=%r",
                patch_id,
                patch["scale"],
                patch["coords"],
                _short_log_text(str(roi.get("query", "")), max_chars=180),
                format_signature(signature),
                _short_log_text(caption),
            )

        self.logger.info(
            "ST agent iteration=%s candidates=%s missing_patch=%s duplicate=%s conflict=%s kept=%s",
            iteration,
            candidate_count,
            missing_patch_count,
            duplicate_count,
            conflict_count,
            len(kept),
        )
        return kept


def _short_log_text(text: str, max_chars: int = 260) -> str:
    normalized = " ".join(str(text).split())
    if len(normalized) <= max_chars:
        return normalized
    return normalized[: max_chars - 3] + "..."


def _signature_catalog(
    patches_by_scale: dict[str, list[dict[str, Any]]],
    signature_scores: dict[str, dict[str, float]],
    config: dict[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    catalog_config = (config or {}).get("st_roi_catalog", {})
    max_candidates = int(catalog_config.get("max_candidates", 240))
    top_k_per_signature = int(catalog_config.get("top_k_per_signature", 12))
    bottom_k_per_signature = int(catalog_config.get("bottom_k_per_signature", 4))
    composite_scores = catalog_config.get("composite_scores", [])

    records: list[dict[str, Any]] = []
    for patches in patches_by_scale.values():
        for patch in patches:
            patch_id = patch_id_from_info(patch)
            signature = {str(key): float(value) for key, value in signature_scores.get(patch_id, {}).items()}
            if not signature:
                continue
            records.append(
                {
                    "patch_id": patch_id,
                    "patch": patch,
                    "Signature": signature,
                }
            )

    if not records:
        return {}
    if len(records) <= max_candidates:
        return _records_to_catalog(records)

    selected_scores: dict[str, float] = {}
    selected_reasons: dict[str, list[str]] = {}

    def add_selected(record: dict[str, Any], score: float, reason: str) -> None:
        patch_id = str(record["patch_id"])
        selected_scores[patch_id] = max(selected_scores.get(patch_id, float("-inf")), score)
        selected_reasons.setdefault(patch_id, [])
        if reason not in selected_reasons[patch_id]:
            selected_reasons[patch_id].append(reason)

    signature_names = sorted({name for record in records for name in record["Signature"]})
    for signature_name in signature_names:
        ranked_high = sorted(records, key=lambda record: record["Signature"].get(signature_name, float("-inf")), reverse=True)
        for rank, record in enumerate(ranked_high[:top_k_per_signature]):
            add_selected(record, 1.0 + _rank_score(rank, top_k_per_signature), f"top_{signature_name}")
        if bottom_k_per_signature > 0:
            ranked_low = sorted(records, key=lambda record: record["Signature"].get(signature_name, float("inf")))
            for rank, record in enumerate(ranked_low[:bottom_k_per_signature]):
                add_selected(record, 0.5 + _rank_score(rank, bottom_k_per_signature), f"low_{signature_name}")

    ranges = _signature_ranges(records, signature_names)
    for composite in composite_scores if isinstance(composite_scores, list) else []:
        if not isinstance(composite, dict):
            continue
        name = str(composite.get("name", "composite"))
        weights = {str(key): float(value) for key, value in (composite.get("weights") or {}).items()}
        if not weights:
            continue
        top_k = int(composite.get("top_k", top_k_per_signature))
        direction = str(composite.get("direction", "high"))
        scored_records = [
            (_composite_score(record["Signature"], weights, ranges, direction), record)
            for record in records
        ]
        scored_records.sort(key=lambda item: item[0], reverse=True)
        for rank, (score, record) in enumerate(scored_records[:top_k]):
            add_selected(record, 2.0 + score + _rank_score(rank, top_k), f"composite_{name}")

    record_by_id = {str(record["patch_id"]): record for record in records}
    selected_ids = sorted(selected_scores, key=lambda patch_id: selected_scores[patch_id], reverse=True)[:max_candidates]
    selected_records = []
    for patch_id in selected_ids:
        record = dict(record_by_id[patch_id])
        record["catalog_score"] = float(selected_scores[patch_id])
        record["catalog_reasons"] = selected_reasons.get(patch_id, [])
        selected_records.append(record)
    return _records_to_catalog(selected_records)


def _records_to_catalog(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    catalog: dict[str, dict[str, Any]] = {}
    for record in records:
        patch = record["patch"]
        item = {
            "coords": patch["coords"],
            "scale": patch["scale"],
            "patch_path": patch["patch_path"],
            "Signature": record["Signature"],
        }
        if "slide_id" in patch:
            item["slide_id"] = patch["slide_id"]
            item["patch_id"] = str(record["patch_id"])
        if "catalog_score" in record:
            item["catalog_score"] = round(float(record["catalog_score"]), 6)
        if "catalog_reasons" in record:
            item["catalog_reasons"] = record["catalog_reasons"]
        catalog[str(record["patch_id"])] = item
    return catalog


def _signature_ranges(records: list[dict[str, Any]], signature_names: list[str]) -> dict[str, tuple[float, float]]:
    ranges: dict[str, tuple[float, float]] = {}
    for signature_name in signature_names:
        values = [float(record["Signature"].get(signature_name, 0.0)) for record in records if signature_name in record["Signature"]]
        if values:
            ranges[signature_name] = (min(values), max(values))
    return ranges


def _composite_score(
    signature: dict[str, float],
    weights: dict[str, float],
    ranges: dict[str, tuple[float, float]],
    direction: str,
) -> float:
    total_weight = sum(abs(weight) for weight in weights.values())
    if total_weight <= 0:
        return 0.0
    score = 0.0
    for signature_name, weight in weights.items():
        if signature_name not in signature or signature_name not in ranges:
            continue
        low, high = ranges[signature_name]
        if high <= low:
            normalized = 0.0
        else:
            normalized = (float(signature[signature_name]) - low) / (high - low)
        if direction == "low":
            normalized = 1.0 - normalized
        score += weight * normalized
    return float(score / total_weight)


def _rank_score(rank: int, k: int) -> float:
    if k <= 0:
        return 0.0
    return float((k - rank) / k)
