from __future__ import annotations

import logging
from typing import Any

from pathology_agent.context_utils import conflict_filtering_enabled
from pathology_agent.data_structures import LLMJSONError
from pathology_agent.direct_patch import ensure_patch_image
from pathology_agent.io_utils import format_signature
from pathology_agent.roi_utils import aggregate_signature_for_patch, is_duplicate_roi, make_roi, patch_id_from_info


class MorphologyAgent:
    def __init__(self, pathoclip, pathor1, llm, config):
        self.pathoclip = pathoclip
        self.pathor1 = pathor1
        self.llm = llm
        self.config = config
        self.logger = logging.getLogger("pathology_agent.morphology_agent")

    def search(
        self,
        task: str,
        patches_by_scale: dict[str, list[dict[str, Any]]],
        signature_scores: dict[str, dict[str, float]],
        existing_rois: list[dict[str, Any]],
        missing_evidence: list[str],
        iteration: int,
        signature_patches_by_scale: dict[str, list[dict[str, Any]]] | None = None,
    ) -> list[dict[str, Any]]:
        """
        Run LLM 3 query generation, Patho-CLIP retrieval, LLM 4 conflict filtering, and Patho-R1 captioning.
        """
        retrieval_config = self.config.get("retrieval", {})
        top_k = int(retrieval_config.get("top_k_per_query", 20))
        max_new = int(retrieval_config.get("max_new_rois_per_iteration", 10))
        max_new_per_query = int(retrieval_config.get("max_new_rois_per_query", max_new))
        max_new_per_scale = int(retrieval_config.get("max_new_rois_per_scale", max_new))
        iou_threshold = float(retrieval_config.get("iou_threshold", 0.5))
        evidence_mode = str(self.config.get("evidence", {}).get("mode", "full")).strip().lower()
        use_st_evidence = evidence_mode != "morphology_only"
        use_conflict_filtering = conflict_filtering_enabled(self.config)
        if use_st_evidence and not use_conflict_filtering:
            self.logger.info("LLM 4 conflict filtering disabled; retaining ROI signature aggregation and Patho-R1 captions")
        aggregation_config = self.config.get("roi_signature_aggregation", {})
        reference_scale = str(
            aggregation_config.get(
                "reference_scale",
                self.config.get("wsi_signature_summary", {}).get("reference_scale", "20x"),
            )
        )
        include_distribution_stats = bool(aggregation_config.get("include_distribution_stats", False))
        top_fraction = float(aggregation_config.get("top_fraction", 0.2))
        percentile = float(aggregation_config.get("percentile", 90.0))

        try:
            query_result = self.llm.generate_morphology_queries(
                task=task,
                missing_evidence=missing_evidence,
                iteration=iteration,
            )
        except LLMJSONError as exc:
            self.logger.error("LLM 3 morphology query generation failed at iteration %s: %s", iteration, exc)
            return []

        queries_by_scale = query_result.get("queries", {})
        if not isinstance(queries_by_scale, dict):
            self.logger.error("LLM 3 queries field is not a dict; skipping morphology agent iteration")
            return []

        kept: list[dict[str, Any]] = []
        candidate_count = 0
        duplicate_count = 0
        conflict_count = 0
        empty_retrieval_count = 0
        query_quota_count = 0
        scale_quota_count = 0
        kept_by_scale: dict[str, int] = {}

        for scale, queries in queries_by_scale.items():
            if len(kept) >= max_new:
                break
            if not isinstance(queries, list):
                self.logger.warning("Skipping malformed query list for scale %s", scale)
                continue
            patches = patches_by_scale.get(scale, [])
            for query in queries:
                if len(kept) >= max_new:
                    break
                if kept_by_scale.get(scale, 0) >= max_new_per_scale:
                    scale_quota_count += 1
                    break
                kept_for_query = 0
                try:
                    retrieved = self.pathoclip.retrieve(query=query, patches=patches, scale=scale, top_k=top_k)
                except Exception as exc:
                    self.logger.error("Patho-CLIP retrieval failed for scale=%s query=%s: %s", scale, query, exc)
                    continue
                if not retrieved:
                    empty_retrieval_count += 1
                    self.logger.warning("Patho-CLIP retrieval returned no patches for scale=%s query=%s", scale, query)
                    continue

                for patch in retrieved:
                    if len(kept) >= max_new:
                        break
                    if kept_for_query >= max_new_per_query:
                        query_quota_count += 1
                        break
                    if kept_by_scale.get(scale, 0) >= max_new_per_scale:
                        scale_quota_count += 1
                        break
                    candidate_count += 1
                    patch_id = patch_id_from_info(patch)
                    signature = {}
                    if use_st_evidence:
                        signature = aggregate_signature_for_patch(
                            patch_info=patch,
                            patches_by_scale=patches_by_scale if signature_patches_by_scale is None else signature_patches_by_scale,
                            signature_scores=signature_scores,
                            reference_scale=reference_scale,
                            include_distribution_stats=include_distribution_stats,
                            top_fraction=top_fraction,
                            percentile=percentile,
                            allow_overlap_fallback=bool(aggregation_config.get("allow_overlap_fallback", True)),
                        )
                    provisional_roi = make_roi(
                        coords=patch["coords"],
                        scale=patch["scale"],
                        patch_path=patch["patch_path"],
                        source="morphology agent",
                        query=query,
                        signature=signature,
                        caption="",
                        slide_id=patch.get("slide_id"),
                    )
                    if is_duplicate_roi(provisional_roi, existing_rois + kept, iou_threshold):
                        duplicate_count += 1
                        continue

                    if use_st_evidence and use_conflict_filtering:
                        try:
                            conflict_result = self.llm.judge_query_signature_conflict(
                                task=task,
                                query=query,
                                signature=signature,
                            )
                        except LLMJSONError as exc:
                            self.logger.error("LLM 4 conflict check failed; discarding ROI %s: %s", patch_id, exc)
                            conflict_count += 1
                            continue
                        if bool(conflict_result.get("conflict", True)):
                            conflict_count += 1
                            self.logger.info("Morphology ROI discarded by LLM 4: %s", conflict_result.get("reason", ""))
                            continue

                    try:
                        ensure_patch_image(patch)
                        caption = self.pathor1.describe_patch(patch["patch_path"], task=task)
                    except Exception as exc:
                        self.logger.error("Patho-R1 failed for morphology ROI patch %s: %s", patch["patch_path"], exc)
                        continue

                    roi = make_roi(
                        coords=patch["coords"],
                        scale=patch["scale"],
                        patch_path=patch["patch_path"],
                        source="morphology agent",
                        query=query,
                        signature=signature,
                        caption=caption,
                        slide_id=patch.get("slide_id"),
                    )
                    kept.append(roi)
                    kept_for_query += 1
                    kept_by_scale[scale] = kept_by_scale.get(scale, 0) + 1
                    self.logger.info(
                        "Morphology ROI kept patch_id=%s scale=%s coords=%s query=%r signature=%s caption=%r",
                        patch_id,
                        patch["scale"],
                        patch["coords"],
                        _short_log_text(query, max_chars=180),
                        format_signature(signature),
                        _short_log_text(caption),
                    )

        self.logger.info(
            "Morphology agent iteration=%s candidates=%s empty_retrieval=%s duplicate=%s conflict=%s query_quota=%s scale_quota=%s kept=%s kept_by_scale=%s",
            iteration,
            candidate_count,
            empty_retrieval_count,
            duplicate_count,
            conflict_count,
            query_quota_count,
            scale_quota_count,
            len(kept),
            kept_by_scale,
        )
        return kept

def _short_log_text(text: str, max_chars: int = 260) -> str:
    normalized = " ".join(str(text).split())
    if len(normalized) <= max_chars:
        return normalized
    return normalized[: max_chars - 3] + "..."
