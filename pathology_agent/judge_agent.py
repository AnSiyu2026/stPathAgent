from __future__ import annotations

import logging
import re
from typing import Any

from pathology_agent.data_structures import LLMJSONError
from pathology_agent.io_utils import rois_with_ids


class JudgeAgent:
    def __init__(self, llm, config):
        self.llm = llm
        self.config = config
        self.logger = logging.getLogger("pathology_agent.judge_agent")
        self.evidence_mode = str(config.get("evidence", {}).get("mode", "full")).strip().lower()
        self.max_iterations = max(1, int(config.get("iteration", {}).get("max_iterations", 3)))
        self.force_single_route_choice = bool(
            config.get("evidence", {}).get("force_choice_on_final_iteration",
                config.get("iteration", {}).get("force_choice_on_final_iteration", False))
        )
        self.force_final_choice = bool(
            config.get("iteration", {}).get("force_choice_on_final_iteration", False)
        )

    def judge_sufficiency(
        self,
        task: str,
        rois: list[dict[str, Any]],
        iteration: int,
        wsi_signature_summary: dict[str, Any] | None = None,
        experience_memory_summary: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """
        Call LLM 5 and normalize the sufficiency result.
        """
        try:
            result = self.llm.judge_sufficiency(
                task=task,
                rois_with_ids=rois_with_ids(rois),
                iteration=iteration,
                wsi_signature_summary=wsi_signature_summary or {},
                experience_memory_summary=experience_memory_summary or {},
            )
        except LLMJSONError as exc:
            self.logger.error("LLM 5 sufficiency judgment failed at iteration %s: %s", iteration, exc)
            result = {
                "sufficient": False,
                "missing_evidence": [f"LLM 5 sufficiency judgment failed: {exc}"],
                "final_answer": None,
                "reasoning": None,
                "experience_memory": experience_memory_summary or {},
            }

        if self._should_force_single_route_decision(task, rois, iteration, result):
            self.logger.warning(
                "Invoking final forced-choice fallback for evidence_mode=%s iteration=%s",
                self.evidence_mode,
                iteration,
            )
            try:
                fallback = self.llm.force_single_route_decision(
                    task=task,
                    rois_with_ids=rois_with_ids(rois),
                    iteration=iteration,
                    wsi_signature_summary=wsi_signature_summary or {},
                    experience_memory_summary=experience_memory_summary or {},
                )
                option = _normalize_option_identifier(fallback.get("final_answer"), task)
                if bool(fallback.get("sufficient")) and option:
                    result = {
                        **fallback,
                        "sufficient": False,
                        "evidence_sufficient": False,
                        "forced_choice": True,
                        "missing_evidence": result.get("missing_evidence") or [],
                        "final_answer": option,
                    }
                else:
                    self.logger.error(
                        "Single-route forced-choice fallback did not return a valid available option: %s",
                        fallback.get("final_answer"),
                    )
            except LLMJSONError as exc:
                self.logger.error(
                    "Single-route forced-choice fallback failed at iteration %s: %s",
                    iteration,
                    exc,
                )

        if self._should_force_final_decision(task, rois, iteration, result, wsi_signature_summary):
            self.logger.warning("Invoking full-mode final forced choice at iteration=%s", iteration)
            try:
                fallback = self.llm.force_final_decision(
                    task=task,
                    rois_with_ids=rois_with_ids(rois),
                    iteration=iteration,
                    wsi_signature_summary=wsi_signature_summary or {},
                    experience_memory_summary=experience_memory_summary or {},
                    missing_evidence=result.get("missing_evidence") or [],
                )
                option = _normalize_option_identifier(fallback.get("final_answer"), task)
                reasoning = str(fallback.get("reasoning") or "").strip()
                if option and reasoning:
                    result = {
                        **result,
                        "sufficient": False,
                        "evidence_sufficient": False,
                        "forced_choice": True,
                        "final_answer": option,
                        "reasoning": reasoning,
                    }
                else:
                    self.logger.error("Full-mode forced choice did not return a valid option and reasoning")
            except LLMJSONError as exc:
                self.logger.error("Full-mode forced-choice fallback failed at iteration %s: %s", iteration, exc)

        normalized = {
            "sufficient": bool(result.get("sufficient", False)),
            "evidence_sufficient": bool(result.get("evidence_sufficient", result.get("sufficient", False))),
            "forced_choice": bool(result.get("forced_choice", False)),
            "missing_evidence": result.get("missing_evidence") or [],
            "final_answer": result.get("final_answer"),
            "reasoning": result.get("reasoning"),
            "experience_memory": experience_memory_summary or {},
        }
        if not isinstance(normalized["missing_evidence"], list):
            normalized["missing_evidence"] = [str(normalized["missing_evidence"])]
        self.logger.info(
            "Judge iteration=%s sufficient=%s missing_evidence_count=%s",
            iteration,
            normalized["sufficient"],
            len(normalized["missing_evidence"]),
        )
        return normalized

    def _should_force_final_decision(
        self,
        task: str,
        rois: list[dict[str, Any]],
        iteration: int,
        result: dict[str, Any],
        wsi_signature_summary: dict[str, Any] | None,
    ) -> bool:
        if not self.force_final_choice or self.evidence_mode != "full":
            return False
        if bool(result.get("sufficient")) or iteration < self.max_iterations - 1:
            return False
        if not _is_forced_choice_task(task):
            return False
        if not re.search(r"(?m)^\s*[A-Z]\.\s+\S", str(task).upper()):
            return False
        roi_evidence = any(
            str(roi.get("caption") or "").strip()
            or (isinstance(roi.get("Signature"), dict) and bool(roi["Signature"]))
            for roi in rois
        )
        summary = wsi_signature_summary or {}
        return bool(roi_evidence or summary.get("signatures"))

    def _should_force_single_route_decision(
        self,
        task: str,
        rois: list[dict[str, Any]],
        iteration: int,
        result: dict[str, Any],
    ) -> bool:
        if not self.force_single_route_choice or self.evidence_mode not in {"morphology_only", "st_only"}:
            return False
        if bool(result.get("sufficient")) or iteration < self.max_iterations - 1:
            return False
        if not _is_forced_choice_task(task):
            return False
        if self.evidence_mode == "morphology_only":
            return any(str(roi.get("caption") or "").strip() for roi in rois)
        return any(isinstance(roi.get("Signature"), dict) and bool(roi.get("Signature")) for roi in rois)


def _is_forced_choice_task(task: str) -> bool:
    text = str(task)
    if "forced-choice" in text.lower():
        return True
    return "Options:" in text and bool(re.search(r"(?m)^\s*[A-Z]\.\s+\S", text))


def _normalize_option_identifier(value: Any, task: str) -> str | None:
    available = set(re.findall(r"(?m)^\s*([A-Z])\.\s+\S", str(task).upper()))
    candidate = str(value or "").strip().upper()
    if candidate in available:
        return candidate
    match = re.match(r"^([A-Z])(?:\.|\s|$)", candidate)
    if match and match.group(1) in available:
        return match.group(1)
    return None
