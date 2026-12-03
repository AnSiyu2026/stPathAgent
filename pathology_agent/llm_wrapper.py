from __future__ import annotations

import json
import logging
import os
import re
import time
import urllib.error
import urllib.request
from typing import Any

from pathology_agent.context_utils import (
    format_diagnosis_context,
    format_evidence_mode_policy,
    format_morphology_query_mode_policy,
)
from pathology_agent.data_structures import LLMJSONError


class LLMWrapper:
    def __init__(self, config: dict[str, Any], prompts: dict[str, Any]):
        self.config = config
        self.prompts = prompts
        llm_config = config.get("llm", {})
        self.provider = llm_config.get("provider", "openai")
        self.temperature = float(llm_config.get("temperature", 0.0))
        self.max_retries = int(llm_config.get("max_retries", 3))
        self.mock = bool(llm_config.get("mock", False))
        self.model = llm_config.get("model", "deepseek-v4-flash")
        self.api_key = llm_config.get("api_key") or os.environ.get(
            llm_config.get("api_key_env", "DEEPSEEK_API_KEY"), "")
        self.base_url = llm_config.get("base_url", "https://api.deepseek.com")
        self.max_tokens = int(llm_config.get("max_tokens") or 0)
        prompt_token_limits = llm_config.get("max_tokens_by_prompt")
        self.max_tokens_by_prompt = prompt_token_limits if isinstance(prompt_token_limits, dict) else {}
        self.timeout_seconds = float(llm_config.get("timeout_seconds") or 0.0)
        prompt_timeouts = llm_config.get("timeout_seconds_by_prompt")
        self.timeout_seconds_by_prompt = prompt_timeouts if isinstance(prompt_timeouts, dict) else {}
        self.thinking_config = llm_config.get("thinking", {}) if isinstance(llm_config.get("thinking"), dict) else {}
        self.logger = logging.getLogger("pathology_agent.llm")
        self.diagnosis_context = format_diagnosis_context(config)
        self.evidence_mode_policy = format_evidence_mode_policy(config)
        self.morphology_query_mode_policy = format_morphology_query_mode_policy(config)

    def select_st_rois(
        self,
        task: str,
        signature_scores: dict[str, Any],
        existing_rois: list[dict[str, Any]],
        missing_evidence: list[str],
        iteration: int,
    ) -> dict[str, Any]:
        return self.complete_json(
            "llm_1_st_roi_selector",
            {
                "task": task,
                "iteration": iteration,
                "missing_evidence_json": json.dumps(missing_evidence, ensure_ascii=True),
                "existing_rois_json": json.dumps(existing_rois, ensure_ascii=True),
                "signature_scores_json": json.dumps(signature_scores, ensure_ascii=True),
                "multi_slide_selection": any(item.get("slide_id") for item in signature_scores.values()),
            },
        )

    def design_signatures(
        self,
        task: str,
        max_signatures: int,
        max_genes_per_signature: int,
    ) -> dict[str, Any]:
        return self.complete_json(
            "llm_0_signature_designer",
            {
                "task": task,
                "max_signatures": int(max_signatures),
                "max_genes_per_signature": int(max_genes_per_signature),
            },
        )

    def repair_signatures(
        self,
        task: str,
        signature_repair_requests: list[dict[str, Any]],
        max_genes_per_signature: int,
    ) -> dict[str, Any]:
        return self.complete_json(
            "llm_0_signature_repair",
            {
                "task": task,
                "signature_repair_requests_json": json.dumps(signature_repair_requests, ensure_ascii=True),
                "max_genes_per_signature": int(max_genes_per_signature),
            },
        )

    def summarize_training_policy(
        self,
        task: str,
        training_evidence_summary: dict[str, Any],
        max_policy_items: int,
        policy_context: str | None = None,
    ) -> dict[str, Any]:
        return self.complete_json(
            "llm_training_policy_summarizer",
            {
                "diagnosis_context": policy_context or self.diagnosis_context,
                "task": task,
                "training_evidence_summary_json": json.dumps(training_evidence_summary, ensure_ascii=True, separators=(",", ":")),
                "max_policy_items": int(max_policy_items),
            },
        )

    def review_training_policy(
        self,
        task: str,
        training_evidence_summary: dict[str, Any],
        draft_policy: dict[str, Any],
        validation_issues: list[str],
        max_policy_items: int,
        policy_context: str | None = None,
    ) -> dict[str, Any]:
        return self.complete_json(
            "llm_training_policy_reviewer",
            {
                "diagnosis_context": policy_context or self.diagnosis_context,
                "task": task,
                "training_evidence_summary_json": json.dumps(training_evidence_summary, ensure_ascii=True, separators=(",", ":")),
                "draft_policy_json": json.dumps(draft_policy, ensure_ascii=True, separators=(",", ":")),
                "validation_issues_json": json.dumps(validation_issues, ensure_ascii=True),
                "max_policy_items": int(max_policy_items),
            },
        )

    def judge_st_conflict(self, task: str, signature: dict[str, float], caption: str) -> dict[str, Any]:
        return self.complete_json(
            "llm_2_st_conflict",
            {
                "task": task,
                "signature_json": json.dumps(signature, ensure_ascii=True),
                "caption": caption,
            },
        )

    def generate_morphology_queries(
        self,
        task: str,
        missing_evidence: list[str],
        iteration: int,
    ) -> dict[str, Any]:
        return self.complete_json(
            "llm_3_morphology_queries",
            {
                "task": task,
                "missing_evidence_json": json.dumps(missing_evidence, ensure_ascii=True),
                "iteration": iteration,
            },
        )

    def judge_query_signature_conflict(
        self,
        task: str,
        query: str,
        signature: dict[str, float],
    ) -> dict[str, Any]:
        return self.complete_json(
            "llm_4_query_signature_conflict",
            {
                "task": task,
                "query": query,
                "signature_json": json.dumps(signature, ensure_ascii=True),
            },
        )

    def judge_sufficiency(
        self,
        task: str,
        rois_with_ids: list[dict[str, Any]],
        iteration: int,
        wsi_signature_summary: dict[str, Any] | None = None,
        experience_memory_summary: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return self.complete_json(
            "llm_5_sufficiency",
            {
                "task": task,
                "iteration": iteration,
                "rois_json": json.dumps(rois_with_ids, ensure_ascii=True),
                "wsi_signature_summary_json": json.dumps(wsi_signature_summary or {}, ensure_ascii=True),
                "experience_memory_summary_json": json.dumps(experience_memory_summary or {}, ensure_ascii=True),
            },
        )

    def force_final_decision(
        self,
        task: str,
        rois_with_ids: list[dict[str, Any]],
        iteration: int,
        wsi_signature_summary: dict[str, Any] | None = None,
        experience_memory_summary: dict[str, Any] | None = None,
        missing_evidence: list[str] | None = None,
    ) -> dict[str, Any]:
        return self.complete_json(
            "llm_5_forced_choice",
            {
                "task": task,
                "iteration": iteration,
                "rois_json": json.dumps(rois_with_ids, ensure_ascii=True),
                "wsi_signature_summary_json": json.dumps(wsi_signature_summary or {}, ensure_ascii=True),
                "experience_memory_summary_json": json.dumps(experience_memory_summary or {}, ensure_ascii=True),
                "missing_evidence_json": json.dumps(missing_evidence or [], ensure_ascii=True),
            },
        )

    def force_single_route_decision(
        self,
        task: str,
        rois_with_ids: list[dict[str, Any]],
        iteration: int,
        wsi_signature_summary: dict[str, Any] | None = None,
        experience_memory_summary: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return self.complete_json(
            "llm_5_single_route_forced_choice",
            {
                "task": task,
                "iteration": iteration,
                "rois_json": json.dumps(rois_with_ids, ensure_ascii=True),
                "wsi_signature_summary_json": json.dumps(wsi_signature_summary or {}, ensure_ascii=True),
                "experience_memory_summary_json": json.dumps(experience_memory_summary or {}, ensure_ascii=True),
            },
        )

    def complete_json(self, prompt_key: str, variables: dict[str, Any]) -> dict[str, Any]:
        variables = {
            "diagnosis_context": self.diagnosis_context,
            "evidence_mode_policy": self.evidence_mode_policy,
            "morphology_query_mode_policy": self.morphology_query_mode_policy,
            **variables,
        }
        if self.mock:
            return self._mock_json(prompt_key, variables)

        last_error: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            prompt = self._render_prompt(prompt_key, variables)
            try:
                text = self._complete_text(prompt["system"], prompt["user"], prompt_key=prompt_key)
                return self._parse_json_object(text)
            except Exception as exc:
                last_error = exc
                self.logger.warning("LLM JSON parse/call failed for %s attempt %s/%s: %s", prompt_key, attempt, self.max_retries, exc)
                if attempt < self.max_retries:
                    time.sleep(0.5 * attempt)
        raise LLMJSONError(f"LLM output was not valid JSON after {self.max_retries} retries: {last_error}") from last_error

    def _render_prompt(self, prompt_key: str, variables: dict[str, Any]) -> dict[str, str]:
        prompt = self.prompts[prompt_key]
        rendered = {
            "system": prompt["system"].format(**variables),
            "user": prompt["user"].format(**variables),
        }
        if prompt_key == "llm_1_st_roi_selector" and variables.get("multi_slide_selection"):
            rendered["user"] += (
                "\nMulti-slide output schema extension: the catalog pools regions from multiple "
                "slides of the same case. Extend EVERY selected_rois object above with mandatory "
                "patch_id and slide_id fields copied exactly from the chosen catalog entry, in "
                "addition to coords, scale, reason and query. Coordinates are local to each slide. "
                "Regions on different slides are neither duplicates nor spatial neighbors."
            )
        return rendered

    def _complete_text(self, system_prompt: str, user_prompt: str, prompt_key: str) -> str:
        if self.provider != "openai":
            raise ValueError(f"Unsupported LLM provider: {self.provider}")
        if not self.api_key:
            raise RuntimeError("Set the environment variable named by llm.api_key_env before requesting LLM inference")

        try:
            from openai import OpenAI

            client_options: dict[str, Any] = {"api_key": self.api_key, "base_url": self.base_url}
            timeout = self._request_timeout(prompt_key)
            if timeout > 0:
                client_options["timeout"] = timeout
            client = OpenAI(**client_options)
            request_options = self._completion_request_options(prompt_key)
            response = client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=self.temperature,
                **request_options,
            )
            choice = response.choices[0]
            message = choice.message
            content = message.content or ""
            if not content.strip():
                reasoning = getattr(message, "reasoning_content", None) or ""
                raise RuntimeError(
                    "LLM returned empty message.content "
                    f"(finish_reason={choice.finish_reason!r}, reasoning_chars={len(reasoning)})"
                )
            return content
        except ImportError:
            return self._complete_text_with_urllib(system_prompt, user_prompt, prompt_key=prompt_key)

    def _complete_text_with_urllib(self, system_prompt: str, user_prompt: str, prompt_key: str) -> str:
        url = self.base_url.rstrip("/") + "/chat/completions"
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self.temperature,
        }
        request_options = self._completion_request_options(prompt_key)
        extra_body = request_options.pop("extra_body", None)
        payload.update(request_options)
        if isinstance(extra_body, dict):
            payload.update(extra_body)
        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            timeout = self._request_timeout(prompt_key) or 120.0
            with urllib.request.urlopen(request, timeout=timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise RuntimeError(f"OpenAI-compatible API request failed: {exc}") from exc
        choice = body["choices"][0]
        message = choice["message"]
        content = message.get("content") or ""
        if not str(content).strip():
            reasoning = message.get("reasoning_content") or ""
            raise RuntimeError(
                "LLM returned empty message.content "
                f"(finish_reason={choice.get('finish_reason')!r}, reasoning_chars={len(reasoning)})"
            )
        return str(content)

    def _completion_request_options(self, prompt_key: str) -> dict[str, Any]:
        options: dict[str, Any] = {}
        canonical_key = "llm_5_sufficiency" if prompt_key == "llm_5_forced_choice" else prompt_key
        max_tokens = int(
            self.max_tokens_by_prompt.get(prompt_key)
            or self.max_tokens_by_prompt.get(canonical_key)
            or self.max_tokens
        )
        if max_tokens > 0:
            options["max_tokens"] = max_tokens
        if not bool(self.thinking_config.get("enabled", False)):
            return options
        if not self._thinking_enabled_for_prompt(prompt_key):
            # Some OpenAI-compatible reasoning models think by default when the
            # parameter is omitted, so unlisted agents must opt out explicitly.
            options["extra_body"] = {"thinking": {"type": "disabled"}}
            return options

        reasoning_effort = self.thinking_config.get("reasoning_effort")
        if reasoning_effort:
            options["reasoning_effort"] = str(reasoning_effort)

        extra_body = self.thinking_config.get("extra_body")
        if isinstance(extra_body, dict):
            options["extra_body"] = dict(extra_body)
        else:
            thinking_type = str(self.thinking_config.get("type", "enabled"))
            options["extra_body"] = {"thinking": {"type": thinking_type}}
        return options

    def _request_timeout(self, prompt_key: str) -> float:
        canonical_key = "llm_5_sufficiency" if prompt_key == "llm_5_forced_choice" else prompt_key
        return float(
            self.timeout_seconds_by_prompt.get(prompt_key)
            or self.timeout_seconds_by_prompt.get(canonical_key)
            or self.timeout_seconds
        )

    def _thinking_enabled_for_prompt(self, prompt_key: str) -> bool:
        enabled_for = self.thinking_config.get("enable_for", ["llm_5_sufficiency"])
        aliases = {
            "llm_5_single_route_forced_choice": "llm_5_sufficiency",
            "llm_5_forced_choice": "llm_5_sufficiency",
        }
        canonical_prompt_key = aliases.get(prompt_key, prompt_key)
        if isinstance(enabled_for, str):
            return enabled_for in {"*", "all", prompt_key, canonical_prompt_key}
        if isinstance(enabled_for, list):
            values = {str(value) for value in enabled_for}
            return (
                "*" in values
                or "all" in values
                or prompt_key in values
                or canonical_prompt_key in values
            )
        return False

    @staticmethod
    def _parse_json_object(text: str) -> dict[str, Any]:
        cleaned = text.strip()
        if cleaned.startswith("```"):
            lines = cleaned.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].startswith("```"):
                lines = lines[:-1]
            cleaned = "\n".join(lines).strip()

        try:
            parsed = json.loads(cleaned)
        except json.JSONDecodeError:
            start = cleaned.find("{")
            end = cleaned.rfind("}")
            if start < 0 or end < start:
                raise
            parsed = json.loads(cleaned[start : end + 1])
        if not isinstance(parsed, dict):
            raise ValueError("LLM JSON root must be an object")
        return parsed

    def _mock_json(self, prompt_key: str, variables: dict[str, Any]) -> dict[str, Any]:
        if prompt_key == "llm_0_signature_designer":
            return {
                "signatures": [
                    {
                        "name": "llm_proliferation",
                        "genes": ["MKI67", "TOP2A", "PCNA"],
                        "aggregation": "mean",
                        "rationale": "Mock task-driven proliferation program.",
                        "expected_direction_by_class": {},
                    },
                    {
                        "name": "llm_epithelial_tumor",
                        "genes": ["EPCAM", "KRT8", "KRT18"],
                        "aggregation": "mean",
                        "rationale": "Mock epithelial tumor context program.",
                        "expected_direction_by_class": {},
                    },
                ]
            }
        if prompt_key == "llm_0_signature_repair":
            requests = json.loads(variables["signature_repair_requests_json"])
            signatures = []
            for request in requests:
                genes = []
                for gene in request.get("available_genes", []):
                    if gene not in genes:
                        genes.append(gene)
                for gene in ["ERBB2", "MKI67", "EPCAM", "KRT8"]:
                    if gene not in genes:
                        genes.append(gene)
                signatures.append(
                    {
                        "original_name": request.get("name"),
                        "name": request.get("name") or "mock_repaired_signature",
                        "genes": genes[: int(variables.get("max_genes_per_signature", 8))],
                        "aggregation": "mean",
                        "rationale": "Mock repaired Signature with STPath-compatible gene symbols.",
                        "expected_direction_by_class": request.get("expected_direction_by_class", {}),
                    }
                )
            return {"signatures": signatures}
        if prompt_key == "llm_training_policy_summarizer":
            return {
                "learned_policy": {
                    "summary": "Mock learned policy from training-set errors.",
                    "limitations": ["Mock mode does not inspect real training signals."],
                    "signal_decisions": [
                        {"signal_id": item["signal_id"], "disposition": "exclude",
                         "reason": "Mock mode cannot make evidence-based signal-retention decisions."}
                        for item in json.loads(variables["training_evidence_summary_json"])
                        .get("feature_analysis", {}).get("signal_transfer", {}).get("candidates", [])
                    ],
                },
                "diagnosis_context": {
                    "signature_guidance": [
                        "Use training-set calibrated whole-slide signature distributions before relying on selected ROI hotspots."
                    ],
                    "caption_guidance": [
                        "Use captions to verify tumor-rich viable H&E morphology and tissue quality."
                    ],
                    "conflict_policy": [
                        "Do not reject an ROI solely because molecular status is not directly visible on H&E."
                    ],
                    "evidence_hierarchy": [
                        "Use whole-slide distributions before selected ROI hotspots and morphology quality controls."
                    ],
                    "class_calibration": [],
                    "decision_rules": [],
                    "uncertainty_policy": [
                        "Treat overlapping training distributions as indeterminate proxy evidence."
                    ],
                    "answer_mapping_policy": [
                        "Choose by class content, then match it to the current case option text and return its current option identifier."
                    ],
                    "sufficiency_policy": [
                        "Choose the available option best supported by training-calibrated WSI and ROI evidence."
                    ],
                    "contrastive_evidence": [
                        "Treat isolated hotspot evidence differently from broad whole-slide support."
                    ],
                },
            }
        if prompt_key == "llm_training_policy_reviewer":
            return json.loads(variables["draft_policy_json"])
        if prompt_key == "llm_1_st_roi_selector":
            signature_scores = json.loads(variables["signature_scores_json"])
            selected = []
            for item in signature_scores.values():
                if {"coords", "scale"}.issubset(item):
                    selected.append(
                        {
                            "coords": item["coords"],
                            "scale": item["scale"],
                            "reason": "mock Signature-driven ROI selection",
                            "query": "Signature-driven ROI selection",
                            **({"patch_id": item["patch_id"], "slide_id": item["slide_id"]}
                               if "slide_id" in item else {}),
                        }
                    )
                    break
            return {"selected_rois": selected}
        if prompt_key in {"llm_2_st_conflict", "llm_4_query_signature_conflict"}:
            return {"conflict": False, "reason": "mock mode keeps non-conflicting ROI"}
        if prompt_key == "llm_3_morphology_queries":
            return {
                "queries": {
                    "2.5x": ["low magnification tumor and immune context"],
                    "10x": ["intermediate magnification tumor morphology"],
                    "20x": ["high magnification cytologic atypia and lymphocytes"],
                }
            }
        if prompt_key == "llm_5_sufficiency":
            rois = json.loads(variables["rois_json"])
            if rois:
                return {
                    "sufficient": True,
                    "missing_evidence": [],
                    "final_answer": "Mock sufficient result for smoke testing.",
                    "reasoning": "The mock smoke test cites ROI_0001 as retained evidence.",
                }
            return {
                "sufficient": False,
                "missing_evidence": ["No ROI evidence retained."],
                "final_answer": None,
                "reasoning": None,
            }
        if prompt_key == "llm_5_forced_choice":
            option = re.search(r"(?m)^\s*([A-Z])\.\s+\S", variables["task"])
            return {
                "final_answer": option.group(1) if option else None,
                "reasoning": "Mock forced choice with unresolved evidence and low confidence; see ROI_0001 when available.",
            }
        if prompt_key == "llm_5_single_route_forced_choice":
            rois = json.loads(variables["rois_json"])
            if rois:
                return {
                    "sufficient": True,
                    "missing_evidence": [],
                    "final_answer": "A",
                    "reasoning": "The mock single-route fallback cites ROI_0001 and selects the least contradicted option.",
                }
            return {
                "sufficient": False,
                "missing_evidence": ["No usable evidence from the enabled modality was retained."],
                "final_answer": None,
                "reasoning": None,
            }
        raise KeyError(f"Unknown prompt key: {prompt_key}")
