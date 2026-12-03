from __future__ import annotations

from typing import Any


def conflict_filtering_enabled(config: dict[str, Any]) -> bool:
    enabled = config.get("evidence", {}).get("conflict_filtering", True)
    if not isinstance(enabled, bool):
        raise ValueError("evidence.conflict_filtering must be a boolean")
    return enabled


def format_diagnosis_context(config: dict[str, Any]) -> str:
    context = config.get("diagnosis_context", {})
    if isinstance(context, str):
        text = context.strip()
        return _append_evidence_mode_override(
            text or "No additional diagnosis context configured.",
            config,
        )
    if not isinstance(context, dict) or not context:
        return _append_evidence_mode_override(
            "No additional diagnosis context configured.",
            config,
        )

    lines: list[str] = []
    evidence_mode = str(config.get("evidence", {}).get("mode", "full")).strip().lower()
    if evidence_mode == "morphology_only":
        lines.extend(
            [
                "Evidence mode: morphology_only",
                "Only H&E morphology evidence is available. STPath gene proxies, molecular Signatures, "
                "Signature ROI, and whole-slide Signature summaries are disabled. Ignore configured guidance "
                "that requires those disabled evidence types.",
            ]
        )
    elif evidence_mode == "st_only":
        lines.extend(
            [
                "Evidence mode: st_only",
                "Only STPath-predicted gene proxy, Signature distribution, Signature topology, and Signature ROI "
                "values are available. Patho-R1 captions, PathoCLIP retrieval, and H&E morphology evidence are "
                "disabled. Ignore configured guidance that requires those disabled evidence types.",
            ]
        )
    scalar_fields = [
        ("name", "Name"),
        ("cohort", "Cohort"),
        ("organ_site", "Organ/site"),
        ("disease", "Disease"),
        ("diagnostic_task", "Diagnostic task"),
    ]
    for key, label in scalar_fields:
        value = context.get(key)
        if value:
            lines.append(f"{label}: {value}")

    prompt = context.get("prompt") or context.get("text")
    if prompt:
        lines.append("Configured task prompt:")
        lines.append(str(prompt).strip())

    list_fields = [
        ("class_labels", _class_labels_context_label(context.get("class_labels"))),
        ("morphology_focus", "Morphology focus"),
        ("signature_guidance", "Signature guidance"),
        ("caption_guidance", "Caption guidance"),
        ("conflict_policy", "Conflict policy"),
        ("evidence_hierarchy", "Evidence hierarchy"),
        ("class_calibration", "Training-calibrated class profiles"),
        ("decision_rules", "Training-calibrated decision rules"),
        ("uncertainty_policy", "Uncertainty policy"),
        ("answer_mapping_policy", "Answer mapping policy"),
        ("sufficiency_policy", "Sufficiency policy"),
        ("contrastive_evidence", "Contrastive evidence"),
    ]
    for key, label in list_fields:
        values = context.get(key)
        if not values:
            continue
        lines.append(f"{label}:")
        if isinstance(values, (list, tuple)):
            lines.extend(f"- {value}" for value in values)
        else:
            lines.append(f"- {values}")

    formatted = "\n".join(lines) if lines else "No additional diagnosis context configured."
    return _append_evidence_mode_override(formatted, config)


def format_evidence_mode_policy(config: dict[str, Any]) -> str:
    evidence_mode = str(config.get("evidence", {}).get("mode", "full")).strip().lower()
    if evidence_mode == "morphology_only":
        return "\n".join(
            [
                "- Assess sufficiency from retained H&E morphology in morphology-only mode.",
                "- STPath genes, molecular Signatures, Signature topology, molecular ROI values, and training experience memory are intentionally unavailable. Never request them or list their absence as missing evidence.",
                "- External IHC, ISH, sequencing, or other assays are not supplied by this workflow. Do not report inferred findings as measured assay results.",
                "- Select an available semantic option only when retained morphology supports the distinction. Keep unresolved evidence gaps explicit.",
                "- Do not equate absent molecular evidence with a negative marker result, the lowest score, option A, or any other default class.",
                "- Return insufficient when retained H&E evidence cannot support an answer.",
            ]
        )
    if evidence_mode == "st_only":
        return "\n".join(
            [
                "- Assess sufficiency from retained expression measurements, signature distributions, topology and regional signature evidence in ST-only mode.",
                "- H&E captions, Patho-R1 descriptions, PathoCLIP retrieval, and visual morphology are intentionally unavailable. Never request them or list their absence as missing evidence.",
                "- External IHC, ISH, sequencing, or other assays are not supplied by this workflow. Do not report inferred findings as measured assay results.",
                "- Select an available semantic option only when retained expression evidence supports the distinction. Keep unresolved evidence gaps explicit.",
                "- Do not equate an unavailable modality or weak proxy with a negative result, the lowest score, option A, or any other default class.",
                "- Return insufficient when retained expression evidence cannot support an answer.",
            ]
        )
    return "- Full evidence mode is active; apply the configured multimodal sufficiency policy."


def format_morphology_query_mode_policy(config: dict[str, Any]) -> str:
    evidence_mode = str(config.get("evidence", {}).get("mode", "full")).strip().lower()
    if evidence_mode == "st_only":
        return "Morphology retrieval is disabled in ST-only mode; do not generate morphology queries."
    if evidence_mode != "morphology_only":
        return "Full evidence mode is active; follow the configured morphology-query policy."

    lines = [
        "Generate only features that can be directly retrieved from an H&E image, such as architecture, cytology, grade cues, necrosis, stroma, inflammation, invasion, and artifacts.",
        "Do not generate queries for IHC staining, membrane-staining intensity or completeness, ISH, sequencing, gene expression, molecular Signatures, or biomarker scores as if they were visible on H&E.",
        "For molecular forced-choice tasks, translate class differences into plausible H&E-visible surrogate patterns and contrastive morphology; keep the requested molecular class itself out of the image finding.",
    ]
    lines.append(
        "In morphology-only mode, queries must not request disabled molecular evidence even when previous missing-evidence text asks for it."
    )
    return "\n".join(f"- {line}" for line in lines)


def _append_evidence_mode_override(text: str, config: dict[str, Any]) -> str:
    evidence_mode = str(config.get("evidence", {}).get("mode", "full")).strip().lower()
    if evidence_mode not in {"morphology_only", "st_only"}:
        return text
    return "\n".join(
        [
            text,
            "Enabled evidence constraints (take precedence over conflicting configured guidance):",
            format_evidence_mode_policy(config),
        ]
    )


def _class_labels_context_label(values: Any) -> str:
    if isinstance(values, (list, tuple)) and values:
        labels = {str(value).strip().upper() for value in values}
        if labels and labels.issubset({"A", "B", "C", "D"}):
            return "Output option identifiers; not diagnostic class labels"
    return "Class labels"


def format_caption_context(config: dict[str, Any]) -> str:
    """Pass only structured organ, specimen, and stain context to the visual model."""
    scalar_fields = [
        ("organ_site", "Organ/site"),
        ("specimen", "Specimen"),
        ("stain", "Stain"),
    ]
    context = config.get("caption_context")
    if not isinstance(context, dict) or not any(context.get(key) for key, _ in scalar_fields):
        context = config.get("diagnosis_context", {})

    if not isinstance(context, dict) or not context:
        return "No additional caption context configured."

    lines: list[str] = []
    for key, label in scalar_fields:
        value = context.get(key)
        if value:
            lines.append(f"{label}: {value}")

    return "\n".join(lines) if lines else "No additional caption context configured."
