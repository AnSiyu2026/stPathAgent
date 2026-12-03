from __future__ import annotations

import copy
import hashlib
import re
from collections import Counter, defaultdict
from typing import Any


DISPOSITIONS = {"retain", "exploratory", "exclude"}


def transfer_signal_id(class_value: str, feature: str) -> str:
    return "signal_" + hashlib.sha256(f"{class_value}\0{feature}".encode()).hexdigest()[:12]


def required_cv_signal_refs(analysis: dict[str, Any]) -> list[dict[str, Any]]:
    refs = []
    for class_value, rules in analysis.get("cross_validated_class_rules", {}).items():
        for rule in rules:
            feature = str(rule.get("feature") or "")
            ba = float(rule.get("cv_metrics", {}).get("balanced_accuracy") or 0)
            subsample = rule.get("subsample_stability", {})
            failed_subsample_gate = bool(
                isinstance(subsample, dict)
                and subsample.get("enabled")
                and not subsample.get("eligible_for_runtime_rule")
            )
            if (feature and rule.get("reliability") in {"moderate", "moderate-high"}
                    and not failed_subsample_gate
                    and int(rule.get("positive_n") or 0) >= 3 and ba >= 0.6):
                refs.append({
                    "signal_id": transfer_signal_id(class_value, feature),
                    "feature": feature, "class_value": class_value,
                    "reliability": rule["reliability"], "cv_balanced_accuracy": ba,
                })
    return refs


def signal_transfer_audit(
    policy: dict[str, Any], evidence: dict[str, Any], require_rules: bool = False,
) -> dict[str, Any]:
    analysis = evidence.get("feature_analysis", {})
    contract = analysis.get("signal_transfer") if isinstance(analysis, dict) else None
    if not isinstance(contract, dict):
        return {"enabled": False, "issues": []}
    candidates = {
        item["signal_id"]: item for item in contract.get("candidates", [])
    }
    learned = policy.get("learned_policy", {})
    decisions = learned.get("signal_decisions") if isinstance(learned, dict) else None
    issues: list[str] = []
    required = required_cv_signal_refs(analysis)
    for ref in required:
        if ref["signal_id"] not in candidates:
            issues.append(
                f"Reliable CV signal missing from transfer candidates: {ref['signal_id']} "
                f"({ref['feature']} for {ref['class_value']}); rebuild the evidence summary."
            )
    entries = []
    seen: Counter[str] = Counter()
    if not isinstance(decisions, list):
        decisions = []
        if candidates:
            issues.append("learned_policy.signal_decisions must explicitly disposition every transfer candidate.")
    for decision in decisions:
        if not isinstance(decision, dict):
            issues.append("Each signal_decisions entry must be an object.")
            continue
        signal_id = str(decision.get("signal_id") or "")
        seen[signal_id] += 1
        candidate = candidates.get(signal_id)
        if candidate is None:
            issues.append(f"Unknown signal_id: {signal_id}.")
            continue
        entry_issues = []
        disposition = decision.get("disposition")
        if disposition not in DISPOSITIONS:
            entry_issues.append("disposition must be retain, exploratory, or exclude")
        if len(str(decision.get("reason") or "").strip()) < 12:
            entry_issues.append("give a substantive evidence-specific reason")
        if disposition == "retain":
            if candidate.get("allowed_use") != "supporting_rule":
                entry_issues.append("this candidate is exploratory or excluded, not eligible for a supporting rule")
            if decision.get("class_value") != candidate.get("class_value"):
                entry_issues.append("class_value differs from the observed training association")
            if decision.get("direction") != candidate.get("direction"):
                entry_issues.append("direction differs from the observed training association")
            corroboration = str(decision.get("corroborating_evidence") or "").strip()
            if len(corroboration) < 15 or corroboration.lower() in {
                "independent evidence", "another independent family", "concordant morphology"
            }:
                entry_issues.append("name an assessable independent morphology pattern or signal family")
            if len(str(decision.get("conflict_action") or "").strip()) < 12:
                entry_issues.append("specify what to do when the condition and independent evidence conflict")
            if candidate.get("requires_extremum_review"):
                reason = str(decision.get("reason") or "")
                if not (re.search(r"\bmin\b|minimum|extrem", reason, re.IGNORECASE)
                        and re.search(r"outlier|background|admixture|artifact|technical|single.patch",
                                      reason, re.IGNORECASE)):
                    entry_issues.append("explicitly review minimum/extreme-value and background or technical risks in reason")
            free_rule_text = corroboration + " " + str(decision.get("conflict_action") or "")
            if re.search(
                r"(?:[<>]=?|\b(?:above|below|between|exceeds?|at least|at most)\b)\s*(?:about\s+|approximately\s+)?-?\d"
                r"|\b\d+(?:\.\d+)?\s*(?:-|\bto\b)\s*\d+(?:\.\d+)?\b",
                free_rule_text, re.IGNORECASE,
            ):
                entry_issues.append("free-text corroboration/conflict must not introduce unvalidated numeric cutoffs")
            numeric = decision.get("use_numeric_boundary", False)
            if not isinstance(numeric, bool):
                entry_issues.append("use_numeric_boundary must be a boolean")
            elif numeric and not candidate.get("numeric_boundary_allowed"):
                entry_issues.append("a numeric boundary is not permitted for this candidate")
            if require_rules:
                context = policy.get("diagnosis_context", {})
                rules = context.get("decision_rules", []) if isinstance(context, dict) else []
                if not any(
                    f"[training signal {signal_id}]" in str(rule)
                    and candidate["feature"] in str(rule) and candidate["class_value"] in str(rule)
                    for rule in rules
                ):
                    entry_issues.append("retained signal has not been compiled into a runtime decision rule")
        if candidate.get("allowed_use") == "exclude" and disposition != "exclude":
            entry_issues.append("a confounded, invariant, or unavailable candidate must be excluded")
        entries.append({
            "signal_id": signal_id,
            "feature": candidate["feature"],
            "class_value": candidate["class_value"],
            "disposition": disposition,
            "reason": decision.get("reason"),
            "issues": entry_issues,
        })
        issues.extend(f"Signal {signal_id}: {message}." for message in entry_issues)
    for signal_id in candidates:
        if not seen[signal_id]:
            issues.append(f"Missing signal disposition: {signal_id} ({candidates[signal_id]['feature']}).")
        elif seen[signal_id] > 1:
            issues.append(f"Duplicate signal disposition: {signal_id}.")
    return {
        "enabled": True,
        "candidate_count": len(candidates),
        "required_cv_signal_count": len(required),
        "required_cv_signals_in_candidates": sum(ref["signal_id"] in candidates for ref in required),
        "covered_count": sum(seen[signal_id] == 1 for signal_id in candidates),
        "retained_count": sum(entry["disposition"] == "retain" and not entry["issues"] for entry in entries),
        "exploratory_count": sum(entry["disposition"] == "exploratory" and not entry["issues"] for entry in entries),
        "excluded_count": sum(entry["disposition"] == "exclude" and not entry["issues"] for entry in entries),
        "complete": not issues,
        "entries": entries,
        "issues": issues,
    }


def materialize_signal_rules(
    policy: dict[str, Any], evidence: dict[str, Any], max_items: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compile the learner's validated choices, never choose a signal on its behalf."""
    output = copy.deepcopy(policy)
    audit = signal_transfer_audit(output, evidence)
    if not audit.get("enabled") or not audit.get("complete"):
        return output, audit
    candidates = {
        item["signal_id"]: item
        for item in evidence["feature_analysis"]["signal_transfer"]["candidates"]
    }
    decisions = output.get("learned_policy", {}).get("signal_decisions", [])
    context = output.setdefault("diagnosis_context", {})
    if not isinstance(context, dict):
        return output, audit
    by_class: dict[str, list[str]] = defaultdict(list)
    references = []
    definitions: dict[str, dict[str, Any]] = {}
    hypotheses = []
    for decision in decisions:
        candidate = candidates[decision["signal_id"]]
        feature, class_value = candidate["feature"], candidate["class_value"]
        if decision["disposition"] != "retain":
            hypotheses.append(
                f"{feature} for {class_value}: {decision['disposition']}; {decision['reason']}"
            )
            continue
        direction = candidate["direction"]
        condition = (
            f"{feature} is toward the {direction} end of its own supplied training reference distribution"
        )
        if decision.get("use_numeric_boundary"):
            rule = candidate["numeric_boundary"]
            operator = ">=" if rule["kind"] == "at_or_above" else "<="
            condition = f"{feature} {operator} approximately {rule['threshold']:.6g}"
        if candidate.get("runtime_observation"):
            condition += f" (read {candidate['runtime_observation']})"
        by_class[class_value].append(
            f"if {condition}, add soft support for {class_value} only when corroborated by "
            f"{decision['corroborating_evidence']}; if discordant, {decision['conflict_action']} "
            f"[training signal {candidate['signal_id']}]"
        )
        distribution = candidate["cohort_reference"]
        references.append(
            f"{feature}: reference p25={distribution['p25']:.6g}, p50={distribution['p50']:.6g}, "
            f"p75={distribution['p75']:.6g}; learned direction for {class_value}={direction}; "
            f"positive_n={candidate['positive_n']}."
        )
        definitions.update(candidate.get("signature_definitions", {}))

    generated = [
        f"Training signal rules for Class {class_value}: " + " | ".join(rules)
        + " These are supporting conditions, not OR-gated diagnoses; correlated statistics count as one "
        "family, and missing/uncomputed features are unassessable rather than negative evidence. "
        "ROI statistics are selection-conditioned, and extrema do not establish diffuse whole-slide evidence."
        for class_value, rules in sorted(by_class.items())
    ]
    prefix = "Training signal rules for Class "
    original = context.get("decision_rules", [])
    original = original if isinstance(original, list) else []
    limit = max(1, max_items, len(evidence.get("class_values", [])))
    context["decision_rules"] = (
        generated + [item for item in original if not str(item).startswith(prefix)]
    )[:limit]
    for field, prefix in (("signature_guidance", "Signal-rule calibration is "),
                          ("contrastive_evidence", "Signal transfer exclusions/hypotheses ")):
        original = context.get(field, [])
        if isinstance(original, list):
            context[field] = [item for item in original if not str(item).startswith(prefix)]
    if references:
        reference_text = (
            "Training signal reference profiles (descriptive, not additional diagnostic cutoffs; compare "
            "only the same feature under the exact frozen definition): " + " ".join(dict.fromkeys(references))
        )
        definition_items = [
            f"Training definition: {name}; genes={','.join(spec['genes'])}; aggregation={spec['aggregation']}."
            for name, spec in sorted(definitions.items())
        ]
        compiled_guidance = (
            "Signal-rule calibration is soft training-cohort calibration. Compare every Signature only "
            "with its own training-cohort distribution; raw magnitudes across different Signatures are "
            "not comparable. Ignore any rule and reference profile when the runtime gene membership or "
            "aggregation differs. Context features may corroborate, not determine a class. "
            + " ".join(definition_items) + " " + reference_text
        )
        existing = context.get("signature_guidance", [])
        existing = existing if isinstance(existing, list) else []
        context["signature_guidance"] = [compiled_guidance] + [
            item for item in existing if not str(item).startswith("Signal-rule calibration is ")
        ][:max(0, max_items - 1)]
    if hypotheses:
        note = "Signal transfer exclusions/hypotheses (not class triggers): " + " | ".join(hypotheses)
        existing = context.get("contrastive_evidence", [])
        existing = existing if isinstance(existing, list) else []
        context["contrastive_evidence"] = [note] + [
            item for item in existing if not str(item).startswith("Signal transfer exclusions/hypotheses ")
        ][:max(0, max_items - 1)]
    audit["compiled_rule_count"] = len(generated)
    audit["compiled_signal_ids"] = [
        decision["signal_id"] for decision in decisions if decision["disposition"] == "retain"
    ]
    audit["issues"].extend(signal_transfer_audit(output, evidence, require_rules=True)["issues"])
    audit["complete"] = not audit["issues"]
    return output, audit


def apply_multi_round_signal_guards(evidence: dict[str, Any]) -> None:
    history = evidence.get("multi_round_analysis")
    if not isinstance(history, dict):
        return
    contract = evidence.get("feature_analysis", {}).get("signal_transfer", {})
    catalog = history.get("signature_catalog_consistency", {})
    common_names = set(catalog.get("common_exact_signatures", []))
    common_names.update(item["canonical_latest_name"]
                        for item in catalog.get("equivalent_gene_set_name_changes", []))
    stability = history.get("cross_round_feature_stability", {})
    associations = (stability.get("stable_feature_associations", [])
                    + stability.get("unstable_or_direction_changing_associations", []))
    classes = evidence.get("class_values", [])
    for candidate in contract.get("candidates", []):
        definitions = candidate.get("signature_definitions", {})
        if definitions and not set(definitions).issubset(common_names):
            candidate["numeric_boundary_allowed"] = False
            candidate["numeric_boundary"] = None
            candidate["cautions"].append("cross-round exact gene/aggregation definition is not shared; no numeric transfer")
        matched = [item for item in associations if item.get("feature") == candidate["feature"]
                   and (item.get("class_value") == candidate["class_value"] or len(classes) == 2)]
        candidate["cross_round_direction_status"] = "not_established_by_reported_history"
        for item in matched:
            direction = "higher" if item.get("direction") == "higher_in_class" else "lower"
            if item.get("class_value") != candidate["class_value"]:
                direction = "lower" if direction == "higher" else "higher"
            if float(item.get("direction_consistency") or 0) < 1.0 or direction != candidate["direction"]:
                candidate["cross_round_direction_status"] = "contradictory_or_direction_changing"
                if candidate["allowed_use"] != "exclude":
                    candidate["allowed_use"] = "exploratory"
                candidate["numeric_boundary_allowed"] = False
                candidate["numeric_boundary"] = None
                candidate["cautions"].append("reported cross-round direction is inconsistent; not a runtime class trigger")
                break
            candidate["cross_round_direction_status"] = "consistent_in_reported_rounds"
