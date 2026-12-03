from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from pathology_agent.config import CONFIG_DIR, DEFAULT_CONFIG, load_config
from pathology_agent.experience_memory import (
    build_feature_vector,
    compact_rois,
    load_case_metadata,
    load_wsi_signature_summary,
    task_key_from_text,
)
from pathology_agent.io_utils import deep_update, ensure_dir, load_yaml, save_json, save_yaml
from pathology_agent.llm_wrapper import LLMWrapper
from pathology_agent.sampling import balanced_sample_without_replacement
from pathology_agent.policy_signals import (
    apply_multi_round_signal_guards,
    materialize_signal_rules,
    required_cv_signal_refs,
    signal_transfer_audit,
    transfer_signal_id,
)


NUMERIC_STATS = ("min", "p50", "p75", "p90", "p95", "p99", "max")
POLICY_FIELDS = (
    "morphology_focus",
    "signature_guidance",
    "caption_guidance",
    "conflict_policy",
    "evidence_hierarchy",
    "class_calibration",
    "decision_rules",
    "uncertainty_policy",
    "answer_mapping_policy",
    "sufficiency_policy",
    "contrastive_evidence",
)
MAX_PROFILE_FEATURES = 16
DEFAULT_MAX_RULE_FEATURES = 24
DOMINANT_SIGNATURE_CATALOG_FRACTION = 0.8
MAX_JOINT_PANEL_FEATURES = 8
DEFAULT_STABILITY_SUBSAMPLE_ROUNDS = 100
DEFAULT_STABILITY_TRAIN_FRACTION = 0.7
DEFAULT_STABILITY_MIN_DIRECTION_CONSISTENCY = 0.8
DEFAULT_STABILITY_MIN_HOLDOUT_BALANCED_ACCURACY = 0.58
DEFAULT_STABILITY_MIN_CASES_PER_CLASS = 5

# Captions are model-derived observations, so these broad concepts are used only as
# aggregate training features. Retrieval query text is deliberately excluded.
MORPHOLOGY_CONCEPT_PATTERNS: dict[str, tuple[str, ...]] = {
    "immune_infiltrate": (
        r"\blymphocyt",
        r"\blymphoid",
        r"\bplasma cells?\b",
        r"\binflammatory infiltrat",
        r"\bcrohn(?:'s)?[- ]like\b",
        r"\btumou?r[- ]infiltrating lymph",
    ),
    "poor_differentiation": (
        r"\bpoorly differentiated\b",
        r"\bpoor differentiation\b",
        r"\bhigh[- ]grade cytolog",
        r"\bsolid (?:growth|architecture|sheets?)\b",
        r"\bsheet[- ]like growth\b",
        r"\bloss of gland",
        r"\bdiscohesive\b",
    ),
    "mucinous_secretory": (
        r"\bmucin",
        r"\bgoblet cells?\b",
        r"\bsignet[- ]ring\b",
        r"\bsecretory\b",
    ),
    "glandular_differentiation": (
        r"\bglandular\b",
        r"\bgland formation\b",
        r"\bcribriform\b",
        r"\btubular\b",
    ),
    "stromal_fibrosis": (
        r"\bdesmoplas",
        r"\bfibro(?:tic|sis|blast)",
        r"\bcollagenous stroma\b",
    ),
    "necrosis": (r"\bnecros", r"\bcomedo[- ]necrosis\b"),
    "infiltrative_invasion": (
        r"\binfiltrative\b",
        r"\binvas(?:ion|ive|es|ing)\b",
        r"\btumou?r budding\b",
        r"\bperineural\b",
        r"\blymphovascular\b",
    ),
    "artifact_or_low_quality": (
        r"\bartifact",
        r"\bout of focus\b",
        r"\bblur(?:red|ring|ry)?\b",
        r"\btissue fold\b",
        r"\bunsuitable\b",
    ),
    "normal_or_non_tumor": (
        r"\bnormal (?:tissue|mucosa|epithelium|gland)",
        r"\bbenign\b",
        r"\bnon[- ]neoplastic\b",
        r"\bno tumou?r\b",
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Learn a compact task policy from training-set pathology-agent outputs."
    )
    parser.add_argument(
        "--predictions",
        action="append",
        required=True,
        help=(
            "CSV manifest of labeled training inference results. Repeat this option in chronological "
            "order (oldest to newest) to learn jointly from multiple inference rounds."
        ),
    )
    parser.add_argument(
        "--round_policy",
        action="append",
        default=None,
        help=(
            "Optional YAML policy/config used for each prediction round. Repeat once per --predictions in the "
            "same order. When omitted, <predictions_dir>/run_config.yaml is loaded automatically. "
            "Use 'auto' for per-round discovery or 'none' when a round has no recoverable policy."
        ),
    )
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG),
        help="Base config used for LLM settings and prompts",
    )
    parser.add_argument(
        "--task_config",
        default=None,
        help="Clean task config to merge before LLM summarization and optionally write with learned policy",
    )
    parser.add_argument(
        "--evidence_mode",
        choices=["full", "morphology_only", "st_only"],
        default=None,
        help="Evidence mode used to generate the supplied training predictions",
    )
    parser.add_argument("--output_dir", required=True, help="Directory for learned policy outputs")
    parser.add_argument(
        "--output_policy_yaml",
        default=None,
        help="Policy-only YAML overlay. Defaults to <output_dir>/learned_policy.yaml",
    )
    parser.add_argument(
        "--output_task_config",
        default=None,
        help="Merged clean task config plus learned policy. Defaults to <output_dir>/learned_task_config.yaml",
    )
    parser.add_argument(
        "--summary_json",
        default=None,
        help="Structured training evidence summary JSON. Defaults to <output_dir>/training_evidence_summary.json",
    )
    parser.add_argument("--task_filter", action="append", default=None, help="Keep only matching Task values")
    parser.add_argument("--include_incomplete", action="store_true", help="Include non-sufficient/incomplete rows")
    sampling_group = parser.add_mutually_exclusive_group()
    sampling_group.add_argument(
        "--samples_per_class",
        type=int,
        default=None,
        help=(
            "Learn from exactly N usable cases per option-neutral task and ground-truth class, "
            "sampled without replacement."
        ),
    )
    sampling_group.add_argument(
        "--stratified_sample_size",
        type=int,
        default=None,
        help="Total sample size using proportional class-stratified sampling",
    )
    parser.add_argument(
        "--sample_seed",
        type=int,
        default=42,
        help="Random seed for offline stratified sampling",
    )
    parser.add_argument("--max_features", type=int, default=40, help="Top numeric intermediate features sent to LLM")
    parser.add_argument(
        "--max_rule_features",
        type=int,
        default=DEFAULT_MAX_RULE_FEATURES,
        help="Top features considered for cross-validated class rules",
    )
    parser.add_argument("--max_case_examples", type=int, default=16, help="Max class-balanced compact examples sent to LLM")
    parser.add_argument("--max_policy_items", type=int, default=10, help="Max bullets per learned policy field")
    parser.add_argument(
        "--policy_review_rounds",
        type=int,
        default=3,
        help=(
            "Maximum internal LLM repair passes after the initial draft. The learner stops early when a raw "
            "candidate passes every check without deterministic repair; set 0 to disable LLM repair."
        ),
    )
    parser.add_argument(
        "--stability_subsample_rounds",
        type=int,
        default=DEFAULT_STABILITY_SUBSAMPLE_ROUNDS,
        help=(
            "Repeated class-balanced train/holdout subsamples used to reject direction-unstable rules; "
            "set 0 to use cross-validation without repeated subsampling."
        ),
    )
    parser.add_argument(
        "--stability_train_fraction",
        type=float,
        default=None,
        help=(
            "Per-class fraction assigned to rule discovery in each stability subsample. "
            "Overrides policy_learning.stability_subsampling.train_fraction from the task config."
        ),
    )
    parser.add_argument(
        "--stability_min_direction_consistency",
        type=float,
        default=DEFAULT_STABILITY_MIN_DIRECTION_CONSISTENCY,
        help="Minimum repeated-subsample direction consistency required for an executable rule.",
    )
    parser.add_argument(
        "--stability_min_holdout_ba",
        type=float,
        default=DEFAULT_STABILITY_MIN_HOLDOUT_BALANCED_ACCURACY,
        help="Minimum mean and median held-out balanced accuracy required for an executable rule.",
    )
    parser.add_argument(
        "--policy_max_tokens", type=int, default=None,
        help="Output budget shared by reasoning and JSON; overrides learner prompt limits only. "
             "Defaults to 65536 with thinking, otherwise 16384, unless configured per prompt.",
    )
    parser.add_argument("--llm_mock", action="store_true", help="Use mock LLM output for smoke testing the script")
    return parser.parse_args()


def configure_policy_learning_tokens(config: dict[str, Any], override: int | None = None) -> None:
    if override is not None and override <= 0:
        raise ValueError("--policy_max_tokens must be positive")
    llm_config = config.setdefault("llm", {})
    limits = llm_config.get("max_tokens_by_prompt")
    if not isinstance(limits, dict):
        limits = {}
        llm_config["max_tokens_by_prompt"] = limits
    thinking = llm_config.get("thinking", {})
    thinking = thinking if isinstance(thinking, dict) else {}
    enabled_for = thinking.get("enable_for", ["llm_5_sufficiency"])
    enabled_for = [enabled_for] if isinstance(enabled_for, str) else enabled_for
    enabled_for = set(enabled_for) if isinstance(enabled_for, list) else set()
    for prompt in ("llm_training_policy_summarizer", "llm_training_policy_reviewer"):
        is_thinking = bool(thinking.get("enabled")) and bool(enabled_for & {"*", "all", prompt})
        # DeepSeek's output limit includes reasoning; 16K can leave no budget for JSON.
        default_limit = 65536 if is_thinking else 16384
        if override is not None:
            limits[prompt] = override
        else:
            limits.setdefault(prompt, default_limit)


def build_subsample_stability_config(
    args: argparse.Namespace,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    rounds = int(args.stability_subsample_rounds)
    policy_learning = (config or {}).get("policy_learning", {})
    policy_learning = policy_learning if isinstance(policy_learning, dict) else {}
    configured_stability = policy_learning.get("stability_subsampling", {})
    configured_stability = configured_stability if isinstance(configured_stability, dict) else {}
    configured_train_fraction = configured_stability.get(
        "train_fraction", DEFAULT_STABILITY_TRAIN_FRACTION
    )
    train_fraction = float(
        configured_train_fraction
        if args.stability_train_fraction is None
        else args.stability_train_fraction
    )
    direction_consistency = float(args.stability_min_direction_consistency)
    holdout_ba = float(args.stability_min_holdout_ba)
    if rounds < 0:
        raise ValueError("--stability_subsample_rounds must be non-negative")
    if not 0.0 < train_fraction < 1.0:
        raise ValueError("--stability_train_fraction must be between 0 and 1")
    if not 0.5 <= direction_consistency <= 1.0:
        raise ValueError("--stability_min_direction_consistency must be between 0.5 and 1")
    if not 0.5 <= holdout_ba <= 1.0:
        raise ValueError("--stability_min_holdout_ba must be between 0.5 and 1")
    return {
        "enabled": rounds > 0,
        "rounds": rounds,
        "train_fraction": train_fraction,
        "min_direction_consistency": direction_consistency,
        "min_holdout_balanced_accuracy": holdout_ba,
        "min_cases_per_class": DEFAULT_STABILITY_MIN_CASES_PER_CLASS,
        "seed": int(args.sample_seed),
    }


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir).resolve()
    ensure_dir(output_dir)
    prediction_paths = resolve_prediction_paths(args.predictions)

    config = load_config(args.config)
    clean_task_config: dict[str, Any] = {}
    if args.task_config:
        clean_task_config = load_config(args.task_config)
        deep_update(config, clean_task_config)
    if args.evidence_mode is not None:
        config.setdefault("evidence", {})["mode"] = args.evidence_mode
        clean_task_config.setdefault("evidence", {})["mode"] = args.evidence_mode
    if args.llm_mock:
        config.setdefault("llm", {})["mock"] = True
    configure_policy_learning_tokens(config, args.policy_max_tokens)
    try:
        subsample_stability_config = build_subsample_stability_config(args, config)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    prediction_rounds = load_prediction_rounds(
        prediction_paths=prediction_paths,
        task_filter=set(args.task_filter or []),
        include_incomplete=args.include_incomplete,
    )
    round_policy_paths = resolve_round_policy_paths(prediction_paths, args.round_policy)
    attach_round_policy_snapshots(prediction_rounds, round_policy_paths)
    try:
        case_records, merge_metadata = merge_multi_round_case_records(prediction_rounds)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if not case_records:
        raise SystemExit("No usable completed training cases were found in the supplied predictions.csv files")
    sampling = None
    if args.samples_per_class is not None:
        try:
            case_records, sampling = class_balanced_sample_case_records(
                case_records,
                samples_per_class=args.samples_per_class,
                seed=args.sample_seed,
            )
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
    elif args.stratified_sample_size is not None:
        try:
            case_records, sampling = stratified_sample_case_records(
                case_records,
                sample_size=args.stratified_sample_size,
                seed=args.sample_seed,
            )
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
    selected_case_keys = {case_record_key(record) for record in case_records}
    merge_metadata["selected_unique_case_count"] = len(selected_case_keys)
    selected_rounds = filter_prediction_rounds(prediction_rounds, selected_case_keys)
    merge_metadata["selected_round_observations"] = sum(
        len(round_data["records"]) for round_data in selected_rounds
    )
    multi_round_analysis = build_multi_round_analysis(
        prediction_rounds=selected_rounds,
        representative_records=case_records,
        max_features=args.max_features,
        max_case_examples=args.max_case_examples,
        subsample_stability_config=subsample_stability_config,
    )
    evidence_summary = build_training_evidence_summary(
        case_records=case_records,
        predictions_path=prediction_paths[-1],
        max_features=args.max_features,
        max_rule_features=args.max_rule_features,
        max_case_examples=args.max_case_examples,
        evidence_mode=str(config.get("evidence", {}).get("mode", "full")),
        subsample_stability_config=subsample_stability_config,
    )
    source_predictions = serialize_prediction_paths(prediction_paths)
    evidence_summary["schema_version"] = 3 if len(prediction_paths) > 1 else 2
    evidence_summary["source_predictions"] = source_predictions
    evidence_summary["source_prediction_rounds"] = [
        {
            "round_id": round_data["round_id"],
            "round_name": round_data["round_name"],
            "predictions": str(round_data["predictions_path"]),
            "policy_config": str(round_data.get("policy_path") or "") or None,
            "policy_fingerprint": (
                round_data.get("policy_snapshot", {}).get("policy_fingerprint")
                if isinstance(round_data.get("policy_snapshot"), dict)
                else None
            ),
        }
        for round_data in prediction_rounds
    ]
    evidence_summary["unique_case_records"] = len(case_records)
    evidence_summary["total_round_observations"] = sum(
        len(round_data["records"]) for round_data in selected_rounds
    )
    evidence_summary["case_merge"] = merge_metadata
    if args.task_config:
        evidence_summary["input_policy_snapshot"] = load_round_policy_snapshot(
            Path(args.task_config).resolve()
        )
    if len(prediction_paths) > 1:
        evidence_summary["multi_round_analysis"] = multi_round_analysis
        apply_multi_round_signal_guards(evidence_summary)
        evidence_summary.setdefault("notes", []).extend(
            [
                "Repeated observations of the same case across rounds are not independent samples; feature calibration uses one latest-available representative record per unique case.",
                "Round trajectories are used to identify persistent errors, recoveries, regressions, unstable decisions, and feature associations that reproduce across rounds.",
                "Per-round policy snapshots and rule differences are paired with adjacent-round case outcomes when run_config.yaml is available beside each predictions.csv or --round_policy is supplied.",
                "The command-line order of source_prediction_rounds is chronological from oldest to newest.",
            ]
        )
    if sampling is not None:
        evidence_summary["sampling"] = sampling
    summary_json = Path(args.summary_json).resolve() if args.summary_json else output_dir / "training_evidence_summary.json"
    save_json(evidence_summary, summary_json)

    prompts = load_yaml(Path(config.get("paths", {}).get("config_dir", CONFIG_DIR)) / "prompts.yaml")
    llm = LLMWrapper(config, prompts)
    task_payload = evidence_summary.get("task_semantics") or evidence_summary.get("task") or evidence_summary.get("task_key") or ""
    task_text = (
        json.dumps(task_payload, ensure_ascii=True, sort_keys=True)
        if isinstance(task_payload, dict)
        else str(task_payload)
    )
    policy_context = (
        "Use only the option-neutral task semantics and training evidence supplied below. "
        "Per-case answer letters and mappings are intentionally excluded. "
        "When input_policy_snapshot is present, treat it as the current capability baseline: preserve supported "
        "safeguards, revise harmful rules, and add only evidence-backed increments."
    )
    if len(prediction_paths) > 1:
        policy_context += (
            f" Integrate {len(prediction_paths)} chronological training inference rounds. "
            "Treat repeated cases as one biological sample and use their prediction trajectories only as stability evidence. "
            "Compare the actual policy snapshots used in earlier rounds and synthesize only historically supported changes."
        )
    learning_progress: dict[str, Any] = {
        "status": "running", "stage": "initial_summarizer",
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "source_predictions": source_predictions, "summary_json": str(summary_json),
        "request_settings": {
            "model": config.get("llm", {}).get("model"),
            "max_tokens_by_prompt": config.get("llm", {}).get("max_tokens_by_prompt"),
            "thinking_enabled": (config.get("llm", {}).get("thinking") or {}).get("enabled", False),
        },
    }

    def checkpoint(update: dict[str, Any]) -> None:
        learning_progress.update(update)
        learning_progress["updated_at"] = datetime.now().isoformat(timespec="seconds")
        save_json(learning_progress, output_dir / "policy_learning_progress.json")

    checkpoint({})
    try:
        initial_llm_policy = llm.summarize_training_policy(
            task=str(task_text),
            training_evidence_summary=evidence_summary,
            max_policy_items=args.max_policy_items,
            policy_context=policy_context,
        )
        checkpoint({"initial_llm_policy": initial_llm_policy})
        refinement = self_refine_training_policy(
            llm=llm,
            initial_policy=initial_llm_policy,
            task_text=str(task_text),
            policy_context=policy_context,
            evidence_summary=evidence_summary,
            max_policy_items=args.max_policy_items,
            review_rounds=max(0, int(args.policy_review_rounds)),
            checkpoint=checkpoint,
        )
        llm_policy = refinement["final_policy"]
        validation_report = refinement["final_validation"]
        review_history = refinement["review_history"]
        final_quality_issues = policy_quality_issues(llm_policy, evidence_summary)
        if final_quality_issues:
            raise RuntimeError(f"Policy learner final gate failed: {final_quality_issues}")
    except Exception as exc:
        checkpoint({"status": "failed", "error_type": type(exc).__name__, "error": str(exc)})
        failure_path = output_dir / "policy_learning_failure.json"
        save_json(learning_progress, failure_path)
        print(f"Policy learning failed; existing policy files were not replaced. Diagnostics: {failure_path}",
              file=sys.stderr)
        raise
    policy_overlay = build_policy_overlay(
        llm_policy=llm_policy,
        evidence_summary=evidence_summary,
        source_predictions=prediction_paths,
        validation_report=validation_report,
    )

    output_policy_yaml = (
        Path(args.output_policy_yaml).resolve() if args.output_policy_yaml else output_dir / "learned_policy.yaml"
    )
    save_yaml(policy_overlay, output_policy_yaml)

    merged_task_config = clean_task_config.copy()
    if not merged_task_config:
        merged_task_config = {}
    merge_learned_policy_into_config(merged_task_config, policy_overlay)
    output_task_config = (
        Path(args.output_task_config).resolve() if args.output_task_config else output_dir / "learned_task_config.yaml"
    )
    save_yaml(merged_task_config, output_task_config)

    audit = {
        "policy_yaml": str(output_policy_yaml),
        "task_config_yaml": str(output_task_config),
        "summary_json": str(summary_json),
        "source_predictions": source_predictions,
        "round_count": len(prediction_paths),
        "records": evidence_summary.get("records"),
        "unique_case_records": evidence_summary.get("unique_case_records"),
        "total_round_observations": evidence_summary.get("total_round_observations"),
        "accuracy": evidence_summary.get("accuracy"),
        "task_key": evidence_summary.get("task_key"),
        "label_value_counts": evidence_summary.get("label_value_counts"),
        "prediction_value_counts": evidence_summary.get("prediction_value_counts"),
        "sampling": evidence_summary.get("sampling"),
        "multi_round_analysis": compact_multi_round_policy_metadata(multi_round_analysis)
        if len(prediction_paths) > 1
        else None,
        "review_rounds_completed": sum(1 for item in review_history if item.get("status") == "accepted"),
        "candidate_selection": refinement["selection"],
        "policy_validation": validation_report,
    }
    save_json(
        {
            "audit": audit,
            "initial_llm_policy": initial_llm_policy,
            "review_history": review_history,
            "candidate_assessments": refinement["candidate_assessments"],
            "candidate_selection": refinement["selection"],
            "final_llm_policy": llm_policy,
            "policy_overlay": policy_overlay,
        },
        output_dir / "learned_policy_audit.json",
    )
    save_json(signal_transfer_audit(llm_policy, evidence_summary, require_rules=True),
              output_dir / "signal_transfer_audit.json")
    checkpoint({"status": "completed", "stage": "saved", "candidate_selection": refinement["selection"]})
    (output_dir / "policy_learning_failure.json").unlink(missing_ok=True)
    print(json.dumps(audit, indent=2, ensure_ascii=True))
    return 0


def resolve_prediction_paths(values: Any) -> list[Path]:
    raw_values = values if isinstance(values, list) else [values]
    paths: list[Path] = []
    seen: set[Path] = set()
    for value in raw_values:
        path = Path(str(value)).resolve()
        if path in seen:
            raise SystemExit(f"Duplicate --predictions path: {path}")
        if not path.is_file():
            raise SystemExit(f"Predictions file does not exist: {path}")
        seen.add(path)
        paths.append(path)
    if not paths:
        raise SystemExit("At least one --predictions path is required")
    return paths


def serialize_prediction_paths(prediction_paths: list[Path]) -> str | list[str]:
    values = [str(path) for path in prediction_paths]
    return values[0] if len(values) == 1 else values


def resolve_round_policy_paths(
    prediction_paths: list[Path],
    values: Any,
) -> list[Path | None]:
    if values is None:
        raw_values = ["auto"] * len(prediction_paths)
    else:
        raw_values = values if isinstance(values, list) else [values]
        if len(raw_values) != len(prediction_paths):
            raise SystemExit(
                "--round_policy must be omitted or supplied exactly once for each --predictions path "
                f"({len(prediction_paths)} expected, {len(raw_values)} supplied)"
            )

    resolved: list[Path | None] = []
    for predictions_path, value in zip(prediction_paths, raw_values):
        token = str(value or "").strip()
        lowered = token.lower()
        if lowered in {"none", "-"}:
            resolved.append(None)
            continue
        if not token or lowered == "auto":
            candidate = (predictions_path.parent / "run_config.yaml").resolve()
            resolved.append(candidate if candidate.is_file() else None)
            continue
        candidate = Path(token).resolve()
        if not candidate.is_file():
            raise SystemExit(f"Round policy/config file does not exist: {candidate}")
        resolved.append(candidate)
    return resolved


def attach_round_policy_snapshots(
    prediction_rounds: list[dict[str, Any]],
    policy_paths: list[Path | None],
) -> None:
    if len(prediction_rounds) != len(policy_paths):
        raise ValueError("Prediction rounds and policy paths must have equal length")
    for round_data, policy_path in zip(prediction_rounds, policy_paths):
        round_data["policy_path"] = policy_path
        if policy_path is None:
            round_data["policy_snapshot"] = {
                "available": False,
                "reason": "No per-round policy/config was supplied or discovered.",
            }
            continue
        try:
            round_data["policy_snapshot"] = load_round_policy_snapshot(policy_path)
        except (OSError, RuntimeError, ValueError) as exc:
            raise SystemExit(f"Failed to load round policy/config {policy_path}: {exc}") from exc


def load_round_policy_snapshot(policy_path: Path) -> dict[str, Any]:
    config = load_yaml(policy_path)
    raw_context = config.get("diagnosis_context")
    raw_context = raw_context if isinstance(raw_context, dict) else {}
    policy_fields = compact_policy_fields(raw_context)
    learned = config.get("learned_task_policy")
    learned = learned if isinstance(learned, dict) else {}
    snapshot = {
        "available": bool(policy_fields),
        "path": str(policy_path),
        "policy_kind": "learned" if learned else "clean_or_initial",
        "policy_fingerprint": policy_fields_fingerprint(policy_fields) if policy_fields else None,
        "policy_fields": policy_fields,
        "learned_metadata": {
            "source": short_text(learned.get("source"), 120),
            "generated_at": short_text(learned.get("generated_at"), 80),
            "records": learned.get("records"),
            "unique_case_records": learned.get("unique_case_records"),
            "round_count": learned.get("round_count"),
            "accuracy": learned.get("accuracy"),
            "summary": short_text(learned.get("summary"), 1200),
            "limitations": [
                short_text(item, 500)
                for item in list_of_strings(learned.get("limitations"))[:6]
            ],
        }
        if learned
        else {},
    }
    if not policy_fields:
        snapshot["reason"] = "YAML contains no recognized diagnosis_context policy fields."
    return snapshot


def compact_policy_fields(
    context: dict[str, Any],
    class_values: list[str] | None = None,
    max_items_per_field: int = 12,
    max_chars_per_item: int = 700,
) -> dict[str, list[str]]:
    compact: dict[str, list[str]] = {}
    for field in POLICY_FIELDS:
        items = []
        for item in list_of_strings(context.get(field)):
            cleaned = " ".join(item.split())
            if class_values is not None:
                cleaned = sanitize_policy_text(cleaned, class_values)
            cleaned = short_text(cleaned, max_chars_per_item)
            if cleaned:
                items.append(cleaned)
        if items:
            compact[field] = unique_strings(items)[:max_items_per_field]
    return compact


def policy_fields_fingerprint(policy_fields: dict[str, list[str]]) -> str:
    payload = json.dumps(
        policy_fields,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def load_prediction_rounds(
    prediction_paths: list[Path],
    task_filter: set[str],
    include_incomplete: bool,
) -> list[dict[str, Any]]:
    rounds = []
    for round_index, predictions_path in enumerate(prediction_paths):
        records = load_prediction_cases(
            predictions_path=predictions_path,
            task_filter=task_filter,
            include_incomplete=include_incomplete,
        )
        records, duplicate_rows_dropped = deduplicate_round_records(records)
        if not records:
            raise SystemExit(f"No usable completed training cases were found in {predictions_path}")
        round_id = f"round_{round_index + 1}"
        round_name = predictions_path.parent.name or round_id
        for record in records:
            record["round_index"] = round_index
            record["round_id"] = round_id
            record["round_name"] = round_name
            record["source_predictions"] = str(predictions_path)
        rounds.append(
            {
                "round_index": round_index,
                "round_id": round_id,
                "round_name": round_name,
                "predictions_path": predictions_path,
                "records": records,
                "duplicate_rows_dropped": duplicate_rows_dropped,
            }
        )
    return rounds


def case_record_key(record: dict[str, Any]) -> tuple[str, str, str]:
    task_key = str(record.get("task_key") or "").strip()
    case_id = str(record.get("case_id") or "").strip()
    slide = str(record.get("slide") or "").strip()
    if not case_id:
        case_id = Path(str(record.get("case_dir") or "unknown_case")).name
    return task_key, case_id, slide


def deduplicate_round_records(
    case_records: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    order: list[tuple[str, str, str]] = []
    by_key: dict[tuple[str, str, str], dict[str, Any]] = {}
    duplicate_rows_dropped = 0
    for record in case_records:
        key = case_record_key(record)
        if key not in by_key:
            order.append(key)
        else:
            duplicate_rows_dropped += 1
        by_key[key] = record
    return [by_key[key] for key in order], duplicate_rows_dropped


def merge_multi_round_case_records(
    prediction_rounds: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    observations: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for round_data in prediction_rounds:
        for record in round_data["records"]:
            observations[case_record_key(record)].append(record)

    representatives = []
    representative_round_counts: Counter[str] = Counter()
    for key, case_observations in observations.items():
        ordered = sorted(case_observations, key=lambda record: int(record.get("round_index") or 0))
        truth_values = {
            str(record.get("truth_value") or "").strip()
            for record in ordered
            if str(record.get("truth_value") or "").strip()
        }
        if len(truth_values) > 1:
            raise ValueError(
                "Conflicting ground-truth class values across prediction rounds for "
                f"case {key}: {sorted(truth_values, key=natural_sort_key)}"
            )
        representative = ordered[-1]
        representatives.append(representative)
        representative_round_counts[str(representative.get("round_id") or "")] += 1

    representatives.sort(
        key=lambda record: (
            -int(record.get("round_index") or 0),
            natural_sort_key(record.get("task_key")),
            natural_sort_key(record.get("case_id")),
            natural_sort_key(record.get("slide")),
        )
    )
    total_observations = sum(len(round_data["records"]) for round_data in prediction_rounds)
    present_in_all_rounds = sum(
        1 for case_observations in observations.values() if len(case_observations) == len(prediction_rounds)
    )
    metadata = {
        "strategy": "latest_available_record_per_unique_case",
        "round_count": len(prediction_rounds),
        "total_round_observations": total_observations,
        "unique_case_count": len(representatives),
        "repeated_observations_excluded_from_feature_calibration": total_observations - len(representatives),
        "cases_present_in_all_rounds": present_in_all_rounds,
        "representative_round_counts": dict(sorted(representative_round_counts.items())),
    }
    return representatives, metadata


def filter_prediction_rounds(
    prediction_rounds: list[dict[str, Any]],
    selected_case_keys: set[tuple[str, str, str]],
) -> list[dict[str, Any]]:
    filtered = []
    for round_data in prediction_rounds:
        copied = dict(round_data)
        copied["records"] = [
            record for record in round_data["records"] if case_record_key(record) in selected_case_keys
        ]
        filtered.append(copied)
    return filtered


def load_prediction_cases(
    predictions_path: Path,
    task_filter: set[str],
    include_incomplete: bool,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with predictions_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if task_filter and row.get("Task") not in task_filter:
                continue
            final_path_text = str(row.get("final_result_path") or "").strip()
            if not final_path_text:
                continue
            final_result_path = Path(final_path_text)
            if not final_result_path.is_absolute():
                final_result_path = predictions_path.parent / final_result_path
            if not final_result_path.exists():
                continue
            result = load_json_safe(final_result_path)
            if not isinstance(result, dict):
                continue
            if not include_incomplete and result.get("status") not in {"sufficient", "forced_choice"}:
                continue

            case_dir = final_result_path.parent.parent
            metadata = load_case_metadata(case_dir)
            metadata_row = metadata.get("row") if isinstance(metadata.get("row"), dict) else {}
            task_text = str(metadata.get("task_text") or result.get("task") or row.get("Task") or "")
            truth_letter = str(row.get("Answer") or metadata_row.get("Answer") or "").strip().upper()
            pred_letter = str(row.get("Prediction") or "").strip().upper()
            truth_value = option_value(metadata_row, truth_letter) or truth_letter
            pred_value = option_value(metadata_row, pred_letter) or pred_letter
            correct = parse_bool(row.get("correct"), default=bool(truth_letter and pred_letter and truth_letter == pred_letter))
            rois = result.get("rois", [])
            summary = load_wsi_signature_summary(case_dir)
            expression_input = summary.get("expression_input")
            expression_input = expression_input if isinstance(expression_input, dict) else {}
            expression_source = result.get("spatial_expression_source") or expression_input.get("source") or "predicted"
            options = {
                letter: str(metadata_row.get(letter, "")).strip()
                for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
                if metadata_row.get(letter)
            }
            compact_record = {
                "case_id": str(row.get("ID") or metadata_row.get("ID") or case_dir.name),
                "slide": str(row.get("Slide") or metadata_row.get("Slide") or ""),
                "case_dir": str(case_dir),
                "task": task_text,
                "task_key": task_key_from_text(task_text or str(row.get("Task") or "")),
                "truth_label": truth_letter,
                "truth_value": truth_value,
                "prediction_label": pred_letter,
                "prediction_value": pred_value,
                "correct": correct,
                "status": row.get("status"),
                "pipeline_status": result.get("status"),
                "forced_choice": bool(result.get("forced_choice", False)),
                "evidence_sufficient": bool(result.get("evidence_sufficient", result.get("status") == "sufficient")),
                "options": options,
                "reasoning": canonicalize_case_reasoning(result.get("reasoning"), options),
                "wsi_signature_summary": summary,
                "spatial_expression_source": expression_source,
                "patient_id": metadata_row.get("patient_id"),
                "rois": compact_rois(rois),
            }
            compact_record["features"] = build_feature_vector(compact_record)
            add_derived_features(compact_record["features"])
            add_morphology_caption_features(compact_record["features"], compact_record["rois"])
            reference_patch_count = summary.get("total_signature_patches") if isinstance(summary, dict) else None
            if is_finite_number(reference_patch_count):
                compact_record["reference_patch_count"] = float(reference_patch_count)
            compact_record["signature_catalog_fingerprint"] = record_signature_catalog_fingerprint(compact_record)
            records.append(compact_record)
    return records


def add_morphology_caption_features(
    features: dict[str, float],
    rois: list[dict[str, Any]],
) -> None:
    captions = [
        str(roi.get("caption") or "").strip()
        for roi in rois
        if isinstance(roi, dict) and str(roi.get("caption") or "").strip()
    ]
    if not captions:
        return
    for concept, patterns in MORPHOLOGY_CONCEPT_PATTERNS.items():
        matched = sum(caption_mentions_concept(caption, patterns) for caption in captions)
        features[f"morphology.{concept}.roi_fraction"] = matched / len(captions)


def caption_mentions_concept(caption: str, patterns: tuple[str, ...]) -> bool:
    for sentence in re.split(r"(?<=[.!?;])\s+", str(caption or "").lower()):
        for pattern in patterns:
            for match in re.finditer(pattern, sentence, flags=re.IGNORECASE):
                prefix = sentence[max(0, match.start() - 48) : match.start()]
                if re.search(
                    r"(?:\bno\b|\bnot\b|\bwithout\b|\babsent\b|\black(?:s|ing)?\b|\bfree of\b)"
                    r"[^.;]{0,36}$",
                    prefix,
                    flags=re.IGNORECASE,
                ):
                    continue
                return True
    return False


def stratified_sample_case_records(
    case_records: list[dict[str, Any]],
    sample_size: int,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if sample_size <= 0:
        raise ValueError("--stratified_sample_size must be greater than zero")

    source_count = len(case_records)
    effective_size = min(sample_size, source_count)
    indexed_strata: dict[tuple[str, str], list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    for index, record in enumerate(case_records):
        key = (
            str(record.get("task_key") or ""),
            str(record.get("truth_value") or ""),
        )
        indexed_strata[key].append((index, record))

    exact_quotas = {
        key: effective_size * len(group) / max(1, source_count)
        for key, group in indexed_strata.items()
    }
    quotas = {
        key: min(len(indexed_strata[key]), int(exact_quotas[key]))
        for key in indexed_strata
    }
    remaining = effective_size - sum(quotas.values())
    remainder_order = sorted(
        indexed_strata,
        key=lambda key: (
            -(exact_quotas[key] - int(exact_quotas[key])),
            -len(indexed_strata[key]),
            key,
        ),
    )
    while remaining > 0:
        changed = False
        for key in remainder_order:
            if remaining <= 0:
                break
            if quotas[key] >= len(indexed_strata[key]):
                continue
            quotas[key] += 1
            remaining -= 1
            changed = True
        if not changed:
            break

    rng = random.Random(seed)
    selected: list[tuple[int, dict[str, Any]]] = []
    for key in sorted(indexed_strata):
        ordered_group = list(indexed_strata[key])
        rng.shuffle(ordered_group)
        selected.extend(ordered_group[: quotas[key]])
    selected.sort(key=lambda item: item[0])
    sampled_records = [record for _, record in selected]

    source_strata = {
        _sampling_stratum_name(key): len(indexed_strata[key])
        for key in sorted(indexed_strata)
    }
    selected_strata = {
        _sampling_stratum_name(key): quotas[key]
        for key in sorted(indexed_strata)
    }
    metadata = {
        "method": "proportional_stratified_without_replacement",
        "stratify_by": ["task_key", "truth_value"],
        "seed": seed,
        "requested_size": sample_size,
        "source_usable_records": source_count,
        "selected_records": len(sampled_records),
        "source_strata_counts": source_strata,
        "selected_strata_counts": selected_strata,
        "selected_case_ids": [str(record.get("case_id") or "") for record in sampled_records],
    }
    return sampled_records, metadata


def class_balanced_sample_case_records(
    case_records: list[dict[str, Any]],
    samples_per_class: int,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    def stratum_key(record: dict[str, Any]) -> tuple[str, str]:
        return (
            str(record.get("task_key") or ""),
            str(record.get("truth_value") or ""),
        )

    sampled_records = balanced_sample_without_replacement(
        items=case_records,
        samples_per_class=samples_per_class,
        seed=seed,
        class_key=stratum_key,
    )
    source_counts = Counter(stratum_key(record) for record in case_records)
    selected_counts = Counter(stratum_key(record) for record in sampled_records)
    metadata = {
        "method": "class_balanced_stratified_without_replacement",
        "stratify_by": ["task_key", "truth_value"],
        "seed": seed,
        "samples_per_class": samples_per_class,
        "requested_size": samples_per_class * len(source_counts),
        "source_usable_records": len(case_records),
        "selected_records": len(sampled_records),
        "source_strata_counts": {
            _sampling_stratum_name(key): source_counts[key]
            for key in sorted(source_counts)
        },
        "selected_strata_counts": {
            _sampling_stratum_name(key): selected_counts[key]
            for key in sorted(selected_counts)
        },
        "selected_case_ids": [str(record.get("case_id") or "") for record in sampled_records],
    }
    return sampled_records, metadata


def _sampling_stratum_name(key: tuple[str, str]) -> str:
    task_key, truth_value = key
    return f"{task_key}::{truth_value}"


def build_training_evidence_summary(
    case_records: list[dict[str, Any]],
    predictions_path: Path,
    max_features: int,
    max_rule_features: int,
    max_case_examples: int,
    evidence_mode: str = "full",
    subsample_stability_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    total = len(case_records)
    correct_count = sum(1 for record in case_records if record.get("correct"))
    task_key_counts = Counter(str(record.get("task_key") or "") for record in case_records)
    task_key = task_key_counts.most_common(1)[0][0] if task_key_counts else ""
    raw_task = first_nonempty(record.get("task") for record in case_records)
    truth_counts = Counter(str(record.get("truth_value") or "") for record in case_records)
    prediction_counts = Counter(str(record.get("prediction_value") or "") for record in case_records)
    truth_counts.pop("", None)
    prediction_counts.pop("", None)
    class_values = sorted(truth_counts, key=natural_sort_key)

    confusion: dict[str, dict[str, int]] = {}
    for record in case_records:
        truth = str(record.get("truth_value") or "")
        pred = str(record.get("prediction_value") or "")
        confusion.setdefault(truth, {})
        confusion[truth][pred] = confusion[truth].get(pred, 0) + 1

    signature_catalog_analysis = summarize_case_signature_catalogs(case_records)
    active_signatures = dominant_active_signatures(case_records, signature_catalog_analysis)
    signature_roles = infer_signature_roles(active_signatures)
    analysis_records = catalog_consistent_feature_records(
        case_records,
        signature_catalog_analysis,
    )
    topology_confound_analysis = summarize_topology_confounding(analysis_records)
    confounded_features = {
        str(item.get("feature") or "")
        for item in topology_confound_analysis.get("potential_tissue_extent_confounds", [])
    }
    feature_summary = summarize_features(
        analysis_records,
        max_features=max_features,
        max_rule_features=max_rule_features,
        class_values=class_values,
        signature_roles=signature_roles,
        confounded_features=confounded_features,
        active_signatures=active_signatures,
        numeric_catalog_stable=bool(signature_catalog_analysis.get("stable_for_numeric_calibration")),
        subsample_stability_config=subsample_stability_config,
    )
    feature_summary["signature_scale_analysis"] = summarize_signature_scales(
        analysis_records,
        active_signatures,
    )
    feature_summary["topology_confound_analysis"] = topology_confound_analysis
    feature_summary["joint_panel_validation"] = cross_validated_joint_panel(
        analysis_records,
        class_values,
        excluded_features=confounded_features,
        max_features=MAX_JOINT_PANEL_FEATURES,
    )
    examples = select_case_examples(case_records, max_case_examples=max_case_examples)
    class_performance = summarize_class_performance(case_records, class_values)
    dominant_confusions = summarize_dominant_confusions(confusion)
    task_semantics = build_task_semantics(raw_task, task_key, class_values)

    expression_sources = {record.get("spatial_expression_source", "predicted") for record in case_records}
    if "measured" in expression_sources and len(expression_sources) != 1:
        raise ValueError("Measured and predicted expression cannot share one policy calibration summary")
    expression_source = "measured" if expression_sources == {"measured"} else "predicted"
    available_modalities, unavailable_modalities = evidence_modalities(evidence_mode, expression_source)
    output = {
        "schema_version": 2,
        "source_predictions": str(predictions_path),
        "task_key": task_key,
        "task": task_semantics.get("description") or task_key,
        "task_semantics": task_semantics,
        "class_values": class_values,
        "records": total,
        "correct": correct_count,
        "accuracy": round(correct_count / total, 6) if total else None,
        "label_value_counts": dict(sorted(truth_counts.items())),
        "prediction_value_counts": dict(sorted(prediction_counts.items())),
        "confusion_by_truth_value": confusion,
        "class_performance": class_performance,
        "dominant_confusions": dominant_confusions,
        "active_signatures": active_signatures,
        "signature_catalog_analysis": signature_catalog_analysis,
        "signature_roles": signature_roles,
        "evidence_mode": evidence_mode,
        "available_evidence_modalities": available_modalities,
        "unavailable_evidence_modalities": unavailable_modalities,
        "feature_analysis": feature_summary,
        "case_examples": examples,
        "notes": [
            "This summary is computed only from the supplied training predictions and intermediate outputs.",
            "Per-case option letters and option mappings were removed before policy learning; only option text/class values may appear in learned rules.",
            "Cross-validated univariate rules are calibration clues, not standalone classifiers; correlated statistics from one signature must not be counted as independent evidence.",
            "Joint-panel validation reselects and robustly scales features inside each fold; it is evidence for incremental policy design, not an inference-time classifier or external validation.",
            "Raw values from different Signatures are on different proxy scales and must never be ranked against one another without within-Signature cohort normalization.",
            "Morphology.* features are aggregate frequencies of model-generated ROI caption concepts; they exclude retrieval-query wording and remain weaker than direct image review.",
            "wsi.* statistics summarize all analyzed tissue patches; they are not tumor-restricted or QC-filtered unless an explicit restricted summary field says so.",
            "wsi.*.topology_* and spatial_pair.* features describe relative within-slide hotspot geometry. Their ranked hotspot fraction is intentionally fixed and is not evidence of absolute expression abundance.",
            "Topology features strongly associated with total analyzed patch count are marked as potential tissue-extent confounds and are excluded from executable threshold and joint-panel selection.",
            "Repeated class-balanced subsampling tests direction and threshold transfer to disjoint within-round holdouts; failed signals remain auditable but cannot become executable rules.",
            "Repeated subsampling is internal validation only and cannot detect an association that is uniformly spurious throughout the entire training cohort.",
        ],
    }
    if expression_source == "measured":
        output["spatial_expression_source"] = "measured"
        output["measured_expression"] = {
            "normalization": "log1p(count / all-gene spot library size * 10000)",
            "capture_diameter_um": 100, "array_pitch_um": 200,
            "coverage": "registered measured spots only; missing coverage is not zero",
            "interpretation": "Measured RNA expression, not IHC/ISH or a clinical receptor assay. No STPath prediction thresholds."}
        patients = {record["patient_id"] for record in case_records if record.get("patient_id")}
        output["patient_count"] = len(patients)
        output["notes"].append(
            "Several tissue sections can come from one patient. Section counts are not independent patient counts. "
            "Internal section-level probes do not establish patient-level generalization.")
    return output


def evidence_modalities(evidence_mode: str, expression_source: str = "predicted") -> tuple[list[str], list[str]]:
    mode = str(evidence_mode or "full").strip().lower()
    direct_assays = "Direct IHC, ISH, protein staining, molecular assay, or clinical biomarker result at inference time"
    morphology = "H&E whole-slide morphology, PathoCLIP retrieval, and Patho-R1 ROI captions"
    st_evidence = (
        "STPath-predicted gene-expression proxies, whole-slide Signature distributions, label-free hotspot topology, "
        "spatial colocalization, and ROI Signature values"
    )
    if expression_source == "measured":
        direct_assays = "Direct IHC, ISH, protein staining, clinical receptor assay, or other unprovided molecular test"
        st_evidence = (
            "Experimentally measured spatial RNA expression normalized as log1p(CP10000), "
            "whole-slide measured-spot Signature distributions, array-grid hotspot topology, "
            "spatial colocalization, and measured ROI Signature values; no expression outside registered spots"
        )
    if mode == "morphology_only":
        return [morphology], [st_evidence, direct_assays]
    if mode == "st_only":
        return [st_evidence], [morphology, direct_assays]
    return [morphology, st_evidence], [direct_assays]


def build_multi_round_analysis(
    prediction_rounds: list[dict[str, Any]],
    representative_records: list[dict[str, Any]],
    max_features: int,
    max_case_examples: int,
    subsample_stability_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    class_values = sorted(
        {
            str(record.get("truth_value") or "")
            for record in representative_records
            if str(record.get("truth_value") or "")
        },
        key=natural_sort_key,
    )
    round_performance = [
        summarize_prediction_round(round_data, class_values)
        for round_data in prediction_rounds
    ]
    by_round = [
        {case_record_key(record): record for record in round_data["records"]}
        for round_data in prediction_rounds
    ]
    all_keys = sorted(
        {key for round_records in by_round for key in round_records},
        key=lambda key: tuple(natural_sort_key(value) for value in key),
    )
    common_keys = set(all_keys)
    for round_records in by_round:
        common_keys &= set(round_records)

    consecutive_transitions = []
    for index in range(1, len(prediction_rounds)):
        previous = by_round[index - 1]
        current = by_round[index]
        paired_keys = sorted(
            set(previous) & set(current),
            key=lambda key: tuple(natural_sort_key(value) for value in key),
        )
        transition_counts: Counter[tuple[str, str]] = Counter()
        improved = 0
        regressed = 0
        remained_correct = 0
        remained_wrong = 0
        class_outcomes: dict[str, Counter[str]] = defaultdict(Counter)
        for key in paired_keys:
            before = previous[key]
            after = current[key]
            transition_counts[
                (
                    str(before.get("prediction_value") or ""),
                    str(after.get("prediction_value") or ""),
                )
            ] += 1
            before_correct = bool(before.get("correct"))
            after_correct = bool(after.get("correct"))
            truth_value = str(after.get("truth_value") or before.get("truth_value") or "")
            class_outcomes[truth_value]["paired_cases"] += 1
            class_outcomes[truth_value]["from_correct"] += int(before_correct)
            class_outcomes[truth_value]["to_correct"] += int(after_correct)
            if not before_correct and after_correct:
                improved += 1
                class_outcomes[truth_value]["improved"] += 1
            elif before_correct and not after_correct:
                regressed += 1
                class_outcomes[truth_value]["regressed"] += 1
            elif before_correct:
                remained_correct += 1
                class_outcomes[truth_value]["remained_correct"] += 1
            else:
                remained_wrong += 1
                class_outcomes[truth_value]["remained_wrong"] += 1
        consecutive_transitions.append(
            {
                "from_round": prediction_rounds[index - 1]["round_id"],
                "to_round": prediction_rounds[index]["round_id"],
                "paired_cases": len(paired_keys),
                "from_accuracy_on_paired": round(
                    sum(bool(previous[key].get("correct")) for key in paired_keys) / len(paired_keys), 6
                )
                if paired_keys
                else None,
                "to_accuracy_on_paired": round(
                    sum(bool(current[key].get("correct")) for key in paired_keys) / len(paired_keys), 6
                )
                if paired_keys
                else None,
                "improved": improved,
                "regressed": regressed,
                "net_correct_change": improved - regressed,
                "remained_correct": remained_correct,
                "remained_wrong": remained_wrong,
                "class_outcomes": {
                    truth_value: {
                        "paired_cases": int(stats["paired_cases"]),
                        "from_accuracy": round(
                            stats["from_correct"] / max(1, stats["paired_cases"]), 6
                        ),
                        "to_accuracy": round(
                            stats["to_correct"] / max(1, stats["paired_cases"]), 6
                        ),
                        "improved": int(stats["improved"]),
                        "regressed": int(stats["regressed"]),
                        "net_correct_change": int(stats["improved"] - stats["regressed"]),
                        "remained_correct": int(stats["remained_correct"]),
                        "remained_wrong": int(stats["remained_wrong"]),
                    }
                    for truth_value, stats in sorted(
                        class_outcomes.items(), key=lambda item: natural_sort_key(item[0])
                    )
                },
                "prediction_value_transitions": [
                    {"from": source, "to": target, "count": count}
                    for (source, target), count in sorted(
                        transition_counts.items(),
                        key=lambda item: (-item[1], natural_sort_key(item[0][0]), natural_sort_key(item[0][1])),
                    )
                ],
            }
        )

    trajectory_counts: Counter[str] = Counter()
    persistent_confusions: Counter[tuple[str, str]] = Counter()
    same_wrong_prediction: Counter[tuple[str, str]] = Counter()
    trajectory_examples = []
    representative_by_key = {
        case_record_key(record): record for record in representative_records
    }
    for key in all_keys:
        history = [round_records[key] for round_records in by_round if key in round_records]
        flags = [bool(record.get("correct")) for record in history]
        if len(history) == 1:
            outcome = "single_round_only"
        elif all(flags):
            outcome = "consistently_correct"
        elif not any(flags):
            outcome = "consistently_wrong"
        elif not flags[0] and flags[-1]:
            outcome = "improved_to_latest"
        elif flags[0] and not flags[-1]:
            outcome = "regressed_in_latest"
        else:
            outcome = "unstable_no_net_change"
        trajectory_counts[outcome] += 1
        compact_history = [
            {
                "round_id": str(record.get("round_id") or ""),
                "prediction_value": str(record.get("prediction_value") or ""),
                "correct": bool(record.get("correct")),
            }
            for record in history
        ]
        representative = representative_by_key.get(key)
        if representative is not None and len(history) > 1:
            representative["multi_round_outcome"] = outcome
            representative["prediction_history"] = compact_history

        if len(history) >= 2 and not any(flags):
            truth = str(history[-1].get("truth_value") or "")
            latest_prediction = str(history[-1].get("prediction_value") or "")
            persistent_confusions[(truth, latest_prediction)] += 1
            predictions = {str(record.get("prediction_value") or "") for record in history}
            if len(predictions) == 1:
                same_wrong_prediction[(truth, latest_prediction)] += 1

        if len(history) >= 2 and outcome not in {"consistently_correct"}:
            trajectory_examples.append(
                {
                    "case_id": str(history[-1].get("case_id") or ""),
                    "slide": str(history[-1].get("slide") or ""),
                    "truth_value": str(history[-1].get("truth_value") or ""),
                    "outcome": outcome,
                    "history": compact_history,
                }
            )

    outcome_priority = {
        "regressed_in_latest": 0,
        "consistently_wrong": 1,
        "unstable_no_net_change": 2,
        "improved_to_latest": 3,
        "single_round_only": 4,
    }
    trajectory_examples.sort(
        key=lambda item: (
            outcome_priority.get(str(item.get("outcome")), 9),
            natural_sort_key(item.get("truth_value")),
            natural_sort_key(item.get("case_id")),
        )
    )

    catalog_analysis, signature_aliases = summarize_signature_catalogs(prediction_rounds)
    feature_stability = summarize_cross_round_feature_stability(
        prediction_rounds=prediction_rounds,
        class_values=class_values,
        signature_aliases=signature_aliases,
        max_features=max_features,
    )
    round_signal_evidence = summarize_round_signal_evidence(
        prediction_rounds=prediction_rounds,
        class_values=class_values,
        max_features=max_features,
        subsample_stability_config=subsample_stability_config,
    )
    policy_history = summarize_round_policy_history(
        prediction_rounds=prediction_rounds,
        consecutive_transitions=consecutive_transitions,
        class_values=class_values,
    )
    return {
        "round_count": len(prediction_rounds),
        "round_order": "chronological_oldest_to_newest",
        "total_round_observations": sum(len(round_data["records"]) for round_data in prediction_rounds),
        "unique_case_count": len(all_keys),
        "cases_present_in_all_rounds": len(common_keys),
        "representative_record_policy": "latest available record per unique case",
        "round_performance": round_performance,
        "consecutive_round_transitions": consecutive_transitions,
        "trajectory_counts": dict(sorted(trajectory_counts.items())),
        "persistent_confusions": [
            {
                "truth_value": truth,
                "latest_prediction_value": prediction,
                "unique_cases_wrong_in_every_observed_round": count,
                "same_wrong_prediction_every_round": same_wrong_prediction.get((truth, prediction), 0),
            }
            for (truth, prediction), count in sorted(
                persistent_confusions.items(),
                key=lambda item: (-item[1], natural_sort_key(item[0][0]), natural_sort_key(item[0][1])),
            )
        ],
        "trajectory_examples": trajectory_examples[: max(1, max_case_examples)],
        "signature_catalog_consistency": catalog_analysis,
        "cross_round_feature_stability": feature_stability,
        "round_signal_evidence": round_signal_evidence,
        "policy_history": policy_history,
        "interpretation_notes": [
            "Round observations from the same case are paired repeated decisions, not independent biological samples.",
            "Top-level feature calibration is computed once per unique case from its latest available record.",
            "Cross-round feature stability measures reproducibility of association direction separately within each round; it does not pool repeated cases to inflate support.",
            "Persistent errors and regressions deserve more weight than one-off prediction flips; improvements should not be retained when they produce larger regressions elsewhere.",
            "Policy-to-outcome comparisons are paired temporal associations, not causal estimates, because LLM sampling, runtime conditions, signatures, and other configuration changes may also differ between rounds.",
        ],
    }


def summarize_round_signal_evidence(
    prediction_rounds: list[dict[str, Any]],
    class_values: list[str],
    max_features: int,
    subsample_stability_config: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    output = []
    for round_data in prediction_rounds:
        records = round_data["records"]
        catalog_analysis = summarize_case_signature_catalogs(records)
        active_signatures = dominant_active_signatures(records, catalog_analysis)
        signature_roles = infer_signature_roles(active_signatures)
        analysis_records = catalog_consistent_feature_records(records, catalog_analysis)
        confounding = summarize_topology_confounding(analysis_records)
        confounded_features = {
            str(item.get("feature") or "")
            for item in confounding.get("potential_tissue_extent_confounds", [])
        }
        feature_summary = summarize_features(
            analysis_records,
            max_features=min(16, max(1, max_features)),
            max_rule_features=min(16, max(1, max_features)),
            class_values=class_values,
            signature_roles=signature_roles,
            confounded_features=confounded_features,
            active_signatures=active_signatures,
            numeric_catalog_stable=bool(catalog_analysis.get("stable_for_numeric_calibration")),
            subsample_stability_config=subsample_stability_config,
        )
        output.append(
            {
                "round_id": round_data["round_id"],
                "records": len(records),
                "active_signatures": active_signatures,
                "signature_catalog_analysis": compact_signature_catalog_analysis(catalog_analysis),
                "top_label_separating_features": feature_summary.get("top_label_separating_features", []),
                "cross_validated_class_rules": feature_summary.get("cross_validated_class_rules", {}),
                "signal_transfer": feature_summary.get("signal_transfer", {}),
                "joint_panel_validation": cross_validated_joint_panel(
                    analysis_records,
                    class_values,
                    excluded_features=confounded_features,
                    max_features=MAX_JOINT_PANEL_FEATURES,
                ),
                "topology_confound_analysis": confounding,
            }
        )
    return output


def summarize_prediction_round(
    round_data: dict[str, Any],
    class_values: list[str],
) -> dict[str, Any]:
    records = round_data["records"]
    truth_counts = Counter(str(record.get("truth_value") or "") for record in records)
    prediction_counts = Counter(str(record.get("prediction_value") or "") for record in records)
    truth_counts.pop("", None)
    prediction_counts.pop("", None)
    confusion: dict[str, dict[str, int]] = {}
    for record in records:
        truth = str(record.get("truth_value") or "")
        prediction = str(record.get("prediction_value") or "")
        confusion.setdefault(truth, {})
        confusion[truth][prediction] = confusion[truth].get(prediction, 0) + 1
    correct = sum(bool(record.get("correct")) for record in records)
    majority = max(truth_counts.values(), default=0)
    return {
        "round_id": round_data["round_id"],
        "round_name": round_data["round_name"],
        "source_predictions": str(round_data["predictions_path"]),
        "records": len(records),
        "duplicate_rows_dropped": int(round_data.get("duplicate_rows_dropped") or 0),
        "correct": correct,
        "accuracy": round(correct / len(records), 6) if records else None,
        "majority_class_baseline": round(majority / len(records), 6) if records else None,
        "label_value_counts": dict(sorted(truth_counts.items())),
        "prediction_value_counts": dict(sorted(prediction_counts.items())),
        "confusion_by_truth_value": confusion,
        "class_performance": summarize_class_performance(records, class_values),
    }


def summarize_round_policy_history(
    prediction_rounds: list[dict[str, Any]],
    consecutive_transitions: list[dict[str, Any]],
    class_values: list[str],
) -> dict[str, Any]:
    transition_outcomes = {
        (str(item.get("from_round") or ""), str(item.get("to_round") or "")): item
        for item in consecutive_transitions
        if isinstance(item, dict)
    }
    snapshots: dict[str, dict[str, Any]] = {}
    round_metadata = []
    missing_rounds = []
    for round_data in prediction_rounds:
        round_id = str(round_data.get("round_id") or "")
        raw_snapshot = round_data.get("policy_snapshot")
        raw_snapshot = raw_snapshot if isinstance(raw_snapshot, dict) else {}
        raw_fields = raw_snapshot.get("policy_fields")
        raw_fields = raw_fields if isinstance(raw_fields, dict) else {}
        policy_fields = compact_policy_fields(raw_fields, class_values=class_values)
        available = bool(raw_snapshot.get("available")) and bool(policy_fields)
        learned_metadata = raw_snapshot.get("learned_metadata")
        learned_metadata = learned_metadata if isinstance(learned_metadata, dict) else {}
        learned_summary = sanitize_policy_text(
            short_text(learned_metadata.get("summary"), 1200), class_values
        )
        limitations = [
            sanitize_policy_text(short_text(item, 500), class_values)
            for item in list_of_strings(learned_metadata.get("limitations"))[:6]
        ]
        fingerprint = policy_fields_fingerprint(policy_fields) if available else None
        snapshot = {
            "round_id": round_id,
            "round_name": str(round_data.get("round_name") or round_id),
            "policy_path": str(round_data.get("policy_path") or "") or None,
            "available": available,
            "policy_kind": str(raw_snapshot.get("policy_kind") or "unknown") if available else None,
            "policy_fingerprint": fingerprint,
            "policy_fields": policy_fields,
            "learned_metadata": {
                "source": short_text(learned_metadata.get("source"), 120),
                "generated_at": short_text(learned_metadata.get("generated_at"), 80),
                "records": learned_metadata.get("records"),
                "unique_case_records": learned_metadata.get("unique_case_records"),
                "round_count": learned_metadata.get("round_count"),
                "accuracy": learned_metadata.get("accuracy"),
                "summary": learned_summary,
                "limitations": [item for item in limitations if item],
            }
            if learned_metadata
            else {},
            "reason": str(raw_snapshot.get("reason") or "") if not available else "",
        }
        snapshots[round_id] = snapshot
        if not available:
            missing_rounds.append(round_id)
        round_metadata.append(
            {
                key: value
                for key, value in snapshot.items()
                if key != "policy_fields" and (key != "reason" or value)
            }
            | {
                "policy_field_item_counts": {
                    field: len(items) for field, items in policy_fields.items()
                }
            }
        )

    available_snapshots = [
        snapshots[str(round_data.get("round_id") or "")]
        for round_data in prediction_rounds
        if snapshots[str(round_data.get("round_id") or "")]["available"]
    ]
    policy_transitions = []
    for index in range(1, len(prediction_rounds)):
        from_round = str(prediction_rounds[index - 1].get("round_id") or "")
        to_round = str(prediction_rounds[index].get("round_id") or "")
        before = snapshots[from_round]
        after = snapshots[to_round]
        outcome = transition_outcomes.get((from_round, to_round), {})
        transition = {
            "from_round": from_round,
            "to_round": to_round,
            "from_policy_available": bool(before.get("available")),
            "to_policy_available": bool(after.get("available")),
            "policy_changed": None,
            "changed_fields": [],
            "field_changes": {},
            "paired_outcome": compact_transition_outcome(outcome),
        }
        if before.get("available") and after.get("available"):
            field_changes = diff_policy_fields(
                before.get("policy_fields", {}),
                after.get("policy_fields", {}),
            )
            transition.update(
                {
                    "from_policy_fingerprint": before.get("policy_fingerprint"),
                    "to_policy_fingerprint": after.get("policy_fingerprint"),
                    "policy_changed": before.get("policy_fingerprint")
                    != after.get("policy_fingerprint"),
                    "changed_fields": list(field_changes),
                    "field_changes": field_changes,
                }
            )
        else:
            transition["comparison_limitation"] = (
                "Policy change cannot be reconstructed because one or both per-round policy snapshots are missing."
            )
        policy_transitions.append(transition)

    distinct_fingerprints = {
        str(snapshot.get("policy_fingerprint"))
        for snapshot in available_snapshots
        if snapshot.get("policy_fingerprint")
    }
    comparable_transitions = [
        item for item in policy_transitions if item.get("policy_changed") is not None
    ]
    changed_transitions = [item for item in comparable_transitions if item.get("policy_changed")]
    baseline_snapshot = available_snapshots[0] if available_snapshots else None
    return {
        "method": (
            "Per-round policy snapshots are reconstructed from explicitly supplied YAML files or the "
            "run_config.yaml beside each predictions.csv. The first available snapshot is the baseline; "
            "ordered added/removed rules reconstruct each subsequent policy."
        ),
        "policy_rounds_available": len(available_snapshots),
        "policy_rounds_missing": missing_rounds,
        "distinct_policy_count": len(distinct_fingerprints),
        "comparable_transition_count": len(comparable_transitions),
        "changed_policy_transition_count": len(changed_transitions),
        "rounds": round_metadata,
        "baseline_policy_snapshot": {
            "round_id": baseline_snapshot.get("round_id"),
            "policy_fingerprint": baseline_snapshot.get("policy_fingerprint"),
            "policy_fields": baseline_snapshot.get("policy_fields"),
        }
        if baseline_snapshot
        else None,
        "policy_transitions": policy_transitions,
        "interpretation_notes": [
            "A snapshot attached to a round is the policy used to generate that round's predictions; its learned_metadata can describe the earlier results from which that policy was learned.",
            "Compare a policy change with paired outcomes from the same cases; do not count repeated cases as independent samples.",
            "Weight a transition by paired-case count and class coverage; an incomplete later round cannot establish a general policy improvement or regression.",
            "Retain rules that explain reproducible recoveries without larger regressions, and revise or remove rules associated with net harm or class-specific collapse.",
            "These are temporal associations rather than causal estimates because signatures, prompts, model sampling, software, or runtime conditions may also differ between rounds.",
            "The next policy should synthesize supported rules and safeguards instead of concatenating every historical policy bullet.",
        ],
    }


def compact_transition_outcome(outcome: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(outcome, dict):
        return {}
    return {
        key: outcome.get(key)
        for key in (
            "paired_cases",
            "from_accuracy_on_paired",
            "to_accuracy_on_paired",
            "improved",
            "regressed",
            "net_correct_change",
            "remained_correct",
            "remained_wrong",
            "class_outcomes",
            "prediction_value_transitions",
        )
        if key in outcome
    }


def diff_policy_fields(
    before: dict[str, list[str]],
    after: dict[str, list[str]],
) -> dict[str, dict[str, Any]]:
    changes: dict[str, dict[str, Any]] = {}
    for field in POLICY_FIELDS:
        before_items = list_of_strings(before.get(field))
        after_items = list_of_strings(after.get(field))
        if before_items == after_items:
            continue
        before_set = set(before_items)
        after_set = set(after_items)
        added = [item for item in after_items if item not in before_set]
        removed = [item for item in before_items if item not in after_set]
        changes[field] = {
            "added": added,
            "removed": removed,
            "order_changed_only": not added and not removed,
            "before_item_count": len(before_items),
            "after_item_count": len(after_items),
        }
    return changes


def active_signatures_for_record(record: dict[str, Any]) -> dict[str, Any]:
    summary = record.get("wsi_signature_summary")
    if isinstance(summary, dict) and isinstance(summary.get("active_signatures"), dict):
        return summary["active_signatures"]
    return {}


def normalize_signature_catalog(catalog: dict[str, Any]) -> dict[str, dict[str, Any]]:
    normalized = {}
    for name, specification in sorted(catalog.items()):
        if not isinstance(specification, dict):
            continue
        normalized[str(name)] = {
            "genes": sorted({str(gene) for gene in specification.get("genes", []) if str(gene)}),
            "aggregation": str(specification.get("aggregation") or "mean"),
        }
    return normalized


def record_signature_catalog_fingerprint(record: dict[str, Any]) -> str | None:
    return signature_catalog_fingerprint(
        normalize_signature_catalog(active_signatures_for_record(record))
    )


def summarize_case_signature_catalogs(case_records: list[dict[str, Any]]) -> dict[str, Any]:
    groups: dict[str, dict[str, Any]] = {}
    definition_variants: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    missing = 0
    for record in case_records:
        normalized = normalize_signature_catalog(active_signatures_for_record(record))
        fingerprint = signature_catalog_fingerprint(normalized)
        if not fingerprint:
            missing += 1
            continue
        group = groups.setdefault(
            fingerprint,
            {
                "fingerprint": fingerprint,
                "record_count": 0,
                "catalog": normalized,
                "example_case_ids": [],
            },
        )
        group["record_count"] += 1
        if len(group["example_case_ids"]) < 5:
            group["example_case_ids"].append(str(record.get("case_id") or ""))
        for name, specification in normalized.items():
            key = json.dumps(specification, sort_keys=True, separators=(",", ":"))
            definition_variants[name][key] = specification

    ordered_groups = sorted(
        groups.values(),
        key=lambda item: (-int(item["record_count"]), str(item["fingerprint"])),
    )
    dominant = ordered_groups[0] if ordered_groups else None
    catalogued = sum(int(group["record_count"]) for group in ordered_groups)
    dominant_count = int(dominant["record_count"]) if dominant else 0
    dominant_fraction_all = dominant_count / max(1, len(case_records))
    dominant_fraction_catalogued = dominant_count / max(1, catalogued)
    unstable_names = sorted(
        name for name, variants in definition_variants.items() if len(variants) > 1
    )
    stable_for_numeric = bool(dominant) and dominant_fraction_all >= DOMINANT_SIGNATURE_CATALOG_FRACTION
    return {
        "method": "group records by exact gene membership and aggregation",
        "records": len(case_records),
        "records_with_catalog": catalogued,
        "records_without_catalog": missing,
        "distinct_catalog_count": len(ordered_groups),
        "catalog_consistent_within_source": len(ordered_groups) == 1 and missing == 0,
        "dominant_fingerprint": dominant.get("fingerprint") if dominant else None,
        "dominant_record_count": dominant_count,
        "dominant_fraction_of_all_records": round(dominant_fraction_all, 4),
        "dominant_fraction_of_catalogued_records": round(dominant_fraction_catalogued, 4),
        "dominant_signature_names": sorted(dominant.get("catalog", {})) if dominant else [],
        "dominant_catalog": dominant.get("catalog", {}) if dominant else {},
        "unstable_definition_names": unstable_names,
        "stable_for_numeric_calibration": stable_for_numeric,
        "stable_for_runtime_freeze": stable_for_numeric,
        "catalog_groups": ordered_groups[:8],
        "policy": (
            "Calibrate numeric rules only on records using the dominant exact catalog and freeze that catalog "
            "for runtime transfer. Treat minority or changed catalogs qualitatively."
            if stable_for_numeric
            else "No catalog covers at least 80% of records; do not emit transferable numeric Signature rules."
        ),
    }


def dominant_active_signatures(
    case_records: list[dict[str, Any]],
    catalog_analysis: dict[str, Any] | None = None,
) -> dict[str, Any]:
    analysis = catalog_analysis or summarize_case_signature_catalogs(case_records)
    dominant_fingerprint = analysis.get("dominant_fingerprint")
    for record in case_records:
        if record_signature_catalog_fingerprint(record) == dominant_fingerprint:
            return copy.deepcopy(active_signatures_for_record(record))
    return first_active_signatures(case_records)


def catalog_consistent_feature_records(
    case_records: list[dict[str, Any]],
    catalog_analysis: dict[str, Any],
) -> list[dict[str, Any]]:
    dominant_fingerprint = catalog_analysis.get("dominant_fingerprint")
    stable = bool(catalog_analysis.get("stable_for_numeric_calibration"))
    output = []
    for record in case_records:
        copied = dict(record)
        features = record.get("features", {})
        if not isinstance(features, dict):
            copied["features"] = {}
        elif stable and record_signature_catalog_fingerprint(record) == dominant_fingerprint:
            copied["features"] = dict(features)
        else:
            copied["features"] = {
                name: value
                for name, value in features.items()
                if not is_catalog_dependent_feature(str(name))
            }
        output.append(copied)
    return output


def is_catalog_dependent_feature(feature_name: str) -> bool:
    return feature_name.startswith(("wsi.", "roi.", "derived.wsi.", "derived.roi.", "derived.selection.", "spatial_pair."))


def normalized_signature_catalog(case_records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    analysis = summarize_case_signature_catalogs(case_records)
    catalog = dominant_active_signatures(case_records, analysis)
    return normalize_signature_catalog(catalog)


def signature_catalog_fingerprint(catalog: dict[str, dict[str, Any]]) -> str | None:
    if not catalog:
        return None
    payload = json.dumps(catalog, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def signature_content_key(specification: dict[str, Any]) -> tuple[tuple[str, ...], str]:
    return (
        tuple(sorted(str(gene) for gene in specification.get("genes", []) if str(gene))),
        str(specification.get("aggregation") or "mean"),
    )


def summarize_signature_catalogs(
    prediction_rounds: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, dict[str, str]]]:
    within_round = [summarize_case_signature_catalogs(round_data["records"]) for round_data in prediction_rounds]
    catalogs = [
        analysis.get("dominant_catalog", {}) if isinstance(analysis, dict) else {}
        for analysis in within_round
    ]
    fingerprints = [signature_catalog_fingerprint(catalog) for catalog in catalogs]
    available_catalogs = [fingerprint for fingerprint in fingerprints if fingerprint]
    all_names = sorted({name for catalog in catalogs for name in catalog})
    common_exact_signatures = []
    changed_or_missing_signatures = []
    for name in all_names:
        specifications = [catalog.get(name) for catalog in catalogs]
        if all(specification is not None for specification in specifications) and all(
            specification == specifications[0] for specification in specifications[1:]
        ):
            common_exact_signatures.append(name)
        else:
            changed_or_missing_signatures.append(name)

    content_names_by_round: list[dict[tuple[tuple[str, ...], str], list[str]]] = []
    for catalog in catalogs:
        mapping: dict[tuple[tuple[str, ...], str], list[str]] = defaultdict(list)
        for name, specification in catalog.items():
            mapping[signature_content_key(specification)].append(name)
        content_names_by_round.append(mapping)

    signature_aliases: dict[str, dict[str, str]] = {
        round_data["round_id"]: {} for round_data in prediction_rounds
    }
    equivalent_name_changes = []
    all_content_keys = {
        content_key for mapping in content_names_by_round for content_key in mapping
    }
    for content_key in sorted(all_content_keys):
        names_per_round = [mapping.get(content_key, []) for mapping in content_names_by_round]
        if not all(len(names) == 1 for names in names_per_round):
            continue
        canonical_name = names_per_round[-1][0]
        unique_names = sorted({names[0] for names in names_per_round})
        for round_data, names in zip(prediction_rounds, names_per_round):
            signature_aliases[round_data["round_id"]][names[0]] = canonical_name
        if len(unique_names) > 1:
            equivalent_name_changes.append(
                {
                    "genes": list(content_key[0]),
                    "aggregation": content_key[1],
                    "canonical_latest_name": canonical_name,
                    "names_by_round": {
                        round_data["round_id"]: names[0]
                        for round_data, names in zip(prediction_rounds, names_per_round)
                    },
                }
            )

    near_equivalent = []
    for left_index, left_catalog in enumerate(catalogs):
        for right_index in range(left_index + 1, len(catalogs)):
            right_catalog = catalogs[right_index]
            for left_name, left_specification in left_catalog.items():
                left_genes = set(left_specification.get("genes", []))
                if not left_genes:
                    continue
                for right_name, right_specification in right_catalog.items():
                    right_genes = set(right_specification.get("genes", []))
                    union = left_genes | right_genes
                    if not union:
                        continue
                    jaccard = len(left_genes & right_genes) / len(union)
                    exact = signature_content_key(left_specification) == signature_content_key(right_specification)
                    if exact or jaccard < 0.6:
                        continue
                    near_equivalent.append(
                        {
                            "left_round": prediction_rounds[left_index]["round_id"],
                            "left_signature": left_name,
                            "right_round": prediction_rounds[right_index]["round_id"],
                            "right_signature": right_name,
                            "gene_jaccard": round(jaccard, 4),
                            "shared_genes": sorted(left_genes & right_genes),
                            "numeric_threshold_transfer_allowed": False,
                        }
                    )
    near_equivalent.sort(key=lambda item: item["gene_jaccard"], reverse=True)

    summary = {
        "catalog_available_rounds": len(available_catalogs),
        "catalog_consistent_across_rounds": bool(catalogs)
        and len(available_catalogs) == len(catalogs)
        and len(set(available_catalogs)) == 1
        and all(bool(analysis.get("stable_for_numeric_calibration")) for analysis in within_round),
        "round_catalogs": [
            {
                "round_id": round_data["round_id"],
                "fingerprint": fingerprint,
                "signature_names": sorted(catalog),
                "within_round_distinct_catalog_count": analysis.get("distinct_catalog_count"),
                "dominant_record_count": analysis.get("dominant_record_count"),
                "dominant_fraction_of_all_records": analysis.get("dominant_fraction_of_all_records"),
                "stable_for_numeric_calibration": analysis.get("stable_for_numeric_calibration"),
            }
            for round_data, catalog, fingerprint, analysis in zip(
                prediction_rounds, catalogs, fingerprints, within_round
            )
        ],
        "within_round_catalog_analysis": {
            round_data["round_id"]: analysis
            for round_data, analysis in zip(prediction_rounds, within_round)
        },
        "common_exact_signatures": common_exact_signatures,
        "changed_or_missing_signatures": changed_or_missing_signatures,
        "equivalent_gene_set_name_changes": equivalent_name_changes,
        "near_equivalent_gene_sets_qualitative_only": near_equivalent[:24],
    }
    return summary, signature_aliases


def canonicalize_cross_round_feature_name(
    feature_name: str,
    signature_aliases: dict[str, str],
) -> str:
    parts = str(feature_name).split(".")
    signature_index = None
    if len(parts) >= 3 and parts[0] in {"wsi", "roi"}:
        signature_index = 1
    elif len(parts) >= 4 and parts[0] == "derived" and parts[1] in {"wsi", "roi", "selection"}:
        signature_index = 2
    if len(parts) >= 3 and parts[0] == "spatial_pair":
        pair_names = parts[1].split("__")
        parts[1] = "__".join(signature_aliases.get(name, name) for name in pair_names)
        return ".".join(parts)
    if signature_index is None:
        return str(feature_name)
    token = parts[signature_index]
    base_name = base_signature_name(token)
    canonical_name = signature_aliases.get(base_name)
    if not canonical_name:
        return str(feature_name)
    parts[signature_index] = canonical_name + token[len(base_name) :]
    return ".".join(parts)


def summarize_cross_round_feature_stability(
    prediction_rounds: list[dict[str, Any]],
    class_values: list[str],
    signature_aliases: dict[str, dict[str, str]],
    max_features: int,
) -> dict[str, Any]:
    canonical_rounds = []
    for round_data in prediction_rounds:
        aliases = signature_aliases.get(round_data["round_id"], {})
        within_round_catalog = summarize_case_signature_catalogs(round_data["records"])
        dominant_fingerprint = within_round_catalog.get("dominant_fingerprint")
        canonical_records = []
        for record in round_data["records"]:
            features = {}
            for name, value in record.get("features", {}).items():
                if not is_finite_number(value):
                    continue
                if is_catalog_dependent_feature(str(name)):
                    if record_signature_catalog_fingerprint(record) != dominant_fingerprint:
                        continue
                    signature_names = catalog_feature_signature_names(str(name))
                    if not signature_names or any(signature_name not in aliases for signature_name in signature_names):
                        continue
                canonical_name = canonicalize_cross_round_feature_name(str(name), aliases)
                features[canonical_name] = float(value)
            canonical_records.append(
                {
                    "truth_value": str(record.get("truth_value") or ""),
                    "features": features,
                }
            )
        canonical_rounds.append((round_data, canonical_records))

    feature_names = sorted(
        {
            feature_name
            for _, records in canonical_rounds
            for record in records
            for feature_name in record["features"]
        }
    )
    analyzed_classes = class_values[:1] if len(class_values) == 2 else class_values
    associations = []
    for feature_name in feature_names:
        for class_value in analyzed_classes:
            per_round = []
            for round_data, records in canonical_rounds:
                positive_values = [
                    record["features"][feature_name]
                    for record in records
                    if record["truth_value"] == class_value and feature_name in record["features"]
                ]
                negative_values = [
                    record["features"][feature_name]
                    for record in records
                    if record["truth_value"] != class_value and feature_name in record["features"]
                ]
                if len(positive_values) < 2 or len(negative_values) < 2:
                    continue
                signed_auc_strength = 2.0 * binary_auc(positive_values, negative_values) - 1.0
                per_round.append(
                    {
                        "round_id": round_data["round_id"],
                        "signed_auc_strength": round(signed_auc_strength, 4),
                        "auc_strength": round(abs(signed_auc_strength), 4),
                        "class_n": len(positive_values),
                        "other_n": len(negative_values),
                        "available_fraction": round(
                            (len(positive_values) + len(negative_values)) / max(1, len(records)), 4
                        ),
                    }
                )
            if len(per_round) < 2:
                continue
            nonzero_directions = [
                1 if item["signed_auc_strength"] > 0 else -1
                for item in per_round
                if abs(float(item["signed_auc_strength"])) >= 0.02
            ]
            if nonzero_directions:
                positive_direction = sum(direction > 0 for direction in nonzero_directions)
                negative_direction = sum(direction < 0 for direction in nonzero_directions)
                direction_consistency = max(positive_direction, negative_direction) / len(nonzero_directions)
                dominant_direction = "higher_in_class" if positive_direction >= negative_direction else "lower_in_class"
            else:
                direction_consistency = 0.0
                dominant_direction = "no_consistent_direction"
            strengths = [float(item["auc_strength"]) for item in per_round]
            round_coverage = len(per_round) / max(1, len(prediction_rounds))
            stability_score = round_coverage * direction_consistency * (
                0.6 * mean(strengths) + 0.4 * min(strengths)
            )
            associations.append(
                {
                    "feature": feature_name,
                    "class_value": class_value,
                    "direction": dominant_direction,
                    "rounds_available": len(per_round),
                    "round_coverage": round(round_coverage, 4),
                    "direction_consistency": round(direction_consistency, 4),
                    "mean_auc_strength": round(mean(strengths), 4),
                    "minimum_auc_strength": round(min(strengths), 4),
                    "stability_score": round(stability_score, 4),
                    "per_round": per_round,
                }
            )

    associations.sort(
        key=lambda item: (
            item["stability_score"],
            item["round_coverage"],
            item["direction_consistency"],
            item["mean_auc_strength"],
        ),
        reverse=True,
    )
    stable = [
        item
        for item in associations
        if item["round_coverage"] == 1.0 and item["direction_consistency"] >= 0.75
    ]
    unstable = [
        item
        for item in associations
        if item["direction_consistency"] < 1.0 and item["mean_auc_strength"] >= 0.1
    ]
    return {
        "method": "per-round one-vs-rest AUC direction without pooling repeated cases",
        "stable_feature_associations": stable[: max(1, max_features)],
        "unstable_or_direction_changing_associations": unstable[: min(12, max(1, max_features))],
        "associations_evaluated": len(associations),
    }


def catalog_feature_signature_names(feature_name: str) -> set[str]:
    parts = feature_name.split(".")
    if len(parts) >= 3 and parts[0] == "spatial_pair":
        return {base_signature_name(name) for name in parts[1].split("__") if name}
    signature_name = feature_signature_name(feature_name)
    return {signature_name} if signature_name else set()


def compact_multi_round_policy_metadata(multi_round_analysis: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(multi_round_analysis, dict):
        return {}
    feature_stability = multi_round_analysis.get("cross_round_feature_stability", {})
    return {
        "round_count": multi_round_analysis.get("round_count"),
        "total_round_observations": multi_round_analysis.get("total_round_observations"),
        "unique_case_count": multi_round_analysis.get("unique_case_count"),
        "cases_present_in_all_rounds": multi_round_analysis.get("cases_present_in_all_rounds"),
        "round_performance": multi_round_analysis.get("round_performance"),
        "consecutive_round_transitions": multi_round_analysis.get("consecutive_round_transitions"),
        "trajectory_counts": multi_round_analysis.get("trajectory_counts"),
        "persistent_confusions": multi_round_analysis.get("persistent_confusions"),
        "signature_catalog_consistency": multi_round_analysis.get("signature_catalog_consistency"),
        "policy_history": compact_policy_history_metadata(
            multi_round_analysis.get("policy_history", {})
        ),
        "stable_feature_associations": feature_stability.get("stable_feature_associations", [])[:20]
        if isinstance(feature_stability, dict)
        else [],
    }


def compact_policy_history_metadata(policy_history: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(policy_history, dict):
        return {}
    compact_transitions = []
    for transition in policy_history.get("policy_transitions", []):
        if not isinstance(transition, dict):
            continue
        changes = transition.get("field_changes")
        changes = changes if isinstance(changes, dict) else {}
        compact_transitions.append(
            {
                "from_round": transition.get("from_round"),
                "to_round": transition.get("to_round"),
                "policy_changed": transition.get("policy_changed"),
                "changed_fields": transition.get("changed_fields", []),
                "field_change_counts": {
                    field: {
                        "added": len(change.get("added", [])),
                        "removed": len(change.get("removed", [])),
                        "order_changed_only": bool(change.get("order_changed_only")),
                    }
                    for field, change in changes.items()
                    if isinstance(change, dict)
                },
                "paired_outcome": transition.get("paired_outcome", {}),
                "comparison_limitation": transition.get("comparison_limitation"),
            }
        )
    return {
        "method": policy_history.get("method"),
        "policy_rounds_available": policy_history.get("policy_rounds_available"),
        "policy_rounds_missing": policy_history.get("policy_rounds_missing"),
        "distinct_policy_count": policy_history.get("distinct_policy_count"),
        "comparable_transition_count": policy_history.get("comparable_transition_count"),
        "changed_policy_transition_count": policy_history.get("changed_policy_transition_count"),
        "rounds": policy_history.get("rounds", []),
        "policy_transitions": compact_transitions,
    }


def summarize_features(
    case_records: list[dict[str, Any]],
    max_features: int,
    max_rule_features: int,
    class_values: list[str],
    signature_roles: dict[str, dict[str, str]],
    confounded_features: set[str] | None = None,
    active_signatures: dict[str, Any] | None = None,
    numeric_catalog_stable: bool = False,
    subsample_stability_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    confounded_features = confounded_features or set()
    feature_names = sorted({name for record in case_records for name in record.get("features", {})})
    by_truth: dict[str, list[dict[str, Any]]] = defaultdict(list)
    correct_records = []
    wrong_records = []
    for record in case_records:
        by_truth[str(record.get("truth_value") or "")].append(record)
        (correct_records if record.get("correct") else wrong_records).append(record)

    separable = []
    for feature_name in feature_names:
        truth_values = {
            label: [float(record["features"][feature_name]) for record in records if feature_name in record.get("features", {})]
            for label, records in by_truth.items()
        }
        truth_values = {label: values for label, values in truth_values.items() if values}
        if len(truth_values) < 2:
            continue
        means = {label: mean(values) for label, values in truth_values.items()}
        medians = {label: median(values) for label, values in truth_values.items()}
        all_values = [value for values in truth_values.values() for value in values]
        pooled_std = stdev(all_values)
        spread = max(means.values()) - min(means.values())
        effect_score = spread / (pooled_std + 1e-6)
        auc_strengths = []
        for label, values in truth_values.items():
            negative_values = [
                value
                for other_label, other_values in truth_values.items()
                if other_label != label
                for value in other_values
            ]
            if values and negative_values:
                auc_strengths.append(abs(2.0 * binary_auc(values, negative_values) - 1.0))
        macro_auc_strength = mean(auc_strengths)
        rank_score = 0.7 * macro_auc_strength + 0.3 * min(1.0, effect_score / 2.0)
        separable.append(
            {
                "feature": feature_name,
                "score": round(effect_score, 4),
                "rank_score": round(rank_score, 4),
                "macro_one_vs_rest_auc_strength": round(macro_auc_strength, 4),
                "available_fraction": round(len(all_values) / max(1, len(case_records)), 4),
                "mean_by_truth": round_mapping(means),
                "median_by_truth": round_mapping(medians),
                "_distribution_by_truth": {
                    label: robust_distribution(values)
                    for label, values in sorted(truth_values.items(), key=lambda item: natural_sort_key(item[0]))
                },
            }
        )
    separable.sort(key=lambda item: (item["rank_score"], item["score"]), reverse=True)

    top_separable = []
    for rank, item in enumerate(separable[:max_features]):
        compact_item = {key: value for key, value in item.items() if key != "_distribution_by_truth"}
        if str(item.get("feature") or "") in confounded_features:
            compact_item["potential_tissue_extent_confound"] = True
        if rank < MAX_PROFILE_FEATURES:
            compact_item["distribution_by_truth"] = item["_distribution_by_truth"]
        top_separable.append(compact_item)

    error_deltas = []
    for feature_name in feature_names:
        correct_values = [float(record["features"][feature_name]) for record in correct_records if feature_name in record.get("features", {})]
        wrong_values = [float(record["features"][feature_name]) for record in wrong_records if feature_name in record.get("features", {})]
        if not correct_values or not wrong_values:
            continue
        delta = mean(wrong_values) - mean(correct_values)
        error_deltas.append(
            {
                "feature": feature_name,
                "wrong_minus_correct_mean": round(delta, 4),
                "correct_mean": round(mean(correct_values), 4),
                "wrong_mean": round(mean(wrong_values), 4),
            }
        )
    error_deltas.sort(key=lambda item: abs(float(item["wrong_minus_correct_mean"])), reverse=True)

    rule_feature_names = [
        str(item["feature"])
        for item in separable[: max(1, int(max_rule_features))]
        if str(item["feature"]) not in confounded_features
    ]
    stability_audit: list[dict[str, Any]] = []
    calibrated_rules = learn_calibrated_class_rules(
        case_records=case_records,
        class_values=class_values,
        feature_names=rule_feature_names,
        signature_roles=signature_roles,
        max_rules_per_class=5,
        subsample_stability_config=subsample_stability_config,
        stability_audit=stability_audit,
    )
    correlated_groups = summarize_correlated_feature_groups(rule_feature_names)

    return {
        "top_label_separating_features": top_separable,
        "top_wrong_vs_correct_feature_deltas": error_deltas[:max_features],
        "cross_validated_class_rules": calibrated_rules,
        "training_subsample_stability": summarize_subsample_stability_audit(
            stability_audit,
            subsample_stability_config,
        ),
        "correlated_feature_groups": correlated_groups,
        "feature_count": len(feature_names),
        "derived_feature_count": sum(1 for name in feature_names if name.startswith("derived.")),
        "features_excluded_as_tissue_extent_confounds": sorted(confounded_features),
        "signal_transfer": build_signal_transfer_summary(
            case_records, class_values, separable, signature_roles,
            confounded_features, active_signatures or {}, numeric_catalog_stable, calibrated_rules,
            subsample_stability_config,
        ),
    }


def transfer_feature_kind(feature: str) -> str | None:
    if is_topology_or_spatial_feature(feature):
        return "spatial_topology"
    if feature.startswith("wsi.") and feature.rsplit(".", 1)[-1] in NUMERIC_STATS:
        return "wsi_distribution"
    if feature.startswith("roi.") and feature.rsplit(".", 1)[-1] in {"mean", "p90", "max"}:
        return "roi_distribution"
    if feature.startswith("morphology.") and feature.endswith(".roi_fraction"):
        return "caption"
    parts = feature.split(".")
    if len(parts) == 4 and parts[0] == "derived":
        operations = {
            "roi": {"p90_minus_mean", "max_minus_mean"},
            "wsi": {"p75_minus_p50", "p90_minus_p50", "p95_minus_p50", "p99_minus_p50",
                    "max_minus_p50", "central_fraction_to_p90"},
            "selection": {"roi_mean_minus_wsi_p50", "roi_max_minus_wsi_max"},
        }
        if parts[3] in operations.get(parts[1], set()):
            return "derived_contrast"
    return None


def build_signal_transfer_summary(
    records: list[dict[str, Any]], classes: list[str], profiles: list[dict[str, Any]],
    roles: dict[str, dict[str, str]], confounded: set[str],
    active_signatures: dict[str, Any], numeric_catalog_stable: bool,
    calibrated_rules: dict[str, list[dict[str, Any]]] | None = None,
    subsample_stability_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    # Separate modality budgets prevent ROI percentiles from crowding out WSI/topology signals.
    calibrated_rules = calibrated_rules or {}
    required_refs = required_cv_signal_refs({"cross_validated_class_rules": calibrated_rules})
    required_ids = {ref["signal_id"] for ref in required_refs}
    required_rules = {
        transfer_signal_id(class_value, rule["feature"]): rule
        for class_value, rules in calibrated_rules.items() for rule in rules
        if transfer_signal_id(class_value, rule["feature"]) in required_ids
    }
    candidates = []
    for class_value in classes:
        for kind, budget in (("wsi_distribution", 3), ("spatial_topology", 3),
                             ("roi_distribution", 2), ("derived_contrast", 2), ("caption", 1)):
            ranked = []
            for profile in profiles:
                feature = str(profile["feature"])
                if transfer_feature_kind(feature) != kind:
                    continue
                positive = [float(r["features"][feature]) for r in records
                            if r.get("truth_value") == class_value and feature in r.get("features", {})]
                negative = [float(r["features"][feature]) for r in records
                            if r.get("truth_value") != class_value and feature in r.get("features", {})]
                if len(positive) < 2 or len(negative) < 2:
                    continue
                auc = binary_auc(positive, negative)
                strength = max(auc, 1.0 - auc)
                required = transfer_signal_id(class_value, feature) in required_ids
                if strength < 0.6 and not required:
                    continue
                ranked.append((required, strength, float(profile["rank_score"]), feature, positive, negative))
            ranked.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
            families: set[str] = set()
            usable_count = 0
            excluded_count = 0
            for required, strength, _, feature, positive, negative in ranked:
                if usable_count >= budget and not required:
                    continue
                family = feature_family(feature)
                if family in families and not required:
                    continue
                families.add(family)
                signal_id = transfer_signal_id(class_value, feature)
                direction = "higher" if median(positive) > median(negative) else "lower"
                calibrated = required_rules.get(signal_id)
                if not calibrated:
                    if subsample_stability_config is None:
                        calibrated = cross_validated_feature_rule(records, feature, class_value) or {}
                    else:
                        calibrated = cross_validated_feature_rule(
                            records,
                            feature,
                            class_value,
                            subsample_stability_config=subsample_stability_config,
                        ) or {}
                cv = calibrated.get("cv_metrics", {})
                calibrated_subsample = calibrated.get("subsample_stability", {})
                if calibrated_subsample.get("dominant_direction") in {"higher", "lower"}:
                    direction = str(calibrated_subsample["dominant_direction"])
                direction_repeatability = transfer_direction_repeatability(records, feature, class_value, direction)
                definitions = {
                    name: {"genes": sorted(active_signatures[name].get("genes", [])),
                           "aggregation": active_signatures[name].get("aggregation", "mean")}
                    for name in catalog_feature_signature_names(feature) if name in active_signatures
                }
                involved_roles = {roles.get(name, {}).get("role", "unclassified")
                                  for name in catalog_feature_signature_names(feature)}
                role = next((value for value in ("quality_control", "primary", "supporting", "context")
                             if value in involved_roles), "unclassified")
                reasons = []
                hard_exclusion = False
                if feature in confounded:
                    reasons.append("potential tissue-extent/patch-count confound")
                    hard_exclusion = True
                if feature.rsplit(".", 1)[-1] in {
                    "topology_patch_fraction", "topology_hot_patch_count", "topology_total_patches",
                    "topology_hotspot_threshold", "total_patches", "hot_patch_count",
                }:
                    reasons.append("rank-fixed hotspot coverage or sampling extent is not disease topology")
                    hard_exclusion = True
                if role == "quality_control":
                    reasons.append("quality-control signal is not subtype evidence")
                    hard_exclusion = True
                subsample_stability = calibrated_subsample
                stability_failed = bool(
                    subsample_stability.get("enabled")
                    and not subsample_stability.get("eligible_for_runtime_rule")
                )
                if stability_failed:
                    reasons.append(
                        "failed repeated class-balanced subsampling stability gate: "
                        + "; ".join(subsample_stability.get("failure_reasons", []) or ["unstable direction"])
                    )
                if hard_exclusion:
                    allowed_use = "exclude"
                elif stability_failed:
                    allowed_use = "exploratory"
                elif kind == "caption":
                    allowed_use = "exploratory"
                    reasons.append("model-generated caption association requires image-faithfulness review; do not turn a reverse association into biology")
                elif not definitions:
                    allowed_use = "exploratory"
                    reasons.append("exact gene/aggregation definition unavailable")
                elif (strength >= 0.7 and float(cv.get("balanced_accuracy") or 0) >= 0.6
                      and direction_repeatability >= 0.8
                      and min(len(positive), len(negative)) >= 3
                      and (len(positive) + len(negative)) / max(1, len(records)) >= 0.8):
                    allowed_use = "supporting_rule"
                else:
                    allowed_use = "exploratory"
                    reasons.append("insufficient internal directional validation or coverage")
                if allowed_use == "exclude" and excluded_count >= 1 and not required:
                    continue
                minimum = feature.startswith("wsi.") and feature.endswith(".min")
                if minimum:
                    reasons.append("WSI minimum is an extreme across all analyzed tissue; review outliers, background admixture and technical artifacts, not tumor-wide absence")
                if kind == "derived_contrast":
                    reasons.append("Derived operands share a signal family, not independent corroboration; retained-ROI contrasts are selection-conditioned")
                rule = calibrated.get("rule", {})
                expected_kind = "at_or_above" if direction == "higher" else "at_or_below"
                numeric_allowed = (
                    allowed_use == "supporting_rule" and numeric_catalog_stable and len(positive) >= 10
                    and calibrated.get("reliability") in {"moderate", "moderate-high"}
                    and float(cv.get("precision") or 0) >= 0.5 and rule.get("kind") == expected_kind
                )
                candidates.append({
                    "signal_id": signal_id,
                    "feature": feature, "class_value": class_value, "direction": direction,
                    "runtime_observation": transfer_runtime_observation(feature),
                    "modality": kind, "signal_family": family, "signal_role": role,
                    "positive_n": len(positive), "negative_n": len(negative),
                    "descriptive_directional_auc": round(strength, 4),
                    "class_distribution": robust_distribution(positive),
                    "rest_distribution": robust_distribution(negative),
                    "cohort_reference": robust_distribution(positive + negative),
                    "internal_cv": calibrated, "allowed_use": allowed_use,
                    "subsample_stability": subsample_stability,
                    "training_fold_median_direction_repeatability": direction_repeatability,
                    "cautions": reasons, "numeric_boundary_allowed": bool(numeric_allowed),
                    "numeric_boundary": rule if numeric_allowed else None,
                    "signature_definitions": definitions,
                    "required_cv_review": required,
                    "requires_extremum_review": minimum,
                })
                usable_count += allowed_use != "exclude"
                excluded_count += allowed_use == "exclude"
    existing_ids = {item["signal_id"] for item in candidates}
    for ref in required_refs:
        if ref["signal_id"] in existing_ids:
            continue
        rule = required_rules[ref["signal_id"]]
        # Unmapped/QC features still need a disposition, never a fabricated runtime rule.
        candidates.append({
            "signal_id": ref["signal_id"], "feature": ref["feature"],
            "class_value": ref["class_value"],
            "direction": "lower" if rule.get("rule", {}).get("kind") == "at_or_below" else "higher",
            "runtime_observation": "unavailable: no supported mapping or insufficient per-class measurements",
            "modality": transfer_feature_kind(ref["feature"]) or "unmapped",
            "signal_family": feature_family(ref["feature"]), "signal_role": "unclassified",
            "positive_n": rule.get("positive_n", 0), "negative_n": rule.get("negative_n", 0),
            "internal_cv": rule, "allowed_use": "exclude", "required_cv_review": True,
            "numeric_boundary_allowed": False, "numeric_boundary": None, "signature_definitions": {},
            "cautions": ["Internal CV alone does not establish an assessable biological runtime observation; exclude unmapped or insufficiently covered features"],
        })
    if len(candidates) > 36:
        # The optional budget must never silently remove a required CV disposition.
        bounded = [item for item in candidates if item["signal_id"] in required_ids]
        queues = {class_value: [item for item in candidates if item["class_value"] == class_value
                                and item["signal_id"] not in required_ids]
                  for class_value in classes}
        while len(bounded) < 36 and any(queues.values()):
            for queue in queues.values():
                if queue and len(bounded) < 36:
                    bounded.append(queue.pop(0))
        candidates = bounded
    return {
        "schema_version": 2, "candidates": candidates, "required_cv_signals": required_refs,
        "requirements": (
            "Disposition every candidate with retain/exploratory/exclude and an evidence-specific reason. "
            "Retain only supporting_rule candidates, preserving exact feature/class/direction, with independent "
            "assessable corroboration and conflict action. Numeric boundaries require numeric_boundary_allowed; "
            "other retained directions remain soft, profile-relative support even for classes below ten cases."
            " Every required_cv_signal must receive an explicit disposition even outside modality budgets."
        ),
        "limitations": [
            "Candidates are screened on the same small training cohort; per-feature CV does not correct screening multiplicity.",
            "Repeated class-balanced subsampling rejects internally unstable directions but cannot expose a cohort-wide spurious association shared by every subsample.",
            "Supporting rules are conditional calibration hypotheses, not externally validated class determinants.",
            "Caption correlations are exploratory observations, never verified image findings or subtype biology.",
        ],
    }


def transfer_direction_repeatability(
    records: list[dict[str, Any]], feature: str, class_value: str, direction: str,
) -> float:
    groups = [
        [record for record in records if feature in record.get("features", {})
         and (record.get("truth_value") == class_value) == positive]
        for positive in (True, False)
    ]
    folds = min(5, *(len(group) for group in groups))
    if folds < 2:
        return 0.0
    observed = []
    for seed in (42, 43, 44, 45):
        ordered = [sorted(group, key=lambda record: hashlib.sha256(
            f"{seed}:{record.get('case_id')}:{record.get('slide')}".encode()
        ).hexdigest()) for group in groups]
        for fold in range(folds):
            values = [[float(record["features"][feature]) for i, record in enumerate(group)
                       if i % folds != fold] for group in ordered]
            delta = median(values[0]) - median(values[1])
            observed.append(delta > 0 if direction == "higher" else delta < 0)
    return round(sum(observed) / len(observed), 4)


def transfer_runtime_observation(feature: str) -> str:
    parts = feature.split(".")
    if len(parts) == 4 and parts[0] == "derived" and transfer_feature_kind(feature) == "derived_contrast":
        source, signature, operation = parts[1:]
        if source == "roi":
            upper = operation.split("_minus_", 1)[0]
            return (f"compute {upper}(values) - mean(values) over the same available retained ROI "
                    f"Signature.{signature} values, each ROI weighted equally; p90 uses linear interpolation; "
                    "not a within-ROI max-minus-mean and not a WSI tissue fraction; missing inputs are unassessable")
        root = f"wsi_signature_summary.signatures.{signature}"
        if source == "wsi":
            if operation == "central_fraction_to_p90":
                return (f"compute ({root}.p50 - {root}.min) / ({root}.p90 - {root}.min); "
                        "missing inputs or denominator magnitude <= 1e-8 are unassessable, not zero")
            upper = operation.split("_minus_", 1)[0]
            return f"compute {root}.{upper} - {root}.p50; missing inputs are unassessable"
        roi_stat, wsi_stat = ("mean", "p50") if operation == "roi_mean_minus_wsi_p50" else ("max", "max")
        return (f"compute {roi_stat} across available retained ROI Signature.{signature} values "
                f"minus {root}.{wsi_stat}; selection-conditioned, not independent corroboration; "
                "missing inputs are unassessable")
    if len(parts) == 3 and parts[0] == "wsi":
        if parts[2].startswith("topology_"):
            return f"wsi_signature_summary.signature_topology.signatures.{parts[1]}.{parts[2][9:]} (status must be computed)"
        return f"wsi_signature_summary.signatures.{parts[1]}.{parts[2]}"
    if len(parts) == 3 and parts[0] == "spatial_pair":
        return f"wsi_signature_summary.signature_topology.pairwise_colocalization.{parts[1]}.{parts[2]} (status must be computed)"
    if len(parts) == 3 and parts[0] == "roi":
        return f"{parts[2]} across available retained ROI Signature.{parts[1]} values; selection-conditioned, not a WSI tissue fraction"
    if feature.startswith("morphology.") and feature.endswith(".roi_fraction"):
        return "aggregate model-caption concept frequency; exploratory only"
    return "unmapped training feature; unavailable for a runtime rule"


def select_case_examples(case_records: list[dict[str, Any]], max_case_examples: int) -> list[dict[str, Any]]:
    buckets: dict[tuple[str, bool, str], list[dict[str, Any]]] = defaultdict(list)
    for record in case_records:
        key = (
            str(record.get("truth_value") or ""),
            bool(record.get("correct")),
            str(record.get("prediction_value") or ""),
        )
        buckets[key].append(record)
    for records in buckets.values():
        records.sort(key=lambda record: (str(record.get("case_id") or ""), str(record.get("slide") or "")))

    bucket_order = sorted(
        buckets,
        key=lambda key: (key[1], natural_sort_key(key[0]), natural_sort_key(key[2])),
    )
    selected: list[dict[str, Any]] = []
    while bucket_order and len(selected) < max_case_examples:
        remaining_buckets = []
        for key in bucket_order:
            records = buckets[key]
            if records and len(selected) < max_case_examples:
                selected.append(records.pop(0))
            if records:
                remaining_buckets.append(key)
        bucket_order = remaining_buckets

    examples = []
    for record in selected:
        example = {
            "case_id": record.get("case_id"),
            "slide": record.get("slide"),
            "truth_value": record.get("truth_value"),
            "prediction_value": record.get("prediction_value"),
            "correct": record.get("correct"),
            "top_wsi_signatures": compact_wsi_signatures(
                record.get("wsi_signature_summary", {}), max_signatures=8
            ),
            "roi_signature_ranges": compact_roi_signature_ranges(
                record.get("rois", []), max_signatures=8
            ),
            "reasoning": short_text(record.get("reasoning"), 500),
        }
        if record.get("multi_round_outcome"):
            example["multi_round_outcome"] = record.get("multi_round_outcome")
            example["prediction_history"] = record.get("prediction_history", [])
        examples.append(example)
    return examples


def build_task_semantics(raw_task: str, task_key: str, class_values: list[str]) -> dict[str, Any]:
    kept_lines = []
    for raw_line in str(raw_task or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if re.match(r"^(?:options?|answer choices?)\s*:\s*$", line, flags=re.IGNORECASE):
            continue
        if re.match(r"^[A-Z]\s*[.):]\s*", line, flags=re.IGNORECASE):
            continue
        if re.search(r"final[_ ]?answer", line, flags=re.IGNORECASE):
            continue
        if re.search(r"exactly one (?:option )?letter", line, flags=re.IGNORECASE):
            continue
        kept_lines.append(line)
    description = short_text(" ".join(kept_lines), 1600)
    return {
        "task_key": task_key,
        "description": description or task_key,
        "observed_class_values": class_values,
        "option_identifier_policy": (
            "Per-case option letters are excluded and must never be bound to a class value in learned policy."
        ),
    }


def summarize_class_performance(
    case_records: list[dict[str, Any]],
    class_values: list[str],
) -> dict[str, dict[str, Any]]:
    output = {}
    total = len(case_records)
    for label in class_values:
        truth_records = [record for record in case_records if str(record.get("truth_value") or "") == label]
        predicted_records = [record for record in case_records if str(record.get("prediction_value") or "") == label]
        true_positive = sum(1 for record in truth_records if str(record.get("prediction_value") or "") == label)
        support = len(truth_records)
        predicted = len(predicted_records)
        output[label] = {
            "support": support,
            "predicted_count": predicted,
            "true_positive": true_positive,
            "recall": round(true_positive / support, 4) if support else None,
            "precision": round(true_positive / predicted, 4) if predicted else None,
            "truth_fraction": round(support / total, 4) if total else None,
            "prediction_fraction": round(predicted / total, 4) if total else None,
            "prediction_to_truth_ratio": round(predicted / support, 4) if support else None,
        }
    return output


def summarize_dominant_confusions(confusion: dict[str, dict[str, int]]) -> list[dict[str, Any]]:
    items = []
    for truth, predictions in confusion.items():
        truth_total = sum(int(count) for count in predictions.values())
        for prediction, count in predictions.items():
            if prediction == truth or not count:
                continue
            items.append(
                {
                    "truth_value": truth,
                    "prediction_value": prediction,
                    "count": int(count),
                    "fraction_of_truth_class": round(int(count) / max(1, truth_total), 4),
                }
            )
    items.sort(key=lambda item: (item["count"], item["fraction_of_truth_class"]), reverse=True)
    return items[:20]


def add_derived_features(features: dict[str, float]) -> None:
    wsi: dict[str, dict[str, float]] = defaultdict(dict)
    roi: dict[str, dict[str, float]] = defaultdict(dict)
    for name, value in list(features.items()):
        parts = name.split(".")
        if len(parts) >= 3 and parts[0] == "wsi" and parts[-1] in NUMERIC_STATS:
            wsi[".".join(parts[1:-1])][parts[-1]] = float(value)
        elif len(parts) >= 3 and parts[0] == "roi" and parts[-1] in {"mean", "p90", "max"}:
            roi[".".join(parts[1:-1])][parts[-1]] = float(value)

    for signature, stats in wsi.items():
        if "p50" in stats:
            for upper in ("p75", "p90", "p95", "p99", "max"):
                if upper in stats:
                    features[f"derived.wsi.{signature}.{upper}_minus_p50"] = stats[upper] - stats["p50"]
        if {"min", "p50", "p90"}.issubset(stats):
            denominator = stats["p90"] - stats["min"]
            if abs(denominator) > 1e-8:
                features[f"derived.wsi.{signature}.central_fraction_to_p90"] = (
                    stats["p50"] - stats["min"]
                ) / denominator

    for signature, stats in roi.items():
        if {"mean", "p90"}.issubset(stats):
            features[f"derived.roi.{signature}.p90_minus_mean"] = stats["p90"] - stats["mean"]
        if {"mean", "max"}.issubset(stats):
            features[f"derived.roi.{signature}.max_minus_mean"] = stats["max"] - stats["mean"]
        wsi_stats = wsi.get(signature, {})
        if "mean" in stats and "p50" in wsi_stats:
            features[f"derived.selection.{signature}.roi_mean_minus_wsi_p50"] = (
                stats["mean"] - wsi_stats["p50"]
            )
        if "max" in stats and "max" in wsi_stats:
            features[f"derived.selection.{signature}.roi_max_minus_wsi_max"] = (
                stats["max"] - wsi_stats["max"]
            )


def robust_distribution(values: list[float]) -> dict[str, Any]:
    return {
        "n": len(values),
        "mean": round(mean(values), 4),
        "p10": round(percentile(values, 10), 4),
        "p25": round(percentile(values, 25), 4),
        "p50": round(percentile(values, 50), 4),
        "p75": round(percentile(values, 75), 4),
        "p90": round(percentile(values, 90), 4),
    }


def summarize_signature_scales(
    case_records: list[dict[str, Any]],
    active_signatures: dict[str, Any],
) -> dict[str, Any]:
    distributions = {}
    absolute_medians = []
    for signature_name in sorted(active_signatures):
        feature_name = f"wsi.{signature_name}.p50"
        values = [
            float(record["features"][feature_name])
            for record in case_records
            if feature_name in record.get("features", {})
        ]
        if not values:
            continue
        distribution = robust_distribution(values)
        distribution["iqr"] = round(percentile(values, 75) - percentile(values, 25), 4)
        distributions[signature_name] = distribution
        absolute_medians.append(abs(median(values)))
    nonzero_medians = [value for value in absolute_medians if value > 1e-8]
    scale_ratio = max(nonzero_medians) / min(nonzero_medians) if len(nonzero_medians) >= 2 else None
    return {
        "reference_statistic": "whole-slide p50 within the dominant exact signature catalog",
        "cohort_distribution_by_signature": distributions,
        "largest_to_smallest_absolute_median_ratio": round(scale_ratio, 4) if scale_ratio is not None else None,
        "cross_signature_raw_value_comparison_valid": False,
        "required_interpretation": (
            "Compare a Signature only with its own cohort distribution or fold-fitted robust scale. "
            "A numerically larger raw value in one Signature does not imply stronger class evidence than a smaller raw value in another Signature."
        ),
    }


def summarize_topology_confounding(case_records: list[dict[str, Any]]) -> dict[str, Any]:
    patch_counts = [
        float(record["reference_patch_count"])
        for record in case_records
        if is_finite_number(record.get("reference_patch_count"))
    ]
    patch_count_by_truth: dict[str, list[float]] = defaultdict(list)
    for record in case_records:
        if is_finite_number(record.get("reference_patch_count")):
            patch_count_by_truth[str(record.get("truth_value") or "")].append(
                float(record["reference_patch_count"])
            )
    topology_names = sorted(
        {
            name
            for record in case_records
            for name in record.get("features", {})
            if is_topology_or_spatial_feature(str(name))
        }
    )
    associations = []
    for feature_name in topology_names:
        pairs = [
            (
                math.log1p(float(record["reference_patch_count"])),
                float(record["features"][feature_name]),
            )
            for record in case_records
            if is_finite_number(record.get("reference_patch_count"))
            and feature_name in record.get("features", {})
        ]
        if len(pairs) < 5:
            continue
        rho = spearman_correlation(
            [pair[0] for pair in pairs],
            [pair[1] for pair in pairs],
        )
        associations.append(
            {
                "feature": feature_name,
                "n": len(pairs),
                "spearman_rho_with_log1p_total_signature_patches": round(rho, 4),
                "absolute_rho": round(abs(rho), 4),
                "potential_tissue_extent_confound": len(pairs) >= 10 and abs(rho) >= 0.65,
            }
        )
    associations.sort(key=lambda item: item["absolute_rho"], reverse=True)
    confounds = [item for item in associations if item["potential_tissue_extent_confound"]]
    return {
        "reference_variable": "total_signature_patches",
        "reference_available_n": len(patch_counts),
        "reference_distribution": robust_distribution(patch_counts) if patch_counts else {},
        "reference_distribution_by_truth": {
            label: robust_distribution(values)
            for label, values in sorted(patch_count_by_truth.items(), key=lambda item: natural_sort_key(item[0]))
            if values
        },
        "association_method": "Spearman correlation with log1p(total_signature_patches)",
        "confound_flag_rule": "absolute rho >= 0.65 with n >= 10",
        "potential_tissue_extent_confounds": confounds,
        "top_associations": associations[:24],
        "interpretation": (
            "Flagged spatial features are excluded from numeric rules and joint-panel selection. "
            "They may reflect tissue extent or sampling density rather than disease topology."
        ),
    }


def is_topology_or_spatial_feature(feature_name: str) -> bool:
    return (
        ".topology_" in feature_name
        or feature_name.startswith("spatial_pair.")
        or feature_name.startswith("wsi.immune_hot.")
        or feature_name.startswith("wsi.immune_cold.")
    )


def spearman_correlation(left: list[float], right: list[float]) -> float:
    if len(left) != len(right) or len(left) < 2:
        return 0.0
    left_ranks = average_ranks(left)
    right_ranks = average_ranks(right)
    left_mean = mean(left_ranks)
    right_mean = mean(right_ranks)
    numerator = sum(
        (left_value - left_mean) * (right_value - right_mean)
        for left_value, right_value in zip(left_ranks, right_ranks)
    )
    left_scale = math.sqrt(sum((value - left_mean) ** 2 for value in left_ranks))
    right_scale = math.sqrt(sum((value - right_mean) ** 2 for value in right_ranks))
    denominator = left_scale * right_scale
    return numerator / denominator if denominator > 0 else 0.0


def average_ranks(values: list[float]) -> list[float]:
    ordered = sorted(enumerate(values), key=lambda item: item[1])
    ranks = [0.0] * len(values)
    index = 0
    while index < len(ordered):
        end = index + 1
        while end < len(ordered) and ordered[end][1] == ordered[index][1]:
            end += 1
        rank = (index + 1 + end) / 2.0
        for position in range(index, end):
            ranks[ordered[position][0]] = rank
        index = end
    return ranks


def cross_validated_joint_panel(
    case_records: list[dict[str, Any]],
    class_values: list[str],
    excluded_features: set[str] | None = None,
    max_features: int = MAX_JOINT_PANEL_FEATURES,
) -> dict[str, Any]:
    excluded_features = excluded_features or set()
    class_records = {
        class_value: [
            record
            for record in case_records
            if str(record.get("truth_value") or "") == class_value
        ]
        for class_value in class_values
    }
    minimum_class_n = min((len(records) for records in class_records.values()), default=0)
    if len(class_values) < 2 or minimum_class_n < 3:
        return {
            "status": "insufficient_class_support",
            "minimum_class_n": minimum_class_n,
            "required_minimum_class_n": 3,
        }

    fold_count = min(5, minimum_class_n)
    folds: list[list[dict[str, Any]]] = [[] for _ in range(fold_count)]
    for class_value in class_values:
        ordered = sorted(
            class_records[class_value],
            key=lambda record: (str(record.get("case_id") or ""), str(record.get("slide") or "")),
        )
        for index, record in enumerate(ordered):
            folds[index % fold_count].append(record)

    observations = []
    feature_frequency: Counter[str] = Counter()
    fold_details = []
    for fold_index, test_records in enumerate(folds):
        test_ids = {id(record) for record in test_records}
        train_records = [record for record in case_records if id(record) not in test_ids]
        fold_excluded = excluded_features | {
            str(item["feature"])
            for item in summarize_topology_confounding(train_records).get("potential_tissue_extent_confounds", [])
        }
        selected = select_joint_panel_features(
            train_records,
            class_values,
            excluded_features=fold_excluded,
            max_features=max_features,
        )
        if not selected:
            continue
        model = fit_robust_directional_panel(train_records, class_values, selected)
        if not model:
            continue
        feature_frequency.update(selected)
        for record in test_records:
            prediction, scores = predict_robust_directional_panel(record, model, class_values)
            observations.append(
                {
                    "truth_value": str(record.get("truth_value") or ""),
                    "prediction_value": prediction,
                    "scores": scores,
                }
            )
        fold_details.append(
            {
                "fold": fold_index + 1,
                "train_n": len(train_records),
                "test_n": len(test_records),
                "selected_features": selected,
            }
        )
    if not observations:
        return {"status": "no_usable_joint_features", "cv_folds": fold_count}

    cv_metrics = multiclass_prediction_metrics(observations, class_values)
    agent_observations = [
        {
            "truth_value": str(record.get("truth_value") or ""),
            "prediction_value": str(record.get("prediction_value") or ""),
            "scores": {},
        }
        for record in case_records
    ]
    agent_metrics = multiclass_prediction_metrics(agent_observations, class_values, include_auc=False)
    majority_class = max(class_values, key=lambda value: len(class_records[value]))
    majority_observations = [
        {
            "truth_value": str(record.get("truth_value") or ""),
            "prediction_value": majority_class,
            "scores": {},
        }
        for record in case_records
    ]
    majority_metrics = multiclass_prediction_metrics(majority_observations, class_values, include_auc=False)
    cv_balanced = float(cv_metrics.get("balanced_accuracy") or 0.0)
    agent_balanced = float(agent_metrics.get("balanced_accuracy") or 0.0)
    delta = cv_balanced - agent_balanced

    full_panel = select_joint_panel_features(
        case_records,
        class_values,
        excluded_features=excluded_features,
        max_features=max_features,
    )
    class_profiles = summarize_joint_panel_profiles(case_records, class_values, full_panel)
    if delta >= 0.05 and cv_balanced >= float(majority_metrics.get("balanced_accuracy") or 0.0) + 0.08:
        incremental_signal = "promising_internal_increment"
    elif delta >= 0.02:
        incremental_signal = "weak_internal_increment"
    else:
        incremental_signal = "no_verified_increment_over_current_agent"
    return {
        "status": "computed",
        "method": (
            "stratified cross-validation with feature selection inside each training fold, one feature per "
            "signal family, train-fold median/IQR scaling, and one-vs-rest AUC-weighted directional scores"
        ),
        "role": "diagnostic evidence for policy learning only; not an inference-time classifier",
        "records": len(observations),
        "cv_folds": len(fold_details),
        "max_features_per_fold": max_features,
        "cv_metrics": cv_metrics,
        "current_agent_metrics": agent_metrics,
        "majority_class_baseline": majority_metrics,
        "delta_balanced_accuracy_vs_current_agent": round(delta, 4),
        "incremental_signal_assessment": incremental_signal,
        "selected_feature_frequency": [
            {"feature": feature, "folds_selected": count, "fraction_of_folds": round(count / len(fold_details), 4)}
            for feature, count in feature_frequency.most_common(20)
        ],
        "full_cohort_candidate_panel": full_panel,
        "within_cohort_class_profiles": class_profiles,
        "fold_details": fold_details,
        "limitations": [
            "This is internal cross-validation on the policy-learning cohort, not held-out test or external validation.",
            "Use reproducible directional profiles to combine evidence; do not copy the directional score model or invent hard multivariate cutoffs for LLM5.",
        ],
    }


def select_joint_panel_features(
    records: list[dict[str, Any]],
    class_values: list[str],
    excluded_features: set[str],
    max_features: int,
) -> list[str]:
    feature_names = sorted({name for record in records for name in record.get("features", {})})
    candidates = []
    for feature_name in feature_names:
        if feature_name in excluded_features or not joint_panel_feature_is_eligible(feature_name):
            continue
        values_by_class = {
            class_value: [
                float(record["features"][feature_name])
                for record in records
                if str(record.get("truth_value") or "") == class_value
                and feature_name in record.get("features", {})
            ]
            for class_value in class_values
        }
        if any(len(values) < 2 for values in values_by_class.values()):
            continue
        available_n = sum(len(values) for values in values_by_class.values())
        availability = available_n / max(1, len(records))
        if availability < 0.65:
            continue
        strengths = []
        for class_value, positive_values in values_by_class.items():
            negative_values = [
                value
                for other_class, values in values_by_class.items()
                if other_class != class_value
                for value in values
            ]
            strengths.append(abs(2.0 * binary_auc(positive_values, negative_values) - 1.0))
        source_weight = 0.92 if feature_name.startswith("roi.") else 1.0
        score = (0.6 * max(strengths) + 0.4 * mean(strengths)) * availability * source_weight
        candidates.append((score, feature_name))
    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)

    selected = []
    used_families = set()
    morphology_count = 0
    for _, feature_name in candidates:
        family = feature_family(feature_name)
        if family in used_families:
            continue
        if feature_name.startswith("morphology.") and morphology_count >= 2:
            continue
        selected.append(feature_name)
        used_families.add(family)
        morphology_count += int(feature_name.startswith("morphology."))
        if len(selected) >= max_features:
            break
    return selected


def joint_panel_feature_is_eligible(feature_name: str) -> bool:
    if feature_name.startswith("morphology."):
        return feature_name.endswith(".roi_fraction")
    if feature_name.startswith("wsi."):
        stat = feature_name.rsplit(".", 1)[-1]
        if ".topology_" in feature_name:
            return stat in {
                "topology_largest_component_fraction_of_hot", "topology_largest_component_fraction_of_all",
                "topology_morans_i", "topology_component_count_per_100_hot_patches",
                "topology_singleton_patch_fraction_of_hot",
            }
        return stat in {"p50", "p75", "p90", "p95", "max"}
    if feature_name.startswith("roi."):
        return feature_name.rsplit(".", 1)[-1] in {"mean", "p90", "max"}
    if feature_name.startswith("spatial_pair."):
        return feature_name.rsplit(".", 1)[-1] in {
            "hotspot_jaccard", "hotspot_overlap_fraction_of_smaller", "neighbor_contact_mean",
        }
    return False


def fit_robust_directional_panel(
    records: list[dict[str, Any]],
    class_values: list[str],
    feature_names: list[str],
) -> dict[str, Any]:
    scaling = {}
    for feature_name in feature_names:
        values = [
            float(record["features"][feature_name])
            for record in records
            if feature_name in record.get("features", {})
        ]
        if not values:
            continue
        center = median(values)
        scale = percentile(values, 75) - percentile(values, 25)
        if scale <= 1e-8:
            scale = stdev(values)
        scaling[feature_name] = {"center": center, "scale": max(scale, 1e-6)}
    if not scaling:
        return {}
    coefficients = {}
    for class_value in class_values:
        coefficients[class_value] = {}
        for feature_name in scaling:
            positive_values = [
                float(record["features"][feature_name])
                for record in records
                if str(record.get("truth_value") or "") == class_value
                and feature_name in record.get("features", {})
            ]
            negative_values = [
                float(record["features"][feature_name])
                for record in records
                if str(record.get("truth_value") or "") != class_value
                and feature_name in record.get("features", {})
            ]
            coefficients[class_value][feature_name] = 2.0 * binary_auc(positive_values, negative_values) - 1.0
    return {"scaling": scaling, "coefficients": coefficients}


def robust_scaled_record_value(
    record: dict[str, Any],
    feature_name: str,
    scaling: dict[str, float],
) -> float:
    if feature_name not in record.get("features", {}):
        return 0.0
    value = (float(record["features"][feature_name]) - scaling["center"]) / scaling["scale"]
    return max(-6.0, min(6.0, value))


def predict_robust_directional_panel(
    record: dict[str, Any],
    model: dict[str, Any],
    class_values: list[str],
) -> tuple[str, dict[str, float]]:
    scaling = model["scaling"]
    vector = {
        feature_name: robust_scaled_record_value(record, feature_name, parameters)
        for feature_name, parameters in scaling.items()
    }
    scores = {}
    for class_value in class_values:
        coefficients = model["coefficients"][class_value]
        denominator = sum(abs(value) for value in coefficients.values()) or 1.0
        scores[class_value] = sum(
            vector[feature_name] * coefficients[feature_name]
            for feature_name in vector
        ) / denominator
    prediction = max(class_values, key=lambda class_value: (scores[class_value], natural_sort_key(class_value)))
    return prediction, scores


def multiclass_prediction_metrics(
    observations: list[dict[str, Any]],
    class_values: list[str],
    include_auc: bool = True,
) -> dict[str, Any]:
    total = len(observations)
    correct = sum(
        observation.get("truth_value") == observation.get("prediction_value")
        for observation in observations
    )
    per_class = {}
    recalls = []
    f1_values = []
    auc_values = []
    for class_value in class_values:
        tp = sum(
            observation.get("truth_value") == class_value
            and observation.get("prediction_value") == class_value
            for observation in observations
        )
        fn = sum(
            observation.get("truth_value") == class_value
            and observation.get("prediction_value") != class_value
            for observation in observations
        )
        fp = sum(
            observation.get("truth_value") != class_value
            and observation.get("prediction_value") == class_value
            for observation in observations
        )
        recall = tp / (tp + fn) if tp + fn else 0.0
        precision = tp / (tp + fp) if tp + fp else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        recalls.append(recall)
        f1_values.append(f1)
        class_metrics = {
            "support": tp + fn,
            "predicted_count": tp + fp,
            "recall": round(recall, 4),
            "precision": round(precision, 4),
            "f1": round(f1, 4),
        }
        if include_auc:
            positive_scores = [
                float(observation.get("scores", {}).get(class_value, 0.0))
                for observation in observations
                if observation.get("truth_value") == class_value
            ]
            negative_scores = [
                float(observation.get("scores", {}).get(class_value, 0.0))
                for observation in observations
                if observation.get("truth_value") != class_value
            ]
            class_auc = binary_auc(positive_scores, negative_scores)
            class_metrics["one_vs_rest_auc"] = round(class_auc, 4)
            auc_values.append(class_auc)
        per_class[class_value] = class_metrics
    output = {
        "accuracy": round(correct / total, 4) if total else None,
        "balanced_accuracy": round(mean(recalls), 4) if recalls else None,
        "macro_f1": round(mean(f1_values), 4) if f1_values else None,
        "per_class": per_class,
    }
    if include_auc:
        output["macro_one_vs_rest_auc"] = round(mean(auc_values), 4) if auc_values else None
    return output


def summarize_joint_panel_profiles(
    records: list[dict[str, Any]],
    class_values: list[str],
    feature_names: list[str],
) -> dict[str, list[dict[str, Any]]]:
    profiles: dict[str, list[dict[str, Any]]] = {class_value: [] for class_value in class_values}
    for feature_name in feature_names:
        all_values = [
            float(record["features"][feature_name])
            for record in records
            if feature_name in record.get("features", {})
        ]
        if not all_values:
            continue
        center = median(all_values)
        scale = percentile(all_values, 75) - percentile(all_values, 25)
        if scale <= 1e-8:
            scale = stdev(all_values)
        scale = max(scale, 1e-6)
        for class_value in class_values:
            values = [
                float(record["features"][feature_name])
                for record in records
                if str(record.get("truth_value") or "") == class_value
                and feature_name in record.get("features", {})
            ]
            if not values:
                continue
            robust_z = (median(values) - center) / scale
            direction = "higher_than_cohort" if robust_z >= 0.25 else "lower_than_cohort" if robust_z <= -0.25 else "near_cohort"
            profiles[class_value].append(
                {
                    "feature": feature_name,
                    "direction": direction,
                    "class_median_robust_z": round(robust_z, 4),
                    "class_n": len(values),
                }
            )
    return profiles


def binary_auc(positive_values: list[float], negative_values: list[float]) -> float:
    if not positive_values or not negative_values:
        return 0.5
    wins = 0.0
    for positive in positive_values:
        for negative in negative_values:
            if positive > negative:
                wins += 1.0
            elif positive == negative:
                wins += 0.5
    return wins / (len(positive_values) * len(negative_values))


def normalize_subsample_stability_config(
    config: dict[str, Any] | None,
) -> dict[str, Any]:
    if not config:
        return {
            "enabled": False,
            "rounds": 0,
            "train_fraction": DEFAULT_STABILITY_TRAIN_FRACTION,
            "min_direction_consistency": DEFAULT_STABILITY_MIN_DIRECTION_CONSISTENCY,
            "min_holdout_balanced_accuracy": DEFAULT_STABILITY_MIN_HOLDOUT_BALANCED_ACCURACY,
            "min_cases_per_class": DEFAULT_STABILITY_MIN_CASES_PER_CLASS,
            "seed": 42,
        }
    rounds = max(0, int(config.get("rounds", DEFAULT_STABILITY_SUBSAMPLE_ROUNDS)))
    return {
        "enabled": bool(config.get("enabled", rounds > 0)) and rounds > 0,
        "rounds": rounds,
        "train_fraction": float(config.get("train_fraction", DEFAULT_STABILITY_TRAIN_FRACTION)),
        "min_direction_consistency": float(
            config.get("min_direction_consistency", DEFAULT_STABILITY_MIN_DIRECTION_CONSISTENCY)
        ),
        "min_holdout_balanced_accuracy": float(
            config.get("min_holdout_balanced_accuracy", DEFAULT_STABILITY_MIN_HOLDOUT_BALANCED_ACCURACY)
        ),
        "min_cases_per_class": max(
            4,
            int(config.get("min_cases_per_class", DEFAULT_STABILITY_MIN_CASES_PER_CLASS)),
        ),
        "seed": int(config.get("seed", 42)),
    }


def repeated_balanced_subsample_stability(
    case_records: list[dict[str, Any]],
    feature_name: str,
    class_value: str,
    config: dict[str, Any] | None,
) -> dict[str, Any]:
    settings = normalize_subsample_stability_config(config)
    base = {
        "enabled": settings["enabled"],
        "requested_rounds": settings["rounds"],
        "train_fraction": round(settings["train_fraction"], 4),
        "minimum_direction_consistency": round(settings["min_direction_consistency"], 4),
        "minimum_holdout_balanced_accuracy": round(
            settings["min_holdout_balanced_accuracy"], 4
        ),
    }
    if not settings["enabled"]:
        return {
            **base,
            "status": "disabled",
            "eligible_for_runtime_rule": True,
            "failure_reasons": [],
        }

    expected_classes = sorted(
        {
            str(record.get("truth_value") or "")
            for record in case_records
            if str(record.get("truth_value") or "")
        },
        key=natural_sort_key,
    )
    grouped: dict[str, list[dict[str, Any]]] = {
        value: sorted(
            [
                record
                for record in case_records
                if str(record.get("truth_value") or "") == value
                and feature_name in record.get("features", {})
            ],
            key=lambda record: (
                str(record.get("case_id") or ""),
                str(record.get("slide") or ""),
            ),
        )
        for value in expected_classes
    }
    counts = {value: len(rows) for value, rows in grouped.items()}
    minimum_count = min(counts.values(), default=0)
    if class_value not in grouped or len(expected_classes) < 2 or minimum_count < settings["min_cases_per_class"]:
        reasons = []
        if class_value not in grouped:
            reasons.append("target class is absent")
        if len(expected_classes) < 2:
            reasons.append("fewer than two ground-truth classes are available")
        if minimum_count < settings["min_cases_per_class"]:
            reasons.append(
                f"minimum available class count {minimum_count} is below "
                f"{settings['min_cases_per_class']}"
            )
        return {
            **base,
            "status": "insufficient_data",
            "available_by_class": counts,
            "balanced_cases_per_class": minimum_count,
            "eligible_for_runtime_rule": False,
            "failure_reasons": reasons,
        }

    train_count = int(math.floor(minimum_count * settings["train_fraction"]))
    train_count = min(max(2, train_count), minimum_count - 2)
    holdout_count = minimum_count - train_count
    seed_material = f"{settings['seed']}\0{feature_name}\0{class_value}".encode()
    stable_seed = int(hashlib.sha256(seed_material).hexdigest()[:16], 16)
    rng = random.Random(stable_seed)

    train_directions: Counter[str] = Counter()
    holdout_directions: Counter[str] = Counter()
    round_results: list[tuple[str, str, float, float]] = []
    for _ in range(settings["rounds"]):
        train_rows = []
        holdout_rows = []
        for value in expected_classes:
            selected = rng.sample(grouped[value], minimum_count)
            shuffled = rng.sample(selected, len(selected))
            train_rows.extend(shuffled[:train_count])
            holdout_rows.extend(shuffled[train_count:])
        train_direction = median_binary_direction(train_rows, feature_name, class_value)
        holdout_direction = median_binary_direction(holdout_rows, feature_name, class_value)
        train_directions[train_direction] += 1
        holdout_directions[holdout_direction] += 1
        if train_direction == "tie":
            continue
        fitted = fit_best_directional_rule(
            train_rows,
            feature_name,
            class_value,
            train_direction,
        )
        if not fitted:
            continue
        heldout = evaluate_rule(holdout_rows, feature_name, class_value, fitted)
        round_results.append(
            (
                train_direction,
                holdout_direction,
                float(heldout.get("balanced_accuracy") or 0.0),
                float(fitted["threshold"]),
            )
        )

    directional_counts = {
        direction: train_directions.get(direction, 0)
        for direction in ("higher", "lower")
    }
    dominant_direction = max(
        directional_counts,
        key=lambda direction: (directional_counts[direction], direction == "higher"),
    )
    rounds = max(1, settings["rounds"])
    discovery_consistency = directional_counts[dominant_direction] / rounds
    holdout_consistency = holdout_directions.get(dominant_direction, 0) / rounds
    paired_consistency = sum(
        train_direction == dominant_direction and holdout_direction == dominant_direction
        for train_direction, holdout_direction, _, _ in round_results
    ) / rounds
    opposite = "lower" if dominant_direction == "higher" else "higher"
    direction_flip_fraction = train_directions.get(opposite, 0) / rounds
    heldout_scores = [score for _, _, score, _ in round_results]
    dominant_thresholds = [
        threshold
        for train_direction, _, _, threshold in round_results
        if train_direction == dominant_direction
    ]
    valid_fraction = len(round_results) / rounds
    mean_holdout = mean(heldout_scores) if heldout_scores else 0.0
    median_holdout = median(heldout_scores) if heldout_scores else 0.0

    failures = []
    if valid_fraction < 0.8:
        failures.append(f"only {valid_fraction:.3f} of requested rounds produced a fitted rule")
    if discovery_consistency < settings["min_direction_consistency"]:
        failures.append(
            f"training direction consistency {discovery_consistency:.3f} is below "
            f"{settings['min_direction_consistency']:.3f}"
        )
    if holdout_consistency < settings["min_direction_consistency"]:
        failures.append(
            f"holdout direction consistency {holdout_consistency:.3f} is below "
            f"{settings['min_direction_consistency']:.3f}"
        )
    if paired_consistency < settings["min_direction_consistency"]:
        failures.append(
            f"paired train/holdout direction consistency {paired_consistency:.3f} is below "
            f"{settings['min_direction_consistency']:.3f}"
        )
    if mean_holdout < settings["min_holdout_balanced_accuracy"]:
        failures.append(
            f"mean holdout balanced accuracy {mean_holdout:.3f} is below "
            f"{settings['min_holdout_balanced_accuracy']:.3f}"
        )
    if median_holdout < settings["min_holdout_balanced_accuracy"]:
        failures.append(
            f"median holdout balanced accuracy {median_holdout:.3f} is below "
            f"{settings['min_holdout_balanced_accuracy']:.3f}"
        )

    output = {
        **base,
        "status": "passed" if not failures else "failed",
        "available_by_class": counts,
        "balanced_cases_per_class": minimum_count,
        "train_cases_per_class": train_count,
        "holdout_cases_per_class": holdout_count,
        "valid_rounds": len(round_results),
        "valid_round_fraction": round(valid_fraction, 4),
        "dominant_direction": dominant_direction,
        "training_direction_counts": dict(train_directions),
        "holdout_direction_counts": dict(holdout_directions),
        "training_direction_consistency": round(discovery_consistency, 4),
        "holdout_direction_consistency": round(holdout_consistency, 4),
        "paired_train_holdout_direction_consistency": round(paired_consistency, 4),
        "training_direction_flip_fraction": round(direction_flip_fraction, 4),
        "heldout_balanced_accuracy_mean": round(mean_holdout, 4),
        "heldout_balanced_accuracy_median": round(median_holdout, 4),
        "heldout_balanced_accuracy_p10": round(percentile(heldout_scores, 10), 4)
        if heldout_scores else None,
        "threshold_median": round(median(dominant_thresholds), 6)
        if dominant_thresholds else None,
        "threshold_iqr": [
            round(percentile(dominant_thresholds, 25), 6),
            round(percentile(dominant_thresholds, 75), 6),
        ] if dominant_thresholds else None,
        "eligible_for_runtime_rule": not failures,
        "failure_reasons": failures,
    }
    return output


def median_binary_direction(
    rows: list[dict[str, Any]], feature_name: str, class_value: str,
) -> str:
    positive = [
        float(record["features"][feature_name])
        for record in rows
        if str(record.get("truth_value") or "") == class_value
        and feature_name in record.get("features", {})
    ]
    negative = [
        float(record["features"][feature_name])
        for record in rows
        if str(record.get("truth_value") or "") != class_value
        and feature_name in record.get("features", {})
    ]
    if not positive or not negative:
        return "tie"
    delta = median(positive) - median(negative)
    if abs(delta) <= 1e-12:
        return "tie"
    return "higher" if delta > 0 else "lower"


def fit_best_directional_rule(
    rows: list[dict[str, Any]],
    feature_name: str,
    class_value: str,
    direction: str,
) -> dict[str, Any] | None:
    values = sorted({float(record["features"][feature_name]) for record in rows})
    if len(values) < 2 or direction not in {"higher", "lower"}:
        return None
    kind = "at_or_above" if direction == "higher" else "at_or_below"
    candidates = []
    for threshold in candidate_thresholds(values, max_points=19):
        rule = {"kind": kind, "threshold": threshold}
        metrics = evaluate_rule(rows, feature_name, class_value, rule)
        candidates.append((rule_candidate_score(metrics, kind), rule))
    return max(candidates, key=lambda item: item[0])[1] if candidates else None


def summarize_subsample_stability_audit(
    entries: list[dict[str, Any]],
    config: dict[str, Any] | None,
) -> dict[str, Any]:
    settings = normalize_subsample_stability_config(config)
    if not settings["enabled"]:
        return {
            "enabled": False,
            "method": "cross-validated rule screening",
            "evaluated_rule_candidates": 0,
        }
    passed = [entry for entry in entries if entry.get("eligible_for_runtime_rule")]
    rejected = [entry for entry in entries if not entry.get("eligible_for_runtime_rule")]
    return {
        "enabled": True,
        "method": "repeated class-balanced discovery/holdout subsampling",
        "configuration": settings,
        "evaluated_rule_candidates": len(entries),
        "passed_stability_gate": len(passed),
        "rejected_as_unstable_or_nontransferable": len(rejected),
        "selected_calibrated_rules": sum(bool(entry.get("selected_calibrated_rule")) for entry in entries),
        "rejected_rules": rejected,
        "limitations": [
            "Subsampling rounds reuse cases and are internal validation, not independent cohorts.",
            "A uniformly spurious cohort association can pass every subsample and still fail externally.",
        ],
    }


def learn_calibrated_class_rules(
    case_records: list[dict[str, Any]],
    class_values: list[str],
    feature_names: list[str],
    max_rules_per_class: int,
    signature_roles: dict[str, dict[str, str]] | None = None,
    subsample_stability_config: dict[str, Any] | None = None,
    stability_audit: list[dict[str, Any]] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    signature_roles = signature_roles or {}
    learned: dict[str, list[dict[str, Any]]] = {}
    for class_value in class_values:
        candidates = []
        for feature_name in feature_names:
            if subsample_stability_config is None:
                result = cross_validated_feature_rule(case_records, feature_name, class_value)
            else:
                result = cross_validated_feature_rule(
                    case_records,
                    feature_name,
                    class_value,
                    subsample_stability_config=subsample_stability_config,
                )
            if result:
                stability = result.get("subsample_stability", {})
                audit_entry = None
                if stability.get("enabled"):
                    audit_entry = {
                        "class_value": class_value,
                        "feature": feature_name,
                        "eligible_for_runtime_rule": bool(
                            stability.get("eligible_for_runtime_rule")
                        ),
                        "status": stability.get("status"),
                        "dominant_direction": stability.get("dominant_direction"),
                        "training_direction_consistency": stability.get(
                            "training_direction_consistency"
                        ),
                        "holdout_direction_consistency": stability.get(
                            "holdout_direction_consistency"
                        ),
                        "paired_train_holdout_direction_consistency": stability.get(
                            "paired_train_holdout_direction_consistency"
                        ),
                        "heldout_balanced_accuracy_mean": stability.get(
                            "heldout_balanced_accuracy_mean"
                        ),
                        "heldout_balanced_accuracy_median": stability.get(
                            "heldout_balanced_accuracy_median"
                        ),
                        "failure_reasons": stability.get("failure_reasons", []),
                        "selected_calibrated_rule": False,
                    }
                    if stability_audit is not None:
                        stability_audit.append(audit_entry)
                    if not stability.get("eligible_for_runtime_rule"):
                        continue
                signature_name = feature_signature_name(feature_name)
                role_info = signature_roles.get(signature_name, {})
                result["signal_role"] = role_info.get("role", "unclassified")
                if role_info.get("rationale"):
                    result["signal_role_rationale"] = role_info["rationale"]
                result["selection_score"] = round(
                    float(result.get("cv_metrics", {}).get("balanced_accuracy") or 0.0)
                    + signal_role_bonus(str(result.get("signal_role") or "")),
                    4,
                )
                candidates.append(result)
        candidates.sort(
            key=lambda item: (
                float(item.get("selection_score") or 0.0),
                signal_role_priority(str(item.get("signal_role") or "")),
                float(item.get("rule_stability") or 0.0),
                float(item.get("train_metrics", {}).get("balanced_accuracy") or 0.0),
            ),
            reverse=True,
        )

        selected = []
        family_counts: Counter[str] = Counter()
        for item in candidates:
            family = feature_family(str(item.get("feature") or ""))
            if family_counts[family] >= 1:
                continue
            selected.append(item)
            family_counts[family] += 1
            if len(selected) >= max_rules_per_class:
                break
        if not any(item.get("signal_role") == "primary" for item in selected):
            primary_candidate = next(
                (item for item in candidates if item.get("signal_role") == "primary"),
                None,
            )
            if primary_candidate:
                if len(selected) >= max_rules_per_class:
                    selected[-1] = primary_candidate
                else:
                    selected.append(primary_candidate)
        learned[class_value] = selected
        if stability_audit is not None:
            selected_features = {str(item.get("feature") or "") for item in selected}
            for entry in stability_audit:
                if entry.get("class_value") == class_value and entry.get("feature") in selected_features:
                    entry["selected_calibrated_rule"] = True
    return learned


def cross_validated_feature_rule(
    case_records: list[dict[str, Any]],
    feature_name: str,
    class_value: str,
    subsample_stability_config: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    rows = [record for record in case_records if feature_name in record.get("features", {})]
    positives = [record for record in rows if str(record.get("truth_value") or "") == class_value]
    negatives = [record for record in rows if str(record.get("truth_value") or "") != class_value]
    if len(positives) < 2 or len(negatives) < 2:
        return None

    full_rule = fit_best_binary_rule(rows, feature_name, class_value)
    if not full_rule:
        return None

    fold_count = min(5, len(positives), len(negatives))
    folds: list[list[dict[str, Any]]] = [[] for _ in range(fold_count)]
    for group in (positives, negatives):
        ordered = sorted(group, key=lambda record: (str(record.get("case_id") or ""), str(record.get("slide") or "")))
        for index, record in enumerate(ordered):
            folds[index % fold_count].append(record)

    totals = {"tp": 0, "tn": 0, "fp": 0, "fn": 0}
    fitted_rules = []
    for fold_index, test_rows in enumerate(folds):
        test_ids = {id(record) for record in test_rows}
        train_rows = [record for record in rows if id(record) not in test_ids]
        fitted = fit_best_binary_rule(train_rows, feature_name, class_value)
        if not fitted:
            continue
        fitted_rules.append(fitted)
        fold_metrics = evaluate_rule(test_rows, feature_name, class_value, fitted)
        for key in totals:
            totals[key] += int(fold_metrics[key])

    if not fitted_rules:
        return None
    cv_metrics = metrics_from_counts(**totals)
    kind_counts = Counter(str(rule.get("kind")) for rule in fitted_rules)
    dominant_kind, dominant_count = kind_counts.most_common(1)[0]
    direction_stability = dominant_count / len(fitted_rules)
    threshold_stability = rule_threshold_stability(fitted_rules, rows, feature_name, dominant_kind)
    rule_stability = direction_stability * threshold_stability
    train_metrics = evaluate_rule(rows, feature_name, class_value, full_rule)
    cv_balanced = float(cv_metrics.get("balanced_accuracy") or 0.0)
    cv_lower = float((cv_metrics.get("balanced_accuracy_ci95") or [0.0, 0.0])[0])
    if cv_lower >= 0.58 and rule_stability >= 0.65 and len(positives) >= 10:
        reliability = "moderate-high"
    elif cv_lower >= 0.52 and cv_balanced >= 0.58 and rule_stability >= 0.45:
        reliability = "moderate"
    else:
        reliability = "exploratory"

    subsample_stability = repeated_balanced_subsample_stability(
        case_records,
        feature_name,
        class_value,
        subsample_stability_config,
    )
    if (
        subsample_stability.get("enabled")
        and not subsample_stability.get("eligible_for_runtime_rule")
    ):
        reliability = "exploratory"

    return {
        "feature": feature_name,
        "class_value": class_value,
        "rule": compact_rule(full_rule),
        "train_metrics": compact_metrics(train_metrics),
        "cv_metrics": compact_metrics(cv_metrics),
        "cv_folds": len(fitted_rules),
        "direction_stability": round(direction_stability, 4),
        "threshold_stability": round(threshold_stability, 4),
        "rule_stability": round(rule_stability, 4),
        "subsample_stability": subsample_stability,
        "reliability": reliability,
        "available_n": len(rows),
        "positive_n": len(positives),
    }


def fit_best_binary_rule(
    rows: list[dict[str, Any]],
    feature_name: str,
    class_value: str,
) -> dict[str, Any] | None:
    values = sorted({float(record["features"][feature_name]) for record in rows})
    if len(values) < 2:
        return None
    thresholds = candidate_thresholds(values, max_points=19)
    interval_points = candidate_thresholds(values, max_points=11)
    candidates = []
    for threshold in thresholds:
        for kind in ("at_or_above", "at_or_below"):
            rule = {"kind": kind, "threshold": threshold}
            metrics = evaluate_rule(rows, feature_name, class_value, rule)
            candidates.append((rule_candidate_score(metrics, kind), rule, metrics))
    for lower_index, lower in enumerate(interval_points):
        for upper in interval_points[lower_index + 1 :]:
            rule = {"kind": "between", "lower": lower, "upper": upper}
            metrics = evaluate_rule(rows, feature_name, class_value, rule)
            candidates.append((rule_candidate_score(metrics, "between"), rule, metrics))
    if not candidates:
        return None
    _, best_rule, _ = max(candidates, key=lambda item: item[0])
    return best_rule


def candidate_thresholds(values: list[float], max_points: int) -> list[float]:
    unique = sorted(set(float(value) for value in values))
    if len(unique) <= max_points + 1:
        return [(left + right) / 2.0 for left, right in zip(unique, unique[1:])]
    percentiles = [100.0 * index / (max_points + 1) for index in range(1, max_points + 1)]
    return sorted(set(percentile(unique, value) for value in percentiles))


def rule_candidate_score(metrics: dict[str, Any], kind: str) -> tuple[float, float, float, float]:
    complexity_penalty = 0.01 if kind == "between" else 0.0
    return (
        float(metrics.get("balanced_accuracy") or 0.0) - complexity_penalty,
        float(metrics.get("f1") or 0.0),
        float(metrics.get("precision") or 0.0),
        float(metrics.get("recall") or 0.0),
    )


def evaluate_rule(
    rows: list[dict[str, Any]],
    feature_name: str,
    class_value: str,
    rule: dict[str, Any],
) -> dict[str, Any]:
    counts = {"tp": 0, "tn": 0, "fp": 0, "fn": 0}
    for record in rows:
        if feature_name not in record.get("features", {}):
            continue
        value = float(record["features"][feature_name])
        predicted_positive = rule_matches(value, rule)
        actual_positive = str(record.get("truth_value") or "") == class_value
        if predicted_positive and actual_positive:
            counts["tp"] += 1
        elif predicted_positive:
            counts["fp"] += 1
        elif actual_positive:
            counts["fn"] += 1
        else:
            counts["tn"] += 1
    return metrics_from_counts(**counts)


def rule_matches(value: float, rule: dict[str, Any]) -> bool:
    kind = rule.get("kind")
    if kind == "at_or_above":
        return value >= float(rule["threshold"])
    if kind == "at_or_below":
        return value <= float(rule["threshold"])
    if kind == "between":
        return float(rule["lower"]) <= value <= float(rule["upper"])
    return False


def metrics_from_counts(tp: int, tn: int, fp: int, fn: int) -> dict[str, Any]:
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    recall_se = math.sqrt(recall * (1.0 - recall) / (tp + fn)) if tp + fn else 0.0
    specificity_se = math.sqrt(specificity * (1.0 - specificity) / (tn + fp)) if tn + fp else 0.0
    balanced_accuracy = (recall + specificity) / 2.0
    balanced_se = 0.5 * math.sqrt(recall_se**2 + specificity_se**2)
    return {
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "balanced_accuracy": balanced_accuracy,
        "balanced_accuracy_ci95": [
            max(0.0, balanced_accuracy - 1.96 * balanced_se),
            min(1.0, balanced_accuracy + 1.96 * balanced_se),
        ],
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
    }


def compact_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    compact = {}
    for key, value in metrics.items():
        if isinstance(value, float):
            compact[key] = round(value, 4)
        elif isinstance(value, list):
            compact[key] = [round(float(item), 4) for item in value]
        else:
            compact[key] = value
    return compact


def compact_rule(rule: dict[str, Any]) -> dict[str, Any]:
    compact = {"kind": str(rule.get("kind") or "")}
    for key in ("threshold", "lower", "upper"):
        if key in rule:
            compact[key] = round(float(rule[key]), 4)
    return compact


def rule_threshold_stability(
    rules: list[dict[str, Any]],
    rows: list[dict[str, Any]],
    feature_name: str,
    dominant_kind: str,
) -> float:
    matching = [rule for rule in rules if rule.get("kind") == dominant_kind]
    if not matching:
        return 0.0
    values = [float(record["features"][feature_name]) for record in rows]
    scale = max(stdev(values), 1e-6)
    if dominant_kind == "between":
        lower_values = [float(rule["lower"]) for rule in matching]
        upper_values = [float(rule["upper"]) for rule in matching]
        spread = percentile(lower_values, 75) - percentile(lower_values, 25)
        spread += percentile(upper_values, 75) - percentile(upper_values, 25)
        spread /= 2.0
    else:
        threshold_values = [float(rule["threshold"]) for rule in matching]
        spread = percentile(threshold_values, 75) - percentile(threshold_values, 25)
    return max(0.0, min(1.0, 1.0 - spread / scale))


def feature_family(feature_name: str) -> str:
    parts = feature_name.split(".")
    if len(parts) >= 3 and parts[0] == "spatial_pair":
        return f"spatial_pair.{parts[1]}"
    signature_name = feature_signature_name(feature_name)
    if signature_name:
        return f"signature.{signature_name}"
    return feature_name


def feature_signature_name(feature_name: str) -> str:
    parts = feature_name.split(".")
    if len(parts) >= 3 and parts[0] in {"wsi", "roi"}:
        return base_signature_name(parts[1])
    if len(parts) >= 4 and parts[0] == "derived" and parts[1] in {"wsi", "roi", "selection"}:
        return base_signature_name(parts[2])
    return ""


def base_signature_name(value: str) -> str:
    name = str(value)
    for suffix in ("_top25_mean", "_top20_mean", "_p99", "_p95", "_p90", "_max"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


def infer_signature_roles(active_signatures: dict[str, Any]) -> dict[str, dict[str, str]]:
    roles = {}
    for name, spec in active_signatures.items():
        if not isinstance(spec, dict):
            continue
        rationale = " ".join(str(spec.get("rationale") or "").split())
        explicit_role = str(spec.get("role") or "").strip().lower().replace("-", "_")
        if explicit_role in {"primary", "supporting", "context", "quality_control"}:
            role = explicit_role
        else:
            lowered_name = str(name).lower()
            lowered = rationale.lower()
            if "control" in lowered_name or any(
                phrase in lowered
                for phrase in (
                    "quality control",
                    "quality-control",
                    "should be excluded",
                    "should be downweighted",
                    "not a direct",
                    "not a primary",
                    "not the primary",
                    "not a score predictor",
                )
            ):
                role = "quality_control"
            elif any(
                phrase in lowered
                for phrase in ("most direct", "direct molecular proxy", "direct biomarker", "primary marker")
            ):
                role = "primary"
            elif "support" in lowered_name or any(
                phrase in lowered
                for phrase in ("supporting", "supports ", "co-elevation", "concordant elevation", "context")
            ):
                role = "supporting"
            else:
                role = "context"
        roles[str(name)] = {"role": role, "rationale": rationale}
    return roles


def signal_role_bonus(role: str) -> float:
    return {
        "primary": 0.035,
        "supporting": 0.015,
        "context": 0.0,
        "unclassified": 0.0,
        "quality_control": -0.02,
    }.get(role, 0.0)


def signal_role_priority(role: str) -> int:
    return {
        "primary": 4,
        "supporting": 3,
        "context": 2,
        "unclassified": 1,
        "quality_control": 0,
    }.get(role, 1)


def summarize_correlated_feature_groups(feature_names: list[str]) -> list[dict[str, Any]]:
    grouped: dict[str, list[str]] = defaultdict(list)
    for feature_name in feature_names:
        grouped[feature_family(feature_name)].append(feature_name)
    return [
        {"signal_family": family, "features": names[:12]}
        for family, names in grouped.items()
        if len(names) > 1
    ][:16]


def canonicalize_case_reasoning(reasoning: Any, options: dict[str, str]) -> str:
    text = short_text(reasoning, 900)
    for letter, class_value in sorted(options.items()):
        if not class_value:
            continue
        value_pattern = re.escape(class_value)
        text = re.sub(
            rf"(?i)\boption\s+{letter}\s*[/:(-]\s*{value_pattern}\s*\)?",
            f"class {class_value}",
            text,
        )
        text = re.sub(rf"(?i){value_pattern}\s*/\s*{letter}\b", class_value, text)
        text = re.sub(rf"(?i)\b{letter}\s*/\s*{value_pattern}", class_value, text)
        text = re.sub(rf"(?i)\boption\s+{letter}\b", f"class {class_value}", text)
        text = re.sub(
            rf"(?i)\b(final[_ ]?answer|answer)\s*(?:is|was|[:=])\s*{letter}\b",
            rf"\1 is {class_value}",
            text,
        )
    return sanitize_policy_text(text, sorted(set(options.values()), key=natural_sort_key))


def self_refine_training_policy(
    llm: LLMWrapper,
    initial_policy: dict[str, Any],
    task_text: str,
    policy_context: str,
    evidence_summary: dict[str, Any],
    max_policy_items: int,
    review_rounds: int,
    checkpoint: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    candidates = [
        assess_policy_candidate(
            candidate_id="draft_0",
            origin="initial_summarizer",
            llm_policy=initial_policy,
            evidence_summary=evidence_summary,
            max_policy_items=max_policy_items,
            sequence=0,
        )
    ]
    review_history: list[dict[str, Any]] = []

    def record_progress(stage: str) -> None:
        if checkpoint is not None:
            checkpoint({
                "stage": stage,
                "candidate_assessments": [
                    {**public_candidate_assessment(candidate),
                     "raw_policy": copy.deepcopy(candidate["raw_policy"]),
                     "normalized_policy": copy.deepcopy(candidate["normalized_policy"])}
                    for candidate in candidates
                ],
                "review_history": copy.deepcopy(review_history),
            })

    record_progress("initial_assessment")

    for review_index in range(max(0, review_rounds)):
        best_before = select_best_policy_candidate(candidates, allow_invalid=True)
        if best_before["converged"] and review_history:
            break
        repair_instructions = normalization_repair_instructions(best_before)
        record_progress(f"review_{review_index + 1}")
        try:
            reviewed_response = llm.review_training_policy(
                task=task_text,
                training_evidence_summary=evidence_summary,
                draft_policy=best_before["normalized_policy"],
                validation_issues=repair_instructions,
                max_policy_items=max_policy_items,
                policy_context=policy_context,
            )
        except Exception as exc:
            review_history.append(
                {
                    "round": review_index + 1,
                    "status": "failed",
                    "base_candidate_id": best_before["candidate_id"],
                    "repair_instructions": repair_instructions,
                    "error": short_text(exc, 500),
                }
            )
            print(
                f"Policy review round {review_index + 1} failed; retrying from the best candidate when possible: {exc}",
                file=sys.stderr,
            )
            record_progress(f"review_{review_index + 1}_failed")
            continue

        reviewed, response_mode, response_issues = materialize_policy_review_response(
            reviewed_response,
            best_before["normalized_policy"],
        )
        candidate = assess_policy_candidate(
            candidate_id=f"review_{review_index + 1}",
            origin=f"review_round_{review_index + 1}",
            llm_policy=reviewed,
            evidence_summary=evidence_summary,
            max_policy_items=max_policy_items,
            sequence=review_index + 1,
        )
        candidate["review_response_mode"] = response_mode
        candidate["review_response_issues"] = response_issues
        if response_issues:
            candidate["raw_structure_issues"] = unique_strings(
                candidate["raw_structure_issues"] + response_issues
            )
            candidate["score"], candidate["score_components"] = score_policy_candidate(
                raw_policy=candidate["raw_policy"],
                evidence_summary=evidence_summary,
                raw_structure_issues=candidate["raw_structure_issues"],
                raw_quality_issues=candidate["raw_quality_issues"],
                normalized_structure_issues=candidate["normalized_structure_issues"],
                normalized_quality_issues=candidate["normalized_quality_issues"],
                semantic_change_count=candidate["semantic_change_count"],
            )
            candidate["eligible"] = False
            candidate["converged"] = False
        candidates.append(candidate)
        status = (
            "accepted"
            if not candidate["raw_structure_issues"] and not response_issues
            else "rejected_invalid_structure"
        )
        best_after = select_best_policy_candidate(candidates, allow_invalid=True)
        review_history.append(
            {
                "round": review_index + 1,
                "status": status,
                "base_candidate_id": best_before["candidate_id"],
                "returned_candidate_id": candidate["candidate_id"],
                "response_mode": response_mode,
                "review_response": reviewed_response,
                "response_issues": response_issues,
                "repair_instructions": repair_instructions,
                "raw_structure_issues": candidate["raw_structure_issues"],
                "raw_quality_issues": candidate["raw_quality_issues"],
                "semantic_repairs_required": candidate["semantic_change_count"],
                "candidate_score": candidate["score"],
                "candidate_converged": candidate["converged"],
                "best_candidate_after_round": best_after["candidate_id"],
            }
        )
        record_progress(f"review_{review_index + 1}_assessed")
        if candidate["converged"]:
            break

    record_progress("final_selection")
    try:
        selected = select_best_policy_candidate(candidates)
    except RuntimeError as exc:
        details = {
            candidate["candidate_id"]: candidate["normalized_structure_issues"] + candidate["normalized_quality_issues"]
            for candidate in candidates
        }
        raise RuntimeError(f"{exc} Candidate validation issues: {details}") from exc
    final_policy, final_validation = normalize_learned_policy(
        llm_policy=selected["normalized_policy"],
        evidence_summary=evidence_summary,
        max_policy_items=max_policy_items,
    )
    final_issues = policy_structure_issues(final_policy) + policy_quality_issues(final_policy, evidence_summary)
    if final_issues:
        raise RuntimeError(f"No policy candidate passed the final quality gate: {final_issues}")
    if int(final_validation.get("semantic_change_count") or 0) != 0:
        raise RuntimeError(
            "The selected normalized candidate was not idempotent under the final policy guard: "
            f"{final_validation}"
        )

    selected_repairs = int(selected.get("semantic_change_count") or 0)
    selection = {
        "automatic": True,
        "selected_candidate_id": selected["candidate_id"],
        "selected_origin": selected["origin"],
        "selected_score": selected["score"],
        "candidate_count": len(candidates),
        "review_rounds_requested": max(0, review_rounds),
        "review_rounds_attempted": len(review_history),
        "raw_llm_candidate_converged": bool(selected["converged"]),
        "deterministic_guard_used_on_selected_candidate": selected_repairs > 0,
        "selected_candidate_semantic_repairs": selected_repairs,
        "quality_gate_passed": True,
        "selection_reason": (
            "Automatically selected the highest-scoring eligible candidate after prioritizing raw candidates "
            "that passed every structural and semantic check without deterministic repair."
        ),
    }
    final_validation = dict(final_validation)
    final_validation.update(
        {
            "selected_candidate_id": selected["candidate_id"],
            "selected_candidate_raw_converged": bool(selected["converged"]),
            "selected_candidate_normalization": selected["normalization_report"],
        }
    )
    return {
        "final_policy": final_policy,
        "final_validation": final_validation,
        "review_history": review_history,
        "candidate_assessments": [public_candidate_assessment(candidate) for candidate in candidates],
        "selection": selection,
    }


def assess_policy_candidate(
    candidate_id: str,
    origin: str,
    llm_policy: Any,
    evidence_summary: dict[str, Any],
    max_policy_items: int,
    sequence: int,
) -> dict[str, Any]:
    raw_policy, signal_audit = materialize_signal_rules(
        unwrap_policy_candidate(llm_policy), evidence_summary, max_policy_items,
    )
    raw_structure_issues = policy_structure_issues(raw_policy)
    raw_quality_issues = policy_quality_issues(raw_policy, evidence_summary)
    normalized_policy, normalization_report = normalize_learned_policy(
        llm_policy=raw_policy,
        evidence_summary=evidence_summary,
        max_policy_items=max_policy_items,
    )
    normalized_structure_issues = policy_structure_issues(normalized_policy)
    normalized_quality_issues = policy_quality_issues(normalized_policy, evidence_summary)
    semantic_change_count = int(normalization_report.get("semantic_change_count") or 0)
    score, score_components = score_policy_candidate(
        raw_policy=raw_policy,
        evidence_summary=evidence_summary,
        raw_structure_issues=raw_structure_issues,
        raw_quality_issues=raw_quality_issues,
        normalized_structure_issues=normalized_structure_issues,
        normalized_quality_issues=normalized_quality_issues,
        semantic_change_count=semantic_change_count,
    )
    return {
        "candidate_id": candidate_id,
        "origin": origin,
        "sequence": sequence,
        "raw_policy": raw_policy,
        "normalized_policy": normalized_policy,
        "raw_structure_issues": raw_structure_issues,
        "raw_quality_issues": raw_quality_issues,
        "normalized_structure_issues": normalized_structure_issues,
        "normalized_quality_issues": normalized_quality_issues,
        "normalization_report": normalization_report,
        "semantic_change_count": semantic_change_count,
        "eligible": not normalized_structure_issues and not normalized_quality_issues,
        "converged": (
            not raw_structure_issues
            and not raw_quality_issues
            and not normalized_structure_issues
            and not normalized_quality_issues
            and semantic_change_count == 0
        ),
        "score": score,
        "score_components": score_components,
        "signal_transfer_audit": signal_audit,
    }


def materialize_policy_review_response(
    response: Any,
    base_policy: dict[str, Any],
) -> tuple[dict[str, Any], str, list[str]]:
    if not isinstance(response, dict):
        return {}, "invalid", ["Reviewer response root is not an object."]

    payload = response
    for wrapper_key in ("reviewed_policy", "final_policy", "policy", "result"):
        nested = payload.get(wrapper_key)
        if isinstance(nested, dict):
            payload = nested
            break

    if "policy_patch" in payload:
        patch = payload.get("policy_patch")
        if not isinstance(patch, dict):
            return {}, "invalid_patch", ["policy_patch is missing or not an object."]
        return merge_policy_patch(base_policy, patch), "merge_patch", policy_patch_issues(patch)

    has_learned = isinstance(payload.get("learned_policy"), dict)
    has_context = isinstance(payload.get("diagnosis_context"), dict)
    if has_learned and has_context:
        return payload, "full_policy", []
    if has_learned or has_context:
        issues = policy_patch_issues(payload)
        return merge_policy_patch(base_policy, payload), "implicit_merge_patch", issues
    return {}, "invalid", ["Reviewer response contains neither a complete policy nor a policy_patch."]


def merge_policy_patch(base_policy: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base_policy)
    learned_patch = patch.get("learned_policy")
    if isinstance(learned_patch, dict):
        learned = merged.setdefault("learned_policy", {})
        if not isinstance(learned, dict):
            learned = {}
            merged["learned_policy"] = learned
        for field in ("summary", "limitations", "signal_decisions"):
            if field in learned_patch:
                learned[field] = copy.deepcopy(learned_patch[field])

    context_patch = patch.get("diagnosis_context")
    if isinstance(context_patch, dict):
        context = merged.setdefault("diagnosis_context", {})
        if not isinstance(context, dict):
            context = {}
            merged["diagnosis_context"] = context
        for field in POLICY_FIELDS:
            if field in context_patch:
                context[field] = copy.deepcopy(context_patch[field])
    return merged


def policy_patch_issues(patch: dict[str, Any]) -> list[str]:
    issues = []
    unknown_top_level = sorted(set(patch) - {"learned_policy", "diagnosis_context"})
    if unknown_top_level:
        issues.append(f"Policy patch contains unsupported top-level keys: {unknown_top_level}")
    learned = patch.get("learned_policy")
    if learned is not None:
        if not isinstance(learned, dict):
            issues.append("learned_policy patch is not an object.")
        else:
            unknown = sorted(set(learned) - {"summary", "limitations", "signal_decisions"})
            if unknown:
                issues.append(f"learned_policy patch contains unsupported keys: {unknown}")
    context = patch.get("diagnosis_context")
    if context is not None:
        if not isinstance(context, dict):
            issues.append("diagnosis_context patch is not an object.")
        else:
            unknown = sorted(set(context) - set(POLICY_FIELDS))
            if unknown:
                issues.append(f"diagnosis_context patch contains unsupported keys: {unknown}")
    return issues


def score_policy_candidate(
    raw_policy: dict[str, Any],
    evidence_summary: dict[str, Any],
    raw_structure_issues: list[str],
    raw_quality_issues: list[str],
    normalized_structure_issues: list[str],
    normalized_quality_issues: list[str],
    semantic_change_count: int,
) -> tuple[float, dict[str, Any]]:
    context = raw_policy.get("diagnosis_context") if isinstance(raw_policy.get("diagnosis_context"), dict) else {}
    learned = raw_policy.get("learned_policy") if isinstance(raw_policy.get("learned_policy"), dict) else {}
    complete_fields = sum(1 for field in POLICY_FIELDS if list_of_strings(context.get(field)))
    class_values = [str(value) for value in evidence_summary.get("class_values", [])]
    covered_classes = sum(
        1
        for class_value in class_values
        if policy_mentions_class(list_of_strings(context.get("class_calibration")), class_value)
    )
    metadata_items = int(bool(str(learned.get("summary") or "").strip())) + int(
        bool(list_of_strings(learned.get("limitations")))
    )
    signature_references = count_available_signature_references(context, evidence_summary)
    multi_item_fields = sum(1 for field in POLICY_FIELDS if len(list_of_strings(context.get(field))) >= 2)
    error_pattern_present = summary_mentions_prediction_error_pattern(
        str(learned.get("summary") or ""), class_values
    )
    converged = (
        not raw_structure_issues
        and not raw_quality_issues
        and not normalized_structure_issues
        and not normalized_quality_issues
        and semantic_change_count == 0
    )
    components = {
        "base": 100.0,
        "complete_policy_fields_bonus": 4.0 * complete_fields,
        "covered_classes_bonus": 5.0 * covered_classes,
        "summary_and_limitations_bonus": 5.0 * metadata_items,
        "evidence_grounding_bonus": 2.0 * min(6, signature_references),
        "policy_depth_bonus": 1.5 * min(8, multi_item_fields),
        "error_pattern_bonus": 8.0 if error_pattern_present else 0.0,
        "raw_structure_penalty": -80.0 * len(raw_structure_issues),
        "raw_quality_penalty": -12.0 * len(raw_quality_issues),
        "deterministic_repair_penalty": -6.0 * semantic_change_count,
        "normalized_gate_penalty": -100.0 * (
            len(normalized_structure_issues) + len(normalized_quality_issues)
        ),
        "clean_convergence_bonus": 200.0 if converged else 0.0,
    }
    signal_audit = signal_transfer_audit(raw_policy, evidence_summary)
    if signal_audit.get("enabled"):
        count = max(1, int(signal_audit.get("candidate_count") or 0))
        components["signal_coverage_bonus"] = 30.0 * int(signal_audit.get("covered_count") or 0) / count
        components["signal_transfer_issue_penalty"] = -15.0 * len(signal_audit["issues"])
    score = round(sum(float(value) for value in components.values()), 3)
    components.update(
        {
            "complete_policy_fields": complete_fields,
            "total_policy_fields": len(POLICY_FIELDS),
            "covered_classes": covered_classes,
            "total_classes": len(class_values),
            "available_signature_references": signature_references,
            "multi_item_policy_fields": multi_item_fields,
            "prediction_error_pattern_present": error_pattern_present,
        }
    )
    return score, components


def select_best_policy_candidate(candidates: list[dict[str, Any]], allow_invalid: bool = False) -> dict[str, Any]:
    eligible = [candidate for candidate in candidates if candidate.get("eligible")]
    if not eligible:
        if not allow_invalid:
            raise RuntimeError("Policy learner produced no candidate that passed the normalized quality gate.")
        eligible = candidates
    return max(
        eligible,
        key=lambda candidate: (
            bool(candidate.get("converged")),
            float(candidate.get("score") or 0.0),
            -int(candidate.get("semantic_change_count") or 0),
            -int(candidate.get("sequence") or 0),
        ),
    )


def normalization_repair_instructions(candidate: dict[str, Any]) -> list[str]:
    report = candidate.get("normalization_report") if isinstance(candidate.get("normalization_report"), dict) else {}
    instructions = list(candidate.get("raw_structure_issues") or []) + list(candidate.get("raw_quality_issues") or [])
    if report.get("sanitized_text_items"):
        instructions.append("Remove every fixed option-letter binding and return already-sanitized option-neutral wording.")
    if report.get("removed_molecular_caption_items"):
        instructions.append("Rewrite caption_guidance so it requests visible H&E morphology and tissue suitability only.")
    if report.get("removed_unsupported_wsi_scope_items"):
        instructions.append("Do not describe global whole-slide statistics as tumor-restricted or QC-filtered.")
    if report.get("removed_unavailable_modality_sentences"):
        instructions.append("Remove every rule that requires IHC, ISH, staining, direct assays, or other unavailable modalities.")
    if report.get("rewritten_output_mapping_items") or report.get("sufficiency_contract_added"):
        instructions.append(
            "Make sufficiency_policy restrict only final_answer to the dynamically mapped current-case option identifier while preserving reasoning and ROI citations."
        )
    if report.get("deterministic_class_rules_added"):
        instructions.append(
            "Write an explicit evidence-grounded Class <value>: calibration bullet for each missing class: "
            f"{report['deterministic_class_rules_added']}."
        )
    if report.get("fallback_fields_added"):
        instructions.append(
            "Return substantive task-specific content for every policy field that the deterministic guard had to supply: "
            f"{report['fallback_fields_added']}."
        )
    if report.get("answer_mapping_policy_replaced"):
        instructions.append(
            "Provide an option-neutral answer_mapping_policy that chooses class content first and maps it to the current case option text at runtime."
        )
    if report.get("summary_fallback_added") or report.get("limitations_fallback_added"):
        instructions.append("Provide a training-evidence summary and explicit limitations instead of relying on fallback text.")
    if report.get("signature_grounding_item_added"):
        instructions.append(
            "Name and correctly role the task-specific signatures or genes actually available in the training evidence."
        )
    if report.get("prediction_bias_summary_added"):
        instructions.append(
            "State the class-specific overprediction, underprediction, or dominant confusion learned from the training results."
        )
    if report.get("multi_round_summary_added"):
        instructions.append(
            "State the number of chronological rounds and unique cases, the round accuracy trajectory versus majority baselines, and the observed improvements, regressions, persistent errors, and instability."
        )
    if report.get("policy_history_summary_added"):
        instructions.append(
            "State how many historical policy snapshots were recovered and compare changed-policy transitions with their paired recoveries and regressions without claiming causality."
        )
    if report.get("signature_scale_guard_added"):
        instructions.append(
            "State explicitly that raw magnitudes are not comparable across different Signatures and use within-Signature cohort-relative directions."
        )
    if report.get("topology_confound_guard_added"):
        instructions.append(
            "Exclude the flagged topology features from executable evidence because they track tissue extent or total patch count."
        )
    if report.get("joint_panel_summary_added"):
        instructions.append(
            "Report whether fold-internal joint-panel evidence improved over the current agent; do not copy the diagnostic panel model into inference."
        )
    if report.get("catalog_drift_limitation_added"):
        instructions.append(
            "State that multiple exact signature catalogs occurred and that minority/changed-catalog numeric thresholds do not transfer."
        )
    if report.get("removed_unstable_subsample_rule_items"):
        instructions.append(
            "Remove every executable use of class-feature rules rejected by repeated training subsampling; "
            "use only the stable replacement rules supplied by the deterministic guard. Rejected uses were: "
            f"{report.get('removed_unstable_subsample_rule_uses', [])}."
        )
    instructions.append(
        "Return the complete policy object, preserve all valid repairs in the supplied draft, and make the raw response pass every check without deterministic modification."
    )
    return unique_strings(instructions)


def public_candidate_assessment(candidate: dict[str, Any]) -> dict[str, Any]:
    return {
        "candidate_id": candidate.get("candidate_id"),
        "origin": candidate.get("origin"),
        "eligible": candidate.get("eligible"),
        "converged": candidate.get("converged"),
        "score": candidate.get("score"),
        "score_components": candidate.get("score_components"),
        "raw_structure_issues": candidate.get("raw_structure_issues"),
        "raw_quality_issues": candidate.get("raw_quality_issues"),
        "normalized_structure_issues": candidate.get("normalized_structure_issues"),
        "normalized_quality_issues": candidate.get("normalized_quality_issues"),
        "semantic_change_count": candidate.get("semantic_change_count"),
        "normalization_report": candidate.get("normalization_report"),
        "review_response_mode": candidate.get("review_response_mode"),
        "review_response_issues": candidate.get("review_response_issues"),
        "signal_transfer_audit": candidate.get("signal_transfer_audit"),
    }


def unwrap_policy_candidate(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {}
    if "learned_policy" in value or "diagnosis_context" in value:
        return value
    for key in ("reviewed_policy", "final_policy", "policy", "result"):
        nested = value.get(key)
        if isinstance(nested, dict) and ("learned_policy" in nested or "diagnosis_context" in nested):
            return nested
    return value


def policy_structure_issues(llm_policy: Any) -> list[str]:
    if not isinstance(llm_policy, dict):
        return ["Policy root is not an object."]
    issues = []
    if not isinstance(llm_policy.get("learned_policy"), dict):
        issues.append("learned_policy is missing or not an object.")
    context = llm_policy.get("diagnosis_context")
    if not isinstance(context, dict):
        issues.append("diagnosis_context is missing or not an object.")
    elif len([field for field in POLICY_FIELDS if field in context]) < 3:
        issues.append("diagnosis_context contains fewer than three recognized policy fields.")
    return issues


def policy_quality_issues(llm_policy: dict[str, Any], evidence_summary: dict[str, Any]) -> list[str]:
    issues = []
    if not isinstance(llm_policy, dict):
        return ["Policy root is not a JSON object."]
    class_values = [str(value) for value in evidence_summary.get("class_values", [])]
    violations = find_option_identifier_violations(llm_policy, class_values)
    if violations:
        issues.append(f"Policy contains per-case option-letter references: {violations[:6]}")
    learned = llm_policy.get("learned_policy")
    if not isinstance(learned, dict):
        issues.append("learned_policy is missing or not an object.")
    else:
        if not str(learned.get("summary") or "").strip():
            issues.append("learned_policy.summary is missing or empty.")
        if not list_of_strings(learned.get("limitations")):
            issues.append("learned_policy.limitations is missing or empty.")
    context = llm_policy.get("diagnosis_context")
    if not isinstance(context, dict):
        return issues + ["diagnosis_context is missing or not an object."]
    for field in POLICY_FIELDS:
        if not list_of_strings(context.get(field)):
            issues.append(f"diagnosis_context.{field} is missing or empty.")
    calibration = list_of_strings(context.get("class_calibration"))
    missing_classes = [value for value in class_values if not policy_mentions_class(calibration, value)]
    if missing_classes:
        issues.append(f"class_calibration does not cover class values: {missing_classes}")
    if not has_dynamic_answer_mapping(context):
        issues.append(
            "diagnosis_context.answer_mapping_policy must choose by class content and dynamically map to the current case option identifier."
        )
    if not has_sufficiency_output_contract(context):
        issues.append(
            "diagnosis_context.sufficiency_policy must restrict final_answer to the dynamically mapped current-case option identifier while preserving reasoning and ROI citations."
        )
    invalid_captions = [
        item for item in list_of_strings(context.get("caption_guidance"))
        if is_molecular_caption_guidance(item, evidence_summary)
    ]
    if invalid_captions:
        issues.append(
            f"caption_guidance asks the image-only H&E captioner about molecular/class evidence: {invalid_captions[:4]}"
        )
    output_conflicts = [
        item for item in list_of_strings(context.get("sufficiency_policy"))
        if conflicts_with_dynamic_answer_mapping(item, class_values)
    ]
    if output_conflicts:
        issues.append(f"sufficiency_policy conflicts with dynamic option mapping: {output_conflicts[:4]}")
    scope_claims = [
        item for item in collect_strings(context)
        if has_unsupported_wsi_scope_claim(item)
    ]
    if scope_claims:
        issues.append(f"Policy incorrectly describes global WSI statistics as tumor/QC restricted: {scope_claims[:4]}")
    unavailable_modality_claims = [
        item for item in collect_strings(context)
        if uses_unavailable_assay_evidence(item)
    ]
    if unavailable_modality_claims:
        issues.append(
            f"Policy requires evidence modalities unavailable to this H&E/STPath pipeline: {unavailable_modality_claims[:4]}"
        )
    if evidence_summary.get("active_signatures") and not context_mentions_available_signature(context, evidence_summary):
        issues.append(
            "Policy does not name any available task-specific STPath signature or gene in its molecular evidence rules."
        )
    if requires_signature_scale_guard(evidence_summary) and not has_signature_scale_guard(context):
        issues.append(
            "signature_guidance does not prohibit raw-magnitude comparison across different Signatures or require within-Signature cohort-relative interpretation."
        )
    if topology_confound_features(evidence_summary) and not has_topology_confound_guard(context):
        issues.append(
            "Policy does not exclude topology features flagged as tissue-extent/patch-count confounds."
        )
    summary_text = str(learned.get("summary") or "") if isinstance(learned, dict) else ""
    if joint_panel_was_computed(evidence_summary) and not summary_mentions_joint_panel(summary_text):
        issues.append(
            "learned_policy.summary does not report the fold-internal joint-panel result relative to the current agent."
        )
    if has_material_prediction_bias(evidence_summary) and not summary_mentions_prediction_error_pattern(
        summary_text, class_values
    ):
        issues.append(
            "learned_policy.summary does not state the observed class-specific prediction bias or dominant error pattern."
        )
    if has_multi_round_evidence(evidence_summary) and not summary_mentions_multi_round_evidence(
        summary_text, evidence_summary
    ):
        issues.append(
            "learned_policy.summary does not report the multi-round accuracy trajectory, unique-case basis, and improvement/regression pattern."
        )
    if has_round_policy_history(evidence_summary) and not summary_mentions_policy_history(
        summary_text, evidence_summary
    ):
        issues.append(
            "learned_policy.summary does not compare historical policy changes with paired recoveries and regressions."
        )
    unstable_rule_uses = find_unstable_subsample_rule_uses(context, evidence_summary)
    if unstable_rule_uses:
        issues.append(
            "Policy uses rules rejected by repeated training subsampling in executable fields: "
            f"{unstable_rule_uses[:6]}"
        )
    issues.extend(signal_transfer_audit(llm_policy, evidence_summary, require_rules=True)["issues"])
    return issues


def find_unstable_subsample_rule_uses(
    context: dict[str, Any], evidence_summary: dict[str, Any],
) -> list[dict[str, str]]:
    rejected = rejected_subsample_rule_pairs(evidence_summary)
    uses = []
    executable_fields = ("class_calibration", "decision_rules", "uncertainty_policy")
    for field in executable_fields:
        for item in list_of_strings(context.get(field)):
            for class_value, feature in unstable_subsample_rule_matches(item, rejected):
                uses.append({
                    "field": field,
                    "class_value": class_value,
                    "feature": feature,
                })
    return uses


def rejected_subsample_rule_pairs(
    evidence_summary: dict[str, Any],
) -> set[tuple[str, str]]:
    analysis = evidence_summary.get("feature_analysis", {})
    rejected: set[tuple[str, str]] = set()
    stability = analysis.get("training_subsample_stability", {}) if isinstance(analysis, dict) else {}
    for item in stability.get("rejected_rules", []) if isinstance(stability, dict) else []:
        rejected.add((str(item.get("class_value") or ""), str(item.get("feature") or "")))
    transfer = analysis.get("signal_transfer", {}) if isinstance(analysis, dict) else {}
    for item in transfer.get("candidates", []) if isinstance(transfer, dict) else []:
        subsample = item.get("subsample_stability", {})
        if (
            isinstance(subsample, dict)
            and subsample.get("enabled")
            and not subsample.get("eligible_for_runtime_rule")
        ):
            rejected.add((str(item.get("class_value") or ""), str(item.get("feature") or "")))
    return {
        (class_value, feature)
        for class_value, feature in rejected
        if class_value and feature
    }


def unstable_subsample_rule_matches(
    item: str,
    rejected_pairs: set[tuple[str, str]],
) -> list[tuple[str, str]]:
    target_classes = policy_item_target_classes(
        item,
        {class_value for class_value, _ in rejected_pairs},
    )
    return [
        (class_value, feature)
        for class_value, feature in sorted(rejected_pairs)
        if class_value in target_classes and feature in item
    ]


def policy_item_target_classes(item: str, class_values: set[str]) -> set[str]:
    text = " ".join(str(item or "").split())
    prefix_targets = set()
    for class_value in class_values:
        token = re.escape(class_value)
        explicit_prefix = re.search(
            rf"(?i)^(?:training signal rules for\s+)?class\s+{token}\s*:",
            text,
        ) or re.search(
            rf"(?i)^for\s+class\s+{token}(?:\s*[:,]|\s+when\b)",
            text,
        )
        if explicit_prefix:
            prefix_targets.add(class_value)
    if prefix_targets:
        return prefix_targets

    targets = set()
    for class_value in class_values:
        token = re.escape(class_value)
        positive_action = re.search(
            rf"(?i)\b(?:support(?:s|ing)?(?:\s+for)?|favor(?:s|ing)?|choose|select|assign|"
            rf"classify\s+as|call|consider)\s+(?:the\s+)?(?:class\s+)?{token}(?=$|[\s,.;:])",
            text,
        )
        if positive_action:
            targets.add(class_value)
    return targets


def requires_signature_scale_guard(evidence_summary: dict[str, Any]) -> bool:
    active_signatures = evidence_summary.get("active_signatures")
    scale_analysis = evidence_summary.get("feature_analysis", {}).get("signature_scale_analysis", {})
    return (
        isinstance(active_signatures, dict)
        and len(active_signatures) >= 2
        and isinstance(scale_analysis, dict)
        and scale_analysis.get("cross_signature_raw_value_comparison_valid") is False
    )


def has_signature_scale_guard(context: dict[str, Any]) -> bool:
    text = " ".join(list_of_strings(context.get("signature_guidance"))).lower()
    relative = any(
        phrase in text
        for phrase in ("within-signature", "within signature", "its own", "each signature")
    )
    incomparable = any(
        phrase in text
        for phrase in ("not comparable", "not directly comparable", "do not compare", "different signatures")
    )
    return relative and incomparable


def topology_confound_features(evidence_summary: dict[str, Any]) -> list[str]:
    analysis = evidence_summary.get("feature_analysis", {}).get("topology_confound_analysis", {})
    if not isinstance(analysis, dict):
        return []
    return [
        str(item.get("feature") or "")
        for item in analysis.get("potential_tissue_extent_confounds", [])
        if isinstance(item, dict) and str(item.get("feature") or "")
    ]


def has_topology_confound_guard(context: dict[str, Any]) -> bool:
    text = " ".join(collect_strings(context)).lower()
    topology_term = "topolog" in text or "spatial" in text
    extent_term = any(
        phrase in text
        for phrase in ("patch count", "tissue extent", "tissue area", "sampling density")
    )
    exclusion_term = any(
        phrase in text
        for phrase in ("do not use", "exclude", "downweight", "confound")
    )
    return topology_term and extent_term and exclusion_term


def joint_panel_result(evidence_summary: dict[str, Any]) -> dict[str, Any]:
    panel = evidence_summary.get("feature_analysis", {}).get("joint_panel_validation", {})
    return panel if isinstance(panel, dict) else {}


def joint_panel_was_computed(evidence_summary: dict[str, Any]) -> bool:
    return joint_panel_result(evidence_summary).get("status") == "computed"


def summary_mentions_joint_panel(summary: str) -> bool:
    text = str(summary or "").lower()
    panel_term = any(term in text for term in ("joint", "panel", "multivariate", "combined signal"))
    comparison_term = any(term in text for term in ("current agent", "baseline", "increment", "balanced accuracy"))
    return panel_term and comparison_term


def deterministic_joint_panel_summary(evidence_summary: dict[str, Any]) -> str:
    panel = joint_panel_result(evidence_summary)
    cv_balanced = panel.get("cv_metrics", {}).get("balanced_accuracy")
    agent_balanced = panel.get("current_agent_metrics", {}).get("balanced_accuracy")
    delta = panel.get("delta_balanced_accuracy_vs_current_agent")
    assessment = str(panel.get("incremental_signal_assessment") or "unclassified")
    if all(is_finite_number(value) for value in (cv_balanced, agent_balanced, delta)):
        return (
            "Fold-internal joint-panel analysis reached balanced accuracy "
            f"{float(cv_balanced):.3f} versus {float(agent_balanced):.3f} for the current agent "
            f"(delta {float(delta):+.3f}; {assessment}); this is internal incremental evidence, not an inference classifier."
        )
    return (
        f"Fold-internal joint-panel analysis was assessed as {assessment} relative to the current agent; "
        "it is internal incremental evidence, not an inference classifier."
    )


def normalize_learned_policy(
    llm_policy: dict[str, Any],
    evidence_summary: dict[str, Any],
    max_policy_items: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    llm_policy, compiled_signal_audit = materialize_signal_rules(llm_policy, evidence_summary, max_policy_items)
    class_values = [str(value) for value in evidence_summary.get("class_values", [])]
    issues_before = policy_quality_issues(llm_policy, evidence_summary)
    learned = llm_policy.get("learned_policy") if isinstance(llm_policy.get("learned_policy"), dict) else {}
    raw_context = llm_policy.get("diagnosis_context") if isinstance(llm_policy.get("diagnosis_context"), dict) else {}
    changes = 0
    removed_molecular_caption_items = 0
    removed_unsupported_wsi_scope_items = 0
    removed_unavailable_modality_sentences = 0
    rewritten_output_items = 0
    fallback_fields_added: list[str] = []
    answer_mapping_policy_replaced = 0
    sufficiency_contract_added = 0
    summary_fallback_added = 0
    limitations_fallback_added = 0
    scope_clarification_added = 0
    signature_grounding_item_added = 0
    prediction_bias_summary_added = 0
    multi_round_summary_added = 0
    policy_history_summary_added = 0
    signature_scale_guard_added = 0
    topology_confound_guard_added = 0
    joint_panel_summary_added = 0
    catalog_drift_limitation_added = 0
    removed_unstable_subsample_rule_items = 0
    removed_unstable_subsample_rule_uses: list[dict[str, str]] = []
    replaced_unstable_subsample_rule_classes: list[str] = []
    rejected_subsample_pairs = rejected_subsample_rule_pairs(evidence_summary)
    unstable_classes_by_field: dict[str, set[str]] = defaultdict(set)

    summary, changed = sanitize_policy_value(learned.get("summary"), class_values)
    changes += changed
    limitations = []
    for item in list_of_strings(learned.get("limitations")):
        cleaned, changed = sanitize_policy_value(item, class_values)
        changes += changed
        if cleaned:
            limitations.append(str(cleaned))

    context: dict[str, list[str]] = {}
    for field in POLICY_FIELDS:
        cleaned_items = []
        for item in list_of_strings(raw_context.get(field)):
            cleaned, changed = sanitize_policy_value(item, class_values)
            changes += changed
            cleaned, removed_sentences = remove_unavailable_modality_sentences(str(cleaned))
            removed_unavailable_modality_sentences += removed_sentences
            if field == "caption_guidance" and is_molecular_caption_guidance(str(cleaned), evidence_summary):
                removed_molecular_caption_items += 1
                continue
            if has_unsupported_wsi_scope_claim(str(cleaned)):
                removed_unsupported_wsi_scope_items += 1
                continue
            if field == "sufficiency_policy":
                rewritten = rewrite_sufficiency_output_wording(str(cleaned), class_values)
                if rewritten != cleaned:
                    rewritten_output_items += 1
                cleaned = rewritten
            if field == "sufficiency_policy" and conflicts_with_dynamic_answer_mapping(str(cleaned), class_values):
                cleaned = canonical_sufficiency_output_policy()
                rewritten_output_items += 1
            unstable_matches = (
                unstable_subsample_rule_matches(str(cleaned), rejected_subsample_pairs)
                if field in {"class_calibration", "decision_rules", "uncertainty_policy"}
                else []
            )
            if unstable_matches:
                removed_unstable_subsample_rule_items += 1
                for class_value, feature in unstable_matches:
                    unstable_classes_by_field[field].add(class_value)
                    removed_unstable_subsample_rule_uses.append({
                        "field": field,
                        "class_value": class_value,
                        "feature": feature,
                    })
                continue
            if cleaned:
                cleaned_items.append(str(cleaned))
        limit = max(max_policy_items, len(class_values)) if field == "class_calibration" else max_policy_items
        if cleaned_items:
            context[field] = unique_strings(cleaned_items)[: max(1, limit)]

    deterministic_rules_added = []
    calibration = context.setdefault("class_calibration", [])
    for class_value in class_values:
        if policy_mentions_class(calibration, class_value):
            continue
        calibration.append(deterministic_class_calibration(class_value, evidence_summary))
        deterministic_rules_added.append(class_value)
    calibration_limit = max(max_policy_items, len(class_values))
    class_entries = [
        item for item in unique_strings(calibration)
        if any(policy_mentions_class([item], class_value) for class_value in class_values)
    ]
    other_entries = [item for item in unique_strings(calibration) if item not in class_entries]
    context["class_calibration"] = (class_entries + other_entries)[:calibration_limit]
    if not context["class_calibration"]:
        context["class_calibration"] = [
            "No class-specific calibration is available; require convergent evidence and explicitly report weak support."
        ]
        fallback_fields_added.append("class_calibration")

    if not context.get("evidence_hierarchy"):
        context["evidence_hierarchy"] = [
            "Prioritize reproducible whole-slide central-distribution signals, then concordant spatially separated tumor-rich ROI signals, and use morphology or control signatures for tissue validity and confounding checks."
        ]
        fallback_fields_added.append("evidence_hierarchy")
    if context.get("decision_rules"):
        for class_value in sorted(
            unstable_classes_by_field.get("decision_rules", set()),
            key=natural_sort_key,
        ):
            if any(
                re.search(re.escape(class_value), item, re.IGNORECASE)
                for item in context["decision_rules"]
            ):
                continue
            context["decision_rules"].append(
                deterministic_decision_rule(class_value, evidence_summary)
            )
            replaced_unstable_subsample_rule_classes.append(class_value)
    if not context.get("decision_rules"):
        context["decision_rules"] = [
            deterministic_decision_rule(class_value, evidence_summary)
            for class_value in class_values
        ][: max(1, max(max_policy_items, len(class_values)))]
        replaced_unstable_subsample_rule_classes.extend(
            class_value
            for class_value in sorted(
                unstable_classes_by_field.get("decision_rules", set()),
                key=natural_sort_key,
            )
            if class_value in class_values
            and class_value not in replaced_unstable_subsample_rule_classes
        )
        if not context["decision_rules"]:
            context["decision_rules"] = [
                "Compare the available independent evidence families and choose the class with the strongest convergent support."
            ]
        fallback_fields_added.append("decision_rules")
    if not context.get("uncertainty_policy"):
        context["uncertainty_policy"] = [
            "Treat cross-validated univariate thresholds as approximate cohort calibration only; when several classes overlap or independent signal families disagree, prefer the least contradicted class and state that the proxy is indeterminate."
        ]
        fallback_fields_added.append("uncertainty_policy")
    if removed_unsupported_wsi_scope_items:
        context.setdefault("evidence_hierarchy", []).append(
            "Treat global whole-slide percentiles as coverage evidence across all analyzed tissue patches; interpret them alongside separately validated tumor-rich ROI and quality-control evidence rather than calling the WSI statistics tumor-restricted."
        )
        scope_clarification_added = 1
    if not context.get("caption_guidance"):
        context["caption_guidance"] = [
            "Describe only directly visible H&E morphology, including viable tumor content, architecture, cytologic grade cues, stroma, immune infiltrate, necrosis, and artifact.",
            "State whether the ROI is representative viable tumor or is tumor-poor, stroma-dominant, immune-dominant, necrotic, or artifact-limited.",
        ]
        fallback_fields_added.append("caption_guidance")
    if not context.get("morphology_focus"):
        context["morphology_focus"] = [
            "Use directly visible H&E morphology to identify representative viable lesional tissue and to recognize stroma, inflammation, necrosis, and artifact that can confound proxy evidence."
        ]
        fallback_fields_added.append("morphology_focus")
    if not context.get("signature_guidance"):
        context["signature_guidance"] = [
            "Interpret only the available STPath-predicted signatures as uncalibrated expression proxies; compare central whole-slide distributions with repeated suitable ROI evidence and do not let one hotspot determine the class."
        ]
        fallback_fields_added.append("signature_guidance")
    if not context.get("conflict_policy"):
        context["conflict_policy"] = [
            "Downweight proxy evidence from unsuitable or confounded ROI and preserve explicit uncertainty when independent evidence families disagree."
        ]
        fallback_fields_added.append("conflict_policy")
    if not context.get("contrastive_evidence"):
        context["contrastive_evidence"] = [
            "Compare support for the leading class against the strongest competing class, including both repeated supporting patterns and contradictory or missing evidence."
        ]
        fallback_fields_added.append("contrastive_evidence")
    if evidence_summary.get("active_signatures") and not context_mentions_available_signature(context, evidence_summary):
        context.setdefault("signature_guidance", []).append(
            deterministic_signature_grounding_policy(evidence_summary)
        )
        signature_grounding_item_added = 1
    if requires_signature_scale_guard(evidence_summary) and not has_signature_scale_guard(context):
        scale_guard = (
            "Compare every Signature only with its own training-cohort distribution; raw magnitudes from "
            "different Signatures are not directly comparable, so combine only within-Signature relative directions."
        )
        context["signature_guidance"] = unique_strings(
            [scale_guard] + context.get("signature_guidance", [])
        )
        signature_scale_guard_added = 1
    if topology_confound_features(evidence_summary) and not has_topology_confound_guard(context):
        topology_guard = (
            "Do not use topology features flagged by the learner as tissue-extent confounds in an executable "
            "decision rule; total patch count and sampling density are quality variables, not disease topology."
        )
        context["conflict_policy"] = unique_strings(
            [topology_guard] + context.get("conflict_policy", [])
        )
        topology_confound_guard_added = 1
    if not has_dynamic_answer_mapping(context):
        context["answer_mapping_policy"] = [canonical_answer_mapping_policy()]
        answer_mapping_policy_replaced = 1
        if "answer_mapping_policy" not in fallback_fields_added:
            fallback_fields_added.append("answer_mapping_policy")
    if not has_sufficiency_output_contract(context):
        context.setdefault("sufficiency_policy", []).append(canonical_sufficiency_output_policy())
        context["sufficiency_policy"] = unique_strings(context["sufficiency_policy"])[-max(1, max_policy_items) :]
        sufficiency_contract_added = 1
        if "sufficiency_policy" not in fallback_fields_added:
            fallback_fields_added.append("sufficiency_policy")

    for field in POLICY_FIELDS:
        if field in context:
            limit = max(max_policy_items, len(class_values)) if field == "class_calibration" else max_policy_items
            context[field] = unique_strings(context[field])[: max(1, limit)]

    if not summary:
        summary = "Training-set policy learned from class-balanced intermediate evidence."
        summary_fallback_added = 1
    if has_material_prediction_bias(evidence_summary) and not summary_mentions_prediction_error_pattern(
        str(summary), class_values
    ):
        summary = f"{str(summary).rstrip()} {deterministic_prediction_bias_summary(evidence_summary)}".strip()
        prediction_bias_summary_added = 1
    if has_multi_round_evidence(evidence_summary) and not summary_mentions_multi_round_evidence(
        str(summary), evidence_summary
    ):
        summary = f"{str(summary).rstrip()} {deterministic_multi_round_summary(evidence_summary)}".strip()
        multi_round_summary_added = 1
    if has_round_policy_history(evidence_summary) and not summary_mentions_policy_history(
        str(summary), evidence_summary
    ):
        summary = f"{str(summary).rstrip()} {deterministic_policy_history_summary(evidence_summary)}".strip()
        policy_history_summary_added = 1
    if joint_panel_was_computed(evidence_summary) and not summary_mentions_joint_panel(str(summary)):
        summary = f"{str(summary).rstrip()} {deterministic_joint_panel_summary(evidence_summary)}".strip()
        joint_panel_summary_added = 1
    catalog_analysis = evidence_summary.get("signature_catalog_analysis")
    if (
        isinstance(catalog_analysis, dict)
        and int(catalog_analysis.get("distinct_catalog_count") or 0) > 1
        and not any("catalog" in item.lower() for item in limitations)
    ):
        limitations.append(
            "Multiple exact Signature catalogs occurred in training; numeric calibration uses only the dominant definition and does not transfer to minority or changed catalogs."
        )
        catalog_drift_limitation_added = 1
    if not limitations:
        limitations = [
            "Training-derived associations and cross-validated univariate rules are cohort calibration clues, not validated clinical cutoffs."
        ]
        limitations_fallback_added = 1

    normalized = {
        "learned_policy": {
            "summary": str(summary),
            "limitations": unique_strings(limitations)[: max(1, max_policy_items)],
            **({"signal_decisions": copy.deepcopy(learned["signal_decisions"])}
               if isinstance(learned.get("signal_decisions"), list) else {}),
        },
        "diagnosis_context": context,
    }
    issues_after = policy_quality_issues(normalized, evidence_summary)
    semantic_change_count = (
        changes
        + removed_molecular_caption_items
        + removed_unsupported_wsi_scope_items
        + removed_unavailable_modality_sentences
        + rewritten_output_items
        + len(deterministic_rules_added)
        + len(fallback_fields_added)
        + answer_mapping_policy_replaced
        + sufficiency_contract_added
        + summary_fallback_added
        + limitations_fallback_added
        + scope_clarification_added
        + signature_grounding_item_added
        + prediction_bias_summary_added
        + multi_round_summary_added
        + policy_history_summary_added
        + signature_scale_guard_added
        + topology_confound_guard_added
        + joint_panel_summary_added
        + catalog_drift_limitation_added
        + removed_unstable_subsample_rule_items
        + len(replaced_unstable_subsample_rule_classes)
    )
    return normalized, {
        "status": "passed" if not issues_after else "passed_with_warnings",
        "issues_before_normalization": issues_before,
        "issues_after_normalization": issues_after,
        "sanitized_text_items": changes,
        "removed_molecular_caption_items": removed_molecular_caption_items,
        "removed_unsupported_wsi_scope_items": removed_unsupported_wsi_scope_items,
        "removed_unavailable_modality_sentences": removed_unavailable_modality_sentences,
        "rewritten_output_mapping_items": rewritten_output_items,
        "deterministic_class_rules_added": deterministic_rules_added,
        "fallback_fields_added": unique_strings(fallback_fields_added),
        "answer_mapping_policy_replaced": answer_mapping_policy_replaced,
        "sufficiency_contract_added": sufficiency_contract_added,
        "summary_fallback_added": summary_fallback_added,
        "limitations_fallback_added": limitations_fallback_added,
        "scope_clarification_added": scope_clarification_added,
        "signature_grounding_item_added": signature_grounding_item_added,
        "prediction_bias_summary_added": prediction_bias_summary_added,
        "multi_round_summary_added": multi_round_summary_added,
        "policy_history_summary_added": policy_history_summary_added,
        "signature_scale_guard_added": signature_scale_guard_added,
        "topology_confound_guard_added": topology_confound_guard_added,
        "joint_panel_summary_added": joint_panel_summary_added,
        "catalog_drift_limitation_added": catalog_drift_limitation_added,
        "removed_unstable_subsample_rule_items": removed_unstable_subsample_rule_items,
        "removed_unstable_subsample_rule_uses": removed_unstable_subsample_rule_uses,
        "replaced_unstable_subsample_rule_classes": replaced_unstable_subsample_rule_classes,
        "semantic_change_count": semantic_change_count,
        "signal_transfer_audit": compiled_signal_audit,
        "covered_class_values": [
            value for value in class_values if policy_mentions_class(context.get("class_calibration", []), value)
        ],
    }


def deterministic_class_calibration(class_value: str, evidence_summary: dict[str, Any]) -> str:
    rules = evidence_summary.get("feature_analysis", {}).get("cross_validated_class_rules", {}).get(class_value, [])
    support = evidence_summary.get("label_value_counts", {}).get(class_value, 0)
    if not rules:
        return (
            f"Class {class_value}: training support n={support}; no stable single-feature boundary was found, "
            "so require convergent evidence and do not infer this class from one hotspot or morphology alone."
        )
    rule = preferred_primary_rule(rules)
    cv = rule.get("cv_metrics", {})
    calibration_kind = "primary-signal single-feature calibration" if rule.get("signal_role") == "primary" else "strongest available single-feature calibration"
    text = (
        f"Class {class_value}: training support n={support}; {calibration_kind} was "
        f"{format_rule_expression(rule)} with cross-validated balanced accuracy "
        f"{float(cv.get('balanced_accuracy') or 0.0):.2f}, recall {float(cv.get('recall') or 0.0):.2f}, "
        f"and specificity {float(cv.get('specificity') or 0.0):.2f} ({rule.get('reliability', 'weak')} reliability). "
    )
    if rule.get("signal_role") == "primary":
        text += "This is the strongest available primary-signal rule, but it remains cohort calibration rather than a standalone classifier."
    else:
        text += "No primary signal rule was available; treat this association as supporting evidence only, never as a standalone classifier."
    return text


def context_mentions_available_signature(context: dict[str, Any], evidence_summary: dict[str, Any]) -> bool:
    return count_available_signature_references(context, evidence_summary) > 0


def count_available_signature_references(context: dict[str, Any], evidence_summary: dict[str, Any]) -> int:
    fields = (
        "signature_guidance",
        "conflict_policy",
        "evidence_hierarchy",
        "class_calibration",
        "decision_rules",
        "uncertainty_policy",
        "contrastive_evidence",
    )
    text = " ".join(item for field in fields for item in list_of_strings(context.get(field)))
    matched = 0
    for token in available_signature_reference_tokens(evidence_summary):
        variants = unique_strings(
            [
                token,
                token.replace("_", " "),
                token.replace("_", "-"),
            ]
        )
        if any(
            re.search(rf"(?i)(?<![A-Za-z0-9]){re.escape(variant)}(?![A-Za-z0-9])", text)
            for variant in variants
            if variant
        ):
            matched += 1
    return matched


def available_signature_reference_tokens(evidence_summary: dict[str, Any]) -> list[str]:
    active = evidence_summary.get("active_signatures")
    if not isinstance(active, dict):
        return []
    roles = evidence_summary.get("signature_roles")
    roles = roles if isinstance(roles, dict) else {}
    ordered_names = sorted(
        (str(name) for name in active),
        key=lambda name: (
            -signal_role_priority(str((roles.get(name) or {}).get("role") or "unclassified")),
            name,
        ),
    )
    tokens = []
    for name in ordered_names:
        tokens.append(name)
        spec = active.get(name)
        if isinstance(spec, dict):
            tokens.extend(str(gene) for gene in spec.get("genes", []) if str(gene).strip())
    return unique_strings(tokens)


def deterministic_signature_grounding_policy(evidence_summary: dict[str, Any]) -> str:
    active = evidence_summary.get("active_signatures")
    active = active if isinstance(active, dict) else {}
    roles = evidence_summary.get("signature_roles")
    roles = roles if isinstance(roles, dict) else {}
    names = sorted(
        (str(name) for name in active),
        key=lambda name: (
            -signal_role_priority(str((roles.get(name) or {}).get("role") or "unclassified")),
            name,
        ),
    )[:4]
    rendered = ", ".join(names) if names else "the available task-specific signatures"
    return (
        f"Ground molecular interpretation in the available STPath proxy signatures {rendered}; preserve their "
        "primary/supporting/context/quality-control roles and do not substitute an unobserved assay."
    )


def has_material_prediction_bias(evidence_summary: dict[str, Any]) -> bool:
    performance = evidence_summary.get("class_performance")
    if isinstance(performance, dict):
        for metrics in performance.values():
            if not isinstance(metrics, dict) or int(metrics.get("support") or 0) <= 0:
                continue
            ratio = metrics.get("prediction_to_truth_ratio")
            recall = metrics.get("recall")
            if is_finite_number(ratio) and (float(ratio) >= 1.5 or float(ratio) <= 0.5):
                return True
            if is_finite_number(recall) and float(recall) <= 0.25:
                return True
    confusions = evidence_summary.get("dominant_confusions")
    return bool(
        isinstance(confusions, list)
        and any(
            isinstance(item, dict) and float(item.get("fraction_of_truth_class") or 0.0) >= 0.25
            for item in confusions
        )
    )


def summary_mentions_prediction_error_pattern(summary: str, class_values: list[str]) -> bool:
    text = str(summary or "")
    lowered = text.lower()
    error_terms = (
        "bias",
        "overcall",
        "over-call",
        "overpredict",
        "over-predict",
        "undercall",
        "under-call",
        "underpredict",
        "under-predict",
        "confusion",
        "misclass",
        "error",
        "rarely predicted",
        "never predicted",
    )
    mentions_error = any(term in lowered for term in error_terms)
    mentions_class = any(
        re.search(rf"(?i)(?<![A-Za-z0-9]){re.escape(value)}(?![A-Za-z0-9])", text)
        for value in class_values
        if value
    )
    return mentions_error and mentions_class


def deterministic_prediction_bias_summary(evidence_summary: dict[str, Any]) -> str:
    performance = evidence_summary.get("class_performance")
    findings = []
    if isinstance(performance, dict):
        ranked = []
        for class_value, metrics in performance.items():
            if not isinstance(metrics, dict) or int(metrics.get("support") or 0) <= 0:
                continue
            ratio = float(metrics.get("prediction_to_truth_ratio") or 0.0)
            ranked.append((abs(ratio - 1.0), str(class_value), ratio, metrics))
        for _, class_value, ratio, metrics in sorted(ranked, reverse=True)[:3]:
            if ratio >= 1.25:
                findings.append(f"class {class_value} was overpredicted at {ratio:.2f} times its truth support")
            elif ratio <= 0.75:
                findings.append(f"class {class_value} was underpredicted at {ratio:.2f} times its truth support")
            elif is_finite_number(metrics.get("recall")) and float(metrics["recall"]) <= 0.25:
                findings.append(f"class {class_value} had recall {float(metrics['recall']):.2f}")
    if not findings:
        confusions = evidence_summary.get("dominant_confusions")
        if isinstance(confusions, list) and confusions:
            item = confusions[0]
            if isinstance(item, dict):
                findings.append(
                    f"class {item.get('truth_value')} was repeatedly confused with class {item.get('prediction_value')}"
                )
    if not findings:
        return "Training error analysis found material class overlap and requires conservative calibration."
    return "Training error analysis found that " + "; ".join(findings) + "."


def has_multi_round_evidence(evidence_summary: dict[str, Any]) -> bool:
    analysis = evidence_summary.get("multi_round_analysis")
    return isinstance(analysis, dict) and int(analysis.get("round_count") or 0) > 1


def summary_mentions_multi_round_evidence(summary: str, evidence_summary: dict[str, Any]) -> bool:
    if not has_multi_round_evidence(evidence_summary):
        return True
    text = str(summary or "").lower()
    return (
        "round" in text
        and "unique" in text
        and any(term in text for term in ("improv", "recover", "regress"))
        and any(term in text for term in ("persistent", "consistently wrong", "unstable", "instability"))
    )


def deterministic_multi_round_summary(evidence_summary: dict[str, Any]) -> str:
    analysis = evidence_summary.get("multi_round_analysis")
    if not isinstance(analysis, dict):
        return ""
    performance = analysis.get("round_performance")
    performance = performance if isinstance(performance, list) else []
    trajectory = analysis.get("trajectory_counts")
    trajectory = trajectory if isinstance(trajectory, dict) else {}
    transitions = analysis.get("consecutive_round_transitions")
    transitions = transitions if isinstance(transitions, list) else []
    accuracies = [
        f"{item.get('round_id')}={float(item.get('accuracy')):.3f} vs majority {float(item.get('majority_class_baseline')):.3f}"
        for item in performance
        if isinstance(item, dict)
        and is_finite_number(item.get("accuracy"))
        and is_finite_number(item.get("majority_class_baseline"))
    ]
    improved = sum(int(item.get("improved") or 0) for item in transitions if isinstance(item, dict))
    regressed = sum(int(item.get("regressed") or 0) for item in transitions if isinstance(item, dict))
    return (
        f"Across {int(analysis.get('round_count') or 0)} chronological training rounds over "
        f"{int(analysis.get('unique_case_count') or 0)} unique cases, round accuracies were "
        f"{', '.join(accuracies) or 'not fully available'}; paired transitions contained {improved} improvements "
        f"and {regressed} regressions, with {int(trajectory.get('consistently_wrong') or 0)} persistently wrong "
        f"and {int(trajectory.get('unstable_no_net_change') or 0)} unstable no-net-change cases."
    )


def has_round_policy_history(evidence_summary: dict[str, Any]) -> bool:
    analysis = evidence_summary.get("multi_round_analysis")
    if not isinstance(analysis, dict):
        return False
    history = analysis.get("policy_history")
    return (
        isinstance(history, dict)
        and int(history.get("policy_rounds_available") or 0) >= 2
        and int(history.get("comparable_transition_count") or 0) >= 1
    )


def summary_mentions_policy_history(summary: str, evidence_summary: dict[str, Any]) -> bool:
    if not has_round_policy_history(evidence_summary):
        return True
    text = str(summary or "").lower()
    return (
        "policy" in text
        and any(term in text for term in ("change", "revision", "transition", "unchanged"))
        and any(term in text for term in ("improv", "recover"))
        and "regress" in text
    )


def deterministic_policy_history_summary(evidence_summary: dict[str, Any]) -> str:
    analysis = evidence_summary.get("multi_round_analysis")
    analysis = analysis if isinstance(analysis, dict) else {}
    history = analysis.get("policy_history")
    history = history if isinstance(history, dict) else {}
    transitions = history.get("policy_transitions")
    transitions = transitions if isinstance(transitions, list) else []
    comparable = [
        item
        for item in transitions
        if isinstance(item, dict) and item.get("policy_changed") is not None
    ]
    changed = [item for item in comparable if item.get("policy_changed")]
    evaluated = changed if changed else comparable
    improved = sum(
        int((item.get("paired_outcome") or {}).get("improved") or 0)
        for item in evaluated
        if isinstance(item.get("paired_outcome"), dict)
    )
    regressed = sum(
        int((item.get("paired_outcome") or {}).get("regressed") or 0)
        for item in evaluated
        if isinstance(item.get("paired_outcome"), dict)
    )
    transition_description = (
        f"{len(changed)} changed-policy transitions"
        if changed
        else f"{len(comparable)} comparable but unchanged-policy transitions"
    )
    return (
        f"Policy-history analysis recovered {int(history.get('policy_rounds_available') or 0)} round snapshots "
        f"with {int(history.get('distinct_policy_count') or 0)} distinct policies; across "
        f"{transition_description}, paired outcomes contained {improved} recoveries and {regressed} regressions. "
        "This temporal association does not establish that the policy change alone caused the outcome changes."
    )


def deterministic_decision_rule(class_value: str, evidence_summary: dict[str, Any]) -> str:
    rules = evidence_summary.get("feature_analysis", {}).get("cross_validated_class_rules", {}).get(class_value, [])
    if not rules:
        return f"Consider class {class_value} only after excluding better-supported class patterns and documenting uncertainty."
    primary = preferred_primary_rule(rules)
    secondary = next(
        (
            rule for rule in rules
            if rule is not primary
            and feature_family(str(rule.get("feature") or "")) != feature_family(str(primary.get("feature") or ""))
            and rule.get("signal_role") in {"primary", "supporting"}
        ),
        None,
    )
    text = f"Support class {class_value} when {format_rule_expression(primary)}"
    if secondary and feature_family(str(primary.get("feature") or "")) != feature_family(str(secondary.get("feature") or "")):
        text += f" and an independent signal is concordant, such as {format_rule_expression(secondary)}"
    return text + "; do not count correlated percentiles from the same signature as independent confirmation."


def preferred_primary_rule(rules: list[dict[str, Any]]) -> dict[str, Any]:
    return next((rule for rule in rules if rule.get("signal_role") == "primary"), rules[0])


def format_rule_expression(rule_result: dict[str, Any]) -> str:
    feature = str(rule_result.get("feature") or "feature")
    rule = rule_result.get("rule") if isinstance(rule_result.get("rule"), dict) else {}
    kind = rule.get("kind")
    if kind == "at_or_above":
        return f"{feature} approximately >= {float(rule.get('threshold') or 0.0):.4g}"
    if kind == "at_or_below":
        return f"{feature} approximately <= {float(rule.get('threshold') or 0.0):.4g}"
    if kind == "between":
        return (
            f"{feature} approximately between {float(rule.get('lower') or 0.0):.4g} "
            f"and {float(rule.get('upper') or 0.0):.4g}"
        )
    return feature


def sanitize_policy_value(value: Any, class_values: list[str]) -> tuple[Any, int]:
    if value is None:
        return "", 0
    text = " ".join(str(value).split())
    cleaned = sanitize_policy_text(text, class_values)
    return cleaned, int(cleaned != text)


def sanitize_policy_text(text: str, class_values: list[str]) -> str:
    cleaned = str(text or "")
    values = [value for value in class_values if value]
    if values:
        class_pattern = "(?:" + "|".join(re.escape(value) for value in sorted(values, key=len, reverse=True)) + ")"
        cleaned = re.sub(
            rf"(?i)\boption\s+[A-Z]\s*/\s*({class_pattern})(?=$|[\s,.;:)\]])",
            r"class \1",
            cleaned,
        )
        cleaned = re.sub(
            rf"(?i)\b[A-Z]\s*/\s*({class_pattern})(?=$|[\s,.;:)\]])",
            r"\1",
            cleaned,
        )
        cleaned = re.sub(
            rf"(?i)({class_pattern})\s*/\s*[A-Z]\b",
            r"\1",
            cleaned,
        )
        cleaned = re.sub(
            rf"(?i)({class_pattern})\s*\(\s*option\s+[A-Z]\s*\)",
            r"\1",
            cleaned,
        )
    cleaned = re.sub(r"(?i)\b(?:A\s*/\s*B\s*/\s*C\s*/\s*D|A\s*,\s*B\s*,\s*C\s*,?\s*(?:or|and)\s*D)\b", "option identifiers", cleaned)
    cleaned = re.sub(r"(?i)\b(option|choice)\s+[A-Z]\b", "the corresponding available option", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def find_option_identifier_violations(value: Any, class_values: list[str]) -> list[str]:
    texts = collect_strings(value)
    violations = []
    class_pattern = "(?:" + "|".join(re.escape(item) for item in sorted(class_values, key=len, reverse=True)) + ")" if class_values else r"\S+"
    patterns = [
        re.compile(r"(?i)\b(?:option|choice)\s+[A-Z]\b"),
        re.compile(r"(?i)\bA\s*/\s*B\s*/\s*C\s*/\s*D\b"),
        re.compile(rf"(?i)\b[A-Z]\s*/\s*{class_pattern}"),
        re.compile(rf"(?i){class_pattern}\s*/\s*[A-Z]\b"),
    ]
    for text in texts:
        if any(pattern.search(text) for pattern in patterns):
            violations.append(short_text(text, 180))
    return violations


def collect_strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [text for item in value.values() for text in collect_strings(item)]
    if isinstance(value, list):
        return [text for item in value for text in collect_strings(item)]
    return []


def policy_mentions_class(items: list[str], class_value: str) -> bool:
    token = re.escape(class_value)
    return any(re.search(rf"(?i)^class\s+{token}\s*:", item.strip()) for item in items)


def canonical_answer_mapping_policy() -> str:
    return (
        "Determine the diagnosis using class content only, then match that class value to the option text "
        "in the current case and return its current option identifier; never reuse a fixed class-to-identifier "
        "mapping from training."
    )


def canonical_sufficiency_output_policy() -> str:
    return (
        "Place only the dynamically mapped current-case option identifier in the final_answer field, while "
        "preserving the separate required reasoning field with supporting ROI citations."
    )


def has_dynamic_answer_mapping(context: dict[str, Any]) -> bool:
    text = " ".join(list_of_strings(context.get("answer_mapping_policy"))).lower()
    return (
        "current case" in text
        and "option" in text
        and ("match" in text or "map" in text)
        and ("class" in text or "content" in text)
    )


def has_sufficiency_output_contract(context: dict[str, Any]) -> bool:
    text = " ".join(list_of_strings(context.get("sufficiency_policy"))).lower()
    return (
        "final_answer" in text
        and "reasoning" in text
        and ("roi" in text or "citation" in text)
        and ("current-case" in text or "current case" in text or "dynamically mapped" in text)
        and ("option" in text or "identifier" in text)
    )


def conflicts_with_dynamic_answer_mapping(text: str, class_values: list[str]) -> bool:
    lowered = str(text or "").lower()
    if not class_values:
        return False
    class_pattern = "(?:" + "|".join(re.escape(value.lower()) for value in sorted(class_values, key=len, reverse=True)) + ")"
    rejects_runtime_identifier = bool(
        re.search(
            r"(?:do not|never).{0,60}(?:return|output|use|substitute).{0,40}option letters?",
            lowered,
        )
    ) and not ("fixed" in lowered and "mapping" in lowered)
    explanation_restriction_is_scoped_to_final_answer = "final_answer" in lowered and bool(
        re.search(r"(?:inside|within|in)\s+(?:that|the\s+final_answer)\s+field", lowered)
        or re.search(r"only\s+the\s+final_answer\s+field\s+is\s+restricted", lowered)
    )
    reasoning_drop_pattern = re.compile(
        r"\b(?:no|without|omit|avoid|do not include)\b[^.!?;|]{0,30}\b(?:explanation|reasoning|roi citations?)\b"
    )
    drops_required_reasoning = any(
        not re.search(
            r"\b(?:do not|never|must not|should not|don't)\s+"
            r"(?:(?:return|output|respond|answer|produce)\s+|"
            r"(?:tell|ask|instruct)\s+(?:llm[_ -]?5|(?:the )?(?:model|agent))\s+to\s+)?$",
            lowered[max(0, match.start() - 60):match.start()],
        )
        for match in reasoning_drop_pattern.finditer(lowered)
    ) and not explanation_restriction_is_scoped_to_final_answer
    return bool(
        re.search(
            rf"(?:final[_ ]?(?:answer|value)|return)\b.{{0,100}}(?:exactly|one of).{{0,60}}{class_pattern}",
            lowered,
        )
        or re.search(rf"^output\s+{class_pattern}(?=$|[\s:,.()])", lowered)
        or rejects_runtime_identifier
        or drops_required_reasoning
    )


def rewrite_sufficiency_output_wording(text: str, class_values: list[str]) -> str:
    rewritten = str(text or "")
    if class_values:
        class_pattern = "(?:" + "|".join(re.escape(value) for value in sorted(class_values, key=len, reverse=True)) + ")"
        rewritten = re.sub(rf"(?i)\boutput\s+({class_pattern})(?=$|[\s:,.()])", r"choose class \1", rewritten)
        rewritten = re.sub(rf"(?i)^state\s+({class_pattern})(?=$|[\s:,.()])", r"Choose class \1", rewritten)
    if rewritten.startswith("choose class"):
        rewritten = "Choose class" + rewritten[len("choose class") :]
    return rewritten


def is_molecular_caption_guidance(text: str, evidence_summary: dict[str, Any]) -> bool:
    lowered = str(text or "").lower()
    if re.search(
        r"^(?:do not|never|avoid|must not)\b.{0,80}\b(?:ask|infer|estimate|claim|report|describe|output)\b",
        lowered,
    ):
        return False
    if re.search(
        r"\b(?:molecular|biomarker|gene expression|expression status|her2|erbb2|17q12|signature|option letters?|class values?|high[- ]signal|low[- ]signal)\b",
        lowered,
    ):
        return True
    active_signatures = evidence_summary.get("active_signatures", {})
    if not isinstance(active_signatures, dict):
        return False
    tokens = []
    for name, spec in active_signatures.items():
        tokens.append(str(name))
        if isinstance(spec, dict):
            tokens.extend(str(gene) for gene in spec.get("genes", []) if str(gene).strip())
    return any(
        re.search(rf"(?i)(?<![A-Za-z0-9_]){re.escape(token)}(?![A-Za-z0-9_])", str(text or ""))
        for token in tokens
        if token
    )


def has_unsupported_wsi_scope_claim(text: str) -> bool:
    normalized = " ".join(str(text or "").lower().split())
    if (
        "not tumor-restricted" in normalized
        or "not tumor restricted" in normalized
        or "non-tumor-restricted" in normalized
        or "non tumor restricted" in normalized
        or "not qc-filtered" in normalized
        or "not qc filtered" in normalized
        or "unfiltered summaries" in normalized
        or "all-patch summaries" in normalized
        or "do not describe" in normalized
    ):
        return False
    return bool(
        re.search(
            r"(?i)whole[- ]slide.{0,180}(?:after restrict|restricted to|tumor[- ]restricted|tumor[- ]only|qc[- ]filtered|tumor[- ]rich patches)",
            normalized,
        )
    )


def uses_unavailable_assay_evidence(text: str) -> bool:
    # Compiler citations describe training provenance, not an assay modality.
    value = re.sub(r"\[training signal [A-Za-z0-9_]+\]", "", str(text or ""))
    clauses = re.split(r"(?<=[.!?;])\s+|\s*\|\s*", value)
    return any(_clause_uses_unavailable_assay_evidence(clause) for clause in clauses if clause.strip())


def _clause_uses_unavailable_assay_evidence(text: str) -> bool:
    value = " ".join(text.split())
    assay_abbreviation = r"(?<![A-Za-z0-9-])(?:IHC|ISH)(?![A-Za-z0-9-])"
    if re.search(
        rf"(?i)\b(?:do not|never)\b.{{0,40}}\b(?:ask|use|rely|require|infer|treat|describe|report)\b.{{0,120}}(?:{assay_abbreviation}|\b(?:assay|stain(?:ing)?|biomarker)\b)",
        value,
    ):
        return False
    if re.search(
        rf"(?i)\b(?:not|cannot|can't)\b.{{0,80}}\b(?:treated|used|interpreted|regarded|considered)\b.{{0,40}}(?:{assay_abbreviation}|\b(?:assay|stain(?:ing)?|biomarker)\b)",
        value,
    ):
        return False
    if re.search(
        rf"(?i)\bnot\s+(?:a\s+)?direct\s+(?:{assay_abbreviation}|assay|stain(?:ing)?|biomarker)",
        value,
    ):
        return False
    if re.search(
        rf"(?i)\b(?:without|unavailable|not available|no access to)\b.{{0,100}}(?:{assay_abbreviation}|\b(?:assay|stain(?:ing)?|biomarker)\b)",
        value,
    ):
        return False
    return bool(
        re.search(r"(?i)\bdirect\b.{0,60}\b(?:assay|stain(?:ing)?|signal)\b", value)
        or re.search(r"(?i)\b(?:membrane|membranous)\b.{0,40}\bstain(?:ing)?\b", value)
        or re.search(
            rf"(?i){assay_abbreviation}.{{0,80}}\b(?:choose|call|class|means|require|cutoff|threshold)\b",
            value,
        )
        or re.search(
            rf"(?i)\b(?:choose|call|class|require)\b.{{0,80}}{assay_abbreviation}",
            value,
        )
    )


def remove_unavailable_modality_sentences(text: str) -> tuple[str, int]:
    sentences = re.split(r"(?<=[.!?])\s+", str(text or "").strip())
    kept = []
    removed = 0
    for sentence in sentences:
        if uses_unavailable_assay_evidence(sentence):
            removed += 1
        elif sentence.strip():
            kept.append(sentence.strip())
    return " ".join(kept), removed


def natural_sort_key(value: Any) -> tuple[Any, ...]:
    parts = re.split(r"(\d+)", str(value or "").lower())
    return tuple((0, int(part)) if part.isdigit() else (1, part) for part in parts)


def build_policy_overlay(
    llm_policy: dict[str, Any],
    evidence_summary: dict[str, Any],
    source_predictions: Path | list[Path],
    validation_report: dict[str, Any],
) -> dict[str, Any]:
    llm_context = llm_policy.get("diagnosis_context") if isinstance(llm_policy.get("diagnosis_context"), dict) else {}
    diagnosis_context: dict[str, Any] = {}
    for field in POLICY_FIELDS:
        values = list_of_strings(llm_context.get(field))
        if values:
            diagnosis_context[field] = values

    prediction_paths = source_predictions if isinstance(source_predictions, list) else [source_predictions]
    source_value = serialize_prediction_paths(prediction_paths)
    multi_round_analysis = evidence_summary.get("multi_round_analysis")
    learned_policy = llm_policy.get("learned_policy")
    learned_policy = learned_policy if isinstance(learned_policy, dict) else {}
    feature_analysis = evidence_summary.get("feature_analysis")
    feature_analysis = feature_analysis if isinstance(feature_analysis, dict) else {}
    catalog_analysis = evidence_summary.get("signature_catalog_analysis")
    catalog_analysis = catalog_analysis if isinstance(catalog_analysis, dict) else {}
    learned_metadata: dict[str, Any] = {
        "schema_version": 3 if len(prediction_paths) > 1 else 2,
        "source": "multi_round_training_results" if len(prediction_paths) > 1 else "training_results",
        "source_predictions": source_value,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "task_key": evidence_summary.get("task_key"),
        "records": evidence_summary.get("records"),
        "unique_case_records": evidence_summary.get("unique_case_records"),
        "total_round_observations": evidence_summary.get("total_round_observations"),
        "round_count": len(prediction_paths),
        "accuracy": evidence_summary.get("accuracy"),
        "label_value_counts": evidence_summary.get("label_value_counts"),
        "prediction_value_counts": evidence_summary.get("prediction_value_counts"),
        "confusion_by_truth_value": evidence_summary.get("confusion_by_truth_value"),
        "class_performance": evidence_summary.get("class_performance"),
        "summary": learned_policy.get("summary", ""),
        "limitations": list_of_strings(learned_policy.get("limitations")),
        "top_label_separating_features": feature_analysis.get("top_label_separating_features", [])[:20],
        "cross_validated_class_rules": feature_analysis.get("cross_validated_class_rules", {}),
        "training_subsample_stability": feature_analysis.get("training_subsample_stability", {}),
        "joint_panel_validation": feature_analysis.get("joint_panel_validation", {}),
        "signature_scale_analysis": feature_analysis.get("signature_scale_analysis", {}),
        "topology_confound_analysis": feature_analysis.get("topology_confound_analysis", {}),
        "signature_catalog_analysis": compact_signature_catalog_analysis(catalog_analysis),
        "signal_transfer": feature_analysis.get("signal_transfer", {}),
        "signal_decisions": learned_policy.get("signal_decisions", []),
        "signal_transfer_audit": signal_transfer_audit(llm_policy, evidence_summary),
        "policy_validation": validation_report,
    }
    if isinstance(multi_round_analysis, dict):
        learned_metadata["multi_round_analysis"] = compact_multi_round_policy_metadata(multi_round_analysis)
    if evidence_summary.get("spatial_expression_source") == "measured":
        learned_metadata["spatial_expression_source"] = "measured"
        learned_metadata["patient_count"] = evidence_summary.get("patient_count")

    overlay: dict[str, Any] = {
        "learned_task_policy": learned_metadata,
        "diagnosis_context": diagnosis_context,
    }
    if diagnosis_context.get("caption_guidance"):
        overlay["caption_context"] = {"guidance": diagnosis_context["caption_guidance"]}
    frozen_signatures = frozen_signature_catalog_from_evidence(evidence_summary)
    if frozen_signatures:
        overlay["signature_designer"] = {
            "frozen_signatures": frozen_signatures,
            "frozen_from_training_policy": True,
        }
    return overlay


def merge_learned_policy_into_config(config: dict[str, Any], policy_overlay: dict[str, Any]) -> None:
    context = config.setdefault("diagnosis_context", {})
    if not isinstance(context, dict):
        config["diagnosis_context"] = {}
        context = config["diagnosis_context"]
    learned_context = policy_overlay.get("diagnosis_context", {})
    if isinstance(learned_context, dict):
        for field in POLICY_FIELDS:
            learned_values = list_of_strings(learned_context.get(field))
            if not learned_values:
                continue
            context[field] = unique_strings(learned_values)

    if "caption_guidance" in context:
        caption_context = config.setdefault("caption_context", {})
        if isinstance(caption_context, dict):
            caption_context["guidance"] = list_of_strings(context.get("caption_guidance"))

    config["learned_task_policy"] = policy_overlay.get("learned_task_policy", {})
    learned_designer = policy_overlay.get("signature_designer")
    if isinstance(learned_designer, dict):
        designer_config = config.setdefault("signature_designer", {})
        if not isinstance(designer_config, dict):
            config["signature_designer"] = {}
            designer_config = config["signature_designer"]
        deep_update(designer_config, copy.deepcopy(learned_designer))


def frozen_signature_catalog_from_evidence(evidence_summary: dict[str, Any]) -> dict[str, Any]:
    analysis = evidence_summary.get("signature_catalog_analysis")
    if not isinstance(analysis, dict) or not analysis.get("stable_for_runtime_freeze"):
        return {}
    active_signatures = evidence_summary.get("active_signatures")
    if not isinstance(active_signatures, dict):
        return {}
    return copy.deepcopy(active_signatures)


def compact_signature_catalog_analysis(analysis: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(analysis, dict):
        return {}
    return {
        "records_with_catalog": analysis.get("records_with_catalog"),
        "distinct_catalog_count": analysis.get("distinct_catalog_count"),
        "catalog_consistent_within_source": analysis.get("catalog_consistent_within_source"),
        "dominant_fingerprint": analysis.get("dominant_fingerprint"),
        "dominant_record_count": analysis.get("dominant_record_count"),
        "dominant_fraction_of_all_records": analysis.get("dominant_fraction_of_all_records"),
        "unstable_definition_names": analysis.get("unstable_definition_names", []),
        "stable_for_numeric_calibration": analysis.get("stable_for_numeric_calibration"),
        "stable_for_runtime_freeze": analysis.get("stable_for_runtime_freeze"),
    }


def compact_wsi_signatures(summary: dict[str, Any], max_signatures: int) -> dict[str, Any]:
    signatures = summary.get("signatures") if isinstance(summary, dict) else {}
    if not isinstance(signatures, dict):
        return {}
    compact = {}
    for name, stats in list(sorted(signatures.items()))[:max_signatures]:
        if not isinstance(stats, dict):
            continue
        compact[name] = {
            key: round(float(stats[key]), 4)
            for key in NUMERIC_STATS
            if is_finite_number(stats.get(key))
        }
    return compact


def compact_roi_signature_ranges(rois: list[dict[str, Any]], max_signatures: int) -> dict[str, Any]:
    values_by_signature: dict[str, list[float]] = defaultdict(list)
    for roi in rois if isinstance(rois, list) else []:
        signature = roi.get("Signature") if isinstance(roi, dict) else {}
        if not isinstance(signature, dict):
            continue
        for name, value in signature.items():
            if is_finite_number(value):
                values_by_signature[str(name)].append(float(value))
    compact = {}
    for name, values in list(sorted(values_by_signature.items()))[:max_signatures]:
        values = sorted(values)
        compact[name] = {
            "n": len(values),
            "mean": round(mean(values), 4),
            "p90": round(percentile(values, 90), 4),
            "max": round(values[-1], 4),
        }
    return compact


def first_active_signatures(case_records: list[dict[str, Any]]) -> dict[str, Any]:
    for record in case_records:
        summary = record.get("wsi_signature_summary")
        if isinstance(summary, dict) and isinstance(summary.get("active_signatures"), dict):
            return summary["active_signatures"]
    return {}


def option_value(row: dict[str, Any], letter: str) -> str:
    if not letter:
        return ""
    return str(row.get(letter, "")).strip()


def parse_bool(value: Any, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value or "").strip().lower()
    if text in {"true", "1", "yes"}:
        return True
    if text in {"false", "0", "no"}:
        return False
    return default


def load_json_safe(path: Path) -> Any:
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except Exception:
        return None


def first_nonempty(values: Any) -> str:
    for value in values:
        text = str(value or "").strip()
        if text:
            return text
    return ""


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def median(values: list[float]) -> float:
    if not values:
        return 0.0
    values = sorted(values)
    mid = len(values) // 2
    if len(values) % 2:
        return values[mid]
    return (values[mid - 1] + values[mid]) / 2.0


def stdev(values: list[float]) -> float:
    if len(values) < 2:
        return 1.0
    avg = mean(values)
    variance = sum((value - avg) ** 2 for value in values) / (len(values) - 1)
    return math.sqrt(variance) if variance > 0 else 1.0


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    if len(values) == 1:
        return float(values[0])
    values = sorted(values)
    position = (len(values) - 1) * pct / 100.0
    lower = int(position)
    upper = min(lower + 1, len(values) - 1)
    weight = position - lower
    return values[lower] * (1.0 - weight) + values[upper] * weight


def round_mapping(values: dict[str, float]) -> dict[str, float]:
    return {key: round(float(value), 4) for key, value in sorted(values.items())}


def is_finite_number(value: Any) -> bool:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return False
    return not (math.isnan(numeric) or math.isinf(numeric))


def short_text(value: Any, max_chars: int = 640) -> str:
    text = " ".join(str(value or "").split())
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3] + "..."


def list_of_strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value.strip()] if value.strip() else []
    if not isinstance(value, list):
        return []
    out = []
    for item in value:
        text = " ".join(str(item or "").split())
        if text:
            out.append(text)
    return out


def unique_strings(values: list[str]) -> list[str]:
    seen = set()
    unique = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        unique.append(value)
    return unique


if __name__ == "__main__":
    raise SystemExit(main())
