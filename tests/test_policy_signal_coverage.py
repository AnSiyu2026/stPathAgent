from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from pathology_agent.io_utils import load_yaml
from pathology_agent.llm_wrapper import LLMWrapper
from pathology_agent import policy_learning as learner
from pathology_agent.policy_learning import (
    build_policy_overlay,
    build_signal_transfer_summary,
    configure_policy_learning_tokens,
    has_unsupported_wsi_scope_claim,
    joint_panel_feature_is_eligible,
    materialize_policy_review_response,
    normalize_learned_policy,
    policy_item_target_classes,
    policy_quality_issues,
    self_refine_training_policy,
    summarize_features,
    transfer_feature_kind,
    transfer_runtime_observation,
)
from pathology_agent.policy_signals import (
    apply_multi_round_signal_guards, materialize_signal_rules, signal_transfer_audit,
    transfer_signal_id,
)


class SignalCoverageTests(unittest.TestCase):
    @staticmethod
    def evidence() -> dict:
        return {
            "class_values": ["Classic", "Columnar"],
            "label_value_counts": {"Classic": 10, "Columnar": 7},
            "feature_analysis": {"signal_transfer": {"candidates": [{
                "signal_id": "signal_columnar_cluster",
                "feature": "wsi.nuclear_program.topology_largest_component_fraction_of_hot",
                "class_value": "Columnar", "direction": "higher",
                "allowed_use": "supporting_rule", "positive_n": 7,
                "cohort_reference": {"p25": 0.19, "p50": 0.22, "p75": 0.46},
                "numeric_boundary_allowed": False,
                "signature_definitions": {"nuclear_program": {"genes": ["KRT7"], "aggregation": "mean"}},
            }]}},
        }

    @staticmethod
    def decision() -> dict:
        return {
            "signal_id": "signal_columnar_cluster", "disposition": "retain",
            "reason": "The training cluster direction is consistent; class support remains small.",
            "class_value": "Columnar", "direction": "higher",
            "corroborating_evidence": "recurrent elongated pseudostratified epithelium in viable tumor ROIs",
            "conflict_action": "downweight the proxy and lower confidence rather than force a class",
            "use_numeric_boundary": False,
        }

    def policy(self) -> dict:
        return {
            "learned_policy": {
                "summary": "Small training cohort with conditional spatial support.",
                "limitations": ["Internal training association only, not external validation."],
                "signal_decisions": [self.decision()],
            },
            "diagnosis_context": {"decision_rules": ["Compare repeated viable-tumor morphology."]},
        }

    def test_small_class_direction_becomes_runtime_rule_without_numeric_cutoff(self) -> None:
        compiled, audit = materialize_signal_rules(self.policy(), self.evidence(), 10)
        self.assertTrue(audit["complete"])
        self.assertEqual(audit["compiled_rule_count"], 1)
        rule = compiled["diagnosis_context"]["decision_rules"][0]
        self.assertIn("topology_largest_component_fraction_of_hot", rule)
        self.assertIn("higher", rule)
        self.assertIn("Columnar", rule)
        self.assertIn("pseudostratified", rule)
        self.assertIn("lower confidence", rule)
        self.assertNotIn(">=", rule)
        self.assertNotIn("0.46", rule)
        guidance = compiled["diagnosis_context"]["signature_guidance"][0]
        self.assertIn("reference p25=0.19", guidance)
        self.assertIn("Training definition: nuclear_program; genes=KRT7; aggregation=mean.", guidance)
        self.assertIn("runtime gene membership", guidance)
        self.assertTrue(signal_transfer_audit(compiled, self.evidence(), require_rules=True)["complete"])

    def test_wrong_direction_class_unknown_duplicate_and_missing_are_rejected(self) -> None:
        for field, value in [("direction", "lower"), ("class_value", "Classic"), ("signal_id", "invented")]:
            policy = self.policy()
            policy["learned_policy"]["signal_decisions"][0][field] = value
            self.assertFalse(signal_transfer_audit(policy, self.evidence())["complete"])
        for decisions in [[], [self.decision(), self.decision()]]:
            policy = self.policy()
            policy["learned_policy"]["signal_decisions"] = decisions
            self.assertFalse(signal_transfer_audit(policy, self.evidence())["complete"])

    def test_small_class_cannot_request_numeric_boundary(self) -> None:
        policy = self.policy()
        policy["learned_policy"]["signal_decisions"][0]["use_numeric_boundary"] = True
        compiled, audit = materialize_signal_rules(policy, self.evidence(), 10)
        self.assertFalse(audit["complete"])
        self.assertEqual(compiled, policy)
        self.assertTrue(any("numeric boundary" in issue for issue in audit["issues"]))

    def test_allowed_numeric_boundary_is_rendered_from_evidence_not_llm_numbers(self) -> None:
        evidence = self.evidence()
        candidate = evidence["feature_analysis"]["signal_transfer"]["candidates"][0]
        candidate.update({"positive_n": 10, "numeric_boundary_allowed": True,
                          "numeric_boundary": {"kind": "at_or_above", "threshold": 0.37}})
        policy = self.policy()
        policy["learned_policy"]["signal_decisions"][0]["use_numeric_boundary"] = True
        compiled, audit = materialize_signal_rules(policy, evidence, 10)
        self.assertTrue(audit["complete"])
        self.assertIn(">= approximately 0.37", compiled["diagnosis_context"]["decision_rules"][0])

    def test_metadata_only_retention_is_not_runtime_coverage(self) -> None:
        audit = signal_transfer_audit(self.policy(), self.evidence(), require_rules=True)
        self.assertFalse(audit["complete"])
        self.assertTrue(any("runtime decision rule" in issue for issue in audit["issues"]))

    def test_exploratory_caption_and_confounded_signals_cannot_be_promoted(self) -> None:
        for allowed in ["exploratory", "exclude"]:
            evidence = self.evidence()
            evidence["feature_analysis"]["signal_transfer"]["candidates"][0]["allowed_use"] = allowed
            self.assertFalse(signal_transfer_audit(self.policy(), evidence)["complete"])
            policy = self.policy()
            policy["learned_policy"]["signal_decisions"][0]["disposition"] = allowed if allowed == "exclude" else "exploratory"
            self.assertTrue(signal_transfer_audit(policy, evidence)["complete"])

    def test_corroboration_and_conflict_cannot_be_omitted(self) -> None:
        for field in ["corroborating_evidence", "conflict_action"]:
            policy = self.policy()
            del policy["learned_policy"]["signal_decisions"][0][field]
            self.assertFalse(signal_transfer_audit(policy, self.evidence())["complete"])

    def test_free_text_cannot_smuggle_in_numeric_cutoffs(self) -> None:
        policy = self.policy()
        policy["learned_policy"]["signal_decisions"][0]["corroborating_evidence"] = "an independent proxy exceeds 99"
        audit = signal_transfer_audit(policy, self.evidence())
        self.assertFalse(audit["complete"])
        self.assertTrue(any("unvalidated numeric" in issue for issue in audit["issues"]))

    def test_compilation_and_normalization_are_idempotent_and_do_not_mutate_inputs(self) -> None:
        policy, evidence = self.policy(), self.evidence()
        original = copy.deepcopy(policy)
        compiled, _ = materialize_signal_rules(policy, evidence, 10)
        compiled_again, _ = materialize_signal_rules(compiled, evidence, 10)
        self.assertEqual(compiled_again, compiled)
        self.assertEqual(policy, original)
        normalized, _ = normalize_learned_policy(policy, evidence, 10)
        again, report = normalize_learned_policy(normalized, evidence, 10)
        self.assertEqual(normalized, again)
        self.assertEqual(report["semantic_change_count"], 0)
        self.assertFalse(policy_quality_issues(normalized, evidence))

    def test_compiled_direct_morphology_corroboration_passes_the_assay_guard(self) -> None:
        policy, evidence = self.policy(), self.evidence()
        policy["learned_policy"]["signal_decisions"][0]["conflict_action"] = (
            "downweight the proxy and defer to direct cores."
        )
        normalized, _ = normalize_learned_policy(policy, evidence, 10)
        self.assertFalse(policy_quality_issues(normalized, evidence))
        self.assertIn("direct cores. [training signal", normalized["diagnosis_context"]["decision_rules"][0])
        again, report = normalize_learned_policy(normalized, evidence, 10)
        self.assertEqual(again, normalized)
        self.assertEqual(report["semantic_change_count"], 0)

    def test_missing_dispositions_are_not_fabricated_by_normalization(self) -> None:
        policy = self.policy()
        del policy["learned_policy"]["signal_decisions"]
        normalized, report = normalize_learned_policy(policy, self.evidence(), 10)
        self.assertNotIn("signal_decisions", normalized["learned_policy"])
        self.assertFalse(report["signal_transfer_audit"]["complete"])
        self.assertTrue(policy_quality_issues(normalized, self.evidence()))

    def test_reviewer_can_repair_initial_candidate_with_no_eligible_signal_policy(self) -> None:
        evidence = self.evidence()
        valid, _ = normalize_learned_policy(self.policy(), evidence, 10)
        invalid = copy.deepcopy(valid)
        del invalid["learned_policy"]["signal_decisions"]

        class Reviewer:
            def review_training_policy(self, **kwargs):
                self.issues = kwargs["validation_issues"]
                return valid

        reviewer = Reviewer()
        result = self_refine_training_policy(reviewer, invalid, "task", "context", evidence, 10, 2)
        self.assertTrue(result["selection"]["quality_gate_passed"])
        self.assertEqual(result["selection"]["selected_candidate_id"], "review_1")
        self.assertTrue(any("signal" in str(issue).lower() for issue in reviewer.issues))

    def test_unrepaired_missing_dispositions_fail_instead_of_saving_generic_policy(self) -> None:
        policy = self.policy()
        del policy["learned_policy"]["signal_decisions"]
        with self.assertRaises(RuntimeError):
            self_refine_training_policy(None, policy, "task", "context", self.evidence(), 10, 0)

    def test_failed_selection_checkpoints_the_candidate_and_actionable_issues(self) -> None:
        policy = self.policy()
        del policy["learned_policy"]["signal_decisions"]
        snapshots = []
        with self.assertRaisesRegex(RuntimeError, "Missing signal disposition"):
            self_refine_training_policy(
                None, policy, "task", "context", self.evidence(), 10, 0,
                checkpoint=lambda update: snapshots.append(copy.deepcopy(update)),
            )
        self.assertEqual(snapshots[-1]["stage"], "final_selection")
        candidate = snapshots[-1]["candidate_assessments"][0]
        self.assertIn("raw_policy", candidate)
        self.assertIn("normalized_policy", candidate)
        self.assertFalse(candidate["eligible"])
        self.assertTrue(candidate["normalized_quality_issues"])

    def test_review_call_failure_is_checkpointed_without_losing_the_draft(self) -> None:
        policy = self.policy()
        del policy["learned_policy"]["signal_decisions"]
        snapshots = []

        class Reviewer:
            def review_training_policy(self, **kwargs):
                raise ConnectionError("offline review failure")

        with self.assertRaises(RuntimeError):
            self_refine_training_policy(
                Reviewer(), policy, "task", "context", self.evidence(), 10, 1,
                checkpoint=lambda update: snapshots.append(copy.deepcopy(update)),
            )
        self.assertEqual(snapshots[-1]["review_history"][0]["error"], "offline review failure")
        self.assertEqual(snapshots[-1]["candidate_assessments"][0]["candidate_id"], "draft_0")

    def test_initial_call_failure_saves_diagnostics_and_preserves_existing_policy(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            predictions = output / "predictions.csv"
            predictions.write_text("fixture\n", encoding="utf-8")
            old_policy = output / "learned_policy.yaml"
            old_policy.write_text("original policy\n", encoding="utf-8")
            rounds = [{"round_id": "round_1", "round_name": "train",
                       "predictions_path": predictions, "records": [{"case_id": "case_1"}]}]
            argv = ["learner", "--predictions", str(predictions), "--output_dir", str(output)]
            with patch("sys.argv", argv), \
                 patch.object(learner, "load_yaml", return_value={}), \
                 patch.object(learner, "load_prediction_rounds", return_value=rounds), \
                 patch.object(learner, "attach_round_policy_snapshots"), \
                 patch.object(learner, "build_multi_round_analysis", return_value={}), \
                 patch.object(learner, "build_training_evidence_summary", return_value=self.evidence()), \
                 patch.object(learner, "LLMWrapper") as wrapper:
                wrapper.return_value.summarize_training_policy.side_effect = ConnectionError("offline initial failure")
                with self.assertRaisesRegex(ConnectionError, "offline initial failure"):
                    learner.main()
            failure = json.loads((output / "policy_learning_failure.json").read_text())
            self.assertEqual(failure["stage"], "initial_summarizer")
            self.assertEqual(failure["error_type"], "ConnectionError")
            self.assertEqual(failure["status"], "failed")
            self.assertEqual(old_policy.read_text(), "original policy\n")

    def test_thinking_budget_reserves_room_for_json_without_changing_diagnostic_prompts(self) -> None:
        config = {"llm": {
            "mock": True, "max_tokens": 4096,
            "thinking": {"enabled": True, "enable_for": "all", "reasoning_effort": "high"},
            "max_tokens_by_prompt": {"llm_5_sufficiency": 2048},
        }}
        configure_policy_learning_tokens(config)
        wrapper = LLMWrapper(config, {})
        for prompt in ["llm_training_policy_summarizer", "llm_training_policy_reviewer"]:
            options = wrapper._completion_request_options(prompt)
            self.assertEqual(options["max_tokens"], 65536)
            self.assertEqual(options["extra_body"]["thinking"]["type"], "enabled")
            self.assertEqual(options["reasoning_effort"], "high")
        self.assertEqual(wrapper._completion_request_options("llm_5_sufficiency")["max_tokens"], 2048)
        self.assertEqual(config["llm"]["max_tokens"], 4096)

    def test_non_thinking_and_prompt_selective_budgets(self) -> None:
        for thinking in [None, {"enabled": False}, {"enabled": True, "enable_for": ["llm_5_sufficiency"]}]:
            config = {"llm": {"thinking": thinking}}
            configure_policy_learning_tokens(config)
            self.assertEqual(set(config["llm"]["max_tokens_by_prompt"].values()), {16384})
        config = {"llm": {"thinking": {"enabled": True, "enable_for": ["llm_training_policy_summarizer"]}}}
        configure_policy_learning_tokens(config)
        self.assertEqual(config["llm"]["max_tokens_by_prompt"]["llm_training_policy_summarizer"], 65536)
        self.assertEqual(config["llm"]["max_tokens_by_prompt"]["llm_training_policy_reviewer"], 16384)

    def test_configured_budget_is_preserved_and_cli_override_is_learner_only(self) -> None:
        config = {"llm": {"max_tokens_by_prompt": {"llm_training_policy_summarizer": 8192, "llm_5_sufficiency": 2048}}}
        configure_policy_learning_tokens(config)
        self.assertEqual(config["llm"]["max_tokens_by_prompt"]["llm_training_policy_summarizer"], 8192)
        configure_policy_learning_tokens(config, 32768)
        self.assertEqual(config["llm"]["max_tokens_by_prompt"]["llm_training_policy_summarizer"], 32768)
        self.assertEqual(config["llm"]["max_tokens_by_prompt"]["llm_training_policy_reviewer"], 32768)
        self.assertEqual(config["llm"]["max_tokens_by_prompt"]["llm_5_sufficiency"], 2048)
        with self.assertRaises(ValueError):
            configure_policy_learning_tokens(config, 0)

    def test_training_prompt_json_is_compact_but_lossless(self) -> None:
        wrapper = LLMWrapper({"llm": {"mock": True}}, {})
        wrapper.complete_json = Mock(return_value={})
        evidence, policy = self.evidence(), self.policy()
        wrapper.summarize_training_policy("task", evidence, 10)
        variables = wrapper.complete_json.call_args.args[1]
        encoded = variables["training_evidence_summary_json"]
        self.assertEqual(json.loads(encoded), evidence)
        self.assertLess(len(encoded), len(json.dumps(evidence)))
        wrapper.review_training_policy("task", evidence, policy, [], 10)
        variables = wrapper.complete_json.call_args.args[1]
        self.assertEqual(json.loads(variables["training_evidence_summary_json"]), evidence)
        self.assertEqual(json.loads(variables["draft_policy_json"]), policy)

    def test_explicit_non_tumor_restricted_disclaimer_is_not_a_restricted_scope_claim(self) -> None:
        self.assertFalse(has_unsupported_wsi_scope_claim(
            "Whole-slide Signature distribution shifts, used as weaker non-tumor-restricted support."
        ))
        self.assertFalse(has_unsupported_wsi_scope_claim(
            "Whole-slide distributions are non tumor restricted."
        ))
        self.assertTrue(has_unsupported_wsi_scope_claim(
            "Whole-slide distributions are tumor-restricted."
        ))

    def test_patch_replaces_signal_decisions_and_recompiles_removed_rules(self) -> None:
        compiled, _ = materialize_signal_rules(self.policy(), self.evidence(), 10)
        decision = self.decision()
        decision["disposition"] = "exclude"
        patched, mode, issues = materialize_policy_review_response(
            {"policy_patch": {"learned_policy": {"signal_decisions": [decision]}}}, compiled,
        )
        self.assertEqual(mode, "merge_patch")
        self.assertFalse(issues)
        updated, _ = materialize_signal_rules(patched, self.evidence(), 10)
        self.assertFalse(any("[training signal " in item for item in updated["diagnosis_context"]["decision_rules"]))
        self.assertFalse(any("Training signal reference profiles" in item
                             for item in updated["diagnosis_context"].get("signature_guidance", [])))

    def test_multi_round_direction_reversal_demotes_runtime_signal(self) -> None:
        evidence = self.evidence()
        feature = evidence["feature_analysis"]["signal_transfer"]["candidates"][0]["feature"]
        evidence["multi_round_analysis"] = {
            "signature_catalog_consistency": {"common_exact_signatures": ["nuclear_program"]},
            "cross_round_feature_stability": {
                "unstable_or_direction_changing_associations": [{
                    "feature": feature, "class_value": "Classic", "direction": "lower_in_class",
                    "direction_consistency": 0.5,
                }],
            },
        }
        evidence["feature_analysis"]["signal_transfer"]["candidates"][0]["cautions"] = []
        apply_multi_round_signal_guards(evidence)
        candidate = evidence["feature_analysis"]["signal_transfer"]["candidates"][0]
        self.assertEqual(candidate["allowed_use"], "exploratory")
        self.assertEqual(candidate["cross_round_direction_status"], "contradictory_or_direction_changing")
        self.assertFalse(signal_transfer_audit(self.policy(), evidence)["complete"])

    def test_changed_catalog_blocks_numeric_transfer_but_exact_rename_is_allowed(self) -> None:
        for equivalent in [False, True]:
            evidence = self.evidence()
            candidate = evidence["feature_analysis"]["signal_transfer"]["candidates"][0]
            candidate.update({"numeric_boundary_allowed": True, "cautions": [],
                              "numeric_boundary": {"kind": "at_or_above", "threshold": 0.37}})
            evidence["multi_round_analysis"] = {
                "signature_catalog_consistency": {
                    "common_exact_signatures": [],
                    "equivalent_gene_set_name_changes": [{"canonical_latest_name": "nuclear_program"}] if equivalent else [],
                },
            }
            apply_multi_round_signal_guards(evidence)
            self.assertEqual(candidate["numeric_boundary_allowed"], equivalent)

    def test_runtime_observation_maps_flat_training_features_to_actual_input_fields(self) -> None:
        self.assertEqual(transfer_runtime_observation("wsi.columnar.max"),
                         "wsi_signature_summary.signatures.columnar.max")
        self.assertIn("signature_topology.signatures.nuclear_program.largest_component_fraction_of_hot",
                      transfer_runtime_observation("wsi.nuclear_program.topology_largest_component_fraction_of_hot"))
        self.assertIn("pairwise_colocalization.a__b.hotspot_jaccard",
                      transfer_runtime_observation("spatial_pair.a__b.hotspot_jaccard"))
        self.assertIn("mean across available retained ROI Signature.a_p90",
                      transfer_runtime_observation("roi.a_p90.mean"))

    def test_supported_contrasts_and_minimum_are_not_caption_candidates(self) -> None:
        for feature in ["derived.roi.bridge.max_minus_mean", "derived.roi.bridge.p90_minus_mean",
                        "derived.wsi.bridge.p95_minus_p50", "derived.wsi.bridge.central_fraction_to_p90",
                        "derived.selection.bridge.roi_mean_minus_wsi_p50",
                        "derived.selection.bridge.roi_max_minus_wsi_max"]:
            self.assertEqual(transfer_feature_kind(feature), "derived_contrast")
            self.assertNotIn("caption", transfer_runtime_observation(feature))
        self.assertEqual(transfer_feature_kind("wsi.mucin.min"), "wsi_distribution")
        self.assertEqual(transfer_feature_kind("wsi.mucin.p99"), "wsi_distribution")
        self.assertEqual(transfer_runtime_observation("wsi.mucin.min"),
                         "wsi_signature_summary.signatures.mucin.min")
        self.assertIsNone(transfer_feature_kind("derived.roi.bridge.unsupported_operation"))
        self.assertIn("unmapped", transfer_runtime_observation("derived.roi.bridge.unsupported_operation"))

    def test_contrast_runtime_mapping_preserves_operands_scope_and_undefined_values(self) -> None:
        roi = transfer_runtime_observation("derived.roi.bridge.max_minus_mean")
        self.assertIn("max(values) - mean(values)", roi)
        self.assertIn("same available retained ROI Signature.bridge", roi)
        self.assertIn("each ROI weighted equally", roi)
        self.assertIn("not a within-ROI", roi)
        self.assertIn("p90 uses linear interpolation", transfer_runtime_observation("derived.roi.bridge.p90_minus_mean"))
        wsi = transfer_runtime_observation("derived.wsi.bridge.p95_minus_p50")
        self.assertIn("signatures.bridge.p95 - wsi_signature_summary.signatures.bridge.p50", wsi)
        selection = transfer_runtime_observation("derived.selection.bridge.roi_mean_minus_wsi_p50")
        self.assertIn("mean across available retained ROI Signature.bridge", selection)
        self.assertIn("minus wsi_signature_summary.signatures.bridge.p50", selection)
        ratio = transfer_runtime_observation("derived.wsi.bridge.central_fraction_to_p90")
        self.assertIn(".p50 -", ratio)
        self.assertIn(".p90 -", ratio)
        self.assertIn("<= 1e-8 are unassessable, not zero", ratio)

    @staticmethod
    def cv_rule(feature: str) -> dict:
        return {"feature": feature, "positive_n": 10, "negative_n": 10,
                "reliability": "moderate-high", "rule": {"kind": "at_or_above", "threshold": 2.5},
                "cv_metrics": {"balanced_accuracy": 0.85, "precision": 0.8}}

    def test_reliable_cv_signal_cannot_hide_outside_candidate_coverage(self) -> None:
        evidence = self.evidence()
        feature = "derived.roi.bridge.max_minus_mean"
        evidence["feature_analysis"]["cross_validated_class_rules"] = {"Columnar": [self.cv_rule(feature)]}
        audit = signal_transfer_audit(self.policy(), evidence)
        self.assertEqual(audit["covered_count"], audit["candidate_count"])
        self.assertEqual(audit["required_cv_signal_count"], 1)
        self.assertEqual(audit["required_cv_signals_in_candidates"], 0)
        self.assertFalse(audit["complete"])
        self.assertTrue(any("Reliable CV signal missing" in issue for issue in audit["issues"]))
        self.assertTrue(policy_quality_issues(self.policy(), evidence))

    def test_exploratory_cv_rule_is_not_forced_into_required_coverage(self) -> None:
        evidence = self.evidence()
        rule = self.cv_rule("derived.roi.bridge.max_minus_mean")
        rule["reliability"] = "exploratory"
        evidence["feature_analysis"]["cross_validated_class_rules"] = {"Columnar": [rule]}
        self.assertTrue(signal_transfer_audit(self.policy(), evidence)["complete"])

    def test_unmapped_reliable_cv_feature_is_explicitly_excluded_not_silently_dropped(self) -> None:
        feature = "roi.scale.10x.fraction"
        rules = {"Columnar": [self.cv_rule(feature)]}
        contract = build_signal_transfer_summary([], ["Columnar"], [], {}, set(), {}, True, rules)
        self.assertEqual(len(contract["candidates"]), 1)
        candidate = contract["candidates"][0]
        self.assertEqual(candidate["feature"], feature)
        self.assertEqual(candidate["allowed_use"], "exclude")
        self.assertFalse(candidate["numeric_boundary_allowed"])
        evidence = {"feature_analysis": {"signal_transfer": contract, "cross_validated_class_rules": rules}}
        policy = {"learned_policy": {"signal_decisions": [{
            "signal_id": candidate["signal_id"], "disposition": "exclude",
            "reason": "ROI scale-selection metadata is not assessable tumor biology."}]}}
        self.assertTrue(signal_transfer_audit(policy, evidence)["complete"])
        policy["learned_policy"]["signal_decisions"][0]["disposition"] = "retain"
        self.assertFalse(signal_transfer_audit(policy, evidence)["complete"])

    def test_required_minimum_and_contrast_survive_modality_budgets(self) -> None:
        features = [f"wsi.context_{i}.max" for i in range(5)]
        features += ["wsi.mucin.min", "wsi.mucin.max", "derived.roi.bridge.max_minus_mean",
                     "derived.roi.bridge.p90_minus_mean"]
        records = [{"case_id": f"{cls}_{i}", "truth_value": cls,
                    "features": {feature: offset + i / 100 for feature in features}}
                   for cls, offset in [("Classic", 0), ("Columnar", 5)] for i in range(10)]
        signatures = {name: {"genes": ["KRT7"], "aggregation": "mean"}
                      for name in ["bridge", "mucin"] + [f"context_{i}" for i in range(5)]}
        rules = {"Columnar": [self.cv_rule(feature) for feature in features[:5] +
                              ["wsi.mucin.min", "derived.roi.bridge.max_minus_mean"]]}
        profiles = [{"feature": feature, "rank_score": i} for i, feature in enumerate(features)]
        with patch.object(learner, "cross_validated_feature_rule", side_effect=lambda records, feature, cls: self.cv_rule(feature)):
            contract = build_signal_transfer_summary(records, ["Classic", "Columnar"], profiles, {}, set(),
                                                     signatures, True, rules)
        candidates = [item for item in contract["candidates"] if item["class_value"] == "Columnar"]
        by_feature = {item["feature"]: item for item in candidates}
        self.assertTrue(all(rule["feature"] in by_feature for rule in rules["Columnar"]))
        minimum = by_feature["wsi.mucin.min"]
        contrast = by_feature["derived.roi.bridge.max_minus_mean"]
        self.assertTrue(minimum["requires_extremum_review"])
        self.assertEqual(minimum["allowed_use"], "supporting_rule")
        self.assertTrue(minimum["numeric_boundary_allowed"])
        self.assertEqual(contrast["modality"], "derived_contrast")
        self.assertIn("bridge", contrast["signature_definitions"])
        self.assertIn("max(values) - mean(values)", contrast["runtime_observation"])
        evidence = {"feature_analysis": {"signal_transfer": contract, "cross_validated_class_rules": rules}}
        policy = {"learned_policy": {"signal_decisions": [
            {"signal_id": item["signal_id"], "disposition": "exploratory",
             "reason": "Small-cohort screening requires further independent validation."}
            for item in contract["candidates"]]}}
        self.assertTrue(signal_transfer_audit(policy, evidence)["complete"])
        policy["learned_policy"]["signal_decisions"] = [
            item for item in policy["learned_policy"]["signal_decisions"]
            if item["signal_id"] != contrast["signal_id"]]
        self.assertFalse(signal_transfer_audit(policy, evidence)["complete"])

    def test_global_optional_cap_does_not_drop_required_cv_signals(self) -> None:
        classes = [f"Class_{i}" for i in range(8)]
        features = [f"wsi.program_{i}.max" for i in range(5)]
        records = [{"case_id": f"{cls}_{i}", "truth_value": cls,
                    "features": {feature: k + i / 100 for feature in features}}
                   for k, cls in enumerate(classes) for i in range(10)]
        signatures = {f"program_{i}": {"genes": ["KRT7"], "aggregation": "mean"} for i in range(5)}
        rules = {cls: [self.cv_rule(feature) for feature in features] for cls in classes}
        contract = build_signal_transfer_summary(
            records, classes, [{"feature": feature, "rank_score": 1} for feature in features],
            {}, set(), signatures, True, rules)
        self.assertEqual(len(contract["required_cv_signals"]), 40)
        self.assertEqual(len(contract["candidates"]), 40)
        self.assertEqual({item["signal_id"] for item in contract["candidates"]},
                         {transfer_signal_id(cls, feature) for cls in classes for feature in features})

    def test_minimum_retention_requires_extremum_and_background_risk_review(self) -> None:
        evidence = self.evidence()
        evidence["feature_analysis"]["signal_transfer"]["candidates"][0].update({
            "feature": "wsi.mucin.min", "requires_extremum_review": True})
        for reason in ["The training direction is stable with good CV support.",
                       "The minimum is strongly validated in this training cohort.",
                       "Background admixture is considered in the proxy interpretation."]:
            policy = self.policy()
            policy["learned_policy"]["signal_decisions"][0]["reason"] = reason
            self.assertFalse(signal_transfer_audit(policy, evidence)["complete"])
        policy["learned_policy"]["signal_decisions"][0]["reason"] = (
            "The minimum has stable internal support but may reflect a background patch or technical outlier."
        )
        self.assertTrue(signal_transfer_audit(policy, evidence)["complete"])

    def test_retained_contrast_is_compiled_with_formula_not_raw_max(self) -> None:
        evidence = self.evidence()
        feature = "derived.roi.bridge.max_minus_mean"
        evidence["feature_analysis"]["signal_transfer"]["candidates"][0].update({
            "feature": feature, "runtime_observation": transfer_runtime_observation(feature)})
        compiled, audit = materialize_signal_rules(self.policy(), evidence, 10)
        self.assertTrue(audit["complete"])
        self.assertIn(feature, compiled["diagnosis_context"]["decision_rules"][0])
        self.assertIn("max(values) - mean(values)", compiled["diagnosis_context"]["decision_rules"][0])
        self.assertNotIn("roi.bridge.max is", compiled["diagnosis_context"]["decision_rules"][0])

    def test_single_and_multi_round_overlays_preserve_decisions_and_audit(self) -> None:
        evidence = self.evidence()
        normalized, report = normalize_learned_policy(self.policy(), evidence, 10)
        for paths in [Path("train/predictions.csv"), [Path("train/predictions.csv"), Path("train_round2/predictions.csv")]]:
            overlay = build_policy_overlay(normalized, evidence, paths, report)
            self.assertEqual(overlay["learned_task_policy"]["signal_decisions"], [self.decision()])
            self.assertTrue(overlay["learned_task_policy"]["signal_transfer_audit"]["complete"])

    def test_legacy_policy_without_transfer_contract_is_unchanged(self) -> None:
        policy = {"learned_policy": {"summary": "legacy"}, "diagnosis_context": {"decision_rules": ["legacy"]}}
        compiled, audit = materialize_signal_rules(policy, {"feature_analysis": {}}, 10)
        self.assertEqual(compiled, policy)
        self.assertFalse(audit["enabled"])

    def test_topology_panel_admits_geometry_but_not_fixed_coverage_or_raw_counts(self) -> None:
        for feature in ["wsi.program.topology_largest_component_fraction_of_hot",
                        "wsi.program.topology_morans_i", "spatial_pair.a__b.hotspot_jaccard"]:
            self.assertTrue(joint_panel_feature_is_eligible(feature))
        for feature in ["wsi.program.topology_patch_fraction", "wsi.program.topology_hot_patch_count",
                        "wsi.program.topology_total_patches", "wsi.program.topology_hotspot_threshold"]:
            self.assertFalse(joint_panel_feature_is_eligible(feature))

    def test_modality_budgets_keep_small_class_spatial_and_wsi_signals(self) -> None:
        records = []
        for class_value, n, offset in [("Classic", 10, 0), ("Columnar", 7, 5)]:
            for i in range(n):
                features = {"wsi.columnar.max": offset + i / 10,
                            "wsi.nuclear_program.topology_largest_component_fraction_of_hot": offset / 10 + i / 100,
                            "wsi.proliferation.topology_largest_component_fraction_of_hot": offset / 10 + i / 1000,
                            "morphology.glandular_differentiation.roi_fraction": offset / 10 + i / 100}
                features.update({f"roi.columnar_{j}.mean": offset + i / 10 for j in range(25)})
                records.append({"case_id": f"{class_value}_{i}", "truth_value": class_value, "features": features})
        signatures = {name: {"genes": ["KRT7"], "aggregation": "mean"}
                      for name in ["columnar", "nuclear_program", "proliferation"] + [f"columnar_{j}" for j in range(25)]}
        result = summarize_features(records, 1, 1, ["Classic", "Columnar"], {},
                                    active_signatures=signatures, numeric_catalog_stable=True)
        candidates = result["signal_transfer"]["candidates"]
        columnar = [item for item in candidates if item["class_value"] == "Columnar"]
        self.assertTrue(any(item["modality"] == "wsi_distribution" for item in columnar))
        topology = [item for item in columnar if item["modality"] == "spatial_topology"]
        self.assertEqual(len(topology), 2)
        self.assertTrue(all(item["allowed_use"] == "supporting_rule" for item in topology))
        self.assertTrue(all(not item["numeric_boundary_allowed"] for item in columnar))
        self.assertTrue(all(item["allowed_use"] == "exploratory" for item in candidates if item["modality"] == "caption"))

    def test_failed_subsample_gate_cannot_become_supporting_rule(self) -> None:
        feature = "wsi.bridge.max"
        records = [
            {"case_id": f"Classic-{index}", "truth_value": "Classic",
             "features": {feature: float(index)}}
            for index in range(10)
        ] + [
            {"case_id": f"Columnar-{index}", "truth_value": "Columnar",
             "features": {feature: 10.0 + index}}
            for index in range(10)
        ]
        failed_rule = self.cv_rule(feature)
        failed_rule["subsample_stability"] = {
            "enabled": True,
            "status": "failed",
            "eligible_for_runtime_rule": False,
            "failure_reasons": ["holdout direction consistency 0.550 is below 0.800"],
        }
        with patch.object(
            learner,
            "cross_validated_feature_rule",
            side_effect=lambda records, feature, cls, **kwargs: copy.deepcopy(failed_rule),
        ):
            contract = build_signal_transfer_summary(
                records,
                ["Classic", "Columnar"],
                [{"feature": feature, "rank_score": 1.0}],
                {},
                set(),
                {"bridge": {"genes": ["KRT7"], "aggregation": "mean"}},
                True,
                {},
                {"enabled": True, "rounds": 100},
            )

        self.assertTrue(contract["candidates"])
        self.assertTrue(all(
            item["allowed_use"] == "exploratory"
            and not item["numeric_boundary_allowed"]
            for item in contract["candidates"]
        ))
        self.assertTrue(all(
            "failed repeated class-balanced" in " ".join(item["cautions"])
            for item in contract["candidates"]
        ))

    def test_rejected_subsample_feature_cannot_reappear_in_freeform_decision_rule(self) -> None:
        evidence = self.evidence()
        candidate = evidence["feature_analysis"]["signal_transfer"]["candidates"][0]
        candidate.update({
            "allowed_use": "exploratory",
            "subsample_stability": {
                "enabled": True,
                "eligible_for_runtime_rule": False,
                "failure_reasons": ["unstable holdout direction"],
            },
        })
        policy = self.policy()
        policy["learned_policy"]["signal_decisions"][0].update({
            "disposition": "exploratory",
            "reason": "Repeated balanced subsamples showed an unstable held-out direction.",
        })
        policy["diagnosis_context"]["decision_rules"] = [
            "For Class Columnar, use wsi.nuclear_program.topology_largest_component_fraction_of_hot as support."
        ]

        issues = policy_quality_issues(policy, evidence)

        self.assertTrue(any("rejected by repeated training subsampling" in issue for issue in issues))

        normalized, report = normalize_learned_policy(policy, evidence, 10)
        normalized_rules = normalized["diagnosis_context"]["decision_rules"]
        self.assertEqual(report["removed_unstable_subsample_rule_items"], 1)
        self.assertEqual(report["replaced_unstable_subsample_rule_classes"], ["Columnar"])
        self.assertTrue(any("Columnar" in item for item in normalized_rules))
        self.assertTrue(all(candidate["feature"] not in item for item in normalized_rules))
        self.assertFalse(any(
            "rejected by repeated training subsampling" in issue
            for issue in policy_quality_issues(normalized, evidence)
        ))

    def test_competing_class_in_conflict_text_is_not_rule_target(self) -> None:
        item = (
            "Training signal rules for Class Normal breast tissue: if wsi.marker.max is low, add soft "
            "support for Normal breast tissue; if discordant, assess Pathological benign lesion first."
        )
        targets = policy_item_target_classes(
            item,
            {"Normal breast tissue", "Pathological benign lesion"},
        )

        self.assertEqual(targets, {"Normal breast tissue"})

    def test_prompts_and_mock_support_complete_transfer_contract(self) -> None:
        prompts = load_yaml(Path(__file__).resolve().parents[1] / "pathology_agent/configs/prompts.yaml")
        for key in ["llm_training_policy_summarizer", "llm_training_policy_reviewer"]:
            text = prompts[key]["user"]
            self.assertIn("signal_decisions", text)
            self.assertIn("corroborating_evidence", text)
            self.assertIn("numeric_boundary_allowed", text)
            self.assertIn("training_subsample_stability", text)
            text.format(task="task", diagnosis_context="context", training_evidence_summary_json="{}",
                        draft_policy_json="{}", validation_issues_json="[]", max_policy_items=10)
        wrapper = LLMWrapper({"llm": {"mock": True}}, prompts)
        policy = wrapper.summarize_training_policy("task", self.evidence(), 10)
        self.assertTrue(signal_transfer_audit(policy, self.evidence())["complete"])


if __name__ == "__main__":
    unittest.main()
