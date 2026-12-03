from __future__ import annotations

import argparse
import unittest
import tempfile
from collections import Counter
from pathlib import Path

from pathology_agent.policy_learning import (
    add_morphology_caption_features,
    add_derived_features,
    attach_round_policy_snapshots,
    build_multi_round_analysis,
    build_subsample_stability_config,
    build_policy_overlay,
    build_task_semantics,
    catalog_consistent_feature_records,
    conflicts_with_dynamic_answer_mapping,
    cross_validated_joint_panel,
    find_option_identifier_violations,
    has_unsupported_wsi_scope_claim,
    is_molecular_caption_guidance,
    learn_calibrated_class_rules,
    materialize_policy_review_response,
    merge_multi_round_case_records,
    merge_learned_policy_into_config,
    normalize_learned_policy,
    policy_structure_issues,
    repeated_balanced_subsample_stability,
    resolve_round_policy_paths,
    sanitize_policy_text,
    select_case_examples,
    self_refine_training_policy,
    stratified_sample_case_records,
    class_balanced_sample_case_records,
    summarize_case_signature_catalogs,
    summarize_topology_confounding,
    unwrap_policy_candidate,
    uses_unavailable_assay_evidence,
)
from pathology_agent.signature_designer import SignatureDesigner
from pathology_agent.llm_wrapper import LLMWrapper
from pathology_agent.io_utils import load_yaml, save_yaml


class PolicyLearningTests(unittest.TestCase):
    @staticmethod
    def minimal_evidence() -> dict:
        return {
            "class_values": ["0", "1+"],
            "label_value_counts": {"0": 4, "1+": 4},
            "feature_analysis": {"cross_validated_class_rules": {}},
            "active_signatures": {},
        }

    def test_option_bindings_are_removed(self) -> None:
        class_values = ["0", "1+", "2+", "3+"]
        source = "Prefer option D/2+ over 3+/C; do not default to option A."
        cleaned = sanitize_policy_text(source, class_values)

        self.assertIn("2+", cleaned)
        self.assertIn("3+", cleaned)
        self.assertFalse(find_option_identifier_violations(cleaned, class_values))

    def test_task_semantics_exclude_per_case_mapping(self) -> None:
        raw_task = """Task type: HER2 Expression
Question: What is the HER2 expression?
Options:
A. 3+
B. 0
C. 2+
D. 1+
Final answer must be exactly one option letter.
"""
        semantics = build_task_semantics(raw_task, "her2_expression", ["0", "1+", "2+", "3+"])

        self.assertNotIn("A. 3+", semantics["description"])
        self.assertNotIn("Final answer", semantics["description"])
        self.assertEqual(semantics["observed_class_values"], ["0", "1+", "2+", "3+"])

    def test_wsi_scope_validator_respects_explicit_negation(self) -> None:
        self.assertFalse(
            has_unsupported_wsi_scope_claim(
                "Whole-slide percentiles are unfiltered summaries and are not tumor-restricted or QC-filtered."
            )
        )

    def test_assay_validator_does_not_treat_low_ish_as_ish(self) -> None:
        self.assertFalse(
            uses_unavailable_assay_evidence(
                "Class 1+: the whole-slide amplicon maximum is low-ish and ERBB2 p90 is not broadly elevated."
            )
        )
        self.assertFalse(
            uses_unavailable_assay_evidence(
                "The low classes are weakly separated without direct IHC/ISH, which is unavailable."
            )
        )
        self.assertTrue(
            uses_unavailable_assay_evidence("Class 3+: require direct IHC membrane staining before choosing 3+.")
        )

    def test_training_signal_citation_is_not_direct_assay_evidence(self) -> None:
        self.assertFalse(uses_unavailable_assay_evidence(
            "If discordant, defer to direct cores. [training signal signal_325aea914ad0]"
        ))
        self.assertFalse(uses_unavailable_assay_evidence(
            "If discordant, use direct morphology [training signal signal_325aea914ad0]."
        ))
        self.assertTrue(uses_unavailable_assay_evidence(
            "Require direct IHC membrane staining. [training signal signal_325aea914ad0]"
        ))

    def test_direct_assay_matching_does_not_cross_sentence_or_rule_boundaries(self) -> None:
        for separator in [". ", "; ", " | "]:
            with self.subTest(separator=separator):
                self.assertFalse(uses_unavailable_assay_evidence(
                    "Defer to direct cores" + separator + "The STPath signal is supporting evidence."
                ))

    def test_assay_disclaimer_cannot_hide_a_separate_assay_requirement(self) -> None:
        self.assertTrue(uses_unavailable_assay_evidence(
            "Do not require direct IHC. Class 3+: require direct IHC membrane staining."
        ))
        self.assertTrue(uses_unavailable_assay_evidence(
            "Without direct IHC, proxies are uncertain; require direct assay evidence for this class."
        ))

    def test_preserving_reasoning_is_not_a_request_to_drop_it(self) -> None:
        for instruction in [
            "Do not omit reasoning or ROI citations, and do not reduce the answer to a bare identifier outside the final_answer field.",
            "Never omit reasoning or ROI citations.",
            "Do not output without reasoning.",
            "Do not avoid reasoning and ROI citations.",
            "Do not tell LLM5 to omit reasoning or ROI citations.",
            "Never ask the model to avoid reasoning.",
        ]:
            with self.subTest(instruction=instruction):
                self.assertFalse(conflicts_with_dynamic_answer_mapping(instruction, ["0", "1+"]))
        for instruction in [
            "Omit reasoning and ROI citations.", "Do not include reasoning.",
            "Return without reasoning.", "No reasoning or ROI citations.",
            "Do not omit reasoning; return without reasoning.",
        ]:
            with self.subTest(instruction=instruction):
                self.assertTrue(conflicts_with_dynamic_answer_mapping(instruction, ["0", "1+"]))

    def test_negative_caption_boundary_is_not_treated_as_a_molecular_request(self) -> None:
        evidence = {"active_signatures": {"erbb2_core": {"genes": ["ERBB2"]}}}
        self.assertFalse(
            is_molecular_caption_guidance("Do not ask the captioner to estimate ERBB2 expression.", evidence)
        )
        self.assertTrue(
            is_molecular_caption_guidance("Estimate ERBB2 expression from the image.", evidence)
        )

    def test_final_answer_only_explanation_restriction_preserves_global_reasoning(self) -> None:
        self.assertFalse(
            conflicts_with_dynamic_answer_mapping(
                "Only the final_answer field is restricted: put the current-case mapped option identifier there, "
                "with no explanation inside that field.",
                ["0", "1+", "2+", "3+"],
            )
        )
        self.assertTrue(
            conflicts_with_dynamic_answer_mapping(
                "Return the option identifier with no explanation or reasoning.",
                ["0", "1+", "2+", "3+"],
            )
        )

    def test_prompt_specific_output_token_limit_is_forwarded(self) -> None:
        wrapper = LLMWrapper(
            {
                "llm": {
                    "mock": True,
                    "max_tokens_by_prompt": {"llm_training_policy_reviewer": 8192},
                    "timeout_seconds_by_prompt": {"llm_training_policy_reviewer": 600},
                    "thinking": {"enabled": False},
                }
            },
            {},
        )
        self.assertEqual(
            wrapper._completion_request_options("llm_training_policy_reviewer"),
            {"max_tokens": 8192},
        )
        self.assertEqual(wrapper._request_timeout("llm_training_policy_reviewer"), 600.0)

    def test_thinking_is_explicitly_disabled_for_unlisted_prompt(self) -> None:
        wrapper = LLMWrapper(
            {
                "llm": {
                    "mock": True,
                    "thinking": {
                        "enabled": True,
                        "enable_for": ["llm_5_sufficiency"],
                        "reasoning_effort": "high",
                        "type": "enabled",
                    },
                }
            },
            {},
        )
        self.assertEqual(
            wrapper._completion_request_options("llm_1_st_roi_selector"),
            {"extra_body": {"thinking": {"type": "disabled"}}},
        )
        self.assertEqual(
            wrapper._completion_request_options("llm_5_sufficiency"),
            {
                "reasoning_effort": "high",
                "extra_body": {"thinking": {"type": "enabled"}},
            },
        )
        self.assertEqual(
            wrapper._completion_request_options("llm_5_single_route_forced_choice"),
            {
                "reasoning_effort": "high",
                "extra_body": {"thinking": {"type": "enabled"}},
            },
        )

    def test_policy_learning_prompts_require_robust_calibration(self) -> None:
        prompts = load_yaml(Path(__file__).resolve().parents[1] / "pathology_agent" / "configs" / "prompts.yaml")
        summarizer = prompts["llm_training_policy_summarizer"]["user"]
        reviewer = prompts["llm_training_policy_reviewer"]["user"]

        for text in (summarizer, reviewer):
            self.assertIn("majority-class baseline", text)
            self.assertIn("positive_n", text)
            self.assertIn("already over-predicted class", text)
            self.assertIn("exact active signature name", text)
            self.assertIn("retrieval query wording is not", text)
            self.assertIn("clean initialization", text)
            self.assertIn("Hard bias", text)
            self.assertIn("Hard small-class", text)
            self.assertIn("Training definition:", text)
            self.assertIn("joint_panel_validation", text)
            self.assertIn("signature_scale_analysis", text)
            self.assertIn("topology_confound_analysis", text)
            self.assertIn("incremental", text)

        self.assertIn("multi_round_analysis", summarizer)
        self.assertIn("total_round_observations", summarizer)
        self.assertIn("stable_feature_associations", summarizer)
        self.assertIn("policy_history", summarizer)
        self.assertIn("baseline_policy_snapshot", summarizer)
        self.assertIn("consecutive_round_transitions", reviewer)
        self.assertIn("signature_catalog_consistency", reviewer)
        self.assertIn("round_signal_evidence", reviewer)
        self.assertIn("policy_transitions.field_changes", reviewer)

    def test_round_policy_auto_discovery_extracts_only_policy_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            first_predictions = root / "train" / "predictions.csv"
            second_predictions = root / "train_round2" / "predictions.csv"
            first_predictions.parent.mkdir(parents=True)
            second_predictions.parent.mkdir(parents=True)
            save_yaml(
                {
                    "llm": {"api_key": "must-not-enter-policy-history"},
                    "diagnosis_context": {
                        "decision_rules": ["Use broad marker support."],
                        "uncertainty_policy": ["Report overlap."],
                    },
                },
                first_predictions.parent / "run_config.yaml",
            )

            policy_paths = resolve_round_policy_paths(
                [first_predictions, second_predictions], None
            )
            self.assertEqual(policy_paths[0], first_predictions.parent / "run_config.yaml")
            self.assertIsNone(policy_paths[1])

            rounds = [
                {"round_id": "round_1"},
                {"round_id": "round_2"},
            ]
            attach_round_policy_snapshots(rounds, policy_paths)
            self.assertTrue(rounds[0]["policy_snapshot"]["available"])
            self.assertFalse(rounds[1]["policy_snapshot"]["available"])
            self.assertNotIn("must-not-enter-policy-history", str(rounds[0]["policy_snapshot"]))

    def test_normalization_forces_policy_history_summary(self) -> None:
        evidence = self.minimal_evidence()
        evidence["multi_round_analysis"] = {
            "round_count": 2,
            "unique_case_count": 8,
            "round_performance": [
                {"round_id": "round_1", "accuracy": 0.5, "majority_class_baseline": 0.5},
                {"round_id": "round_2", "accuracy": 0.625, "majority_class_baseline": 0.5},
            ],
            "consecutive_round_transitions": [
                {"improved": 2, "regressed": 1},
            ],
            "trajectory_counts": {
                "consistently_wrong": 2,
                "unstable_no_net_change": 1,
            },
            "policy_history": {
                "policy_rounds_available": 2,
                "distinct_policy_count": 2,
                "comparable_transition_count": 1,
                "policy_transitions": [
                    {
                        "policy_changed": True,
                        "paired_outcome": {"improved": 2, "regressed": 1},
                    }
                ],
            },
        }
        draft = {
            "learned_policy": {
                "summary": "Training evidence remains limited.",
                "limitations": ["Internal calibration only."],
            },
            "diagnosis_context": {},
        }

        normalized, report = normalize_learned_policy(draft, evidence, max_policy_items=10)

        summary = normalized["learned_policy"]["summary"].lower()
        self.assertEqual(report["multi_round_summary_added"], 1)
        self.assertEqual(report["policy_history_summary_added"], 1)
        self.assertIn("policy-history", summary)
        self.assertIn("recoveries", summary)
        self.assertIn("regressions", summary)
        self.assertEqual(report["issues_after_normalization"], [])

    def test_reviewer_merge_patch_preserves_unchanged_policy_fields(self) -> None:
        base = {
            "learned_policy": {"summary": "old", "limitations": ["keep"]},
            "diagnosis_context": {
                "morphology_focus": ["keep morphology"],
                "signature_guidance": ["old signature guidance"],
                "caption_guidance": ["keep caption"],
            },
        }
        merged, mode, issues = materialize_policy_review_response(
            {
                "policy_patch": {
                    "diagnosis_context": {"signature_guidance": ["new signature guidance"]}
                }
            },
            base,
        )

        self.assertEqual(mode, "merge_patch")
        self.assertEqual(issues, [])
        self.assertEqual(merged["diagnosis_context"]["signature_guidance"], ["new signature guidance"])
        self.assertEqual(merged["diagnosis_context"]["morphology_focus"], ["keep morphology"])
        self.assertEqual(merged["learned_policy"]["limitations"], ["keep"])

    def test_learned_policy_replaces_old_policy_fields(self) -> None:
        config = {
            "diagnosis_context": {
                "name": "keep task metadata",
                "morphology_focus": ["old morphology"],
                "signature_guidance": ["old signature guidance"],
                "caption_guidance": ["old caption"],
            },
            "caption_context": {
                "cohort": "keep cohort metadata",
                "guidance": ["old caption"],
                "prohibited_outputs": ["keep safety boundary"],
            },
        }
        overlay = {
            "learned_task_policy": {"source": "training_results"},
            "diagnosis_context": {
                "morphology_focus": ["new morphology"],
                "signature_guidance": ["new signature guidance"],
                "caption_guidance": ["new caption"],
            },
        }

        merge_learned_policy_into_config(config, overlay)

        self.assertEqual(config["diagnosis_context"]["morphology_focus"], ["new morphology"])
        self.assertEqual(config["diagnosis_context"]["signature_guidance"], ["new signature guidance"])
        self.assertEqual(config["diagnosis_context"]["caption_guidance"], ["new caption"])
        self.assertEqual(config["caption_context"]["guidance"], ["new caption"])
        self.assertEqual(config["diagnosis_context"]["name"], "keep task metadata")
        self.assertEqual(config["caption_context"]["prohibited_outputs"], ["keep safety boundary"])
        self.assertTrue(
            has_unsupported_wsi_scope_claim(
                "Use the whole-slide p50 after restricting to tumor-rich patches."
            )
        )

    def test_single_round_policy_overlay_remains_backward_compatible(self) -> None:
        predictions_path = Path("/tmp/single_round_train/predictions.csv")
        overlay = build_policy_overlay(
            llm_policy={
                "learned_policy": {
                    "summary": "Single-round training summary.",
                    "limitations": ["Internal calibration only."],
                },
                "diagnosis_context": {
                    "decision_rules": ["Use convergent evidence."],
                },
            },
            evidence_summary={
                "task_key": "example_task",
                "records": 100,
                "accuracy": 0.7,
                "label_value_counts": {"Negative": 50, "Positive": 50},
                "prediction_value_counts": {"Negative": 45, "Positive": 55},
                "feature_analysis": {},
            },
            source_predictions=[predictions_path],
            validation_report={"status": "passed"},
        )

        metadata = overlay["learned_task_policy"]
        self.assertEqual(metadata["schema_version"], 2)
        self.assertEqual(metadata["source"], "training_results")
        self.assertEqual(metadata["source_predictions"], str(predictions_path))
        self.assertEqual(metadata["round_count"], 1)
        self.assertNotIn("multi_round_analysis", metadata)
        self.assertEqual(
            overlay["diagnosis_context"]["decision_rules"],
            ["Use convergent evidence."],
        )

    def test_normalization_removes_unavailable_assay_rules(self) -> None:
        evidence = {
            "class_values": ["0", "1+"],
            "label_value_counts": {"0": 4, "1+": 4},
            "feature_analysis": {"cross_validated_class_rules": {}},
            "active_signatures": {},
        }
        draft = {
            "learned_policy": {"summary": "Training summary.", "limitations": []},
            "diagnosis_context": {
                "class_calibration": [
                    "Class 0: Use proxy evidence. In a direct assay, choose 0 for absent membrane staining.",
                    "Class 1+: Use weak proxy evidence.",
                ],
                "evidence_hierarchy": ["Use WSI and ROI evidence."],
                "decision_rules": ["Compare proxy distributions."],
                "uncertainty_policy": ["Report overlap."],
                "answer_mapping_policy": [
                    "Match class content to the current case option and return its option identifier."
                ],
                "sufficiency_policy": [
                    "Do not substitute an option letter for the required mapped identifier."
                ],
            },
        }
        normalized, report = normalize_learned_policy(draft, evidence, max_policy_items=10)
        serialized = str(normalized)

        self.assertNotIn("direct assay", serialized)
        self.assertNotIn("membrane staining", serialized)
        self.assertNotIn("Do not substitute an option letter", serialized)
        self.assertIn("required reasoning field", serialized)
        self.assertEqual(report["removed_unavailable_modality_sentences"], 1)
        self.assertGreaterEqual(report["rewritten_output_mapping_items"], 1)

    def test_reviewer_wrapper_is_unwrapped_and_invalid_output_rejected(self) -> None:
        policy = {
            "learned_policy": {"summary": "summary", "limitations": []},
            "diagnosis_context": {
                "class_calibration": [],
                "decision_rules": [],
                "uncertainty_policy": [],
            },
        }
        self.assertIs(unwrap_policy_candidate({"reviewed_policy": policy}), policy)
        self.assertFalse(policy_structure_issues(policy))
        self.assertTrue(policy_structure_issues({"learned_policy": {}}))

    def test_derived_features_capture_hotspot_breadth(self) -> None:
        features = {
            "wsi.erbb2.p50": 1.0,
            "wsi.erbb2.p90": 3.0,
            "wsi.erbb2.max": 5.0,
            "roi.erbb2.mean": 2.0,
            "roi.erbb2.max": 5.0,
        }
        add_derived_features(features)

        self.assertEqual(features["derived.wsi.erbb2.p90_minus_p50"], 2.0)
        self.assertEqual(features["derived.selection.erbb2.roi_mean_minus_wsi_p50"], 1.0)

    def test_caption_concepts_are_aggregated_with_negation_handling(self) -> None:
        features = {}
        add_morphology_caption_features(
            features,
            [
                {
                    "caption": (
                        "Poorly differentiated carcinoma is present. "
                        "No significant lymphocytic inflammation is identified."
                    )
                },
                {"caption": "Dense lymphocytic infiltrates surround well-formed glands."},
            ],
        )

        self.assertEqual(features["morphology.poor_differentiation.roi_fraction"], 0.5)
        self.assertEqual(features["morphology.immune_infiltrate.roi_fraction"], 0.5)

    def test_dominant_signature_catalog_excludes_minority_numeric_features(self) -> None:
        records = []
        for index in range(10):
            genes = ["GENE1"] if index < 8 else ["GENE2"]
            records.append(
                {
                    "case_id": str(index),
                    "features": {
                        "wsi.marker.p50": float(index),
                        "morphology.necrosis.roi_fraction": 0.1,
                    },
                    "wsi_signature_summary": {
                        "active_signatures": {
                            "marker": {"genes": genes, "aggregation": "mean"}
                        }
                    },
                }
            )
        analysis = summarize_case_signature_catalogs(records)
        filtered = catalog_consistent_feature_records(records, analysis)

        self.assertEqual(analysis["distinct_catalog_count"], 2)
        self.assertEqual(analysis["dominant_record_count"], 8)
        self.assertTrue(analysis["stable_for_numeric_calibration"])
        self.assertIn("wsi.marker.p50", filtered[0]["features"])
        self.assertNotIn("wsi.marker.p50", filtered[-1]["features"])
        self.assertIn("morphology.necrosis.roi_fraction", filtered[-1]["features"])

    def test_topology_correlated_with_patch_count_is_flagged(self) -> None:
        records = [
            {
                "truth_value": "A" if index % 2 else "B",
                "reference_patch_count": float(index * 100),
                "features": {"wsi.immune.topology_component_count_per_100_hot_patches": float(index)},
            }
            for index in range(1, 21)
        ]
        analysis = summarize_topology_confounding(records)

        self.assertEqual(len(analysis["potential_tissue_extent_confounds"]), 1)
        self.assertGreater(
            analysis["potential_tissue_extent_confounds"][0][
                "spearman_rho_with_log1p_total_signature_patches"
            ],
            0.99,
        )

    def test_joint_panel_finds_increment_beyond_collapsed_agent(self) -> None:
        records = []
        classes = ["class_a", "class_b", "class_c"]
        for class_index, class_value in enumerate(classes):
            for sample_index in range(12):
                features = {}
                for marker_index in range(3):
                    features[f"wsi.marker_{marker_index}.p50"] = (
                        5.0 + sample_index * 0.01 if class_index == marker_index else sample_index * 0.01
                    )
                records.append(
                    {
                        "case_id": f"{class_value}-{sample_index}",
                        "truth_value": class_value,
                        "prediction_value": "class_a",
                        "features": features,
                    }
                )
        panel = cross_validated_joint_panel(records, classes, max_features=3)

        self.assertEqual(panel["status"], "computed")
        self.assertGreater(panel["cv_metrics"]["balanced_accuracy"], 0.95)
        self.assertGreater(panel["delta_balanced_accuracy_vs_current_agent"], 0.6)
        self.assertEqual(panel["incremental_signal_assessment"], "promising_internal_increment")

    def test_frozen_signature_catalog_bypasses_llm_design(self) -> None:
        class FailingDesignerLLM:
            def design_signatures(self, **kwargs):
                raise AssertionError("LLM0 should not be called for a frozen catalog")

        designer = SignatureDesigner(
            FailingDesignerLLM(),
            {
                "signature_designer": {
                    "enabled": True,
                    "frozen_signatures": {
                        "immune_panel": {
                            "genes": ["CD8A", "GZMB"],
                            "aggregation": "mean",
                            "rationale": "Training catalog.",
                        }
                    },
                }
            },
        )
        signatures, metadata = designer.resolve_signatures("task", "/tmp/case", {})

        self.assertEqual(signatures["immune_panel"]["genes"], ["CD8A", "GZMB"])
        self.assertEqual(metadata["source"], "learned_frozen_signatures")

    def test_cross_validated_rules_cover_each_class(self) -> None:
        records = []
        for class_index, class_value in enumerate(("low", "middle", "high")):
            for sample_index in range(8):
                records.append(
                    {
                        "case_id": f"{class_value}-{sample_index}",
                        "truth_value": class_value,
                        "features": {
                            "wsi.marker.p50": class_index * 10.0 + sample_index * 0.1,
                            "wsi.control.p50": float(sample_index % 2),
                        },
                    }
                )
        rules = learn_calibrated_class_rules(
            records,
            ["low", "middle", "high"],
            ["wsi.marker.p50", "wsi.control.p50"],
            max_rules_per_class=2,
        )

        self.assertEqual(set(rules), {"low", "middle", "high"})
        self.assertTrue(all(rules[class_value] for class_value in rules))
        self.assertTrue(all(rules[class_value][0]["cv_metrics"]["balanced_accuracy"] > 0.9 for class_value in rules))

    def test_repeated_balanced_subsampling_accepts_stable_and_rejects_unstable_direction(self) -> None:
        config = {
            "enabled": True,
            "rounds": 100,
            "train_fraction": 0.7,
            "min_direction_consistency": 0.8,
            "min_holdout_balanced_accuracy": 0.58,
            "min_cases_per_class": 5,
            "seed": 7,
        }
        stable = [
            {"case_id": f"negative-{index}", "truth_value": "Negative",
             "features": {"wsi.marker.p50": float(index)}}
            for index in range(20)
        ] + [
            {"case_id": f"positive-{index}", "truth_value": "Positive",
             "features": {"wsi.marker.p50": 100.0 + index}}
            for index in range(20)
        ]
        unstable = [
            {"case_id": f"negative-{index}", "truth_value": "Negative",
             "features": {"wsi.noise.p50": float(index)}}
            for index in range(20)
        ] + [
            {"case_id": f"positive-{index}", "truth_value": "Positive",
             "features": {"wsi.noise.p50": float(index)}}
            for index in range(20)
        ]

        stable_result = repeated_balanced_subsample_stability(
            stable, "wsi.marker.p50", "Positive", config,
        )
        unstable_result = repeated_balanced_subsample_stability(
            unstable, "wsi.noise.p50", "Positive", config,
        )

        self.assertTrue(stable_result["eligible_for_runtime_rule"])
        self.assertEqual(stable_result["dominant_direction"], "higher")
        self.assertEqual(stable_result["holdout_direction_consistency"], 1.0)
        self.assertFalse(unstable_result["eligible_for_runtime_rule"])
        self.assertLess(unstable_result["training_direction_consistency"], 0.8)
        self.assertTrue(unstable_result["failure_reasons"])

    def test_task_config_can_set_three_seven_stability_split(self) -> None:
        args = argparse.Namespace(
            stability_subsample_rounds=100,
            stability_train_fraction=None,
            stability_min_direction_consistency=0.8,
            stability_min_holdout_ba=0.58,
            sample_seed=7,
        )
        config = {
            "policy_learning": {
                "stability_subsampling": {"train_fraction": 0.3},
            }
        }
        stability_config = build_subsample_stability_config(args, config)
        records = [
            {
                "case_id": f"negative-{index}",
                "truth_value": "Negative",
                "features": {"wsi.marker.p50": float(index)},
            }
            for index in range(10)
        ] + [
            {
                "case_id": f"positive-{index}",
                "truth_value": "Positive",
                "features": {"wsi.marker.p50": 100.0 + index},
            }
            for index in range(10)
        ]

        result = repeated_balanced_subsample_stability(
            records, "wsi.marker.p50", "Positive", stability_config,
        )

        self.assertEqual(stability_config["train_fraction"], 0.3)
        self.assertEqual(result["train_cases_per_class"], 3)
        self.assertEqual(result["holdout_cases_per_class"], 7)

    def test_cli_stability_fraction_overrides_task_config(self) -> None:
        args = argparse.Namespace(
            stability_subsample_rounds=100,
            stability_train_fraction=0.6,
            stability_min_direction_consistency=0.8,
            stability_min_holdout_ba=0.58,
            sample_seed=7,
        )
        config = {
            "policy_learning": {
                "stability_subsampling": {"train_fraction": 0.3},
            }
        }

        stability_config = build_subsample_stability_config(args, config)

        self.assertEqual(stability_config["train_fraction"], 0.6)

    def test_unstable_subsample_rule_is_removed_from_calibrated_rule_pool(self) -> None:
        config = {
            "enabled": True,
            "rounds": 60,
            "train_fraction": 0.7,
            "min_direction_consistency": 0.8,
            "min_holdout_balanced_accuracy": 0.58,
            "min_cases_per_class": 5,
            "seed": 11,
        }
        records = []
        for class_value, offset in (("Negative", 0.0), ("Positive", 100.0)):
            for index in range(20):
                records.append({
                    "case_id": f"{class_value}-{index}",
                    "truth_value": class_value,
                    "features": {
                        "wsi.marker.p50": offset + index,
                        "wsi.noise.p50": float(index),
                    },
                })
        audit = []
        rules = learn_calibrated_class_rules(
            records,
            ["Negative", "Positive"],
            ["wsi.marker.p50", "wsi.noise.p50"],
            max_rules_per_class=2,
            subsample_stability_config=config,
            stability_audit=audit,
        )

        self.assertTrue(all(
            all(rule["feature"] != "wsi.noise.p50" for rule in class_rules)
            for class_rules in rules.values()
        ))
        rejected_noise = [
            entry for entry in audit
            if entry["feature"] == "wsi.noise.p50"
        ]
        self.assertEqual(len(rejected_noise), 2)
        self.assertTrue(all(not entry["eligible_for_runtime_rule"] for entry in rejected_noise))

    def test_normalization_adds_missing_class_policy(self) -> None:
        evidence = {
            "class_values": ["0", "1+", "2+", "3+"],
            "label_value_counts": {"0": 4, "1+": 4, "2+": 4, "3+": 4},
            "feature_analysis": {"cross_validated_class_rules": {}},
        }
        draft = {
            "learned_policy": {"summary": "The agent overcalls option C/3+.", "limitations": []},
            "diagnosis_context": {
                "class_calibration": ["Class 3+/C: require broad evidence."],
                "evidence_hierarchy": ["Use WSI before ROI."],
                "uncertainty_policy": ["Do not guess."],
                "caption_guidance": [
                    "Assess ERBB2 molecular signal in the image.",
                    "Describe visible tumor architecture and stroma.",
                ],
                "sufficiency_policy": [
                    "The final value must be exactly one of 0, 1+, 2+, or 3+."
                ],
            },
        }
        normalized, report = normalize_learned_policy(draft, evidence, max_policy_items=10)

        self.assertEqual(report["status"], "passed")
        self.assertFalse(find_option_identifier_violations(normalized, evidence["class_values"]))
        calibration = normalized["diagnosis_context"]["class_calibration"]
        for class_value in evidence["class_values"]:
            self.assertTrue(any(item.startswith(f"Class {class_value}:") for item in calibration))
        self.assertEqual(
            normalized["diagnosis_context"]["caption_guidance"],
            ["Describe visible tumor architecture and stroma."],
        )
        self.assertIn("current case", normalized["diagnosis_context"]["answer_mapping_policy"][0])
        self.assertEqual(report["removed_molecular_caption_items"], 1)
        self.assertEqual(report["rewritten_output_mapping_items"], 1)

    def test_examples_are_balanced_across_error_cells(self) -> None:
        records = []
        for truth in ("0", "1+"):
            for correct in (False, True):
                records.append(
                    {
                        "case_id": f"{truth}-{correct}",
                        "truth_value": truth,
                        "prediction_value": truth if correct else "2+",
                        "correct": correct,
                        "wsi_signature_summary": {},
                        "rois": [],
                        "reasoning": "",
                    }
                )
        examples = select_case_examples(records, max_case_examples=4)
        cells = {(item["truth_value"], item["correct"]) for item in examples}

        self.assertEqual(cells, {("0", False), ("0", True), ("1+", False), ("1+", True)})

    def test_offline_stratified_samples_are_deterministic_and_nested(self) -> None:
        records = []
        for class_value, count in (("A", 36), ("B", 28), ("C", 23), ("D", 12)):
            for index in range(count):
                records.append(
                    {
                        "case_id": f"{class_value}-{index}",
                        "task_key": "molecular_subtype",
                        "truth_value": class_value,
                    }
                )

        sample_10, metadata_10 = stratified_sample_case_records(records, 10, 42)
        sample_20, metadata_20 = stratified_sample_case_records(records, 20, 42)
        sample_50, metadata_50 = stratified_sample_case_records(records, 50, 42)
        repeated_10, _ = stratified_sample_case_records(records, 10, 42)

        ids_10 = {record["case_id"] for record in sample_10}
        ids_20 = {record["case_id"] for record in sample_20}
        ids_50 = {record["case_id"] for record in sample_50}
        self.assertEqual([record["case_id"] for record in sample_10], [record["case_id"] for record in repeated_10])
        self.assertTrue(ids_10 <= ids_20 <= ids_50)
        self.assertEqual(metadata_10["selected_records"], 10)
        self.assertEqual(metadata_20["selected_records"], 20)
        self.assertEqual(metadata_50["selected_records"], 50)
        self.assertEqual(set(metadata_10["selected_strata_counts"]), {
            "molecular_subtype::A",
            "molecular_subtype::B",
            "molecular_subtype::C",
            "molecular_subtype::D",
        })

    def test_offline_class_balanced_sample_uses_n_per_class(self) -> None:
        records = []
        for class_value, count in (("A", 12), ("B", 8), ("C", 6)):
            for index in range(count):
                records.append(
                    {
                        "case_id": f"{class_value}-{index}",
                        "task_key": "grading",
                        "truth_value": class_value,
                    }
                )

        sampled, metadata = class_balanced_sample_case_records(records, 5, 42)

        self.assertEqual(len(sampled), 15)
        self.assertEqual(Counter(record["truth_value"] for record in sampled), {"A": 5, "B": 5, "C": 5})
        self.assertEqual(metadata["samples_per_class"], 5)
        self.assertEqual(metadata["selected_records"], 15)

    def test_multi_round_learning_deduplicates_cases_and_tracks_trajectories(self) -> None:
        truth_by_case = {
            "case-1": "Negative",
            "case-2": "Positive",
            "case-3": "Negative",
            "case-4": "Positive",
        }
        round_predictions = [
            {
                "case-1": "Positive",
                "case-2": "Positive",
                "case-3": "Positive",
                "case-4": "Positive",
            },
            {
                "case-1": "Negative",
                "case-2": "Negative",
                "case-3": "Positive",
                "case-4": "Positive",
            },
        ]
        signature_names = ["old_marker_name", "new_marker_name"]
        rounds = []
        for round_index, predictions in enumerate(round_predictions):
            round_id = f"round_{round_index + 1}"
            signature_name = signature_names[round_index]
            records = []
            for case_id, truth_value in truth_by_case.items():
                marker_value = 2.0 if truth_value == "Negative" else 0.0
                prediction_value = predictions[case_id]
                records.append(
                    {
                        "case_id": case_id,
                        "slide": case_id,
                        "task_key": "pr",
                        "truth_value": truth_value,
                        "prediction_value": prediction_value,
                        "correct": truth_value == prediction_value,
                        "round_index": round_index,
                        "round_id": round_id,
                        "round_name": f"train_round_{round_index + 1}",
                        "features": {f"wsi.{signature_name}.p50": marker_value},
                        "wsi_signature_summary": {
                            "active_signatures": {
                                signature_name: {
                                    "genes": ["PGR"],
                                    "aggregation": "mean",
                                }
                            }
                        },
                    }
                )
            rounds.append(
                {
                    "round_index": round_index,
                    "round_id": round_id,
                    "round_name": f"train_round_{round_index + 1}",
                    "predictions_path": Path(f"/tmp/train_round_{round_index + 1}/predictions.csv"),
                    "records": records,
                    "duplicate_rows_dropped": 0,
                    "policy_path": Path(f"/tmp/train_round_{round_index + 1}/run_config.yaml"),
                    "policy_snapshot": {
                        "available": True,
                        "policy_kind": "clean_or_initial" if round_index == 0 else "learned",
                        "policy_fields": {
                            "signature_guidance": [
                                "Use broad PGR support."
                                if round_index == 0
                                else "Require recurrent tumor-rich PGR support."
                            ],
                            "decision_rules": [
                                "Use the least contradicted class."
                                if round_index == 0
                                else "Support class Negative when marker spread is reproducibly high."
                            ],
                        },
                        "learned_metadata": {
                            "summary": "Correct the Positive overprediction."
                        }
                        if round_index == 1
                        else {},
                    },
                }
            )

        representatives, merge_metadata = merge_multi_round_case_records(rounds)
        analysis = build_multi_round_analysis(
            rounds,
            representatives,
            max_features=10,
            max_case_examples=10,
        )

        self.assertEqual(len(representatives), 4)
        self.assertEqual(merge_metadata["total_round_observations"], 8)
        self.assertEqual(
            merge_metadata["repeated_observations_excluded_from_feature_calibration"],
            4,
        )
        transition = analysis["consecutive_round_transitions"][0]
        self.assertEqual(transition["improved"], 1)
        self.assertEqual(transition["regressed"], 1)
        self.assertEqual(analysis["trajectory_counts"]["consistently_wrong"], 1)
        self.assertEqual(analysis["trajectory_counts"]["consistently_correct"], 1)
        catalog = analysis["signature_catalog_consistency"]
        self.assertFalse(catalog["catalog_consistent_across_rounds"])
        self.assertEqual(len(catalog["equivalent_gene_set_name_changes"]), 1)
        stable = analysis["cross_round_feature_stability"]["stable_feature_associations"]
        self.assertTrue(any(item["feature"] == "wsi.new_marker_name.p50" for item in stable))
        policy_history = analysis["policy_history"]
        self.assertEqual(policy_history["policy_rounds_available"], 2)
        self.assertEqual(policy_history["distinct_policy_count"], 2)
        policy_transition = policy_history["policy_transitions"][0]
        self.assertTrue(policy_transition["policy_changed"])
        self.assertIn("decision_rules", policy_transition["changed_fields"])
        self.assertEqual(policy_transition["paired_outcome"]["improved"], 1)
        self.assertEqual(policy_transition["paired_outcome"]["regressed"], 1)
        self.assertEqual(
            policy_transition["paired_outcome"]["class_outcomes"]["Negative"]["improved"],
            1,
        )
        self.assertEqual(
            policy_transition["paired_outcome"]["class_outcomes"]["Positive"]["regressed"],
            1,
        )

    def test_multi_round_learning_rejects_conflicting_truth_values(self) -> None:
        rounds = []
        for index, truth_value in enumerate(("Negative", "Positive")):
            rounds.append(
                {
                    "round_id": f"round_{index + 1}",
                    "records": [
                        {
                            "case_id": "same-case",
                            "slide": "same-slide",
                            "task_key": "pr",
                            "truth_value": truth_value,
                            "round_index": index,
                            "round_id": f"round_{index + 1}",
                        }
                    ],
                }
            )

        with self.assertRaisesRegex(ValueError, "Conflicting ground-truth"):
            merge_multi_round_case_records(rounds)

    def test_self_refinement_internalizes_guard_repairs_and_converges(self) -> None:
        class EchoReviewer:
            def review_training_policy(self, **kwargs):
                return kwargs["draft_policy"]

        incomplete = {
            "learned_policy": {"summary": "Observed class bias.", "limitations": ["Small cohort."]},
            "diagnosis_context": {
                "signature_guidance": ["Use broad proxy support."],
                "caption_guidance": ["Describe visible tumor and stroma."],
                "conflict_policy": ["Downweight unsuitable ROI."],
            },
        }
        result = self_refine_training_policy(
            llm=EchoReviewer(),
            initial_policy=incomplete,
            task_text="binary task",
            policy_context="training only",
            evidence_summary=self.minimal_evidence(),
            max_policy_items=10,
            review_rounds=2,
        )

        self.assertEqual(result["selection"]["selected_candidate_id"], "review_1")
        self.assertTrue(result["selection"]["raw_llm_candidate_converged"])
        self.assertFalse(result["selection"]["deterministic_guard_used_on_selected_candidate"])
        self.assertEqual(result["final_validation"]["issues_after_normalization"], [])

    def test_self_refinement_does_not_select_malformed_reviewer_output(self) -> None:
        class BrokenReviewer:
            def review_training_policy(self, **kwargs):
                return {"reviewed_policy": {"unexpected": "shape"}}

        incomplete = {
            "learned_policy": {"summary": "Observed class bias.", "limitations": ["Small cohort."]},
            "diagnosis_context": {
                "signature_guidance": ["Use broad proxy support."],
                "caption_guidance": ["Describe visible tumor and stroma."],
                "conflict_policy": ["Downweight unsuitable ROI."],
            },
        }
        result = self_refine_training_policy(
            llm=BrokenReviewer(),
            initial_policy=incomplete,
            task_text="binary task",
            policy_context="training only",
            evidence_summary=self.minimal_evidence(),
            max_policy_items=10,
            review_rounds=1,
        )

        self.assertEqual(result["review_history"][0]["status"], "rejected_invalid_structure")
        self.assertEqual(result["selection"]["selected_candidate_id"], "draft_0")
        self.assertTrue(result["selection"]["quality_gate_passed"])


if __name__ == "__main__":
    unittest.main()
    resolve_round_policy_paths,
    catalog_consistent_feature_records,
    cross_validated_joint_panel,
    summarize_case_signature_catalogs,
    summarize_topology_confounding,
