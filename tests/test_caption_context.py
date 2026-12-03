from __future__ import annotations

import copy
import unittest
from pathlib import Path

from pathology_agent.context_utils import format_caption_context, format_diagnosis_context
from pathology_agent.io_utils import load_yaml
from pathology_agent.pathor1_wrapper import PathoR1Wrapper, _pathor1_morphology_prompt


class CaptionContextTests(unittest.TestCase):
    def test_visual_context_only_includes_allowed_fields(self) -> None:
        config = {
            "caption_context": {
                "cohort": "EXAMPLE-ESOPHAGUS",
                "organ_site": "esophagus",
                "disease": "esophageal carcinoma",
                "specimen": "resection",
                "stain": "H&E",
                "guidance": ["Look for keratin pearls."],
                "caption_guidance": "Favor squamous features.",
                "prompt": "Select the squamous class.",
            }
        }
        original = copy.deepcopy(config)
        self.assertEqual(
            format_caption_context(config),
            "Organ/site: esophagus\nSpecimen: resection\nStain: H&E",
        )
        self.assertEqual(config, original)

    def test_fallback_diagnosis_context_does_not_restore_removed_fields(self) -> None:
        config = {
            "diagnosis_context": {
                "cohort": "EXAMPLE-BREAST",
                "organ_site": "breast",
                "disease": "invasive breast carcinoma",
                "specimen": "biopsy",
                "stain": "H&E",
                "caption_guidance": ["Prefer cohesive nests."],
                "class_labels": ["ductal", "lobular"],
            }
        }
        self.assertEqual(
            format_caption_context(config),
            "Organ/site: breast\nSpecimen: biopsy\nStain: H&E",
        )

    def test_removed_fields_only_caption_context_can_fall_back_to_organ(self) -> None:
        config = {
            "caption_context": {"cohort": "EXAMPLE-BLADDER", "disease": "carcinoma", "guidance": ["papillary"]},
            "diagnosis_context": {"organ_site": "urinary bladder", "caption_guidance": ["solid"]},
        }
        self.assertEqual(format_caption_context(config), "Organ/site: urinary bladder")

    def test_free_text_context_cannot_bypass_field_filter(self) -> None:
        config = {
            "caption_context": "Cohort: EXAMPLE-ESOPHAGUS\nDisease: carcinoma\nCaption guidance: choose squamous",
            "diagnosis_context": {"organ_site": "esophagus"},
        }
        self.assertEqual(format_caption_context(config), "Organ/site: esophagus")

    def test_missing_or_invalid_context_has_no_diagnostic_hints(self) -> None:
        for config in (
            {},
            {"caption_context": "Disease: carcinoma"},
            {"caption_context": {"cohort": "EXAMPLE-ESOPHAGUS", "guidance": ["glands"]}},
            {"caption_context": [], "diagnosis_context": "Disease: carcinoma"},
        ):
            with self.subTest(config=config):
                self.assertEqual(format_caption_context(config), "No additional caption context configured.")

    def test_caption_context_overrides_diagnosis_organ(self) -> None:
        config = {
            "caption_context": {"organ_site": "lung"},
            "diagnosis_context": {"organ_site": "breast", "cohort": "EXAMPLE-BREAST"},
        }
        self.assertEqual(format_caption_context(config), "Organ/site: lung")

    def test_other_agents_keep_diagnosis_context(self) -> None:
        config = {
            "diagnosis_context": {
                "cohort": "EXAMPLE-ESOPHAGUS",
                "disease": "esophageal carcinoma",
                "caption_guidance": ["Assess gland formation."],
                "decision_rules": ["Use repeated morphology."],
            }
        }
        text = format_diagnosis_context(config)
        self.assertIn("Cohort: EXAMPLE-ESOPHAGUS", text)
        self.assertIn("Disease: esophageal carcinoma", text)
        self.assertIn("Assess gland formation.", text)
        self.assertIn("Use repeated morphology.", text)

    def test_wrapper_prompt_omits_removed_context(self) -> None:
        wrapper = PathoR1Wrapper(
            {
                "caption_context": {
                    "cohort": "EXAMPLE-LUNG",
                    "organ_site": "lung",
                    "disease": "non-small-cell lung carcinoma",
                    "guidance": ["Search for lepidic growth."],
                }
            }
        )
        prompt = _pathor1_morphology_prompt(wrapper.caption_context)
        self.assertIn("Organ/site: lung", prompt)
        self.assertIn("Only output the final morphology description.", prompt)
        for removed in ("Cohort:", "Disease:", "Caption guidance:", "EXAMPLE-LUNG", "lepidic", "non-small-cell"):
            self.assertNotIn(removed, prompt)

    def test_prompt_uses_organ_only_for_visible_anatomical_terminology(self) -> None:
        prompt = _pathor1_morphology_prompt("Organ/site: lung")
        self.assertIn("Use the organ/site only to name structures actually visible", prompt)
        self.assertIn("do not fill in expected anatomy", prompt)
        self.assertNotIn("physiological", prompt)
        self.assertNotIn("normal anatomy", prompt)

    def test_prompt_forbids_diagnoses_inferences_and_quantification_without_exception(self) -> None:
        prompt = _pathor1_morphology_prompt("Organ/site: breast")
        for requirement in (
            "Do not give diagnoses, histological or molecular subtype labels",
            "normal/benign/malignant conclusions",
            "diagnostic or etiological inferences",
            "grades, prognosis, or test recommendations",
            "no counts, percentages, measurements, numeric estimates",
            "mitotic rates, or scores",
            "Use qualitative morphology terms only",
        ):
            self.assertIn(requirement, prompt)
        self.assertNotIn("unless that class is directly visible", prompt)
        self.assertNotIn("unless the visible morphology unambiguously supports", prompt)

    def test_prompt_does_not_treat_unassessable_features_as_absent(self) -> None:
        prompt = _pathor1_morphology_prompt()
        self.assertIn("state that it is not assessable", prompt)
        self.assertIn("do not infer its presence or absence", prompt)

    def test_prompt_prioritizes_visible_features_over_diagnostic_templates(self) -> None:
        prompt = _pathor1_morphology_prompt("Organ/site: lung")
        self.assertIn("Describe only the visible tissue morphology", prompt)
        self.assertIn("cell and nuclear morphology, staining", prompt)
        self.assertIn("tissue interfaces only where assessable", prompt)
        self.assertIn("most prominent visible features in a short paragraph", prompt)
        self.assertIn("No reasoning steps.", prompt)

    def test_prompt_keeps_generic_instructions_concise(self) -> None:
        prompt = _pathor1_morphology_prompt("Organ/site: lung\nSpecimen: resection\nStain: H&E")
        self.assertLessEqual(len(prompt.split()), 180)


class CaptionEvidencePromptTests(unittest.TestCase):
    PROMPT_KEYS = (
        "llm_1_st_roi_selector", "llm_2_st_conflict", "llm_3_morphology_queries",
        "llm_5_sufficiency", "llm_5_single_route_forced_choice", "llm_5_forced_choice",
        "llm_training_policy_summarizer", "llm_training_policy_reviewer",
    )

    @classmethod
    def setUpClass(cls) -> None:
        cls.prompts = load_yaml(Path(__file__).resolve().parents[1] / "pathology_agent" / "configs" / "prompts.yaml")

    def test_caption_consumers_and_relays_ignore_verdicts_at_system_priority(self) -> None:
        for key in self.PROMPT_KEYS:
            with self.subTest(prompt=key):
                system = self.prompts[key]["system"]
                for requirement in (
                    "Caption evidence rule: ignore diagnoses",
                    "histological or molecular subtype labels",
                    "grades or scores",
                    "normal/benign/malignant verdicts",
                    "explicit, assessable morphological observations",
                    "never the captioner's conclusions",
                    "takes precedence over conflicting task policies",
                ):
                    self.assertIn(requirement, system)

    def test_final_judges_have_no_signature_agreement_exception(self) -> None:
        for key in ("llm_5_sufficiency", "llm_5_single_route_forced_choice"):
            with self.subTest(prompt=key):
                user = self.prompts[key]["user"]
                self.assertIn("Always ignore", user)
                self.assertIn("even when other evidence agrees", user)
                self.assertIn("unassessable", user)
                self.assertIn("independent corroboration", user)
                self.assertIn("concrete observations", user)
                self.assertNotIn("unless the Signature and morphology evidence independently support it", user)

    def test_st_conflict_uses_observations_not_caption_diagnoses(self) -> None:
        user = self.prompts["llm_2_st_conflict"]["user"]
        self.assertIn("Do not infer glands or keratinization from a diagnosis word", user)
        self.assertIn("Do not reject or accept an ROI solely", user)
        self.assertIn("morphology is unassessable, not a direct contradiction", user)
        self.assertIn("cite concrete observations when marking conflict", user)

    def test_learners_preserve_supervised_labels_but_not_caption_class_rules(self) -> None:
        summarizer = self.prompts["llm_training_policy_summarizer"]["user"]
        reviewer = self.prompts["llm_training_policy_reviewer"]["user"]
        self.assertIn("This restriction does not apply to true training labels", summarizer)
        self.assertIn("Preserve this distinction in the learned runtime policy", summarizer)
        self.assertIn("Remove any rule that treats a caption's diagnosis", reviewer)
        self.assertIn("preserve legitimate supervised training labels", reviewer)

    def test_prompt_templates_keep_existing_json_shapes_and_placeholders(self) -> None:
        fields = {
            "task": "task", "diagnosis_context": "context", "iteration": 0,
            "missing_evidence_json": "[]", "existing_rois_json": "[]", "signature_scores_json": "{}",
            "signature_json": "{}", "caption": "Cohesive nests; the captioner's class verdict is ignored.",
            "morphology_query_mode_policy": "policy", "wsi_signature_summary_json": "{}",
            "experience_memory_summary_json": "{}", "rois_json": "[]", "evidence_mode_policy": "policy",
            "training_evidence_summary_json": "{}", "draft_policy_json": "{}",
            "validation_issues_json": "[]", "max_policy_items": 10,
        }
        for key in self.PROMPT_KEYS:
            with self.subTest(prompt=key):
                rendered = self.prompts[key]["user"].format(**fields)
                self.assertIn("task", rendered)
                self.assertIn('"', rendered)
        self.assertIn('"conflict": true', self.prompts["llm_2_st_conflict"]["user"].format(**fields))
        self.assertIn('"sufficient": true', self.prompts["llm_5_sufficiency"]["user"].format(**fields))


if __name__ == "__main__":
    unittest.main()
