"""Offline checks for configuration, installation resources and public entry points."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from pathology_agent.cli import apply_gpu_overrides, main
from pathology_agent.config import CONFIG_DIR, DEFAULT_CONFIG, load_config, merge_configs
from pathology_agent.io_utils import load_yaml, save_json, save_yaml
from pathology_agent.llm_wrapper import LLMWrapper
from pathology_agent.judge_agent import JudgeAgent
from pathology_agent.policy_learning import load_prediction_cases


GENES = ["MKI67", "TOP2A", "PCNA", "EPCAM", "KRT8", "KRT18"]


@pytest.fixture
def mock_config(tmp_path):
    config = {name: {"mock": True} for name in
              ("trident", "gigapath", "pathoclip", "pathor1", "llm", "stpath")}
    config["signature_designer"] = {"available_gene_symbols": GENES, "repair_enabled": False}
    config["stpath"]["mock_gene_names"] = GENES
    vocabulary = tmp_path / "vocabulary.json"
    save_json({gene: f"TEST_GENE_{index}" for index, gene in enumerate(GENES)}, vocabulary)
    config["stpath"]["gene_voc_path"] = str(vocabulary)
    config["runtime"] = {"cpu_threads": 1, "interop_threads": 1}
    path = tmp_path / "mock.yaml"
    save_yaml(config, path)
    return path


def test_packaged_configuration_resources():
    assert DEFAULT_CONFIG.is_file()
    prompts = load_yaml(CONFIG_DIR / "prompts.yaml")
    assert "llm_0_signature_designer" in prompts
    assert "llm_training_policy_reviewer" in prompts
    assert "llm_5_sufficiency" in prompts
    assert (CONFIG_DIR / "signatures.yaml").is_file()
    assert "experience_memory" not in load_config()


def test_default_paths_follow_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = load_config()
    assert config["paths"]["trident_root"] == str(tmp_path / "external/TRIDENT")
    assert config["gigapath"]["checkpoint_path"] == str(tmp_path / "models/gigapath/pytorch_model.bin")


def test_overlay_paths_are_relative_to_each_config(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_ROOT", str(tmp_path / "weights"))
    folder = tmp_path / "config"
    folder.mkdir()
    overlay = folder / "task.yaml"
    save_yaml({"paths": {"trident_root": "../tools/TRIDENT"},
               "pathor1": {"checkpoint_path": "${MODEL_ROOT}/captioner"}}, overlay)
    config = merge_configs(overlays=[overlay])
    assert config["paths"]["trident_root"] == str(tmp_path / "tools/TRIDENT")
    assert config["pathor1"]["checkpoint_path"] == str(tmp_path / "weights/captioner")
    assert config["paths"]["config_dir"] == str(CONFIG_DIR)


def test_unset_path_variable_is_rejected(tmp_path, monkeypatch):
    monkeypatch.delenv("STPATHAGENT_UNSET_TEST_ROOT", raising=False)
    path = tmp_path / "config.yaml"
    save_yaml({"paths": {"trident_root": "${STPATHAGENT_UNSET_TEST_ROOT}/TRIDENT"}}, path)
    with pytest.raises(ValueError, match="Unresolved environment"):
        load_config(path)


def test_credential_is_loaded_from_environment_and_not_persisted(tmp_path, monkeypatch):
    token = "synthetic-test-credential"
    monkeypatch.setenv("TEST_AGENT_KEY", token)
    wrapper = LLMWrapper({"llm": {"api_key_env": "TEST_AGENT_KEY"}}, {})
    assert wrapper.api_key == token
    path = tmp_path / "snapshot.yaml"
    data = {"llm": {"api_key": token, "api_key_env": "TEST_AGENT_KEY"},
            "nested": [{"password": token}]}
    save_yaml(data, path)
    assert token not in path.read_text()
    assert data["llm"]["api_key"] == token
    assert load_yaml(path)["llm"]["api_key"] is None


def test_gpu_overrides_include_every_model():
    config = {}
    apply_gpu_overrides(config, 2)
    assert config["trident"]["gpu"] == 2
    assert config["stpath"]["device"] == 2
    assert config["gigapath"]["device"] == "cuda:2"
    assert config["pathoclip"]["device"] == "cuda:2"
    assert config["pathor1"]["device_map"] == {"": "cuda:2"}
    apply_gpu_overrides(config, -1)
    assert config["stpath"]["device"] == "cpu"
    assert config["pathor1"]["device_map"] == {"": "cpu"}


@pytest.mark.parametrize("slide_count", [1, 2])
def test_public_cli_offline_pipeline(tmp_path, mock_config, slide_count):
    slides = [tmp_path / f"section_{index}.svs" for index in range(slide_count)]
    for slide in slides:
        slide.write_bytes(b"synthetic input for explicitly mocked image readers")
    output = tmp_path / "output"
    args = ["--wsi", *map(str, slides), "--task", "Describe the visible breast tissue.",
            "--task-config", str(mock_config), "--organ", "breast", "--gpu", "-1",
            "--output-dir", str(output)]
    assert main(args) == 0
    result = json.loads((output / "final/final_result.json").read_text())
    assert result["status"] == "sufficient"
    assert result["rois"]
    assert "Mock" in result["final_answer"]
    assert "experience_memory" not in result
    assert (output / "stpath/active_signatures.json").is_file()
    assert (output / "final/final_report.md").is_file()
    assert "Experience Memory" not in (output / "final/final_report.md").read_text()
    assert (output / "run_config.yaml").is_file()
    if slide_count == 2:
        patches = json.loads((output / "multislide_patches.json").read_text())
        ids = [patch["patch_id"] for scale in patches.values() for patch in scale]
        assert len(ids) == len(set(ids))
        assert len({patch["slide_id"] for scale in patches.values() for patch in scale}) == 2
    with pytest.raises(SystemExit) as exc:
        main(args)
    assert exc.value.code == 2


def test_cli_rejects_missing_input_before_creating_output(tmp_path):
    with pytest.raises(SystemExit) as exc:
        main(["--wsi", str(tmp_path / "absent.svs"), "--task", "Describe tissue",
              "--output-dir", str(tmp_path / "output")])
    assert exc.value.code == 2
    assert not (tmp_path / "output").exists()


def test_policy_loader_resolves_manifest_paths(tmp_path):
    case = tmp_path / "cases/example"
    save_json({"task_text": "Classify tissue.\nA. Class one\nB. Class two",
               "row": {"ID": "example", "Task": "subtype", "A": "Class one",
                       "B": "Class two", "Answer": "A", "patient_id": "patient-one"}},
              case / "case_metadata.json")
    save_json({"status": "sufficient", "task": "Classify tissue.", "rois": [],
               "final_answer": "A", "reasoning": "Synthetic test result."},
              case / "final/final_result.json")
    path = tmp_path / "training.csv"
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["ID", "Task", "Answer", "Prediction", "final_result_path"])
        writer.writeheader()
        writer.writerow({"ID": "example", "Task": "subtype", "Answer": "A", "Prediction": "A",
                         "final_result_path": "cases/example/final/final_result.json"})
    records = load_prediction_cases(path, {"subtype"}, False)
    assert len(records) == 1
    assert records[0]["truth_value"] == "Class one"
    assert records[0]["patient_id"] == "patient-one"
    assert records[0]["correct"] is True


@pytest.mark.parametrize("mode", ["full", "morphology_only", "st_only"])
def test_forced_answers_require_explicit_configuration(mode):
    judge = JudgeAgent(Mock(), {"evidence": {"mode": mode}})
    assert judge.force_final_choice is False
    assert judge.force_single_route_choice is False


@pytest.mark.parametrize("method", ["judge_sufficiency", "force_final_decision", "force_single_route_decision"])
def test_final_judge_prompts_render_with_current_case_evidence(monkeypatch, method):
    llm = LLMWrapper({"llm": {"max_retries": 1}}, load_yaml(CONFIG_DIR / "prompts.yaml"))
    completion = Mock(return_value='{"final_answer": "A", "reasoning": "ROI_0001"}')
    monkeypatch.setattr(llm, "_complete_text", completion)
    result = getattr(llm, method)(
        task="Options:\nA. Class one\nB. Class two",
        rois_with_ids=[{"roi_id": "ROI_0001", "caption": "Synthetic epithelial structures."}],
        iteration=0,
        wsi_signature_summary={"signatures": {"proliferation": {"p50": 0.5}}},
    )
    assert result["final_answer"] == "A"
    completion.assert_called_once()
    user_prompt = completion.call_args.args[1]
    assert "ROI_0001" in user_prompt
    assert "proliferation" in user_prompt
    assert "memory" not in user_prompt.lower()


def test_single_route_forced_answer_preserves_evidence_gap():
    llm = Mock()
    llm.judge_sufficiency.return_value = {
        "sufficient": False, "missing_evidence": ["Unresolved class overlap"]}
    llm.force_single_route_decision.return_value = {
        "sufficient": True, "final_answer": "A", "reasoning": "Forced option based on ROI_0001."}
    judge = JudgeAgent(llm, {"evidence": {"mode": "morphology_only"},
                            "iteration": {"max_iterations": 1, "force_choice_on_final_iteration": True}})
    result = judge.judge_sufficiency("Options:\nA. Class one\nB. Class two",
                                     [{"caption": "Synthetic epithelial structures."}], 0)
    assert result["final_answer"] == "A"
    assert result["forced_choice"] is True
    assert result["sufficient"] is False
    assert result["evidence_sufficient"] is False
    assert result["missing_evidence"] == ["Unresolved class overlap"]
