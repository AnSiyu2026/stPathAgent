import json
from types import SimpleNamespace

import pytest

from pathology_agent.signature_designer import SignatureDesigner, _task_key_from_text


def task(question="What is the stage?", organ="lung", options=("pT1", "pT2"), kind="Staging"):
    return "\n".join([
        "Shared task header",
        f"Atomic task: {kind}",
        f"Known organ/site: {organ}",
        f"Question: {question}",
        "Options:", f"A. {options[0]}", f"B. {options[1]}",
        "Choose by option content.",
    ])


@pytest.fixture
def designer():
    calls = []

    def design_signatures(**kwargs):
        calls.append(kwargs)
        return {"signatures": [{"name": "panel", "genes": ["ERBB2"],
                                "expected_direction_by_class": {"A": "higher"}}]}

    llm = SimpleNamespace(model="mock", diagnosis_context="", design_signatures=design_signatures)
    config = {"signature_designer": {"enabled": True, "fallback_to_configured": False, "repair_enabled": False}}
    obj = SignatureDesigner(llm, config)
    obj._available_symbols = {"ERBB2": "ERBB2"}
    obj.calls = calls
    return obj


@pytest.mark.parametrize("changed", [
    task(question="What is the grade?"),
    task(organ="kidney"),
    task(kind="Grading"),
    task(options=("pT1", "pT3")),
])
def test_cache_isolated_by_question_organ_task_and_option_content(designer, changed):
    assert designer._cache_key(task()) != designer._cache_key(changed)


def test_diagnosis_context_also_participates_in_cache_identity(designer):
    original = designer._cache_key(task())
    designer.llm.diagnosis_context = "Organ/site: breast"
    assert designer._cache_key(task()) != original


def test_atomic_and_legacy_task_keys():
    assert _task_key_from_text(task()) == "staging"
    assert _task_key_from_text("Header\nTask type: HER2 Expression\nQuestion: Q") == "her2_expression"


def test_option_reordering_reuses_design_but_refreshes_labels(designer, tmp_path):
    original = task()
    reordered = task(options=("pT2", "pT1"))
    assert designer._cache_key(original) == designer._cache_key(reordered)
    active, first = designer.resolve_signatures(original, tmp_path / "case1", {})
    assert active and first["cache_hit"] is False
    assert first["cache_identity"]["task_context"]
    _, cached = designer.resolve_signatures(reordered, tmp_path / "case2", {})
    assert len(designer.calls) == 1 and cached["cache_hit"] == "memory"
    assert cached["task"] == reordered
    assert cached["task_options_by_label"] == {"A": "pT2", "B": "pT1"}
    assert cached["filtered_signatures"][0]["expected_direction_by_class"] == {"pT1": "higher"}
    designer._memory_cache.clear()
    _, disk = designer.resolve_signatures(original, tmp_path / "case3", {})
    assert len(designer.calls) == 1 and disk["cache_hit"] == "disk"


@pytest.mark.parametrize("corrupt_identity", ["old_version", "other_question", "missing_identity"])
def test_stale_disk_metadata_is_not_relabelled_as_current(designer, tmp_path, corrupt_identity):
    original = task()
    _, first = designer.resolve_signatures(original, tmp_path / "case", {})
    path = designer._cache_path(first["cache_key"], tmp_path / "case")
    cached = json.loads(path.read_text())
    if corrupt_identity == "old_version":
        cached["cache_identity"]["designer_version"] -= 1
    elif corrupt_identity == "other_question":
        cached["cache_identity"]["task_context"] = "unrelated question"
    else:
        cached.pop("cache_identity")
    path.write_text(json.dumps(cached))
    designer._memory_cache.clear()
    _, fresh = designer.resolve_signatures(original, tmp_path / "case", {})
    assert len(designer.calls) == 2 and fresh["cache_hit"] is False


def test_same_options_different_context_actually_design_again(designer, tmp_path):
    for index, text in enumerate([task(), task(organ="kidney"), task(question="What is the grade?")]):
        designer.resolve_signatures(text, tmp_path / str(index), {})
    assert len(designer.calls) == 3
