from unittest.mock import Mock

import pytest
from PIL import Image, PngImagePlugin, UnidentifiedImageError

from pathology_agent.data_structures import ExternalModelError
from pathology_agent.pathor1_wrapper import PathoR1Wrapper, _pathor1_morphology_prompt


@pytest.fixture
def default_png_limits(monkeypatch):
    monkeypatch.setattr(PngImagePlugin, "MAX_TEXT_CHUNK", 1024 * 1024)
    monkeypatch.setattr(PngImagePlugin, "MAX_TEXT_MEMORY", 64 * 1024 * 1024)


def make_wrapper(**pathor1_settings):
    class Inputs(dict):
        input_ids = [[10, 11]]

        def to(self, device):
            return self

    wrapper = PathoR1Wrapper({"pathor1": {"max_new_tokens": 128, **pathor1_settings}})
    wrapper._model = Mock(device="cpu")
    wrapper._model.generate.return_value = [[10, 11, 99]]
    wrapper._processor = Mock(return_value=Inputs())
    wrapper._processor.apply_chat_template.return_value = "rendered prompt"
    wrapper._processor.batch_decode.return_value = [" Visible tissue morphology. "]

    def process_vision_info(messages):
        image = messages[0]["content"][0]["image"]
        assert isinstance(image, Image.Image)
        assert image.mode == "RGB"
        image.load()
        return [image], None

    wrapper._process_vision_info = Mock(side_effect=process_vision_info)
    return wrapper


@pytest.mark.parametrize("extension", ["png", "jpg"])
def test_describe_patch_uses_decoded_image_and_preserves_prompt(tmp_path, extension):
    patch = tmp_path / f"patch.{extension}"
    with Image.new("RGB", (256, 256), (241, 241, 242)) as image:
        image.save(patch)
    wrapper = make_wrapper()

    assert wrapper.describe_patch(str(patch), task="PRIVATE TASK") == "Visible tissue morphology."
    messages = wrapper._process_vision_info.call_args.args[0]
    assert messages[0]["content"][1]["text"] == _pathor1_morphology_prompt(wrapper.caption_context)
    assert "PRIVATE TASK" not in messages[0]["content"][1]["text"]
    wrapper._model.generate.assert_called_once_with(max_new_tokens=128)
    assert wrapper._processor.batch_decode.call_args.args[0] == [[99]]
    with pytest.raises(ValueError, match="closed image"):
        messages[0]["content"][0]["image"].getpixel((0, 0))


def test_describe_patch_handles_large_icc_profile(tmp_path, default_png_limits):
    patch = tmp_path / "large_icc.png"
    with Image.new("RGB", (256, 256), (241, 241, 242)) as image:
        image.save(patch, icc_profile=b"x" * (1687824))
    original_bytes = patch.read_bytes()
    with pytest.raises(ValueError, match="MAX_TEXT_CHUNK"):
        Image.open(patch)

    wrapper = make_wrapper()

    def check_pixels(messages):
        image = messages[0]["content"][0]["image"]
        assert image.mode == "RGB"
        assert image.size == (256, 256)
        assert image.getpixel((0, 0)) == (241, 241, 242)
        return [image], None

    wrapper._process_vision_info.side_effect = check_pixels
    assert wrapper.describe_patch(str(patch)) == "Visible tissue morphology."
    assert patch.read_bytes() == original_bytes


def test_corrupt_image_is_still_reported(tmp_path):
    patch = tmp_path / "corrupt.png"
    patch.write_bytes(b"not a PNG")
    wrapper = make_wrapper()
    with pytest.raises(ExternalModelError, match="Patho-R1 description failed") as error:
        wrapper.describe_patch(str(patch))
    assert isinstance(error.value.__cause__, UnidentifiedImageError)
    wrapper._model.generate.assert_not_called()


def test_image_is_closed_on_preprocessing_error(tmp_path):
    patch = tmp_path / "patch.png"
    with Image.new("RGB", (256, 256)) as image:
        image.save(patch)
    wrapper = make_wrapper()
    wrapper._process_vision_info.side_effect = RuntimeError("preprocessing failed")
    with pytest.raises(ExternalModelError, match="preprocessing failed"):
        wrapper.describe_patch(str(patch))
    image = wrapper._process_vision_info.call_args.args[0][0]["content"][0]["image"]
    with pytest.raises(ValueError, match="closed image"):
        image.getpixel((0, 0))


def test_mock_mode_does_not_load_images(tmp_path):
    patch = tmp_path / "mock.png"
    patch.touch()
    wrapper = PathoR1Wrapper({"pathor1": {"mock": True}})
    assert wrapper.describe_patch(str(patch)) == "Mock Patho-R1 morphology description for smoke testing."
    assert wrapper._model is None


def test_observation_profile_reaches_model_and_refreshes_organ(tmp_path):
    patch = tmp_path / "patch.png"
    with Image.new("RGB", (256, 256), (241, 241, 242)) as image:
        image.save(patch)
    wrapper = make_wrapper(prompt_profile="observation_only")
    for organ in ("breast", "skin"):
        wrapper.caption_context = f"Organ/site: {organ}"
        wrapper.describe_patch(str(patch), task="PRIVATE_DIAGNOSIS_HINT")
        messages = wrapper._process_vision_info.call_args.args[0]
        prompt = messages[0]["content"][1]["text"]
        assert prompt == _pathor1_morphology_prompt(wrapper.caption_context, "observation_only")
        assert f"Organ/site: {organ}" in prompt
        assert "PRIVATE_DIAGNOSIS_HINT" not in prompt
        assert "OBSERVATIONS ONLY" in prompt


def test_observation_profile_has_concise_morphology_requirements():
    prompt = _pathor1_morphology_prompt("Organ/site: breast", "observation_only")
    for requirement in (
        "Organ/site: breast",
        "Use organ/site only to name structures actually visible",
        "Describe the visible architecture, cell arrangement, nuclear appearance, stroma and tissue interfaces",
        "in two to four short sentences",
        "Do not turn an unassessable feature into an absent feature",
        "Do not give diagnoses, disease names, histological or molecular subtype labels",
        "normal/benign/malignant conclusions",
        "grades, stage, prognosis or test recommendations",
    ):
        assert requirement in prompt
    assert len(prompt.split()) <= 120
    default = _pathor1_morphology_prompt("Organ/site: breast")
    assert "Use qualitative morphology terms only; no counts" in default
    assert "Only output the final morphology description. No reasoning steps." in default


def test_unknown_prompt_profile_fails_before_loading_models():
    with pytest.raises(ValueError, match="Unknown Patho-R1 prompt profile"):
        PathoR1Wrapper({"pathor1": {"prompt_profile": "misspelled"}})
