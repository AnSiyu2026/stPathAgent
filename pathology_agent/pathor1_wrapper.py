from __future__ import annotations

import gc
import logging
import os
from typing import Any

from pathology_agent.context_utils import format_caption_context
from pathology_agent.data_structures import ExternalModelError, ModelEntrypointNotConfigured
from pathology_agent.image_io import open_rgb_image


_PROMPT_PROFILES = {"morphology", "observation_only"}


def _pathor1_morphology_prompt(
    caption_context: str | None = None, profile: str = "morphology",
) -> str:
    if profile not in _PROMPT_PROFILES:
        raise ValueError(f"Unknown Patho-R1 prompt profile: {profile}")
    context_text = f"Image context:\n{caption_context}\n" if caption_context else ""
    if profile == "observation_only":
        return (
            "You are a tissue-image observer, not a diagnostic classifier. "
            "Describe only the visible tissue morphology in this image.\n"
            f"{context_text}"
            "Use organ/site only to name structures actually visible, never to invent expected anatomy.\n"
            "OBSERVATIONS ONLY\n"
            "Describe the visible architecture, cell arrangement, nuclear appearance, stroma and tissue interfaces "
            "in two to four short sentences. "
            "Do not turn an unassessable feature into an absent feature.\n"
            "PROHIBITED OUTPUT\n"
            "Do not give diagnoses, disease names, histological or molecular subtype labels, "
            "normal/benign/malignant conclusions, grades, stage, prognosis or test recommendations."
        )
    return (
        "Describe only the visible tissue morphology in this image.\n"
        f"{context_text}"
        "Use the organ/site only to name structures actually visible; do not fill in expected anatomy. "
        "Specimen and stain provide acquisition context only.\n"
        "Describe tissue architecture, cell and nuclear morphology, staining, stroma, necrosis, "
        "inflammation, and tissue interfaces only where assessable. "
        "Focus on the most prominent visible features in a short paragraph.\n"
        "Do not give diagnoses, histological or molecular subtype labels, normal/benign/malignant conclusions, "
        "diagnostic or etiological inferences, grades, prognosis, or test recommendations.\n"
        "Use qualitative morphology terms only; no counts, percentages, measurements, numeric estimates, "
        "mitotic rates, or scores.\n"
        "If a feature is not assessable, state that it is not assessable; "
        "do not infer its presence or absence.\n"
        "Only output the final morphology description. No reasoning steps."
    )


class PathoR1Wrapper:
    def __init__(self, config: dict[str, Any]):
        self.config = config
        self.pathor1_config = config.get("pathor1", {})
        self.mock = bool(self.pathor1_config.get("mock", False))
        self.logger = logging.getLogger("pathology_agent.pathor1")
        self.caption_context = format_caption_context(config)
        self.prompt_profile = self.pathor1_config.get("prompt_profile", "morphology")
        if self.prompt_profile not in _PROMPT_PROFILES:
            raise ValueError(f"Unknown Patho-R1 prompt profile: {self.prompt_profile}")
        self._model = None
        self._processor = None
        self._process_vision_info = None

    def describe_patch(self, patch_path: str, task: str | None = None) -> str:
        """
        Use Patho-R1 to describe patch morphology.
        """
        if not os.path.exists(patch_path):
            raise FileNotFoundError(f"Patch image does not exist: {patch_path}")
        if self.mock:
            return "Mock Patho-R1 morphology description for smoke testing."

        self._ensure_loaded()
        image = None
        try:
            # Decode here so Qwen does not reopen the PNG with default metadata limits.
            image = open_rgb_image(patch_path)
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": _pathor1_morphology_prompt(
                            self.caption_context, self.prompt_profile,
                        )},
                    ],
                }
            ]
            text = self._processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            image_inputs, video_inputs = self._process_vision_info(messages)
            inputs = self._processor(
                text=[text],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
            )
            inputs = inputs.to(self._model.device)
            generated_ids = self._model.generate(
                **inputs,
                max_new_tokens=int(self.pathor1_config.get("max_new_tokens", 512)),
            )
            generated_ids_trimmed = [
                out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]
            output_text = self._processor.batch_decode(
                generated_ids_trimmed,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
            return (output_text[0] if output_text else "").strip()
        except Exception as exc:
            raise ExternalModelError(f"Patho-R1 description failed: {exc}") from exc
        finally:
            if image is not None:
                image.close()

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        checkpoint_path = self.pathor1_config.get("checkpoint_path")
        if not checkpoint_path or not os.path.exists(checkpoint_path):
            raise ModelEntrypointNotConfigured(f"Patho-R1 checkpoint not found: {checkpoint_path}")
        try:
            from qwen_vl_utils import process_vision_info
            from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        except Exception as exc:
            raise ExternalModelError(
                f"Patho-R1 dependencies failed to import; check transformers/qwen_vl_utils/torch compatibility: {exc}"
            ) from exc

        try:
            model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                checkpoint_path,
                torch_dtype=self.pathor1_config.get("torch_dtype", "auto"),
                device_map=self.pathor1_config.get("device_map", "auto"),
            )
            processor = AutoProcessor.from_pretrained(checkpoint_path)
        except Exception as exc:
            raise ExternalModelError(f"Patho-R1 model load failed: {exc}") from exc
        self._model = model
        self._processor = processor
        self._process_vision_info = process_vision_info

    def release(self) -> None:
        self._model = None
        self._processor = None
        self._process_vision_info = None
        gc.collect()
        try:
            import torch
        except ImportError:
            return
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            try:
                torch.cuda.ipc_collect()
            except Exception:
                pass
