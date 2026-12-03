from __future__ import annotations

from typing import Any


ROI_SCHEMA_KEYS = ("image", "source", "query", "Signature", "caption")
IMAGE_SCHEMA_KEYS = ("coords", "scale", "patch_path")
OPTIONAL_IMAGE_SCHEMA_KEYS = ("slide_id",)
VALID_ROI_SOURCES = {"ST agent", "morphology agent"}
VALID_SCALES = {"2.5x", "10x", "20x"}


class PipelineError(RuntimeError):
    """Base error for pipeline failures that should be logged clearly."""


class ExternalModelError(PipelineError):
    """Raised when a wrapped external model cannot run."""


class ModelEntrypointNotConfigured(ExternalModelError):
    """Raised when a wrapper needs a missing external entrypoint or artifact."""


class LLMJSONError(PipelineError):
    """Raised when the LLM does not return parseable JSON after retries."""


def validate_roi_schema(roi: dict[str, Any]) -> None:
    """Validate the required ROI schema without adding or rewriting fields."""
    missing = [key for key in ROI_SCHEMA_KEYS if key not in roi]
    extra = [key for key in roi if key not in ROI_SCHEMA_KEYS]
    if missing or extra:
        raise ValueError(f"ROI schema mismatch. missing={missing}, extra={extra}")

    image = roi["image"]
    if not isinstance(image, dict):
        raise ValueError("ROI image field must be a dict")
    image_missing = [key for key in IMAGE_SCHEMA_KEYS if key not in image]
    image_extra = [key for key in image if key not in IMAGE_SCHEMA_KEYS + OPTIONAL_IMAGE_SCHEMA_KEYS]
    if image_missing or image_extra:
        raise ValueError(f"ROI image schema mismatch. missing={image_missing}, extra={image_extra}")
    if "slide_id" in image and (not isinstance(image["slide_id"], str) or not image["slide_id"]):
        raise ValueError("ROI image.slide_id must be a nonempty string")

    coords = image["coords"]
    if (
        not isinstance(coords, list)
        or len(coords) != 4
        or not all(isinstance(value, int) for value in coords)
    ):
        raise ValueError("ROI image.coords must be a list of four integers")

    if image["scale"] not in VALID_SCALES:
        raise ValueError(f"Unsupported ROI scale: {image['scale']}")
    if roi["source"] not in VALID_ROI_SOURCES:
        raise ValueError(f"Unsupported ROI source: {roi['source']}")
    if not isinstance(roi["Signature"], dict):
        raise ValueError("ROI Signature field must be a dict")
    if not isinstance(roi["caption"], str):
        raise ValueError("ROI caption field must be a string")
