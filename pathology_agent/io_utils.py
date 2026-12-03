from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


def ensure_dir(path: str | Path) -> str:
    path_obj = Path(path)
    path_obj.mkdir(parents=True, exist_ok=True)
    return str(path_obj)


def cleanup_case_images(case_dir: str | Path) -> int:
    """Delete intermediate images and their links without following directory links."""
    case_dir = Path(case_dir)
    if case_dir.is_symlink():
        raise ValueError(f"Refusing to clean a symlinked case directory: {case_dir}")
    image_suffixes = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
    removed = 0
    for name in ("patches", "trident", "tissue_mask"):
        root = case_dir / name
        if root.is_symlink():
            root.unlink(missing_ok=True)
            removed += 1
            continue
        if not root.is_dir():
            continue
        for directory, subdirectories, filenames in os.walk(root, followlinks=False):
            for subdirectory in subdirectories[:]:
                target = Path(directory) / subdirectory
                if target.is_symlink():
                    target.unlink(missing_ok=True)
                    subdirectories.remove(subdirectory)
                    removed += 1
            for filename in filenames:
                target = Path(directory) / filename
                if target.suffix.lower() not in image_suffixes:
                    continue
                try:
                    target.unlink()
                except FileNotFoundError:
                    continue
                removed += 1
    slides_root = case_dir / "slides"
    if slides_root.is_dir() and not slides_root.is_symlink():
        for slide_dir in slides_root.iterdir():
            if slide_dir.is_dir() and not slide_dir.is_symlink():
                removed += cleanup_case_images(slide_dir)
    return removed


def load_yaml(path: str | Path) -> dict[str, Any]:
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("PyYAML is required to read configuration files") from exc
    with open(path, "r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"YAML root must be a mapping: {path}")
    return data


def save_yaml(data: dict[str, Any], path: str | Path) -> None:
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("PyYAML is required to write configuration files") from exc
    ensure_dir(Path(path).parent)
    with open(path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(redact_secrets(data), handle, sort_keys=False)


def redact_secrets(value: Any) -> Any:
    """Keep credentials out of persisted configuration snapshots."""
    if isinstance(value, dict):
        return {key: (None if str(key).lower() in {"api_key", "password", "access_token", "secret_key"}
                      else redact_secrets(item)) for key, item in value.items()}
    if isinstance(value, list):
        return [redact_secrets(item) for item in value]
    return value


def save_json(data: Any, path: str | Path) -> None:
    ensure_dir(Path(path).parent)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=True, allow_nan=False)


def load_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def deep_update(target: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            deep_update(target[key], value)
        else:
            target[key] = value
    return target


def roi_id(index: int) -> str:
    return f"ROI_{index + 1:04d}"


def rois_with_ids(rois: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{"roi_id": roi_id(idx), **roi} for idx, roi in enumerate(rois)]


def format_signature(signature: dict[str, float]) -> str:
    if not signature:
        return "{}"
    return "; ".join(f"{name}={value:.4f}" for name, value in signature.items())


def save_final_report(result: dict[str, Any], path: str | Path) -> None:
    ensure_dir(Path(path).parent)
    evidence_note = []
    if result.get("forced_choice"):
        evidence_note = [
            "## Evidence Status",
            "",
            "Forced-choice prediction. Evidence was not judged sufficient; this answer does not resolve the remaining uncertainty.",
            "",
            "Remaining missing or conflicting evidence:",
            *[f"- {item}" for item in result.get("missing_evidence") or []],
            "",
        ]
    lines = [
        "# Pathology Agent Report",
        "",
        "## Task",
        "",
        str(result.get("task", "")),
        "",
        "## Final Answer",
        "",
        str(result.get("final_answer") or f"Status: {result.get('status', 'incomplete')}"),
        "",
        *evidence_note,
        "## Reasoning with ROI References",
        "",
        str(result.get("reasoning") or "Evidence is incomplete."),
        "",
        "## Experience Memory",
        "",
        _format_experience_memory(result.get("experience_memory")),
        "",
        "## ROI Evidence Table",
        "",
        "| ROI ID | Source | Scale | Coords | Query | Signature | Caption |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for idx, roi in enumerate(result.get("rois", [])):
        image = roi["image"]
        caption = str(roi.get("caption", "")).replace("\n", " ")
        query = str(roi.get("query", "")).replace("\n", " ")
        source = roi.get("source", "")
        if image.get("slide_id"):
            source = f"{source} ({image['slide_id']})"
        lines.append(
            "| {roi_id} | {source} | {scale} | {coords} | {query} | {signature} | {caption} |".format(
                roi_id=roi_id(idx),
                source=source,
                scale=image.get("scale", ""),
                coords=image.get("coords", []),
                query=query,
                signature=format_signature(roi.get("Signature", {})),
                caption=caption,
            )
        )
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def _format_experience_memory(memory: Any) -> str:
    if not isinstance(memory, dict) or not memory:
        return "No training-set experience memory was used."
    if not memory.get("enabled"):
        return "Training-set experience memory is disabled."
    if not memory.get("available"):
        return f"Training-set experience memory unavailable: {memory.get('reason', 'no matching records')}."
    compact = {
        "top_k": memory.get("top_k"),
        "nearest_case_distribution": memory.get("nearest_case_distribution"),
        "calibration_advice": memory.get("calibration_advice"),
        "similar_cases": memory.get("similar_cases"),
    }
    return "```json\n" + json.dumps(compact, indent=2, ensure_ascii=True) + "\n```"


def safe_symlink_or_copy(src: str | Path, dst: str | Path) -> str:
    import shutil

    src_path = Path(src)
    dst_path = Path(dst)
    ensure_dir(dst_path.parent)
    if dst_path.exists() or dst_path.is_symlink():
        return str(dst_path)
    try:
        os.symlink(src_path, dst_path)
    except OSError:
        shutil.copy2(src_path, dst_path)
    return str(dst_path)
