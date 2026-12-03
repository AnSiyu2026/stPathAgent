from __future__ import annotations

import base64
import glob
import json
import logging
import math
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any
from uuid import uuid4

from pathology_agent.data_structures import ExternalModelError
from pathology_agent.io_utils import ensure_dir, safe_symlink_or_copy, save_json

logger = logging.getLogger("pathology_agent.wsi_processing")


_TRIDENT_STANDARD_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


_ONE_PIXEL_PNG = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGNoaGAAAAJm"
    "AWm3K9tKAAAAAElFTkSuQmCC"
)


def segment_tissue_with_trident(wsi_path: str, output_dir: str, config: dict[str, Any]) -> str:
    """
    Use TRIDENT for tissue segmentation and return the tissue contour/mask path.
    """
    wsi_path = str(Path(wsi_path).resolve())
    output_dir = str(Path(output_dir).resolve())
    if not os.path.exists(wsi_path):
        raise FileNotFoundError(f"WSI path does not exist: {wsi_path}")

    tissue_dir = ensure_dir(Path(output_dir) / "tissue_mask")
    trident_config = config.get("trident", {})
    if trident_config.get("mock", False):
        mock_mask = Path(tissue_dir) / f"{Path(wsi_path).stem}_mock_tissue_mask.json"
        save_json({"mock": True, "wsi": wsi_path}, mock_mask)
        return str(mock_mask)

    validate_patch_backend(wsi_path, config)
    trident_root = config["paths"]["trident_root"]
    run_batch_script = trident_config.get("run_batch_script") or str(Path(trident_root) / "run_batch_of_slides.py")
    if not os.path.exists(run_batch_script):
        raise ExternalModelError(f"TRIDENT run_batch_of_slides.py not found: {run_batch_script}")

    trident_job_dir = _trident_job_dir(output_dir)
    _repair_invalid_segmentation_cache(trident_job_dir, Path(wsi_path).stem)
    wsi_input_dir = _prepare_wsi_input_dir(wsi_path, output_dir)
    custom_wsi_list = _trident_custom_wsi_list(wsi_path, output_dir, trident_config)
    cmd = [
        trident_config.get("python", "python"),
        run_batch_script,
        "--task",
        "seg",
        "--wsi_dir",
        wsi_input_dir,
        "--job_dir",
        trident_job_dir,
        "--segmenter",
        trident_config.get("segmenter", "hest"),
        "--seg_conf_thresh",
        str(config.get("patching", {}).get("tissue_threshold", 0.5)),
        "--max_workers",
        str(_trident_max_workers(trident_config, custom_wsi_list)),
        "--gpus",
        str(trident_config.get("gpu", 0)),
    ]
    _append_trident_input_options(cmd, wsi_path, custom_wsi_list, trident_config)
    _append_trident_resume_options(cmd, trident_config)
    _append_trident_segmentation_options(cmd, trident_config)
    _run_command(cmd, cwd=trident_root, label="TRIDENT tissue segmentation")

    stem = Path(wsi_path).stem
    candidates = sorted(glob.glob(str(Path(trident_job_dir) / "contours_geojson" / f"{stem}*.geojson")))
    if not candidates:
        raise ExternalModelError(f"TRIDENT segmentation did not produce contours_geojson for {stem} under {trident_job_dir}")
    _validate_tissue_geojson(Path(candidates[0]))

    linked_mask = safe_symlink_or_copy(candidates[0], Path(tissue_dir) / Path(candidates[0]).name)
    return linked_mask


def _validate_tissue_geojson(path: Path) -> None:
    try:
        with path.open(encoding="utf-8-sig") as handle:
            payload = json.load(handle)
        if not isinstance(payload, dict) or payload.get("type") != "FeatureCollection":
            raise ValueError("expected a GeoJSON FeatureCollection")
        features = payload.get("features")
        if not isinstance(features, list):
            raise ValueError("features must be a list")
        if any(not isinstance(feature, dict) or feature.get("type") != "Feature" for feature in features):
            raise ValueError("invalid GeoJSON feature entry")
    except (OSError, ValueError) as exc:
        raise ExternalModelError(f"Invalid TRIDENT tissue GeoJSON {path}: {exc}") from exc


def _repair_invalid_segmentation_cache(job_dir: str, stem: str) -> None:
    geojson = Path(job_dir) / "contours_geojson" / f"{stem}.geojson"
    contour = Path(job_dir) / "contours" / f"{stem}.jpg"
    if not geojson.exists() and not contour.exists():
        return
    try:
        _validate_tissue_geojson(geojson)
        return
    except ExternalModelError as exc:
        logger.warning("%s; quarantining segmentation cache for regeneration", exc)
    # Both TRIDENT's scheduler and Processor use this JPG as a completion marker.
    suffix = f".invalid-{uuid4().hex}"
    for path in (geojson, contour):
        if path.exists() or path.is_symlink():
            backup = path.with_name(path.name + suffix)
            path.rename(backup)
            logger.warning("Backed up invalid segmentation cache: %s -> %s", path, backup)


def validate_patch_backend(wsi_path: str, config: dict[str, Any]) -> None:
    """Reject incompatible execution settings before segmentation or model loading."""
    backend = config.get("patching", {}).get("backend", "png")
    if backend not in {"png", "direct"}:
        raise ValueError(f"Unknown patch backend: {backend}")
    if backend != "direct":
        return
    trident = config.get("trident", {})
    if _resolve_trident_reader_type(wsi_path, trident) != "openslide":
        raise ValueError("Direct patches require the explicit OpenSlide reader")
    if (int(trident.get("dump_patches_max", 0)) != 0
            or trident.get("dump_patches_format", "png") != "png"):
        raise ValueError("Direct patches require unlimited, lossless PNG-equivalent inputs")


def extract_multiscale_patches(
    wsi_path: str,
    tissue_mask_path: str,
    output_dir: str,
    scales: list[str],
    config: dict[str, Any],
) -> dict[str, list[dict[str, Any]]]:
    """
    Use TRIDENT coordinates with optional on-demand OpenSlide patch reading.
    """
    wsi_path = str(Path(wsi_path).resolve())
    tissue_mask_path = str(Path(tissue_mask_path).resolve())
    output_dir = str(Path(output_dir).resolve())
    if not os.path.exists(wsi_path):
        raise FileNotFoundError(f"WSI path does not exist: {wsi_path}")
    if not os.path.exists(tissue_mask_path):
        raise FileNotFoundError(f"Tissue mask path does not exist: {tissue_mask_path}")

    trident_config = config.get("trident", {})
    if trident_config.get("mock", False):
        return _mock_multiscale_patches(wsi_path, output_dir, scales)

    trident_root = config["paths"]["trident_root"]
    run_batch_script = trident_config.get("run_batch_script") or str(Path(trident_root) / "run_batch_of_slides.py")
    trident_job_dir = _trident_job_dir(output_dir)
    wsi_input_dir = _prepare_wsi_input_dir(wsi_path, output_dir)
    custom_wsi_list = _trident_custom_wsi_list(wsi_path, output_dir, trident_config)
    patching_config = config.get("patching", {})
    backend = patching_config.get("backend", "png")
    validate_patch_backend(wsi_path, config)
    if backend == "direct":
        logger.info("Direct patch backend: encode all coordinates; materialize caption ROIs only")
    patch_size = int(patching_config.get("patch_size", 256))
    overlap = int(patching_config.get("overlap", 0))
    min_tissue = float(patching_config.get("min_tissue_proportion", patching_config.get("tissue_threshold", 0.5)))

    patches_by_scale: dict[str, list[dict[str, Any]]] = {}
    for scale in scales:
        mag = _scale_to_mag(scale)
        if trident_config.get("clean_patch_outputs_before_extract", True):
            _clear_trident_patch_outputs(output_dir, scale, patch_size, overlap)
        cmd = [
            trident_config.get("python", "python"),
            run_batch_script,
            "--task",
            "coords",
            "--wsi_dir",
            wsi_input_dir,
            "--job_dir",
            trident_job_dir,
            "--mag",
            str(mag),
            "--patch_size",
            str(patch_size),
            "--overlap",
            str(overlap),
            "--min_tissue_proportion",
            str(min_tissue),
            "--max_workers",
            str(_trident_max_workers(trident_config, custom_wsi_list)),
            "--gpus",
            str(trident_config.get("gpu", 0)),
        ]
        if trident_config.get("use_mpp_for_patching", False):
            cmd.append("--use_mpp_for_patching")
        if backend == "png" and trident_config.get("dump_patches", True):
            cmd.extend(
                [
                    "--dump_patches",
                    "--dump_patches_max",
                    str(trident_config.get("dump_patches_max", 0)),
                    "--dump_patches_format",
                    trident_config.get("dump_patches_format", "png"),
                    "--dump_patches_jpeg_quality",
                    str(trident_config.get("dump_patches_jpeg_quality", 90)),
                    "--dump_patches_png_compress_level",
                    str(trident_config.get("dump_patches_png_compress_level", 6)),
                ]
            )
        _append_trident_input_options(cmd, wsi_path, custom_wsi_list, trident_config)
        _append_trident_resume_options(cmd, trident_config)
        _run_command(cmd, cwd=trident_root, label=f"TRIDENT patch extraction {scale}")
        coords_h5 = (Path(trident_job_dir) / _coords_dir_name(scale, patch_size, overlap)
                     / "patches" / f"{Path(wsi_path).stem}_patches.h5")
        if trident_config.get("use_mpp_for_patching", False):
            _validate_physical_patch_scale(coords_h5, patch_size, mag, trident_config.get("image_mpp"))
        if backend == "direct":
            from pathology_agent.direct_patch import direct_patch_records
            patches_by_scale[scale] = direct_patch_records(
                wsi_path, coords_h5, output_dir, scale, trident_root,
            )
            logger.info("Direct patch descriptors scale=%s count=%s", scale, len(patches_by_scale[scale]))
        else:
            patches_by_scale[scale] = _collect_trident_patches(wsi_path, output_dir, scale, patch_size, overlap)

    return patches_by_scale


def _validate_physical_patch_scale(coords_h5: Path, patch_size: int, mag: float, expected_mpp=None) -> None:
    import h5py

    with h5py.File(coords_h5, "r") as handle:
        attrs = handle["coords"].attrs
        source_mpp = float(attrs.get("source_mpp", float("nan")))
        target_mpp = float(attrs.get("target_mpp", float("nan")))
        valid = (attrs.get("patching_scale_basis") == "mpp" and math.isfinite(source_mpp)
                 and source_mpp > 0 and math.isclose(target_mpp, 10.0 / mag, rel_tol=1e-9))
        if expected_mpp is not None:
            valid = valid and math.isclose(source_mpp, float(expected_mpp), rel_tol=1e-9)
        if not valid or attrs.get("patch_size_level0") != round(patch_size * target_mpp / source_mpp):
            raise ExternalModelError(f"Stale or inconsistent physical patch scale: {coords_h5}. Use a new output directory.")
        logger.info("Physical patch scale: %sx source_mpp=%.12g target_mpp=%.12g level0_side=%s output_side=%s",
                    mag, source_mpp, target_mpp, attrs["patch_size_level0"], patch_size)


def _run_command(cmd: list[str], cwd: str, label: str) -> None:
    logger.info("Running %s: %s", label, " ".join(cmd))
    result = subprocess.run(cmd, cwd=cwd, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if result.returncode != 0:
        raise ExternalModelError(
            f"{label} failed with exit code {result.returncode}\n"
            f"STDOUT:\n{result.stdout[-4000:]}\nSTDERR:\n{result.stderr[-4000:]}"
        )


def _trident_job_dir(output_dir: str) -> str:
    return ensure_dir(Path(output_dir) / "trident")


def _prepare_wsi_input_dir(wsi_path: str, output_dir: str) -> str:
    input_dir = Path(output_dir) / "trident_wsi_input"
    ensure_dir(input_dir)
    dst = input_dir / Path(wsi_path).name
    if not dst.exists() and not dst.is_symlink():
        try:
            os.symlink(wsi_path, dst)
        except OSError:
            shutil.copy2(wsi_path, dst)
    return str(input_dir)


def _trident_custom_wsi_list(wsi_path: str, output_dir: str, trident_config: dict[str, Any]) -> str | None:
    image_mpp = trident_config.get("image_mpp")
    if image_mpp is None:
        return None
    if not _is_standard_image_wsi(wsi_path) and not bool(trident_config.get("force_image_mpp_for_all", False)):
        logger.info("Ignoring trident.image_mpp for metadata-backed WSI format: %s", Path(wsi_path).suffix)
        return None
    input_dir = Path(output_dir) / "trident_wsi_input"
    csv_path = input_dir / "wsi_mpp.csv"
    mpp_text = format(float(image_mpp), ".12g" if trident_config.get("use_mpp_for_patching") else "g")
    csv_path.write_text(f"wsi,mpp\n{Path(wsi_path).name},{mpp_text}\n", encoding="utf-8")
    return str(csv_path)


def _append_trident_input_options(
    cmd: list[str],
    wsi_path: str,
    custom_wsi_list: str | None,
    trident_config: dict[str, Any],
) -> None:
    if custom_wsi_list:
        cmd.extend(["--custom_list_of_wsis", custom_wsi_list])
    reader_type = _resolve_trident_reader_type(wsi_path, trident_config)
    if reader_type:
        cmd.extend(["--reader_type", str(reader_type)])


def _resolve_trident_reader_type(wsi_path: str, trident_config: dict[str, Any]) -> str | None:
    reader_type = trident_config.get("reader_type")
    if reader_type is None or str(reader_type).strip().lower() == "auto":
        return "image" if _is_standard_image_wsi(wsi_path) else None

    reader_type = str(reader_type).strip()
    if (
        reader_type == "image"
        and not _is_standard_image_wsi(wsi_path)
        and bool(trident_config.get("auto_reader_by_extension", True))
    ):
        logger.info("Ignoring reader_type=image for metadata-backed WSI format: %s", Path(wsi_path).suffix)
        return None
    return reader_type


def _is_standard_image_wsi(wsi_path: str) -> bool:
    return Path(wsi_path).suffix.lower() in _TRIDENT_STANDARD_IMAGE_EXTENSIONS


def _append_trident_resume_options(cmd: list[str], trident_config: dict[str, Any]) -> None:
    if trident_config.get("clear_dead_locks", False):
        cmd.append("--clear_dead_locks")
        cmd.extend(["--dead_lock_max_age_hours", str(trident_config.get("dead_lock_max_age_hours", 24.0))])


def _append_trident_segmentation_options(cmd: list[str], trident_config: dict[str, Any]) -> None:
    # TRIDENT otherwise fills internal background holes as tissue.
    if trident_config.get("remove_holes", False):
        cmd.append("--remove_holes")
    batch_size = trident_config.get("batch_size")
    if batch_size is not None:
        cmd.extend(["--batch_size", str(int(batch_size))])
    seg_batch_size = trident_config.get("seg_batch_size")
    if seg_batch_size is not None:
        cmd.extend(["--seg_batch_size", str(int(seg_batch_size))])


def _trident_max_workers(trident_config: dict[str, Any], custom_wsi_list: str | None) -> int:
    max_workers = int(trident_config.get("max_workers", 0))
    if custom_wsi_list and max_workers < 1:
        return 1
    return max_workers


def _scale_to_mag(scale: str) -> float:
    text = str(scale).lower().rstrip("x")
    return float(text)


def _coords_dir_name(scale: str, patch_size: int, overlap: int) -> str:
    mag = _scale_to_mag(scale)
    mag_str = f"{mag:g}"
    return f"{mag_str}x_{patch_size}px_{overlap}px_overlap"


def _clear_trident_patch_outputs(output_dir: str, scale: str, patch_size: int, overlap: int) -> None:
    coords_dir = Path(_trident_job_dir(output_dir)) / _coords_dir_name(scale, patch_size, overlap)
    output_scale_dir = Path(output_dir) / "patches" / scale
    for path in [coords_dir, output_scale_dir]:
        if not path.exists() and not path.is_symlink():
            continue
        logger.info("Clearing stale TRIDENT patch output before extraction: %s", path)
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
        else:
            path.unlink()


def _collect_trident_patches(
    wsi_path: str,
    output_dir: str,
    scale: str,
    patch_size: int,
    overlap: int,
) -> list[dict[str, Any]]:
    stem = Path(wsi_path).stem
    trident_job_dir = Path(_trident_job_dir(output_dir))
    coords_dir = trident_job_dir / _coords_dir_name(scale, patch_size, overlap)
    coords_h5 = coords_dir / "patches" / f"{stem}_patches.h5"
    if not coords_h5.exists():
        raise ExternalModelError(f"TRIDENT coords h5 not found for {scale}: {coords_h5}")

    coords, patch_size_level0 = _read_coords_h5(coords_h5, fallback_patch_size=patch_size)
    patch_image_dir = coords_dir / "patch_images" / stem
    patch_files = sorted(glob.glob(str(patch_image_dir / "*.png")) + glob.glob(str(patch_image_dir / "*.jpg")))
    if len(coords) > 0 and not patch_files:
        raise ExternalModelError(f"TRIDENT patch image directory is empty for {scale}: {patch_image_dir}")

    output_scale_dir = Path(output_dir) / "patches" / scale
    ensure_dir(output_scale_dir)
    patches: list[dict[str, Any]] = []
    for idx, patch_file in enumerate(patch_files):
        if idx >= len(coords):
            break
        x, y = int(coords[idx][0]), int(coords[idx][1])
        coords_xyxy = [x, y, x + int(patch_size_level0), y + int(patch_size_level0)]
        linked_patch = safe_symlink_or_copy(patch_file, output_scale_dir / Path(patch_file).name)
        patches.append(
            {
                "patch_id": f"{scale}:{idx:06d}",
                "coords": coords_xyxy,
                "scale": scale,
                "patch_path": linked_patch,
            }
        )
    if not patches:
        raise ExternalModelError(f"No usable patches collected for {scale} from {coords_dir}")
    return patches


def _read_coords_h5(coords_h5: Path, fallback_patch_size: int) -> tuple[list[list[int]], int]:
    try:
        import h5py
    except ImportError as exc:
        raise ExternalModelError("h5py is required to parse TRIDENT patch coordinates") from exc

    with h5py.File(coords_h5, "r") as handle:
        coords = handle["coords"][:].tolist()
        attrs = dict(handle["coords"].attrs)
    patch_size_level0 = int(attrs.get("patch_size_level0", attrs.get("patch_size", fallback_patch_size)))
    return coords, patch_size_level0


def _mock_multiscale_patches(wsi_path: str, output_dir: str, scales: list[str]) -> dict[str, list[dict[str, Any]]]:
    patches_by_scale: dict[str, list[dict[str, Any]]] = {}
    png_bytes = base64.b64decode(_ONE_PIXEL_PNG)
    for scale in scales:
        scale_dir = Path(output_dir) / "patches" / scale
        ensure_dir(scale_dir)
        patches = []
        for idx in range(2):
            x = idx * 512
            y = idx * 256
            patch_path = scale_dir / f"mock_{Path(wsi_path).stem}_{idx:06d}.png"
            if not patch_path.exists():
                with open(patch_path, "wb") as handle:
                    handle.write(png_bytes)
            patches.append(
                {
                    "patch_id": f"{scale}:{idx:06d}",
                    "coords": [x, y, x + 256, y + 256],
                    "scale": scale,
                    "patch_path": str(patch_path),
                }
            )
        patches_by_scale[scale] = patches
    return patches_by_scale
