from __future__ import annotations

import copy
import hashlib
import logging
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from pathology_agent.io_utils import deep_update, ensure_dir, load_json, save_json
from pathology_agent.logging_utils import setup_logger
from pathology_agent.roi_utils import attach_patch_ids
from pathology_agent.signature_designer import compact_signature_catalog
from pathology_agent.signature_summary import build_wsi_signature_summary
from pathology_agent.wsi_processing import extract_multiscale_patches, segment_tissue_with_trident


def _merge_patches(slides: list[dict[str, Any]], key: str) -> dict[str, list[dict[str, Any]]]:
    pooled: dict[str, list[dict[str, Any]]] = {}
    for slide in slides:
        for scale, patches in slide[key].items():
            pooled.setdefault(scale, []).extend(patches)
    return pooled


def _prepare_slide(pipeline, slide: dict[str, Any], scales: list[str], reuse: bool) -> dict[str, Any]:
    path, directory = slide["wsi_path"], slide["preprocessing_dir"]
    cached = pipeline._load_preprocessing_cache(
        directory, path, scales, require_features=False,
    ) if reuse else None
    if cached is not None:
        prepared = copy.deepcopy(cached)
        pipeline.logger.info("Reusing preprocessing for slide_id=%s", slide["slide_id"])
    else:
        if reuse:
            pipeline._reset_preprocessing_cache(directory)
        pipeline._ensure_output_layout(directory)
        config = copy.deepcopy(pipeline.config)
        override = config.get("multi_slide", {}).get("slide_overrides", {}).get(path, {})
        deep_update(config, override)
        mask = segment_tissue_with_trident(path, directory, config)
        patches = extract_multiscale_patches(path, mask, directory, scales, config)
        prepared = {
            "tissue_mask_path": mask,
            "patches_by_scale": attach_patch_ids(patches),
            "feature_h5_by_scale": {},
        }
    count = sum(len(patches) for patches in prepared["patches_by_scale"].values())
    if not count:
        raise RuntimeError(f"No tissue patches extracted for slide_id={slide['slide_id']}")
    for patches in prepared["patches_by_scale"].values():
        for patch in patches:
            local_id = patch.setdefault("local_patch_id", patch["patch_id"])
            patch["slide_id"] = slide["slide_id"]
            patch["patch_id"] = f"{slide['slide_id']}/{local_id}"
    pipeline.logger.info("Prepared slide_id=%s total_patches=%s", slide["slide_id"], count)
    return {**slide, **prepared, "stpath_patches_by_scale": {}}


def run_multislide(pipeline, wsi_paths, task: str, output_dir: str,
                  preprocessing_dir: str | None = None) -> dict[str, Any]:
    """Pool same-case slides before retrieval, never concatenate spatial coordinates."""
    output_dir = str(Path(output_dir).resolve())
    paths = [str(Path(path).resolve()) for path in wsi_paths]
    manifest_path = Path(output_dir) / "multislide_inputs.json"
    if manifest_path.exists() and load_json(manifest_path).get("wsi_paths") != paths:
        raise ValueError("Output directory belongs to a different slide list; use a new output directory")
    if not manifest_path.exists() and (Path(output_dir) / "final/final_result.json").exists():
        raise ValueError("Output directory already contains single-slide results; use a new output directory")
    cache_root = str(Path(preprocessing_dir).resolve()) if preprocessing_dir else output_dir
    reuse = cache_root != output_dir
    ensure_dir(output_dir)
    setup_logger(output_dir)
    pipeline.logger = logging.getLogger("pathology_agent.pipeline")
    slides: list[dict[str, Any]] = []
    all_rois: list[dict[str, Any]] = []
    cache_started = False
    try:
        for index, path in enumerate(paths):
            if not Path(path).is_file():
                raise FileNotFoundError(f"WSI path does not exist: {path}")
            if any(os.path.samefile(path, previous) for previous in paths[:index]):
                raise ValueError("The same WSI was supplied more than once")
        use_st = pipeline.evidence_mode != "morphology_only"
        expression_source = pipeline.config.get("spatial_expression", {}).get("source", "predicted")
        if expression_source not in {"predicted", "measured"}:
            raise ValueError(f"Unknown spatial expression source: {expression_source}")
        if use_st and expression_source == "measured":
            raise ValueError("Multi-slide measured ST requires separate per-slide expression inputs; not supported yet")
        workers = int(pipeline.config.get("multi_slide", {}).get("preprocessing_workers", 2))
        if workers < 1:
            raise ValueError("multi_slide.preprocessing_workers must be positive")
        workers = min(workers, len(paths))
        scales = list(pipeline.config.get("patching", {}).get("scales", ["2.5x", "10x", "20x"]))
        slides = [
            {
                "slide_id": f"slide_{hashlib.sha256(path.encode('utf-8')).hexdigest()[:16]}",
                "wsi_path": path,
            }
            for path in paths
        ]
        for slide in slides:
            slide["preprocessing_dir"] = str(Path(cache_root) / "slides" / slide["slide_id"])
        save_json({"wsi_paths": paths, "slides": slides, "preprocessing_workers": workers}, manifest_path)
        pipeline._ensure_output_layout(output_dir)
        pipeline.pathoclip.begin_case(output_dir, reusable_cache_dir=cache_root if reuse else None)
        cache_started = True
        pipeline._release_cached_gpu_models_before_trident()
        pipeline.logger.info("Starting multi-slide case slides=%s preprocessing_workers=%s", len(slides), workers)
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="wsi-preprocess") as executor:
            futures = [executor.submit(_prepare_slide, pipeline, slide, scales, reuse) for slide in slides]
            # Preserve input order regardless of worker completion order.
            slides = [future.result() for future in futures]

        signatures: dict[str, Any] = {}
        gene_predictions: dict[str, Any] = {}
        if use_st:
            signatures, designer_result = pipeline.signature_designer.resolve_signatures(
                task=task, output_dir=output_dir, configured_signatures=pipeline.signatures,
            )
        else:
            designer_result = {"source": "disabled_for_morphology_only_mode"}
        pipeline.signature_designer.save_result(output_dir, designer_result, signatures)
        for slide in slides:
            if use_st:
                st_patches = pipeline._select_stpath_patches(slide["patches_by_scale"])
                slide["stpath_patches_by_scale"] = st_patches
                if not pipeline.config.get("stpath", {}).get("mock", False):
                    features = slide["feature_h5_by_scale"]
                    if set(features) != set(st_patches) or any(not Path(p).is_file() for p in features.values()):
                        features = pipeline._extract_gigapath_features(st_patches, slide["preprocessing_dir"])
                        slide["feature_h5_by_scale"] = features
                    pipeline.stpath.set_feature_h5_by_scale(features)
                    pipeline.gigapath.release()
                # STPath normalizes coordinates within a WSI. Predict separately,
                # using one shared signature definition, before pooling scores.
                predicted = pipeline.stpath.predict_gene_maps(slide["wsi_path"], st_patches, signatures)
                expected_ids = {patch["patch_id"] for patches in st_patches.values() for patch in patches}
                if set(predicted) != expected_ids:
                    raise RuntimeError(f"ST prediction/patch ID mismatch for {slide['slide_id']}")
                gene_predictions.update(predicted)
            if reuse:
                pipeline._save_preprocessing_cache(
                    slide["preprocessing_dir"], slide["wsi_path"], scales,
                    slide["tissue_mask_path"], slide["patches_by_scale"], slide["feature_h5_by_scale"],
                )

        patches = _merge_patches(slides, "patches_by_scale")
        st_patches = _merge_patches(slides, "stpath_patches_by_scale")
        scores = pipeline.stpath.compute_signature_scores(gene_predictions, signatures) if use_st else {}
        summary = build_wsi_signature_summary(scores, st_patches, pipeline.config)
        summary.update({
            "scope": "multi_slide_case",
            "slide_count": len(slides),
            "distribution_weighting": "pooled_spots",
            "spatial_scope": "within_slide_only",
            "interpretation": (
                "Pooled distributions summarize all input slides, not one physical WSI. "
                "Per-slide summaries describe each WSI separately. Coordinates are slide-local. "
                "Never infer spatial adjacency or a contiguous lesion across slide boundaries."
            ),
            "evidence_mode": pipeline.evidence_mode,
            "active_signatures": compact_signature_catalog(signatures),
            "signature_designer": {key: value for key, value in designer_result.items() if key != "active_signatures"},
            "per_slide": {
                slide["slide_id"]: build_wsi_signature_summary(scores, slide["stpath_patches_by_scale"], pipeline.config)
                for slide in slides
            },
        })
        if pipeline.config.get("outputs", {}).get("save_intermediate_json", True):
            save_json(gene_predictions, Path(output_dir) / "stpath/gene_predictions.json")
            save_json(scores, Path(output_dir) / "stpath/signature_scores.json")
            save_json(summary, Path(output_dir) / "stpath/wsi_signature_summary.json")
        pipeline._save_compact_wsi_signature_summary(output_dir, summary)
        save_json(patches, Path(output_dir) / "multislide_patches.json")
        pipeline.logger.info("Unified retrieval pool by_scale=%s", {scale: len(items) for scale, items in patches.items()})
        result = pipeline._retrieve_and_judge(task, output_dir, patches, st_patches, scores, summary, all_rois)
        result["input_slides"] = [{"slide_id": slide["slide_id"], "wsi_path": slide["wsi_path"]} for slide in slides]
        pipeline._save_final(output_dir, result)
        return result
    except Exception as exc:
        pipeline.logger.error("Multi-slide pipeline failed: %s", exc, exc_info=True)
        result = {
            "task": task, "status": "incomplete", "forced_choice": False,
            "evidence_sufficient": False, "evidence_mode": pipeline.evidence_mode,
            "final_answer": None, "reasoning": f"Multi-slide pipeline failed: {exc}",
            "rois": all_rois, "missing_evidence": [str(exc)],
        }
        pipeline._save_final(output_dir, result)
        return result
    finally:
        if cache_started:
            try:
                pipeline.pathoclip.end_case(keep_reusable=reuse)
            except Exception as exc:
                pipeline.logger.warning("Failed to clean PathoCLIP cache: %s", exc)
            pipeline.gigapath.release()
            pipeline.stpath.set_feature_h5_by_scale({})
            if not reuse:
                for slide in slides:
                    feature_dir = Path(slide["preprocessing_dir"]) / "stpath/gigapath_features"
                    if feature_dir.is_dir():
                        shutil.rmtree(feature_dir)
