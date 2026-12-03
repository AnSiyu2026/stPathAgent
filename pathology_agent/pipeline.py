from __future__ import annotations

import copy
import hashlib
import json
import logging
import os
import shutil
from pathlib import Path
from typing import Any

from pathology_agent.context_utils import conflict_filtering_enabled, format_caption_context, format_diagnosis_context
from pathology_agent.config import CONFIG_DIR, load_config
from pathology_agent.io_utils import (
    deep_update,
    ensure_dir,
    load_yaml,
    save_final_report,
    save_json,
)
from pathology_agent.gigapath_wrapper import GigaPathWrapper
from pathology_agent.experience_memory import ExperienceMemory
from pathology_agent.judge_agent import JudgeAgent
from pathology_agent.llm_wrapper import LLMWrapper
from pathology_agent.logging_utils import setup_logger
from pathology_agent.morphology_agent import MorphologyAgent
from pathology_agent.pathoclip_wrapper import PathoCLIPWrapper
from pathology_agent.pathor1_wrapper import PathoR1Wrapper
from pathology_agent.roi_utils import attach_patch_ids
from pathology_agent.runtime import configure_cpu_runtime
from pathology_agent.signature_summary import (
    build_wsi_signature_summary,
    save_wsi_signature_summary_outputs,
)
from pathology_agent.signature_designer import SignatureDesigner, compact_signature_catalog
from pathology_agent.st_agent import STAgent
from pathology_agent.stpath_wrapper import STPathWrapper
from pathology_agent.wsi_processing import extract_multiscale_patches, segment_tissue_with_trident


class PathologyAgentPipeline:
    def __init__(self, config_path: str):
        self.config_path = str(Path(config_path).resolve())
        self.config = load_config(self.config_path)
        self.project_root = Path(self.config.get("paths", {}).get("project_root", Path(self.config_path).parent.parent))
        configure_cpu_runtime(self.config)
        self.config_dir = self._resolve_config_dir()
        self.signatures = self._load_signatures()
        self.prompts = load_yaml(self.config_dir / "prompts.yaml")
        self.logger = logging.getLogger("pathology_agent.pipeline")
        self._build_components()

    def apply_overrides(self, overrides: dict[str, Any]) -> None:
        deep_update(self.config, overrides)
        configure_cpu_runtime(self.config)
        self._build_components()

    def set_organ_context(self, organ_site: str | None) -> None:
        """Refresh shared text contexts without reloading the resident vision models."""
        for key in ("diagnosis_context", "caption_context"):
            if not isinstance(self.config.get(key, {}), dict):
                raise ValueError(f"Per-case organ context requires a structured {key}")
        for key in ("diagnosis_context", "caption_context"):
            context = self.config.setdefault(key, {})
            if organ_site and organ_site.strip():
                context["organ_site"] = organ_site.strip()
            else:
                context.pop("organ_site", None)
        self.llm.diagnosis_context = format_diagnosis_context(self.config)
        self.pathor1.caption_context = format_caption_context(self.config)

    def run(
        self,
        wsi_path: str | list[str] | tuple[str, ...],
        task: str,
        output_dir: str,
        preprocessing_dir: str | None = None,
    ) -> dict[str, Any]:
        """
        Execute one diagnostic workflow for a WSI or a list of same-case WSIs.
        """
        if isinstance(wsi_path, (list, tuple)):
            if not wsi_path:
                raise ValueError("At least one WSI is required")
            if len(wsi_path) > 1:
                from pathology_agent.multislide import run_multislide
                return run_multislide(self, wsi_path, task, output_dir, preprocessing_dir)
            wsi_path = wsi_path[0]
        wsi_path = str(Path(wsi_path).resolve())
        output_dir = str(Path(output_dir).resolve())
        preprocessing_output_dir = str(Path(preprocessing_dir).resolve()) if preprocessing_dir else output_dir
        reuse_preprocessing = preprocessing_output_dir != output_dir
        ensure_dir(output_dir)
        setup_logger(output_dir)
        self.logger = logging.getLogger("pathology_agent.pipeline")
        self.logger.info("Starting pipeline wsi=%s task=%s output_dir=%s", wsi_path, task, output_dir)

        all_rois: list[dict[str, Any]] = []

        try:
            use_st_evidence = self.evidence_mode != "morphology_only"
            use_morphology_evidence = self.evidence_mode != "st_only"
            expression_source = self.config.get("spatial_expression", {}).get("source", "predicted")
            if expression_source not in {"predicted", "measured"}:
                raise ValueError(f"Unknown spatial expression source: {expression_source}")
            measured = None
            if expression_source == "measured" and use_st_evidence:
                from pathology_agent.measured_expression import MeasuredExpression
                measured = MeasuredExpression(self.config)
                # A section can have a different measured gene vocabulary. Never reuse
                # the previous section's in-memory designer vocabulary or cache key.
                self.config["signature_designer"]["available_gene_symbols"] = sorted(measured.symbols)
                self.signature_designer = SignatureDesigner(self.llm, self.config)
            self.logger.info(
                "Evidence mode=%s st=%s morphology=%s",
                self.evidence_mode,
                use_st_evidence,
                use_morphology_evidence,
            )
            self.logger.info(
                "ROI conflict filtering configured=%s effective=%s",
                conflict_filtering_enabled(self.config),
                use_st_evidence and use_morphology_evidence and conflict_filtering_enabled(self.config),
            )
            self.pathoclip.begin_case(
                output_dir,
                reusable_cache_dir=preprocessing_output_dir if reuse_preprocessing else None,
            )
            self._ensure_output_layout(output_dir)
            if not os.path.exists(wsi_path):
                raise FileNotFoundError(f"WSI path does not exist: {wsi_path}")

            scales = list(self.config.get("patching", {}).get("scales", ["2.5x", "10x", "20x"]))
            cached_preprocessing = self._load_preprocessing_cache(
                preprocessing_output_dir,
                wsi_path,
                scales,
                require_features=use_st_evidence and measured is None and not self.config.get("stpath", {}).get("mock", False),
            ) if reuse_preprocessing else None
            if cached_preprocessing is not None:
                tissue_mask_path = str(cached_preprocessing["tissue_mask_path"])
                patches_by_scale = cached_preprocessing["patches_by_scale"]
                feature_h5_by_scale = cached_preprocessing.get("feature_h5_by_scale", {})
                self.logger.info(
                    "Reusing WSI preprocessing cache: %s patches_by_scale=%s",
                    preprocessing_output_dir,
                    {key: len(value) for key, value in patches_by_scale.items()},
                )
            else:
                if reuse_preprocessing:
                    self._reset_preprocessing_cache(preprocessing_output_dir)
                self._ensure_output_layout(preprocessing_output_dir)
                self._release_cached_gpu_models_before_trident()
                tissue_mask_path = segment_tissue_with_trident(wsi_path, preprocessing_output_dir, self.config)
                self.logger.info("Tissue segmentation complete: %s", tissue_mask_path)
                patches_by_scale = extract_multiscale_patches(
                    wsi_path,
                    tissue_mask_path,
                    preprocessing_output_dir,
                    scales,
                    self.config,
                )
                patches_by_scale = attach_patch_ids(patches_by_scale)
                feature_h5_by_scale = {}

            total_patches = sum(len(patches) for patches in patches_by_scale.values())
            if total_patches == 0:
                raise RuntimeError("Patch directories are empty after TRIDENT patch extraction")
            self.logger.info("Patch extraction complete: total_patches=%s by_scale=%s", total_patches, {k: len(v) for k, v in patches_by_scale.items()})

            stpath_patches_by_scale: dict[str, list[dict[str, Any]]] = {}
            active_signatures: dict[str, Any] = {}
            gene_predictions: dict[str, Any] = {}
            signature_scores: dict[str, dict[str, float]] = {}
            if use_st_evidence:
                stpath_patches_by_scale = (measured.prepare_patches(wsi_path, output_dir) if measured is not None
                                          else self._select_stpath_patches(patches_by_scale))
                if measured is not None:
                    self.logger.info("Using %s measured ST spots; skipping GigaPath and STPath inference",
                                     len(stpath_patches_by_scale["20x"]))
                    save_json(measured.provenance, Path(output_dir) / "stpath/measured_expression_provenance.json")
                    save_json(stpath_patches_by_scale, Path(output_dir) / "stpath/measured_spot_patches.json")
                elif not self.config.get("stpath", {}).get("mock", False):
                    if not feature_h5_by_scale:
                        feature_h5_by_scale = self._extract_gigapath_features(
                            stpath_patches_by_scale,
                            preprocessing_output_dir,
                        )
                    self.stpath.set_feature_h5_by_scale(feature_h5_by_scale)
                    self.gigapath.release()
                    self.logger.info("GigaPath feature extraction complete: %s", feature_h5_by_scale)
                else:
                    self.logger.info("Skipping GigaPath feature extraction because stpath.mock=true")

                active_signatures, signature_designer_result = self.signature_designer.resolve_signatures(
                    task=task,
                    output_dir=output_dir,
                    configured_signatures=self.signatures,
                )
                gene_predictions = (measured.gene_maps(stpath_patches_by_scale, active_signatures) if measured is not None
                                    else self.stpath.predict_gene_maps(wsi_path, stpath_patches_by_scale, active_signatures))
                signature_scores = self.stpath.compute_signature_scores(gene_predictions, active_signatures)
            else:
                signature_designer_result = {
                    "source": "disabled_for_morphology_only_mode",
                    "reason": "ST evidence is disabled by evidence.mode=morphology_only",
                }
                self.logger.info("Skipping GigaPath, LLM0 Signature design, STPath, and ST ROI evidence")

            if reuse_preprocessing and cached_preprocessing is None:
                self._save_preprocessing_cache(
                    preprocessing_output_dir,
                    wsi_path,
                    scales,
                    tissue_mask_path,
                    patches_by_scale,
                    feature_h5_by_scale,
                )

            self.signature_designer.save_result(output_dir, signature_designer_result, active_signatures)
            self.logger.info(
                "Active ST signatures source=%s count=%s",
                signature_designer_result.get("source"),
                len(active_signatures),
            )
            wsi_signature_summary = build_wsi_signature_summary(
                signature_scores,
                stpath_patches_by_scale,
                self.config,
            )
            wsi_signature_summary["evidence_mode"] = self.evidence_mode
            if measured is not None:
                wsi_signature_summary["expression_input"] = measured.provenance
            wsi_signature_summary["active_signatures"] = compact_signature_catalog(active_signatures)
            wsi_signature_summary["signature_designer"] = {
                key: value
                for key, value in signature_designer_result.items()
                if key not in {"active_signatures"}
            }
            if self.config.get("outputs", {}).get("save_intermediate_json", True):
                save_json(gene_predictions, Path(output_dir) / "stpath" / "gene_predictions.json")
                save_json(signature_scores, Path(output_dir) / "stpath" / "signature_scores.json")
                save_json(wsi_signature_summary, Path(output_dir) / "stpath" / "wsi_signature_summary.json")
            self._save_compact_wsi_signature_summary(output_dir, wsi_signature_summary)
            self.logger.info(
                "STPath prediction and Signature scoring complete for %s patches; "
                "WSI immune_hot=%s/%s status=%s signature_topology=%s (%s signatures)",
                len(signature_scores),
                wsi_signature_summary.get("immune_hot", {}).get("patch_count"),
                wsi_signature_summary.get("total_signature_patches"),
                wsi_signature_summary.get("immune_hot", {}).get("status"),
                wsi_signature_summary.get("signature_topology", {}).get("status"),
                wsi_signature_summary.get("signature_topology", {}).get("computed_signature_count", 0),
            )

            result = self._retrieve_and_judge(
                task, output_dir, patches_by_scale, stpath_patches_by_scale,
                signature_scores, wsi_signature_summary, all_rois,
                separate_signature_patches=measured is not None,
            )
            self._save_final(output_dir, result)
            return result
        except Exception as exc:
            self.logger.error("Pipeline failed: %s", exc, exc_info=True)
            result = {
                "task": task,
                "status": "incomplete",
                "forced_choice": False,
                "evidence_sufficient": False,
                "evidence_mode": self.evidence_mode,
                "final_answer": None,
                "reasoning": f"Pipeline failed before sufficient evidence was produced: {exc}",
                "rois": all_rois,
                "missing_evidence": [str(exc)],
            }
            self._save_final(output_dir, result)
            return result
        finally:
            try:
                self.pathoclip.end_case(keep_reusable=reuse_preprocessing)
            except Exception as exc:
                self.logger.warning("Failed to delete case-local PathoCLIP embedding cache: %s", exc)


    def _retrieve_and_judge(
        self,
        task: str,
        output_dir: str,
        patches_by_scale: dict[str, list[dict[str, Any]]],
        stpath_patches_by_scale: dict[str, list[dict[str, Any]]],
        signature_scores: dict[str, dict[str, float]],
        wsi_signature_summary: dict[str, Any],
        all_rois: list[dict[str, Any]],
        *,
        separate_signature_patches: bool = False,
    ) -> dict[str, Any]:
        missing_evidence: list[str] = []
        judgment: dict[str, Any] = {}
        max_iterations = int(self.config.get("iteration", {}).get("max_iterations", 3))
        for iteration in range(max_iterations):
            self.logger.info("Starting iteration=%s task=%s", iteration, task)
            st_rois = []
            if self.evidence_mode != "morphology_only":
                st_rois = self.st_agent.search(
                    task=task,
                    patches_by_scale=stpath_patches_by_scale,
                    signature_scores=signature_scores,
                    existing_rois=all_rois,
                    missing_evidence=missing_evidence,
                    iteration=iteration,
                )
            all_rois.extend(st_rois)
            morph_rois = []
            if self.evidence_mode != "st_only":
                morph_rois = self.morphology_agent.search(
                    task=task,
                    patches_by_scale=patches_by_scale,
                    signature_scores=signature_scores,
                    existing_rois=all_rois,
                    missing_evidence=missing_evidence,
                    iteration=iteration,
                    **({"signature_patches_by_scale": stpath_patches_by_scale}
                       if separate_signature_patches else {}),
                )
            all_rois.extend(morph_rois)
            experience_memory_summary = self.experience_memory.retrieve(
                task=task, rois=all_rois, wsi_signature_summary=wsi_signature_summary,
            )
            judgment = self.judge_agent.judge_sufficiency(
                task=task, rois=all_rois, iteration=iteration,
                wsi_signature_summary=wsi_signature_summary,
                experience_memory_summary=experience_memory_summary,
            )
            self._save_iteration(output_dir, iteration, st_rois, morph_rois, all_rois, judgment)
            self.logger.info(
                "Iteration=%s retained_total=%s judge_sufficient=%s",
                iteration, len(all_rois), judgment.get("sufficient"),
            )
            if judgment.get("sufficient") or judgment.get("forced_choice"):
                status = "forced_choice" if judgment.get("forced_choice") else "sufficient"
                remaining = (judgment.get("missing_evidence") or []) if judgment.get("forced_choice") else []
                return self._make_final_result(task, status, judgment, all_rois, remaining)
            missing_evidence = judgment.get("missing_evidence", [])
        return self._make_final_result(task, "incomplete", judgment, all_rois, missing_evidence)

    def _save_compact_wsi_signature_summary(self, output_dir: str, summary: dict[str, Any]) -> None:
        summary_config = self.config.get("wsi_signature_summary", {})
        if not bool(summary_config.get("save_compact_outputs", False)):
            return
        subdir = str(summary_config.get("compact_output_subdir", "final")).strip() or "final"
        save_wsi_signature_summary_outputs(summary, Path(output_dir) / subdir)

    def _preprocessing_fingerprint(self, wsi_path: str, scales: list[str]) -> str:
        wsi_stat = Path(wsi_path).stat()
        payload = {
            "wsi_path": str(Path(wsi_path).resolve()),
            "wsi_size": int(wsi_stat.st_size),
            "wsi_mtime_ns": int(wsi_stat.st_mtime_ns),
            "scales": scales,
            "patching": self.config.get("patching", {}),
            "trident": self.config.get("trident", {}),
            "stpath_scales": self.config.get("stpath", {}).get("scales"),
            "stpath_mock": bool(self.config.get("stpath", {}).get("mock", False)),
            "gigapath": self.config.get("gigapath", {}),
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def _load_preprocessing_cache(
        self,
        preprocessing_dir: str,
        wsi_path: str,
        scales: list[str],
        *,
        require_features: bool,
    ) -> dict[str, Any] | None:
        manifest_path = Path(preprocessing_dir) / "preprocessing_manifest.json"
        if not manifest_path.is_file():
            return None
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("fingerprint") != self._preprocessing_fingerprint(wsi_path, scales):
                return None
            tissue_mask_path = Path(str(manifest["tissue_mask_path"]))
            patches_by_scale = manifest["patches_by_scale"]
            if not tissue_mask_path.is_file() or set(patches_by_scale) != set(scales):
                return None
            for scale in scales:
                patches = patches_by_scale.get(scale) or []
                if not patches or any(not Path(str(patch.get("patch_path", ""))).is_file() for patch in patches):
                    return None
            feature_h5_by_scale = manifest.get("feature_h5_by_scale") or {}
            if require_features:
                expected_scales = set(self._select_stpath_patches(patches_by_scale))
                if set(feature_h5_by_scale) != expected_scales:
                    return None
                if any(not Path(str(path)).is_file() for path in feature_h5_by_scale.values()):
                    return None
            return {
                "tissue_mask_path": str(tissue_mask_path),
                "patches_by_scale": patches_by_scale,
                "feature_h5_by_scale": feature_h5_by_scale,
            }
        except (KeyError, OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
            self.logger.warning("Ignoring invalid WSI preprocessing cache %s: %s", manifest_path, exc)
            return None

    def _save_preprocessing_cache(
        self,
        preprocessing_dir: str,
        wsi_path: str,
        scales: list[str],
        tissue_mask_path: str,
        patches_by_scale: dict[str, list[dict[str, Any]]],
        feature_h5_by_scale: dict[str, str],
    ) -> None:
        save_json(
            {
                "fingerprint": self._preprocessing_fingerprint(wsi_path, scales),
                "wsi_path": wsi_path,
                "tissue_mask_path": tissue_mask_path,
                "patches_by_scale": patches_by_scale,
                "feature_h5_by_scale": feature_h5_by_scale,
            },
            Path(preprocessing_dir) / "preprocessing_manifest.json",
        )
        self.logger.info("Saved reusable WSI preprocessing cache: %s", preprocessing_dir)

    @staticmethod
    def _reset_preprocessing_cache(preprocessing_dir: str) -> None:
        path = Path(preprocessing_dir)
        if path.exists() and path.is_dir():
            shutil.rmtree(path)
        elif path.exists() or path.is_symlink():
            path.unlink()

    def _extract_gigapath_features(self, patches_by_scale, output_dir):
        shared = (self.config.get("patching", {}).get("shared_20x_encoding", False)
                  and self.config.get("patching", {}).get("backend") == "direct"
                  and self.evidence_mode == "full")
        if shared:
            return self.gigapath.extract_patch_features(patches_by_scale, output_dir, pathoclip=self.pathoclip)
        return self.gigapath.extract_patch_features(patches_by_scale, output_dir)

    def _build_components(self) -> None:
        self.evidence_mode = _resolve_evidence_mode(self.config)
        conflict_filtering_enabled(self.config)
        self.llm = LLMWrapper(self.config, self.prompts)
        self.gigapath = GigaPathWrapper(self.config)
        self.stpath = STPathWrapper(self.config)
        self.pathoclip = PathoCLIPWrapper(self.config)
        self.pathor1 = PathoR1Wrapper(self.config)
        self.experience_memory = ExperienceMemory(self.config)
        self.signature_designer = SignatureDesigner(self.llm, self.config)
        self.st_agent = STAgent(self.stpath, self.pathor1, self.llm, self.config)
        self.morphology_agent = MorphologyAgent(self.pathoclip, self.pathor1, self.llm, self.config)
        self.judge_agent = JudgeAgent(self.llm, self.config)

    def _release_cached_gpu_models_before_trident(self) -> None:
        runtime_config = self.config.get("runtime", {})
        if runtime_config.get("release_gpu_models_before_trident", True) is False:
            return
        for name in ("gigapath", "pathoclip", "pathor1"):
            component = getattr(self, name, None)
            release = getattr(component, "release", None)
            if callable(release):
                release()

    def _resolve_config_dir(self) -> Path:
        explicit = self.config.get("paths", {}).get("config_dir")
        if explicit:
            directory = Path(explicit)
            if not all((directory / name).is_file() for name in ("signatures.yaml", "prompts.yaml")):
                raise FileNotFoundError(f"Missing prompt or signature configuration: {directory}")
            return directory
        config_dir = Path(self.config_path).parent
        if (config_dir / "signatures.yaml").exists() and (config_dir / "prompts.yaml").exists():
            return config_dir
        project_config_dir = self.project_root / "configs"
        if (project_config_dir / "signatures.yaml").exists() and (project_config_dir / "prompts.yaml").exists():
            return project_config_dir
        return CONFIG_DIR

    def _load_signatures(self) -> dict[str, Any]:
        signatures = load_yaml(self.config_dir / "signatures.yaml").get("signatures", {})
        config_signatures = self.config.get("signatures", {})
        if isinstance(config_signatures, dict) and config_signatures:
            signatures = copy.deepcopy(signatures)
            deep_update(signatures, config_signatures)
        return signatures

    @staticmethod
    def _ensure_output_layout(output_dir: str) -> None:
        for rel_path in [
            "tissue_mask",
            "patches/2.5x",
            "patches/10x",
            "patches/20x",
            "stpath",
            "stpath/gigapath_features",
            "iterations",
            "final",
        ]:
            ensure_dir(Path(output_dir) / rel_path)

    def _select_stpath_patches(self, patches_by_scale: dict[str, list[dict[str, Any]]]) -> dict[str, list[dict[str, Any]]]:
        stpath_config = self.config.get("stpath", {})
        configured_scales = stpath_config.get("scales")
        if configured_scales is None:
            return patches_by_scale

        selected_scales = [str(scale) for scale in configured_scales]
        selected = {
            scale: patches_by_scale[scale]
            for scale in selected_scales
            if scale in patches_by_scale
        }
        missing_scales = [scale for scale in selected_scales if scale not in patches_by_scale]
        if missing_scales:
            self.logger.warning("Configured STPath scales are missing from extracted patches: %s", missing_scales)
        if not selected:
            raise RuntimeError(f"No patches available for configured STPath scales: {selected_scales}")
        self.logger.info("STPath restricted to scales=%s patches_by_scale=%s", selected_scales, {k: len(v) for k, v in selected.items()})
        return selected

    @staticmethod
    def _save_iteration(
        output_dir: str,
        iteration: int,
        st_rois: list[dict[str, Any]],
        morph_rois: list[dict[str, Any]],
        all_rois: list[dict[str, Any]],
        judgment: dict[str, Any],
    ) -> None:
        iteration_dir = Path(output_dir) / "iterations" / f"iteration_{iteration}"
        save_json(st_rois, iteration_dir / "st_agent_rois.json")
        save_json(morph_rois, iteration_dir / "morphology_agent_rois.json")
        save_json(all_rois, iteration_dir / "all_rois.json")
        save_json(judgment, iteration_dir / "judge_result.json")

    def _make_final_result(
        self,
        task: str,
        status: str,
        judgment: dict[str, Any],
        rois: list[dict[str, Any]],
        missing_evidence: list[str],
    ) -> dict[str, Any]:
        return {
            "task": task,
            "status": status,
            "forced_choice": bool(judgment.get("forced_choice", False)),
            "evidence_sufficient": bool(judgment.get("evidence_sufficient", judgment.get("sufficient", False))),
            "evidence_mode": self.evidence_mode,
            "final_answer": judgment.get("final_answer"),
            "reasoning": judgment.get("reasoning"),
            "experience_memory": copy.deepcopy(judgment.get("experience_memory", {})),
            "rois": copy.deepcopy(rois),
            "missing_evidence": missing_evidence,
        }

    def _save_final(self, output_dir: str, result: dict[str, Any]) -> None:
        result["conflict_filtering"] = conflict_filtering_enabled(self.config)
        if "spatial_expression" in self.config:
            result["spatial_expression_source"] = self.config["spatial_expression"]["source"]
        final_dir = Path(output_dir) / "final"
        save_json(result, final_dir / "final_result.json")
        if self.config.get("outputs", {}).get("save_final_report", True):
            save_final_report(result, final_dir / "final_report.md")
        self.logger.info("Final result saved status=%s rois=%s", result.get("status"), len(result.get("rois", [])))


def _resolve_evidence_mode(config: dict[str, Any]) -> str:
    mode = str(config.get("evidence", {}).get("mode", "full")).strip().lower()
    valid_modes = {"full", "morphology_only", "st_only"}
    if mode not in valid_modes:
        raise ValueError(f"Unsupported evidence.mode={mode!r}; expected one of {sorted(valid_modes)}")
    return mode
