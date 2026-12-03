from __future__ import annotations

import hashlib
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

from pathology_agent.data_structures import ExternalModelError, ModelEntrypointNotConfigured
from pathology_agent.roi_utils import patch_id_from_info


class STPathWrapper:
    def __init__(self, config: dict[str, Any]):
        self.config = config
        self.stpath_config = config.get("stpath", {})
        self.paths = config.get("paths", {})
        self.mock = bool(self.stpath_config.get("mock", False))
        self.logger = logging.getLogger("pathology_agent.stpath")
        self._feature_h5_by_scale: dict[str, str] = {}
        self._symbol_to_gene_id: dict[str, str] | None = None
        self._gene_id_to_symbol: dict[str, str] | None = None

    def set_feature_h5_by_scale(self, feature_h5_by_scale: dict[str, str]) -> None:
        self._feature_h5_by_scale = dict(feature_h5_by_scale)

    def predict_gene_maps(
        self,
        wsi_path: str,
        patches_by_scale: dict[str, list[dict[str, Any]]],
        signatures: dict[str, Any] | None = None,
    ) -> dict[str, dict[str, float]]:
        """
        Use STPath to predict task-relevant gene expression per patch.
        """
        if self.mock:
            return self._mock_gene_predictions(patches_by_scale)

        stpath_root = self.paths.get("stpath_root")
        model_weight_path = self.stpath_config.get("model_weight_path")
        gene_voc_path = self.stpath_config.get("gene_voc_path")
        feature_h5_by_scale = self._feature_h5_by_scale or self.stpath_config.get("feature_h5_by_scale") or {}

        for path, label in [
            (stpath_root, "STPath root"),
            (model_weight_path, "STPath model weight"),
            (gene_voc_path, "STPath gene vocabulary"),
        ]:
            if not path or not os.path.exists(path):
                raise ModelEntrypointNotConfigured(f"{label} not found: {path}")
        if not feature_h5_by_scale:
            raise ModelEntrypointNotConfigured(
                "STPath requires GigaPath image embeddings aligned to patches. "
                "The pipeline should generate them automatically with GigaPathWrapper before STPath runs."
            )

        try:
            import h5py
            import numpy as np
            import torch
        except ImportError as exc:
            raise ExternalModelError("h5py, numpy, and torch are required for STPath wrapper") from exc

        if stpath_root not in sys.path:
            sys.path.insert(0, stpath_root)
        try:
            from stpath.app.pipeline.inference import STPathInference
        except ImportError as exc:
            raise ExternalModelError("Could not import stpath.app.pipeline.inference.STPathInference") from exc

        device = self.stpath_config.get("device", 0)
        try:
            agent = STPathInference(gene_voc_path=gene_voc_path, model_weight_path=model_weight_path, device=device)
        except Exception as exc:
            raise ExternalModelError(f"STPathInference initialization failed: {exc}") from exc

        requested_gene_names = self._filter_requested_gene_names(agent, self._requested_gene_names(signatures))
        if requested_gene_names is not None:
            gene_ids = agent.tokenizer.ge_tokenizer.symbol2id(requested_gene_names)
            prediction_gene_names = requested_gene_names
        else:
            gene_ids = None
            prediction_gene_names = [str(name) for name in agent.tokenizer.ge_tokenizer.get_available_genes()]

        batch_size = int(
            self.stpath_config.get("inference_batch_size", self.stpath_config.get("spot_batch_size", 2048))
            or 2048
        )
        if batch_size <= 0:
            batch_size = 2048

        gene_predictions: dict[str, dict[str, float]] = {}
        for scale, patches in patches_by_scale.items():
            feature_h5 = feature_h5_by_scale.get(scale)
            if not feature_h5 or not os.path.exists(feature_h5):
                raise ModelEntrypointNotConfigured(f"Missing STPath feature h5 for scale {scale}: {feature_h5}")
            with h5py.File(feature_h5, "r") as handle:
                coords = np.asarray(handle["coords"][:])
                if "features" in handle:
                    embeddings = np.asarray(handle["features"][:])
                elif "embeddings" in handle:
                    embeddings = np.asarray(handle["embeddings"][:])
                else:
                    raise ExternalModelError(f"STPath feature h5 has neither 'features' nor 'embeddings': {feature_h5}")
            if len(patches) != embeddings.shape[0]:
                raise ExternalModelError(
                    f"Feature count mismatch for {scale}: patches={len(patches)} embeddings={embeddings.shape[0]}"
                )
            if embeddings.ndim != 2 or embeddings.shape[1] != 1536:
                raise ExternalModelError(
                    f"STPath expects 1536-dim GigaPath features for {scale}; got shape {embeddings.shape}"
                )

            total_batches = (len(patches) + batch_size - 1) // batch_size
            gene_count = "all" if prediction_gene_names is None else len(prediction_gene_names)
            self.logger.info(
                "STPath inference scale=%s spots=%s batch_size=%s batches=%s genes=%s",
                scale,
                len(patches),
                batch_size,
                total_batches,
                gene_count,
            )

            try:
                normalized_coords = torch.from_numpy(coords).to(device)
                normalized_coords = agent._normalize_coords(normalized_coords)
            except Exception as exc:
                raise ExternalModelError(f"STPath coordinate normalization failed for {scale}: {exc}") from exc

            for batch_index, start in enumerate(range(0, len(patches), batch_size), start=1):
                end = min(start + batch_size, len(patches))
                self.logger.info(
                    "STPath inference scale=%s batch=%s/%s spots=%s",
                    scale,
                    batch_index,
                    total_batches,
                    end - start,
                )
                try:
                    with torch.no_grad():
                        batch_features = torch.from_numpy(embeddings[start:end]).to(device)
                        batch_coords = normalized_coords[start:end]
                        masked_ge_tokens = agent._generate_masked_ge_tokens(batch_features.shape[0]).to(device)

                        organ_type = self.stpath_config.get("organ_type")
                        if organ_type is None:
                            organ = agent.tokenizer.organ_tokenizer.encode("Others", align_first=True)
                        else:
                            organ = agent.tokenizer.organ_tokenizer.encode(organ_type, align_first=True)
                        organ_ids = torch.full((batch_features.shape[0],), organ, dtype=torch.long, device=device)

                        tech_type = self.stpath_config.get("tech_type")
                        if tech_type is None:
                            tech_ids = agent._generate_pad_tech_tokens(batch_features.shape[0]).to(device)
                        else:
                            tech = agent.tokenizer.tech_tokenizer.encode(tech_type, align_first=True)
                            tech_ids = torch.full((batch_features.shape[0],), tech, dtype=torch.long, device=device)

                        pred = agent.model.prediction_head(
                            img_tokens=batch_features,
                            coords=batch_coords,
                            ge_tokens=masked_ge_tokens,
                            batch_idx=torch.zeros(batch_features.shape[0], dtype=torch.long, device=device),
                            tech_tokens=tech_ids,
                            organ_tokens=organ_ids,
                        )
                        if gene_ids is None:
                            matrix = pred[:, 2:].cpu().numpy()
                        else:
                            matrix = pred[:, gene_ids].cpu().numpy()
                except Exception as exc:
                    raise ExternalModelError(
                        f"STPath inference failed for {scale} batch {batch_index}/{total_batches}: {exc}"
                    ) from exc

                for row_idx, patch in enumerate(patches[start:end]):
                    patch_id = patch_id_from_info(patch)
                    gene_predictions[patch_id] = {
                        gene: float(matrix[row_idx, col_idx])
                        for col_idx, gene in enumerate(prediction_gene_names)
                    }

                del matrix, pred, batch_features, batch_coords, masked_ge_tokens, organ_ids, tech_ids
                self._clear_cuda_cache()

            del normalized_coords, embeddings, coords
            self._clear_cuda_cache()
        return gene_predictions

    def _requested_gene_names(self, signatures: dict[str, Any] | None) -> list[str] | None:
        genes: list[str] = []
        seen: set[str] = set()

        def add_gene(gene_name: Any) -> None:
            gene = str(gene_name).strip()
            if gene and gene not in seen:
                seen.add(gene)
                genes.append(gene)

        for gene in self.stpath_config.get("save_gene_names") or []:
            add_gene(gene)
        for signature_config in (signatures or {}).values():
            if not isinstance(signature_config, dict):
                continue
            for gene in signature_config.get("genes", []) or []:
                add_gene(gene)
        return genes or None

    def _filter_requested_gene_names(self, agent: Any, requested_gene_names: list[str] | None) -> list[str] | None:
        if requested_gene_names is None:
            return None

        available_symbols = set(str(symbol) for symbol in agent.tokenizer.ge_tokenizer.get_available_symbols())
        symbol_to_gene = {
            str(symbol): str(gene_id)
            for symbol, gene_id in agent.tokenizer.ge_tokenizer.symbol2gene.items()
            if gene_id is not None
        }
        gene_to_symbol: dict[str, str] = {}
        for symbol, gene_id in sorted(symbol_to_gene.items()):
            gene_to_symbol.setdefault(gene_id, symbol)
            gene_to_symbol.setdefault(gene_id.split(".", maxsplit=1)[0], symbol)

        filtered: list[str] = []
        seen: set[str] = set()
        missing: list[str] = []
        for raw_gene in requested_gene_names:
            gene = str(raw_gene).strip()
            symbol = None
            if gene in available_symbols:
                symbol = gene
            else:
                symbol = gene_to_symbol.get(gene) or gene_to_symbol.get(gene.split(".", maxsplit=1)[0])
            if symbol and symbol in available_symbols:
                if symbol not in seen:
                    filtered.append(symbol)
                    seen.add(symbol)
            else:
                missing.append(gene)

        if missing:
            self.logger.warning("STPath tokenizer missing %s requested signature genes: %s", len(missing), missing)
        if not filtered:
            raise ExternalModelError("None of the requested signature genes are available in the STPath tokenizer")
        self.logger.info("STPath will materialize %s task/signature genes instead of the full gene vocabulary", len(filtered))
        return filtered

    @staticmethod
    def _clear_cuda_cache() -> None:
        try:
            import torch
        except ImportError:
            return
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def compute_signature_scores(
        self,
        gene_predictions: dict[str, dict[str, float]],
        signatures: dict[str, Any],
    ) -> dict[str, dict[str, float]]:
        """
        Compute configured Signature strengths from gene predictions.
        """
        signature_scores: dict[str, dict[str, float]] = {}
        for patch_id, genes in gene_predictions.items():
            patch_scores: dict[str, float] = {}
            for signature_name, signature_config in signatures.items():
                signature_genes = signature_config.get("genes", [])
                aggregation = signature_config.get("aggregation", "mean")
                resolved_genes = [
                    self._resolve_prediction_gene_name(str(gene), genes)
                    for gene in signature_genes
                ]
                values = [
                    float(genes[resolved_gene])
                    for resolved_gene in resolved_genes
                    if resolved_gene is not None
                ]
                missing = [
                    str(gene)
                    for gene, resolved_gene in zip(signature_genes, resolved_genes)
                    if resolved_gene is None
                ]
                if missing:
                    self.logger.warning("Patch %s missing genes for signature %s: %s", patch_id, signature_name, missing)
                if not values:
                    patch_scores[signature_name] = 0.0
                elif aggregation == "mean":
                    patch_scores[signature_name] = float(sum(values) / len(values))
                elif aggregation == "sum":
                    patch_scores[signature_name] = float(sum(values))
                elif aggregation == "max":
                    patch_scores[signature_name] = float(max(values))
                else:
                    raise ValueError(f"Unsupported signature aggregation: {aggregation}")
            signature_scores[patch_id] = patch_scores
        return signature_scores

    def _resolve_prediction_gene_name(self, gene_name: str, predicted_genes: dict[str, float]) -> str | None:
        if gene_name in predicted_genes:
            return gene_name

        unversioned_gene_name = gene_name.split(".", maxsplit=1)[0]
        if unversioned_gene_name in predicted_genes:
            return unversioned_gene_name

        symbol = self._get_gene_id_to_symbol().get(gene_name) or self._get_gene_id_to_symbol().get(unversioned_gene_name)
        if symbol in predicted_genes:
            return symbol

        gene_id = self._get_symbol_to_gene_id().get(gene_name)
        if not gene_id:
            return None
        if gene_id in predicted_genes:
            return gene_id

        unversioned_gene_id = gene_id.split(".", maxsplit=1)[0]
        if unversioned_gene_id in predicted_genes:
            return unversioned_gene_id
        symbol = self._get_gene_id_to_symbol().get(gene_id) or self._get_gene_id_to_symbol().get(unversioned_gene_id)
        if symbol in predicted_genes:
            return symbol
        return None

    def _get_symbol_to_gene_id(self) -> dict[str, str]:
        if self._symbol_to_gene_id is not None:
            return self._symbol_to_gene_id

        gene_voc_path = self.stpath_config.get("gene_voc_path")
        if not gene_voc_path or not os.path.exists(gene_voc_path):
            self._symbol_to_gene_id = {}
            return self._symbol_to_gene_id

        with open(gene_voc_path, "r", encoding="utf-8") as handle:
            raw_mapping = json.load(handle)
        self._symbol_to_gene_id = {
            str(symbol): str(gene_id)
            for symbol, gene_id in raw_mapping.items()
            if gene_id is not None
        }
        return self._symbol_to_gene_id

    def _get_gene_id_to_symbol(self) -> dict[str, str]:
        if self._gene_id_to_symbol is not None:
            return self._gene_id_to_symbol

        self._gene_id_to_symbol = {}
        for symbol, gene_id in sorted(self._get_symbol_to_gene_id().items()):
            self._gene_id_to_symbol.setdefault(gene_id, symbol)
            self._gene_id_to_symbol.setdefault(gene_id.split(".", maxsplit=1)[0], symbol)
        return self._gene_id_to_symbol

    def _mock_gene_predictions(self, patches_by_scale: dict[str, list[dict[str, Any]]]) -> dict[str, dict[str, float]]:
        genes = [str(gene) for gene in self.stpath_config.get("mock_gene_names", [])]
        predictions: dict[str, dict[str, float]] = {}
        for patches in patches_by_scale.values():
            for patch in patches:
                patch_id = patch_id_from_info(patch)
                predictions[patch_id] = {}
                for gene in genes:
                    digest = hashlib.sha1(f"{patch_id}|{gene}".encode("utf-8")).hexdigest()
                    predictions[patch_id][gene] = (int(digest[:8], 16) % 1000) / 1000.0
        return predictions
