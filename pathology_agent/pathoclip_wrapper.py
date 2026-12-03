from __future__ import annotations

import hashlib
import json
import gc
import logging
import os
import shutil
from pathlib import Path
from typing import Any

from pathology_agent.data_structures import ExternalModelError, ModelEntrypointNotConfigured
from pathology_agent.patch_image_loader import build_patch_image_loader


class PathoCLIPWrapper:
    def __init__(self, config: dict[str, Any]):
        self.config = config
        self.clip_config = config.get("pathoclip", {})
        self.mock = bool(self.clip_config.get("mock", False))
        self.logger = logging.getLogger("pathology_agent.pathoclip")
        self._model = None
        self._preprocess = None
        self._tokenizer = None
        self._device = None
        self._case_cache_dir: Path | None = None
        self._embedding_cache: dict[str, dict[str, Any]] = {}
        self._preencoded_blocks: dict[str, list[dict[str, Any]]] = {}
        self._reusable_cache_key: str | None = None

    def begin_case(self, output_dir: str | Path, reusable_cache_dir: str | Path | None = None) -> None:
        """Initialize an empty, case-local embedding cache."""
        reusable_key = str(Path(reusable_cache_dir).resolve()) if reusable_cache_dir is not None else None
        if reusable_key is not None and reusable_key == self._reusable_cache_key:
            self.logger.info("Reusing in-memory PathoCLIP image embeddings: %s", reusable_key)
            return
        self.end_case()
        cache_subdir = str(self.clip_config.get("embedding_cache_subdir", "pathoclip_embedding_cache"))
        cache_root = Path(reusable_cache_dir) if reusable_cache_dir is not None else Path(output_dir)
        self._case_cache_dir = cache_root / cache_subdir
        self._reusable_cache_key = reusable_key
        if self._case_cache_dir.exists():
            shutil.rmtree(self._case_cache_dir)

    def end_case(self, keep_reusable: bool = False) -> None:
        """Drop in-memory embeddings and delete the case-local cache files."""
        if keep_reusable and self._reusable_cache_key is not None:
            return
        cache_dir = self._case_cache_dir
        self._embedding_cache.clear()
        self._preencoded_blocks.clear()
        self._case_cache_dir = None
        self._reusable_cache_key = None
        if cache_dir is not None and cache_dir.exists():
            shutil.rmtree(cache_dir)
            self.logger.info("Deleted case-local PathoCLIP embedding cache: %s", cache_dir)

    def retrieve(self, query: str, patches: list[dict[str, Any]], scale: str, top_k: int) -> list[dict[str, Any]]:
        """
        Use Patho-CLIP text-image retrieval for patches at one scale.
        """
        if not patches:
            self.logger.warning("Patho-CLIP retrieval skipped because patch list is empty for scale %s", scale)
            return []
        if self.mock:
            return self._mock_retrieve(query, patches, top_k)

        self._ensure_loaded()
        try:
            import torch
        except ImportError as exc:
            raise ExternalModelError("torch and Pillow are required for Patho-CLIP retrieval") from exc

        cache_entry = self._get_or_create_patch_embeddings(patches=patches, scale=scale)
        cached_patches = cache_entry["patches"]
        image_embeddings = cache_entry["embeddings"]
        if not cached_patches:
            return []

        text = self._tokenizer([query]).to(self._device)
        with torch.inference_mode():
            text_embedding = self._model.encode_text(text)
            text_embedding = text_embedding / text_embedding.norm(dim=-1, keepdim=True)
            similarities = (image_embeddings @ text_embedding.float().cpu().T).squeeze(-1).tolist()

        scored = []
        for patch, similarity in zip(cached_patches, similarities):
            candidate = dict(patch)
            candidate["similarity"] = float(similarity)
            scored.append(candidate)
        scored.sort(key=lambda item: item.get("similarity", 0.0), reverse=True)
        return scored[:top_k]

    def _get_or_create_patch_embeddings(
        self,
        patches: list[dict[str, Any]],
        scale: str,
    ) -> dict[str, Any]:
        fingerprint = _patch_fingerprint(patches)
        cached = self._embedding_cache.get(scale)
        if cached is not None and cached.get("fingerprint") == fingerprint:
            self.logger.info(
                "Reusing PathoCLIP embeddings scale=%s patches=%s",
                scale,
                len(cached["patches"]),
            )
            return cached

        entry = self._assemble_preencoded_embeddings(patches, scale, fingerprint)
        if entry is None:
            entry = self._encode_patch_embeddings(patches=patches, scale=scale, fingerprint=fingerprint)
        self._embedding_cache[scale] = entry
        return entry

    def stage_patch_embeddings(self, patches, scale, embeddings):
        """Retain normalized CPU features from shared reading until the full case is pooled."""
        import torch

        if embeddings.ndim != 2 or len(embeddings) != len(patches):
            raise ValueError("Shared PathoCLIP feature/patch count mismatch")
        if not torch.isfinite(embeddings).all():
            raise ValueError("Shared PathoCLIP features contain non-finite values")
        self._preencoded_blocks.setdefault(scale, []).append({
            "fingerprint": _patch_fingerprint(patches), "patches": list(patches),
            "embeddings": embeddings.detach().float().cpu().contiguous(),
        })

    def _assemble_preencoded_embeddings(self, patches, scale, fingerprint):
        import torch

        blocks = self._preencoded_blocks.pop(scale, [])
        if not blocks:
            return None
        # Include slide/source identity and ordering, not just the number of patches.
        ordered_patches = [patch for block in blocks for patch in block["patches"]]
        if (any(_patch_fingerprint(block["patches"]) != block["fingerprint"] for block in blocks)
                or _patch_fingerprint(ordered_patches) != fingerprint):
            self.logger.warning("Shared PathoCLIP pool does not match scale=%s; encoding requested pool afresh", scale)
            return None
        embeddings = torch.cat([block["embeddings"] for block in blocks], dim=0).contiguous()
        cache_path = self._save_embedding_cache(scale, embeddings, patches, fingerprint)
        self.logger.info("Reusing shared-read PathoCLIP embeddings scale=%s patches=%s slides=%s; no WSI reread",
                         scale, len(patches), len(blocks))
        return {"fingerprint": fingerprint, "patches": list(patches), "embeddings": embeddings,
                "cache_path": str(cache_path) if cache_path else None}

    def _encode_patch_embeddings(
        self,
        patches: list[dict[str, Any]],
        scale: str,
        fingerprint: str,
    ) -> dict[str, Any]:
        try:
            import torch
        except ImportError as exc:
            raise ExternalModelError("torch and Pillow are required for Patho-CLIP retrieval") from exc

        batch_size = max(1, int(self.clip_config.get("embedding_batch_size", 64)))
        num_workers = max(0, int(self.clip_config.get("num_workers", 0)))
        pin_memory = bool(self.clip_config.get("pin_memory", True)) and str(self._device).startswith("cuda")
        prefetch_factor = max(1, int(self.clip_config.get("prefetch_factor", 2)))
        valid_patches = [
            patch
            for patch in patches
            if patch.get("image_source") or (
                patch.get("patch_path") and os.path.exists(str(patch.get("patch_path")))
            )
        ]
        if len(valid_patches) != len(patches):
            self.logger.warning(
                "Skipping %s missing patch images for Patho-CLIP scale=%s",
                len(patches) - len(valid_patches),
                scale,
            )
        embedding_batches = []
        total_batches = (len(valid_patches) + batch_size - 1) // batch_size
        self.logger.info(
            "Encoding PathoCLIP image embeddings scale=%s patches=%s batch_size=%s batches=%s loader_workers=%s",
            scale,
            len(valid_patches),
            batch_size,
            total_batches,
            num_workers,
        )

        loader = build_patch_image_loader(
            valid_patches,
            self._preprocess,
            batch_size=batch_size,
            num_workers=num_workers,
            pin_memory=pin_memory,
            prefetch_factor=prefetch_factor,
        )

        with torch.inference_mode():
            encoded = 0
            for batch_index, (image_batch, _) in enumerate(loader, start=1):
                embedding_batches.append(self._encode_image_batch(image_batch, non_blocking=pin_memory))
                encoded += int(image_batch.shape[0])

                if batch_index == 1 or batch_index == total_batches or batch_index % 50 == 0:
                    self.logger.info(
                        "PathoCLIP image embedding progress scale=%s batch=%s/%s encoded=%s",
                        scale,
                        batch_index,
                        total_batches,
                        encoded,
                    )

        if embedding_batches:
            embeddings = torch.cat(embedding_batches, dim=0).contiguous()
        else:
            embeddings = torch.empty((0, 0), dtype=torch.float32)

        cache_path = self._save_embedding_cache(
            scale=scale,
            embeddings=embeddings,
            patches=valid_patches,
            fingerprint=fingerprint,
        )
        self.logger.info(
            "PathoCLIP image embeddings ready scale=%s encoded=%s cache=%s",
            scale,
            len(valid_patches),
            cache_path or "memory-only",
        )
        return {
            "fingerprint": fingerprint,
            "patches": valid_patches,
            "embeddings": embeddings,
            "cache_path": str(cache_path) if cache_path else None,
        }

    def _encode_image_tensor_batch(self, image_tensors: list[Any]) -> Any:
        """Encode one batch, splitting it on CUDA OOM without dropping images."""
        import torch

        return self._encode_image_batch(torch.stack(image_tensors, dim=0))

    def _encode_image_batch(self, image_batch: Any, non_blocking: bool = False) -> Any:
        """Encode one stacked image batch, splitting it on CUDA OOM without dropping images."""
        import torch

        image_embedding = None
        try:
            image_batch = image_batch.to(self._device, non_blocking=non_blocking)
            image_embedding = self._model.encode_image(image_batch)
            image_embedding = image_embedding / image_embedding.norm(dim=-1, keepdim=True)
            return image_embedding.float().cpu()
        except RuntimeError as exc:
            is_out_of_memory = "out of memory" in str(exc).lower()
            if not is_out_of_memory or int(image_batch.shape[0]) <= 1:
                raise
            split_at = int(image_batch.shape[0]) // 2
            self.logger.warning(
                "PathoCLIP image batch of %s exceeded GPU memory; retrying as %s and %s",
                int(image_batch.shape[0]),
                split_at,
                int(image_batch.shape[0]) - split_at,
            )
            left_batch = image_batch[:split_at].cpu()
            right_batch = image_batch[split_at:].cpu()
            del image_batch
            del image_embedding
            gc.collect()
            if str(self._device).startswith("cuda"):
                torch.cuda.empty_cache()
            return torch.cat(
                [
                    self._encode_image_batch(left_batch),
                    self._encode_image_batch(right_batch),
                ],
                dim=0,
            )

    def _save_embedding_cache(
        self,
        scale: str,
        embeddings: Any,
        patches: list[dict[str, Any]],
        fingerprint: str,
    ) -> Path | None:
        if self._case_cache_dir is None:
            self.logger.warning("PathoCLIP case cache was not initialized; embeddings remain in memory only")
            return None

        try:
            import h5py
            import numpy as np
        except ImportError as exc:
            raise ExternalModelError("h5py and numpy are required to save Patho-CLIP embeddings") from exc

        self._case_cache_dir.mkdir(parents=True, exist_ok=True)
        safe_scale = "".join(character if character.isalnum() or character in "._-" else "_" for character in scale)
        cache_path = self._case_cache_dir / f"{safe_scale}_embeddings.h5"
        temporary_path = cache_path.with_suffix(cache_path.suffix + ".tmp")
        patch_ids = [str(patch.get("patch_id", index)) for index, patch in enumerate(patches)]
        string_dtype = h5py.string_dtype(encoding="utf-8")
        with h5py.File(temporary_path, "w") as handle:
            handle.create_dataset("embeddings", data=embeddings.numpy(), dtype=np.float32)
            handle.create_dataset(
                "patch_ids",
                data=np.asarray(patch_ids, dtype=object),
                dtype=string_dtype,
            )
            handle.attrs["normalized"] = True
            handle.attrs["scale"] = str(scale)
            handle.attrs["fingerprint"] = fingerprint
            handle.attrs["model_name"] = str(self.clip_config.get("model_name", "ViT-L-14"))
        os.replace(temporary_path, cache_path)
        return cache_path

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        checkpoint_path = self.clip_config.get("checkpoint_path")
        if not checkpoint_path or not os.path.exists(checkpoint_path):
            raise ModelEntrypointNotConfigured(f"Patho-CLIP checkpoint not found: {checkpoint_path}")
        try:
            import open_clip
            import torch
        except ImportError as exc:
            raise ExternalModelError("open_clip and torch are required for Patho-CLIP wrapper") from exc

        device = self.clip_config.get("device", "cuda")
        if device.startswith("cuda") and not torch.cuda.is_available():
            self.logger.warning("CUDA unavailable for Patho-CLIP; falling back to CPU")
            device = "cpu"
        model_name = self.clip_config.get("model_name", "ViT-L-14")
        try:
            model, _, preprocess = open_clip.create_model_and_transforms(model_name, pretrained=checkpoint_path)
            tokenizer = open_clip.get_tokenizer(model_name)
        except Exception as exc:
            raise ExternalModelError(f"Patho-CLIP model load failed: {exc}") from exc
        model.eval()
        model.to(device)
        self._model = model
        self._preprocess = preprocess
        self._tokenizer = tokenizer
        self._device = device

    def release(self) -> None:
        self._model = None
        self._preprocess = None
        self._tokenizer = None
        self._device = None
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

    @staticmethod
    def _mock_retrieve(query: str, patches: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
        scored = []
        for patch in patches:
            digest = hashlib.sha1(f"{query}|{patch.get('patch_id', patch.get('patch_path'))}".encode("utf-8")).hexdigest()
            candidate = dict(patch)
            candidate["similarity"] = (int(digest[:8], 16) % 1000) / 1000.0
            scored.append(candidate)
        scored.sort(key=lambda item: item["similarity"], reverse=True)
        return scored[:top_k]


def _patch_fingerprint(patches: list[dict[str, Any]]) -> str:
    digest = hashlib.sha1()
    for patch in patches:
        digest.update(str(patch.get("patch_id", "")).encode("utf-8"))
        digest.update(b"|")
        digest.update(str(patch.get("scale", "")).encode("utf-8"))
        digest.update(b"|")
        digest.update(str(patch.get("coords", "")).encode("utf-8"))
        digest.update(b"|")
        digest.update(str(patch.get("patch_path", "")).encode("utf-8"))
        if patch.get("image_source"):
            digest.update(json.dumps(patch["image_source"], sort_keys=True).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()
