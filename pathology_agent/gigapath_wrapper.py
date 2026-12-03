from __future__ import annotations

import gc
import hashlib
import logging
import os
from pathlib import Path
from typing import Any

from pathology_agent.data_structures import ExternalModelError, ModelEntrypointNotConfigured
from pathology_agent.io_utils import ensure_dir
from pathology_agent.patch_image_loader import build_patch_image_loader


class GigaPathWrapper:
    def __init__(self, config: dict[str, Any]):
        self.config = config
        self.gigapath_config = config.get("gigapath", {})
        self.paths = config.get("paths", {})
        self.mock = bool(self.gigapath_config.get("mock", False))
        self.logger = logging.getLogger("pathology_agent.gigapath")
        self._model = None
        self._transform = None
        self._device = None

    def extract_patch_features(
        self,
        patches_by_scale: dict[str, list[dict[str, Any]]],
        output_dir: str,
        *,
        pathoclip=None,
    ) -> dict[str, str]:
        """Extract local GigaPath tile features for TRIDENT patch images and save STPath-ready h5 files."""
        feature_h5_by_scale: dict[str, str] = {}
        for scale, patches in patches_by_scale.items():
            save_dir = Path(output_dir) / "stpath" / "gigapath_features" / scale
            ensure_dir(save_dir)
            save_path = save_dir / "features.h5"
            if self.mock:
                self._write_mock_features(patches, save_path)
            elif (pathoclip is not None and not pathoclip.mock and scale == "20x"
                  and patches and all(patch.get("image_source") for patch in patches)):
                from pathology_agent.shared_patch_encoding import encode_shared_20x

                encode_shared_20x(self, pathoclip, patches, save_path)
            else:
                self._write_real_features(patches, save_path, scale)
            feature_h5_by_scale[scale] = str(save_path)
        return feature_h5_by_scale

    def release(self) -> None:
        self._model = None
        self._transform = None
        self._device = None
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    def _write_real_features(self, patches: list[dict[str, Any]], save_path: Path, scale: str) -> None:
        if not patches:
            raise ExternalModelError(f"No patches available for GigaPath feature extraction at scale {scale}")
        self._ensure_loaded()

        try:
            import h5py  # noqa: F401
            import numpy as np
            import torch
        except ImportError as exc:
            raise ExternalModelError("h5py, numpy, torch, and Pillow are required for GigaPath feature extraction") from exc

        batch_size = int(self.gigapath_config.get("batch_size", 64))
        num_workers = max(0, int(self.gigapath_config.get("num_workers", 0)))
        pin_memory = bool(self.gigapath_config.get("pin_memory", True)) and str(self._device).startswith("cuda")
        prefetch_factor = max(1, int(self.gigapath_config.get("prefetch_factor", 2)))
        features = []
        coords = []
        patch_ids = []
        self.logger.info(
            "Extracting GigaPath features scale=%s patches=%s loader_workers=%s",
            scale,
            len(patches),
            num_workers,
        )

        loader = build_patch_image_loader(
            patches,
            self._transform,
            batch_size=batch_size,
            num_workers=num_workers,
            pin_memory=pin_memory,
            prefetch_factor=prefetch_factor,
        )

        with torch.inference_mode():
            for tensor, batch_indices in loader:
                indices = [int(index) for index in batch_indices.tolist()]
                for index in indices:
                    patch = patches[index]
                    coords.append([int(patch["coords"][0]), int(patch["coords"][1])])
                    patch_ids.append(str(patch.get("patch_id", f"{scale}:{index:06d}")))
                features.append(self._encode_image_batch(tensor, non_blocking=pin_memory))

        feature_array = np.concatenate(features, axis=0)
        coord_array = np.asarray(coords, dtype=np.int64)
        self._write_h5(save_path, feature_array, coord_array, patch_ids, encoder="gigapath")

    def _encode_image_batch(self, tensor, non_blocking=False):
        """Keep the original precision and split CUDA-OOM batches without rereading images."""
        import numpy as np
        import torch

        batch_features = None
        try:
            tensor = tensor.to(self._device, non_blocking=non_blocking)
            autocast_enabled = str(self._device).startswith("cuda")
            with torch.autocast(device_type="cuda" if autocast_enabled else "cpu",
                                dtype=torch.float16, enabled=autocast_enabled):
                batch_features = self._model(tensor)
            return batch_features.float().cpu().numpy()
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower() or len(tensor) <= 1:
                raise
            exc.__traceback__ = None
            split_at = len(tensor) // 2
            self.logger.warning("GigaPath batch of %s exceeded memory; splitting without dropping patches", len(tensor))
            left, right = tensor[:split_at].cpu(), tensor[split_at:].cpu()
            del tensor, batch_features
            gc.collect()
            if str(self._device).startswith("cuda"):
                torch.cuda.empty_cache()
            return np.concatenate([self._encode_image_batch(left), self._encode_image_batch(right)], axis=0)

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        checkpoint_path = self.gigapath_config.get("checkpoint_path")
        if not checkpoint_path:
            checkpoint_path = str(Path(self.paths.get("gigapath_root", "")) / "checkpoint" / "pytorch_model.bin")
        if not os.path.exists(checkpoint_path):
            raise ModelEntrypointNotConfigured(f"GigaPath tile encoder checkpoint not found: {checkpoint_path}")

        try:
            import timm
            import torch
            from torchvision import transforms
        except ImportError as exc:
            raise ExternalModelError("timm, torch, and torchvision are required for GigaPath feature extraction") from exc

        device = self.gigapath_config.get("device", "cuda")
        if str(device).startswith("cuda") and not torch.cuda.is_available():
            self.logger.warning("CUDA unavailable for GigaPath; falling back to CPU")
            device = "cpu"

        timm_kwargs = {
            "img_size": 224,
            "in_chans": 3,
            "patch_size": 16,
            "embed_dim": 1536,
            "depth": 40,
            "num_heads": 24,
            "mlp_ratio": 5.33334,
            "num_classes": 0,
        }
        try:
            model = timm.create_model("vit_giant_patch14_dinov2", pretrained=False, **timm_kwargs)
            try:
                state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            except TypeError:
                state_dict = torch.load(checkpoint_path, map_location="cpu")
            model.load_state_dict(state_dict, strict=True)
        except Exception as exc:
            raise ExternalModelError(f"Failed to load local GigaPath tile encoder from {checkpoint_path}: {exc}") from exc

        transform = transforms.Compose(
            [
                transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ]
        )
        model.eval()
        model.to(device)
        self._model = model
        self._transform = transform
        self._device = device

    def _write_mock_features(self, patches: list[dict[str, Any]], save_path: Path) -> None:
        try:
            import numpy as np
        except ImportError as exc:
            raise ExternalModelError("numpy is required for mock GigaPath feature writing") from exc

        features = np.zeros((len(patches), 1536), dtype=np.float32)
        coords = np.zeros((len(patches), 2), dtype=np.int64)
        patch_ids = []
        for row, patch in enumerate(patches):
            patch_id = str(patch.get("patch_id", f"patch:{row:06d}"))
            patch_ids.append(patch_id)
            coords[row] = [int(patch["coords"][0]), int(patch["coords"][1])]
            digest = hashlib.sha1(patch_id.encode("utf-8")).digest()
            for col in range(features.shape[1]):
                features[row, col] = digest[col % len(digest)] / 255.0
        self._write_h5(save_path, features, coords, patch_ids, encoder="gigapath_mock")

    @staticmethod
    def _write_h5(save_path: Path, features, coords, patch_ids: list[str], encoder: str) -> None:
        try:
            import h5py
        except ImportError as exc:
            raise ExternalModelError("h5py is required to save GigaPath feature h5 files") from exc

        ensure_dir(save_path.parent)
        string_dtype = h5py.string_dtype(encoding="utf-8")
        with h5py.File(save_path, "w") as handle:
            feature_ds = handle.create_dataset("features", data=features)
            coord_ds = handle.create_dataset("coords", data=coords)
            handle.create_dataset("patch_ids", data=patch_ids, dtype=string_dtype)
            feature_ds.attrs["encoder"] = encoder
            feature_ds.attrs["embedding_dim"] = int(features.shape[1]) if len(features.shape) == 2 else 0
            coord_ds.attrs["coordinate_frame"] = "level0_top_left"
