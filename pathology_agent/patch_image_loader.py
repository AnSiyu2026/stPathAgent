from __future__ import annotations

import os
from typing import Any, Callable

from pathology_agent.image_io import open_rgb_image
from pathology_agent.runtime import image_loader_worker_init


class PatchImageDataset:
    def __init__(self, patches: list[dict[str, Any]], transform: Callable[[Any], Any]):
        self.patches = patches
        self.transform = transform
        self._direct_reader = None

    def __len__(self) -> int:
        return len(self.patches)

    def __getitem__(self, index: int) -> tuple[Any, int]:
        patch = self.patches[index]
        if patch.get("image_source"):
            from pathology_agent.direct_patch import DirectPatchReader
            if self._direct_reader is None:
                self._direct_reader = DirectPatchReader()
            image = self._direct_reader.read(patch)
        else:
            patch_path = patch.get("patch_path")
            if not patch_path or not os.path.exists(patch_path):
                raise FileNotFoundError(f"Patch image does not exist: {patch_path}")
            image = open_rgb_image(patch_path)
        try:
            tensor = self.transform(image)
        finally:
            close = getattr(image, "close", None)
            if callable(close):
                close()
        return tensor, index

    def close(self):
        reader, self._direct_reader = self._direct_reader, None
        if reader is not None:
            reader.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            # Interpreter teardown can finalize OpenSlide before the dataset.
            pass


def build_patch_image_loader(
    patches: list[dict[str, Any]],
    transform: Callable[[Any], Any],
    *,
    batch_size: int,
    num_workers: int,
    pin_memory: bool,
    prefetch_factor: int = 2,
):
    try:
        from torch.utils.data import DataLoader
    except ImportError as exc:
        raise RuntimeError("torch is required for parallel patch image loading") from exc

    worker_count = max(0, int(num_workers))
    options: dict[str, Any] = {
        "dataset": PatchImageDataset(patches, transform),
        "batch_size": max(1, int(batch_size)),
        "shuffle": False,
        "num_workers": worker_count,
        "pin_memory": bool(pin_memory),
    }
    if worker_count > 0:
        options.update(
            {
                "persistent_workers": True,
                "prefetch_factor": max(1, int(prefetch_factor)),
                "worker_init_fn": image_loader_worker_init,
            }
        )
        if any(patch.get("image_source") for patch in patches):
            # OpenSlide handles and CUDA state must not be inherited by crop workers.
            options["multiprocessing_context"] = "spawn"
    return DataLoader(**options)

