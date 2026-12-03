"""Encode direct 20x crops with two encoders using one bounded image stream."""
from __future__ import annotations

from pathology_agent.patch_image_loader import build_patch_image_loader


class DualPatchTransform:
    def __init__(self, gigapath_transform, clip_transform):
        self.gigapath_transform = gigapath_transform
        self.clip_transform = clip_transform

    def __call__(self, image):
        # Independent copies also protect against transforms that modify their input.
        with image.copy() as first, image.copy() as second:
            return self.gigapath_transform(first), self.clip_transform(second)


def encode_shared_20x(gigapath, pathoclip, patches, save_path):
    import numpy as np
    import torch

    loader = None
    try:
        load_oom = False
        try:
            gigapath._ensure_loaded()
            pathoclip._ensure_loaded()
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower():
                raise
            load_oom = True
        if load_oom:
            # On devices unable to hold both models, retain the previous sequential path.
            gigapath.release()
            pathoclip.release()
            gigapath.logger.warning("Shared encoder model loading exceeded memory; using separate encoding")
            gigapath._write_real_features(patches, save_path, "20x")
            return

        batch_size = max(1, int(gigapath.gigapath_config.get("batch_size", 64)))
        clip_batch_size = max(1, int(pathoclip.clip_config.get("embedding_batch_size", 64)))
        workers = max(0, int(gigapath.gigapath_config.get("num_workers", 0)))
        giga_pin = bool(gigapath.gigapath_config.get("pin_memory", True)) and str(gigapath._device).startswith("cuda")
        clip_pin = bool(pathoclip.clip_config.get("pin_memory", True)) and str(pathoclip._device).startswith("cuda")
        loader = build_patch_image_loader(
            patches, DualPatchTransform(gigapath._transform, pathoclip._preprocess),
            batch_size=batch_size, num_workers=workers, pin_memory=giga_pin or clip_pin,
            prefetch_factor=max(1, int(gigapath.gigapath_config.get("prefetch_factor", 2))),
        )
        gigapath.logger.info("Shared 20x encoding patches=%s GigaPath_batch=%s PathoCLIP_batch=%s loader_workers=%s",
                            len(patches), batch_size, clip_batch_size, workers)
        features, embeddings = [], []
        seen = 0
        pending_clip = None
        with torch.inference_mode():
            for batch_index, ((giga_images, clip_images), indices) in enumerate(loader, start=1):
                if indices.tolist() != list(range(seen, seen + len(indices))):
                    raise ValueError("Shared encoder loader changed patch order")
                features.append(gigapath._encode_image_batch(giga_images, non_blocking=giga_pin))
                pending_clip = clip_images if pending_clip is None else torch.cat((pending_clip, clip_images))
                while len(pending_clip) >= clip_batch_size:
                    embeddings.append(pathoclip._encode_image_batch(pending_clip[:clip_batch_size], non_blocking=clip_pin))
                    pending_clip = pending_clip[clip_batch_size:]
                # Keep only a bounded partial batch, not a view retaining a full batch.
                pending_clip = pending_clip.clone() if len(pending_clip) else None
                seen += len(indices)
                if batch_index == 1 or batch_index % 50 == 0 or seen == len(patches):
                    gigapath.logger.info("Shared 20x encoding progress encoded=%s/%s", seen, len(patches))
            if pending_clip is not None:
                embeddings.append(pathoclip._encode_image_batch(pending_clip, non_blocking=clip_pin))
        if seen != len(patches):
            raise ValueError("Shared encoder did not process all patches")
        gigapath._write_h5(
            save_path, np.concatenate(features),
            np.asarray([[int(p["coords"][0]), int(p["coords"][1])] for p in patches], dtype=np.int64),
            [str(p.get("patch_id", f"20x:{i:06d}")) for i, p in enumerate(patches)], encoder="gigapath",
        )
        pathoclip.stage_patch_embeddings(patches, "20x", torch.cat(embeddings).contiguous())
        gigapath.logger.info("Shared 20x encoding complete patches=%s; both encoder features ready", seen)
    finally:
        if loader is not None:
            loader.dataset.close()
        # Leave only CPU embeddings before ST prediction or ROI captioning.
        gigapath.release()
        pathoclip.release()
