"""Read TRIDENT patches on demand with the same reader, scale and resize rules."""
from __future__ import annotations

import json
import os
import sys
from collections import OrderedDict
from pathlib import Path
from uuid import uuid4


def direct_patch_records(wsi_path, coords_h5, output_dir, scale, trident_root):
    import h5py
    import numpy as np

    source = Path(wsi_path).resolve()
    stat = source.stat()
    with h5py.File(coords_h5, "r") as handle:
        dataset = handle["coords"]
        coords = dataset[:]
        attrs = dict(dataset.attrs)
    if coords.ndim != 2 or coords.shape[1] != 2 or not len(coords):
        raise ValueError(f"No valid TRIDENT coordinates: {coords_h5}")
    if not np.issubdtype(coords.dtype, np.integer):
        raise ValueError(f"TRIDENT coordinates must be integers: {coords_h5}")
    required = ("patch_size", "level0_magnification", "target_magnification")
    if any(key not in attrs for key in required):
        raise ValueError(f"Direct patches require TRIDENT scale metadata: {coords_h5}")
    size = int(attrs["patch_size"])
    source_mag, target_mag = float(attrs["level0_magnification"]), float(attrs["target_magnification"])
    if size <= 0 or any(not np.isfinite(v) or v <= 0 for v in (source_mag, target_mag)):
        raise ValueError(f"Invalid TRIDENT patch scale: {coords_h5}")
    if ("source_mpp" in attrs) != ("target_mpp" in attrs):
        raise ValueError(f"Incomplete TRIDENT physical scale metadata: {coords_h5}")
    mpp = target = None
    if "source_mpp" in attrs:
        mpp, target = float(attrs["source_mpp"]), float(attrs["target_mpp"])
        if any(not np.isfinite(v) or v <= 0 for v in (mpp, target)):
            raise ValueError(f"Invalid TRIDENT physical scale: {coords_h5}")
    # Match dump_patches/WSIPatcher: use MPP only when recorded in the H5.
    downsample = target / mpp if mpp is not None else (10 / target_mag) / (10 / source_mag)
    side = round(size * downsample)
    if side <= 0 or ("patch_size_level0" in attrs and float(attrs["patch_size_level0"]) != side):
        raise ValueError(f"Inconsistent TRIDENT patch scale: {coords_h5}")
    descriptor = {
        "backend": "trident_openslide", "wsi_path": str(source),
        "source_size": stat.st_size, "source_mtime_ns": stat.st_mtime_ns,
        "trident_root": str(Path(trident_root).resolve()),
        "patch_size": size, "source_mpp": mpp, "target_mpp": target,
        "source_mag": source_mag, "target_mag": target_mag,
        "overlap": int(attrs.get("overlap", 0)),
    }
    folder = Path(output_dir) / "patches" / scale
    folder.mkdir(parents=True, exist_ok=True)
    return [
        {"patch_id": f"{scale}:{i:06d}", "scale": scale,
         "coords": [int(x), int(y), int(x) + side, int(y) + side],
         "patch_path": str(folder / f"{i:06d}_x{x}_y{y}.png"),
         "image_source": dict(descriptor)}
        for i, (x, y) in enumerate(coords)
    ]


class DirectPatchReader:
    """Bounded, process-local OpenSlide handles, opened only after worker startup."""

    def __init__(self, max_readers=4):
        self.max_readers = max_readers
        self._readers = OrderedDict()
        self._pid = os.getpid()

    def read(self, patch):
        source = patch["image_source"]
        if source.get("backend") != "trident_openslide":
            raise ValueError(f"Unknown direct patch backend: {source.get('backend')}")
        if self._pid != os.getpid():
            raise RuntimeError("Direct patch readers must not be shared across processes")
        key = json.dumps(source, sort_keys=True)
        if key not in self._readers:
            stat = Path(source["wsi_path"]).stat()
            if (stat.st_size, stat.st_mtime_ns) != (source["source_size"], source["source_mtime_ns"]):
                raise ValueError(f"WSI changed after coordinate extraction: {source['wsi_path']}")
            if source["trident_root"] not in sys.path:
                sys.path.insert(0, source["trident_root"])
            from trident.wsi_objects.OpenSlideWSI import OpenSlideWSI

            wsi = OpenSlideWSI(source["wsi_path"], mpp=source["source_mpp"], lazy_init=False)
            try:
                patcher = wsi.create_patcher(
                    patch_size=source["patch_size"],
                    src_mag=source["source_mag"], dst_mag=source["target_mag"],
                    src_pixel_size=source["source_mpp"], dst_pixel_size=source["target_mpp"],
                    custom_coords=[], coords_only=False, overlap=source["overlap"], pil=True,
                )
            except BaseException:
                wsi.release()
                raise
            self._readers[key] = (wsi, patcher)
            while len(self._readers) > self.max_readers:
                _, (old, _) = self._readers.popitem(last=False)
                old.release()
        self._readers.move_to_end(key)
        _, patcher = self._readers[key]
        x, y, x2, y2 = map(int, patch["coords"])
        if x2 - x != patcher.patch_size_src or y2 - y != patcher.patch_size_src:
            raise ValueError("Patch bounds disagree with TRIDENT scale")
        image, _, _ = patcher.get_tile_xy(x, y)
        return image

    def close(self):
        readers, self._readers = self._readers, OrderedDict()
        for wsi, _ in readers.values():
            wsi.release()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def ensure_patch_image(patch):
    """Materialize only a selected caption ROI, leaving the retrieval pool virtual."""
    path = Path(patch["patch_path"])
    if not patch.get("image_source"):
        return str(path)
    # Extraction clears this case-local scale directory before creating descriptors.
    if path.is_file():
        return str(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with DirectPatchReader() as reader:
            image = reader.read(patch)
            try:
                image.save(temporary, format="PNG", compress_level=1)
            finally:
                image.close()
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return str(path)
