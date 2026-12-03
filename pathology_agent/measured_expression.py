"""Measured array-ST input. No labels, tumor annotations or imputation are used."""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def read_spots(path):
    spots = pd.read_csv(path, index_col=0)
    if spots.empty or not spots.index.is_unique or not {"X", "Y"}.issubset(spots):
        raise ValueError("Empty, duplicate or malformed spot coordinates")
    grid = np.array([list(map(int, str(key).split("x"))) for key in spots.index])
    xy = spots[["X", "Y"]].to_numpy(dtype=float)
    if grid.shape != xy.shape or not np.isfinite(xy).all():
        raise ValueError("Invalid spot positions")
    return spots, grid


def infer_array_mpp(path, pitch_um=200.0):
    """Calibrate the native image from the published ST array lattice pitch."""
    spots, grid = read_spots(path)
    design = np.c_[grid, np.ones(len(grid))]
    if np.linalg.matrix_rank(design) != 3:
        raise ValueError("Spot grid cannot determine two-dimensional calibration")
    xy = spots[["X", "Y"]].to_numpy(dtype=float)
    transform = np.linalg.lstsq(design, xy, rcond=None)[0]
    pitch = np.linalg.norm(transform[:2], axis=1)
    residual = np.linalg.norm(design @ transform - xy, axis=1)
    cosine = abs(np.dot(transform[0], transform[1]) / np.prod(pitch))
    if pitch.min() <= 0 or pitch.max() / pitch.min() > 1.05 or cosine > 0.05:
        raise ValueError("Array calibration is strongly anisotropic or non-orthogonal")
    if np.quantile(residual, .95) > pitch.mean() * .35:
        raise ValueError("Spot coordinates do not fit the array lattice")
    mpp = float(pitch_um / pitch.mean())
    if not .1 <= mpp <= 2:
        raise ValueError(f"Implausible array-derived MPP: {mpp}")
    return {"mpp": mpp, "array_pitch_um": pitch_um, "spot_diameter_um": 100.0,
            "pitch_pixels": pitch.tolist(), "residual_p95_pixels": float(np.quantile(residual, .95)),
            "source": "ST-Net paper, doi:10.1038/s41551-020-0578-x; affine grid calibration",
            "interpretation": "derived spatial calibration, not scanner metadata"}


def input_identity(path):
    path = Path(path)
    return {"path": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def read_expression(count_path, spot_path, vocabulary_path):
    spots, grid = read_spots(spot_path)
    with gzip.open(count_path, "rt") if str(count_path).endswith(".gz") else open(count_path) as handle:
        header = next(csv.reader(handle, delimiter="\t"))[1:]
    ids = [gene.split(".")[0] for gene in header]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate/version-colliding expression gene IDs")
    counts = pd.read_csv(count_path, sep="\t", index_col=0, dtype={name: np.float32 for name in header})
    counts.columns = ids
    if not counts.index.is_unique or counts.empty:
        raise ValueError("Empty or duplicate expression spot IDs")
    matched = spots.index.isin(counts.index)
    missing_spots = spots.index[~matched].tolist()
    registered_count = len(spots)
    if matched.mean() < .95:
        raise ValueError("Fewer than 95% of registered spots match the expression matrix; check file pairing")
    spots, grid = spots.loc[matched], grid[matched]
    # Counts outside registered tissue positions are not used for ROI search.
    counts = counts.loc[spots.index]
    values = counts.to_numpy(dtype=np.float64)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Measured expression must contain finite nonnegative counts")
    totals = values.sum(axis=1)
    if (totals <= 0).any():
        raise ValueError("Registered ST spot has zero library size")
    vocabulary = json.loads(Path(vocabulary_path).read_text())
    column = {gene: index for index, gene in enumerate(ids)}
    symbols = {symbol: column[str(gene).split('.')[0]] for symbol, gene in vocabulary.items()
               if str(gene).split('.')[0] in column}
    if not symbols:
        raise ValueError("Measured expression and gene vocabulary have no overlap")
    # All measured genes contribute to library size, not just the designed signature.
    normalized = np.log1p(values * (10000.0 / totals[:, None])).astype(np.float32)
    return spots, grid, normalized, symbols, {
        "source": "measured", "normalization": "log1p(count / all_measured_gene_counts_per_spot * 10000)",
        "registered_spots": registered_count, "matched_measured_spots": len(spots),
        "registered_spots_without_counts": missing_spots,
        "measured_genes": len(ids), "available_gene_symbols": len(symbols),
        "capture_diameter_um": 100.0, "array_pitch_um": 200.0,
        "coverage": "registered ST spots only; no imputation outside measured positions",
        "summary_scope": "measured tissue spots, not all tissue pixels",
        "topology": "eight-neighbor array grid; absent spots break connections",
    }


class MeasuredExpression:
    def __init__(self, config):
        source = config["measured_expression"]
        self.spots, self.grid, self.values, self.symbols, self.provenance = read_expression(
            source["count_matrix"], source["spot_coordinates"], config["stpath"]["gene_voc_path"])
        self.mpp = float(source["mpp"])
        self.patch_size = int(config.get("patching", {}).get("patch_size", 256))

    def prepare_patches(self, image_path, output_dir):
        import openslide
        from PIL import Image
        patches = []
        side = round(self.patch_size * .5 / self.mpp)
        if side < 1:
            raise ValueError("Invalid measured-ST crop size")
        folder = Path(output_dir) / "patches/measured_st"
        folder.mkdir(parents=True, exist_ok=True)
        with openslide.open_slide(str(image_path)) as slide:
            width, height = slide.dimensions
            for index, (spot_id, row) in enumerate(self.spots.iterrows()):
                cx, cy = float(row.X), float(row.Y)
                if not 0 <= cx < width or not 0 <= cy < height:
                    raise ValueError("Measured spot lies outside H&E image")
                x, y = round(cx - side / 2), round(cy - side / 2)
                path = folder / f"spot_{index:05d}.png"
                rgba = slide.read_region((x, y), 0, (side, side))
                image = Image.new("RGB", rgba.size, "white")
                image.paste(rgba, mask=rgba.getchannel("A"))
                image.resize((self.patch_size, self.patch_size), Image.Resampling.LANCZOS).save(path)
                patches.append({"patch_id": f"measured_spot_{index:05d}", "patch_path": str(path),
                                "scale": "20x", "coords": [x, y, x + side, y + side],
                                "array_position": self.grid[index].tolist(), "spot_id": str(spot_id)})
        return {"20x": patches}

    def gene_maps(self, patches, signatures):
        genes = sorted({gene for spec in signatures.values() for gene in spec["genes"]})
        if not genes or set(genes) - set(self.symbols):
            raise ValueError("Designed signature contains genes absent from measured expression")
        return {patch["patch_id"]: {gene: float(self.values[index, self.symbols[gene]]) for gene in genes}
                for index, patch in enumerate(patches["20x"])}
