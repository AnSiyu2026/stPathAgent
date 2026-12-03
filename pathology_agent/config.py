"""Configuration loading with portable paths and packaged prompt resources."""
from __future__ import annotations

import os
from pathlib import Path
import sys

from pathology_agent.io_utils import deep_update, load_yaml

CONFIG_DIR = Path(__file__).resolve().parent / "configs"
DEFAULT_CONFIG = CONFIG_DIR / "default.yaml"
PATH_FIELDS = {
    "trident": ("run_batch_script",),
    "gigapath": ("checkpoint_path",),
    "pathoclip": ("checkpoint_path",),
    "pathor1": ("checkpoint_path",),
    "stpath": ("model_weight_path", "gene_voc_path"),
    "signature_designer": ("cache_dir",),
    "experience_memory": ("memory_path",),
    "measured_expression": ("count_matrix", "spot_coordinates"),
}


def resolve_path(value, base: Path):
    if value is None or value == "":
        return value
    expanded = os.path.expandvars(os.path.expanduser(str(value)))
    if "$" in expanded:
        raise ValueError(f"Unresolved environment variable in configuration path: {value}")
    path = Path(expanded)
    return str((path if path.is_absolute() else base / path).resolve())


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict:
    path = Path(path).expanduser().resolve()
    config = load_yaml(path)
    base = Path.cwd() if path == DEFAULT_CONFIG else path.parent
    for key, value in config.get("paths", {}).items():
        config["paths"][key] = resolve_path(value, base)
    for section, fields in PATH_FIELDS.items():
        for key in fields:
            if key in config.get(section, {}):
                config[section][key] = resolve_path(config[section][key], base)
    for scale, value in config.get("stpath", {}).get("feature_h5_by_scale", {}).items():
        config["stpath"]["feature_h5_by_scale"][scale] = resolve_path(value, base)
    if "trident" in config and not config["trident"].get("python"):
        config["trident"]["python"] = sys.executable
    return config


def merge_configs(base: str | Path = DEFAULT_CONFIG, overlays=()) -> dict:
    config = load_config(base)
    for path in overlays:
        deep_update(config, load_config(path))
    config.setdefault("paths", {}).setdefault("config_dir", str(CONFIG_DIR))
    return config
