"""
config.py — read hyperparameters from YAML files (never hard-code them).

load_config("m1_lstm") reads config/base.yaml, then config/m1_lstm.yaml,
and merges them. If a key is in both files, the model file wins.
It also turns "auto" values (device, num_workers) into real values.
"""
import copy
import platform
from pathlib import Path

import yaml

from src.utils.paths import PROJECT_ROOT

CONFIG_DIR: Path = PROJECT_ROOT / "config"


def _deep_merge(base: dict, override: dict) -> dict:
    """Merge two nested dicts. Values in `override` replace those in `base`;
    nested dicts are merged key by key instead of being replaced whole."""
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def _read_yaml(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}   # empty file -> empty dict


def _resolve_auto(cfg: dict) -> dict:
    """Replace 'auto' settings with concrete values for this machine."""
    if cfg.get("device") == "auto":
        import torch  # imported here so config can be read without torch installed
        cfg["device"] = "cuda" if torch.cuda.is_available() else "cpu"
    if cfg.get("num_workers") == "auto":
        cfg["num_workers"] = 0 if platform.system() == "Windows" else 2
    return cfg


def load_config(model_name: str | None = None) -> dict:
    """Return base config merged with config/<model_name>.yaml (if given)."""
    cfg = _read_yaml(CONFIG_DIR / "base.yaml")
    if model_name is not None:
        cfg = _deep_merge(cfg, _read_yaml(CONFIG_DIR / f"{model_name}.yaml"))
    return _resolve_auto(cfg)
