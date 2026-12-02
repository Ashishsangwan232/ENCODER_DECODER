"""
config.py — read hyperparameters from YAML files (never hard-code them).

load_config("m1_lstm") reads config/base.yaml, then config/m1_lstm.yaml,
and merges them. If a key is in both files, the model file wins.
It also turns "auto" values (device, num_workers) into real values.
"""
import copy
import os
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


def on_cloud_gpu_platform() -> bool:
    """True when running on Kaggle or Google Colab (they set these environment variables)."""
    return any(key in os.environ for key in ("KAGGLE_KERNEL_RUN_TYPE", "KAGGLE_URL_BASE", "COLAB_GPU", "COLAB_RELEASE_TAG"))


def check_training_allowed(cfg: dict, debug: bool) -> None:
    """Stop a FULL training run that is not on Kaggle/Colab.

    Project rule: all model training (M1–M4) happens on Kaggle, to protect the laptop GPU.
    Short debug runs (2,000-pair subset) may run locally, on CPU or GPU.
    Every training script calls this before it starts training."""
    if debug or on_cloud_gpu_platform() or cfg.get("allow_local_training", False):
        return
    raise SystemExit(
        "Full training is only allowed on Kaggle/Colab (allow_local_training: false in config/base.yaml).\n"
        "Run locally with --debug for a quick test, or run this on Kaggle."
    )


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
