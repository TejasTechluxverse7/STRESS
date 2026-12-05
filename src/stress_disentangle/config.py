"""Configuration loading, path resolution, and deterministic seed pinning."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML experiment configuration with resolved project-relative paths."""
    if config_path is None:
        config_path = PROJECT_ROOT / "configs" / "default.yaml"
    else:
        config_path = Path(config_path)
        if not config_path.is_absolute():
            config_path = PROJECT_ROOT / config_path

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    paths = cfg.get("paths", {})
    resolved_paths: dict[str, str] = {}
    for k, v in paths.items():
        p = Path(v)
        if not p.is_absolute():
            p = PROJECT_ROOT / p
        resolved_paths[k] = str(p)
    cfg["paths"] = resolved_paths
    cfg["project_root"] = str(PROJECT_ROOT)
    return cfg


def load_ablation_configs(ablation_path: str | Path | None = None) -> dict[str, Any]:
    """Load ablation experiment definitions."""
    if ablation_path is None:
        ablation_path = PROJECT_ROOT / "configs" / "ablation_configs.yaml"
    with open(ablation_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)["ablations"]


def set_global_seed(seed: int = 42, deterministic: bool = True) -> None:
    """Pin all random number generators for exact reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:
            pass


def resolve_device(device_cfg: str = "auto") -> torch.device:
    """Resolve PyTorch compute device."""
    if device_cfg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_cfg)
