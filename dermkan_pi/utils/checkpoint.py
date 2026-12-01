"""Config merging, reproducibility seeding, and checkpoint helpers."""

from __future__ import annotations

import copy
import random
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
import yaml


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def deep_update(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = v
    return out


def load_config(
    default_path: str | Path, override_path: str | Path | None = None
) -> Dict[str, Any]:
    with open(default_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if override_path is not None:
        with open(override_path, "r", encoding="utf-8") as f:
            ov = yaml.safe_load(f) or {}
        cfg = deep_update(cfg, ov)
    return cfg


def save_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    best_dice: float,
    cfg: Dict[str, Any],
) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "best_dice": best_dice,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "config": cfg,
        },
        p,
    )
