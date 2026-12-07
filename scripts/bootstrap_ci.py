"""Paired bootstrap confidence interval and p-value comparison over per-image metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def paired_bootstrap(
    a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 42
) -> dict[str, float]:
    """Computes paired bootstrap mean difference (a - b), 95% CI, and two-sided p-value."""
    rng = np.random.default_rng(seed)
    diff = a - b
    n = len(diff)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diff[idx].mean(axis=1)
    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])
    # Two-sided p-value for H0: mean(a - b) == 0
    p_val = float(2.0 * min((boot_means <= 0).mean(), (boot_means >= 0).mean()))
    return {
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "mean_diff": float(diff.mean()),
        "ci95_low": float(ci_low),
        "ci95_high": float(ci_high),
        "p_value": min(1.0, p_val),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Paired bootstrap CI between two models")
    parser.add_argument("--model-a", type=str, required=True, help="Per-image JSON for Model A")
    parser.add_argument("--model-b", type=str, required=True, help="Per-image JSON for Model B")
    parser.add_argument("--metric", type=str, default="dice", choices=["dice", "iou", "hd95", "boundary_f1"])
    parser.add_argument("--n-boot", type=int, default=10000)
    args = parser.parse_args()

    data_a = json.loads(Path(args.model_a).read_text(encoding="utf-8"))
    data_b = json.loads(Path(args.model_b).read_text(encoding="utf-8"))
    vals_a = np.array([x[args.metric] for x in data_a], dtype=np.float64)
    vals_b = np.array([x[args.metric] for x in data_b], dtype=np.float64)
    res = paired_bootstrap(vals_a, vals_b, n_boot=args.n_boot)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
