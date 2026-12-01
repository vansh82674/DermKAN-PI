"""Automated runner for all 6 DermKAN-PI ablation configurations."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ABLATIONS = [
    ("Full model (proposed)", None),
    ("w/o KAN module", "configs/ablations/wo_kan.yaml"),
    ("w/o Mamba module", "configs/ablations/wo_mamba.yaml"),
    ("w/o physics-informed loss", "configs/ablations/wo_physics_loss.yaml"),
    ("w/o consistency loss", "configs/ablations/wo_consistency_loss.yaml"),
    ("w/o boundary refinement", "configs/ablations/wo_boundary_refinement.yaml"),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run all 6 DermKAN-PI ablations")
    parser.add_argument("--data-root", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    for name, override in ABLATIONS:
        print(f"\n=== Running Ablation: {name} ===")
        cmd = [
            sys.executable,
            "scripts/train.py",
            "--config",
            "configs/default.yaml",
            "--data-root",
            args.data_root,
            "--epochs",
            str(args.epochs),
            "--batch-size",
            str(args.batch_size),
        ]
        if override:
            cmd.extend(["--override", override])
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
