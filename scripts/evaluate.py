"""Evaluation script for in-domain test split or external datasets (e.g., PH2 / ISIC 2016/2017)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch.utils.data import DataLoader

from dermkan_pi.data import (
    ISICDataset,
    ImageFormationPerturbation,
    create_patient_aware_splits,
    discover_image_mask_pairs,
)
from dermkan_pi.metrics import compute_batch_metrics, compute_uncertainty_metrics
from dermkan_pi.models import BaselineUNet, DermKANPI
from dermkan_pi.utils import set_seed


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate DermKAN-PI checkpoint")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--data-root", type=str, required=True)
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["test", "all"],
        help="Use 'test' for in-domain held-out split, 'all' for external dataset.",
    )
    parser.add_argument(
        "--perturbed",
        action="store_true",
        help="Apply simulated image-formation perturbations T(X) to test images for robustness evaluation.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-json", type=str, default=None)
    parser.add_argument("--per-image-json", type=str, default=None)
    args = parser.parse_args()

    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device)
    cfg = ckpt["config"]
    m = cfg["model"]

    if m.get("arch", "dermkan_pi") == "unet":
        model = BaselineUNet(
            in_channels=m["in_channels"],
            base_channels=m["base_channels"],
        ).to(device)
    else:
        model = DermKANPI(
            in_channels=m["in_channels"],
            base_channels=m["base_channels"],
            nuisance_dim=m["nuisance_dim"],
            kan_grid_size=m["kan_grid_size"],
            kan_spline_order=m["kan_spline_order"],
            mamba_d_state=m["mamba_d_state"],
            mamba_expand=m["mamba_expand"],
            use_kan=m["use_kan"],
            use_mamba=m["use_mamba"],
            use_physics_consistency=m["use_physics_consistency"],
            use_boundary_refinement=m["use_boundary_refinement"],
            use_uncertainty=m["use_uncertainty"],
        ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    pairs = discover_image_mask_pairs(args.data_root)
    if args.split == "test":
        _, _, eval_pairs = create_patient_aware_splits(
            pairs,
            val_split=cfg["data"]["val_split"],
            test_split=cfg["data"]["test_split"],
            seed=cfg["seed"],
        )
    else:
        eval_pairs = pairs

    ds = ISICDataset(
        eval_pairs,
        image_size=cfg["data"]["image_size"],
        is_train=False,
        use_appearance_norm=cfg["data"]["use_appearance_norm"],
        hair_suppression=cfg["data"]["hair_suppression"],
    )
    loader = DataLoader(
        ds,
        batch_size=max(32, cfg["data"]["batch_size"]),
        shuffle=False,
        num_workers=2,
        pin_memory=device.type == "cuda",
    )

    pert = ImageFormationPerturbation(prob=1.0) if args.perturbed else None
    all_probs, all_masks, all_uncs = [], [], []
    use_amp = device.type == "cuda"
    for batch in loader:
        imgs = batch["image"]
        if pert is not None:
            imgs = torch.stack([pert(img)[0] for img in imgs], dim=0)
        with torch.amp.autocast("cuda", enabled=use_amp):
            out = model(imgs.to(device, non_blocking=True))
        all_probs.append(torch.sigmoid(out["mask_logits"]).float().cpu().numpy())
        all_masks.append(batch["mask"].numpy())
        if "uncertainty_logits" in out:
            all_uncs.append(torch.sigmoid(out["uncertainty_logits"]).float().cpu().numpy())

    probs_np = np.concatenate(all_probs, axis=0)
    masks_np = np.concatenate(all_masks, axis=0)
    metrics, per_image = compute_batch_metrics(
        probs_np, masks_np, return_per_image=True
    )
    if all_uncs:
        uncs_np = np.concatenate(all_uncs, axis=0)
        metrics.update(compute_uncertainty_metrics(uncs_np, probs_np, masks_np))

    print(json.dumps(metrics, indent=2))
    if args.output_json:
        out_p = Path(args.output_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    if args.per_image_json:
        pi_p = Path(args.per_image_json)
        pi_p.parent.mkdir(parents=True, exist_ok=True)
        pi_p.write_text(json.dumps(per_image, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
