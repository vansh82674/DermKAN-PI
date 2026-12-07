"""Training script for DermKAN-PI (supports full model & all ablation configs)."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from dermkan_pi.data import (
    ISICDataset,
    create_patient_aware_splits,
    discover_image_mask_pairs,
    download_isic2018,
)
from dermkan_pi.losses import DermKANPILoss
from dermkan_pi.metrics import compute_batch_metrics
from dermkan_pi.models import BaselineUNet, DermKANPI
from dermkan_pi.utils import load_config, save_checkpoint, set_seed


def build_model_from_cfg(cfg: dict) -> torch.nn.Module:
    m = cfg["model"]
    if m.get("arch", "dermkan_pi") == "unet":
        return BaselineUNet(
            in_channels=m["in_channels"],
            base_channels=m["base_channels"],
        )
    return DermKANPI(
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
    )


@torch.no_grad()
def evaluate_loader(
    model: DermKANPI, loader: DataLoader, device: torch.device
) -> dict[str, float]:
    model.eval()
    all_probs, all_masks = [], []
    for batch in loader:
        imgs = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].numpy()
        out = model(imgs)
        probs = torch.sigmoid(out["mask_logits"]).cpu().numpy()
        all_probs.append(probs)
        all_masks.append(masks)
    probs_np = np.concatenate(all_probs, axis=0)
    masks_np = np.concatenate(all_masks, axis=0)
    return compute_batch_metrics(probs_np, masks_np, include_surface=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train DermKAN-PI")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--override", type=str, default=None)
    parser.add_argument("--data-root", type=str, default=None)
    parser.add_argument("--save-dir", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--metadata-csv", type=str, default=None)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config, args.override)
    if args.data_root:
        cfg["data"]["data_root"] = args.data_root
    if args.save_dir:
        cfg["training"]["save_dir"] = args.save_dir
    if args.epochs is not None:
        cfg["training"]["epochs"] = args.epochs
    if args.batch_size is not None:
        cfg["data"]["batch_size"] = args.batch_size

    set_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Experiment: {cfg['experiment_name']} | Device: {device}")

    data_root = Path(cfg["data"]["data_root"])
    if args.download:
        download_isic2018(data_root, include_val=True)

    pairs = discover_image_mask_pairs(data_root)
    meta_csv = args.metadata_csv or next(
        (str(p) for p in [data_root / "metadata.csv", data_root / "ISIC2018_Task3_Training_GroundTruth.csv"] if p.is_file()),
        None,
    )
    train_pairs, val_pairs, test_pairs = create_patient_aware_splits(
        pairs,
        val_split=cfg["data"]["val_split"],
        test_split=cfg["data"]["test_split"],
        seed=cfg["seed"],
        metadata_csv=meta_csv,
    )
    print(
        f"Patient-aware splits -> Train: {len(train_pairs)}, "
        f"Val: {len(val_pairs)}, Test: {len(test_pairs)}"
    )

    train_ds = ISICDataset(
        train_pairs,
        image_size=cfg["data"]["image_size"],
        is_train=True,
        use_appearance_norm=cfg["data"]["use_appearance_norm"],
        hair_suppression=cfg["data"]["hair_suppression"],
        perturbation_cfg=cfg["perturbations"],
    )
    val_ds = ISICDataset(
        val_pairs,
        image_size=cfg["data"]["image_size"],
        is_train=False,
        use_appearance_norm=cfg["data"]["use_appearance_norm"],
        hair_suppression=cfg["data"]["hair_suppression"],
    )

    nw = cfg["data"]["num_workers"]
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg["data"]["batch_size"],
        shuffle=True,
        num_workers=nw,
        pin_memory=device.type == "cuda",
        persistent_workers=nw > 0,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=max(16, cfg["data"]["batch_size"]),
        shuffle=False,
        num_workers=nw,
        pin_memory=device.type == "cuda",
        persistent_workers=nw > 0,
    )

    model = build_model_from_cfg(cfg).to(device)
    lcfg = cfg["loss"]
    criterion = DermKANPILoss(
        lambda_boundary=lcfg["lambda_boundary"],
        lambda_consistency=lcfg["lambda_consistency"],
        lambda_invariance=lcfg["lambda_invariance"],
        lambda_reg=lcfg["lambda_reg"],
        use_physics_loss=lcfg["use_physics_loss"],
        use_consistency_loss=lcfg["use_consistency_loss"],
    )

    tcfg = cfg["training"]
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=tcfg["lr"], weight_decay=tcfg["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, tcfg["epochs"])
    )
    use_amp = bool(tcfg["amp"] and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    save_dir = Path(tcfg["save_dir"])
    save_dir.mkdir(parents=True, exist_ok=True)
    log_path = save_dir / "history.csv"

    best_dice = -1.0
    for epoch in range(1, tcfg["epochs"] + 1):
        model.train()
        running_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{tcfg['epochs']}", leave=False)
        for batch in pbar:
            imgs = batch["image"].to(device, non_blocking=True)
            imgs_pert = batch["image_pert"].to(device, non_blocking=True)
            masks = batch["mask"].to(device, non_blocking=True)
            valid_mask = batch["valid_mask"].to(device, non_blocking=True)
            nuisance_target = batch["nuisance_target"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                paired_out = model.forward_paired(imgs, imgs_pert)
                loss, breakdown = criterion(
                    paired_out, masks, valid_mask=valid_mask, nuisance_target=nuisance_target
                )

            scaler.scale(loss).backward()
            if tcfg["grad_clip"] > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg["grad_clip"])
            scaler.step(optimizer)
            scaler.update()

            running_loss += breakdown["total"]
            pbar.set_postfix(loss=f"{breakdown['total']:.4f}")

        scheduler.step()
        avg_loss = running_loss / max(1, len(train_loader))
        val_metrics = evaluate_loader(model, val_loader, device)

        print(
            f"Epoch {epoch:03d} | Train Loss: {avg_loss:.4f} | "
            f"Val Dice: {val_metrics['dice']:.4f} | Val IoU: {val_metrics['iou']:.4f}"
        )

        row = {"epoch": epoch, "train_loss": avg_loss, **val_metrics}
        write_header = not log_path.exists()
        with open(log_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if write_header:
                writer.writeheader()
            writer.writerow(row)

        if val_metrics["dice"] > best_dice:
            best_dice = val_metrics["dice"]
            save_checkpoint(
                save_dir / "best_model.pth", model, optimizer, epoch, best_dice, cfg
            )
        save_checkpoint(
            save_dir / "last_model.pth", model, optimizer, epoch, best_dice, cfg
        )


if __name__ == "__main__":
    main()
