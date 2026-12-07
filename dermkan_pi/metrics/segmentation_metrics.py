"""Evaluation metrics: Dice, IoU, Sensitivity, Specificity, Boundary F1, HD95, ASSD, ECE, Brier."""

from __future__ import annotations

from typing import Dict

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt
from sklearn.metrics import roc_auc_score


def _extract_surface(mask: np.ndarray) -> np.ndarray:
    mask_b = mask.astype(bool)
    if not mask_b.any():
        return mask_b
    eroded = binary_erosion(mask_b, iterations=1, border_value=0)
    return mask_b ^ eroded


def compute_surface_metrics(
    pred_bin: np.ndarray, gt_bin: np.ndarray, boundary_tol: int = 2
) -> Dict[str, float]:
    """Computes Boundary F-score, HD95, and ASSD on 2D binary masks."""
    pred_s = _extract_surface(pred_bin)
    gt_s = _extract_surface(gt_bin)

    if not pred_s.any() and not gt_s.any():
        return {"boundary_f1": 1.0, "hd95": 0.0, "assd": 0.0}
    if not pred_s.any() or not gt_s.any():
        h, w = pred_bin.shape
        diag = float(np.hypot(h, w))
        return {"boundary_f1": 0.0, "hd95": diag, "assd": diag}

    dt_gt = distance_transform_edt(~gt_s)
    dt_pred = distance_transform_edt(~pred_s)

    d_pred_to_gt = dt_gt[pred_s]
    d_gt_to_pred = dt_pred[gt_s]

    all_dists = np.concatenate([d_pred_to_gt, d_gt_to_pred])
    hd95 = float(np.percentile(all_dists, 95))
    assd = float(0.5 * (d_pred_to_gt.mean() + d_gt_to_pred.mean()))

    prec = float((d_pred_to_gt <= boundary_tol).mean())
    rec = float((d_gt_to_pred <= boundary_tol).mean())
    bf1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    return {"boundary_f1": bf1, "hd95": hd95, "assd": assd}


def compute_calibration_metrics(
    probs: np.ndarray, targets: np.ndarray, n_bins: int = 10
) -> Dict[str, float]:
    """Computes Expected Calibration Error (ECE) and Brier score."""
    p = probs.reshape(-1)
    y = targets.reshape(-1)
    brier = float(np.mean((p - y) ** 2))

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(p)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        in_bin = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        if np.any(in_bin):
            acc = float(np.mean(y[in_bin]))
            conf = float(np.mean(p[in_bin]))
            ece += (np.sum(in_bin) / n) * abs(acc - conf)
    return {"ece": float(ece), "brier": brier}


def compute_uncertainty_metrics(
    unc_probs: np.ndarray, mask_probs: np.ndarray, targets: np.ndarray
) -> Dict[str, float]:
    """Evaluates predicted spatial uncertainty against pixel-wise segmentation errors."""
    if unc_probs.ndim == 4:
        unc_probs = unc_probs[:, 0]
    if mask_probs.ndim == 4:
        mask_probs = mask_probs[:, 0]
    if targets.ndim == 4:
        targets = targets[:, 0]

    u = unc_probs.reshape(-1)
    err_cont = np.abs(mask_probs.reshape(-1) - targets.reshape(-1))
    err_bin = ((mask_probs.reshape(-1) >= 0.5) != (targets.reshape(-1) >= 0.5)).astype(np.int32)

    u_c = u - u.mean()
    e_c = err_cont - err_cont.mean()
    denom = float(np.sqrt((u_c**2).sum() * (e_c**2).sum()))
    pearson = float((u_c * e_c).sum() / denom) if denom > 1e-12 else 0.0

    auroc = (
        float(roc_auc_score(err_bin, u))
        if err_bin.min() != err_bin.max()
        else 0.5
    )
    return {"unc_pearson": pearson, "unc_auroc": auroc}


def compute_batch_metrics(
    probs: np.ndarray,
    targets: np.ndarray,
    threshold: float = 0.5,
    include_surface: bool = True,
    return_per_image: bool = False,
) -> Dict[str, float] | tuple[Dict[str, float], list[Dict[str, float]]]:
    """Computes segmentation metrics for a batch (B, 1, H, W) or (B, H, W)."""
    if probs.ndim == 4:
        probs = probs[:, 0]
    if targets.ndim == 4:
        targets = targets[:, 0]

    eps = 1e-6
    preds = (probs >= threshold).astype(np.float32)
    gts = (targets >= 0.5).astype(np.float32)

    dices, ious, senss, specs = [], [], [], []
    bf1s, hd95s, assds = [], [], []
    per_image = []

    for i in range(preds.shape[0]):
        p = preds[i]
        g = gts[i]
        tp = float((p * g).sum())
        fp = float((p * (1.0 - g)).sum())
        fn = float(((1.0 - p) * g).sum())
        tn = float(((1.0 - p) * (1.0 - g)).sum())

        dice = (2.0 * tp + eps) / (2.0 * tp + fp + fn + eps)
        iou = (tp + eps) / (tp + fp + fn + eps)
        sens = (tp + eps) / (tp + fn + eps)
        spec = (tn + eps) / (tn + fp + eps)

        dices.append(dice)
        ious.append(iou)
        senss.append(sens)
        specs.append(spec)
        item = {"dice": dice, "iou": iou, "sensitivity": sens, "specificity": spec}
        if include_surface:
            surf = compute_surface_metrics(p, g)
            bf1s.append(surf["boundary_f1"])
            hd95s.append(surf["hd95"])
            assds.append(surf["assd"])
            item.update(surf)
        per_image.append(item)

    out: Dict[str, float] = {
        "dice": float(np.mean(dices)),
        "iou": float(np.mean(ious)),
        "sensitivity": float(np.mean(senss)),
        "specificity": float(np.mean(specs)),
    }
    if include_surface:
        calib = compute_calibration_metrics(probs, gts)
        out.update(
            {
                "boundary_f1": float(np.mean(bf1s)),
                "hd95": float(np.mean(hd95s)),
                "assd": float(np.mean(assds)),
                "ece": calib["ece"],
                "brier": calib["brier"],
            }
        )
    if return_per_image:
        return out, per_image
    return out
