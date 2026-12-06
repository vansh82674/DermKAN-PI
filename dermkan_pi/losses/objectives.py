"""5-Term Training Objective for DermKAN-PI."""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def extract_boundary_from_mask(mask: torch.Tensor, kernel_size: int = 3) -> torch.Tensor:
    """Extracts binary contour map from ground-truth mask using morphological gradient."""
    pad = kernel_size // 2
    dilated = F.max_pool2d(mask, kernel_size=kernel_size, stride=1, padding=pad)
    eroded = -F.max_pool2d(-mask, kernel_size=kernel_size, stride=1, padding=pad)
    return (dilated - eroded).clamp(0.0, 1.0)


class SoftDiceBCELoss(nn.Module):
    """Combined Soft Dice + Binary Cross-Entropy loss (L_Dice+BCE)."""

    def __init__(self, smooth: float = 1e-5) -> None:
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, target)
        probs = torch.sigmoid(logits)
        inter = (probs * target).sum(dim=(2, 3))
        union = probs.sum(dim=(2, 3)) + target.sum(dim=(2, 3))
        dice_loss = 1.0 - ((2.0 * inter + self.smooth) / (union + self.smooth)).mean()
        return 0.5 * bce + 0.5 * dice_loss


class DermKANPILoss(nn.Module):
    """Full DermKAN-PI Training Objective:
    L = L_Dice+BCE + lambda_b * L_boundary + lambda_c * L_consistency
        + lambda_a * L_appearance-invariance + lambda_r * L_regularization
    """

    def __init__(
        self,
        lambda_boundary: float = 0.5,
        lambda_consistency: float = 0.3,
        lambda_invariance: float = 0.2,
        lambda_reg: float = 0.05,
        use_physics_loss: bool = True,
        use_consistency_loss: bool = True,
    ) -> None:
        super().__init__()
        self.lambda_boundary = lambda_boundary
        self.lambda_consistency = lambda_consistency
        self.lambda_invariance = lambda_invariance
        self.lambda_reg = lambda_reg
        self.use_physics_loss = use_physics_loss
        self.use_consistency_loss = use_consistency_loss
        self.dice_bce = SoftDiceBCELoss()

    def _boundary_loss(
        self, boundary_logits: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        gt_boundary = extract_boundary_from_mask(mask)
        return self.dice_bce(boundary_logits, gt_boundary)

    def _consistency_loss(
        self,
        logits_orig: torch.Tensor,
        logits_pert: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        p_orig = torch.sigmoid(logits_orig)
        p_pert = torch.sigmoid(logits_pert)
        diff2 = (p_orig - p_pert).pow(2)
        if valid_mask is not None:
            return (diff2 * valid_mask).sum() / valid_mask.sum().clamp(min=1.0)
        return diff2.mean()

    def _appearance_invariance_loss(
        self,
        f_inv_orig: torch.Tensor,
        f_inv_pert: torch.Tensor,
        nuisance_attrs_pert: Optional[torch.Tensor] = None,
        nuisance_target: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # Cosine + L2 alignment on lesion-preserving invariant features
        f1 = F.normalize(f_inv_orig.flatten(2), dim=1)
        f2 = F.normalize(f_inv_pert.flatten(2), dim=1)
        cos_loss = (1.0 - (f1 * f2).sum(dim=1)).mean()
        l2_loss = F.mse_loss(f_inv_orig, f_inv_pert)
        loss = cos_loss + 0.1 * l2_loss

        if nuisance_attrs_pert is not None and nuisance_target is not None:
            loss = loss + 0.5 * F.mse_loss(nuisance_attrs_pert, nuisance_target)
        return loss

    def _regularization_loss(self, logits: torch.Tensor) -> torch.Tensor:
        # Smoothness / Total Variation prior (gentle to avoid over-smoothing)
        probs = torch.sigmoid(logits)
        tv_h = (probs[:, :, 1:, :] - probs[:, :, :-1, :]).abs().mean()
        tv_w = (probs[:, :, :, 1:] - probs[:, :, :, :-1]).abs().mean()
        return tv_h + tv_w

    def forward(
        self,
        paired_outputs: Dict[str, Dict[str, torch.Tensor]],
        mask: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
        nuisance_target: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Dict[str, float]]:
        out_orig = paired_outputs["orig"]
        out_pert = paired_outputs["pert"]

        l_seg = self.dice_bce(out_orig["mask_logits"], mask)
        l_seg_pert = self.dice_bce(out_pert["mask_logits"], mask)
        l_dice_bce = 0.5 * (l_seg + l_seg_pert)

        l_boundary = (
            0.5
            * (
                self._boundary_loss(out_orig["boundary_logits"], mask)
                + self._boundary_loss(out_pert["boundary_logits"], mask)
            )
            if self.lambda_boundary > 0
            else torch.zeros_like(l_dice_bce)
        )

        if self.use_consistency_loss and self.lambda_consistency > 0:
            l_consistency = self._consistency_loss(
                out_orig["mask_logits"], out_pert["mask_logits"], valid_mask
            )
        else:
            l_consistency = torch.zeros_like(l_dice_bce)

        if self.use_physics_loss and self.lambda_invariance > 0:
            l_invariance = self._appearance_invariance_loss(
                out_orig["invariant_feat"],
                out_pert["invariant_feat"],
                out_pert.get("nuisance_attrs"),
                nuisance_target,
            )
        else:
            l_invariance = torch.zeros_like(l_dice_bce)

        l_reg = (
            0.5
            * (
                self._regularization_loss(out_orig["mask_logits"])
                + self._regularization_loss(out_pert["mask_logits"])
            )
            if self.lambda_reg > 0
            else torch.zeros_like(l_dice_bce)
        )

        # Supervise optional uncertainty head against detached segmentation error |p - y|
        l_unc = torch.zeros_like(l_dice_bce)
        if "uncertainty_logits" in out_orig:
            with torch.no_grad():
                err_orig = (torch.sigmoid(out_orig["mask_logits"]) - mask).abs().clamp(0.0, 1.0)
            l_unc = F.binary_cross_entropy_with_logits(
                out_orig["uncertainty_logits"], err_orig
            )

        total = (
            l_dice_bce
            + self.lambda_boundary * l_boundary
            + self.lambda_consistency * l_consistency
            + self.lambda_invariance * l_invariance
            + self.lambda_reg * l_reg
            + 0.1 * l_unc
        )

        breakdown = {
            "total": float(total.item()),
            "dice_bce": float(l_dice_bce.item()),
            "boundary": float(l_boundary.item()),
            "consistency": float(l_consistency.item()),
            "invariance": float(l_invariance.item()),
            "reg": float(l_reg.item()),
            "uncertainty": float(l_unc.item()),
        }
        return total, breakdown
