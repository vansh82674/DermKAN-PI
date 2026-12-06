"""U-shaped Decoder with gated skip connections, boundary refinement, and uncertainty head."""

from __future__ import annotations

from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F


class GatedSkipConnection(nn.Module):
    """Attention-gated skip connection between encoder E_i and decoder D_i."""

    def __init__(self, skip_ch: int, gate_ch: int) -> None:
        super().__init__()
        inter_ch = max(16, skip_ch // 2)
        self.w_skip = nn.Conv2d(skip_ch, inter_ch, kernel_size=1, bias=False)
        self.w_gate = nn.Conv2d(gate_ch, inter_ch, kernel_size=1, bias=False)
        self.psi = nn.Sequential(
            nn.GELU(),
            nn.Conv2d(inter_ch, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, skip: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        if gate.shape[-2:] != skip.shape[-2:]:
            gate = F.interpolate(gate, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        attn = self.psi(self.w_skip(skip) + self.w_gate(gate))
        return skip * attn


class DecoderBlock(nn.Module):
    """Upsampling decoder block with gated skip connection."""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int) -> None:
        super().__init__()
        self.gated_skip = GatedSkipConnection(skip_ch, in_ch)
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch + skip_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x_up = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        skip_gated = self.gated_skip(skip, x_up)
        return self.conv(torch.cat([x_up, skip_gated], dim=1))


class BoundaryRefinementModule(nn.Module):
    """High-resolution boundary refinement predicting boundary map and refining lesion mask."""

    def __init__(self, in_ch: int) -> None:
        super().__init__()
        self.edge_branch = nn.Sequential(
            nn.Conv2d(in_ch, in_ch // 2, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(in_ch // 2),
            nn.GELU(),
            nn.Conv2d(in_ch // 2, in_ch // 2, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(in_ch // 2),
            nn.GELU(),
        )
        self.boundary_head = nn.Conv2d(in_ch // 2, 1, kernel_size=1)
        self.refine_conv = nn.Sequential(
            nn.Conv2d(in_ch + in_ch // 2 + 1, in_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(in_ch),
            nn.GELU(),
            nn.Conv2d(in_ch, 1, kernel_size=1),
        )

    def forward(
        self, feat: torch.Tensor, coarse_mask_logits: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        edge_feat = self.edge_branch(feat)
        boundary_logits = self.boundary_head(edge_feat)
        boundary_prob = torch.sigmoid(boundary_logits)
        refined_logits = coarse_mask_logits + self.refine_conv(
            torch.cat([feat, edge_feat, boundary_prob], dim=1)
        )
        return refined_logits, boundary_logits


class UShapedDecoder(nn.Module):
    """U-shaped decoder (D4 -> D1) with gated skips, boundary refinement & uncertainty head."""

    def __init__(
        self,
        enc_channels: List[int],
        use_boundary_refinement: bool = True,
        use_uncertainty: bool = True,
    ) -> None:
        super().__init__()
        c1, c2, c3, c4 = enc_channels
        self.use_boundary_refinement = use_boundary_refinement
        self.use_uncertainty = use_uncertainty

        # D4 operates at E4/bottleneck scale (c4), then D3->D2->D1
        self.d4 = DecoderBlock(c4, c4, c4)
        self.d3 = DecoderBlock(c4, c3, c3)
        self.d2 = DecoderBlock(c3, c2, c2)
        self.d1 = DecoderBlock(c2, c1, c1)

        # Upsample from 1/4 (E1) to full resolution (1/1)
        self.full_up = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(c1, c1, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.GELU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(c1, c1, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.GELU(),
        )
        self.coarse_head = nn.Conv2d(c1, 1, kernel_size=1)

        if self.use_boundary_refinement:
            self.boundary_refiner = BoundaryRefinementModule(c1)
        else:
            self.boundary_head_fallback = nn.Conv2d(c1, 1, kernel_size=1)

        if self.use_uncertainty:
            # Predicts pixel-wise aleatoric log-variance / uncertainty map
            self.uncertainty_head = nn.Sequential(
                nn.Conv2d(c1, c1 // 2, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(c1 // 2),
                nn.GELU(),
                nn.Conv2d(c1 // 2, 1, kernel_size=1),
            )

    def forward(
        self,
        bottleneck: torch.Tensor,
        enc_feats: List[torch.Tensor],
        target_size: tuple[int, int],
    ) -> Dict[str, torch.Tensor]:
        e1, e2, e3, e4 = enc_feats
        d4 = self.d4(bottleneck, e4)
        d3 = self.d3(d4, e3)
        d2 = self.d2(d3, e2)
        d1 = self.d1(d2, e1)

        high_res = self.full_up(d1)
        if high_res.shape[-2:] != target_size:
            high_res = F.interpolate(
                high_res, size=target_size, mode="bilinear", align_corners=False
            )

        coarse_logits = self.coarse_head(high_res)
        if self.use_boundary_refinement:
            mask_logits, boundary_logits = self.boundary_refiner(high_res, coarse_logits)
        else:
            mask_logits = coarse_logits
            boundary_logits = self.boundary_head_fallback(high_res)

        out: Dict[str, torch.Tensor] = {
            "mask_logits": mask_logits,
            "boundary_logits": boundary_logits,
        }
        if self.use_uncertainty:
            out["uncertainty_logits"] = self.uncertainty_head(high_res)
        return out
