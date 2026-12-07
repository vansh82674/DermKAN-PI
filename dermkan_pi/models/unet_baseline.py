"""Plain U-Net baseline matched to HierarchicalCNNEncoder channel widths."""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoder import HierarchicalCNNEncoder


class _PlainUpBlock(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int) -> None:
        super().__init__()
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
        return self.conv(torch.cat([x_up, skip], dim=1))


class BaselineUNet(nn.Module):
    """Standard CNN U-Net baseline (no KAN, no Mamba, no Physics, no Boundary Refinement)."""

    def __init__(self, in_channels: int = 3, base_channels: int = 32) -> None:
        super().__init__()
        self.encoder = HierarchicalCNNEncoder(
            in_channels=in_channels, base_channels=base_channels
        )
        c1, c2, c3, c4 = self.encoder.channels
        self.bottleneck = nn.Sequential(
            nn.Conv2d(c4, c4, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c4),
            nn.GELU(),
        )
        self.d3 = _PlainUpBlock(c4, c3, c3)
        self.d2 = _PlainUpBlock(c3, c2, c2)
        self.d1 = _PlainUpBlock(c2, c1, c1)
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
        self.head = nn.Conv2d(c1, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        e1, e2, e3, e4 = self.encoder(x)
        b = self.bottleneck(e4)
        d3 = self.d3(b, e3)
        d2 = self.d2(d3, e2)
        d1 = self.d1(d2, e1)
        hr = self.full_up(d1)
        if hr.shape[-2:] != x.shape[-2:]:
            hr = F.interpolate(hr, size=x.shape[-2:], mode="bilinear", align_corners=False)
        logits = self.head(hr)
        return {
            "mask_logits": logits,
            "boundary_logits": logits,
            "invariant_feat": b,
        }

    def forward_paired(
        self, x_orig: torch.Tensor, x_pert: torch.Tensor
    ) -> Dict[str, Dict[str, torch.Tensor]]:
        return {"orig": self.forward(x_orig), "pert": self.forward(x_pert)}
