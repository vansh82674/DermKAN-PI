"""Physics-Informed Consistency Module: nuisance code q & invariant feature path."""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class PhysicsInformedConsistencyModule(nn.Module):
    """Models image-formation nuisance code q and extracts lesion-preserving invariant features.

    - Nuisance code q captures illumination, color cast, and artifact level.
    - Invariant feature path projects encoder features into an appearance-invariant subspace
      via nuisance-conditioned channel gating / residual removal.
    """

    def __init__(self, feat_channels: int, nuisance_dim: int = 16) -> None:
        super().__init__()
        self.nuisance_dim = nuisance_dim

        # Estimate nuisance code q from global statistics of bottleneck + raw RGB
        self.nuisance_encoder = nn.Sequential(
            nn.Linear(feat_channels * 2 + 6, feat_channels),
            nn.GELU(),
            nn.Linear(feat_channels, nuisance_dim),
        )
        # Auxiliary 3D supervision head -> [illumination, color_cast, artifact_level]
        self.nuisance_attr_head = nn.Sequential(
            nn.Linear(nuisance_dim, 3),
            nn.Sigmoid(),
        )

        # Nuisance-conditioned feature decomposition: F_inv = F - gate(q) * proj_nuis(F)
        self.nuisance_proj = nn.Sequential(
            nn.Conv2d(feat_channels, feat_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(feat_channels),
            nn.GELU(),
        )
        self.nuisance_gate = nn.Sequential(
            nn.Linear(nuisance_dim, feat_channels),
            nn.Sigmoid(),
        )
        self.invariant_refine = nn.Sequential(
            nn.Conv2d(feat_channels, feat_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(feat_channels),
            nn.GELU(),
        )

    def forward(
        self, feat: torch.Tensor, image: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (f_invariant, q, nuisance_attrs)."""
        b, c, _, _ = feat.shape
        feat_mean = feat.mean(dim=(-2, -1))
        feat_std = feat.std(dim=(-2, -1), unbiased=False)
        img_mean = image.mean(dim=(-2, -1))
        img_std = image.std(dim=(-2, -1), unbiased=False)

        stats = torch.cat([feat_mean, feat_std, img_mean, img_std], dim=-1)
        q = self.nuisance_encoder(stats)
        nuisance_attrs = self.nuisance_attr_head(q)

        gate = self.nuisance_gate(q).view(b, c, 1, 1)
        f_nuis = self.nuisance_proj(feat) * gate
        f_inv = self.invariant_refine(feat - f_nuis)
        return f_inv, q, nuisance_attrs
