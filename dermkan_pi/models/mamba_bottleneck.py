"""Dual-Stream Mamba Bottleneck: Spatial Mamba + Appearance-Conditioned Mamba."""

from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class SelectiveScan1D(nn.Module):
    """Pure-PyTorch Selective State-Space (S6) 1D scan along sequence length L."""

    def __init__(self, d_model: int, d_state: int = 16) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state

        # Input-dependent projections for delta, B, C
        self.x_proj = nn.Linear(d_model, d_model + 2 * d_state, bias=False)
        self.dt_bias = nn.Parameter(torch.zeros(d_model))

        # Diagonal state decay A (initialized negative for stability)
        A = torch.arange(1, d_state + 1, dtype=torch.float32).unsqueeze(0).repeat(d_model, 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B_batch, L, d_model) -> (B_batch, L, d_model)."""
        b, seq_len, d = x.shape
        proj = self.x_proj(x)
        dt_raw, B, C = torch.split(proj, [d, self.d_state, self.d_state], dim=-1)
        dt = F.softplus(dt_raw + self.dt_bias)  # (B, L, D)

        A = -torch.exp(self.A_log)  # (D, N)
        # Discretize: A_bar = exp(dt * A), B_bar = dt * B
        # Shapes: dt (B, L, D, 1), A (1, 1, D, N) -> dA (B, L, D, N)
        dA = torch.exp(dt.unsqueeze(-1) * A.view(1, 1, d, self.d_state))
        # dB_x = dt * B * x -> (B, L, D, N)
        dB_x = (dt * x).unsqueeze(-1) * B.unsqueeze(2)

        h = torch.zeros(b, d, self.d_state, device=x.device, dtype=x.dtype)
        ys = []
        for t in range(seq_len):
            h = dA[:, t] * h + dB_x[:, t]
            y_t = (h * C[:, t].unsqueeze(1)).sum(dim=-1)  # (B, D)
            ys.append(y_t)

        y = torch.stack(ys, dim=1)  # (B, L, D)
        return y + x * self.D.view(1, 1, d)


class SS2DBlock(nn.Module):
    """2D Selective Scan Mamba block (4-directional: H+, H-, W+, W-)."""

    def __init__(self, dim: int, d_state: int = 16, expand: int = 2) -> None:
        super().__init__()
        inner = dim * expand
        self.norm = nn.LayerNorm(dim)
        self.in_proj = nn.Linear(dim, inner * 2, bias=False)
        self.dw_conv = nn.Conv2d(
            inner, inner, kernel_size=3, padding=1, groups=inner, bias=True
        )
        self.act = nn.SiLU()

        self.scan_h_fwd = SelectiveScan1D(inner, d_state=d_state)
        self.scan_h_bwd = SelectiveScan1D(inner, d_state=d_state)
        self.scan_w_fwd = SelectiveScan1D(inner, d_state=d_state)
        self.scan_w_bwd = SelectiveScan1D(inner, d_state=d_state)

        self.out_norm = nn.LayerNorm(inner)
        self.out_proj = nn.Linear(inner, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, C, H, W) -> (B, C, H, W)."""
        b, c, h, w = x.shape
        tokens = x.permute(0, 2, 3, 1)  # (B, H, W, C)
        xz = self.in_proj(self.norm(tokens))
        x_branch, z_branch = xz.chunk(2, dim=-1)

        # Local depthwise conv before scan
        x_conv = self.act(
            self.dw_conv(x_branch.permute(0, 3, 1, 2).contiguous())
        ).permute(0, 2, 3, 1)  # (B, H, W, inner)
        inner = x_conv.shape[-1]

        # Row-wise scans (along W)
        xw = x_conv.reshape(b * h, w, inner)
        y_w_fwd = self.scan_w_fwd(xw).reshape(b, h, w, inner)
        y_w_bwd = torch.flip(self.scan_w_bwd(torch.flip(xw, dims=[1])), dims=[1]).reshape(
            b, h, w, inner
        )

        # Column-wise scans (along H)
        xh = x_conv.permute(0, 2, 1, 3).reshape(b * w, h, inner)
        y_h_fwd = self.scan_h_fwd(xh).reshape(b, w, h, inner).permute(0, 2, 1, 3)
        y_h_bwd = (
            torch.flip(self.scan_h_bwd(torch.flip(xh, dims=[1])), dims=[1])
            .reshape(b, w, h, inner)
            .permute(0, 2, 1, 3)
        )

        y = 0.25 * (y_w_fwd + y_w_bwd + y_h_fwd + y_h_bwd)
        y = self.out_norm(y) * self.act(z_branch)
        out = self.out_proj(y).permute(0, 3, 1, 2).contiguous()
        return x + out


class DualStreamMambaBottleneck(nn.Module):
    """Dual-Stream Mamba Bottleneck:
    1. Spatial Mamba (long-range spatial context)
    2. Appearance-Conditioned Mamba (gated by nuisance code q)
    3. Cross-scale fusion with multi-scale encoder context.
    """

    def __init__(
        self,
        dim: int,
        enc_channels: List[int],
        nuisance_dim: int = 16,
        d_state: int = 16,
        expand: int = 2,
    ) -> None:
        super().__init__()
        self.spatial_mamba = SS2DBlock(dim, d_state=d_state, expand=expand)
        self.appearance_mamba = SS2DBlock(dim, d_state=d_state, expand=expand)

        # Nuisance code q FiLM conditioning (gamma, beta) for appearance-conditioned stream
        self.q_cond = nn.Sequential(
            nn.Linear(nuisance_dim, dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, dim * 2),
        )
        self.q_gate = nn.Sequential(
            nn.Linear(nuisance_dim, dim),
            nn.Sigmoid(),
        )

        # Cross-scale context projection from E2, E3 into bottleneck resolution
        self.e2_proj = nn.Conv2d(enc_channels[1], dim // 4, kernel_size=1, bias=False)
        self.e3_proj = nn.Conv2d(enc_channels[2], dim // 4, kernel_size=1, bias=False)

        fusion_in = dim * 2 + (dim // 4) * 2
        self.cross_scale_fusion = nn.Sequential(
            nn.Conv2d(fusion_in, dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(dim),
            nn.GELU(),
            nn.Conv2d(dim, dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(dim),
            nn.GELU(),
        )

    def forward(
        self,
        feat: torch.Tensor,
        q: Optional[torch.Tensor],
        enc_feats: List[torch.Tensor],
    ) -> torch.Tensor:
        b, c, h, w = feat.shape
        f_spatial = self.spatial_mamba(feat)

        if q is not None:
            gamma, beta = self.q_cond(q).chunk(2, dim=-1)
            gamma = gamma.view(b, c, 1, 1)
            beta = beta.view(b, c, 1, 1)
            gate = self.q_gate(q).view(b, c, 1, 1)
            f_cond_in = feat * (1.0 + gamma) + beta
            f_app = self.appearance_mamba(f_cond_in) * gate
        else:
            f_app = self.appearance_mamba(feat)

        e2_ds = F.adaptive_avg_pool2d(self.e2_proj(enc_feats[1]), (h, w))
        e3_ds = F.adaptive_avg_pool2d(self.e3_proj(enc_feats[2]), (h, w))

        fused = torch.cat([f_spatial, f_app, e2_ds, e3_ds], dim=1)
        return self.cross_scale_fusion(fused)
