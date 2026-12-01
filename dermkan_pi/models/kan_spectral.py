"""KAN Spectral-Color Interaction Module with learnable B-spline functions."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class BSplineKANLayer(nn.Module):
    """Vectorized Kolmogorov-Arnold Network (KAN) layer using learnable B-splines.

    Computes: y = Linear_base(SiLU(x)) + Sum_k c_k * B_k(x)
    Operating point-wise on feature vectors (..., in_features) -> (..., out_features).
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        grid_size: int = 5,
        spline_order: int = 3,
        grid_range: tuple[float, float] = (-1.0, 1.0),
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.grid_size = grid_size
        self.spline_order = spline_order

        h = (grid_range[1] - grid_range[0]) / grid_size
        grid = (
            torch.arange(-spline_order, grid_size + spline_order + 1, dtype=torch.float32) * h
            + grid_range[0]
        )
        self.register_buffer("grid", grid)  # (grid_size + 2*spline_order + 1,)

        self.base_weight = nn.Parameter(torch.empty(out_features, in_features))
        self.spline_weight = nn.Parameter(
            torch.empty(out_features, in_features, grid_size + spline_order)
        )
        self.base_act = nn.SiLU()
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.base_weight, a=5**0.5)
        nn.init.normal_(self.spline_weight, mean=0.0, std=0.05)

    def b_splines(self, x: torch.Tensor) -> torch.Tensor:
        """Cox-de Boor recursion for B-spline basis of shape (N, in_features, G + k)."""
        grid = self.grid  # (G + 2k + 1,)
        x_exp = x.unsqueeze(-1)  # (N, in_features, 1)
        bases = ((x_exp >= grid[:-1]) & (x_exp < grid[1:])).to(x.dtype)

        for k in range(1, self.spline_order + 1):
            left_num = x_exp - grid[: -(k + 1)]
            left_den = (grid[k:-1] - grid[: -(k + 1)]).clamp(min=1e-6)
            right_num = grid[k + 1 :] - x_exp
            right_den = (grid[k + 1 :] - grid[1:-k]).clamp(min=1e-6)
            bases = (left_num / left_den) * bases[:, :, :-1] + (
                right_num / right_den
            ) * bases[:, :, 1:]
        return bases.contiguous()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        x_flat = x.reshape(-1, self.in_features)
        # Normalize input smoothly into [-1, 1] for stable spline support
        x_norm = torch.tanh(x_flat)

        base_out = F.linear(self.base_act(x_flat), self.base_weight)
        splines = self.b_splines(x_norm)  # (N, in_features, num_basis)
        spline_out = torch.einsum("nib,oib->no", splines, self.spline_weight)
        out = base_out + spline_out
        return out.reshape(*orig_shape, self.out_features)


class KANSpectralColorModule(nn.Module):
    """Fuses RGB / Color-opponent signals with encoder features via learnable B-spline KAN."""

    def __init__(
        self,
        feat_channels: int,
        grid_size: int = 5,
        spline_order: int = 3,
    ) -> None:
        super().__init__()
        # 3 RGB + 3 color-opponent channels (L, R-G, B-Y) = 6 spectral-color channels
        self.color_proj = nn.Sequential(
            nn.Conv2d(6, feat_channels // 2, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(feat_channels // 2),
            nn.GELU(),
        )
        fused_in = feat_channels + feat_channels // 2
        self.pre_norm = nn.LayerNorm(fused_in)
        self.kan1 = BSplineKANLayer(
            fused_in, feat_channels, grid_size=grid_size, spline_order=spline_order
        )
        self.kan2 = BSplineKANLayer(
            feat_channels, feat_channels, grid_size=grid_size, spline_order=spline_order
        )
        self.out_norm = nn.BatchNorm2d(feat_channels)

    @staticmethod
    def _rgb_to_opponent(rgb: torch.Tensor) -> torch.Tensor:
        r, g, b = rgb[:, 0:1], rgb[:, 1:2], rgb[:, 2:3]
        lum = 0.299 * r + 0.587 * g + 0.114 * b
        rg = r - g
        by = 0.5 * (r + g) - b
        return torch.cat([rgb, lum, rg, by], dim=1)

    def forward(self, feat: torch.Tensor, image: torch.Tensor) -> torch.Tensor:
        b, _, h, w = feat.shape
        img_ds = F.interpolate(image, size=(h, w), mode="bilinear", align_corners=False)
        spectral = self._rgb_to_opponent(img_ds)
        color_feat = self.color_proj(spectral)

        fused = torch.cat([feat, color_feat], dim=1)  # (B, C + C/2, H, W)
        # Apply point-wise KAN across spatial locations
        tokens = fused.permute(0, 2, 3, 1)  # (B, H, W, C_in)
        tokens = self.pre_norm(tokens)
        y = self.kan2(self.kan1(tokens))
        y = y.permute(0, 3, 1, 2).contiguous()
        return self.out_norm(feat + y)
