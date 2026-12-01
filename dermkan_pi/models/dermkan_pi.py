"""Top-level DermKAN-PI Network integrating all 8 pipeline stages and ablation toggles."""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn

from .decoder import UShapedDecoder
from .encoder import HierarchicalCNNEncoder
from .kan_spectral import KANSpectralColorModule
from .mamba_bottleneck import DualStreamMambaBottleneck
from .physics_consistency import PhysicsInformedConsistencyModule


class DermKANPI(nn.Module):
    """DermKAN-PI: Image-Formation-Informed KAN-Mamba Network for Skin Lesion Segmentation."""

    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 32,
        nuisance_dim: int = 16,
        kan_grid_size: int = 5,
        kan_spline_order: int = 3,
        mamba_d_state: int = 16,
        mamba_expand: int = 2,
        use_kan: bool = True,
        use_mamba: bool = True,
        use_physics_consistency: bool = True,
        use_boundary_refinement: bool = True,
        use_uncertainty: bool = True,
    ) -> None:
        super().__init__()
        self.use_kan = use_kan
        self.use_mamba = use_mamba
        self.use_physics_consistency = use_physics_consistency

        self.encoder = HierarchicalCNNEncoder(
            in_channels=in_channels, base_channels=base_channels
        )
        c4 = self.encoder.channels[-1]

        if self.use_physics_consistency:
            self.physics_module = PhysicsInformedConsistencyModule(
                feat_channels=c4, nuisance_dim=nuisance_dim
            )

        if self.use_kan:
            self.kan_module = KANSpectralColorModule(
                feat_channels=c4,
                grid_size=kan_grid_size,
                spline_order=kan_spline_order,
            )

        if self.use_mamba:
            self.mamba_bottleneck = DualStreamMambaBottleneck(
                dim=c4,
                enc_channels=self.encoder.channels,
                nuisance_dim=nuisance_dim,
                d_state=mamba_d_state,
                expand=mamba_expand,
            )
        else:
            # Lightweight conv fallback when Mamba is ablated
            self.bottleneck_fallback = nn.Sequential(
                nn.Conv2d(c4, c4, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(c4),
                nn.GELU(),
            )

        self.decoder = UShapedDecoder(
            enc_channels=self.encoder.channels,
            use_boundary_refinement=use_boundary_refinement,
            use_uncertainty=use_uncertainty,
        )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Single-view forward pass."""
        enc_feats = self.encoder(x)
        f4 = enc_feats[-1]

        if self.use_physics_consistency:
            f_inv, q, nuisance_attrs = self.physics_module(f4, x)
        else:
            f_inv = f4
            q = None
            nuisance_attrs = None

        f_spec = self.kan_module(f_inv, x) if self.use_kan else f_inv

        if self.use_mamba:
            bottleneck = self.mamba_bottleneck(f_spec, q, enc_feats)
        else:
            bottleneck = self.bottleneck_fallback(f_spec)

        outputs = self.decoder(bottleneck, enc_feats, target_size=x.shape[-2:])
        outputs["invariant_feat"] = f_inv
        if q is not None:
            outputs["nuisance_code"] = q
        if nuisance_attrs is not None:
            outputs["nuisance_attrs"] = nuisance_attrs
        return outputs

    def forward_paired(
        self, x_orig: torch.Tensor, x_pert: torch.Tensor
    ) -> Dict[str, Dict[str, torch.Tensor]]:
        """Paired-view forward pass for (X, T(X)) during training."""
        out_orig = self.forward(x_orig)
        out_pert = self.forward(x_pert)
        return {"orig": out_orig, "pert": out_pert}
