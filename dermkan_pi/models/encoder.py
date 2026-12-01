"""Hierarchical CNN Encoder preserving fine edges and local texture."""

from __future__ import annotations

from typing import List

import torch
import torch.nn as nn


class ResidualConvBlock(nn.Module):
    """Two-layer residual conv block with GroupNorm/BatchNorm and GELU."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.act = nn.GELU()
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)

        self.shortcut = (
            nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
            if (stride != 1 or in_ch != out_ch)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.act(out + identity)


class HierarchicalCNNEncoder(nn.Module):
    """4-stage hierarchical CNN encoder producing features at 1/4, 1/8, 1/16, 1/32."""

    def __init__(self, in_channels: int = 3, base_channels: int = 32) -> None:
        super().__init__()
        self.channels = [
            base_channels,
            base_channels * 2,
            base_channels * 4,
            base_channels * 8,
        ]
        # Stem downsamples 1/2
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(base_channels),
            nn.GELU(),
        )
        # E1: 1/4, E2: 1/8, E3: 1/16, E4: 1/32
        self.stage1 = ResidualConvBlock(base_channels, self.channels[0], stride=2)
        self.stage2 = ResidualConvBlock(self.channels[0], self.channels[1], stride=2)
        self.stage3 = ResidualConvBlock(self.channels[1], self.channels[2], stride=2)
        self.stage4 = ResidualConvBlock(self.channels[2], self.channels[3], stride=2)

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        x = self.stem(x)
        e1 = self.stage1(x)
        e2 = self.stage2(e1)
        e3 = self.stage3(e2)
        e4 = self.stage4(e3)
        return [e1, e2, e3, e4]
