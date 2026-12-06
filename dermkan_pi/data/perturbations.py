"""Image-formation appearance normalization and paired perturbation branch."""

from __future__ import annotations

import math
import random
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F


class AppearanceNormalizer:
    """Applies Shades-of-Gray color constancy and optional hair/artifact suppression.

    Operates on float32 tensors in [0, 1] with shape (C, H, W) or (B, C, H, W).
    """

    def __init__(self, power: float = 6.0, hair_suppression: bool = False) -> None:
        self.power = power
        self.hair_suppression = hair_suppression

    def color_constancy(self, img: torch.Tensor) -> torch.Tensor:
        """Shades-of-Gray color constancy normalization."""
        eps = 1e-6
        single = img.dim() == 3
        if single:
            img = img.unsqueeze(0)

        # Minkowski p-norm per channel
        img_pow = img.clamp(min=eps).pow(self.power)
        channel_norm = img_pow.mean(dim=(-2, -1), keepdim=True).pow(1.0 / self.power)
        # Scale so mean channel norm matches neutral gray
        norm_factor = channel_norm.mean(dim=1, keepdim=True) / (channel_norm + eps)
        out = (img * norm_factor).clamp(0.0, 1.0)
        return out.squeeze(0) if single else out

    def suppress_hair(self, img: torch.Tensor) -> torch.Tensor:
        """Lightweight morphological dark-hair detection & local mean inpainting."""
        single = img.dim() == 3
        if single:
            img = img.unsqueeze(0)

        gray = 0.299 * img[:, 0:1] + 0.587 * img[:, 1:2] + 0.114 * img[:, 2:3]
        # Morphological closing approx: max-pool followed by min-pool (-max_pool(-x))
        k = 7
        pad = k // 2
        dilated = F.max_pool2d(gray, kernel_size=k, stride=1, padding=pad)
        closed = -F.max_pool2d(-dilated, kernel_size=k, stride=1, padding=pad)
        blackhat = (closed - gray).clamp(min=0.0)
        hair_mask = (blackhat > 0.08).float()

        if hair_mask.sum() > 0:
            blurred = F.avg_pool2d(img, kernel_size=9, stride=1, padding=4)
            img = img * (1.0 - hair_mask) + blurred * hair_mask

        return img.squeeze(0) if single else img

    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        out = self.color_constancy(img)
        if self.hair_suppression:
            out = self.suppress_hair(out)
        return out


class ImageFormationPerturbation:
    """Generates paired views (X, T(X)) simulating dermoscopic imaging nuisances.

    Perturbations:
      1. Illumination change (gamma + smooth 2D vignetting/shading field)
      2. Color cast (channel-wise temperature/tint shift)
      3. Hair / occlusion (synthetic dark hair strands / small artifact patches)
      4. Blur / noise (Gaussian blur + sensor noise)

    Returns:
      x_pert: Perturbed image tensor (3, H, W) in [0, 1]
      valid_mask: Binary mask (1, H, W) indicating unoccluded pixels where
                  prediction consistency is valid
      nuisance_vec: Tensor (3,) with normalized magnitudes for
                    [illumination, color_cast, artifact_level]
    """

    def __init__(
        self,
        prob: float = 0.9,
        illumination_prob: float = 0.8,
        color_cast_prob: float = 0.8,
        hair_occlusion_prob: float = 0.6,
        blur_noise_prob: float = 0.6,
    ) -> None:
        self.prob = prob
        self.illumination_prob = illumination_prob
        self.color_cast_prob = color_cast_prob
        self.hair_occlusion_prob = hair_occlusion_prob
        self.blur_noise_prob = blur_noise_prob

    def _apply_illumination(
        self, img: torch.Tensor
    ) -> Tuple[torch.Tensor, float]:
        if random.random() > self.illumination_prob:
            return img, 0.0

        _, h, w = img.shape
        gamma = random.uniform(0.7, 1.4)
        gain = random.uniform(0.8, 1.25)

        # Smooth 2D radial/linear shading field
        yy = torch.linspace(-1.0, 1.0, h, device=img.device).view(1, h, 1)
        xx = torch.linspace(-1.0, 1.0, w, device=img.device).view(1, 1, w)
        cx, cy = random.uniform(-0.4, 0.4), random.uniform(-0.4, 0.4)
        strength = random.uniform(0.0, 0.35)
        dist2 = (xx - cx).pow(2) + (yy - cy).pow(2)
        shading = (1.0 - strength * dist2).clamp(0.5, 1.2)

        out = (img.clamp(min=1e-6).pow(gamma) * gain * shading).clamp(0.0, 1.0)
        level = min(1.0, abs(gamma - 1.0) / 0.4 + abs(gain - 1.0) / 0.25 + strength) / 2.0
        return out, float(level)

    def _apply_color_cast(self, img: torch.Tensor) -> Tuple[torch.Tensor, float]:
        if random.random() > self.color_cast_prob:
            return img, 0.0

        gains = torch.tensor(
            [
                random.uniform(0.82, 1.18),
                random.uniform(0.85, 1.15),
                random.uniform(0.80, 1.22),
            ],
            device=img.device,
            dtype=img.dtype,
        ).view(3, 1, 1)
        bias = torch.tensor(
            [
                random.uniform(-0.05, 0.05),
                random.uniform(-0.04, 0.04),
                random.uniform(-0.05, 0.05),
            ],
            device=img.device,
            dtype=img.dtype,
        ).view(3, 1, 1)

        out = (img * gains + bias).clamp(0.0, 1.0)
        level = float((gains - 1.0).abs().mean().item() / 0.2)
        return out, min(1.0, level)

    def _apply_hair_and_occlusion(
        self, img: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, float]:
        _, h, w = img.shape
        valid_mask = torch.ones((1, h, w), device=img.device, dtype=img.dtype)
        if random.random() > self.hair_occlusion_prob:
            return img, valid_mask, 0.0

        out = img.clone()
        num_hairs = random.randint(3, 10)
        for _ in range(num_hairs):
            x0 = random.uniform(0, w - 1)
            y0 = random.uniform(0, h - 1)
            angle = random.uniform(0, 2 * math.pi)
            length = random.uniform(0.2 * min(h, w), 0.7 * max(h, w))
            curvature = random.uniform(-0.004, 0.004)
            steps = int(length)
            color = random.uniform(0.02, 0.15)
            for t in range(max(steps, 1)):
                s = float(t)
                ang = angle + curvature * s
                xi = int(round(x0 + s * math.cos(ang)))
                yi = int(round(y0 + s * math.sin(ang)))
                if 0 <= xi < w and 0 <= yi < h:
                    out[:, yi, xi] = color
                    valid_mask[:, yi, xi] = 0.0
                    if xi + 1 < w:
                        out[:, yi, xi + 1] = color * 0.7 + out[:, yi, xi + 1] * 0.3
                        valid_mask[:, yi, xi + 1] = 0.0

        # Optional small ruler/gel-bubble occlusion patch (marks invalid for consistency)
        occ_area = 0.0
        if random.random() < 0.4:
            pw = random.randint(max(8, w // 16), max(12, w // 8))
            ph = random.randint(max(8, h // 16), max(12, h // 8))
            px = random.randint(0, max(0, w - pw))
            py = random.randint(0, max(0, h - ph))
            patch_val = random.uniform(0.0, 0.25)
            out[:, py : py + ph, px : px + pw] = patch_val
            valid_mask[:, py : py + ph, px : px + pw] = 0.0
            occ_area = (pw * ph) / float(h * w)

        level = min(1.0, num_hairs / 10.0 * 0.7 + occ_area * 5.0)
        return out, valid_mask, float(level)

    def _apply_blur_and_noise(
        self, img: torch.Tensor
    ) -> Tuple[torch.Tensor, float]:
        if random.random() > self.blur_noise_prob:
            return img, 0.0

        out = img
        blur_lvl = 0.0
        if random.random() < 0.7:
            # Separable 3x3 or 5x5 box/gaussian-like blur
            k = random.choice([3, 5])
            pad = k // 2
            out = F.avg_pool2d(out.unsqueeze(0), kernel_size=k, stride=1, padding=pad).squeeze(0)
            blur_lvl = 0.5 if k == 3 else 0.8

        sigma = random.uniform(0.005, 0.035)
        noise = torch.randn_like(out) * sigma
        out = (out + noise).clamp(0.0, 1.0)
        level = min(1.0, blur_lvl * 0.5 + (sigma / 0.035) * 0.5)
        return out, float(level)

    def __call__(
        self, img: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        _, h, w = img.shape
        valid_mask = torch.ones((1, h, w), device=img.device, dtype=img.dtype)
        if random.random() > self.prob:
            return img.clone(), valid_mask, torch.zeros(3, device=img.device, dtype=img.dtype)

        out, illum_lvl = self._apply_illumination(img)
        out, color_lvl = self._apply_color_cast(out)
        out, valid_mask, hair_lvl = self._apply_hair_and_occlusion(out)
        out, blur_lvl = self._apply_blur_and_noise(out)

        artifact_lvl = min(1.0, max(hair_lvl, blur_lvl))
        nuisance_vec = torch.tensor(
            [illum_lvl, color_lvl, artifact_lvl],
            device=img.device,
            dtype=img.dtype,
        )
        return out, valid_mask, nuisance_vec
