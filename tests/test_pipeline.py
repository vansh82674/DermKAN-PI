"""CPU unit & smoke tests for the full DermKAN-PI pipeline."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from dermkan_pi.data import AppearanceNormalizer, ImageFormationPerturbation
from dermkan_pi.losses import DermKANPILoss
from dermkan_pi.metrics import compute_batch_metrics, compute_uncertainty_metrics
from dermkan_pi.models import BaselineUNet, DermKANPI
from scripts.bootstrap_ci import paired_bootstrap


class TestDermKANPIPipeline(unittest.TestCase):
    def test_perturbations_and_normalization(self) -> None:
        img = torch.rand(3, 256, 256)
        norm = AppearanceNormalizer(hair_suppression=True)
        norm_img = norm(img)
        self.assertEqual(norm_img.shape, (3, 256, 256))
        self.assertTrue(0.0 <= norm_img.min().item() and norm_img.max().item() <= 1.0)

        pert = ImageFormationPerturbation(prob=1.0)
        x_pert, valid_mask, nuisance_vec = pert(img)
        self.assertEqual(x_pert.shape, (3, 256, 256))
        self.assertEqual(valid_mask.shape, (1, 256, 256))
        self.assertEqual(nuisance_vec.shape, (3,))

    def test_full_model_paired_forward_backward_256(self) -> None:
        x = torch.rand(2, 3, 256, 256)
        x_pert = torch.rand(2, 3, 256, 256)
        mask = (torch.rand(2, 1, 256, 256) > 0.5).float()
        valid_mask = torch.ones(2, 1, 256, 256)
        nuisance_target = torch.rand(2, 3)

        model = DermKANPI(base_channels=16)  # compact channels for fast CPU test
        criterion = DermKANPILoss()

        paired_out = model.forward_paired(x, x_pert)
        self.assertEqual(paired_out["orig"]["mask_logits"].shape, (2, 1, 256, 256))
        self.assertEqual(paired_out["orig"]["boundary_logits"].shape, (2, 1, 256, 256))
        self.assertEqual(paired_out["orig"]["uncertainty_logits"].shape, (2, 1, 256, 256))

        loss, breakdown = criterion(
            paired_out, mask, valid_mask=valid_mask, nuisance_target=nuisance_target
        )
        self.assertTrue(torch.isfinite(loss))
        for k in ("total", "dice_bce", "boundary", "consistency", "invariance", "reg"):
            self.assertIn(k, breakdown)

        loss.backward()
        has_grad = any(p.grad is not None for p in model.parameters())
        self.assertTrue(has_grad)

    def test_all_six_ablation_configurations(self) -> None:
        x = torch.rand(1, 3, 256, 256)
        x_pert = torch.rand(1, 3, 256, 256)
        mask = (torch.rand(1, 1, 256, 256) > 0.5).float()

        ablation_kwargs = [
            {},  # Full model
            {"use_kan": False},
            {"use_mamba": False},
            {"use_physics_consistency": False},
            {"use_boundary_refinement": False},
            {"use_uncertainty": False},
        ]
        for kw in ablation_kwargs:
            model = DermKANPI(base_channels=16, **kw)
            out = model.forward_paired(x, x_pert)
            self.assertEqual(out["orig"]["mask_logits"].shape, (1, 1, 256, 256))
            criterion = DermKANPILoss(
                use_physics_loss=kw.get("use_physics_consistency", True),
                use_consistency_loss=True,
            )
            loss, _ = criterion(out, mask)
            self.assertTrue(torch.isfinite(loss))

    def test_evaluation_metrics_and_bootstrap(self) -> None:
        gt = np.zeros((2, 1, 64, 64), dtype=np.float32)
        gt[:, :, 16:48, 16:48] = 1.0
        probs = np.clip(gt * 0.9 + 0.05, 0.0, 1.0)
        metrics, per_img = compute_batch_metrics(probs, gt, return_per_image=True)
        self.assertEqual(len(per_img), 2)
        self.assertAlmostEqual(metrics["dice"], 1.0, places=4)
        self.assertAlmostEqual(metrics["iou"], 1.0, places=4)
        self.assertAlmostEqual(metrics["hd95"], 0.0, places=4)
        self.assertIn("ece", metrics)
        self.assertIn("brier", metrics)

        unc = np.abs(probs - gt)
        um = compute_uncertainty_metrics(unc, probs, gt)
        self.assertIn("unc_pearson", um)
        self.assertIn("unc_auroc", um)

        a = np.array([0.90, 0.91, 0.89, 0.92])
        b = np.array([0.85, 0.86, 0.84, 0.87])
        ci = paired_bootstrap(a, b, n_boot=500)
        self.assertGreater(ci["ci95_low"], 0.0)

    def test_baseline_unet_forward(self) -> None:
        x = torch.rand(1, 3, 256, 256)
        unet = BaselineUNet(base_channels=16)
        out = unet(x)
        self.assertEqual(out["mask_logits"].shape, (1, 1, 256, 256))


if __name__ == "__main__":
    unittest.main()
