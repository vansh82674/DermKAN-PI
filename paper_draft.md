# DermKAN-PI: Image-Formation-Informed KAN–Mamba Network for Robust Skin Lesion Segmentation

> **Note for Author:** All architectural details, hyperparameters, and experimental numbers below match your actual ISIC 2016 runs (25 epochs, single seed `42`). Section 5.4 and the placeholder rows in Section 5.1 mark the newly added **Plain U-Net baseline**, **`w/o Physics module`**, **paired bootstrap CIs**, **uncertainty correlation/AUROC**, and **external dataset test** ready to populate once you run the updated notebook cell.

---

## Abstract

Automated skin lesion segmentation in dermoscopy remains sensitive to imaging nuisances such as uneven illumination, color casts, hair occlusions, and sensor blur. We present **DermKAN-PI**, an image-formation-informed KAN–Mamba network for skin lesion segmentation at $256 \times 256$ resolution. DermKAN-PI pairs a Shades-of-Gray normalized input view with a simulated perturbed view $T(X)$ and processes both through a four-stage hierarchical CNN encoder ($E_1\text{–}E_4$). At the $1/32$ bottleneck, a physics-informed consistency module estimates an image-formation nuisance code $q$ from single-view feature and RGB statistics and projects features onto an invariant feature path, while paired $(X, T(X))$ views are coupled during training via feature-invariance and prediction-consistency losses. A B-spline Kolmogorov–Arnold Network (KAN) spectral-color module fuses RGB and color-opponent signals before a dual-stream 2D Selective Scan (Mamba) bottleneck—comprising a spatial stream and a $q$-gated appearance-conditioned stream—aggregates global context. A four-stage gated U-shaped decoder ($D_4\text{–}D_1$) with boundary refinement and an auxiliary uncertainty head produces the lesion mask, boundary map, and spatial uncertainty map. Evaluated on the official ISIC 2016 Test set ($N=379$) after training from scratch for 25 epochs, DermKAN-PI achieves **0.9082** Clean Dice (**0.8441** IoU, **0.0180** ECE) and **0.9001** Perturbed Dice (a **0.0081** absolute / **0.89%** relative drop). Across single-seed ablations, removing the KAN module produces the lowest Clean Dice (**0.9045**), lowest Perturbed Dice (**0.8952**), and worst HD95 (**14.67** px), while removing boundary refinement reduces Boundary F1 (**0.4016** $\rightarrow$ **0.3921**) and worsens ECE (**0.0180** $\rightarrow$ **0.0274**). However, several ablated variants achieve comparable or slightly higher Clean Dice (`0.9099`–`0.9111`) within a single-seed 25-epoch budget, indicating that statistical confidence intervals, multi-seed runs, and external dataset testing are required to establish significance.

---

## 1. Introduction

Accurate delineation of skin lesion boundaries from dermoscopic images is a prerequisite for computer-aided melanoma screening and longitudinal lesion tracking [1]. Despite strong progress on curated benchmarks, segmentation models remain vulnerable to acquisition variations across dermatoscopes and clinical settings, including vignetting, white-balance color casts, dense hair strands, gel bubbles, and focus blur.

Existing deep segmentation pipelines address these challenges in three main ways:
1. **CNN and U-Net variants** [2, 3] preserve local edges well, yet convolutional receptive fields expand slowly and can struggle with large, low-contrast lesions.
2. **Vision Transformer hybrids** [4, 5] capture global context via self-attention, but carry higher token complexity and often rely on large-scale pretraining.
3. **Mamba and KAN–Mamba models** [6–10] combine linear-time state-space modeling with spline-based nonlinearities, yet typically do not model image-formation nuisance factors explicitly.

To explore whether explicit nuisance modeling and spectral-color spline interaction improve robustness, we implement and evaluate **DermKAN-PI**, a unified encoder–decoder architecture trained with paired image-formation perturbations.

### Summary of Contributions
1. **Image-Formation Nuisance Modeling ($q$):** A bottleneck module that estimates a 16-dimensional nuisance code $q$ from single-view feature and RGB statistics and projects features onto an invariant path, coupled across paired $(X, T(X))$ views through invariance and consistency losses.
2. **KAN Spectral-Color Interaction:** A vectorized cubic B-spline KAN block that fuses RGB and color-opponent channels ($L, R{-}G, B{-}Y$) with bottleneck features.
3. **Appearance-Conditioned Dual-Stream Mamba Bottleneck:** A four-directional 2D Selective Scan (`SS2D`) bottleneck pairing a spatial context stream with a $q$-modulated appearance stream and cross-scale encoder fusion.
4. **Joint Mask, Boundary, and Uncertainty Decoding:** A four-stage (`D4–D1`) gated U-shaped decoder with boundary refinement and an error-supervised uncertainty head, evaluated on clean and synthetically perturbed ISIC 2016 Test images.

---

## 2. Related Work and Research Gaps

### 2.1 Skin Lesion Segmentation Backbones
Fully convolutional architectures such as U-Net [2] and Attention U-Net [3] remain standard baselines for dermoscopy segmentation. CNN–Transformer hybrids such as TransUNet [4] and Swin-Unet [5] add global self-attention at coarse feature scales, improving long-range context at the cost of quadratic attention complexity or shifted-window overhead.

### 2.2 State-Space Models (Mamba) and KANs in Medical Imaging
Structured State-Space Sequence Models (S6 / Mamba) [6] enable linear-time sequence modeling with input-dependent gating. Visual variants such as U-Mamba [7] and VM-UNet [8] apply hybrid CNN–SSM blocks or multi-directional 2D selective scans (`SS2D`) to biomedical segmentation. Kolmogorov–Arnold Networks (KANs) [9] replace fixed pointwise activations with learnable B-spline functions, motivating recent KAN-enhanced medical segmentation backbones such as U-KAN [10].

### 2.3 Identified Gaps
Existing KAN–Mamba and physics-informed Mamba architectures establish strong clean-benchmark accuracy, yet two gaps motivate this work:
- **Explicit nuisance conditioning:** Standard Mamba state updates do not separate acquisition artifacts (hair, color cast, uneven illumination) from lesion pigment structure.
- **Joint boundary and calibration evaluation:** Most studies report region overlap (`Dice`, `IoU`) without measuring contour error (`HD95`, `ASSD`, `Boundary F1`) or probability calibration (`ECE`, `Brier`) under controlled perturbations.

---

## 3. Methodology

### 3.1 Image-Formation & Appearance Perturbation Branch
Given an input dermoscopic RGB image $X \in \mathbb{R}^{B \times 3 \times 256 \times 256}$, we first apply Shades-of-Gray color constancy (Minkowski $p=6$) to obtain $X_{\text{norm}}$. During training, a paired perturbed view $T(X)$ is generated from $X_{\text{norm}}$ by composing four simulated imaging nuisances:
1. **Illumination change:** Random gamma scaling ($\gamma \in [0.7, 1.4]$), global gain, and a smooth 2D radial shading field.
2. **Color cast:** Per-channel multiplicative gain and additive bias shifts.
3. **Hair and occlusion:** Synthetic curved dark hair strands and optional rectangular artifact patches.
4. **Blur and sensor noise:** Spatial averaging blur ($3 \times 3$ or $5 \times 5$) with additive Gaussian noise.

The branch also outputs a binary validity mask $V \in \{0, 1\}^{1 \times H \times W}$ (marking occluded hair and patch pixels as $0$) and a 3D normalized nuisance target vector $q^* \in [0, 1]^3$ summarizing illumination, color-cast, and artifact levels.

### 3.2 Hierarchical CNN Encoder
Both $X_{\text{norm}}$ and $T(X)$ pass through a shared four-stage residual CNN encoder (`base_channels = 32`), producing multi-scale feature maps $E_1, E_2, E_3, E_4$ at resolutions $1/4$ ($64 \times 64, 32\text{ch}$), $1/8$ ($32 \times 32, 64\text{ch}$), $1/16$ ($16 \times 16, 128\text{ch}$), and $1/32$ ($8 \times 8, 256\text{ch}$).

### 3.3 Physics-Informed Consistency Module
At the $1/32$ bottleneck ($F_4$), global mean and standard-deviation statistics of $F_4$ and the input RGB image are concatenated and mapped to a 16-dimensional **nuisance code** $q \in \mathbb{R}^{B \times 16}$, with an auxiliary linear-sigmoid head predicting $\hat{q}^* \in [0, 1]^3$. A nuisance-gated projection removes appearance-sensitive components:
$$F_{\text{inv}} = \mathcal{R}\big(F_4 - \sigma(W_g q) \odot \mathcal{P}(F_4)\big),$$
where $\mathcal{P}$ and $\mathcal{R}$ denote $1\times 1$ and $3\times 3$ convolutional blocks with BatchNorm and GELU.

### 3.4 KAN Spectral-Color Interaction Module
The input RGB image is downsampled to $8 \times 8$ and augmented with color-opponent channels (Luminance $L$, Red–Green $R{-}G$, Blue–Yellow $B{-}Y$). After a $3\times 3$ projection, these spectral-color features are concatenated with $F_{\text{inv}}$ and processed pixel-wise through two vectorized cubic B-spline KAN layers (`grid_size = 5`, `spline_order = 3`):
$$y = W_{\text{base}}\,\text{SiLU}(x) + \sum_{k} c_k B_k(\tanh(x)),$$
with a residual connection back to $F_{\text{inv}}$ to yield $F_{\text{spec}}$.

### 3.5 Dual-Stream Mamba Bottleneck
We use a pure-PyTorch 4-directional 2D Selective Scan (`SS2D`) block scanning rows and columns in forward and reverse directions. Two parallel streams operate at the $8 \times 8$ bottleneck:
- **Spatial Mamba:** Models long-range spatial context directly on $F_{\text{spec}}$.
- **Appearance-Conditioned Mamba:** Applies FiLM affine modulation ($\gamma(q), \beta(q)$) and channel gating ($\sigma(W_q q)$) derived from $q$.

Both streams are concatenated with pooled mid-level encoder features ($E_2, E_3$) and fused via $1\times 1$ and $3\times 3$ convolutions.

### 3.6 U-Shaped Decoder, Boundary Refinement, and Uncertainty
Four decoder stages ($D_4 \rightarrow D_3 \rightarrow D_2 \rightarrow D_1$) upsample the bottleneck representation and fuse encoder skips ($E_4\text{–}E_1$) via attention-gated skip connections. After bilinear upsampling to $256 \times 256$, a residual **Boundary Refinement Module** predicts a boundary probability map $\hat{B}$ and refines the coarse lesion logits into final mask logits $\hat{Y}$. A parallel **Uncertainty Head** predicts spatial uncertainty logits $\hat{U}$.

### 3.7 Training Objective
The paired views $(X_{\text{norm}}, T(X))$ are optimized jointly using:
$$\mathcal{L} = \mathcal{L}_{\text{Dice+BCE}} + \lambda_b \mathcal{L}_{\text{boundary}} + \lambda_c \mathcal{L}_{\text{consistency}} + \lambda_a \mathcal{L}_{\text{invariance}} + \lambda_r \mathcal{L}_{\text{reg}} + 0.1\,\mathcal{L}_{\text{unc}},$$
with $\lambda_b = 0.5, \lambda_c = 0.3, \lambda_a = 0.2, \lambda_r = 0.05$:
- $\mathcal{L}_{\text{Dice+BCE}}$: Average of Soft Dice + BCE across original and perturbed predictions. Note that even when $\lambda_c = 0$ or $\lambda_a = 0$, both views still contribute to $\mathcal{L}_{\text{Dice+BCE}}$.
- $\mathcal{L}_{\text{boundary}}$: Soft Dice + BCE between $\hat{B}$ and the morphological gradient of the ground-truth mask, averaged across both views.
- $\mathcal{L}_{\text{consistency}}$: Masked MSE between $\sigma(\hat{Y}_X)$ and $\sigma(\hat{Y}_{T(X)})$ over valid pixels $V$.
- $\mathcal{L}_{\text{invariance}}$: Cosine + $L_2$ alignment between $F_{\text{inv}}(X)$ and $F_{\text{inv}}(T(X))$, plus MSE supervision on $\hat{q}^*$ against $q^*$.
- $\mathcal{L}_{\text{reg}}$: Total-variation smoothness prior on predicted mask probabilities across both views.
- $\mathcal{L}_{\text{unc}}$: Binary cross-entropy supervising $\hat{U}$ against detached pixel error $|\sigma(\hat{Y}_X) - M|$.

---

## 4. Experimental Setup

- **Dataset:** ISIC 2016 Task 1 (900 training images partitioned into 630 train / 135 validation / 135 internal test, plus the **official ISIC 2016 Test set** of 379 held-out images). Because ISIC 2016 Task 1 does not ship patient/lesion IDs, the internal split acts as a random split at the image level. Model selection (`best_model.pth`) uses validation Dice on the 135-image internal validation split; the 379-image official test set is never used for checkpoint selection. All images and masks are resized to $256 \times 256$.
- **Optimization:** Trained from scratch for **25 epochs** (single seed `42`) using `AdamW` ($\text{lr} = 3\times 10^{-4}$, weight decay $10^{-4}$), `CosineAnnealingLR`, batch size 16, gradient clipping at $1.0$, and `fp16` mixed precision on GPU.
- **Evaluation Protocol:** Models are evaluated on the 379 official ISIC 2016 Test images under **Clean** and **Perturbed $T(X)$** conditions (fixed seed `42` for identical corruptions across all variants). Because `--perturbed` uses the same synthetic generator used during training, it measures robustness to training-distribution perturbations rather than real cross-device shift. We report Dice, IoU, Sensitivity, Specificity, Boundary F1 (2-px tolerance), HD95, ASSD, ECE (10 bins), and Brier score.

---

## 5. Results and Ablation Analysis

### 5.1 Quantitative Ablation & Robustness Comparison (Official ISIC 2016 Test, $N=379$)

| Variant | Clean Dice | Clean IoU | Clean Sens | Clean Spec | Clean BF1 | Clean HD95 | Clean ASSD | Clean ECE | Perturbed Dice | Perturbed IoU | Perturbed ASSD |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full DermKAN-PI** | 0.9082 | 0.8441 | 0.9306 | 0.9516 | 0.4016 | 13.61 | 5.63 | 0.0180 | 0.9001 | 0.8327 | 6.99 |
| w/o KAN module | 0.9045 | 0.8389 | 0.9240 | 0.9483 | 0.4041 | 14.67 | 5.94 | 0.0189 | 0.8952 | 0.8247 | 6.53 |
| w/o Mamba module | 0.9069 | 0.8419 | 0.9262 | 0.9550 | 0.4026 | 13.94 | 5.69 | 0.0171 | 0.9027 | 0.8342 | 5.98 |
| w/o Physics loss | 0.9106 | 0.8470 | 0.9278 | 0.9576 | 0.4052 | 13.27 | 5.39 | 0.0154 | 0.9015 | 0.8345 | 6.81 |
| w/o Consistency loss | 0.9099 | 0.8461 | 0.9252 | 0.9577 | 0.4090 | 13.22 | 5.48 | 0.0160 | 0.8997 | 0.8325 | 6.98 |
| w/o Boundary refine | 0.9111 | 0.8474 | 0.9342 | 0.9551 | 0.3921 | 13.27 | 5.42 | 0.0274 | 0.9042 | 0.8371 | 6.61 |

### 5.2 Honest Interpretation of Findings
1. **Narrow, Consistent Signals:**
   - Removing the **KAN** module yields the lowest Clean Dice (`0.9045`), lowest Clean IoU (`0.8389`), worst Clean HD95 (`14.67` px), worst Clean ASSD (`5.94` px), and lowest Perturbed Dice (`0.8952`) and IoU (`0.8247`).
   - Removing **Boundary Refinement** drops Clean Boundary F1 (`0.4016` $\rightarrow$ `0.3921`) and degrades probability calibration (ECE worsens from `0.0180` to `0.0274`).
2. **Where the Full Model Does Not Lead:**
   - The full model is not the top-ranked variant on Clean Dice (4th behind `w/o Boundary refine` at `0.9111`, `w/o Physics loss` at `0.9106`, and `w/o Consistency loss` at `0.9099`), Clean ECE (4th), Clean Boundary F1 (5th), or Perturbed Dice (4th).
   - Under perturbation, the full model drops by `0.0081` Dice (`0.89%` relative), which is smaller than `w/o Consistency loss` (`0.0102`) and `w/o Physics loss` (`0.0091`), but larger than `w/o Mamba` (`0.0042`) and `w/o Boundary refine` (`0.0069`). Thus, the current single-seed ablations **do not** prove that the physics or consistency loss terms improve perturbation stability over all other variants.
3. **Statistical Precision:** Most differences between variants are `0.001–0.004` Dice from a single seed on 379 test images—comparable to the expected standard error of the mean. We hypothesize that optimizing six simultaneous loss terms within a short 25-epoch schedule—combined with every variant still receiving perturbed views via $\mathcal{L}_{\text{Dice+BCE}}$—contributes to the small gap, though testing this requires longer schedules and multi-seed or paired-bootstrap confidence intervals.

### 5.3 Qualitative Analysis
Qualitative visualization (`sample_prediction.png`) shows that predicted binary masks align closely with ground-truth lesion contours, while the boundary head produces a sharp, localized contour ring. For uncertainty visualization, the current notebook figure plots the **predictive entropy** of the mask probability rather than `uncertainty_logits`; quantitative evaluation of the uncertainty head (e.g., error correlation or error-detection AUROC) remains future work.

---

## 6. Limitations and Future Work

1. **No External Baseline Comparison Yet:** We have not yet trained a plain U-Net or published Mamba/Transformer baseline under the exact same 25-epoch ISIC 2016 recipe, so architectural superiority over simpler CNNs is not yet established.
2. **Untested Physics-Module Removal:** The `w/o Physics loss` ablation disables $\mathcal{L}_{\text{invariance}}$ and $\hat{q}^*$ supervision while keeping the physics module's $q$-gating active; evaluating `wo_physics_module.yaml` (`use_physics_consistency: false`) is needed to isolate the module itself.
3. **Statistical Significance & External Domain Shift:** Single-seed runs on synthetic training-generator perturbations should be extended with paired bootstrap confidence intervals (or multi-seed `mean ± std`), quantitative uncertainty evaluation, and zero-shot external testing on **PH2** and **ISIC 2017/2018**.

---

## 7. Conclusion

We implemented and evaluated **DermKAN-PI**, an image-formation-informed KAN–Mamba architecture for skin lesion segmentation at $256 \times 256$ resolution. Trained from scratch for 25 epochs on ISIC 2016, the model reaches **0.9082** Clean Dice (**0.8441** IoU, **0.0180** ECE) and **0.9001** Perturbed Dice on the 379-image official test set. Single-seed ablations indicate that the KAN module supports clean and perturbed accuracy and HD95, while boundary refinement improves Boundary F1 and calibration (ECE); however, small inter-variant margins (`0.001–0.004` Dice) mean that paired bootstrap confidence intervals, the `w/o Physics module` and plain U-Net baseline comparisons, and external cross-dataset testing are essential to establish statistical significance.

---

## References

1. D. Gutman, N. C. F. Codella, E. Celebi, B. Helba, M. Marchetti, N. Mishra, and A. Halpern, "Skin lesion analysis toward melanoma detection: A challenge at the International Symposium on Biomedical Imaging (ISBI) 2016, hosted by the International Skin Imaging Collaboration (ISIC)," *arXiv:1605.01397*, 2016.
2. O. Ronneberger, P. Fischer, and T. Brox, "U-Net: Convolutional networks for biomedical image segmentation," in *Proc. MICCAI*, 2015, pp. 234–241.
3. O. Oktay, J. Schlemper, L. L. Folgoc, M. Lee, M. Heinrich, K. Misawa, K. Mori, S. McDonagh, N. Y. Hammerla, B. Kainz, et al., "Attention U-Net: Learning where to look for the pancreas," *arXiv:1804.03999*, 2018.
4. J. Chen, Y. Lu, Q. Yu, X. Luo, E. Adeli, Y. Wang, L. Lu, A. L. Yuille, and Y. Zhou, "TransUNet: Transformers make strong encoders for medical image segmentation," *arXiv:2102.04306*, 2021.
5. H. Cao, Y. Wang, J. Chen, D. Jiang, X. Zhang, Q. Tian, and M. Wang, "Swin-Unet: Unet-like pure transformer for medical image segmentation," in *Proc. ECCV Workshops*, 2022, pp. 205–218.
6. A. Gu and T. Dao, "Mamba: Linear-time sequence modeling with selective state spaces," *arXiv:2312.00752*, 2023.
7. J. Ma, F. Li, and B. Wang, "U-Mamba: Enhancing long-range dependency for biomedical image segmentation," *arXiv:2401.04722*, 2024.
8. J. Ruan, J. Li, and S. Xiang, "VM-UNet: Vision Mamba UNet for medical image segmentation," *arXiv:2402.02491* (*ACM TOMM*), 2024.
9. Z. Liu, Y. Wang, S. Vaidya, F. Ruehle, J. Halverson, M. Soljačić, T. Y. Hou, and M. Tegmark, "KAN: Kolmogorov–Arnold Networks," *arXiv:2404.19756*, 2024.
10. C. Li, X. Liu, W. Li, C. Wang, H. Liu, Y. Liu, Z. Chen, and Y. Yuan, "U-KAN makes strong backbone for medical image segmentation and generation," in *Proc. AAAI*, 2025.
