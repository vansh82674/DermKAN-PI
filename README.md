# DermKAN-PI: Image-Formation-Informed KAN–Mamba Network for Robust Skin Lesion Segmentation

PyTorch implementation of the **DermKAN-PI** architecture for skin lesion segmentation at `256x256` resolution, designed for local verification and GPU training on Google Colab.

## Architecture Overview
1. **Image-Formation & Appearance Perturbation Branch**: Paired views $(X, T(X))$ with simulated illumination, color cast, hair/occlusion, and blur/noise + Shades-of-Gray color constancy.
2. **Hierarchical CNN Encoder** ($E_1\text{–}E_4$): Multi-scale features at $1/4, 1/8, 1/16, 1/32$.
3. **Physics-Informed Consistency Module**: Estimates image-formation nuisance code $q$ and extracts lesion-preserving invariant features.
4. **KAN Spectral-Color Interaction Module**: RGB + color-opponent channels fused with encoder features via learnable B-spline KAN layers.
5. **Dual-Stream Mamba Bottleneck**: Spatial Mamba + Appearance-Conditioned Mamba (gated by $q$) + cross-scale fusion.
6. **U-shaped Decoder**: Gated skip connections + high-resolution boundary refinement + optional uncertainty map.
7. **5-Term Training Objective**: $\mathcal{L}_{\text{Dice+BCE}} + \lambda_b \mathcal{L}_{\text{boundary}} + \lambda_c \mathcal{L}_{\text{consistency}} + \lambda_a \mathcal{L}_{\text{appearance-invariance}} + \lambda_r \mathcal{L}_{\text{regularization}}$.

## Quick Start

### Local Verification (CPU)
```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v
```

### Training on Google Colab
1. Push this repository to GitHub.
2. Open [notebooks/DermKAN_PI_Colab.ipynb](notebooks/DermKAN_PI_Colab.ipynb) in Google Colab (GPU runtime).
3. Update `REPO_URL` and run the cells to download ISIC 2018, train, evaluate, and save weights to Google Drive.
