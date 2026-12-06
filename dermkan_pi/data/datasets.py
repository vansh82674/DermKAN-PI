"""Dataset loaders, patient/source-aware splitting, and ISIC 2018 downloader."""

from __future__ import annotations

import csv
import os
import random
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import Dataset

from .perturbations import AppearanceNormalizer, ImageFormationPerturbation

ISIC2018_URLS = {
    "train_images": "https://isic-archive.s3.amazonaws.com/challenges/2018/ISIC2018_Task1-2_Training_Input.zip",
    "train_masks": "https://isic-archive.s3.amazonaws.com/challenges/2018/ISIC2018_Task1_Training_GroundTruth.zip",
    "val_images": "https://isic-archive.s3.amazonaws.com/challenges/2018/ISIC2018_Task1-2_Validation_Input.zip",
    "val_masks": "https://isic-archive.s3.amazonaws.com/challenges/2018/ISIC2018_Task1_Validation_GroundTruth.zip",
}

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def download_isic2018(data_root: str | Path, include_val: bool = True) -> Path:
    """Directly downloads and extracts ISIC 2018 Task 1 images & masks from official S3."""
    root = Path(data_root)
    root.mkdir(parents=True, exist_ok=True)

    keys = ["train_images", "train_masks"]
    if include_val:
        keys.extend(["val_images", "val_masks"])

    for key in keys:
        url = ISIC2018_URLS[key]
        zip_path = root / f"{key}.zip"
        if not zip_path.exists():
            print(f"Downloading {key} from {url} ...")
            urllib.request.urlretrieve(url, zip_path)
        print(f"Extracting {zip_path.name} ...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(root)

    return root


def _strip_mask_suffix(stem: str) -> str:
    lower = stem.lower()
    for suffix in ("_segmentation", "_mask", "_lesion", "-mask"):
        if lower.endswith(suffix):
            return stem[: -len(suffix)]
    return stem


def discover_image_mask_pairs(
    data_root: str | Path,
    img_dir_candidates: Sequence[str] = (
        "ISIC2018_Task1-2_Training_Input",
        "ISBI2016_ISIC_Part1_Training_Data",
        "ISBI2016_ISIC_Part1_Test_Data",
        "ISIC-2017_Training_Data",
        "images",
        "imgs",
        "train_images",
    ),
    mask_dir_candidates: Sequence[str] = (
        "ISIC2018_Task1_Training_GroundTruth",
        "ISBI2016_ISIC_Part1_Training_GroundTruth",
        "ISBI2016_ISIC_Part1_Test_GroundTruth",
        "ISIC-2017_Training_Part1_GroundTruth",
        "masks",
        "gt",
        "train_masks",
    ),
) -> List[Tuple[Path, Path, str]]:
    """Discovers (image_path, mask_path, sample_id) pairs under data_root."""
    root = Path(data_root)
    img_dir: Optional[Path] = None
    mask_dir: Optional[Path] = None

    for c in img_dir_candidates:
        if (root / c).is_dir():
            img_dir = root / c
            break
    for c in mask_dir_candidates:
        if (root / c).is_dir():
            mask_dir = root / c
            break

    if img_dir is None or mask_dir is None:
        raise FileNotFoundError(
            f"Could not locate image/mask directories in {root}. "
            f"Checked images={img_dir_candidates}, masks={mask_dir_candidates}"
        )

    mask_map: Dict[str, Path] = {}
    for p in sorted(mask_dir.iterdir()):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            key = _strip_mask_suffix(p.stem)
            mask_map[key] = p

    pairs: List[Tuple[Path, Path, str]] = []
    for p in sorted(img_dir.iterdir()):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            sid = p.stem
            if sid in mask_map:
                pairs.append((p, mask_map[sid], sid))

    if not pairs:
        raise RuntimeError(f"No matching image-mask pairs found in {img_dir} and {mask_dir}.")
    return pairs


def _load_patient_groups(
    pairs: List[Tuple[Path, Path, str]],
    metadata_csv: Optional[str | Path] = None,
) -> List[str]:
    """Maps each sample to a patient/lesion group ID to prevent data leakage."""
    id_to_group: Dict[str, str] = {}
    if metadata_csv is not None and Path(metadata_csv).is_file():
        with open(metadata_csv, "r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                img_id = row.get("image") or row.get("image_id") or row.get("isic_id")
                grp = row.get("lesion_id") or row.get("patient_id") or img_id
                if img_id and grp:
                    id_to_group[img_id.strip()] = grp.strip()

    return [id_to_group.get(sid, sid) for _, _, sid in pairs]


def create_patient_aware_splits(
    pairs: List[Tuple[Path, Path, str]],
    val_split: float = 0.15,
    test_split: float = 0.15,
    seed: int = 42,
    metadata_csv: Optional[str | Path] = None,
) -> Tuple[
    List[Tuple[Path, Path, str]],
    List[Tuple[Path, Path, str]],
    List[Tuple[Path, Path, str]],
]:
    """Splits dataset into train/val/test without patient or lesion leakage."""
    groups = _load_patient_groups(pairs, metadata_csv=metadata_csv)
    indices = np.arange(len(pairs))

    if test_split > 0:
        gss_test = GroupShuffleSplit(n_splits=1, test_size=test_split, random_state=seed)
        trainval_idx, test_idx = next(gss_test.split(indices, groups=groups))
    else:
        trainval_idx = indices
        test_idx = np.array([], dtype=int)

    if val_split > 0 and len(trainval_idx) > 1:
        adj_val = val_split / max(1e-6, 1.0 - test_split)
        adj_val = min(0.5, max(0.05, adj_val))
        tv_groups = [groups[i] for i in trainval_idx]
        gss_val = GroupShuffleSplit(n_splits=1, test_size=adj_val, random_state=seed + 1)
        tr_rel, val_rel = next(gss_val.split(trainval_idx, groups=tv_groups))
        train_idx = trainval_idx[tr_rel]
        val_idx = trainval_idx[val_rel]
    else:
        train_idx = trainval_idx
        val_idx = np.array([], dtype=int)

    train_pairs = [pairs[i] for i in train_idx]
    val_pairs = [pairs[i] for i in val_idx]
    test_pairs = [pairs[i] for i in test_idx]
    return train_pairs, val_pairs, test_pairs


class ISICDataset(Dataset):
    """PyTorch Dataset for ISIC / PH2 skin lesion segmentation with paired views."""

    def __init__(
        self,
        pairs: List[Tuple[Path, Path, str]],
        image_size: int = 256,
        is_train: bool = True,
        use_appearance_norm: bool = True,
        hair_suppression: bool = False,
        perturbation_cfg: Optional[Dict] = None,
    ) -> None:
        self.pairs = pairs
        self.image_size = image_size
        self.is_train = is_train
        self.normalizer = (
            AppearanceNormalizer(hair_suppression=hair_suppression)
            if use_appearance_norm
            else None
        )
        pcfg = perturbation_cfg or {}
        self.perturbation = (
            ImageFormationPerturbation(
                prob=pcfg.get("prob", 0.9),
                illumination_prob=pcfg.get("illumination_prob", 0.8),
                color_cast_prob=pcfg.get("color_cast_prob", 0.8),
                hair_occlusion_prob=pcfg.get("hair_occlusion_prob", 0.6),
                blur_noise_prob=pcfg.get("blur_noise_prob", 0.6),
            )
            if is_train
            else None
        )

    def __len__(self) -> int:
        return len(self.pairs)

    def _geometric_augment(
        self, img: torch.Tensor, mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if random.random() < 0.5:
            img = torch.flip(img, dims=[-1])
            mask = torch.flip(mask, dims=[-1])
        if random.random() < 0.5:
            img = torch.flip(img, dims=[-2])
            mask = torch.flip(mask, dims=[-2])
        k = random.randint(0, 3)
        if k > 0:
            img = torch.rot90(img, k, dims=[-2, -1])
            mask = torch.rot90(mask, k, dims=[-2, -1])
        return img, mask

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor | str]:
        img_path, mask_path, sid = self.pairs[idx]

        img_pil = Image.open(img_path).convert("RGB").resize(
            (self.image_size, self.image_size), Image.BILINEAR
        )
        mask_pil = Image.open(mask_path).convert("L").resize(
            (self.image_size, self.image_size), Image.NEAREST
        )

        img_np = np.asarray(img_pil, dtype=np.float32) / 255.0
        mask_np = (np.asarray(mask_pil, dtype=np.float32) > 127.5).astype(np.float32)

        img = torch.from_numpy(img_np).permute(2, 0, 1).contiguous()
        mask = torch.from_numpy(mask_np).unsqueeze(0).contiguous()

        if self.is_train:
            img, mask = self._geometric_augment(img, mask)

        img_norm = self.normalizer(img) if self.normalizer is not None else img

        sample: Dict[str, torch.Tensor | str] = {
            "image": img_norm,
            "mask": mask,
            "id": sid,
        }

        if self.is_train and self.perturbation is not None:
            img_pert, valid_mask, nuisance_target = self.perturbation(img_norm)
            sample["image_pert"] = img_pert
            sample["valid_mask"] = valid_mask
            sample["nuisance_target"] = nuisance_target

        return sample
