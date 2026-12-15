"""Dataset and augmentation pipelines for PlantVillage and field-acquired PlantDoc."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def get_transforms(train: bool = True, img_size: int = 224) -> transforms.Compose:
    """Return preprocessing transforms for image-path datasets (PlantDoc / inference)."""
    if train:
        return transforms.Compose(
            [
                transforms.Resize((img_size, img_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def apply_gpu_batch_augmentations(x: torch.Tensor) -> torch.Tensor:
    """Apply fast tensor-level flips, 90-deg rotations, and photometric jitter on device."""
    if torch.rand(1).item() < 0.5:
        x = torch.flip(x, dims=(3,))
    if torch.rand(1).item() < 0.5:
        x = torch.flip(x, dims=(2,))
    k = int(torch.randint(0, 4, (1,)).item())
    if k > 0:
        x = torch.rot90(x, k, dims=(2, 3))
    bs = x.size(0)
    scale = torch.empty((bs, 1, 1, 1), device=x.device).uniform_(0.85, 1.15)
    shift = torch.empty((bs, 1, 1, 1), device=x.device).uniform_(-0.12, 0.12)
    return x * scale + shift


def normalize_uint8_batch(
    x_u8: torch.Tensor,
    mean_t: torch.Tensor,
    std_t: torch.Tensor,
) -> torch.Tensor:
    """Convert [B, 3, H, W] uint8 tensor on device to ImageNet-normalized float32."""
    return (x_u8.float().div_(255.0) - mean_t) / std_t


class MemmapLeafDataset(Dataset):
    """Zero-decode dataset backed by pre-resized uint8 numpy memmap."""

    def __init__(self, row_indices: np.ndarray, labels: np.ndarray, memmap_path: Path) -> None:
        self.row_indices = row_indices.astype(np.int64)
        self.labels = labels.astype(np.int64)
        self.mm = np.load(str(memmap_path), mmap_mode="r")

    def __len__(self) -> int:
        return len(self.row_indices)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        arr = np.array(self.mm[self.row_indices[idx]], copy=True)
        return torch.from_numpy(arr), int(self.labels[idx])


class LeafDataset(Dataset):
    """PyTorch Dataset backed by a splits DataFrame (reading images from disk)."""

    def __init__(self, df: pd.DataFrame, transform: transforms.Compose) -> None:
        self.filepaths = df["filepath"].tolist()
        self.labels = df["label"].astype(int).tolist()
        self.transform = transform

    def __len__(self) -> int:
        return len(self.filepaths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img = Image.open(self.filepaths[idx]).convert("RGB")
        tensor = self.transform(img)
        return tensor, self.labels[idx]


PLANTDOC_TO_PV_MAP: Dict[str, str] = {
    "Bell_pepper leaf spot": "Pepper,_bell___Bacterial_spot",
    "Bell_pepper leaf": "Pepper,_bell___healthy",
    "Potato leaf early blight": "Potato___Early_blight",
    "Potato leaf late blight": "Potato___Late_blight",
    "Potato leaf": "Potato___healthy",
    "Tomato leaf bacterial spot": "Tomato___Bacterial_spot",
    "Tomato Early blight leaf": "Tomato___Early_blight",
    "Tomato leaf late blight": "Tomato___Late_blight",
    "Tomato mold leaf": "Tomato___Leaf_Mold",
    "Tomato Septoria leaf spot": "Tomato___Septoria_leaf_spot",
    "Tomato two spotted spider mites leaf": "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato leaf yellow virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato leaf mosaic virus": "Tomato___Tomato_mosaic_virus",
    "Tomato leaf": "Tomato___healthy",
}


def build_plantdoc_dataframe(
    plantdoc_root: Path, pv_class_to_idx: Dict[str, int]
) -> pd.DataFrame:
    """Collect field-acquired PlantDoc images that align with the 15-class taxonomy."""
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    rows: List[Dict[str, object]] = []
    for split_name in ("train", "test"):
        split_dir = plantdoc_root / split_name
        if not split_dir.exists():
            continue
        for cls_dir in sorted(split_dir.iterdir()):
            if not cls_dir.is_dir():
                continue
            pv_name = PLANTDOC_TO_PV_MAP.get(cls_dir.name)
            if pv_name is None or pv_name not in pv_class_to_idx:
                continue
            label = pv_class_to_idx[pv_name]
            for fp in sorted(cls_dir.iterdir()):
                if fp.suffix.lower() in exts:
                    rows.append(
                        {
                            "filepath": str(fp),
                            "plantdoc_class": cls_dir.name,
                            "class_name": pv_name,
                            "label": label,
                            "split": split_name,
                        }
                    )
    return pd.DataFrame(rows)
