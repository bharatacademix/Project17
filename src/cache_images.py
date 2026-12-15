"""Pre-decode and resize PlantVillage images into a fast uint8 memmap cache."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


def build_memmap_cache(splits_csv: Path, out_npy: Path, img_size: int = 224) -> None:
    df = pd.read_csv(splits_csv)
    n = len(df)
    out_npy.parent.mkdir(parents=True, exist_ok=True)
    # Use a temporary file then atomically rename upon completion
    tmp_npy = out_npy.with_suffix(".tmp.npy")
    mm = np.lib.format.open_memmap(
        str(tmp_npy), mode="w+", dtype=np.uint8, shape=(n, 3, img_size, img_size)
    )
    for idx, fp in enumerate(df["filepath"]):
        bgr = cv2.imread(str(fp), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"Failed to read {fp}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if rgb.shape[0] != img_size or rgb.shape[1] != img_size:
            rgb = cv2.resize(rgb, (img_size, img_size), interpolation=cv2.INTER_AREA)
        mm[idx] = np.transpose(rgb, (2, 0, 1))
        if (idx + 1) % 5000 == 0:
            print(f"Cached {idx + 1}/{n} images...", flush=True)
    mm.flush()
    del mm
    tmp_npy.replace(out_npy)
    print(f"Finished caching {n} images to {out_npy}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build 224x224 uint8 memmap cache")
    parser.add_argument(
        "--splits-csv",
        type=Path,
        default=Path("/Users/pramod/Desktop/Project 17/outputs/splits_5fold.csv"),
    )
    parser.add_argument(
        "--out-npy",
        type=Path,
        default=Path("/Users/pramod/Desktop/Project 17/outputs/pv_224_uint8.npy"),
    )
    args = parser.parse_args()
    build_memmap_cache(args.splits_csv, args.out_npy)
