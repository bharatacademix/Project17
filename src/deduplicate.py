"""Dihedral-invariant perceptual-hash (D4-pHash) clustering and 5-fold group splitting."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from utils import save_json


class UnionFind:
    """Disjoint-set data structure with path compression and union by rank."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def _dct_hash(gray_img: np.ndarray, hash_size: int = 8) -> np.ndarray:
    """Compute DCT perceptual hash bit vector of length hash_size^2."""
    high_freq = hash_size * 4
    resized = cv2.resize(gray_img, (high_freq, high_freq), interpolation=cv2.INTER_AREA).astype(
        np.float32
    )
    dct = cv2.dct(resized)
    low_freq = dct[:hash_size, :hash_size].flatten()
    med = np.median(low_freq[1:])
    return (low_freq > med).astype(np.uint8)


def compute_d4_phash_bits(img_path: Path, hash_size: int = 8) -> Tuple[np.ndarray, np.ndarray]:
    """Compute canonical hash and all 8 dihedral (D4) symmetry hashes for rotation/flip invariance."""
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise RuntimeError(f"Failed to read image: {img_path}")
    rots = [img, np.rot90(img, 1), np.rot90(img, 2), np.rot90(img, 3)]
    all_sym = rots + [np.fliplr(r) for r in rots]
    sym_hashes = np.stack([_dct_hash(s, hash_size=hash_size) for s in all_sym], axis=0)
    return sym_hashes[0], sym_hashes


def bits_to_hex(bits: np.ndarray) -> str:
    """Convert binary array into compact hexadecimal string."""
    return np.packbits(bits).tobytes().hex()


def collect_plantvillage_images(dataset_dir: Path) -> pd.DataFrame:
    """Collect image paths and labels from PlantVillage raw/color directory."""
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    class_dirs = sorted([d for d in dataset_dir.iterdir() if d.is_dir()])
    rows = []
    for label_idx, cls_dir in enumerate(class_dirs):
        files = sorted([p for p in cls_dir.iterdir() if p.suffix.lower() in exts])
        for fp in files:
            rows.append(
                {
                    "filepath": str(fp),
                    "class_name": cls_dir.name,
                    "label": label_idx,
                }
            )
    return pd.DataFrame(rows)


def cluster_near_duplicates(
    df: pd.DataFrame, hash_size: int = 8, hamming_threshold: int = 10
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Cluster near-duplicate leaf captures per class using D4-pHash + Union-Find."""
    n = len(df)
    nbits = hash_size * hash_size
    canon = np.zeros((n, nbits), dtype=np.uint8)
    sym8 = np.zeros((n, 8, nbits), dtype=np.uint8)
    hex_list: List[str] = []

    for idx, fp in enumerate(df["filepath"]):
        c_bits, s_bits = compute_d4_phash_bits(Path(fp), hash_size=hash_size)
        canon[idx] = c_bits
        sym8[idx] = s_bits
        hex_list.append(bits_to_hex(c_bits))

    df = df.copy()
    df["phash_hex"] = hex_list

    uf = UnionFind(n)
    canon_pairs = 0
    d4_pairs = 0

    for _, grp in df.groupby("label"):
        indices = grp.index.to_numpy()
        sub_c = canon[indices]
        sub_s = sym8[indices]
        m = len(indices)
        # Pack bits into uint64 (exact for 64-bit hash) or compare in small chunks
        chunk = 128
        for i in range(0, m, chunk):
            c_chunk = sub_c[i : i + chunk]  # [B, 64]
            # Canonical distance [B, m]
            dc = np.count_nonzero(c_chunk[:, None, :] != sub_c[None, :, :], axis=2)
            # D4-invariant minimum distance over 8 symmetries [B, m]
            dd4 = np.min(
                np.count_nonzero(c_chunk[:, None, None, :] != sub_s[None, :, :, :], axis=3),
                axis=2,
            )
            r_c, c_c = np.where(dc <= hamming_threshold)
            for r_off, c_off in zip(r_c, c_c):
                if indices[i + r_off] < indices[c_off]:
                    canon_pairs += 1

            rows_hit, cols_hit = np.where(dd4 <= hamming_threshold)
            for r_off, c_off in zip(rows_hit, cols_hit):
                g_i = indices[i + r_off]
                g_j = indices[c_off]
                if g_i < g_j:
                    d4_pairs += 1
                    uf.union(int(g_i), int(g_j))

    roots = [uf.find(i) for i in range(n)]
    unique_roots = {r: gid for gid, r in enumerate(sorted(set(roots)))}
    df["group_id"] = [unique_roots[r] for r in roots]

    group_sizes = df["group_id"].value_counts()
    stats: Dict[str, object] = {
        "total_images": int(n),
        "num_classes": int(df["label"].nunique()),
        "num_unique_groups": int(len(unique_roots)),
        "images_in_duplicate_clusters": int(group_sizes[group_sizes > 1].sum()),
        "num_multi_image_clusters": int((group_sizes > 1).sum()),
        "max_cluster_size": int(group_sizes.max()),
        "canonical_pairs_detected": int(canon_pairs),
        "d4_invariant_pairs_detected": int(d4_pairs),
        "hash_bits": int(nbits),
        "hamming_threshold": int(hamming_threshold),
    }
    return df, stats


def build_splits(
    dataset_dir: Path,
    out_csv: Path,
    stats_json: Path,
    n_splits: int = 5,
    hash_size: int = 8,
    hamming_threshold: int = 10,
    seed: int = 42,
) -> pd.DataFrame:
    """Create leakage-free StratifiedGroupKFold and naive StratifiedKFold splits."""
    df = collect_plantvillage_images(dataset_dir)
    df, stats = cluster_near_duplicates(df, hash_size=hash_size, hamming_threshold=hamming_threshold)

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    df["fold"] = -1
    for fold_idx, (_, val_idx) in enumerate(sgkf.split(df, df["label"], groups=df["group_id"])):
        df.loc[val_idx, "fold"] = fold_idx

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    df["random_fold"] = -1
    for fold_idx, (_, val_idx) in enumerate(skf.split(df, df["label"])):
        df.loc[val_idx, "random_fold"] = fold_idx

    leaked_clusters = 0
    for _, grp in df.groupby("group_id"):
        if len(grp) > 1 and grp["random_fold"].nunique() > 1:
            leaked_clusters += 1
    stats["clusters_leaked_under_random_split"] = int(leaked_clusters)
    stats["fold_counts"] = {int(k): int(v) for k, v in df["fold"].value_counts().sort_index().items()}

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    save_json(stats, stats_json)
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="D4-pHash Deduplication & 5-Fold Group Split")
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("/Users/pramod/Desktop/Project 17/data/PlantVillage-Dataset/raw/color"),
    )
    parser.add_argument(
        "--out-csv",
        type=Path,
        default=Path("/Users/pramod/Desktop/Project 17/outputs/splits_5fold.csv"),
    )
    parser.add_argument(
        "--stats-json",
        type=Path,
        default=Path("/Users/pramod/Desktop/Project 17/outputs/dedup_stats.json"),
    )
    parser.add_argument("--hash-size", type=int, default=8)
    parser.add_argument("--threshold", type=int, default=10)
    args = parser.parse_args()
    df_res = build_splits(
        args.dataset_dir,
        args.out_csv,
        args.stats_json,
        hash_size=args.hash_size,
        hamming_threshold=args.threshold,
    )
    print(f"Saved {len(df_res)} rows to {args.out_csv}")
