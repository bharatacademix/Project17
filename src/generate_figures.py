"""Generate publication-grade 300-DPI Origin-style figures for Springer LNNS."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

from utils import load_json

# Global publication styling (clean, high-DPI, crisp sans-serif)
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.labelweight": "bold",
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.0,
        "axes.linewidth": 1.0,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    }
)

SHORT_CLASS_NAMES = {
    "Pepper,_bell___Bacterial_spot": "Pepper Bact. Spot",
    "Pepper,_bell___healthy": "Pepper Healthy",
    "Potato___Early_blight": "Potato Early Blight",
    "Potato___Late_blight": "Potato Late Blight",
    "Potato___healthy": "Potato Healthy",
    "Tomato___Bacterial_spot": "Tomato Bact. Spot",
    "Tomato___Early_blight": "Tomato Early Blight",
    "Tomato___Late_blight": "Tomato Late Blight",
    "Tomato___Leaf_Mold": "Tomato Leaf Mold",
    "Tomato___Septoria_leaf_spot": "Tomato Septoria",
    "Tomato___Spider_mites Two-spotted_spider_mite": "Tomato Spider Mites",
    "Tomato___Target_Spot": "Tomato Target Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": "Tomato TYLCV",
    "Tomato___Tomato_mosaic_virus": "Tomato Mosaic",
    "Tomato___healthy": "Tomato Healthy",
}

DISPLAY_MODEL_NAMES = {
    "mobilenetv2_baseline": "MobileNetV2 (Baseline)",
    "mobilenetv2_ca": "MobileNetV2 + CA",
    "mobilenetv2_sa": "MobileNetV2 + SA",
    "mobilenetv2_cbam": "MobileNetV2 + Final CBAM",
    "ms_cbam_mobilenetv2_stage1_only": "MS-CBAM (Phase 1 Only)",
    "ms_cbam_mobilenetv2": "MS-CBAM-MobileNetV2 (Ours)",
    "shufflenetv2": "ShuffleNetV2 1.0x",
    "mobilenetv3_large": "MobileNetV3-Large",
    "efficientnet_b0": "EfficientNet-B0",
    "densenet121": "DenseNet-121",
    "resnet50": "ResNet-50",
    "convnext_tiny": "ConvNeXt-Tiny",
}


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    fc: str,
    ec: str = "#1F2937",
    fontsize: float = 8.0,
    bold: bool = False,
) -> None:
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.04",
        facecolor=fc,
        edgecolor=ec,
        linewidth=1.1,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight="bold" if bold else "normal",
        color="#111827",
    )


def _arrow(ax: plt.Axes, x1: float, y1: float, x2: float, y2: float) -> None:
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>", lw=1.2, color="#374151", shrinkA=0, shrinkB=0),
    )


def make_fig1_architecture(out_dir: Path) -> None:
    """Draw clean vector diagram of Proposed MS-CBAM-MobileNetV2 architecture."""
    fig, ax = plt.subplots(figsize=(10.5, 4.0))
    ax.set_xlim(0, 14.2)
    ax.set_ylim(0, 4.9)
    ax.axis("off")

    # Main backbone flow (top row)
    _draw_box(ax, 0.2, 2.7, 1.45, 1.15, "Input Leaf\n224×224×3", "#E0F2FE", "#0284C7", bold=True)
    _arrow(ax, 1.67, 3.27, 2.15, 3.27)

    _draw_box(ax, 2.17, 2.7, 2.0, 1.15, "MobileNetV2\nStage 1–2 (Blk 0–13)\n14×14×96", "#DBEAFE", "#1D4ED8")
    _arrow(ax, 4.19, 3.27, 4.67, 3.27)

    _draw_box(ax, 4.69, 2.7, 1.75, 1.15, "Res-CBAM 2\n(r=8, 7×7, γ=0.20)\n14×14×96", "#FEF3C7", "#D97706", bold=True, fontsize=7.5)
    _arrow(ax, 6.46, 3.27, 6.94, 3.27)

    _draw_box(ax, 6.96, 2.7, 2.0, 1.15, "MobileNetV2\nStage 3 (Blk 14–18)\n7×7×1280", "#DBEAFE", "#1D4ED8")
    _arrow(ax, 8.98, 3.27, 9.46, 3.27)

    _draw_box(ax, 9.48, 2.7, 1.85, 1.15, "Res-CBAM 3\n(r=8, 7×7, γ=0.50)\n+ Grad-CAM", "#FDE68A", "#B45309", bold=True, fontsize=7.5)
    _arrow(ax, 11.35, 3.27, 11.83, 3.27)

    _draw_box(ax, 11.85, 2.7, 2.05, 1.15, "GAP (1280-d)\nDropout (0.3)\n→ Linear Head", "#FCE7F3", "#BE185D", bold=True, fontsize=7.5)

    # Classification output
    _arrow(ax, 12.88, 2.68, 12.88, 2.05)
    _draw_box(ax, 11.75, 0.95, 2.25, 1.08, "Softmax Prediction\n15 Leaf Classes\n+ Lesion Heatmap", "#DCFCE7", "#15803D", bold=True, fontsize=7.8)

    # CBAM inset (bottom-left)
    inset = FancyBboxPatch((0.2, 0.35), 10.6, 1.65, boxstyle="round,pad=0.05", facecolor="#F9FAFB", edgecolor="#9CA3AF", linestyle="--", lw=1.0)
    ax.add_patch(inset)
    ax.text(0.38, 1.76, "Residual-Gated Convolutional Block Attention Module (Res-CBAM) Detail", fontsize=8.2, fontweight="bold", color="#374151")
    _draw_box(ax, 0.38, 0.52, 1.65, 1.0, "Feature Map F\n(C × H × W)", "#EFF6FF", "#2563EB", fontsize=7.5)
    _arrow(ax, 2.05, 1.02, 2.45, 1.02)
    _draw_box(ax, 2.47, 0.52, 2.45, 1.0, "Channel Attention M_c(F)\nGAP & GMP → Shared MLP\n→ Sigmoid (1×1×C)", "#FFFBEB", "#D97706", fontsize=7.3)
    _arrow(ax, 4.94, 1.02, 5.34, 1.02)
    _draw_box(ax, 5.36, 0.52, 2.55, 1.0, "Spatial Attention M_s(F_c)\nAvgPool & MaxPool (Ch.)\n→ Conv 7×7 → Sigmoid", "#FFFBEB", "#D97706", fontsize=7.3)
    _arrow(ax, 7.93, 1.02, 8.33, 1.02)
    _draw_box(ax, 8.35, 0.52, 2.25, 1.0, "Residual-Gated Output\nF' = F + γ·M_s(M_c(F)×F)", "#FEF3C7", "#B45309", fontsize=7.3, bold=True)

    ax.set_title("Proposed Multi-Stage Residual-CBAM MobileNetV2 (MS-CBAM-MobileNetV2) Architecture", pad=8)
    fig.savefig(out_dir / "fig1_architecture.png")
    plt.close(fig)


def make_fig2_phash_pipeline(dedup_stats: Dict[str, Any], out_dir: Path) -> None:
    """Draw leakage-free pHash + Union-Find 5-fold StratifiedGroupKFold pipeline."""
    fig, ax = plt.subplots(figsize=(10.5, 3.1))
    ax.set_xlim(0, 13.5)
    ax.set_ylim(0, 3.6)
    ax.axis("off")

    n_tot = dedup_stats["total_images"]
    n_cls = dedup_stats["num_classes"]
    n_grp = dedup_stats["num_unique_groups"]
    n_dup = dedup_stats["images_in_duplicate_clusters"]
    n_leak = dedup_stats["clusters_leaked_under_random_split"]

    n_bits = dedup_stats["hash_bits"]
    th = dedup_stats["hamming_threshold"]
    _draw_box(ax, 0.2, 1.2, 2.1, 1.3, f"Raw PlantVillage\n{n_tot:,} Images\n{n_cls} Classes", "#E0F2FE", "#0369A1", bold=True)
    _arrow(ax, 2.32, 1.85, 2.75, 1.85)

    _draw_box(ax, 2.77, 1.2, 2.3, 1.3, f"{n_bits}-bit D4-Invariant\npHash (8×8 DCT)\nHamming d ≤ {th}", "#EDE9FE", "#6D28D9")
    _arrow(ax, 5.09, 1.85, 5.52, 1.85)

    _draw_box(ax, 5.54, 1.2, 2.45, 1.3, f"Union-Find Clustering\n{n_grp:,} Unique Leaf Groups\n({n_dup:,} Near-Dup Imgs)", "#FEF3C7", "#D97706", bold=True)
    _arrow(ax, 8.01, 1.85, 8.44, 1.85)

    _draw_box(ax, 8.46, 1.2, 2.4, 1.3, "5-Fold Stratified\nGroupKFold (3:1:1)\nZero Cluster Splitting", "#DCFCE7", "#15803D", bold=True)
    _arrow(ax, 10.88, 1.85, 11.31, 1.85)

    _draw_box(ax, 11.33, 1.2, 2.0, 1.3, f"Leakage Prevented!\n{n_leak:,} Clusters Would\nLeak in Random Split", "#FEE2E2", "#B91C1C", bold=True)

    ax.set_title("Perceptual-Hash (pHash) Leakage-Free 5-Fold Cross-Validation Pipeline", pad=6)
    fig.savefig(out_dir / "fig2_phash_pipeline.png")
    plt.close(fig)


def make_fig3_dataset_distribution(splits_csv: Path, out_dir: Path) -> None:
    """Plot raw images vs unique pHash leaf groups across all 15 classes."""
    df = pd.read_csv(splits_csv)
    summary = (
        df.groupby("class_name")
        .agg(raw_count=("filepath", "count"), unique_groups=("group_id", "nunique"))
        .reset_index()
    )
    summary["short_name"] = summary["class_name"].map(lambda c: SHORT_CLASS_NAMES.get(c, c))
    summary = summary.sort_values("raw_count", ascending=True)

    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    y = np.arange(len(summary))
    h = 0.38
    b1 = ax.barh(y + h / 2, summary["raw_count"], height=h, color="#2563EB", label="Total Images")
    b2 = ax.barh(y - h / 2, summary["unique_groups"], height=h, color="#10B981", label="Unique Leaf Groups (pHash)")

    for bar in b1:
        w = bar.get_width()
        ax.text(w + 45, bar.get_y() + bar.get_height() / 2, f"{int(w):,}", va="center", fontsize=7.5, color="#1E3A8A")
    for bar in b2:
        w = bar.get_width()
        ax.text(w + 45, bar.get_y() + bar.get_height() / 2, f"{int(w):,}", va="center", fontsize=7.5, color="#065F46")

    ax.set_yticks(y)
    ax.set_yticklabels(summary["short_name"])
    ax.set_xlabel("Sample / Group Count")
    ax.set_xlim(0, summary["raw_count"].max() * 1.18)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.legend(loc="lower right", frameon=True)
    ax.set_title("PlantVillage 15-Class Distribution: Raw Images vs. Deduplicated Leaf Groups")
    fig.savefig(out_dir / "fig3_dataset_distribution.png")
    plt.close(fig)


def make_fig4_fold_roc(cv_results: Dict[str, Any], out_dir: Path) -> None:
    """Plot fold-wise macro ROC curves with mean ± std band for Proposed vs Baseline."""
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.3), sharey=True)
    colors = ["#2563EB", "#DC2626", "#059669", "#D97706", "#7C3AED"]

    panels = [
        ("ms_cbam_mobilenetv2", "(a) Proposed MS-CBAM-MobileNetV2", axes[0]),
        ("mobilenetv2_baseline", "(b) Baseline MobileNetV2", axes[1]),
    ]
    for model_key, title, ax in panels:
        folds = cv_results["models"][model_key]["folds"]
        tprs = []
        fpr_grid = np.array(folds[0]["roc_fpr"])
        for i, f_res in enumerate(folds):
            tpr = np.array(f_res["roc_tpr"])
            tprs.append(tpr)
            ax.plot(
                fpr_grid,
                tpr,
                lw=1.3,
                alpha=0.8,
                color=colors[i],
                label=f"Fold {i} (AUC = {f_res['macro_auc']:.4f})",
            )
        mean_tpr = np.mean(tprs, axis=0)
        std_tpr = np.std(tprs, axis=0)
        mean_auc = cv_results["models"][model_key]["auc_mean"]
        std_auc = cv_results["models"][model_key]["auc_std"]
        ax.plot(
            fpr_grid,
            mean_tpr,
            color="#111827",
            lw=2.1,
            linestyle="-",
            label=f"Mean ROC (AUC = {mean_auc:.4f} ± {std_auc:.4f})",
        )
        ax.fill_between(
            fpr_grid,
            np.clip(mean_tpr - std_tpr, 0, 1),
            np.clip(mean_tpr + std_tpr, 0, 1),
            color="#9CA3AF",
            alpha=0.25,
            label="±1 Std. Dev.",
        )
        ax.plot([0, 1], [0, 1], "k--", lw=0.9, alpha=0.6)
        ax.set_title(title)
        ax.set_xlabel("False Positive Rate (1 - Specificity)")
        ax.set_xlim(-0.01, 0.30)
        ax.set_ylim(0.75, 1.005)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(loc="lower right", fontsize=7.5, frameon=True)

    axes[0].set_ylabel("True Positive Rate (Sensitivity)")
    fig.suptitle("5-Fold Cross-Validation Macro-Average ROC Curves (Zoomed High-TPR Region)", fontweight="bold", y=1.02)
    fig.savefig(out_dir / "fig4_fold_roc_curves.png")
    plt.close(fig)


def make_fig5_confusion_matrix(cv_results: Dict[str, Any], out_dir: Path) -> None:
    """Plot row-normalized out-of-fold 15x15 confusion matrix for Proposed model."""
    classes = [SHORT_CLASS_NAMES.get(c, c) for c in cv_results["classes"]]
    cm = np.array(cv_results["models"]["ms_cbam_mobilenetv2"]["oof_confusion_matrix"], dtype=np.float64)
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0) * 100.0

    fig, ax = plt.subplots(figsize=(9.5, 8.0))
    im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues", vmin=0, vmax=100)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Class Recall (%)", fontweight="bold")

    ax.set_xticks(np.arange(len(classes)))
    ax.set_yticks(np.arange(len(classes)))
    ax.set_xticklabels(classes, rotation=45, ha="right", fontsize=8.0)
    ax.set_yticklabels(classes, fontsize=8.0)

    for i in range(len(classes)):
        for j in range(len(classes)):
            val = cm_norm[i, j]
            cnt = int(cm[i, j])
            if val >= 0.5 or i == j:
                txt_color = "white" if val > 55 else "#111827"
                lbl = f"{val:.1f}\n({cnt})" if i == j else f"{val:.1f}"
                ax.text(j, i, lbl, ha="center", va="center", color=txt_color, fontsize=6.4)

    ax.set_xlabel("Predicted Disease Class")
    ax.set_ylabel("True Disease Class")
    ax.set_title("5-Fold Out-of-Fold Normalized Confusion Matrix: MS-CBAM-MobileNetV2")
    fig.savefig(out_dir / "fig5_confusion_matrix.png")
    plt.close(fig)


def make_fig6_sota_efficiency(benchmarks: Dict[str, Any], out_dir: Path) -> None:
    """Plot Accuracy vs Latency Pareto frontier and Training/Inference efficiency comparison."""
    sota_keys = [
        "shufflenetv2",
        "mobilenetv2_baseline",
        "mobilenetv3_large",
        "efficientnet_b0",
        "densenet121",
        "resnet50",
        "convnext_tiny",
        "ms_cbam_mobilenetv2",
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.3))

    palette = {
        "shufflenetv2": "#6B7280",
        "mobilenetv2_baseline": "#2563EB",
        "mobilenetv3_large": "#0EA5E9",
        "efficientnet_b0": "#10B981",
        "densenet121": "#8B5CF6",
        "resnet50": "#F59E0B",
        "convnext_tiny": "#EC4899",
        "ms_cbam_mobilenetv2": "#DC2626",
    }

    label_offsets = {
        "shufflenetv2": (18, 0.05),
        "mobilenetv2_baseline": (22, -0.42),
        "ms_cbam_mobilenetv2": (30, -0.05),
        "densenet121": (28, 0.22),
        "resnet50": (26, 0.62),
        "mobilenetv3_large": (15, -0.35),
        "efficientnet_b0": (14, -0.35),
        "convnext_tiny": (-85, -0.45),
    }

    for k in sota_keys:
        if k not in benchmarks:
            continue
        b = benchmarks[k]
        acc = b["metrics"]["accuracy"] * 100.0
        lat = b["latency_cpu_ms"]
        params = b["params_m"]
        marker = "*" if k == "ms_cbam_mobilenetv2" else "o"
        sz = 260 if k == "ms_cbam_mobilenetv2" else max(45, params * 16)
        ax1.scatter(lat, acc, s=sz, color=palette[k], marker=marker, edgecolors="#111827", linewidths=0.9, zorder=4)
        dx, dy = label_offsets.get(k, (10, 0.1))
        ax1.annotate(
            f"{DISPLAY_MODEL_NAMES[k]} ({params:.2f}M)",
            xy=(lat, acc),
            xytext=(lat + dx, acc + dy),
            fontsize=7.0,
            fontweight="bold" if k == "ms_cbam_mobilenetv2" else "normal",
            arrowprops=dict(arrowstyle="-", lw=0.6, color="#6B7280", shrinkA=0, shrinkB=4),
            zorder=5,
        )

    ax1.axhline(95.0, color="#DC2626", linestyle="--", lw=1.0, alpha=0.7, label="95% Target Threshold")
    ax1.set_xlim(0, 290)
    ax1.set_ylim(94.8, 99.65)
    ax1.set_xlabel("CPU Inference Latency (ms / image)")
    ax1.set_ylabel("Leakage-Free Test Accuracy (%)")
    ax1.set_title("(a) Accuracy vs. CPU Latency & Parameter Size")
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(loc="lower right", frameon=True)

    # Panel (b): Training time (min) & Inference Latency (ms)
    present = [k for k in sota_keys if k in benchmarks]
    names = [DISPLAY_MODEL_NAMES[k].replace(" (Ours)", "\n(Ours)").replace(" (Baseline)", "\n(Base)") for k in present]
    tr_mins = [benchmarks[k]["train_time_sec"] / 60.0 for k in present]
    lat_ms = [benchmarks[k]["latency_cpu_ms"] for k in present]

    x = np.arange(len(present))
    w = 0.38
    b_tr = ax2.bar(x - w / 2, tr_mins, width=w, color="#2563EB", label="Train Time (min)")
    b_la = ax2.bar(x + w / 2, lat_ms, width=w, color="#F59E0B", label="CPU Latency (ms/img)")
    for bar in b_tr:
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3, f"{bar.get_height():.1f}", ha="center", fontsize=6.8)
    for bar in b_la:
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3, f"{bar.get_height():.1f}", ha="center", fontsize=6.8)

    ax2.set_xticks(x)
    ax2.set_xticklabels(names, rotation=30, ha="right", fontsize=7.5)
    ax2.set_ylabel("Time (min) / Latency (ms)")
    ax2.set_title("(b) Training Time vs. Prediction Latency")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.legend(loc="upper left", frameon=True)

    fig.tight_layout()
    fig.savefig(out_dir / "fig6_sota_pareto_efficiency.png")
    plt.close(fig)


def make_fig7_ablation_and_perclass(
    cv_results: Dict[str, Any], benchmarks: Dict[str, Any], out_dir: Path
) -> None:
    """Plot component ablation study and per-class F1 gain on challenging diseases."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.3))

    abl_keys = [
        "mobilenetv2_baseline",
        "mobilenetv2_ca",
        "mobilenetv2_sa",
        "mobilenetv2_cbam",
        "ms_cbam_mobilenetv2_stage1_only",
        "ms_cbam_mobilenetv2",
    ]
    present = [k for k in abl_keys if k in benchmarks]
    labels = [DISPLAY_MODEL_NAMES[k] for k in present]
    accs = [benchmarks[k]["metrics"]["accuracy"] * 100.0 for k in present]
    f1s = [benchmarks[k]["metrics"]["macro_f1"] * 100.0 for k in present]

    x = np.arange(len(present))
    w = 0.36
    b1 = ax1.bar(x - w / 2, accs, width=w, color="#1D4ED8", label="Test Accuracy (%)")
    b2 = ax1.bar(x + w / 2, f1s, width=w, color="#059669", label="Macro F1 (%)")
    for bar in list(b1) + list(b2):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.35,
            f"{bar.get_height():.2f}",
            ha="center",
            fontsize=6.6,
            rotation=90,
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=25, ha="right", fontsize=7.5)
    ax1.set_ylim(max(70, min(f1s) - 5), 102.0)
    ax1.set_ylabel("Score (%)")
    ax1.set_title("(a) Architectural & Training Strategy Ablation")
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.legend(loc="lower right", frameon=True)

    # Panel (b): Per-class F1 comparison (mean across 5 folds) for visually similar classes
    classes = cv_results["classes"]
    base_f1 = np.mean([f["per_class_f1"] for f in cv_results["models"]["mobilenetv2_baseline"]["folds"]], axis=0) * 100.0
    prop_f1 = np.mean([f["per_class_f1"] for f in cv_results["models"]["ms_cbam_mobilenetv2"]["folds"]], axis=0) * 100.0
    gains = prop_f1 - base_f1
    # Select top 8 classes with lowest baseline F1 or highest gain
    disease_indices = [i for i, c in enumerate(classes) if "healthy" not in c.lower()]
    order = sorted(disease_indices, key=lambda i: base_f1[i])[:8]
    sel_names = [SHORT_CLASS_NAMES.get(classes[i], classes[i]) for i in order]
    sel_base = base_f1[order]
    sel_prop = prop_f1[order]

    y = np.arange(len(order))
    h = 0.36
    ax2.barh(y - h / 2, sel_base, height=h, color="#64748B", label="MobileNetV2 (Baseline)")
    ax2.barh(y + h / 2, sel_prop, height=h, color="#DC2626", label="MS-CBAM-MobileNetV2 (Ours)")
    for idx, (bv, pv) in enumerate(zip(sel_base, sel_prop)):
        ax2.text(max(bv, pv) + 0.4, idx + h / 2, f"{pv:.1f}% ({pv-bv:+.1f})", va="center", fontsize=7.2, color="#991B1B")

    ax2.set_yticks(y)
    ax2.set_yticklabels(sel_names, fontsize=7.8)
    ax2.set_xlim(max(60, sel_base.min() - 6), 106.5)
    ax2.set_xlabel("5-Fold Mean F1-Score (%)")
    ax2.set_title("(b) Per-Class F1 Gains on Visually Challenging Diseases")
    ax2.grid(axis="x", linestyle="--", alpha=0.4)
    ax2.legend(loc="lower right", frameon=True)

    fig.tight_layout()
    fig.savefig(out_dir / "fig7_ablation_and_perclass.png")
    plt.close(fig)


def make_fig8_training_curves(cv_results: Dict[str, Any], out_dir: Path) -> None:
    """Plot Fold-0 and 5-fold mean training/validation convergence across Phase 1 & Phase 2."""
    folds_prop = cv_results["models"]["ms_cbam_mobilenetv2"]["folds"]
    folds_base = cv_results["models"]["mobilenetv2_baseline"]["folds"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0))

    # Align lengths by taking min epoch length across folds
    def _stack(folds: List[Dict[str, Any]], key: str) -> np.ndarray:
        min_len = min(len(f["history"][key]) for f in folds)
        return np.array([f["history"][key][:min_len] for f in folds])

    p_val_acc = _stack(folds_prop, "val_acc") * 100.0
    b_val_acc = _stack(folds_base, "val_acc") * 100.0
    p_tr_acc = _stack(folds_prop, "train_acc") * 100.0

    ep_p = np.arange(1, p_val_acc.shape[1] + 1)
    ep_b = np.arange(1, b_val_acc.shape[1] + 1)

    ax1.plot(ep_p, p_tr_acc.mean(axis=0), "--", color="#F59E0B", lw=1.6, label="Proposed Train Acc")
    ax1.plot(ep_p, p_val_acc.mean(axis=0), "-", color="#DC2626", lw=2.0, label="Proposed Val Acc (Mean)")
    ax1.fill_between(
        ep_p,
        p_val_acc.mean(axis=0) - p_val_acc.std(axis=0),
        p_val_acc.mean(axis=0) + p_val_acc.std(axis=0),
        color="#DC2626",
        alpha=0.16,
    )
    ax1.plot(ep_b, b_val_acc.mean(axis=0), "-", color="#2563EB", lw=1.8, label="Baseline Val Acc (Mean)")
    ax1.fill_between(
        ep_b,
        b_val_acc.mean(axis=0) - b_val_acc.std(axis=0),
        b_val_acc.mean(axis=0) + b_val_acc.std(axis=0),
        color="#2563EB",
        alpha=0.14,
    )
    phase1_len = sum(1 for p in folds_prop[0]["history"]["phase"] if p == 1)
    ax1.axvline(phase1_len + 0.5, color="#374151", linestyle=":", lw=1.2, label="Phase 2 Unfreeze")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_title("(a) 5-Fold Accuracy Convergence (Mean ± 1 Std)")
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(loc="lower right", frameon=True, fontsize=7.5)

    p_tr_loss = _stack(folds_prop, "train_loss")
    p_val_loss = _stack(folds_prop, "val_loss")
    b_val_loss = _stack(folds_base, "val_loss")

    ax2.plot(ep_p, p_tr_loss.mean(axis=0), "--", color="#F59E0B", lw=1.6, label="Proposed Train Loss")
    ax2.plot(ep_p, p_val_loss.mean(axis=0), "-", color="#DC2626", lw=2.0, label="Proposed Val Loss (Mean)")
    ax2.plot(ep_b, b_val_loss.mean(axis=0), "-", color="#2563EB", lw=1.8, label="Baseline Val Loss (Mean)")
    ax2.axvline(phase1_len + 0.5, color="#374151", linestyle=":", lw=1.2, label="Phase 2 Unfreeze")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Cross-Entropy Loss (Label Smoothing)")
    ax2.set_title("(b) 5-Fold Loss Convergence")
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(loc="upper right", frameon=True, fontsize=7.5)

    fig.tight_layout()
    fig.savefig(out_dir / "fig8_training_curves.png")
    plt.close(fig)


def make_fig9_gradcam_groundtruth(npz_path: Path, out_dir: Path) -> None:
    """Plot Grad-CAM vs lesion ground-truth mask comparison grid."""
    data = np.load(npz_path, allow_pickle=True)
    cases = list(data["cases"])
    # Show up to 5 representative cases (4 PlantVillage + 1 Field PlantDoc)
    selected = cases[:4] + ([cases[-1]] if len(cases) > 4 else [])
    n_rows = len(selected)

    fig, axes = plt.subplots(n_rows, 4, figsize=(10.2, 2.35 * n_rows))
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    col_titles = [
        "Input Leaf Image",
        "Lesion Ground-Truth Mask",
        "Baseline Grad-CAM",
        "Proposed MS-CBAM Grad-CAM",
    ]

    for r, case in enumerate(selected):
        rgb = case["rgb"]
        mask = case["lesion_mask"]
        cam_b = case["cam_base"]
        cam_p = case["cam_prop"]

        # Mask overlay in bright magenta/red on desaturated leaf
        mask_vis = rgb.copy()
        contour_mask = (mask * 255).astype(np.uint8)
        contours, _ = cv2.findContours(contour_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        overlay_mask = rgb.copy()
        overlay_mask[mask > 0] = (0.45 * overlay_mask[mask > 0] + 0.55 * np.array([220, 38, 38])).astype(np.uint8)
        cv2.drawContours(overlay_mask, contours, -1, (255, 255, 0), 1)

        def _cam_overlay(cam: np.ndarray) -> np.ndarray:
            hm = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
            hm = cv2.cvtColor(hm, cv2.COLOR_BGR2RGB)
            return cv2.addWeighted(rgb, 0.52, hm, 0.48, 0)

        imgs = [rgb, overlay_mask, _cam_overlay(cam_b), _cam_overlay(cam_p)]
        short_true = SHORT_CLASS_NAMES.get(case["class_name"], case["class_name"])
        if case.get("is_field", False):
            short_true = f"Field: {short_true}"
        short_base = SHORT_CLASS_NAMES.get(case["base_pred"], case["base_pred"])
        short_prop = SHORT_CLASS_NAMES.get(case["prop_pred"], case["prop_pred"])

        sub_captions = [
            f"True: {short_true}",
            "Phytopathological Lesion ROI",
            f"Pred: {short_base} ({case['base_conf']*100:.1f}%)" if case["base_pred"] != "N/A" else "Field Test Sample",
            f"Pred: {short_prop} ({case['prop_conf']*100:.1f}%)",
        ]

        for c in range(4):
            ax = axes[r, c]
            ax.imshow(imgs[c])
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(col_titles[c], fontsize=9.5, fontweight="bold", pad=6)
            ax.set_xlabel(sub_captions[c], fontsize=7.6, labelpad=3)

    fig.suptitle(
        "Qualitative Grad-CAM Comparison Against Phytopathological Lesion Ground-Truth Masks",
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(out_dir / "fig9_gradcam_groundtruth.png")
    plt.close(fig)


def generate_all(outputs_dir: Path, fig_dir: Path) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    dedup_stats = load_json(outputs_dir / "dedup_stats.json")
    cv_results = load_json(outputs_dir / "cv_results.json")
    benchmarks = load_json(outputs_dir / "benchmarks_fold0.json")

    make_fig1_architecture(fig_dir)
    make_fig2_phash_pipeline(dedup_stats, fig_dir)
    make_fig3_dataset_distribution(outputs_dir / "splits_5fold.csv", fig_dir)
    make_fig4_fold_roc(cv_results, fig_dir)
    make_fig5_confusion_matrix(cv_results, fig_dir)
    make_fig6_sota_efficiency(benchmarks, fig_dir)
    make_fig7_ablation_and_perclass(cv_results, benchmarks, fig_dir)
    make_fig8_training_curves(cv_results, fig_dir)

    npz_path = outputs_dir / "xai_visual_cases.npz"
    if npz_path.exists():
        make_fig9_gradcam_groundtruth(npz_path, fig_dir)
    print(f"All figures generated in {fig_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate publication figures")
    parser.add_argument(
        "--outputs-dir", type=Path, default=Path("/Users/pramod/Desktop/Project 17/outputs")
    )
    parser.add_argument(
        "--fig-dir", type=Path, default=Path("/Users/pramod/Desktop/Project 17/paper/figures")
    )
    args = parser.parse_args()
    generate_all(args.outputs_dir, args.fig_dir)
