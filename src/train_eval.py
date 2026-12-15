"""Training, 5-fold CV, ablation, SOTA comparison, and field-dataset evaluation."""

from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataset import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    LeafDataset,
    MemmapLeafDataset,
    apply_gpu_batch_augmentations,
    build_plantdoc_dataframe,
    get_transforms,
    normalize_uint8_batch,
)
from models import CBAMMobileNetV2, build_model
from utils import (
    count_parameters,
    estimate_macs_and_flops,
    get_device,
    load_json,
    measure_inference_latency,
    model_size_mb,
    save_json,
    seed_everything,
)


def split_param_groups(
    model: nn.Module, backbone_lr: float, head_lr: float
) -> List[Dict[str, Any]]:
    """Create differential learning rate parameter groups for fine-tuning."""
    if isinstance(model, CBAMMobileNetV2):
        backbone_params = [
            p
            for mod in (model.stage1, model.stage2, model.stage3)
            for p in mod.parameters()
            if p.requires_grad
        ]
        head_modules = [
            model.cbam1,
            model.cbam2,
            model.cbam3,
            model.head,
        ]
        head_params = [
            p for mod in head_modules if mod is not None for p in mod.parameters() if p.requires_grad
        ]
        groups = []
        if backbone_params:
            groups.append({"params": backbone_params, "lr": backbone_lr})
        if head_params:
            groups.append({"params": head_params, "lr": head_lr})
        return groups

    head_prefixes = ("classifier.", "fc.")
    backbone_params, head_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith(head_prefixes):
            head_params.append(param)
        else:
            backbone_params.append(param)
    groups = []
    if backbone_params:
        groups.append({"params": backbone_params, "lr": backbone_lr})
    if head_params:
        groups.append({"params": head_params, "lr": head_lr})
    return groups


def set_torchvision_backbone_trainable(
    model: nn.Module, model_name: str, trainable: bool
) -> None:
    """Freeze or unfreeze top semantic stages of torchvision SOTA models for Phase 2."""
    head_prefixes = ("classifier.", "fc.")
    top_stage_prefixes = {
        "densenet121": ("features.denseblock4.", "features.norm5."),
        "resnet50": ("layer4.",),
        "convnext_tiny": ("features.6.", "features.7."),
    }
    allowed = top_stage_prefixes.get(model_name, ())
    for name, param in model.named_parameters():
        if name.startswith(head_prefixes):
            param.requires_grad = True
        elif not trainable:
            param.requires_grad = False
        elif allowed:
            param.requires_grad = name.startswith(allowed)
        else:
            param.requires_grad = True


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    device: torch.device,
    is_uint8: bool = False,
    mean_t: Optional[torch.Tensor] = None,
    std_t: Optional[torch.Tensor] = None,
) -> Tuple[float, float]:
    """Run one training or evaluation epoch and return (avg_loss, accuracy)."""
    is_train = optimizer is not None
    model.train() if is_train else model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            if is_uint8:
                images = normalize_uint8_batch(images, mean_t, std_t)
            if is_train:
                images = apply_gpu_batch_augmentations(images)
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            if is_train:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()
            bs = labels.size(0)
            total_loss += float(loss.item()) * bs
            preds = logits.argmax(dim=1)
            correct += int((preds == labels).sum().item())
            total += bs

    return total_loss / max(1, total), correct / max(1, total)


def evaluate_predictions(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    is_uint8: bool = False,
    mean_t: Optional[torch.Tensor] = None,
    std_t: Optional[torch.Tensor] = None,
    perturb_fn: Optional[Any] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (y_true, y_pred, y_prob) arrays over the given DataLoader."""
    model.eval()
    all_true, all_pred, all_prob = [], [], []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            if is_uint8:
                images = normalize_uint8_batch(images, mean_t, std_t)
            if perturb_fn is not None:
                images = perturb_fn(images)
            logits = model(images)
            probs = F.softmax(logits, dim=1).cpu().numpy()
            preds = probs.argmax(axis=1)
            all_true.append(labels.numpy())
            all_pred.append(preds)
            all_prob.append(probs)
    return np.concatenate(all_true), np.concatenate(all_pred), np.concatenate(all_prob, axis=0)


def compute_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray, num_classes: int
) -> Dict[str, Any]:
    """Compute comprehensive classification metrics including macro ROC-AUC."""
    acc = float(accuracy_score(y_true, y_pred))
    macro_p = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    macro_r = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    mcc = float(matthews_corrcoef(y_true, y_pred))
    kappa = float(cohen_kappa_score(y_true, y_pred))

    labels_all = list(range(num_classes))
    per_class_p = precision_score(y_true, y_pred, labels=labels_all, average=None, zero_division=0)
    per_class_r = recall_score(y_true, y_pred, labels=labels_all, average=None, zero_division=0)
    per_class_f1 = f1_score(y_true, y_pred, labels=labels_all, average=None, zero_division=0)

    present_classes = np.unique(y_true)
    if len(present_classes) == num_classes:
        macro_auc = float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro"))
    else:
        aucs = []
        for c in present_classes:
            y_bin = (y_true == c).astype(int)
            if y_bin.sum() > 0 and (1 - y_bin).sum() > 0:
                aucs.append(roc_auc_score(y_bin, y_prob[:, c]))
        macro_auc = float(np.mean(aucs)) if aucs else 0.0

    cm = confusion_matrix(y_true, y_pred, labels=labels_all)

    return {
        "accuracy": acc,
        "macro_precision": macro_p,
        "macro_recall": macro_r,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "mcc": mcc,
        "kappa": kappa,
        "macro_auc": macro_auc,
        "per_class_precision": [float(x) for x in per_class_p],
        "per_class_recall": [float(x) for x in per_class_r],
        "per_class_f1": [float(x) for x in per_class_f1],
        "confusion_matrix": cm.tolist(),
    }


def compute_macro_roc_curve(
    y_true: np.ndarray, y_prob: np.ndarray, num_classes: int, num_points: int = 200
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Compute interpolated macro-average ROC curve (fpr_grid, tpr_mean, macro_auc)."""
    fpr_grid = np.linspace(0.0, 1.0, num_points)
    mean_tpr = np.zeros_like(fpr_grid)
    valid = 0
    for c in range(num_classes):
        y_bin = (y_true == c).astype(int)
        if y_bin.sum() == 0 or (1 - y_bin).sum() == 0:
            continue
        fpr, tpr, _ = roc_curve(y_bin, y_prob[:, c])
        mean_tpr += np.interp(fpr_grid, fpr, tpr)
        valid += 1
    if valid > 0:
        mean_tpr /= valid
    mean_tpr[0] = 0.0
    mean_tpr[-1] = 1.0
    return fpr_grid, mean_tpr, float(np.trapz(mean_tpr, fpr_grid))


def _make_loader(
    df: pd.DataFrame,
    batch_size: int,
    shuffle: bool,
    train: bool,
    memmap_path: Optional[Path],
) -> Tuple[DataLoader, bool]:
    if memmap_path is not None and memmap_path.exists() and "row_idx" in df.columns:
        ds = MemmapLeafDataset(df["row_idx"].to_numpy(), df["label"].to_numpy(), memmap_path)
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=0), True
    ds = LeafDataset(df, get_transforms(train=train))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=0), False


def train_single_run(
    model_name: str,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    num_classes: int,
    device: torch.device,
    batch_size: int = 64,
    phase1_epochs: int = 2,
    phase2_epochs: int = 5,
    seed: int = 42,
    save_ckpt: Optional[Path] = None,
    use_phase2: bool = True,
    init_ckpt: Optional[Path] = None,
    memmap_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Train a model using two-phase transfer learning and evaluate on test_df."""
    seed_everything(seed)
    train_loader, is_u8 = _make_loader(train_df, batch_size, True, True, memmap_path)
    val_loader, _ = _make_loader(val_df, batch_size, False, False, memmap_path)
    test_loader, _ = _make_loader(test_df, batch_size, False, False, memmap_path)

    mean_t = torch.tensor(IMAGENET_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(IMAGENET_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)

    model = build_model(model_name, num_classes=num_classes, pretrained=(init_ckpt is None)).to(device)
    if init_ckpt is not None:
        model.load_state_dict(torch.load(init_ckpt, map_location=device))

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    history: Dict[str, List[float]] = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "phase": [],
    }

    best_val_acc = -1.0
    best_state = copy.deepcopy(model.state_dict())
    train_start = time.perf_counter()

    # Phase 1: Frozen backbone warm-up
    if isinstance(model, CBAMMobileNetV2):
        model.set_backbone_trainable(4)
    else:
        set_torchvision_backbone_trainable(model, model_name, trainable=False)

    opt1 = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=1.2e-3, weight_decay=1e-4
    )
    sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=max(1, phase1_epochs))

    for epoch in range(phase1_epochs):
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, opt1, device, is_u8, mean_t, std_t)
        va_loss, va_acc = run_epoch(model, val_loader, criterion, None, device, is_u8, mean_t, std_t)
        sched1.step()
        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["val_loss"].append(va_loss)
        history["val_acc"].append(va_acc)
        history["phase"].append(1)
        if va_acc > best_val_acc:
            best_val_acc = va_acc
            best_state = copy.deepcopy(model.state_dict())
        print(
            f"[{model_name} | P1 E{epoch+1}/{phase1_epochs}] "
            f"tr_loss={tr_loss:.4f} tr_acc={tr_acc:.4f} val_acc={va_acc:.4f}",
            flush=True,
        )

    # Phase 2: Progressive fine-tuning of top semantic stage with differential learning rates
    if use_phase2 and phase2_epochs > 0:
        if isinstance(model, CBAMMobileNetV2):
            model.set_backbone_trainable(3)
        else:
            set_torchvision_backbone_trainable(model, model_name, trainable=True)

        param_groups = split_param_groups(model, backbone_lr=6e-5, head_lr=4e-4)
        opt2 = torch.optim.AdamW(param_groups, weight_decay=1e-4)
        sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt2, T_max=phase2_epochs, eta_min=1e-6
        )

        patience = 3
        no_improve = 0
        for epoch in range(phase2_epochs):
            tr_loss, tr_acc = run_epoch(model, train_loader, criterion, opt2, device, is_u8, mean_t, std_t)
            va_loss, va_acc = run_epoch(model, val_loader, criterion, None, device, is_u8, mean_t, std_t)
            sched2.step()
            history["train_loss"].append(tr_loss)
            history["train_acc"].append(tr_acc)
            history["val_loss"].append(va_loss)
            history["val_acc"].append(va_acc)
            history["phase"].append(2)
            if va_acc > best_val_acc:
                best_val_acc = va_acc
                best_state = copy.deepcopy(model.state_dict())
                no_improve = 0
            else:
                no_improve += 1
            print(
                f"[{model_name} | P2 E{epoch+1}/{phase2_epochs}] "
                f"tr_loss={tr_loss:.4f} tr_acc={tr_acc:.4f} val_acc={va_acc:.4f} (best={best_val_acc:.4f})",
                flush=True,
            )
            if no_improve >= patience:
                print(f"[{model_name}] Early stopping at P2 epoch {epoch+1}", flush=True)
                break

    train_time_sec = time.perf_counter() - train_start
    model.load_state_dict(best_state)
    if save_ckpt is not None:
        save_ckpt.parent.mkdir(parents=True, exist_ok=True)
        torch.save(best_state, save_ckpt)

    y_true, y_pred, y_prob = evaluate_predictions(model, test_loader, device, is_u8, mean_t, std_t)
    metrics = compute_metrics(y_true, y_pred, y_prob, num_classes)
    fpr_grid, tpr_mean, roc_auc_curve = compute_macro_roc_curve(y_true, y_prob, num_classes)

    total_params, _ = count_parameters(model)
    gmacs, gflops = estimate_macs_and_flops(model)
    sz_mb = model_size_mb(model)
    mps_lat_ms = measure_inference_latency(model, device, batch_size=1)
    cpu_lat_ms = measure_inference_latency(model, torch.device("cpu"), batch_size=1, warmup=5, runs=25)

    return {
        "model_name": model_name,
        "best_val_acc": float(best_val_acc),
        "train_time_sec": float(train_time_sec),
        "epochs_run": len(history["train_loss"]),
        "params_m": float(total_params / 1e6),
        "gmacs": float(gmacs),
        "gflops": float(gflops),
        "size_mb": float(sz_mb),
        "latency_device_ms": float(mps_lat_ms),
        "latency_cpu_ms": float(cpu_lat_ms),
        "metrics": metrics,
        "history": history,
        "roc_fpr": fpr_grid.tolist(),
        "roc_tpr": tpr_mean.tolist(),
        "roc_auc_curve": roc_auc_curve,
        "y_true": y_true.tolist(),
        "y_pred": y_pred.tolist(),
    }


def mcnemar_test(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> Dict[str, float]:
    """Compute continuity-corrected McNemar's test comparing two classifiers."""
    correct_a = pred_a == y_true
    correct_b = pred_b == y_true
    n10 = int(np.sum(correct_a & (~correct_b)))
    n01 = int(np.sum((~correct_a) & correct_b))
    denom = n10 + n01
    if denom == 0:
        return {"n10": n10, "n01": n01, "chi2": 0.0, "p_value": 1.0}
    chi2 = ((abs(n10 - n01) - 1.0) ** 2) / denom if denom >= 25 else ((n10 - n01) ** 2) / denom
    return {"n10": n10, "n01": n01, "chi2": float(chi2), "p_value": float(stats.chi2.sf(chi2, df=1))}


def get_fold_splits(
    df: pd.DataFrame, test_fold: int, fold_col: str = "fold"
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Partition 5 folds into 3 train folds, 1 val fold, and 1 held-out test fold."""
    val_fold = (test_fold + 1) % 5
    test_df = df[df[fold_col] == test_fold].reset_index(drop=True)
    val_df = df[df[fold_col] == val_fold].reset_index(drop=True)
    train_df = df[~df[fold_col].isin([test_fold, val_fold])].reset_index(drop=True)
    return train_df, val_df, test_df


def finalize_cv_summary(
    raw_runs_dir: Path, out_dir: Path, ordered_classes: List[str]
) -> Dict[str, Any]:
    """Aggregate 5-fold runs and compute paired statistical significance tests."""
    num_classes = len(ordered_classes)
    cv_summary: Dict[str, Any] = {"classes": ordered_classes, "models": {}}
    oof_preds: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    for model_name in ("mobilenetv2_baseline", "ms_cbam_mobilenetv2"):
        folds = [load_json(raw_runs_dir / f"{model_name}_fold{f}.json") for f in range(5)]
        accs = [r["metrics"]["accuracy"] for r in folds]
        f1s = [r["metrics"]["macro_f1"] for r in folds]
        precs = [r["metrics"]["macro_precision"] for r in folds]
        recs = [r["metrics"]["macro_recall"] for r in folds]
        aucs = [r["metrics"]["macro_auc"] for r in folds]
        mccs = [r["metrics"]["mcc"] for r in folds]

        y_true_oof = np.concatenate([np.array(r["y_true"]) for r in folds])
        y_pred_oof = np.concatenate([np.array(r["y_pred"]) for r in folds])
        oof_preds[model_name] = (y_true_oof, y_pred_oof)

        cv_summary["models"][model_name] = {
            "acc_mean": float(np.mean(accs)),
            "acc_std": float(np.std(accs, ddof=1)),
            "f1_mean": float(np.mean(f1s)),
            "f1_std": float(np.std(f1s, ddof=1)),
            "prec_mean": float(np.mean(precs)),
            "prec_std": float(np.std(precs, ddof=1)),
            "rec_mean": float(np.mean(recs)),
            "rec_std": float(np.std(recs, ddof=1)),
            "auc_mean": float(np.mean(aucs)),
            "auc_std": float(np.std(aucs, ddof=1)),
            "mcc_mean": float(np.mean(mccs)),
            "mcc_std": float(np.std(mccs, ddof=1)),
            "oof_confusion_matrix": confusion_matrix(
                y_true_oof, y_pred_oof, labels=list(range(num_classes))
            ).tolist(),
            "folds": [
                {
                    "fold": f_idx,
                    "accuracy": r["metrics"]["accuracy"],
                    "macro_f1": r["metrics"]["macro_f1"],
                    "macro_precision": r["metrics"]["macro_precision"],
                    "macro_recall": r["metrics"]["macro_recall"],
                    "macro_auc": r["metrics"]["macro_auc"],
                    "mcc": r["metrics"]["mcc"],
                    "per_class_f1": r["metrics"]["per_class_f1"],
                    "roc_fpr": r["roc_fpr"],
                    "roc_tpr": r["roc_tpr"],
                    "history": r["history"],
                    "train_time_sec": r["train_time_sec"],
                    "params_m": r["params_m"],
                    "gflops": r["gflops"],
                    "size_mb": r["size_mb"],
                    "latency_device_ms": r["latency_device_ms"],
                    "latency_cpu_ms": r["latency_cpu_ms"],
                }
                for f_idx, r in enumerate(folds)
            ],
        }

    base_accs = np.array([f["accuracy"] for f in cv_summary["models"]["mobilenetv2_baseline"]["folds"]])
    prop_accs = np.array([f["accuracy"] for f in cv_summary["models"]["ms_cbam_mobilenetv2"]["folds"]])
    t_stat, p_ttest = stats.ttest_rel(prop_accs, base_accs)
    try:
        w_stat, p_wilcoxon = stats.wilcoxon(prop_accs, base_accs)
    except ValueError:
        w_stat, p_wilcoxon = 0.0, 1.0
    diff = prop_accs - base_accs
    ci_95 = (
        stats.t.interval(0.95, df=len(diff) - 1, loc=np.mean(diff), scale=stats.sem(diff))
        if np.std(diff, ddof=1) > 0
        else (float(np.mean(diff)), float(np.mean(diff)))
    )
    y_t_oof, y_p_base = oof_preds["mobilenetv2_baseline"]
    _, y_p_prop = oof_preds["ms_cbam_mobilenetv2"]
    mcnemar_res = mcnemar_test(y_t_oof, y_p_prop, y_p_base)

    cv_summary["statistical_significance"] = {
        "mean_acc_gain": float(np.mean(diff)),
        "ci_95_low": float(ci_95[0]),
        "ci_95_high": float(ci_95[1]),
        "paired_t_stat": float(t_stat),
        "paired_t_pvalue": float(p_ttest),
        "wilcoxon_stat": float(w_stat),
        "wilcoxon_pvalue": float(p_wilcoxon),
        "mcnemar_oof": mcnemar_res,
    }
    save_json(cv_summary, out_dir / "cv_results.json")
    return cv_summary


def evaluate_stress_robustness(
    te0: pd.DataFrame,
    num_classes: int,
    ckpt_dir: Path,
    memmap_path: Optional[Path],
    device: torch.device,
    out_dir: Path,
) -> None:
    """Evaluate robustness under simulated field corruptions on Fold 0 test set."""
    loader, is_u8 = _make_loader(te0, 64, False, False, memmap_path)
    mean_t = torch.tensor(IMAGENET_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(IMAGENET_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)

    def _illum_shadow(x: torch.Tensor) -> torch.Tensor:
        # Spatial vertical/horizontal illumination gradient + contrast compression
        b, c, h, w = x.shape
        grad = torch.linspace(0.55, 1.25, w, device=x.device).view(1, 1, 1, w)
        return x * grad - 0.15

    def _gaussian_noise(x: torch.Tensor) -> torch.Tensor:
        g = torch.Generator(device=x.device).manual_seed(42)
        return x + torch.randn(x.shape, generator=g, device=x.device) * 0.15

    def _defocus_blur(x: torch.Tensor) -> torch.Tensor:
        return F.avg_pool2d(x, kernel_size=3, stride=1, padding=1)

    def _partial_occlusion(x: torch.Tensor) -> torch.Tensor:
        out = x.clone()
        out[:, :, 64:144, 64:144] = 0.0
        return out

    conditions = {
        "clean": None,
        "illumination_gradient": _illum_shadow,
        "sensor_noise": _gaussian_noise,
        "defocus_blur": _defocus_blur,
        "partial_occlusion": _partial_occlusion,
    }

    stress_res: Dict[str, Dict[str, float]] = {}
    for m_name in ("mobilenetv2_baseline", "mobilenetv2_cbam", "ms_cbam_mobilenetv2"):
        ckpt = ckpt_dir / f"{m_name}_fold0.pt"
        if not ckpt.exists():
            continue
        model = build_model(m_name, num_classes=num_classes, pretrained=False).to(device)
        model.load_state_dict(torch.load(ckpt, map_location=device))
        stress_res[m_name] = {}
        for cond_name, fn in conditions.items():
            yt, yp, _ = evaluate_predictions(model, loader, device, is_u8, mean_t, std_t, perturb_fn=fn)
            stress_res[m_name][cond_name] = float(accuracy_score(yt, yp))
            print(f"[Stress | {m_name} | {cond_name}] acc={stress_res[m_name][cond_name]:.4f}", flush=True)

    save_json(stress_res, out_dir / "stress_robustness.json")


def run_experiments(
    splits_csv: Path,
    plantdoc_dir: Path,
    out_dir: Path,
    stage: str = "all",
    phase1_epochs: int = 2,
    phase2_epochs: int = 5,
    batch_size: int = 64,
    memmap_path: Optional[Path] = None,
) -> None:
    device = get_device(prefer_mps=True)
    print(f"Using compute device: {device}", flush=True)
    df = pd.read_csv(splits_csv)
    df["row_idx"] = np.arange(len(df))
    pv_class_to_idx = {
        row["class_name"]: int(row["label"])
        for _, row in df[["class_name", "label"]].drop_duplicates().iterrows()
    }
    num_classes = len(pv_class_to_idx)
    idx_to_class = {v: k for k, v in pv_class_to_idx.items()}
    ordered_classes = [idx_to_class[i] for i in range(num_classes)]

    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    runs_dir = out_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    if memmap_path is None:
        candidate = out_dir / "pv_224_uint8.npy"
        memmap_path = candidate if candidate.exists() else None
    print(f"Memmap cache: {memmap_path}", flush=True)

    if stage in {"all", "fold0_pair", "cv_all"}:
        target_folds = [0] if stage == "fold0_pair" else list(range(5))
        for model_name in ("mobilenetv2_baseline", "ms_cbam_mobilenetv2"):
            for fold in target_folds:
                run_json = runs_dir / f"{model_name}_fold{fold}.json"
                if run_json.exists():
                    print(f"[SKIP] {run_json.name} already exists.", flush=True)
                    continue
                print(f"\n=== 5-Fold CV: {model_name} | Test Fold {fold} ===", flush=True)
                tr_df, va_df, te_df = get_fold_splits(df, test_fold=fold, fold_col="fold")
                res = train_single_run(
                    model_name=model_name,
                    train_df=tr_df,
                    val_df=va_df,
                    test_df=te_df,
                    num_classes=num_classes,
                    device=device,
                    batch_size=batch_size,
                    phase1_epochs=phase1_epochs,
                    phase2_epochs=phase2_epochs,
                    seed=42 + fold,
                    save_ckpt=ckpt_dir / f"{model_name}_fold{fold}.pt",
                    memmap_path=memmap_path,
                )
                res["fold"] = fold
                save_json(res, run_json)

        if all(
            (runs_dir / f"{m}_fold{f}.json").exists()
            for m in ("mobilenetv2_baseline", "ms_cbam_mobilenetv2")
            for f in range(5)
        ):
            finalize_cv_summary(runs_dir, out_dir, ordered_classes)

    if stage in {"all", "benchmarks"}:
        tr0, va0, te0 = get_fold_splits(df, test_fold=0, fold_col="fold")
        bench_path = out_dir / "benchmarks_fold0.json"
        benchmarks: Dict[str, Any] = load_json(bench_path) if bench_path.exists() else {}

        for m_key in ("mobilenetv2_baseline", "ms_cbam_mobilenetv2"):
            r_path = runs_dir / f"{m_key}_fold0.json"
            if r_path.exists():
                r0 = load_json(r_path)
                benchmarks[m_key] = {k: v for k, v in r0.items() if k not in {"y_true", "y_pred"}}

        benchmark_models = [
            ("mobilenetv2_ca", True),
            ("mobilenetv2_sa", True),
            ("mobilenetv2_cbam", True),
            ("ms_cbam_mobilenetv2_stage1_only", False),
            ("shufflenetv2", True),
            ("mobilenetv3_large", True),
            ("efficientnet_b0", True),
            ("densenet121", True),
            ("resnet50", True),
            ("convnext_tiny", True),
        ]
        for tag, use_p2 in benchmark_models:
            if tag in benchmarks:
                print(f"[SKIP] Benchmark {tag} already recorded.", flush=True)
                continue
            actual_model = "ms_cbam_mobilenetv2" if tag == "ms_cbam_mobilenetv2_stage1_only" else tag
            run_bs = 32 if actual_model in {"densenet121", "resnet50", "convnext_tiny"} else batch_size
            print(f"\n=== Fold 0 Benchmark / Ablation: {tag} (bs={run_bs}) ===", flush=True)
            r = train_single_run(
                model_name=actual_model,
                train_df=tr0,
                val_df=va0,
                test_df=te0,
                num_classes=num_classes,
                device=device,
                batch_size=run_bs,
                phase1_epochs=phase1_epochs,
                phase2_epochs=phase2_epochs if use_p2 else 0,
                seed=42,
                save_ckpt=ckpt_dir / f"{tag}_fold0.pt",
                use_phase2=use_p2,
                memmap_path=memmap_path,
            )
            r["tag"] = tag
            benchmarks[tag] = {k: v for k, v in r.items() if k not in {"y_true", "y_pred"}}
            save_json(benchmarks, bench_path)
            if device.type == "mps":
                torch.mps.empty_cache()

        leak_path = out_dir / "leakage_comparison.json"
        if not leak_path.exists():
            print("\n=== Leakage Quantification: Naive Random Split Fold 0 ===", flush=True)
            tr_rand, va_rand, te_rand = get_fold_splits(df, test_fold=0, fold_col="random_fold")
            rand_res = train_single_run(
                model_name="ms_cbam_mobilenetv2",
                train_df=tr_rand,
                val_df=va_rand,
                test_df=te_rand,
                num_classes=num_classes,
                device=device,
                batch_size=batch_size,
                phase1_epochs=phase1_epochs,
                phase2_epochs=phase2_epochs,
                seed=42,
                memmap_path=memmap_path,
            )
            leakage_comparison = {
                "random_split_acc": rand_res["metrics"]["accuracy"],
                "random_split_f1": rand_res["metrics"]["macro_f1"],
                "phash_grouped_acc": benchmarks["ms_cbam_mobilenetv2"]["metrics"]["accuracy"],
                "phash_grouped_f1": benchmarks["ms_cbam_mobilenetv2"]["metrics"]["macro_f1"],
                "inflation_acc_pp": (
                    rand_res["metrics"]["accuracy"] - benchmarks["ms_cbam_mobilenetv2"]["metrics"]["accuracy"]
                )
                * 100.0,
            }
            save_json(leakage_comparison, leak_path)

        evaluate_stress_robustness(te0, num_classes, ckpt_dir, memmap_path, device, out_dir)

    if stage in {"all", "field"}:
        print("\n=== Field-Acquired Dataset Evaluation (PlantDoc) ===", flush=True)
        pd_df = build_plantdoc_dataframe(plantdoc_dir, pv_class_to_idx)
        pd_train = pd_df[pd_df["split"] == "train"].reset_index(drop=True)
        pd_test = pd_df[pd_df["split"] == "test"].reset_index(drop=True)
        pd_test_loader = DataLoader(
            LeafDataset(pd_test, get_transforms(train=False)),
            batch_size=32,
            shuffle=False,
            num_workers=0,
        )

        field_results: Dict[str, Any] = {
            "total_images": int(len(pd_df)),
            "train_images": int(len(pd_train)),
            "test_images": int(len(pd_test)),
            "num_overlapping_classes": int(pd_df["label"].nunique()),
            "zero_shot": {},
            "field_adapted": {},
            "pv_to_field_adapted": {},
        }

        for m_name in ("mobilenetv2_baseline", "ms_cbam_mobilenetv2"):
            m = build_model(m_name, num_classes=num_classes, pretrained=False).to(device)
            m.load_state_dict(torch.load(ckpt_dir / f"{m_name}_fold0.pt", map_location=device))
            yt, yp, yprob = evaluate_predictions(m, pd_test_loader, device)
            field_results["zero_shot"][m_name] = compute_metrics(yt, yp, yprob, num_classes)

        pd_tr_sub = pd_train.sample(frac=0.85, random_state=42)
        pd_va_sub = pd_train.drop(pd_tr_sub.index).reset_index(drop=True)
        pd_tr_sub = pd_tr_sub.reset_index(drop=True)

        for m_name in ("mobilenetv2_baseline", "efficientnet_b0", "resnet50", "ms_cbam_mobilenetv2"):
            print(f"--- Field-Adapted PlantDoc (ImageNet init): {m_name} ---", flush=True)
            r_pd = train_single_run(
                model_name=m_name,
                train_df=pd_tr_sub,
                val_df=pd_va_sub,
                test_df=pd_test,
                num_classes=num_classes,
                device=device,
                batch_size=32,
                phase1_epochs=4,
                phase2_epochs=16,
                seed=42,
            )
            field_results["field_adapted"][m_name] = {
                "accuracy": r_pd["metrics"]["accuracy"],
                "macro_precision": r_pd["metrics"]["macro_precision"],
                "macro_recall": r_pd["metrics"]["macro_recall"],
                "macro_f1": r_pd["metrics"]["macro_f1"],
                "macro_auc": r_pd["metrics"]["macro_auc"],
                "params_m": r_pd["params_m"],
                "latency_cpu_ms": r_pd["latency_cpu_ms"],
            }

        for m_name in ("mobilenetv2_baseline", "ms_cbam_mobilenetv2"):
            print(f"--- Field-Adapted PlantDoc (PlantVillage-pretrained): {m_name} ---", flush=True)
            r_pv_pd = train_single_run(
                model_name=m_name,
                train_df=pd_tr_sub,
                val_df=pd_va_sub,
                test_df=pd_test,
                num_classes=num_classes,
                device=device,
                batch_size=32,
                phase1_epochs=3,
                phase2_epochs=15,
                seed=42,
                save_ckpt=ckpt_dir / f"{m_name}_plantdoc.pt",
                init_ckpt=ckpt_dir / f"{m_name}_fold0.pt",
            )
            field_results["pv_to_field_adapted"][m_name] = {
                "accuracy": r_pv_pd["metrics"]["accuracy"],
                "macro_precision": r_pv_pd["metrics"]["macro_precision"],
                "macro_recall": r_pv_pd["metrics"]["macro_recall"],
                "macro_f1": r_pv_pd["metrics"]["macro_f1"],
                "macro_auc": r_pv_pd["metrics"]["macro_auc"],
                "params_m": r_pv_pd["params_m"],
                "latency_cpu_ms": r_pv_pd["latency_cpu_ms"],
            }

        save_json(field_results, out_dir / "field_plantdoc_results.json")

    print("\nRequested experiment stage completed!", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run full experimental pipeline")
    parser.add_argument(
        "--splits-csv",
        type=Path,
        default=Path("/Users/pramod/Desktop/Project 17/outputs/splits_5fold.csv"),
    )
    parser.add_argument(
        "--plantdoc-dir",
        type=Path,
        default=Path("/Users/pramod/Desktop/Project 17/data/PlantDoc-Dataset"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/Users/pramod/Desktop/Project 17/outputs"),
    )
    parser.add_argument(
        "--stage",
        type=str,
        default="all",
        choices=["all", "fold0_pair", "cv_all", "benchmarks", "field"],
    )
    parser.add_argument("--phase1-epochs", type=int, default=2)
    parser.add_argument("--phase2-epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    run_experiments(
        splits_csv=args.splits_csv,
        plantdoc_dir=args.plantdoc_dir,
        out_dir=args.out_dir,
        stage=args.stage,
        phase1_epochs=args.phase1_epochs,
        phase2_epochs=args.phase2_epochs,
        batch_size=args.batch_size,
    )
