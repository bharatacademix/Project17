"""Explainable AI (Grad-CAM) and quantitative ground-truth lesion alignment."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy import ndimage
import torch
import torch.nn as nn
import torch.nn.functional as F

from dataset import IMAGENET_MEAN, IMAGENET_STD


class GradCAM:
    """Gradient-weighted Class Activation Mapping for CNN architectures."""

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self.activations: Optional[torch.Tensor] = None
        self.gradients: Optional[torch.Tensor] = None
        self._fwd_handle = target_layer.register_forward_hook(self._save_activation)
        self._bwd_handle = target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, _mod: nn.Module, _inp: object, out: torch.Tensor) -> None:
        self.activations = out.detach()

    def _save_gradient(
        self, _mod: nn.Module, _grad_inp: object, grad_out: Tuple[torch.Tensor, ...]
    ) -> None:
        self.gradients = grad_out[0].detach()

    def remove_hooks(self) -> None:
        self._fwd_handle.remove()
        self._bwd_handle.remove()

    def generate(
        self, input_tensor: torch.Tensor, target_class: Optional[int] = None
    ) -> Tuple[np.ndarray, int, float]:
        """Compute normalized [0,1] 224x224 Grad-CAM map, predicted class, and probability."""
        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        logits = self.model(input_tensor)
        probs = F.softmax(logits, dim=1)
        pred_cls = int(probs.argmax(dim=1).item())
        cls_idx = pred_cls if target_class is None else int(target_class)
        conf = float(probs[0, cls_idx].item())

        score = logits[0, cls_idx]
        score.backward()

        assert self.activations is not None and self.gradients is not None
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(
            cam, size=input_tensor.shape[2:], mode="bilinear", align_corners=False
        )
        cam_np = cam[0, 0].cpu().numpy()
        c_min, c_max = float(cam_np.min()), float(cam_np.max())
        if c_max - c_min > 1e-8:
            cam_np = (cam_np - c_min) / (c_max - c_min)
        else:
            cam_np = np.zeros_like(cam_np)
        return cam_np, pred_cls, conf


def denormalize_image(tensor: torch.Tensor) -> np.ndarray:
    """Convert normalized [3, H, W] tensor back to uint8 RGB [H, W, 3] image."""
    mean = np.array(IMAGENET_MEAN, dtype=np.float32)[:, None, None]
    std = np.array(IMAGENET_STD, dtype=np.float32)[:, None, None]
    img = tensor.detach().cpu().numpy() * std + mean
    return np.clip(img.transpose(1, 2, 0) * 255.0, 0, 255).astype(np.uint8)


def extract_leaf_and_lesion_masks(rgb_img: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Segment leaf foreground from studio/field backgrounds and isolate symptomatic lesions.

    1. Leaf segmentation: Combines plant-tissue chromatic excess (max(R,G) - B and ExG)
       with border-estimated Mahalanobis/Euclidean background color distance and GrabCut
       refinement, keeping the largest foreground connected component with holes filled.
    2. Lesion segmentation: Within the validated leaf foreground only, detects necrotic,
       chlorotic, and blighted tissue via ExG depression and CIELAB a*/b* shifts relative
       to the healthy leaf baseline.
    """
    h, w, _ = rgb_img.shape
    rgb_f = rgb_img.astype(np.float32) / 255.0
    r, g, b = rgb_f[:, :, 0], rgb_f[:, :, 1], rgb_f[:, :, 2]

    lab = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2LAB).astype(np.float32)
    hsv = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2HSV)
    sat = hsv[:, :, 1].astype(np.float32)
    val = hsv[:, :, 2].astype(np.float32)

    # Plant foliage (both green and brown/yellow lesions) has warm/green excess over blue
    warm_green_excess = np.maximum(r, g) - b
    exg = 2.0 * g - r - b

    # Estimate studio background statistics from outer 8px image border
    border = np.zeros((h, w), dtype=bool)
    border[:8, :] = True
    border[-8:, :] = True
    border[:, :8] = True
    border[:, -8:] = True
    bg_lab_med = np.median(lab[border], axis=0)
    bg_dist = np.linalg.norm(lab - bg_lab_med.reshape(1, 1, 3), axis=2)

    # Strong leaf cue: green/yellow/brown tissue OR high chromatic distance from border card
    fg_prob = ((warm_green_excess > 0.04) & (sat > 25)) | (exg > 0.04) | (
        (bg_dist > 26.0) & (warm_green_excess > 0.01) & (val > 20)
    )
    bg_sure = (warm_green_excess <= 0.015) & (exg <= 0.01) & (bg_dist < 22.0)

    gc_mask = np.full((h, w), cv2.GC_PR_BGD, dtype=np.uint8)
    gc_mask[fg_prob] = cv2.GC_PR_FGD
    gc_mask[(exg > 0.08) & (sat > 40)] = cv2.GC_FGD
    gc_mask[bg_sure | border] = cv2.GC_BGD

    # Run GrabCut refinement if both FG and BG seeds exist
    if np.any(gc_mask == cv2.GC_FGD) and np.any(gc_mask == cv2.GC_BGD):
        bg_model = np.zeros((1, 65), np.float64)
        fg_model = np.zeros((1, 65), np.float64)
        try:
            cv2.grabCut(rgb_img, gc_mask, None, bg_model, fg_model, 2, cv2.GC_INIT_WITH_MASK)
            leaf_raw = (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD)
        except cv2.error:
            leaf_raw = fg_prob
    else:
        leaf_raw = fg_prob

    # Keep significant connected components (removes stray border specks) and fill holes
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    leaf_u8 = cv2.morphologyEx(leaf_raw.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
    leaf_u8 = cv2.morphologyEx(leaf_u8, cv2.MORPH_OPEN, kernel)
    num_lbl, lbl_map, stats, _ = cv2.connectedComponentsWithStats(leaf_u8, connectivity=8)
    if num_lbl > 1:
        # Keep components >= 15% of largest component (supports multi-leaf field shots)
        areas = stats[1:, cv2.CC_STAT_AREA]
        max_area = float(areas.max())
        keep = np.zeros_like(leaf_u8, dtype=bool)
        for comp_id in range(1, num_lbl):
            if stats[comp_id, cv2.CC_STAT_AREA] >= 0.15 * max_area:
                keep |= lbl_map == comp_id
        leaf_bool = ndimage.binary_fill_holes(keep)
    else:
        leaf_bool = leaf_u8 > 0

    if leaf_bool.sum() < 0.05 * h * w:
        leaf_bool = fg_prob if fg_prob.sum() >= 0.05 * h * w else np.ones((h, w), dtype=bool)

    # Symptomatic lesions STRICTLY inside leaf_bool
    a_chan = lab[:, :, 1] - 128.0
    b_chan = lab[:, :, 2] - 128.0
    exg_leaf = exg[leaf_bool]
    a_leaf = a_chan[leaf_bool]

    exg_thresh = min(0.06, float(np.percentile(exg_leaf, 32)))
    a_thresh = max(-3.0, float(np.percentile(a_leaf, 68)))

    lesion_raw = leaf_bool & (
        (exg < exg_thresh)
        | (a_chan > max(1.5, a_thresh))
        | ((b_chan > 24.0) & (exg < 0.12))
        | ((val < 60.0) & (sat > 20.0))
    )
    lesion_u8 = cv2.morphologyEx(
        lesion_raw.astype(np.uint8),
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
    )
    lesion_u8 = cv2.morphologyEx(
        lesion_u8,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
    )
    lesion_bool = (lesion_u8 > 0) & leaf_bool
    return leaf_bool, lesion_bool


def compute_faithfulness_curves(
    model: nn.Module,
    input_tensor: torch.Tensor,
    cam_map: np.ndarray,
    target_class: int,
    steps: int = 10,
) -> Tuple[float, float]:
    """Compute Deletion AUC (lower better) and Insertion AUC (higher better)."""
    model.eval()
    device = input_tensor.device
    h, w = cam_map.shape
    total_pixels = h * w
    order = np.argsort(-cam_map.reshape(-1))

    baseline = torch.zeros_like(input_tensor)
    del_scores: List[float] = []
    ins_scores: List[float] = []

    with torch.no_grad():
        for step in range(steps + 1):
            k = int((step / steps) * total_pixels)
            mask_flat = np.zeros(total_pixels, dtype=np.float32)
            if k > 0:
                mask_flat[order[:k]] = 1.0
            mask_t = torch.from_numpy(mask_flat.reshape(1, 1, h, w)).to(device)

            del_in = input_tensor * (1.0 - mask_t) + baseline * mask_t
            ins_in = input_tensor * mask_t + baseline * (1.0 - mask_t)

            del_prob = F.softmax(model(del_in), dim=1)[0, target_class].item()
            ins_prob = F.softmax(model(ins_in), dim=1)[0, target_class].item()
            del_scores.append(del_prob)
            ins_scores.append(ins_prob)

    x_axis = np.linspace(0.0, 1.0, steps + 1)
    return float(np.trapz(del_scores, x_axis)), float(np.trapz(ins_scores, x_axis))


def evaluate_xai_alignment(
    model: nn.Module,
    target_layer: nn.Module,
    samples: List[Tuple[torch.Tensor, int]],
    device: torch.device,
) -> Dict[str, float]:
    """Evaluate quantitative Grad-CAM localization and faithfulness across samples."""
    cam_engine = GradCAM(model, target_layer)
    lec_list, blr_list, iou_list, del_list, ins_list = [], [], [], [], []

    try:
        for img_t, label in samples:
            inp = img_t.unsqueeze(0).to(device)
            cam_map, _, _ = cam_engine.generate(inp, target_class=label)
            rgb = denormalize_image(img_t)
            leaf_mask, lesion_mask = extract_leaf_and_lesion_masks(rgb)

            total_mass = float(cam_map.sum()) + 1e-8
            if lesion_mask.sum() > 25:
                lec = float(cam_map[lesion_mask].sum()) / total_mass
                cam_bin = cam_map >= 0.4
                inter = float((cam_bin & lesion_mask).sum())
                union = float((cam_bin | lesion_mask).sum()) + 1e-8
                lec_list.append(lec)
                iou_list.append(inter / union)

            blr = float(cam_map[~leaf_mask].sum()) / total_mass
            blr_list.append(blr)

            del_auc, ins_auc = compute_faithfulness_curves(model, inp, cam_map, label, steps=10)
            del_list.append(del_auc)
            ins_list.append(ins_auc)
    finally:
        cam_engine.remove_hooks()

    return {
        "lesion_energy_concentration": float(np.mean(lec_list)) if lec_list else 0.0,
        "lesion_energy_std": float(np.std(lec_list)) if lec_list else 0.0,
        "background_leakage_ratio": float(np.mean(blr_list)) if blr_list else 0.0,
        "lesion_iou_at_04": float(np.mean(iou_list)) if iou_list else 0.0,
        "deletion_auc": float(np.mean(del_list)) if del_list else 0.0,
        "insertion_auc": float(np.mean(ins_list)) if ins_list else 0.0,
        "num_evaluated_lesion_samples": len(lec_list),
    }
