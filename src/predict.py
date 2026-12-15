"""Standalone CLI inference script with Grad-CAM explainability overlay."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch

from dataset import get_transforms
from models import build_model
from utils import get_device, load_json
from xai_eval import GradCAM


def predict_image(
    image_path: Path,
    checkpoint_path: Path,
    cv_results_json: Path,
    output_overlay: Path | None = None,
) -> None:
    device = get_device(prefer_mps=True)
    meta = load_json(cv_results_json)
    classes = meta["classes"]

    model = build_model("ms_cbam_mobilenetv2", num_classes=len(classes), pretrained=False).to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()

    pil_img = Image.open(image_path).convert("RGB")
    tensor = get_transforms(train=False)(pil_img).unsqueeze(0).to(device)

    cam_engine = GradCAM(model, model.get_cam_target_layer())
    try:
        cam_map, pred_idx, conf = cam_engine.generate(tensor)
    finally:
        cam_engine.remove_hooks()

    pred_name = classes[pred_idx]
    print(f"Image: {image_path}")
    print(f"Predicted Class: {pred_name} (Confidence: {conf * 100:.2f}%)")

    if output_overlay is not None:
        rgb = np.array(pil_img.resize((224, 224)))
        heatmap = cv2.applyColorMap(np.uint8(255 * cam_map), cv2.COLORMAP_JET)
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        overlay = cv2.addWeighted(rgb, 0.55, heatmap, 0.45, 0)
        output_overlay.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(overlay).save(output_overlay)
        print(f"Saved Grad-CAM overlay to {output_overlay}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict plant leaf disease with Grad-CAM")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("/Users/pramod/Desktop/Project 17/outputs/checkpoints/ms_cbam_mobilenetv2_fold0.pt"),
    )
    parser.add_argument(
        "--meta",
        type=Path,
        default=Path("/Users/pramod/Desktop/Project 17/outputs/cv_results.json"),
    )
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    predict_image(args.image, args.checkpoint, args.meta, args.out)
