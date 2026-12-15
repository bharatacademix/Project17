# An Explainable CBAM-Enhanced MobileNetV2 Framework for Plant Leaf Disease Detection in Precision Agriculture

Working PyTorch implementation, 5-fold leakage-free cross-validation, component ablation studies, SOTA comparisons, field-acquired dataset (`PlantDoc`) evaluation, synthetic corruption testing, quantitative Grad-CAM explainability, 300-DPI figures, and the Springer LNNS manuscript (targeting **SMARTCOM 2027**).

## Key Verified Results

- **Leakage-Free Deduplication**: `64-bit` Dihedral-Invariant DCT perceptual hashing (`D4-pHash`, `hash_size=8`, Hamming threshold `8`) across `22,787` PlantVillage RGB images (`15` Pepper/Potato/Tomato classes) identified `3,245` D4-invariant duplicate pairs and grouped `3,618` near-duplicates into `953` clusters (`20,122` unique leaf groups). Naive random splitting leaks `819` clusters and inflates Fold 0 accuracy (`97.76%` vs. `97.30%`).
- **5-Fold Cross-Validation (`StratifiedGroupKFold`)**:
  - `MobileNetV2 (Baseline)`: **`97.29% ± 0.22%`** Acc, `96.59% ± 0.40%` Macro-F1, `0.9994` AUC (`2.24M` params, `0.599 GFLOPs`)
  - `MS-CBAM-MobileNetV2 (Ours)`: **`97.48% ± 0.28%`** Acc, `96.78% ± 0.49%` Macro-F1, `0.9995` AUC (`2.66M` params, `0.601 GFLOPs`, `20.2 ms` CPU / `4.42 ms` MPS)
  - Paired *t*-test across folds: `t = 4.895`, `p = 0.0081`; out-of-fold McNemar test: `χ² = 5.31`, `p = 0.0212`.

## Project Structure

```text
├── README.md
├── requirements.txt
├── data/
│   ├── PlantVillage-Dataset/ # 22,787 RGB images across 15 Pepper/Potato/Tomato classes
│   └── PlantDoc-Dataset/     # 2,575 field-acquired plant leaf files (train/test)
├── src/
│   ├── deduplicate.py        # 64-bit D4-pHash deduplication + 5-fold StratifiedGroupKFold
│   ├── cache_images.py       # 224x224 uint8 memmap image cache builder
│   ├── dataset.py            # PyTorch datasets & transforms (PlantVillage + PlantDoc)
│   ├── models.py             # MS-CBAM-MobileNetV2, ablation variants, & SOTA baselines
│   ├── utils.py              # Reproducibility, FLOPs/MACs profiler, CPU/MPS latency utilities
│   ├── train_eval.py         # 5-fold CV, ablation, SOTA, leakage, stress, & PlantDoc runs
│   ├── xai_eval.py           # Grad-CAM + GrabCut lesion masks + Deletion/Insertion AUCs
│   ├── run_xai_analysis.py   # Quantitative & qualitative XAI evaluation suite
│   ├── generate_figures.py   # 300-DPI Origin-style publication figures
│   └── predict.py            # Single-image CLI inference + Grad-CAM overlay
├── outputs/
│   ├── dedup_stats.json      # D4-pHash clustering & leakage statistics
│   ├── splits_5fold.csv      # 5-fold group split manifest
│   ├── cv_results.json       # 5-fold CV & statistical significance metrics
│   ├── benchmarks_fold0.json # SOTA comparison & ablation results
│   ├── field_plantdoc_results.json
│   ├── leakage_comparison.json
│   ├── stress_robustness.json
│   ├── xai_metrics.json
│   ├── xai_visual_cases.npz
│   ├── runs/                 # Per-fold training history JSON logs
│   └── checkpoints/          # All 22 trained checkpoints (ConvNeXt-Tiny & ResNet-50 via Git LFS)
└── paper/
    ├── build_paper.py        # Generates Springer LNNS .tex source & compiled .pdf
    ├── SMARTCOM2027_MS_CBAM_MobileNetV2.tex
    ├── SMARTCOM2027_MS_CBAM_MobileNetV2.pdf
    └── figures/              # 9 publication-ready 300-DPI figures
```

> **Note on Ignored Artifacts**: Only upstream nested clone metadata (`data/**/.git`), macOS/Python caches, and the locally generated `3.2 GiB` pre-decoded memmap cache (`outputs/pv_224_uint8.npy`, which exceeds GitHub's `2 GiB` file limit and can be rebuilt from `data/` via `python3 src/cache_images.py`) are excluded in `.gitignore`.

## Reproduction & Usage

Install dependencies:
```bash
pip install -r requirements.txt
```

1. **Deduplicate & Create 5-Fold Leakage-Free Splits** (requires PlantVillage RGB images under `data/PlantVillage-Dataset/raw/color`):
   ```bash
   python3 src/deduplicate.py --hash-size 8 --threshold 8
   ```
2. **Optionally Build 224x224 uint8 Image Cache**:
   ```bash
   python3 src/cache_images.py
   ```
3. **Run Full Experimental Suite**:
   ```bash
   python3 src/train_eval.py
   ```
4. **Run Quantitative & Qualitative Grad-CAM Analysis**:
   ```bash
   python3 src/run_xai_analysis.py
   ```
5. **Generate Publication Figures & Build Manuscript**:
   ```bash
   python3 src/generate_figures.py
   python3 paper/build_paper.py
   ```
6. **Run CLI Inference on a Leaf Image** (uses included `outputs/checkpoints/ms_cbam_mobilenetv2_fold0.pt`):
   ```bash
   python3 src/predict.py \
     --image path/to/leaf.jpg \
     --checkpoint outputs/checkpoints/ms_cbam_mobilenetv2_fold0.pt \
     --meta outputs/cv_results.json \
     --out outputs/gradcam_overlay.png
   ```
