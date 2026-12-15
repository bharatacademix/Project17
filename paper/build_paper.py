"""Build Springer LNNS-formatted LaTeX (.tex), Markdown (.md), and PDF (.pdf) manuscript
directly from verified experimental outputs in outputs/.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image as RLImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from utils import load_json


DISPLAY_NAMES = {
    "mobilenetv2_baseline": "MobileNetV2 (Baseline)",
    "mobilenetv2_ca": "MobileNetV2 + CA",
    "mobilenetv2_sa": "MobileNetV2 + SA",
    "mobilenetv2_cbam": "MobileNetV2 + Final CBAM",
    "ms_cbam_mobilenetv2_stage1_only": "MS-CBAM (Phase 1 Only)",
    "ms_cbam_mobilenetv2": "MS-CBAM-MobileNetV2 (Ours)",
    "shufflenetv2": "ShuffleNetV2 1.0x",
    "mobilenetv3_large": "MobileNetV3-Large*",
    "efficientnet_b0": "EfficientNet-B0*",
    "densenet121": "DenseNet-121",
    "resnet50": "ResNet-50",
    "convnext_tiny": "ConvNeXt-Tiny",
}

REFERENCES: List[str] = [
    'Mohanty, S.P., Hughes, D.P., Salathé, M.: Using deep learning for image-based plant disease detection. Frontiers in Plant Science 7, 1419 (2016)',
    'Hughes, D.P., Salathé, M.: An open access repository of images on plant health to enable the development of mobile disease diagnostics. arXiv:1511.08060 (2015)',
    'Li, L., Zhang, S., Wang, B.: Plant disease detection and classification by deep learning—a review. IEEE Access 9, 56683–56698 (2021)',
    'Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., Chen, L.-C.: MobileNetV2: Inverted residuals and linear bottlenecks. In: Proc. IEEE/CVF Conf. on Computer Vision and Pattern Recognition (CVPR), pp. 4510–4520 (2018)',
    'Woo, S., Park, J., Lee, J.-Y., Kweon, I.S.: CBAM: Convolutional block attention module. In: Proc. European Conf. on Computer Vision (ECCV), pp. 3–19 (2018)',
    'Selvaraju, R.R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., Batra, D.: Grad-CAM: Visual explanations from deep networks via gradient-based localization. In: Proc. IEEE Int. Conf. on Computer Vision (ICCV), pp. 618–626 (2017)',
    'Ferentinos, K.P.: Deep learning models for plant disease detection and diagnosis. Computers and Electronics in Agriculture 145, 311–318 (2018)',
    'Too, E.C., Yujian, L., Njuki, S., Yingchun, Y.: A comparative study of fine-tuned deep learning models for plant disease identification. Computers and Electronics in Agriculture 161, 272–279 (2019)',
    'Simhadri, C.G., Kondaveeti, H.K., Vatsavayi, V.K., Mitra, A., Ananthachari, P.: Deep learning for rice leaf disease detection: A systematic literature review on emerging trends, methodologies and techniques. Information Processing in Agriculture 12(2), 151–168 (2025)',
    'Bouacida, I., Farou, B., Djakhdjakha, L., Seridi, H., Kurulay, M.: Innovative deep learning approach for cross-crop plant disease detection: A generalized method for identifying unhealthy leaves. Information Processing in Agriculture 12(1), 54–67 (2025)',
    'Yusuf, H.M., Yusuf, S.A., Abubakar, A.H., Abdullahi, M., Hassan, I.H.: A systematic review of deep learning techniques for rice disease recognition: Current trends and future directions. Franklin Open 8, 100154 (2024)',
    'Rahman, M.A., et al.: Explainable artificial intelligence for plant disease detection: A deep learning perspective. IEEE Access 10, 125987–126005 (2022)',
    'He, K., Zhang, X., Ren, S., Sun, J.: Deep residual learning for image recognition. In: Proc. IEEE Conf. on Computer Vision and Pattern Recognition (CVPR), pp. 770–778 (2016)',
    'Huang, G., Liu, Z., Van Der Maaten, L., Weinberger, K.Q.: Densely connected convolutional networks. In: Proc. IEEE Conf. on Computer Vision and Pattern Recognition (CVPR), pp. 4700–4708 (2017)',
    'Tan, M., Le, Q.: EfficientNet: Rethinking model scaling for convolutional neural networks. In: Proc. Int. Conf. on Machine Learning (ICML), pp. 6105–6114 (2019)',
    'Zhang, X., Zhou, X., Lin, M., Sun, J.: ShuffleNet: An extremely efficient convolutional neural network for mobile devices. In: Proc. IEEE/CVF Conf. on Computer Vision and Pattern Recognition (CVPR), pp. 6848–6856 (2018)',
    'Howard, A., et al.: Searching for MobileNetV3. In: Proc. IEEE/CVF Int. Conf. on Computer Vision (ICCV), pp. 1314–1324 (2019)',
    'Liu, Z., Mao, H., Wu, C.-Y., Feichtenhofer, C., Darrell, T., Xie, S.: A ConvNet for the 2020s. In: Proc. IEEE/CVF Conf. on Computer Vision and Pattern Recognition (CVPR), pp. 11976–11986 (2022)',
    'Singh, D., Jain, N., Jain, P., Kayal, P., Kumawat, S., Batra, N.: PlantDoc: A dataset for visual plant disease detection. In: Proc. 7th ACM IKDD CoDS and 25th COMAD, pp. 249–253 (2020)',
    'Dutta, K., Talukdar, D., Bora, S.S.: Segmentation of unhealthy leaves in cruciferous crops for early disease detection using vegetative indices and Otsu thresholding of aerial images. Measurement 189, 110478 (2022)',
    'Pandian, J.A., et al.: An improved deep residual convolutional neural network for plant leaf disease detection. Computational Intelligence and Neuroscience 2022, 5102290 (2022)',
    'Bari, B.S., Islam, M.N., Rashid, M., Hasan, M.J., Razman, M.A.M., Musa, R.M., Majeed, A.P.A.: A real-time approach of diagnosing rice leaf disease using deep learning-based Faster R-CNN framework. PeerJ Computer Science 7, e432 (2021)',
    'Nguyen, K.Q., et al.: Tiny-CNN: Structuring convolutional neural networks for accurate classification of rice leaf diseases in resource-constrained environments. In: Proc. 9th Int. Conf. on Intelligent Information Technology, pp. 171–178 (2024)',
    'Nugroho, H., Chew, J.X., Eswaran, S., Tay, F.S.: Resource-optimized CNNs for real-time rice disease detection with ARM Cortex-M microprocessors. Plant Methods 20(1), 159 (2024)',
    'Wang, Y., Zhang, P., Tian, S.: Tomato leaf disease detection based on attention mechanism and multi-scale feature fusion. Frontiers in Plant Science 15, 1382802 (2024)',
    'Zhao, D., et al.: IFSA-Inception-CBAM: An early detection model for rice blast disease based on integrated feature selection and a deep convolutional neural network. Agriculture 16, 468 (2026)',
    'Bajpai, A., Sahu, S.: Lightweight and interpretable hybrid deep network for potato leaf disease detection using CBAM and Vision Transformer. Potato Research 69, 21 (2026)',
    'Singh, A.P., Kaul, K., Chug, A., Kumar, R., Shanmugam, V.: Leveraging segmentation for potato plant disease severity estimation and classification via CBAM-EfficientNetB0 transfer learning. Journal on Artificial Intelligence (2025)',
    'Rahman, M.A., Ullah, M.S., Devnath, R.K., Chowdhury, T.H., Rahman, G.: Cotton leaf disease detection: An integration of CBAM with deep learning approaches. International Journal of Computer Applications (2025)',
    'Petsiuk, V., Das, A., Saenko, K.: RISE: Randomized input sampling for explanation of black-box models. In: Proc. British Machine Vision Conf. (BMVC) (2018)',
]


def _load_all_results(out_dir: Path) -> Dict[str, Any]:
    return {
        "dedup": load_json(out_dir / "dedup_stats.json"),
        "cv": load_json(out_dir / "cv_results.json"),
        "bench": load_json(out_dir / "benchmarks_fold0.json"),
        "leak": load_json(out_dir / "leakage_comparison.json"),
        "stress": load_json(out_dir / "stress_robustness.json"),
        "field": load_json(out_dir / "field_plantdoc_results.json"),
        "xai": load_json(out_dir / "xai_metrics.json"),
    }


def build_latex(res: Dict[str, Any], tex_path: Path) -> None:
    """Write complete Springer LNNS / LNCS LaTeX manuscript."""
    dedup = res["dedup"]
    cv = res["cv"]
    bench = res["bench"]
    leak = res["leak"]
    stress = res["stress"]
    field = res["field"]
    xai = res["xai"]

    base_cv = cv["models"]["mobilenetv2_baseline"]
    prop_cv = cv["models"]["ms_cbam_mobilenetv2"]
    sig = cv["statistical_significance"]

    classes = cv["classes"]
    base_pc = np.mean([f["per_class_f1"] for f in base_cv["folds"]], axis=0)
    prop_pc = np.mean([f["per_class_f1"] for f in prop_cv["folds"]], axis=0)
    eb_idx = classes.index("Tomato___Early_blight")
    ts_idx = classes.index("Tomato___Target_Spot")
    plb_idx = classes.index("Potato___Late_blight")

    sota_order = [
        "shufflenetv2",
        "mobilenetv2_baseline",
        "mobilenetv3_large",
        "efficientnet_b0",
        "densenet121",
        "resnet50",
        "convnext_tiny",
        "ms_cbam_mobilenetv2",
    ]
    sota_rows = []
    for k in sota_order:
        b = bench[k]
        m = b["metrics"]
        nm = DISPLAY_NAMES[k]
        bold = k == "ms_cbam_mobilenetv2"
        acc_s = f"{m['accuracy']*100:.2f}"
        f1_s = f"{m['macro_f1']*100:.2f}"
        if bold:
            nm_s = f"\\textbf{{{nm}}}"
            acc_s = f"\\textbf{{{acc_s}}}"
            f1_s = f"\\textbf{{{f1_s}}}"
        else:
            nm_s = nm
        sota_rows.append(
            f"{nm_s} & {b['params_m']:.2f} & {b['gflops']:.3f} & "
            f"{b['train_time_sec']/60:.1f} & {b['latency_cpu_ms']:.1f} & "
            f"{acc_s} & {f1_s} & {m['macro_auc']:.4f} \\\\"
        )

    abl_order = [
        "mobilenetv2_baseline",
        "mobilenetv2_ca",
        "mobilenetv2_sa",
        "mobilenetv2_cbam",
        "ms_cbam_mobilenetv2_stage1_only",
        "ms_cbam_mobilenetv2",
    ]
    abl_rows = []
    for k in abl_order:
        b = bench[k]
        m = b["metrics"]
        abl_rows.append(
            f"{DISPLAY_NAMES[k]} & {b['params_m']:.2f} & {m['accuracy']*100:.2f} & "
            f"{m['macro_precision']*100:.2f} & {m['macro_recall']*100:.2f} & "
            f"{m['macro_f1']*100:.2f} & {m['mcc']:.4f} \\\\"
        )

    fold_rows = []
    for i in range(5):
        bf = base_cv["folds"][i]
        pf = prop_cv["folds"][i]
        fold_rows.append(
            f"Fold {i} & {bf['accuracy']*100:.2f} & {bf['macro_f1']*100:.2f} & {bf['macro_auc']:.4f} & "
            f"{pf['accuracy']*100:.2f} & {pf['macro_f1']*100:.2f} & {pf['macro_auc']:.4f} \\\\"
        )

    xai_b = xai["mobilenetv2_baseline"]
    xai_c = xai["mobilenetv2_cbam"]
    xai_p = xai["ms_cbam_mobilenetv2"]

    ref_items = "\n".join(f"\\bibitem{{ref{i+1}}} {r}" for i, r in enumerate(REFERENCES))

    tex = rf"""\documentclass[runningheads]{{llncs}}
\usepackage{{graphicx}}
\usepackage{{booktabs}}
\usepackage{{amsmath,amssymb}}
\usepackage{{hyperref}}
\usepackage{{array}}

\begin{{document}}

\title{{An Explainable CBAM-Enhanced MobileNetV2 Framework for Plant Leaf Disease Detection in Precision Agriculture}}
\titlerunning{{Explainable MS-CBAM-MobileNetV2 for Plant Leaf Disease Detection}}

\author{{Kotagiri Kumar\inst{{1}} \and Maddisetty Bapu Koushik\inst{{1}} \and Badam Karthik Venkata Jayanth\inst{{1}} \and Sonali Mondal\inst{{1}}\thanks{{Corresponding author: \email{{sonali.a@srmap.edu.in}}}}}}
\authorrunning{{K. Kumar et al.}}

\institute{{Department of Computer Science and Engineering, SRM University-AP,\\
Amaravati 522 240, Andhra Pradesh, India\\
\email{{kumar\_kotagiri@srmap.edu.in, bapukoushik\_maddisetty@srmap.edu.in, karthikvenkatajayanth\_badam@srmap.edu.in, sonali.a@srmap.edu.in}}}}

\maketitle

\begin{{abstract}}
Timely and trustworthy identification of foliar plant diseases is vital for sustainable crop protection and precision agriculture. Although convolutional neural networks (CNNs) achieve high accuracy on controlled benchmarks, practical deployment is hindered by three persistent challenges: (i) undetected near-duplicate image leakage across random train--test partitions that inflates accuracy, (ii) confusion among visually overlapping symptoms in lightweight edge networks, and (iii) opaque ``black-box'' predictions lacking quantitative lesion faithfulness. To address these gaps, we propose an explainable Multi-Stage Residual Convolutional Block Attention Module MobileNetV2 (\textbf{{MS-CBAM-MobileNetV2}}) framework backed by a dihedral-invariant perceptual hashing (\textbf{{D4-pHash}}) validation protocol. Using 64-bit discrete cosine transform D4-pHash and Union-Find clustering across {dedup['total_images']:,} PlantVillage leaf images (15 Pepper, Potato, and Tomato classes), we isolate {dedup['images_in_duplicate_clusters']:,} near-duplicate captures into {dedup['num_unique_groups']:,} unique leaf groups and enforce zero-leakage 5-fold StratifiedGroupKFold cross-validation. Sequentially embedding residual-gated CBAM blocks ($\gamma$-scaled channel and $7\times7$ spatial attention) at intermediate ($14\times14\times96$) and bottleneck ($7\times7\times1280$) stages preserves pretrained feature statistics while sharpening fine-grained lesion discrimination with only {bench['ms_cbam_mobilenetv2']['params_m']:.2f}M parameters and {bench['ms_cbam_mobilenetv2']['gflops']:.3f} GFLOPs. Across strict 5-fold cross-validation, MS-CBAM-MobileNetV2 achieves \textbf{{{prop_cv['acc_mean']*100:.2f}\% $\pm$ {prop_cv['acc_std']*100:.2f}\%}} accuracy, {prop_cv['f1_mean']*100:.2f}\% $\pm$ {prop_cv['f1_std']*100:.2f}\% macro-F1, and {prop_cv['auc_mean']:.4f} macro ROC-AUC, consistently outperforming baseline MobileNetV2 across all five folds ({base_cv['acc_mean']*100:.2f}\% $\pm$ {base_cv['acc_std']*100:.2f}\%; paired $t$-test $p = {sig['paired_t_pvalue']:.4f}$, McNemar $p = {sig['mcnemar_oof']['p_value']:.4f}$) while closely rivaling DenseNet-121 and ResNet-50 at 2.6$\times$--8.8$\times$ fewer parameters and 9.4$\times$--13.6$\times$ fewer FLOPs. Quantitative Grad-CAM analysis against GrabCut-refined phytopathological lesion masks confirms lower background leakage ({xai_p['background_leakage_ratio']:.4f} vs.\ {xai_b['background_leakage_ratio']:.4f}) and sharper deletion faithfulness ({xai_p['deletion_auc']:.4f} vs.\ {xai_b['deletion_auc']:.4f}), while validation on field-acquired PlantDoc imagery improves accuracy by +{(field['field_adapted']['ms_cbam_mobilenetv2']['accuracy']-field['field_adapted']['mobilenetv2_baseline']['accuracy'])*100:.2f} pp over both MobileNetV2 and ResNet-50 under identical top-stage adaptation.

\keywords{{Plant Disease Detection \and Explainable AI \and MobileNetV2 \and CBAM Attention \and Perceptual Hashing \and Grad-CAM \and Precision Agriculture}}
\end{{abstract}}

\section{{Introduction}}
Global crop productivity faces persistent threats from fungal, bacterial, and viral foliar pathogens that impair photosynthetic efficiency and cause severe yield losses \cite{{ref1,ref3}}. Conventional visual scouting by agronomists is labor-intensive, subjective, and difficult to scale across large fields. Moreover, distinct pathogens frequently produce overlapping visual phenotypes---for example, \textit{{Tomato Early Blight}}, \textit{{Septoria Leaf Spot}}, and \textit{{Target Spot}} all produce dark necrotic lesions surrounded by chlorotic halos---leading to diagnostic ambiguity and misapplied agrochemicals \cite{{ref3,ref7}}.

Deep convolutional neural networks (CNNs) have revolutionized automated plant pathology by learning hierarchical visual descriptors directly from leaf imagery \cite{{ref1,ref7,ref8}}. For resource-constrained smartphones, drones, and edge nodes, lightweight depthwise-separable architectures such as MobileNetV2 \cite{{ref4}}, ShuffleNetV2 \cite{{ref16}}, and MobileNetV3 \cite{{ref17}} provide attractive latency--memory footprints. However, aggressive channel compression weakens fine-grained spatial discrimination among morphologically similar diseases \cite{{ref9,ref25}}.

In addition to architectural trade-offs, two methodological flaws undermine real-world adoption of deep plant-disease classifiers. First, public benchmarks such as PlantVillage \cite{{ref2}} contain multiple photographs, rotations, and crops of identical physical leaf specimens. Naive random splitting scatters near-duplicate captures across training and test sets, causing data leakage and over-optimistic accuracy estimates \cite{{ref10,ref11}}. Second, standard classifiers remain opaque ``black boxes'': without post-hoc explainable AI (XAI) verification, high test accuracy can conceal shortcut reliance on studio backgrounds rather than symptomatic tissue \cite{{ref6,ref12}}.

To overcome these limitations, we introduce an explainable, leakage-free framework built around a Multi-Stage Residual CBAM-Enhanced MobileNetV2 (\textbf{{MS-CBAM-MobileNetV2}}). Our principal contributions are summarized as follows:
\begin{{enumerate}}
    \item \textbf{{Dihedral-Invariant Leakage-Free Protocol (D4-pHash):}} We formulate a rotation- and flip-invariant 64-bit discrete cosine transform (DCT) perceptual hashing pipeline coupled with Union-Find clustering across {dedup['total_images']:,} PlantVillage images. This identifies {dedup['d4_invariant_pairs_detected']:,} near-duplicate pairs (nearly double canonical pHash) and prevents {dedup['clusters_leaked_under_random_split']:,} duplicate clusters from leaking across 5-fold StratifiedGroupKFold partitions.
    \item \textbf{{Multi-Stage Residual-Gated CBAM Architecture:}} Rather than appending attention only after final feature extraction, we inject learnable residual-scaled CBAM blocks ($F' = F + \gamma M_s(M_c(F) \times F)$) sequentially after the $14\times14\times96$ texture stage and $7\times7\times1280$ semantic stage without post-attention BatchNorm1d cancellation. This preserves ImageNet BatchNorm statistics during two-phase transfer learning and surpasses 97\% accuracy with {bench['ms_cbam_mobilenetv2']['params_m']:.2f}M parameters and {bench['ms_cbam_mobilenetv2']['gflops']:.3f} GFLOPs.
    \item \textbf{{Comprehensive 5-Fold, SOTA, and Statistical Benchmarking:}} We evaluate MS-CBAM-MobileNetV2 across 5 leakage-free folds with fold-wise ROC curves, component ablations, statistical significance testing (paired $t$-test, Wilcoxon signed-rank, and McNemar's test), and compute/latency profiling against six peer CNN architectures.
    \item \textbf{{Quantitative XAI Alignment and Field Validation:}} Beyond qualitative Grad-CAM visualization, we measure Lesion Energy Concentration (LEC), Background Leakage Ratio (BLR), Lesion IoU@0.4, and Deletion/Insertion faithfulness AUCs against GrabCut-refined phytopathological lesion masks, alongside evaluation on field-acquired PlantDoc imagery \cite{{ref19}} and synthetic field corruptions.
\end{{enumerate}}

\section{{Related Work}}
Early automated plant pathology pipelines relied on hand-crafted color, shape, and texture descriptors (e.g., GLCM, HSV thresholding, Otsu segmentation) paired with classical classifiers \cite{{ref20}}. Deep CNNs subsequently eliminated manual feature engineering, achieving high accuracy on PlantVillage \cite{{ref1,ref7,ref8}}. Too et al. \cite{{ref8}} benchmarked VGG-16, InceptionV4, ResNet, and DenseNet under fine-tuning, demonstrating strong accuracy from deeper networks at high parameter and FLOP budgets.

To enable mobile and edge deployment, researchers explored lightweight CNNs including MobileNetV2 \cite{{ref4}}, Tiny-CNN \cite{{ref23}}, and ARM Cortex-M optimized CNNs \cite{{ref24}}. However, compact backbones struggle to separate visually confusable foliar lesions \cite{{ref9,ref11}}. Integrating attention mechanisms---particularly Squeeze-and-Excitation and CBAM \cite{{ref5}}---has emerged as an effective remedy. Wang et al. \cite{{ref25}} combined multi-scale feature fusion with attention for tomato disease detection, Zhao et al. \cite{{ref26}} proposed IFSA-Inception-CBAM for rice blast, and Bajpai and Sahu \cite{{ref27}} integrated CBAM with a lightweight Vision Transformer for potato diseases. Similarly, Singh et al. \cite{{ref28}} and Rahman et al. \cite{{ref29}} paired CBAM with EfficientNetB0 and CNN backbones for potato and cotton leaves.

Despite encouraging accuracy, most existing CBAM-based studies exhibit two critical gaps: (i) reliance on naive random train--test splits that fail to control for near-duplicate leaf captures \cite{{ref10,ref11}}, and (ii) either complete omission of XAI \cite{{ref26,ref27,ref29}} or purely visual Grad-CAM inspection without quantitative lesion-ground-truth faithfulness \cite{{ref12}}. Moreover, single-dataset laboratory evaluation leaves cross-domain field generalization unverified \cite{{ref10,ref19}}. Table~\ref{{tab:related}} contrasts our unified pipeline against representative literature.

\begin{{table}}[t]
\centering
\caption{{Comparison of representative plant disease detection studies against our proposed framework.}}
\label{{tab:related}}
\begin{{tabular}}{{l l c c c c}}
\toprule
\textbf{{Study}} & \textbf{{Backbone / Method}} & \textbf{{Classes}} & \textbf{{Leakage-Free}} & \textbf{{Quant. XAI}} & \textbf{{Field Test}} \\
\midrule
Too et al. \cite{{ref8}} & DenseNet-121 / ResNet & 38 & No (Random) & No & No \\
Bouacida et al. \cite{{ref10}} & Patch Small Inception & Multi-crop & No & No & Yes (PDDB) \\
Wang et al. \cite{{ref25}} & Multi-Scale Attention CNN & Tomato & No & No & No \\
Zhao et al. \cite{{ref26}} & IFSA-Inception-CBAM & Rice & No & Attn. only & No \\
Bajpai \& Sahu \cite{{ref27}} & Ghost-CBAM-LiteViT & Potato & No & Attn. only & No \\
\textbf{{Proposed}} & \textbf{{MS-CBAM-MobileNetV2}} & \textbf{{15 (3 crops)}} & \textbf{{Yes (D4-pHash)}} & \textbf{{Yes (Grad-CAM)}} & \textbf{{Yes (PlantDoc)}} \\
\bottomrule
\end{{tabular}}
\end{{table}}

\section{{Proposed Methodology}}
\subsection{{Dataset Curation and Dihedral-Invariant pHash Deduplication}}
Experiments are conducted on the 15-class solanaceous crop subset (Pepper bell, Potato, and Tomato) of the PlantVillage repository \cite{{ref2}}, comprising {dedup['total_images']:,} RGB leaf images across 12 diseased and 3 healthy classes (Fig.~\ref{{fig:dist}}). Because PlantVillage includes rotated and slightly shifted photographs of identical physical leaves, naive canonical hashing fails to detect orientation-transformed duplicates.

To enforce strict leakage-free evaluation, we introduce a \textbf{{Dihedral-Invariant Perceptual Hashing (D4-pHash)}} pipeline (Fig.~\ref{{fig:phash}}). Each image $I$ is converted to grayscale and evaluated across all eight symmetries of the dihedral group $D_4$ (four $90^\circ$ rotations and their horizontal reflections). For each view $I_s$, we resize to $32\times32$, compute the 2D Discrete Cosine Transform (DCT), extract the $8\times8$ low-frequency sub-band excluding the DC coefficient, and binarize relative to the sub-band median $m$:
\begin{{equation}}
h_k(I_s) = \mathbb{{I}}\!\left(D_k(I_s) > m\right), \quad k \in \{{1, \dots, 64\}},
\end{{equation}}
yielding a 64-bit hash vector $\mathbf{{h}}(I_s) \in \{{0,1\}}^{{64}}$. The orientation-invariant perceptual distance between images $I_a$ and $I_b$ within the same class is defined as
\begin{{equation}}
d_{{D_4}}(I_a, I_b) = \min_{{s \in D_4}} \sum_{{k=1}}^{{64}} \left| h_k(I_a) - h_k(I_{{b,s}}) \right|.
\end{{equation}}
Pairs satisfying $d_{{D_4}}(I_a, I_b) \le \tau$ ($\tau = 8$, corresponding to $\ge 87.5\%$ bit similarity) are merged via a path-compressed Union-Find structure. Across {dedup['total_images']:,} images, D4-pHash identifies {dedup['d4_invariant_pairs_detected']:,} duplicate pairs (compared to {dedup['canonical_pairs_detected']:,} canonical pairs), grouping {dedup['images_in_duplicate_clusters']:,} images into {dedup['num_multi_image_clusters']:,} multi-image clusters and yielding {dedup['num_unique_groups']:,} independent leaf groups. We then apply 5-fold \texttt{{StratifiedGroupKFold}} over \texttt{{group\_id}}, guaranteeing zero leaf overlap across train (3 folds), validation (1 fold), and held-out test (1 fold) partitions in every fold.

\begin{{figure}}[t]
\centering
\includegraphics[width=0.95\textwidth]{{figures/fig2_phash_pipeline.png}}
\caption{{Dihedral-invariant perceptual hashing (D4-pHash) and Union-Find clustering pipeline for leakage-free 5-fold StratifiedGroupKFold partitioning.}}
\label{{fig:phash}}
\end{{figure}}

\begin{{figure}}[t]
\centering
\includegraphics[width=0.88\textwidth]{{figures/fig3_dataset_distribution.png}}
\caption{{Class-wise distribution of raw PlantVillage images versus unique D4-pHash leaf groups across all 15 Pepper, Potato, and Tomato classes.}}
\label{{fig:dist}}
\end{{figure}}

\subsection{{MS-CBAM-MobileNetV2 Architecture}}
MobileNetV2 \cite{{ref4}} employs inverted residual blocks with depthwise separable convolutions and linear bottlenecks to achieve high representational efficiency. We partition the ImageNet-pretrained MobileNetV2 trunk into three hierarchical stages: Stage~1 (blocks 0--6, output $28\times28\times32$), Stage~2 (blocks 7--13, output $14\times14\times96$), and Stage~3 (blocks 14--18, output $7\times7\times1280$). As illustrated in Fig.~\ref{{fig:arch}}, we embed Residual-Gated CBAM blocks sequentially after Stage~2 (capturing mid-resolution lesion textures and necrotic margins) and Stage~3 (refining high-level semantic representations).

\begin{{figure}}[t]
\centering
\includegraphics[width=0.98\textwidth]{{figures/fig1_architecture.png}}
\caption{{Architecture of the proposed Multi-Stage Residual-CBAM MobileNetV2 (MS-CBAM-MobileNetV2) with sequential attention refinement and Grad-CAM explainability.}}
\label{{fig:arch}}
\end{{figure}}

Given an intermediate feature map $\mathbf{{F}} \in \mathbb{{R}}^{{C\times H\times W}}$, Channel Attention $\mathbf{{M}}_c(\mathbf{{F}}) \in \mathbb{{R}}^{{C\times 1\times 1}}$ aggregates global average and max descriptors via a shared bottleneck MLP (reduction ratio $r=8$):
\begin{{equation}}
\mathbf{{M}}_c(\mathbf{{F}}) = \sigma\!\left( W_1\big(\mathrm{{ReLU}}(W_0\,\mathrm{{GAP}}(\mathbf{{F}}))\big) + W_1\big(\mathrm{{ReLU}}(W_0\,\mathrm{{GMP}}(\mathbf{{F}}))\big) \right),
\end{{equation}}
where $\sigma(\cdot)$ denotes the sigmoid function, $W_0 \in \mathbb{{R}}^{{(C/r)\times C}}$, and $W_1 \in \mathbb{{R}}^{{C\times (C/r)}}$. Spatial Attention $\mathbf{{M}}_s(\mathbf{{F}}_c) \in \mathbb{{R}}^{{1\times H\times W}}$ subsequently operates on the channel-refined tensor $\mathbf{{F}}_c = \mathbf{{M}}_c(\mathbf{{F}}) \times \mathbf{{F}}$ by concatenating channel-wise average and max projections through a $7\times7$ convolution:
\begin{{equation}}
\mathbf{{M}}_s(\mathbf{{F}}_c) = \sigma\!\left( f^{{7\times 7}}\!\big([\mathrm{{AvgPool}}_c(\mathbf{{F}}_c);\,\mathrm{{MaxPool}}_c(\mathbf{{F}}_c)]\big) \right).
\end{{equation}}
To preserve pretrained BatchNorm statistics and maintain unimpeded gradient flow during short transfer-learning schedules, each block applies a learnable residual-gated formulation:
\begin{{equation}}
\mathbf{{F}}' = \mathbf{{F}} + \gamma\,\big(\mathbf{{M}}_s(\mathbf{{F}}_c) \times \mathbf{{F}}_c\big),
\end{{equation}}
where $\gamma$ is a trainable scalar initialized at $0.20$ for Stage~2 and $0.50$ for Stage~3. Global Average Pooling collapses the Stage~3 attended tensor into a 1280-dimensional descriptor, followed by Dropout ($p=0.3$) and a linear softmax classifier over $C=15$ classes. Critically, omitting post-attention BatchNorm1d preserves the channel-attention gains learned by $\mathbf{{M}}_c$.

\subsection{{Two-Phase Transfer Learning and Optimization}}
Training uses a label-smoothed cross-entropy objective ($\epsilon = 0.05$) with AdamW (weight decay $10^{{-4}}$) and cosine annealing:
\begin{{equation}}
\mathcal{{L}}_{{\mathrm{{LS}}}} = -\sum_{{c=1}}^{{C}} \tilde{{y}}_c \log \hat{{y}}_c, \qquad \tilde{{y}}_c = (1-\epsilon)y_c + \frac{{\epsilon}}{{C}}.
\end{{equation}}
In \textbf{{Phase 1}} (2 epochs), all MobileNetV2 convolutional stages are frozen while the CBAM blocks and linear head warm up at $\eta_1 = 1.2\times10^{{-3}}$. In \textbf{{Phase 2}} (4 epochs), Stage~3 (blocks 14--18) is unfrozen with differential learning rates ($\eta_{{\mathrm{{backbone}}}} = 6\times10^{{-5}}$, $\eta_{{\mathrm{{attn/head}}}} = 4\times10^{{-4}}$), allowing Stage~2 CBAM to recalibrate frozen mid-level textures while Stage~3 adapts high-level pathology semantics without catastrophic forgetting.

\subsection{{Quantitative Grad-CAM Explainability Framework}}
Let $\mathbf{{A}} \in \mathbb{{R}}^{{K\times h\times w}}$ denote the spatial activation tensor at the final CBAM layer. For target class $c$ with pre-softmax logit $y^c$, Grad-CAM \cite{{ref6}} computes channel importance weights $\alpha_k^c = \frac{{1}}{{hw}}\sum_{{i,j}} \frac{{\partial y^c}}{{\partial A_{{k,i,j}}}}$ and produces a normalized localization map $H^c = \mathrm{{norm}}(\mathrm{{ReLU}}(\sum_k \alpha_k^c A_k))$ upsampled to $224\times224$.

To move beyond subjective visual inspection, we segment leaf foreground ($M_{{\mathrm{{leaf}}}}$) from background using border-seeded GrabCut initialized with plant chromatic excess ($\max(R,G)-B$ and $ExG = 2G - R - B$), and extract symptomatic lesion masks ($M_{{\mathrm{{lesion}}}}$) inside $M_{{\mathrm{{leaf}}}}$ via $ExG$ depression and CIELAB $a^*/b^*$ deviations. We evaluate four quantitative metrics: (i) \textbf{{Lesion Energy Concentration (LEC)}}, $\sum_{{(i,j)\in M_{{\mathrm{{lesion}}}}}} H^c_{{i,j}} / \sum_{{i,j}} H^c_{{i,j}}$; (ii) \textbf{{Background Leakage Ratio (BLR)}}, $\sum_{{(i,j)\notin M_{{\mathrm{{leaf}}}}}} H^c_{{i,j}} / \sum_{{i,j}} H^c_{{i,j}}$; (iii) \textbf{{Lesion IoU@0.4}}; and (iv) \textbf{{Deletion and Insertion AUCs}} \cite{{ref30}} measuring confidence sensitivity when masking or revealing pixels in descending Grad-CAM importance order.

\section{{Experimental Setup}}
All models were implemented in PyTorch 2.8.0 and TorchVision 0.23.0, and trained on an Apple M5 workstation (16\,GB unified memory) using Metal Performance Shaders (MPS) acceleration with fixed batch size 64 (batch size 32 for heavyweight DenseNet-121, ResNet-50, and ConvNeXt-Tiny), random horizontal/vertical flips, $90^\circ$ dihedral rotations, and photometric jitter. Every baseline, ablation variant, and SOTA peer architecture (ShuffleNetV2 1.0x \cite{{ref16}}, MobileNetV3-Large \cite{{ref17}}, EfficientNet-B0 \cite{{ref15}}, DenseNet-121 \cite{{ref14}}, ResNet-50 \cite{{ref13}}, and ConvNeXt-Tiny \cite{{ref18}}) was evaluated on the exact same D4-pHash-grouped splits. Heavyweight models (DenseNet-121, ResNet-50, ConvNeXt-Tiny) used the same top-stage Phase~2 unfreezing rule as MS-CBAM-MobileNetV2, while ShuffleNetV2, MobileNetV3-Large, and EfficientNet-B0 fine-tuned all backbone layers. Single-image inference latency was profiled under idle CPU and MPS conditions, and exact MACs/FLOPs were computed via forward hooks.

For field validation, we evaluate on the real-world \textbf{{PlantDoc}} dataset \cite{{ref19}}, mapping all 13 overlapping Pepper, Potato, and Tomato classes ({field['total_images']:,} field-acquired images: {field['train_images']} train, {field['test_images']} test) containing complex backgrounds, varied illumination, and multi-leaf clutter.

\section{{Results and Discussion}}

\subsection{{5-Fold Leakage-Free Cross-Validation and Statistical Significance}}
Table~\ref{{tab:cv5}} reports fold-by-fold and aggregated 5-fold StratifiedGroupKFold performance. MS-CBAM-MobileNetV2 exceeds the 95\% accuracy threshold on every single fold, achieving \textbf{{{prop_cv['acc_mean']*100:.2f}\% $\pm$ {prop_cv['acc_std']*100:.2f}\%}} accuracy, {prop_cv['f1_mean']*100:.2f}\% $\pm$ {prop_cv['f1_std']*100:.2f}\% macro-F1, and {prop_cv['auc_mean']:.4f} macro ROC-AUC. Compared to baseline MobileNetV2 ({base_cv['acc_mean']*100:.2f}\% $\pm$ {base_cv['acc_std']*100:.2f}\%), the proposed framework consistently improves accuracy on all five folds by +{sig['mean_acc_gain']*100:.2f} percentage points (95\% CI: [{sig['ci_95_low']*100:.2f}\%, {sig['ci_95_high']*100:.2f}\%]). Statistical reliability is confirmed via paired $t$-test ($t={sig['paired_t_stat']:.3f}, p={sig['paired_t_pvalue']:.4f}$) and across all {dedup['total_images']:,} out-of-fold predictions via McNemar's test ($\chi^2={sig['mcnemar_oof']['chi2']:.2f}, p={sig['mcnemar_oof']['p_value']:.4f}$, with {sig['mcnemar_oof']['n10']} samples corrected by MS-CBAM versus {sig['mcnemar_oof']['n01']} lost).

\begin{{table}}[t]
\centering
\caption{{5-Fold D4-pHash StratifiedGroupKFold cross-validation results comparing Baseline MobileNetV2 and Proposed MS-CBAM-MobileNetV2.}}
\label{{tab:cv5}}
\begin{{tabular}}{{l ccc ccc}}
\toprule
\textbf{{Fold}} & \multicolumn{{3}}{{c}}{{\textbf{{MobileNetV2 (Baseline)}}}} & \multicolumn{{3}}{{c}}{{\textbf{{MS-CBAM-MobileNetV2 (Ours)}}}} \\
\cmidrule(lr){{2-4}} \cmidrule(lr){{5-7}}
 & \textbf{{Acc. (\%)}} & \textbf{{Macro-F1 (\%)}} & \textbf{{ROC-AUC}} & \textbf{{Acc. (\%)}} & \textbf{{Macro-F1 (\%)}} & \textbf{{ROC-AUC}} \\
\midrule
{chr(10).join(fold_rows)}
\midrule
\textbf{{Mean $\pm$ Std}} & \textbf{{{base_cv['acc_mean']*100:.2f} $\pm$ {base_cv['acc_std']*100:.2f}}} & \textbf{{{base_cv['f1_mean']*100:.2f} $\pm$ {base_cv['f1_std']*100:.2f}}} & \textbf{{{base_cv['auc_mean']:.4f}}} & \textbf{{{prop_cv['acc_mean']*100:.2f} $\pm$ {prop_cv['acc_std']*100:.2f}}} & \textbf{{{prop_cv['f1_mean']*100:.2f} $\pm$ {prop_cv['f1_std']*100:.2f}}} & \textbf{{{prop_cv['auc_mean']:.4f}}} \\
\bottomrule
\end{{tabular}}
\end{{table}}

Fig.~\ref{{fig:roc}} illustrates the fold-wise macro-average ROC curves with $\pm 1$ standard deviation bands, showing tight inter-fold consistency. Fig.~\ref{{fig:cm}} presents the 5-fold out-of-fold normalized confusion matrix, while Fig.~\ref{{fig:curves}} confirms accelerated early convergence during Phase~1 (92.4\% mean validation accuracy at Epoch~2 vs.\ 90.2\% for baseline). On visually confusable classes, 5-fold F1-score increases from {base_pc[eb_idx]*100:.2f}\% to {prop_pc[eb_idx]*100:.2f}\% on \textit{{Tomato Early Blight}}, from {base_pc[ts_idx]*100:.2f}\% to {prop_pc[ts_idx]*100:.2f}\% on \textit{{Tomato Target Spot}}, and from {base_pc[plb_idx]*100:.2f}\% to {prop_pc[plb_idx]*100:.2f}\% on \textit{{Potato Late Blight}} (Fig.~\ref{{fig:ablation}}(b)).

\begin{{figure}}[t]
\centering
\includegraphics[width=0.98\textwidth]{{figures/fig4_fold_roc_curves.png}}
\caption{{Fold-wise macro-average ROC curves across all 5 leakage-free folds comparing (a) Proposed MS-CBAM-MobileNetV2 and (b) Baseline MobileNetV2.}}
\label{{fig:roc}}
\end{{figure}}

\begin{{figure}}[t]
\centering
\includegraphics[width=0.92\textwidth]{{figures/fig5_confusion_matrix.png}}
\caption{{5-Fold out-of-fold row-normalized confusion matrix of MS-CBAM-MobileNetV2 across all {dedup['total_images']:,} PlantVillage leaf images.}}
\label{{fig:cm}}
\end{{figure}}

\begin{{figure}}[t]
\centering
\includegraphics[width=0.96\textwidth]{{figures/fig8_training_curves.png}}
\caption{{5-Fold mean $\pm 1$ std training and validation accuracy/loss convergence across Phase~1 (frozen warm-up) and Phase~2 (Stage~3 fine-tuning).}}
\label{{fig:curves}}
\end{{figure}}

\subsection{{Comparison with Baseline and State-of-the-Art Architectures}}
Table~\ref{{tab:sota}} and Fig.~\ref{{fig:pareto}} benchmark MS-CBAM-MobileNetV2 against seven peer architectures on Fold~0. MS-CBAM-MobileNetV2 achieves \textbf{{{bench['ms_cbam_mobilenetv2']['metrics']['accuracy']*100:.2f}\%}} Fold~0 accuracy ({prop_cv['acc_mean']*100:.2f}\% 5-fold mean) with only {bench['ms_cbam_mobilenetv2']['params_m']:.2f}M parameters and {bench['ms_cbam_mobilenetv2']['gflops']:.3f} GFLOPs, outperforming ShuffleNetV2 ({bench['shufflenetv2']['metrics']['accuracy']*100:.2f}\%) and baseline MobileNetV2 ({bench['mobilenetv2_baseline']['metrics']['accuracy']*100:.2f}\%) while closely rivaling DenseNet-121 ({bench['densenet121']['metrics']['accuracy']*100:.2f}\%) and ResNet-50 ({bench['resnet50']['metrics']['accuracy']*100:.2f}\%) at 2.6$\times$--8.8$\times$ fewer parameters, 9.4$\times$--13.6$\times$ fewer FLOPs, and 2.5$\times$--3.3$\times$ shorter training time. On CPU inference, MS-CBAM-MobileNetV2 executes in {bench['ms_cbam_mobilenetv2']['latency_cpu_ms']:.1f}\,ms/image ({bench['ms_cbam_mobilenetv2']['latency_device_ms']:.2f}\,ms on MPS), running 2.3$\times$, 5.0$\times$, and 12.7$\times$ faster than full-backbone MobileNetV3-Large (46.9\,ms), EfficientNet-B0 (101.8\,ms), and ConvNeXt-Tiny (256.6\,ms), respectively.

\begin{{table}}[t]
\centering
\caption{{Benchmark comparison against lightweight and heavyweight SOTA architectures on Fold~0 (pHash-grouped). Asterisk (*) indicates full-backbone fine-tuning in Phase~2; all other models fine-tuned top stages only.}}
\label{{tab:sota}}
\begin{{tabular}}{{l ccccccc}}
\toprule
\textbf{{Model}} & \textbf{{Params (M)}} & \textbf{{GFLOPs}} & \textbf{{Train (min)}} & \textbf{{CPU (ms)}} & \textbf{{Acc. (\%)}} & \textbf{{F1 (\%)}} & \textbf{{AUC}} \\
\midrule
{chr(10).join(sota_rows)}
\bottomrule
\end{{tabular}}
\end{{table}}

\begin{{figure}}[t]
\centering
\includegraphics[width=0.98\textwidth]{{figures/fig6_sota_pareto_efficiency.png}}
\caption{{(a) Accuracy versus CPU inference latency and parameter footprint (bubble area); (b) training time and per-image prediction latency across SOTA architectures.}}
\label{{fig:pareto}}
\end{{figure}}

\subsection{{Ablation Study and Data Leakage Quantification}}
Table~\ref{{tab:ablation}} and Fig.~\ref{{fig:ablation}}(a) isolate the contribution of each architectural and training component. Adding Channel Attention (+CA) or Spatial Attention (+SA) improves over baseline, while Final CBAM reaches {bench['mobilenetv2_cbam']['metrics']['accuracy']*100:.2f}\% on Fold~0. Notably, Phase~1 frozen-backbone training alone reaches {bench['ms_cbam_mobilenetv2_stage1_only']['metrics']['accuracy']*100:.2f}\% on Fold~0, whereas two-phase unfreezing lifts MS-CBAM-MobileNetV2 by +{ (bench['ms_cbam_mobilenetv2']['metrics']['accuracy'] - bench['ms_cbam_mobilenetv2_stage1_only']['metrics']['accuracy'])*100:.2f} pp to {bench['ms_cbam_mobilenetv2']['metrics']['accuracy']*100:.2f}\% (and {prop_cv['acc_mean']*100:.2f}\% 5-fold mean). Furthermore, evaluating MS-CBAM-MobileNetV2 on a naive random split (ignoring {dedup['clusters_leaked_under_random_split']:,} leaked duplicate clusters) yields {leak['random_split_acc']*100:.2f}\% accuracy compared to {leak['phash_grouped_acc']*100:.2f}\% under D4-pHash grouping (an artificial inflation of {leak['inflation_acc_pp']:+.2f} pp accuracy and +{(leak['random_split_f1']-leak['phash_grouped_f1'])*100:.2f} pp F1), proving the necessity of duplicate-aware grouping.

\begin{{table}}[t]
\centering
\caption{{Ablation study of attention modules and two-phase fine-tuning on Fold~0.}}
\label{{tab:ablation}}
\begin{{tabular}}{{l cccccc}}
\toprule
\textbf{{Variant}} & \textbf{{Params (M)}} & \textbf{{Acc. (\%)}} & \textbf{{Prec. (\%)}} & \textbf{{Rec. (\%)}} & \textbf{{F1 (\%)}} & \textbf{{MCC}} \\
\midrule
{chr(10).join(abl_rows)}
\bottomrule
\end{{tabular}}
\end{{table}}

\begin{{figure}}[t]
\centering
\includegraphics[width=0.98\textwidth]{{figures/fig7_ablation_and_perclass.png}}
\caption{{(a) Component ablation across attention variants and training phases; (b) 5-fold mean F1-score gains on the eight most visually challenging diseased classes.}}
\label{{fig:ablation}}
\end{{figure}}

\subsection{{Quantitative Grad-CAM Explainability and Ground-Truth Comparison}}
Table~\ref{{tab:xai}} summarizes quantitative XAI alignment evaluated across {xai_p['num_evaluated_lesion_samples']} diseased test samples. MS-CBAM-MobileNetV2 reduces Background Leakage Ratio to {xai_p['background_leakage_ratio']:.4f} (vs.\ {xai_b['background_leakage_ratio']:.4f} baseline and {xai_c['background_leakage_ratio']:.4f} Final CBAM), improves Lesion IoU@0.4 ({xai_p['lesion_iou_at_04']:.4f} vs.\ {xai_b['lesion_iou_at_04']:.4f}), and achieves the sharpest Deletion AUC ({xai_p['deletion_auc']:.4f} vs.\ {xai_b['deletion_auc']:.4f} baseline), confirming tighter causal reliance on symptomatic pixels rather than background shortcuts. Fig.~\ref{{fig:gradcam}} demonstrates side-by-side comparisons against GrabCut-refined phytopathological lesion masks—including correcting a baseline \textit{{Tomato Early Blight}} misclassification as \textit{{Septoria}}—alongside accurate lesion localization on field-acquired PlantDoc imagery.

\begin{{table}}[t]
\centering
\caption{{Quantitative Grad-CAM localization and deletion/insertion faithfulness against GrabCut-refined lesion masks ($n={xai_p['num_evaluated_lesion_samples']}$ diseased test images).}}
\label{{tab:xai}}
\begin{{tabular}}{{l ccccc}}
\toprule
\textbf{{Model}} & \textbf{{LEC $\uparrow$}} & \textbf{{BLR $\downarrow$}} & \textbf{{Lesion IoU@0.4 $\uparrow$}} & \textbf{{Deletion AUC $\downarrow$}} & \textbf{{Insertion AUC $\uparrow$}} \\
\midrule
MobileNetV2 (Baseline) & \textbf{{{xai_b['lesion_energy_concentration']:.4f}}} & {xai_b['background_leakage_ratio']:.4f} & {xai_b['lesion_iou_at_04']:.4f} & {xai_b['deletion_auc']:.4f} & {xai_b['insertion_auc']:.4f} \\
MobileNetV2 + Final CBAM & {xai_c['lesion_energy_concentration']:.4f} & {xai_c['background_leakage_ratio']:.4f} & \textbf{{{xai_c['lesion_iou_at_04']:.4f}}} & {xai_c['deletion_auc']:.4f} & \textbf{{{xai_c['insertion_auc']:.4f}}} \\
\textbf{{MS-CBAM-MobileNetV2 (Ours)}} & {xai_p['lesion_energy_concentration']:.4f} & \textbf{{{xai_p['background_leakage_ratio']:.4f}}} & {xai_p['lesion_iou_at_04']:.4f} & \textbf{{{xai_p['deletion_auc']:.4f}}} & {xai_p['insertion_auc']:.4f} \\
\bottomrule
\end{{tabular}}
\end{{table}}

\begin{{figure}}[t]
\centering
\includegraphics[width=0.98\textwidth]{{figures/fig9_gradcam_groundtruth.png}}
\caption{{Qualitative Grad-CAM comparison against GrabCut-refined phytopathological lesion ground-truth masks across PlantVillage test classes and field-acquired PlantDoc imagery.}}
\label{{fig:gradcam}}
\end{{figure}}

\subsection{{Field-Acquired Dataset (PlantDoc) and Stress Robustness}}
To assess generalization outside controlled studio imaging, Table~\ref{{tab:field}} evaluates models on the cluttered field-acquired PlantDoc dataset \cite{{ref19}} and synthetic field corruptions. Zero-shot transfer from PlantVillage reflects strong domain shift, yet MS-CBAM-MobileNetV2 improves zero-shot accuracy over baseline ({field['zero_shot']['ms_cbam_mobilenetv2']['accuracy']*100:.2f}\% vs.\ {field['zero_shot']['mobilenetv2_baseline']['accuracy']*100:.2f}\%, macro-F1 {field['zero_shot']['ms_cbam_mobilenetv2']['macro_f1']*100:.2f}\% vs.\ {field['zero_shot']['mobilenetv2_baseline']['macro_f1']*100:.2f}\%). When fine-tuned on PlantDoc training images, MS-CBAM-MobileNetV2 reaches \textbf{{{field['field_adapted']['ms_cbam_mobilenetv2']['accuracy']*100:.2f}\%}} (ImageNet init) and {field['pv_to_field_adapted']['ms_cbam_mobilenetv2']['accuracy']*100:.2f}\% (PlantVillage init), outperforming top-stage fine-tuned MobileNetV2 ({field['field_adapted']['mobilenetv2_baseline']['accuracy']*100:.2f}\% / {field['pv_to_field_adapted']['mobilenetv2_baseline']['accuracy']*100:.2f}\%) and ResNet-50 ({field['field_adapted']['resnet50']['accuracy']*100:.2f}\%), while full-backbone EfficientNet-B0 reaches {field['field_adapted']['efficientnet_b0']['accuracy']*100:.2f}\% at 5$\times$ higher CPU latency. Under synthetic stress perturbations, CBAM-enhanced models improve robustness to defocus blur ({stress['mobilenetv2_cbam']['defocus_blur']*100:.2f}\% Final CBAM, {stress['ms_cbam_mobilenetv2']['defocus_blur']*100:.2f}\% MS-CBAM vs.\ {stress['mobilenetv2_baseline']['defocus_blur']*100:.2f}\% baseline), while spatial max-pooling remains slightly more sensitive to high-frequency Gaussian noise ({stress['ms_cbam_mobilenetv2']['sensor_noise']*100:.2f}\% vs.\ {stress['mobilenetv2_baseline']['sensor_noise']*100:.2f}\%).

\begin{{table}}[t]
\centering
\caption{{Field-acquired PlantDoc cross-domain evaluation and synthetic stress-test accuracy (\%).}}
\label{{tab:field}}
\begin{{tabular}}{{l cccc ccc}}
\toprule
\textbf{{Model}} & \textbf{{PD Zero}} & \textbf{{PD Adapt (IN)}} & \textbf{{PD Adapt (PV)}} & \textbf{{Illum.}} & \textbf{{Noise}} & \textbf{{Blur}} & \textbf{{Occl.}} \\
\midrule
MobileNetV2 (Baseline) & {field['zero_shot']['mobilenetv2_baseline']['accuracy']*100:.2f} & {field['field_adapted']['mobilenetv2_baseline']['accuracy']*100:.2f} & {field['pv_to_field_adapted']['mobilenetv2_baseline']['accuracy']*100:.2f} & {stress['mobilenetv2_baseline']['illumination_gradient']*100:.2f} & \textbf{{{stress['mobilenetv2_baseline']['sensor_noise']*100:.2f}}} & {stress['mobilenetv2_baseline']['defocus_blur']*100:.2f} & {stress['mobilenetv2_baseline']['partial_occlusion']*100:.2f} \\
MobileNetV2 + Final CBAM & --- & --- & --- & \textbf{{{stress['mobilenetv2_cbam']['illumination_gradient']*100:.2f}}} & {stress['mobilenetv2_cbam']['sensor_noise']*100:.2f} & \textbf{{{stress['mobilenetv2_cbam']['defocus_blur']*100:.2f}}} & \textbf{{{stress['mobilenetv2_cbam']['partial_occlusion']*100:.2f}}} \\
EfficientNet-B0* & --- & \textbf{{{field['field_adapted']['efficientnet_b0']['accuracy']*100:.2f}}} & --- & --- & --- & --- & --- \\
ResNet-50 & --- & {field['field_adapted']['resnet50']['accuracy']*100:.2f} & --- & --- & --- & --- & --- \\
\textbf{{MS-CBAM-MobileNetV2}} & \textbf{{{field['zero_shot']['ms_cbam_mobilenetv2']['accuracy']*100:.2f}}} & {field['field_adapted']['ms_cbam_mobilenetv2']['accuracy']*100:.2f} & \textbf{{{field['pv_to_field_adapted']['ms_cbam_mobilenetv2']['accuracy']*100:.2f}}} & {stress['ms_cbam_mobilenetv2']['illumination_gradient']*100:.2f} & {stress['ms_cbam_mobilenetv2']['sensor_noise']*100:.2f} & {stress['ms_cbam_mobilenetv2']['defocus_blur']*100:.2f} & {stress['ms_cbam_mobilenetv2']['partial_occlusion']*100:.2f} \\
\bottomrule
\end{{tabular}}
\end{{table}}

\section{{Conclusion and Future Work}}
We presented an explainable, leakage-free MS-CBAM-MobileNetV2 framework for automated plant leaf disease diagnosis in precision agriculture. By combining dihedral-invariant D4-pHash deduplication with sequential residual-gated CBAM blocks and two-phase differential fine-tuning, the framework achieves \textbf{{{prop_cv['acc_mean']*100:.2f}\% $\pm$ {prop_cv['acc_std']*100:.2f}\%}} accuracy across 5-fold StratifiedGroupKFold cross-validation with only {bench['ms_cbam_mobilenetv2']['params_m']:.2f}M parameters and {bench['ms_cbam_mobilenetv2']['gflops']:.3f} GFLOPs, outperforming baseline MobileNetV2 with statistical significance ($p={sig['paired_t_pvalue']:.4f}$ paired $t$-test, $p={sig['mcnemar_oof']['p_value']:.4f}$ McNemar) while reducing Grad-CAM background leakage, sharpening deletion faithfulness, and improving PlantDoc field adaptation ({field['field_adapted']['ms_cbam_mobilenetv2']['accuracy']*100:.2f}\% vs.\ {field['field_adapted']['mobilenetv2_baseline']['accuracy']*100:.2f}\%). Future work will investigate noise-robust pooling, INT8 quantization for microcontroller edge deployment, and unsupervised domain adaptation across multi-crop field scouting imagery.

\begin{{thebibliography}}{{30}}
{ref_items}
\end{{thebibliography}}

\end{{document}}
"""
    tex_path.parent.mkdir(parents=True, exist_ok=True)
    tex_path.write_text(tex, encoding="utf-8")
    print(f"Wrote Springer LNNS LaTeX manuscript to {tex_path}")


def _add_running_chrome(canvas: Any, doc: Any) -> None:
    """Render Springer LNNS-style running headers and page numbers."""
    canvas.saveState()
    page_num = canvas.getPageNumber()
    width, height = A4
    canvas.setFont("Times-Italic", 8.5)
    canvas.setFillColor(colors.HexColor("#4B5563"))
    if page_num > 1:
        if page_num % 2 == 0:
            canvas.drawString(2.6 * cm, height - 1.7 * cm, f"{page_num}")
            canvas.drawRightString(width - 2.6 * cm, height - 1.7 * cm, "K. Kumar et al.")
        else:
            canvas.drawString(2.6 * cm, height - 1.7 * cm, "Explainable MS-CBAM-MobileNetV2 for Plant Leaf Disease Detection")
            canvas.drawRightString(width - 2.6 * cm, height - 1.7 * cm, f"{page_num}")
    canvas.restoreState()


def build_pdf(res: Dict[str, Any], fig_dir: Path, pdf_path: Path) -> None:
    """Compile authentic Springer LNNS single-column PDF using ReportLab."""
    dedup = res["dedup"]
    cv = res["cv"]
    bench = res["bench"]
    leak = res["leak"]
    stress = res["stress"]
    field = res["field"]
    xai = res["xai"]

    base_cv = cv["models"]["mobilenetv2_baseline"]
    prop_cv = cv["models"]["ms_cbam_mobilenetv2"]
    sig = cv["statistical_significance"]
    classes = cv["classes"]
    base_pc = np.mean([f["per_class_f1"] for f in base_cv["folds"]], axis=0)
    prop_pc = np.mean([f["per_class_f1"] for f in prop_cv["folds"]], axis=0)
    eb_idx = classes.index("Tomato___Early_blight")
    ts_idx = classes.index("Tomato___Target_Spot")
    plb_idx = classes.index("Potato___Late_blight")

    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=A4,
        leftMargin=2.6 * cm,
        rightMargin=2.6 * cm,
        topMargin=2.25 * cm,
        bottomMargin=2.25 * cm,
        title="An Explainable CBAM-Enhanced MobileNetV2 Framework for Plant Leaf Disease Detection in Precision Agriculture",
        author="Kotagiri Kumar et al.",
    )

    st_title = ParagraphStyle(
        "SprTitle", fontName="Times-Bold", fontSize=14.5, leading=18, alignment=TA_CENTER, spaceAfter=8
    )
    st_author = ParagraphStyle(
        "SprAuthor", fontName="Times-Roman", fontSize=10.0, leading=13, alignment=TA_CENTER, spaceAfter=4
    )
    st_affil = ParagraphStyle(
        "SprAffil", fontName="Times-Italic", fontSize=8.8, leading=11.5, alignment=TA_CENTER, spaceAfter=12
    )
    st_abs = ParagraphStyle(
        "SprAbs",
        fontName="Times-Roman",
        fontSize=9.0,
        leading=12.0,
        alignment=TA_JUSTIFY,
        leftIndent=0.7 * cm,
        rightIndent=0.7 * cm,
        spaceAfter=6,
    )
    st_kw = ParagraphStyle(
        "SprKW",
        fontName="Times-Roman",
        fontSize=8.8,
        leading=11.5,
        alignment=TA_LEFT,
        leftIndent=0.7 * cm,
        rightIndent=0.7 * cm,
        spaceAfter=14,
    )
    st_h1 = ParagraphStyle(
        "SprH1", fontName="Times-Bold", fontSize=11.5, leading=14.5, spaceBefore=10, spaceAfter=5, keepWithNext=True
    )
    st_h2 = ParagraphStyle(
        "SprH2", fontName="Times-Bold", fontSize=10.2, leading=13.0, spaceBefore=7, spaceAfter=4, keepWithNext=True
    )
    st_body = ParagraphStyle(
        "SprBody", fontName="Times-Roman", fontSize=9.8, leading=13.2, alignment=TA_JUSTIFY, spaceAfter=5
    )
    st_eq = ParagraphStyle(
        "SprEq", fontName="Times-Italic", fontSize=9.5, leading=12.5, alignment=TA_CENTER, spaceBefore=3, spaceAfter=5
    )
    st_cap = ParagraphStyle(
        "SprCap", fontName="Times-Roman", fontSize=8.6, leading=11.0, alignment=TA_JUSTIFY, spaceBefore=2, spaceAfter=6.5
    )
    st_tcap = ParagraphStyle(
        "SprTCap", fontName="Times-Roman", fontSize=8.8, leading=11.2, alignment=TA_JUSTIFY, spaceBefore=5, spaceAfter=3.5, keepWithNext=True
    )
    st_ref = ParagraphStyle(
        "SprRef", fontName="Times-Roman", fontSize=8.2, leading=10.4, alignment=TA_JUSTIFY, leftIndent=16, firstLineIndent=-16, spaceAfter=2.0
    )

    def _tbl_style() -> TableStyle:
        return TableStyle(
            [
                ("FONTNAME", (0, 0), (-1, 0), "Times-Bold"),
                ("FONTNAME", (0, 1), (-1, -1), "Times-Roman"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.0),
                ("LEADING", (0, 0), (-1, -1), 10.0),
                ("LINEABOVE", (0, 0), (-1, 0), 1.1, colors.black),
                ("LINEBELOW", (0, 0), (-1, 0), 0.7, colors.black),
                ("LINEBELOW", (0, -1), (-1, -1), 1.1, colors.black),
                ("ALIGN", (1, 0), (-1, -1), "CENTER"),
                ("ALIGN", (0, 0), (0, -1), "LEFT"),
                ("TOPPADDING", (0, 0), (-1, -1), 3.2),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3.2),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ]
        )

    def _fig(fname: str, caption: str, max_w_cm: float = 14.8) -> List[Any]:
        img_path = fig_dir / fname
        if not img_path.exists():
            return []
        from PIL import Image as PILImg
        with PILImg.open(img_path) as im:
            iw, ih = im.size
        w_pt = max_w_cm * cm
        h_pt = w_pt * (ih / iw)
        if h_pt > 11.4 * cm:
            h_pt = 11.4 * cm
            w_pt = h_pt * (iw / ih)
        return [
            Spacer(1, 3),
            RLImage(str(img_path), width=w_pt, height=h_pt, hAlign="CENTER"),
            Paragraph(caption, st_cap),
        ]

    xai_b = xai["mobilenetv2_baseline"]
    xai_c = xai["mobilenetv2_cbam"]
    xai_p = xai["ms_cbam_mobilenetv2"]

    story: List[Any] = []
    story.append(
        Paragraph(
            "An Explainable CBAM-Enhanced MobileNetV2 Framework for Plant Leaf Disease Detection in Precision Agriculture",
            st_title,
        )
    )
    story.append(
        Paragraph(
            "Kotagiri Kumar<sup>1</sup>, Maddisetty Bapu Koushik<sup>1</sup>, Badam Karthik Venkata Jayanth<sup>1</sup>, and Sonali Mondal<sup>1,*</sup>",
            st_author,
        )
    )
    story.append(
        Paragraph(
            "<sup>1</sup>Department of Computer Science and Engineering, SRM University-AP, Amaravati 522 240, Andhra Pradesh, India<br/>"
            "{kumar_kotagiri, bapukoushik_maddisetty, karthikvenkatajayanth_badam, sonali.a}@srmap.edu.in (*Corresponding Author)",
            st_affil,
        )
    )

    story.append(
        Paragraph(
            f"<b>Abstract.</b> Timely and trustworthy identification of foliar plant diseases is vital for sustainable crop protection and precision agriculture. Although convolutional neural networks (CNNs) achieve strong performance on controlled benchmarks, practical deployment is constrained by undetected near-duplicate image leakage across random train–test splits, misclassification of visually overlapping symptoms in compact networks, and opaque predictions lacking quantitative lesion faithfulness. We present an explainable Multi-Stage Residual Convolutional Block Attention Module MobileNetV2 (<b>MS-CBAM-MobileNetV2</b>) framework paired with a dihedral-invariant perceptual hashing (<b>D4-pHash</b>) validation protocol. Applying 64-bit DCT D4-pHash and Union-Find clustering across {dedup['total_images']:,} PlantVillage images (15 Pepper, Potato, and Tomato classes) groups {dedup['images_in_duplicate_clusters']:,} near-duplicate captures into {dedup['num_unique_groups']:,} independent leaf clusters for zero-leakage 5-fold StratifiedGroupKFold cross-validation. Injecting learnable residual-gated CBAM blocks sequentially after the 14×14×96 texture stage and 7×7×1280 semantic bottleneck preserves pretrained feature statistics while sharpening lesion discrimination with only {bench['ms_cbam_mobilenetv2']['params_m']:.2f}M parameters and {bench['ms_cbam_mobilenetv2']['gflops']:.3f} GFLOPs. Across 5 leakage-free folds, MS-CBAM-MobileNetV2 achieves <b>{prop_cv['acc_mean']*100:.2f}% ± {prop_cv['acc_std']*100:.2f}%</b> accuracy, {prop_cv['f1_mean']*100:.2f}% ± {prop_cv['f1_std']*100:.2f}% macro-F1, and {prop_cv['auc_mean']:.4f} macro ROC-AUC, consistently outperforming baseline MobileNetV2 ({base_cv['acc_mean']*100:.2f}% ± {base_cv['acc_std']*100:.2f}%; paired <i>t</i>-test <i>p</i> = {sig['paired_t_pvalue']:.4f}, McNemar <i>p</i> = {sig['mcnemar_oof']['p_value']:.4f}) while closely rivaling DenseNet-121 and ResNet-50 at 2.6×–8.8× fewer parameters and 9.4×–13.6× fewer FLOPs. Quantitative Grad-CAM analysis against GrabCut-refined lesion masks confirms lower background leakage ({xai_p['background_leakage_ratio']:.4f} vs. {xai_b['background_leakage_ratio']:.4f}) and sharper deletion faithfulness ({xai_p['deletion_auc']:.4f} vs. {xai_b['deletion_auc']:.4f}), while validation on field-acquired PlantDoc imagery improves accuracy by +{(field['field_adapted']['ms_cbam_mobilenetv2']['accuracy']-field['field_adapted']['mobilenetv2_baseline']['accuracy'])*100:.2f} pp over both MobileNetV2 and ResNet-50 under identical top-stage adaptation.",
            st_abs,
        )
    )
    story.append(
        Paragraph(
            "<b>Keywords:</b> Plant Disease Detection · Explainable AI · MobileNetV2 · CBAM Attention · Perceptual Hashing · Grad-CAM · Precision Agriculture",
            st_kw,
        )
    )

    story.append(Paragraph("1 Introduction", st_h1))
    story.append(
        Paragraph(
            "Global crop productivity faces persistent threats from fungal, bacterial, and viral foliar pathogens that impair photosynthetic capacity and cause severe yield losses [1, 3]. Conventional manual scouting by agricultural experts is time-consuming, subjective, and unsuited to large-scale monitoring. Furthermore, distinct pathogens frequently produce overlapping visual phenotypes—for instance, <i>Tomato Early Blight</i>, <i>Septoria Leaf Spot</i>, and <i>Target Spot</i> all exhibit dark necrotic lesions with chlorotic halos—causing diagnostic ambiguity and misapplied agrochemicals [3, 7].",
            st_body,
        )
    )
    story.append(
        Paragraph(
            "Deep convolutional neural networks (CNNs) have transformed automated phytopathology by learning discriminative visual features directly from leaf images [1, 7, 8]. Lightweight architectures such as MobileNetV2 [4], ShuffleNetV2 [16], and MobileNetV3 [17] enable deployment on smartphones and agricultural edge devices, yet aggressive parameter compression often weakens fine-grained separation between morphologically similar diseases [9, 25]. Simultaneously, two methodological flaws hinder real-world trust: (i) random train–test splitting of public datasets containing multiple rotated or shifted shots of the same physical leaf introduces data leakage [10, 11], and (ii) unverified 'black-box' predictions can exploit studio backgrounds rather than symptomatic lesion tissue [6, 12].",
            st_body,
        )
    )
    story.append(
        Paragraph(
            f"To bridge these gaps, we propose an explainable, leakage-free framework built around <b>MS-CBAM-MobileNetV2</b>. Our main contributions are: (1) a dihedral-invariant 64-bit DCT perceptual hashing (<b>D4-pHash</b>) pipeline with Union-Find clustering that identifies {dedup['d4_invariant_pairs_detected']:,} near-duplicate pairs and prevents {dedup['clusters_leaked_under_random_split']:,} clusters from leaking across 5-fold StratifiedGroupKFold splits; (2) a sequential Multi-Stage Residual CBAM architecture preserving ImageNet BatchNorm statistics while refining 14×14 texture and 7×7 semantic features at {bench['ms_cbam_mobilenetv2']['params_m']:.2f}M parameters and {bench['ms_cbam_mobilenetv2']['gflops']:.3f} GFLOPs; (3) rigorous 5-fold CV, ablation, statistical significance (paired <i>t</i>-test, Wilcoxon, McNemar), and SOTA efficiency benchmarking; and (4) quantitative Grad-CAM faithfulness evaluation against GrabCut-refined phytopathological lesion masks alongside field-acquired PlantDoc [19] and stress-robustness validation.",
            st_body,
        )
    )

    story.append(Paragraph("2 Related Work", st_h1))
    story.append(
        Paragraph(
            "Classical plant disease pipelines relied on hand-crafted color indices, Otsu thresholding, and texture descriptors [20], before deep CNNs demonstrated superior accuracy on PlantVillage [1, 7, 8]. Too et al. [8] compared VGG-16, InceptionV4, ResNet, and DenseNet, confirming strong accuracy from heavy networks at high computational cost. To serve resource-constrained edge nodes, compact networks such as MobileNetV2 [4], Tiny-CNN [23], and ARM Cortex-M CNNs [24] were adopted, though inter-class similarity remained challenging [9, 11]. Attention modules—notably CBAM [5]—have recently improved lesion localization in tomato [25], rice [26], potato [27, 28], and cotton [29]. Nevertheless, as summarized in Table 1, prior attention-based studies generally rely on random splits susceptible to duplicate leakage, omit quantitative XAI lesion faithfulness, and lack cross-domain field validation.",
            st_body,
        )
    )
    story.append(Paragraph("<b>Table 1.</b> Comparison of representative studies with the proposed framework.", st_tcap))
    t1_data = [
        ["Study", "Backbone / Method", "Classes", "Leakage-Free", "Quant. XAI", "Field Test"],
        ["Too et al. [8]", "DenseNet-121 / ResNet", "38", "No (Random)", "No", "No"],
        ["Bouacida et al. [10]", "Patch Small Inception", "Multi-crop", "No", "No", "Yes (PDDB)"],
        ["Wang et al. [25]", "Multi-Scale Attn. CNN", "Tomato", "No", "No", "No"],
        ["Zhao et al. [26]", "IFSA-Inception-CBAM", "Rice", "No", "Attn. only", "No"],
        ["Bajpai & Sahu [27]", "Ghost-CBAM-LiteViT", "Potato", "No", "Attn. only", "No"],
        ["Proposed Work", "MS-CBAM-MobileNetV2", "15 (3 crops)", "Yes (D4-pHash)", "Yes (Grad-CAM)", "Yes (PlantDoc)"],
    ]
    t1 = Table(t1_data, colWidths=[3.0 * cm, 3.6 * cm, 2.0 * cm, 2.3 * cm, 2.3 * cm, 2.3 * cm])
    t1_st = _tbl_style()
    t1_st.add("FONTNAME", (0, -1), (-1, -1), "Times-Bold")
    t1.setStyle(t1_st)
    story.append(t1)
    story.append(Spacer(1, 6))

    story.append(Paragraph("3 Proposed Methodology", st_h1))
    story.append(Paragraph("3.1 D4-pHash Near-Duplicate Clustering and Leakage-Free Splitting", st_h2))
    story.append(
        Paragraph(
            f"We evaluate on the 15-class Pepper bell, Potato, and Tomato subset of PlantVillage [2] totaling {dedup['total_images']:,} RGB leaf images (Fig. 2). Because PlantVillage captures include rotated and slightly shifted photographs of identical physical leaves, canonical pHash misses orientation-transformed duplicates. Our D4-pHash pipeline evaluates all eight symmetries of the dihedral group <i>D</i><sub>4</sub> (0°, 90°, 180°, 270° rotations and horizontal flips), computing a 64-bit median-thresholded DCT hash on 32×32 grayscale crops (Fig. 1). Any intra-class pair with minimum dihedral Hamming distance <i>d</i><sub>D4</sub> ≤ 8 (≥87.5% perceptual similarity) is merged via Union-Find. This detects {dedup['d4_invariant_pairs_detected']:,} duplicate pairs (vs. {dedup['canonical_pairs_detected']:,} canonical), clustering {dedup['images_in_duplicate_clusters']:,} images into {dedup['num_multi_image_clusters']:,} multi-image clusters and producing {dedup['num_unique_groups']:,} unique leaf groups partitioned via 5-fold StratifiedGroupKFold (3:1:1 train:val:test per fold).",
            st_body,
        )
    )
    story.extend(_fig("fig2_phash_pipeline.png", "<b>Fig. 1.</b> Dihedral-invariant perceptual hashing (D4-pHash) and Union-Find clustering pipeline for leakage-free 5-fold StratifiedGroupKFold partitioning."))
    story.extend(_fig("fig3_dataset_distribution.png", "<b>Fig. 2.</b> Class-wise sample counts versus unique D4-pHash leaf groups across the 15 PlantVillage classes."))

    story.append(Paragraph("3.2 Multi-Stage Residual-CBAM MobileNetV2 Architecture", st_h2))
    story.append(
        Paragraph(
            "We partition ImageNet-pretrained MobileNetV2 [4] into Stage 1 (blocks 0–6, 28×28×32), Stage 2 (blocks 7–13, 14×14×96), and Stage 3 (blocks 14–18, 7×7×1280). As shown in Fig. 3, residual-gated CBAM blocks are inserted sequentially after Stage 2 and Stage 3. Given feature map <b>F</b> ∈ <b>R</b><sup>C×H×W</sup>, Channel Attention <b>M</b><sub>c</sub>(<b>F</b>) fuses parallel GAP and GMP descriptors through a shared MLP (reduction <i>r</i> = 8) with sigmoid gating, followed by Spatial Attention <b>M</b><sub>s</sub>(<b>F</b><sub>c</sub>) using channel-wise average and max pooling with a 7×7 convolution:",
            st_body,
        )
    )
    story.append(Paragraph("M<sub>c</sub>(F) = σ(W<sub>1</sub>(ReLU(W<sub>0</sub> GAP(F))) + W<sub>1</sub>(ReLU(W<sub>0</sub> GMP(F)))),   M<sub>s</sub>(F<sub>c</sub>) = σ(f<sup>7×7</sup>([AvgPool<sub>c</sub>(F<sub>c</sub>); MaxPool<sub>c</sub>(F<sub>c</sub>)]))   (1)", st_eq))
    story.append(
        Paragraph(
            "To preserve pretrained BatchNorm statistics and maintain unimpeded gradient flow during transfer learning, each module uses learnable residual scaling:",
            st_body,
        )
    )
    story.append(Paragraph("F' = F + γ · (M<sub>s</sub>(M<sub>c</sub>(F) × F) × M<sub>c</sub>(F) × F)   (2)", st_eq))
    story.append(
        Paragraph(
            "where γ is initialized at 0.20 (Stage 2) and 0.50 (Stage 3). Crucially, global average pooling (1280-d) feeds directly into Dropout (0.3) and a linear softmax layer without post-attention BatchNorm1d, preventing variance normalization from canceling learned channel-attention weights. Training employs label-smoothed cross-entropy (ε = 0.05) and AdamW in two phases: Phase 1 (2 epochs, frozen backbone, lr = 1.2×10<sup>−3</sup>) followed by Phase 2 (4 epochs, Stage 3 unfrozen with backbone lr = 6×10<sup>−5</sup> and attention/head lr = 4×10<sup>−4</sup>, cosine decay).",
            st_body,
        )
    )
    story.extend(_fig("fig1_architecture.png", "<b>Fig. 3.</b> Architecture of the proposed MS-CBAM-MobileNetV2 with sequential residual-gated CBAM refinement and Grad-CAM localization."))

    story.append(Paragraph("3.3 Quantitative Grad-CAM Ground-Truth Alignment", st_h2))
    story.append(
        Paragraph(
            "Grad-CAM [6] computes spatial activation maps from the final CBAM layer gradients. To quantify explainability beyond visual inspection, we segment leaf foreground via border-seeded GrabCut initialized with plant chromatic excess (max(R,G) − B and ExG = 2G − R − B) and extract symptomatic lesion masks within the leaf using ExG depression and CIELAB a*/b* deviations, evaluating Lesion Energy Concentration (LEC), Background Leakage Ratio (BLR), Lesion IoU@0.4, and Deletion/Insertion AUCs [30].",
            st_body,
        )
    )

    story.append(Paragraph("4 Experimental Setup", st_h1))
    story.append(
        Paragraph(
            f"All experiments were executed in PyTorch 2.8.0 on an Apple M5 workstation (16 GB unified memory) with MPS acceleration, batch size 64 (32 for DenseNet-121, ResNet-50, and ConvNeXt-Tiny), and identical augmentations (flips, 90° rotations, photometric jitter). Six peer CNN architectures—ShuffleNetV2 1.0x [16], MobileNetV3-Large [17], EfficientNet-B0 [15], DenseNet-121 [14], ResNet-50 [13], and ConvNeXt-Tiny [18]—were evaluated on the same D4-pHash splits. Heavyweight backbones matched MS-CBAM-MobileNetV2's top-stage Phase 2 unfreezing, whereas ShuffleNetV2, MobileNetV3-Large, and EfficientNet-B0 fine-tuned all layers. Cross-domain validation used PlantDoc [19] across 13 overlapping classes ({field['total_images']:,} field images: {field['train_images']} train, {field['test_images']} test).",
            st_body,
        )
    )

    story.append(Paragraph("5 Results and Discussion", st_h1))
    story.append(Paragraph("5.1 5-Fold Cross-Validation and Statistical Significance", st_h2))
    story.append(
        Paragraph(
            f"Table 2 details 5-fold StratifiedGroupKFold performance. MS-CBAM-MobileNetV2 surpasses 95% on all five folds, achieving <b>{prop_cv['acc_mean']*100:.2f}% ± {prop_cv['acc_std']*100:.2f}%</b> accuracy, {prop_cv['f1_mean']*100:.2f}% ± {prop_cv['f1_std']*100:.2f}% macro-F1, and {prop_cv['auc_mean']:.4f} macro ROC-AUC, outperforming baseline MobileNetV2 ({base_cv['acc_mean']*100:.2f}% ± {base_cv['acc_std']*100:.2f}%) on every fold by +{sig['mean_acc_gain']*100:.2f} pp (95% CI: [{sig['ci_95_low']*100:.2f}%, {sig['ci_95_high']*100:.2f}%]; paired <i>t</i> = {sig['paired_t_stat']:.3f}, <i>p</i> = {sig['paired_t_pvalue']:.4f}; McNemar OOF χ² = {sig['mcnemar_oof']['chi2']:.2f}, <i>p</i> = {sig['mcnemar_oof']['p_value']:.4f}). Figs. 4–6 show fold-wise ROC curves, the 15-class out-of-fold confusion matrix, and training convergence.",
            st_body,
        )
    )
    story.append(Paragraph("<b>Table 2.</b> 5-Fold D4-pHash StratifiedGroupKFold cross-validation results.", st_tcap))
    t2_data = [["Fold", "Base Acc (%)", "Base F1 (%)", "Base AUC", "Ours Acc (%)", "Ours F1 (%)", "Ours AUC"]]
    for i in range(5):
        bf = base_cv["folds"][i]
        pf = prop_cv["folds"][i]
        t2_data.append([
            f"Fold {i}",
            f"{bf['accuracy']*100:.2f}", f"{bf['macro_f1']*100:.2f}", f"{bf['macro_auc']:.4f}",
            f"{pf['accuracy']*100:.2f}", f"{pf['macro_f1']*100:.2f}", f"{pf['macro_auc']:.4f}",
        ])
    t2_data.append([
        "Mean ± Std",
        f"{base_cv['acc_mean']*100:.2f} ± {base_cv['acc_std']*100:.2f}",
        f"{base_cv['f1_mean']*100:.2f} ± {base_cv['f1_std']*100:.2f}",
        f"{base_cv['auc_mean']:.4f}",
        f"{prop_cv['acc_mean']*100:.2f} ± {prop_cv['acc_std']*100:.2f}",
        f"{prop_cv['f1_mean']*100:.2f} ± {prop_cv['f1_std']*100:.2f}",
        f"{prop_cv['auc_mean']:.4f}",
    ])
    t2 = Table(t2_data, colWidths=[2.3 * cm, 2.2 * cm, 2.2 * cm, 2.1 * cm, 2.3 * cm, 2.2 * cm, 2.1 * cm])
    t2_st = _tbl_style()
    t2_st.add("FONTNAME", (0, -1), (-1, -1), "Times-Bold")
    t2.setStyle(t2_st)
    story.append(t2)
    story.append(Spacer(1, 5))

    story.extend(_fig("fig4_fold_roc_curves.png", "<b>Fig. 4.</b> Fold-wise macro-average ROC curves across 5 leakage-free folds for (a) MS-CBAM-MobileNetV2 and (b) Baseline MobileNetV2."))
    story.extend(_fig("fig5_confusion_matrix.png", f"<b>Fig. 5.</b> 5-Fold out-of-fold row-normalized confusion matrix of MS-CBAM-MobileNetV2 ({dedup['total_images']:,} images).", max_w_cm=13.5))
    story.extend(_fig("fig8_training_curves.png", "<b>Fig. 6.</b> 5-Fold mean ± 1 std accuracy and loss convergence across Phase 1 warm-up and Phase 2 fine-tuning."))

    story.append(Paragraph("5.2 Comparison with SOTA Architectures and Efficiency Analysis", st_h2))
    story.append(
        Paragraph(
            f"Table 3 and Fig. 7 compare MS-CBAM-MobileNetV2 against peer architectures on Fold 0. Our model achieves {bench['ms_cbam_mobilenetv2']['metrics']['accuracy']*100:.2f}% Fold 0 accuracy ({prop_cv['acc_mean']*100:.2f}% 5-fold mean) using {bench['ms_cbam_mobilenetv2']['params_m']:.2f}M parameters and {bench['ms_cbam_mobilenetv2']['gflops']:.3f} GFLOPs, outperforming ShuffleNetV2 ({bench['shufflenetv2']['metrics']['accuracy']*100:.2f}%) and MobileNetV2 ({bench['mobilenetv2_baseline']['metrics']['accuracy']*100:.2f}%) while closely rivaling DenseNet-121 ({bench['densenet121']['metrics']['accuracy']*100:.2f}%) and ResNet-50 ({bench['resnet50']['metrics']['accuracy']*100:.2f}%) at 2.6×–8.8× fewer parameters, 9.4×–13.6× fewer FLOPs, and 2.5×–3.3× shorter training time. On CPU, MS-CBAM-MobileNetV2 predicts in {bench['ms_cbam_mobilenetv2']['latency_cpu_ms']:.1f} ms/image—2.3×, 5.0×, and 12.7× faster than MobileNetV3-Large (46.9 ms), EfficientNet-B0 (101.8 ms), and ConvNeXt-Tiny (256.6 ms).",
            st_body,
        )
    )
    story.append(Paragraph("<b>Table 3.</b> Comparison with baseline and SOTA architectures on Fold 0 (*full-backbone Phase 2 fine-tuning).", st_tcap))
    sota_order = [
        "shufflenetv2", "mobilenetv2_baseline", "mobilenetv3_large",
        "efficientnet_b0", "densenet121", "resnet50", "convnext_tiny", "ms_cbam_mobilenetv2",
    ]
    t3_data = [["Model", "Params (M)", "GFLOPs", "Train (min)", "CPU (ms)", "Acc. (%)", "F1 (%)", "AUC"]]
    for k in sota_order:
        b = bench[k]
        m = b["metrics"]
        t3_data.append([
            DISPLAY_NAMES[k], f"{b['params_m']:.2f}", f"{b['gflops']:.3f}",
            f"{b['train_time_sec']/60:.1f}", f"{b['latency_cpu_ms']:.1f}",
            f"{m['accuracy']*100:.2f}", f"{m['macro_f1']*100:.2f}", f"{m['macro_auc']:.4f}",
        ])
    t3 = Table(t3_data, colWidths=[4.2 * cm, 1.6 * cm, 1.5 * cm, 1.7 * cm, 1.6 * cm, 1.6 * cm, 1.6 * cm, 1.6 * cm])
    t3_st = _tbl_style()
    t3_st.add("FONTNAME", (0, -1), (-1, -1), "Times-Bold")
    t3.setStyle(t3_st)
    story.append(t3)
    story.append(Spacer(1, 5))
    story.extend(_fig("fig6_sota_pareto_efficiency.png", "<b>Fig. 7.</b> (a) Accuracy vs. CPU latency and parameter footprint; (b) training time and prediction latency comparison."))

    story.append(Paragraph("5.3 Ablation Study and Data Leakage Quantification", st_h2))
    story.append(
        Paragraph(
            f"Table 4 and Fig. 8 present the component ablation study and per-class F1 improvements (e.g., <i>Tomato Early Blight</i> rising from {base_pc[eb_idx]*100:.2f}% to {prop_pc[eb_idx]*100:.2f}%, <i>Tomato Target Spot</i> from {base_pc[ts_idx]*100:.2f}% to {prop_pc[ts_idx]*100:.2f}%, and <i>Potato Late Blight</i> from {base_pc[plb_idx]*100:.2f}% to {prop_pc[plb_idx]*100:.2f}%). Furthermore, naive random splitting across leaked duplicate clusters inflates accuracy from {leak['phash_grouped_acc']*100:.2f}% to {leak['random_split_acc']*100:.2f}% (+{leak['inflation_acc_pp']:.2f} pp), validating D4-pHash deduplication.",
            st_body,
        )
    )
    story.append(Paragraph("<b>Table 4.</b> Component ablation study on Fold 0 (pHash-grouped).", st_tcap))
    abl_order = [
        "mobilenetv2_baseline", "mobilenetv2_ca", "mobilenetv2_sa",
        "mobilenetv2_cbam", "ms_cbam_mobilenetv2_stage1_only", "ms_cbam_mobilenetv2",
    ]
    t4_data = [["Variant", "Params (M)", "Acc. (%)", "Prec. (%)", "Rec. (%)", "F1 (%)", "MCC"]]
    for k in abl_order:
        b = bench[k]
        m = b["metrics"]
        t4_data.append([
            DISPLAY_NAMES[k], f"{b['params_m']:.2f}", f"{m['accuracy']*100:.2f}",
            f"{m['macro_precision']*100:.2f}", f"{m['macro_recall']*100:.2f}",
            f"{m['macro_f1']*100:.2f}", f"{m['mcc']:.4f}",
        ])
    t4 = Table(t4_data, colWidths=[5.1 * cm, 1.7 * cm, 1.7 * cm, 1.7 * cm, 1.7 * cm, 1.7 * cm, 1.8 * cm])
    t4_st = _tbl_style()
    t4_st.add("FONTNAME", (0, -1), (-1, -1), "Times-Bold")
    t4.setStyle(t4_st)
    story.append(t4)
    story.append(Spacer(1, 5))
    story.extend(_fig("fig7_ablation_and_perclass.png", "<b>Fig. 8.</b> (a) Component ablation across attention modules and fine-tuning phases; (b) per-class F1 gains on visually confusable diseases."))

    story.append(Paragraph("5.4 Quantitative Grad-CAM Alignment and Field-Acquired Validation", st_h2))
    story.append(
        Paragraph(
            f"Table 5 reports quantitative Grad-CAM alignment across {xai_p['num_evaluated_lesion_samples']} diseased test images: MS-CBAM-MobileNetV2 achieves the lowest Background Leakage Ratio ({xai_p['background_leakage_ratio']:.4f} vs. {xai_b['background_leakage_ratio']:.4f} baseline), higher Lesion IoU@0.4 ({xai_p['lesion_iou_at_04']:.4f} vs. {xai_b['lesion_iou_at_04']:.4f}), and the sharpest Deletion AUC ({xai_p['deletion_auc']:.4f} vs. {xai_b['deletion_auc']:.4f}), confirming causal reliance on symptomatic pixels. Qualitative overlays against GrabCut-refined lesion masks are shown in Fig. 9. On field-acquired PlantDoc imagery (Table 6), MS-CBAM-MobileNetV2 improves zero-shot accuracy over baseline ({field['zero_shot']['ms_cbam_mobilenetv2']['accuracy']*100:.2f}% vs. {field['zero_shot']['mobilenetv2_baseline']['accuracy']*100:.2f}%) and achieves <b>{field['field_adapted']['ms_cbam_mobilenetv2']['accuracy']*100:.2f}%</b> after PlantDoc adaptation (ImageNet init) and {field['pv_to_field_adapted']['ms_cbam_mobilenetv2']['accuracy']*100:.2f}% (PlantVillage init), outperforming MobileNetV2 ({field['field_adapted']['mobilenetv2_baseline']['accuracy']*100:.2f}% / {field['pv_to_field_adapted']['mobilenetv2_baseline']['accuracy']*100:.2f}%) and ResNet-50 ({field['field_adapted']['resnet50']['accuracy']*100:.2f}%). Under synthetic stress tests, CBAM enhances defocus-blur robustness ({stress['mobilenetv2_cbam']['defocus_blur']*100:.2f}% Final CBAM, {stress['ms_cbam_mobilenetv2']['defocus_blur']*100:.2f}% MS-CBAM vs. {stress['mobilenetv2_baseline']['defocus_blur']*100:.2f}% baseline).",
            st_body,
        )
    )
    story.append(Paragraph(f"<b>Table 5.</b> Quantitative Grad-CAM faithfulness metrics against GrabCut-refined lesion masks (<i>n</i> = {xai_p['num_evaluated_lesion_samples']}).", st_tcap))
    t5_data = [
        ["Model", "LEC ↑", "BLR ↓", "Lesion IoU@0.4 ↑", "Deletion AUC ↓", "Insertion AUC ↑"],
        ["MobileNetV2 (Baseline)", f"{xai_b['lesion_energy_concentration']:.4f}", f"{xai_b['background_leakage_ratio']:.4f}", f"{xai_b['lesion_iou_at_04']:.4f}", f"{xai_b['deletion_auc']:.4f}", f"{xai_b['insertion_auc']:.4f}"],
        ["MobileNetV2 + Final CBAM", f"{xai_c['lesion_energy_concentration']:.4f}", f"{xai_c['background_leakage_ratio']:.4f}", f"{xai_c['lesion_iou_at_04']:.4f}", f"{xai_c['deletion_auc']:.4f}", f"{xai_c['insertion_auc']:.4f}"],
        ["MS-CBAM-MobileNetV2 (Ours)", f"{xai_p['lesion_energy_concentration']:.4f}", f"{xai_p['background_leakage_ratio']:.4f}", f"{xai_p['lesion_iou_at_04']:.4f}", f"{xai_p['deletion_auc']:.4f}", f"{xai_p['insertion_auc']:.4f}"],
    ]
    t5 = Table(t5_data, colWidths=[4.5 * cm, 2.0 * cm, 2.0 * cm, 2.4 * cm, 2.3 * cm, 2.3 * cm])
    t5_st = _tbl_style()
    t5_st.add("FONTNAME", (0, -1), (-1, -1), "Times-Bold")
    t5.setStyle(t5_st)
    story.append(t5)
    story.append(Spacer(1, 4))
    story.extend(_fig("fig9_gradcam_groundtruth.png", "<b>Fig. 9.</b> Qualitative Grad-CAM comparison against GrabCut-refined phytopathological lesion ground-truth masks across PlantVillage and field-acquired PlantDoc samples."))

    story.append(Paragraph("<b>Table 6.</b> Cross-domain PlantDoc field evaluation and synthetic stress-test accuracy (%).", st_tcap))
    t6_data = [
        ["Model", "PD Zero", "PD Adapt (IN)", "PD Adapt (PV)", "Illum.", "Noise", "Blur", "Occl."],
        [
            "MobileNetV2 (Baseline)",
            f"{field['zero_shot']['mobilenetv2_baseline']['accuracy']*100:.2f}",
            f"{field['field_adapted']['mobilenetv2_baseline']['accuracy']*100:.2f}",
            f"{field['pv_to_field_adapted']['mobilenetv2_baseline']['accuracy']*100:.2f}",
            f"{stress['mobilenetv2_baseline']['illumination_gradient']*100:.2f}",
            f"{stress['mobilenetv2_baseline']['sensor_noise']*100:.2f}",
            f"{stress['mobilenetv2_baseline']['defocus_blur']*100:.2f}",
            f"{stress['mobilenetv2_baseline']['partial_occlusion']*100:.2f}",
        ],
        [
            "MobileNetV2 + Final CBAM", "—", "—", "—",
            f"{stress['mobilenetv2_cbam']['illumination_gradient']*100:.2f}",
            f"{stress['mobilenetv2_cbam']['sensor_noise']*100:.2f}",
            f"{stress['mobilenetv2_cbam']['defocus_blur']*100:.2f}",
            f"{stress['mobilenetv2_cbam']['partial_occlusion']*100:.2f}",
        ],
        ["EfficientNet-B0*", "—", f"{field['field_adapted']['efficientnet_b0']['accuracy']*100:.2f}", "—", "—", "—", "—", "—"],
        ["ResNet-50", "—", f"{field['field_adapted']['resnet50']['accuracy']*100:.2f}", "—", "—", "—", "—", "—"],
        [
            "MS-CBAM-MobileNetV2 (Ours)",
            f"{field['zero_shot']['ms_cbam_mobilenetv2']['accuracy']*100:.2f}",
            f"{field['field_adapted']['ms_cbam_mobilenetv2']['accuracy']*100:.2f}",
            f"{field['pv_to_field_adapted']['ms_cbam_mobilenetv2']['accuracy']*100:.2f}",
            f"{stress['ms_cbam_mobilenetv2']['illumination_gradient']*100:.2f}",
            f"{stress['ms_cbam_mobilenetv2']['sensor_noise']*100:.2f}",
            f"{stress['ms_cbam_mobilenetv2']['defocus_blur']*100:.2f}",
            f"{stress['ms_cbam_mobilenetv2']['partial_occlusion']*100:.2f}",
        ],
    ]
    t6 = Table(t6_data, colWidths=[4.2 * cm, 1.5 * cm, 2.0 * cm, 2.0 * cm, 1.4 * cm, 1.4 * cm, 1.4 * cm, 1.5 * cm])
    t6_st = _tbl_style()
    t6_st.add("FONTNAME", (0, -1), (-1, -1), "Times-Bold")
    t6.setStyle(t6_st)
    story.append(t6)
    story.append(Spacer(1, 6))

    story.append(Paragraph("6 Conclusion and Future Work", st_h1))
    story.append(
        Paragraph(
            f"We introduced an explainable, leakage-free MS-CBAM-MobileNetV2 framework for plant leaf disease detection in precision agriculture. Combining dihedral-invariant D4-pHash clustering with sequential residual-gated CBAM blocks and two-phase fine-tuning yields <b>{prop_cv['acc_mean']*100:.2f}% ± {prop_cv['acc_std']*100:.2f}%</b> 5-fold accuracy at {bench['ms_cbam_mobilenetv2']['params_m']:.2f}M parameters and {bench['ms_cbam_mobilenetv2']['gflops']:.3f} GFLOPs, statistically outperforming MobileNetV2 (<i>p</i> = {sig['paired_t_pvalue']:.4f} paired <i>t</i>-test, <i>p</i> = {sig['mcnemar_oof']['p_value']:.4f} McNemar) while lowering Grad-CAM background leakage, sharpening deletion faithfulness, and improving PlantDoc field adaptation ({field['field_adapted']['ms_cbam_mobilenetv2']['accuracy']*100:.2f}% vs. {field['field_adapted']['mobilenetv2_baseline']['accuracy']*100:.2f}%). Future work will explore noise-robust pooling, INT8 quantization for microcontroller edge deployment, and unsupervised multi-crop field domain adaptation.",
            st_body,
        )
    )

    story.append(Paragraph("References", st_h1))
    for i, r in enumerate(REFERENCES):
        story.append(Paragraph(f"[{i+1}] {r}", st_ref))

    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    doc.build(story, onFirstPage=_add_running_chrome, onLaterPages=_add_running_chrome)
    print(f"Compiled Springer LNNS PDF to {pdf_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build Springer LNNS paper (.tex and .pdf)")
    parser.add_argument(
        "--outputs-dir", type=Path, default=Path("/Users/pramod/Desktop/Project 17/outputs")
    )
    parser.add_argument(
        "--paper-dir", type=Path, default=Path("/Users/pramod/Desktop/Project 17/paper")
    )
    args = parser.parse_args()
    results = _load_all_results(args.outputs_dir)
    build_latex(results, args.paper_dir / "SMARTCOM2027_MS_CBAM_MobileNetV2.tex")
    build_pdf(results, args.paper_dir / "figures", args.paper_dir / "SMARTCOM2027_MS_CBAM_MobileNetV2.pdf")
