"""Model definitions for MS-CBAM-MobileNetV2, ablation variants, and SOTA baselines."""

from __future__ import annotations

import torch
import torch.nn as nn
import torchvision.models as tv_models


class ChannelAttention(nn.Module):
    """CBAM Channel Attention using parallel GAP and GMP with a shared MLP."""

    def __init__(self, in_planes: int, reduction: int = 8) -> None:
        super().__init__()
        hidden = max(4, in_planes // reduction)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(in_planes, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, in_planes, kernel_size=1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = self.mlp(self.avg_pool(x))
        max_out = self.mlp(self.max_pool(x))
        return self.sigmoid(avg_out + max_out)


class SpatialAttention(nn.Module):
    """CBAM Spatial Attention using channel-wise average and max pooling."""

    def __init__(self, kernel_size: int = 7) -> None:
        super().__init__()
        padding = (kernel_size - 1) // 2
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        concat = torch.cat([avg_out, max_out], dim=1)
        return self.sigmoid(self.conv(concat))


class AttentionBlock(nn.Module):
    """Unified attention block supporting CBAM, Channel-Only (CA), or Spatial-Only (SA).

    Uses learnable residual scaling (y = x + gamma * attn(x)) so pretrained MobileNetV2
    feature statistics and gradient magnitudes remain intact while selectively amplifying
    lesion-discriminative channels and spatial regions.
    """

    def __init__(
        self,
        in_planes: int,
        mode: str = "cbam",
        reduction: int = 8,
        kernel_size: int = 7,
        init_gamma: float = 0.25,
    ) -> None:
        super().__init__()
        if mode not in {"cbam", "ca", "sa"}:
            raise ValueError(f"Unsupported attention mode: {mode}")
        self.mode = mode
        self.ca = ChannelAttention(in_planes, reduction) if mode in {"cbam", "ca"} else None
        self.sa = SpatialAttention(kernel_size) if mode in {"cbam", "sa"} else None
        self.gamma = nn.Parameter(torch.tensor(init_gamma, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attended = x
        if self.ca is not None:
            attended = attended * self.ca(attended)
        if self.sa is not None:
            attended = attended * self.sa(attended)
        return x + self.gamma * attended


class CBAMMobileNetV2(nn.Module):
    """MobileNetV2 with configurable multi-stage CBAM attention.

    Modes:
      - 'baseline': Standard MobileNetV2.
      - 'final_ca': MobileNetV2 + final bottleneck Channel Attention.
      - 'final_sa': MobileNetV2 + final bottleneck Spatial Attention.
      - 'final_cbam': MobileNetV2 + final bottleneck CBAM.
      - 'ms_cbam': Proposed Multi-Stage CBAM-Enhanced MobileNetV2 injecting residual-gated
        CBAM after Stage 2 (14x14x96 mid-level lesion textures) and Stage 3 (7x7x1280
        semantic bottleneck), with dual-pool (GAP + GMP) classification head.
    """

    def __init__(
        self,
        num_classes: int = 15,
        mode: str = "ms_cbam",
        reduction: int = 8,
        dropout: float = 0.3,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        valid_modes = {"baseline", "final_ca", "final_sa", "final_cbam", "ms_cbam"}
        if mode not in valid_modes:
            raise ValueError(f"Invalid mode '{mode}', expected one of {valid_modes}")
        self.mode = mode

        weights = tv_models.MobileNet_V2_Weights.DEFAULT if pretrained else None
        backbone = tv_models.mobilenet_v2(weights=weights)
        features = backbone.features  # length 19 (indices 0..18)

        self.stage1 = nn.Sequential(*features[:7])    # -> [B, 32, 28, 28]
        self.stage2 = nn.Sequential(*features[7:14])  # -> [B, 96, 14, 14]
        self.stage3 = nn.Sequential(*features[14:])   # -> [B, 1280, 7, 7]

        self.cbam1 = None
        self.cbam2 = (
            AttentionBlock(96, mode="cbam", reduction=reduction, init_gamma=0.2)
            if mode == "ms_cbam"
            else None
        )

        if mode == "baseline":
            self.cbam3 = None
        elif mode == "final_ca":
            self.cbam3 = AttentionBlock(1280, mode="ca", reduction=reduction, init_gamma=0.5)
        elif mode == "final_sa":
            self.cbam3 = AttentionBlock(1280, mode="sa", reduction=reduction, init_gamma=0.5)
        elif mode == "final_cbam":
            self.cbam3 = AttentionBlock(1280, mode="cbam", reduction=reduction, init_gamma=0.5)
        else:
            self.cbam3 = AttentionBlock(1280, mode="cbam", reduction=reduction, init_gamma=0.5)

        self.pool_avg = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(1280, num_classes),
        )

    def get_cam_target_layer(self) -> nn.Module:
        """Return the final spatial feature module used for Grad-CAM."""
        return self.cbam3 if self.cbam3 is not None else self.stage3

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        f1 = self.stage1(x)
        f2 = self.stage2(f1)
        if self.cbam2 is not None:
            f2 = self.cbam2(f2)
        f3 = self.stage3(f2)
        if self.cbam3 is not None:
            f3 = self.cbam3(f3)

        return self.pool_avg(f3).flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.forward_features(x)
        return self.head(feats)

    def set_backbone_trainable(self, trainable_from_stage: int) -> None:
        """Control progressive unfreezing for two-phase transfer learning."""
        stages = [(1, self.stage1), (2, self.stage2), (3, self.stage3)]
        for idx, mod in stages:
            req = idx >= trainable_from_stage
            for p in mod.parameters():
                p.requires_grad = req


def build_model(
    model_name: str,
    num_classes: int = 15,
    pretrained: bool = True,
    dropout: float = 0.3,
) -> nn.Module:
    """Instantiate proposed, ablation, or SOTA comparison models uniformly."""
    cbam_modes = {
        "mobilenetv2_baseline": "baseline",
        "mobilenetv2_ca": "final_ca",
        "mobilenetv2_sa": "final_sa",
        "mobilenetv2_cbam": "final_cbam",
        "ms_cbam_mobilenetv2": "ms_cbam",
    }
    if model_name in cbam_modes:
        return CBAMMobileNetV2(
            num_classes=num_classes,
            mode=cbam_modes[model_name],
            dropout=dropout,
            pretrained=pretrained,
        )

    if model_name == "mobilenetv3_large":
        weights = tv_models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
        model = tv_models.mobilenet_v3_large(weights=weights)
        in_f = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_f, num_classes)
        return model

    if model_name == "shufflenetv2":
        weights = tv_models.ShuffleNet_V2_X1_0_Weights.DEFAULT if pretrained else None
        model = tv_models.shufflenet_v2_x1_0(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model

    if model_name == "efficientnet_b0":
        weights = tv_models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = tv_models.efficientnet_b0(weights=weights)
        in_f = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_f, num_classes)
        return model

    if model_name == "resnet50":
        weights = tv_models.ResNet50_Weights.DEFAULT if pretrained else None
        model = tv_models.resnet50(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model

    if model_name == "densenet121":
        weights = tv_models.DenseNet121_Weights.DEFAULT if pretrained else None
        model = tv_models.densenet121(weights=weights)
        model.classifier = nn.Linear(model.classifier.in_features, num_classes)
        return model

    if model_name == "convnext_tiny":
        weights = tv_models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
        model = tv_models.convnext_tiny(weights=weights)
        in_f = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_f, num_classes)
        return model

    raise ValueError(f"Unknown model_name: {model_name}")
