import os
from typing import Dict, List

import torch
import torch.nn as nn

from .backbone import mit_b0, mit_b1, mit_b2, mit_b3, mit_b4, mit_b5


class MultiScaleClassificationHead(nn.Module):
    def __init__(self, in_channels: List[int], proj_dim: int, num_classes: int, dropout: float = 0.3):
        super().__init__()
        self.projections = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(ch, proj_dim, kernel_size=1, bias=False),
                    nn.BatchNorm2d(proj_dim),
                    nn.GELU(),
                )
                for ch in in_channels
            ]
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        fused_dim = proj_dim * len(in_channels)
        hidden_dim = max(fused_dim // 2, proj_dim)
        self.classifier = nn.Sequential(
            nn.LayerNorm(fused_dim),
            nn.Linear(fused_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, features: List[torch.Tensor]) -> torch.Tensor:
        pooled = []
        for feat, proj in zip(features, self.projections):
            pooled.append(self.pool(proj(feat)).flatten(1))
        fused = torch.cat(pooled, dim=1)
        return self.classifier(fused)


class SegFormerClassifier(nn.Module):
    def __init__(
        self,
        num_classes: int = 2,
        phi: str = "b2",
        pretrained_backbone: bool = False,
        dropout: float = 0.3,
    ):
        super().__init__()
        backbone_map = {
            "b0": mit_b0,
            "b1": mit_b1,
            "b2": mit_b2,
            "b3": mit_b3,
            "b4": mit_b4,
            "b5": mit_b5,
        }
        in_channels_map: Dict[str, List[int]] = {
            "b0": [32, 64, 160, 256],
            "b1": [64, 128, 320, 512],
            "b2": [64, 128, 320, 512],
            "b3": [64, 128, 320, 512],
            "b4": [64, 128, 320, 512],
            "b5": [64, 128, 320, 512],
        }
        proj_dim_map = {
            "b0": 128,
            "b1": 192,
            "b2": 256,
            "b3": 256,
            "b4": 256,
            "b5": 256,
        }
        if phi not in backbone_map:
            raise ValueError(f"Unsupported phi '{phi}'. Choose from {sorted(backbone_map.keys())}.")

        self.phi = phi
        self.backbone = backbone_map[phi](pretrained_backbone)
        self.head = MultiScaleClassificationHead(
            in_channels=in_channels_map[phi],
            proj_dim=proj_dim_map[phi],
            num_classes=num_classes,
            dropout=dropout,
        )

    def forward(self, x: torch.Tensor, return_features: bool = False):
        features = self.backbone(x, uncertainty_constraint=False)
        logits = self.head(features)
        if return_features:
            return logits, features
        return logits


def load_segformer_classifier_checkpoint(model: nn.Module, ckpt_path: str, map_location="cpu") -> Dict[str, int]:
    if not ckpt_path:
        return {"loaded": 0, "skipped_shape": 0, "missing_after_load": 0, "unexpected_after_load": 0}
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location=map_location)
    if isinstance(ckpt, dict) and "state_dict" in ckpt and isinstance(ckpt["state_dict"], dict):
        state_dict = ckpt["state_dict"]
    elif isinstance(ckpt, dict) and "model" in ckpt and isinstance(ckpt["model"], dict):
        state_dict = ckpt["model"]
    else:
        state_dict = ckpt

    model_state = model.state_dict()
    loadable = {}
    skipped_shape = 0
    for key, value in state_dict.items():
        clean_key = key[7:] if key.startswith("module.") else key
        if clean_key not in model_state:
            continue
        if tuple(model_state[clean_key].shape) != tuple(value.shape):
            skipped_shape += 1
            continue
        loadable[clean_key] = value

    missing, unexpected = model.load_state_dict(loadable, strict=False)
    return {
        "loaded": len(loadable),
        "skipped_shape": skipped_shape,
        "missing_after_load": len(missing),
        "unexpected_after_load": len(unexpected),
    }
