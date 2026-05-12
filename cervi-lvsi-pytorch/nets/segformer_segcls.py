from typing import Dict, List, Optional, Tuple

import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone import mit_b0, mit_b1, mit_b2, mit_b3, mit_b4, mit_b5
from .segformer import SegFormer


def _extract_state_dict(ckpt):
    if isinstance(ckpt, dict):
        if "state_dict" in ckpt and isinstance(ckpt["state_dict"], dict):
            return ckpt["state_dict"]
        if "model" in ckpt and isinstance(ckpt["model"], dict):
            return ckpt["model"]
    return ckpt


def infer_uncertainty_constraint(state_dict: Dict[str, torch.Tensor]) -> bool:
    for key in state_dict.keys():
        if key.startswith("var_heads.") or ".refine_" in key:
            return True
    return False


def infer_num_classes(state_dict: Dict[str, torch.Tensor], default_num_classes: int) -> int:
    for key in ("decode_head.linear_pred.weight", "module.decode_head.linear_pred.weight"):
        value = state_dict.get(key)
        if value is not None and hasattr(value, "shape") and len(value.shape) >= 1:
            return int(value.shape[0])
    return default_num_classes


def inspect_segmentation_checkpoint(ckpt_path: str, default_num_classes: int = 2, map_location: str = "cpu") -> Dict[str, int]:
    if not ckpt_path:
        return {"uncertainty_constraint": 0, "num_classes": int(default_num_classes)}
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location=map_location)
    state_dict = _extract_state_dict(ckpt)
    return {
        "uncertainty_constraint": int(infer_uncertainty_constraint(state_dict)),
        "num_classes": int(infer_num_classes(state_dict, default_num_classes)),
    }


def load_partial_state_dict(model: nn.Module, ckpt_path: str, map_location: str = "cpu") -> Dict[str, int]:
    if not ckpt_path:
        return {"loaded": 0, "skipped_shape": 0, "missing_after_load": 0, "unexpected_after_load": 0}
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location=map_location)
    state_dict = _extract_state_dict(ckpt)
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


class MultiScaleFeatureBranch(nn.Module):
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
        fused_dim = proj_dim * len(in_channels)
        hidden_dim = max(fused_dim // 2, proj_dim)
        self.classifier = nn.Sequential(
            nn.LayerNorm(fused_dim),
            nn.Linear(fused_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    @staticmethod
    def _roi_weighted_pool(feature: torch.Tensor, seg_prob: torch.Tensor) -> torch.Tensor:
        seg_prob = F.interpolate(seg_prob, size=feature.shape[2:], mode="bilinear", align_corners=False)
        weights = seg_prob.clamp(min=0.0)
        denom = weights.sum(dim=(2, 3), keepdim=True).clamp(min=1e-6)
        pooled = (feature * weights).sum(dim=(2, 3), keepdim=True) / denom
        return pooled.flatten(1)

    def encode_global(self, features: List[torch.Tensor]) -> torch.Tensor:
        pooled = []
        for feat, proj in zip(features, self.projections):
            pooled.append(F.adaptive_avg_pool2d(proj(feat), 1).flatten(1))
        return torch.cat(pooled, dim=1)

    def encode_roi(self, features: List[torch.Tensor], seg_prob: torch.Tensor) -> torch.Tensor:
        pooled = []
        for feat, proj in zip(features, self.projections):
            pooled.append(self._roi_weighted_pool(proj(feat), seg_prob))
        return torch.cat(pooled, dim=1)

    def forward_from_vec(self, vec: torch.Tensor) -> torch.Tensor:
        return self.classifier(vec)


class FixedTeacherSegGuidedHead(nn.Module):
    def __init__(self, in_channels: List[int], proj_dim: int, num_classes: int, dropout: float = 0.3):
        super().__init__()
        self.global_branch = MultiScaleFeatureBranch(in_channels, proj_dim, num_classes, dropout=dropout)
        self.roi_branch = MultiScaleFeatureBranch(in_channels, proj_dim, num_classes, dropout=dropout)
        branch_dim = proj_dim * len(in_channels)
        fusion_dim = branch_dim * 3
        fusion_hidden_dim = max(fusion_dim // 2, branch_dim)
        self.fusion_classifier = nn.Sequential(
            nn.LayerNorm(fusion_dim),
            nn.Linear(fusion_dim, fusion_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_hidden_dim, num_classes),
        )

    def forward(self, features: List[torch.Tensor], seg_prob: torch.Tensor) -> Dict[str, torch.Tensor]:
        global_vec = self.global_branch.encode_global(features)
        roi_vec = self.roi_branch.encode_roi(features, seg_prob)
        fusion_vec = torch.cat([global_vec, roi_vec, torch.abs(global_vec - roi_vec)], dim=1)

        global_logits = self.global_branch.forward_from_vec(global_vec)
        roi_logits = self.roi_branch.forward_from_vec(roi_vec)
        fused_logits = self.fusion_classifier(fusion_vec)
        return {
            "logits": fused_logits,
            "global_logits": global_logits,
            "roi_logits": roi_logits,
        }


class SegFormerSegGuidedClassifier(nn.Module):
    def __init__(
        self,
        cls_num_classes: int = 2,
        phi: str = "b2",
        teacher_phi: str = "b2",
        teacher_num_classes: int = 2,
        teacher_uncertainty_constraint: bool = False,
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
        self.teacher = SegFormer(
            num_classes=teacher_num_classes,
            phi=teacher_phi,
            pretrained=False,
            uncertainty_constraint=teacher_uncertainty_constraint,
        )
        self.freeze_teacher()
        self.cls_head = FixedTeacherSegGuidedHead(
            in_channels=in_channels_map[phi],
            proj_dim=proj_dim_map[phi],
            num_classes=cls_num_classes,
            dropout=dropout,
        )

    def freeze_teacher(self) -> None:
        self.teacher.eval()
        for param in self.teacher.parameters():
            param.requires_grad = False

    def train(self, mode: bool = True):
        super().train(mode)
        self.teacher.eval()
        return self

    @staticmethod
    def foreground_prob(seg_logits: torch.Tensor) -> torch.Tensor:
        if seg_logits.shape[1] == 1:
            return torch.sigmoid(seg_logits)
        return torch.softmax(seg_logits, dim=1)[:, 1:2]

    def forward(
        self,
        x: torch.Tensor,
        return_seg_prob: bool = False,
        return_aux: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            teacher_logits, _ = self.teacher(x)
            seg_prob = self.foreground_prob(teacher_logits).detach()

        features = self.backbone(x, uncertainty_constraint=False)
        cls_outputs = self.cls_head(features, seg_prob)
        cls_logits = cls_outputs["logits"]

        extras: Dict[str, torch.Tensor] = {
            "global_logits": cls_outputs["global_logits"],
            "roi_logits": cls_outputs["roi_logits"],
        }
        if return_seg_prob:
            extras["seg_prob"] = seg_prob
        if return_aux:
            return cls_logits, seg_prob, extras
        if return_seg_prob:
            return cls_logits, seg_prob, extras["seg_prob"]
        return cls_logits, seg_prob


def load_fixed_segmentation_teacher_checkpoint(
    model: SegFormerSegGuidedClassifier, ckpt_path: str, map_location: str = "cpu"
) -> Dict[str, int]:
    info = load_partial_state_dict(model.teacher, ckpt_path, map_location=map_location)
    model.freeze_teacher()
    return info


def warm_start_seg_guided_classifier_from_cls_checkpoint(
    model: SegFormerSegGuidedClassifier,
    ckpt_path: str,
    map_location: str = "cpu",
) -> Dict[str, int]:
    if not ckpt_path:
        return {"loaded": 0, "skipped_shape": 0, "missing_after_load": 0, "unexpected_after_load": 0}
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location=map_location)
    state_dict = _extract_state_dict(ckpt)
    model_state = model.state_dict()
    loadable = {}
    skipped_shape = 0

    for key, value in state_dict.items():
        clean_key = key[7:] if key.startswith("module.") else key
        candidate_keys = []
        if clean_key.startswith("backbone."):
            candidate_keys.append(clean_key)
        elif clean_key.startswith("head.projections."):
            suffix = clean_key[len("head.projections.") :]
            candidate_keys.append(f"cls_head.global_branch.projections.{suffix}")
            candidate_keys.append(f"cls_head.roi_branch.projections.{suffix}")
        elif clean_key.startswith("head.classifier."):
            suffix = clean_key[len("head.classifier.") :]
            candidate_keys.append(f"cls_head.global_branch.classifier.{suffix}")
            candidate_keys.append(f"cls_head.roi_branch.classifier.{suffix}")
        elif clean_key.startswith("cls_head.") or clean_key.startswith("teacher.") or clean_key.startswith("backbone."):
            candidate_keys.append(clean_key)

        for candidate_key in candidate_keys:
            if candidate_key not in model_state:
                continue
            if tuple(model_state[candidate_key].shape) != tuple(value.shape):
                skipped_shape += 1
                continue
            loadable[candidate_key] = value

    missing, unexpected = model.load_state_dict(loadable, strict=False)
    model.freeze_teacher()
    return {
        "loaded": len(loadable),
        "skipped_shape": skipped_shape,
        "missing_after_load": len(missing),
        "unexpected_after_load": len(unexpected),
    }
