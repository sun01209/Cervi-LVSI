# ---------------------------------------------------------------
# Copyright (c) 2021, NVIDIA Corporation. All rights reserved.
#
# This work is licensed under the NVIDIA Source Code License
# ---------------------------------------------------------------
import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone import mit_b0, mit_b1, mit_b2, mit_b3, mit_b4, mit_b5


class MLP(nn.Module):
    """
    Linear Embedding
    """
    def __init__(self, input_dim=2048, embed_dim=768):
        super().__init__()
        self.proj = nn.Linear(input_dim, embed_dim)

    def forward(self, x):
        x = x.flatten(2).transpose(1, 2)
        x = self.proj(x)
        return x
    
class ConvModule(nn.Module):
    def __init__(self, c1, c2, k=1, s=1, p=0, g=1, act=True):
        super(ConvModule, self).__init__()
        self.conv   = nn.Conv2d(c1, c2, k, s, p, groups=g, bias=False)
        self.bn     = nn.BatchNorm2d(c2, eps=0.001, momentum=0.03)
        self.act    = nn.ReLU() if act is True else (act if isinstance(act, nn.Module) else nn.Identity())

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

    def fuseforward(self, x):
        return self.act(self.conv(x))

class SegFormerHead(nn.Module):
    """
    SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers
    """
    def __init__(self, num_classes=20, in_channels=[32, 64, 160, 256], embedding_dim=768, dropout_ratio=0.1, uncertainty_constraint=True):
        super(SegFormerHead, self).__init__()
        c1_in_channels, c2_in_channels, c3_in_channels, c4_in_channels = in_channels
        self.uncertainty_constraint = uncertainty_constraint

        self.linear_c4 = MLP(input_dim=c4_in_channels, embed_dim=embedding_dim)
        self.linear_c3 = MLP(input_dim=c3_in_channels, embed_dim=embedding_dim)
        self.linear_c2 = MLP(input_dim=c2_in_channels, embed_dim=embedding_dim)
        self.linear_c1 = MLP(input_dim=c1_in_channels, embed_dim=embedding_dim)

        self.linear_fuse = ConvModule(
            c1=embedding_dim*4,
            c2=embedding_dim,
            k=1,
        )

        self.linear_pred    = nn.Conv2d(embedding_dim, num_classes, kernel_size=1)
        self.dropout        = nn.Dropout2d(dropout_ratio)

        # Prediction branches for each stage
        self.pred_c4 = nn.Conv2d(embedding_dim, num_classes, kernel_size=1)
        self.pred_c3 = nn.Conv2d(embedding_dim, num_classes, kernel_size=1)
        self.pred_c2 = nn.Conv2d(embedding_dim, num_classes, kernel_size=1)
        self.pred_c1 = nn.Conv2d(embedding_dim, num_classes, kernel_size=1)

        # Feature refinement modules guided by uncertainty
        if self.uncertainty_constraint:
            self.refine_c4 = nn.Sequential(nn.Conv2d(embedding_dim, embedding_dim, kernel_size=3, padding=1), nn.ReLU(), nn.Conv2d(embedding_dim, embedding_dim, kernel_size=1))
            self.refine_c3 = nn.Sequential(nn.Conv2d(embedding_dim, embedding_dim, kernel_size=3, padding=1), nn.ReLU(), nn.Conv2d(embedding_dim, embedding_dim, kernel_size=1))
            self.refine_c2 = nn.Sequential(nn.Conv2d(embedding_dim, embedding_dim, kernel_size=3, padding=1), nn.ReLU(), nn.Conv2d(embedding_dim, embedding_dim, kernel_size=1))
            self.refine_c1 = nn.Sequential(nn.Conv2d(embedding_dim, embedding_dim, kernel_size=3, padding=1), nn.ReLU(), nn.Conv2d(embedding_dim, embedding_dim, kernel_size=1))

    def get_constraint_matrix(self, x, var, topk_ratio=0.7, certain_weight=0.6, uncertain_weight=1.0):
        """
        Generate constraint matrix based on uncertainty map
        Args:
            x: feature map (B, C, H, W)
            var: variance map (B, C, H, W) 
            topk_ratio: ratio of pixels to keep as high certainty
            certain_weight: weight for certain (low variance) regions
            uncertain_weight: weight for uncertain (high variance) regions
        """
        b, c, h, w = x.shape
        
        # Average variance across channels to get per-pixel uncertainty
        var_per_pixel = var.mean(dim=1, keepdim=True)  # (B, 1, H, W)
        var_flat = var_per_pixel.reshape(b, 1, h*w)  # (B, 1, H*W)
        
        # Create mask: select pixels with lower variance (higher certainty)
        topk = int(topk_ratio * h * w)
        mask = torch.zeros_like(var_flat, requires_grad=False)
        
        # Get indices of pixels with lowest variance (highest certainty)
        _, indices = torch.topk(var_flat, k=topk, dim=-1, largest=False)  # lowest variance = highest certainty
        mask.scatter_(-1, indices, 1.)
        
        # Create constraint matrix
        constraint_matrix = torch.where(mask > 0, 
                                      torch.full_like(var_flat, certain_weight),
                                      torch.full_like(var_flat, uncertain_weight))
        constraint_matrix = constraint_matrix.reshape(b, 1, h, w)
        
        # Expand to all channels
        constraint_matrix = constraint_matrix.expand(b, c, h, w)
        
        return constraint_matrix

    def apply_uncertainty_constraint(self, feature, var, refine_module):
        """
        Apply uncertainty-based constraint to features
        """
        if not self.uncertainty_constraint:
            return feature
            
        # Get constraint matrix
        constraint_matrix = self.get_constraint_matrix(feature, var)
        
        # Apply constraint to features
        constrained_feature = feature * constraint_matrix
        
        # Apply refinement
        refined_feature = refine_module(constrained_feature)
        
        # Residual connection
        output_feature = feature + refined_feature
        
        return output_feature
    
    def forward(self, inputs, variances_from_backbone=None):
        c1, c2, c3, c4 = inputs
        
        if self.uncertainty_constraint:
            assert variances_from_backbone is not None, "variances must be provided from backbone for uncertainty constraint"
            var_c1, var_c2, var_c3, var_c4 = variances_from_backbone
        
        preds, variances_out = [], []
        
        n, _, h, w = c4.shape
        
        # Process c4
        _c4 = self.linear_c4(c4).permute(0,2,1).reshape(n, -1, c4.shape[2], c4.shape[3])
        if self.uncertainty_constraint:
            _c4 = self.apply_uncertainty_constraint(_c4, var_c4, self.refine_c4)
        preds.append(self.pred_c4(_c4))
        if self.uncertainty_constraint:
            variances_out.append(var_c4)
        _c4 = F.interpolate(_c4, size=c1.size()[2:], mode='bilinear', align_corners=False)

        # Process c3
        _c3 = self.linear_c3(c3).permute(0,2,1).reshape(n, -1, c3.shape[2], c3.shape[3])
        if self.uncertainty_constraint:
            _c3 = self.apply_uncertainty_constraint(_c3, var_c3, self.refine_c3)
        preds.append(self.pred_c3(_c3))
        if self.uncertainty_constraint:
            variances_out.append(var_c3)
        _c3 = F.interpolate(_c3, size=c1.size()[2:], mode='bilinear', align_corners=False)

        # Process c2
        _c2 = self.linear_c2(c2).permute(0,2,1).reshape(n, -1, c2.shape[2], c2.shape[3])
        if self.uncertainty_constraint:
            _c2 = self.apply_uncertainty_constraint(_c2, var_c2, self.refine_c2)
        preds.append(self.pred_c2(_c2))
        if self.uncertainty_constraint:
            variances_out.append(var_c2)
        _c2 = F.interpolate(_c2, size=c1.size()[2:], mode='bilinear', align_corners=False)

        # Process c1
        _c1 = self.linear_c1(c1).permute(0,2,1).reshape(n, -1, c1.shape[2], c1.shape[3])
        if self.uncertainty_constraint:
            _c1 = self.apply_uncertainty_constraint(_c1, var_c1, self.refine_c1)
        preds.append(self.pred_c1(_c1))
        if self.uncertainty_constraint:
            variances_out.append(var_c1)

        # Fuse all features
        _c = self.linear_fuse(torch.cat([_c4, _c3, _c2, _c1], dim=1))

        x = self.dropout(_c)
        x = self.linear_pred(x)
        
        # Reverse preds and variances to match c4 -> c1 order
        preds = list(reversed(preds))
        if self.uncertainty_constraint:
            variances_out = list(reversed(variances_out))
            return x, (preds, variances_out)
        else:
            return x, (preds, [])

class SegFormer(nn.Module):
    def __init__(self, num_classes = 21, phi = 'b0', pretrained = False, uncertainty_constraint = True):
        super(SegFormer, self).__init__()
        self.in_channels = {
            'b0': [32, 64, 160, 256], 'b1': [64, 128, 320, 512], 'b2': [64, 128, 320, 512],
            'b3': [64, 128, 320, 512], 'b4': [64, 128, 320, 512], 'b5': [64, 128, 320, 512],
        }[phi]
        self.backbone   = {
            'b0': mit_b0, 'b1': mit_b1, 'b2': mit_b2,
            'b3': mit_b3, 'b4': mit_b4, 'b5': mit_b5,
        }[phi](pretrained)
        self.embedding_dim   = {
            'b0': 256, 'b1': 256, 'b2': 768,
            'b3': 768, 'b4': 768, 'b5': 768,
        }[phi]
        self.decode_head = SegFormerHead(num_classes, self.in_channels, self.embedding_dim, uncertainty_constraint=uncertainty_constraint)
        self.uncertainty_constraint = uncertainty_constraint

        if self.uncertainty_constraint:
            self.var_heads = nn.ModuleList([
                nn.Sequential(nn.Conv2d(self.in_channels[0], self.in_channels[0], kernel_size=3, padding=1), nn.ELU(), nn.Conv2d(self.in_channels[0], num_classes, kernel_size=1), nn.Softplus()),
                nn.Sequential(nn.Conv2d(self.in_channels[1], self.in_channels[1], kernel_size=3, padding=1), nn.ELU(), nn.Conv2d(self.in_channels[1], num_classes, kernel_size=1), nn.Softplus()),
                nn.Sequential(nn.Conv2d(self.in_channels[2], self.in_channels[2], kernel_size=3, padding=1), nn.ELU(), nn.Conv2d(self.in_channels[2], num_classes, kernel_size=1), nn.Softplus()),
                nn.Sequential(nn.Conv2d(self.in_channels[3], self.in_channels[3], kernel_size=3, padding=1), nn.ELU(), nn.Conv2d(self.in_channels[3], num_classes, kernel_size=1), nn.Softplus()),
            ])
        else:
            self.var_heads = None

    def forward(self, inputs, return_variance=False):
        H, W = inputs.size(2), inputs.size(3)
        
        if self.uncertainty_constraint:
            features, variances = self.backbone.forward(inputs, uncertainty_constraint=True, var_heads=self.var_heads)
            x, multi_scale_outputs = self.decode_head.forward(features, variances_from_backbone=variances)
        else:
            features = self.backbone.forward(inputs, uncertainty_constraint=False)
            x, multi_scale_outputs = self.decode_head.forward(features)
        
        x = F.interpolate(x, size=(H, W), mode='bilinear', align_corners=True)

        if self.uncertainty_constraint and return_variance:
            # 返回最终预测和解码头输出的第一个尺度的方差图
            # multi_scale_outputs[1] 包含的是方差列表
            final_variance = multi_scale_outputs[1][0]
            final_variance = F.interpolate(final_variance, size=(H, W), mode='bilinear', align_corners=True)
            return x, final_variance
        else:
            return x, multi_scale_outputs
