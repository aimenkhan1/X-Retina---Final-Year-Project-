"""X-Retina hybrid: EfficientNet backbone -> optional SE -> optional CBAM -> optional Transformer -> linear.

The three switches (use_se, use_cbam, use_transformer) are needed for the FYP-II ablation.
With all three off the model is the plain backbone with a linear head (the baseline idea).
Note: EfficientNet's MBConv blocks already contain SE inside the backbone; our SE and CBAM
act once on the LAST feature map.
"""
import timm
import torch.nn as nn

from src.models.attention import CBAM, SEBlock, TransformerHead


def switch_tag(use_se: bool, use_cbam: bool, use_transformer: bool) -> str:
    parts = [n for n, on in (("se", use_se), ("cbam", use_cbam), ("tr", use_transformer)) if on]
    return "_".join(parts) if parts else "plain"


def count_params(model: nn.Module, trainable_only: bool = False) -> int:
    return sum(p.numel() for p in model.parameters() if (p.requires_grad or not trainable_only))


class XRetinaHybrid(nn.Module):
    def __init__(self, backbone: str = "efficientnet_b4", pretrained: bool = True, num_classes: int = 5,
                 use_se: bool = True, use_cbam: bool = True, use_transformer: bool = True,
                 d_model: int = 256, depth: int = 2, heads: int = 8, grid: int = 12,
                 reduction: int = 16, dropout: float = 0.1, head_dropout: float = 0.2):
        super().__init__()
        self.use_se, self.use_cbam, self.use_transformer = use_se, use_cbam, use_transformer
        self.backbone = timm.create_model(backbone, pretrained=pretrained, num_classes=0, global_pool="")
        c = self.backbone.num_features                              # 1792 for EfficientNet-B4
        self.se = SEBlock(c, reduction) if use_se else nn.Identity()
        self.cbam = CBAM(c, reduction) if use_cbam else nn.Identity()
        if use_transformer:
            self.transformer = TransformerHead(c, d_model=d_model, depth=depth, heads=heads,
                                               dropout=dropout, grid=grid)
            feat = d_model
        else:
            self.transformer = None
            feat = c
        self.drop = nn.Dropout(head_dropout)
        self.fc = nn.Linear(feat, num_classes)

    def get_classifier(self):
        return self.fc

    def forward_features(self, x):
        f = self.backbone.forward_features(x)                      # (b, c, h, w)
        f = self.se(f)
        f = self.cbam(f)
        return f

    def forward(self, x):
        f = self.forward_features(x)
        z = self.transformer(f) if self.transformer is not None else f.mean(dim=(2, 3))
        return self.fc(self.drop(z))
