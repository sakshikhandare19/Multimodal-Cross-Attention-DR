"""
Four models to build and compare, per your objectives:
1. ImageOnlyModel      - baseline 1
2. ClinicalOnlyModel   - baseline 2
3. SimpleFusionModel   - baseline 3 (concatenation)
4. CrossAttentionModel - proposed model
"""
import torch
import torch.nn as nn
import torchvision.models as models


def get_image_backbone(pretrained=True):
    """Pretrained ResNet-50 with the final classification layer removed."""
    backbone = models.resnet50(weights="IMAGENET1K_V2" if pretrained else None)
    feature_dim = backbone.fc.in_features
    backbone.fc = nn.Identity()
    return backbone, feature_dim


class ImageOnlyModel(nn.Module):
    def __init__(self, num_classes=5):
        super().__init__()
        self.backbone, feat_dim = get_image_backbone()
        self.classifier = nn.Linear(feat_dim, num_classes)

    def forward(self, img, clinical=None):
        features = self.backbone(img)
        return self.classifier(features)


class ClinicalOnlyModel(nn.Module):
    def __init__(self, clinical_dim, num_classes=5):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(clinical_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, num_classes),
        )

    def forward(self, img=None, clinical=None):
        return self.mlp(clinical)


class SimpleFusionModel(nn.Module):
    """Baseline 3: concatenate image + clinical embeddings, then classify."""
    def __init__(self, clinical_dim, num_classes=5):
        super().__init__()
        self.backbone, feat_dim = get_image_backbone()
        self.clinical_encoder = nn.Sequential(
            nn.Linear(clinical_dim, 64), nn.ReLU()
        )
        self.classifier = nn.Sequential(
            nn.Linear(feat_dim + 64, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, img, clinical):
        img_feat = self.backbone(img)
        clin_feat = self.clinical_encoder(clinical)
        fused = torch.cat([img_feat, clin_feat], dim=1)
        return self.classifier(fused)


class CrossAttentionModel(nn.Module):
    """
    Proposed model: clinical embedding attends over spatial image feature maps,
    letting clinical context guide which image regions matter most.
    """
    def __init__(self, clinical_dim, num_classes=5, embed_dim=256, num_heads=4):
        super().__init__()
        # use resnet up to last conv block to keep spatial dimensions
        resnet = models.resnet50(weights="IMAGENET1K_V2")
        self.feature_extractor = nn.Sequential(*list(resnet.children())[:-2])  # output: (B, 2048, 7, 7)
        self.image_proj = nn.Conv2d(2048, embed_dim, kernel_size=1)

        self.clinical_encoder = nn.Sequential(
            nn.Linear(clinical_dim, embed_dim), nn.ReLU()
        )

        self.cross_attn = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads, batch_first=True)
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, img, clinical):
        feat_map = self.feature_extractor(img)          # (B, 2048, 7, 7)
        feat_map = self.image_proj(feat_map)             # (B, embed_dim, 7, 7)
        B, C, H, W = feat_map.shape
        feat_tokens = feat_map.flatten(2).permute(0, 2, 1)  # (B, H*W, embed_dim) = key/value

        clinical_embed = self.clinical_encoder(clinical).unsqueeze(1)  # (B, 1, embed_dim) = query

        fused, attn_weights = self.cross_attn(query=clinical_embed, key=feat_tokens, value=feat_tokens)
        fused = fused.squeeze(1)  # (B, embed_dim)

        return self.classifier(fused)


class CrossAttentionResModel(CrossAttentionModel):
    """
    Cross-attention + clinical skip connection.
    In CrossAttentionModel the classifier only sees the attended image summary, so the clinical
    data can only act by re-weighting image regions. Here the clinical embedding is ALSO
    concatenated onto that summary, so it reaches the classifier directly as well.
    """
    def __init__(self, clinical_dim, num_classes=5, embed_dim=256, num_heads=4):
        super().__init__(clinical_dim, num_classes, embed_dim, num_heads)
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim * 2, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, img, clinical):
        feat_map = self.image_proj(self.feature_extractor(img))        # (B, embed_dim, 7, 7)
        feat_tokens = feat_map.flatten(2).permute(0, 2, 1)             # (B, 49, embed_dim)
        clinical_embed = self.clinical_encoder(clinical).unsqueeze(1)  # (B, 1, embed_dim)
        attended, _ = self.cross_attn(query=clinical_embed, key=feat_tokens, value=feat_tokens)
        fused = torch.cat([attended.squeeze(1), clinical_embed.squeeze(1)], dim=1)
        return self.classifier(fused)


def get_model(name, clinical_dim, num_classes=5):
    if name == "image_only":
        return ImageOnlyModel(num_classes)
    elif name == "clinical_only":
        return ClinicalOnlyModel(clinical_dim, num_classes)
    elif name == "simple_fusion":
        return SimpleFusionModel(clinical_dim, num_classes)
    elif name == "cross_attention":
        return CrossAttentionModel(clinical_dim, num_classes)
    elif name == "cross_attention_res":
        return CrossAttentionResModel(clinical_dim, num_classes)
    else:
        raise ValueError(f"Unknown model name: {name}")
