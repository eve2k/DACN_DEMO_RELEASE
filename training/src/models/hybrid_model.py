from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .attention import AttentionPooling
from .multiscale_cnn import MultiScaleCNN
from .phobert_encoder import PhoBERTEncoder


@dataclass
class HybridOutput:
    logits: torch.Tensor             # [B,2]
    embeddings: torch.Tensor | None         # [B,128] for M6
    attention_weights: torch.Tensor | None  # [B,L] for M4-M6
    features: torch.Tensor           # [B,512]


class HybridModel(nn.Module):
    def __init__(self, backbone, kernels=(2, 3, 5), filters=128, attention_dim=256,
                 fusion_dim=512, projection_dim=128, dropout=0.3, num_classes=2,
                 freeze_phobert=False, variant="M6"):
        super().__init__()
        if variant not in ("M2", "M3", "M4", "M5", "M6"):
            raise ValueError(f"Unknown neural variant: {variant}")
        self.variant = variant
        self.encoder = PhoBERTEncoder(backbone, freeze_phobert)
        hidden = self.encoder.hidden_size
        self.cnn = MultiScaleCNN(hidden, filters, kernels) if variant in ("M3", "M5", "M6") else None
        self.attention = AttentionPooling(hidden, attention_dim) if variant in ("M4", "M5", "M6") else None
        if variant == "M2":
            self.fusion = nn.Identity()
            fusion_dim = hidden
        else:
            width = (filters * len(kernels) if self.cnn else 0) + (hidden if self.attention else 0)
            self.fusion = nn.Sequential(nn.Linear(width, fusion_dim), nn.GELU(),
                                        nn.LayerNorm(fusion_dim), nn.Dropout(dropout))
        self.classifier = nn.Linear(fusion_dim, num_classes)
        self.projection = None
        if variant == "M6":
            self.projection = nn.Sequential(nn.Linear(fusion_dim, 256), nn.GELU(),
                                            nn.Linear(256, projection_dim))

    def forward(self, input_ids, attention_mask):
        hidden = self.encoder(input_ids, attention_mask)
        parts, weights = [], None
        if self.cnn:
            parts.append(self.cnn(hidden, attention_mask))
        if self.attention:
            context, weights = self.attention(hidden, attention_mask)
            parts.append(context)
        combined = torch.cat(parts, dim=-1) if parts else hidden[:, 0]  # M2 uses <s>
        features = self.fusion(combined)
        z = F.normalize(self.projection(features).float(), p=2, dim=-1) if self.projection else None
        return HybridOutput(self.classifier(features), z, weights, features)
