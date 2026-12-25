import torch
from torch import nn


class AttentionPooling(nn.Module):
    def __init__(self, hidden_size=768, attention_dim=256):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(hidden_size, attention_dim), nn.Tanh(),
                                   nn.Linear(attention_dim, 1, bias=False))

    def forward(self, hidden, mask):
        scores = self.score(hidden).squeeze(-1).float()  # [B,L]
        padding = ~mask.bool()
        scores = scores.masked_fill(padding, torch.finfo(scores.dtype).min)
        weights = scores.softmax(dim=-1).masked_fill(padding, 0)
        return (hidden * weights.unsqueeze(-1)).sum(1), weights  # [B,H], [B,L]
