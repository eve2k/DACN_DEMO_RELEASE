import torch
from torch import nn
from torch.nn import functional as F


class MultiScaleCNN(nn.Module):
    def __init__(self, hidden_size=768, filters=128, kernels=(2, 3, 5)):
        super().__init__()
        self.branches = nn.ModuleList(nn.Conv1d(hidden_size, filters, k) for k in kernels)

    def forward(self, hidden, mask):
        x = hidden.transpose(1, 2)  # [B,H,L]
        pooled = []
        for conv in self.branches:
            k = conv.kernel_size[0]
            valid = mask.bool().unfold(1, k, 1).all(-1)  # [B,L-k+1]
            features = F.gelu(conv(x))  # [B,F,L-k+1]
            best = features.masked_fill(~valid[:, None, :], -torch.inf).amax(-1)
            # Sequences shorter than this kernel have no valid window.
            pooled.append(best.masked_fill(~valid.any(-1, keepdim=True), 0))
        return torch.cat(pooled, dim=-1)  # [B,F*len(kernels)]
