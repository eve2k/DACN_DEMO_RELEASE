import torch
from torch import nn
from torch.nn import functional as F


class SupConLoss(nn.Module):
    """One embedding per example. Ignore anchors without a same-class peer."""

    def __init__(self, temperature=0.1):
        super().__init__()
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        self.temperature = temperature

    def forward(self, embeddings, labels):
        if embeddings.ndim != 2 or labels.shape != (embeddings.size(0),):
            raise ValueError("Expected embeddings [B,P] and labels [B]")
        if len(labels) < 2:
            return embeddings.float().sum() * 0
        with torch.amp.autocast(embeddings.device.type, enabled=False):
            z = F.normalize(embeddings.float(), p=2, dim=-1)
            scores = (z @ z.T) / self.temperature  # [B,B]
            diagonal = torch.eye(len(labels), dtype=torch.bool, device=z.device)
            positive = labels[:, None].eq(labels[None, :]) & ~diagonal
            log_probs = scores.masked_fill(diagonal, -torch.inf).log_softmax(dim=1)
            counts = positive.sum(1)
            loss = -log_probs.masked_fill(~positive, 0).sum(1) / counts.clamp_min(1)
            return loss.sum() / (counts > 0).sum().clamp_min(1)


class HybridLoss(nn.Module):
    def __init__(self, lambda_cl=0.1, temperature=0.1):
        super().__init__()
        self.lambda_cl = lambda_cl
        self.supcon = SupConLoss(temperature)

    def forward(self, output, labels):
        ce = F.cross_entropy(output.logits.float(), labels)
        cl = self.supcon(output.embeddings, labels) if self.lambda_cl else ce.new_zeros(())
        return {"ce_loss": ce, "supcon_loss": cl, "total_loss": ce + self.lambda_cl * cl}
