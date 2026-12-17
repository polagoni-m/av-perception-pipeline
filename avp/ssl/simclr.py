"""SimCLR (Chen et al., "A Simple Framework for Contrastive Learning of Visual Representations", ICML 2020):\nNT-Xent contrastive loss and the projection head (Linear-BN-ReLU-Linear)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ProjectionHead(nn.Module):
    def __init__(self, in_dim: int = 512, hidden_dim: int = 2048, out_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.BatchNorm1d(hidden_dim), nn.ReLU(inplace=True), nn.Linear(hidden_dim, out_dim))

    def forward(self, x):
        return self.net(x)


def nt_xent(z1: torch.Tensor, z2: torch.Tensor, temperature: float = 0.2) -> torch.Tensor:
    """Normalised temperature-scaled cross-entropy; positives are (z1[i], z2[i]), all other 2B-2 samples are negatives."""
    z = F.normalize(torch.cat([z1, z2]).float(), dim=1)
    n = z1.shape[0]
    sim = z @ z.t() / temperature
    sim.fill_diagonal_(float("-inf"))
    target = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)]).to(z.device)
    return F.cross_entropy(sim, target)


@torch.no_grad()
def contrastive_stats(z1: torch.Tensor, z2: torch.Tensor) -> dict:
    """``pos_top1``: share of samples whose nearest other embedding is their positive.
    ``neg_cos``: mean cosine between non-matching samples (near 1 = everything maps to one point)."""
    a, b = F.normalize(z1.float(), dim=1), F.normalize(z2.float(), dim=1)
    sim = a @ b.t()
    top1 = (sim.argmax(dim=1) == torch.arange(len(a), device=a.device)).float().mean()
    n = len(a)
    neg = (sim.sum() - sim.diag().sum()) / max(n * n - n, 1)
    return {"pos_top1": float(top1), "neg_cos": float(neg)}
