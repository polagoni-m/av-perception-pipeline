"""DINO self-distillation (Caron et al., "Emerging Properties in Self-Supervised Vision
Transformers", ICCV 2021), written for a ResNet-18 backbone.

A student network sees all crops; a teacher network, the exponential moving average (EMA)
of the student, sees only the two global crops. The student is trained to match the
teacher's sharpened, centred softmax over ``K`` prototypes with a cross-entropy loss.
Centring (subtract a running mean of teacher logits) and sharpening (a low teacher
temperature) together prevent the two trivial solutions: one dominant prototype, or a
uniform output.
"""

from __future__ import annotations

import copy
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


def resnet18_backbone() -> nn.Module:
    """torchvision ResNet-18 with the classifier removed: ``[B, 3, H, W] -> [B, 512]``."""
    m = torchvision.models.resnet18(weights=None)
    m.fc = nn.Identity()
    return m


class DINOHead(nn.Module):
    """3-layer MLP (optionally with BatchNorm) -> L2-normalised bottleneck -> weight-normalised linear layer to ``out_dim`` prototypes."""

    def __init__(self, in_dim: int, out_dim: int = 4096, hidden_dim: int = 1024, bottleneck_dim: int = 256, norm_last_layer: bool = True, use_bn: bool = True):
        super().__init__()

        def block(i, o):
            # BatchNorm in the MLP is the ``use_bn_in_head`` option of the reference DINO code. Without it, a
            # randomly initialised ResNet-18 + MLP maps all crops to almost the same point, the centred teacher
            # output is then nearly uniform, and training stays at the uniform solution (seen in a pilot run).
            return [nn.Linear(i, o)] + ([nn.BatchNorm1d(o)] if use_bn else []) + [nn.GELU()]

        self.mlp = nn.Sequential(*block(in_dim, hidden_dim), *block(hidden_dim, hidden_dim), nn.Linear(hidden_dim, bottleneck_dim))
        for m in self.mlp:
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                nn.init.zeros_(m.bias)
        self.last_layer = nn.utils.parametrizations.weight_norm(nn.Linear(bottleneck_dim, out_dim, bias=False))
        g = self.last_layer.parametrizations.weight.original0
        g.data.fill_(1.0)
        if norm_last_layer:
            g.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.mlp(x)
        x = F.normalize(x, dim=-1, p=2)
        return self.last_layer(x)


class MultiCropWrapper(nn.Module):
    """Runs the backbone once per group of same-sized crops, then the head on all of them."""

    def __init__(self, backbone: nn.Module, head: nn.Module):
        super().__init__()
        self.backbone = backbone
        self.head = head

    def forward(self, crops: list[torch.Tensor]) -> torch.Tensor:
        sizes = torch.tensor([c.shape[-1] for c in crops])
        # consecutive crops of equal resolution are concatenated into one forward pass
        bounds = torch.cumsum(torch.unique_consecutive(sizes, return_counts=True)[1], 0).tolist()
        feats, start = [], 0
        for end in bounds:
            feats.append(self.backbone(torch.cat(crops[start:end])))
            start = end
        return self.head(torch.cat(feats))


class DINOLoss(nn.Module):
    """Cross-entropy between teacher (global crops) and student (all other crops)."""

    def __init__(self, out_dim: int, n_crops: int, student_temp: float = 0.1, center_momentum: float = 0.9):
        super().__init__()
        self.n_crops = n_crops
        self.student_temp = student_temp
        self.center_momentum = center_momentum
        self.register_buffer("center", torch.zeros(1, out_dim))

    def forward(self, student_out: torch.Tensor, teacher_out: torch.Tensor, teacher_temp: float) -> torch.Tensor:
        s = (student_out.float() / self.student_temp).chunk(self.n_crops)
        t = F.softmax((teacher_out.float() - self.center) / teacher_temp, dim=-1).detach().chunk(2)
        total, n_terms = 0.0, 0
        for iq, q in enumerate(t):
            for v in range(self.n_crops):
                if v == iq:  # same view for student and teacher
                    continue
                total = total + torch.sum(-q * F.log_softmax(s[v], dim=-1), dim=-1).mean()
                n_terms += 1
        self.update_center(teacher_out)
        return total / n_terms

    @torch.no_grad()
    def update_center(self, teacher_out: torch.Tensor) -> None:
        batch_center = teacher_out.float().mean(dim=0, keepdim=True)
        self.center.mul_(self.center_momentum).add_(batch_center * (1 - self.center_momentum))


def cosine_schedule(base: float, final: float, total_steps: int, warmup_steps: int = 0, warmup_start: float = 0.0) -> np.ndarray:
    """Linear warm-up from ``warmup_start`` to ``base``, then cosine decay to ``final``; length ``total_steps``."""
    warmup_steps = min(warmup_steps, total_steps)
    warm = np.linspace(warmup_start, base, warmup_steps, endpoint=False) if warmup_steps > 0 else np.array([])
    n = total_steps - warmup_steps
    it = np.arange(n)
    cos = final + 0.5 * (base - final) * (1 + np.cos(math.pi * it / max(n, 1)))
    return np.concatenate([warm, cos])


@torch.no_grad()
def ema_update(teacher: nn.Module, student: nn.Module, momentum: float) -> None:
    """teacher <- m * teacher + (1 - m) * student for parameters; buffers (BN statistics) are copied."""
    for pt, ps in zip(teacher.parameters(), student.parameters()):
        pt.mul_(momentum).add_(ps.detach(), alpha=1 - momentum)
    for bt, bs in zip(teacher.buffers(), student.buffers()):
        bt.copy_(bs)


def make_teacher(student: nn.Module) -> nn.Module:
    teacher = copy.deepcopy(student)
    for p in teacher.parameters():
        p.requires_grad = False
    return teacher


@torch.no_grad()
def collapse_stats(teacher_out: torch.Tensor, center: torch.Tensor, teacher_temp: float) -> dict:
    """Diagnostics for the two DINO failure modes.

    * ``entropy``: mean entropy of the per-sample teacher distribution (near 0 = sharp, near log K = uniform collapse)
    * ``kl_marginal``: KL(mean distribution || uniform); large when a few prototypes dominate (one-prototype collapse)
    """
    p = F.softmax((teacher_out.float() - center) / teacher_temp, dim=-1)
    ent = -(p * torch.log(p.clamp_min(1e-12))).sum(-1).mean()
    marg = p.mean(0)
    k = p.shape[-1]
    kl = (marg * torch.log(marg.clamp_min(1e-12) * k)).sum()
    return {"entropy": float(ent), "kl_marginal": float(kl), "log_k": math.log(k)}
