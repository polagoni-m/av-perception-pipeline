"""Batched multi-crop augmentation that runs on the GPU.

The DINO recipe (Caron et al., 2021) uses two large "global" crops and several small
"local" crops per image, each with flips, colour jitter, grayscale, Gaussian blur and
solarisation. Doing this per image on the CPU is the bottleneck on a laptop, so every
operation here works on a whole batch at once:

* random resized crop = ``torchvision.ops.roi_align`` on one random box per image
  (bilinear, with adaptive sampling, so large boxes are averaged rather than aliased)
* photometric ops = per-sample factors broadcast over ``[B, 3, H, W]``
* blur = a grouped convolution with one Gaussian kernel per image

KITTI frames are wide (about 3.3:1). Crop areas are therefore given relative to the
largest *square* crop (``min(H, W) ** 2``), not the full frame, so that a crop scale of
1.0 means "a square as tall as the image" and the aspect ratio stays near 1 before resizing.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torchvision.ops import roi_align

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _uniform(n: int, lo: float, hi: float, g: torch.Generator | None, device) -> torch.Tensor:
    return torch.rand(n, generator=g, device=device) * (hi - lo) + lo


def sample_crop_boxes(
    n: int,
    height: int,
    width: int,
    scale: tuple[float, float],
    ratio: tuple[float, float] = (3 / 4, 4 / 3),
    generator: torch.Generator | None = None,
    device="cpu",
) -> torch.Tensor:
    """``n`` random boxes ``(x1, y1, x2, y2)`` inside a ``height x width`` image.

    The box area is ``s * min(H, W)**2`` with ``s ~ U(scale)`` and the aspect ratio (w/h) is
    log-uniform in ``ratio``. A side that would leave the image is clipped to the image.
    """
    ref = float(min(height, width)) ** 2
    s = _uniform(n, scale[0], scale[1], generator, device)
    logr = _uniform(n, math.log(ratio[0]), math.log(ratio[1]), generator, device)
    r = torch.exp(logr)
    w = torch.sqrt(s * ref * r).clamp(min=1.0, max=float(width))
    h = torch.sqrt(s * ref / r).clamp(min=1.0, max=float(height))
    x1 = torch.rand(n, generator=generator, device=device) * (width - w)
    y1 = torch.rand(n, generator=generator, device=device) * (height - h)
    return torch.stack([x1, y1, x1 + w, y1 + h], dim=1)


def random_resized_crop(images: torch.Tensor, out_size: int, scale, ratio=(3 / 4, 4 / 3), generator=None) -> torch.Tensor:
    """``images``: float ``[B, C, H, W]``; returns ``[B, C, out_size, out_size]``."""
    b, _, h, w = images.shape
    boxes = sample_crop_boxes(b, h, w, scale, ratio, generator, images.device)
    idx = torch.arange(b, device=images.device, dtype=boxes.dtype)[:, None]
    rois = torch.cat([idx, boxes], dim=1)
    return roi_align(images, rois, output_size=(out_size, out_size), spatial_scale=1.0, sampling_ratio=-1, aligned=True)


def _gray(x: torch.Tensor) -> torch.Tensor:
    return (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]).expand_as(x)


def _bern(n: int, p: float, g, device) -> torch.Tensor:
    return (torch.rand(n, generator=g, device=device) < p).view(n, 1, 1, 1)


def color_jitter(x: torch.Tensor, brightness=0.4, contrast=0.4, saturation=0.2, hue=0.1, p=0.8, generator=None) -> torch.Tensor:
    """Per-sample brightness / contrast / saturation / hue jitter on ``[B, 3, H, W]`` in [0, 1].

    Hue is rotated in the YIQ chroma plane, a cheap stand-in for HSV hue shifting.
    """
    b, dev = x.shape[0], x.device
    apply = _bern(b, p, generator, dev)
    y = x
    f = _uniform(b, 1 - brightness, 1 + brightness, generator, dev).view(b, 1, 1, 1)
    y = y * f
    f = _uniform(b, 1 - contrast, 1 + contrast, generator, dev).view(b, 1, 1, 1)
    m = _gray(y).mean(dim=(1, 2, 3), keepdim=True)
    y = (y - m) * f + m
    f = _uniform(b, 1 - saturation, 1 + saturation, generator, dev).view(b, 1, 1, 1)
    gy = _gray(y)
    y = (y - gy) * f + gy
    theta = _uniform(b, -hue, hue, generator, dev) * 2 * math.pi
    to_yiq = torch.tensor([[0.299, 0.587, 0.114], [0.596, -0.274, -0.322], [0.211, -0.523, 0.312]], device=dev, dtype=x.dtype)
    from_yiq = torch.linalg.inv(to_yiq)
    c, s = torch.cos(theta), torch.sin(theta)
    rot = torch.zeros(b, 3, 3, device=dev, dtype=x.dtype)
    rot[:, 0, 0] = 1
    rot[:, 1, 1], rot[:, 1, 2], rot[:, 2, 1], rot[:, 2, 2] = c, -s, s, c
    mat = from_yiq @ rot @ to_yiq  # [B, 3, 3]
    y = torch.einsum("bij,bjhw->bihw", mat, y)
    y = y.clamp(0, 1)
    return torch.where(apply, y, x)


def random_grayscale(x: torch.Tensor, p=0.2, generator=None) -> torch.Tensor:
    return torch.where(_bern(x.shape[0], p, generator, x.device), _gray(x), x)


def random_hflip(x: torch.Tensor, p=0.5, generator=None) -> torch.Tensor:
    return torch.where(_bern(x.shape[0], p, generator, x.device), x.flip(-1), x)


def gaussian_blur(x: torch.Tensor, p: float, sigma=(0.1, 2.0), kernel_size: int | None = None, generator=None) -> torch.Tensor:
    """Blur each selected image with its own sigma (grouped separable convolution)."""
    b, c, h, w = x.shape
    if p <= 0:
        return x
    if kernel_size is None:
        kernel_size = max(3, int(round(0.1 * h)) | 1)  # about 10% of the crop size, odd
    sig = _uniform(b, sigma[0], sigma[1], generator, x.device)
    r = kernel_size // 2
    t = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype)
    k = torch.exp(-(t[None, :] ** 2) / (2 * sig[:, None] ** 2))
    k = k / k.sum(dim=1, keepdim=True)  # [B, K]
    k = k.repeat_interleave(c, dim=0)  # [B*C, K]
    y = x.reshape(1, b * c, h, w)
    y = F.pad(y, (r, r, 0, 0), mode="reflect")
    y = F.conv2d(y, k.view(b * c, 1, 1, kernel_size), groups=b * c)
    y = F.pad(y, (0, 0, r, r), mode="reflect")
    y = F.conv2d(y, k.view(b * c, 1, kernel_size, 1), groups=b * c)
    y = y.view(b, c, h, w)
    return torch.where(_bern(b, p, generator, x.device), y, x)


def random_solarize(x: torch.Tensor, p: float, threshold=0.5, generator=None) -> torch.Tensor:
    if p <= 0:
        return x
    return torch.where(_bern(x.shape[0], p, generator, x.device), torch.where(x >= threshold, 1.0 - x, x), x)


def normalize(x: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(IMAGENET_MEAN, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    return (x - mean) / std


@dataclass
class MultiCropConfig:
    global_size: int = 160
    local_size: int = 96
    n_local: int = 4
    global_scale: tuple[float, float] = (0.25, 1.0)
    local_scale: tuple[float, float] = (0.05, 0.25)
    color: bool = True  # colour jitter + grayscale (ablation switch)


class MultiCrop:
    """DINO multi-crop views for a batch of frames.

    Global view 1: blur p=1.0. Global view 2: blur p=0.1, solarise p=0.2. Local views: blur p=0.5.
    Returns a list of normalised tensors: ``[global1, global2, local1, ..., localN]``.
    """

    def __init__(self, cfg: MultiCropConfig | None = None):
        self.cfg = cfg or MultiCropConfig()

    def _view(self, x, size, scale, blur_p, sol_p, g):
        v = random_resized_crop(x, size, scale, generator=g)
        v = random_hflip(v, generator=g)
        if self.cfg.color:
            v = color_jitter(v, generator=g)
            v = random_grayscale(v, generator=g)
        v = gaussian_blur(v, blur_p, generator=g)
        v = random_solarize(v, sol_p, generator=g)
        return normalize(v)

    def __call__(self, images: torch.Tensor, generator: torch.Generator | None = None) -> list[torch.Tensor]:
        """``images``: uint8 ``[B, H, W, 3]`` or float ``[B, 3, H, W]`` in [0, 1]."""
        if images.dtype == torch.uint8:
            images = images.permute(0, 3, 1, 2).float().div_(255.0)
        c = self.cfg
        views = [
            self._view(images, c.global_size, c.global_scale, 1.0, 0.0, generator),
            self._view(images, c.global_size, c.global_scale, 0.1, 0.2, generator),
        ]
        for _ in range(c.n_local):
            views.append(self._view(images, c.local_size, c.local_scale, 0.5, 0.0, generator))
        return views
