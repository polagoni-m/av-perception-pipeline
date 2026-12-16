"""Image-quality and geometry metrics for rendered views (NumPy / SciPy only).

* ``psnr`` and ``ssim`` follow the usual 3DGS / NeRF evaluation conventions:
  images in [0, 1], SSIM with an 11-tap Gaussian window (sigma 1.5),
  K1 = 0.01, K2 = 0.03, averaged over channels and over the valid (unpadded)
  region. LPIPS needs a network and is computed in ``scripts/gs_eval.py``.
* ``depth_consistency`` compares a rendered depth map with LiDAR points
  projected into the same (possibly novel) camera. It needs no ground-truth
  image, so it also works for views that were never recorded.
* ``sharpness`` (variance of the Laplacian) is a simple no-reference blur cue.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter, laplace


def _f(img) -> np.ndarray:
    return np.asarray(img, dtype=np.float64)


def mse(a, b) -> float:
    return float(np.mean((_f(a) - _f(b)) ** 2))


def psnr(a, b, max_val: float = 1.0) -> float:
    m = mse(a, b)
    if m == 0:
        return float("inf")
    return float(10.0 * np.log10(max_val**2 / m))


def ssim(a, b, max_val: float = 1.0, sigma: float = 1.5, radius: int = 5) -> float:
    """Mean SSIM of two ``[H, W]`` or ``[H, W, C]`` images."""
    a, b = _f(a), _f(b)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch {a.shape} vs {b.shape}")
    if a.ndim == 2:
        a, b = a[..., None], b[..., None]
    c1 = (0.01 * max_val) ** 2
    c2 = (0.03 * max_val) ** 2
    trunc = radius / sigma

    def blur(x):
        return gaussian_filter(x, sigma=sigma, truncate=trunc, mode="reflect")

    vals = []
    for ch in range(a.shape[2]):
        x, y = a[..., ch], b[..., ch]
        mx, my = blur(x), blur(y)
        sxx = blur(x * x) - mx * mx
        syy = blur(y * y) - my * my
        sxy = blur(x * y) - mx * my
        s = ((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx * mx + my * my + c1) * (sxx + syy + c2))
        if s.shape[0] > 2 * radius and s.shape[1] > 2 * radius:
            s = s[radius:-radius, radius:-radius]
        vals.append(s.mean())
    return float(np.mean(vals))


def sharpness(img) -> float:
    """Variance of the Laplacian of the grey image (higher = sharper)."""
    g = _f(img)
    if g.ndim == 3:
        g = g @ np.array([0.299, 0.587, 0.114])
    return float(laplace(g).var())


def sample_depth(depth_map: np.ndarray, uv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Nearest-pixel lookup. Returns ``(values, in_image_mask)``."""
    h, w = depth_map.shape[:2]
    u = np.floor(uv[:, 0]).astype(np.int64)
    v = np.floor(uv[:, 1]).astype(np.int64)
    ok = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    out = np.full(len(uv), np.nan)
    out[ok] = depth_map[v[ok], u[ok]]
    return out, ok


def depth_consistency(
    rendered_depth: np.ndarray,
    uv: np.ndarray,
    lidar_depth: np.ndarray,
    alpha: np.ndarray | None = None,
    min_alpha: float = 0.5,
    min_depth: float = 1.0,
    max_depth: float = 80.0,
) -> dict:
    """Rendered depth vs LiDAR depth at the LiDAR points' pixels.

    Returns AbsRel (mean |d_r - d_l| / d_l), RMSE (m), the fraction of points
    with ``max(d_r/d_l, d_l/d_r) < 1.1`` and ``< 1.25`` and the number of points
    used. Points behind the camera, outside the image, outside
    ``[min_depth, max_depth]`` or where the rendered opacity is below
    ``min_alpha`` (nothing was rendered there) are skipped; ``coverage`` is the
    fraction of in-image LiDAR points that had enough rendered opacity.
    """
    uv = np.asarray(uv, dtype=np.float64)
    dl = np.asarray(lidar_depth, dtype=np.float64)
    keep = np.isfinite(uv).all(axis=1) & (dl >= min_depth) & (dl <= max_depth)
    dr, inimg = sample_depth(rendered_depth, uv)
    keep &= inimg
    n_in = int(keep.sum())
    if alpha is not None:
        a, _ = sample_depth(alpha, uv)
        keep &= np.nan_to_num(a) >= min_alpha
    keep &= np.isfinite(dr) & (dr > 0)
    n = int(keep.sum())
    if n == 0:
        return {"abs_rel": float("nan"), "rmse": float("nan"), "delta_1.1": float("nan"), "delta_1.25": float("nan"), "n": 0, "coverage": 0.0}
    dr, dl = dr[keep], dl[keep]
    ratio = np.maximum(dr / dl, dl / dr)
    return {
        "abs_rel": float(np.mean(np.abs(dr - dl) / dl)),
        "rmse": float(np.sqrt(np.mean((dr - dl) ** 2))),
        "delta_1.1": float(np.mean(ratio < 1.1)),
        "delta_1.25": float(np.mean(ratio < 1.25)),
        "n": n,
        "coverage": float(n / max(n_in, 1)),
    }
