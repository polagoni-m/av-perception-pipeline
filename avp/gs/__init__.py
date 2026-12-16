"""Gaussian-splatting sensor simulation on KITTI raw and a sim-to-real gap metric.

Modules:

* ``poses``: OXTS -> world poses, KITTI camera extrinsics, KITTI -> 3DGS camera conventions.
* ``split``: train / held-out frame split for a reconstruction segment.
* ``novel_view``: lateral-shift and yaw offsets of a camera pose (scenario benchmark).
* ``image_metrics``: PSNR / SSIM and LiDAR-projected depth consistency.
* ``det_metrics``: 2D detection AP with ignore regions, and the real-vs-rendered gap.
* ``dynamics``: which tracklet objects move during a segment (they break the static-scene assumption).

Only ``scripts/gs_*.py`` need gsplat and a GPU; everything in this package is
NumPy/SciPy so that it is unit-tested on CPU in CI.
"""
