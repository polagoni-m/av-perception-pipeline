"""Train / held-out split for one reconstruction segment.

Frames are ordered along the trajectory. Every ``every``-th frame is held out,
starting at position ``offset`` (default ``every // 2`` so that held-out views
are interpolations between training views, never the first or last frame of
the segment, which would be an extrapolation).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Split:
    train: np.ndarray  # positions into the segment's frame list
    test: np.ndarray

    def __post_init__(self):
        if np.intersect1d(self.train, self.test).size:
            raise ValueError("train and test overlap")


def holdout_split(n_frames: int, every: int = 8, offset: int | None = None) -> Split:
    if n_frames < 2:
        raise ValueError("need at least two frames")
    if every < 2:
        raise ValueError("every must be >= 2")
    offset = every // 2 if offset is None else offset
    if not 0 <= offset < every:
        raise ValueError("offset must be in [0, every)")
    pos = np.arange(n_frames)
    test_mask = (pos % every) == offset
    # never hold out an endpoint: it would be an extrapolated view
    test_mask[0] = False
    test_mask[-1] = False
    return Split(train=pos[~test_mask], test=pos[test_mask])


def segment_frames(available: list[int] | np.ndarray, start: int, end: int) -> np.ndarray:
    """Raw frame indices in ``[start, end]`` that have an image on disk, sorted."""
    a = np.asarray(sorted(int(i) for i in available))
    return a[(a >= start) & (a <= end)]
