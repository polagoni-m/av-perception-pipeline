"""Torch-free model configuration (importable by the ROS node without PyTorch)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class PointPillarsConfig:
    class_names: list = field(default_factory=lambda: ["Pedestrian", "Cyclist", "Car"])
    voxel_size: list = field(default_factory=lambda: [0.16, 0.16, 4.0])
    pc_range: list = field(default_factory=lambda: [0.0, -39.68, -3.0, 69.12, 39.68, 1.0])
    max_points: int = 32
    max_voxels: int = 40000
    anchor_ranges: list = field(
        default_factory=lambda: [
            [0, -39.68, -0.6, 69.12, 39.68, -0.6],
            [0, -39.68, -0.6, 69.12, 39.68, -0.6],
            [0, -39.68, -1.78, 69.12, 39.68, -1.78],
        ]
    )
    anchor_sizes: list = field(default_factory=lambda: [[0.8, 0.6, 1.73], [1.76, 0.6, 1.73], [3.9, 1.6, 1.56]])
    anchor_rotations: list = field(default_factory=lambda: [0.0, 1.57])
    # post-processing (mmdet3d test_cfg)
    nms_pre: int = 100
    nms_thr: float = 0.01
    score_thr: float = 0.1
    max_num: int = 50
    dir_offset: float = -np.pi / 2
    dir_limit_offset: float = 0.0

    @property
    def num_classes(self) -> int:
        return len(self.class_names)

    @property
    def grid_size(self) -> tuple[int, int]:
        nx = int(round((self.pc_range[3] - self.pc_range[0]) / self.voxel_size[0]))
        ny = int(round((self.pc_range[4] - self.pc_range[1]) / self.voxel_size[1]))
        return ny, nx

    @property
    def feature_size(self) -> tuple[int, int]:
        ny, nx = self.grid_size
        return ny // 2, nx // 2

    @property
    def num_anchors_per_loc(self) -> int:
        return len(self.anchor_sizes) * len(self.anchor_rotations)

    @classmethod
    def from_dict(cls, d: dict) -> "PointPillarsConfig":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


def model_config(cfg: dict) -> PointPillarsConfig:
    return PointPillarsConfig.from_dict(cfg.get("model", {}))
