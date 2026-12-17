"""2D object detection on KITTI raw camera frames as the downstream task for the SSL study.

Labels: KITTI raw 3D tracklets projected into camera 2 (``avp.eval.adapters``), so a 2D box is
the hull of the projected 3D box. Evaluation: the KITTI devkit AP|R40 port in
``avp.eval.kitti_ap`` with the ``"2d"`` overlap (axis-aligned IoU) and the usual
Easy / Moderate / Hard filters. Detector: torchvision FCOS (Tian et al., 2019) with a
ResNet-18 + FPN backbone whose ResNet-18 trunk is the only thing that changes between runs.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torchvision
from torchvision.models.detection import FCOS
from torchvision.models.detection.backbone_utils import _resnet_fpn_extractor
from torchvision.ops.feature_pyramid_network import LastLevelP6P7

from ..calib import KittiCalib
from ..eval.adapters import GT_NAME, _proj
from ..eval.kitti_ap import EvalDet, EvalGT
from ..kitti_raw import FrameGT
from .augment import IMAGENET_MEAN, IMAGENET_STD
from .data import CACHE_H, CACHE_W

TRAIN_CLASSES = ("Car", "Van", "Truck", "Pedestrian", "Cyclist")
EVAL_SPECS = (("Car", 0.7), ("Car", 0.5), ("Pedestrian", 0.5), ("Cyclist", 0.5))
INITS = ("random", "imagenet", "ssl")


@dataclass
class Boxes2D:
    """2D ground truth of one frame in original image pixels."""

    boxes: np.ndarray  # [N, 4] x1 y1 x2 y2
    names: np.ndarray  # [N] str
    occlusion: np.ndarray  # [N] tracklet occlusion state
    truncation: np.ndarray  # [N] fraction of the projected box outside the image

    @property
    def height(self) -> np.ndarray:
        return self.boxes[:, 3] - self.boxes[:, 1]

    def to_dict(self) -> dict:
        return {k: getattr(self, k).tolist() for k in ("boxes", "names", "occlusion", "truncation")}

    @classmethod
    def from_dict(cls, d: dict) -> Boxes2D:
        return cls(
            np.asarray(d["boxes"], dtype=np.float64).reshape(-1, 4),
            np.asarray(d["names"], dtype=object),
            np.asarray(d["occlusion"], dtype=np.int64),
            np.asarray(d["truncation"], dtype=np.float64),
        )


def frame_boxes2d(gt: FrameGT, calib: KittiCalib) -> Boxes2D:
    """Project the frame's tracklet boxes; keep those at least partly in the image (tracklet truncation state 0/1)."""
    if len(gt.boxes) == 0:
        return Boxes2D(np.zeros((0, 4)), np.array([], dtype=object), np.zeros(0, np.int64), np.zeros(0))
    box2d, valid, trunc = _proj(gt.boxes, calib)
    keep = valid & np.isin(gt.trunc_state, [0, 1])
    names = np.array([GT_NAME.get(str(n), str(n)) for n in gt.names], dtype=object)
    return Boxes2D(box2d[keep], names[keep], gt.occlusion[keep], trunc[keep])


def training_targets(b: Boxes2D, sx: float, sy: float, min_height: float = 8.0) -> tuple[np.ndarray, np.ndarray]:
    """Boxes in cache pixels and labels ``1..K`` for the detector.

    Dropped: classes outside ``TRAIN_CLASSES`` (Tram, Misc, Person_sitting), boxes the tracklet marks as
    largely occluded (state 2: mostly not visible, so there is little to learn from the pixels), and boxes
    shorter than ``min_height`` cache pixels.
    """
    boxes = b.boxes * np.array([sx, sy, sx, sy])
    lab = np.array([TRAIN_CLASSES.index(n) + 1 if n in TRAIN_CLASSES else 0 for n in b.names], dtype=np.int64)
    keep = (lab > 0) & (b.occlusion != 2) & ((boxes[:, 3] - boxes[:, 1]) >= min_height)
    return boxes[keep].astype(np.float32), lab[keep]


def gt_to_eval2d(b: Boxes2D) -> EvalGT:
    return EvalGT(boxes=b.boxes, names=b.names, height2d=b.height, occlusion=b.occlusion, truncation=b.truncation)


def pred_to_eval2d(boxes: np.ndarray, scores: np.ndarray, labels: np.ndarray, sx: float, sy: float) -> EvalDet:
    """Detector output (cache pixels, labels 1..K) -> evaluator input in original pixels."""
    b = boxes / np.array([sx, sy, sx, sy])
    names = np.array([TRAIN_CLASSES[int(i) - 1] for i in labels], dtype=object)
    return EvalDet(boxes=b, names=names, scores=scores, height2d=b[:, 3] - b[:, 1])


def load_backbone_state(path: str) -> dict:
    sd = torch.load(path, map_location="cpu", weights_only=True)
    return sd.get("backbone", sd)


def build_detector(init: str, ssl_state: dict | None = None, freeze_backbone: bool = False) -> FCOS:
    """FCOS with a ResNet-18-FPN backbone (P3-P7). ``init`` picks the ResNet-18 trunk weights:

    * ``random``: torchvision default initialisation
    * ``imagenet``: torchvision ``ResNet18_Weights.IMAGENET1K_V1`` (supervised ImageNet-1k classification)
    * ``ssl``: a state dict from ``scripts/ssl_pretrain.py``

    Batch norm stays a normal trainable ``BatchNorm2d`` for every init, so the three runs differ only in
    the starting weights. FPN and heads are always randomly initialised.
    """
    if init not in INITS:
        raise ValueError(init)
    weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if init == "imagenet" else None
    body = torchvision.models.resnet18(weights=weights)
    if init == "ssl":
        if ssl_state is None:
            raise ValueError("init='ssl' needs ssl_state")
        missing, unexpected = body.load_state_dict(ssl_state, strict=False)
        if unexpected or set(missing) - {"fc.weight", "fc.bias"}:
            raise RuntimeError(f"SSL checkpoint mismatch: missing={missing} unexpected={unexpected}")
    backbone = _resnet_fpn_extractor(body, trainable_layers=0 if freeze_backbone else 5, returned_layers=[2, 3, 4], extra_blocks=LastLevelP6P7(256, 256))
    return FCOS(
        backbone,
        num_classes=len(TRAIN_CLASSES) + 1,
        min_size=CACHE_H,
        max_size=CACHE_W,
        image_mean=list(IMAGENET_MEAN),
        image_std=list(IMAGENET_STD),
        score_thresh=0.05,
        detections_per_img=100,
    )


def hflip_targets(boxes: torch.Tensor, width: int) -> torch.Tensor:
    out = boxes.clone()
    out[:, 0] = width - boxes[:, 2]
    out[:, 2] = width - boxes[:, 0]
    return out
