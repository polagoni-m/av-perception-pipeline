"""2D camera detector: torchvision Faster R-CNN (ResNet-50 FPN v2), COCO-pretrained.

The weights are torchvision's public COCO checkpoint; nothing is trained here.
torchvision (BSD-3) was chosen over the Ultralytics YOLO packages to keep the
dependency tree free of AGPL code. Only the classes that matter for driving are
kept (person, bicycle, car, motorcycle, bus, truck).
"""

from __future__ import annotations

import numpy as np

from .fusion import Detections2D

KEEP = {1: "person", 2: "bicycle", 3: "car", 4: "motorcycle", 6: "bus", 8: "truck"}


class CameraDetector:
    def __init__(self, device: str = "cuda", score_min: float = 0.2, half: bool = False):
        import torch
        from torchvision.models.detection import FasterRCNN_ResNet50_FPN_V2_Weights, fasterrcnn_resnet50_fpn_v2

        self.torch = torch
        self.device = device
        self.weights = FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1
        self.model = fasterrcnn_resnet50_fpn_v2(weights=self.weights, box_score_thresh=score_min).eval().to(device)
        self.half = half

    def __call__(self, image: np.ndarray) -> Detections2D:
        torch = self.torch
        x = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1).float().div(255.0).to(self.device)
        with torch.inference_mode(), torch.autocast(device_type="cuda", enabled=self.half and self.device.startswith("cuda")):
            out = self.model([x])[0]
        labels = out["labels"].cpu().numpy()
        keep = np.array([int(lab) in KEEP for lab in labels], dtype=bool)
        return Detections2D(
            boxes=out["boxes"].float().cpu().numpy()[keep].astype(np.float64),
            scores=out["scores"].float().cpu().numpy()[keep].astype(np.float64),
            names=np.array([KEEP[int(lab)] for lab in labels[keep]], dtype=object),
        )
