#!/usr/bin/env python3
"""Check that the served model returns the same boxes as the in-process detector.

Sends KITTI test frames (camera-FOV cropped) to /predict and compares with
``serving.model.Detector`` running the same ONNX file locally on the CPU.

    python serving/loadtest/check_parity.py --url http://127.0.0.1:30080 --model ~/data/av/work/pointpillars.onnx --frames 20
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import httpx
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from avp.config import expand, load_config  # noqa: E402
from avp.geometry import fov_mask  # noqa: E402
from avp.runner import dataset  # noqa: E402
from serving.model import Detector  # noqa: E402

KEYS = ("x", "y", "z", "dx", "dy", "dz", "yaw")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:30080")
    ap.add_argument("--model", default="~/data/av/work/pointpillars.onnx")
    ap.add_argument("--frames", type=int, default=20)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    det = Detector(expand(a.model), threads=2)
    ds = dataset(load_config(REPO / "configs" / "pipeline.yaml"), "test")
    idx = np.linspace(0, len(ds) - 1, a.frames).round().astype(int)
    rows = []
    with httpx.Client(timeout=60) as client:
        info = client.get(a.url + "/info").json()
        for i in idx:
            fr = ds[int(i)]
            p = fr.points()
            p = np.ascontiguousarray(p[fov_mask(p, fr.calib)], dtype="<f4")
            body = client.post(a.url + "/predict", content=p.tobytes(), headers={"content-type": "application/octet-stream"}).json()
            ref, _ = det.predict(p)
            got = np.array([[d["box"][k] for k in KEYS] for d in body["detections"]]).reshape(-1, 7)
            gs = np.array([d["score"] for d in body["detections"]])
            same_n = len(got) == len(ref)
            rows.append(
                {
                    "frame": fr.frame_id,
                    "points": len(p),
                    "boxes_server": len(got),
                    "boxes_local": len(ref),
                    "labels_equal": same_n and [d["label"] for d in body["detections"]] == [ref.class_names[int(k)] for k in ref.labels],
                    "max_abs_box_diff": float(np.abs(got - ref.boxes).max()) if same_n and len(got) else 0.0,
                    "max_abs_score_diff": float(np.abs(gs - ref.scores).max()) if same_n and len(got) else 0.0,
                }
            )
    res = {
        "server_model_sha256": info["model_sha256"],
        "local_model_sha256": det.model_sha256,
        "frames": len(rows),
        "total_boxes": int(sum(r["boxes_server"] for r in rows)),
        "all_counts_and_labels_equal": all(r["labels_equal"] for r in rows),
        "max_abs_box_diff": max(r["max_abs_box_diff"] for r in rows),
        "max_abs_score_diff": max(r["max_abs_score_diff"] for r in rows),
        "per_frame": rows,
    }
    print(json.dumps({k: v for k, v in res.items() if k != "per_frame"}, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
