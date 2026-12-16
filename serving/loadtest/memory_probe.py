#!/usr/bin/env python3
"""Resident memory of the service after typical and worst-case requests.

Sends KITTI test scans (camera-FOV cropped), then synthetic worst-case scans
(300k uniform points -> 40000 pillars, the model's max_voxels), and reads
``process_resident_memory_bytes`` from /metrics after each request. Run it
against one container without a memory limit to size the pod's limit.

    python serving/loadtest/memory_probe.py --url http://127.0.0.1:18080 --kitti 20 --worst 5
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

from serving.loadtest.loadtest import load_scans  # noqa: E402
from serving.model import synthetic_scan  # noqa: E402


def rss_mb(client: httpx.Client, url: str) -> float:
    for line in client.get(url + "/metrics").text.splitlines():
        if line.startswith("process_resident_memory_bytes"):
            return float(line.split()[1]) / 2**20
    raise RuntimeError("no process_resident_memory_bytes")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:18080")
    ap.add_argument("--kitti", type=int, default=20)
    ap.add_argument("--worst", type=int, default=5)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    scans, _ = load_scans(a.kitti, "test", True, False)
    worst = np.ascontiguousarray(synthetic_scan(300_000, seed=7), dtype="<f4").tobytes()
    rows = []
    with httpx.Client(timeout=300) as c:
        rows.append({"step": "after warm-up", "pillars": None, "rss_mb": round(rss_mb(c, a.url), 1)})
        for i, body in enumerate([*scans, *([worst] * a.worst)]):
            kind = "kitti" if i < len(scans) else "worst-case"
            r = c.post(a.url + "/predict", content=body, headers={"content-type": "application/octet-stream"}).json()
            rows.append(
                {
                    "step": f"{kind} #{i + 1 if kind == 'kitti' else i + 1 - len(scans)}",
                    "pillars": r["num_pillars"],
                    "net_ms": round(r["timing"]["net_ms"], 1),
                    "rss_mb": round(rss_mb(c, a.url), 1),
                }
            )
            print(json.dumps(rows[-1]), flush=True)
    peak_k = max(r["rss_mb"] for r in rows if r["step"].startswith("kitti"))
    peak_w = max(r["rss_mb"] for r in rows if r["step"].startswith("worst"))
    res = {"rss_after_warmup_mb": rows[0]["rss_mb"], "peak_rss_kitti_mb": peak_k, "peak_rss_worst_case_mb": peak_w, "steps": rows}
    print(json.dumps({k: v for k, v in res.items() if k != "steps"}))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
