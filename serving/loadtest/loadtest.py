#!/usr/bin/env python3
"""Closed-loop HTTP load generator for the /predict endpoint (asyncio + httpx).

Each of ``c`` workers sends a request, waits for the answer and sends the next
one, cycling through pre-encoded KITTI test scans (cropped to the camera field
of view, like the offline benchmark) or synthetic scans.

    # concurrency sweep: 1, 2, 4, 8 workers for 45 s each
    python serving/loadtest/loadtest.py sweep --url http://127.0.0.1:30080 -c 1 2 4 8 --duration 45 --out results/k8s_serving/sweep_x
    # closed-loop step profile: concurrency:seconds,...
    python serving/loadtest/loadtest.py profile --url ... --stages 1:60,8:300,1:240 --out results/k8s_serving/hpa_closedloop_load
    # open-loop step profile (fixed arrival rate, as for the HPA run): requests_per_s:seconds,...
    python serving/loadtest/loadtest.py rate --url ... --stages 0.5:120,4:300,0.5:300 --out results/k8s_serving/hpa_openloop_load

A closed-loop worker always has one request in flight, so even one worker keeps
a pod busy. The open-loop ("rate") mode sends at a fixed rate whatever the
response time, which is how independent clients behave and what an autoscaler
has to absorb.

By default every request opens a new TCP connection (no keep-alive). kube-proxy
balances per *connection*, so with keep-alive the workers would stay pinned to
the pods that existed when the test started and new HPA replicas would get no
traffic. ``--keepalive`` turns connection reuse on.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

import httpx
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))


def load_scans(n: int, split: str, fov_crop: bool, synthetic: bool) -> tuple[list[bytes], dict]:
    if synthetic:
        from serving.model import synthetic_scan

        scans = [synthetic_scan(20000, seed=i) for i in range(n)]
        src = f"{n} synthetic uniform scans (20000 points)"
    else:
        from avp.config import load_config
        from avp.geometry import fov_mask
        from avp.runner import dataset

        cfg = load_config(REPO / "configs" / "pipeline.yaml")
        ds = dataset(cfg, split)
        idx = np.linspace(0, len(ds) - 1, n).round().astype(int)
        scans = []
        for i in idx:
            fr = ds[int(i)]
            p = fr.points()
            scans.append(p[fov_mask(p, fr.calib)] if fov_crop else p)
        src = f"{n} KITTI raw '{split}' frames spread over the split, {'camera-FOV cropped' if fov_crop else 'full scan'}"
    npts = [len(s) for s in scans]
    meta = {"source": src, "points_median": int(np.median(npts)), "bytes_median": int(np.median(npts)) * 16}
    return [np.ascontiguousarray(s, dtype="<f4").tobytes() for s in scans], meta


async def worker(client: httpx.AsyncClient, url: str, scans: list[bytes], wid: int, stop: float, records: list, active) -> None:
    i = wid
    while time.perf_counter() < stop:
        if not active(wid):
            await asyncio.sleep(0.05)
            continue
        body = scans[i % len(scans)]
        i += 1
        t0 = time.perf_counter()
        status, net_ms, queue_ms = -1, None, None
        try:
            r = await client.post(url, content=body, headers={"content-type": "application/octet-stream"})
            status = r.status_code
            if status == 200:
                tm = r.json()["timing"]
                net_ms, queue_ms = tm["net_ms"], tm["queue_ms"]
        except httpx.HTTPError as e:
            status = f"error:{type(e).__name__}"
        t1 = time.perf_counter()
        records.append({"t_start": t0, "t_end": t1, "latency_ms": (t1 - t0) * 1e3, "status": status, "net_ms": net_ms, "queue_ms": queue_ms, "worker": wid})


def make_client(keepalive: bool, max_workers: int) -> httpx.AsyncClient:
    limits = httpx.Limits(max_connections=max_workers + 4, max_keepalive_connections=max_workers if keepalive else 0)
    return httpx.AsyncClient(limits=limits, timeout=httpx.Timeout(60.0))


def summarize(recs: list, duration_s: float) -> dict:
    ok = [r for r in recs if r["status"] == 200]
    lat = np.array([r["latency_ms"] for r in ok]) if ok else np.zeros(0)
    net = np.array([r["net_ms"] for r in ok]) if ok else np.zeros(0)
    q = np.array([r["queue_ms"] for r in ok]) if ok else np.zeros(0)
    pct = lambda a, p: round(float(np.percentile(a, p)), 1) if len(a) else None  # noqa: E731
    errors: dict[str, int] = {}
    for r in recs:
        if r["status"] != 200:
            errors[str(r["status"])] = errors.get(str(r["status"]), 0) + 1
    return {
        "requests": len(recs),
        "ok": len(ok),
        "errors": errors,
        "throughput_rps": round(len(ok) / duration_s, 2),
        "p50_ms": pct(lat, 50),
        "p95_ms": pct(lat, 95),
        "p99_ms": pct(lat, 99),
        "max_ms": round(float(lat.max()), 1) if len(lat) else None,
        "server_net_p50_ms": pct(net, 50),
        "server_queue_p50_ms": pct(q, 50),
    }


async def run_sweep(a) -> dict:
    scans, meta = load_scans(a.frames, a.split, not a.no_fov_crop, a.synthetic)
    url = a.url.rstrip("/") + "/predict"
    levels = []
    for c in a.concurrency:
        async with make_client(a.keepalive, c) as client:
            # short warm-up so connection setup and first-request effects are not measured
            warm: list = []
            await asyncio.gather(*(worker(client, url, scans, w, time.perf_counter() + a.warmup, warm, lambda _w: True) for w in range(c)))
            recs: list = []
            t0 = time.perf_counter()
            await asyncio.gather(*(worker(client, url, scans, w, t0 + a.duration, recs, lambda _w: True) for w in range(c)))
            # closed loop: requests started before the deadline finish after it; measure to the last one
            wall = max(r["t_end"] for r in recs) - t0 if recs else a.duration
        s = {"concurrency": c, "duration_s": round(wall, 1), **summarize(recs, wall)}
        print(json.dumps(s), flush=True)
        levels.append(s)
    return {"mode": "sweep", "url": a.url, "keepalive": a.keepalive, "data": meta, "levels": levels}


async def run_profile(a) -> dict:
    scans, meta = load_scans(a.frames, a.split, not a.no_fov_crop, a.synthetic)
    url = a.url.rstrip("/") + "/predict"
    stages = [(int(c), float(s)) for c, s in (x.split(":") for x in a.stages.split(","))]
    total = sum(s for _, s in stages)
    cmax = max(c for c, _ in stages)
    t0 = time.perf_counter()
    bounds = np.cumsum([0] + [s for _, s in stages])

    def active(wid: int) -> bool:
        el = time.perf_counter() - t0
        k = min(int(np.searchsorted(bounds, el, side="right")) - 1, len(stages) - 1)
        return wid < stages[k][0]

    recs: list = []
    wall_start = time.time()
    async with make_client(a.keepalive, cmax) as client:
        await asyncio.gather(*(worker(client, url, scans, w, t0 + total, recs, active) for w in range(cmax)))
    win = a.window
    windows = []
    for w0 in np.arange(0, total, win):
        rs = [r for r in recs if w0 <= r["t_end"] - t0 < w0 + win]
        k = min(int(np.searchsorted(bounds, w0, side="right")) - 1, len(stages) - 1)
        windows.append(
            {"t_s": int(w0 + win), "wall_clock": time.strftime("%H:%M:%S", time.localtime(wall_start + w0 + win)), "load": stages[k][0], **summarize(rs, win)}
        )
        print(json.dumps(windows[-1]), flush=True)
    return {
        "mode": "profile",
        "url": a.url,
        "keepalive": a.keepalive,
        "stages": stages,
        "data": meta,
        "start_wall_clock": time.strftime("%H:%M:%S", time.localtime(wall_start)),
        "windows": windows,
    }


async def run_rate(a) -> dict:
    scans, meta = load_scans(a.frames, a.split, not a.no_fov_crop, a.synthetic)
    url = a.url.rstrip("/") + "/predict"
    stages = [(float(r), float(s)) for r, s in (x.split(":") for x in a.stages.split(","))]
    total = sum(s for _, s in stages)
    recs: list = []
    tasks: set = set()
    wall_start = time.time()
    async with make_client(a.keepalive, a.max_outstanding) as client:

        async def one(body: bytes) -> None:
            t0 = time.perf_counter()
            status, net_ms, queue_ms = -1, None, None
            try:
                r = await client.post(url, content=body, headers={"content-type": "application/octet-stream"})
                status = r.status_code
                if status == 200:
                    tm = r.json()["timing"]
                    net_ms, queue_ms = tm["net_ms"], tm["queue_ms"]
            except httpx.HTTPError as e:
                status = f"error:{type(e).__name__}"
            t1 = time.perf_counter()
            recs.append({"t_start": t0, "t_end": t1, "latency_ms": (t1 - t0) * 1e3, "status": status, "net_ms": net_ms, "queue_ms": queue_ms})

        t0 = time.perf_counter()
        nxt, i = t0, 0
        for rate, dur in stages:
            end = nxt + dur
            while nxt < end:
                await asyncio.sleep(max(0.0, nxt - time.perf_counter()))
                if len(tasks) >= a.max_outstanding:  # client-side cap; counted as a failure
                    recs.append({"t_start": nxt, "t_end": nxt, "latency_ms": 0.0, "status": "client_dropped", "net_ms": None, "queue_ms": None})
                else:
                    task = asyncio.create_task(one(scans[i % len(scans)]))
                    tasks.add(task)
                    task.add_done_callback(tasks.discard)
                i += 1
                nxt += 1.0 / rate
        if tasks:
            await asyncio.gather(*tasks)
    bounds = np.cumsum([0] + [s for _, s in stages])
    win = a.window
    windows = []
    for w0 in np.arange(0, total, win):
        rs = [r for r in recs if w0 <= r["t_start"] - t0 < w0 + win]  # by send time
        k = min(int(np.searchsorted(bounds, w0, side="right")) - 1, len(stages) - 1)
        windows.append(
            {"t_s": int(w0 + win), "wall_clock": time.strftime("%H:%M:%S", time.localtime(wall_start + w0 + win)), "load": stages[k][0], **summarize(rs, win)}
        )
        print(json.dumps(windows[-1]), flush=True)
    return {
        "mode": "rate",
        "url": a.url,
        "keepalive": a.keepalive,
        "stages": stages,
        "data": meta,
        "start_wall_clock": time.strftime("%H:%M:%S", time.localtime(wall_start)),
        "windows": windows,
    }


def to_markdown(res: dict) -> str:
    lines = [
        f"Data: {res['data']['source']}; median {res['data']['points_median']} points ({res['data']['bytes_median'] / 1e3:.0f} kB) per request.",
        f"Keep-alive: {res['keepalive']}.",
        "",
    ]
    if res["mode"] == "sweep":
        lines += [
            "| Concurrency | Requests OK | Errors | Throughput (req/s) | p50 (ms) | p95 (ms) | p99 (ms) | Server net p50 (ms) | Server queue p50 (ms) |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for s in res["levels"]:
            err = sum(s["errors"].values())
            lines.append(
                f"| {s['concurrency']} | {s['ok']} | {err} | {s['throughput_rps']} | {s['p50_ms']} | {s['p95_ms']} | {s['p99_ms']} | {s['server_net_p50_ms']} | {s['server_queue_p50_ms']} |"
            )
    else:
        load = "Workers (closed loop)" if res["mode"] == "profile" else "Offered rate (req/s)"
        lines += [
            f"| t (s) | Clock | {load} | OK | Errors | Completed (req/s) | p50 (ms) | p95 (ms) |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for w in res["windows"]:
            err = ", ".join(f"{k}: {v}" for k, v in w["errors"].items()) or "0"
            lines.append(f"| {w['t_s']} | {w['wall_clock']} | {w['load']} | {w['ok']} | {err} | {w['throughput_rps']} | {w['p50_ms']} | {w['p95_ms']} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["sweep", "profile", "rate"])
    ap.add_argument("--url", default="http://127.0.0.1:30080")
    ap.add_argument("-c", "--concurrency", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--duration", type=float, default=45.0, help="seconds per concurrency level (sweep)")
    ap.add_argument("--warmup", type=float, default=5.0, help="seconds of unmeasured load before each level (sweep)")
    ap.add_argument("--stages", default="1:60,8:300,1:180", help="concurrency:seconds,... (profile) or req_per_s:seconds,... (rate)")
    ap.add_argument("--max-outstanding", type=int, default=64, help="cap on in-flight requests (rate)")
    ap.add_argument("--window", type=float, default=15.0, help="reporting window in seconds (profile)")
    ap.add_argument("--frames", type=int, default=40)
    ap.add_argument("--split", default="test")
    ap.add_argument("--no-fov-crop", action="store_true")
    ap.add_argument("--synthetic", action="store_true", help="synthetic scans; no KITTI data needed")
    ap.add_argument("--keepalive", action="store_true")
    ap.add_argument("--out", default=None, help="write <out>.json and <out>.md")
    a = ap.parse_args()
    res = asyncio.run({"sweep": run_sweep, "profile": run_profile, "rate": run_rate}[a.mode](a))
    if a.out:
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.with_suffix(".json").write_text(json.dumps(res, indent=1))
        out.with_suffix(".md").write_text(to_markdown(res))
        print(f"wrote {out.with_suffix('.json').name} and {out.with_suffix('.md').name}")


if __name__ == "__main__":
    main()
