"""FastAPI inference service for the PointPillars ONNX detector.

Endpoints
    GET  /healthz   liveness: the process and its event loop answer (fails only if the model load failed)
    GET  /readyz    readiness: 200 once the ONNX session is built and warmed up, 503 before
    POST /predict   LiDAR scan -> 3D boxes. Body is either
                      * application/octet-stream: little-endian float32, N x 4 (x, y, z, intensity), LiDAR frame
                      * application/json: {"points": [[x, y, z, intensity], ...]}
                    Optional query parameter ``score_thr`` (0..1) overrides the default threshold.
    GET  /metrics   Prometheus text format
    GET  /info      model hash, providers, settings

The model is loaded in a background thread so /healthz answers immediately and
/readyz flips to 200 only after load + warm-up. Inference runs in a worker
thread; a semaphore bounds concurrent inferences and a bounded wait queue
returns 503 + Retry-After instead of letting latency grow without limit.

There is no cross-request batching: the exported graph processes one scan (the
pillar coordinates carry no batch index), and on CPU ONNX Runtime already
parallelises one scan over its intra-op threads.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import JSONResponse
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    GCCollector,
    Histogram,
    PlatformCollector,
    ProcessCollector,
    generate_latest,
)
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from avp.pointpillars_cfg import PointPillarsConfig

from .model import Detector, synthetic_scan
from .settings import Settings

log = logging.getLogger("avp.serving")

POINT_DIMS = 4
HTTP_METHODS = frozenset({"GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"})
LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0)


# ---------------------------------------------------------------- schemas
class PointsIn(BaseModel):
    points: list[list[float]] = Field(..., description="N x 4 rows of x, y, z, intensity in the LiDAR frame (metres)")


class Box3D(BaseModel):
    x: float
    y: float
    z: float = Field(..., description="box bottom (mmdet3d LiDAR convention)")
    dx: float = Field(..., description="length")
    dy: float = Field(..., description="width")
    dz: float = Field(..., description="height")
    yaw: float


class Detection(BaseModel):
    label: str
    score: float
    box: Box3D


class Timing(BaseModel):
    queue_ms: float
    pre_ms: float
    net_ms: float
    post_ms: float
    total_ms: float


class PredictOut(BaseModel):
    model_version: str
    num_points: int
    num_pillars: int
    detections: list[Detection]
    timing: Timing


# ---------------------------------------------------------------- metrics
class Metrics:
    def __init__(self) -> None:
        self.registry = r = CollectorRegistry()
        ProcessCollector(registry=r)
        PlatformCollector(registry=r)
        GCCollector(registry=r)
        self.requests = Counter("avp_http_requests_total", "HTTP requests", ["path", "method", "status"], registry=r)
        self.latency = Histogram("avp_http_request_duration_seconds", "HTTP request latency", ["path"], buckets=LATENCY_BUCKETS, registry=r)
        self.stage = Histogram("avp_inference_stage_seconds", "Time per inference stage", ["stage"], buckets=LATENCY_BUCKETS, registry=r)
        self.queue_wait = Histogram("avp_queue_wait_seconds", "Time a request waited for an inference slot", buckets=LATENCY_BUCKETS, registry=r)
        self.inflight = Gauge("avp_inflight_requests", "Predict requests being processed or waiting", registry=r)
        self.rejected = Counter("avp_rejected_total", "Predict requests rejected", ["reason"], registry=r)
        self.ready = Gauge("avp_model_ready", "1 once the model is loaded and warmed up", registry=r)
        self.load_seconds = Gauge("avp_model_load_seconds", "Model load + warm-up time", registry=r)
        self.points = Histogram("avp_points_per_request", "Points per scan", buckets=(1e3, 1e4, 2e4, 5e4, 1e5, 1.5e5, 2e5, 3e5), registry=r)
        self.pillars = Histogram("avp_pillars_per_request", "Non-empty pillars per scan", buckets=(100, 1e3, 2e3, 4e3, 6e3, 8e3, 1.2e4, 2e4, 4e4), registry=r)
        self.detections = Histogram("avp_detections_per_request", "Boxes returned per scan", buckets=(0, 1, 2, 5, 10, 20, 50), registry=r)


# ---------------------------------------------------------------- service state
class State:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.detector: Detector | None = None
        self.load_error: str | None = None
        self.ready = threading.Event()
        self.sem: asyncio.Semaphore | None = None
        self.waiting = 0

    def release_slot(self, job: asyncio.Future) -> None:
        self.sem.release()
        if not job.cancelled():
            job.exception()  # mark it retrieved; the awaiting request (if any) re-raises it

    def load(self, metrics: Metrics) -> None:
        s = self.settings
        t0 = time.perf_counter()
        try:
            det = Detector(s.model_path, device=s.device, threads=s.ort_threads, cfg=PointPillarsConfig(score_thr=s.score_thr))
            # ~5k pillars, the size of a camera-FOV-cropped KITTI scan. ORT's CPU arena keeps the
            # peak, so warming up with a larger scan would only raise the idle memory.
            warm = synthetic_scan(5000)
            for _ in range(max(0, s.warmup_runs)):
                det.predict(warm)
        except Exception as e:  # any load failure keeps the pod un-ready and fails liveness
            self.load_error = f"{type(e).__name__}: {e}"
            log.error("model load failed: %s", self.load_error)
            return
        self.detector = det
        dt = time.perf_counter() - t0
        metrics.load_seconds.set(dt)
        metrics.ready.set(1)
        self.ready.set()
        log.info("model %s loaded with %s in %.2f s (C++ kernels: %s)", det.version, det.providers, dt, det.cpp_kernels)


def _parse_points(body: bytes, content_type: str, max_points: int) -> np.ndarray:
    ctype = content_type.split(";")[0].strip().lower()
    if ctype == "application/octet-stream":
        if len(body) == 0 or len(body) % (4 * POINT_DIMS) != 0:
            raise HTTPException(422, f"octet-stream body must be N x {POINT_DIMS} float32 values (a multiple of {4 * POINT_DIMS} bytes), got {len(body)} bytes")
        pts = np.frombuffer(body, dtype="<f4").reshape(-1, POINT_DIMS)
    elif ctype == "application/json":
        try:
            req = PointsIn.model_validate_json(body)
        except ValueError as e:
            raise HTTPException(422, f"invalid JSON body: {e}") from None
        if any(len(row) != POINT_DIMS for row in req.points):  # ragged rows would make np.asarray raise (500)
            raise HTTPException(422, f"every point must have {POINT_DIMS} values (x, y, z, intensity)")
        with np.errstate(over="ignore"):  # values beyond float32 become inf and are rejected below
            pts = np.asarray(req.points, dtype=np.float32)
        if pts.ndim != 2 or pts.shape[1] != POINT_DIMS or len(pts) == 0:
            raise HTTPException(422, f"points must be a non-empty N x {POINT_DIMS} array, got shape {list(pts.shape)}")
    else:
        raise HTTPException(415, "use Content-Type application/octet-stream (float32 N x 4) or application/json")
    if len(pts) > max_points:
        raise HTTPException(413, f"{len(pts)} points exceed the limit of {max_points}")
    if not np.isfinite(pts).all():
        raise HTTPException(422, "points contain NaN or Inf")
    return pts


async def _read_body(request: Request, limit: int) -> bytes:
    """Read the request body, refusing it with 413 as soon as it exceeds ``limit`` bytes."""
    declared = request.headers.get("content-length")
    if declared is not None and declared.isdigit() and int(declared) > limit:
        raise HTTPException(413, f"body of {declared} bytes exceeds the limit of {limit}")
    chunks, size = [], 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > limit:
            raise HTTPException(413, f"body exceeds the limit of {limit} bytes")
        chunks.append(chunk)
    return b"".join(chunks)


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    logging.basicConfig(level=settings.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    metrics = Metrics()
    state = State(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        state.sem = asyncio.Semaphore(max(1, settings.max_concurrency))
        loader = threading.Thread(target=state.load, args=(metrics,), name="model-loader", daemon=True)
        loader.start()
        yield
        log.info("shutting down")

    app = FastAPI(title="avp PointPillars inference", version="0.1.0", lifespan=lifespan)
    app.state.svc = state
    app.state.metrics = metrics

    @app.middleware("http")
    async def record(request: Request, call_next):
        t0 = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            route = request.scope.get("route")
            path = route.path if route is not None else "unmatched"
            if path != "/metrics":
                # the method comes from the client: bound it so the label set stays finite
                method = request.method if request.method in HTTP_METHODS else "other"
                metrics.requests.labels(path, method, str(status)).inc()
                metrics.latency.labels(path).observe(time.perf_counter() - t0)

    @app.get("/healthz")
    async def healthz():
        if state.load_error:
            return JSONResponse({"status": "error", "error": state.load_error}, status_code=503)
        return {"status": "ok"}

    @app.get("/readyz")
    async def readyz():
        if state.ready.is_set():
            return {"status": "ready", "model_version": state.detector.version}
        body = {"status": "loading" if state.load_error is None else "failed"}
        if state.load_error:
            body["error"] = state.load_error
        return JSONResponse(body, status_code=503)

    @app.get("/info")
    async def info():
        det = state.detector
        return {
            "ready": state.ready.is_set(),
            "model_path": settings.model_path,
            "model_sha256": det.model_sha256 if det else None,
            "providers": det.providers if det else None,
            "cpp_kernels": det.cpp_kernels if det else None,
            "class_names": list(det.cfg.class_names) if det else None,
            "settings": {k: v for k, v in settings.__dict__.items() if k != "model_path"},
        }

    @app.get("/metrics")
    async def prometheus():
        return Response(generate_latest(metrics.registry), media_type=CONTENT_TYPE_LATEST)

    @app.post("/predict", response_model=PredictOut)
    async def predict(request: Request, score_thr: float | None = Query(None, ge=0.0, le=1.0)):
        t_start = time.perf_counter()
        if not state.ready.is_set():
            metrics.rejected.labels("not_ready").inc()
            raise HTTPException(503, "model not ready", headers={"Retry-After": "2"})
        body = await _read_body(request, settings.max_body_bytes)
        # parsing a large JSON body takes long enough to stall the event loop (and the probes)
        pts = await run_in_threadpool(_parse_points, body, request.headers.get("content-type", ""), settings.max_points)
        del body
        # shed load only when the slot is taken and the wait queue is full; no await between
        # this check and the increment below, so it is race-free on the event loop
        if state.sem.locked() and state.waiting >= settings.max_queue:
            metrics.rejected.labels("queue_full").inc()
            raise HTTPException(503, "server busy", headers={"Retry-After": "1"})
        metrics.inflight.inc()
        try:
            t_q = time.perf_counter()
            state.waiting += 1
            try:
                await state.sem.acquire()
            finally:  # also runs if the client disconnects while waiting
                state.waiting -= 1
            queue_s = time.perf_counter() - t_q
            # The slot is released when the inference thread finishes, not when this coroutine
            # ends: if the request is cancelled mid-inference the thread keeps running, and
            # releasing early would let more than max_concurrency inferences run at once.
            job = asyncio.ensure_future(run_in_threadpool(state.detector.predict, pts, score_thr))
            job.add_done_callback(state.release_slot)
            det, tm = await asyncio.shield(job)
        finally:
            metrics.inflight.dec()
        metrics.queue_wait.observe(queue_s)
        for k in ("pre", "net", "post"):
            metrics.stage.labels(k).observe(tm[f"{k}_ms"] / 1e3)
        metrics.points.observe(len(pts))
        metrics.pillars.observe(tm["pillars"])
        metrics.detections.observe(len(det))
        names = det.class_names
        out = [
            Detection(
                label=names[int(lab)],
                score=float(s),
                box=Box3D(**dict(zip(("x", "y", "z", "dx", "dy", "dz", "yaw"), map(float, b), strict=True))),
            )
            for b, s, lab in zip(det.boxes, det.scores, det.labels, strict=True)
        ]
        timing = Timing(queue_ms=queue_s * 1e3, pre_ms=tm["pre_ms"], net_ms=tm["net_ms"], post_ms=tm["post_ms"], total_ms=(time.perf_counter() - t_start) * 1e3)
        return PredictOut(model_version=state.detector.version, num_points=len(pts), num_pillars=tm["pillars"], detections=out, timing=timing)

    return app


app = create_app()
