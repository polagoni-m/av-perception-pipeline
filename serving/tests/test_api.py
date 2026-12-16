"""API tests for the inference service.

Tests marked ``model`` need an exported PointPillars ONNX file at
``$AVP_MODEL_PATH`` (default ``/models/pointpillars.onnx``, where the image puts
it). CI exports a randomly initialised network; locally the pretrained export
is used. The remaining tests replace the model with a stub.
"""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

import serving.app as app_mod
from avp.postprocess import Detections3D
from serving.app import create_app
from serving.model import Detector, synthetic_scan
from serving.settings import Settings

MODEL = os.environ.get("AVP_MODEL_PATH", "/models/pointpillars.onnx")
needs_model = pytest.mark.skipif(not Path(MODEL).is_file(), reason=f"no ONNX model at {MODEL}")
CLASSES = {"Pedestrian", "Cyclist", "Car"}


def wait_ready(client: TestClient, timeout: float = 120.0) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        r = client.get("/readyz")
        if r.status_code == 200:
            return
        assert r.json()["status"] == "loading", r.json()
        time.sleep(0.1)
    raise TimeoutError("service did not become ready")


def as_bytes(points: np.ndarray) -> bytes:
    return np.ascontiguousarray(points, dtype="<f4").tobytes()


def post_bin(client: TestClient, points: np.ndarray, **params):
    return client.post("/predict", content=as_bytes(points), headers={"content-type": "application/octet-stream"}, params=params)


@pytest.fixture(scope="module")
def client():
    app = create_app(Settings(model_path=MODEL, ort_threads=2, max_points=200_000, warmup_runs=1))
    with TestClient(app) as c:
        wait_ready(c)
        yield c


@pytest.fixture(scope="module")
def scan() -> np.ndarray:
    return synthetic_scan(15000, seed=3)


# ------------------------------------------------------------------ with the real model
@needs_model
def test_health_ready_and_info(client):
    assert client.get("/healthz").json() == {"status": "ok"}
    r = client.get("/readyz")
    assert r.status_code == 200 and len(r.json()["model_version"]) == 12
    info = client.get("/info").json()
    assert info["ready"] and info["providers"][-1] == "CPUExecutionProvider"
    assert set(info["class_names"]) == CLASSES


@needs_model
def test_predict_binary_schema(client, scan):
    r = post_bin(client, scan)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["num_points"] == len(scan)
    assert body["num_pillars"] > 0
    for d in body["detections"]:
        assert d["label"] in CLASSES
        assert 0.1 < d["score"] <= 1.0
        assert set(d["box"]) == {"x", "y", "z", "dx", "dy", "dz", "yaw"}
    t = body["timing"]
    assert t["total_ms"] >= t["net_ms"] > 0


@needs_model
def test_predict_matches_direct_detector(client, scan):
    """The HTTP path returns exactly what the in-process detector returns."""
    det, _ = Detector(MODEL, threads=1).predict(scan)
    body = post_bin(client, scan).json()
    got = np.array([[d["box"][k] for k in ("x", "y", "z", "dx", "dy", "dz", "yaw")] for d in body["detections"]]).reshape(-1, 7)
    assert len(got) == len(det)
    np.testing.assert_allclose(got, det.boxes, atol=1e-4)
    np.testing.assert_allclose([d["score"] for d in body["detections"]], det.scores, atol=1e-5)


@needs_model
def test_json_and_binary_agree(client, scan):
    small = scan[:3000]
    a = post_bin(client, small).json()
    b = client.post("/predict", json={"points": small.tolist()}).json()
    assert a["detections"] == b["detections"]


@needs_model
def test_score_threshold_param(client, scan):
    lo = post_bin(client, scan).json()["detections"]
    hi = post_bin(client, scan, score_thr=0.5).json()["detections"]
    assert all(d["score"] > 0.5 for d in hi)
    assert len(hi) <= len(lo)
    assert post_bin(client, scan, score_thr=1.5).status_code == 422


@needs_model
def test_points_outside_range_give_no_boxes(client):
    pts = np.array([[-10.0, 0.0, 0.0, 0.5], [100.0, 0.0, 0.0, 0.5]], np.float32)
    body = post_bin(client, pts).json()
    assert body["num_pillars"] == 0 and body["detections"] == []


@needs_model
@pytest.mark.parametrize(
    ("content", "ctype", "status"),
    [
        (b"", "application/octet-stream", 422),
        (b"\x00" * 15, "application/octet-stream", 422),
        (np.array([[1, 2, 3, np.nan]], np.float32).tobytes(), "application/octet-stream", 422),
        (b'{"points": [[1, 2, 3]]}', "application/json", 422),
        (b'{"points": []}', "application/json", 422),
        (b'{"points": [[1, 2, 3, 4], [1, 2]]}', "application/json", 422),
        (b'{"points": [[1e39, 2, 3, 4]]}', "application/json", 422),
        (b"{not json", "application/json", 422),
        (b"1,2,3,4", "text/csv", 415),
    ],
)
def test_request_validation(client, content, ctype, status):
    r = client.post("/predict", content=content, headers={"content-type": ctype})
    assert r.status_code == status, r.text


@needs_model
def test_too_many_points(client):
    pts = np.zeros((200_001, 4), np.float32)
    assert post_bin(client, pts).status_code == 413


@needs_model
def test_metrics_exposed(client, scan):
    post_bin(client, scan)
    text = client.get("/metrics").text
    assert "avp_model_ready 1.0" in text
    assert 'avp_http_requests_total{method="POST",path="/predict",status="200"}' in text
    assert 'avp_inference_stage_seconds_count{stage="net"}' in text
    assert "process_resident_memory_bytes" in text


@needs_model
def test_concurrent_requests(client, scan):
    results = []

    def call():
        results.append(post_bin(client, scan[:5000]).status_code)

    threads = [threading.Thread(target=call) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert results == [200] * 6


# ------------------------------------------------------------------ without a model
def test_missing_model_fails_health_and_readiness():
    app = create_app(Settings(model_path="/nonexistent/model.onnx"))
    with TestClient(app) as c:
        for _ in range(100):
            if c.get("/readyz").json()["status"] == "failed":
                break
            time.sleep(0.05)
        r = c.get("/readyz")
        assert r.status_code == 503 and "FileNotFoundError" in r.json()["error"]
        assert c.get("/healthz").status_code == 503
        assert post_bin(c, synthetic_scan(100)).status_code == 503


class _BlockingDetector:
    """Stands in for Detector: blocks in __init__ until released."""

    release = threading.Event()

    def __init__(self, *a, **k):
        self.release.wait(10)
        self.version = "stub00000000"
        self.providers = ["CPUExecutionProvider"]
        self.cpp_kernels = True

    def predict(self, points, score_thr=None):
        raise AssertionError("not reached")


def test_not_ready_while_loading(monkeypatch):
    monkeypatch.setattr(app_mod, "Detector", _BlockingDetector)
    _BlockingDetector.release.clear()
    app = create_app(Settings(model_path="unused", warmup_runs=0))
    with TestClient(app) as c:
        assert c.get("/healthz").status_code == 200  # alive while loading
        r = c.get("/readyz")
        assert r.status_code == 503 and r.json()["status"] == "loading"
        r = post_bin(c, synthetic_scan(100))
        assert r.status_code == 503 and r.headers["retry-after"] == "2"
        _BlockingDetector.release.set()
        wait_ready(c, timeout=10)
        assert "avp_model_ready 1.0" in c.get("/metrics").text


class _SlowDetector(_BlockingDetector):
    """Loads at once; predict() blocks until ``go`` is set."""

    go = threading.Event()

    def __init__(self, *a, **k):
        self.version = "stub00000000"
        self.providers = ["CPUExecutionProvider"]
        self.cpp_kernels = True

    def predict(self, points, score_thr=None):
        self.go.wait(10)
        return Detections3D.empty(("Pedestrian", "Cyclist", "Car")), {"pre_ms": 0.0, "net_ms": 0.0, "post_ms": 0.0, "pillars": 0}


def test_queue_full_rejects(monkeypatch):
    """With the slot busy and no queue room, a request gets 503; an idle server accepts."""
    monkeypatch.setattr(app_mod, "Detector", _SlowDetector)
    _SlowDetector.go.set()
    app = create_app(Settings(model_path="unused", warmup_runs=0, max_queue=0))
    with TestClient(app) as c:
        wait_ready(c, timeout=10)
        assert post_bin(c, synthetic_scan(100)).status_code == 200  # idle: the slot is free
        _SlowDetector.go.clear()
        first = []
        t = threading.Thread(target=lambda: first.append(post_bin(c, synthetic_scan(100)).status_code))
        t.start()
        for _ in range(200):  # wait until the first request holds the slot
            if "avp_inflight_requests 1.0" in c.get("/metrics").text:
                break
            time.sleep(0.02)
        r = post_bin(c, synthetic_scan(100))
        assert r.status_code == 503 and r.headers["retry-after"] == "1"
        _SlowDetector.go.set()
        t.join(10)
        assert first == [200]
        assert 'avp_rejected_total{reason="queue_full"} 1.0' in c.get("/metrics").text


def test_body_size_limit(monkeypatch):
    monkeypatch.setattr(app_mod, "Detector", _SlowDetector)
    _SlowDetector.go.set()
    app = create_app(Settings(model_path="unused", warmup_runs=0, max_body_bytes=1600))
    with TestClient(app) as c:
        wait_ready(c, timeout=10)
        assert post_bin(c, synthetic_scan(100)).status_code == 200  # exactly 1600 bytes
        assert post_bin(c, synthetic_scan(101)).status_code == 413


def test_metric_labels_bounded(monkeypatch):
    monkeypatch.setattr(app_mod, "Detector", _SlowDetector)
    app = create_app(Settings(model_path="unused", warmup_runs=0))
    with TestClient(app) as c:
        c.request("XYZZY", "/no-such-path")
        text = c.get("/metrics").text
        assert 'method="other",path="unmatched",status="404"' in text
        assert "XYZZY" not in text and "no-such-path" not in text
