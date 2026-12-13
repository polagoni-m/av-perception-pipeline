"""Metric tests against small hand-computed cases."""

import numpy as np
import pytest

from avp.eval.kitti_ap import EvalDet, EvalGT, _statistics, _statistics_reference, _thresholds, average_precision, evaluate


def cars(n, y0=0.0):
    b = np.zeros((n, 7))
    b[:, 0] = 20.0
    b[:, 1] = y0 + 6.0 * np.arange(n)  # far apart: no cross-overlap
    b[:, 2] = -1.7
    b[:, 3:6] = [4.0, 1.7, 1.5]
    return b


def gt(boxes, height=60.0, occ=0, trunc=0.0, names=None):
    n = len(boxes)
    return EvalGT(boxes, np.array(names or ["Car"] * n, dtype=object), np.full(n, height), np.full(n, occ), np.full(n, trunc))


def det(boxes, scores, names=None, height=60.0):
    n = len(boxes)
    return EvalDet(boxes, np.array(names or ["Car"] * n, dtype=object), np.asarray(scores, float), np.full(n, height))


def test_perfect_detector_is_100():
    g = cars(80)
    d = det(g.copy(), np.linspace(0.99, 0.2, 80))
    r = average_precision([gt(g)], [d], "Car", "3d", 0.7, 1)
    assert r["num_gt"] == 80
    assert r["ap"] == pytest.approx(100.0)


def test_high_scoring_false_positives_hand_computed():
    # 80 TPs + 20 FPs that all outscore the TPs. At every sampled threshold all 20 FPs are
    # counted, precision = k / (k + 20) increases with k, so the interpolated precision is
    # 80 / 100 at every recall position -> AP|R40 = 80.
    g = cars(80)
    fp = cars(20, y0=-500.0)
    boxes = np.vstack([g, fp])
    scores = np.r_[np.linspace(0.8, 0.2, 80), np.linspace(0.99, 0.9, 20)]
    r = average_precision([gt(g)], [det(boxes, scores)], "Car", "bev", 0.7, 1)
    assert r["ap"] == pytest.approx(80.0)


def test_threshold_sampling_matches_devkit_rule():
    # 80 GT, scores of 80 TPs: devkit keeps i = 0, 1, 3, 5, ..., 79 -> 41 thresholds
    s = np.linspace(1, 0.01, 80)
    t = _thresholds(s, 80)
    assert len(t) == 41
    assert t[0] == s[0] and t[1] == s[1] and t[2] == s[3] and t[-1] == s[-1]


def test_iou_threshold_and_shift():
    g = cars(80)
    shifted = g.copy()
    shifted[:, 0] += 1.0  # 3 m overlap of 4 m length: IoU = 3/5 = 0.6
    r07 = average_precision([gt(g)], [det(shifted, np.linspace(0.9, 0.1, 80))], "Car", "3d", 0.7, 1)
    r05 = average_precision([gt(g)], [det(shifted, np.linspace(0.9, 0.1, 80))], "Car", "3d", 0.5, 1)
    assert r07["ap"] == pytest.approx(0.0)
    assert r05["ap"] == pytest.approx(100.0)


def test_difficulty_ignores():
    g = cars(80)
    small = cars(1, y0=-300.0)
    boxes = np.vstack([g, small])
    G = EvalGT(boxes, np.array(["Car"] * 81, dtype=object), np.r_[np.full(80, 60.0), 20.0], np.zeros(81), np.zeros(81))
    # a detection on the too-small (ignored) object must be neither TP nor FP
    d = det(np.vstack([g, small]), np.r_[np.linspace(0.9, 0.2, 80), 0.95])
    d.height2d[-1] = 60.0
    r = average_precision([G], [d], "Car", "3d", 0.7, 1)
    assert r["num_gt"] == 80
    assert r["ap"] == pytest.approx(100.0)
    # Van next to the Car class is ignored as well
    Gv = gt(np.vstack([g, small]), names=["Car"] * 80 + ["Van"])
    assert average_precision([Gv], [d], "Car", "3d", 0.7, 1)["ap"] == pytest.approx(100.0)
    # occluded (2) objects count only for "hard"
    Go = gt(g, occ=2)
    assert average_precision([Go], [det(g, np.linspace(0.9, 0.2, 80))], "Car", "3d", 0.7, 1)["num_gt"] == 0
    assert average_precision([Go], [det(g, np.linspace(0.9, 0.2, 80))], "Car", "3d", 0.7, 2)["ap"] == pytest.approx(100.0)


def test_vectorised_statistics_match_reference():
    rng = np.random.default_rng(0)
    for _ in range(200):
        n, m = rng.integers(0, 8), rng.integers(0, 10)
        ov = rng.uniform(0, 1, (n, m)) * (rng.uniform(size=(n, m)) > 0.5)
        sc = rng.uniform(size=m)
        ig = rng.choice([-1, 0, 1], size=n)
        idt = rng.choice([-1, 0, 1], size=m)
        for fp in (False, True):
            t = float(rng.uniform(0, 0.5))
            a = _statistics(ov, sc, ig, idt, 0.5, thresh=t, compute_fp=fp)
            b = _statistics_reference(ov, sc, ig, idt, 0.5, thresh=t, compute_fp=fp)
            assert a[:3] == b[:3]
            np.testing.assert_allclose(a[3], b[3])


def test_evaluate_rows():
    g = cars(80)
    rows = evaluate([gt(g)], [det(g, np.linspace(0.9, 0.2, 80))], specs=(("Car", 0.7), ("Pedestrian", 0.5)))
    assert len(rows) == 2 * 2 * 3
    car = [r for r in rows if r["class"] == "Car"]
    assert all(r["ap"] == pytest.approx(100.0) for r in car)
    assert all(np.isnan(r["ap"]) for r in rows if r["class"] == "Pedestrian")
