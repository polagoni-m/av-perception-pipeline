"""CPU-only tests for the self-supervised pretraining study (augmentation, DINO loss, splits, 2D metric)."""

import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from avp.eval.kitti_ap import EvalDet, EvalGT, average_precision, evaluate  # noqa: E402
from avp.kitti_raw import FrameGT  # noqa: E402
from avp.ssl.augment import MultiCrop, MultiCropConfig, color_jitter, gaussian_blur, random_resized_crop, sample_crop_boxes  # noqa: E402
from avp.ssl.data import FrameRef, check_drive_disjoint, subsample, subsample_drives  # noqa: E402
from avp.ssl.det2d import TRAIN_CLASSES, Boxes2D, build_detector, frame_boxes2d, hflip_targets, pred_to_eval2d, training_targets  # noqa: E402
from avp.ssl.dino import DINOHead, DINOLoss, MultiCropWrapper, collapse_stats, cosine_schedule, ema_update, make_teacher  # noqa: E402

# ---------------------------------------------------------------- augmentation


def test_crop_boxes_inside_image_and_scale():
    g = torch.Generator().manual_seed(0)
    b = sample_crop_boxes(2000, 256, 848, scale=(0.25, 1.0), generator=g)
    assert (b[:, 0] >= 0).all() and (b[:, 1] >= 0).all()
    assert (b[:, 2] <= 848 + 1e-4).all() and (b[:, 3] <= 256 + 1e-4).all()
    area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) / 256**2
    assert area.min() > 0.2 and area.max() <= 1.0 + 1e-4  # relative to the largest square crop


def test_multicrop_shapes_dtype_and_determinism():
    imgs = torch.randint(0, 256, (3, 64, 200, 3), dtype=torch.uint8)
    mc = MultiCrop(MultiCropConfig(global_size=32, local_size=16, n_local=3))
    a = mc(imgs, generator=torch.Generator().manual_seed(1))
    b = mc(imgs, generator=torch.Generator().manual_seed(1))
    assert [tuple(v.shape) for v in a] == [(3, 3, 32, 32)] * 2 + [(3, 3, 16, 16)] * 3
    assert all(v.dtype == torch.float32 and torch.isfinite(v).all() for v in a)
    assert all(torch.equal(x, y) for x, y in zip(a, b))


def test_crop_of_constant_image_is_constant():
    x = torch.full((2, 3, 40, 120), 0.3)
    v = random_resized_crop(x, 24, (0.1, 1.0), generator=torch.Generator().manual_seed(0))
    assert torch.allclose(v, torch.full_like(v, 0.3), atol=1e-5)


def test_photometric_ops_keep_range_and_identity_when_off():
    x = torch.rand(4, 3, 20, 20)
    y = color_jitter(x, generator=torch.Generator().manual_seed(0))
    assert y.min() >= 0 and y.max() <= 1
    assert torch.equal(color_jitter(x, p=0.0), x)
    assert torch.equal(gaussian_blur(x, p=0.0), x)
    z = gaussian_blur(torch.full((2, 3, 20, 20), 0.5), p=1.0)
    assert torch.allclose(z, torch.full_like(z, 0.5), atol=1e-5)  # blur preserves a constant image


# ---------------------------------------------------------------- DINO


def test_dino_loss_uniform_teacher_equals_log_k():
    k = 16
    loss = DINOLoss(k, n_crops=4)
    s = torch.zeros(4 * 5, k)  # uniform student
    t = torch.zeros(2 * 5, k)
    assert math.isclose(float(loss(s, t, 0.04)), math.log(k), rel_tol=1e-5)


def test_dino_loss_lower_when_student_agrees():
    torch.manual_seed(0)
    k, b = 32, 8
    t = torch.randn(2 * b, k) * 3
    agree = DINOLoss(k, n_crops=2)(torch.cat([t[b:], t[:b]]) * 10, t, 0.04)  # each student view copies the other teacher view
    rand = DINOLoss(k, n_crops=2)(torch.randn(2 * b, k) * 10, t, 0.04)
    assert agree < rand


def test_dino_center_update():
    loss = DINOLoss(4, n_crops=2, center_momentum=0.9)
    t = torch.tensor([[1.0, 0, 0, 0], [3.0, 0, 0, 0]])
    loss(torch.zeros(4, 4), t, 0.1)
    assert torch.allclose(loss.center, torch.tensor([[0.2, 0, 0, 0]]))


def test_cosine_schedule_and_ema():
    s = cosine_schedule(1.0, 0.0, 100, warmup_steps=10)
    assert len(s) == 100 and s[0] == 0.0 and math.isclose(s[10], 1.0) and s[-1] < 0.01
    a, b = torch.nn.Linear(3, 3), torch.nn.Linear(3, 3)
    w0 = a.weight.detach().clone()
    ema_update(a, b, 0.9)
    assert torch.allclose(a.weight, 0.9 * w0 + 0.1 * b.weight)
    ema_update(a, b, 1.0)  # momentum 1 = frozen teacher
    assert torch.allclose(a.weight, 0.9 * w0 + 0.1 * b.weight)


def test_wrapper_head_and_teacher_on_cpu():
    bb = torch.nn.Sequential(torch.nn.Conv2d(3, 8, 3), torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten())
    student = MultiCropWrapper(bb, DINOHead(8, out_dim=64, hidden_dim=16, bottleneck_dim=8))
    teacher = make_teacher(student)
    crops = [torch.rand(2, 3, 16, 16)] * 2 + [torch.rand(2, 3, 8, 8)] * 3
    out = student(crops)
    assert out.shape == (10, 64)
    assert not any(p.requires_grad for p in teacher.parameters())
    st = collapse_stats(out, torch.zeros(1, 64), 0.04)
    assert 0 <= st["entropy"] <= st["log_k"] + 1e-6 and st["kl_marginal"] >= -1e-6


def test_collapse_stats_detects_one_prototype_collapse():
    t = torch.zeros(16, 8)
    t[:, 3] = 10.0  # every sample picks prototype 3
    st = collapse_stats(t, torch.zeros(1, 8), 0.04)
    assert st["entropy"] < 1e-3 and math.isclose(st["kl_marginal"], math.log(8), rel_tol=1e-3)


# ---------------------------------------------------------------- splits / leakage


def test_drive_disjoint_check():
    a = [FrameRef("d1", 0, "", True), FrameRef("d1", 2, "", True)]
    b = [FrameRef("d2", 0, "", True)]
    check_drive_disjoint(train=a, test=b)
    with pytest.raises(ValueError, match="leakage"):
        check_drive_disjoint(train=a, test=b + [FrameRef("d1", 4, "", False)])
    with pytest.raises(ValueError):
        check_drive_disjoint(pretrain=["d3", "d1"], test=a)


def test_config_splits_are_disjoint():
    from pathlib import Path

    import yaml

    cfg = yaml.safe_load(open(Path(__file__).resolve().parents[1] / "configs" / "ssl.yaml"))
    check_drive_disjoint(train=cfg["downstream"]["train"], test=cfg["downstream"]["test"], unlabeled=cfg["unlabeled_drives"])


def test_subsample_fraction_and_seed():
    idx = subsample(735, 0.1, seed=0)
    assert len(idx) == 74 and len(set(idx.tolist())) == 74 and np.all(np.diff(idx) > 0)
    assert len(subsample(735, 0.01, seed=0)) == 7
    assert len(subsample(10, 0.01, seed=0)) == 1
    assert not np.array_equal(subsample(735, 0.1, 0), subsample(735, 0.1, 1))
    with pytest.raises(ValueError):
        subsample(10, 0.0, 0)


def test_subsample_drives_takes_whole_drives():
    sizes = {f"d{i}": 100 for i in range(8)}
    chosen = subsample_drives(sizes, 0.25, seed=0)
    assert len(chosen) == 2 and set(chosen) <= set(sizes)
    assert subsample_drives(sizes, 1.0, seed=3) == sorted(sizes)


# ---------------------------------------------------------------- 2D labels and metric


def test_frame_boxes2d_projects_a_car_in_front(calib):
    gt = FrameGT(
        boxes=np.array([[15.0, 0.0, -1.0, 4.0, 1.8, 1.5, 0.0], [-10.0, 0.0, -1.0, 4.0, 1.8, 1.5, 0.0]]),
        names=np.array(["Car", "Car"], dtype=object),
        occlusion=np.array([0, 0]),
        trunc_state=np.array([0, 99]),  # second box is behind the camera
        track_ids=np.array([0, 1]),
    )
    b = frame_boxes2d(gt, calib)
    assert len(b.boxes) == 1
    x1, y1, x2, y2 = b.boxes[0]
    assert x1 < 600 < x2 and y1 < 180 < y2  # straight ahead -> around the principal point
    boxes, labels = training_targets(b, 0.5, 0.5)
    assert labels.tolist() == [TRAIN_CLASSES.index("Car") + 1]
    assert np.allclose(boxes[0], b.boxes[0] * 0.5)


def test_training_targets_drop_unknown_and_occluded():
    b = Boxes2D(
        boxes=np.array([[0, 0, 50, 60], [0, 0, 50, 60], [0, 0, 50, 60], [0, 0, 50, 5]], dtype=float),
        names=np.array(["Pedestrian", "Tram", "Car", "Car"], dtype=object),
        occlusion=np.array([1, 0, 2, 0]),
        truncation=np.zeros(4),
    )
    _, labels = training_targets(b, 1.0, 1.0)
    assert labels.tolist() == [TRAIN_CLASSES.index("Pedestrian") + 1]


def test_hflip_targets():
    b = torch.tensor([[10.0, 5.0, 30.0, 25.0]])
    assert hflip_targets(b, 100).tolist() == [[70.0, 5.0, 90.0, 25.0]]
    assert torch.equal(hflip_targets(hflip_targets(b, 100), 100), b)


def _gt(boxes, names):
    n = len(boxes)
    return EvalGT(
        np.array(boxes, float).reshape(-1, 4), np.array(names, dtype=object), np.array([b[3] - b[1] for b in boxes], float), np.zeros(n, np.int64), np.zeros(n)
    )


def test_ap2d_perfect_and_empty():
    # AP|R40 needs enough ground truth for fine recall steps, so use 50 frames with one car each
    gts = [_gt([[100 + i, 100, 200 + i, 180]], ["Car"]) for i in range(50)]
    perfect = [pred_to_eval2d(np.array(g.boxes) * 0.5, np.array([0.5 + 0.01 * i]), np.ones(1, int), 0.5, 0.5) for i, g in enumerate(gts)]
    r = average_precision(gts, perfect, "Car", "2d", 0.7, 1)
    assert r["num_gt"] == 50 and math.isclose(r["ap"], 100.0)
    none = [EvalDet(np.zeros((0, 4)), np.array([], dtype=object), np.zeros(0), np.zeros(0)) for _ in gts]
    assert average_precision(gts, none, "Car", "2d", 0.7, 1)["ap"] == 0.0


def test_ap2d_iou_threshold_and_van_ignored():
    gts = [_gt([[100, 100, 200, 180], [300, 100, 400, 180]], ["Car", "Van"]) for _ in range(50)]
    boxes = np.array([[120, 100, 220, 180.0], [300, 100, 400, 180]])
    dts = [EvalDet(boxes, np.array(["Car", "Car"], dtype=object), np.array([0.5 + 0.01 * i, 0.4]), np.array([80.0, 80.0])) for i in range(50)]
    res = evaluate(gts, dts, specs=(("Car", 0.7), ("Car", 0.5)), metrics=("2d",))
    rows = {r["iou"]: r["ap"] for r in res if r["difficulty"] == "moderate"}
    # IoU of the shifted box is 80/120 = 0.667: a hit at 0.5, a miss at 0.7.
    # The "Car" box on the Van is ignored (neighbour class), not counted as a false positive.
    assert math.isclose(rows[0.5], 100.0) and rows[0.7] == 0.0


def test_detector_builds_and_runs_on_cpu():
    m = build_detector("random")
    m.eval()
    with torch.no_grad():
        out = m([torch.rand(3, 64, 200)])
    assert set(out[0]) == {"boxes", "scores", "labels"}
    m.train()
    losses = m([torch.rand(3, 64, 200)], [{"boxes": torch.tensor([[10.0, 10.0, 60.0, 50.0]]), "labels": torch.tensor([1])}])
    assert set(losses) == {"classification", "bbox_regression", "bbox_ctrness"}
    with pytest.raises(RuntimeError, match="mismatch"):
        build_detector("ssl", ssl_state={"not_a_key": torch.zeros(1)})


# ---------------------------------------------------------------- SimCLR


def test_nt_xent_low_for_matching_pairs_and_high_for_random():
    from avp.ssl.simclr import contrastive_stats, nt_xent

    torch.manual_seed(0)
    z = torch.randn(16, 32)
    good = nt_xent(z, z + 0.01 * torch.randn_like(z), temperature=0.1)
    bad = nt_xent(z, torch.randn(16, 32), temperature=0.1)
    assert good < 0.5 < bad
    st = contrastive_stats(z, z)
    assert st["pos_top1"] == 1.0 and abs(st["neg_cos"]) < 0.3


def test_nt_xent_constant_embeddings_give_log_2n_minus_1():
    from avp.ssl.simclr import contrastive_stats, nt_xent

    z = torch.ones(8, 4)  # complete collapse: every pair looks alike, loss = log(2N - 1)
    assert math.isclose(float(nt_xent(z, z, 0.5)), math.log(15), rel_tol=1e-5)
    assert math.isclose(contrastive_stats(z, z)["neg_cos"], 1.0, rel_tol=1e-5)


def test_projection_head_shape():
    from avp.ssl.simclr import ProjectionHead

    assert ProjectionHead(512, 64, 16)(torch.randn(4, 512)).shape == (4, 16)
