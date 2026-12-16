"""Image, depth and detection-gap metrics used by the 3DGS sensor-simulation study."""

import numpy as np
import pytest

from avp.gs.det_metrics import ImageDets, ImageGT, average_precision, gap, gt_from_boxes, iou_matrix, match_image
from avp.gs.image_metrics import depth_consistency, psnr, sharpness, ssim

# --- image metrics -----------------------------------------------------------


def test_psnr_known_value():
    a = np.zeros((8, 8, 3))
    b = np.full((8, 8, 3), 0.1)
    assert psnr(a, b) == pytest.approx(20.0)
    assert psnr(a, a) == float("inf")


def test_ssim_properties():
    rng = np.random.default_rng(0)
    img = gaussian_blob(64, 48)
    assert ssim(img, img) == pytest.approx(1.0)
    noisy = np.clip(img + rng.normal(0, 0.1, img.shape), 0, 1)
    very = np.clip(img + rng.normal(0, 0.3, img.shape), 0, 1)
    s1, s2 = ssim(img, noisy), ssim(img, very)
    assert 0 < s2 < s1 < 1
    assert ssim(noisy, img) == pytest.approx(s1)  # symmetric
    with pytest.raises(ValueError):
        ssim(img, img[:-1])


def gaussian_blob(w, h):
    y, x = np.mgrid[0:h, 0:w]
    g = np.exp(-((x - w / 2) ** 2 + (y - h / 2) ** 2) / (2 * (w / 6) ** 2))
    return np.stack([g, 0.5 * g, 1 - g], axis=-1)


def test_sharpness_drops_with_blur():
    from scipy.ndimage import gaussian_filter

    rng = np.random.default_rng(1)
    img = rng.uniform(size=(40, 40))
    assert sharpness(gaussian_filter(img, 2)) < sharpness(img)


def test_depth_consistency_perfect_and_scaled():
    depth = np.full((10, 20), 10.0)
    uv = np.array([[1.5, 1.5], [5.2, 7.9], [19.0, 9.0]])
    d = np.array([10.0, 10.0, 10.0])
    r = depth_consistency(depth, uv, d)
    assert r["abs_rel"] == 0 and r["delta_1.1"] == 1 and r["n"] == 3 and r["coverage"] == 1
    r = depth_consistency(depth * 1.2, uv, d)
    assert r["abs_rel"] == pytest.approx(0.2)
    assert r["rmse"] == pytest.approx(2.0)
    assert r["delta_1.1"] == 0 and r["delta_1.25"] == 1


def test_depth_consistency_masks():
    depth = np.full((10, 20), 5.0)
    alpha = np.ones((10, 20))
    alpha[:, 10:] = 0.0  # nothing rendered on the right half
    uv = np.array([[2.0, 2.0], [15.0, 2.0], [-3.0, 2.0], [4.0, 4.0], [4.0, 4.0]])
    d = np.array([5.0, 5.0, 5.0, 0.5, 200.0])  # 2nd: no opacity, 3rd: outside, 4th/5th: out of depth range
    r = depth_consistency(depth, uv, d, alpha=alpha)
    assert r["n"] == 1
    assert r["coverage"] == pytest.approx(0.5)
    empty = depth_consistency(depth, np.zeros((0, 2)), np.zeros(0))
    assert empty["n"] == 0 and np.isnan(empty["abs_rel"])


# --- detection AP --------------------------------------------------------------


def test_iou_matrix():
    a = np.array([[0, 0, 10, 10]])
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]])
    np.testing.assert_allclose(iou_matrix(a, b), [[1.0, 50 / 150, 0.0]])
    assert iou_matrix(np.zeros((0, 4)), b).shape == (0, 3)


def test_ap_perfect_and_empty():
    gt = [ImageGT(np.array([[0, 0, 10, 30], [50, 0, 70, 40]]))]
    det = [ImageDets(np.array([[0, 0, 10, 30], [50, 0, 70, 40]]), np.array([0.9, 0.8]))]
    assert average_precision(det, gt)["ap"] == pytest.approx(1.0)
    none = [ImageDets(np.zeros((0, 4)), np.zeros(0))]
    r = average_precision(none, gt)
    assert r["ap"] == 0.0 and r["n_gt"] == 2
    assert np.isnan(average_precision(det, [ImageGT(np.zeros((0, 4)))])["ap"])


def test_ap_hand_computed():
    # TP (0.9), FP (0.8), TP (0.7) on two GT boxes:
    # precision 1, 1/2, 2/3 at recall 1/2, 1/2, 1 -> envelope 1, 2/3, 2/3
    # 101-point AP = (51 * 1 + 50 * 2/3) / 101
    gt = [ImageGT(np.array([[0, 0, 10, 30], [50, 0, 70, 40]]))]
    det = [ImageDets(np.array([[0, 0, 10, 30], [100, 0, 120, 40], [50, 0, 70, 40]]), np.array([0.9, 0.8, 0.7]))]
    r = average_precision(det, gt)
    assert r["ap"] == pytest.approx((51 + 50 * 2 / 3) / 101)
    assert r["tp"] == 2 and r["n_det"] == 3 and r["max_recall"] == 1.0


def test_ap_across_images_and_duplicates():
    gt = [ImageGT(np.array([[0, 0, 10, 30]])), ImageGT(np.array([[0, 0, 10, 30]]))]
    # a duplicate on image 0 is a FP; it is ranked below both TPs, so AP stays 1
    det = [ImageDets(np.array([[0, 0, 10, 30], [0, 0, 10, 30]]), np.array([0.9, 0.3])), ImageDets(np.array([[0, 0, 10, 30]]), np.array([0.8]))]
    r = average_precision(det, gt)
    assert r["ap"] == pytest.approx(1.0) and r["n_det"] == 3 and r["tp"] == 2


def test_ignore_regions_and_min_height():
    gt = ImageGT(np.array([[0, 0, 10, 30], [50, 0, 60, 8]]), ignore=np.array([False, True]))
    det = ImageDets(np.array([[0, 0, 10, 30], [50, 0, 60, 8], [100, 0, 104, 5], [200, 0, 220, 40]]), np.array([0.9, 0.95, 0.5, 0.1]))
    s, tp = match_image(det, gt, iou_thr=0.5, min_height=10.0)
    # the ignored-GT match and the tiny detection are dropped; the far box is a FP
    np.testing.assert_allclose(s, [0.9, 0.1])
    np.testing.assert_array_equal(tp, [True, False])
    r = average_precision([det], [gt], min_height=10.0)
    assert r["n_gt"] == 1 and r["ap"] == pytest.approx(1.0)


def test_iou_threshold_matters():
    gt = [ImageGT(np.array([[0, 0, 10, 10]]))]
    det = [ImageDets(np.array([[2, 0, 12, 10]]), np.array([0.9]))]  # IoU = 80/120
    assert average_precision(det, gt, iou_thr=0.5)["ap"] == pytest.approx(1.0)
    assert average_precision(det, gt, iou_thr=0.7)["ap"] == 0.0


def test_gap():
    g = gap(0.8, 0.6)
    assert g["gap"] == pytest.approx(0.2) and g["rel_gap"] == pytest.approx(0.25) and g["ratio"] == pytest.approx(0.75)
    assert np.isnan(gap(0.0, 0.1)["rel_gap"])


def test_gt_from_boxes_flags():
    boxes = np.array([[0, 0, 10, 30], [0, 0, 10, 10], [0, 0, 10, 40], [0, 0, 10, 40], [0, 0, 10, 40], [0, 0, 0, 0]])
    valid = np.array([True, True, True, True, True, False])
    trunc = np.array([0.0, 0.0, 0.9, 0.0, 0.0, 0.0])
    occ = np.array([0, 0, 0, 2, 0, 0])
    moving = np.array([False, False, False, False, True, False])
    g = gt_from_boxes(boxes, valid, trunc, occ, moving, min_height=25.0)
    assert len(g.boxes) == 5
    np.testing.assert_array_equal(g.ignore, [False, True, True, True, False])
    g2 = gt_from_boxes(boxes, valid, trunc, occ, moving, min_height=25.0, static_only=True)
    np.testing.assert_array_equal(g2.ignore, [False, True, True, True, True])
