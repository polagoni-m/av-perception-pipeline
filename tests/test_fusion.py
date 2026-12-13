import numpy as np
import pytest

from avp.fusion import Detections2D, FusionConfig, associate, late_fusion, merge_riders
from avp.geometry import project_boxes_to_image
from avp.postprocess import Detections3D

NAMES = ["Pedestrian", "Cyclist", "Car"]


def lidar(boxes, scores, labels):
    return Detections3D(np.asarray(boxes, float), np.asarray(scores, float), np.asarray(labels), NAMES)


def test_matched_box_is_rescored(calib):
    box = np.array([[15, 0, -1.5, 4, 1.7, 1.5, 0]])
    _, b2d, _ = project_boxes_to_image(box, calib)
    cam = Detections2D(b2d + [2, -1, -3, 2], np.array([0.9]), np.array(["car"], dtype=object))
    cfg = FusionConfig(iou_min=0.5, camera_weight=0.4, miss_penalty=0.5)
    r = late_fusion(lidar(box, [0.6], [2]), cam, calib, cfg)
    assert r.status.tolist() == ["matched"]
    assert r.matched_cam.tolist() == [0]
    assert r.detections.scores[0] == pytest.approx(0.6 * 0.6 + 0.4 * 0.9)
    np.testing.assert_array_equal(r.detections.boxes, box)  # geometry untouched


def test_unconfirmed_visible_box_is_penalised_but_far_box_is_not(calib):
    near = [12, 2, -1.5, 4, 1.7, 1.5, 0.3]
    far = [68, 0, -1.5, 4, 1.7, 1.5, 0.0]  # ~ 700 * 1.5 / 66 = 16 px tall < 25 px
    behind = [-10, 0, -1.5, 4, 1.7, 1.5, 0.0]
    cfg = FusionConfig(miss_penalty=0.5, min_visible_px=25)
    r = late_fusion(lidar([near, far, behind], [0.8, 0.8, 0.8], [2, 2, 2]), Detections2D.empty(), calib, cfg)
    assert r.status.tolist() == ["missed", "unjudged", "unjudged"]
    np.testing.assert_allclose(r.detections.scores, [0.4, 0.8, 0.8])


def test_class_compatibility_and_one_to_one(calib):
    boxes = np.array([[15, 0, -1.5, 4, 1.7, 1.5, 0], [15.3, 0.1, -1.5, 4, 1.7, 1.5, 0]])
    _, b2d, valid = project_boxes_to_image(boxes, calib)
    # a "person" box exactly on the car must not confirm it
    cam = Detections2D(b2d[:1].copy(), np.array([0.99]), np.array(["person"], dtype=object))
    m, _ = associate(b2d, valid, ["Car", "Car"], cam, 0.5)
    assert m.tolist() == [-1, -1]
    # one camera car box can confirm only one of two overlapping LiDAR boxes
    cam = Detections2D(b2d[:1].copy(), np.array([0.99]), np.array(["car"], dtype=object))
    m, _ = associate(b2d, valid, ["Car", "Car"], cam, 0.5)
    assert sorted(m.tolist()) == [-1, 0]
    # a truck box confirms a Car, a bicycle box confirms a Cyclist
    cam = Detections2D(b2d[:1].copy(), np.array([0.99]), np.array(["truck"], dtype=object))
    assert associate(b2d[:1], valid[:1], ["Car"], cam, 0.5)[0].tolist() == [0]
    cam = Detections2D(b2d[:1].copy(), np.array([0.99]), np.array(["bicycle"], dtype=object))
    assert associate(b2d[:1], valid[:1], ["Cyclist"], cam, 0.5)[0].tolist() == [0]


def test_camera_only_objects_report_frustum_points(calib):
    pts = np.array([[20, 0, 0, 0.1], [20.5, 0.1, 0.2, 0.1], [20, 10, 0, 0.1]], float)
    cam = Detections2D(np.array([[570, 150, 630, 210.0]]), np.array([0.9]), np.array(["car"], dtype=object))
    r = late_fusion(Detections3D.empty(NAMES), cam, calib, FusionConfig(), points=pts)
    assert len(r.camera_only) == 1
    assert r.camera_only[0]["frustum_points"] == 2
    assert r.camera_only[0]["median_range_m"] == pytest.approx(np.median([20.0, np.linalg.norm([20.5, 0.1, 0.2])]))


def test_low_confidence_camera_boxes_are_ignored(calib):
    box = np.array([[15, 0, -1.5, 4, 1.7, 1.5, 0]])
    _, b2d, _ = project_boxes_to_image(box, calib)
    cam = Detections2D(b2d, np.array([0.1]), np.array(["car"], dtype=object))
    r = late_fusion(lidar(box, [0.6], [2]), cam, calib, FusionConfig(camera_score_min=0.3))
    assert r.status.tolist() == ["missed"]


def test_merge_riders_builds_cyclist_box():
    cam = Detections2D(
        np.array([[100, 100, 140, 200], [95, 150, 150, 210], [400, 100, 440, 200]], float),
        np.array([0.9, 0.7, 0.8]),
        np.array(["person", "bicycle", "person"], dtype=object),
    )
    out = merge_riders(cam)
    assert len(out) == 4 and out.names[-1] == "cyclist"
    np.testing.assert_allclose(out.boxes[-1], [95, 100, 150, 210])
    assert out.scores[-1] == pytest.approx(0.8)
    # a pedestrian far from any bike is left alone
    alone = Detections2D(cam.boxes[[2]], cam.scores[[2]], cam.names[[2]])
    assert len(merge_riders(alone)) == 1
