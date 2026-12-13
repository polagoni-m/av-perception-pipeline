"""launch_testing: play a small bag through the node and check its outputs.

Environment:
    AVP_TEST_ONNX   ONNX model to load (required; CI exports a random-init one)
    AVP_TEST_BAG    existing bag to play; if unset a synthetic bag is generated
    AVP_EXPECT_CARS if "1", require at least one Car with score >= 0.5
                    (only meaningful with the pretrained model on a KITTI bag)
    AVP_SAVE_DIR    if set, save the last annotated image and a JSON summary there
"""

import json
import os
import subprocess
import tempfile
import time
import unittest

import launch
import launch_ros.actions
import launch_testing
import launch_testing.actions
import pytest
import rclpy
from sensor_msgs.msg import Image
from vision_msgs.msg import Detection3DArray

N_FRAMES = 5
CLOUD_TOPIC = "/kitti/velo/pointcloud"
IMAGE_TOPIC = "/kitti/camera_color_left/image_raw"
ONNX = os.environ.get("AVP_TEST_ONNX", "")


def _bag() -> str:
    bag = os.environ.get("AVP_TEST_BAG")
    if bag:
        return bag
    from av_perception_ros.make_bag import synthetic_frames, write_bag

    out = os.path.join(tempfile.mkdtemp(prefix="avp_bag_"), "synthetic")
    write_bag(synthetic_frames(N_FRAMES), out)
    return out


@pytest.mark.launch_test
def generate_test_description():
    if not ONNX or not os.path.exists(ONNX):
        raise RuntimeError("set AVP_TEST_ONNX to an exported ONNX model")
    bag = _bag()
    py = os.environ.get("AVP_PYTHON")
    node = launch_ros.actions.Node(
        package="av_perception_ros",
        executable="perception_node",
        name="av_perception",
        output="screen",
        prefix=py if py else None,
        parameters=[{"model_path": ONNX, "device": os.environ.get("AVP_TEST_DEVICE", "cpu"), "score_threshold": 0.3}],
    )
    # The bag is played from the test itself, once the node's subscriptions are
    # discovered, so slow model loading or discovery cannot make frames go missing.
    return (
        launch.LaunchDescription([node, launch_testing.actions.ReadyToTest()]),
        {"node": node, "bag": bag},
    )


class TestPerceptionOutputs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rclpy.init()

    @classmethod
    def tearDownClass(cls):
        rclpy.shutdown()

    def setUp(self):
        self.node = rclpy.create_node("avp_test_listener")
        self.dets, self.imgs = [], []
        self.node.create_subscription(Detection3DArray, "/perception/detections_3d", self.dets.append, 10)
        self.node.create_subscription(Image, "/perception/image_annotated", self.imgs.append, 10)

    def tearDown(self):
        self.node.destroy_node()

    def _wait_for_graph(self, timeout: float) -> None:
        deadline = time.time() + timeout
        while time.time() < deadline:
            rclpy.spin_once(self.node, timeout_sec=0.2)
            ready = (
                self.node.count_subscribers(CLOUD_TOPIC) >= 1
                and self.node.count_subscribers(IMAGE_TOPIC) >= 1
                and self.node.count_publishers("/perception/detections_3d") >= 1
                and self.node.count_publishers("/perception/image_annotated") >= 1
            )
            if ready:
                return
        self.fail("perception node subscriptions/publishers were not discovered")

    def test_detections_published(self, proc_output, bag):
        expected = N_FRAMES if not os.environ.get("AVP_TEST_BAG") else int(os.environ.get("AVP_TEST_BAG_FRAMES", "5"))
        proc_output.assertWaitFor("loaded", timeout=90)
        self._wait_for_graph(30.0)
        time.sleep(1.0)  # let the listener's own subscriptions match too
        # --delay: let the player's publishers be discovered before the first message;
        # --wait-for-all-acked: keep it alive until every large reliable sample is acknowledged
        play = subprocess.Popen(["ros2", "bag", "play", bag, "--rate", "0.5", "--wait-for-all-acked", "60000", "--delay", "3"])
        try:
            deadline = time.time() + 120.0
            while time.time() < deadline and (len(self.dets) < expected or len(self.imgs) < expected):
                rclpy.spin_once(self.node, timeout_sec=0.2)
        finally:
            if play.poll() is None:
                play.terminate()
            play.wait(timeout=10)
        self.assertGreaterEqual(len(self.dets), expected, f"got {len(self.dets)} Detection3DArray messages")
        self.assertGreaterEqual(len(self.imgs), expected, f"got {len(self.imgs)} annotated images")
        for m in self.dets:
            self.assertEqual(m.header.frame_id, "velo_link")
            for d in m.detections:
                self.assertEqual(len(d.results), 1)
                self.assertIn(d.results[0].hypothesis.class_id, ("Car", "Pedestrian", "Cyclist"))
                self.assertGreaterEqual(d.results[0].hypothesis.score, 0.3)
                self.assertGreater(d.bbox.size.x, 0.0)
        for im in self.imgs:
            self.assertEqual(im.encoding, "rgb8")
            self.assertEqual(len(im.data), im.height * im.step)
        # stamps of the outputs are the input stamps
        stamps = {(m.header.stamp.sec, m.header.stamp.nanosec) for m in self.dets}
        self.assertEqual(len(stamps), len(self.dets))
        if os.environ.get("AVP_EXPECT_CARS") == "1":
            cars = [d for m in self.dets for d in m.detections if d.results[0].hypothesis.class_id == "Car" and d.results[0].hypothesis.score >= 0.5]
            self.assertGreater(len(cars), 0, "expected confident Car detections on the KITTI bag")
        save = os.environ.get("AVP_SAVE_DIR")
        if save:
            import numpy as np
            from PIL import Image as PILImage

            os.makedirs(save, exist_ok=True)
            im = self.imgs[-1]
            arr = np.frombuffer(bytes(im.data), np.uint8).reshape(im.height, im.step)[:, : im.width * 3].reshape(im.height, im.width, 3)
            PILImage.fromarray(arr).save(os.path.join(save, "ros_annotated_image.png"))
            classes = {}
            for m in self.dets:
                for d in m.detections:
                    c = d.results[0].hypothesis.class_id
                    classes[c] = classes.get(c, 0) + 1
            summary = {"detection_msgs": len(self.dets), "image_msgs": len(self.imgs), "detections_per_class": classes}
            with open(os.path.join(save, "ros_launch_test_summary.json"), "w") as f:
                json.dump(summary, f, indent=2)
        proc_output.assertWaitFor("detections", timeout=5)


@launch_testing.post_shutdown_test()
class TestShutdown(unittest.TestCase):
    def test_exit_codes(self, proc_info):
        launch_testing.asserts.assertExitCodes(proc_info, allowable_exit_codes=[0, -2, -15, 1])
