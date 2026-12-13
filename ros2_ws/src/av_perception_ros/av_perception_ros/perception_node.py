"""ROS 2 node: PointCloud2 + Image + CameraInfo -> Detection3DArray + annotated image.

Inference uses ONNX Runtime (CPU by default, CUDA if requested and available);
voxelization and NMS are the same numpy/C++ code as the offline pipeline.
The LiDAR->camera extrinsic comes from tf2 (e.g. /tf_static in a bag), or from
the ``T_lidar_to_camera`` parameter as a fallback.
"""

from __future__ import annotations

import time

import numpy as np
import rclpy
from geometry_msgs.msg import Pose
from message_filters import ApproximateTimeSynchronizer, Subscriber
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, PointCloud2
from std_msgs.msg import Header
from tf2_ros import Buffer, TransformListener
from vision_msgs.msg import BoundingBox3D, Detection3D, Detection3DArray, ObjectHypothesisWithPose

from avp.calib import KittiCalib
from avp.detector3d import LidarDetector, OrtBackend
from avp.pointpillars_cfg import PointPillarsConfig
from avp.viz import CLASS_COLOURS, draw_boxes_3d

_PF_DTYPES = {1: "i1", 2: "u1", 3: "i2", 4: "u2", 5: "i4", 6: "u4", 7: "f4", 8: "f8"}


def cloud_to_xyzi(msg: PointCloud2) -> np.ndarray:
    """PointCloud2 -> float32 [N, 4] (x, y, z, intensity); intensity = 0 if absent."""
    fields = {f.name: f for f in msg.fields}
    dtype = np.dtype(
        {
            "names": [f.name for f in msg.fields],
            "formats": [np.dtype(_PF_DTYPES[f.datatype]).newbyteorder(">" if msg.is_bigendian else "<") for f in msg.fields],
            "offsets": [f.offset for f in msg.fields],
            "itemsize": msg.point_step,
        }
    )
    arr = np.frombuffer(bytes(msg.data), dtype=dtype, count=msg.width * msg.height)
    inten = "intensity" if "intensity" in fields else ("i" if "i" in fields else None)
    out = np.zeros((len(arr), 4), np.float32)
    out[:, 0], out[:, 1], out[:, 2] = arr["x"], arr["y"], arr["z"]
    if inten:
        out[:, 3] = arr[inten]
    return out[np.isfinite(out[:, :3]).all(axis=1)]


def image_to_rgb(msg: Image) -> np.ndarray:
    buf = np.frombuffer(bytes(msg.data), dtype=np.uint8)
    if msg.encoding in ("rgb8", "bgr8"):
        img = buf.reshape(msg.height, msg.step)[:, : msg.width * 3].reshape(msg.height, msg.width, 3)
        return img[..., ::-1].copy() if msg.encoding == "bgr8" else img.copy()
    if msg.encoding in ("mono8", "8UC1"):
        g = buf.reshape(msg.height, msg.step)[:, : msg.width]
        return np.repeat(g[..., None], 3, axis=2)
    raise ValueError(f"unsupported encoding {msg.encoding}")


def rgb_to_image(img: np.ndarray, header: Header) -> Image:
    m = Image()
    m.header = header
    m.height, m.width = img.shape[:2]
    m.encoding = "rgb8"
    m.step = m.width * 3
    m.data = np.ascontiguousarray(img, dtype=np.uint8).tobytes()
    return m


def yaw_to_quat(yaw: float):
    return 0.0, 0.0, float(np.sin(yaw / 2)), float(np.cos(yaw / 2))


def quat_to_matrix(x, y, z, w) -> np.ndarray:
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def detections_to_msg(det, header: Header) -> Detection3DArray:
    out = Detection3DArray()
    out.header = header
    for b, s, lab in zip(det.boxes, det.scores, det.labels):
        d = Detection3D()
        d.header = header
        hyp = ObjectHypothesisWithPose()
        hyp.hypothesis.class_id = det.class_names[int(lab)]
        hyp.hypothesis.score = float(s)
        pose = Pose()
        pose.position.x, pose.position.y, pose.position.z = float(b[0]), float(b[1]), float(b[2] + b[5] / 2)
        qx, qy, qz, qw = yaw_to_quat(float(b[6]))
        pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = qx, qy, qz, qw
        hyp.pose.pose = pose
        d.results.append(hyp)
        bb = BoundingBox3D()
        bb.center = pose
        bb.size.x, bb.size.y, bb.size.z = float(b[3]), float(b[4]), float(b[5])
        d.bbox = bb
        out.detections.append(d)
    return out


class PerceptionNode(Node):
    def __init__(self):
        super().__init__("av_perception")
        self.declare_parameter("model_path", "")
        self.declare_parameter("device", "cpu")
        self.declare_parameter("score_threshold", 0.3)
        self.declare_parameter("crop_to_camera", True)
        self.declare_parameter("T_lidar_to_camera", [0.0])  # 16 values row-major; [0.0] = use tf2
        self.declare_parameter("pointcloud_topic", "/kitti/velo/pointcloud")
        self.declare_parameter("image_topic", "/kitti/camera_color_left/image_raw")
        self.declare_parameter("camera_info_topic", "/kitti/camera_color_left/camera_info")
        # "reliable" suits bag replay of large messages; live drivers usually publish best effort
        self.declare_parameter("sensor_qos", "reliable")
        p = self.get_parameter
        model_path = p("model_path").value
        if not model_path:
            raise RuntimeError("parameter model_path (ONNX file) is required")
        self.score_thr = float(p("score_threshold").value)
        cfg = PointPillarsConfig(score_thr=min(0.1, self.score_thr))
        self.detector = LidarDetector(cfg, OrtBackend(model_path, device=p("device").value), crop_to_camera=bool(p("crop_to_camera").value))
        self.get_logger().info(f"loaded {model_path} with providers {self.detector.backend.providers}")
        T = list(p("T_lidar_to_camera").value)
        self.T_param = np.array(T, dtype=np.float64).reshape(4, 4) if len(T) == 16 else None

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.cam_info: CameraInfo | None = None
        self.create_subscription(CameraInfo, p("camera_info_topic").value, self._on_info, 10)
        self.pub_det = self.create_publisher(Detection3DArray, "/perception/detections_3d", 10)
        self.pub_img = self.create_publisher(Image, "/perception/image_annotated", 10)
        qos = qos_profile_sensor_data if p("sensor_qos").value == "best_effort" else QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
        sub_pc = Subscriber(self, PointCloud2, p("pointcloud_topic").value, qos_profile=qos)
        sub_im = Subscriber(self, Image, p("image_topic").value, qos_profile=qos)
        self.sync = ApproximateTimeSynchronizer([sub_pc, sub_im], queue_size=10, slop=0.06)
        self.sync.registerCallback(self._on_frame)
        self.n_frames = 0

    def _on_info(self, msg: CameraInfo):
        self.cam_info = msg

    def _extrinsic(self, cloud: PointCloud2, image: Image) -> np.ndarray | None:
        try:
            t = self.tf_buffer.lookup_transform(image.header.frame_id, cloud.header.frame_id, rclpy.time.Time())
            q = t.transform.rotation
            T = np.eye(4)
            T[:3, :3] = quat_to_matrix(q.x, q.y, q.z, q.w)
            T[:3, 3] = [t.transform.translation.x, t.transform.translation.y, t.transform.translation.z]
            return T
        except Exception as e:  # noqa: BLE001 - tf2 raises several exception types
            if self.T_param is not None:
                return self.T_param
            self.get_logger().warn(f"no LiDAR->camera transform yet: {e}", throttle_duration_sec=2.0)
            return None

    def _on_frame(self, cloud: PointCloud2, image: Image):
        if self.cam_info is None:
            self.get_logger().warn("waiting for camera_info", throttle_duration_sec=2.0)
            return
        T = self._extrinsic(cloud, image)
        if T is None:
            return
        t0 = time.perf_counter()
        info = self.cam_info
        calib = KittiCalib.from_camera_info(np.array(info.p).reshape(3, 4), T, info.width, info.height)
        pts = cloud_to_xyzi(cloud)
        det = self.detector(pts, calib)
        det = det.select(det.scores >= self.score_thr)
        header = Header(stamp=cloud.header.stamp, frame_id=cloud.header.frame_id)
        self.pub_det.publish(detections_to_msg(det, header))
        rgb = image_to_rgb(image)
        cols = [CLASS_COLOURS.get(det.class_names[int(lab)], (255, 255, 255)) for lab in det.labels]
        labels = [f"{det.class_names[int(lab)]} {s:.2f}" for lab, s in zip(det.labels, det.scores)]
        ann = draw_boxes_3d(rgb, det.boxes, calib, cols, labels)
        self.pub_img.publish(rgb_to_image(ann, image.header))
        self.n_frames += 1
        ms = (time.perf_counter() - t0) * 1e3
        tm = self.detector.last_timing
        self.get_logger().info(
            f"frame {self.n_frames}: {len(pts)} pts, {tm.get('pillars', 0)} pillars, {len(det)} detections, "
            f"{ms:.1f} ms (pre {tm.get('pre_ms', 0):.1f} / net {tm.get('net_ms', 0):.1f} / post {tm.get('post_ms', 0):.1f})"
        )


def main(args=None):
    rclpy.init(args=args)
    node = PerceptionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
