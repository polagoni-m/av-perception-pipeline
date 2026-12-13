"""Write a small rosbag2 (MCAP) from KITTI raw frames, or from a synthetic scene.

Topics:
    /kitti/velo/pointcloud                  sensor_msgs/PointCloud2  (frame velo_link)
    /kitti/camera_color_left/image_raw      sensor_msgs/Image rgb8   (rectified camera 2)
    /kitti/camera_color_left/camera_info    sensor_msgs/CameraInfo   (P_rect_02)
    /tf_static                              velo_link -> camera_color_left (optical frame)

Examples:
    ros2 run av_perception_ros make_bag --synthetic --frames 5 --out /tmp/synthetic_bag
    ros2 run av_perception_ros make_bag --data-root ~/data/av/kitti_raw \
        --drive 2011_09_26_drive_0009_sync --start 0 --frames 20 --step 2 --out /tmp/kitti_bag
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import rclpy.serialization
import rosbag2_py
from builtin_interfaces.msg import Time
from geometry_msgs.msg import TransformStamped
from sensor_msgs.msg import CameraInfo, Image, PointCloud2, PointField
from std_msgs.msg import Header
from tf2_msgs.msg import TFMessage

from avp.calib import KittiCalib, invert_rigid, make_rigid

LIDAR_FRAME = "velo_link"
CAMERA_FRAME = "camera_color_left"
TOPICS = {
    "cloud": ("/kitti/velo/pointcloud", "sensor_msgs/msg/PointCloud2"),
    "image": ("/kitti/camera_color_left/image_raw", "sensor_msgs/msg/Image"),
    "info": ("/kitti/camera_color_left/camera_info", "sensor_msgs/msg/CameraInfo"),
    "tf": ("/tf_static", "tf2_msgs/msg/TFMessage"),
}


def stamp(t: float) -> Time:
    sec = int(t)
    return Time(sec=sec, nanosec=int(round((t - sec) * 1e9)))


def make_cloud(points: np.ndarray, header: Header) -> PointCloud2:
    pts = np.ascontiguousarray(points[:, :4], dtype=np.float32)
    m = PointCloud2()
    m.header = header
    m.height, m.width = 1, len(pts)
    m.fields = [PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1) for i, n in enumerate(("x", "y", "z", "intensity"))]
    m.is_bigendian = False
    m.point_step = 16
    m.row_step = 16 * len(pts)
    m.is_dense = True
    m.data = pts.tobytes()
    return m


def make_image(rgb: np.ndarray, header: Header) -> Image:
    m = Image()
    m.header = header
    m.height, m.width = rgb.shape[:2]
    m.encoding = "rgb8"
    m.step = m.width * 3
    m.data = np.ascontiguousarray(rgb, dtype=np.uint8).tobytes()
    return m


def make_info(calib: KittiCalib, header: Header) -> CameraInfo:
    m = CameraInfo()
    m.header = header
    m.width, m.height = calib.image_size
    m.distortion_model = "plumb_bob"
    m.d = [0.0] * 5  # images are already rectified
    m.k = calib.K.reshape(-1).tolist()
    m.r = np.eye(3).reshape(-1).tolist()
    m.p = calib.P.reshape(-1).tolist()
    return m


def make_tf(calib: KittiCalib, t: float) -> TFMessage:
    """Static transform velo_link -> camera optical frame (pose of the camera in the LiDAR frame)."""
    T = invert_rigid(calib.T_velo_to_camera)
    R = T[:3, :3]
    w = np.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = np.copysign(np.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = np.copysign(np.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = np.copysign(np.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    ts = TransformStamped()
    ts.header = Header(stamp=stamp(t), frame_id=LIDAR_FRAME)
    ts.child_frame_id = CAMERA_FRAME
    ts.transform.translation.x, ts.transform.translation.y, ts.transform.translation.z = (float(v) for v in T[:3, 3])
    ts.transform.rotation.x, ts.transform.rotation.y, ts.transform.rotation.z, ts.transform.rotation.w = float(x), float(y), float(z), float(w)
    return TFMessage(transforms=[ts])


def synthetic_frames(n: int, seed: int = 0):
    """A ground plane with three box-shaped 'cars' in front of a pinhole camera."""
    rng = np.random.default_rng(seed)
    R = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])
    K = np.array([[720.0, 0, 620.0], [0, 720.0, 187.0], [0, 0, 1]])
    calib = KittiCalib(P=np.hstack([K, np.zeros((3, 1))]), R_rect=np.eye(4), T_velo_to_cam=make_rigid(R, [0.0, -0.08, -0.27]), image_size=(1242, 375))
    cars = np.array([[12.0, 2.0, -1.73, 3.9, 1.6, 1.56, 0.1], [20.0, -3.0, -1.73, 4.2, 1.7, 1.5, -0.2], [30.0, 4.0, -1.73, 3.8, 1.6, 1.5, 1.4]])
    for k in range(n):
        ground = np.column_stack([rng.uniform(0, 60, 15000), rng.uniform(-30, 30, 15000), np.full(15000, -1.73) + rng.normal(0, 0.02, 15000)])
        objs = []
        for c in cars:
            c = c.copy()
            c[0] += 0.5 * k
            u = rng.uniform(-0.5, 0.5, (800, 3)) * c[3:6]
            u[:, 2] += c[5] / 2
            cy, sy = np.cos(c[6]), np.sin(c[6])
            p = np.column_stack([c[0] + u[:, 0] * cy - u[:, 1] * sy, c[1] + u[:, 0] * sy + u[:, 1] * cy, c[2] + u[:, 2]])
            objs.append(p)
        xyz = np.vstack([ground, *objs])
        pts = np.column_stack([xyz, rng.uniform(0, 1, len(xyz))]).astype(np.float32)
        img = np.full((375, 1242, 3), 90, np.uint8)
        img[:187] = (120, 150, 200)
        yield 1_700_000_000.0 + 0.1 * k, pts, img, calib


def kitti_frames(data_root: str, drive: str, start: int, n: int, step: int):
    from avp.kitti_raw import KittiRawDataset

    ds = KittiRawDataset.__new__(KittiRawDataset)
    ds.root = Path(data_root).expanduser()
    ds._calib, ds._gt, ds._ts = {}, {}, {}
    calib = ds.calib(drive)
    ts = ds.timestamps(drive)
    d = ds.drive_dir(drive)
    from PIL import Image as PILImage

    from avp.kitti_raw import load_velodyne

    k = 0
    idx = start
    while k < n and idx < len(ts):
        vp = d / "velodyne_points" / "data" / f"{idx:010d}.bin"
        ip = d / "image_02" / "data" / f"{idx:010d}.png"
        if vp.exists() and ip.exists():
            yield ts[idx], load_velodyne(vp), np.asarray(PILImage.open(ip).convert("RGB")), calib
            k += 1
        idx += step


def write_bag(frames, out: str, storage: str = "mcap") -> int:
    writer = rosbag2_py.SequentialWriter()
    writer.open(rosbag2_py.StorageOptions(uri=out, storage_id=storage), rosbag2_py.ConverterOptions("cdr", "cdr"))
    for i, (name, (topic, typ)) in enumerate(TOPICS.items()):
        # /tf_static must be latched (transient local) so late subscribers still get it.
        qos = [rosbag2_py._storage.QoS(1).reliable().transient_local()] if name == "tf" else []
        writer.create_topic(_topic_metadata(i, topic, typ, qos))
    n = 0
    for t, pts, img, calib in frames:
        ns = int(t * 1e9)
        if n == 0:
            writer.write(TOPICS["tf"][0], rclpy.serialization.serialize_message(make_tf(calib, t)), ns)
        hl = Header(stamp=stamp(t), frame_id=LIDAR_FRAME)
        hc = Header(stamp=stamp(t), frame_id=CAMERA_FRAME)
        writer.write(TOPICS["info"][0], rclpy.serialization.serialize_message(make_info(calib, hc)), ns)
        writer.write(TOPICS["cloud"][0], rclpy.serialization.serialize_message(make_cloud(pts, hl)), ns)
        writer.write(TOPICS["image"][0], rclpy.serialization.serialize_message(make_image(img, hc)), ns)
        n += 1
    del writer
    return n


def _topic_metadata(i: int, topic: str, typ: str, qos: list):
    """TopicMetadata across rosbag2_py versions (Jazzy: id + list of QoS objects)."""
    try:
        return rosbag2_py.TopicMetadata(id=i, name=topic, type=typ, serialization_format="cdr", offered_qos_profiles=qos)
    except TypeError:
        return rosbag2_py.TopicMetadata(name=topic, type=typ, serialization_format="cdr", offered_qos_profiles=qos)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--data-root", default="~/data/av/kitti_raw")
    ap.add_argument("--drive", default="2011_09_26_drive_0009_sync")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--frames", type=int, default=10)
    ap.add_argument("--step", type=int, default=2)
    ap.add_argument("--storage", default="mcap")
    a = ap.parse_args(argv)
    frames = synthetic_frames(a.frames) if a.synthetic else kitti_frames(a.data_root, a.drive, a.start, a.frames, a.step)
    n = write_bag(frames, a.out, a.storage)
    print(f"wrote {n} frames to {a.out}")


if __name__ == "__main__":
    main()
