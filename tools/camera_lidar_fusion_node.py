#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

try:
    import rclpy
    from nav_msgs.msg import Odometry
    from rclpy.node import Node
    from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import PointCloud2
    from sensor_msgs_py import point_cloud2
    from std_msgs.msg import Header
    from visualization_msgs.msg import Marker, MarkerArray
except ImportError:
    print(
        "ROS 2 Python modules are missing. Run with:\n"
        "  source /opt/ros/humble/setup.bash\n"
        "  source /home/rc2/point_lio_ws/install/setup.bash\n"
        "  python3 tools/camera_lidar_fusion_node.py",
        file=sys.stderr,
    )
    raise


DEFAULT_POINT_LIO_WS = Path("/home/rc2/point_lio_ws")
DEFAULT_POINT_LIO_CONFIG = (
    DEFAULT_POINT_LIO_WS / "src" / "point_lio_ros2" / "config" / "mid360.yaml"
)


@dataclass(frozen=True)
class OdomSample:
    stamp_s: float
    translation: np.ndarray
    rotation: np.ndarray
    frame_id: str
    child_frame_id: str


def stamp_to_sec(stamp) -> float:
    value = float(stamp.sec) + float(stamp.nanosec) * 1e-9
    return value if value > 0.0 else time.time()


def quaternion_to_rotation(x: float, y: float, z: float, w: float) -> np.ndarray:
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if norm < 1e-9:
        return np.eye(3, dtype=np.float64)
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def load_point_lio_extrinsics(config_path: Path) -> tuple[np.ndarray, np.ndarray]:
    root = load_yaml(config_path)
    params = root["/**"]["ros__parameters"]
    mapping = params["mapping"]
    t = np.asarray(mapping["extrinsic_T"], dtype=np.float64)
    r = np.asarray(mapping["extrinsic_R"], dtype=np.float64).reshape(3, 3)
    if t.shape != (3,) or r.shape != (3, 3):
        raise ValueError(f"Invalid Point-LIO extrinsics in {config_path}")
    return r, t


def pointcloud2_to_xyz(msg: PointCloud2) -> np.ndarray:
    raw = point_cloud2.read_points(msg, field_names=("x", "y", "z"), skip_nans=True)
    if isinstance(raw, np.ndarray):
        if raw.dtype.names:
            points = np.column_stack((raw["x"], raw["y"], raw["z"]))
        else:
            points = raw
    else:
        points = np.asarray(list(raw), dtype=np.float32)
    if points.size == 0:
        return np.empty((0, 3), dtype=np.float64)
    return np.asarray(points, dtype=np.float64).reshape(-1, 3)


def voxel_downsample(points: np.ndarray, voxel_size: float) -> np.ndarray:
    if points.shape[0] == 0 or voxel_size <= 0.0:
        return points
    keys = np.floor(points / voxel_size).astype(np.int64)
    _, unique_idx = np.unique(keys, axis=0, return_index=True)
    return points[np.sort(unique_idx)]


def clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


class CameraLidarFusionNode(Node):
    def __init__(self, args: argparse.Namespace):
        super().__init__("rmv_camera_lidar_fusion")
        self.args = args
        self.project_config = load_yaml(Path(args.project_config))
        self.r_ext, self.t_ext = load_point_lio_extrinsics(Path(args.point_lio_config))
        self.camera_to_lidar = np.asarray(
            self.project_config["lidar"]["calibration"]["camera_to_lidar_extrinsic"],
            dtype=np.float64,
        )
        self.lidar_to_camera = np.linalg.inv(self.camera_to_lidar)
        self.k = np.asarray(self.project_config["lidar"]["calibration"]["camera_intrinsic"], dtype=np.float64)
        self.floor_z = float(args.floor_z)
        self.frames: deque[tuple[float, np.ndarray, np.ndarray]] = deque()
        self.odom_samples: deque[OdomSample] = deque()
        self.last_cloud_stamp_s = 0.0
        self.last_odom_dt_s = math.inf
        self.last_tracks_mtime = 0.0
        self.last_tracks_payload: dict = {"tracks": []}

        sensor_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=5,
            reliability=ReliabilityPolicy.BEST_EFFORT,
        )
        odom_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=50,
            reliability=ReliabilityPolicy.RELIABLE,
        )
        self.create_subscription(PointCloud2, args.cloud_topic, self.cloud_callback, sensor_qos)
        self.create_subscription(Odometry, args.odom_topic, self.odom_callback, odom_qos)
        self.marker_pub = self.create_publisher(MarkerArray, args.marker_topic, 10)
        self.points_pub = self.create_publisher(PointCloud2, args.fused_points_topic, 10)
        self.create_timer(1.0 / max(0.5, args.publish_hz), self.publish_fusion)

        Path(args.bridge_dir).mkdir(parents=True, exist_ok=True)
        self.get_logger().info(
            f"Camera-guided fusion: cloud={args.cloud_topic}, odom={args.odom_topic}, "
            f"tracks={args.tracks_path}, measurements={args.measurements_path}, window={args.window_sec:.1f}s"
        )

    def odom_callback(self, msg: Odometry):
        pose = msg.pose.pose
        q = pose.orientation
        p = pose.position
        sample = OdomSample(
            stamp_s=stamp_to_sec(msg.header.stamp),
            translation=np.array([p.x, p.y, p.z], dtype=np.float64),
            rotation=quaternion_to_rotation(q.x, q.y, q.z, q.w),
            frame_id=str(msg.header.frame_id),
            child_frame_id=str(msg.child_frame_id),
        )
        self.odom_samples.append(sample)
        cutoff = sample.stamp_s - max(5.0, self.args.window_sec + 2.0)
        while self.odom_samples and self.odom_samples[0].stamp_s < cutoff:
            self.odom_samples.popleft()

    def cloud_callback(self, msg: PointCloud2):
        cloud_stamp_s = stamp_to_sec(msg.header.stamp)
        self.last_cloud_stamp_s = cloud_stamp_s
        odom = self.match_odom(cloud_stamp_s)
        if odom is None:
            self.get_logger().warn("waiting for matched Point-LIO odometry", throttle_duration_sec=2.0)
            return

        points_lidar = pointcloud2_to_xyz(msg)
        if points_lidar.shape[0] == 0:
            return
        points_lidar = self.limit_points(points_lidar)
        range_xy = np.linalg.norm(points_lidar[:, :2], axis=1)
        mask = (range_xy >= self.args.min_range_m) & (range_xy <= self.args.max_range_m)
        points_lidar = points_lidar[mask]
        if points_lidar.shape[0] == 0:
            return

        points_world = self.lidar_to_world(points_lidar, odom)
        self.update_floor(points_world)
        points_world, points_lidar = self.filter_height(points_world, points_lidar)
        if points_world.shape[0] == 0:
            return
        if self.args.voxel_size_m > 0:
            combined = np.column_stack((points_world, points_lidar))
            combined = voxel_downsample(combined, self.args.voxel_size_m)
            points_world = combined[:, :3]
            points_lidar = combined[:, 3:6]

        self.frames.append((cloud_stamp_s, points_world, points_lidar))
        self.trim_frames(cloud_stamp_s)

    def match_odom(self, stamp_s: float) -> OdomSample | None:
        if not self.odom_samples:
            return None
        best = min(self.odom_samples, key=lambda sample: abs(sample.stamp_s - stamp_s))
        self.last_odom_dt_s = abs(best.stamp_s - stamp_s)
        if self.last_odom_dt_s > self.args.max_cloud_odom_dt_s:
            return None
        return best

    def limit_points(self, points: np.ndarray) -> np.ndarray:
        if points.shape[0] <= self.args.max_raw_points:
            return points
        stride = int(math.ceil(points.shape[0] / self.args.max_raw_points))
        return points[::stride]

    def lidar_to_world(self, points_lidar: np.ndarray, odom: OdomSample) -> np.ndarray:
        points_body = points_lidar @ self.r_ext.T + self.t_ext
        return points_body @ odom.rotation.T + odom.translation

    def world_to_lidar(self, points_world: np.ndarray, odom: OdomSample) -> np.ndarray:
        points_body = (points_world - odom.translation) @ odom.rotation
        return (points_body - self.t_ext) @ self.r_ext

    def current_lidar_world_position(self, odom: OdomSample) -> np.ndarray:
        return odom.rotation @ self.t_ext + odom.translation

    def update_floor(self, points_world: np.ndarray):
        if not self.args.auto_floor or points_world.shape[0] < 50:
            return
        candidate = float(np.percentile(points_world[:, 2], self.args.floor_percentile))
        alpha = clamp01(self.args.floor_update_alpha)
        self.floor_z = (1.0 - alpha) * self.floor_z + alpha * candidate

    def filter_height(self, points_world: np.ndarray, points_lidar: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        height = points_world[:, 2] - self.floor_z
        mask = (height >= self.args.height_filter_min_m) & (height <= self.args.height_filter_max_m)
        return points_world[mask], points_lidar[mask]

    def trim_frames(self, latest_stamp_s: float):
        cutoff = latest_stamp_s - self.args.window_sec
        while self.frames and self.frames[0][0] < cutoff:
            self.frames.popleft()

    def aggregate_points(self) -> tuple[np.ndarray, np.ndarray]:
        if not self.frames:
            empty = np.empty((0, 3), dtype=np.float64)
            return empty, empty
        return (
            np.concatenate([points for _, points, _ in self.frames], axis=0),
            np.concatenate([points for _, _, points in self.frames], axis=0),
        )

    def read_tracks(self) -> dict:
        path = Path(self.args.tracks_path)
        try:
            stat = path.stat()
        except OSError:
            return self.last_tracks_payload
        if stat.st_mtime == self.last_tracks_mtime:
            return self.last_tracks_payload
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return self.last_tracks_payload
        self.last_tracks_mtime = stat.st_mtime
        self.last_tracks_payload = payload
        return payload

    def publish_fusion(self):
        tracks_payload = self.read_tracks()
        tracks = tracks_payload.get("tracks", [])
        odom = self.odom_samples[-1] if self.odom_samples else None
        points_world, points_lidar = self.aggregate_points()
        now = time.time()
        output = {
            "timestamp": now,
            "tracks_timestamp": tracks_payload.get("timestamp"),
            "world_frame": self.args.world_frame,
            "floor_z_m": round(float(self.floor_z), 3),
            "point_count": int(points_world.shape[0]),
            "targets": [],
        }
        if odom is None or points_world.shape[0] == 0 or not tracks:
            self.write_measurements(output)
            self.publish_markers([])
            return

        for track in tracks:
            measurement = self.measure_track(track, tracks_payload, points_world, points_lidar, odom, now)
            if measurement is not None:
                output["targets"].append(measurement)
        self.write_measurements(output)
        self.publish_markers(output["targets"])
        self.publish_fused_points(output["targets"])
        self.get_logger().info(
            f"fused={len(output['targets'])}/{len(tracks)} points={points_world.shape[0]} floor={self.floor_z:.2f}",
            throttle_duration_sec=1.0,
        )

    def measure_track(
        self,
        track: dict,
        tracks_payload: dict,
        points_world: np.ndarray,
        points_lidar: np.ndarray,
        odom: OdomSample,
        now: float,
    ) -> dict | None:
        bbox = track.get("bbox")
        if not isinstance(bbox, list) or len(bbox) < 4:
            return None
        frame_w = int(tracks_payload.get("frame_width") or self.project_config.get("camera_calibration", {}).get("width", 1280))
        frame_h = int(tracks_payload.get("frame_height") or self.project_config.get("camera_calibration", {}).get("height", 720))
        x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
        pad_x = (x2 - x1) * self.args.bbox_pad_x
        pad_top = (y2 - y1) * self.args.bbox_pad_top
        pad_bottom = (y2 - y1) * self.args.bbox_pad_bottom
        x1 = max(0.0, x1 - pad_x)
        x2 = min(float(frame_w - 1), x2 + pad_x)
        y1 = max(0.0, y1 - pad_top)
        y2 = min(float(frame_h - 1), y2 + pad_bottom)

        uv, depth = self.project_lidar_to_image(points_lidar)
        mask = (
            (depth > self.args.min_depth_m)
            & (uv[:, 0] >= x1)
            & (uv[:, 0] <= x2)
            & (uv[:, 1] >= y1)
            & (uv[:, 1] <= y2)
        )
        if np.count_nonzero(mask) < self.args.min_bbox_points:
            return None

        candidate_world = points_world[mask]
        candidate_lidar = points_lidar[mask]
        candidate_depth = depth[mask]
        candidate_uv = uv[mask]
        keep = self.select_person_points(candidate_world, candidate_depth)
        if np.count_nonzero(keep) < self.args.min_selected_points:
            return None
        selected_world = candidate_world[keep]
        selected_lidar = candidate_lidar[keep]
        selected_depth = candidate_depth[keep]
        selected_uv = candidate_uv[keep]

        center_world = np.median(selected_world, axis=0)
        center_lidar = np.median(selected_lidar, axis=0)
        distance = float(np.linalg.norm(center_lidar[:2]))
        confidence = self.confidence(len(selected_world), len(candidate_world), selected_uv, (x1, y1, x2, y2))
        return {
            "track_id": int(track["track_id"]),
            "timestamp": now,
            "name": track.get("name", ""),
            "role": track.get("role", ""),
            "bbox": [round(v, 1) for v in [x1, y1, x2, y2]],
            "center_world_m": [round(float(v), 3) for v in center_world],
            "center_lidar_m": [round(float(v), 3) for v in center_lidar],
            "distance_m": round(distance, 3),
            "depth_m": round(float(np.median(selected_depth)), 3),
            "point_count": int(len(selected_world)),
            "candidate_point_count": int(len(candidate_world)),
            "confidence": confidence,
            "_selected_world_points": selected_world,
        }

    def project_lidar_to_image(self, points_lidar: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ones = np.ones((points_lidar.shape[0], 1), dtype=np.float64)
        hom_lidar = np.hstack((points_lidar, ones))
        points_cam = (hom_lidar @ self.lidar_to_camera.T)[:, :3]
        z = points_cam[:, 2]
        safe_z = np.where(np.abs(z) < 1e-6, 1e-6, z)
        u = self.k[0, 0] * points_cam[:, 0] / safe_z + self.k[0, 2]
        v = self.k[1, 1] * points_cam[:, 1] / safe_z + self.k[1, 2]
        return np.column_stack((u, v)), z

    def select_person_points(self, points_world: np.ndarray, depth: np.ndarray) -> np.ndarray:
        height = points_world[:, 2] - self.floor_z
        mask = (height >= self.args.person_min_height_m) & (height <= self.args.person_max_height_m)
        if np.count_nonzero(mask) < self.args.min_selected_points:
            mask = np.ones(points_world.shape[0], dtype=bool)
        selected_depth = depth[mask]
        if selected_depth.size == 0:
            return mask
        near = float(np.percentile(selected_depth, self.args.depth_percentile))
        band = np.abs(depth - near) <= self.args.depth_band_m
        return mask & band

    def confidence(self, selected_count: int, candidate_count: int, selected_uv: np.ndarray, bbox: tuple[float, float, float, float]) -> float:
        point_score = clamp01(selected_count / max(1.0, self.args.good_points))
        ratio_score = clamp01(selected_count / max(1.0, candidate_count))
        x1, y1, x2, y2 = bbox
        if selected_uv.shape[0] > 1:
            spread_x = float(np.percentile(selected_uv[:, 0], 90) - np.percentile(selected_uv[:, 0], 10))
            spread_y = float(np.percentile(selected_uv[:, 1], 90) - np.percentile(selected_uv[:, 1], 10))
        else:
            spread_x = spread_y = 0.0
        spread_score = clamp01((spread_x / max(1.0, x2 - x1) + spread_y / max(1.0, y2 - y1)) * 0.5)
        return round(0.55 * point_score + 0.25 * ratio_score + 0.20 * spread_score, 3)

    def write_measurements(self, payload: dict):
        path = Path(self.args.measurements_path)
        tmp = path.with_suffix(path.suffix + ".tmp")
        path.parent.mkdir(parents=True, exist_ok=True)
        serializable = {
            **payload,
            "targets": [
                {key: value for key, value in target.items() if not key.startswith("_")}
                for target in payload.get("targets", [])
            ],
        }
        tmp.write_text(json.dumps(serializable, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)

    def publish_markers(self, targets: list[dict]):
        marker_array = MarkerArray()
        clear = Marker()
        clear.action = Marker.DELETEALL
        marker_array.markers.append(clear)
        stamp = self.get_clock().now().to_msg()
        for idx, target in enumerate(targets, start=1):
            marker = Marker()
            marker.header.frame_id = self.args.world_frame
            marker.header.stamp = stamp
            marker.ns = "rmv_camera_lidar_fusion"
            marker.id = idx
            marker.type = Marker.SPHERE
            marker.action = Marker.ADD
            marker.pose.orientation.w = 1.0
            x, y, z = target["center_world_m"]
            marker.pose.position.x = float(x)
            marker.pose.position.y = float(y)
            marker.pose.position.z = float(z)
            marker.scale.x = marker.scale.y = marker.scale.z = 0.35
            marker.color.r = 1.0 if target.get("role") == "隔离患者" else 0.0
            marker.color.g = 0.25 if target.get("role") == "隔离患者" else 1.0
            marker.color.b = 0.05
            marker.color.a = 0.85
            marker.lifetime.sec = int(self.args.marker_lifetime_s)
            marker.lifetime.nanosec = int((self.args.marker_lifetime_s % 1.0) * 1e9)
            marker_array.markers.append(marker)
        self.marker_pub.publish(marker_array)

    def publish_fused_points(self, targets: list[dict]):
        chunks = [
            target["_selected_world_points"]
            for target in targets
            if isinstance(target.get("_selected_world_points"), np.ndarray)
            and target["_selected_world_points"].shape[0] > 0
        ]
        if chunks:
            points = np.concatenate(chunks, axis=0).astype(np.float32)
        else:
            points = np.empty((0, 3), dtype=np.float32)
        header = Header()
        header.stamp = self.get_clock().now().to_msg()
        header.frame_id = self.args.world_frame
        self.points_pub.publish(point_cloud2.create_cloud_xyz32(header, points.tolist()))


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Camera-guided MID360/Point-LIO fusion node.")
    parser.add_argument("--project-config", default="config.yaml")
    parser.add_argument("--point-lio-ws", default=str(DEFAULT_POINT_LIO_WS))
    parser.add_argument("--point-lio-config", default=str(DEFAULT_POINT_LIO_CONFIG))
    parser.add_argument("--cloud-topic", default="/livox/lidar")
    parser.add_argument("--odom-topic", default="/aft_mapped_to_init")
    parser.add_argument("--world-frame", default="camera_init")
    parser.add_argument("--bridge-dir", default="data/lidar_bridge")
    parser.add_argument("--tracks-path", default="data/lidar_bridge/camera_tracks.json")
    parser.add_argument("--measurements-path", default="data/lidar_bridge/measurements.json")
    parser.add_argument("--marker-topic", default="/rmv/lidar/camera_fusion_markers")
    parser.add_argument("--fused-points-topic", default="/rmv/lidar/camera_fusion_points")
    parser.add_argument("--marker-lifetime-s", type=float, default=1.5)
    parser.add_argument("--publish-hz", type=float, default=8.0)
    parser.add_argument("--window-sec", type=float, default=1.5)
    parser.add_argument("--max-cloud-odom-dt-s", type=float, default=0.20)
    parser.add_argument("--min-range-m", type=float, default=0.35)
    parser.add_argument("--max-range-m", type=float, default=12.0)
    parser.add_argument("--max-raw-points", type=int, default=80000)
    parser.add_argument("--voxel-size-m", type=float, default=0.04)
    parser.add_argument("--auto-floor", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--floor-z", type=float, default=0.0)
    parser.add_argument("--floor-percentile", type=float, default=8.0)
    parser.add_argument("--floor-update-alpha", type=float, default=0.08)
    parser.add_argument("--height-filter-min-m", type=float, default=0.02)
    parser.add_argument("--height-filter-max-m", type=float, default=2.4)
    parser.add_argument("--person-min-height-m", type=float, default=0.15)
    parser.add_argument("--person-max-height-m", type=float, default=2.1)
    parser.add_argument("--bbox-pad-x", type=float, default=0.08)
    parser.add_argument("--bbox-pad-top", type=float, default=0.04)
    parser.add_argument("--bbox-pad-bottom", type=float, default=0.02)
    parser.add_argument("--min-depth-m", type=float, default=0.2)
    parser.add_argument("--depth-percentile", type=float, default=25.0)
    parser.add_argument("--depth-band-m", type=float, default=0.65)
    parser.add_argument("--min-bbox-points", type=int, default=4)
    parser.add_argument("--min-selected-points", type=int, default=3)
    parser.add_argument("--good-points", type=float, default=30.0)
    return parser


def main():
    parser = build_arg_parser()
    args = parser.parse_args()
    if not Path(args.point_lio_config).exists():
        parser.error(f"--point-lio-config does not exist: {args.point_lio_config}")
    rclpy.init()
    node = CameraLidarFusionNode(args)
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
