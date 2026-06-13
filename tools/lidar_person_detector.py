#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import yaml

try:
    import rclpy
    from nav_msgs.msg import Odometry
    from rclpy.node import Node
    from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import PointCloud2
    from sensor_msgs_py import point_cloud2
    from std_msgs.msg import String
    from visualization_msgs.msg import Marker, MarkerArray
except ImportError as exc:
    print(
        "ROS 2 Python modules are missing. Run with:\n"
        "  source /opt/ros/humble/setup.bash\n"
        "  source /home/rc2/point_lio_ws/install/setup.bash\n"
        "  python3 tools/lidar_person_detector.py",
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


@dataclass
class TrackState:
    track_id: int
    xy: np.ndarray
    last_seen_s: float
    hits: int = 1


@dataclass
class PersonCandidate:
    track_id: int | None
    center_world: np.ndarray
    foot_world: np.ndarray
    center_lidar: np.ndarray
    point_count: int
    voxel_count: int
    height_m: float
    extent_x_m: float
    extent_y_m: float
    base_height_m: float
    top_height_m: float
    vertical_coverage: float
    confidence: float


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


def load_point_lio_extrinsics(config_path: Path) -> tuple[np.ndarray, np.ndarray]:
    with config_path.open("r", encoding="utf-8") as fh:
        root = yaml.safe_load(fh)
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


class LidarPersonDetector(Node):
    def __init__(self, args: argparse.Namespace):
        super().__init__("rmv_lidar_person_detector")
        self.args = args
        self.r_ext, self.t_ext = load_point_lio_extrinsics(Path(args.point_lio_config))
        self.frames: deque[tuple[float, np.ndarray]] = deque()
        self.odom_samples: deque[OdomSample] = deque()
        self.floor_z = float(args.floor_z)
        self.next_track_id = 1
        self.tracks: dict[int, TrackState] = {}

        sensor_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=5,
            reliability=ReliabilityPolicy.BEST_EFFORT,
        )
        odom_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=30,
            reliability=ReliabilityPolicy.RELIABLE,
        )

        self.cloud_sub = self.create_subscription(
            PointCloud2,
            args.cloud_topic,
            self.cloud_callback,
            sensor_qos,
        )
        self.odom_sub = self.create_subscription(
            Odometry,
            args.odom_topic,
            self.odom_callback,
            odom_qos,
        )
        self.publisher = self.create_publisher(String, args.output_topic, 10)
        self.marker_publisher = self.create_publisher(MarkerArray, args.marker_topic, 10)
        self.timer = self.create_timer(1.0 / max(0.1, args.publish_hz), self.publish_people)
        self.last_payload: dict | None = None
        self.last_cloud_stamp_s = 0.0
        self.last_odom_dt_s = math.inf
        self.last_cloud_frame_id = ""
        self.last_odom_frame_id = ""
        self.last_odom_child_frame_id = ""

        self.get_logger().info(
            f"Listening to cloud={args.cloud_topic} odom={args.odom_topic}, "
            f"publishing people={args.output_topic}"
        )
        self.get_logger().info(f"Publishing RViz markers on {args.marker_topic}")
        self.get_logger().info(
            f"Using Point-LIO config {args.point_lio_config}; "
            "world frame starts at Point-LIO init origin"
        )

    def odom_callback(self, msg: Odometry):
        sample = OdomSample(
            stamp_s=stamp_to_sec(msg.header.stamp),
            translation=np.array(
                [
                    msg.pose.pose.position.x,
                    msg.pose.pose.position.y,
                    msg.pose.pose.position.z,
                ],
                dtype=np.float64,
            ),
            rotation=quaternion_to_rotation(
                msg.pose.pose.orientation.x,
                msg.pose.pose.orientation.y,
                msg.pose.pose.orientation.z,
                msg.pose.pose.orientation.w,
            ),
            frame_id=str(msg.header.frame_id),
            child_frame_id=str(msg.child_frame_id),
        )
        self.odom_samples.append(sample)
        self.last_odom_frame_id = sample.frame_id
        self.last_odom_child_frame_id = sample.child_frame_id
        cutoff = sample.stamp_s - max(5.0, self.args.window_sec + 2.0)
        while self.odom_samples and self.odom_samples[0].stamp_s < cutoff:
            self.odom_samples.popleft()

    def cloud_callback(self, msg: PointCloud2):
        cloud_stamp_s = stamp_to_sec(msg.header.stamp)
        self.last_cloud_stamp_s = cloud_stamp_s
        self.last_cloud_frame_id = str(msg.header.frame_id)
        odom = self.match_odom(cloud_stamp_s)
        if odom is None:
            self.get_logger().warn(
                f"No matched Point-LIO odometry yet; waiting for {self.args.odom_topic}",
                throttle_duration_sec=2.0,
            )
            return

        if self.args.strict_frames:
            if self.last_cloud_frame_id != self.args.cloud_frame:
                self.get_logger().warn(
                    f"Cloud frame {self.last_cloud_frame_id!r} != expected {self.args.cloud_frame!r}",
                    throttle_duration_sec=2.0,
                )
                return
            if odom.frame_id != self.args.world_frame or odom.child_frame_id != self.args.odom_child_frame:
                self.get_logger().warn(
                    f"Odom frames parent/child {odom.frame_id!r}/{odom.child_frame_id!r} "
                    f"!= expected {self.args.world_frame!r}/{self.args.odom_child_frame!r}",
                    throttle_duration_sec=2.0,
                )
                return

        points_lidar = pointcloud2_to_xyz(msg)
        if points_lidar.shape[0] == 0:
            return
        points_lidar = self.limit_points(points_lidar)
        range_xy = np.linalg.norm(points_lidar[:, :2], axis=1)
        range_mask = (range_xy >= self.args.min_range_m) & (range_xy <= self.args.max_range_m)
        points_lidar = points_lidar[range_mask]
        if points_lidar.shape[0] == 0:
            return

        points_world = self.lidar_to_world(points_lidar, odom)
        self.update_floor(points_world)
        points_world = self.filter_world_roi(points_world)
        if points_world.shape[0] == 0:
            return

        points_world = voxel_downsample(points_world, self.args.voxel_size_m)
        self.frames.append((cloud_stamp_s, points_world))
        self.trim_frames(cloud_stamp_s)

    def match_odom(self, cloud_stamp_s: float) -> OdomSample | None:
        if not self.odom_samples:
            return None
        best = min(self.odom_samples, key=lambda sample: abs(sample.stamp_s - cloud_stamp_s))
        self.last_odom_dt_s = abs(best.stamp_s - cloud_stamp_s)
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

    def world_to_lidar(self, point_world: np.ndarray, odom: OdomSample) -> np.ndarray:
        point_body = odom.rotation.T @ (point_world - odom.translation)
        return self.r_ext.T @ (point_body - self.t_ext)

    def current_lidar_world_position(self, odom: OdomSample) -> np.ndarray:
        return odom.rotation @ self.t_ext + odom.translation

    def update_floor(self, points_world: np.ndarray):
        if not self.args.auto_floor or points_world.shape[0] < 50:
            return
        candidate = float(np.percentile(points_world[:, 2], self.args.floor_percentile))
        alpha = clamp01(self.args.floor_update_alpha)
        self.floor_z = (1.0 - alpha) * self.floor_z + alpha * candidate

    def filter_world_roi(self, points_world: np.ndarray) -> np.ndarray:
        height = points_world[:, 2] - self.floor_z
        mask = (height >= self.args.height_filter_min_m) & (height <= self.args.height_filter_max_m)

        if self.args.world_x_min is not None:
            mask &= points_world[:, 0] >= self.args.world_x_min
        if self.args.world_x_max is not None:
            mask &= points_world[:, 0] <= self.args.world_x_max
        if self.args.world_y_min is not None:
            mask &= points_world[:, 1] >= self.args.world_y_min
        if self.args.world_y_max is not None:
            mask &= points_world[:, 1] <= self.args.world_y_max

        return points_world[mask]

    def trim_frames(self, latest_stamp_s: float):
        cutoff = latest_stamp_s - self.args.window_sec
        while self.frames and self.frames[0][0] < cutoff:
            self.frames.popleft()

    def aggregate_points(self) -> np.ndarray:
        if not self.frames:
            return np.empty((0, 3), dtype=np.float64)
        return np.concatenate([points for _, points in self.frames], axis=0)

    def publish_people(self):
        odom = self.odom_samples[-1] if self.odom_samples else None
        if odom is None:
            return
        points = self.aggregate_points()
        candidates = self.detect_people(points, odom)
        self.assign_tracks(candidates, self.last_cloud_stamp_s or time.time())
        payload = self.build_payload(candidates, odom)
        self.last_payload = payload
        self.publisher.publish(String(data=json.dumps(payload, ensure_ascii=False)))
        self.publish_markers(candidates)
        ids = [person["track_id"] for person in payload["persons"]]
        self.get_logger().info(
            f"people={len(ids)} ids={ids} floor_z={self.floor_z:.2f} "
            f"odom_dt={self.last_odom_dt_s:.3f}s",
            throttle_duration_sec=1.0,
        )

    def detect_people(self, points_world: np.ndarray, odom: OdomSample) -> list[PersonCandidate]:
        if points_world.shape[0] < self.args.min_cluster_points:
            return []

        cell_size = max(0.05, self.args.cluster_grid_m)
        cells = np.floor(points_world[:, :2] / cell_size).astype(np.int64)
        cell_to_indices: dict[tuple[int, int], list[int]] = defaultdict(list)
        for idx, cell in enumerate(cells):
            cell_to_indices[(int(cell[0]), int(cell[1]))].append(idx)

        neighbor_radius = max(1, int(math.ceil(self.args.cluster_tolerance_m / cell_size)))
        visited: set[tuple[int, int]] = set()
        candidates: list[PersonCandidate] = []

        for start_cell in cell_to_indices:
            if start_cell in visited:
                continue
            queue = deque([start_cell])
            visited.add(start_cell)
            component_indices: list[int] = []

            while queue:
                cell = queue.popleft()
                component_indices.extend(cell_to_indices[cell])
                cx, cy = cell
                for dx in range(-neighbor_radius, neighbor_radius + 1):
                    for dy in range(-neighbor_radius, neighbor_radius + 1):
                        if dx == 0 and dy == 0:
                            continue
                        other = (cx + dx, cy + dy)
                        if other in visited or other not in cell_to_indices:
                            continue
                        visited.add(other)
                        queue.append(other)

            candidate = self.candidate_from_indices(points_world, component_indices, odom)
            if candidate is not None:
                candidates.append(candidate)

        candidates.sort(key=lambda c: c.confidence, reverse=True)
        return candidates[: self.args.max_people]

    def candidate_from_indices(
        self,
        points_world: np.ndarray,
        indices: Iterable[int],
        odom: OdomSample,
    ) -> PersonCandidate | None:
        idx = np.fromiter(indices, dtype=np.int64)
        if idx.size < self.args.min_cluster_points:
            return None
        pts = points_world[idx]
        if pts.shape[0] < self.args.min_cluster_points:
            return None

        mins = pts.min(axis=0)
        maxs = pts.max(axis=0)
        extent = maxs - mins
        height = float(extent[2])
        extent_x = float(extent[0])
        extent_y = float(extent[1])
        base_height = float(mins[2] - self.floor_z)
        top_height = float(maxs[2] - self.floor_z)
        horizontal_extent = max(extent_x, extent_y)

        if height < self.args.min_person_height_m or height > self.args.max_person_height_m:
            return None
        if horizontal_extent > self.args.max_person_width_m:
            return None
        if top_height < self.args.min_top_height_m:
            return None
        if base_height > self.args.max_base_height_m:
            return None

        vertical_coverage = self.vertical_coverage(pts[:, 2])
        if vertical_coverage < self.args.min_vertical_coverage:
            return None

        center = (mins + maxs) * 0.5
        foot = np.array([center[0], center[1], mins[2]], dtype=np.float64)
        center_lidar = self.world_to_lidar(center, odom)
        confidence = self.candidate_confidence(
            point_count=pts.shape[0],
            height=height,
            horizontal_extent=horizontal_extent,
            vertical_coverage=vertical_coverage,
        )

        return PersonCandidate(
            track_id=None,
            center_world=center,
            foot_world=foot,
            center_lidar=center_lidar,
            point_count=int(pts.shape[0]),
            voxel_count=int(pts.shape[0]),
            height_m=height,
            extent_x_m=extent_x,
            extent_y_m=extent_y,
            base_height_m=base_height,
            top_height_m=top_height,
            vertical_coverage=vertical_coverage,
            confidence=confidence,
        )

    def vertical_coverage(self, z_values: np.ndarray) -> float:
        if z_values.size == 0:
            return 0.0
        z_min = float(z_values.min())
        z_max = float(z_values.max())
        if z_max - z_min < 1e-6:
            return 0.0
        hist, _ = np.histogram(z_values, bins=max(2, self.args.vertical_bins), range=(z_min, z_max))
        return float(np.count_nonzero(hist) / hist.size)

    def candidate_confidence(
        self,
        point_count: int,
        height: float,
        horizontal_extent: float,
        vertical_coverage: float,
    ) -> float:
        point_score = clamp01(point_count / max(1.0, self.args.good_cluster_points))
        height_score = 1.0 - abs(height - self.args.expected_person_height_m) / 1.2
        height_score = clamp01(height_score)
        width_score = 1.0 - max(0.0, horizontal_extent - 0.65) / 0.9
        width_score = clamp01(width_score)
        coverage_score = clamp01(vertical_coverage / max(1e-6, self.args.good_vertical_coverage))
        return round(
            0.30 * point_score + 0.30 * height_score + 0.20 * width_score + 0.20 * coverage_score,
            3,
        )

    def assign_tracks(self, candidates: list[PersonCandidate], stamp_s: float):
        stale = [
            track_id
            for track_id, track in self.tracks.items()
            if stamp_s - track.last_seen_s > self.args.track_ttl_s
        ]
        for track_id in stale:
            self.tracks.pop(track_id, None)

        unmatched_tracks = set(self.tracks.keys())
        for candidate in candidates:
            xy = candidate.foot_world[:2]
            best_track_id = None
            best_dist = math.inf
            for track_id in list(unmatched_tracks):
                dist = float(np.linalg.norm(xy - self.tracks[track_id].xy))
                if dist < best_dist:
                    best_dist = dist
                    best_track_id = track_id

            if best_track_id is not None and best_dist <= self.args.track_match_m:
                track = self.tracks[best_track_id]
                alpha = clamp01(self.args.track_smoothing_alpha)
                track.xy = alpha * track.xy + (1.0 - alpha) * xy
                track.last_seen_s = stamp_s
                track.hits += 1
                candidate.track_id = best_track_id
                unmatched_tracks.discard(best_track_id)
            else:
                track_id = self.next_track_id
                self.next_track_id += 1
                self.tracks[track_id] = TrackState(track_id=track_id, xy=xy.copy(), last_seen_s=stamp_s)
                candidate.track_id = track_id

    def build_payload(self, candidates: list[PersonCandidate], odom: OdomSample) -> dict:
        lidar_world = self.current_lidar_world_position(odom)
        persons = []
        for candidate in candidates:
            local = candidate.center_lidar
            horizontal_distance = float(np.linalg.norm(local[:2]))
            persons.append(
                {
                    "track_id": candidate.track_id,
                    "timestamp": self.last_cloud_stamp_s,
                    "frame_id": self.args.world_frame,
                    "center_world_m": self.round_list(candidate.center_world),
                    "foot_world_m": self.round_list(candidate.foot_world),
                    "center_lidar_m": self.round_list(local),
                    "distance_m": round(horizontal_distance, 3),
                    "angle_deg": round(math.degrees(math.atan2(float(local[1]), float(local[0]))), 2),
                    "height_m": round(candidate.height_m, 3),
                    "extent_x_m": round(candidate.extent_x_m, 3),
                    "extent_y_m": round(candidate.extent_y_m, 3),
                    "base_height_m": round(candidate.base_height_m, 3),
                    "top_height_m": round(candidate.top_height_m, 3),
                    "vertical_coverage": round(candidate.vertical_coverage, 3),
                    "point_count": candidate.point_count,
                    "voxel_count": candidate.voxel_count,
                    "confidence": candidate.confidence,
                }
            )

        return {
            "timestamp": self.last_cloud_stamp_s,
            "world_frame": self.args.world_frame,
            "cloud_frame": self.last_cloud_frame_id,
            "odom_frame": self.last_odom_frame_id,
            "odom_child_frame": self.last_odom_child_frame_id,
            "matched_odom_dt_s": round(float(self.last_odom_dt_s), 4)
            if math.isfinite(self.last_odom_dt_s)
            else None,
            "floor_z_m": round(float(self.floor_z), 3),
            "lidar_world_m": self.round_list(lidar_world),
            "person_count": len(persons),
            "persons": persons,
        }

    def publish_markers(self, candidates: list[PersonCandidate]):
        marker_array = MarkerArray()
        clear = Marker()
        clear.action = Marker.DELETEALL
        marker_array.markers.append(clear)

        stamp = self.get_clock().now().to_msg()
        marker_id = 1
        for candidate in candidates:
            track_id = candidate.track_id if candidate.track_id is not None else 0
            marker_array.markers.append(self.box_marker(candidate, marker_id, stamp, track_id))
            marker_id += 1
            marker_array.markers.append(self.text_marker(candidate, marker_id, stamp, track_id))
            marker_id += 1
        self.marker_publisher.publish(marker_array)

    def base_marker(self, marker_id: int, stamp, ns: str, marker_type: int) -> Marker:
        marker = Marker()
        marker.header.frame_id = self.args.world_frame
        marker.header.stamp = stamp
        marker.ns = ns
        marker.id = marker_id
        marker.type = marker_type
        marker.action = Marker.ADD
        marker.pose.orientation.w = 1.0
        marker.lifetime.sec = int(self.args.marker_lifetime_s)
        marker.lifetime.nanosec = int((self.args.marker_lifetime_s % 1.0) * 1e9)
        return marker

    def box_marker(self, candidate: PersonCandidate, marker_id: int, stamp, track_id: int) -> Marker:
        marker = self.base_marker(marker_id, stamp, "rmv_lidar_person_box", Marker.CUBE)
        marker.pose.position.x = float(candidate.center_world[0])
        marker.pose.position.y = float(candidate.center_world[1])
        marker.pose.position.z = float(candidate.center_world[2])
        marker.scale.x = max(0.08, float(candidate.extent_x_m))
        marker.scale.y = max(0.08, float(candidate.extent_y_m))
        marker.scale.z = max(0.20, float(candidate.height_m))
        marker.color.r = 0.0
        marker.color.g = 1.0
        marker.color.b = 0.25
        marker.color.a = 0.28
        return marker

    def text_marker(self, candidate: PersonCandidate, marker_id: int, stamp, track_id: int) -> Marker:
        marker = self.base_marker(marker_id, stamp, "rmv_lidar_person_label", Marker.TEXT_VIEW_FACING)
        marker.pose.position.x = float(candidate.center_world[0])
        marker.pose.position.y = float(candidate.center_world[1])
        marker.pose.position.z = float(candidate.top_height_m + self.floor_z + 0.35)
        marker.scale.z = 0.28
        marker.color.r = 0.1
        marker.color.g = 1.0
        marker.color.b = 0.35
        marker.color.a = 1.0
        distance = float(np.linalg.norm(candidate.center_lidar[:2]))
        marker.text = f"P{track_id} {distance:.1f}m c={candidate.confidence:.2f}"
        return marker

    @staticmethod
    def round_list(values: np.ndarray) -> list[float]:
        return [round(float(v), 3) for v in values.tolist()]


def maybe_start_point_lio(args: argparse.Namespace):
    if not args.start_lio:
        return
    script = Path(__file__).resolve().parent / "point_lio_control.sh"
    if not script.exists():
        raise FileNotFoundError(f"Project-local Point-LIO launcher not found: {script}")
    env = os.environ.copy()
    env["POINT_LIO_WS"] = str(args.point_lio_ws)
    cmd = [str(script), "start"]
    print(f"[start_lio] {' '.join(cmd)}")
    subprocess.run(cmd, check=True, env=env)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Minimal MID360/Point-LIO person detector. It transforms raw /livox/lidar "
            "points into the Point-LIO initial world frame and publishes human-like clusters."
        )
    )
    parser.add_argument("--point-lio-ws", default=str(DEFAULT_POINT_LIO_WS))
    parser.add_argument("--point-lio-config", default=str(DEFAULT_POINT_LIO_CONFIG))
    parser.add_argument("--start-lio", action="store_true", help="Start point_lio_ws before running")
    parser.add_argument("--cloud-topic", default="/livox/lidar")
    parser.add_argument("--odom-topic", default="/aft_mapped_to_init")
    parser.add_argument("--output-topic", default="/rmv/lidar/person_targets")
    parser.add_argument("--marker-topic", default="/rmv/lidar/person_markers")
    parser.add_argument("--marker-lifetime-s", type=float, default=1.6)
    parser.add_argument("--cloud-frame", default="livox_frame")
    parser.add_argument("--world-frame", default="camera_init")
    parser.add_argument("--odom-child-frame", default="aft_mapped")
    parser.add_argument("--strict-frames", action="store_true")
    parser.add_argument("--max-cloud-odom-dt-s", type=float, default=0.20)
    parser.add_argument("--publish-hz", type=float, default=5.0)
    parser.add_argument("--window-sec", type=float, default=1.5)

    parser.add_argument("--min-range-m", type=float, default=0.4)
    parser.add_argument("--max-range-m", type=float, default=12.0)
    parser.add_argument("--max-raw-points", type=int, default=60000)
    parser.add_argument("--voxel-size-m", type=float, default=0.06)
    parser.add_argument("--cluster-grid-m", type=float, default=0.20)
    parser.add_argument("--cluster-tolerance-m", type=float, default=0.35)
    parser.add_argument("--max-people", type=int, default=12)

    parser.add_argument("--auto-floor", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--floor-z", type=float, default=0.0)
    parser.add_argument("--floor-percentile", type=float, default=8.0)
    parser.add_argument("--floor-update-alpha", type=float, default=0.15)
    parser.add_argument("--height-filter-min-m", type=float, default=0.05)
    parser.add_argument("--height-filter-max-m", type=float, default=2.35)
    parser.add_argument("--world-x-min", type=float, default=None)
    parser.add_argument("--world-x-max", type=float, default=None)
    parser.add_argument("--world-y-min", type=float, default=None)
    parser.add_argument("--world-y-max", type=float, default=None)

    parser.add_argument("--min-cluster-points", type=int, default=18)
    parser.add_argument("--good-cluster-points", type=float, default=120.0)
    parser.add_argument("--min-person-height-m", type=float, default=0.75)
    parser.add_argument("--max-person-height-m", type=float, default=2.25)
    parser.add_argument("--expected-person-height-m", type=float, default=1.65)
    parser.add_argument("--max-person-width-m", type=float, default=1.25)
    parser.add_argument("--min-top-height-m", type=float, default=0.95)
    parser.add_argument("--max-base-height-m", type=float, default=0.85)
    parser.add_argument("--vertical-bins", type=int, default=6)
    parser.add_argument("--min-vertical-coverage", type=float, default=0.40)
    parser.add_argument("--good-vertical-coverage", type=float, default=0.70)

    parser.add_argument("--track-match-m", type=float, default=0.75)
    parser.add_argument("--track-ttl-s", type=float, default=2.5)
    parser.add_argument("--track-smoothing-alpha", type=float, default=0.65)
    return parser


def main():
    parser = build_arg_parser()
    args = parser.parse_args()
    if not Path(args.point_lio_config).exists():
        parser.error(f"--point-lio-config does not exist: {args.point_lio_config}")

    maybe_start_point_lio(args)
    rclpy.init()
    node = LidarPersonDetector(args)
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
