from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

from database.models import FusedTarget
from fusion.mock_lidar import MockLiDARSource


@dataclass(frozen=True)
class LiDARTarget:
    target_id: int | None
    timestamp: float
    distance_m: float
    angle_deg: float | None = None
    x_m: float | None = None
    y_m: float | None = None
    z_m: float | None = None
    confidence: float = 1.0
    distance_std_m: float = 0.03


@dataclass(frozen=True)
class FusionCalibration:
    camera_intrinsic: list[list[float]] | None = None
    camera_to_lidar_extrinsic: list[list[float]] | None = None
    floor_plane: tuple[float, float, float, float] | None = None
    time_offset_s: float = 0.0


class LiDARFusionInterface:
    """Stable boundary for the teammate's LiDAR module.

    Real LiDAR adapters should expose a latest_targets() method returning
    LiDARTarget objects in LiDAR coordinates. This visual module owns camera
    tracks and only consumes calibrated distance/fusion confidence.
    """

    def __init__(self, mode: str = "mock", config: dict | None = None):
        self.mode = mode
        config = config or {}
        self.calibration = FusionCalibration(**config.get("calibration", {})) if config.get("calibration") else FusionCalibration()
        self._config = config
        self._bridge_dir = Path(config.get("bridge_dir", "data/lidar_bridge"))
        self._measurements_path = Path(config.get("measurements_path", self._bridge_dir / "measurements.json"))
        self._max_measurement_age_s = float(config.get("max_measurement_age_s", 0.7))
        self._last_measurements_mtime = 0.0
        self._last_measurements: dict[int, dict] = {}

        if mode == "mock":
            mock_range = config.get("mock_range", [0.5, 15.0])
            self._source = MockLiDARSource(distance_range=tuple(mock_range))
        else:
            self._source = MockLiDARSource()

    def fuse_targets(self, targets: list[FusedTarget], frame_height: int) -> list[FusedTarget]:
        if self.mode in {"camera_projected", "projected", "file"}:
            measurements = self._read_measurements()
            now = time.time()
            for target in targets:
                measurement = measurements.get(target.track_id)
                if measurement and now - float(measurement.get("timestamp", 0.0)) <= self._max_measurement_age_s:
                    self._apply_measurement(target, measurement)
                else:
                    target.distance_m = 0.0
                    target.fusion_confidence = 0.0
                    target.lidar_point_count = 0
                    target.position_world_m = None
                    target.position_lidar_m = None
            return targets

        for target in targets:
            measurement = self._measure_for_camera_track(target, frame_height)
            target.distance_m = measurement.distance_m
            target.fusion_confidence = measurement.confidence
        return targets

    def _read_measurements(self) -> dict[int, dict]:
        try:
            stat = self._measurements_path.stat()
        except OSError:
            return self._last_measurements
        if stat.st_mtime == self._last_measurements_mtime:
            return self._last_measurements
        try:
            payload = json.loads(self._measurements_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return self._last_measurements

        measurements = {}
        for item in payload.get("targets", []):
            try:
                track_id = int(item["track_id"])
            except (KeyError, TypeError, ValueError):
                continue
            measurements[track_id] = item
        self._last_measurements_mtime = stat.st_mtime
        self._last_measurements = measurements
        return measurements

    def _apply_measurement(self, target: FusedTarget, measurement: dict):
        target.distance_m = float(measurement.get("distance_m", 0.0) or 0.0)
        target.fusion_confidence = float(measurement.get("confidence", 0.0) or 0.0)
        target.lidar_point_count = int(measurement.get("point_count", 0) or 0)

        world = measurement.get("center_world_m")
        if isinstance(world, list) and len(world) >= 3:
            target.position_world_m = tuple(float(v) for v in world[:3])
        lidar = measurement.get("center_lidar_m")
        if isinstance(lidar, list) and len(lidar) >= 3:
            target.position_lidar_m = tuple(float(v) for v in lidar[:3])

    def _measure_for_camera_track(self, target: FusedTarget, frame_height: int) -> LiDARTarget:
        distance = self._source.get_distance(
            track_id=target.track_id,
            bbox=target.bbox,
            frame_height=frame_height,
        )
        return LiDARTarget(
            target_id=target.track_id,
            timestamp=time.time(),
            distance_m=distance,
            confidence=0.62 if self.mode == "mock" else 0.9,
            distance_std_m=0.05 if self.mode == "mock" else 0.03,
        )

    def get_target_data_for_export(self, targets: list[FusedTarget]) -> list[dict]:
        return [
            {
                "track_id": t.track_id,
                "bbox": t.bbox,
                "identity_name": t.identity.name,
                "identity_role": t.identity.role,
                "identity_confidence": t.identity.confidence,
                "identity_status": t.identity.status,
                "distance_m": t.distance_m,
                "position_2d": t.position_2d,
                "fusion_confidence": t.fusion_confidence,
                "position_world_m": t.position_world_m,
                "position_lidar_m": t.position_lidar_m,
                "lidar_point_count": t.lidar_point_count,
                "dose_rate_uSv_h": t.dose_rate_uSv_h,
                "cumulative_dose_uSv": t.cumulative_dose_uSv,
                "alert_level": t.alert_level,
            }
            for t in targets
        ]
