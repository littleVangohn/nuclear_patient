from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np


@dataclass
class Detection:
    bbox: tuple  # (x1, y1, x2, y2)
    confidence: float
    class_id: int = 0


@dataclass
class TrackedTarget:
    track_id: int
    bbox: tuple  # (x1, y1, x2, y2)
    confidence: float = 0.0
    velocity: tuple = (0.0, 0.0)
    age: int = 0
    time_since_update: int = 0


@dataclass
class IdentityResult:
    person_id: int | None
    name: str
    role: str  # "医护人员" / "隔离患者" / "未授权人员"
    confidence: float
    embedding: np.ndarray | None = field(default=None, repr=False)
    status: str = "unknown"  # unknown / candidate / confirmed / rejected
    evidence_count: int = 0
    quality: float = 0.0
    margin: float = 0.0


@dataclass
class FusedTarget:
    track_id: int
    bbox: tuple
    identity: IdentityResult
    distance_m: float
    position_2d: tuple  # 画面中心点 (cx, cy)
    detector_confidence: float = 0.0
    alert_level: str = "normal"  # normal / warning / critical
    dose_rate_uSv_h: float = 0.0
    incremental_dose_uSv: float = 0.0
    contact_duration_s: float = 0.0
    cumulative_dose_uSv: float = 0.0
    fusion_confidence: float = 0.0
    radionuclide: str = ""
    activity_mbq: float = 0.0
    dose_method: str = "global_fallback"
    dose_confidence: str = "low"
    source_track_id: int | None = None
    source_name: str = ""
    position_world_m: tuple[float, float, float] | None = None
    position_lidar_m: tuple[float, float, float] | None = None
    lidar_point_count: int = 0


@dataclass
class FrameResult:
    annotated_frame: np.ndarray
    targets: list
    alerts: list
    timestamp: float
    fps: float
