from __future__ import annotations

import os
import time
import uuid
from datetime import datetime

import cv2
import numpy as np

from core.detector import PersonDetector
from core.radiation import profile_dose_rate_uSv_h
from core.recognizer import FaceRecognizer
from core.reid import ReIDManager
from core.tracker import MultiObjectTracker
from database.face_db import FaceDatabase
from database.models import Detection, FusedTarget, FrameResult, IdentityResult, TrackedTarget


UNKNOWN_ROLE = "未授权人员"
PATIENT_ROLES = {"隔离患者", "出院限制期患者"}


class VisionPipeline:
    def __init__(self, config: dict, db: FaceDatabase):
        det_cfg = config.get("detection", {})
        trk_cfg = config.get("tracking", {})
        rec_cfg = config.get("recognition", {})
        reid_cfg = config.get("reid", {})
        rad_cfg = config.get("radiation", {})
        sys_cfg = config.get("system", {})
        alert_cfg = config.get("alerts", {})
        evidence_cfg = config.get("evidence", {})

        self.db = db
        self.detector = PersonDetector(
            model_path=det_cfg.get("model", "yolov8n.pt"),
            confidence=det_cfg.get("confidence", 0.5),
            device=det_cfg.get("device", "cuda:0"),
            min_box_confidence=det_cfg.get("min_box_confidence", 0.62),
            min_height_ratio=det_cfg.get("min_height_ratio", 0.16),
            min_area_ratio=det_cfg.get("min_area_ratio", 0.012),
            min_aspect_ratio=det_cfg.get("min_aspect_ratio", 1.15),
            max_aspect_ratio=det_cfg.get("max_aspect_ratio", 4.8),
            ignore_zones=det_cfg.get("ignore_zones", []),
            imgsz=det_cfg.get("imgsz"),
            max_detections=det_cfg.get("max_detections", 6),
            allow_close_seated=det_cfg.get("allow_close_seated", False),
        )
        self.tracker = MultiObjectTracker(
            max_age=trk_cfg.get("max_age", 30),
            min_hits=trk_cfg.get("min_hits", 3),
            iou_threshold=trk_cfg.get("iou_threshold", 0.3),
            display_max_age=trk_cfg.get("display_max_age", 2),
            high_confidence_display=trk_cfg.get("high_confidence_display", 0.9),
        )
        self.recognizer = FaceRecognizer(
            model_name=rec_cfg.get("model", "buffalo_l"),
            db=db,
            quality_threshold=rec_cfg.get("quality_threshold", 0.62),
            face_size_min=rec_cfg.get("face_size_min", 40),
            det_size=rec_cfg.get("det_size", 320),
        )
        self.reid = ReIDManager(
            cache_size=reid_cfg.get("cache_size", 100),
            match_threshold=reid_cfg.get("match_threshold", 0.5),
            max_lost_age=reid_cfg.get("max_lost_age", 150),
        )
        self._appearance_enabled = bool(reid_cfg.get("appearance_enabled", True))
        self._appearance_ttl_s = float(reid_cfg.get("appearance_ttl_s", 3600))
        self._appearance_match_threshold = float(reid_cfg.get("appearance_match_threshold", 0.82))
        self._appearance_single_match_threshold = float(
            reid_cfg.get("appearance_single_match_threshold", 0.70)
        )
        self._appearance_margin = float(reid_cfg.get("appearance_margin", 0.06))
        self._appearance_min_detector_confidence = float(
            reid_cfg.get("appearance_min_detector_confidence", 0.74)
        )
        self._appearance_update_alpha = float(reid_cfg.get("appearance_update_alpha", 0.25))

        self.match_threshold = rec_cfg.get("match_threshold", 0.58)
        self.confirmation_frames = rec_cfg.get("confirmation_frames", 3)
        self._recognition_interval = rec_cfg.get("recognition_interval", 6)
        self._face_guided_detection = bool(rec_cfg.get("face_guided_detection", False))
        self._full_frame_recognition_fallback = bool(rec_cfg.get("full_frame_fallback", True))
        self._head_geometry_guard = bool(rec_cfg.get("head_geometry_guard", True))
        self._head_max_center_y = float(rec_cfg.get("head_max_center_y", 0.58))
        self._head_min_width_ratio = float(rec_cfg.get("head_min_width_ratio", 0.08))
        self._head_max_width_ratio = float(rec_cfg.get("head_max_width_ratio", 0.55))
        self._head_max_x_offset_ratio = float(rec_cfg.get("head_max_x_offset_ratio", 0.36))
        self._identity_grace_s = float(rec_cfg.get("identity_grace_s", 1.2))
        self._identity_grace_iou = float(rec_cfg.get("identity_grace_iou", 0.06))
        self.radionuclide = rad_cfg.get("default_radionuclide", "I-131")
        self.activity_mbq = float(rad_cfg.get("default_activity_mbq", 5550))
        self.attenuation_factor = float(rad_cfg.get("attenuation_factor", 1.0))
        self.near_contact_distance_m = float(rad_cfg.get("near_contact_distance_m", 1.0))
        self.alert_cooldown_s = float(alert_cfg.get("cooldown_seconds", 30))
        self.unknown_alert_grace_s = float(alert_cfg.get("unknown_alert_grace_s", 2.5))
        data_dir = sys_cfg.get("data_dir", "data")
        self.evidence_dir = os.path.join(data_dir, "evidence")
        os.makedirs(self.evidence_dir, exist_ok=True)
        self.evidence_capture_enabled = bool(evidence_cfg.get("capture_enabled", True))
        self.evidence_blur_faces = bool(evidence_cfg.get("blur_faces", True))
        self.evidence_blur_kernel = int(evidence_cfg.get("blur_kernel", 61))
        cascade_path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
        self._privacy_face_cascade = cv2.CascadeClassifier(cascade_path)

        self._fps_counter = _FPSCounter()
        self._frame_count = 0
        self._locked_identities: dict[int, IdentityResult] = {}
        self._identity_votes: dict[int, dict[int, dict]] = {}
        self._profile_cache: dict[int, dict | None] = {}
        self._last_seen_ts: dict[int, float] = {}
        self._track_first_seen_ts: dict[int, float] = {}
        self._cumulative_dose: dict[int, float] = {}
        self._last_contact_log_ts: dict[int, float] = {}
        self._last_alert_ts: dict[tuple[str, int], float] = {}
        self._active_track_ids: set[int] = set()
        self._recent_confirmed_identities: dict[int, dict] = {}
        self._appearance_memory: dict[int, dict] = {}

    def process_frame(self, frame: np.ndarray) -> FrameResult:
        self._fps_counter.tick()
        self._frame_count += 1
        timestamp = time.time()

        detections = self.detector.detect(frame)
        detections = self._augment_detections_with_faces(frame, detections)
        tracked = self.tracker.update(detections)
        active_ids = {t.track_id for t in tracked}
        self._active_track_ids = active_ids
        self.reid.cleanup_tracks(active_ids)
        self._cleanup_track_memory(active_ids)

        targets: list[FusedTarget] = []
        unidentified: list[TrackedTarget] = []
        tracked_count = len(tracked)
        for target in tracked:
            self._track_first_seen_ts.setdefault(target.track_id, timestamp)
            identity = self._resolve_identity(target, frame, timestamp, tracked_count)
            if identity.person_id is not None and identity.status == "confirmed":
                self._remember_recent_identity(identity, target.bbox, frame, timestamp)
            if identity.person_id is None or identity.status != "confirmed":
                unidentified.append(target)
            cx = int((target.bbox[0] + target.bbox[2]) / 2)
            cy = int((target.bbox[1] + target.bbox[3]) / 2)
            targets.append(FusedTarget(
                track_id=target.track_id,
                bbox=target.bbox,
                identity=identity,
                distance_m=0.0,
                position_2d=(cx, cy),
                detector_confidence=target.confidence,
                alert_level="normal",
            ))

        if self._frame_count % self._recognition_interval == 0 and unidentified:
            self._do_recognition(frame, unidentified)

        return FrameResult(frame, targets, [], timestamp, self._fps_counter.fps)

    def finalize_fused_targets(self, targets: list[FusedTarget], timestamp: float) -> list[dict]:
        self._update_contact_metrics(targets, timestamp)
        alerts = self._check_alerts(targets, timestamp)
        self._log_contact_events(targets, timestamp)
        return alerts

    def record_alert_evidence(self, alerts: list[dict], frame: np.ndarray) -> list[dict]:
        if not alerts:
            return alerts
        for alert in alerts:
            screenshot_path = self._save_evidence_frame(frame, alert)
            alert["screenshot_path"] = screenshot_path
            alert["screenshot_url"] = f"/evidence/{os.path.basename(screenshot_path)}" if screenshot_path else ""
            self.db.add_alert(
                track_id=alert.get("track_id"),
                person_name=alert.get("name", ""),
                role=alert.get("role"),
                alert_type=alert.get("type", "unknown"),
                alert_level=alert.get("alert_level", "warning"),
                distance=alert.get("distance_m"),
                dose_rate_uSv_h=alert.get("dose_rate_uSv_h", 0.0),
                duration_s=alert.get("duration_s", 0.0),
                cumulative_dose_uSv=alert.get("cumulative_dose_uSv", 0.0),
                radionuclide=alert.get("radionuclide"),
                source_name=alert.get("source_name"),
                dose_method=alert.get("dose_method"),
                dose_confidence=alert.get("dose_confidence"),
                message=alert.get("message"),
                screenshot_path=screenshot_path,
            )
        return alerts

    def _resolve_identity(
        self,
        target: TrackedTarget,
        frame: np.ndarray,
        timestamp: float,
        tracked_count: int,
    ) -> IdentityResult:
        if target.track_id in self._locked_identities:
            return self._locked_identities[target.track_id]
        identity = self.reid.update(target.track_id, None, None)
        if identity.person_id is not None and identity.status == "confirmed":
            self._locked_identities[target.track_id] = identity
            self._remember_recent_identity(identity, target.bbox, frame, timestamp)
            return identity
        recent_identity = self._recent_identity_for_target(target, timestamp, tracked_count)
        if recent_identity is not None:
            self._locked_identities[target.track_id] = recent_identity
            return recent_identity
        appearance_identity = self._appearance_identity_for_target(target, frame, timestamp, tracked_count)
        if appearance_identity is not None:
            self._locked_identities[target.track_id] = appearance_identity
            return appearance_identity
        return identity

    def _do_recognition(self, frame: np.ndarray, targets: list[TrackedTarget]):
        full_frame_faces: list[dict] | None = None
        for target in targets:
            target_face = self.recognizer.extract_best_face_from_crop(frame, target.bbox)
            if target_face is not None and not self._face_geometry_valid_for_target(target_face["bbox"], target.bbox):
                target_face = None
            embedding = target_face["embedding"] if target_face is not None else None
            identity = self.recognizer.identify(embedding, threshold=self.match_threshold) if embedding is not None else None

            if self._full_frame_recognition_fallback and (identity is None or identity.person_id is None):
                if full_frame_faces is None:
                    full_frame_faces = self.recognizer.extract_faces(frame, max_faces=8)
                fallback_face = self._match_face_to_target(full_frame_faces, target)
                if fallback_face is not None:
                    embedding = fallback_face["embedding"]
                    identity = self.recognizer.identify(embedding, threshold=self.match_threshold)

            if identity is None:
                continue
            identity = self._confirm_identity(target.track_id, identity)
            self.reid.update(target.track_id, embedding, identity)
            self.db.add_recognition_event(target.track_id, identity)
            if identity.person_id is not None and identity.status == "confirmed":
                self._locked_identities[target.track_id] = identity
                self._remember_recent_identity(identity, target.bbox, frame, time.time())

    def _augment_detections_with_faces(self, frame: np.ndarray, detections: list[Detection]) -> list[Detection]:
        if not self._face_guided_detection:
            return detections
        if detections and self._frame_count % self._recognition_interval != 0:
            return detections

        faces = self.recognizer.extract_faces(frame, max_faces=6)
        if not faces:
            return detections

        augmented = list(detections)
        for face in faces:
            if face.get("quality", 0.0) < max(0.58, self.recognizer.quality_threshold - 0.04):
                continue
            if self._face_has_detection(face["bbox"], augmented):
                continue
            augmented.append(Detection(
                bbox=self._person_bbox_from_face(face["bbox"], frame.shape),
                confidence=max(float(face.get("det_score", 0.0)), float(face.get("quality", 0.0))),
                class_id=0,
            ))
        return augmented

    def _face_has_detection(self, face_bbox: tuple, detections: list[Detection]) -> bool:
        fx1, fy1, fx2, fy2 = [float(v) for v in face_bbox]
        cx = (fx1 + fx2) / 2.0
        cy = (fy1 + fy2) / 2.0
        for det in detections:
            x1, y1, x2, y2 = [float(v) for v in det.bbox]
            w = max(1.0, x2 - x1)
            h = max(1.0, y2 - y1)
            if (x1 - 0.15 * w) <= cx <= (x2 + 0.15 * w) and (y1 - 0.12 * h) <= cy <= (y2 + 0.08 * h):
                return True
        return False

    def _person_bbox_from_face(self, face_bbox: tuple, frame_shape: tuple) -> tuple:
        fx1, fy1, fx2, fy2 = [float(v) for v in face_bbox]
        frame_h, frame_w = frame_shape[:2]
        face_w = max(1.0, fx2 - fx1)
        face_h = max(1.0, fy2 - fy1)
        cx = (fx1 + fx2) / 2.0
        x1 = cx - face_w * 1.35
        x2 = cx + face_w * 1.35
        y1 = fy1 - face_h * 0.35
        y2 = fy2 + face_h * 2.15
        return (
            max(0.0, x1),
            max(0.0, y1),
            min(float(frame_w - 1), x2),
            min(float(frame_h - 1), y2),
        )

    def _match_face_to_target(self, faces: list[dict], target: TrackedTarget) -> dict | None:
        matches = []
        for face in faces:
            if face.get("quality", 0.0) < max(0.45, self.recognizer.quality_threshold - 0.17):
                continue
            if self._face_overlaps_target(face["bbox"], target.bbox) and self._face_geometry_valid_for_target(face["bbox"], target.bbox):
                matches.append(face)
        if not matches:
            return None
        tx = (target.bbox[0] + target.bbox[2]) / 2.0
        ty = target.bbox[1] + (target.bbox[3] - target.bbox[1]) * 0.22
        return max(matches, key=lambda face: self._face_target_score(face, tx, ty))

    def _face_overlaps_target(self, face_bbox: tuple, target_bbox: tuple) -> bool:
        fx1, fy1, fx2, fy2 = [float(v) for v in face_bbox]
        tx1, ty1, tx2, ty2 = [float(v) for v in target_bbox]
        tw = max(1.0, tx2 - tx1)
        th = max(1.0, ty2 - ty1)
        ex1 = tx1 - tw * 0.18
        ex2 = tx2 + tw * 0.18
        ey1 = ty1 - th * 0.12
        ey2 = ty2 + th * 0.08
        cx = (fx1 + fx2) / 2.0
        cy = (fy1 + fy2) / 2.0
        return ex1 <= cx <= ex2 and ey1 <= cy <= ey2

    def _face_geometry_valid_for_target(self, face_bbox: tuple, target_bbox: tuple) -> bool:
        if not self._head_geometry_guard:
            return True

        fx1, fy1, fx2, fy2 = [float(v) for v in face_bbox]
        tx1, ty1, tx2, ty2 = [float(v) for v in target_bbox]
        tw = max(1.0, tx2 - tx1)
        th = max(1.0, ty2 - ty1)
        fw = max(1.0, fx2 - fx1)
        fh = max(1.0, fy2 - fy1)
        face_cx = (fx1 + fx2) / 2.0
        face_cy = (fy1 + fy2) / 2.0
        target_cx = (tx1 + tx2) / 2.0

        y_ratio = (face_cy - ty1) / th
        width_ratio = fw / tw
        height_ratio = fh / th
        x_offset_ratio = abs(face_cx - target_cx) / tw

        if y_ratio < -0.08 or y_ratio > self._head_max_center_y:
            return False
        if width_ratio < self._head_min_width_ratio or width_ratio > self._head_max_width_ratio:
            return False
        if height_ratio < 0.05 or height_ratio > 0.45:
            return False
        if x_offset_ratio > self._head_max_x_offset_ratio:
            return False
        return True

    def _face_target_score(self, face: dict, target_head_x: float, target_head_y: float) -> float:
        fx1, fy1, fx2, fy2 = [float(v) for v in face["bbox"]]
        cx = (fx1 + fx2) / 2.0
        cy = (fy1 + fy2) / 2.0
        distance = float(np.hypot(cx - target_head_x, cy - target_head_y))
        return float(face.get("quality", 0.0)) * 3.0 - distance / 500.0

    def _confirm_identity(self, track_id: int, identity: IdentityResult) -> IdentityResult:
        if identity.person_id is None:
            return identity
        votes = self._identity_votes.setdefault(track_id, {})
        record = votes.setdefault(identity.person_id, {"count": 0, "best": identity})
        record["count"] += 1
        if identity.confidence > record["best"].confidence:
            record["best"] = identity

        best_person_id, best_record = max(votes.items(), key=lambda item: item[1]["count"])
        if best_person_id != identity.person_id:
            identity.status = "candidate"
            return identity
        if best_record["count"] >= self.confirmation_frames:
            confirmed = best_record["best"]
            if self._identity_claimed_by_other_track(track_id, confirmed.person_id):
                identity.status = "candidate"
                identity.evidence_count = best_record["count"]
                return identity
            confirmed.status = "confirmed"
            confirmed.evidence_count = best_record["count"]
            return confirmed
        identity.status = "candidate"
        identity.evidence_count = best_record["count"]
        return identity

    def _identity_claimed_by_other_track(self, track_id: int, person_id: int | None) -> bool:
        if person_id is None:
            return False
        for other_track_id, locked_identity in self._locked_identities.items():
            if other_track_id == track_id or other_track_id not in self._active_track_ids:
                continue
            if locked_identity.person_id == person_id:
                return True
        return False

    def _remember_recent_identity(
        self,
        identity: IdentityResult,
        bbox: tuple,
        frame: np.ndarray | None,
        timestamp: float,
    ):
        if identity.person_id is None or identity.status != "confirmed":
            return
        self._recent_confirmed_identities[identity.person_id] = {
            "identity": identity,
            "bbox": tuple(float(v) for v in bbox),
            "timestamp": timestamp,
        }
        self._remember_appearance(identity, bbox, frame, timestamp)
        self._prune_recent_identities(timestamp)

    def _recent_identity_for_target(
        self,
        target: TrackedTarget,
        timestamp: float,
        tracked_count: int,
    ) -> IdentityResult | None:
        if self._identity_grace_s <= 0 or tracked_count != 1:
            return None
        self._prune_recent_identities(timestamp)
        if len(self._recent_confirmed_identities) != 1:
            return None

        record = next(iter(self._recent_confirmed_identities.values()))
        age_s = timestamp - float(record["timestamp"])
        if age_s < 0 or age_s > self._identity_grace_s:
            return None
        if self._bbox_iou(record["bbox"], target.bbox) < self._identity_grace_iou:
            return None
        identity = record["identity"]
        return IdentityResult(
            person_id=identity.person_id,
            name=identity.name,
            role=identity.role,
            confidence=identity.confidence,
            embedding=identity.embedding,
            status="confirmed",
            evidence_count=identity.evidence_count,
            quality=identity.quality,
            margin=identity.margin,
        )

    def _prune_recent_identities(self, timestamp: float):
        stale = [
            person_id for person_id, record in self._recent_confirmed_identities.items()
            if timestamp - float(record["timestamp"]) > self._identity_grace_s
        ]
        for person_id in stale:
            self._recent_confirmed_identities.pop(person_id, None)
        stale_appearance = [
            person_id for person_id, record in self._appearance_memory.items()
            if timestamp - float(record["timestamp"]) > self._appearance_ttl_s
        ]
        for person_id in stale_appearance:
            self._appearance_memory.pop(person_id, None)

    def _remember_appearance(
        self,
        identity: IdentityResult,
        bbox: tuple,
        frame: np.ndarray | None,
        timestamp: float,
    ):
        if not self._appearance_enabled or frame is None or identity.person_id is None:
            return
        feature = self._extract_appearance_feature(frame, bbox)
        if feature is None:
            return
        previous = self._appearance_memory.get(identity.person_id)
        if previous is not None:
            alpha = max(0.0, min(1.0, self._appearance_update_alpha))
            feature = self._normalize_vector(
                (1.0 - alpha) * previous["feature"] + alpha * feature
            )
        self._appearance_memory[identity.person_id] = {
            "identity": identity,
            "feature": feature,
            "timestamp": timestamp,
        }

    def _appearance_identity_for_target(
        self,
        target: TrackedTarget,
        frame: np.ndarray,
        timestamp: float,
        tracked_count: int,
    ) -> IdentityResult | None:
        if not self._appearance_enabled or not self._appearance_memory:
            return None
        if target.confidence < self._appearance_min_detector_confidence:
            return None
        self._prune_recent_identities(timestamp)
        feature = self._extract_appearance_feature(frame, target.bbox)
        if feature is None:
            return None

        ranked = []
        for record in self._appearance_memory.values():
            score = float(np.dot(feature, record["feature"]))
            ranked.append((score, record["identity"]))
        ranked.sort(key=lambda item: item[0], reverse=True)
        if not ranked:
            return None

        best_score, best_identity = ranked[0]
        second_score = ranked[1][0] if len(ranked) > 1 else 0.0
        single_target_single_profile = tracked_count == 1 and len(ranked) == 1
        threshold = (
            self._appearance_single_match_threshold
            if single_target_single_profile
            else self._appearance_match_threshold
        )
        if best_score < threshold:
            return None
        if not single_target_single_profile and best_score - second_score < self._appearance_margin:
            return None
        return IdentityResult(
            person_id=best_identity.person_id,
            name=best_identity.name,
            role=best_identity.role,
            confidence=min(float(best_identity.confidence or 0.0), best_score),
            embedding=best_identity.embedding,
            status="confirmed",
            evidence_count=best_identity.evidence_count,
            quality=best_identity.quality,
            margin=max(float(best_identity.margin or 0.0), best_score - second_score),
        )

    def _extract_appearance_feature(self, frame: np.ndarray, bbox: tuple) -> np.ndarray | None:
        x1, y1, x2, y2 = [int(v) for v in bbox]
        frame_h, frame_w = frame.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(frame_w, x2), min(frame_h, y2)
        w = x2 - x1
        h = y2 - y1
        if w < 35 or h < 90:
            return None

        # Use torso and lower-body color distribution, avoiding head, hands,
        # and background-heavy borders. This is an auxiliary cue only.
        inner_x1 = x1 + int(w * 0.18)
        inner_x2 = x2 - int(w * 0.18)
        upper = (
            inner_x1,
            y1 + int(h * 0.20),
            inner_x2,
            y1 + int(h * 0.58),
        )
        lower = (
            inner_x1,
            y1 + int(h * 0.55),
            inner_x2,
            y1 + int(h * 0.88),
        )

        parts = []
        for roi in (upper, lower):
            feature = self._appearance_histogram(frame, roi)
            if feature is not None:
                parts.append(feature)
        if not parts:
            return None
        return self._normalize_vector(np.concatenate(parts))

    def _appearance_histogram(self, frame: np.ndarray, roi: tuple) -> np.ndarray | None:
        x1, y1, x2, y2 = [int(v) for v in roi]
        if x2 <= x1 or y2 <= y1:
            return None
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return None
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
        return self._normalize_vector(hist.flatten().astype(np.float32))

    @staticmethod
    def _normalize_vector(vector: np.ndarray) -> np.ndarray:
        vector = vector.astype(np.float32)
        return vector / (float(np.linalg.norm(vector)) + 1e-8)

    @staticmethod
    def _bbox_iou(a: tuple, b: tuple) -> float:
        ax1, ay1, ax2, ay2 = [float(v) for v in a]
        bx1, by1, bx2, by2 = [float(v) for v in b]
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
        area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
        return inter / max(1e-8, area_a + area_b - inter)

    def _update_contact_metrics(self, targets: list[FusedTarget], timestamp: float):
        patient_sources = [
            target
            for target in targets
            if target.identity.role in PATIENT_ROLES and self._has_lidar_position(target)
        ]
        for target in targets:
            last_ts = self._last_seen_ts.get(target.track_id, timestamp)
            duration_s = max(0.0, min(2.0, timestamp - last_ts))
            self._last_seen_ts[target.track_id] = timestamp
            target.contact_duration_s = 0.0

            if not self._has_lidar_position(target):
                self._mark_waiting_for_lidar(target)
                continue

            target.contact_duration_s = duration_s

            if target.identity.role in PATIENT_ROLES:
                self._apply_patient_source_dose(target)
            else:
                self._apply_recipient_dose(target, patient_sources)

            dose = target.dose_rate_uSv_h * duration_s / 3600.0
            target.incremental_dose_uSv = dose
            self._cumulative_dose[target.track_id] = self._cumulative_dose.get(target.track_id, 0.0) + dose
            target.cumulative_dose_uSv = self._cumulative_dose[target.track_id]

    @staticmethod
    def _has_lidar_position(target: FusedTarget) -> bool:
        return (
            target.fusion_confidence > 0.0
            and target.lidar_point_count > 0
            and target.position_world_m is not None
        )

    def _mark_waiting_for_lidar(self, target: FusedTarget):
        target.dose_rate_uSv_h = 0.0
        target.radionuclide = ""
        target.activity_mbq = 0.0
        target.dose_method = "waiting_lidar"
        target.dose_confidence = "none"
        target.source_track_id = None
        target.source_name = ""

    def _apply_patient_source_dose(self, target: FusedTarget):
        profile = self._get_identity_profile(target.identity)
        dose_rate, meta = profile_dose_rate_uSv_h(
            profile=profile,
            distance_m=max(0.3, target.distance_m),
            fallback_radionuclide=self.radionuclide,
            fallback_activity_mbq=self.activity_mbq,
            fallback_attenuation_factor=self.attenuation_factor,
        )
        target.dose_rate_uSv_h = dose_rate
        target.radionuclide = meta["radionuclide"]
        target.activity_mbq = meta["activity_mbq"]
        target.dose_method = meta["method"]
        target.dose_confidence = meta["confidence"]
        target.source_track_id = target.track_id
        target.source_name = target.identity.name

    def _apply_recipient_dose(self, target: FusedTarget, patient_sources: list[FusedTarget]):
        if not patient_sources:
            target.dose_rate_uSv_h = 0.0
            target.radionuclide = ""
            target.activity_mbq = 0.0
            target.dose_method = "no_source"
            target.dose_confidence = "high"
            return

        contributions = []
        for source in patient_sources:
            separation = self._estimate_target_separation_m(target, source)
            if separation is None:
                continue
            profile = self._get_identity_profile(source.identity)
            dose_rate, meta = profile_dose_rate_uSv_h(
                profile=profile,
                distance_m=separation,
                fallback_radionuclide=self.radionuclide,
                fallback_activity_mbq=self.activity_mbq,
                fallback_attenuation_factor=self.attenuation_factor,
            )
            contributions.append((dose_rate, source, meta, separation))

        if not contributions:
            target.dose_rate_uSv_h = 0.0
            target.radionuclide = ""
            target.activity_mbq = 0.0
            target.dose_method = "waiting_lidar"
            target.dose_confidence = "none"
            target.source_track_id = None
            target.source_name = ""
            return

        total_rate = sum(item[0] for item in contributions)
        primary = max(contributions, key=lambda item: item[0])
        target.dose_rate_uSv_h = total_rate
        target.radionuclide = primary[2]["radionuclide"]
        target.activity_mbq = primary[2]["activity_mbq"]
        target.dose_method = "source_recipient"
        target.dose_confidence = primary[2]["confidence"]
        target.source_track_id = primary[1].track_id
        target.source_name = primary[1].identity.name

    def _estimate_target_separation_m(self, a: FusedTarget, b: FusedTarget) -> float | None:
        if a.position_world_m is not None and b.position_world_m is not None:
            ax, ay, _ = a.position_world_m
            bx, by, _ = b.position_world_m
            return max(0.3, float(np.hypot(ax - bx, ay - by)))
        return None

    def _check_alerts(self, targets: list[FusedTarget], timestamp: float) -> list[dict]:
        alerts = []
        for target in targets:
            if not self._has_lidar_position(target):
                continue
            role = target.identity.role
            if role == "隔离患者":
                target.alert_level = "critical"
                alerts.append(self._alert_payload({
                    "type": "patient_violation",
                    "track_id": target.track_id,
                    "name": target.identity.name,
                    "message": f"[严重] 隔离患者[{target.identity.name}]离开隔离区域，当前估算剂量率 {target.dose_rate_uSv_h:.1f} uSv/h",
                }, target, timestamp))
            elif role == "出院限制期患者":
                if target.dose_rate_uSv_h >= 25 or target.distance_m < 2.0:
                    target.alert_level = "warning"
                    alerts.append(self._alert_payload({
                        "type": "discharged_patient_contact",
                        "track_id": target.track_id,
                        "name": target.identity.name,
                        "message": f"[随访] 出院限制期患者[{target.identity.name}]出现，按个人档案估算 {target.dose_rate_uSv_h:.1f} uSv/h",
                    }, target, timestamp))
            elif role == UNKNOWN_ROLE:
                if target.detector_confidence < 0.72:
                    continue
                first_seen = self._track_first_seen_ts.get(target.track_id, timestamp)
                if timestamp - first_seen < self.unknown_alert_grace_s:
                    continue
                target.alert_level = "critical" if target.distance_m < 3.0 else "warning"
                alerts.append(self._alert_payload({
                    "type": "unauthorized_close" if target.distance_m < 3.0 else "unauthorized",
                    "track_id": target.track_id,
                    "name": "未知人员",
                    "message": f"[警告] 未授权人员[Track#{target.track_id}]进入监控区域，距离 {target.distance_m:.1f} m",
                }, target, timestamp))
            elif role == "医护人员" and target.distance_m < self.near_contact_distance_m:
                target.alert_level = "warning"
                alerts.append(self._alert_payload({
                    "type": "staff_close_contact",
                    "track_id": target.track_id,
                    "name": target.identity.name,
                    "message": f"[记录] 医护[{target.identity.name}]近距离接触 {target.distance_m:.2f} m，剂量率约 {target.dose_rate_uSv_h:.1f} uSv/h",
                }, target, timestamp))
        return [alert for alert in alerts if alert is not None]

    def _alert_payload(self, base: dict, target: FusedTarget, timestamp: float) -> dict | None:
        subject = (
            f"person:{target.identity.person_id}"
            if target.identity.person_id is not None and target.identity.status == "confirmed"
            else f"track:{target.track_id}"
        )
        key = (base.get("type", "unknown"), subject)
        last_ts = self._last_alert_ts.get(key, 0.0)
        if timestamp - last_ts < self.alert_cooldown_s:
            return None
        self._last_alert_ts[key] = timestamp
        return {
            **base,
            "role": target.identity.role,
            "alert_level": target.alert_level,
            "distance_m": target.distance_m,
            "dose_rate_uSv_h": target.dose_rate_uSv_h,
            "duration_s": target.contact_duration_s,
            "cumulative_dose_uSv": target.cumulative_dose_uSv,
            "radionuclide": target.radionuclide or self.radionuclide,
            "source_track_id": target.source_track_id,
            "source_name": target.source_name,
            "dose_method": target.dose_method,
            "dose_confidence": target.dose_confidence,
            "timestamp": timestamp,
        }

    def _save_evidence_frame(self, frame: np.ndarray, alert: dict) -> str:
        if not self.evidence_capture_enabled:
            return ""
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{stamp}_{alert.get('type', 'alert')}_track{alert.get('track_id')}_{uuid.uuid4().hex[:8]}.jpg"
        path = os.path.join(self.evidence_dir, filename)
        evidence_frame = self._privacy_blur_faces(frame) if self.evidence_blur_faces else frame
        cv2.imwrite(path, evidence_frame)
        return path

    def _privacy_blur_faces(self, frame: np.ndarray) -> np.ndarray:
        if self._privacy_face_cascade.empty():
            return frame
        output = frame.copy()
        gray = cv2.cvtColor(output, cv2.COLOR_BGR2GRAY)
        faces = self._privacy_face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.08,
            minNeighbors=4,
            minSize=(48, 48),
        )
        kernel = max(15, self.evidence_blur_kernel)
        if kernel % 2 == 0:
            kernel += 1
        for x, y, w, h in faces:
            pad_x = int(w * 0.18)
            pad_y = int(h * 0.18)
            x1 = max(0, x - pad_x)
            y1 = max(0, y - pad_y)
            x2 = min(output.shape[1], x + w + pad_x)
            y2 = min(output.shape[0], y + h + pad_y)
            roi = output[y1:y2, x1:x2]
            if roi.size:
                output[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (kernel, kernel), 0)
        return output

    def _log_contact_events(self, targets: list[FusedTarget], timestamp: float):
        for target in targets:
            if target.identity.role == UNKNOWN_ROLE:
                continue
            if not self._has_lidar_position(target):
                continue
            last_log = self._last_contact_log_ts.get(target.track_id, 0.0)
            if timestamp - last_log < 1.0:
                continue
            self._last_contact_log_ts[target.track_id] = timestamp
            self.db.add_contact_event(
                track_id=target.track_id,
                identity=target.identity,
                radionuclide=target.radionuclide or self.radionuclide,
                activity_mbq=target.activity_mbq or self.activity_mbq,
                distance_m=target.distance_m,
                dose_rate_uSv_h=target.dose_rate_uSv_h,
                duration_s=target.contact_duration_s,
                incremental_dose_uSv=target.incremental_dose_uSv,
                cumulative_dose_uSv=target.cumulative_dose_uSv,
                alert_level=target.alert_level,
                dose_method=target.dose_method,
                dose_confidence=target.dose_confidence,
                source_track_id=target.source_track_id,
                source_name=target.source_name,
            )

    def _get_identity_profile(self, identity: IdentityResult) -> dict | None:
        if identity.person_id is None:
            return None
        if identity.person_id not in self._profile_cache:
            self._profile_cache[identity.person_id] = self.db.get_radiation_profile(identity.person_id)
        return self._profile_cache[identity.person_id]

    def invalidate_identity(self, person_id: int | None = None):
        if person_id is None:
            self._locked_identities.clear()
            self._identity_votes.clear()
            self._profile_cache.clear()
            self._recent_confirmed_identities.clear()
            self._appearance_memory.clear()
            self.reid.clear_person(None)
            return

        stale_tracks = [
            track_id for track_id, identity in self._locked_identities.items()
            if identity.person_id == person_id
        ]
        for track_id in stale_tracks:
            self._locked_identities.pop(track_id, None)
            self._identity_votes.pop(track_id, None)
            self._cumulative_dose.pop(track_id, None)
            self._last_contact_log_ts.pop(track_id, None)
        self._profile_cache.pop(person_id, None)
        self._recent_confirmed_identities.pop(person_id, None)
        self._appearance_memory.pop(person_id, None)
        self.reid.clear_person(person_id)

    def _cleanup_track_memory(self, active_track_ids: set[int]):
        stale_ids = (
            set(self._last_seen_ts.keys())
            | set(self._track_first_seen_ts.keys())
            | set(self._locked_identities.keys())
            | set(self._identity_votes.keys())
        ) - active_track_ids
        for track_id in stale_ids:
            self._last_seen_ts.pop(track_id, None)
            self._track_first_seen_ts.pop(track_id, None)
            self._last_contact_log_ts.pop(track_id, None)
            self._identity_votes.pop(track_id, None)
            self._locked_identities.pop(track_id, None)
            self._cumulative_dose.pop(track_id, None)


class _FPSCounter:
    def __init__(self, window: int = 30):
        self.window = window
        self._timestamps = []
        self.fps = 0.0

    def tick(self):
        now = time.time()
        self._timestamps.append(now)
        if len(self._timestamps) > self.window:
            self._timestamps = self._timestamps[-self.window:]
        if len(self._timestamps) >= 2:
            elapsed = self._timestamps[-1] - self._timestamps[0]
            self.fps = (len(self._timestamps) - 1) / elapsed if elapsed > 0 else 0.0
