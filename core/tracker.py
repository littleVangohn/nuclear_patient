from __future__ import annotations
import numpy as np
from scipy.optimize import linear_sum_assignment
from database.models import Detection, TrackedTarget


class KalmanBoxTracker:
    _count = 0

    def __init__(self, bbox, confidence: float = 0.0):
        self.id = KalmanBoxTracker._count
        KalmanBoxTracker._count += 1
        self.hits = 1
        self.time_since_update = 0
        self.age = 0
        self.confidence = float(confidence)
        cx = (bbox[0] + bbox[2]) / 2
        cy = (bbox[1] + bbox[3]) / 2
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
        self.state = np.array([cx, cy, w, h, 0, 0, 0, 0], dtype=np.float64)
        self.P = np.eye(8) * 10.0
        self.P[4:, 4:] *= 100.0
        self.F = np.eye(8)
        self.F[0, 4] = 1
        self.F[1, 5] = 1
        self.F[2, 6] = 1
        self.F[3, 7] = 1
        self.H = np.eye(4, 8)
        self.R = np.eye(4) * 1.0
        self.Q = np.eye(8) * 0.01
        self.Q[4:, 4:] *= 0.1

    def predict(self):
        self.state = self.F @ self.state
        self.P = self.F @ self.P @ self.F.T + self.Q
        self.age += 1
        self.time_since_update += 1
        self.confidence *= 0.90
        return self.get_bbox()

    def update(self, bbox, confidence: float = 0.0):
        cx = (bbox[0] + bbox[2]) / 2
        cy = (bbox[1] + bbox[3]) / 2
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
        z = np.array([cx, cy, w, h])
        y = z - self.H @ self.state
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.state = self.state + K @ y
        self.P = (np.eye(8) - K @ self.H) @ self.P
        self.hits += 1
        self.time_since_update = 0
        updated_confidence = 0.75 * self.confidence + 0.25 * float(confidence)
        self.confidence = max(float(confidence), updated_confidence)

    def get_bbox(self):
        cx, cy, w, h = self.state[:4]
        return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)

    def get_velocity(self):
        return (self.state[4], self.state[5])


def iou_batch(bb_det, bb_trk):
    x1 = np.maximum(bb_det[:, 0:1], bb_trk[:, 0:1].T)
    y1 = np.maximum(bb_det[:, 1:2], bb_trk[:, 1:2].T)
    x2 = np.minimum(bb_det[:, 2:3], bb_trk[:, 2:3].T)
    y2 = np.minimum(bb_det[:, 3:4], bb_trk[:, 3:4].T)
    inter = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    area_det = (bb_det[:, 2] - bb_det[:, 0]) * (bb_det[:, 3] - bb_det[:, 1])
    area_trk = (bb_trk[:, 2] - bb_trk[:, 0]) * (bb_trk[:, 3] - bb_trk[:, 1])
    union = area_det[:, None] + area_trk[None, :] - inter
    return inter / (union + 1e-8)


class MultiObjectTracker:
    def __init__(
        self,
        max_age: int = 30,
        min_hits: int = 3,
        iou_threshold: float = 0.3,
        display_max_age: int = 2,
        high_confidence_display: float = 0.9,
    ):
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.display_max_age = max(0, display_max_age)
        self.high_confidence_display = high_confidence_display
        self.trackers: list[KalmanBoxTracker] = []

    def update(self, detections: list[Detection]) -> list[TrackedTarget]:
        for trk in self.trackers:
            trk.predict()

        if len(detections) == 0:
            self.trackers = [t for t in self.trackers if t.time_since_update <= self.max_age]
            return self._get_results()

        det_bboxes = np.array([d.bbox for d in detections])
        trk_bboxes = np.array([t.get_bbox() for t in self.trackers]) if self.trackers else np.empty((0, 4))

        matched, unmatched_dets, unmatched_trks = self._associate(det_bboxes, trk_bboxes)

        for d_idx, t_idx in matched:
            self.trackers[t_idx].update(detections[d_idx].bbox, detections[d_idx].confidence)

        for d_idx in unmatched_dets:
            self.trackers.append(KalmanBoxTracker(detections[d_idx].bbox, detections[d_idx].confidence))

        self.trackers = [t for t in self.trackers if t.time_since_update <= self.max_age]
        return self._get_results()

    def _associate(self, det_bboxes, trk_bboxes):
        if len(trk_bboxes) == 0:
            return [], list(range(len(det_bboxes))), []
        if len(det_bboxes) == 0:
            return [], [], list(range(len(trk_bboxes)))

        iou_matrix = iou_batch(det_bboxes, trk_bboxes)
        cost_matrix = 1.0 - iou_matrix

        row_indices, col_indices = linear_sum_assignment(cost_matrix)

        matched = []
        unmatched_dets = list(range(len(det_bboxes)))
        unmatched_trks = list(range(len(trk_bboxes)))

        for r, c in zip(row_indices, col_indices):
            if iou_matrix[r, c] >= self.iou_threshold:
                matched.append((r, c))
                unmatched_dets.remove(r)
                unmatched_trks.remove(c)

        return matched, unmatched_dets, unmatched_trks

    def _get_results(self) -> list[TrackedTarget]:
        results = []
        for trk in self.trackers:
            if trk.time_since_update > self.display_max_age:
                continue
            confirmed = trk.hits >= self.min_hits
            high_confidence_new = trk.time_since_update == 0 and trk.confidence >= self.high_confidence_display
            if not (confirmed or high_confidence_new):
                continue
            bbox = trk.get_bbox()
            x1, y1, x2, y2 = bbox
            if x2 <= x1 or y2 <= y1:
                continue
            results.append(TrackedTarget(
                track_id=trk.id,
                bbox=bbox,
                confidence=trk.confidence,
                velocity=trk.get_velocity(),
                age=trk.age,
                time_since_update=trk.time_since_update
            ))
        return results
