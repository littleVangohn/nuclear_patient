from __future__ import annotations

import cv2
import numpy as np
import onnxruntime
from insightface.app import FaceAnalysis

from database.face_db import FaceDatabase
from database.models import IdentityResult
from core.inference_lock import INFERENCE_LOCK


ROLE_UNKNOWN = "未授权人员"
NAME_UNKNOWN = "未知"


def _get_providers():
    available = onnxruntime.get_available_providers()
    if "CUDAExecutionProvider" in available:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def _normalize(embedding: np.ndarray) -> np.ndarray:
    return embedding / (np.linalg.norm(embedding) + 1e-8)


class FaceRecognizer:
    def __init__(
        self,
        model_name: str = "buffalo_l",
        ctx_id: int = 0,
        db: FaceDatabase | None = None,
        quality_threshold: float = 0.62,
        face_size_min: int = 40,
        det_size: int | tuple[int, int] = 640,
    ):
        providers = _get_providers()
        self.app = FaceAnalysis(name=model_name, providers=providers)
        if isinstance(det_size, int):
            det_size = (det_size, det_size)
        self.app.prepare(ctx_id=ctx_id, det_size=det_size)
        self.db = db
        self.quality_threshold = quality_threshold
        self.face_size_min = face_size_min
        self._using_gpu = "CUDAExecutionProvider" in providers
        self.providers = providers

    def extract_embedding_from_crop(self, frame: np.ndarray, bbox: tuple) -> np.ndarray | None:
        face = self.extract_best_face_from_crop(frame, bbox)
        if face is None or face["quality"] < max(0.45, self.quality_threshold - 0.15):
            return None
        return face["embedding"]

    def extract_best_face_from_crop(self, frame: np.ndarray, bbox: tuple) -> dict | None:
        x1, y1, x2, y2 = [int(v) for v in bbox]
        h, w = frame.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)

        if (x2 - x1) < self.face_size_min or (y2 - y1) < self.face_size_min:
            return None

        pad_x = int((x2 - x1) * 0.28)
        pad_y = int((y2 - y1) * 0.18)
        full = (
            max(0, x1 - pad_x),
            max(0, y1 - pad_y),
            min(w, x2 + pad_x),
            min(h, y2 + pad_y),
        )
        upper = (
            full[0],
            full[1],
            full[2],
            min(full[3], full[1] + int((full[3] - full[1]) * 0.68)),
        )
        tight = (x1, y1, x2, min(y2, y1 + int((y2 - y1) * 0.72)))

        best_face = None
        early_accept = max(0.52, self.quality_threshold - 0.08)
        for roi in (upper, full, tight):
            rx1, ry1, rx2, ry2 = roi
            if (rx2 - rx1) < self.face_size_min or (ry2 - ry1) < self.face_size_min:
                continue
            crop = frame[ry1:ry2, rx1:rx2]
            face = self.extract_best_face(crop)
            if face is None:
                continue
            fx1, fy1, fx2, fy2 = face["bbox"]
            face["bbox"] = (fx1 + rx1, fy1 + ry1, fx2 + rx1, fy2 + ry1)
            face["source"] = "person_roi"
            if best_face is None or self._face_rank_score(face) > self._face_rank_score(best_face):
                best_face = face
            if face["quality"] >= early_accept:
                return face

        return best_face

    def extract_best_face(self, image: np.ndarray) -> dict | None:
        faces = self.extract_faces(image, max_faces=1)
        return faces[0] if faces else None

    def extract_faces(self, image: np.ndarray, max_faces: int = 5) -> list[dict]:
        if image is None or image.size == 0:
            return []
        with INFERENCE_LOCK:
            faces = self.app.get(image)
        if not faces:
            return []
        results = []
        for face in faces:
            quality = self.assess_face_quality(image, face)
            if min(quality.get("face_width", 0), quality.get("face_height", 0)) < self.face_size_min:
                continue
            results.append({
                "embedding": _normalize(face.embedding),
                "bbox": tuple(float(v) for v in face.bbox),
                "det_score": float(getattr(face, "det_score", 0.0)),
                "source": "full_frame",
                **quality,
            })
        results.sort(key=self._face_rank_score, reverse=True)
        return results[:max_faces]

    def _face_rank_score(self, face: dict) -> float:
        area = max(1, face.get("face_width", 1) * face.get("face_height", 1))
        return float(face.get("quality", 0.0)) * np.log1p(area)

    def assess_face_quality(self, image: np.ndarray, face) -> dict:
        x1, y1, x2, y2 = [int(v) for v in face.bbox]
        h, w = image.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        face_img = image[y1:y2, x1:x2]

        if face_img.size == 0:
            return {
                "quality": 0.0,
                "yaw_score": 0.0,
                "sharpness": 0.0,
                "brightness": 0.0,
                "pose": {"label": "unknown", "yaw": 0.0, "pitch": 0.0, "roll": 0.0},
            }

        gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
        sharpness_raw = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        brightness_raw = float(np.mean(gray))
        face_w = max(1, x2 - x1)
        face_h = max(1, y2 - y1)

        size_score = min(1.0, min(face_w, face_h) / 140.0)
        sharpness_score = min(1.0, np.log1p(sharpness_raw) / np.log1p(80.0))
        brightness_score = 1.0 - min(1.0, abs(brightness_raw - 125.0) / 125.0)
        det_score = float(getattr(face, "det_score", 0.0))
        yaw_score = self._estimate_pose_diversity_score(face)
        pose = self._estimate_pose(face)
        pose_penalty = 1.0 if pose["label"] in {"front", "left", "right", "up", "down"} else yaw_score

        quality = (
            0.30 * size_score
            + 0.28 * sharpness_score
            + 0.18 * brightness_score
            + 0.20 * det_score
            + 0.04 * pose_penalty
        )
        return {
            "quality": float(max(0.0, min(1.0, quality))),
            "yaw_score": float(yaw_score),
            "sharpness": sharpness_raw,
            "brightness": brightness_raw,
            "face_width": int(face_w),
            "face_height": int(face_h),
            "size_score": float(size_score),
            "sharpness_score": float(sharpness_score),
            "brightness_score": float(brightness_score),
            "det_score": det_score,
            "pose": pose,
        }

    def _estimate_pose_diversity_score(self, face) -> float:
        kps = getattr(face, "kps", None)
        if kps is None or len(kps) < 5:
            return 0.5
        left_eye, right_eye, nose, left_mouth, right_mouth = kps[:5]
        eye_dist = np.linalg.norm(right_eye - left_eye) + 1e-6
        eye_mid = (left_eye + right_eye) / 2.0
        nose_offset = abs(float(nose[0] - eye_mid[0])) / eye_dist
        mouth_tilt = abs(float(left_mouth[1] - right_mouth[1])) / eye_dist
        frontal = 1.0 - min(1.0, nose_offset * 1.4 + mouth_tilt * 0.4)
        return max(0.0, min(1.0, frontal))

    def _estimate_pose(self, face) -> dict:
        kps = getattr(face, "kps", None)
        if kps is None or len(kps) < 5:
            pose = getattr(face, "pose", None)
            if pose is not None and len(pose) >= 3:
                pitch, yaw, roll = [float(v) for v in pose[:3]]
                return {
                    "label": self._pose_label(yaw=yaw, pitch=pitch),
                    "yaw": yaw,
                    "pitch": pitch,
                    "roll": roll,
                }
            return {"label": "unknown", "yaw": 0.0, "pitch": 0.0, "roll": 0.0}

        left_eye, right_eye, nose, left_mouth, right_mouth = kps[:5]
        eye_dist = np.linalg.norm(right_eye - left_eye) + 1e-6
        eye_mid = (left_eye + right_eye) / 2.0
        mouth_mid = (left_mouth + right_mouth) / 2.0

        yaw = float((nose[0] - eye_mid[0]) / eye_dist * 35.0)
        face_vertical = np.linalg.norm(mouth_mid - eye_mid) + 1e-6
        nose_vertical = float((nose[1] - eye_mid[1]) / face_vertical)
        pitch = (0.52 - nose_vertical) * 45.0
        roll = float((right_eye[1] - left_eye[1]) / eye_dist * 45.0)
        return {
            "label": self._pose_label(yaw=yaw, pitch=pitch),
            "yaw": yaw,
            "pitch": pitch,
            "roll": roll,
        }

    def _pose_label(self, yaw: float, pitch: float) -> str:
        if yaw <= -10:
            return "left"
        if yaw >= 10:
            return "right"
        if pitch >= 8:
            return "up"
        if pitch <= -8:
            return "down"
        return "front"

    def identify(self, embedding: np.ndarray, threshold: float = 0.58) -> IdentityResult:
        if self.db is None:
            return IdentityResult(None, NAME_UNKNOWN, ROLE_UNKNOWN, 0.0, embedding, status="unknown")

        result = self.db.search(embedding, threshold=threshold)
        if result:
            return IdentityResult(
                person_id=result["person_id"],
                name=result["name"],
                role=result["role"],
                confidence=result["confidence"],
                embedding=embedding,
                status="candidate",
                evidence_count=int(result.get("sample_count", 1)),
                quality=float(result.get("quality", 0.0)),
                margin=float(result.get("margin", 0.0)),
            )
        return IdentityResult(None, NAME_UNKNOWN, ROLE_UNKNOWN, 0.0, embedding, status="unknown")

    def register_face(self, name: str, role: str, image: np.ndarray, photo_path: str | None = None) -> bool:
        result = self.register_faces(name=name, role=role, images=[image], photo_paths=[photo_path] if photo_path else None)
        return bool(result.get("success"))

    def register_faces(
        self,
        name: str,
        role: str,
        images: list[np.ndarray],
        photo_paths: list[str] | None = None,
        radiation_profile: dict | None = None,
        quality_threshold: float | None = None,
    ) -> dict:
        samples = []
        rejected = []
        photo_paths = photo_paths or [None] * len(images)
        threshold = quality_threshold if quality_threshold is not None else max(0.46, self.quality_threshold - 0.14)

        for idx, image in enumerate(images):
            face = self.extract_best_face(image)
            if face is None:
                rejected.append({"index": idx, "reason": "未检测到人脸"})
                continue
            if face["quality"] < threshold:
                rejected.append({
                    "index": idx,
                    "reason": "人脸质量不足",
                    "quality": round(face["quality"], 3),
                })
                continue
            samples.append({
                "embedding": face["embedding"],
                "quality": face["quality"],
                "yaw_score": face["yaw_score"],
                "sharpness": face["sharpness"],
                "brightness": face["brightness"],
                "source_path": photo_paths[idx] if idx < len(photo_paths) else None,
            })

        if not samples:
            return {"success": False, "error": "没有达到质量阈值的人脸样本", "rejected": rejected}

        template = _normalize(np.mean([s["embedding"] for s in samples], axis=0))
        duplicate = self.db.find_duplicate(template, threshold=0.74) if self.db else None
        if duplicate:
            return {
                "success": False,
                "error": f"疑似重复注册：{duplicate['name']}，相似度 {duplicate['confidence']:.3f}",
                "rejected": rejected,
            }

        template_quality = float(np.mean([s["quality"] for s in samples]))
        person_id = self.db.add_person(
            name=name,
            role=role,
            embedding=template,
            photo_path=photo_paths[0] if photo_paths else None,
            samples=samples,
            template_quality=template_quality,
            radiation_profile=radiation_profile,
        )
        return {
            "success": True,
            "person_id": person_id,
            "accepted": len(samples),
            "rejected": rejected,
            "template_quality": template_quality,
            "pose_coverage": self._pose_coverage(samples),
        }

    def _pose_coverage(self, samples: list[dict]) -> str:
        if len(samples) >= 8:
            return "excellent"
        if len(samples) >= 4:
            return "good"
        if len(samples) >= 2:
            return "basic"
        return "single"
