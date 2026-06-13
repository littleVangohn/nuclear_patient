from __future__ import annotations
import numpy as np
from collections import OrderedDict
from database.models import IdentityResult


class ReIDManager:
    """
    身份重关联管理器
    核心原则：一旦人脸识别确认身份，该身份与track_id永久绑定
    即使目标转身、被遮挡、短暂离开画面，恢复跟踪后仍保持身份
    """
    def __init__(self, cache_size: int = 200, match_threshold: float = 0.5, max_lost_age: int = 300):
        self.cache_size = cache_size
        self.match_threshold = match_threshold
        self.max_lost_age = max_lost_age
        self._track_identities: dict[int, IdentityResult] = {}
        self._track_embeddings: dict[int, np.ndarray] = {}
        # 丢失目标的身份记忆（用于重新出现时恢复）
        self._lost_identities: OrderedDict[int, dict] = OrderedDict()
        self._frame_count = 0

    def update(self, track_id: int, embedding: np.ndarray | None, identity: IdentityResult | None) -> IdentityResult:
        self._frame_count += 1

        # 如果传入了确认的身份，直接锁定
        if identity and identity.person_id is not None and identity.status == "confirmed":
            self._track_identities[track_id] = identity
            if embedding is not None:
                self._track_embeddings[track_id] = embedding
            return identity

        if identity and identity.person_id is not None:
            if embedding is not None:
                self._track_embeddings[track_id] = embedding
            return identity

        # 已有锁定身份，直接返回（转身不丢失）
        if track_id in self._track_identities:
            return self._track_identities[track_id]

        # 尝试通过嵌入向量从丢失记忆中恢复身份
        if embedding is not None:
            recovered = self._try_recover(embedding)
            if recovered:
                self._track_identities[track_id] = recovered
                self._track_embeddings[track_id] = embedding
                return recovered
            self._track_embeddings[track_id] = embedding

        return IdentityResult(person_id=None, name="未知", role="未授权人员", confidence=0.0, embedding=embedding, status="unknown")

    def mark_lost(self, track_id: int):
        if track_id in self._track_identities:
            identity = self._track_identities.pop(track_id)
            embedding = self._track_embeddings.pop(track_id, None)
            if embedding is not None and identity.person_id is not None:
                self._lost_identities[track_id] = {
                    "identity": identity,
                    "embedding": embedding,
                    "lost_frame": self._frame_count
                }
                if len(self._lost_identities) > self.cache_size:
                    self._lost_identities.popitem(last=False)

    def _try_recover(self, embedding: np.ndarray) -> IdentityResult | None:
        query = embedding / (np.linalg.norm(embedding) + 1e-8)
        best_score = -1.0
        best_key = None

        expired = []
        for key, record in self._lost_identities.items():
            if self._frame_count - record["lost_frame"] > self.max_lost_age:
                expired.append(key)
                continue
            db_emb = record["embedding"]
            db_emb = db_emb / (np.linalg.norm(db_emb) + 1e-8)
            score = float(np.dot(query, db_emb))
            if score > best_score:
                best_score = score
                best_key = key

        for key in expired:
            del self._lost_identities[key]

        if best_score >= self.match_threshold and best_key is not None:
            recovered = self._lost_identities.pop(best_key)
            return recovered["identity"]
        return None

    def cleanup_tracks(self, active_track_ids: set[int]):
        lost_ids = set(self._track_identities.keys()) - active_track_ids
        for tid in lost_ids:
            self.mark_lost(tid)

    def clear_person(self, person_id: int | None = None):
        if person_id is None:
            self._track_identities.clear()
            self._track_embeddings.clear()
            self._lost_identities.clear()
            return

        stale_track_ids = [
            tid for tid, identity in self._track_identities.items()
            if identity.person_id == person_id
        ]
        for tid in stale_track_ids:
            self._track_identities.pop(tid, None)
            self._track_embeddings.pop(tid, None)

        stale_lost_ids = [
            tid for tid, record in self._lost_identities.items()
            if record["identity"].person_id == person_id
        ]
        for tid in stale_lost_ids:
            self._lost_identities.pop(tid, None)
