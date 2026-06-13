from __future__ import annotations

import os
import sqlite3
import threading
from datetime import datetime

import numpy as np


def _embedding_to_blob(embedding: np.ndarray) -> bytes:
    return embedding.astype(np.float32).tobytes()


def _blob_to_embedding(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32)


def _normalize(embedding: np.ndarray) -> np.ndarray:
    return embedding / (np.linalg.norm(embedding) + 1e-8)


def _optional_float(value):
    if value in (None, ""):
        return None
    return float(value)


class FaceDatabase:
    def __init__(self, db_path: str = "data/face_database.db"):
        self.db_path = db_path
        self._lock = threading.Lock()
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self.ensure_tables()
        self._cache = None
        self._cache_dirty = True

    def ensure_tables(self):
        with self._get_conn() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS personnel (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    role TEXT NOT NULL DEFAULT '医护人员',
                    embedding BLOB NOT NULL,
                    photo_path TEXT,
                    sample_count INTEGER NOT NULL DEFAULT 1,
                    template_quality REAL NOT NULL DEFAULT 0,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            self._ensure_column(conn, "personnel", "sample_count", "INTEGER NOT NULL DEFAULT 1")
            self._ensure_column(conn, "personnel", "template_quality", "REAL NOT NULL DEFAULT 0")
            self._ensure_column(conn, "personnel", "updated_at", "TIMESTAMP")

            conn.execute("""
                CREATE TABLE IF NOT EXISTS face_embeddings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    person_id INTEGER NOT NULL,
                    embedding BLOB NOT NULL,
                    quality REAL NOT NULL DEFAULT 0,
                    yaw_score REAL NOT NULL DEFAULT 0,
                    sharpness REAL NOT NULL DEFAULT 0,
                    brightness REAL NOT NULL DEFAULT 0,
                    source_path TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY(person_id) REFERENCES personnel(id) ON DELETE CASCADE
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS radiation_profiles (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    person_id INTEGER NOT NULL,
                    radionuclide TEXT NOT NULL,
                    administered_activity_mbq REAL NOT NULL,
                    administration_time TEXT,
                    release_time TEXT,
                    release_dose_rate_1m_uSv_h REAL,
                    effective_half_life_h REAL,
                    attenuation_factor REAL NOT NULL DEFAULT 1.0,
                    profile_status TEXT NOT NULL DEFAULT 'active',
                    confidence_level TEXT NOT NULL DEFAULT 'medium',
                    notes TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY(person_id) REFERENCES personnel(id) ON DELETE CASCADE
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS alerts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    track_id INTEGER,
                    person_name TEXT,
                    role TEXT,
                    alert_type TEXT NOT NULL,
                    alert_level TEXT NOT NULL DEFAULT 'warning',
                    distance REAL,
                    dose_rate_uSv_h REAL NOT NULL DEFAULT 0,
                    duration_s REAL NOT NULL DEFAULT 0,
                    cumulative_dose_uSv REAL NOT NULL DEFAULT 0,
                    radionuclide TEXT,
                    source_name TEXT,
                    dose_method TEXT,
                    dose_confidence TEXT,
                    message TEXT,
                    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    screenshot_path TEXT
                )
            """)
            self._ensure_column(conn, "alerts", "role", "TEXT")
            self._ensure_column(conn, "alerts", "alert_level", "TEXT NOT NULL DEFAULT 'warning'")
            self._ensure_column(conn, "alerts", "dose_rate_uSv_h", "REAL NOT NULL DEFAULT 0")
            self._ensure_column(conn, "alerts", "duration_s", "REAL NOT NULL DEFAULT 0")
            self._ensure_column(conn, "alerts", "cumulative_dose_uSv", "REAL NOT NULL DEFAULT 0")
            self._ensure_column(conn, "alerts", "radionuclide", "TEXT")
            self._ensure_column(conn, "alerts", "source_name", "TEXT")
            self._ensure_column(conn, "alerts", "dose_method", "TEXT")
            self._ensure_column(conn, "alerts", "dose_confidence", "TEXT")
            self._ensure_column(conn, "alerts", "message", "TEXT")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS recognition_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    track_id INTEGER NOT NULL,
                    person_id INTEGER,
                    person_name TEXT,
                    role TEXT,
                    confidence REAL NOT NULL,
                    quality REAL NOT NULL DEFAULT 0,
                    status TEXT NOT NULL,
                    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS contact_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    track_id INTEGER NOT NULL,
                    person_id INTEGER,
                    person_name TEXT,
                    role TEXT,
                    radionuclide TEXT NOT NULL,
                    activity_mbq REAL NOT NULL,
                    distance_m REAL NOT NULL,
                    dose_rate_uSv_h REAL NOT NULL,
                    duration_s REAL NOT NULL,
                    incremental_dose_uSv REAL NOT NULL DEFAULT 0,
                    cumulative_dose_uSv REAL NOT NULL,
                    dose_method TEXT NOT NULL DEFAULT 'global_fallback',
                    dose_confidence TEXT NOT NULL DEFAULT 'low',
                    source_track_id INTEGER,
                    source_name TEXT,
                    alert_level TEXT NOT NULL,
                    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            self._ensure_column(conn, "contact_events", "incremental_dose_uSv", "REAL NOT NULL DEFAULT 0")
            self._ensure_column(conn, "contact_events", "dose_method", "TEXT NOT NULL DEFAULT 'global_fallback'")
            self._ensure_column(conn, "contact_events", "dose_confidence", "TEXT NOT NULL DEFAULT 'low'")
            self._ensure_column(conn, "contact_events", "source_track_id", "INTEGER")
            self._ensure_column(conn, "contact_events", "source_name", "TEXT")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_face_embeddings_person ON face_embeddings(person_id)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_contact_events_time ON contact_events(timestamp)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_recognition_events_track ON recognition_events(track_id)")

    def _ensure_column(self, conn: sqlite3.Connection, table: str, column: str, ddl: str):
        columns = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}
        if column not in columns:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {ddl}")

    def _get_conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def add_person(
        self,
        name: str,
        role: str,
        embedding: np.ndarray,
        photo_path: str | None = None,
        samples: list[dict] | None = None,
        template_quality: float = 0.0,
        radiation_profile: dict | None = None,
    ) -> int:
        blob = _embedding_to_blob(_normalize(embedding))
        samples = samples or []
        with self._lock:
            with self._get_conn() as conn:
                cursor = conn.execute(
                    """
                    INSERT INTO personnel
                    (name, role, embedding, photo_path, sample_count, template_quality, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (name, role, blob, photo_path, max(1, len(samples)), template_quality, datetime.utcnow()),
                )
                person_id = cursor.lastrowid
                for sample in samples:
                    conn.execute(
                        """
                        INSERT INTO face_embeddings
                        (person_id, embedding, quality, yaw_score, sharpness, brightness, source_path)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            person_id,
                            _embedding_to_blob(_normalize(sample["embedding"])),
                            float(sample.get("quality", 0.0)),
                            float(sample.get("yaw_score", 0.0)),
                            float(sample.get("sharpness", 0.0)),
                            float(sample.get("brightness", 0.0)),
                            sample.get("source_path"),
                        ),
                    )
                if radiation_profile:
                    self.upsert_radiation_profile(person_id, radiation_profile, conn=conn)
                self._cache_dirty = True
                return person_id

    def delete_person(self, person_id: int) -> bool:
        with self._lock:
            with self._get_conn() as conn:
                conn.execute("DELETE FROM personnel WHERE id = ?", (person_id,))
                self._cache_dirty = True
                return True

    def get_person_file_paths(self, person_id: int) -> list[str]:
        with self._get_conn() as conn:
            paths = []
            row = conn.execute(
                "SELECT photo_path FROM personnel WHERE id = ?", (person_id,)
            ).fetchone()
            if row and row["photo_path"]:
                paths.append(row["photo_path"])
            rows = conn.execute(
                "SELECT source_path FROM face_embeddings WHERE person_id = ?",
                (person_id,),
            ).fetchall()
            paths.extend([r["source_path"] for r in rows if r["source_path"]])
            return sorted(set(paths))

    def get_person_detail(self, person_id: int) -> dict | None:
        with self._get_conn() as conn:
            person = conn.execute(
                """
                SELECT id, name, role, photo_path, sample_count, template_quality,
                       created_at, updated_at
                FROM personnel
                WHERE id = ?
                """,
                (person_id,),
            ).fetchone()
            if person is None:
                return None
            data = dict(person)
            profile = conn.execute(
                """
                SELECT radionuclide, administered_activity_mbq, administration_time,
                       release_time, release_dose_rate_1m_uSv_h, effective_half_life_h,
                       attenuation_factor, profile_status, confidence_level, notes,
                       created_at, updated_at
                FROM radiation_profiles
                WHERE person_id = ?
                ORDER BY created_at DESC
                LIMIT 1
                """,
                (person_id,),
            ).fetchone()
            data["radiation_profile"] = dict(profile) if profile else None
            samples = conn.execute(
                """
                SELECT quality, yaw_score, sharpness, brightness, source_path, created_at
                FROM face_embeddings
                WHERE person_id = ?
                ORDER BY id ASC
                """,
                (person_id,),
            ).fetchall()
            data["samples"] = [dict(r) for r in samples]
            return data

    def update_person(
        self,
        person_id: int,
        name: str,
        role: str,
        radiation_profile: dict | None = None,
    ) -> bool:
        with self._lock:
            with self._get_conn() as conn:
                cursor = conn.execute(
                    """
                    UPDATE personnel
                    SET name = ?, role = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (name, role, datetime.utcnow(), person_id),
                )
                if cursor.rowcount == 0:
                    return False
                if radiation_profile:
                    self.upsert_radiation_profile(person_id, radiation_profile, conn=conn)
                else:
                    conn.execute("DELETE FROM radiation_profiles WHERE person_id = ?", (person_id,))
                self._cache_dirty = True
                return True

    def get_all_personnel(self) -> list:
        with self._get_conn() as conn:
            rows = conn.execute(
                """
                SELECT p.id, p.name, p.role, p.photo_path, p.sample_count, p.template_quality,
                       p.created_at, p.updated_at, rp.radionuclide, rp.administered_activity_mbq,
                       rp.administration_time, rp.release_time, rp.release_dose_rate_1m_uSv_h,
                       rp.effective_half_life_h, rp.attenuation_factor, rp.profile_status,
                       rp.confidence_level, rp.notes
                FROM personnel p
                LEFT JOIN radiation_profiles rp ON rp.id = (
                    SELECT radiation_profiles.id FROM radiation_profiles
                    WHERE radiation_profiles.person_id = p.id
                    ORDER BY radiation_profiles.created_at DESC
                    LIMIT 1
                )
                ORDER BY p.id DESC
                """
            ).fetchall()
            return [dict(r) for r in rows]

    def upsert_radiation_profile(self, person_id: int, profile: dict, conn: sqlite3.Connection | None = None) -> int:
        own_conn = conn is None
        conn = conn or self._get_conn()
        try:
            cursor = conn.execute(
                """
                INSERT INTO radiation_profiles
                (person_id, radionuclide, administered_activity_mbq, administration_time,
                 release_time, release_dose_rate_1m_uSv_h, effective_half_life_h,
                 attenuation_factor, profile_status, confidence_level, notes, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    person_id,
                    profile.get("radionuclide", "I-131"),
                    float(profile.get("administered_activity_mbq") or 0.0),
                    profile.get("administration_time"),
                    profile.get("release_time"),
                    _optional_float(profile.get("release_dose_rate_1m_uSv_h")),
                    _optional_float(profile.get("effective_half_life_h")),
                    float(profile.get("attenuation_factor") or 1.0),
                    profile.get("profile_status", "active"),
                    profile.get("confidence_level", "medium"),
                    profile.get("notes"),
                    datetime.utcnow(),
                ),
            )
            if own_conn:
                conn.commit()
            return cursor.lastrowid
        finally:
            if own_conn:
                conn.close()

    def get_radiation_profile(self, person_id: int | None) -> dict | None:
        if person_id is None:
            return None
        with self._get_conn() as conn:
            row = conn.execute(
                """
                SELECT * FROM radiation_profiles
                WHERE person_id = ?
                ORDER BY created_at DESC
                LIMIT 1
                """,
                (person_id,),
            ).fetchone()
            return dict(row) if row else None

    def get_all_embeddings(self) -> list:
        if not self._cache_dirty and self._cache is not None:
            return self._cache

        with self._get_conn() as conn:
            rows = conn.execute("""
                SELECT p.id, p.name, p.role, p.embedding, p.template_quality, p.sample_count
                FROM personnel p
            """).fetchall()
            records = []
            for r in rows:
                records.append({
                    "id": r["id"],
                    "name": r["name"],
                    "role": r["role"],
                    "embedding": _normalize(_blob_to_embedding(r["embedding"])),
                    "quality": float(r["template_quality"] or 0.0),
                    "sample_count": int(r["sample_count"] or 1),
                    "kind": "template",
                })
            sample_rows = conn.execute("""
                SELECT p.id, p.name, p.role, fe.embedding, fe.quality, p.sample_count
                FROM face_embeddings fe
                JOIN personnel p ON p.id = fe.person_id
            """).fetchall()
            for r in sample_rows:
                records.append({
                    "id": r["id"],
                    "name": r["name"],
                    "role": r["role"],
                    "embedding": _normalize(_blob_to_embedding(r["embedding"])),
                    "quality": float(r["quality"] or 0.0),
                    "sample_count": int(r["sample_count"] or 1),
                    "kind": "sample",
                })
            self._cache = records
            self._cache_dirty = False
            return records

    def search(self, embedding: np.ndarray, threshold: float = 0.58) -> dict | None:
        records = self.get_all_embeddings()
        if not records:
            return None

        query = _normalize(embedding)
        best_by_person: dict[int, dict] = {}
        for rec in records:
            score = float(np.dot(query, rec["embedding"]))
            current = best_by_person.get(rec["id"])
            if current is None or score > current["confidence"]:
                best_by_person[rec["id"]] = {**rec, "confidence": score}

        ranked = sorted(best_by_person.values(), key=lambda item: item["confidence"], reverse=True)
        if not ranked or ranked[0]["confidence"] < threshold:
            return None

        margin = ranked[0]["confidence"] - ranked[1]["confidence"] if len(ranked) > 1 else 1.0
        return {
            "person_id": ranked[0]["id"],
            "name": ranked[0]["name"],
            "role": ranked[0]["role"],
            "confidence": ranked[0]["confidence"],
            "quality": ranked[0]["quality"],
            "sample_count": ranked[0]["sample_count"],
            "margin": margin,
        }

    def find_duplicate(self, embedding: np.ndarray, threshold: float = 0.70) -> dict | None:
        return self.search(embedding, threshold=threshold)

    def add_alert(
        self,
        track_id: int,
        person_name: str,
        alert_type: str,
        distance: float | None = None,
        screenshot_path: str | None = None,
        role: str | None = None,
        alert_level: str = "warning",
        dose_rate_uSv_h: float = 0.0,
        duration_s: float = 0.0,
        cumulative_dose_uSv: float = 0.0,
        radionuclide: str | None = None,
        source_name: str | None = None,
        dose_method: str | None = None,
        dose_confidence: str | None = None,
        message: str | None = None,
    ):
        with self._lock:
            with self._get_conn() as conn:
                conn.execute(
                    """
                    INSERT INTO alerts
                    (track_id, person_name, role, alert_type, alert_level, distance,
                     dose_rate_uSv_h, duration_s, cumulative_dose_uSv, radionuclide,
                     source_name, dose_method, dose_confidence, message, screenshot_path)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        track_id,
                        person_name,
                        role,
                        alert_type,
                        alert_level,
                        distance,
                        dose_rate_uSv_h,
                        duration_s,
                        cumulative_dose_uSv,
                        radionuclide,
                        source_name,
                        dose_method,
                        dose_confidence,
                        message,
                        screenshot_path,
                    ),
                )

    def add_recognition_event(self, track_id: int, identity):
        with self._lock:
            with self._get_conn() as conn:
                conn.execute(
                    """
                    INSERT INTO recognition_events
                    (track_id, person_id, person_name, role, confidence, quality, status)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        track_id,
                        identity.person_id,
                        identity.name,
                        identity.role,
                        identity.confidence,
                        getattr(identity, "quality", 0.0),
                        getattr(identity, "status", "unknown"),
                    ),
                )

    def add_contact_event(
        self,
        track_id: int,
        identity,
        radionuclide: str,
        activity_mbq: float,
        distance_m: float,
        dose_rate_uSv_h: float,
        duration_s: float,
        cumulative_dose_uSv: float,
        alert_level: str,
        dose_method: str = "global_fallback",
        dose_confidence: str = "low",
        incremental_dose_uSv: float = 0.0,
        source_track_id: int | None = None,
        source_name: str | None = None,
    ):
        with self._lock:
            with self._get_conn() as conn:
                conn.execute(
                    """
                    INSERT INTO contact_events
                    (track_id, person_id, person_name, role, radionuclide, activity_mbq,
                     distance_m, dose_rate_uSv_h, duration_s, incremental_dose_uSv,
                     cumulative_dose_uSv, dose_method, dose_confidence, source_track_id,
                     source_name, alert_level)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        track_id,
                        identity.person_id,
                        identity.name,
                        identity.role,
                        radionuclide,
                        activity_mbq,
                        distance_m,
                        dose_rate_uSv_h,
                        duration_s,
                        incremental_dose_uSv,
                        cumulative_dose_uSv,
                        dose_method,
                        dose_confidence,
                        source_track_id,
                        source_name,
                        alert_level,
                    ),
                )

    def get_recent_alerts(self, limit: int = 50) -> list:
        with self._get_conn() as conn:
            rows = conn.execute(
                "SELECT * FROM alerts ORDER BY timestamp DESC LIMIT ?", (limit,)
            ).fetchall()
            return [dict(r) for r in rows]

    def get_recent_contacts(self, limit: int = 100) -> list:
        with self._get_conn() as conn:
            rows = conn.execute(
                "SELECT * FROM contact_events ORDER BY timestamp DESC LIMIT ?", (limit,)
            ).fetchall()
            return [dict(r) for r in rows]

    def get_contact_event(self, event_id: int) -> dict | None:
        with self._get_conn() as conn:
            row = conn.execute(
                "SELECT * FROM contact_events WHERE id = ?",
                (event_id,),
            ).fetchone()
            return dict(row) if row else None

    def get_person_contact_history(self, person_id: int, limit: int = 300) -> list:
        with self._get_conn() as conn:
            rows = conn.execute(
                """
                SELECT *
                FROM contact_events
                WHERE person_id = ?
                ORDER BY timestamp DESC
                LIMIT ?
                """,
                (person_id, limit),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_person_recognition_history(self, person_id: int, limit: int = 120) -> list:
        with self._get_conn() as conn:
            rows = conn.execute(
                """
                SELECT *
                FROM recognition_events
                WHERE person_id = ?
                ORDER BY timestamp DESC
                LIMIT ?
                """,
                (person_id, limit),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_person_trace_summary(self, person_id: int) -> dict:
        with self._get_conn() as conn:
            contact = conn.execute(
                """
                SELECT COUNT(*) AS total,
                       COALESCE(SUM(CASE WHEN incremental_dose_uSv > 0 THEN incremental_dose_uSv ELSE 0 END), 0) AS total_dose,
                       COALESCE(MAX(CASE WHEN incremental_dose_uSv > 0 THEN cumulative_dose_uSv ELSE 0 END), 0) AS max_cumulative,
                       COALESCE(MIN(distance_m), 0) AS min_distance,
                       COALESCE(MAX(CASE WHEN incremental_dose_uSv > 0 THEN dose_rate_uSv_h ELSE 0 END), 0) AS max_dose_rate,
                       MAX(timestamp) AS last_contact_at
                FROM contact_events
                WHERE person_id = ?
                """,
                (person_id,),
            ).fetchone()
            recognition = conn.execute(
                """
                SELECT COUNT(*) AS total,
                       COALESCE(MAX(confidence), 0) AS best_confidence,
                       COALESCE(AVG(confidence), 0) AS avg_confidence,
                       MAX(timestamp) AS last_seen_at
                FROM recognition_events
                WHERE person_id = ?
                """,
                (person_id,),
            ).fetchone()
            alert = conn.execute(
                """
                SELECT COUNT(*) AS total,
                       SUM(CASE WHEN alert_level = 'critical' THEN 1 ELSE 0 END) AS critical
                FROM contact_events
                WHERE person_id = ? AND alert_level IN ('warning', 'critical')
                """,
                (person_id,),
            ).fetchone()
            return {
                "contact_events": int(contact["total"] or 0),
                "total_dose_uSv": float(contact["total_dose"] or 0.0),
                "max_cumulative_dose_uSv": float(contact["max_cumulative"] or 0.0),
                "min_distance_m": float(contact["min_distance"] or 0.0),
                "max_dose_rate_uSv_h": float(contact["max_dose_rate"] or 0.0),
                "last_contact_at": contact["last_contact_at"],
                "recognition_events": int(recognition["total"] or 0),
                "best_confidence": float(recognition["best_confidence"] or 0.0),
                "avg_confidence": float(recognition["avg_confidence"] or 0.0),
                "last_seen_at": recognition["last_seen_at"],
                "alert_events": int(alert["total"] or 0),
                "critical_events": int(alert["critical"] or 0),
            }

    def get_patient_profiles(self) -> list:
        with self._get_conn() as conn:
            rows = conn.execute(
                """
                SELECT p.id, p.name, p.role, p.sample_count, p.template_quality,
                       p.created_at AS person_created_at,
                       rp.radionuclide, rp.administered_activity_mbq,
                       rp.administration_time, rp.release_time,
                       rp.release_dose_rate_1m_uSv_h, rp.effective_half_life_h,
                       rp.attenuation_factor, rp.profile_status,
                       rp.confidence_level, rp.notes, rp.created_at, rp.updated_at
                FROM personnel p
                JOIN radiation_profiles rp ON rp.id = (
                    SELECT radiation_profiles.id FROM radiation_profiles
                    WHERE radiation_profiles.person_id = p.id
                    ORDER BY radiation_profiles.created_at DESC
                    LIMIT 1
                )
                ORDER BY p.id DESC
                """
            ).fetchall()
            return [dict(r) for r in rows]

    def get_contact_summary(self) -> dict:
        with self._get_conn() as conn:
            total = conn.execute("SELECT COUNT(*) AS n FROM contact_events").fetchone()["n"]
            dose = conn.execute("SELECT COALESCE(SUM(incremental_dose_uSv), 0) AS v FROM contact_events").fetchone()["v"]
            close_contacts = conn.execute(
                "SELECT COUNT(*) AS n FROM contact_events WHERE distance_m < 1.0"
            ).fetchone()["n"]
            critical = conn.execute(
                "SELECT COUNT(*) AS n FROM contact_events WHERE alert_level = 'critical'"
            ).fetchone()["n"]
            people = conn.execute(
                "SELECT COUNT(DISTINCT COALESCE(person_name, track_id)) AS n FROM contact_events"
            ).fetchone()["n"]
            by_role = conn.execute("""
                SELECT role, COUNT(*) AS n, COALESCE(MAX(cumulative_dose_uSv), 0) AS max_dose
                FROM contact_events
                GROUP BY role
                ORDER BY n DESC
            """).fetchall()
            return {
                "total_events": int(total),
                "total_cumulative_dose_uSv": float(dose),
                "close_contacts": int(close_contacts),
                "critical_events": int(critical),
                "unique_people": int(people),
                "by_role": [dict(r) for r in by_role],
            }
