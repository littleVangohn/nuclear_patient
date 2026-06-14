import os
import sqlite3
import sys
import time
import zipfile
import json
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from flask import Blueprint, render_template, jsonify, current_app, request, send_from_directory
from core.radiation import dose_rate_uSv_h, profile_dose_rate_uSv_h, radiation_catalog

dashboard_bp = Blueprint("dashboard", __name__)


@dashboard_bp.route("/")
def index():
    return render_template("dashboard.html")


@dashboard_bp.route("/contacts")
def contacts_page():
    return render_template("contacts.html")


@dashboard_bp.route("/contacts/<int:event_id>")
def contact_detail_page(event_id):
    return render_template("contact_detail.html", event_id=event_id)


@dashboard_bp.route("/command-center")
def command_center_page():
    return render_template("command_center.html")


@dashboard_bp.route("/settings")
def settings_page():
    return render_template("settings.html")


@dashboard_bp.route("/health")
def health_page():
    return render_template("health.html")


@dashboard_bp.route("/demo")
def demo_console_page():
    return render_template("demo_console.html")


@dashboard_bp.route("/evidence/<path:filename>")
def evidence_file(filename):
    data_dir = current_app.config.get("APP_CONFIG", {}).get("system", {}).get("data_dir", "data")
    evidence_dir = os.path.abspath(os.path.join(data_dir, "evidence"))
    return send_from_directory(evidence_dir, filename)


@dashboard_bp.route("/api/status")
def system_status():
    pipeline = current_app.config.get("PIPELINE")
    db = current_app.config.get("DB")
    lidar = current_app.config.get("LIDAR")
    video = current_app.config.get("VIDEO")
    config = current_app.config.get("APP_CONFIG", {})
    db_ready = False
    personnel_count = 0
    db_path = getattr(db, "db_path", None)
    if db and db_path:
        try:
            with sqlite3.connect(db_path) as conn:
                personnel_count = conn.execute("SELECT COUNT(*) FROM personnel").fetchone()[0]
                db_ready = True
        except sqlite3.Error:
            db_ready = False

    torch_cuda = False
    torch_version = "unknown"
    try:
        import torch

        torch_version = torch.__version__
        torch_cuda = bool(torch.cuda.is_available())
    except Exception:
        pass

    onnx_providers = []
    try:
        import onnxruntime

        onnx_providers = onnxruntime.get_available_providers()
    except Exception:
        pass

    suggestions = []
    if pipeline and not pipeline.recognizer._using_gpu:
        suggestions.append("人脸识别当前使用 CPUExecutionProvider；安装 onnxruntime-gpu 并确认 CUDA/cuDNN 后可启用 GPU。")
    if not torch_cuda:
        suggestions.append("PyTorch 当前不是 CUDA 版或 CUDA 不可用；建议安装与 Python 版本匹配的 CUDA wheel。")
    if getattr(lidar, "mode", "unknown") == "mock":
        suggestions.append("LiDAR 当前为 mock 模式；接入队友雷达后需配置外参矩阵与时间同步。")
    if not db_ready:
        suggestions.append("数据库自检失败；请检查 data 目录写入权限和 SQLite 文件。")

    return jsonify({
        "status": "online",
        "fps": pipeline._fps_counter.fps if pipeline else 0,
        "system_name": "RadiationMonitorVision",
        "vision_device": pipeline.detector.device if pipeline else "unknown",
        "video_capture": video.status if video else {},
        "face_providers": pipeline.recognizer.providers if pipeline else [],
        "face_gpu": pipeline.recognizer._using_gpu if pipeline else False,
        "python": sys.version.split()[0],
        "torch_version": torch_version,
        "torch_cuda": torch_cuda,
        "onnx_available_providers": onnx_providers,
        "database_ready": db_ready,
        "database_path": db_path,
        "personnel_count": personnel_count,
        "data_dir_exists": os.path.isdir(config.get("system", {}).get("data_dir", "data")),
        "lidar_mode": getattr(lidar, "mode", "unknown"),
        "lidar_calibration_ready": bool(getattr(getattr(lidar, "calibration", None), "camera_to_lidar_extrinsic", None)),
        "radiation_catalog_count": len(radiation_catalog()),
        "vision_safeguards": {
            "face_guided_detection": bool(getattr(pipeline, "_face_guided_detection", False)) if pipeline else False,
            "head_geometry_guard": bool(getattr(pipeline, "_head_geometry_guard", False)) if pipeline else False,
            "multi_frame_confirmation": int(getattr(pipeline, "confirmation_frames", 0) or 0) if pipeline else 0,
            "confirmed_only_reid": True,
            "stale_frame_guard_s": video.status.get("max_stale_frame_s") if video else None,
        },
        "suggestions": suggestions,
    })


@dashboard_bp.route("/api/demo/mode", methods=["GET", "POST"])
def demo_mode():
    config = current_app.config.get("APP_CONFIG", {})
    state = config.setdefault("demo_mode", {
        "enabled": False,
        "label": "normal",
        "updated_at": None,
        "operator_note": "",
    })
    if request.method == "POST":
        payload = request.get_json(silent=True) or {}
        state["enabled"] = bool(payload.get("enabled", True))
        state["label"] = "competition_demo" if state["enabled"] else "normal"
        state["updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        state["operator_note"] = str(payload.get("operator_note", "")).strip()
    return jsonify({"demo_mode": state})


@dashboard_bp.route("/api/vision/diagnostics")
def vision_diagnostics():
    pipeline = current_app.config.get("PIPELINE")
    video = current_app.config.get("VIDEO")
    if pipeline is None:
        return jsonify({"error": "vision pipeline offline"}), 503
    tracker_count = len(getattr(getattr(pipeline, "tracker", None), "trackers", []) or [])
    locked = getattr(pipeline, "_locked_identities", {}) or {}
    votes = getattr(pipeline, "_identity_votes", {}) or {}
    safeguards = {
        "person_class_only": True,
        "face_guided_detection": bool(getattr(pipeline, "_face_guided_detection", False)),
        "head_geometry_guard": bool(getattr(pipeline, "_head_geometry_guard", False)),
        "multi_frame_confirmation": int(getattr(pipeline, "confirmation_frames", 0) or 0),
        "confirmed_only_reid": True,
        "display_stale_timeout_s": current_app.config.get("APP_CONFIG", {}).get("performance", {}).get("display_target_ttl_s", 0.8),
        "target_soft_hold_s": current_app.config.get("APP_CONFIG", {}).get("performance", {}).get("target_soft_hold_s", 0.0),
        "camera_stale_guard_s": video.status.get("max_stale_frame_s") if video else None,
    }
    return jsonify({
        "fps": getattr(getattr(pipeline, "_fps_counter", None), "fps", 0.0),
        "detector": {
            "device": getattr(getattr(pipeline, "detector", None), "device", "unknown"),
            "confidence": getattr(getattr(pipeline, "detector", None), "confidence", None),
            "min_box_confidence": getattr(getattr(pipeline, "detector", None), "min_box_confidence", None),
            "max_detections": getattr(getattr(pipeline, "detector", None), "max_detections", None),
        },
        "tracking": {
            "active_tracker_memory": tracker_count,
            "locked_identity_tracks": len(locked),
            "candidate_vote_tracks": len(votes),
        },
        "recognition": {
            "match_threshold": getattr(pipeline, "match_threshold", None),
            "recognition_interval": getattr(pipeline, "_recognition_interval", None),
            "face_providers": getattr(getattr(pipeline, "recognizer", None), "providers", []),
        },
        "reid": {
            "appearance_enabled": bool(getattr(pipeline, "_appearance_enabled", False)),
            "appearance_memory_count": len(getattr(pipeline, "_appearance_memory", {}) or {}),
            "appearance_ttl_s": getattr(pipeline, "_appearance_ttl_s", None),
            "appearance_match_threshold": getattr(pipeline, "_appearance_match_threshold", None),
            "appearance_single_match_threshold": getattr(pipeline, "_appearance_single_match_threshold", None),
        },
        "safeguards": safeguards,
    })


@dashboard_bp.route("/api/face/quality-report")
def face_quality_report():
    db = current_app.config.get("DB")
    if db is None:
        return jsonify({"people": [], "summary": {}})
    people = []
    for person in db.get_all_personnel():
        detail = db.get_person_detail(person["id"]) or {}
        samples = detail.get("samples", [])
        qualities = [float(s.get("quality") or 0.0) for s in samples]
        sharpness = [float(s.get("sharpness") or 0.0) for s in samples]
        brightness = [float(s.get("brightness") or 0.0) for s in samples]
        trace = db.get_person_trace_summary(person["id"])
        sample_count = int(person.get("sample_count") or len(samples) or 0)
        template_quality = float(person.get("template_quality") or 0.0)
        warnings = []
        if sample_count < 6:
            warnings.append("样本数量偏少，建议补录到 6 张以上")
        if template_quality < 0.58:
            warnings.append("模板质量偏低，建议重新录入更清晰画面")
        if qualities and min(qualities) < 0.50:
            warnings.append("存在低质量样本，建议补录替换")
        if trace.get("recognition_events", 0) == 0:
            warnings.append("暂无实时识别记录，演示前建议测试一次")
        grade = "excellent"
        if warnings:
            grade = "review"
        if sample_count < 3 or template_quality < 0.50:
            grade = "weak"
        people.append({
            "id": person["id"],
            "name": person["name"],
            "role": person["role"],
            "sample_count": sample_count,
            "template_quality": template_quality,
            "avg_sample_quality": sum(qualities) / len(qualities) if qualities else 0.0,
            "avg_sharpness": sum(sharpness) / len(sharpness) if sharpness else 0.0,
            "avg_brightness": sum(brightness) / len(brightness) if brightness else 0.0,
            "recognition_events": trace.get("recognition_events", 0),
            "best_confidence": trace.get("best_confidence", 0.0),
            "avg_confidence": trace.get("avg_confidence", 0.0),
            "last_seen_at": trace.get("last_seen_at"),
            "grade": grade,
            "warnings": warnings,
        })
    summary = {
        "total_people": len(people),
        "excellent": sum(1 for p in people if p["grade"] == "excellent"),
        "review": sum(1 for p in people if p["grade"] == "review"),
        "weak": sum(1 for p in people if p["grade"] == "weak"),
    }
    return jsonify({"people": people, "summary": summary})


@dashboard_bp.route("/api/privacy/audit")
def privacy_audit():
    data_dir = current_app.config.get("APP_CONFIG", {}).get("system", {}).get("data_dir", "data")
    roots = {
        "evidence": Path(data_dir) / "evidence",
        "logs": Path(data_dir) / "logs",
        "registered_faces": Path(data_dir) / "registered_faces",
    }
    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    sections = {}
    for key, root in roots.items():
        files = []
        if root.exists():
            for path in root.rglob("*"):
                if path.is_file() and path.suffix.lower() in image_exts:
                    files.append(path)
        sections[key] = {
            "count": len(files),
            "bytes": sum(path.stat().st_size for path in files),
            "samples": [str(path) for path in files[:6]],
        }
    db_path = Path(data_dir) / "face_database.db"
    return jsonify({
        "sections": sections,
        "database": {
            "path": str(db_path),
            "exists": db_path.exists(),
            "bytes": db_path.stat().st_size if db_path.exists() else 0,
            "note": "数据库包含人员姓名、向量模板、接触史等敏感信息，不建议发给队友。",
        },
        "recommendation": "给队友交接时使用安全导出包；演示前如含本人照片，可清空 evidence。",
    })


@dashboard_bp.route("/api/privacy/clear-evidence", methods=["POST"])
def clear_evidence():
    data_dir = current_app.config.get("APP_CONFIG", {}).get("system", {}).get("data_dir", "data")
    evidence_dir = Path(data_dir) / "evidence"
    removed = 0
    bytes_removed = 0
    if evidence_dir.exists():
        for path in evidence_dir.rglob("*"):
            if path.is_file():
                bytes_removed += path.stat().st_size
                path.unlink()
                removed += 1
    return jsonify({"success": True, "removed": removed, "bytes_removed": bytes_removed})


@dashboard_bp.route("/api/export/teammate", methods=["POST"])
def export_teammate_package():
    root = Path(current_app.root_path).parent.resolve()
    desktop = Path.home() / "Desktop"
    desktop.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    zip_path = desktop / f"RadiationMonitorVision_safe_handoff_{stamp}.zip"
    exclude_dirs = {".git", "__pycache__", ".pytest_cache", "data\\evidence", "data\\registered_faces", "data\\logs"}
    exclude_prefixes = {"data/evidence", "data/registered_faces", "data/logs"}
    exclude_files = {"data/face_database.db", "data/face_database.db-shm", "data/face_database.db-wal"}
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for current, dirs, files in os.walk(root):
            current_path = Path(current)
            rel_dir = current_path.relative_to(root).as_posix()
            dirs[:] = [
                d for d in dirs
                if d not in exclude_dirs and f"{rel_dir}/{d}".strip("/") not in exclude_prefixes
            ]
            for file in files:
                full = current_path / file
                rel = full.relative_to(root).as_posix()
                if rel in exclude_files:
                    continue
                if any(rel.startswith(prefix + "/") for prefix in exclude_prefixes):
                    continue
                zf.write(full, rel)
    return jsonify({
        "success": True,
        "path": str(zip_path),
        "bytes": zip_path.stat().st_size,
        "note": "安全包排除了数据库、人脸照片、evidence 和 logs。",
    })


@dashboard_bp.route("/api/targets")
def current_targets():
    from web.app import socketio
    return jsonify({"targets": []})


@dashboard_bp.route("/api/demo/readiness")
def demo_readiness():
    pipeline = current_app.config.get("PIPELINE")
    db = current_app.config.get("DB")
    video = current_app.config.get("VIDEO")
    lidar = current_app.config.get("LIDAR")
    config = current_app.config.get("APP_CONFIG", {})
    video_status = video.status if video else {}
    evidence_cfg = config.get("evidence", {})
    checks = [
        {
            "key": "camera",
            "label": "C922 camera",
            "ok": bool(video_status.get("opened")) and int(video_status.get("width") or 0) >= 1280,
            "value": f"{video_status.get('source_uri', '?')} {video_status.get('width', 0)}x{video_status.get('height', 0)}",
        },
        {
            "key": "camera_freshness",
            "label": "Live frame freshness",
            "ok": video_status.get("latest_frame_age_s") is not None and float(video_status.get("latest_frame_age_s") or 99) < 1.0,
            "value": f"{video_status.get('latest_frame_age_s', '--')} s",
        },
        {
            "key": "cuda",
            "label": "CUDA acceleration",
            "ok": bool(getattr(getattr(pipeline, "recognizer", None), "_using_gpu", False)),
            "value": ", ".join(getattr(getattr(pipeline, "recognizer", None), "providers", []) or []),
        },
        {
            "key": "database",
            "label": "Personnel database",
            "ok": bool(db) and len(db.get_all_personnel()) > 0,
            "value": f"{len(db.get_all_personnel()) if db else 0} personnel",
        },
        {
            "key": "privacy",
            "label": "Evidence privacy",
            "ok": bool(evidence_cfg.get("blur_faces", True)),
            "value": "face blur on" if evidence_cfg.get("blur_faces", True) else "face blur off",
        },
        {
            "key": "anti_spoof",
            "label": "Photo/spoof guard",
            "ok": bool(getattr(pipeline, "_head_geometry_guard", False)) and not bool(getattr(pipeline, "_face_guided_detection", True)),
            "value": "body-first + head geometry" if pipeline else "offline",
        },
        {
            "key": "lidar",
            "label": "LiDAR interface",
            "ok": getattr(lidar, "mode", "unknown") in {"mock", "serial", "network"},
            "value": getattr(lidar, "mode", "unknown"),
        },
    ]
    critical_ok = all(item["ok"] for item in checks[:6])
    return jsonify({
        "ready": critical_ok,
        "label": "READY FOR TEAM DEMO" if critical_ok else "CHECK BEFORE DEMO",
        "checks": checks,
        "recommended_pages": ["/", "/personnel", "/command-center", "/contacts", "/health"],
        "talking_points": [
            "C922 backend camera stream is shared by monitoring and enrollment, avoiding browser camera contention.",
            "Face recognition uses body-first target association, head-geometry gating, multi-frame confirmation, and GPU acceleration.",
            "LiDAR is currently mock mode with a documented target interface for teammate integration.",
            "Patient radiation profile is per-person; global nuclide settings are fallback only.",
        ],
    })


@dashboard_bp.route("/api/patients/risk")
def patient_risk_cards():
    db = current_app.config.get("DB")
    cfg = current_app.config.get("APP_CONFIG", {}).get("radiation", {})
    if db is None:
        return jsonify({"patients": []})
    patients = []
    for row in db.get_patient_profiles():
        dose_rate, meta = profile_dose_rate_uSv_h(
            profile=row,
            distance_m=1.0,
            fallback_radionuclide=cfg.get("default_radionuclide", "I-131"),
            fallback_activity_mbq=float(cfg.get("default_activity_mbq", 5550)),
            fallback_attenuation_factor=float(cfg.get("attenuation_factor", 1.0)),
        )
        if dose_rate >= 25:
            risk_level = "critical"
        elif dose_rate >= 10:
            risk_level = "warning"
        else:
            risk_level = "normal"
        patients.append({
            "id": row["id"],
            "name": row["name"],
            "role": row["role"],
            "radionuclide": meta["radionuclide"],
            "administered_activity_mbq": row.get("administered_activity_mbq") or 0,
            "current_activity_mbq": meta.get("activity_mbq", 0),
            "dose_rate_1m_uSv_h": dose_rate,
            "method": meta["method"],
            "confidence": meta["confidence"],
            "elapsed_h": meta["elapsed_h"],
            "effective_half_life_h": meta["effective_half_life_h"],
            "profile_status": row.get("profile_status") or "active",
            "release_dose_rate_1m_uSv_h": row.get("release_dose_rate_1m_uSv_h"),
            "release_time": row.get("release_time"),
            "administration_time": row.get("administration_time"),
            "risk_level": risk_level,
        })
    if not patients:
        for event in db.get_recent_contacts(limit=2000):
            if event.get("role") not in {"隔离患者", "出院限制期患者"}:
                continue
            distance = max(0.1, float(event.get("distance_m") or 1.0))
            estimated_1m_rate = float(event.get("dose_rate_uSv_h") or 0.0) * distance * distance
            patients.append({
                "id": event.get("person_id") or 0,
                "name": event.get("person_name") or event.get("source_name") or "演示患者",
                "role": event.get("role"),
                "radionuclide": event.get("radionuclide"),
                "administered_activity_mbq": event.get("activity_mbq") or 0,
                "current_activity_mbq": event.get("activity_mbq") or 0,
                "dose_rate_1m_uSv_h": estimated_1m_rate,
                "method": "demo_contact_trace",
                "confidence": "demo",
                "elapsed_h": 0,
                "effective_half_life_h": 0,
                "profile_status": "demo",
                "release_dose_rate_1m_uSv_h": None,
                "release_time": None,
                "administration_time": event.get("timestamp"),
                "risk_level": "critical" if estimated_1m_rate >= 25 else ("warning" if estimated_1m_rate >= 10 else "normal"),
            })
            break
    return jsonify({"patients": patients})


@dashboard_bp.route("/api/contacts/<int:event_id>")
def contact_detail(event_id):
    db = current_app.config.get("DB")
    if db is None:
        return jsonify({"error": "数据库未就绪"}), 503
    event = db.get_contact_event(event_id)
    if event is None:
        return jsonify({"error": "事件不存在"}), 404
    alerts = db.get_recent_alerts(limit=100)
    related = []
    for alert in alerts:
        same_track = alert.get("track_id") == event.get("track_id")
        same_person = alert.get("person_name") and alert.get("person_name") == event.get("person_name")
        same_source = alert.get("source_name") and alert.get("source_name") == event.get("source_name")
        if same_track or same_person or same_source:
            path = alert.get("screenshot_path")
            alert["screenshot_url"] = f"/evidence/{os.path.basename(path)}" if path else ""
            related.append(alert)
    return jsonify({
        "event": event,
        "related_alerts": related[:10],
        "model_note": "事件剂量为安防趋势估算：优先使用患者个人档案/出院实测剂量率，按时间衰减与距离平方反比折算；正式临床放行仍需实测剂量率仪和医院制度。",
    })


@dashboard_bp.route("/api/lidar/status")
def lidar_status():
    lidar = current_app.config.get("LIDAR")
    config = current_app.config.get("APP_CONFIG", {})
    mode = getattr(lidar, "mode", "unknown")
    calibration = getattr(lidar, "calibration", None)
    lidar_cfg = config.get("lidar", {})
    max_measurement_age_s = float(lidar_cfg.get("max_measurement_age_s", 0.8))
    measurements_path = Path(lidar_cfg.get("measurements_path", "data/lidar_bridge/measurements.json"))
    if not measurements_path.is_absolute():
        measurements_path = Path(current_app.root_path).parent / measurements_path
    measurements = {}
    measurements_age_s = None
    if measurements_path.exists():
        try:
            measurements_age_s = max(0.0, time.time() - measurements_path.stat().st_mtime)
            measurements = json.loads(measurements_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            measurements = {}
    live_measurements = measurements_age_s is not None and measurements_age_s <= max_measurement_age_s
    live_targets = measurements.get("targets", []) if live_measurements else []
    return jsonify({
        "mode": mode,
        "ready": mode != "unknown",
        "calibration_ready": bool(getattr(calibration, "camera_to_lidar_extrinsic", None)),
        "measurements_age_s": measurements_age_s,
        "measurements_live": live_measurements,
        "max_measurement_age_s": max_measurement_age_s,
        "world_frame": measurements.get("world_frame", "camera_init"),
        "point_count": measurements.get("point_count", 0),
        "targets": live_targets,
        "fusion_contract": {
            "input": "LiDARTarget(target_id, timestamp, distance_m, angle_deg, x_m, y_m, z_m, confidence)",
            "output": "FusedTarget.distance_m + fusion_confidence",
            "sync": "camera track_id 与雷达目标经外参矩阵和时间戳匹配",
        },
        "sample_targets": live_targets,
    })


@dashboard_bp.route("/api/radiation/catalog")
def radiation_metadata():
    return jsonify({"radionuclides": radiation_catalog()})


@dashboard_bp.route("/api/radiation/settings", methods=["GET", "POST"])
def radiation_settings():
    cfg = current_app.config.get("APP_CONFIG", {}).setdefault("radiation", {})
    if request.method == "POST":
        payload = request.get_json(silent=True) or {}
        radionuclide = payload.get("default_radionuclide", cfg.get("default_radionuclide", "I-131"))
        valid_symbols = {item["symbol"] for item in radiation_catalog()}
        if radionuclide not in valid_symbols:
            return jsonify({"error": "不支持的核素类型"}), 400
        cfg["default_radionuclide"] = radionuclide
        cfg["default_activity_mbq"] = float(payload.get("default_activity_mbq", cfg.get("default_activity_mbq", 5550)))
        cfg["attenuation_factor"] = float(payload.get("attenuation_factor", cfg.get("attenuation_factor", 1.0)))
        cfg["near_contact_distance_m"] = float(payload.get("near_contact_distance_m", cfg.get("near_contact_distance_m", 1.0)))

        pipeline = current_app.config.get("PIPELINE")
        if pipeline:
            pipeline.radionuclide = cfg["default_radionuclide"]
            pipeline.activity_mbq = cfg["default_activity_mbq"]
            pipeline.attenuation_factor = cfg["attenuation_factor"]
            pipeline.near_contact_distance_m = cfg["near_contact_distance_m"]
        return jsonify({"success": True, "settings": cfg})
    return jsonify({"settings": cfg})


@dashboard_bp.route("/api/radiation/estimate")
def radiation_estimate():
    cfg = current_app.config.get("APP_CONFIG", {}).get("radiation", {})
    radionuclide = cfg.get("default_radionuclide", "I-131")
    activity_mbq = float(cfg.get("default_activity_mbq", 5550))
    attenuation = float(cfg.get("attenuation_factor", 1.0))
    distances = [0.5, 1.0, 2.0, 3.0, 5.0]
    return jsonify({
        "radionuclide": radionuclide,
        "activity_mbq": activity_mbq,
        "attenuation_factor": attenuation,
        "model": "point-source inverse-square estimate",
        "clinical_note": "用于安防趋势评估和接触史估算；真实临床放行需按医院制度和实测剂量率执行。",
        "points": [
            {
                "distance_m": d,
                "dose_rate_uSv_h": dose_rate_uSv_h(d, activity_mbq, radionuclide, attenuation_factor=attenuation),
            }
            for d in distances
        ],
    })


@dashboard_bp.route("/api/demo/seed", methods=["POST"])
def seed_demo_contacts():
    db = current_app.config.get("DB")
    cfg = current_app.config.get("APP_CONFIG", {}).get("radiation", {})
    if db is None:
        return jsonify({"error": "数据库未就绪"}), 503

    radionuclide = cfg.get("default_radionuclide", "I-131")
    activity = float(cfg.get("default_activity_mbq", 5550))
    evidence_path = _make_demo_evidence_image()
    cases = [
        ("张主任", "医护人员", 0.82, 18, "warning", "staff_close_contact", "隔离患者A"),
        ("李护士", "医护人员", 1.35, 42, "normal", "routine_trace", "隔离患者A"),
        ("隔离患者A", "隔离患者", 2.6, 25, "critical", "patient_violation", "隔离患者A"),
        ("技师王", "医护人员", 3.4, 55, "normal", "routine_trace", "隔离患者A"),
        ("访客-未授权", "访客", 2.1, 12, "warning", "unauthorized", "隔离患者A"),
    ]
    for idx, (name, role, distance, duration, level, alert_type, source_name) in enumerate(cases, start=900):
        dose_rate = dose_rate_uSv_h(distance, activity, radionuclide)
        incremental = dose_rate * duration / 3600.0
        db.add_contact_event(
            track_id=idx,
            identity=SimpleNamespace(person_id=None, name=name, role=role),
            radionuclide=radionuclide,
            activity_mbq=activity,
            distance_m=distance,
            dose_rate_uSv_h=dose_rate,
            duration_s=duration,
            incremental_dose_uSv=incremental,
            cumulative_dose_uSv=incremental,
            alert_level=level,
            dose_method="release_dose_rate" if role in {"隔离患者", "访客"} else "profile_activity",
            dose_confidence="high" if role in {"隔离患者", "访客"} else "medium",
            source_track_id=idx if role in {"隔离患者", "出院限制期患者"} else 902,
            source_name=name if role in {"隔离患者", "出院限制期患者"} else source_name,
        )
        if level != "normal":
            db.add_alert(
                track_id=idx,
                person_name=name,
                role=role,
                alert_type=alert_type,
                alert_level=level,
                distance=distance,
                dose_rate_uSv_h=dose_rate,
                duration_s=duration,
                cumulative_dose_uSv=incremental,
                radionuclide=radionuclide,
                source_name=source_name,
                dose_method="demo_profile",
                dose_confidence="demo",
                message=f"[演示] {name} 触发 {alert_type}，距离 {distance:.2f} m，剂量率 {dose_rate:.1f} uSv/h",
                screenshot_path=evidence_path,
            )
    return jsonify({"success": True, "inserted": len(cases)})


def _make_demo_evidence_image() -> str:
    data_dir = current_app.config.get("APP_CONFIG", {}).get("system", {}).get("data_dir", "data")
    evidence_dir = os.path.join(data_dir, "evidence")
    os.makedirs(evidence_dir, exist_ok=True)
    image = np.zeros((540, 960, 3), dtype=np.uint8)
    image[:] = (10, 18, 30)
    cv2.rectangle(image, (70, 90), (310, 500), (0, 230, 255), 2)
    cv2.rectangle(image, (610, 120), (840, 500), (0, 0, 255), 2)
    cv2.line(image, (310, 315), (610, 330), (0, 255, 255), 2)
    cv2.putText(image, "RMV DEMO EVIDENCE", (40, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 245, 255), 2)
    cv2.putText(image, "Staff: 0.82m contact", (75, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 230, 255), 1)
    cv2.putText(image, "I-131 Patient Source", (610, 112), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 1)
    cv2.putText(image, "Dose model: patient profile + inverse square", (40, 520), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 220, 220), 1)
    filename = f"demo_evidence_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
    path = os.path.join(evidence_dir, filename)
    cv2.imwrite(path, image)
    return path
