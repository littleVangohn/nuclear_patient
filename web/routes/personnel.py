from __future__ import annotations

import os
import uuid
from datetime import datetime, timedelta

import cv2
import numpy as np
from flask import Blueprint, current_app, jsonify, render_template, request
from werkzeug.utils import secure_filename

from core.radiation import get_radionuclide, profile_dose_rate_uSv_h

personnel_bp = Blueprint("personnel", __name__)

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "bmp"}
ROLE_ALLOWLIST = {"医护人员", "隔离患者", "出院限制期患者", "行政人员", "访客"}
RADIOACTIVE_ROLES = {"隔离患者", "出院限制期患者"}


def _allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def _decode_upload(file_storage):
    data = np.frombuffer(file_storage.read(), np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def _save_image(image, save_dir, prefix):
    os.makedirs(save_dir, exist_ok=True)
    filename = secure_filename(f"{prefix}_{uuid.uuid4().hex}.jpg")
    path = os.path.join(save_dir, filename)
    cv2.imwrite(path, image)
    return path


@personnel_bp.route("/personnel")
def personnel_page():
    return render_template("personnel.html")


@personnel_bp.route("/personnel/<int:person_id>/profile")
def personnel_profile_page(person_id):
    return render_template("person_profile.html", person_id=person_id)


@personnel_bp.route("/api/personnel", methods=["GET"])
def list_personnel():
    db = current_app.config.get("DB")
    if db is None:
        return jsonify({"personnel": []})
    return jsonify({"personnel": db.get_all_personnel()})


@personnel_bp.route("/api/personnel", methods=["POST"])
def register_person():
    if "photo" not in request.files:
        return jsonify({"error": "未上传照片"}), 400

    file = request.files["photo"]
    if not file or not _allowed_file(file.filename):
        return jsonify({"error": "不支持的文件格式"}), 400
    image = _decode_upload(file)
    if image is None:
        return jsonify({"error": "无法读取图片文件"}), 400
    return _register_images([image], [file.filename])


@personnel_bp.route("/api/personnel/enroll", methods=["POST"])
def enroll_person_from_camera():
    files = request.files.getlist("photos")
    if not files:
        return jsonify({"error": "没有收到摄像头采集帧"}), 400

    images = []
    filenames = []
    for file in files:
        image = _decode_upload(file)
        if image is not None:
            images.append(image)
            filenames.append(file.filename or "camera.jpg")
    if not images:
        return jsonify({"error": "采集帧无法解码"}), 400
    return _register_images(images, filenames)


@personnel_bp.route("/api/personnel/quality", methods=["POST"])
def face_quality_check():
    pipeline = current_app.config.get("PIPELINE")
    if pipeline is None or pipeline.recognizer is None:
        return jsonify({"error": "识别引擎未就绪"}), 503

    file = request.files.get("photo")
    expected_pose = request.form.get("expected_pose", "any")
    if not file:
        return jsonify({"error": "未上传检测帧"}), 400
    image = _decode_upload(file)
    if image is None:
        return jsonify({"error": "无法读取检测帧"}), 400

    face = pipeline.recognizer.extract_best_face(image)
    if face is None:
        return jsonify({"ok": False, "reason": "未检测到人脸", "quality": 0.0})

    threshold = float(request.form.get("quality_threshold", 0.48))
    pose = face.get("pose", {"label": "unknown", "yaw": 0.0, "pitch": 0.0, "roll": 0.0})
    pose_match = _pose_matches(expected_pose, pose.get("label", "unknown"))
    return jsonify({
        "ok": face["quality"] >= threshold and pose_match,
        "quality": round(face["quality"], 3),
        "threshold": threshold,
        "sharpness": round(face["sharpness"], 1),
        "brightness": round(face["brightness"], 1),
        "yaw_score": round(face["yaw_score"], 3),
        "face_width": face.get("face_width", 0),
        "face_height": face.get("face_height", 0),
        "size_score": round(face.get("size_score", 0.0), 3),
        "sharpness_score": round(face.get("sharpness_score", 0.0), 3),
        "brightness_score": round(face.get("brightness_score", 0.0), 3),
        "det_score": round(face.get("det_score", 0.0), 3),
        "pose": pose,
        "pose_match": pose_match,
        "expected_pose": expected_pose,
        "reason": _quality_reason(face["quality"], threshold, pose_match, expected_pose, pose.get("label", "unknown")),
    })


def _pose_matches(expected_pose: str, label: str) -> bool:
    if expected_pose in ("any", "stable"):
        return label in {"front", "left", "right", "up", "down"}
    if expected_pose in ("front", "front2", "expression"):
        return label == "front"
    return expected_pose == label


def _quality_reason(quality: float, threshold: float, pose_match: bool, expected_pose: str, label: str) -> str:
    if quality < threshold:
        return "画面质量不足，请靠近并保持面部清晰"
    if not pose_match:
        return f"姿态未匹配：需要 {expected_pose}，当前 {label}"
    return "姿态与质量均合格"


def _register_images(images, filenames):
    pipeline = current_app.config.get("PIPELINE")
    if pipeline is None or pipeline.recognizer is None:
        return jsonify({"error": "识别引擎未就绪"}), 503

    name = request.form.get("name", "").strip()
    role = request.form.get("role", "医护人员").strip()
    if not name:
        return jsonify({"error": "姓名不能为空"}), 400
    if role not in ROLE_ALLOWLIST:
        return jsonify({"error": "人员类别不合法"}), 400

    data_dir = current_app.config.get("APP_CONFIG", {}).get("system", {}).get("data_dir", "data")
    save_dir = os.path.join(data_dir, "registered_faces")
    prefix = secure_filename(name) or "person"
    paths = [_save_image(img, save_dir, prefix) for img in images]

    result = pipeline.recognizer.register_faces(
        name=name,
        role=role,
        images=images,
        photo_paths=paths,
        radiation_profile=_profile_from_form(role),
        quality_threshold=float(request.form.get("quality_threshold", 0.48)),
    )
    if not result.get("success"):
        for path in paths:
            if os.path.exists(path):
                os.remove(path)
        return jsonify(result), 400

    pipeline.invalidate_identity(None)
    return jsonify({
        "success": True,
        "message": f"已完成 {name} 的高可信人脸模板注册",
        **result,
    })


def _profile_from_form(role: str) -> dict | None:
    if role not in RADIOACTIVE_ROLES:
        return None
    return {
        "radionuclide": request.form.get("radionuclide", "I-131"),
        "administered_activity_mbq": request.form.get("administered_activity_mbq", "0"),
        "administration_time": request.form.get("administration_time"),
        "release_time": request.form.get("release_time"),
        "release_dose_rate_1m_uSv_h": request.form.get("release_dose_rate_1m_uSv_h"),
        "effective_half_life_h": request.form.get("effective_half_life_h"),
        "attenuation_factor": request.form.get("attenuation_factor", "1.0"),
        "profile_status": request.form.get("profile_status", "active"),
        "confidence_level": request.form.get("confidence_level", "medium"),
        "notes": request.form.get("profile_notes"),
    }


@personnel_bp.route("/api/personnel/<int:person_id>", methods=["DELETE"])
def delete_person(person_id):
    db = current_app.config.get("DB")
    pipeline = current_app.config.get("PIPELINE")
    if db:
        paths = db.get_person_file_paths(person_id)
        db.delete_person(person_id)
        for path in paths:
            if path and os.path.exists(path):
                try:
                    os.remove(path)
                except OSError:
                    current_app.logger.warning("无法删除人脸样本文件: %s", path)
    if pipeline:
        pipeline.invalidate_identity(person_id)
    return jsonify({"success": True})


@personnel_bp.route("/api/personnel/<int:person_id>", methods=["GET"])
def get_person(person_id):
    db = current_app.config.get("DB")
    if db is None:
        return jsonify({"error": "数据库未就绪"}), 503
    person = db.get_person_detail(person_id)
    if person is None:
        return jsonify({"error": "人员不存在"}), 404
    return jsonify({"person": person})


@personnel_bp.route("/api/personnel/<int:person_id>/profile", methods=["GET"])
def get_person_profile(person_id):
    db = current_app.config.get("DB")
    if db is None:
        return jsonify({"error": "database unavailable"}), 503
    person = db.get_person_detail(person_id)
    if person is None:
        return jsonify({"error": "person not found"}), 404
    return jsonify({
        "person": person,
        "summary": db.get_person_trace_summary(person_id),
        "contacts": db.get_person_contact_history(person_id, limit=300),
        "recognitions": db.get_person_recognition_history(person_id, limit=120),
    })


@personnel_bp.route("/api/personnel/<int:person_id>", methods=["PUT"])
def update_person(person_id):
    db = current_app.config.get("DB")
    pipeline = current_app.config.get("PIPELINE")
    if db is None:
        return jsonify({"error": "数据库未就绪"}), 503

    payload = request.get_json(silent=True) or {}
    name = str(payload.get("name", "")).strip()
    role = str(payload.get("role", "")).strip()
    if not name:
        return jsonify({"error": "姓名不能为空"}), 400
    if role not in ROLE_ALLOWLIST:
        return jsonify({"error": "人员类别不合法"}), 400

    profile = payload.get("radiation_profile") if role in RADIOACTIVE_ROLES else None
    ok = db.update_person(person_id, name=name, role=role, radiation_profile=profile)
    if not ok:
        return jsonify({"error": "人员不存在"}), 404
    if pipeline:
        pipeline.invalidate_identity(person_id)
    return jsonify({"success": True, "person": db.get_person_detail(person_id)})


@personnel_bp.route("/api/personnel/<int:person_id>/radiation/timeline", methods=["GET"])
def person_radiation_timeline(person_id):
    db = current_app.config.get("DB")
    cfg = current_app.config.get("APP_CONFIG", {}).get("radiation", {})
    if db is None:
        return jsonify({"error": "数据库未就绪"}), 503
    person = db.get_person_detail(person_id)
    if person is None:
        return jsonify({"error": "人员不存在"}), 404
    profile = person.get("radiation_profile")
    if not profile:
        return jsonify({"person": person, "profile": None, "points": [], "note": "该人员没有患者级核素档案"})

    now = datetime.now()
    current_rate, meta = profile_dose_rate_uSv_h(
        profile=profile,
        distance_m=1.0,
        fallback_radionuclide=cfg.get("default_radionuclide", "I-131"),
        fallback_activity_mbq=float(cfg.get("default_activity_mbq", 5550)),
        fallback_attenuation_factor=float(cfg.get("attenuation_factor", 1.0)),
        now=now,
    )
    half_life_h = float(meta.get("effective_half_life_h") or get_radionuclide(meta["radionuclide"]).half_life_h)
    offsets_h = [0, 2, 6, 12, 24, 48, 72, 168]
    points = []
    for h in offsets_h:
        t = now + timedelta(hours=h)
        rate, point_meta = profile_dose_rate_uSv_h(
            profile=profile,
            distance_m=1.0,
            fallback_radionuclide=cfg.get("default_radionuclide", "I-131"),
            fallback_activity_mbq=float(cfg.get("default_activity_mbq", 5550)),
            fallback_attenuation_factor=float(cfg.get("attenuation_factor", 1.0)),
            now=t,
        )
        points.append({
            "offset_h": h,
            "time": t.strftime("%Y-%m-%d %H:%M"),
            "dose_rate_1m_uSv_h": rate,
            "activity_mbq": point_meta.get("activity_mbq", 0.0),
        })
    return jsonify({
        "person": {k: person[k] for k in ("id", "name", "role", "template_quality", "sample_count") if k in person},
        "profile": profile,
        "current": {
            "dose_rate_1m_uSv_h": current_rate,
            "radionuclide": meta["radionuclide"],
            "activity_mbq": meta["activity_mbq"],
            "method": meta["method"],
            "confidence": meta["confidence"],
            "elapsed_h": meta["elapsed_h"],
            "effective_half_life_h": half_life_h,
        },
        "points": points,
        "formula_note": "优先使用出院 1m 实测剂量率并按有效半衰期衰减；没有实测值时，按个人给药活度、给药时间和核素半衰期/有效半衰期估算。该估算用于安防趋势与接触史，不替代临床放行测量。",
    })


@personnel_bp.route("/api/alerts", methods=["GET"])
def get_alerts():
    db = current_app.config.get("DB")
    if db is None:
        return jsonify({"alerts": []})
    alerts = db.get_recent_alerts(limit=50)
    for alert in alerts:
        path = alert.get("screenshot_path")
        alert["screenshot_url"] = f"/evidence/{os.path.basename(path)}" if path else ""
    return jsonify({"alerts": alerts})


@personnel_bp.route("/api/contacts", methods=["GET"])
def get_contacts():
    db = current_app.config.get("DB")
    if db is None:
        return jsonify({"contacts": []})
    return jsonify({"contacts": db.get_recent_contacts(limit=100)})


@personnel_bp.route("/api/contacts/summary", methods=["GET"])
def get_contact_summary():
    db = current_app.config.get("DB")
    if db is None:
        return jsonify({"summary": {}})
    return jsonify({"summary": db.get_contact_summary()})
