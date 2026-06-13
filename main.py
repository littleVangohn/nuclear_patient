"""
RadiationMonitorVision - 核辐射安全视觉监控系统
启动命令: python main.py
"""
import sys
import os
import time
import threading
import traceback
import cv2
import json
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.config_loader import ConfigLoader
from utils.video_source import VideoSource
from utils.drawing import draw_targets, draw_hud
from database.face_db import FaceDatabase
from core.pipeline import VisionPipeline
from fusion.interface import LiDARFusionInterface
from web.app import create_app, socketio
from web.routes.stream import update_frame, update_raw_frame


def write_camera_tracks_for_lidar(targets, frame_shape, config: dict, timestamp: float):
    lidar_cfg = config.get("lidar", {})
    data_dir = config.get("system", {}).get("data_dir", "data")
    bridge_dir = Path(lidar_cfg.get("bridge_dir", os.path.join(data_dir, "lidar_bridge")))
    tracks_path = Path(lidar_cfg.get("tracks_path", bridge_dir / "camera_tracks.json"))
    tmp_path = tracks_path.with_suffix(tracks_path.suffix + ".tmp")
    bridge_dir.mkdir(parents=True, exist_ok=True)

    height, width = frame_shape[:2]
    payload = {
        "timestamp": timestamp,
        "frame_width": int(width),
        "frame_height": int(height),
        "tracks": [
            {
                "track_id": int(t.track_id),
                "bbox": [float(v) for v in t.bbox],
                "position_2d": [float(v) for v in t.position_2d],
                "name": t.identity.name,
                "role": t.identity.role,
                "identity_status": t.identity.status,
                "identity_confidence": float(t.identity.confidence),
                "detector_confidence": float(t.detector_confidence),
            }
            for t in targets
        ],
    }
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    tmp_path.replace(tracks_path)


def vision_loop(pipeline: VisionPipeline, lidar: LiDARFusionInterface,
                video: VideoSource, config: dict):
    print("[VisionLoop] vision processing thread started")
    video_cfg = config.get("video", {})
    perf_cfg = config.get("performance", {})
    process_max_width = int(video_cfg.get("process_max_width", 1280))
    analysis_fps_limit = float(perf_cfg.get("analysis_fps_limit", 10))
    display_target_ttl_s = float(perf_cfg.get("display_target_ttl_s", 0.8))
    target_soft_hold_s = float(perf_cfg.get("target_soft_hold_s", 0.0))
    lidar_live_emit_hz = float(perf_cfg.get("lidar_live_emit_hz", 6.0))
    lidar_live_hold_s = float(perf_cfg.get("lidar_live_hold_s", 3.0))
    min_analysis_interval = 1.0 / max(1.0, analysis_fps_limit)
    last_analysis_ts = 0.0
    analysis_busy = threading.Event()
    latest_targets = []
    latest_targets_ts = 0.0
    last_nonempty_targets = []
    last_nonempty_targets_ts = 0.0
    latest_ai_fps = 0.0
    latest_lock = threading.Lock()
    consecutive_errors = 0

    def emit_targets_for(targets, fps):
        targets_data = []
        for t in targets:
            targets_data.append({
                "track_id": t.track_id,
                "name": t.identity.name,
                "role": t.identity.role,
                "identity_status": t.identity.status,
                "identity_confidence": t.identity.confidence,
                "detector_confidence": t.detector_confidence,
                "evidence_count": t.identity.evidence_count,
                "distance_m": t.distance_m,
                "fusion_confidence": t.fusion_confidence,
                "position_world_m": t.position_world_m,
                "position_lidar_m": t.position_lidar_m,
                "lidar_point_count": t.lidar_point_count,
                "radionuclide": t.radionuclide,
                "activity_mbq": t.activity_mbq,
                "dose_method": t.dose_method,
                "dose_confidence": t.dose_confidence,
                "source_name": t.source_name,
                "source_track_id": t.source_track_id,
                "dose_rate_uSv_h": t.dose_rate_uSv_h,
                "incremental_dose_uSv": t.incremental_dose_uSv,
                "cumulative_dose_uSv": t.cumulative_dose_uSv,
                "contact_duration_s": t.contact_duration_s,
                "alert_level": t.alert_level,
            })

        socketio.emit("targets_update", {
            "targets": targets_data,
            "fps": fps
        })

    def emit_targets(result):
        emit_targets_for(result.targets, result.fps)

    def analyze_frame(frame_for_ai):
        nonlocal latest_targets, latest_targets_ts, last_nonempty_targets, last_nonempty_targets_ts, latest_ai_fps, consecutive_errors
        try:
            result = pipeline.process_frame(frame_for_ai)
            h = frame_for_ai.shape[0]
            write_camera_tracks_for_lidar(result.targets, frame_for_ai.shape, config, result.timestamp)
            result.targets = lidar.fuse_targets(result.targets, h)
            result.alerts = pipeline.finalize_fused_targets(result.targets, result.timestamp)

            annotated = draw_targets(result.annotated_frame, result.targets)
            result.alerts = pipeline.record_alert_evidence(result.alerts, annotated)

            now = time.time()
            should_emit = True
            with latest_lock:
                latest_ai_fps = result.fps
                if result.targets:
                    latest_targets = result.targets
                    latest_targets_ts = now
                    last_nonempty_targets = list(result.targets)
                    last_nonempty_targets_ts = now
                elif (
                    last_nonempty_targets
                    and target_soft_hold_s > 0
                    and now - last_nonempty_targets_ts <= target_soft_hold_s
                ):
                    should_emit = False
                else:
                    latest_targets = []
                    latest_targets_ts = now

            if should_emit:
                emit_targets(result)
            for alert in result.alerts:
                socketio.emit("alert", alert)
            consecutive_errors = 0
        except Exception:
            consecutive_errors += 1
            print(f"[VisionLoop] frame processing error #{consecutive_errors}")
            traceback.print_exc()
            time.sleep(min(1.0, 0.1 * consecutive_errors))
        finally:
            analysis_busy.clear()

    def lidar_emit_loop():
        interval_s = 1.0 / max(1.0, lidar_live_emit_hz)
        while True:
            time.sleep(interval_s)
            with latest_lock:
                now = time.time()
                if latest_targets and now - latest_targets_ts <= lidar_live_hold_s:
                    targets_snapshot = list(latest_targets)
                elif last_nonempty_targets and now - last_nonempty_targets_ts <= lidar_live_hold_s:
                    targets_snapshot = list(last_nonempty_targets)
                else:
                    continue
                fps_snapshot = latest_ai_fps
            if not targets_snapshot:
                continue
            try:
                lidar.fuse_targets(targets_snapshot, 0)
                emit_targets_for(targets_snapshot, fps_snapshot)
            except Exception:
                print("[VisionLoop] lidar refresh emit error")
                traceback.print_exc()

    threading.Thread(target=lidar_emit_loop, daemon=True).start()

    while True:
        try:
            ret, frame = video.read()
            if not ret or frame is None:
                time.sleep(0.05)
                continue

            # Keep the C922 stream high enough for face detail, while allowing
            # lower-power machines to cap processing width from config.
            h, w = frame.shape[:2]
            if process_max_width > 0 and w > process_max_width:
                scale = process_max_width / w
                frame = cv2.resize(frame, (process_max_width, int(h * scale)), interpolation=cv2.INTER_LINEAR)

            update_raw_frame(frame)
            now = time.time()
            if not analysis_busy.is_set() and now - last_analysis_ts >= min_analysis_interval:
                analysis_busy.set()
                last_analysis_ts = now
                threading.Thread(target=analyze_frame, args=(frame.copy(),), daemon=True).start()

            with latest_lock:
                if time.time() - latest_targets_ts <= display_target_ttl_s:
                    display_targets = list(latest_targets)
                else:
                    display_targets = []
                display_fps = latest_ai_fps

            annotated = draw_targets(frame.copy(), display_targets)
            annotated = draw_hud(annotated, display_fps, len(display_targets))
            update_frame(annotated)
        except Exception:
            consecutive_errors += 1
            print(f"[VisionLoop] frame processing error #{consecutive_errors}")
            traceback.print_exc()
            time.sleep(min(1.0, 0.1 * consecutive_errors))


def main():
    print("=" * 60)
    print("  RadiationMonitorVision - 核辐射安全视觉监控系统")
    print("  Nuclear Radiation Security Vision Monitoring System")
    print("=" * 60)

    config = ConfigLoader("config.yaml").load()

    data_dir = config["system"]["data_dir"]
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(os.path.join(data_dir, "registered_faces"), exist_ok=True)

    db_path = os.path.join(data_dir, "face_database.db")
    db = FaceDatabase(db_path)
    print(f"[DB] 数据库已初始化: {db_path}")

    print("[Pipeline] 正在加载视觉引擎...")
    pipeline = VisionPipeline(config, db)
    print("[Pipeline] 视觉引擎加载完成")

    lidar_cfg = config.get("lidar", {})
    lidar = LiDARFusionInterface(mode=lidar_cfg.get("mode", "mock"), config=lidar_cfg)
    print(f"[LiDAR] 融合接口已初始化 (模式: {lidar_cfg.get('mode', 'mock')})")

    video_cfg = config.get("video", {})
    video = VideoSource(
        source_type=video_cfg.get("source_type", "usb"),
        source_uri=str(video_cfg.get("source_uri", "0")),
        resolution=tuple(video_cfg.get("resolution", [1280, 720])),
        fps=video_cfg.get("fps_limit", None),
        backend=video_cfg.get("backend", "dshow"),
        fourcc=video_cfg.get("fourcc"),
        buffer_size=video_cfg.get("buffer_size", 1),
        enhancement=video_cfg.get("enhancement", {}),
        threaded_capture=video_cfg.get("threaded_capture", False),
        max_stale_frame_s=video_cfg.get("max_stale_frame_s", 1.5),
    )
    print(f"[Video] 视频源已打开: {video_cfg.get('source_type')} -> {video_cfg.get('source_uri')}")

    print(f"[Video] Actual capture status: {video.status}")

    app, sio = create_app(config, pipeline, lidar, db, video)

    vision_thread = threading.Thread(
        target=vision_loop,
        args=(pipeline, lidar, video, config),
        daemon=True
    )
    vision_thread.start()

    web_cfg = config.get("web", {})
    host = web_cfg.get("host", "0.0.0.0")
    port = web_cfg.get("port", 5000)
    print(f"\n[Web] 监控中控台已启动: http://localhost:{port}")
    print(f"[Web] 人员管理页面: http://localhost:{port}/personnel")
    print("-" * 60)

    sio.run(app, host=host, port=port, debug=False, allow_unsafe_werkzeug=True)


if __name__ == "__main__":
    main()
