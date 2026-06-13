#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -f "$PROJECT_DIR/.env" ]]; then
  set -a
  source "$PROJECT_DIR/.env"
  set +a
fi
POINT_LIO_WS="${POINT_LIO_WS:-/home/rc2/point_lio_ws}"
YOLO_PYTHON="${YOLO_PYTHON:-/home/rc2/miniconda3/envs/yolo8/bin/python}"
RUN_DIR="$PROJECT_DIR/.run"
VISION_PID_FILE="$RUN_DIR/vision.pid"
FUSION_PID_FILE="$RUN_DIR/camera_lidar_fusion.pid"
RVIZ_PID_FILE="$RUN_DIR/rviz.pid"

mkdir -p "$RUN_DIR"

is_pid_alive() {
  local pid="${1:-}"
  [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null
}

read_pid() {
  local file="$1"
  [[ -f "$file" ]] && cat "$file" || true
}

start_lio() {
  echo "[start] MID360 + Point-LIO"
  "$PROJECT_DIR/tools/point_lio_control.sh" start
}

start_rviz() {
  local pid
  pid="$(read_pid "$RVIZ_PID_FILE")"
  if is_pid_alive "$pid"; then
    echo "[skip] rviz already running(pid=$pid)"
    return 0
  fi
  echo "[start] RViz with RMV fusion displays"
  bash -lc "source /opt/ros/humble/setup.bash; source '$POINT_LIO_WS/install/setup.bash'; rviz2 -d '$PROJECT_DIR/rviz_camera_lidar_fusion.rviz'" >"$RUN_DIR/rviz.log" 2>&1 &
  echo $! >"$RVIZ_PID_FILE"
}

start_vision() {
  local pid
  pid="$(read_pid "$VISION_PID_FILE")"
  if is_pid_alive "$pid"; then
    echo "[skip] vision already running(pid=$pid)"
    return 0
  fi
  echo "[start] vision web + face recognition"
  cd "$PROJECT_DIR"
  "$YOLO_PYTHON" main.py >"$RUN_DIR/vision.log" 2>&1 &
  echo $! >"$VISION_PID_FILE"
}

start_fusion() {
  local pid
  pid="$(read_pid "$FUSION_PID_FILE")"
  if is_pid_alive "$pid"; then
    echo "[skip] camera-lidar fusion already running(pid=$pid)"
    return 0
  fi
  echo "[start] camera-guided lidar fusion"
  cd "$PROJECT_DIR"
  ./tools/run_camera_lidar_fusion.sh --window-sec "${RMV_LIDAR_WINDOW_SEC:-1.5}" >"$RUN_DIR/camera_lidar_fusion.log" 2>&1 &
  echo $! >"$FUSION_PID_FILE"
}

stop_project_processes() {
  local vp fp
  vp="$(read_pid "$VISION_PID_FILE")"
  fp="$(read_pid "$FUSION_PID_FILE")"
  if is_pid_alive "$fp"; then kill "$fp" 2>/dev/null || true; fi
  if is_pid_alive "$vp"; then kill "$vp" 2>/dev/null || true; fi
  local rp
  rp="$(read_pid "$RVIZ_PID_FILE")"
  if is_pid_alive "$rp"; then kill "$rp" 2>/dev/null || true; fi
  rm -f "$VISION_PID_FILE" "$FUSION_PID_FILE" "$RVIZ_PID_FILE"
  pkill -f "$PROJECT_DIR/tools/camera_lidar_fusion_node.py" 2>/dev/null || true
  pkill -f "$PROJECT_DIR/main.py" 2>/dev/null || true
  pkill -f "rviz2 -d $PROJECT_DIR/rviz_camera_lidar_fusion.rviz" 2>/dev/null || true
}

stop_all() {
  echo "[stop] project processes"
  stop_project_processes
  echo "[stop] MID360 + Point-LIO + RViz"
  "$PROJECT_DIR/tools/point_lio_control.sh" stop || true
}

status_one() {
  local name="$1"
  local file="$2"
  local pid
  pid="$(read_pid "$file")"
  if is_pid_alive "$pid"; then
    echo "$name: running(pid=$pid)"
  else
    echo "$name: stopped"
  fi
}

status_all() {
  echo "== RadiationMonitorVision =="
  status_one "vision" "$VISION_PID_FILE"
  status_one "fusion" "$FUSION_PID_FILE"
  status_one "rviz" "$RVIZ_PID_FILE"
  echo "logs:"
  echo "- $RUN_DIR/vision.log"
  echo "- $RUN_DIR/camera_lidar_fusion.log"
  echo "- $RUN_DIR/rviz.log"
  echo
  echo "== Point-LIO =="
  "$PROJECT_DIR/tools/point_lio_control.sh" status || true
  echo
  echo "web: http://127.0.0.1:5000"
  echo "rviz:"
  echo "- /cloud_registered"
  echo "- /rmv/lidar/camera_fusion_points"
  echo "- /rmv/lidar/camera_fusion_markers"
  echo
  bridge_status
}

bridge_status() {
  PROJECT_DIR="$PROJECT_DIR" "$YOLO_PYTHON" - <<'PY'
import json, time
import os
from pathlib import Path
root = Path(os.environ["PROJECT_DIR"]) / "data" / "lidar_bridge"
for name in ("camera_tracks.json", "measurements.json"):
    p = root / name
    if not p.exists():
        print(f"{name}: missing")
        continue
    age = time.time() - p.stat().st_mtime
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"{name}: age={age:.1f}s invalid({exc})")
        continue
    if name == "camera_tracks.json":
        print(f"{name}: age={age:.1f}s tracks={len(data.get('tracks', []))}")
    else:
        targets = data.get("targets", [])
        points = data.get("point_count", 0)
        print(f"{name}: age={age:.1f}s fused={len(targets)} accumulated_points={points}")
        for t in targets[:5]:
            print(f"  track#{t.get('track_id')} d={t.get('distance_m')}m W={t.get('center_world_m')} pts={t.get('point_count')} conf={t.get('confidence')}")
PY
}

show_logs() {
  echo "--- vision.log ---"
  tail -n 80 "$RUN_DIR/vision.log" 2>/dev/null || true
  echo
  echo "--- camera_lidar_fusion.log ---"
  tail -n 80 "$RUN_DIR/camera_lidar_fusion.log" 2>/dev/null || true
  echo
  echo "--- rviz.log ---"
  tail -n 80 "$RUN_DIR/rviz.log" 2>/dev/null || true
  echo
  echo "--- point_lio logs ---"
  "$PROJECT_DIR/tools/point_lio_control.sh" logs || true
}

show_help() {
  cat <<EOF
RadiationMonitorVision full stack helper

Usage:
  $0 start
  $0 stop
  $0 restart
  $0 status
  $0 logs

Starts:
  - MID360 livox_ros_driver2
  - Point-LIO mapping
  - RViz with project fusion displays
  - Vision web app and face recognition
  - Camera-guided LiDAR fusion

Web:
  http://127.0.0.1:5000

RViz topics:
  /cloud_registered
  /rmv/lidar/camera_fusion_points
  /rmv/lidar/camera_fusion_markers
EOF
}

CMD="${1:-start}"
case "$CMD" in
  start)
    start_lio
    sleep 2
    start_vision
    sleep 4
    start_fusion
    sleep 1
    start_rviz
    sleep 1
    status_all
    ;;
  stop)
    stop_all
    ;;
  restart)
    stop_all
    sleep 2
    "$0" start
    ;;
  status)
    status_all
    ;;
  logs)
    show_logs
    ;;
  -h|--help|help)
    show_help
    ;;
  *)
    echo "[error] unknown command: $CMD"
    show_help
    exit 1
    ;;
esac
