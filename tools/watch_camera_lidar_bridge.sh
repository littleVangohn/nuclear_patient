#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -f "$PROJECT_DIR/.env" ]]; then
  set -a
  source "$PROJECT_DIR/.env"
  set +a
fi
YOLO_PYTHON="${YOLO_PYTHON:-/home/rc2/miniconda3/envs/yolo8/bin/python}"
BRIDGE_DIR="$PROJECT_DIR/data/lidar_bridge"

while true; do
  clear
  date '+%F %T'
  echo
  echo "== camera tracks =="
  if [[ -f "$BRIDGE_DIR/camera_tracks.json" ]]; then
    "$YOLO_PYTHON" -m json.tool "$BRIDGE_DIR/camera_tracks.json" | sed -n '1,120p'
  else
    echo "waiting for $BRIDGE_DIR/camera_tracks.json"
  fi
  echo
  echo "== lidar measurements =="
  if [[ -f "$BRIDGE_DIR/measurements.json" ]]; then
    "$YOLO_PYTHON" -m json.tool "$BRIDGE_DIR/measurements.json" | sed -n '1,160p'
  else
    echo "waiting for $BRIDGE_DIR/measurements.json"
  fi
  sleep 1
done
