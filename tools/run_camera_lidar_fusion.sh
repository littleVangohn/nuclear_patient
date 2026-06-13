#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -f "$PROJECT_DIR/.env" ]]; then
  set -a
  source "$PROJECT_DIR/.env"
  set +a
fi
POINT_LIO_WS="${POINT_LIO_WS:-/home/rc2/point_lio_ws}"

set +u
source /opt/ros/humble/setup.bash
source "$POINT_LIO_WS/install/setup.bash"
set -u

cd "$PROJECT_DIR"
exec python3 "$PROJECT_DIR/tools/camera_lidar_fusion_node.py" \
  --project-config "$PROJECT_DIR/config.yaml" \
  --point-lio-ws "$POINT_LIO_WS" \
  --bridge-dir "$PROJECT_DIR/data/lidar_bridge" \
  --tracks-path "$PROJECT_DIR/data/lidar_bridge/camera_tracks.json" \
  --measurements-path "$PROJECT_DIR/data/lidar_bridge/measurements.json" \
  "$@"
