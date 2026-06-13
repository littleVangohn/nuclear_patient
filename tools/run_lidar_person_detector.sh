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

exec python3 "$PROJECT_DIR/tools/lidar_person_detector.py" \
  --point-lio-ws "$POINT_LIO_WS" \
  "$@"
