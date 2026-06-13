#!/usr/bin/env bash
set -euo pipefail

# Project-local controller for the external MID360 + Point-LIO workspace.
# The ROS packages and driver stay in POINT_LIO_WS; this script only starts,
# stops, monitors, and tails logs from this project directory.

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -f "$PROJECT_DIR/.env" ]]; then
  set -a
  source "$PROJECT_DIR/.env"
  set +a
fi
POINT_LIO_WS="${POINT_LIO_WS:-/home/rc2/point_lio_ws}"
RUN_DIR="$PROJECT_DIR/.run/point_lio"
DRIVER_PID_FILE="$RUN_DIR/livox_driver.pid"
MAPPING_PID_FILE="$RUN_DIR/point_lio.pid"

mkdir -p "$RUN_DIR"

load_env() {
  set +u
  source /opt/ros/humble/setup.bash
  source "$POINT_LIO_WS/install/setup.bash"
  set -u
}

is_pid_alive() {
  local pid="${1:-}"
  [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null
}

read_pid() {
  local file="$1"
  [[ -f "$file" ]] && cat "$file" || true
}

start_all() {
  local rviz="${1:-false}"
  load_env

  local dp mp
  dp="$(read_pid "$DRIVER_PID_FILE")"
  mp="$(read_pid "$MAPPING_PID_FILE")"
  if is_pid_alive "$dp" || is_pid_alive "$mp"; then
    echo "[warn] Point-LIO already running"
    status_all
    return 0
  fi

  echo "[start] livox_ros_driver2 (MID360)"
  ros2 launch livox_ros_driver2 msg_MID360_launch.py >"$RUN_DIR/driver.log" 2>&1 &
  echo $! >"$DRIVER_PID_FILE"

  sleep 2

  echo "[start] point_lio mapping_mid360 (rviz:=$rviz)"
  ros2 launch point_lio mapping_mid360.launch.py rviz:=$rviz >"$RUN_DIR/mapping.log" 2>&1 &
  echo $! >"$MAPPING_PID_FILE"

  echo "[ok] Point-LIO started"
  status_all
}

stop_all() {
  local dp mp
  dp="$(read_pid "$DRIVER_PID_FILE")"
  mp="$(read_pid "$MAPPING_PID_FILE")"

  if is_pid_alive "$mp"; then kill "$mp" 2>/dev/null || true; fi
  if is_pid_alive "$dp"; then kill "$dp" 2>/dev/null || true; fi

  rm -f "$DRIVER_PID_FILE" "$MAPPING_PID_FILE"
  pkill -f "pointlio_mapping|livox_ros_driver2_node" 2>/dev/null || true
  echo "[ok] Point-LIO stopped"
}

status_all() {
  local dp mp ds ms
  dp="$(read_pid "$DRIVER_PID_FILE")"
  mp="$(read_pid "$MAPPING_PID_FILE")"

  if is_pid_alive "$dp"; then ds="running(pid=$dp)"; else ds="stopped"; fi
  if is_pid_alive "$mp"; then ms="running(pid=$mp)"; else ms="stopped"; fi

  echo "driver:  $ds"
  echo "mapping: $ms"
  echo "logs:"
  echo "- $RUN_DIR/driver.log"
  echo "- $RUN_DIR/mapping.log"
}

monitor_all() {
  load_env
  python3 "$PROJECT_DIR/tools/monitor_point_lio_odom.py" --topic /aft_mapped_to_init
}

show_logs() {
  echo "--- driver.log (tail) ---"
  tail -n 60 "$RUN_DIR/driver.log" 2>/dev/null || true
  echo "--- mapping.log (tail) ---"
  tail -n 60 "$RUN_DIR/mapping.log" 2>/dev/null || true
}

show_help() {
  cat <<EOF
Project-local MID360 + Point-LIO controller

Usage:
  $0 start [--rviz]
  $0 stop
  $0 restart [--rviz]
  $0 status
  $0 monitor
  $0 logs

External workspace:
  POINT_LIO_WS=$POINT_LIO_WS
EOF
}

CMD="${1:-start}"
case "$CMD" in
  start)
    if [[ "${2:-}" == "--rviz" ]]; then start_all true; else start_all false; fi
    ;;
  stop)
    stop_all
    ;;
  restart)
    stop_all
    if [[ "${2:-}" == "--rviz" ]]; then start_all true; else start_all false; fi
    ;;
  status)
    status_all
    ;;
  monitor)
    monitor_all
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
