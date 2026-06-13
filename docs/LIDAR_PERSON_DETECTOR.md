# Minimal LiDAR Person Detector

This node uses the existing `/home/rc2/point_lio_ws` MID360 + Point-LIO stack.
It subscribes to raw LiDAR points and Point-LIO odometry, transforms points into
the Point-LIO initial world frame, clusters human-like vertical point groups,
and publishes JSON targets.

## Start Point-LIO

```bash
cd /home/rc2/RadiationMonitorVision_handoff_20260612_203143
./tools/point_lio_control.sh start
```

Expected input topics:

```text
/livox/lidar
/aft_mapped_to_init
```

## Run Detector

From this project directory:

```bash
./tools/run_lidar_person_detector.sh
```

To start Point-LIO from the detector script:

```bash
./tools/run_lidar_person_detector.sh --start-lio
```

Output topic:

```text
/rmv/lidar/person_targets
```

Echo output:

```bash
source /opt/ros/humble/setup.bash
source /home/rc2/point_lio_ws/install/setup.bash
ros2 topic echo /rmv/lidar/person_targets
```

## Output

Each message is a `std_msgs/msg/String` JSON payload:

```json
{
  "world_frame": "camera_init",
  "lidar_world_m": [0.0, 0.0, 0.0],
  "person_count": 1,
  "persons": [
    {
      "track_id": 1,
      "center_world_m": [2.1, 0.4, 1.0],
      "foot_world_m": [2.1, 0.4, 0.1],
      "center_lidar_m": [2.0, 0.3, 0.8],
      "distance_m": 2.02,
      "angle_deg": 8.53,
      "height_m": 1.72,
      "confidence": 0.86
    }
  ]
}
```

`center_world_m` and `foot_world_m` are in the global Point-LIO frame whose
origin is the LiDAR pose when Point-LIO started.

## Useful Tuning

If ground height is known, disable auto floor:

```bash
./tools/run_lidar_person_detector.sh --no-auto-floor --floor-z 0.0
```

If sparse people are missed:

```bash
./tools/run_lidar_person_detector.sh --min-cluster-points 10 --min-person-height-m 0.55
```

If walls or equipment are detected as people:

```bash
./tools/run_lidar_person_detector.sh --max-person-width-m 0.9 --min-vertical-coverage 0.55
```
