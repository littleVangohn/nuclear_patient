# Camera-Guided LiDAR Fusion

This is the current minimum path for the MID360 + camera setup:

1. The vision app detects/tracks people and identifies the patient.
2. `main.py` writes camera tracks to `data/lidar_bridge/camera_tracks.json`.
3. `tools/camera_lidar_fusion_node.py` runs in the ROS 2 Python environment.
4. The fusion node accumulates `/livox/lidar` points in the Point-LIO `camera_init` world frame, projects points into each camera bbox, and writes results to `data/lidar_bridge/measurements.json`.
5. `LiDARFusionInterface` reads those measurements and updates each target's distance and world position.

## Start

One-command full stack:

```bash
cd /home/rc2/RadiationMonitorVision_handoff_20260612_203143
./tools/rmv_full_stack.sh start
```

Stop everything:

```bash
./tools/rmv_full_stack.sh stop
```

Status/logs:

```bash
./tools/rmv_full_stack.sh status
./tools/rmv_full_stack.sh logs
```

Manual mode:

Terminal 1:

```bash
cd /home/rc2/RadiationMonitorVision_handoff_20260612_203143
./tools/point_lio_control.sh start
```

Terminal 2:

```bash
cd /home/rc2/RadiationMonitorVision_handoff_20260612_203143
/home/rc2/miniconda3/envs/yolo8/bin/python main.py
```

Terminal 3:

```bash
cd /home/rc2/RadiationMonitorVision_handoff_20260612_203143
./tools/run_camera_lidar_fusion.sh
```

Terminal 4, optional debug:

```bash
cd /home/rc2/RadiationMonitorVision_handoff_20260612_203143
./tools/watch_camera_lidar_bridge.sh
```

## RViz

The full-stack script opens:

```text
rviz_camera_lidar_fusion.rviz
```

Displays included:

```text
/cloud_registered
/rmv/lidar/camera_fusion_points
/rmv/lidar/camera_fusion_markers
```

If using a different RViz session, add:

```text
/rmv/lidar/camera_fusion_points
/rmv/lidar/camera_fusion_markers
```

`camera_fusion_points` is the selected point cloud that landed in camera person boxes.
`camera_fusion_markers` is the fused LiDAR position for each camera track.

## Web

Open:

```text
http://127.0.0.1:5000
```

Each person card shows:

```text
distance, LIDAR confidence / point count, W(world x,y,z), L(lidar x,y,z)
```

## Important Parameters

Camera is currently configured as 0.6 m above MID360:

```yaml
lidar.calibration.camera_to_lidar_extrinsic[2][3] = 0.6
```

The fusion node accumulates 1.5 s of point cloud by default:

```bash
./tools/run_camera_lidar_fusion.sh --window-sec 1.5
```

For a denser but slower/stickier cloud:

```bash
./tools/run_camera_lidar_fusion.sh --window-sec 2.0 --depth-band-m 0.8
```
