# RadiationMonitorVision MID360 Handoff

核辐射安全视觉监控系统，当前版本实现：

- 摄像头检测人员、跟踪人员、识别人脸身份。
- 数据库中角色为 `隔离患者` 或 `出院限制期患者` 的人员被视为放射源/病人。
- MID360 + Point-LIO 提供全局点云和全局坐标系 `camera_init`。
- 相机 bbox 引导雷达点云投影，得到每个视觉 track 的雷达距离和全局坐标。
- Web 端显示身份、距离、雷达点数、融合置信度、全局坐标和剂量估算。
- RViz 显示 Point-LIO 点云、被相机框选中的人体点云、融合位置 marker。

## 目录

```text
.
├── main.py                              # Web + vision 主程序
├── config.yaml                          # 全局配置，相机内参、雷达外参、融合参数
├── rviz_camera_lidar_fusion.rviz        # 项目 RViz 配置
├── tools/
│   ├── rmv_full_stack.sh                # 一键启动/停止/状态/日志
│   ├── point_lio_control.sh             # 项目本地 Point-LIO 控制脚本
│   ├── monitor_point_lio_odom.py        # Point-LIO 里程计监控
│   ├── run_camera_lidar_fusion.sh       # 单独启动相机-雷达融合节点
│   ├── camera_lidar_fusion_node.py      # ROS2 融合节点
│   ├── watch_camera_lidar_bridge.sh     # 查看相机框和雷达结果 JSON
│   └── register_patient_from_folder.py  # 从文件夹批量录入病人照片
├── fusion/interface.py                  # 主程序读取雷达融合结果
├── data/
│   ├── face_database.db                 # 人脸/人员数据库
│   ├── import/mine/                     # 已导入的病人照片样本
│   └── lidar_bridge/
│       ├── camera_tracks.json           # 视觉程序输出给雷达节点
│       └── measurements.json            # 雷达节点输出给视觉程序
└── docs/
```

外部依赖但不放进本项目：

```text
/home/rc2/point_lio_ws
```

这个目录只作为 MID360 驱动、Point-LIO ROS 包和安装空间使用。项目控制脚本已经放在本项目 `tools/` 中。

## 路径配置

默认路径：

```text
POINT_LIO_WS=/home/rc2/point_lio_ws
YOLO_PYTHON=/home/rc2/miniconda3/envs/yolo8/bin/python
```

如果路径不同，复制 `.env.example`：

```bash
cd /home/rc2/RadiationMonitorVision_handoff_20260612_203143
cp .env.example .env
```

然后修改 `.env`。

## 一键启动

```bash
cd /home/rc2/RadiationMonitorVision_handoff_20260612_203143
./tools/rmv_full_stack.sh start
```

会启动：

- MID360 livox_ros_driver2
- Point-LIO mapping
- 视觉 Web + 人脸识别
- 相机引导雷达融合节点
- RViz 项目配置

Web：

```text
http://127.0.0.1:5000
```

## 停止/重启/状态/日志

```bash
./tools/rmv_full_stack.sh stop
./tools/rmv_full_stack.sh restart
./tools/rmv_full_stack.sh status
./tools/rmv_full_stack.sh logs
```

`status` 重点看：

```text
camera_tracks.json: age=0.xs tracks=N
measurements.json: age=0.xs fused=N accumulated_points=...
```

如果 `measurements.json age` 小于 1 秒，并且 Web 显示 `LIDAR > 0 / 点数 > 0`，当前距离和坐标就是实时雷达融合结果。

## Web 端怎么看

每个人卡片会显示：

```text
姓名 / 角色
距离：x.xx m 雷达
LIDAR 置信度 / 点数
W(world x,y,z)
L(lidar x,y,z)
剂量率 / 累计剂量 / 来源
```

含义：

- `x.xx m 雷达`：雷达点云投影到相机 bbox 后得到的距离。
- `等待雷达`：当前没有有效雷达融合结果，不要把距离当真。
- `W(...)`：Point-LIO 全局坐标，坐标系为 `camera_init`。
- `L(...)`：当前雷达坐标系下的位置。
- `LIDAR 0.86 / 3719点`：融合置信度和参与该人的点云数量。

## RViz 端怎么看

一键脚本会打开：

```text
rviz_camera_lidar_fusion.rviz
```

显示项：

```text
/cloud_registered
/rmv/lidar/camera_fusion_points
/rmv/lidar/camera_fusion_markers
```

含义：

- `/cloud_registered`：Point-LIO 全局累积点云。
- `/rmv/lidar/camera_fusion_points`：落入相机人体框并被选中的点云。
- `/rmv/lidar/camera_fusion_markers`：每个视觉 track 的雷达融合位置。

RViz 的 Fixed Frame 使用：

```text
camera_init
```

## 雷达融合策略

当前不是让 MID360 单独识别人形点云，而是：

1. 摄像头用 YOLO 检测人体 bbox。
2. 人脸识别确定每个人是谁。
3. 视觉程序写出 `data/lidar_bridge/camera_tracks.json`。
4. ROS2 融合节点订阅：

```text
/livox/lidar
/aft_mapped_to_init
```

5. 融合节点用 Point-LIO 位姿把点云变换到 `camera_init` 全局坐标。
6. 融合节点保留一段时间窗口点云，默认 1.5 秒。
7. 点云按相机内参和相机-雷达外参投影到图像。
8. 落在某个人 bbox 里的点，作为该人的候选点。
9. 过滤地面和深度离群点，输出该人的距离、全局坐标和点数。
10. Web 主程序读取 `data/lidar_bridge/measurements.json` 并实时推送到前端。

## 关键配置

相机内参在 `config.yaml`：

```yaml
camera_calibration:
  width: 1280
  height: 800
  k:
    - [956.80819, 0.0, 653.72184]
    - [0.0, 956.46353, 358.43826]
    - [0.0, 0.0, 1.0]
```

相机在雷达正上方 0.6 m：

```yaml
camera_calibration:
  mount:
    camera_above_lidar_m: 0.6

lidar:
  calibration:
    camera_to_lidar_extrinsic:
      - [0.0, 0.0, 1.0, 0.0]
      - [-1.0, 0.0, 0.0, 0.0]
      - [0.0, -1.0, 0.0, 0.6]
      - [0.0, 0.0, 0.0, 1.0]
```

雷达融合模式：

```yaml
lidar:
  mode: "camera_projected"
```

Web 坐标刷新：

```yaml
performance:
  lidar_live_emit_hz: 6
  lidar_live_hold_s: 3.0
```

## 调整点云密度

默认融合节点保留 1.5 秒点云：

```bash
./tools/run_camera_lidar_fusion.sh --window-sec 1.5
```

一键启动时改成 2 秒：

```bash
RMV_LIDAR_WINDOW_SEC=2.0 ./tools/rmv_full_stack.sh start
```

窗口更大，点云更密，但位置会更“拖影”，人移动时坐标会变慢。

## 病人照片录入

当前 `data/import/mine/` 已作为病人“潘泓仪”录入。

重新覆盖录入：

```bash
cd /home/rc2/RadiationMonitorVision_handoff_20260612_203143
/home/rc2/miniconda3/envs/yolo8/bin/python tools/register_patient_from_folder.py \
  --folder data/import/mine \
  --name '潘泓仪' \
  --role '隔离患者' \
  --replace-existing
```

角色为以下任意一个会被系统当作病人/放射源：

```text
隔离患者
出院限制期患者
```

其他未录入的人默认是未知/未授权人员。

## 单独启动组件

只启动 Point-LIO：

```bash
./tools/point_lio_control.sh start
```

停止 Point-LIO：

```bash
./tools/point_lio_control.sh stop
```

监控 Point-LIO 里程计：

```bash
./tools/point_lio_control.sh monitor
```

只启动视觉 Web：

```bash
/home/rc2/miniconda3/envs/yolo8/bin/python main.py
```

只启动相机-雷达融合：

```bash
./tools/run_camera_lidar_fusion.sh
```

查看相机框和雷达融合 JSON：

```bash
./tools/watch_camera_lidar_bridge.sh
```

## 常见问题

### Web 显示“等待雷达”

检查：

```bash
./tools/rmv_full_stack.sh status
```

如果：

```text
measurements.json: age=几十秒
```

说明雷达融合节点没有实时输出。看日志：

```bash
./tools/rmv_full_stack.sh logs
```

### Web 有人但 `LIDAR 0.00 / 0点`

说明相机识别到了人，但雷达点没有投影进 bbox。可能原因：

- 相机-雷达外参方向不对。
- 相机实际分辨率和内参分辨率不一致。
- 人太近或太远，MID360 点云太稀。
- bbox 太偏，点云落在框外。

### RViz 有点云但 Web 坐标不更新

检查：

```bash
./tools/watch_camera_lidar_bridge.sh
```

如果 `camera_tracks.json` 更新但 `measurements.json` 不更新，看融合节点日志。

如果两个 JSON 都更新但 Web 不更新，重启 Web：

```bash
./tools/rmv_full_stack.sh restart
```

### 相机打不开

日志里如果出现：

```text
can't open camera by index
```

检查摄像头设备：

```bash
ls /dev/video*
```

然后修改 `config.yaml`：

```yaml
video:
  source_uri: "0"
```

可改为 `"1"`、`"2"` 等。

### 是否是真实雷达距离

只有同时满足下面条件才是真实雷达融合距离：

```text
Web 显示：x.xx m 雷达
LIDAR 置信度 > 0
点数 > 0
measurements.json age < 1s
```

否则不要把距离当作真实雷达结果。
