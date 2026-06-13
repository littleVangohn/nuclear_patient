# LiDAR 模块接口规范

> 交接重点：视觉侧已经保留 `LiDARFusionInterface`，真实雷达队友只需要把 mock 测距替换成真实 LiDAR 数据源，并返回本文约定的目标数据。所有距离单位统一为 m，时间戳统一为 Unix 秒。

## 1. 目标

视觉模块负责摄像头画面中的人体检测、跟踪、人脸识别和身份确认。LiDAR 模块负责提供真实三维空间测距。两者通过目标级数据进行融合。

该接口目前已在 `fusion/interface.py` 中预留。队友后续只需要实现真实 LiDAR 数据源，并返回本规范定义的数据结构。

## 2. 单位约定

| 字段 | 单位 |
| --- | --- |
| 时间戳 | Unix 秒，float |
| 距离 | m |
| 角度 | degree |
| 坐标 | m |
| 置信度 | 0 到 1 |
| 距离标准差 | m |

## 2.1 运行模式

当前 `config.yaml` 中：

```yaml
lidar:
  mode: "mock"
```

含义：

- `mock`：视觉侧使用模拟距离，适合没有真实雷达时开发和比赛预演。
- `serial`：预留串口雷达接入模式，例如通过 COM 口读取距离或点云目标。
- `network`：预留网络雷达接入模式，例如通过 UDP/TCP/HTTP/WebSocket 接收目标。

真实接入时建议先保持接口不变，只替换 `fusion/interface.py` 内部的数据源实现。

## 3. LiDAR 输出目标

```json
{
  "target_id": 12,
  "timestamp": 1780416000.123,
  "distance_m": 2.63,
  "angle_deg": -7.4,
  "x_m": 2.61,
  "y_m": -0.34,
  "z_m": 0.0,
  "confidence": 0.92,
  "distance_std_m": 0.03
}
```

字段说明：

- `target_id`: LiDAR 自己的目标 ID，可为空。视觉融合不强依赖它。
- `timestamp`: 测距时间，必须提供，用于相机帧时间同步。
- `distance_m`: 相对 LiDAR 原点的径向距离，必须提供。
- `angle_deg`: 水平角，可选但强烈建议提供。
- `x_m/y_m/z_m`: LiDAR 坐标系下的三维坐标，可选；有坐标时优先用于标定融合。
- `confidence`: LiDAR 目标可信度。
- `distance_std_m`: 距离测量标准差或估计误差。

## 4. 推荐 Python 适配器接口

```python
class RealLiDARSource:
    def latest_targets(self) -> list[LiDARTarget]:
        ...
```

最小实现原则：

- 方法必须非阻塞或短阻塞，不能拖慢摄像头主循环。
- 建议内部缓存最近一帧雷达数据，`latest_targets()` 只返回缓存。
- 每个目标必须包含 `timestamp`、`distance_m`、`confidence`。
- 如果能提供 `angle_deg` 或 `x_m/y_m/z_m`，后续相机-LiDAR 匹配会更稳定。
- 无数据时返回空列表，不要抛异常让视觉主循环中断。

视觉侧会把摄像头 track 与 LiDAR target 做匹配，输出：

```json
{
  "track_id": 37,
  "identity_name": "张主任",
  "identity_role": "医护人员",
  "identity_confidence": 0.83,
  "identity_status": "confirmed",
  "distance_m": 1.24,
  "fusion_confidence": 0.89,
  "dose_rate_uSv_h": 188.7,
  "cumulative_dose_uSv": 0.43,
  "alert_level": "warning"
}
```

## 5. 标定要求

正式接入前至少需要：

- 相机内参：焦距、主点、畸变参数。
- 相机到 LiDAR 外参：旋转矩阵和平移向量。
- 地面平面模型：用于走廊行人足点映射。
- 时间同步偏移：相机帧时间和 LiDAR 帧时间的差值。

建议先用棋盘格/AprilTag 标定相机，再用走廊固定点完成相机-LiDAR 外参标定。

## 5.1 第一阶段可交付标准

如果队友暂时来不及完成完整外参标定，第一阶段至少做到：

- 雷达能稳定输出 1 到 N 个目标距离。
- 输出频率建议不低于 10 Hz。
- 单目标距离在 0.5 m 到 8 m 范围内连续变化稳定。
- `confidence` 能反映测量是否可靠。
- 视觉页面 `/api/lidar/status` 能显示非 `unknown` 状态。

完整比赛版本再升级为：

- 相机内参标定。
- 相机-LiDAR 外参矩阵。
- 雷达目标和视觉 track 的空间匹配。
- 时间同步或时间偏移补偿。

## 6. 最小可用版本

如果队友暂时只能输出距离，也可以先给：

```json
{
  "timestamp": 1780416000.123,
  "distance_m": 2.63,
  "confidence": 0.8
}
```

系统会先按视觉 track 的画面位置做近似融合，后续再升级到完整三维标定。

## 7. 对接文件位置

- `fusion/interface.py`：视觉侧融合边界，定义 `LiDARTarget`、`FusionCalibration`、`LiDARFusionInterface`。
- `fusion/mock_lidar.py`：当前 mock 测距来源，可作为真实数据源适配器的参考。
- `database/models.py`：融合后目标结构 `FusedTarget`。
- `config.yaml`：`lidar.mode`、串口、波特率、mock 范围等配置。
- `/api/lidar/status`：前端和队友检查接口状态的 API。

## 8. 不要改动的边界

雷达侧接入时尽量不要改：

- 人脸识别逻辑。
- 核素剂量公式。
- 人员数据库结构。
- 前端页面 API 地址。

建议只新增或替换 LiDAR 数据源适配器，让视觉侧继续消费 `LiDARTarget`。
