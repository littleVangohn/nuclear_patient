# RadiationMonitorVision 运行手册

## 1. 轻量预览模式

用于查看 Web 页面、人员录入、接触史、核素配置，不加载摄像头、YOLO、InsightFace 大模型。

```powershell
python tools/dev_preview.py
```

打开：

```text
http://127.0.0.1:5055
```

## 2. 完整视觉系统

用于真实摄像头检测、跟踪、人脸识别和实时视频流。

```powershell
python main.py
```

默认地址：

```text
http://localhost:5000
```

如果摄像头打不开，检查 `config.yaml`：

```yaml
video:
  source_type: "usb"
  source_uri: "0"
```

笔记本内置摄像头通常是 `0`，外接摄像头可能是 `1`。

## 3. 当前环境状态检查

```powershell
python - <<PY
import torch, onnxruntime
print(torch.__version__)
print(torch.cuda.is_available())
print(onnxruntime.get_available_providers())
PY
```

如果显示：

```text
torch ... +cpu
False
['CPUExecutionProvider']
```

说明当前没有启用 GPU 推理。

## 4. CUDA 加速建议

需要匹配三件事：

- NVIDIA 显卡驱动
- CUDA 版本对应的 PyTorch
- `onnxruntime-gpu`

建议先确认显卡：

```powershell
nvidia-smi
```

再按 PyTorch 官网选择与你 CUDA 版本匹配的安装命令。完成后检查：

```powershell
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
python -c "import onnxruntime as ort; print(ort.get_available_providers())"
```

期望看到：

```text
True
CUDAExecutionProvider
```

本项目已经提供一键安装脚本：

```powershell
powershell -ExecutionPolicy Bypass -File tools\install_cuda_runtime.ps1
```

说明：
- `nvidia-smi` 能看到显卡时，通常不需要重新安装显卡驱动。
- 当前需要替换的是 Python 里的 CPU 版 `torch` 和 `onnxruntime`。
- PyTorch CUDA wheel 体积很大，网络中断时重新运行脚本即可继续尝试。
- 安装成功后，`/health` 页面会从 CPU 建议切换为 GPU/CUDA 状态。

## 5. 比赛现场建议流程

1. 先启动轻量预览模式，确认页面可打开。
2. 在“接触史”页点击“注入演示事件”，准备保险演示。
3. 启动完整视觉系统。
4. 在“人员管理”页用摄像头采集 6 张以上多角度样本。
5. 回到“实时监控”页展示身份确认、距离、剂量率和告警。
6. 打开“接触史”页展示接触记录与 CSV 导出。

## 6. 医学物理口径

系统内剂量率为安防趋势估算，不替代医院临床放行测量。答辩时推荐表述：

> 系统使用点源近似和距离平方反比模型进行实时风险估算；正式临床部署将接入实测剂量率仪、患者给药时间、活度衰变模型和医院阈值制度完成校准。
