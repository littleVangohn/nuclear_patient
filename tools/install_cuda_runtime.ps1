Write-Host "RadiationMonitorVision CUDA runtime installer" -ForegroundColor Cyan
Write-Host "This script installs GPU-enabled Python wheels. NVIDIA driver is checked by nvidia-smi." -ForegroundColor Gray

try {
    nvidia-smi
} catch {
    Write-Error "nvidia-smi is not available. Install or repair the NVIDIA driver first."
    exit 1
}

python -m pip install --upgrade pip

Write-Host "Installing PyTorch CUDA 12.8 wheels..." -ForegroundColor Cyan
python -m pip install --upgrade --force-reinstall torch==2.8.0+cu128 torchvision==0.23.0+cu128 --index-url https://download.pytorch.org/whl/cu128 --retries 10 --timeout 120

Write-Host "Installing ONNXRuntime GPU..." -ForegroundColor Cyan
python -m pip uninstall -y onnxruntime
python -m pip install --upgrade --force-reinstall onnxruntime-gpu==1.19.2 --retries 10 --timeout 120

Write-Host "Verifying CUDA providers..." -ForegroundColor Cyan
@'
import torch
import onnxruntime as ort

print("torch", torch.__version__)
print("torch.cuda.is_available", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu", torch.cuda.get_device_name(0))
print("onnxruntime", ort.__version__)
print("providers", ort.get_available_providers())
'@ | python -
