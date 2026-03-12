#!/bin/bash
# Check GPU availability

echo "GPU Information"
echo "==============="

if command -v nvidia-smi &> /dev/null; then
    nvidia-smi
    echo ""
    echo "Available GPUs:"
    nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv
else
    echo "nvidia-smi not found. No GPU available or NVIDIA drivers not installed."
fi

echo ""
echo "PyTorch GPU Check:"
echo "=================="
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'CUDA version: {torch.version.cuda}'); print(f'Device count: {torch.cuda.device_count()}'); print(f'Current device: {torch.cuda.current_device() if torch.cuda.is_available() else \"N/A\"}'); print(f'Device name: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}')" 2>/dev/null || echo "PyTorch not installed yet."
