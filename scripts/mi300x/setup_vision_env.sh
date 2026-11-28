#!/usr/bin/env bash
set -euo pipefail

echo "=== Installing Phase 4 Vision Dependencies inside rocm ==="
pip install --no-cache-dir --upgrade-strategy only-if-needed \
  ultralytics onnx onnxruntime sahi timm
pip uninstall -y opencv-python 2>/dev/null || true
pip install --no-cache-dir --force-reinstall opencv-python-headless

python3 - << 'PYEOF'
import torch, ultralytics, cv2
print("PyTorch:", torch.__version__, "CUDA/HIP:", torch.cuda.is_available())
print("Ultralytics:", ultralytics.__version__)
print("OpenCV:", cv2.__version__)
print("VISION_ENV_OK")
PYEOF
