#!/usr/bin/env bash
set -euo pipefail

cd /workspace/phase4
python3 /workspace/phase4/build_phase4_v2_upgrade.py \
  --dataset-dir /workspace/phase4/dataset \
  --init-weights /workspace/phase4/runs/phase4_yolo11x_pose/weights/best.pt \
  --run-out /workspace/phase4/runs \
  --vlm-model Qwen/Qwen2.5-VL-32B-Instruct \
  --epochs 35 \
  --imgsz 960 \
  --batch 64 \
  --skip-prep
