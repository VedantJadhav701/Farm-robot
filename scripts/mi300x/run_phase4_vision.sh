#!/usr/bin/env bash
set -euo pipefail

mkdir -p /workspace/phase4/runs
cd /workspace/phase4

if [ ! -d "/workspace/phase4/PG-YOLO-Dataset" ]; then
  echo "[→] Cloning PG-YOLO-Dataset (13,840 pomegranate images)..."
  git clone --depth 1 https://github.com/LforikC/PG-YOLO-Dataset.git /workspace/phase4/PG-YOLO-Dataset
fi

if [ ! -f "/workspace/phase4/runs/vlm_verifier_report.json" ]; then
  echo "[→] Running VLM Semantic Verifier (Qwen2.5-VL-32B-Instruct) on Grounding-DINO boxes..."
  python3 /workspace/phase4/vlm_semantic_verifier.py \
    --dataset-dir /workspace/phase4/dataset \
    --vlm-model Qwen/Qwen2.5-VL-32B-Instruct \
    --report-out /workspace/phase4/runs/vlm_verifier_report.json
fi

python3 /workspace/phase4/build_and_train_phase4_mi300x.py \
  --raw-frames /workspace/phase4/raw_frames \
  --pg-root /workspace/phase4/PG-YOLO-Dataset \
  --neg-dir /workspace/phase4/negative \
  --dataset-out /workspace/phase4/dataset \
  --run-out /workspace/phase4/runs \
  --model yolo11x-pose.pt \
  --epochs 80 \
  --imgsz 960 \
  --batch 32 \
  --skip-autolabel
