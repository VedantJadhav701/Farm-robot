---
license: apache-2.0
tags:
  - robotics
  - physical-ai
  - agriculture
  - pomegranate
  - yolov8
  - qwen2.5
  - lora
  - precision-agriculture
---

# Pomegranate Dual-Brain AI (`vedantjadhav701/pomegranate-dual-brain-ai`)

Autonomous **System 1 (CNN) + System 2 (SLM)** Dual-Brain for pomegranate crop verification, 3D monocular depth localization, collision-free 6-DOF arm planning, and precision liquid fertilizer dosing.

- **GitHub Codebase:** [https://github.com/VedantJadhav701/Farm-robot](https://github.com/VedantJadhav701/Farm-robot)
- **HuggingFace Models:** [https://huggingface.co/vedantjadhav701/pomegranate-dual-brain-ai](https://huggingface.co/vedantjadhav701/pomegranate-dual-brain-ai)

## Architecture

- **System 1 (Fast Reflex, 30+ Hz):** `YOLOv8s` trained on 13,840 orchard images (`PG-YOLO-Dataset`, 9,798 train / 4,042 val) on AMD Instinct MI300X (192 GB VRAM).
- **System 2 (Cognitive Supervisor, 1-2 Hz):** `Qwen2.5-3B-Instruct` fine-tuned with LoRA on agricultural dosing commands, confidence gating, and non-target refusal.

## Evaluation Metrics (Validation Set: 4,042 images / 13,815 instances)

| Metric | Value |
|---|---|
| **mAP@50** | `0.9449` |
| **mAP@50-95** | `0.5944` |
| **Precision** | `0.8811` |
| **Recall** | `0.8933` |
| **Inference Latency / FPS** | `5.3 ms` / `190 FPS` |

## Literature Benchmark Comparison

| Model | Base | mAP@50 | mAP@50-95 | Notes |
|---|---|---|---|---|
| **PG-YOLO** (Wang et al., 2024) | YOLOv8 | 93.4% | - | Orchard fruit thinning |
| **YOLO-Punica** (2024) | YOLOv8n | 92.6% | - | Edge fruit monitoring (14.3 FPS) |
| **YOLO-MSNet** (2025) | YOLOv11n | 91.9% | - | Multi-stage orchard detection |
| **Ours (System 1 YOLOv8s)** | YOLOv8s | `94.5%` | `59.4%` | Paired with Qwen2.5-3B LoRA safety gate |

## Files Included

- `system1_yolo/best.pt` — Trained PyTorch YOLOv8s weights
- `system1_yolo/best.onnx` — Exported ONNX graph for edge deployment
- `system2_slm_lora/` — Merged Qwen2.5-3B-Instruct agricultural safety supervisor
- `metrics/` — `results.csv`, `evaluation_report.json`, confusion matrix & PR curves
