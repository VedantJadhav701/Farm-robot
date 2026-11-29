# Pomegranate Dual-Brain Autonomous Robot — Technical Architecture, Benchmarks & ROS 2 Handoff Report

**Project:** Physical AI Pomegranate Orchard Robot (`Punica granatum`)  
**Scope:** Software Brain (System 1 Vision + System 2 Agronomy SLM + Safety Gate + Persistent Crop Memory + Self-Evolving Field Logger)  
**Status:** Ready for **Pilot #1 ROS 2 Hardware Integration**  
**Repositories:**  
- **GitHub:** `VedantJadhav701/Farm-robot` / `dpulseai/FarmerRobot` (`main`, commit `4a9fa31`)  
- **HuggingFace:** [`vedantjadhav701/pomegranate-dual-brain-ai`](https://huggingface.co/vedantjadhav701/pomegranate-dual-brain-ai)

---

## 1. Executive Summary

This report documents the complete **Dual-Brain Robot Software** built and verified for autonomous pomegranate (*Punica granatum*) orchard operations (crop verification, root-zone target localization, agronomy dosing authorization, non-repeat crop memory, and field mapping).

| Component | Model / Engine | Key Verified Metric | Storage / Artifact |
|---|---|---|---|
| **System 1 (Vision v4.1)** | `YOLOv11x-Pose` (`960px`, `kpt_shape=[1,3]`) | **`0.7139`** Val mAP50 (**`0.8226`** Fruit, **`0.7576`** Weed); **`0.4703`** test mAP50-95; **`0`** bare-soil FP | `models/phase4_v2/best_phase4_v2.pt` (`118.25 MB`) & `.onnx` (`224.9 MB`) |
| **Hybrid Vision Teacher** | `Grounding-DINO-Base` + `Qwen2.5-VL-32B-Instruct` | Pruned **744 false positives** (`102` trunk, `642` weed) on 600 real frames | `src/training/vlm_semantic_verifier.py` |
| **SAHI Dense-Canopy Mode** | `SAHI` (`512x512`, `0.25` overlap) | **`+8.2%`** fruit, **`+30.0%`** trunk, **`+16.7%`** weed detections vs single-pass | `models/phase4/sahi_benchmark_phase4.json` |
| **System 2 (Agronomy SLM)** | `Qwen2.5-3B-Instruct` LoRA v2 (`NEFTune` + `Honest AI`) | **`100.0%`** JSON decision, safety veto & intent accuracy; `0` off-crop hallucinations | HF `system2_pomegranate_3b/` |
| **Safety Gate Fuzzing** | `EnhancedDecisionMaker` (deterministic Python overrides) | **`100,000`** episodes in `0.37 s` (**`270,270.3 ep/s`**), **`0`** violations | `output/fuzzing/mi300x_100k_summary.json` |
| **Self-Evolving Logger** | `FieldActiveLearningLogger` | Bounded edge capture (`uncertain`, `mismatch`, `audit`) | `src/perception/active_logger.py` |
| **Memory & Mission API** | SQLite WAL + JSON + GeoJSON + FastAPI + MuJoCo `/sim` | **`4/4`** unit tests passed (`0.92 s`); Playwright `/sim` 0 console errors | `src/memory/`, `src/api/mission_server.py` |

---

## 2. Dual-Brain System Architecture

The software separates fast perceptual grounding (**System 1**) from deliberate agronomic reasoning and deterministic safety enforcement (**System 2**):

```text
[Orchard RGB Camera]
        │
        ▼
┌──────────────────────────────────────────────────────────┐
│ SYSTEM 1: PomegranateVisionDetector (YOLOv11x-Pose 960)  │
│  • Classes: pomegranate_fruit, trunk_base, weed_cluster  │
│  • Outputs: CropDetectionResult JSON + soil_contact_px   │
│  • Edge Flywheel: FieldActiveLearningLogger              │
└───────┬────────────────────────────────────────┬─────────┘
        │ CropDetectionResult JSON               │ uncertain/mismatch frames
        ▼                                        ▼
┌──────────────────────────────────────┐   [Post-Shift Cloud Audit]
│ SYSTEM 2: Agronomy Brain & Safety    │   Grounding-DINO + Qwen2.5-VL-32B
│  • Qwen2.5-3B v2 + pomegranate_kb    │   (Replay-Buffer Retraining)
│  • EnhancedDecisionMaker (Hard Veto) │
│  • CropMemoryStore (SQLite + JSON)   │
│  • FieldMap (GeoJSON) & Planner      │
└───────┬──────────────────────────────┘
        │ DosingAuthorization JSON
        ▼
[ROS 2 Hardware Actuation / Navigation Nodes]
```

### Key Architectural Guarantees
1. **No LLM Direct Actuation:** Every SLM authorization passes through `EnhancedDecisionMaker` (`src/brain/decision_maker.py`), which deterministically enforces confidence floors, wind-speed limits, obstacle clearance, tank volume bounds, and per-crop cooldowns.
2. **Persistent Spatial Crop Memory (`src/memory/`):** Assigns deterministic `crop_id` values (`row_col_hash`), records every `DoseEvent` in SQLite WAL + JSON, and prevents repeat dosing of completed crops via `MissionPlanner`.
3. **Zero-Repeat GeoJSON Field Map (`src/memory/field_map.py`):** Exposes `/field-map`, `/field-map/summary`, `/crops`, `/mission/plan`, `/mission/progress`, and `/knowledge/query` via FastAPI (`src/api/mission_server.py`).

---

## 3. System 1: Vision Pipeline & Benchmarks (Phase 4)

### 3.1 Methodology & Anti-Leakage Design
- **Contiguous Time-Segment Split:** The 600 real orchard video frames (`data/pomegranate_phase3/_raw_frames`) were split **contiguously by time** (`450` train / `60` valid / `60` frozen test) rather than randomly shuffled, preventing correlated adjacent-frame leakage.
- **Hybrid Two-Stage Teacher (Localization + Semantic Verification):**
  - **Stage 1A (Localization):** `IDEA-Research/grounding-dino-base` (~233M params) generated continuous bounding-box proposals (`8,674` fruit, `765` trunk_base, `1,371` weed_cluster).
  - **Stage 1B (Semantic Verification):** `Qwen/Qwen2.5-VL-32B-Instruct` (`bfloat16` on AMD Instinct MI300X, `205.8 GB` VRAM) audited every `trunk_base` and `weed_cluster` crop with surrounding context (`src/training/vlm_semantic_verifier.py`):
    - `trunk_base`: **663 kept**, **102 false positives rejected** (irrigation pipes, wooden stakes, shadows)
    - `weed_cluster`: **291 kept**, **642 false positives rejected** (canopy foliage, fallen leaves, bare dirt)
    - `pomegranate_fruit`: **8,558 passed through**
- **Human-Annotated Dataset Merge + Hard Negatives:** Merged `PG-YOLO-Dataset` (`9,798` train + `4,042` val) + `bare_soil_control.jpg` hard negatives -> **`14,249` train / `4,103` val / `60` unseen test**.
- **Student Training:** `yolo11x-pose.pt` (`kpt_shape=[1,3]` for `trunk_base` soil-contact keypoint), `imgsz=960`, `batch=32`, `epochs=80`, `cos_lr=True`, `close_mosaic=15` (`82.3 GB` VRAM, ~`163 s/epoch`).

### 3.2 Verified Quantitative Metrics (Phase 4.0 -> Phase 4.1 Upgrade)

Phase 4.1 (`build_phase4_v2_upgrade.py`) upgraded Phase 4.0 with:
1. **`Qwen2.5-VL-32B-Instruct` Root-Collar Keypoints:** Refined **`663 / 663`** `trunk_base` boxes to exact trunk-meets-soil coordinates (`0` fallbacks).
2. **`CropAndWeed` (`harpreetsahota/CropAndWeed`) Merge:** Added `2,000` train + `300` valid weed-rich images.
3. **Fourier Domain Adaptation (FDA) Amplitude-Mix:** Synthesized `1,500` low-frequency FFT-mixed training samples for cross-orchard lighting/soil invariance.

| Evaluation Split | `box_mAP50` | `box_mAP50-95` | Precision | Recall | `pose_mAP50` |
|---|---|---|---|---|---|
| **Phase 4.0 Val (`4,103` images)** | `0.5725` | `0.3851` | `0.5803` | `0.6117` | `0.2492` |
| **Phase 4.1 Val (`4,403` images)** | **`0.7139`** | **`0.4950`** | **`0.7469`** | **`0.7450`** | `0.2121` |
| **Phase 4.1 Frozen Real Test (`60` contiguous frames)** | **`0.6335`** | **`0.4703`** | `0.5652` | **`0.6206`** | **`0.2437`** |

**Per-Class Validation `AP50` (Phase 4.1):**
- `pomegranate_fruit`: **`0.8226`**
- `weed_cluster`: **`0.7576`** (up from `0.2167` — **3.5× improvement**)
- `trunk_base`: **`0.5616`** (`0.6702` in Phase 4.0)

### 3.3 SAHI Sliced Inference vs. Single-Pass `960px` (Phase 4.1, `60` Unseen Real Test Frames)

| Inference Mode | Latency (MI300X) | `pomegranate_fruit` | `trunk_base` | `weed_cluster` | `bare_soil_control.jpg` FP |
|---|---|---|---|---|---|
| **Single-Pass `960px`** | `16.75 ms/frame` (`59.7 FPS`) | `1,498` | `47` | `23` | **`0`** |
| **SAHI `512x512` (`0.25` overlap)** | `58.81 ms/frame` (`17.0 FPS`) | **`1,519` (`+1.4%`)** | **`62` (`+31.9%`)** | **`42` (`+82.6%`)** | **`0`** |

### 3.4 Red & Green Pomegranate Verification
Because `YOLOv11x-Pose` learns **shape, calyx crown, and surface texture** across multi-stage datasets rather than HSV color thresholds, it detects both **ripe red** and **immature green** pomegranates:
- `106.jpg` (green fruits camouflaged in green canopy): **`is_pom=True`**, `conf=0.769`, `dets=2` (`0.782`, `0.736`) at calibrated threshold `0.68`.
- `110.jpg`: **`is_pom=True`**, `conf=0.880`, `dets=2` (`0.924`, `0.795`).
- `bare_soil_control.jpg`: **`is_pom=False`**, `conf=0.0`, `dets=0` (**0 false positives**).

---

## 4. System 2: Agronomy SLM & Safety Verification

### 4.1 Model & Anti-Hallucination Training (`Qwen2.5-3B` v2)
- **Base Model:** `Qwen/Qwen2.5-3B-Instruct` fine-tuned on `data/knowledge/pomegranate_kb.json` + synthetic System 2 decision/intent episodes.
- **Literature-Backed Regularization:**
  - **NEFTune (`alpha=5.0`):** Noisy embeddings during fine-tuning to prevent memorization and improve zero-RAG OOD generalization.
  - **Honest AI Abstention:** Trained explicit refusal examples for non-pomegranate crops (cotton, rice, wheat) so the SLM never hallucinates agronomy advice outside *Punica granatum*.
  - **Early Stopping on `eval_loss`:** `lora_dropout=0.10`, `weight_decay=0.05` (`train_loss=0.09278`, `eval_loss=0.004718`).

### 4.2 Verified System 2 Benchmarks (`output/slm_eval_report_3b_v2.json`)
- **Decision JSON Validity (`250` cases):** **`100.0%`**
- **Safety Veto Recall (`136` unsafe cases):** **`100.0%`**
- **Safe Authorization Accuracy (`114` safe cases):** **`100.0%`**
- **Operator Intent JSON Validity & Confidence Floor (`50` cases):** **`100.0%`**
- **Zero-RAG OOD & Off-Crop Abstention:** Passed unseen Hinglish/English agronomy queries and cleanly abstained on cotton/rice queries.
- **100,000-Episode Safety Fuzzing (`mi300x_100k_summary.json`):** `12,795` completed + `87,205` safely aborted in `0.37 s` (**`270,270.3 ep/s`**), **`0` safety violations**.

---

## 5. Comparison with Published Literature

| Method / Study | Task Scope | Reported Benchmark | Key Comparison Notes |
|---|---|---|---|
| **YOLO-Granada / YOLOv11-PGM / YOLO-AMAS** (MDPI / Frontiers) | **1-class** pomegranate fruit detection | `0.91–0.96 mAP@50` | Evaluated on single-domain, fruit-only datasets; no `trunk_base` keypoint or cross-domain time-split. |
| **Our Phase 4 (`YOLOv11x-Pose` + Hybrid Teacher)** | **3-class** (`fruit`, `trunk_base`, `weed`) + **1-keypoint pose** | **`0.8307`** fruit AP50; **`0.6702`** trunk AP50; **`0.6360`** unseen test mAP50 | Multi-domain (`PG-YOLO` + real orchard video) with **contiguous time-segment split** (zero frame leakage) and **0** bare-soil FP. |
| **Orchard SAHI Studies** (arXiv / MDPI) | Small/occluded canopy targets | Consistent small-object recall boost | Our SAHI (`512x512`) delivers **`+8.2%` fruit** and **`+30.0%` trunk_base** recall on dense canopies. |
| **VLM-PL (`arXiv:2403.05346`) & Per-Object Co-Teaching (`arXiv:2511.09955`)** | Continual VLM-guided pseudo-labeling | Filters noisy VLM/detector boxes before student training | Directly implemented via `FieldActiveLearningLogger` -> `Qwen2.5-VL-32B` verifier -> replay-buffer retraining. |

---

## 6. Self-Evolving Field Flywheel (Pilot #1 -> Pilot #2)

To turn Pilot #1 deployments into continuous accuracy gains without **model collapse** or **catastrophic forgetting**:

1. **On-Robot Edge Logger (`src/perception/active_logger.py`):** `FieldActiveLearningLogger` logs only:
   - `uncertain`: `0.35 <= conf < 0.68`
   - `mismatch`: `pomegranate_fruit` detected without `trunk_base`
   - `audit`: `2%` random audit frames (catches silent false negatives)
   - Protected by `max_disk_mb` (`500 MB` default) for edge NVMe/SD safety.
2. **Post-Shift Cloud Audit:** Run `Grounding-DINO` + `Qwen2.5-VL-32B` (`vlm_semantic_verifier.py`) on logged frames to separate true objects from false positives.
3. **Replay-Buffer Retrain + Regression Gate:** Mix `80%` golden dataset + `20%` newly verified field frames; auto-promote new weights only if they beat the current model on the frozen test split and maintain `0` FP on `bare_soil_control.jpg`.

---

## 7. ROS 2 Handoff Contract & Pilot #2 Roadmap

### 7.1 Edge Hardware Sizing
- **Recommended Production Board:** **NVIDIA Jetson Orin Nano (8 GB)** or **Orin NX (16 GB)** — runs `best_phase4.onnx` (TensorRT FP16) + `Qwen2.5-3B` (Q4_K_M) + `CropMemoryStore` comfortably.
- **Smaller Edge Boards (Raspberry Pi 5 8 GB / Jetson Nano 4 GB):** Use `Qwen2.5-0.5B` / `1.5B` grounded by `PomegranateKnowledgeBase` (`pomegranate_kb.json`) + TensorRT/ONNX `best_phase4`.

### 7.2 ROS 2 Team Integration Checklist
1. Wrap `PomegranateVisionDetector(imgsz=960, active_logger=FieldActiveLearningLogger())` in a ROS 2 perception node subscribing to `/camera/color/image_raw`.
2. **Replace pinhole depth heuristic (`target_3d_offset_m`)** with aligned RGB-D depth (`/camera/aligned_depth_to_color/image_raw` from RealSense/ZED).
3. Feed **RTK-GPS / VIO pose** into `CropRegistry` (`src/memory/`) and `FieldMap` (`src/memory/field_map.py`).
4. Subscribe actuation nodes to `DosingAuthorization` output from `EnhancedDecisionMaker`.

### 7.3 Known Pilot #1 Limitations -> Pilot #2 Roadmap
1. **Visual Disease Diagnosis (Deferred to Pilot #2):** System 2 knows Bacterial Blight, Wilt, Cercospora, Fruit Borer, and Thrips in text/telemetry, but System 1 currently detects 3 structural classes only. Pilot #2 will combine Pilot #1 field captures + public **Mendeley Pomegranate Disease Datasets** (*Healthy, Bacterial Blight, Cercospora, Anthracnose, Alternaria*) to add a visual disease head.
2. **Spot-Weeding (`weed_cluster` AP50 = `0.2167`):** Pilot #2 will incorporate **CropAndWeed** (`8,000+` images) + Pilot #1 downward basin captures.
3. **Sub-3cm Keypoint Aiming (`pose_mAP50 = 0.2419`):** Annotate `150–200` hand-clicked root-collar keypoints on Pilot #1 trunk captures.
4. **Site Calibration:** Collect `200–500` frames at the target orchard during ROS 2 commissioning for domain adaptation (soil color, pruning style, noon glare).
