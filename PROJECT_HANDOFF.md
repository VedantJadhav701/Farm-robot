# Physical AI Pomegranate Orchard Robot — Project Handoff & Context

> **Purpose:** Complete architecture, verified metrics, media/proof links (MP4 videos & screenshots), Dual-Brain details, referenced research papers, clean folder structure, and Windows launch commands so any engineer or agent can resume immediately.

---

## 1. Repository & Environment State

- **GitHub Repo:** `https://github.com/VedantJadhav701/Farm-robot.git`
- **Active Branch:** `feat/dynamic-100tree-orchard-sim`
- **Latest Code Commits:**
  - `4461e4c` — *Organize repo root into docs/, assets/, archives/, models/pretrained/, logs/*
  - `67ad912` — *Phase 2B: 3D-target ArmKinematics IK, dynamic IBVS, stability hold, verified pouring + Part 2 MP4*
  - `38aeee9` — *Add /sim3d viewer and read-only GET /sim/viz per VIEWER_CONTRACT.md*
  - `2520907` — *Match orchard_3d.html visual style in /sim WebGL twin*
  - `effe2f1` — *Phase 2A-v3 rev: 6-cat miss breakdown, multi-frame TreeEvidenceTracker, fovy78/p18, RECHECK viewpoint, frozen 301-305 + live 355 eval*
  - `39b78f2` — *Phase 1: fix sim correctness, safety gates, atomic memory, and 0.70 YOLO config*
- **Local Workspace:** `C:\Users\HP\projects\physical-ai-robotics-venture`
- **Python Environment:** `C:\Users\HP\miniconda3\envs\thermo_agent\python.exe` (CUDA RTX 3050 Laptop GPU + Ollama `qwen2.5:3b`)
- **Uncommitted Pre-existing Files (kept separate):** `src/training/cloud_train_phase3.sh`, `src/training/phase3_teacher_autolabel.py`

---

## 2. Dual-Brain & Sim-to-Real Architecture

### System 1 — Fast Perception & 3D Estimation (`src/perception/`)
- **Simulation Vision Model:** `YOLO11n-seg` (`models/sim_yolo/best_sim_seg.pt`, `6.0 MB`), trained cleanly on `16` seeds (`1..16`, `576` images) and validated on `3` seeds (`17..19`, `54` images), `confidence_threshold=0.70`, `nms_conf=0.22`.
- **Real-Field Vision Model:** `models/phase4_v2/best_phase4_v2.pt` (never overwritten by sim weights) + `Depth-Anything-V2-Small` INT8 ONNX (`src/perception/depth_localizer.py`).
- **3D Trunk Base & Multi-Frame Tracking (`src/perception/sim_depth_3d.py`):**
  - `estimate_trunk_3d_from_mask`: back-projects trunk-mask depth pixels only, rejects edge-clipped/out-of-range/MAD outliers, estimates width dynamically, shifts by `width/2`, intersects lowest quarter with depth-fitted ground plane, reports `base_hidden`.
  - `MultiFrameTrunkFuser`: median + MAD outlier rejection across braking frames.
  - `TreeEvidenceTracker`: associates 3D trunk and 3D pomegranate fruit observations across approach, braking, and `RECHECK` (`+0.28 m` extra viewpoint) frames by nearest 3D track (`<= 0.70 m`) without borrowing neighbour fruits. Uncertain trunks without fruit evidence are skipped (`[SKIP_UNCERTAIN]`) and never poured.

### System 2 — Deliberative Brain & Agronomy KB (`src/api/llm_brain.py`, `src/brain/`)
- **SLM Supervisor:** Ollama `qwen2.5:3b` (`require_llm=True`, `rule_fallback` forbidden in simulation) issuing `DosingAuthorization` with `0.80` confidence floor, frame binding, and TTL expiry.
- **Agronomy Knowledge Base:** `PomegranateKnowledgeBase` + `EnhancedDecisionMaker` (`data/knowledge/pomegranate_kb.json`) computing growth stage and NPK dosage context.

### Control, Kinematics & Fail-Closed Safety (`src/control/`, `src/hardware/`)
- **6-DOF Arm IK (`src/control/kinematics.py`):** Exact analytical `ArmKinematics` (`fk_tool_tip_local`, `solve_ik_target`, `solve_ik_world`, `compute_precision_pour_target` supporting both `+Y` and `-Y` rows) matching MuJoCo `tool_tip` to `0.00 cm` static error.
- **Visual Servoing (`src/control/visual_servoing.py`):** `EyeInHandVisualServo` requiring dynamic `base_q` from 3D IK + anti-windup 3D Cartesian gravity-sag trim in `EXTEND_POUR`.
- **4 Fail-Closed Safety Gates (`src/hardware/ros2_actuator_bridge.py`):**
  - `G1`: Base stopped (`<= 0.02 m/s`) & IMU level (`<= max_tilt_deg`), held with wheel braking during arm swing.
  - `G2`: Real MuJoCo `tool_tip` Euclidean error (`<= 5.0 cm`); unmeasured = `None` (fails gate).
  - `G3`: Measured flow from simulated pump sensor; interrupted/failed pour marks `MANUAL_REVIEW` (never auto-retried).
  - `G4`: Arm retracted to stowed pose (`home_q`) before recording/motion.
- **Persistent Memory (`src/memory/`):** SQLite + atomic JSON (`CropMemoryStore`, `CropRegistry`, `FieldMap`, `MissionPlanner`, `output/field_maps/F01_map.geojson`).

### Simulation & Web Viewers (`src/sim/`, `src/api/`)
- **World Generator (`src/sim/orchard_world_gen.py`):** Seeded MuJoCo orchards (`1x20` to `5x20` = 100 trees), `<map znear="0.0005" zfar="2.0"/>`, `fovy=78`, `pitch_down_deg=18.0`, dual side cameras, randomized bark/leaf/soil/lighting/distractors.
- **`/sim` Digital Twin (`src/api/static/sim.html`):** Three.js 60 FPS twin matching `orchard_3d.html` visual style (instanced canopies, perimeter fence, yellow/blue rover, orange-jointed arm), 4 views (`Follow`, `Full field`, `Top`, `Robot camera`), 8-step list, 20/100-tree list, brain overlays, default-OFF `Debug: GT Overlay`.
- **`/sim3d` Viewer (`src/api/static/sim3d.html` + `GET /sim/viz`):** Read-only, lock-free cached `VIEWER_CONTRACT.md` endpoint; `null` for unmeasured values; zero ground truth in `brain` block.

---

## 3. Videos & Visual Proofs

### Recorded Run Videos (MP4)
- **Part 2 Complete Live 20-Tree Run (Phase 2B — Detect → S2 → IK/IBVS Align → 4/4 Gates → Pour → Measured mL → Retract → Complete):**
  [phase2b_live20_s355_complete.mp4](file:///C:/Users/HP/projects/physical-ai-robotics-venture/output/phase2b_live20_s355_complete.mp4) (`5427` frames, `seed=355`, `14` poured `80.0 mL` each, `18` unique stops, `0` doubles, `FIELD COMPLETE`)
- **Part 1 Live 20-Tree Run (Phase 2A-v3 — Perception & Stopping Only):**
  [phase2a_v3_live20_s355.mp4](file:///C:/Users/HP/projects/physical-ai-robotics-venture/output/phase2a_v3_live20_s355.mp4) (`5882` frames, `80.64 MB`, `15.0 fps`, `392.1s`)
- **Reference Demo Videos:**
  [gemini_generated_video_9aeb227e.mp4](file:///C:/Users/HP/projects/physical-ai-robotics-venture/assets/demos/gemini_generated_video_9aeb227e.mp4), [gemini_generated_video_dd5997e0.mp4](file:///C:/Users/HP/projects/physical-ai-robotics-venture/assets/demos/gemini_generated_video_dd5997e0.mp4)

### Verified Screenshots & Annotated Frames
- **Phase 2B Mid-Pour Proof (`Err: 4.1cm`, `Flow: 75.0mL`, `Safety: 4/4 PASS`):**
  [phase2b_sample_2713.jpg](file:///C:/Users/HP/projects/physical-ai-robotics-venture/output/phase2b_sample_2713.jpg)
- **`/sim3d` vs MuJoCo Render at Same Moment (`t=2.1s, x=1.49m, state=DRIVE`):**
  [sim3d_vs_mujoco_side_by_side.png](file:///C:/Users/HP/projects/physical-ai-robotics-venture/output/sim3d_vs_mujoco_side_by_side.png)
- **`/sim` Cockpit 4 Camera Views (`seed=355`):**
  [cockpit_view_follow.png](file:///C:/Users/HP/projects/physical-ai-robotics-venture/output/cockpit_view_follow.png) · [cockpit_view_field.png](file:///C:/Users/HP/projects/physical-ai-robotics-venture/output/cockpit_view_field.png) · [cockpit_view_top.png](file:///C:/Users/HP/projects/physical-ai-robotics-venture/output/cockpit_view_top.png) · [cockpit_view_robot.png](file:///C:/Users/HP/projects/physical-ai-robotics-venture/output/cockpit_view_robot.png)
- **100-Tree Frozen Evaluation & Harness Contact Sheet:**
  [s301_R01_fwd.jpg](file:///C:/Users/HP/projects/physical-ai-robotics-venture/output/phase2a_v3_frozen_frames/s301_R01_fwd.jpg) · [s301_R02_rev.jpg](file:///C:/Users/HP/projects/physical-ai-robotics-venture/output/phase2a_v3_frozen_frames/s301_R02_rev.jpg) · [phase2a_v3_contact_sheet_s101.jpg](file:///C:/Users/HP/projects/physical-ai-robotics-venture/output/phase2a_v3_contact_sheet_s101.jpg)

---

## 4. Verified Metrics & Benchmarks

| Benchmark / Suite | Scope | Key Result |
|---|---|---|
| `best_sim_seg.pt` Validation | `54` val imgs (seeds `17..19`, 40 ep) | Box `mAP50=0.995` (`mAP50-95=0.967`), Mask `mAP50=0.994` (`mAP50-95=0.888`) |
| Frozen 500-Tree Eval (Clean Depth) | Seeds `301..305` (`5x20` each) | `trunk_found=500/500`, `linked=413/500 (82.6%)`, 3D p95 **`2.78 cm`**, `0` wrong/distractor |
| Frozen 500-Tree Eval (Noisy+Holes) | Seeds `301..305` (same views) | `trunk_found=500/500`, `linked=413/500 (82.6%)`, 3D p95 **`2.56 cm`**, `0` wrong/distractor |
| Phase 2B Live 20-Tree MP4 Run | `seed=355` (`1x20`, real Ollama) | `FIELD COMPLETE`, `18` unique stops, `0` doubles, **`14` poured (`80.0 mL`)**, `6` skipped |
| `ArmKinematics` vs MuJoCo `tool_tip` | `+Y` & `-Y` targets | **`0.00 cm`** static IK error on both sides of rover |
| Viewer Open vs Closed (`seed=42`) | `1x3` trees (`sim3d_open_vs_closed.json`) | Identical `sim_time=22.5s`, `stops=2`, `x=4.9666m`; wall `214.45s` closed vs `332.34s` open |
| Automated Pytest Suite | Phase 1, 2B, `/sim`, `/sim3d` | **15 passed in 270.70s** (`test_phase2b_arm_and_pour`, `test_phase1_sim_correctness`, `test_sim3d_viewer_contract`, `test_sim_cockpit_viewer`) |

*(Honest note: on 100-tree seeds `301..305`, `87/500` trees are missed due to canopy-embedded fruits (`40` `fruit_occluded`, `47` `fruit_low_confidence`); trunk-alone pouring remains strictly forbidden.)*

---

## 5. Referenced Papers & Research (`docs/Physical_AI_Agricultural_Robotics_Strategy_and_Research.md`)

1. **RoboBRIDGE** (*arXiv:2607.27881*) — Modular *Monitor / Perceptor / Planner / Controller / Robot Interface* decoupling high-level foundation models from robot-specific controllers.
2. **Learning Modular Neural Network Policies** (*Gupta et al. / arXiv:1609.09068*) — Partitioning policies into task-specific vs. robot-specific modules for cross-embodiment transfer.
3. **AtomicVLA & MoIRA** (*arXiv:2603.07648*) — Skill-Guided Mixture-of-Experts (SG-MoE) and atomic skill libraries.
4. **Robot Learning with VLA for Agricultural Manipulation** (*arXiv:2610.26717*) — MuJoCo sim-to-real agricultural manipulation policies (Octo, $\pi_{0.5}$).
5. **Force-Aware Manipulation in Agriculture** (*arXiv:2503.10959*) — Admittance/impedance control for deformable soil, foliage, and branches.

---

## 6. Clean Folder Structure

```text
physical-ai-robotics-venture/
├── .gitignore
├── PROJECT_HANDOFF.md              # This handoff document
├── README.md
├── mlflow.db
├── configs/
│   └── sim_20tree_phase2a.json     # 20-tree seed=355 + best_sim_seg.pt config
├── src/
│   ├── api/                        # FastAPI mission_server.py, llm_brain.py, static/{index,sim,sim3d}.html
│   ├── brain/                      # PomegranateKnowledgeBase, EnhancedDecisionMaker
│   ├── control/                    # kinematics.py, visual_servoing.py, target_tracker.py, fertilizer_controller.py
│   ├── hardware/                   # ros2_actuator_bridge.py (4-gate safety), gpio_can_driver.py
│   ├── memory/                     # CropMemoryStore, CropRegistry, FieldMap, MissionPlanner
│   ├── perception/                 # pomegranate_detector.py, sim_depth_3d.py, depth_localizer.py
│   ├── sim/                        # orchard_world_gen.py, live_sim_engine.py, sim_config.py
│   └── training/                   # Cloud GPU training & auto-label scripts
├── scripts/sim/                    # Evaluation, miss breakdown, MP4 recorder, screenshot proofs
├── tests/                          # Phase 1, 2A, 2B, /sim, /sim3d automated test suites
├── models/
│   ├── pretrained/                 # yolo11n-seg.pt, yolo11s.pt
│   ├── sim_yolo/                   # best_sim_seg.pt
│   ├── phase2/ / phase3/ / phase4_v2/
├── docs/                           # Architecture, strategy, execution plans, diagnosis, notes/
├── assets/
│   ├── demos/                      # orchard_3d HTML reference, generated demo MP4s, UI snapshots
│   └── media/                      # Reference field & pomegranate images
├── archives/                       # sim3d_viewer.zip, pomegranate_robot_project_sim.zip
├── logs/                           # MUJOCO_LOG.TXT
└── output/                         # Recorded MP4s, JSON eval reports, screenshots, field_maps/
```

---

## 7. Launch Commands (Windows PowerShell)

1. **Terminal 1 — Start Ollama:**
   ```powershell
   ollama serve
   ```
2. **Terminal 2 — Start Server (Clean DB + `seed=355` 20-Tree Config):**
   ```powershell
   cd C:\Users\HP\projects\physical-ai-robotics-venture
   Remove-Item output\crop_memory.db -ErrorAction SilentlyContinue
   Remove-Item -Recurse output\crop_records -ErrorAction SilentlyContinue
   $env:PYTHONPATH = "."
   $env:ORCHARD_SIM_CONFIG = "configs/sim_20tree_phase2a.json"
   C:\Users\HP\miniconda3\envs\thermo_agent\python.exe -m uvicorn src.api.mission_server:app --host 127.0.0.1 --port 8000
   ```
3. **Open in Browser:**
   - **WebGL Digital Twin Cockpit:** `http://127.0.0.1:8000/sim`
   - **Standalone 3D Contract Viewer:** `http://127.0.0.1:8000/sim3d`
   - **Mission Control & API Docs:** `http://127.0.0.1:8000/` · `http://127.0.0.1:8000/docs`

---

## 8. Next Step (Phase 3)
- Full 100-tree (`5x20`) autonomous multi-row run with live view, MP4 recording, and per-tree report.
