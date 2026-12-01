# Physical AI Pomegranate Orchard Robot

A simulation-first autonomous orchard robot that finds each pomegranate tree, verifies it, and
doses **80 mL of liquid fertilizer at the trunk base**, under fail-closed safety gates.
It runs fully offline and is targeted at a Raspberry Pi 5 class computer.

- **Code:** this repository (MuJoCo simulation, perception, brain, control, mapping, cockpit)
- **Weights:** [huggingface.co/vedantjadhav701/pomegranate-dual-brain-ai](https://huggingface.co/vedantjadhav701/pomegranate-dual-brain-ai) (not stored in git)

![Realistic hedgerow farm, top view](docs/media/farm_topview.png)

---

**Full technical report (architecture, benchmarks, field-test plan):** [docs/Pomegranate_Robot_Technical_Report.pdf](docs/Pomegranate_Robot_Technical_Report.pdf)

## Architecture: dual brain

```
 Side cameras (left/right) + depth
        │
        ▼
 System 1 — YOLO11n-seg (fast)          trunk_base + fruit masks → 3-D trunk / fruit positions
        │                                (no ground truth is ever read by the brain)
        ▼
 System 2 — Pomegranate DSLM            fine-tuned Qwen2.5-1.5B, GGUF Q8_0 via Ollama
   decision: approve / veto a dose      fail-closed: unparseable output = no pour
   knowledge: farmer Q&A with RAG       answers with cited source passages, abstains when unsure
        │
        ▼
 Safety gates G1–G4 (never bypassed)    verified fruit + trunk evidence AND System 2 authorization
        │
        ▼
 Navigation + 6-DOF arm → 80 mL pour   serpentine multi-row driving, headland turns, crop memory
```

| Component | Model / method | Where |
|---|---|---|
| Sim perception | YOLO11n-seg v2 (`models/sim_yolo/best_sim_seg_v2.pt`) | `src/perception/` |
| Real-field perception | `models/phase4_v2/best_phase4_v2.pt` (kept separate from sim weights) | `src/perception/` |
| System 2 brain | `pomegranate-dslm:1.5b-q8_0` (only quant that passed 420/420 decision checks) | `src/api/llm_brain.py`, `src/brain/` |
| Farmer knowledge | BM25 retrieval over a pomegranate corpus + DSLM | `src/brain/knowledge_rag.py` |
| Survey and mapping | pose estimation (odometry / GPS / RTK), tree landmarks, row fitting, per-farm maps | `src/mapping/` |

## Results (simulation)

| What | Result | Details |
|---|---|---|
| 100-tree field run (5×20), DSLM as System 2 | 84/100 trees dosed, 0 double doses, 0 wrong targets, pour error 0.21 cm mean | `docs/results/field_runs/` |
| System 2 decisions | 420/420 correct on the runtime verification set | `docs/results/slm_verification/` |
| Sim YOLO v2, 3 unseen farms | trunk recall 7.5% → **97.4%** (precision 99.3%), fruit 94.7% | `docs/results/sim_yolo_v1_vs_v2.json` |
| Survey, realistic farm (26 trees) | 26/26 trees found; RTK 6.0 cm mean error; 0 trellis posts mapped as trees | `docs/results/mapping/` |

![Survey map (RTK)](docs/media/survey_map_rtk.png)

## Quickstart

```powershell
# 1. Python env (MuJoCo, ultralytics, fastapi, uvicorn, opencv, numpy)
$env:PYTHONPATH = "."

# 2. Register the fine-tuned System 2 model in Ollama (downloads + sha256-checks the GGUF)
powershell scripts/slm/register_ollama.ps1

# 3. Live cockpit
python -m uvicorn src.api.mission_server:app --host 127.0.0.1 --port 8000
#    http://127.0.0.1:8000/sim   live MuJoCo orchard run + "Ask AnarMitra" farmer Q&A
#    http://127.0.0.1:8000/      real-image inspection cockpit

# 4. Headless runs
python scripts/sim/run_phase3_field.py --config configs/sim_100tree_phase3.json
python scripts/sim/run_survey_mapping.py --layout --seed 11 --rows 3 --row-length 25 --weights models/sim_yolo/best_sim_seg_v2.pt

# 5. Tests
python -m pytest -q tests
```

Sim YOLO weights are rebuilt with `scripts/sim/build_and_train_sim_seg_v2.py` (exact MuJoCo
segmentation labels; trains in ~15 min on an MI300X).

## Repository layout

```text
src/
  api/          FastAPI mission server, System 2 client (llm_brain.py), cockpit pages (static/)
  brain/        decision prompt + knowledge RAG
  control/      navigation (row following, headland turns), kinematics, dosing controller
  hardware/     ROS 2 actuator bridge, edge deploy
  mapping/      pose estimation, survey mapper, farm map builder + registry
  memory/       persistent crop memory
  perception/   YOLO detector, depth, 3-D localization
  sim/          MuJoCo world generators (grid + realistic farm), live sim engine
  training/     real-field YOLO / SLM training (MI300X)
scripts/
  sim/          field runs, survey, dataset + training, evaluation (diagnostics/ = phase-2A tools)
  slm/          DSLM corpus, dataset, training, evaluation, Ollama registration
  mi300x/       cloud GPU job scripts
  verify/       end-to-end verification scripts (real images, ONNX/depth, server)
configs/        simulation configs
data/           knowledge base, corpus sources, dataset yamls, runtime verification set
docs/           design docs, technical report, results/ (JSON reports), media/ (figures)
tests/          pytest suite
```

Generated files (`output/`, `runs/`), weights (`*.pt`, `*.gguf`) and large datasets are not in
git; scripts recreate them and weights come from HuggingFace.

## Engineering rules

1. No ground truth in the brain: perception and decisions use only sensor data.
2. `/sim` and `/sim/viz` viewers are read-only.
3. Fail-closed safety: never bypass G1–G4; never pour without verified fruit + trunk evidence and System 2 authorization.
4. Real-field weights (`models/phase4_v2/`) stay separate from simulation weights.
