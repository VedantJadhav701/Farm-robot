# Project files: what each part of the repo is for

Rule of thumb: **`src/` is the robot itself**. **`scripts/` holds the tools** we use to train, test, measure and record it.

## Top level

| File | Why it exists |
|---|---|
| `README.md` | Front page on GitHub: what the robot is, headline results, how to run it, folder map |
| `.gitignore` | Keeps big or generated things out of git: weights, videos, `output/`, datasets |
| `.gitattributes` | Keeps git from corrupting PDFs and images, and keeps shell scripts in Linux format |

## `src/`: the robot's software

### `src/perception/`: System 1, the eyes

| File | Purpose |
|---|---|
| `pomegranate_detector.py` | Runs YOLO on a camera image and returns fruit and trunk-base detections with confidence. The core of System 1 |
| `sim_depth_3d.py` | Turns a detection plus the depth image into a 3-D position (where exactly the trunk base is) |
| `depth_localizer.py` | Same job for real photos that have no depth camera, using Depth-Anything. Slow (about 1 s), so it's only used for real-image inspection |
| `weed_detector.py` | Finds weed clusters around the trunk. An earlier feature, not part of the main mission |
| `active_logger.py` | Saves uncertain camera frames during a run so they can be labelled later to improve the model |

### `src/brain/` and `src/api/llm_brain.py`: System 2, the thinking

| File | Purpose |
|---|---|
| `brain/decision_maker.py` | Builds the exact prompt the pomegranate DSLM was trained on. Any answer it can't read counts as "no pour" |
| `brain/knowledge_rag.py` | Farmer Q&A: finds the right passages in the pomegranate corpus, asks the DSLM, and returns the answer with quoted sources |
| `brain/__init__.py` | Pomegranate agronomy knowledge: growth stages, fertilizer protocol, which dose for which stage |
| `api/llm_brain.py` | Talks to Ollama. Accepts only the fine-tuned `pomegranate-dslm:1.5b-q8_0` and refuses base models |

### `src/control/`: moving the robot and arm

| File | Purpose |
|---|---|
| `row_navigation.py` | Lane following, the 3-point turn at the end of a row, and waypoint driving |
| `kinematics.py` | Arm maths (inverse kinematics): which joint angles put the nozzle at the pour point |
| `visual_servoing.py` | Uses the camera to correct the nozzle position until it is within 5 cm (gate G2) |
| `target_tracker.py` | Keeps the same tree locked across frames so the robot doesn't jump between trees |
| `fertilizer_controller.py` | Pump control and the dose audit log (what was poured, where, when) |
| `async_dual_brain.py` | Runs the fast System 1 and the slow System 2 in parallel so the robot never freezes waiting for the language model |
| `behavior_tree.py` | *Legacy.* Older mission script for the weeding/irrigation demo, superseded by the live engine |

### `src/mapping/`: survey and farm map

| File | Purpose |
|---|---|
| `localization.py` | Estimates where the robot is from odometry, GPS or RTK, including realistic errors |
| `survey_mapper.py` | Builds a landmark for each tree from all its trunk sightings and links fruit to trees |
| `map_builder.py` | Turns the landmarks into rows, tree IDs (`farm1-R02-T07`) and a farm boundary |
| `farm_map.py` | Saves and loads a map per farm (farm1, farm2, …) and recognises which farm the robot is on |

### `src/memory/`: crop memory

| File | Purpose |
|---|---|
| `__init__.py` | Permanent record for each tree: ID, position, last dose date, growth stage, disease notes |
| `field_map.py` | Rows, field boundary, and which tree to visit next |

### `src/sim/`: the MuJoCo simulation

| File | Purpose |
|---|---|
| `live_sim_engine.py` | The main simulation: drives, detects, asks System 2, pours, turns at row ends. The cockpit and the demo videos use it |
| `orchard_world_gen.py` | Generates the 3-D orchard (trees, fruit, beds, posts, wires, robot) as a MuJoCo file |
| `farm_layout.py` | Random realistic farm layouts: rows 3.5–5 m apart, trees 1.5–3 m apart |
| `sim_config.py` | Loads the run settings (which world, which models) |
| `models/*.xml` | Hand-made MuJoCo scenes from earlier stages |
| `run_simulation.py`, `run_autonomous_pomegranate_dosing.py`, `run_closed_loop_orchard_sim.py` | *Legacy.* Older standalone sim runners, kept for reference |

### `src/api/`: the cockpit

| File | Purpose |
|---|---|
| `mission_server.py` | Web server: live sim streaming, farmer Q&A, real-photo inspection, crop records |
| `static/sim.html` | The live simulation cockpit, including "Ask AnarMitra" |
| `static/index.html` | The cockpit for inspecting real images |
| `static/sim3d.html` | 3-D viewer of the orchard |

### `src/hardware/`: real-robot side (early version)

| File | Purpose |
|---|---|
| `ros2_actuator_bridge.py` | The four safety gates (their thresholds are still used) plus an early ROS 2 stub, now replaced by `ros2_ws/` |
| `gpio_can_driver.py`, `jetson_deploy.sh` | *Legacy.* Early drivers for a Jetson board. The target is now the Raspberry Pi 5, so these will be rewritten |

### `src/training/`

Training for the real-field models on the MI300X: YOLO, the earlier SLM, and publishing to Hugging Face. Only touched when training.

## `ros2_ws/`: the ROS 2 version (in progress)

| Path | Purpose |
|---|---|
| `src/orchard_interfaces/` | Message definitions: `TreeEvidence`, `DoseAuthorization`, `SafetyState`, `RequestPour` |
| `src/orchard_safety/safety_core.py` | Safety logic in plain Python: G1–G4, e-stop, single-use approvals. 11 tests |
| `src/orchard_safety/safety_node.py` | The ROS 2 node, and the only thing allowed to move the wheels, arm and pump |
| `src/orchard_perception/` | System 1 node: YOLO on the camera + depth + TF → `/perception/trees` (trunk base and fruit for each tree). Reuses the simulation's 3-D tracker, so its results are identical |
| `src/orchard_brain/` | System 2 node: `/brain/evaluate` asks the pomegranate DSLM whether to dose one tree; fail-closed; publishes the decision for the safety node |
| `src/orchard_mission/` | Field mission node: serpentine rows; drive → brake → verify → pour → retract at each tree; headland turns; camera switch per row |
| `src/orchard_arm/` | Arm node: IK to the 12.5 cm root ring; nozzle error from joint encoders + odometry (the G2 input) |
| `src/orchard_memory/` | Memory node: persistent crop IDs, dose history and revisit prevention (same SQLite store as the simulation) |
| `src/orchard_sim/field_check.py`, `launch/field.launch.py`, `scripts/field_run.sh` | Full field mission through ROS 2, scored against the generated world (step-4 acceptance) |
| `src/orchard_sim/step3_check.py` | Step-3 acceptance run: drive the row, collect the evidence, ask the DSLM, score the result |
| `src/orchard_sim/sim_bridge_node.py` | Makes MuJoCo look like the real robot on ROS 2: cameras, odometry, IMU, pump, arm |
| `src/orchard_sim/base_controller.py` | Converts drive commands into wheel motor commands, tuned on the sim rover |
| `src/orchard_sim/drive_check.py`, `launch/` | The drive and e-stop acceptance test, and the launch file that starts the sim and the safety node |
| `scripts/` | Install ROS 2, build and test, and run the drive check (on WSL now, on the Pi 5 later) |

The node graph and migration plan are in [ROS2_ARCHITECTURE.md](ROS2_ARCHITECTURE.md).

## `scripts/`: tools

| Folder | What's inside |
|---|---|
| `scripts/sim/` | `run_phase3_field.py` (headless 100-tree run + MP4), `run_survey_mapping.py` (mapping test), `build_and_train_sim_seg_v2.py` (sim vision model), `eval_sim_seg_versions.py` (v1 vs v2), `make_demo_video.py` (presentation video), `render_farm_topview.py` (farm pictures) |
| `scripts/sim/diagnostics/` | One-off investigation tools from the perception tuning phase |
| `scripts/slm/` | The DSLM pipeline: build corpus → generate Q&A → build dataset → train → evaluate → register in Ollama |
| `scripts/mi300x/` | Jobs for the cloud GPU: training, safety fuzzing, setup |
| `scripts/verify/` | End-to-end checks: real photos, ONNX speed, the server |
| `scripts/report/build_technical_report.py` | Generates the PDF technical report from the result files |

## Everything else

| Folder | Purpose |
|---|---|
| `configs/` | Simulation settings: 5-tree demo, 20-tree, 100-tree |
| `tests/` | 12 test files: sim correctness, perception, arm and pour, navigation, mapping, System 2, Q&A |
| `data/` | Small tracked data only: knowledge base, corpus source list, the 420-case System 2 test set, dataset configs. Large datasets stay local |
| `models/` | Evaluation reports and metrics only. The weights are on Hugging Face (`vedantjadhav701/pomegranate-dual-brain-ai`) |
| `docs/` | Technical report PDF, ROS 2 architecture, project handoff, research and strategy notes, plus `results/` (every benchmark JSON) and `media/` (figures) |

## Not in git (and why)

| Item | Reason |
|---|---|
| `output/`, `runs/` | Generated by runs; can be recreated |
| Model weights (`*.pt`, `*.gguf`, …) | Too large; hosted on Hugging Face |
| Datasets | Too large; rebuilt by the scripts or kept locally |
| `assets/` (demo videos) | Large media; kept locally |

## Legacy files

The weeding behaviour tree, the older sim runners and the Jetson drivers are left over from earlier phases. They don't affect the current system. As the ROS 2 version replaces the monolithic engine, they should move to an `archive/` folder so newcomers see only what's in use.
