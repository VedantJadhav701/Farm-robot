# ROS 2 architecture (Jazzy, Ubuntu 24.04)

The simulation stack (`src/`) is being split into ROS 2 nodes so the same software runs
against MuJoCo today and against real hardware later. MuJoCo becomes "just another robot":
it publishes the same topics the real sensors will.

Target: ROS 2 **Jazzy** on Ubuntu 24.04 — WSL2 on the development laptop, Ubuntu 24.04 on
the Raspberry Pi 5. Workspace: [`ros2_ws/`](../ros2_ws).

## Node graph

```
                         ┌──────────────── sensors (real drivers OR sim_bridge_node) ───────────────┐
 /camera/{left,right}/image_raw, /camera/*/depth   /odom   /imu/data   /gnss/fix   /arm/joint_states
                         └───────┬──────────────────────┬────────────────────────────┬──────────────┘
                                 ▼                      ▼                            │
                        perception_node          localization_node                   │
                        (System 1 YOLO,          (EKF: odom + IMU + RTK,             │
                         3-D trunk/fruit)         robot_localization)                │
                                 │ /perception/trees    │ /odometry/filtered         │
                                 ▼                      ▼                            │
              mapping_node ◄─────┴──────────► mission_node ◄── /farm_map             │
              (survey, farm map)              (drive → stop → verify → pour → next)  │
                                                 │        │                          │
                                  /brain/request │        │ /cmd_vel_request         │
                                                 ▼        │ /arm/target              │
                                          brain_node      │ /safety/request_pour     │
                                   (System 2 DSLM, Ollama,│                          │
                                    fail-closed JSON)     │                          │
                                     /brain/dose_authorization                       │
                                                 ▼        ▼                          ▼
                                   ┌──────────── safety_node (G1–G4, e-stop) ───────────┐
                                   │  the ONLY node allowed to command actuators        │
                                   └────┬──────────────┬─────────────────┬──────────────┘
                                   /cmd_vel      /arm/enable       /pump/command_ml
                                        ▼              ▼                 ▼
                                   base driver     arm_node (IK +    pump driver
                                                   visual servo)     (+ flow meter)
   memory_node (crop memory DB)  ·  cockpit (read-only subscriber + farmer Q&A service)
```

### Topic contract (first version)

| Topic / service | Type | Producer → consumer |
|---|---|---|
| `/odom` | nav_msgs/Odometry | base driver / sim → localization, safety |
| `/imu/data` | sensor_msgs/Imu | IMU / sim → localization, safety |
| `/camera/{left,right}/image_raw`, `/depth`, `/camera_info` | sensor_msgs/Image (rgb8, 32FC1 m), CameraInfo | camera driver / sim → perception |
| `/tf`, `/tf_static` | odom → base_link; base_link → camera_{left,right}_optical | base driver + URDF / sim → perception |
| `/perception/trees` | orchard_interfaces/TreeEvidence | perception → mission, mapping (trunk base in `odom`, distinct fruit count) |
| `/perception/reset` | std_srvs/Trigger | mission → perception (new row) |
| `/brain/evaluate` | orchard_interfaces/EvaluateTree | mission → brain (System 2 DSLM decision for one tree) |
| `/brain/dose_authorization` | orchard_interfaces/DoseAuthorization | brain → safety (single-use, expires after 10 s) |
| `/memory/register_tree` | orchard_interfaces/RegisterTree | mission → memory (persistent crop_id; `already_handled` prevents revisits) |
| `/memory/record_outcome` | orchard_interfaces/RecordOutcome | mission → memory (dose / skip / manual review written to the crop record) |
| `/arm/command` | orchard_interfaces/ArmCommand | mission → arm (POUR at a trunk base / STOW) |
| `/arm/joint_command` | std_msgs/Float64MultiArray | arm → arm driver (applied only while `/arm/enable`) |
| `/perception/camera_select` | std_msgs/String (latched) | mission → perception (`left` driving +x, `right` driving −x) |
| `/mission/status` | std_msgs/String (JSON, latched) | mission → cockpit, field_check |
| `/cmd_vel_request` | geometry_msgs/Twist | mission (or teleop) → safety |
| `/cmd_vel` | geometry_msgs/Twist | **safety** → base driver |
| `/safety/request_pour` | orchard_interfaces/RequestPour | mission → safety |
| `/pump/command_ml` | std_msgs/Float32 | **safety** → pump driver (0 = closed) |
| `/pump/flow_total_ml`, `/pump/valve_closed` | Float32, Bool | flow meter → safety (G3) |
| `/arm/enable` | std_msgs/Bool | **safety** → arm driver |
| `/arm/nozzle_error_cm`, `/arm/at_home` | Float32, Bool | arm_node → safety (G2, G4) |
| `/safety/state` | orchard_interfaces/SafetyState | safety → cockpit, mission |
| `/safety/estop` | std_msgs/Bool | e-stop button / cockpit → safety (latches) |

## Safety design

- **Single authority.** Only `safety_node` publishes `/cmd_vel`, `/pump/command_ml` and
  `/arm/enable`. Planners (mission, System 2, cockpit) can only request.
- **Authorization is single-use and expires.** A System 2 approval is bound to one `crop_id`
  and one dose, and lapses after 10 s.
- **Gates** (thresholds unchanged from the simulation): G1 base stopped (≤ 0.02 m/s, tilt
  ≤ 12°), G2 nozzle ≤ 5 cm, G3 delivered within ±15% (min ±5 mL) with valve confirmed closed,
  G4 arm home before the base moves.
- **Fail-closed:** missing or stale sensor data (> 0.5 s) counts as unsafe; a stale drive
  request means stop; a stuck-open valve latches e-stop; any exception in the node
  publishes stop / pump closed and latches e-stop; a partly poured tree is never re-poured
  automatically.
- **Hardware e-stop must still cut motor and pump power directly** (relay in series). The
  software gate is the second line of defence, not the only one.

Logic lives in `orchard_safety/safety_core.py` (no ROS imports) with 11 unit tests, plus a
ROS 2 integration test that runs the real node.

## Lessons from step 3

- **Camera topics must be RELIABLE.** A 640×480 depth frame is 1.2 MB. With best-effort
  delivery the whole frame is lost when any one UDP fragment drops, and only about 35% of frames
  arrived with their matching depth image: 2 of 5 trees were missed. With RELIABLE (keep-last 2),
  about 80% of frames are processed and 5/5 trees are found in every run.
- **TF listener on its own thread** (`spin_thread=True`), and wait up to 100 ms for the
  camera pose. A frame with no pose is dropped; the pose is never guessed.
- **Stop at each tree.** Fusing frames from standstill (as the engine's BRAKE phase does) keeps the
  trunk error near 1 cm. Driving past at 0.3 m/s gave up to 5 cm.
- **TF listener on a separate helper node.** `spin_thread=True` on the perception node itself let the
  TF thread also run the YOLO timer: poses arrived up to 1 s late and 29% of frames were dropped. With
  a dedicated `perception_tf` node, 10 of 2,720 frames were dropped.
- **Arm home = engine home.** The bridge treated all-zero joints as "home", so G4 could never pass after
  a pour. Fixed by starting stowed at `ArmKinematics.home_q`.
- **G2 from encoders, not sim truth.** `arm_node` computes the nozzle position by forward kinematics
  (validated against MuJoCo's tool tip, ≤ 3 mm). The roll joints are not in the FK, so if either roll
  encoder reads non-zero the error is "unmeasured" and G2 fails.
- **System 1 throughput** on a laptop CPU (WSL2) is about 120 ms per frame. On a Pi 5 it will be slower, so
  measure it in step 6 and set the mission's stop time from that number.

## Migration plan

| Step | Content | Pass criterion |
|---|---|---|
| 1 ✅ | `orchard_interfaces`, `orchard_safety` | 17/17 tests pass in ROS 2 Jazzy (incl. 2 ROS integration tests) |
| 2 ✅ | `sim_bridge_node`: MuJoCo publishes cameras, depth, odom, IMU, joint states; obeys `/cmd_vel`, `/arm/*`, `/pump/*` | drive_check PASS: 1.96 m of 2.0 m driven through the safety node; e-stop → 0 m/s, latched |
| 3 ✅ | `perception_node` (System 1), `brain_node` (System 2 DSLM) | Same frames → same tree evidence as the monolithic engine (unit test). Live run, 3/3 passes: 5/5 trees found with fruit, trunk error mean 0.4–1.0 cm (max 3.4 cm), 0 false targets, DSLM approved 5/5 at about 1.8 s, a no-fruit case was refused. 29/29 tests. Results: [`step3_summary.json`](results/ros2/step3_summary.json) |
| 4 ✅ | `mission_node`, `arm_node`, `memory_node` | 100-tree run through ROS 2 (5 rows × 20, seed 301): **91/100 dosed** (monolithic reference 84), 0 false targets, 0 double doses, 0 double stops, trunk error mean 1.3 cm, nozzle error mean 0.21 / max 1.99 cm (from encoders + odometry). 8 trees skipped as uncertain (trunk seen, no fruit), 1 G2 refusal (5.37 cm, queued for retry). 33/33 tests. [`field_100tree_summary.json`](results/ros2/field_100tree_summary.json) |
| 5 | `localization_node` (robot_localization EKF + navsat_transform), `mapping_node` | survey map matches the current numbers |
| 6 | Same launch on a Raspberry Pi 5; real drivers swapped in one at a time | bench test criteria in the technical report |

## What similar robots do (and what we take from them)

- **Oregon State / Washington State per-tree nitrogen robot** — the closest match to our
  concept: applies fertilizer tree by tree using a pre-drawn orchard map plus camera trunk
  recognition, because GPS is unreliable under the canopy; field-tested in Washington on a
  Clearpath Warthog. *Take-away:* our map + trunk-landmark approach is the right one; do not
  rely on RTK alone under canopy. ([Good Fruit Grower](https://goodfruit.com/robot-demonstrates-spot-on-fertilizer-application-for-orchards),
  [OSU](https://extension.oregonstate.edu/impact/osu-builds-high-tech-tools-orchard-growers))
- **SeeTree** (open source, 2025) — modular embedded trunk detection + orchard localization
  deployable on any vehicle, with public code and dataset. *Take-away:* a source of real trunk
  images and a baseline to compare our real-field trunk detector against.
  ([arXiv 2504.10764](https://arxiv.org/abs/2504.10764))
- **ROS 2 GPS + vision row following for seeding/spraying** (preprint) — ROS 2 pub/sub, action
  servers for long tasks, parameter-based config; reports 2.5 cm with RTK and 95% row following
  under variable light. *Take-away:* use actions for "go to next tree" / "pour" long tasks.
  ([engrXiv](https://engrxiv.org/preprint/view/6301))
- **GPS-free vineyard navigation** (Polito, 2024) — row following without localization when
  GNSS fails under dense vegetation, coordinated by a behaviour tree in ROS 2. *Take-away:*
  keep our lane-following controller as the fallback when RTK drops.
  ([arXiv 2404.05343](https://arxiv.org/abs/2404.05343))
- **Deterministic gate between planner and wheels** (ROS 2 Jazzy community node) — a small
  supervisor between `/cmd_vel` sources and the base that latches a fault and publishes zero
  velocity. *Take-away:* matches our `safety_node` design.
  ([ROS Discourse](https://discourse.openrobotics.org/t/a-small-deterministic-gate-between-the-planner-and-the-wheels-ros-2-jazzy-node-simulation-and-ci-only/59400))
- **mujoco_ros2_control** (ros-controls, JOSS paper) — runs standard ros2_control controllers
  against MuJoCo; tested on Jazzy; supports base twist, IMU, cameras via plugin; URDF support
  incomplete. *Take-away:* candidate for step 2 instead of a hand-written bridge once our MJCF
  has a ros2_control description. ([docs](https://docs.ros.org/en/ros2_packages/jazzy/api/mujoco_ros2_control))
- **Beam AgroBot V2** (ROS 2 Humble, Nav2, MoveIt 2, simulation only) — a reference for how
  Nav2 + MoveIt 2 fit together on a small agricultural robot.
  ([ROS Discourse](https://discourse.openrobotics.org/t/showcase-beam-agrobot-v2-autonomous-agricultural-robot-built-with-ros-2-nav2-moveit-2-and-realsense/56187))
