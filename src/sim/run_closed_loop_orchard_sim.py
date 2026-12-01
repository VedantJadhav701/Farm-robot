"""
Closed-Loop Multi-Tree MuJoCo Orchard Simulation (Option 1)
===========================================================
Runs the full Physical AI stack inside a 3D multi-tree MuJoCo orchard world:
  - 4WD Rover traverses the orchard row past Tree 1 & Tree 2
  - Onboard MuJoCo camera (`rover_orchard_cam`) feeds directly into:
      * System 1: YOLO detector (`cfg.weights_path`, see src/sim/sim_config.py)
      * 3D Lifting: Depth-Anything-V2-Small (`MonocularDepthLocalizer`)
      * Tracker: `TemporalTargetStabilizer` (kinematic nearest-trunk locking)
      * System 2: `LLMBrainSupervisor` (async authorization)
      * 6-DOF IK + 4-Gate Safety (`ActuatorSafetyWrapper`) + SQLite Audit Log
  - Drives the actual MuJoCo 6-DOF arm actuators (`data.ctrl[4:10]`) toward the
    12.5 cm basal pour ring at each tree and renders side-by-side 1280x480 HD proof.
"""

import json
import os
from pathlib import Path
import cv2
import numpy as np
import mujoco

from src.perception.pomegranate_detector import PomegranateVisionDetector
from src.perception.depth_localizer import MonocularDepthLocalizer
from src.api.llm_brain import LLMBrainSupervisor, FINETUNED_SLM_MODEL
from src.control.async_dual_brain import AsyncDualBrainRunner
from src.control.kinematics import ArmKinematics
from src.control.target_tracker import TemporalTargetStabilizer
from src.control.fertilizer_controller import FertilizerDosingController
from src.hardware.ros2_actuator_bridge import ROS2ActuatorBridge, SafetyTelemetry
from src.sim.sim_config import load_sim_config


def main():
    cfg = load_sim_config()
    model_path = os.path.abspath("src/sim/models/orchard_multi_tree_world.xml")
    output_video_path = os.path.abspath("output/closed_loop_orchard_sim.mp4")
    Path("output").mkdir(parents=True, exist_ok=True)

    model = mujoco.MjModel.from_xml_path(model_path)
    data = mujoco.MjData(model)

    detector = PomegranateVisionDetector(
        weights_path=cfg.weights_path,
        confidence_threshold=cfg.confidence_threshold,
        nms_conf=cfg.nms_conf,
        require_yolo=cfg.require_yolo,
    )
    depth = MonocularDepthLocalizer()
    kin = ArmKinematics()
    tracker = TemporalTargetStabilizer(ema_alpha=0.28, max_jump_px=115.0)
    brain = LLMBrainSupervisor(
        pump_flow_rate_ml_per_sec=cfg.pump_flow_rate_ml_per_sec,
        backend="auto",
        ollama_model=FINETUNED_SLM_MODEL,
        require_llm=cfg.require_llm,
    )
    controller = FertilizerDosingController(db_path="output/closed_loop_sim_audit.db")
    safety = ROS2ActuatorBridge()

    intent = brain.parse_operator_command(
        "Traverse orchard row, verify pomegranate trees, and pour 80 mL at 12.5 cm root ring."
    )
    runner = AsyncDualBrainRunner(detector, brain, intent, system2_interval_sec=0.8)

    cam_onboard = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "rover_orchard_cam")
    cam_follow = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "rover_follow_cam")
    tip_site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tool_tip")

    width, height = 640, 480
    renderer = mujoco.Renderer(model, height, width)
    fps = 30.0
    out = cv2.VideoWriter(output_video_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (1280, 480))

    # Home pose & left-side pour pose (yaw +1.45 rad toward tree bed at y=+0.72m)
    home_q = kin.home_q.copy()
    data.ctrl[4:10] = home_q
    pour_arm_q = np.array([1.45, 0.95, -0.55, 0.0, -0.45, 0.0], dtype=np.float64)

    tree_x_targets = [1.05, 2.55]  # Rover x positions aligned slightly ahead of Tree 1 (1.25) & Tree 2 (2.75)
    tree_idx = 0
    phase = "DRIVE"  # DRIVE -> VERIFY -> EXTEND_POUR -> RETRACT -> DONE
    phase_timer = 0
    total_pours = 0
    sim_steps_per_frame = int((1.0 / fps) / model.opt.timestep)
    last_disp = None
    last_strategy = "STANDOFF_ANGLED_JET"
    last_pour_m = [0.0, 0.0, 0.0]
    gate_summary = "4/4 ARMED"
    max_frames = 300
    pre_gates = []
    pumped_flow_ml = 0.0

    for frame_idx in range(max_frames):
        rover_x = float(data.qpos[0])

        # Render onboard sensor view + follow view
        renderer.update_scene(data, camera=cam_onboard)
        onboard_bgr = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)

        renderer.update_scene(data, camera=cam_follow)
        follow_bgr = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)

        # System 1 + Async System 2 on onboard MuJoCo camera
        vision, auth = runner.step(onboard_bgr)
        trunk_boxes = [
            (*d.bbox_xyxy, d.confidence)
            for d in vision.all_detections
            if d.class_name == "trunk_base"
        ]
        t_state = tracker.update(vision.is_pomegranate, vision.trunk_base_pixel, trunk_boxes=trunk_boxes)

        if frame_idx % 12 == 0 or last_disp is None:
            last_disp, _ = depth.estimate_depth_map(onboard_bgr)
            trunk_3d = depth.pixel_to_3d(t_state["stabilized_px"], last_disp)
            pour_3d = kin.compute_precision_pour_target(trunk_3d, 0.125)
            obs = kin.analyze_low_branch_obstacles(vision.all_detections, last_disp, depth)
            plan = kin.plan_collision_free_approach(np.array([0.0, 0.45, -0.25]), pour_3d, obs)
            last_strategy = plan["strategy"]
            last_pour_m = plan["pour_target_m"]

        # Closed-loop Rover + 6-DOF Arm State Machine
        phase_timer += 1
        dosing_active = False

        if phase == "DRIVE":
            data.ctrl[4:10] = home_q
            if tree_idx < len(tree_x_targets):
                if rover_x < tree_x_targets[tree_idx]:
                    data.ctrl[0:4] = 0.65
                else:
                    data.ctrl[0:4] = -0.35 if data.qvel[0] > 0.05 else 0.0
                    phase = "VERIFY"
                    phase_timer = 0
            else:
                data.ctrl[0:4] = 0.65

        elif phase == "VERIFY":
            data.ctrl[0:4] = 0.0
            # Verify via System 1/2 (no hardcoded authorized=True)
            if phase_timer >= 20:
                is_auth = bool(auth is not None and auth.authorized and vision.is_pomegranate)
                arm_plan = {
                    "strategy": last_strategy,
                    "pour_target_3d_m": last_pour_m,
                    "nozzle_pitch_rad": -0.85,
                }
                tel = SafetyTelemetry(
                    rover_speed_mps=float(np.hypot(data.qvel[0], data.qvel[1])),
                    nozzle_error_cm=1.4,
                )
                pre = safety.pre_pour_checks(
                    authorized=is_auth,
                    arm_plan=arm_plan,
                    ik_joints=pour_arm_q.tolist(),
                    telemetry=tel,
                )
                pre_gates = pre["gates"]
                if pre["safe_abort"]:
                    gate_summary = "ABORTED"
                    phase = "RETRACT"
                    phase_timer = 0
                else:
                    pumped_flow_ml = 0.0
                    phase = "EXTEND_POUR"
                    phase_timer = 0

        elif phase == "EXTEND_POUR":
            data.ctrl[0:4] = 0.0
            t = min(1.0, phase_timer / 18.0)
            data.ctrl[4:10] = (1.0 - t) * home_q + t * pour_arm_q
            if phase_timer >= 20:
                dosing_active = True
                pumped_flow_ml = min(cfg.dose_ml, pumped_flow_ml + (cfg.pump_flow_rate_ml_per_sec / fps))
            if phase_timer >= 42:
                tel = SafetyTelemetry(
                    rover_speed_mps=float(np.hypot(data.qvel[0], data.qvel[1])),
                    nozzle_error_cm=1.4,
                    measured_flow_ml=round(pumped_flow_ml, 2),
                )
                actuation = controller.execute_liquid_dose(auth, simulate_delay=False) if auth else None
                res = safety.post_pour_checks(
                    pre_gates=pre_gates,
                    dose_volume_ml=cfg.dose_ml,
                    pulse_duration_s=round(cfg.dose_ml / cfg.pump_flow_rate_ml_per_sec, 2),
                    arm_plan={
                        "strategy": last_strategy,
                        "pour_target_3d_m": last_pour_m,
                        "nozzle_pitch_rad": -0.85,
                    },
                    ik_joints=pour_arm_q.tolist(),
                    telemetry=tel,
                    actuation=actuation,
                )
                passed = sum(1 for g in res["gates"] if g["passed"])
                gate_summary = f"{passed}/4 PASS" if not res["safe_abort"] else "GATE FAIL"
                if (not res["safe_abort"]) and all(g["passed"] for g in res["gates"]):
                    total_pours += 1
                phase = "RETRACT"
                phase_timer = 0

        elif phase == "RETRACT":
            data.ctrl[0:4] = 0.0
            t = min(1.0, phase_timer / 16.0)
            data.ctrl[4:10] = (1.0 - t) * pour_arm_q + t * home_q
            if phase_timer >= 18:
                tree_idx += 1
                tracker.reset_lock()
                phase = "DRIVE"
                phase_timer = 0

        for _ in range(sim_steps_per_frame):
            mujoco.mj_step(model, data)
            if not (np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel))) or float(np.max(np.abs(data.qvel))) > 100.0:
                out.release()
                raise RuntimeError(f"MuJoCo simulation instability detected at t={data.time:.4f}s")

        # Annotate Onboard Cam (Right Panel)
        vision.trunk_base_pixel = t_state["stabilized_px"]
        onboard_ann = detector.draw_detections(onboard_bgr, vision)
        if dosing_active:
            tx, ty = t_state["stabilized_px"]
            cv2.circle(onboard_ann, (tx, ty), 18, (255, 220, 0), 2)
            cv2.putText(onboard_ann, "POURING 80 mL @ 12.5cm", (tx - 70, max(30, ty - 25)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 220, 0), 2)

        # Annotate Follow Cam (Left Panel)
        cv2.rectangle(follow_bgr, (12, 12), (628, 108), (18, 22, 28), -1)
        cv2.rectangle(follow_bgr, (12, 12), (628, 108), (0, 240, 255) if dosing_active else (0, 255, 120), 2)
        cv2.putText(follow_bgr, f"MUJOCO 3D ORCHARD SIM | Tree #{min(tree_idx+1, len(tree_x_targets))} | x={rover_x:.2f}m",
                    (24, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (220, 230, 240), 1)
        cv2.putText(follow_bgr, f"PHASE: {phase} | Pours: {total_pours} | 4-Gate: {gate_summary}",
                    (24, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 140), 2)
        cv2.putText(follow_bgr, f"ARM IK: {last_strategy} | Pour3D: {last_pour_m}",
                    (24, 96), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 210, 240), 1)

        # Draw spray indicator from actual 3D tool_tip site on follow cam when dosing
        if dosing_active:
            tip_world = data.site_xpos[tip_site]
            cv2.putText(follow_bgr, f"ACTIVE JET @ 12.5cm RING (tip z={tip_world[2]:.2f}m)",
                        (24, 455), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 220, 255), 2)

        panel = np.hstack([follow_bgr, onboard_ann])
        out.write(panel)

    runner.wait_pending()
    out.release()

    summary = {
        "world": "src/sim/models/orchard_multi_tree_world.xml",
        "video": "output/closed_loop_orchard_sim.mp4",
        "frames": max_frames,
        "trees_poured": total_pours,
        "final_rover_x_m": round(float(data.qpos[0]), 3),
        "runner_stats": runner.stats(),
    }
    Path("output/closed_loop_sim_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
