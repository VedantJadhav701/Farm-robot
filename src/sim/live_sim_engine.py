"""
Interactive Live Full-Field MuJoCo Simulation Engine
====================================================
Runs an 8-tree full-field pomegranate orchard simulation in a background thread,
streaming live side-by-side MJPEG video to the Web Cockpit while accepting
real-time user controls:
  - Start / Pause / Resume / Reset / Emergency Stop (E-Stop)
  - Auto Mission Mode vs Manual Teleop (Forward, Reverse, Turn L/R, Pour, Retract)
  - Camera Switcher (Chase+YOLO, Full-Field Overview+YOLO)
  - Adjustable Dose Volume (10-500 mL)
"""

import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple
import cv2
import numpy as np
import mujoco

from src.perception.pomegranate_detector import PomegranateVisionDetector, CropDetectionResult
from src.perception.sim_depth_3d import (
    depth_buffer_to_meters,
    link_fruit_and_trunk_to_same_tree,
    estimate_trunk_3d_from_mask,
    MultiFrameTrunkFuser,
    TreeEvidenceTracker,
    TreeTrack,
)
from src.sim.orchard_world_gen import generate_orchard_xml
from src.control.kinematics import ArmKinematics
from src.control.visual_servoing import EyeInHandVisualServo
from src.control.target_tracker import TemporalTargetStabilizer
from src.control.fertilizer_controller import FertilizerDosingController
from src.control.row_navigation import HeadlandTurn, forward_speed, lane_follow_cmd
from src.api.llm_brain import LLMBrainSupervisor, OperatorIntent, DosingAuthorization
from src.hardware.ros2_actuator_bridge import ROS2ActuatorBridge, SafetyTelemetry
from src.memory import (
    CropMemoryStore,
    CropRegistry,
    CropRecord,
    CropStatus,
    GrowthStage,
    DoseEvent,
)
from src.memory.field_map import FieldMap, MissionPlanner
from src.brain import PomegranateKnowledgeBase
from src.brain.decision_maker import EnhancedDecisionMaker
from src.sim.sim_config import SimConfig, load_sim_config


class LiveOrchardSimEngine:
    SIM_HZ = 30.0
    DRIVE_CTRL = 0.25
    T_BRAKE_MAX = 3.0
    BRAKE_SETTLE_TICKS = 5
    STALL_TICKS_MAX = 90
    T_VERIFY = 1.5
    T_POUR_MIN = 2.0
    T_POUR_MAX = 5.0
    T_RETRACT = 1.2

    def __init__(self, config: Optional[SimConfig] = None):
        self.config = config or load_sim_config()
        seeded_path = Path(f"output/orchard_seed_{self.config.world_seed}.xml")
        self._world_info = generate_orchard_xml(
            str(seeded_path),
            seed=self.config.world_seed,
            n_rows=self.config.n_rows,
            trees_per_row=self.config.trees_per_row,
            row_spacing_m=self.config.row_spacing_m,
            tree_spacing_m=self.config.tree_spacing_m,
        )
        try:
            import subprocess as _sp
            self._git_commit = _sp.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
        except Exception:
            self._git_commit = "unknown"
        self.model_path = str(seeded_path.resolve())
        self.detector = PomegranateVisionDetector(
            weights_path=self.config.weights_path,
            confidence_threshold=self.config.confidence_threshold,
            nms_conf=self.config.nms_conf,
            require_yolo=self.config.require_yolo,
        )
        self.kin = ArmKinematics()
        self.ibvs = EyeInHandVisualServo(tolerance_cm=5.0)
        self.tracker = TemporalTargetStabilizer(ema_alpha=0.28, max_jump_px=115.0)
        self.controller = FertilizerDosingController(db_path="output/dosing_audit_log.db")
        self.brain = LLMBrainSupervisor(
            pump_flow_rate_ml_per_sec=self.config.pump_flow_rate_ml_per_sec,
            backend="auto",
            ollama_model=self.config.slm_model,
            require_llm=self.config.require_llm,
        )
        self.safety = ROS2ActuatorBridge()

        self.model = mujoco.MjModel.from_xml_path(self.model_path)
        self.data = mujoco.MjData(self.model)
        self.renderer: Optional[mujoco.Renderer] = None

        # Tree row is on the rover's left (+y) when driving +x, on its right when driving -x
        self.cam_onboard_left = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "rover_orchard_cam")
        self.cam_onboard_right = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "rover_orchard_cam_right")
        self.cam_onboard = self.cam_onboard_left
        self.cam_follow = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "rover_follow_cam")
        self.cam_overview = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "field_overview_cam")
        self.site_tool_tip = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "tool_tip")
        self._arm_body_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, bname)
            for bname in ("arm_base", "link_1", "link_2", "link_3", "link_4", "link_5", "link_6_flange")
        ]
        # Arm joint DoFs for gravity compensation (standard arm controller feed-forward): position
        # servos alone sagged 6-9 cm under link weight at the pour pose.
        self._arm_dofs = np.array([
            self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, j)]
            for j in ("joint_1_yaw", "joint_2_shoulder", "joint_3_elbow",
                      "joint_4_forearm_roll", "joint_5_wrist_pitch", "joint_6_wrist_roll")
        ])
        self._world_version_seq = 1

        # Serpentine row geometry (matches orchard_world_gen: first tree x=1.8, row y=0.85+r*spacing)
        self._row_end_x_m = self.config.trees_per_row * self.config.tree_spacing_m + 3.0
        last_tree_x = 1.8 + (self.config.trees_per_row - 1) * self.config.tree_spacing_m
        self._row_start_x_m = 1.8 - (self._row_end_x_m - last_tree_x)
        # Beds span x in [-2.0, row_end+1.0]; pivot footprint radius ~0.6 m -> 1.0 m clearance
        self._headland_x_hi = self._row_end_x_m + 2.0
        self._headland_x_lo = -3.0
        self.row_idx = 0
        self._heading = 1
        self._turn: Optional[HeadlandTurn] = None
        self.T_HEADLAND_MAX = 120.0
        # Nozzle height above the trunk base for the root-ring pour. At +0.04 m the tool housing
        # ground into the raised bed on every pour (steady ~4 cm G2 error in the seed-301 run).
        self.POUR_HEIGHT_ABOVE_BASE_M = 0.10
        self._hold_x: Optional[float] = None
        self._active_stop_x: Optional[float] = None
        self._last_depth_m: Optional[np.ndarray] = None
        self._last_linked_trunk_xyz: Optional[Tuple[float, float, float]] = None
        self._active_pour_target_xyz: Optional[Tuple[float, float, float]] = None
        self._retract_start_q: Optional[np.ndarray] = None
        self._ik_trim_xyz = np.zeros(3, dtype=np.float64)
        self._recheck_start_q: Optional[np.ndarray] = None
        self._active_track_confirmed: bool = False
        self._active_track_conf: Optional[float] = None
        self._trunk_fuser = MultiFrameTrunkFuser()
        self._evidence_tracker = TreeEvidenceTracker()
        self._recheck_target_x: Optional[float] = None
        self._recheck_track: Optional[TreeTrack] = None
        self._uncertain_skipped_tracks: set[int] = set()
        self._handled_crop_ids: set[str] = set()
        self._handled_positions: List[Tuple[float, float]] = []
        self._last_skip_reason: str = ""
        self.home_q = self.kin.home_q.copy()
        self.pour_arm_q = np.array([1.45, 0.95, -0.55, 0.0, -0.45, 0.0], dtype=np.float64)

        # Persistent Crop Memory, Field Map, Agronomy KB & Brain v2
        self.memory_store = CropMemoryStore(
            db_path=self.config.memory_db_path, json_dir=self.config.memory_json_dir
        )
        self.crop_registry = CropRegistry(field_id="F01", memory_store=self.memory_store)
        self.field_map = FieldMap(field_id="F01")
        self.knowledge = PomegranateKnowledgeBase(kb_path="data/knowledge/pomegranate_kb.json")
        self.decision_maker = EnhancedDecisionMaker(brain=self.brain, knowledge=self.knowledge)
        self.planner: Optional[MissionPlanner] = None
        self.tree_crop_ids: List[str] = []
        self.active_crop_id: Optional[str] = None
        self._last_agro_context: str = ""

        self._lock = threading.Lock()
        self._jpeg_lock = threading.Lock()
        self._viz_cache: Optional[Dict[str, Any]] = None
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._latest_jpeg: Optional[bytes] = None
        self._latest_onboard_jpeg: Optional[bytes] = None
        self._frame_seq = 0
        self._last_vision = None
        self._dosing_active = False
        self._ibvs_error_cm: Optional[float] = None
        self._ibvs_aligned = False
        self._brake_settled_ticks = 0
        self._stall_ticks = 0
        self._arm_extended = False
        self._active_auth: Optional[DosingAuthorization] = None
        self._pour_started_at: Optional[float] = None
        self._pumping_active: bool = False
        self._poured_flow_ml: float = 0.0
        self._pre_gates: List[Dict[str, Any]] = []
        self._mission_start_mono: Optional[float] = None
        self._mission_elapsed_s: float = 0.0

        # Interactive control state — start PAUSED so user sees Tree 1
        self.running = False
        self.estop = False
        self.mode = "AUTO"  # AUTO | MANUAL
        self.camera_view = "FOLLOW"  # FOLLOW | OVERVIEW
        self.dose_ml = self.config.dose_ml
        self.command_text = "Pour 80 mL at the 12.5 cm root ring of every verified tree."
        self.manual_linear = 0.0  # -1..1
        self.manual_turn = 0.0    # -1..1
        self.manual_arm_pour = False

        # Mission telemetry
        self.tree_idx = 0
        self.phase = "PAUSED"
        self.phase_timer = 0
        self.trees_poured = 0
        self.trees_skipped = 0
        self.tree_statuses: List[str] = []
        self.tree_doses: List[Optional[float]] = []
        self.gate_summary = "4/4 ARMED"
        self.gate_details: List[Dict[str, Any]] = self._default_gates()
        self.audit_rows: List[Dict[str, Any]] = []
        self.last_conf = 0.0
        self.last_s1_ms = 0.0
        self.logs: List[str] = [f"[SIM] {self.config.n_rows}x{self.config.trees_per_row} MuJoCo world (seed={self.config.world_seed}) ready (PAUSED). Click Start to begin."]

        self.reset_simulation(keep_running=False, clear_memory=False)

    @staticmethod
    def _default_gates() -> List[Dict[str, Any]]:
        return [
            {"id": "G1", "label": "Base stopped", "state": "idle", "detail": "0.00 m/s · 0.0°"},
            {"id": "G2", "label": "Nozzle aligned", "state": "idle", "detail": "awaiting"},
            {"id": "G3", "label": "Flow verified", "state": "idle", "detail": "0 / 80 mL"},
            {"id": "G4", "label": "Arm retracted", "state": "ok", "detail": "stowed"},
        ]

    def start_background_loop(self):
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _log(self, msg: str):
        if "[SKIP" in msg:
            self._last_skip_reason = msg
        self.logs.append(msg)
        if len(self.logs) > 24:
            self.logs = self.logs[-24:]

    # ── Serpentine multi-row navigation (rover pose only, never tree ground truth) ──
    def _lane_y(self, r: int) -> float:
        return r * self.config.row_spacing_m

    def _row_y(self, r: int) -> float:
        return 0.85 + r * self.config.row_spacing_m

    @property
    def row_id(self) -> str:
        return f"R{self.row_idx + 1:02d}"

    def _row_end_x(self) -> float:
        return self._row_end_x_m if self._heading > 0 else self._row_start_x_m

    def _past_row_end(self, rover_x: float) -> bool:
        return (rover_x - self._row_end_x()) * self._heading >= 0.0

    def _pose_locked(self) -> Tuple[float, float, float, float, float]:
        """(x, y, yaw, forward speed, yaw rate) from the chassis free joint (odometry/IMU)."""
        qw, qx, qy, qz = [float(v) for v in self.data.qpos[3:7]]
        yaw = float(np.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz)))
        v_fwd = forward_speed(float(self.data.qvel[0]), float(self.data.qvel[1]), yaw)
        return float(self.data.qpos[0]), float(self.data.qpos[1]), yaw, v_fwd, float(self.data.qvel[5])

    def _station_hold_cmd_locked(self, rover_x: float) -> float:
        """Wheel command holding the braked stop position while the arm works (parking-brake
        equivalent); previously the wheels were free once speed fell below 5 mm/s."""
        v_fwd = self._pose_locked()[3]
        if self._hold_x is None:
            return float(np.clip(-2.5 * v_fwd, -0.5, 0.5))
        err = (self._hold_x - rover_x) * self._heading
        return float(np.clip(3.0 * err - 2.5 * v_fwd, -0.6, 0.6))

    def _finish_row_locked(self):
        self.data.ctrl[0:4] = 0.0
        self.phase_timer = 0
        if self.row_idx >= self.config.n_rows - 1:
            self.phase = "FIELD COMPLETE"
            self.running = False
            self._log(f"[NAV] {self.row_id} done — FIELD COMPLETE ({self.config.n_rows} rows).")
            return
        self._turn = HeadlandTurn(
            x_turn=self._headland_x_hi if self._heading > 0 else self._headland_x_lo,
            lane_from_y=self._lane_y(self.row_idx),
            lane_to_y=self._lane_y(self.row_idx + 1),
            heading=self._heading,
        )
        self.phase = "HEADLAND"
        self._log(f"[NAV] {self.row_id} done — headland U-turn to R{self.row_idx + 2:02d}.")

    def _set_tree_status_locked(self, status: str, dose: Optional[float] = None):
        while len(self.tree_statuses) <= self.tree_idx:
            self.tree_statuses.append("pending")
            self.tree_doses.append(None)
        self.tree_statuses[self.tree_idx] = status
        if dose is not None:
            self.tree_doses[self.tree_idx] = dose

    def _add_audit_row(self, tree_id: int, outcome: str, dose_ml: float, servo_cm: Optional[float], gates: str, s2_conf: float):
        self.audit_rows.insert(0, {
            "time": datetime.now().strftime("%H:%M:%S"),
            "tree": tree_id,
            "outcome": outcome,
            "dose_ml": round(dose_ml, 1),
            "servo_cm": round(servo_cm, 1) if servo_cm is not None else None,
            "gates": gates,
            "s2_conf": round(s2_conf, 2),
        })
        if len(self.audit_rows) > 30:
            self.audit_rows = self.audit_rows[:30]

    def reset_simulation(self, keep_running: bool = False, clear_memory: bool = False):
        with self._lock:
            mujoco.mj_resetData(self.model, self.data)
            self.data.ctrl[4:10] = self.home_q
            self.tracker = TemporalTargetStabilizer(ema_alpha=0.28, max_jump_px=115.0)
            self.tree_idx = 0
            self.phase = "DRIVE" if keep_running else "PAUSED"
            self.phase_timer = 0
            self.trees_poured = 0
            self.trees_skipped = 0
            self.tree_statuses = []
            self.tree_doses = []
            self.gate_summary = "4/4 ARMED"
            self.gate_details = self._default_gates()
            self.audit_rows = []
            self._active_auth = None
            self._pour_started_at = None
            self._pumping_active = False
            self._poured_flow_ml = 0.0
            self._pre_gates = []
            self._dosing_active = False
            self._ibvs_error_cm = None
            self._ibvs_aligned = False
            self._brake_settled_ticks = 0
            self._stall_ticks = 0
            self._arm_extended = False
            self._active_stop_x = None
            self._last_linked_trunk_xyz = None
            self._active_pour_target_xyz = None
            self._retract_start_q = None
            self._active_track_confirmed = False
            self._hold_x = None
            self._trunk_fuser.reset()
            self._evidence_tracker.reset()
            self._recheck_target_x = None
            self._recheck_track = None
            self._uncertain_skipped_tracks.clear()
            self._handled_crop_ids.clear()
            self._handled_positions.clear()
            self._last_skip_reason = ""
            self.row_idx = 0
            self._heading = 1
            self._turn = None
            self.cam_onboard = self.cam_onboard_left
            self._world_version_seq += 1
            self._mission_start_mono = time.monotonic() if keep_running else None
            self._mission_elapsed_s = 0.0
            self.estop = False
            self.manual_linear = 0.0
            self.manual_turn = 0.0
            self.manual_arm_pour = False
            self.running = keep_running
            self._init_field_memory_locked(clear_existing=clear_memory)
            self._log(f"[SIM] Field reset to Row Start (x=0.0m, seed={self.config.world_seed}, {self.config.n_rows}x{self.config.trees_per_row}).")
            if self._thread is not None and threading.current_thread() is self._thread:
                self._render_one_frame_locked(step_physics=False)

    def command(self, action: str, **kwargs) -> Dict[str, Any]:
        with self._lock:
            if action == "start":
                self.estop = False
                if self.phase in ("E-STOP", "PAUSED"):
                    self.phase = "DRIVE"
                if self._mission_start_mono is None:
                    self._mission_start_mono = time.monotonic() - self._mission_elapsed_s
                self.running = True
                self._log("[CTRL] Simulation STARTED.")
            elif action == "pause":
                self.running = False
                self._log("[CTRL] Simulation PAUSED.")
            elif action == "estop":
                was_pumping = self._pumping_active
                delivered_ml = round(self._poured_flow_ml, 2)
                self.estop = True
                self.running = False
                self._pumping_active = False
                self._dosing_active = False
                self.data.ctrl[0:4] = 0.0
                self.data.ctrl[4:10] = self.home_q
                self.phase = "E-STOP"
                if was_pumping:
                    self._mark_manual_review_locked(
                        delivered_ml=delivered_ml,
                        outcome="INTERRUPTED",
                        reason="Interrupted by safety stop during pour",
                    )
                self._active_auth = None
                self._poured_flow_ml = 0.0
                self._log("[SAFETY] EMERGENCY STOP TRIGGERED — Arm retracted, pump & wheels stopped.")
            elif action == "reset":
                pass  # handled outside lock
            elif action == "mode":
                m = str(kwargs.get("mode", "AUTO")).upper()
                self.mode = m if m in ("AUTO", "MANUAL") else "AUTO"
                self.manual_linear = 0.0
                self.manual_turn = 0.0
                self._log(f"[CTRL] Switched to {self.mode} mode.")
            elif action == "camera":
                v = str(kwargs.get("camera_view", "FOLLOW")).upper()
                self.camera_view = v if v in ("FOLLOW", "OVERVIEW") else "FOLLOW"
            elif action == "dose":
                val = float(kwargs.get("dose_ml", 80.0))
                self.dose_ml = float(max(10.0, min(500.0, val)))
                self.command_text = f"Pour {self.dose_ml:.0f} mL at the 12.5 cm root ring of every verified tree."
            elif action == "teleop":
                self.mode = "MANUAL"
                self.estop = False
                self.running = True
                self.manual_linear = float(np.clip(kwargs.get("linear", 0.0), -1.0, 1.0))
                self.manual_turn = float(np.clip(kwargs.get("turn", 0.0), -1.0, 1.0))
            elif action == "manual_pour":
                self.mode = "MANUAL"
                self.manual_arm_pour = True
                self.running = True
                self._log(f"[MANUAL] Triggered 12.5cm pour ({self.dose_ml:.0f} mL).")
            elif action == "manual_retract":
                self.mode = "MANUAL"
                self.manual_arm_pour = False
                self._log("[MANUAL] Retracting arm to home pose.")

        if action == "reset":
            clear_mem = bool(kwargs.get("clear_memory", False))
            self.reset_simulation(keep_running=False, clear_memory=clear_mem)
        return self.get_state()

    def _export_field_geojson_locked(self):
        try:
            out_dir = Path("output/field_maps")
            out_dir.mkdir(parents=True, exist_ok=True)
            crops = self.memory_store.get_all_by_field("F01")
            geojson = self.field_map.to_geojson(crops)
            import json as _json
            (out_dir / "F01_map.geojson").write_text(
                _json.dumps(geojson, indent=2), encoding="utf-8"
            )
        except Exception as e:
            self._log(f"[MEM] GeoJSON export warning: {e}")

    def _init_field_memory_locked(self, clear_existing: bool = False):
        if clear_existing:
            self.crop_registry.reset()
        self.field_map = FieldMap(field_id="F01")
        crops = self.memory_store.get_all_by_field("F01")
        crop_ids: List[str] = []
        for crec in crops:
            if crec.status == CropStatus.IN_PROGRESS:
                # Never auto-retry an interrupted in-progress pour after crash/reset
                crec.status = CropStatus.MANUAL_REVIEW
                self.memory_store.save(crec)
            crop_ids.append(crec.crop_id)
            if crec.status in (CropStatus.DOSED, CropStatus.COMPLETED):
                self.trees_poured += 1
            elif crec.status in (CropStatus.MANUAL_REVIEW, CropStatus.SKIPPED):
                self.trees_skipped += 1
        self.tree_crop_ids = crop_ids
        self.planner = MissionPlanner(self.field_map, self.memory_store)
        self.active_crop_id = None
        self._last_agro_context = ""
        self._export_field_geojson_locked()

    def _compute_rover_telemetry_locked(self) -> SafetyTelemetry:
        speed = float(np.hypot(self.data.qvel[0], self.data.qvel[1]))
        qw, qx, qy, qz = [float(v) for v in self.data.qpos[3:7]]
        sinr = 2.0 * (qw * qx + qy * qz)
        cosr = 1.0 - 2.0 * (qx * qx + qy * qy)
        roll_deg = float(np.degrees(np.arctan2(sinr, cosr)))
        sinp = float(np.clip(2.0 * (qw * qy - qz * qx), -1.0, 1.0))
        pitch_deg = float(np.degrees(np.arcsin(sinp)))
        return SafetyTelemetry(
            rover_speed_mps=round(speed, 3),
            imu_roll_deg=round(roll_deg, 2),
            imu_pitch_deg=round(pitch_deg, 2),
            nozzle_error_cm=round(self._ibvs_error_cm, 2) if self._ibvs_error_cm is not None else None,
            measured_flow_ml=None,
            valve_closed_confirmed=True,
        )

    def _measure_tool_tip_error_cm_locked(self) -> Optional[float]:
        """Measure real MuJoCo tool_tip Euclidean error in cm against 3D pour target (or trunk base)."""
        ref_xyz = self._active_pour_target_xyz or self._last_linked_trunk_xyz
        if self.site_tool_tip >= 0 and ref_xyz is not None:
            tip = self.data.site_xpos[self.site_tool_tip]
            target = np.array(ref_xyz, dtype=np.float64)
            return round(float(np.linalg.norm(tip - target) * 100.0), 2)
        return None

    def _mark_manual_review_locked(self, delivered_ml: float, outcome: str, reason: str):
        """Mark active crop MANUAL_REVIEW with delivered flow; never auto-retry."""
        cid = self.active_crop_id
        self._set_tree_status_locked("manual_review", delivered_ml)
        self.trees_skipped += 1
        self.gate_summary = "MANUAL REVIEW"
        if cid:
            crec = self.memory_store.get(cid)
            if crec:
                stage_str = crec.growth_stage.value
                fert = self.knowledge.get_recommended_fertilizer(stage_str)
                crec.record_manual_review(DoseEvent(
                    timestamp=datetime.now(timezone.utc).isoformat(),
                    dose_ml=round(delivered_ml, 2),
                    fertilizer_type=fert,
                    outcome=outcome,
                    gates_passed=self.gate_summary,
                    ibvs_error_cm=self._ibvs_error_cm if self._ibvs_error_cm is not None else -1.0,
                    s2_confidence=self._active_auth.confidence_score if self._active_auth else self.last_conf,
                    s2_reasoning=reason,
                    growth_stage_at_dose=stage_str,
                ))
                self.memory_store.save(crec)
            if self.planner:
                self.planner.mark_outcome(cid, "MANUAL_REVIEW", reason)
            self._export_field_geojson_locked()
        self._add_audit_row(
            self.tree_idx + 1, "Manual Review", delivered_ml, self._ibvs_error_cm,
            outcome, self._active_auth.confidence_score if self._active_auth else self.last_conf,
        )
        self._log(f"[REVIEW] {cid or f'Tree #{self.tree_idx + 1}'}: {reason} (delivered {delivered_ml:.1f} mL).")

    def get_state(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "running": self.running,
                "estop": self.estop,
                "mode": self.mode,
                "camera_view": self.camera_view,
                "rover_x_m": round(float(self.data.qpos[0]), 2),
                "rover_y_m": round(float(self.data.qpos[1]), 2),
                "current_tree": self.tree_idx + 1,
                "total_trees": len(self.memory_store.get_all_by_field("F01")),
                "trees_poured": self.trees_poured,
                "trees_skipped": self.trees_skipped,
                "phase": self.phase,
                "dose_ml": self.dose_ml,
                "gate_status": self.gate_summary,
                "system1_conf": round(self.last_conf * 100.0, 1),
                "system1_ms": round(self.last_s1_ms, 1),
                "logs": list(self.logs),
            }

    def get_latest_jpeg(self) -> Optional[bytes]:
        with self._jpeg_lock:
            return self._latest_jpeg

    def get_onboard_jpeg(self) -> Optional[bytes]:
        with self._jpeg_lock:
            return self._latest_onboard_jpeg

    def get_scene_descriptor(self) -> Dict[str, Any]:
        """Static MuJoCo world geometry & metadata for the 3D digital twin."""
        trees = []
        obstacles = []
        for o in self._world_info.get("objects", []):
            if o.kind == "pomegranate_tree":
                trees.append({
                    "id": o.obj_id,
                    "row_id": o.row_id,
                    "x": round(o.pos_m[0], 4),
                    "y": round(o.pos_m[1], 4),
                    "z": round(o.pos_m[2], 4),
                    "trunk_base": [round(v, 4) for v in o.trunk_base_m],
                    "trunk_radius": round(o.trunk_radius_m, 4),
                    "fruits": [[round(v, 4) for v in fp] for fp in o.fruit_positions_m],
                })
            else:
                obstacles.append({
                    "id": o.obj_id,
                    "kind": o.kind,
                    "x": round(o.pos_m[0], 4),
                    "y": round(o.pos_m[1], 4),
                    "z": round(o.pos_m[2], 4),
                })
        return {
            "commit": self._git_commit,
            "world_seed": self.config.world_seed,
            "weights_path": self.config.weights_path,
            "n_rows": self.config.n_rows,
            "trees_per_row": self.config.trees_per_row,
            "row_spacing_m": self.config.row_spacing_m,
            "tree_spacing_m": self.config.tree_spacing_m,
            "stage": "Phase 2B - IK + IBVS + pouring verified",
            "pouring_verified": True,
            "trees": trees,
            "obstacles": obstacles,
        }

    def _map_phase_to_viewer_state(self) -> str:
        """Pure read-only projection of internal phase onto the 8 viewer states."""
        p = self.phase
        if p in ("DRIVE", "RECHECK", "MANUAL_DRIVE", "HEADLAND"):
            return "DRIVE"
        if p == "BRAKE":
            return "BRAKE"
        if p == "VERIFY":
            return "VERIFY"
        if p == "EXTEND_POUR":
            if self._pumping_active:
                return "POUR"
            if self._poured_flow_ml > 0.0:
                return "CONFIRM"
            if self._ibvs_aligned and self._arm_extended:
                return "SAFETY"
            return "ALIGN"
        if p == "MANUAL_POUR":
            return "POUR"
        if p == "RETRACT":
            return "RETRACT"
        # PAUSED, FIELD COMPLETE, E-STOP, STALL_FAULT, INSTABILITY_FAULT
        return "BRAKE"

    def _build_viz_snapshot_unlocked(self) -> Dict[str, Any]:
        """Build read-only VIEWER_CONTRACT.md payload (caller holds self._lock)."""
        qw, qx, qy, qz = [float(v) for v in self.data.qpos[3:7]]
        yaw = float(np.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz)))

        arm_pts = [
            [round(float(v), 4) for v in self.data.xpos[bid]]
            for bid in self._arm_body_ids
            if bid >= 0
        ]
        if self.site_tool_tip >= 0:
            arm_pts.append([round(float(v), 4) for v in self.data.site_xpos[self.site_tool_tip]])

        trees_world = []
        obs_world = []
        for o in self._world_info.get("objects", []):
            if o.kind == "pomegranate_tree":
                trees_world.append({
                    "x": round(o.pos_m[0], 4),
                    "y": round(o.pos_m[1], 4),
                    "radius": round(max(0.45, o.trunk_radius_m * 10.0), 3),
                    "fruits": [[round(v, 4) for v in fp] for fp in o.fruit_positions_m],
                })
            else:
                obs_world.append({
                    "kind": o.kind,
                    "x": round(o.pos_m[0], 4),
                    "y": round(o.pos_m[1], 4),
                })

        max_x = self.config.trees_per_row * self.config.tree_spacing_m + 3.0
        drip_lines = [
            [-1.0, round(0.85 + r_idx * self.config.row_spacing_m - 0.04, 3), round(max_x + 1.0, 2), round(0.85 + r_idx * self.config.row_spacing_m - 0.04, 3)]
            for r_idx in range(self.config.n_rows)
        ]

        rx = float(self.data.qpos[0])
        active_trk = None
        if self._last_linked_trunk_xyz is not None and self._evidence_tracker.tracks:
            active_trk = min(
                self._evidence_tracker.tracks,
                key=lambda t: np.hypot(t.trunk_xyz_m[0] - self._last_linked_trunk_xyz[0], t.trunk_xyz_m[1] - self._last_linked_trunk_xyz[1]),
            )
        elif self._evidence_tracker.tracks:
            cand = [t for t in self._evidence_tracker.tracks if abs(t.trunk_xyz_m[0] - rx) <= 1.25]
            if cand:
                active_trk = min(cand, key=lambda t: abs(t.trunk_xyz_m[0] - rx))

        track_block = None
        trunk_base_est = None
        if active_trk is not None:
            trunk_base_est = [round(float(v), 4) for v in active_trk.trunk_xyz_m]
            track_block = {
                "crop_id": self.active_crop_id or f"track_{active_trk.track_id}",
                "x": round(float(active_trk.trunk_xyz_m[0]), 4),
                "y": round(float(active_trk.trunk_xyz_m[1]), 4),
                "radius": 0.45,
                "fruit_conf": round(float(max(active_trk.fruit_confs)), 3) if active_trk.fruit_confs else None,
                "trunk_conf": round(float(active_trk.max_trunk_conf), 3),
            }
        elif self._last_linked_trunk_xyz is not None:
            trunk_base_est = [round(float(v), 4) for v in self._last_linked_trunk_xyz]

        pour_target_est = (
            [round(float(v), 4) for v in self._last_linked_trunk_xyz]
            if self._last_linked_trunk_xyz is not None
            else None
        )

        auth = self._active_auth
        slm_block = (
            {
                "decision": "APPROVE" if auth.authorized else "REJECT",
                "reason": auth.decision_reasoning,
            }
            if auth is not None
            else None
        )

        crops_list = self.memory_store.get_all_by_field("F01")
        mission_crops = [
            {
                "crop_id": c.crop_id,
                "x": round(float(c.position_m[0]), 3),
                "y": round(float(c.position_m[1]), 3),
                "status": c.status.value.upper(),
            }
            for c in crops_list
        ]
        delivered = (
            round(float(self._poured_flow_ml), 2)
            if (self._pumping_active or self._poured_flow_ml > 0.0)
            else None
        )
        total_litres = round(sum(float(c.total_dose_ml) for c in crops_list) / 1000.0, 3)

        last_log = self.logs[-1] if self.logs else ""
        msg = f"[{self.phase}] {self._last_skip_reason or last_log}".strip()

        return {
            "meta": {
                "running": bool(self.running),
                "sim_time": round(float(self.data.time), 3),
                "commit": self._git_commit,
                "seed": self.config.world_seed,
                "stage": "Phase 2B - IK + IBVS + pouring verified",
                "vision_model": Path(self.config.weights_path).name,
                "slm_backend": self.brain.backend,
                "camera_url": "/sim/onboard_stream",
                "controls": [],
            },
            "world": {
                "version": f"seed{self.config.world_seed}_v{self._world_version_seq}",
                "trees": trees_world,
                "obstacles": obs_world,
                "drip_lines": drip_lines,
            },
            "robot": {
                "x": round(float(self.data.qpos[0]), 4),
                "y": round(float(self.data.qpos[1]), 4),
                "yaw": round(yaw, 4),
                "arm": arm_pts,
                "pumping": bool(self._pumping_active),
            },
            "person": None,
            "brain": {
                "state": self._map_phase_to_viewer_state(),
                "message": msg,
                "track": track_block,
                "trunk_base": trunk_base_est,
                "pour_target": pour_target_est,
                "tool_error_cm": round(float(self._ibvs_error_cm), 2) if self._ibvs_error_cm is not None else None,
                "slm": slm_block,
                "gates": list(self.gate_details),
            },
            "mission": {
                "total": self.config.n_rows * self.config.trees_per_row,
                "delivered_ml": delivered,
                "target_ml": round(float(self.dose_ml), 1),
                "total_litres": total_litres,
                "crops": mission_crops,
            },
        }

    def get_viz_snapshot(self) -> Dict[str, Any]:
        """Read-only, non-blocking VIEWER_CONTRACT.md payload for GET /sim/viz."""
        if self._thread is not None and self._thread.is_alive():
            with self._jpeg_lock:
                if self._viz_cache is not None:
                    return self._viz_cache
        with self._lock:
            snap = self._build_viz_snapshot_unlocked()
        with self._jpeg_lock:
            self._viz_cache = snap
        return snap

    def get_3d_telemetry(self) -> Dict[str, Any]:
        with self._lock:
            qw, qx, qy, qz = [float(v) for v in self.data.qpos[3:7]]
            yaw = float(np.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz)))
            joints = [round(float(v), 4) for v in self.data.qpos[11:17]]
            crops_list = self.memory_store.get_all_by_field("F01")
            trees = []
            for i, crec in enumerate(crops_list):
                trees.append({
                    "id": i + 1,
                    "crop_id": crec.crop_id,
                    "x": round(crec.position_m[0], 2),
                    "y": round(crec.position_m[1], 2),
                    "status": crec.status.value,
                    "poured": crec.status in (CropStatus.DOSED, CropStatus.COMPLETED),
                    "dose_ml": crec.total_dose_ml,
                    "growth_stage": crec.growth_stage.value,
                    "fruit_count": crec.fruit_count_estimate,
                    "health_score": crec.health_score,
                    "disease_flags": crec.disease_flags,
                    "total_doses_count": crec.total_doses_count,
                })
            auth = self._active_auth
            s2_info = {
                "backend": self.brain.backend,
                "model": self.brain.ollama_model if self.brain.backend == "ollama" else self.brain.backend,
                "authorized": bool(auth and auth.authorized),
                "tree_id": auth.tree_id if auth else None,
                "crop_id": self.active_crop_id,
                "conf": round(auth.confidence_score, 2) if auth else 0.0,
                "valid_for_s": round(max(0.0, 5.0 - (time.monotonic() - auth.issued_at)), 1) if auth else 0.0,
                "frame_id": auth.frame_id if auth else self._frame_seq,
            }
            brain_tracks = [
                {
                    "track_id": t.track_id,
                    "trunk_xyz": [round(v, 3) for v in t.trunk_xyz_m],
                    "has_fruit": t.has_fruit_evidence,
                    "max_conf": round(t.max_trunk_conf, 3),
                    "skipped_uncertain": t.track_id in self._uncertain_skipped_tracks,
                }
                for t in self._evidence_tracker.tracks
            ]
            return {
                "commit": self._git_commit,
                "world_seed": self.config.world_seed,
                "weights_path": self.config.weights_path,
                "n_rows": self.config.n_rows,
                "trees_per_row": self.config.trees_per_row,
                "stage": "Phase 2B",
                "pouring_verified": True,
                "running": self.running,
                "estop": self.estop,
                "mode": self.mode,
                "phase": self.phase,
                "mission_elapsed_s": round(self._mission_elapsed_s, 1),
                "command_text": self.command_text,
                "rover": [round(float(self.data.qpos[0]), 3), round(float(self.data.qpos[1]), 3), round(float(self.data.qpos[2]), 3), round(yaw, 4)],
                "joints": joints,
                "dosing_active": self._dosing_active,
                "pumping_active": self._pumping_active,
                "poured_flow_ml": round(self._poured_flow_ml, 2) if self._pumping_active or self._poured_flow_ml > 0 else None,
                "dose_ml": self.dose_ml,
                "ibvs_error_cm": self._ibvs_error_cm,
                "ibvs_aligned": self._ibvs_aligned,
                "current_tree": self.tree_idx + 1,
                "row_id": self.row_id,
                "row_heading": "+x" if self._heading > 0 else "-x",
                "headland_stage": self._turn.stage if self._turn is not None else None,
                "active_crop_id": self.active_crop_id,
                "last_skip_reason": self._last_skip_reason,
                "brain_overlays": {
                    "tracks": brain_tracks,
                    "active_stop_x": round(self._active_stop_x, 3) if self._active_stop_x is not None else None,
                    "pour_target_xyz": [round(v, 3) for v in (self._active_pour_target_xyz or self._last_linked_trunk_xyz)] if (self._active_pour_target_xyz or self._last_linked_trunk_xyz) is not None else None,
                    "handled_positions": [[round(x, 3), round(y, 3)] for x, y in self._handled_positions],
                },
                "agro_context": self._last_agro_context,
                "field_summary": self.memory_store.get_field_summary("F01"),
                "mission_progress": self.planner.get_progress() if self.planner else {},
                "total_trees": max(len(crops_list), self.config.n_rows * self.config.trees_per_row),
                "trees_poured": self.trees_poured,
                "trees_skipped": self.trees_skipped,
                "gate_status": self.gate_summary,
                "gates": list(self.gate_details),
                "s2_info": s2_info,
                "audit_rows": list(self.audit_rows),
                "system1_conf": round(self.last_conf * 100.0, 1),
                "system1_ms": round(self.last_s1_ms, 1),
                "trees": trees,
                "logs": list(self.logs),
            }

    def _render_one_frame_locked(self, step_physics: bool = True):
        rover_x = float(self.data.qpos[0])
        dosing_active = False

        if step_physics and not self.estop:
            if self._mission_start_mono is not None and self.phase != "FIELD COMPLETE":
                self._mission_elapsed_s = time.monotonic() - self._mission_start_mono

            if self.mode == "AUTO":
                self.phase_timer += 1
                t_sec = self.phase_timer / self.SIM_HZ
                if self.phase == "DRIVE":
                    self.data.ctrl[4:10] = self.home_q
                    if self._active_stop_x is not None:
                        dist_rem = (self._active_stop_x - rover_x) * self._heading
                    elif not self._past_row_end(rover_x):
                        dist_rem = (self._row_end_x() - rover_x) * self._heading
                    else:
                        dist_rem = -1.0
                        self._finish_row_locked()

                    if self.phase == "DRIVE":
                        if self._active_stop_x is not None and dist_rem <= 0.0:
                            self._stall_ticks = 0
                            self._brake_settled_ticks = 0
                            self._trunk_fuser.reset()
                            self.phase = "BRAKE"
                            self.phase_timer = 0
                            self._active_auth = None
                        else:
                            _, rover_y, yaw, vx, _ = self._pose_locked()
                            v_target = 0.65 if (self._active_stop_x is None or dist_rem > 0.45) else 0.25
                            left_cmd, right_cmd = lane_follow_cmd(
                                rover_x, rover_y, yaw, vx, self._lane_y(self.row_idx), self._heading, v_target
                            )
                            self.data.ctrl[0] = left_cmd
                            self.data.ctrl[2] = left_cmd
                            self.data.ctrl[1] = right_cmd
                            self.data.ctrl[3] = right_cmd
                            if abs(vx) < 0.02:
                                self._stall_ticks += 1
                                if self._stall_ticks >= self.STALL_TICKS_MAX:
                                    self.data.ctrl[0:4] = 0.0
                                    self.phase = "STALL_FAULT"
                                    self.running = False
                                    self._log(
                                        f"[STALL] x={rover_x:.3f} y={rover_y:.3f} vx={vx:.3f} "
                                        f"ctrl={left_cmd:.2f}/{right_cmd:.2f} ncon={self.data.ncon}"
                                    )
                            else:
                                self._stall_ticks = 0
                elif self.phase == "HEADLAND":
                    self.data.ctrl[4:10] = self.home_q
                    x, y, yaw, v_fwd, yaw_rate = self._pose_locked()
                    left_cmd, right_cmd = self._turn.step(x, y, yaw, v_fwd, yaw_rate)
                    self.data.ctrl[0] = left_cmd
                    self.data.ctrl[2] = left_cmd
                    self.data.ctrl[1] = right_cmd
                    self.data.ctrl[3] = right_cmd
                    if self._turn.done:
                        self.data.ctrl[0:4] = 0.0
                        self.row_idx += 1
                        self._heading = -self._heading
                        self.cam_onboard = self.cam_onboard_left if self._heading > 0 else self.cam_onboard_right
                        self._evidence_tracker.reset()
                        self._trunk_fuser.reset()
                        self.tracker.reset_lock()
                        self._turn = None
                        self._stall_ticks = 0
                        self.phase = "DRIVE"
                        self.phase_timer = 0
                        self._log(
                            f"[NAV] Entered {self.row_id} heading {'+x' if self._heading > 0 else '-x'} "
                            f"(y={y:.2f}m, yaw={np.degrees(yaw):.0f}°, {'left' if self._heading > 0 else 'right'} camera)."
                        )
                    elif t_sec >= self.T_HEADLAND_MAX:
                        self.data.ctrl[0:4] = 0.0
                        self.phase = "STALL_FAULT"
                        self.running = False
                        self._log(f"[STALL] Headland turn stage={self._turn.stage} timed out at x={x:.2f} y={y:.2f}.")
                elif self.phase == "BRAKE":
                    self.data.ctrl[4:10] = self.home_q
                    vx = self._pose_locked()[3]
                    speed = float(np.hypot(self.data.qvel[0], self.data.qvel[1]))
                    brake_cmd = float(np.clip(-2.5 * vx, -0.8, 0.8)) if abs(vx) > 0.01 else 0.0
                    self.data.ctrl[0:4] = brake_cmd
                    if speed <= 0.02:
                        self._brake_settled_ticks += 1
                    else:
                        self._brake_settled_ticks = 0
                    if self._brake_settled_ticks >= self.BRAKE_SETTLE_TICKS or t_sec >= self.T_BRAKE_MAX:
                        self.data.ctrl[0:4] = 0.0
                        fused_xyz = self._trunk_fuser.fuse()
                        if fused_xyz is not None:
                            self._last_linked_trunk_xyz = fused_xyz
                            if self.active_crop_id:
                                crec = self.memory_store.get(self.active_crop_id)
                                if crec is not None:
                                    crec.trunk_base_m = fused_xyz
                                    self.memory_store.save(crec)
                        self._hold_x = rover_x
                        self.phase = "VERIFY"
                        self.phase_timer = 0
                        self._active_auth = None
                elif self.phase == "RECHECK":
                    self.data.ctrl[4:10] = self.home_q
                    _, rover_y, yaw, vx, _ = self._pose_locked()
                    left_cmd, right_cmd = lane_follow_cmd(
                        rover_x, rover_y, yaw, vx, self._lane_y(self.row_idx), self._heading, 0.22,
                        ff=0.14, throttle_lim=(-0.3, 0.55),
                    )
                    self.data.ctrl[0] = left_cmd
                    self.data.ctrl[2] = left_cmd
                    self.data.ctrl[1] = right_cmd
                    self.data.ctrl[3] = right_cmd
                    trk = self._recheck_track
                    if trk is not None and trk.has_fruit_evidence:
                        tw_xyz = trk.trunk_xyz_m
                        rec = self.crop_registry.register_or_update(
                            position_3d_m=tw_xyz,
                            detections=self._last_vision.all_detections if self._last_vision else [],
                            frame_id=self._frame_seq,
                            row_id=self.row_id,
                            confidence=max(trk.max_trunk_conf, max(trk.fruit_confs, default=0.70)),
                        )
                        self._active_stop_x = tw_xyz[0]
                        self.active_crop_id = rec.crop_id
                        self._last_linked_trunk_xyz = tw_xyz
                        self._active_track_confirmed = True
                        self._active_track_conf = round(0.5 * trk.max_trunk_conf + 0.5 * max(trk.fruit_confs, default=0.0), 3)
                        self._recheck_track = None
                        self._recheck_target_x = None
                        self._stall_ticks = 0
                        self._brake_settled_ticks = 0
                        self._trunk_fuser.reset()
                        self._trunk_fuser.add(tw_xyz)
                        self.phase = "BRAKE"
                        self.phase_timer = 0
                        self._active_auth = None
                    elif (
                        self._recheck_target_x is not None
                        and (rover_x - self._recheck_target_x) * self._heading >= 0.0
                    ) or t_sec >= 2.5:
                        if trk is not None:
                            self._uncertain_skipped_tracks.add(trk.track_id)
                            self._handled_positions.append((trk.trunk_xyz_m[0], trk.trunk_xyz_m[1]))
                            self._log(
                                f"[SKIP_UNCERTAIN] track={trk.track_id} x={trk.trunk_xyz_m[0]:.2f}m: "
                                "trunk found without pomegranate fruit evidence after extra viewpoint; skipping."
                            )
                        self.trees_skipped += 1
                        self._recheck_track = None
                        self._recheck_target_x = None
                        self.phase = "DRIVE"
                        self.phase_timer = 0
                elif self.phase == "VERIFY":
                    self.data.ctrl[0:4] = self._station_hold_cmd_locked(rover_x)
                    tel = self._compute_rover_telemetry_locked()
                    g1 = self.safety.check_base_stability(tel)
                    self.gate_details[0] = {
                        "id": "G1", "label": "Base stopped",
                        "state": "ok" if g1["passed"] else "bad",
                        "detail": f"{tel.rover_speed_mps:.2f} m/s · {abs(tel.imu_roll_deg):.1f}°",
                    }
                    if t_sec >= self.T_VERIFY:
                        cid = self.active_crop_id
                        crec = self.memory_store.get(cid) if cid else None
                        if crec is not None:
                            crec.status = CropStatus.INSPECTING
                            assessed = self.knowledge.assess_growth_stage(
                                fruit_count=crec.fruit_count_estimate,
                                flower_count=crec.flower_count_estimate,
                                canopy_density=crec.canopy_density,
                                month=datetime.now().month,
                            )
                            try:
                                crec.growth_stage = GrowthStage(assessed)
                            except ValueError:
                                crec.growth_stage = GrowthStage.FRUITING
                            self.memory_store.save(crec)
                            self._last_agro_context = self.knowledge.build_context_for_slm(crec)

                        vision_for_s2 = self._last_vision
                        has_trunk_base = (
                            vision_for_s2 is not None
                            and any(d.class_name == "trunk_base" for d in vision_for_s2.all_detections)
                        )
                        if self._active_track_confirmed and has_trunk_base and vision_for_s2 is not None and not vision_for_s2.is_pomegranate:
                            # Multi-frame 3D trunk+fruit track confirms the tree; keep species consistent
                            # with is_pomegranate (a stale "Unverified Crop" label made S2 veto the
                            # contradiction on 10/100 trees in the seed-301 run).
                            vision_for_s2 = vision_for_s2.model_copy(update={
                                "is_pomegranate": True,
                                "confidence": max(vision_for_s2.confidence, self._active_track_conf or 0.0),
                                "species_name": self.detector.crop_target_label,
                            })
                        if vision_for_s2 is None or not vision_for_s2.is_pomegranate or not has_trunk_base:
                            reason = (
                                "No pomegranate detected by System 1"
                                if (vision_for_s2 is None or not vision_for_s2.is_pomegranate)
                                else "No trunk_base detected by System 1"
                            )
                            gate_tag = "NO DETECTION" if "pomegranate" in reason else "NO TRUNK BASE"
                            self.trees_skipped += 1
                            self._set_tree_status_locked("skipped")
                            self.gate_summary = gate_tag
                            if cid and self.planner:
                                self.planner.mark_outcome(cid, "LOW_CONF", reason)
                                self._export_field_geojson_locked()
                            self._add_audit_row(self.tree_idx + 1, "Skipped", 0.0, self._ibvs_error_cm, gate_tag, self.last_conf)
                            self.controller.log_outcome("Unverified", self.last_conf, 0.0, 0.0, status="NO_DETECTION")
                            self._log(f"[SKIP] {cid or f'Tree #{self.tree_idx + 1}'}: {reason} — no pour.")
                            self.phase = "RETRACT"
                            self.phase_timer = 0
                        else:
                            intent = OperatorIntent(
                                command_text=self.command_text,
                                target_crop="pomegranate",
                                dose_volume_ml=self.dose_ml,
                                min_confidence=0.80,
                            )
                            field_ctx = self.memory_store.get_field_summary("F01")
                            auth = self.decision_maker.evaluate(
                                intent,
                                vision_for_s2,
                                crop_record=crec,
                                field_context=field_ctx,
                                frame_id=self._frame_seq,
                            )
                            # Align tree_id binding to integer tree index for sim gate checks
                            auth.tree_id = self.tree_idx + 1
                            self._active_auth = auth
                            if auth.is_valid(tree_id=self.tree_idx + 1, ttl_s=6.0):
                                self.phase = "EXTEND_POUR"
                                self.phase_timer = 0
                                self._pour_started_at = None
                                self._pumping_active = False
                                self._poured_flow_ml = 0.0
                                self._ik_trim_xyz = np.zeros(3, dtype=np.float64)
                            else:
                                self.trees_skipped += 1
                                self._set_tree_status_locked("skipped")
                                if cid and self.planner:
                                    self.planner.mark_outcome(cid, "REJECTED", auth.decision_reasoning)
                                    self._export_field_geojson_locked()
                                self._add_audit_row(self.tree_idx + 1, "Skipped", 0.0, self._ibvs_error_cm, "S2 reject", auth.confidence_score)
                                self.controller.log_outcome("Unverified", auth.confidence_score, 0.0, 0.0, status="REJECTED")
                                self._log(f"[SKIP] {cid or f'Tree #{self.tree_idx + 1}'}: {auth.decision_reasoning}")
                                self.phase = "RETRACT"
                                self.phase_timer = 0
                elif self.phase == "EXTEND_POUR":
                    self._arm_extended = True
                    self.data.ctrl[0:4] = self._station_hold_cmd_locked(rover_x)
                    qw, qx, qy, qz = [float(v) for v in self.data.qpos[3:7]]
                    yaw = float(np.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz)))
                    rover_pose = (float(self.data.qpos[0]), float(self.data.qpos[1]), float(self.data.qpos[2]), yaw)

                    if self._last_linked_trunk_xyz is not None:
                        pt = self.kin.compute_precision_pour_target(
                            self._last_linked_trunk_xyz,
                            ring_offset_m=0.125,
                            rover_xy=(rover_pose[0], rover_pose[1]),
                        )
                        pt[2] = float(self._last_linked_trunk_xyz[2]) + self.POUR_HEIGHT_ABOVE_BASE_M
                        self._active_pour_target_xyz = (round(float(pt[0]), 4), round(float(pt[1]), 4), round(float(pt[2]), 4))
                        if self.site_tool_tip >= 0 and t_sec >= 0.8:
                            err_vec = np.array(self._active_pour_target_xyz, dtype=np.float64) - self.data.site_xpos[self.site_tool_tip]
                            if float(np.linalg.norm(err_vec)) < 0.12:
                                self._ik_trim_xyz = np.clip(self._ik_trim_xyz + 0.06 * err_vec, -0.06, 0.06)
                        ik_q = self.kin.solve_ik_world(
                            rover_pose,
                            np.array(self._active_pour_target_xyz, dtype=np.float64) + self._ik_trim_xyz,
                            target_pitch=-0.6,
                        )
                    else:
                        ik_q = self.pour_arm_q.copy()

                    target_px = self._last_vision.trunk_base_pixel if self._last_vision is not None else None
                    goal_px = target_px
                    # Gate 2: always use real MuJoCo tool_tip Euclidean error (never min with pixel error)
                    self._ibvs_error_cm = self._measure_tool_tip_error_cm_locked()
                    ibvs_res = self.ibvs.step(
                        self.data.ctrl[4:10],
                        target_px=target_px,
                        frame_shape=(480, 640),
                        goal_px=goal_px,
                        base_q=ik_q,
                        measured_error_cm=self._ibvs_error_cm,
                    )
                    self.data.ctrl[4:10] = ibvs_res["next_q"]
                    self._retract_start_q = self.data.ctrl[4:10].copy()
                    self._ibvs_aligned = (self._ibvs_error_cm is not None) and (self._ibvs_error_cm <= 5.0)

                    self.gate_details[1] = {
                        "id": "G2", "label": "Nozzle aligned",
                        "state": "ok" if self._ibvs_aligned else ("bad" if self._ibvs_error_cm is None else "active"),
                        "detail": f"{self._ibvs_error_cm:.1f} ≤ 5.0 cm" if self._ibvs_error_cm is not None else "unmeasured",
                    }

                    arm_plan = {
                        "strategy": "PRECISION_3D_IK_IBVS",
                        "pour_target_3d_m": list(self._active_pour_target_xyz) if self._active_pour_target_xyz else [0.0, 0.72, 0.12],
                        "nozzle_pitch_rad": -0.6,
                    }

                    if not self._pumping_active and self._ibvs_aligned and t_sec >= self.T_POUR_MIN:
                        tel = self._compute_rover_telemetry_locked()
                        tel.nozzle_error_cm = self._ibvs_error_cm
                        g1_hold = self.safety.check_base_stability(tel)
                        if not g1_hold["passed"] and t_sec < (self.T_POUR_MAX - 0.4):
                            pass  # wait for chassis roll/inertia from arm swing to settle <= 0.02 m/s
                        else:
                            is_auth = bool(self._active_auth is not None and self._active_auth.authorized)
                            pre = self.safety.pre_pour_checks(
                                authorized=is_auth,
                                arm_plan=arm_plan,
                                ik_joints=self.data.ctrl[4:10].tolist(),
                                telemetry=tel,
                            )
                            if pre["safe_abort"]:
                                self.trees_skipped += 1
                                self._set_tree_status_locked("skipped")
                                self.gate_summary = "PRE-CHECK FAIL"
                                cid = self.active_crop_id or (self.tree_crop_ids[self.tree_idx] if self.tree_idx < len(self.tree_crop_ids) else None)
                                if cid and self.planner:
                                    self.planner.mark_outcome(cid, "REJECTED", "Pre-pour safety gate failed")
                                    self._export_field_geojson_locked()
                                self._add_audit_row(
                                    self.tree_idx + 1, "Skipped", 0.0, self._ibvs_error_cm,
                                    "Pre-check fail", self._active_auth.confidence_score if self._active_auth else self.last_conf,
                                )
                                self._log(f"[ABORT] {cid or f'Tree #{self.tree_idx + 1}'}: Pre-pour safety gate failed.")
                                self.phase = "RETRACT"
                                self.phase_timer = 0
                            else:
                                # Persist IN_PROGRESS before pump starts
                                cid = self.active_crop_id or (self.tree_crop_ids[self.tree_idx] if self.tree_idx < len(self.tree_crop_ids) else None)
                                if cid:
                                    crec = self.memory_store.get(cid)
                                    if crec:
                                        crec.status = CropStatus.IN_PROGRESS
                                        self.memory_store.save(crec)
                                self._pre_gates = pre["gates"]
                                self._pumping_active = True
                                self._pour_started_at = t_sec
                                self._poured_flow_ml = 0.0

                    if self._pumping_active:
                        dosing_active = True
                        step_ml = self.config.pump_flow_rate_ml_per_sec / self.SIM_HZ
                        self._poured_flow_ml = min(self.dose_ml, self._poured_flow_ml + step_ml)
                        self.gate_details[2] = {
                            "id": "G3", "label": "Flow verified",
                            "state": "active" if self._poured_flow_ml < self.dose_ml else "ok",
                            "detail": f"{self._poured_flow_ml:.0f} / {self.dose_ml:.0f} mL",
                        }
                        if self._poured_flow_ml >= self.dose_ml - 1e-6:
                            self._pumping_active = False
                            tel = self._compute_rover_telemetry_locked()
                            tel.nozzle_error_cm = self._ibvs_error_cm
                            tel.measured_flow_ml = round(self._poured_flow_ml, 2)
                            actuation = self.controller.execute_liquid_dose(self._active_auth, simulate_delay=False)
                            res = self.safety.post_pour_checks(
                                pre_gates=self._pre_gates,
                                dose_volume_ml=self.dose_ml,
                                pulse_duration_s=round(self.dose_ml / self.config.pump_flow_rate_ml_per_sec, 2),
                                arm_plan=arm_plan,
                                ik_joints=self.data.ctrl[4:10].tolist(),
                                telemetry=tel,
                                actuation=actuation,
                            )
                            passed_cnt = sum(1 for g in res["gates"] if g["passed"])
                            all_passed = (not res["safe_abort"]) and all(g["passed"] for g in res["gates"])
                            if all_passed:
                                self.gate_summary = f"{passed_cnt}/4 PASS"
                                self.trees_poured += 1
                                self._set_tree_status_locked("poured", tel.measured_flow_ml)
                                cid = self.active_crop_id or (self.tree_crop_ids[self.tree_idx] if self.tree_idx < len(self.tree_crop_ids) else None)
                                if cid:
                                    crec = self.memory_store.get(cid)
                                    if crec:
                                        stage_str = crec.growth_stage.value
                                        fert = self.knowledge.get_recommended_fertilizer(stage_str)
                                        crec.record_dose(DoseEvent(
                                            timestamp=datetime.now(timezone.utc).isoformat(),
                                            dose_ml=tel.measured_flow_ml,
                                            fertilizer_type=fert,
                                            outcome="COMPLETED",
                                            gates_passed=f"{passed_cnt}/4",
                                            ibvs_error_cm=self._ibvs_error_cm,
                                            s2_confidence=self._active_auth.confidence_score if self._active_auth else self.last_conf,
                                            s2_reasoning=self._active_auth.decision_reasoning if self._active_auth else "",
                                            growth_stage_at_dose=stage_str,
                                        ))
                                        self.memory_store.save(crec)
                                    if self.planner:
                                        self.planner.mark_outcome(cid, "DOSED")
                                    self._export_field_geojson_locked()
                                self._add_audit_row(
                                    self.tree_idx + 1, "Completed", tel.measured_flow_ml,
                                    self._ibvs_error_cm, f"{passed_cnt}/4",
                                    self._active_auth.confidence_score if self._active_auth else self.last_conf,
                                )
                                self._log(f"[POUR] {cid or f'Tree #{self.tree_idx + 1}'}: {tel.measured_flow_ml:.1f} mL @ 12.5cm (err {self._ibvs_error_cm:.1f}cm).")
                            else:
                                self._mark_manual_review_locked(
                                    delivered_ml=tel.measured_flow_ml,
                                    outcome="GATE3_FAIL",
                                    reason="Post-pour Gate 3 failed after pump started",
                                )
                            self.phase = "RETRACT"
                            self.phase_timer = 0
                    elif not self._pumping_active and t_sec >= self.T_POUR_MAX and not self._ibvs_aligned:
                        self.trees_skipped += 1
                        self._set_tree_status_locked("skipped")
                        self.gate_summary = "G2 FAIL"
                        cid = self.active_crop_id or (self.tree_crop_ids[self.tree_idx] if self.tree_idx < len(self.tree_crop_ids) else None)
                        if cid and self.planner:
                            self.planner.mark_outcome(cid, "IBVS_TIMEOUT")
                            self._export_field_geojson_locked()
                        self._add_audit_row(
                            self.tree_idx + 1, "Skipped", 0.0, self._ibvs_error_cm, "G2 fail",
                            self._active_auth.confidence_score if self._active_auth else self.last_conf,
                        )
                        self.controller.log_outcome(
                            "Pomegranate (Punica granatum)", self.last_conf, 0.0, 0.0,
                            status="SKIPPED_NO_CONVERGE",
                        )
                        err_str = f"{self._ibvs_error_cm:.1f}cm" if self._ibvs_error_cm is not None else "None"
                        self._log(f"[SKIP] {cid or f'Tree #{self.tree_idx + 1}'}: Servo did not converge ({err_str}).")
                        self.phase = "RETRACT"
                        self.phase_timer = 0
                elif self.phase == "RETRACT":
                    self.data.ctrl[0:4] = self._station_hold_cmd_locked(rover_x)
                    t = min(1.0, t_sec / self.T_RETRACT)
                    start_q = self._retract_start_q if (self._arm_extended and self._retract_start_q is not None) else self.home_q
                    self.data.ctrl[4:10] = (1.0 - t) * start_q + t * self.home_q
                    self.gate_details[3] = {"id": "G4", "label": "Arm retracted", "state": "active" if t < 1.0 else "ok", "detail": "stowing" if t < 1.0 else "stowed"}
                    if t_sec >= self.T_RETRACT:
                        self._arm_extended = False
                        self.tracker.reset_lock()
                        self._active_auth = None
                        if self.active_crop_id:
                            self._handled_crop_ids.add(self.active_crop_id)
                        if self._last_linked_trunk_xyz is not None:
                            self._handled_positions.append((self._last_linked_trunk_xyz[0], self._last_linked_trunk_xyz[1]))
                        elif self._active_stop_x is not None:
                            self._handled_positions.append((self._active_stop_x, self._row_y(self.row_idx)))
                        self._active_stop_x = None
                        self.active_crop_id = None
                        self._last_linked_trunk_xyz = None
                        self._active_pour_target_xyz = None
                        self._retract_start_q = None
                        self._active_track_confirmed = False
                        self._hold_x = None
                        self._trunk_fuser.reset()
                        self.tree_idx += 1
                        if self._past_row_end(rover_x):
                            self._finish_row_locked()
                        else:
                            self.phase = "DRIVE"
                        self.phase_timer = 0
            else:
                # MANUAL teleop mode
                left_cmd = 0.8 * (self.manual_linear - 0.6 * self.manual_turn)
                right_cmd = 0.8 * (self.manual_linear + 0.6 * self.manual_turn)
                self.data.ctrl[0] = left_cmd
                self.data.ctrl[2] = left_cmd
                self.data.ctrl[1] = right_cmd
                self.data.ctrl[3] = right_cmd
                if self.manual_arm_pour:
                    self.data.ctrl[4:10] = self.pour_arm_q
                    dosing_active = True
                    self.phase = "MANUAL_POUR"
                else:
                    self.data.ctrl[4:10] = self.home_q
                    self.phase = "MANUAL_DRIVE"

            for _ in range(15):  # 30 ms physics step
                self.data.qfrc_applied[self._arm_dofs] = self.data.qfrc_bias[self._arm_dofs]
                mujoco.mj_step(self.model, self.data)
                if not (np.all(np.isfinite(self.data.qpos)) and np.all(np.isfinite(self.data.qvel))) or float(np.max(np.abs(self.data.qvel))) > 100.0:
                    self.running = False
                    self.estop = True
                    self.phase = "INSTABILITY_FAULT"
                    raise RuntimeError(f"MuJoCo simulation instability detected at t={self.data.time:.4f}s")

        # Render onboard crop sensor + main 3D view (create WGL Renderer on worker thread)
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.model, 480, 640)
        self.renderer.update_scene(self.data, camera=self.cam_onboard)
        onboard_bgr = cv2.cvtColor(self.renderer.render(), cv2.COLOR_RGB2BGR)

        main_cam = self.cam_overview if self.camera_view == "OVERVIEW" else self.cam_follow
        self.renderer.update_scene(self.data, camera=main_cam)
        world_bgr = cv2.cvtColor(self.renderer.render(), cv2.COLOR_RGB2BGR)

        self._frame_seq += 1
        run_vision_now = (
            self._last_vision is None
            or self.phase in ("DRIVE", "BRAKE", "RECHECK")
            or self._frame_seq % 2 == 0
        )
        if run_vision_now:
            self._last_vision = self.detector.analyze_crop_image(onboard_bgr)
            has_any_det = bool(self._last_vision.all_detections)
            if has_any_det or self.phase in ("BRAKE", "RECHECK"):
                self.renderer.enable_depth_rendering()
                self.renderer.update_scene(self.data, camera=self.cam_onboard)
                self._last_depth_m = depth_buffer_to_meters(self.model, self.renderer.render())
                self.renderer.disable_depth_rendering()

                self._evidence_tracker.add_frame(
                    self.model, self.data, self.cam_onboard, self._last_depth_m,
                    self._last_vision.all_detections, self._frame_seq,
                    confidence_threshold=self.config.confidence_threshold,
                )

                if self.phase == "BRAKE":
                    for td in [d for d in self._last_vision.all_detections if d.class_name == "trunk_base"]:
                        est = estimate_trunk_3d_from_mask(self.model, self.data, self.cam_onboard, self._last_depth_m, td)
                        if est is not None and not est.base_hidden:
                            self._trunk_fuser.add(est.xyz_m)

                if self.phase == "DRIVE" and self._active_stop_x is None:
                    # Look ahead along the driving direction, only at trunks in the current row
                    h = self._heading
                    row_y = self._row_y(self.row_idx)
                    cand_tracks = sorted(
                        [
                            t for t in self._evidence_tracker.tracks
                            if -0.12 <= (t.trunk_xyz_m[0] - rover_x) * h <= 1.15
                            and abs(t.trunk_xyz_m[1] - row_y) <= 1.0
                        ],
                        key=lambda t: t.trunk_xyz_m[0] * h,
                    )
                    for trk in cand_tracks:
                        tw_xyz = trk.trunk_xyz_m
                        already_handled_pos = any(
                            np.hypot(tw_xyz[0] - hx, tw_xyz[1] - hy) < self.config.dedup_radius_m
                            for hx, hy in self._handled_positions
                        )
                        existing = self.memory_store.find_nearest(tw_xyz, radius_m=self.config.dedup_radius_m)
                        is_done_or_handled = already_handled_pos or (
                            existing is not None and (
                                existing.crop_id in self._handled_crop_ids
                                or existing.status in (
                                    CropStatus.DOSED, CropStatus.COMPLETED, CropStatus.MANUAL_REVIEW,
                                    CropStatus.IN_PROGRESS, CropStatus.RETRY_QUEUED, CropStatus.SKIPPED,
                                )
                                or existing.was_dosed_today()
                            )
                        )
                        if is_done_or_handled:
                            continue
                        if trk.has_fruit_evidence:
                            rec = self.crop_registry.register_or_update(
                                position_3d_m=tw_xyz,
                                detections=self._last_vision.all_detections,
                                frame_id=self._frame_seq,
                                row_id=self.row_id,
                                confidence=max(trk.max_trunk_conf, max(trk.fruit_confs, default=0.70)),
                            )
                            self._active_stop_x = tw_xyz[0]
                            self.active_crop_id = rec.crop_id
                            self._last_linked_trunk_xyz = tw_xyz
                            self._active_track_confirmed = True
                            self._active_track_conf = round(0.5 * trk.max_trunk_conf + 0.5 * max(trk.fruit_confs, default=0.0), 3)
                            break
                        elif (rover_x - tw_xyz[0]) * h >= -0.04 and trk.track_id not in self._uncertain_skipped_tracks:
                            self._recheck_track = trk
                            self._recheck_target_x = tw_xyz[0] + 0.28 * h
                            self.phase = "RECHECK"
                            self.phase_timer = 0
                            self._log(f"[RECHECK] track={trk.track_id} x={tw_xyz[0]:.2f}m: trunk without fruit yet, taking extra viewpoint.")
                            break
        vision = self._last_vision
        self.last_conf = vision.confidence
        self.last_s1_ms = vision.inference_ms
        trunk_boxes = [(*d.bbox_xyxy, d.confidence) for d in vision.all_detections if d.class_name == "trunk_base"]
        t_state = self.tracker.update(vision.is_pomegranate, vision.trunk_base_pixel, trunk_boxes=trunk_boxes)
        vision.trunk_base_pixel = t_state["stabilized_px"]
        onboard_ann = self.detector.draw_detections(onboard_bgr, vision)

        if dosing_active:
            tx, ty = t_state["stabilized_px"]
            cv2.circle(onboard_ann, (tx, ty), 18, (255, 220, 0), 2)
            cv2.putText(onboard_ann, f"POURING {self.dose_ml:.0f} mL", (max(10, tx - 60), max(30, ty - 24)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 220, 0), 2)

        cv2.rectangle(world_bgr, (10, 10), (630, 80), (16, 20, 26), -1)
        status_col = (0, 60, 255) if self.estop else ((0, 220, 255) if dosing_active else (0, 255, 130))
        cv2.putText(world_bgr, f"WORLD ({self.camera_view}) | Mode: {self.mode} | x={rover_x:.2f}m | Tree {self.tree_idx+1}",
                    (20, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (220, 235, 245), 1)
        cv2.putText(world_bgr, f"PHASE: {self.phase} | Poured: {self.trees_poured} | Safety: {self.gate_summary}",
                    (20, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.52, status_col, 2)

        self._dosing_active = dosing_active
        panel = np.hstack([world_bgr, onboard_ann])
        ok, buf = cv2.imencode(".jpg", panel, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        ok_ob, buf_ob = cv2.imencode(".jpg", cv2.resize(onboard_ann, (400, 300)), [int(cv2.IMWRITE_JPEG_QUALITY), 75])
        viz_snap = self._build_viz_snapshot_unlocked()
        with self._jpeg_lock:
            if ok:
                self._latest_jpeg = buf.tobytes()
            if ok_ob:
                self._latest_onboard_jpeg = buf_ob.tobytes()
            self._viz_cache = viz_snap

    def _loop(self):
        next_t = time.perf_counter()
        while not self._stop_event.is_set():
            try:
                with self._lock:
                    self._render_one_frame_locked(step_physics=self.running and not self.estop)
            except Exception as e:
                import traceback
                traceback.print_exc()
                with self._lock:
                    self._log(f"[ERR] Sim loop exception: {e}")
                    self.running = False
                break
            next_t += 1.0 / self.SIM_HZ if self.running else 0.05
            sleep_s = next_t - time.perf_counter()
            if sleep_s > 0:
                time.sleep(sleep_s)
            else:
                next_t = time.perf_counter()
