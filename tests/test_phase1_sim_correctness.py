"""
Phase 1 Correctness Tests for Dynamic MuJoCo Orchard Simulation
================================================================
Tests:
  1. Missing YOLO weights raise a clear FileNotFoundError (no silent fallback).
  2. No detection = no pour (never fabricates positive CropDetectionResult).
  3. Each failed gate (G1, G2, G3) = never marked DOSED.
  4. Interrupted pour (E-Stop mid-pour) = IN_PROGRESS -> MANUAL_REVIEW with
     delivered flow, and no automatic second pour on reset/resume.
  5. Reset (both engine.reset_simulation() and web cockpit POST /sim/control)
     keeps crop memory by default.
"""

from datetime import datetime, timezone
from pathlib import Path
import shutil
import tempfile
import uuid

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.api.llm_brain import DosingAuthorization
from src.api.mission_server import app, _state
from src.hardware.ros2_actuator_bridge import ROS2ActuatorBridge, SafetyTelemetry
from src.memory import CropMemoryStore, CropStatus, DoseEvent
from src.perception.pomegranate_detector import CropDetectionResult, DetectedObject, PomegranateVisionDetector
from src.sim.live_sim_engine import LiveOrchardSimEngine
from src.sim.sim_config import SimConfig


def _make_isolated_engine(tmp_dir: Path) -> LiveOrchardSimEngine:
    eng = LiveOrchardSimEngine(config=SimConfig())
    eng.memory_store = CropMemoryStore(
        db_path=str(tmp_dir / "crop_memory.db"),
        json_dir=str(tmp_dir / "crop_records"),
    )
    eng.crop_registry.memory = eng.memory_store
    eng.crop_registry.field_id = "F01"
    eng.reset_simulation(keep_running=False, clear_memory=False)
    return eng


def _seed_one_detected_crop(eng: LiveOrchardSimEngine, pos=(1.8, 0.85, 0.0)) -> str:
    rec = eng.crop_registry.register_or_update(
        position_3d_m=pos, detections=[], frame_id=1, row_id="R01", confidence=0.90
    )
    eng.active_crop_id = rec.crop_id
    eng._active_stop_x = pos[0]
    eng._last_linked_trunk_xyz = pos
    return rec.crop_id


def test_missing_weights_raises_clear_error():
    bad_path = "models/does_not_exist_phase4_v2.pt"
    with pytest.raises(FileNotFoundError, match="Required YOLO weights not found"):
        PomegranateVisionDetector(weights_path=bad_path, require_yolo=True)

    with pytest.raises(FileNotFoundError, match="Required YOLO weights not found"):
        LiveOrchardSimEngine(config=SimConfig(weights_path=bad_path, require_yolo=True))


def test_no_detection_means_no_pour(tmp_path):
    eng = _make_isolated_engine(tmp_path)
    cid = _seed_one_detected_crop(eng)
    # Force empty/no-detection vision result
    no_det = CropDetectionResult(
        is_pomegranate=False,
        confidence=0.0,
        species_name="Unverified",
        trunk_base_pixel=(0, 0),
        target_3d_offset_m=(0.0, 0.0, 0.0),
        canopy_bounding_box=(0, 0, 0, 0),
        soil_contact_point=(0, 0),
        inference_ms=1.0,
    )
    eng.detector.analyze_crop_image = lambda _img, metadata=None: no_det
    eng.mode = "AUTO"
    eng.running = True
    eng.phase = "VERIFY"
    eng.phase_timer = int(eng.T_VERIFY * eng.SIM_HZ)
    eng._last_vision = no_det

    with eng._lock:
        eng._render_one_frame_locked(step_physics=True)

    assert eng.trees_poured == 0
    assert eng.trees_skipped == 1
    assert eng.phase == "RETRACT"
    crec = eng.memory_store.get(cid)
    assert crec is not None
    assert crec.status != CropStatus.DOSED


def test_failed_gates_never_mark_dosed():
    bridge = ROS2ActuatorBridge()
    arm_plan = {"strategy": "STANDOFF_ANGLED_JET", "pour_target_3d_m": [0.0, 0.72, -0.35], "nozzle_pitch_rad": -0.85}
    joints = [0.0] * 6

    # Gate 1 fail (rover moving)
    pre_g1 = bridge.pre_pour_checks(
        authorized=True, arm_plan=arm_plan, ik_joints=joints,
        telemetry=SafetyTelemetry(rover_speed_mps=0.5, nozzle_error_cm=1.0),
    )
    assert pre_g1["safe_abort"] is True
    assert pre_g1["gates"][0]["passed"] is False

    # Gate 2 fail (nozzle error > 5 cm)
    pre_g2 = bridge.pre_pour_checks(
        authorized=True, arm_plan=arm_plan, ik_joints=joints,
        telemetry=SafetyTelemetry(rover_speed_mps=0.0, nozzle_error_cm=8.5),
    )
    assert pre_g2["safe_abort"] is True
    assert pre_g2["gates"][1]["passed"] is False

    # Gate 3 fail (flow mismatch after pump started)
    pre_ok = bridge.pre_pour_checks(
        authorized=True, arm_plan=arm_plan, ik_joints=joints,
        telemetry=SafetyTelemetry(rover_speed_mps=0.0, nozzle_error_cm=1.5),
    )
    assert pre_ok["safe_abort"] is False
    post_g3 = bridge.post_pour_checks(
        pre_gates=pre_ok["gates"],
        dose_volume_ml=80.0,
        pulse_duration_s=0.32,
        arm_plan=arm_plan,
        ik_joints=joints,
        telemetry=SafetyTelemetry(rover_speed_mps=0.0, nozzle_error_cm=1.5, measured_flow_ml=20.0),
    )
    assert post_g3["safe_abort"] is True
    assert any(g["gate"] == "3_valve_and_flow_verification" and not g["passed"] for g in post_g3["gates"])


def test_interrupted_pour_marks_manual_review_and_no_second_pour(tmp_path):
    eng = _make_isolated_engine(tmp_path)
    cid = _seed_one_detected_crop(eng)

    # Simulate an active pour mid-delivery (IN_PROGRESS persisted before pump start)
    crec = eng.memory_store.get(cid)
    assert crec is not None
    crec.status = CropStatus.IN_PROGRESS
    eng.memory_store.save(crec)

    eng.mode = "AUTO"
    eng.running = True
    eng.phase = "EXTEND_POUR"
    eng._pumping_active = True
    eng._poured_flow_ml = 33.3
    eng._active_auth = DosingAuthorization(
        authorized=True,
        crop_verified=True,
        confidence_score=0.92,
        decision_reasoning="Verified pomegranate",
        dose_volume_ml=80.0,
        pulse_duration_seconds=0.32,
        target_coordinates_m=(0.0, 0.72, -0.35),
        tree_id=1,
    )

    # Safety stop interrupts the pour
    eng.command("estop")
    assert eng.estop is True
    assert eng._pumping_active is False
    assert eng.phase == "E-STOP"

    crec_after = eng.memory_store.get(cid)
    assert crec_after is not None
    assert crec_after.status == CropStatus.MANUAL_REVIEW
    assert pytest.approx(crec_after.total_dose_ml, rel=1e-2) == 33.3
    assert eng.trees_poured == 0

    # Reset (keeping memory) and verify crop remains MANUAL_REVIEW and is not re-queued for pour
    eng.reset_simulation(keep_running=True, clear_memory=False)
    crec_reload = eng.memory_store.get(cid)
    assert crec_reload is not None and crec_reload.status == CropStatus.MANUAL_REVIEW
    assert eng.trees_poured == 0


def test_reset_keeps_memory_code_and_web_cockpit(tmp_path):
    eng = _make_isolated_engine(tmp_path)
    cid = _seed_one_detected_crop(eng)
    crec = eng.memory_store.get(cid)
    assert crec is not None
    crec.record_dose(DoseEvent(
        timestamp=datetime.now(timezone.utc).isoformat(),
        dose_ml=80.0,
        outcome="COMPLETED",
    ))
    eng.memory_store.save(crec)

    # Code reset keeps memory
    eng.reset_simulation(keep_running=False)
    assert eng.memory_store.get(cid).status == CropStatus.DOSED
    assert eng.trees_poured == 1

    # Web cockpit POST /sim/control {"action": "reset"} keeps memory
    prev = _state.get("sim_engine")
    _state["sim_engine"] = eng
    try:
        client = TestClient(app)
        resp = client.post("/sim/control", json={"action": "reset"})
        assert resp.status_code == 200
        assert eng.memory_store.get(cid).status == CropStatus.DOSED
        assert resp.json()["trees_poured"] == 1
    finally:
        if prev is not None:
            _state["sim_engine"] = prev
        else:
            _state.pop("sim_engine", None)


def test_no_trunk_base_means_no_pour(tmp_path):
    eng = _make_isolated_engine(tmp_path)
    cid = _seed_one_detected_crop(eng)
    fruit_only = CropDetectionResult(
        is_pomegranate=True,
        confidence=0.92,
        species_name="Pomegranate (Punica granatum)",
        trunk_base_pixel=(320, 400),
        target_3d_offset_m=(0.0, 0.72, -0.35),
        canopy_bounding_box=(100, 80, 200, 220),
        soil_contact_point=(320, 420),
        all_detections=[
            DetectedObject(
                class_id=0,
                class_name="pomegranate_fruit",
                confidence=0.92,
                bbox_xyxy=(150, 120, 250, 220),
                bbox_center=(200, 170),
                area_px=10000,
            )
        ],
        inference_ms=2.0,
    )
    eng.detector.analyze_crop_image = lambda _img, metadata=None: fruit_only
    eng.mode = "AUTO"
    eng.running = True
    eng.phase = "VERIFY"
    eng.phase_timer = int(eng.T_VERIFY * eng.SIM_HZ)
    eng._last_vision = fruit_only

    with eng._lock:
        eng._render_one_frame_locked(step_physics=True)

    assert eng.trees_poured == 0
    assert eng.trees_skipped == 1
    assert eng.gate_summary == "NO TRUNK BASE"
    assert eng.phase == "RETRACT"
    assert eng.memory_store.get(cid).status != CropStatus.DOSED


def test_gate4_failure_aborts_and_never_marks_dosed(monkeypatch):
    bridge = ROS2ActuatorBridge()
    arm_plan = {"strategy": "STANDOFF_ANGLED_JET", "pour_target_3d_m": [0.0, 0.72, -0.35], "nozzle_pitch_rad": -0.85}
    joints = [0.0] * 6
    pre_ok = bridge.pre_pour_checks(
        authorized=True, arm_plan=arm_plan, ik_joints=joints,
        telemetry=SafetyTelemetry(rover_speed_mps=0.0, nozzle_error_cm=1.5),
    )
    assert pre_ok["safe_abort"] is False

    monkeypatch.setattr(
        bridge,
        "retract_arm",
        lambda: {"gate": "4_arm_retraction", "passed": False, "reason": "Arm retract timeout"},
    )
    post_g4 = bridge.post_pour_checks(
        pre_gates=pre_ok["gates"],
        dose_volume_ml=80.0,
        pulse_duration_s=0.32,
        arm_plan=arm_plan,
        ik_joints=joints,
        telemetry=SafetyTelemetry(rover_speed_mps=0.0, nozzle_error_cm=1.5, measured_flow_ml=80.0),
    )
    assert post_g4["safe_abort"] is True
    assert post_g4["frame"]["safety_authorized"] is False
    assert any(g["gate"] == "4_arm_retraction" and not g["passed"] for g in post_g4["gates"])


def test_locked_json_file_atomic_retry_and_no_corruption(tmp_path, monkeypatch):
    import os as _os
    from src.memory import CropRecord

    store = CropMemoryStore(
        db_path=str(tmp_path / "crop_memory.db"),
        json_dir=str(tmp_path / "crop_records"),
    )
    rec = CropRecord(crop_id="F01-R01-C0001", field_id="F01", row_id="R01")
    store.save(rec)
    json_path = tmp_path / "crop_records" / "F01-R01-C0001.json"
    original_text = json_path.read_text(encoding="utf-8")

    # Case 1: transient PermissionError (3 times) -> succeeds atomically
    real_replace = _os.replace
    attempts = {"n": 0}

    def flaky_replace(src, dst):
        attempts["n"] += 1
        if attempts["n"] <= 3:
            raise PermissionError("Simulated Windows lock")
        return real_replace(src, dst)

    monkeypatch.setattr(_os, "replace", flaky_replace)
    rec.fruit_count_estimate = 12
    store.save(rec)
    assert attempts["n"] == 4
    assert CropRecord.model_validate_json(json_path.read_text(encoding="utf-8")).fruit_count_estimate == 12

    # Case 2: persistent PermissionError -> raises and leaves original JSON uncorrupted
    monkeypatch.setattr(_os, "replace", lambda _s, _d: (_ for _ in ()).throw(PermissionError("Permanent lock")))
    rec.fruit_count_estimate = 99
    with pytest.raises(PermissionError):
        store.save(rec)
    assert json_path.read_text(encoding="utf-8") == original_text.replace('"fruit_count_estimate": 0', '"fruit_count_estimate": 12')
    assert not list((tmp_path / "crop_records").glob("*.tmp"))


def test_unmeasured_telemetry_is_none_and_fails_gates(tmp_path):
    tel = SafetyTelemetry()
    assert tel.nozzle_error_cm is None
    assert tel.measured_flow_ml is None

    g2 = ROS2ActuatorBridge.confirm_nozzle_alignment(tel)
    assert g2["passed"] is False
    assert g2["nozzle_error_cm"] is None

    g3 = ROS2ActuatorBridge.verify_delivery_and_valve(80.0, tel)
    assert g3["passed"] is False
    assert g3["measured_ml"] is None

    eng = _make_isolated_engine(tmp_path)
    assert eng._ibvs_error_cm is None
    eng.site_tool_tip = -1
    assert eng._measure_tool_tip_error_cm_locked() is None


def test_brake_settles_before_verify(tmp_path):
    eng = _make_isolated_engine(tmp_path)
    eng.mode = "AUTO"
    eng.running = True
    eng.phase = "DRIVE"
    eng._active_stop_x = 1.80
    eng.data.qpos[0] = 1.81
    eng.data.qvel[0] = 0.45

    with eng._lock:
        eng._render_one_frame_locked(step_physics=True)
    assert eng.phase == "BRAKE"

    # Run until BRAKE transitions to VERIFY; speed must be <= 0.02 m/s
    for _ in range(120):
        with eng._lock:
            eng._render_one_frame_locked(step_physics=True)
            if eng.phase == "VERIFY":
                speed = float(np.hypot(eng.data.qvel[0], eng.data.qvel[1]))
                assert speed <= 0.02
                break
    assert eng.phase == "VERIFY"
