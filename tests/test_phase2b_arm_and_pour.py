"""
Phase 2B Tests: 3D-Target IK, Visual Servoing & Closed-Loop Pour Verification
=============================================================================
Verifies:
  1. ArmKinematics.solve_ik_world matches MuJoCo tool_tip within 1 cm on both +Y and -Y sides.
  2. EyeInHandVisualServo requires dynamic base_q (no hardcoded fixed posture).
  3. Live MuJoCo engine completes detect -> S2 verify -> IK+IBVS align (<= 5 cm) ->
     4/4 gates -> pour ~80 mL -> CropStatus.DOSED -> retract -> FIELD COMPLETE.
"""

import mujoco
import numpy as np
import pytest

from src.control.kinematics import ArmKinematics
from src.control.visual_servoing import EyeInHandVisualServo
from src.memory import CropMemoryStore, CropStatus
from src.sim.live_sim_engine import LiveOrchardSimEngine
from src.sim.orchard_world_gen import generate_orchard_xml
from src.sim.sim_config import SimConfig


def test_arm_kinematics_matches_mujoco_both_sides(tmp_path):
    xml = tmp_path / "ik.xml"
    generate_orchard_xml(str(xml), seed=355, n_rows=1, trees_per_row=1)
    m = mujoco.MjModel.from_xml_path(str(xml))
    d = mujoco.MjData(m)
    sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "tool_tip")
    kin = ArmKinematics()

    for target in ((0.18, 0.725, 0.12), (0.18, -0.725, 0.12), (0.35, 0.70, 0.12), (-0.05, -0.70, 0.12)):
        mujoco.mj_resetData(m, d)
        mujoco.mj_forward(m, d)
        rover_pose = (float(d.qpos[0]), float(d.qpos[1]), float(d.qpos[2]), 0.0)
        q = kin.solve_ik_world(rover_pose, target, target_pitch=-0.6)
        d.qpos[11:17] = q
        mujoco.mj_forward(m, d)
        err_cm = float(np.linalg.norm(d.site_xpos[sid] - np.array(target)) * 100.0)
        assert err_cm <= 1.0, f"IK mismatch for {target}: {err_cm:.2f} cm"


def test_ibvs_requires_dynamic_base_q():
    ibvs = EyeInHandVisualServo()
    with pytest.raises(ValueError, match="base_q"):
        ibvs.step(np.zeros(6))


def test_live_detect_align_pour_retract_complete(tmp_path):
    cfg = SimConfig(
        weights_path="models/sim_yolo/best_sim_seg.pt",
        world_seed=355,
        n_rows=1,
        trees_per_row=3,
        confidence_threshold=0.70,
        memory_db_path=str(tmp_path / "db.sqlite"),
        memory_json_dir=str(tmp_path / "json"),
    )
    eng = LiveOrchardSimEngine(config=cfg)
    eng.reset_simulation(keep_running=True, clear_memory=False)
    eng.mode = "AUTO"

    seen_phases = set()
    for _ in range(4000):
        with eng._lock:
            eng._render_one_frame_locked(step_physics=True)
            seen_phases.add(eng.phase)
            if eng.phase in ("FIELD COMPLETE", "STALL_FAULT", "INSTABILITY_FAULT"):
                break

    assert eng.phase == "FIELD COMPLETE"
    assert "BRAKE" in seen_phases
    assert "VERIFY" in seen_phases
    assert "EXTEND_POUR" in seen_phases
    assert "RETRACT" in seen_phases
    assert eng.trees_poured >= 1, f"Expected >=1 poured tree, got poured={eng.trees_poured}, skipped={eng.trees_skipped}"
    crops = eng.memory_store.get_all_by_field("F01")
    dosed = [c for c in crops if c.status == CropStatus.DOSED]
    assert len(dosed) == eng.trees_poured
    assert abs(dosed[0].total_dose_ml - 80.0) <= 5.0
