"""
Tests for /sim Cockpit Viewer Pose Fidelity & Non-Interference
==============================================================
Verifies:
  1. /sim, /sim/scene, /sim/telemetry expose live MuJoCo world & 20-tree config.
  2. Viewer rover pose & arm joints match MuJoCo qpos within 1e-3.
  3. Unmeasured servo error and flow are None (rendered as 'not measured', not 0.0).
  4. Reading /sim/scene and /sim/telemetry 50 times does not alter MuJoCo state or control.
"""

import time
import numpy as np
from fastapi.testclient import TestClient

from src.api.mission_server import app, _state
from src.sim.live_sim_engine import LiveOrchardSimEngine
from src.sim.sim_config import SimConfig


def test_viewer_poses_match_mujoco_and_non_interference(tmp_path):
    cfg = SimConfig(
        weights_path="models/sim_yolo/best_sim_seg.pt",
        world_seed=355,
        n_rows=1,
        trees_per_row=20,
        require_llm=False,
    )
    eng = LiveOrchardSimEngine(config=cfg)
    _state["sim_engine"] = eng
    try:
        client = TestClient(app)
        assert client.get("/sim").status_code == 200

        sc = client.get("/sim/scene").json()
        assert sc["world_seed"] == 355
        assert sc["trees_per_row"] == 20
        assert len(sc["trees"]) == 20
        assert len(sc["obstacles"]) > 0

        # Step physics once and check pose + joints match MuJoCo qpos
        with eng._lock:
            eng.mode = "MANUAL"
            eng.manual_linear = 0.6
            eng._render_one_frame_locked(step_physics=True)
            qpos_before = eng.data.qpos.copy()
            ctrl_before = eng.data.ctrl.copy()
            phase_before = eng.phase

        tel = client.get("/sim/telemetry").json()
        assert abs(tel["rover"][0] - float(qpos_before[0])) <= 1e-3
        assert abs(tel["rover"][1] - float(qpos_before[1])) <= 1e-3
        assert abs(tel["rover"][2] - float(qpos_before[2])) <= 1e-3
        for j_i in range(6):
            assert abs(tel["joints"][j_i] - float(qpos_before[11 + j_i])) <= 1e-3
        assert tel["ibvs_error_cm"] is None
        assert tel["poured_flow_ml"] is None

        # 50 viewer polls must not slow down or mutate MuJoCo control/state
        t0 = time.perf_counter()
        for _ in range(50):
            eng.get_3d_telemetry()
            eng.get_latest_jpeg()
        dt_ms = (time.perf_counter() - t0) * 1000.0 / 50.0
        assert dt_ms < 25.0, f"Telemetry snapshot too slow: {dt_ms:.2f} ms"
        assert np.allclose(eng.data.qpos, qpos_before)
        assert np.allclose(eng.data.ctrl, ctrl_before)
        assert eng.phase == phase_before
    finally:
        _state.pop("sim_engine", None)
