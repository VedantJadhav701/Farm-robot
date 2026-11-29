"""
VIEWER_CONTRACT.md & /sim3d Compliance Tests
=============================================
Verifies:
  1. /sim3d serves sim3d.html.
  2. /sim/viz robot pose & arm world points match MuJoCo qpos/xpos/site_xpos.
  3. /sim/viz world.trees and fruits match MuJoCo generated world objects.
  4. /sim/viz brain block contains ONLY brain estimates/decisions, NEVER ground truth.
  5. /sim/control start/pause/estop/reset work and reset preserves saved memory.
"""

import json
import mujoco
import numpy as np
from fastapi.testclient import TestClient

from src.api.mission_server import app, _state
from src.memory import CropMemoryStore, CropStatus
from src.perception.sim_depth_3d import MultiFrameTrunkFuser, TreeTrack
from src.sim.live_sim_engine import LiveOrchardSimEngine
from src.sim.sim_config import SimConfig


def test_sim3d_viz_matches_mujoco_and_no_gt_in_brain(tmp_path):
    cfg = SimConfig(
        weights_path="models/sim_yolo/best_sim_seg.pt",
        world_seed=355,
        n_rows=1,
        trees_per_row=20,
        require_llm=False,
    )
    eng = LiveOrchardSimEngine(config=cfg)
    eng.memory_store = CropMemoryStore(db_path=f"{tmp_path}/db.sqlite", json_dir=f"{tmp_path}/json")
    eng.crop_registry.memory = eng.memory_store
    eng.reset_simulation(keep_running=False, clear_memory=False)
    _state["sim_engine"] = eng
    try:
        client = TestClient(app)
        assert client.get("/sim3d").status_code == 200

        # Move robot & arm and step MuJoCo physics
        with eng._lock:
            eng.mode = "MANUAL"
            eng.manual_linear = 0.7
            eng.manual_arm_pour = True
            for _ in range(5):
                eng._render_one_frame_locked(step_physics=True)

        viz = client.get("/sim/viz").json()
        # 1. Robot pose matches MuJoCo qpos
        assert abs(viz["robot"]["x"] - float(eng.data.qpos[0])) <= 1e-3
        assert abs(viz["robot"]["y"] - float(eng.data.qpos[1])) <= 1e-3
        qw, qx, qy, qz = [float(v) for v in eng.data.qpos[3:7]]
        expected_yaw = float(np.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz)))
        assert abs(viz["robot"]["yaw"] - expected_yaw) <= 1e-3

        # 2. Arm points match MuJoCo body xpos + tool_tip site_xpos
        expected_arm = [
            eng.data.xpos[mujoco.mj_name2id(eng.model, mujoco.mjtObj.mjOBJ_BODY, bn)].tolist()
            for bn in ("arm_base", "link_1", "link_2", "link_3", "link_4", "link_5", "link_6_flange")
        ] + [eng.data.site_xpos[eng.site_tool_tip].tolist()]
        assert len(viz["robot"]["arm"]) == len(expected_arm)
        for p_viz, p_mj in zip(viz["robot"]["arm"], expected_arm):
            assert np.allclose(p_viz, p_mj, atol=1e-3)

        # 3. Trees & fruit match MuJoCo world objects
        gt_trees = [o for o in eng._world_info["objects"] if o.kind == "pomegranate_tree"]
        assert len(viz["world"]["trees"]) == len(gt_trees) == 20
        for tv, tg in zip(viz["world"]["trees"], gt_trees):
            assert abs(tv["x"] - tg.pos_m[0]) <= 1e-3
            assert abs(tv["y"] - tg.pos_m[1]) <= 1e-3
            assert np.allclose(tv["fruits"], tg.fruit_positions_m, atol=1e-3)

        # 4. Brain block has NO ground truth when no detections/tracks exist
        assert viz["brain"]["track"] is None
        assert viz["brain"]["trunk_base"] is None
        assert viz["brain"]["pour_target"] is None
        assert viz["brain"]["tool_error_cm"] is None
        assert viz["brain"]["slm"] is None
        assert viz["mission"]["delivered_ml"] is None
        assert viz["meta"]["camera_url"] == "/sim/onboard_stream"

        # Add a synthetic brain estimate far from any GT tree and verify brain exposes estimate, never GT
        fake_est = (12.345, 0.912, 0.085)
        fuser = MultiFrameTrunkFuser()
        fuser.add(fake_est)
        eng._evidence_tracker.tracks.append(TreeTrack(
            track_id=99, trunk_fuser=fuser, trunk_xyz_m=fake_est,
            max_trunk_conf=0.91, fruit_xyzs=[(12.3, 0.88, 0.72)], fruit_confs=[0.88], last_frame_seq=1,
        ))
        eng._last_linked_trunk_xyz = fake_est
        eng.active_crop_id = "F01-R01-C0099"
        viz2 = client.get("/sim/viz").json()
        assert abs(viz2["brain"]["track"]["x"] - 12.345) <= 1e-3
        assert np.allclose(viz2["brain"]["trunk_base"], fake_est, atol=1e-3)
        assert not any(abs(12.345 - tg.pos_m[0]) < 1e-3 for tg in gt_trees)

        # 5. Control actions + reset keeps memory
        eng.crop_registry.register_or_update((1.8, 0.85, 0.08), [], 1, "R01", 0.9)
        crec = eng.memory_store.get_all_by_field("F01")[0]
        crec.status = CropStatus.DOSED
        eng.memory_store.save(crec)

        for act in ("start", "pause", "estop", "reset"):
            r = client.post("/sim/control", json={"action": act})
            assert r.status_code == 200
        viz3 = client.get("/sim/viz").json()
        assert len(viz3["mission"]["crops"]) == 1
        assert viz3["mission"]["crops"][0]["status"] == "DOSED"
        assert viz3["world"]["version"] != viz["world"]["version"]

        print("SAMPLE_VIZ_JSON:", json.dumps(viz3, indent=2)[:1200])
    finally:
        _state.pop("sim_engine", None)
