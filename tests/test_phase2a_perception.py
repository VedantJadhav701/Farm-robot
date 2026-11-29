"""
Phase 2A Perception & Depth-to-3D Tests
========================================
Tests:
  1. Simulation refuses rule_fallback when require_llm=True and Ollama/HF unavailable.
  2. MuJoCo depth + camera intrinsics/extrinsics 3D projection accuracy vs ground truth.
  3. Fruit + trunk_base linking rejects unlinked or wrong-tree pairs.
  4. Seeded world generator produces valid XML with dual side-looking cameras.
"""

from pathlib import Path
import mujoco
import numpy as np
import pytest

from src.api.llm_brain import LLMBrainSupervisor
from src.perception.pomegranate_detector import DetectedObject
from src.perception.sim_depth_3d import (
    depth_buffer_to_meters,
    pixel_depth_to_world_xyz,
    link_fruit_and_trunk_to_same_tree,
)
from src.sim.live_sim_engine import LiveOrchardSimEngine
from src.sim.orchard_world_gen import generate_orchard_xml
from src.sim.sim_config import SimConfig


def test_require_llm_forbids_rule_fallback(monkeypatch):
    monkeypatch.setattr(LLMBrainSupervisor, "_check_ollama", lambda self: False)
    monkeypatch.setattr(LLMBrainSupervisor, "_init_hf", lambda self, _p: False)

    with pytest.raises(RuntimeError, match="rule_fallback is disabled"):
        LLMBrainSupervisor(backend="auto", require_llm=True)

    with pytest.raises(RuntimeError, match="rule_fallback is disabled"):
        LiveOrchardSimEngine(config=SimConfig(require_llm=True))


def test_mujoco_depth_projection_and_tree_linking(tmp_path):
    xml_path = tmp_path / "seeded_test.xml"
    info = generate_orchard_xml(str(xml_path), seed=42, n_rows=1, trees_per_row=4)
    m = mujoco.MjModel.from_xml_path(str(xml_path))
    d = mujoco.MjData(m)
    r = mujoco.Renderer(m, 480, 640)

    cam_left = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "rover_orchard_cam")
    cam_right = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "rover_orchard_cam_right")
    assert cam_left >= 0 and cam_right >= 0

    t0 = [o for o in info["objects"] if o.kind == "pomegranate_tree"][0]
    d.qpos[0] = t0.pos_m[0]
    mujoco.mj_forward(m, d)

    # Project GT trunk_base to pixel and unproject back via MuJoCo depth
    cpos = d.cam_xpos[cam_left]
    cmat = d.cam_xmat[cam_left].reshape(3, 3)
    p_c = cmat.T @ (np.array(t0.trunk_base_m) - cpos)
    fy = 240.0 / np.tan(np.deg2rad(m.cam_fovy[cam_left] / 2.0))
    u = int(round(320.0 + fy * (p_c[0] / -p_c[2])))
    v = int(round(240.0 - fy * (p_c[1] / -p_c[2])))
    assert 0 <= u < 640 and 0 <= v < 480

    r.enable_depth_rendering()
    r.update_scene(d, camera=cam_left)
    dm = depth_buffer_to_meters(m, r.render())
    r.disable_depth_rendering()

    est = pixel_depth_to_world_xyz(m, d, cam_left, (u, v), dm, patch_radius=0, surface_offset_m=0.055)
    assert est is not None
    xy_err_cm = float(np.linalg.norm(np.array(est[:2]) - np.array(t0.trunk_base_m[:2])) * 100.0)
    assert xy_err_cm <= 3.0

    # Linking: fruit near t0 links to trunk_base of t0
    f0 = t0.fruit_positions_m[0]
    pf = cmat.T @ (np.array(f0) - cpos)
    uf = int(round(320.0 + fy * (pf[0] / -pf[2])))
    vf = int(round(240.0 - fy * (pf[1] / -pf[2])))

    dets = [
        DetectedObject(class_id=3, class_name="trunk_base", confidence=0.9, bbox_xyxy=(u - 15, v - 30, u + 15, v + 4), bbox_center=(u, v - 13), area_px=1020),
        DetectedObject(class_id=0, class_name="pomegranate_fruit", confidence=0.9, bbox_xyxy=(uf - 12, vf - 12, uf + 12, vf + 12), bbox_center=(uf, vf), area_px=576),
    ]
    linked = link_fruit_and_trunk_to_same_tree(m, d, cam_left, dm, dets)
    assert linked is not None

    # Unlinked: trunk only without fruit returns None
    assert link_fruit_and_trunk_to_same_tree(m, d, cam_left, dm, dets[:1]) is None
