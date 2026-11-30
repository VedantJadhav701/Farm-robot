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
    estimate_trunk_3d_from_mask,
    MultiFrameTrunkFuser,
    is_valid_trunk_detection,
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


def test_ollama_timeout_mid_run_forbids_rule_fallback(monkeypatch):
    monkeypatch.setattr(LLMBrainSupervisor, "_check_ollama", lambda self: True)
    monkeypatch.setattr(LLMBrainSupervisor, "_ollama_has_model", lambda self: True)
    brain = LLMBrainSupervisor(backend="ollama", require_llm=True)
    import urllib.request
    monkeypatch.setattr(urllib.request, "urlopen", lambda *_a, **_kw: (_ for _ in ()).throw(TimeoutError("timed out")))
    with pytest.raises(RuntimeError, match="rule_fallback is disabled"):
        brain._query_slm("sys", "user")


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


def test_mask_3d_trunk_base_ground_plane_and_fusion(tmp_path):
    xml_path = tmp_path / "seeded_mask_test.xml"
    info = generate_orchard_xml(str(xml_path), seed=42, n_rows=1, trees_per_row=2)
    m = mujoco.MjModel.from_xml_path(str(xml_path))
    d = mujoco.MjData(m)
    r = mujoco.Renderer(m, 480, 640)
    cam_left = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "rover_orchard_cam")
    t0 = [o for o in info["objects"] if o.kind == "pomegranate_tree"][0]
    d.qpos[0] = t0.pos_m[0]
    mujoco.mj_forward(m, d)

    r.enable_depth_rendering()
    r.update_scene(d, camera=cam_left)
    dm = depth_buffer_to_meters(m, r.render())
    r.disable_depth_rendering()

    r.enable_segmentation_rendering()
    r.update_scene(d, camera=cam_left)
    seg = r.render()
    r.disable_segmentation_rendering()
    r.close()

    gids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, gn) for gn in t0.trunk_geom_names]
    tmask = np.isin(seg[:, :, 0], [g for g in gids if g >= 0])
    import cv2
    contours, _ = cv2.findContours(tmask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    largest = max(contours, key=cv2.contourArea)
    x, y, bw, bh = cv2.boundingRect(largest)
    poly = [(int(px), int(py)) for px, py in largest.reshape(-1, 2)]

    tr_det = DetectedObject(
        class_id=3, class_name="trunk_base", confidence=0.95,
        bbox_xyxy=(x, y, x + bw, y + bh), bbox_center=(x + bw // 2, y + bh // 2),
        area_px=bw * bh, mask_polygon=poly,
    )
    est = estimate_trunk_3d_from_mask(m, d, cam_left, dm, tr_det)
    assert est is not None
    assert 0.04 <= est.estimated_width_m <= 0.22
    assert est.n_ground_points >= 12
    xy_err_cm = float(np.linalg.norm(np.array(est.xyz_m[:2]) - np.array(t0.trunk_base_m[:2])) * 100.0)
    assert xy_err_cm <= 3.5

    # Reject edge-clipped and too-high trunks
    clipped = tr_det.model_copy(update={"bbox_xyxy": (0, y, 40, y + bh)})
    assert is_valid_trunk_detection(clipped, 640, 480) is False
    too_high = tr_det.model_copy(update={"bbox_xyxy": (200, 10, 240, 120)})
    assert is_valid_trunk_detection(too_high, 640, 480) is False

    # Multi-frame MAD outlier rejection
    fuser = MultiFrameTrunkFuser()
    fuser.add((1.80, 0.85, 0.09))
    fuser.add((1.81, 0.84, 0.09))
    fuser.add((1.79, 0.86, 0.09))
    fuser.add((9.99, 9.99, 9.99))  # outlier
    fused = fuser.fuse()
    assert fused is not None
    assert abs(fused[0] - 1.80) <= 0.02


def test_no_tree_x_targets_in_engine():
    assert not hasattr(SimConfig(), "use_seeded_world")
    assert not hasattr(LiveOrchardSimEngine, "tree_x_targets")


def test_live_20_tree_unique_stops_no_doubles_no_misses():
    import tempfile
    from src.memory import CropMemoryStore

    weights = Path("models/sim_yolo/best_sim_seg.pt")
    if not weights.exists():
        pytest.skip("best_sim_seg.pt not available")

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        cfg = SimConfig(
            weights_path=str(weights),
            world_seed=55,
            n_rows=1,
            trees_per_row=20,
            confidence_threshold=0.70,
        )
        eng = LiveOrchardSimEngine(config=cfg)
        eng.memory_store = CropMemoryStore(db_path=f"{tmp}/db.sqlite", json_dir=f"{tmp}/json")
        eng.crop_registry.memory = eng.memory_store
        eng.reset_simulation(keep_running=True, clear_memory=False)
        eng.mode = "AUTO"

        info = generate_orchard_xml(f"{tmp}/gt_55.xml", seed=55, n_rows=1, trees_per_row=20)
        gt_trees = [o for o in info["objects"] if o.kind == "pomegranate_tree"]

        stops_at_tree = []
        prev_phase = eng.phase
        for _ in range(9000):
            with eng._lock:
                eng._render_one_frame_locked(step_physics=True)
                if prev_phase != "VERIFY" and eng.phase == "VERIFY":
                    rx = float(eng.data.qpos[0])
                    nearest = min(gt_trees, key=lambda t: abs(t.trunk_base_m[0] - rx))
                    stops_at_tree.append(nearest.obj_id)
                prev_phase = eng.phase
                if eng.phase in ("FIELD COMPLETE", "STALL_FAULT", "INSTABILITY_FAULT"):
                    break

        assert eng.phase == "FIELD COMPLETE"
        double_stops = len(stops_at_tree) - len(set(stops_at_tree))
        missed_trees = len(gt_trees) - len(set(stops_at_tree))
        assert double_stops == 0, f"double_stops={double_stops}"
        assert missed_trees == 0, f"missed_trees={missed_trees}"
        assert len(stops_at_tree) == 20, f"total_stops={len(stops_at_tree)}"
