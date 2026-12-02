"""
Step-3 acceptance (perception): the ROS 2 path gives the same tree evidence as the monolithic
simulation on the same frames.

Frames are rendered from the 5-tree demo world along the lane. Each frame goes through
  A) the engine path: TreeEvidenceTracker with MuJoCo's own camera state (model/data), and
  B) the ROS path: PerceptionCore with only CameraInfo-style intrinsics + an odom->optical pose
     built the way TF carries it (odometry quaternion x fixed mount quaternion).
Both get the same YOLO detections, so any difference is a geometry/frame bug in the ROS path.
"""

import math
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

from orchard_perception.perception_core import (OPTICAL_TO_GL, PerceptionCore, PinholeView, mat_to_quat,
                                                quat_to_mat, count_distinct)


def _repo() -> Path:
    env = os.environ.get("ORCHARD_REPO")
    if env:
        return Path(env)
    for p in Path(__file__).resolve().parents:
        if (p / "src" / "perception" / "sim_depth_3d.py").exists():
            return p
    pytest.skip("ORCHARD_REPO not set")


REPO = _repo()
sys.path.insert(0, str(REPO))


def test_quaternion_roundtrip():
    rng = np.random.default_rng(1)
    for _ in range(50):
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        r = quat_to_mat(*q)
        assert np.allclose(r @ r.T, np.eye(3), atol=1e-9)
        assert np.allclose(quat_to_mat(*mat_to_quat(r)), r, atol=1e-9)


def test_unsupported_intrinsics_refused():
    k_ok = [500.0, 0, 320.0, 0, 500.0, 240.0, 0, 0, 1]
    PinholeView(k_ok, 640, 480, (0, 0, 0), np.eye(3))
    for k in ([500.0, 0, 300.0, 0, 500.0, 240.0, 0, 0, 1],      # off-centre principal point
              [520.0, 0, 320.0, 0, 500.0, 240.0, 0, 0, 1]):     # fx != fy
        with pytest.raises(ValueError):
            PinholeView(k, 640, 480, (0, 0, 0), np.eye(3))


def test_distinct_fruit_merges_repeat_sightings():
    pts = [(1.0, 1.0, 1.0), (1.02, 1.0, 1.0), (1.0, 1.3, 1.0), (1.01, 1.31, 1.0)]
    assert count_distinct(pts) == 2


def _world():
    mujoco = pytest.importorskip("mujoco")
    from src.sim.orchard_world_gen import generate_orchard_xml
    from src.sim.sim_config import load_sim_config
    cfg = load_sim_config(str(REPO / "configs/sim_5tree_demo.json"))
    xml = os.path.join(tempfile.mkdtemp(), "w.xml")
    info = generate_orchard_xml(xml, seed=cfg.world_seed, n_rows=cfg.n_rows, trees_per_row=cfg.trees_per_row,
                                row_spacing_m=cfg.row_spacing_m, tree_spacing_m=cfg.tree_spacing_m)
    m = mujoco.MjModel.from_xml_path(xml)
    return mujoco, cfg, info, m, mujoco.MjData(m)


def test_ros_path_matches_engine_on_same_frames():
    pytest.importorskip("ultralytics")
    mujoco, cfg, info, m, d = _world()
    from src.perception.pomegranate_detector import PomegranateVisionDetector
    from src.perception.sim_depth_3d import TreeEvidenceTracker
    weights = REPO / cfg.weights_path
    if not weights.exists():
        pytest.skip(f"weights missing: {weights}")
    det = PomegranateVisionDetector(weights_path=str(weights), confidence_threshold=cfg.confidence_threshold,
                                    nms_conf=cfg.nms_conf, require_yolo=True, device="cpu")
    h, w = 480, 640
    renderer = mujoco.Renderer(m, h, w)
    cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "rover_orchard_cam")
    # Fixed mount as TF carries it: base_link -> optical, quaternion
    r_mount_gl = np.zeros(9)
    mujoco.mju_quat2Mat(r_mount_gl, m.cam_quat[cid])
    mount_q = mat_to_quat(r_mount_gl.reshape(3, 3) @ OPTICAL_TO_GL)
    mount_t = np.array(m.cam_pos[cid], dtype=np.float64)
    f = 0.5 * h / math.tan(math.radians(float(m.cam_fovy[cid])) / 2.0)
    k = [f, 0.0, w / 2.0, 0.0, f, h / 2.0, 0.0, 0.0, 1.0]

    engine = TreeEvidenceTracker()
    ros = PerceptionCore(det, confidence_threshold=cfg.confidence_threshold)
    last_x = 1.8 + (cfg.trees_per_row - 1) * cfg.tree_spacing_m
    seq, used = 0, 0
    for x in np.arange(0.0, last_x + 1.0, 0.25):
        d.qpos[0] = x
        mujoco.mj_forward(m, d)
        renderer.update_scene(d, camera=cid)
        rgb = renderer.render().copy()
        renderer.enable_depth_rendering()
        renderer.update_scene(d, camera=cid)
        depth32 = renderer.render().astype(np.float32)          # what the bridge publishes
        renderer.disable_depth_rendering()
        bgr = np.ascontiguousarray(rgb[:, :, ::-1])
        vision = det.analyze_crop_image(bgr)
        if not vision.all_detections:
            continue
        seq += 1
        used += 1
        engine.add_frame(m, d, cid, depth32.astype(np.float64), vision.all_detections, seq,
                         confidence_threshold=cfg.confidence_threshold)
        # odom pose (what /odom and the odom->base_link TF carry) composed with the mount
        qw, qx, qy, qz = d.qpos[3:7]
        r_base = quat_to_mat(qx, qy, qz, qw)
        t_cam = np.asarray(d.qpos[:3]) + r_base @ mount_t
        r_cam = r_base @ quat_to_mat(*mount_q)
        ros.seq = seq - 1
        ros.process(bgr, depth32, PinholeView(k, w, h, t_cam, r_cam), detections=vision.all_detections)

    assert used >= 10, f"too few frames with detections ({used})"
    a = sorted(engine.tracks, key=lambda t: t.trunk_xyz_m[0])
    b = sorted(ros.tracker.tracks, key=lambda t: t.trunk_xyz_m[0])
    assert len(a) == len(b) and len(a) > 0
    for ta, tb in zip(a, b):
        assert np.allclose(ta.trunk_xyz_m, tb.trunk_xyz_m, atol=1e-3), (ta.trunk_xyz_m, tb.trunk_xyz_m)
        assert len(ta.fruit_xyzs) == len(tb.fruit_xyzs)
        assert ta.has_non_hidden_trunk == tb.has_non_hidden_trunk

    # Sanity vs the world (evaluation only): every tree found, with fruit, close to its true base
    gt = [o for o in info["objects"] if o.kind == "pomegranate_tree"]
    ev = ros.all_evidence()
    for g in gt:
        near = min(ev, key=lambda e: math.dist(e.trunk_base[:2], g.trunk_base_m[:2]))
        assert math.dist(near.trunk_base[:2], g.trunk_base_m[:2]) < 0.10, g.obj_id
        assert near.fruit_count > 0, g.obj_id
