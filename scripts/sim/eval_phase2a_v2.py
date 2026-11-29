"""
Phase 2A-v2 Frozen Evaluation Suite
===================================
Covers:
  - A5: Real-only vs Sim-only comparison on data/pomegranate_dataset/test (fruit).
  - B11: Old box vs Mask+GroundPlane vs Mask+MultiFrameFusion on debug seeds 11..13.
  - C13: Single generated 20-tree row live stopping (stop error, missed/wrong/double stops).
  - D15-D17: Untouched 100-tree (5x20) seeds (101, 102) in both viewing directions,
             per-seed and per-row metrics, clean depth vs noisy+holes depth, runtime & memory.
"""

import json
import tempfile
import time
import tracemalloc
from pathlib import Path
from typing import Dict, List, Any, Tuple
import cv2
import mujoco
import numpy as np

from src.memory import CropMemoryStore
from src.perception.pomegranate_detector import PomegranateVisionDetector
from src.perception.sim_depth_3d import (
    depth_buffer_to_meters,
    estimate_trunk_3d_box,
    estimate_trunk_3d_from_mask,
    MultiFrameTrunkFuser,
    link_fruit_and_trunk_to_same_tree,
)
from src.sim.live_sim_engine import LiveOrchardSimEngine
from src.sim.orchard_world_gen import generate_orchard_xml
from src.sim.sim_config import SimConfig


SIM_SEG_WEIGHTS = "models/sim_yolo/best_sim_seg.pt"
REAL_WEIGHTS = "models/phase4_v2/best_phase4_v2.pt"


def _project_box_occ(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    cam_id: int,
    center_world: np.ndarray,
    half_extents_m: Tuple[float, float, float],
    depth_m_map: np.ndarray,
    w: int = 640,
    h: int = 480,
) -> Tuple[bool, Tuple[int, int, int, int]]:
    cpos = np.asarray(data.cam_xpos[cam_id], dtype=np.float64)
    cmat = np.asarray(data.cam_xmat[cam_id], dtype=np.float64).reshape(3, 3)
    fovy = float(model.cam_fovy[cam_id])
    fy = (h / 2.0) / np.tan(np.deg2rad(fovy / 2.0))
    fx = fy
    pc = cmat.T @ (center_world - cpos)
    if pc[2] >= -0.20:
        return False, (0, 0, 0, 0)
    uc = w / 2.0 + fx * (pc[0] / -pc[2])
    vc = h / 2.0 - fy * (pc[1] / -pc[2])
    if not (10 <= uc <= w - 10 and 10 <= vc <= h - 10):
        return False, (0, 0, 0, 0)
    d_rend = float(depth_m_map[int(round(vc)), int(round(uc))])
    if np.isfinite(d_rend) and d_rend < (-pc[2]) - 0.14:
        return False, (0, 0, 0, 0)
    dx, dy, dz = half_extents_m
    us, vs = [], []
    for sx in (-dx, dx):
        for sy in (-dy, dy):
            for sz in (-dz, dz):
                p = cmat.T @ (center_world + np.array([sx, sy, sz]) - cpos)
                if p[2] < -0.1:
                    us.append(w / 2.0 + fx * (p[0] / -p[2]))
                    vs.append(h / 2.0 - fy * (p[1] / -p[2]))
    if not us:
        return False, (0, 0, 0, 0)
    x1, y1 = max(0, int(min(us))), max(0, int(min(vs)))
    x2, y2 = min(w - 1, int(max(us))), min(h - 1, int(max(vs)))
    if (x2 - x1) < 8 or (y2 - y1) < 8:
        return False, (0, 0, 0, 0)
    return True, (x1, y1, x2, y2)


def _iou(b1, b2) -> float:
    x1, y1 = max(b1[0], b2[0]), max(b1[1], b2[1])
    x2, y2 = min(b1[2], b2[2]), min(b1[3], b2[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    a1 = max(1.0, (b1[2] - b1[0]) * (b1[3] - b1[1]))
    a2 = max(1.0, (b2[2] - b2[0]) * (b2[3] - b2[1]))
    return inter / (a1 + a2 - inter + 1e-6)


def _err_stats(errs: List[float]) -> Dict[str, Any]:
    if not errs:
        return {"mean_cm": None, "median_cm": None, "p95_cm": None, "max_cm": None, "n": 0}
    a = np.asarray(errs, dtype=np.float64)
    return {
        "mean_cm": round(float(np.mean(a)), 2),
        "median_cm": round(float(np.median(a)), 2),
        "p95_cm": round(float(np.percentile(a, 95.0)), 2),
        "max_cm": round(float(np.max(a)), 2),
        "n": int(len(a)),
    }


def _add_depth_noise_and_holes(dm: np.ndarray, rng: np.random.Generator, sigma_m: float = 0.015, hole_prob: float = 0.10) -> np.ndarray:
    noisy = dm + rng.normal(0.0, sigma_m, size=dm.shape)
    holes = rng.random(dm.shape) < hole_prob
    noisy[holes] = np.nan
    return noisy


def eval_a5_real_orchard_fruit(det_real: PomegranateVisionDetector, det_sim: PomegranateVisionDetector) -> Dict[str, Any]:
    img_dir = Path("data/pomegranate_dataset/test/images")
    lbl_dir = Path("data/pomegranate_dataset/test/labels")
    imgs = sorted(img_dir.glob("*.jpg"))[:60]
    if not imgs:
        return {"note": "No real test images found; field accuracy unverified."}

    out = {}
    for name, det in [("real_only_phase4_v2", det_real), ("sim_only_seg", det_sim)]:
        tp = fp = fn = 0
        for p in imgs:
            bgr = cv2.imread(str(p))
            h, w = bgr.shape[:2]
            lbl = lbl_dir / f"{p.stem}.txt"
            gts = []
            if lbl.exists():
                for line in lbl.read_text(encoding="utf-8").splitlines():
                    parts = line.split()
                    if int(parts[0]) == 0:
                        cx, cy, bw, bh = [float(v) for v in parts[1:5]]
                        gts.append(((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h))
            res = det.analyze_crop_image(bgr)
            preds = [d for d in res.all_detections if d.class_name == "pomegranate_fruit"]
            matched = set()
            for pr in preds:
                best_j, best_i = -1, 0.0
                for j, g in enumerate(gts):
                    if j in matched:
                        continue
                    v = _iou(pr.bbox_xyxy, g)
                    if v > best_i:
                        best_i, best_j = v, j
                if best_i >= 0.40:
                    tp += 1
                    matched.add(best_j)
                else:
                    fp += 1
            fn += len(gts) - len(matched)
        out[name] = {
            "precision": round(tp / max(1, tp + fp), 4),
            "recall": round(tp / max(1, tp + fn), 4),
            "tp": tp, "fp": fp, "fn": fn,
        }
    out["note"] = "data/pomegranate_dataset/test has fruit boxes only; real-field trunk_base segmentation accuracy is unverified."
    return out


def eval_b11_method_comparison(det: PomegranateVisionDetector) -> Dict[str, Any]:
    box_errs, mask_errs, fused_errs = [], [], []
    base_hidden_count = 0
    for seed in (11, 12, 13):
        xml_path = f"output/debug_b11_s{seed}.xml"
        info = generate_orchard_xml(xml_path, seed=seed, n_rows=1, trees_per_row=8, camera_jitter=True)
        m = mujoco.MjModel.from_xml_path(xml_path)
        d = mujoco.MjData(m)
        r = mujoco.Renderer(m, 480, 640)
        cam_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "rover_orchard_cam")
        trees = [o for o in info["objects"] if o.kind == "pomegranate_tree"]

        for tr in trees:
            fuser = MultiFrameTrunkFuser()
            for off in (-0.25, -0.15, -0.05, 0.0):
                d.qpos[0] = tr.pos_m[0] + off
                d.qpos[1] = 0.0
                mujoco.mj_forward(m, d)
                r.disable_depth_rendering()
                r.update_scene(d, camera=cam_id)
                bgr = cv2.cvtColor(r.render(), cv2.COLOR_RGB2BGR)
                r.enable_depth_rendering()
                r.update_scene(d, camera=cam_id)
                dm = depth_buffer_to_meters(m, r.render())
                r.disable_depth_rendering()

                res = det.analyze_crop_image(bgr)
                tr_dets = [x for x in res.all_detections if x.class_name == "trunk_base"]
                if not tr_dets:
                    continue
                best_tr = max(tr_dets, key=lambda x: x.confidence)
                est_m = estimate_trunk_3d_from_mask(m, d, cam_id, dm, best_tr, all_trunk_dets=tr_dets)
                if est_m is not None:
                    if est_m.base_hidden:
                        base_hidden_count += 1
                    fuser.add(est_m.xyz_m)
                    if abs(off) < 1e-6:
                        mask_errs.append(float(np.linalg.norm(np.array(est_m.xyz_m[:2]) - np.array(tr.trunk_base_m[:2])) * 100.0))
                if abs(off) < 1e-6:
                    est_b = estimate_trunk_3d_box(m, d, cam_id, dm, best_tr)
                    if est_b is not None:
                        box_errs.append(float(np.linalg.norm(np.array(est_b[:2]) - np.array(tr.trunk_base_m[:2])) * 100.0))
            fused = fuser.fuse()
            if fused is not None:
                fused_errs.append(float(np.linalg.norm(np.array(fused[:2]) - np.array(tr.trunk_base_m[:2])) * 100.0))
        r.close()

    return {
        "old_box_method": _err_stats(box_errs),
        "mask_single_frame": _err_stats(mask_errs),
        "mask_multiframe_fusion": _err_stats(fused_errs),
        "base_hidden_detections": base_hidden_count,
    }


def eval_c13_single_row_stopping() -> Dict[str, Any]:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        cfg = SimConfig(weights_path=SIM_SEG_WEIGHTS, world_seed=55, n_rows=1, trees_per_row=20, confidence_threshold=0.70)
        eng = LiveOrchardSimEngine(config=cfg)
        eng.memory_store = CropMemoryStore(db_path=f"{tmp}/db.sqlite", json_dir=f"{tmp}/json")
        eng.crop_registry.memory = eng.memory_store
        eng.reset_simulation(keep_running=True, clear_memory=False)
        eng.mode = "AUTO"

        # Load GT tree positions from the generated XML for scoring ONLY
        info = generate_orchard_xml("output/c13_gt_ref_55.xml", seed=55, n_rows=1, trees_per_row=20)
        gt_trees = [o for o in info["objects"] if o.kind == "pomegranate_tree"]

        stop_errors_cm: List[float] = []
        stops_at_tree: List[str] = []
        det_at_stop = 0
        total_stops = 0
        prev_phase = eng.phase

        for _ in range(4500):
            with eng._lock:
                eng._render_one_frame_locked(step_physics=True)
                if prev_phase != "VERIFY" and eng.phase == "VERIFY":
                    total_stops += 1
                    rx = float(eng.data.qpos[0])
                    nearest = min(gt_trees, key=lambda t: abs(t.trunk_base_m[0] - rx))
                    stop_errors_cm.append(abs(rx - nearest.trunk_base_m[0]) * 100.0)
                    stops_at_tree.append(nearest.obj_id)
                    if eng._last_vision is not None and any(d.class_name == "trunk_base" for d in eng._last_vision.all_detections):
                        det_at_stop += 1
                prev_phase = eng.phase
                if eng.phase in ("FIELD COMPLETE", "STALL_FAULT", "INSTABILITY_FAULT"):
                    break

        double_stops = len(stops_at_tree) - len(set(stops_at_tree))
        missed_trees = len(gt_trees) - len(set(stops_at_tree))
        return {
            "phase": eng.phase,
            "gt_trees": len(gt_trees),
            "total_stops": total_stops,
            "det_at_stop": det_at_stop,
            "missed_trees": missed_trees,
            "double_stops": double_stops,
            "stop_error_cm": _err_stats(stop_errors_cm),
        }


def eval_d_100tree(det: PomegranateVisionDetector, seed: int, noisy_depth: bool, save_samples: bool = False) -> Dict[str, Any]:
    t_start = time.perf_counter()
    tracemalloc.start()
    rng = np.random.default_rng(seed + (1000 if noisy_depth else 0))

    xml_path = f"output/orchard_100tree_s{seed}.xml"
    info = generate_orchard_xml(
        xml_path, seed=seed, n_rows=5, trees_per_row=20,
        row_spacing_m=4.5, tree_spacing_m=3.0, row_y_start=0.85, jitter_m=0.14, camera_jitter=True,
    )
    m = mujoco.MjModel.from_xml_path(xml_path)
    d = mujoco.MjData(m)
    r = mujoco.Renderer(m, 480, 640)
    cam_left = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "rover_orchard_cam")
    cam_right = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "rover_orchard_cam_right")

    trees = [o for o in info["objects"] if o.kind == "pomegranate_tree"]
    frames_out = Path("output/phase2a_v2_eval_frames")
    frames_out.mkdir(parents=True, exist_ok=True)
    per_row: Dict[str, Any] = {}

    for r_idx in range(5):
        row_id = f"R{r_idx + 1:02d}"
        ry = 0.85 + r_idx * 4.5
        # Alternate viewing directions across rows: even rows forward (+x, left cam), odd rows reverse (-x, right cam)
        forward = (r_idx % 2 == 0)
        rover_y = ry - 0.85
        yaw = 0.0 if forward else np.pi
        cam_id = cam_left if forward else cam_right
        row_trees = [t for t in trees if t.row_id == row_id]

        fr_tp = fr_fp = fr_fn = 0
        tb_tp = tb_fp = tb_fn = 0
        wrong_tree = 0
        distractor_det = 0
        stop_trunk_found = 0
        errs_3d: List[float] = []

        for t_i, tr in enumerate(row_trees):
            fuser = MultiFrameTrunkFuser()
            stop_linked = None
            for off in (-0.20, -0.10, 0.0):
                rx = tr.pos_m[0] + (off if forward else -off)
                d.qpos[0] = rx
                d.qpos[1] = rover_y
                d.qpos[3:7] = [np.cos(yaw / 2.0), 0.0, 0.0, np.sin(yaw / 2.0)]
                mujoco.mj_forward(m, d)

                r.disable_depth_rendering()
                r.disable_segmentation_rendering()
                r.update_scene(d, camera=cam_id)
                bgr = cv2.cvtColor(r.render(), cv2.COLOR_RGB2BGR)

                r.enable_depth_rendering()
                r.update_scene(d, camera=cam_id)
                dm_clean = depth_buffer_to_meters(m, r.render())
                r.disable_depth_rendering()
                dm = _add_depth_noise_and_holes(dm_clean, rng) if noisy_depth else dm_clean

                res = det.analyze_crop_image(bgr)

                if abs(off) < 1e-6:
                    # Exact 3D->2D GT projection + clean depth occlusion check for scoring
                    gt_tb_boxes = []
                    gt_fr_boxes = []
                    for rtr in row_trees:
                        tb_c = np.array(rtr.trunk_base_m) + np.array([0.0, 0.0, 0.14])
                        ok_tb, b_tb = _project_box_occ(m, d, cam_id, tb_c, (0.09, 0.09, 0.22), dm_clean)
                        if ok_tb:
                            gt_tb_boxes.append((rtr.obj_id, b_tb))
                        for fp in rtr.fruit_positions_m:
                            ok_f, b_f = _project_box_occ(m, d, cam_id, np.array(fp), (0.055, 0.055, 0.055), dm_clean)
                            if ok_f:
                                gt_fr_boxes.append((rtr.obj_id, b_f))

                    for cls_name, gts in (("pomegranate_fruit", gt_fr_boxes), ("trunk_base", gt_tb_boxes)):
                        preds = [p for p in res.all_detections if p.class_name == cls_name]
                        matched = set()
                        tp_c = fp_c = 0
                        for pr in preds:
                            best_j, best_i = -1, 0.0
                            for j, (_oid, gb) in enumerate(gts):
                                if j in matched:
                                    continue
                                v = _iou(pr.bbox_xyxy, gb)
                                if v > best_i:
                                    best_i, best_j = v, j
                            if best_i >= 0.35:
                                tp_c += 1
                                matched.add(best_j)
                            else:
                                fp_c += 1
                        fn_c = len(gts) - len(matched)
                        if cls_name == "pomegranate_fruit":
                            fr_tp += tp_c; fr_fp += fp_c; fr_fn += fn_c
                        else:
                            tb_tp += tp_c; tb_fp += fp_c; tb_fn += fn_c

                # Braking mask + depth fusion
                tr_dets = [x for x in res.all_detections if x.class_name == "trunk_base"]
                for td in tr_dets:
                    est = estimate_trunk_3d_from_mask(m, d, cam_id, dm, td, all_trunk_dets=tr_dets)
                    if est is not None and not est.base_hidden:
                        fuser.add(est.xyz_m)

                if abs(off) < 1e-6:
                    stop_linked = link_fruit_and_trunk_to_same_tree(m, d, cam_id, dm, res.all_detections)
                    if save_samples and t_i == 0 and r_idx in (0, 1):
                        cv2.imwrite(str(frames_out / f"s{seed}_{row_id}_dir{'fwd' if forward else 'rev'}.jpg"), det.draw_detections(bgr, res))

            fused = fuser.fuse()
            if stop_linked is not None and fused is not None:
                stop_trunk_found += 1
                dist_to_target = float(np.linalg.norm(np.array(fused[:2]) - np.array(tr.trunk_base_m[:2])) * 100.0)
                if dist_to_target > 40.0:
                    wrong_tree += 1
                else:
                    errs_3d.append(dist_to_target)

        # Distractor-only check (opposite side of alley where bushes sit)
        opp_cam = cam_right if forward else cam_left
        for ni in range(3):
            d.qpos[0] = 3.0 + ni * 12.0
            d.qpos[1] = rover_y
            d.qpos[3:7] = [np.cos(yaw / 2.0), 0.0, 0.0, np.sin(yaw / 2.0)]
            mujoco.mj_forward(m, d)
            r.disable_depth_rendering()
            r.update_scene(d, camera=opp_cam)
            bgr_d = cv2.cvtColor(r.render(), cv2.COLOR_RGB2BGR)
            res_d = det.analyze_crop_image(bgr_d)
            distractor_det += sum(1 for x in res_d.all_detections if x.class_name in ("pomegranate_fruit", "trunk_base") and x.confidence >= 0.40)

        per_row[row_id] = {
            "direction": "forward(+x,left_cam)" if forward else "reverse(-x,right_cam)",
            "trees": len(row_trees),
            "stop_trunk_found": stop_trunk_found,
            "fruit": {"precision": round(fr_tp / max(1, fr_tp + fr_fp), 4), "recall": round(fr_tp / max(1, fr_tp + fr_fn), 4)},
            "trunk_base": {"precision": round(tb_tp / max(1, tb_tp + tb_fp), 4), "recall": round(tb_tp / max(1, tb_tp + tb_fn), 4)},
            "wrong_tree_matches": wrong_tree,
            "distractor_detections": distractor_det,
            "err_3d_cm": _err_stats(errs_3d),
        }

    r.close()
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    elapsed_s = round(time.perf_counter() - t_start, 2)
    return {
        "seed": seed,
        "noisy_depth": noisy_depth,
        "runtime_s": elapsed_s,
        "peak_memory_mb": round(peak_bytes / (1024 * 1024), 2),
        "per_row": per_row,
    }


def main():
    det_sim = PomegranateVisionDetector(weights_path=SIM_SEG_WEIGHTS, confidence_threshold=0.70, nms_conf=0.22, require_yolo=True)
    det_real = PomegranateVisionDetector(weights_path=REAL_WEIGHTS, confidence_threshold=0.70, nms_conf=0.22, require_yolo=True)

    print("Running A5 (real orchard test set comparison)...")
    a5 = eval_a5_real_orchard_fruit(det_real, det_sim)

    print("Running B11 (box vs mask vs multi-frame fusion on debug seeds 11..13)...")
    b11 = eval_b11_method_comparison(det_sim)

    print("Running C13 (single 20-tree row live stopping)...")
    c13 = eval_c13_single_row_stopping()

    print("Running D15-D17 (100-tree 5x20 seeds 101 & 102, clean & noisy depth)...")
    d_results = [
        eval_d_100tree(det_sim, seed=101, noisy_depth=False, save_samples=True),
        eval_d_100tree(det_sim, seed=101, noisy_depth=True, save_samples=False),
        eval_d_100tree(det_sim, seed=102, noisy_depth=False, save_samples=True),
        eval_d_100tree(det_sim, seed=102, noisy_depth=True, save_samples=False),
    ]

    report = {"A5_real_vs_sim": a5, "B11_3d_methods": b11, "C13_single_row_stop": c13, "D_100tree": d_results}
    Path("output/phase2a_v2_eval_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
