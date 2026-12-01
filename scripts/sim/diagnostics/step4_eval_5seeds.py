"""
Step 4: Frozen Evaluation on 5 New Untouched 100-Tree Seeds (201..205)
======================================================================
- Runs clean AND noisy+holes depth on the EXACT SAME seeds and viewpoints.
- Uses Step 1's mj_resetData + GT in-frame assertion on every viewpoint.
- Reports per-seed and aggregate over all 500 trees:
    stop-level success, matched count, 3D error (mean/median/p95/max),
    base_hidden count, wrong-tree targets, distractor targets.
- Reports live 20-tree stop error against ArmKinematics reachable range.
"""

import json
import time
import tracemalloc
from pathlib import Path
from typing import Dict, List, Any
import cv2
import mujoco
import numpy as np

from src.control.kinematics import ArmKinematics
from src.perception.pomegranate_detector import PomegranateVisionDetector
from src.perception.sim_depth_3d import (
    depth_buffer_to_meters,
    estimate_trunk_3d_from_mask,
    MultiFrameTrunkFuser,
    link_fruit_and_trunk_to_same_tree,
)
from src.sim.orchard_world_gen import generate_orchard_xml
from scripts.sim.diagnostics.step1_harness import project_gt_point
from scripts.sim.diagnostics.eval_phase2a_v2 import _err_stats, _add_depth_noise_and_holes, eval_c13_single_row_stopping


UNTOUCHED_SEEDS = [201, 202, 203, 204, 205]
SIM_SEG_WEIGHTS = "models/sim_yolo/best_sim_seg.pt"


def eval_100tree_seed_both_depths(
    det: PomegranateVisionDetector,
    seed: int,
    save_frames: bool = False,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    tracemalloc.start()
    rng = np.random.default_rng(seed + 5000)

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

    frames_dir = Path("output/phase2a_v3_eval_frames")
    frames_dir.mkdir(parents=True, exist_ok=True)

    res_by_mode: Dict[str, Dict[str, Any]] = {}
    for mode in ("clean", "noisy"):
        res_by_mode[mode] = {
            "stop_success": 0,
            "matched_count": 0,
            "base_hidden_count": 0,
            "wrong_tree_targets": 0,
            "distractor_targets": 0,
            "errs_3d": [],
        }

    for r_idx in range(5):
        row_id = f"R{r_idx + 1:02d}"
        ry = 0.85 + r_idx * 4.5
        forward = (r_idx % 2 == 0)
        rover_y = ry - 0.85
        yaw = 0.0 if forward else np.pi
        cam_id = cam_left if forward else cam_right
        row_trees = [t for t in trees if t.row_id == row_id]

        for t_i, tr in enumerate(row_trees):
            fuser_clean = MultiFrameTrunkFuser()
            fuser_noisy = MultiFrameTrunkFuser()
            stop_linked_clean = None
            stop_linked_noisy = None

            for off in (-0.20, -0.10, 0.0):
                rx = tr.pos_m[0] + (off if forward else -off)
                mujoco.mj_resetData(m, d)
                d.qpos[0] = rx
                d.qpos[1] = rover_y
                d.qpos[3:7] = [np.cos(yaw / 2.0), 0.0, 0.0, np.sin(yaw / 2.0)]
                mujoco.mj_forward(m, d)

                if abs(off) < 1e-6:
                    in_front, u_gt, v_gt, _ = project_gt_point(m, d, cam_id, np.array(tr.trunk_base_m))
                    if not in_front or not (10 <= u_gt <= 630 and 10 <= v_gt <= 470):
                        r.close()
                        raise AssertionError(f"Bad viewpoint s{seed} {row_id} {tr.obj_id}: uv=({u_gt:.1f},{v_gt:.1f})")

                r.disable_depth_rendering()
                r.update_scene(d, camera=cam_id)
                bgr = cv2.cvtColor(r.render(), cv2.COLOR_RGB2BGR)

                r.enable_depth_rendering()
                r.update_scene(d, camera=cam_id)
                dm_clean = depth_buffer_to_meters(m, r.render())
                r.disable_depth_rendering()
                dm_noisy = _add_depth_noise_and_holes(dm_clean, rng)

                det_res = det.analyze_crop_image(bgr)
                tr_dets = [x for x in det_res.all_detections if x.class_name == "trunk_base"]

                for td in tr_dets:
                    ec = estimate_trunk_3d_from_mask(m, d, cam_id, dm_clean, td, all_trunk_dets=tr_dets)
                    if ec is not None:
                        if ec.base_hidden:
                            res_by_mode["clean"]["base_hidden_count"] += 1
                        else:
                            fuser_clean.add(ec.xyz_m)
                    en = estimate_trunk_3d_from_mask(m, d, cam_id, dm_noisy, td, all_trunk_dets=tr_dets)
                    if en is not None:
                        if en.base_hidden:
                            res_by_mode["noisy"]["base_hidden_count"] += 1
                        else:
                            fuser_noisy.add(en.xyz_m)

                if abs(off) < 1e-6:
                    stop_linked_clean = link_fruit_and_trunk_to_same_tree(m, d, cam_id, dm_clean, det_res.all_detections)
                    stop_linked_noisy = link_fruit_and_trunk_to_same_tree(m, d, cam_id, dm_noisy, det_res.all_detections)
                    if save_frames and r_idx in (0, 1) and t_i == 0:
                        cv2.imwrite(
                            str(frames_dir / f"s{seed}_{row_id}_{'fwd' if forward else 'rev'}.jpg"),
                            det.draw_detections(bgr, det_res),
                        )

            for mode, linked, fuser in (
                ("clean", stop_linked_clean, fuser_clean),
                ("noisy", stop_linked_noisy, fuser_noisy),
            ):
                fused = fuser.fuse()
                if linked is not None and fused is not None:
                    res_by_mode[mode]["stop_success"] += 1
                    err_cm = float(np.linalg.norm(np.array(fused[:2]) - np.array(tr.trunk_base_m[:2])) * 100.0)
                    if err_cm > 40.0:
                        res_by_mode[mode]["wrong_tree_targets"] += 1
                    else:
                        res_by_mode[mode]["matched_count"] += 1
                        res_by_mode[mode]["errs_3d"].append(err_cm)

        # Distractor-only views (opposite side of alley)
        opp_cam = cam_right if forward else cam_left
        for ni in range(3):
            mujoco.mj_resetData(m, d)
            d.qpos[0] = 3.0 + ni * 12.0
            d.qpos[1] = rover_y
            d.qpos[3:7] = [np.cos(yaw / 2.0), 0.0, 0.0, np.sin(yaw / 2.0)]
            mujoco.mj_forward(m, d)
            r.disable_depth_rendering()
            r.update_scene(d, camera=opp_cam)
            bgr_d = cv2.cvtColor(r.render(), cv2.COLOR_RGB2BGR)
            r.enable_depth_rendering()
            r.update_scene(d, camera=opp_cam)
            dm_d = depth_buffer_to_meters(m, r.render())
            r.disable_depth_rendering()
            det_d = det.analyze_crop_image(bgr_d)
            if det_d.is_pomegranate and link_fruit_and_trunk_to_same_tree(m, d, opp_cam, dm_d, det_d.all_detections) is not None:
                res_by_mode["clean"]["distractor_targets"] += 1
                res_by_mode["noisy"]["distractor_targets"] += 1

    r.close()
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    out = {"seed": seed, "runtime_s": round(time.perf_counter() - t0, 2), "peak_memory_mb": round(peak_bytes / (1024 * 1024), 2)}
    for mode in ("clean", "noisy"):
        st = res_by_mode[mode]
        out[mode] = {
            "stop_level_success": st["stop_success"],
            "matched_count": st["matched_count"],
            "base_hidden_count": st["base_hidden_count"],
            "wrong_tree_targets": st["wrong_tree_targets"],
            "distractor_targets": st["distractor_targets"],
            "err_3d_cm": _err_stats(st["errs_3d"]),
            "_raw_errs": st["errs_3d"],
        }
    return out


def main():
    det = PomegranateVisionDetector(weights_path=SIM_SEG_WEIGHTS, confidence_threshold=0.70, nms_conf=0.22, require_yolo=True)
    seed_reports = []
    agg = {
        "clean": {"stop_success": 0, "matched": 0, "base_hidden": 0, "wrong": 0, "distractor": 0, "errs": []},
        "noisy": {"stop_success": 0, "matched": 0, "base_hidden": 0, "wrong": 0, "distractor": 0, "errs": []},
    }
    for s in UNTOUCHED_SEEDS:
        rep = eval_100tree_seed_both_depths(det, s, save_frames=(s == UNTOUCHED_SEEDS[0]))
        seed_reports.append(rep)
        for mode in ("clean", "noisy"):
            agg[mode]["stop_success"] += rep[mode]["stop_level_success"]
            agg[mode]["matched"] += rep[mode]["matched_count"]
            agg[mode]["base_hidden"] += rep[mode]["base_hidden_count"]
            agg[mode]["wrong"] += rep[mode]["wrong_tree_targets"]
            agg[mode]["distractor"] += rep[mode]["distractor_targets"]
            agg[mode]["errs"].extend(rep[mode].pop("_raw_errs", []))

    # Live 20-tree stop error vs arm reachable range
    c13 = eval_c13_single_row_stopping()
    kin = ArmKinematics()
    arm_reach_m = kin.a2 + kin.a3 + kin.d5  # 0.91 m
    # Tree row at y=0.85, arm base at (0.15, 0.0, 0.35), max radial reach ~0.91 m
    # Lateral distance ~0.85 m -> max longitudinal stop tolerance ~sqrt(0.91^2 - 0.85^2) ≈ 0.32 m (32 cm)
    max_long_reach_cm = round(float(np.sqrt(max(0.0, arm_reach_m**2 - 0.85**2)) * 100.0), 1)

    report = {
        "seeds": seed_reports,
        "aggregate_500_trees": {
            "clean": {
                **{k: v for k, v in agg["clean"].items() if k != "errs"},
                "err_3d_cm": _err_stats(agg["clean"]["errs"]),
            },
            "noisy": {
                **{k: v for k, v in agg["noisy"].items() if k != "errs"},
                "err_3d_cm": _err_stats(agg["noisy"]["errs"]),
            },
        },
        "live_20tree_stop": c13,
        "arm_reachable_longitudinal_cm": max_long_reach_cm,
    }
    Path("output/phase2a_v3_5seed_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
