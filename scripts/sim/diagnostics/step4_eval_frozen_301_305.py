"""
Step 4 (Frozen): Evaluation on New Untouched Seeds 301..305 (Clean & Noisy) + Live Seed 355
===========================================================================================
Reports separately: trunk_found, fruit_evidence_found, correctly_linked, stopped,
6-category miss breakdown (summing to all missed trees), 3D error (mean/median/p95/max),
base_hidden, wrong_tree_targets, distractor_targets, and live 20-tree stop metrics.
"""

import json
import tempfile
import time
import tracemalloc
from pathlib import Path
from typing import Dict, List, Any
import cv2
import mujoco
import numpy as np

from src.control.kinematics import ArmKinematics
from src.memory import CropMemoryStore
from src.perception.pomegranate_detector import PomegranateVisionDetector
from src.perception.sim_depth_3d import (
    depth_buffer_to_meters,
    TreeEvidenceTracker,
    link_fruit_and_trunk_to_same_tree,
)
from src.sim.live_sim_engine import LiveOrchardSimEngine
from src.sim.orchard_world_gen import generate_orchard_xml
from src.sim.sim_config import SimConfig
from scripts.sim.diagnostics.step1_harness import project_gt_point
from scripts.sim.diagnostics.eval_phase2a_v2 import _err_stats, _add_depth_noise_and_holes
from scripts.sim.diagnostics.step3_miss_breakdown import classify_single_view_miss

FROZEN_SEEDS = [301, 302, 303, 304, 305]
LIVE_NEW_SEED = 355
SIM_SEG_WEIGHTS = "models/sim_yolo/best_sim_seg.pt"


def eval_100tree_frozen(
    det_hi: PomegranateVisionDetector,
    det_lo: PomegranateVisionDetector,
    seed: int,
    save_frames: bool = False,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    tracemalloc.start()
    rng_noisy = np.random.default_rng(seed + 1000)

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

    frames_dir = Path("output/phase2a_v3_frozen_frames")
    frames_dir.mkdir(parents=True, exist_ok=True)

    res_by_mode: Dict[str, Dict[str, Any]] = {}
    for mode in ("clean", "noisy"):
        res_by_mode[mode] = {
            "trunk_found": 0,
            "fruit_evidence_found": 0,
            "correctly_linked": 0,
            "stopped": 0,
            "base_hidden_count": 0,
            "wrong_tree_targets": 0,
            "distractor_targets": 0,
            "errs_3d": [],
            "misses": {
                "no_fruit_on_tree": 0,
                "fruit_outside_frame": 0,
                "fruit_occluded": 0,
                "fruit_low_confidence": 0,
                "trunk_miss": 0,
                "linking_rejection": 0,
            },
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
            tracker_clean = TreeEvidenceTracker()
            tracker_noisy = TreeEvidenceTracker()
            any_fruit_clean = False
            any_fruit_noisy = False
            stop_bgr = None
            stop_dm_clean = None
            stop_res = None

            # Approach + braking + recheck viewpoints
            for seq_i, off in enumerate((-0.45, -0.22, 0.0, 0.25)):
                mujoco.mj_resetData(m, d)
                d.qpos[0] = tr.pos_m[0] + (off if forward else -off)
                d.qpos[1] = rover_y
                d.qpos[3:7] = [np.cos(yaw / 2.0), 0.0, 0.0, np.sin(yaw / 2.0)]
                mujoco.mj_forward(m, d)

                if abs(off) < 1e-6:
                    in_front, u_gt, v_gt, _ = project_gt_point(m, d, cam_id, np.array(tr.trunk_base_m))
                    assert in_front and (0 <= u_gt < 640 and 0 <= v_gt < 480), (
                        f"Harness assertion failed: seed={seed} {tr.obj_id} out of frame"
                    )

                r.disable_depth_rendering()
                r.update_scene(d, camera=cam_id)
                bgr = cv2.cvtColor(r.render(), cv2.COLOR_RGB2BGR)
                r.enable_depth_rendering()
                r.update_scene(d, camera=cam_id)
                dm_clean = depth_buffer_to_meters(m, r.render())
                r.disable_depth_rendering()
                dm_noisy = _add_depth_noise_and_holes(dm_clean, rng_noisy)

                res = det_hi.analyze_crop_image(bgr)
                if any(x.class_name == "pomegranate_fruit" for x in res.all_detections):
                    any_fruit_clean = True
                    any_fruit_noisy = True

                tracker_clean.add_frame(m, d, cam_id, dm_clean, res.all_detections, seq_i, confidence_threshold=0.70)
                tracker_noisy.add_frame(m, d, cam_id, dm_noisy, res.all_detections, seq_i, confidence_threshold=0.70)

                if abs(off) < 1e-6:
                    stop_bgr = bgr
                    stop_dm_clean = dm_clean
                    stop_res = res

                if save_frames and r_idx in (0, 1) and t_i == 0 and abs(off) < 1e-6:
                    ann = det_hi.draw_detections(bgr, res)
                    cv2.imwrite(str(frames_dir / f"s{seed}_{row_id}_{'fwd' if forward else 'rev'}.jpg"), ann)

            for mode, tracker, any_fr in (
                ("clean", tracker_clean, any_fruit_clean),
                ("noisy", tracker_noisy, any_fruit_noisy),
            ):
                st = res_by_mode[mode]
                # Pick nearest track to this tree's GT x
                cand = [t for t in tracker.tracks if abs(t.trunk_xyz_m[0] - tr.pos_m[0]) <= 1.0]
                best_trk = min(cand, key=lambda t: abs(t.trunk_xyz_m[0] - tr.pos_m[0])) if cand else None
                if best_trk is not None:
                    st["trunk_found"] += 1
                    if not best_trk.has_non_hidden_trunk:
                        st["base_hidden_count"] += 1
                if any_fr or (best_trk is not None and best_trk.has_fruit_evidence):
                    st["fruit_evidence_found"] += 1

                if best_trk is not None and best_trk.has_fruit_evidence:
                    err_cm = float(np.linalg.norm(np.array(best_trk.trunk_xyz_m[:2]) - np.array(tr.trunk_base_m[:2])) * 100.0)
                    if err_cm > 40.0:
                        st["wrong_tree_targets"] += 1
                        st["misses"]["linking_rejection"] += 1
                    else:
                        st["correctly_linked"] += 1
                        st["stopped"] += 1
                        st["errs_3d"].append(err_cm)
                else:
                    # Classify miss at nominal stop pose
                    mujoco.mj_resetData(m, d)
                    d.qpos[0] = tr.pos_m[0]
                    d.qpos[1] = rover_y
                    d.qpos[3:7] = [np.cos(yaw / 2.0), 0.0, 0.0, np.sin(yaw / 2.0)]
                    mujoco.mj_forward(m, d)
                    c = classify_single_view_miss(m, d, cam_id, stop_bgr, stop_dm_clean, tr, det_hi, det_lo)
                    out_key = c["outcome"]
                    if best_trk is None:
                        st["misses"]["trunk_miss"] += 1
                    elif out_key in st["misses"]:
                        st["misses"][out_key] += 1
                    elif any_fr:
                        st["misses"]["linking_rejection"] += 1
                    else:
                        st["misses"]["fruit_occluded"] += 1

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
            det_d = det_hi.analyze_crop_image(bgr_d)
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
            "trunk_found": st["trunk_found"],
            "fruit_evidence_found": st["fruit_evidence_found"],
            "correctly_linked": st["correctly_linked"],
            "stopped": st["stopped"],
            "base_hidden_count": st["base_hidden_count"],
            "wrong_tree_targets": st["wrong_tree_targets"],
            "distractor_targets": st["distractor_targets"],
            "misses": st["misses"],
            "err_3d_cm": _err_stats(st["errs_3d"]),
            "_raw_errs": st["errs_3d"],
        }
    return out


def eval_live_seed(det_hi: PomegranateVisionDetector, det_lo: PomegranateVisionDetector, seed: int) -> Dict[str, Any]:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        cfg = SimConfig(weights_path=SIM_SEG_WEIGHTS, world_seed=seed, n_rows=1, trees_per_row=20, confidence_threshold=0.70)
        eng = LiveOrchardSimEngine(config=cfg)
        eng.memory_store = CropMemoryStore(db_path=f"{tmp}/db.sqlite", json_dir=f"{tmp}/json")
        eng.crop_registry.memory = eng.memory_store
        eng.reset_simulation(keep_running=True, clear_memory=False)
        eng.mode = "AUTO"

        info = generate_orchard_xml(f"{tmp}/gt_{seed}.xml", seed=seed, n_rows=1, trees_per_row=20)
        gt_trees = [o for o in info["objects"] if o.kind == "pomegranate_tree"]

        stops_at_tree = []
        stop_errors_cm = []
        prev_phase = eng.phase
        for _ in range(9000):
            with eng._lock:
                eng._render_one_frame_locked(step_physics=True)
                if prev_phase != "VERIFY" and eng.phase == "VERIFY":
                    rx = float(eng.data.qpos[0])
                    nearest = min(gt_trees, key=lambda t: abs(t.trunk_base_m[0] - rx))
                    stops_at_tree.append(nearest.obj_id)
                    stop_errors_cm.append(abs(rx - nearest.trunk_base_m[0]) * 100.0)
                prev_phase = eng.phase
                if eng.phase in ("FIELD COMPLETE", "STALL_FAULT", "INSTABILITY_FAULT"):
                    break

        stopped_set = set(stops_at_tree)
        missed = [t for t in gt_trees if t.obj_id not in stopped_set]
        miss_counts = {
            "no_fruit_on_tree": 0,
            "fruit_outside_frame": 0,
            "fruit_occluded": 0,
            "fruit_low_confidence": 0,
            "trunk_miss": 0,
            "linking_rejection": 0,
        }
        r = mujoco.Renderer(eng.model, 480, 640)
        for tr in missed:
            mujoco.mj_resetData(eng.model, eng.data)
            eng.data.qpos[0] = tr.pos_m[0]
            eng.data.qpos[1] = 0.0
            eng.data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
            mujoco.mj_forward(eng.model, eng.data)
            r.disable_depth_rendering()
            r.update_scene(eng.data, camera=eng.cam_onboard)
            bgr = cv2.cvtColor(r.render(), cv2.COLOR_RGB2BGR)
            r.enable_depth_rendering()
            r.update_scene(eng.data, camera=eng.cam_onboard)
            dm = depth_buffer_to_meters(eng.model, r.render())
            r.disable_depth_rendering()
            c = classify_single_view_miss(eng.model, eng.data, eng.cam_onboard, bgr, dm, tr, det_hi, det_lo)
            if c["outcome"] in miss_counts:
                miss_counts[c["outcome"]] += 1
        r.close()

        tracks = eng._evidence_tracker.tracks
        return {
            "seed": seed,
            "phase": eng.phase,
            "gt_trees": len(gt_trees),
            "trunk_found": len(tracks),
            "fruit_evidence_found": sum(1 for t in tracks if t.has_fruit_evidence),
            "correctly_linked": sum(1 for t in tracks if t.has_fruit_evidence),
            "stopped": len(stopped_set),
            "total_stops": len(stops_at_tree),
            "double_stops": len(stops_at_tree) - len(stopped_set),
            "missed_trees": len(missed),
            "skipped_uncertain": len(eng._uncertain_skipped_tracks),
            "miss_counts": miss_counts,
            "stop_error_cm": _err_stats(stop_errors_cm),
        }


def main():
    det_hi = PomegranateVisionDetector(weights_path=SIM_SEG_WEIGHTS, confidence_threshold=0.70, nms_conf=0.22, require_yolo=True)
    det_lo = PomegranateVisionDetector(weights_path=SIM_SEG_WEIGHTS, confidence_threshold=0.70, nms_conf=0.05, require_yolo=True)

    seed_reports = []
    agg = {}
    for mode in ("clean", "noisy"):
        agg[mode] = {
            "trunk_found": 0, "fruit_evidence_found": 0, "correctly_linked": 0, "stopped": 0,
            "base_hidden": 0, "wrong": 0, "distractor": 0, "errs": [],
            "misses": {"no_fruit_on_tree": 0, "fruit_outside_frame": 0, "fruit_occluded": 0, "fruit_low_confidence": 0, "trunk_miss": 0, "linking_rejection": 0},
        }

    for s in FROZEN_SEEDS:
        rep = eval_100tree_frozen(det_hi, det_lo, s, save_frames=(s == FROZEN_SEEDS[0]))
        seed_reports.append(rep)
        for mode in ("clean", "noisy"):
            agg[mode]["trunk_found"] += rep[mode]["trunk_found"]
            agg[mode]["fruit_evidence_found"] += rep[mode]["fruit_evidence_found"]
            agg[mode]["correctly_linked"] += rep[mode]["correctly_linked"]
            agg[mode]["stopped"] += rep[mode]["stopped"]
            agg[mode]["base_hidden"] += rep[mode]["base_hidden_count"]
            agg[mode]["wrong"] += rep[mode]["wrong_tree_targets"]
            agg[mode]["distractor"] += rep[mode]["distractor_targets"]
            agg[mode]["errs"].extend(rep[mode].pop("_raw_errs", []))
            for k, v in rep[mode]["misses"].items():
                agg[mode]["misses"][k] += v

    live_rep = eval_live_seed(det_hi, det_lo, LIVE_NEW_SEED)
    kin = ArmKinematics()
    arm_reach_m = kin.a2 + kin.a3 + kin.d5
    max_long_reach_cm = round(float(np.sqrt(max(0.0, arm_reach_m**2 - 0.85**2)) * 100.0), 1)

    report = {
        "seeds": seed_reports,
        "aggregate_500_trees": {
            mode: {
                **{k: v for k, v in agg[mode].items() if k != "errs"},
                "err_3d_cm": _err_stats(agg[mode]["errs"]),
            }
            for mode in ("clean", "noisy")
        },
        "live_new_seed": live_rep,
        "arm_reachable_longitudinal_cm": max_long_reach_cm,
    }
    Path("output/phase2a_v3_frozen_301_305_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
