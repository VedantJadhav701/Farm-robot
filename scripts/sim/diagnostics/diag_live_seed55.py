"""
Step 1b: Run live seed=55 three times to explain 6 vs 5 live misses and classify
every missed tree into the 6 miss categories.
"""

import json
import tempfile
import cv2
import mujoco
import numpy as np

from src.memory import CropMemoryStore
from src.perception.pomegranate_detector import PomegranateVisionDetector
from src.perception.sim_depth_3d import depth_buffer_to_meters
from src.sim.live_sim_engine import LiveOrchardSimEngine
from src.sim.orchard_world_gen import generate_orchard_xml
from src.sim.sim_config import SimConfig
from scripts.sim.diagnostics.step3_miss_breakdown import classify_single_view_miss

SIM_SEG_WEIGHTS = "models/sim_yolo/best_sim_seg.pt"


def run_once(run_idx: int, det_hi: PomegranateVisionDetector, det_lo: PomegranateVisionDetector) -> dict:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        cfg = SimConfig(weights_path=SIM_SEG_WEIGHTS, world_seed=55, n_rows=1, trees_per_row=20, confidence_threshold=0.70)
        eng = LiveOrchardSimEngine(config=cfg)
        eng.memory_store = CropMemoryStore(db_path=f"{tmp}/db.sqlite", json_dir=f"{tmp}/json")
        eng.crop_registry.memory = eng.memory_store
        eng.reset_simulation(keep_running=True, clear_memory=False)
        eng.mode = "AUTO"

        info = generate_orchard_xml(f"{tmp}/gt_55.xml", seed=55, n_rows=1, trees_per_row=20)
        gt_trees = [o for o in info["objects"] if o.kind == "pomegranate_tree"]

        stops_at_tree = []
        prev_phase = eng.phase
        ticks = 0
        for ticks in range(1, 9001):
            with eng._lock:
                eng._render_one_frame_locked(step_physics=True)
                if prev_phase != "VERIFY" and eng.phase == "VERIFY":
                    rx = float(eng.data.qpos[0])
                    nearest = min(gt_trees, key=lambda t: abs(t.trunk_base_m[0] - rx))
                    stops_at_tree.append(nearest.obj_id)
                prev_phase = eng.phase
                if eng.phase in ("FIELD COMPLETE", "STALL_FAULT", "INSTABILITY_FAULT"):
                    break

        stopped_set = set(stops_at_tree)
        missed = [t for t in gt_trees if t.obj_id not in stopped_set]
        double_stops = len(stops_at_tree) - len(stopped_set)

        # Classify each missed tree at its nominal stop pose
        r = mujoco.Renderer(eng.model, 480, 640)
        cam_id = eng.cam_onboard
        miss_details = []
        miss_counts = {
            "no_fruit_on_tree": 0,
            "fruit_outside_frame": 0,
            "fruit_occluded": 0,
            "fruit_low_confidence": 0,
            "trunk_miss": 0,
            "linking_rejection": 0,
        }
        for tr in missed:
            mujoco.mj_resetData(eng.model, eng.data)
            eng.data.qpos[0] = tr.pos_m[0]
            eng.data.qpos[1] = 0.0
            eng.data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
            mujoco.mj_forward(eng.model, eng.data)
            r.disable_depth_rendering()
            r.update_scene(eng.data, camera=cam_id)
            bgr = cv2.cvtColor(r.render(), cv2.COLOR_RGB2BGR)
            r.enable_depth_rendering()
            r.update_scene(eng.data, camera=cam_id)
            dm = depth_buffer_to_meters(eng.model, r.render())
            r.disable_depth_rendering()
            c = classify_single_view_miss(eng.model, eng.data, cam_id, bgr, dm, tr, det_hi, det_lo)
            if c["outcome"] in miss_counts:
                miss_counts[c["outcome"]] += 1
            miss_details.append({"tree_id": tr.obj_id, "x_m": round(tr.pos_m[0], 3), "classification": c["outcome"]})
        r.close()

        return {
            "run": run_idx,
            "phase": eng.phase,
            "ticks": ticks,
            "total_stops": len(stops_at_tree),
            "unique_stops": len(stopped_set),
            "double_stops": double_stops,
            "missed_count": len(missed),
            "missed_ids": [t.obj_id for t in missed],
            "miss_counts": miss_counts,
            "miss_details": miss_details,
        }


if __name__ == "__main__":
    det_hi = PomegranateVisionDetector(weights_path=SIM_SEG_WEIGHTS, confidence_threshold=0.70, nms_conf=0.22, require_yolo=True)
    det_lo = PomegranateVisionDetector(weights_path=SIM_SEG_WEIGHTS, confidence_threshold=0.70, nms_conf=0.05, require_yolo=True)
    runs = []
    for i in range(1, 4):
        res = run_once(i, det_hi, det_lo)
        print(f"RUN {i}: {json.dumps(res)}", flush=True)
        runs.append(res)
    print("SUMMARY:", json.dumps(runs, indent=2), flush=True)
