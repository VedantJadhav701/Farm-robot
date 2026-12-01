"""
Step 3 (Revised): Exact 6-Category Miss Breakdown on Seeds 201..205
===================================================================
Separates misses into mutually exclusive categories that sum to total_trees:
  - no_fruit_on_tree
  - fruit_outside_frame
  - fruit_occluded
  - fruit_low_confidence
  - trunk_miss
  - linking_rejection
Plus separate counts: trunk_found, fruit_evidence_found, correctly_linked.
"""

import json
from pathlib import Path
import cv2
import mujoco
import numpy as np

from src.perception.pomegranate_detector import PomegranateVisionDetector
from src.perception.sim_depth_3d import (
    depth_buffer_to_meters,
    link_fruit_and_trunk_to_same_tree,
    is_valid_trunk_detection,
)
from src.sim.orchard_world_gen import generate_orchard_xml
from scripts.sim.diagnostics.step1_harness import project_gt_point


def classify_single_view_miss(
    m: mujoco.MjModel,
    d: mujoco.MjData,
    cam_id: int,
    bgr: np.ndarray,
    dm: np.ndarray,
    tr,
    det_hi: PomegranateVisionDetector,
    det_lo: PomegranateVisionDetector,
) -> dict:
    res = det_hi.analyze_crop_image(bgr)
    tr_dets = [x for x in res.all_detections if x.class_name == "trunk_base" and is_valid_trunk_detection(x, 640, 480)]
    fr_dets = [x for x in res.all_detections if x.class_name == "pomegranate_fruit"]

    linked = link_fruit_and_trunk_to_same_tree(m, d, cam_id, dm, res.all_detections)
    if linked is not None:
        return {"outcome": "found_and_linked", "trunk_found": True, "fruit_found": True}

    if not tr_dets:
        return {"outcome": "trunk_miss", "trunk_found": False, "fruit_found": bool(fr_dets)}

    # Trunk was found; why did fruit/linking fail?
    if tr_dets and fr_dets:
        return {"outcome": "linking_rejection", "trunk_found": True, "fruit_found": True}

    # No fruit detected at conf>=0.70 (nms_conf=0.22)
    if not tr.fruit_positions_m:
        return {"outcome": "no_fruit_on_tree", "trunk_found": True, "fruit_found": False}

    any_in_frame = False
    any_unoccluded = False
    for fp in tr.fruit_positions_m:
        in_f, uf, vf, df_gt = project_gt_point(m, d, cam_id, np.array(fp))
        if in_f and (4 <= uf <= 636 and 4 <= vf <= 476):
            any_in_frame = True
            df_r = float(dm[int(round(vf)), int(round(uf))])
            if not (np.isfinite(df_r) and df_r < (df_gt - 0.10)):
                any_unoccluded = True

    if not any_in_frame:
        return {"outcome": "fruit_outside_frame", "trunk_found": True, "fruit_found": False}
    if not any_unoccluded:
        return {"outcome": "fruit_occluded", "trunk_found": True, "fruit_found": False}
    return {"outcome": "fruit_low_confidence", "trunk_found": True, "fruit_found": False}


def analyze_misses(weights_path: str, seeds=(201, 202, 203, 204, 205)) -> dict:
    det_hi = PomegranateVisionDetector(weights_path=weights_path, confidence_threshold=0.70, nms_conf=0.22, require_yolo=True)
    det_lo = PomegranateVisionDetector(weights_path=weights_path, confidence_threshold=0.70, nms_conf=0.05, require_yolo=True)

    agg = {
        "total_trees": 0,
        "found_and_linked": 0,
        "no_fruit_on_tree": 0,
        "fruit_outside_frame": 0,
        "fruit_occluded": 0,
        "fruit_low_confidence": 0,
        "trunk_miss": 0,
        "linking_rejection": 0,
        "trunk_found": 0,
        "fruit_evidence_found": 0,
        "correctly_linked": 0,
    }

    for seed in seeds:
        xml_path = f"output/miss_check_s{seed}.xml"
        info = generate_orchard_xml(xml_path, seed=seed, n_rows=5, trees_per_row=20, camera_jitter=True)
        m = mujoco.MjModel.from_xml_path(xml_path)
        d = mujoco.MjData(m)
        r = mujoco.Renderer(m, 480, 640)
        cam_left = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "rover_orchard_cam")
        cam_right = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "rover_orchard_cam_right")
        trees = [o for o in info["objects"] if o.kind == "pomegranate_tree"]

        for r_idx in range(5):
            row_id = f"R{r_idx + 1:02d}"
            ry = 0.85 + r_idx * 4.5
            forward = (r_idx % 2 == 0)
            rover_y = ry - 0.85
            yaw = 0.0 if forward else np.pi
            cam_id = cam_left if forward else cam_right
            row_trees = [t for t in trees if t.row_id == row_id]

            for tr in row_trees:
                mujoco.mj_resetData(m, d)
                d.qpos[0] = tr.pos_m[0]
                d.qpos[1] = rover_y
                d.qpos[3:7] = [np.cos(yaw / 2.0), 0.0, 0.0, np.sin(yaw / 2.0)]
                mujoco.mj_forward(m, d)

                r.disable_depth_rendering()
                r.update_scene(d, camera=cam_id)
                bgr = cv2.cvtColor(r.render(), cv2.COLOR_RGB2BGR)
                r.enable_depth_rendering()
                r.update_scene(d, camera=cam_id)
                dm = depth_buffer_to_meters(m, r.render())
                r.disable_depth_rendering()

                c = classify_single_view_miss(m, d, cam_id, bgr, dm, tr, det_hi, det_lo)
                agg["total_trees"] += 1
                agg[c["outcome"]] += 1
                if c["trunk_found"]:
                    agg["trunk_found"] += 1
                if c["fruit_found"]:
                    agg["fruit_evidence_found"] += 1
                if c["outcome"] == "found_and_linked":
                    agg["correctly_linked"] += 1
        r.close()

    miss_sum = (
        agg["no_fruit_on_tree"]
        + agg["fruit_outside_frame"]
        + agg["fruit_occluded"]
        + agg["fruit_low_confidence"]
        + agg["trunk_miss"]
        + agg["linking_rejection"]
    )
    agg["miss_sum_check"] = miss_sum
    agg["total_check"] = agg["found_and_linked"] + miss_sum
    return agg


if __name__ == "__main__":
    res = analyze_misses("models/sim_yolo/best_sim_seg.pt", seeds=(201, 202, 203, 204, 205))
    print(json.dumps(res, indent=2))
