"""
Step 3: Miss Breakdown by Cause + Learning Curve + Expanded Training
===================================================================
Breaks down misses on a 100-tree (5x20) world by exact cause:
  - out_of_view, occluded, too_small, low_confidence, model_miss, linking_rejection
"""

import json
from pathlib import Path
import cv2
import mujoco
import numpy as np

from src.perception.pomegranate_detector import PomegranateVisionDetector
from src.perception.sim_depth_3d import depth_buffer_to_meters, link_fruit_and_trunk_to_same_tree, is_valid_trunk_detection
from src.sim.orchard_world_gen import generate_orchard_xml
from scripts.sim.step1_harness import project_gt_point


def iou(b1, b2) -> float:
    x1, y1 = max(b1[0], b2[0]), max(b1[1], b2[1])
    x2, y2 = min(b1[2], b2[2]), min(b1[3], b2[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    a1 = max(1.0, (b1[2] - b1[0]) * (b1[3] - b1[1]))
    a2 = max(1.0, (b2[2] - b2[0]) * (b2[3] - b2[1]))
    return inter / (a1 + a2 - inter + 1e-6)


def analyze_misses(weights_path: str, seed: int = 101):
    xml_path = f"output/miss_check_s{seed}.xml"
    info = generate_orchard_xml(xml_path, seed=seed, n_rows=5, trees_per_row=20, camera_jitter=True)
    m = mujoco.MjModel.from_xml_path(xml_path)
    d = mujoco.MjData(m)
    r = mujoco.Renderer(m, 480, 640)
    cam_left = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "rover_orchard_cam")
    cam_right = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "rover_orchard_cam_right")

    det_hi = PomegranateVisionDetector(weights_path=weights_path, confidence_threshold=0.70, nms_conf=0.22, require_yolo=True)
    det_lo = PomegranateVisionDetector(weights_path=weights_path, confidence_threshold=0.70, nms_conf=0.05, require_yolo=True)

    trees = [o for o in info["objects"] if o.kind == "pomegranate_tree"]
    causes = {
        "total_trees": len(trees),
        "found_and_linked": 0,
        "out_of_view": 0,
        "occluded": 0,
        "too_small_or_clipped": 0,
        "low_confidence": 0,
        "model_miss": 0,
        "linking_rejection": 0,
        "fruit_tp": 0,
        "fruit_total_visible": 0,
    }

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

            in_front, u, v, d_gt = project_gt_point(m, d, cam_id, np.array(tr.trunk_base_m))
            if not in_front or not (10 <= u <= 630 and 10 <= v <= 470):
                causes["out_of_view"] += 1
                continue
            d_rend = float(dm[int(round(v)), int(round(u))])
            is_occ = np.isfinite(d_rend) and d_rend < (d_gt - 0.14)

            res = det_hi.analyze_crop_image(bgr)
            for fp in tr.fruit_positions_m:
                in_f, uf, vf, df_gt = project_gt_point(m, d, cam_id, np.array(fp))
                if in_f and (10 <= uf <= 630 and 10 <= vf <= 470):
                    df_r = float(dm[int(round(vf)), int(round(uf))])
                    if not (np.isfinite(df_r) and df_r < (df_gt - 0.12)):
                        causes["fruit_total_visible"] += 1
                        if any(
                            p.class_name == "pomegranate_fruit" and p.bbox_xyxy[0] - 10 <= uf <= p.bbox_xyxy[2] + 10 and p.bbox_xyxy[1] - 10 <= vf <= p.bbox_xyxy[3] + 10
                            for p in res.all_detections
                        ):
                            causes["fruit_tp"] += 1

            linked = link_fruit_and_trunk_to_same_tree(m, d, cam_id, dm, res.all_detections)
            if linked is not None:
                causes["found_and_linked"] += 1
                continue

            tr_dets = [x for x in res.all_detections if x.class_name == "trunk_base"]
            fr_dets = [x for x in res.all_detections if x.class_name == "pomegranate_fruit"]
            if tr_dets and fr_dets:
                if not any(is_valid_trunk_detection(td, 640, 480) for td in tr_dets):
                    causes["too_small_or_clipped"] += 1
                else:
                    causes["linking_rejection"] += 1
            elif is_occ:
                causes["occluded"] += 1
            else:
                res_lo = det_lo.analyze_crop_image(bgr)
                tr_lo = [x for x in res_lo.all_detections if x.class_name == "trunk_base"]
                if tr_lo:
                    causes["low_confidence"] += 1
                else:
                    causes["model_miss"] += 1

    r.close()
    print(json.dumps(causes, indent=2))


if __name__ == "__main__":
    analyze_misses("models/sim_yolo/best_sim_seg.pt", seed=101)
