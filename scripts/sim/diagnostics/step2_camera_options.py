"""
Step 2 (Requirement 4): Measure Camera Options on Debug Seeds 201..205
=====================================================================
Compares on the same 500 trees (seeds 201..205):
  A. Baseline: fovy=68, pitch=22 deg (single camera, single frame)
  B. Wider vertical view: fovy=84, pitch=22 deg
  C. Adjusted pitch: fovy=68, pitch=16 deg
  D. Dual camera: trunk cam (fovy=68, pitch=22) + upward canopy cam (fovy=68, pitch=4)
Each option is measured with:
  1) single stop frame (dx=0.0)
  2) multi-frame 3D evidence across approach (dx=-0.40, -0.20, 0.0)
Reports separately: trunk_found, fruit_evidence_found, correctly_linked, err_3d_cm p95, wrong_tree.
"""

import json
from pathlib import Path
import cv2
import mujoco
import numpy as np

from src.perception.pomegranate_detector import PomegranateVisionDetector
from src.perception.sim_depth_3d import (
    depth_buffer_to_meters,
    estimate_trunk_3d_from_mask,
    pixel_depth_to_world_xyz,
    is_valid_trunk_detection,
    MultiFrameTrunkFuser,
)
from src.sim.orchard_world_gen import generate_orchard_xml, _camera_xyaxes_looking_y
from scripts.sim.diagnostics.eval_phase2a_v2 import _err_stats

SIM_SEG_WEIGHTS = "models/sim_yolo/best_sim_seg.pt"


def _patch_xml_cameras(xml_text: str, fovy: int, pitch_deg: float, add_canopy_cam: bool = False) -> str:
    # Replace fovy="68" on rover_orchard_cam / rover_orchard_cam_right and update pitch
    lines = xml_text.splitlines()
    out = []
    l_axes = _camera_xyaxes_looking_y(sign_y=1.0, pitch_down_deg=pitch_deg)
    r_axes = _camera_xyaxes_looking_y(sign_y=-1.0, pitch_down_deg=pitch_deg)
    for ln in lines:
        if 'name="rover_orchard_cam"' in ln:
            # keep pos, replace fovy and xyaxes
            import re
            ln = re.sub(r'fovy="[^"]+"', f'fovy="{fovy}"', ln)
            ln = re.sub(r'xyaxes="[^"]+"', f'xyaxes="{l_axes}"', ln)
            out.append(ln)
            if add_canopy_cam:
                cl_up = _camera_xyaxes_looking_y(sign_y=1.0, pitch_down_deg=4.0)
                out.append(f'      <camera name="rover_canopy_cam_left" pos="0.000 0.140 0.720" fovy="68" xyaxes="{cl_up}"/>')
        elif 'name="rover_orchard_cam_right"' in ln:
            import re
            ln = re.sub(r'fovy="[^"]+"', f'fovy="{fovy}"', ln)
            ln = re.sub(r'xyaxes="[^"]+"', f'xyaxes="{r_axes}"', ln)
            out.append(ln)
            if add_canopy_cam:
                cr_up = _camera_xyaxes_looking_y(sign_y=-1.0, pitch_down_deg=4.0)
                out.append(f'      <camera name="rover_canopy_cam_right" pos="0.000 -0.140 0.720" fovy="68" xyaxes="{cr_up}"/>')
        else:
            out.append(ln)
    return "\n".join(out)


def eval_option(det: PomegranateVisionDetector, name: str, fovy: int, pitch_deg: float, add_canopy_cam: bool, offsets=(-0.40, -0.20, 0.0), seeds=(201, 202, 203, 204, 205)) -> dict:
    trunk_found_cnt = 0
    fruit_found_cnt = 0
    linked_cnt = 0
    wrong_tree = 0
    errs_cm = []
    total_trees = 0

    for seed in seeds:
        xml_path = f"output/opt_s{seed}.xml"
        info = generate_orchard_xml(xml_path, seed=seed, n_rows=5, trees_per_row=20, camera_jitter=False)
        raw_xml = Path(xml_path).read_text(encoding="utf-8")
        patched = _patch_xml_cameras(raw_xml, fovy=fovy, pitch_deg=pitch_deg, add_canopy_cam=add_canopy_cam)
        Path(xml_path).write_text(patched, encoding="utf-8")

        m = mujoco.MjModel.from_xml_path(xml_path)
        d = mujoco.MjData(m)
        r = mujoco.Renderer(m, 480, 640)
        cam_l = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "rover_orchard_cam")
        cam_r = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "rover_orchard_cam_right")
        can_l = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "rover_canopy_cam_left") if add_canopy_cam else -1
        can_r = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "rover_canopy_cam_right") if add_canopy_cam else -1
        trees = [o for o in info["objects"] if o.kind == "pomegranate_tree"]

        for r_idx in range(5):
            row_id = f"R{r_idx + 1:02d}"
            ry = 0.85 + r_idx * 4.5
            forward = (r_idx % 2 == 0)
            rover_y = ry - 0.85
            yaw = 0.0 if forward else np.pi
            cam_id = cam_l if forward else cam_r
            can_id = can_l if forward else can_r
            row_trees = [t for t in trees if t.row_id == row_id]

            for tr in row_trees:
                total_trees += 1
                fuser = MultiFrameTrunkFuser()
                fruit_xyzs = []

                for off in offsets:
                    mujoco.mj_resetData(m, d)
                    d.qpos[0] = tr.pos_m[0] + (off if forward else -off)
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

                    res = det.analyze_crop_image(bgr)
                    tr_dets = [x for x in res.all_detections if x.class_name == "trunk_base" and is_valid_trunk_detection(x, 640, 480)]
                    if tr_dets:
                        best_tr = max(tr_dets, key=lambda x: x.confidence)
                        est = estimate_trunk_3d_from_mask(m, d, cam_id, dm, best_tr, all_trunk_dets=tr_dets)
                        if est is not None:
                            fuser.add(est.xyz_m)

                    for fd in [x for x in res.all_detections if x.class_name == "pomegranate_fruit"]:
                        fw = pixel_depth_to_world_xyz(m, d, cam_id, fd.bbox_center, dm)
                        if fw is not None and fw[2] > 0.25:
                            fruit_xyzs.append(fw)

                    if add_canopy_cam and can_id >= 0:
                        r.disable_depth_rendering()
                        r.update_scene(d, camera=can_id)
                        bgr_c = cv2.cvtColor(r.render(), cv2.COLOR_RGB2BGR)
                        r.enable_depth_rendering()
                        r.update_scene(d, camera=can_id)
                        dm_c = depth_buffer_to_meters(m, r.render())
                        r.disable_depth_rendering()
                        res_c = det.analyze_crop_image(bgr_c)
                        for fd in [x for x in res_c.all_detections if x.class_name == "pomegranate_fruit"]:
                            fw = pixel_depth_to_world_xyz(m, d, can_id, fd.bbox_center, dm_c)
                            if fw is not None and fw[2] > 0.25:
                                fruit_xyzs.append(fw)

                fused = fuser.fuse()
                if fused is not None:
                    trunk_found_cnt += 1
                if fruit_xyzs:
                    fruit_found_cnt += 1
                if fused is not None and fruit_xyzs:
                    # Associate by 3D XY distance <= 0.75 m
                    matched_fruits = [fw for fw in fruit_xyzs if np.hypot(fw[0] - fused[0], fw[1] - fused[1]) <= 0.75]
                    if matched_fruits:
                        linked_cnt += 1
                        err_cm = float(np.linalg.norm(np.array(fused[:2]) - np.array(tr.trunk_base_m[:2])) * 100.0)
                        if err_cm > 40.0:
                            wrong_tree += 1
                        else:
                            errs_cm.append(err_cm)
        r.close()

    return {
        "option": name,
        "total_trees": total_trees,
        "trunk_found": trunk_found_cnt,
        "fruit_evidence_found": fruit_found_cnt,
        "correctly_linked": linked_cnt,
        "link_rate_pct": round(100.0 * linked_cnt / max(1, total_trees), 1),
        "wrong_tree": wrong_tree,
        "err_3d_cm": _err_stats(errs_cm),
    }


if __name__ == "__main__":
    det = PomegranateVisionDetector(weights_path=SIM_SEG_WEIGHTS, confidence_threshold=0.70, nms_conf=0.22, require_yolo=True)
    # Test on seeds 201..202 (200 trees) first for fast comparative measurement across all options
    options = [
        ("A_baseline_fovy68_p22_1frame", 68, 22.0, False, (0.0,)),
        ("A_baseline_fovy68_p22_multiframe", 68, 22.0, False, (-0.45, -0.22, 0.0)),
        ("B_wide_fovy84_p22_multiframe", 84, 22.0, False, (-0.45, -0.22, 0.0)),
        ("C_pitch16_fovy68_multiframe", 68, 16.0, False, (-0.45, -0.22, 0.0)),
        ("D_dualcam_p22_plus_p4_multiframe", 68, 22.0, True, (-0.45, -0.22, 0.0)),
    ]
    results = []
    for opt in options:
        res = eval_option(det, *opt, seeds=(201, 202))
        print(json.dumps(res), flush=True)
        results.append(res)
    Path("output/phase2a_v3_camera_options.json").write_text(json.dumps(results, indent=2))
