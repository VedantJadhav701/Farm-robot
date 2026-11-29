"""
Step 1: Verified Evaluation Harness & Contact Sheet Generator
=============================================================
- Calls mj_resetData(m, d) before EVERY viewpoint.
- Asserts (via GT projection, harness-only) that the intended tree's trunk_base
  projects inside the frame (10 <= u <= w-10, 10 <= v <= h-10) from the active
  camera in both driving directions; fails loudly on any bad viewpoint.
- Reports occlusion separately.
- Saves a per-row, per-direction contact sheet.
"""

from pathlib import Path
from typing import Dict, Any, List, Tuple
import cv2
import mujoco
import numpy as np

from src.perception.sim_depth_3d import depth_buffer_to_meters
from src.sim.orchard_world_gen import generate_orchard_xml


def project_gt_point(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    cam_id: int,
    pt_world: np.ndarray,
    w: int = 640,
    h: int = 480,
) -> Tuple[bool, float, float, float]:
    cpos = np.asarray(data.cam_xpos[cam_id], dtype=np.float64)
    cmat = np.asarray(data.cam_xmat[cam_id], dtype=np.float64).reshape(3, 3)
    fovy = float(model.cam_fovy[cam_id])
    fy = (h / 2.0) / np.tan(np.deg2rad(fovy / 2.0))
    fx = fy
    pc = cmat.T @ (pt_world - cpos)
    if pc[2] >= -0.15:
        return False, -1.0, -1.0, float(-pc[2])
    u = w / 2.0 + fx * (pc[0] / -pc[2])
    v = h / 2.0 - fy * (pc[1] / -pc[2])
    return True, float(u), float(v), float(-pc[2])


def verify_harness_and_contact_sheet(seed: int = 101, n_rows: int = 5, trees_per_row: int = 20) -> Dict[str, Any]:
    xml_path = f"output/orchard_100tree_s{seed}.xml"
    info = generate_orchard_xml(
        xml_path, seed=seed, n_rows=n_rows, trees_per_row=trees_per_row,
        row_spacing_m=4.5, tree_spacing_m=3.0, row_y_start=0.85, jitter_m=0.14, camera_jitter=True,
    )
    m = mujoco.MjModel.from_xml_path(xml_path)
    d = mujoco.MjData(m)
    r = mujoco.Renderer(m, 480, 640)
    cam_left = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "rover_orchard_cam")
    cam_right = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "rover_orchard_cam_right")

    trees = [o for o in info["objects"] if o.kind == "pomegranate_tree"]
    total_views = 0
    occluded_trees = 0
    tiles: List[np.ndarray] = []

    for r_idx in range(n_rows):
        row_id = f"R{r_idx + 1:02d}"
        ry = 0.85 + r_idx * 4.5
        forward = (r_idx % 2 == 0)
        rover_y = ry - 0.85
        yaw = 0.0 if forward else np.pi
        cam_id = cam_left if forward else cam_right
        row_trees = [t for t in trees if t.row_id == row_id]

        for t_i, tr in enumerate(row_trees):
            # Reset full simulator state for every viewpoint
            mujoco.mj_resetData(m, d)
            d.qpos[0] = tr.pos_m[0]
            d.qpos[1] = rover_y
            d.qpos[3:7] = [np.cos(yaw / 2.0), 0.0, 0.0, np.sin(yaw / 2.0)]
            mujoco.mj_forward(m, d)

            # Harness-only GT projection assertion
            in_front, u, v, depth_gt = project_gt_point(m, d, cam_id, np.array(tr.trunk_base_m))
            if not in_front or not (10 <= u <= 630 and 10 <= v <= 470):
                r.close()
                raise AssertionError(
                    f"Bad viewpoint at seed={seed} {row_id} {tr.obj_id} "
                    f"dir={'fwd' if forward else 'rev'}: u={u:.1f}, v={v:.1f}, in_front={in_front}"
                )

            r.enable_depth_rendering()
            r.update_scene(d, camera=cam_id)
            dm = depth_buffer_to_meters(m, r.render())
            r.disable_depth_rendering()
            d_rend = float(dm[int(round(v)), int(round(u))])
            is_occ = np.isfinite(d_rend) and d_rend < (depth_gt - 0.14)
            if is_occ:
                occluded_trees += 1
            total_views += 1

            # Sample 2 views per row for contact sheet
            if t_i in (0, len(row_trees) // 2):
                r.update_scene(d, camera=cam_id)
                bgr = cv2.cvtColor(r.render(), cv2.COLOR_RGB2BGR)
                cv2.drawMarker(bgr, (int(round(u)), int(round(v))), (0, 255, 0), cv2.MARKER_CROSS, 18, 2)
                cv2.putText(
                    bgr, f"s{seed} {row_id} t{t_i} {'FWD' if forward else 'REV'} uv=({int(u)},{int(v)})",
                    (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2,
                )
                tiles.append(cv2.resize(bgr, (320, 240)))

    r.close()
    # Build 5x2 contact sheet
    rows_img = []
    for k in range(0, len(tiles), 2):
        pair = tiles[k:k + 2]
        if len(pair) == 2:
            rows_img.append(np.hstack(pair))
    sheet = np.vstack(rows_img)
    out_path = Path(f"output/phase2a_v3_contact_sheet_s{seed}.jpg")
    cv2.imwrite(str(out_path), sheet)
    return {
        "seed": seed,
        "total_views_verified": total_views,
        "occluded_trees": occluded_trees,
        "contact_sheet": str(out_path),
    }


if __name__ == "__main__":
    import json
    print(json.dumps(verify_harness_and_contact_sheet(101), indent=2))
