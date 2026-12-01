"""
Render a realistic farm layout top-down (drone view) and from the robot's lane camera.

Usage:
  python scripts/sim/render_farm_topview.py --seed 7 --rows 6 --out output/farm_preview
"""

import argparse
import json
from pathlib import Path

import cv2
import mujoco

from src.sim.farm_layout import random_farm_layout
from src.sim.orchard_world_gen import generate_orchard_xml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--rows", type=int, default=6)
    ap.add_argument("--row-length", type=float, default=None)
    ap.add_argument("--out", default="output/farm_preview")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    lay = random_farm_layout(args.seed, args.rows, row_length_m=args.row_length)
    xml = out / f"farm_s{args.seed}.xml"
    info = generate_orchard_xml(str(xml), seed=args.seed, layout=lay, ground="grass", map_znear=0.01, map_zfar=60.0)
    m = mujoco.MjModel.from_xml_path(str(xml))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    r = mujoco.Renderer(m, 720, 1280)

    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    x0, x1 = lay.x_range
    cam.lookat[:] = [(x0 + x1) / 2.0, lay.lanes_y[-1] / 2.0, 0.0]
    cam.distance = max(x1 - x0, lay.lanes_y[-1]) * 1.05
    cam.azimuth, cam.elevation = 90.0, -89.9
    r.update_scene(d, camera=cam)
    cv2.imwrite(str(out / f"farm_s{args.seed}_top.png"), cv2.cvtColor(r.render(), cv2.COLOR_RGB2BGR))

    cam.distance, cam.elevation, cam.azimuth = 18.0, -35.0, 60.0
    cam.lookat[:] = [x0 + 6.0, lay.row_spacing_m, 0.4]
    r.update_scene(d, camera=cam)
    cv2.imwrite(str(out / f"farm_s{args.seed}_oblique.png"), cv2.cvtColor(r.render(), cv2.COLOR_RGB2BGR))

    # Robot cameras from the centre of lane 1 (a hedgerow on each side), mid-row
    d.qpos[0], d.qpos[1] = (x0 + x1) / 2.0, lay.lanes_y[1]
    mujoco.mj_forward(m, d)
    rc = mujoco.Renderer(m, 480, 640)
    views = []
    for cam_name in ("rover_orchard_cam", "rover_orchard_cam_right"):
        rc.update_scene(d, camera=mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, cam_name))
        views.append(cv2.cvtColor(rc.render(), cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(out / f"farm_s{args.seed}_robot_cams.png"), cv2.hconcat(views))

    kinds = {}
    for o in info["objects"]:
        kinds[o.kind] = kinds.get(o.kind, 0) + 1
    summary = {"seed": args.seed, "rows": args.rows, "row_spacing_m": lay.row_spacing_m,
               "tree_spacing_m": lay.tree_spacing_m, "canopy_spread": lay.canopy_spread,
               "trees": lay.n_trees, "objects": kinds, "x_range": lay.x_range, "lanes_y": lay.lanes_y}
    (out / f"farm_s{args.seed}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
