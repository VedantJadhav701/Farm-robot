"""
Survey-and-map simulation: first visit to an unknown farm
=========================================================
A scripted "farmer" drives the robot with the remote along any pattern. The robot runs
System 1 (YOLO + 3-D trunk/fruit) on BOTH side cameras, places every observation with its
ESTIMATED pose (odometry / +GPS / +RTK, each with independent sensor noise) and builds a
FarmMap per localization mode. Ground truth is used only afterwards, to score the maps.

Usage:
  python scripts/sim/run_survey_mapping.py --seed 301 --rows 2 --trees 10 --pattern serpentine
"""

import argparse
import json
import math
import time
from pathlib import Path

import cv2
import mujoco
import numpy as np

from src.control.kinematics import ArmKinematics
from src.control.row_navigation import WaypointDriver, forward_speed
from src.mapping import FarmRegistry, PoseEstimator, SurveyMapper, build_farm_map
from src.perception.pomegranate_detector import PomegranateVisionDetector
from src.perception.sim_depth_3d import (depth_buffer_to_meters, estimate_trunk_3d_from_mask,
                                         is_valid_trunk_detection, pixel_depth_to_world_xyz)
from src.sim.farm_layout import random_farm_layout
from src.sim.orchard_world_gen import generate_orchard_xml

ROW_SPACING, TREE_SPACING, ROW_Y0, LANE_OFFSET = 4.5, 3.0, 0.85, 0.85


def survey_waypoints(n_rows, trees_per_row, pattern):
    """Lane y = row_y - 0.85 (row on the +y side). Patterns show the drive order is free."""
    x_lo, x_hi = -3.0, trees_per_row * TREE_SPACING + 5.0
    order = list(range(n_rows))
    if pattern == "skip":                       # e.g. farmer does rows 1,3,5 then 4,2
        order = order[::2] + order[1::2][::-1]
    wps, forward = [(0.0, 0.0)], True
    for k, r in enumerate(order):
        lane = ROW_Y0 + r * ROW_SPACING - LANE_OFFSET
        if k > 0:
            wps.append((wps[-1][0], lane))      # headland transit to the next lane
        wps.append((x_hi if forward else x_lo, lane))
        forward = not forward
    return wps


def chassis_pose(d):
    qw, qx, qy, qz = d.qpos[3:7]
    yaw = math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
    return float(d.qpos[0]), float(d.qpos[1]), float(d.qpos[2]), yaw


def world_to_body(d, p):
    r = np.zeros(9)
    mujoco.mju_quat2Mat(r, d.qpos[3:7])
    return r.reshape(3, 3).T @ (np.asarray(p) - d.qpos[0:3])


def perceive(m, d, renderer, detector, cam_ids, conf_thr):
    """Trunk + fruit observations in the robot BODY frame from both side cameras."""
    trunks, fruits = [], []
    for cam in cam_ids:
        renderer.update_scene(d, camera=cam)
        bgr = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
        res = detector.analyze_crop_image(bgr)
        dets = [x for x in res.all_detections if x.confidence >= conf_thr]
        if not dets:
            continue
        renderer.enable_depth_rendering()
        renderer.update_scene(d, camera=cam)
        depth = depth_buffer_to_meters(m, renderer.render())
        renderer.disable_depth_rendering()
        h, w = depth.shape[:2]
        tdets = [x for x in dets if x.class_name == "trunk_base" and is_valid_trunk_detection(x, w, h)]
        for td in tdets:
            est = estimate_trunk_3d_from_mask(m, d, cam, depth, td, all_trunk_dets=tdets)
            if est is not None:
                b = world_to_body(d, est.xyz_m)
                trunks.append((float(b[0]), float(b[1]), float(b[2]), td.confidence, not est.base_hidden))
        for fd in (x for x in dets if x.class_name == "pomegranate_fruit"):
            fw = pixel_depth_to_world_xyz(m, d, cam, fd.bbox_center, depth)
            if fw is not None:
                b = world_to_body(d, fw)
                fruits.append((float(b[0]), float(b[1]), float(fw[2])))
    return trunks, fruits


def layout_waypoints(lay, pattern):
    """Hedgerow farm: drive the interior lane centres (rows on both sides, both cameras map),
    or the outer lane for a single row."""
    lanes = lay.lanes_y[1:-1] or lay.lanes_y[:1]
    order = list(range(len(lanes)))
    if pattern == "skip":
        order = order[::2] + order[1::2][::-1]
    x_lo, x_hi = lay.x_range[0] - 1.5, lay.x_range[1] + 1.5
    wps, forward = [(0.0, 0.0)], True
    for k, li in enumerate(order):
        if k == 0:
            wps.append((x_lo, 0.0))
        wps.append((wps[-1][0], lanes[li]))
        wps.append((x_hi if forward else x_lo, lanes[li]))
        forward = not forward
    return wps


def score(fmap, gt_trees, posts=()):
    """Match mapped trees to GT within 0.75 m (greedy one-to-one); map frame == world frame
    because the survey starts at the origin marker with known heading."""
    mapped = [t for t in fmap.trees]
    pairs = sorted((math.hypot(t.xy[0] - g[0], t.xy[1] - g[1]), i, j)
                   for i, t in enumerate(mapped) for j, g in enumerate(gt_trees))
    mi, gj, errs = set(), set(), []
    match = {}
    for dist, i, j in pairs:
        if dist > 0.75:
            break
        if i not in mi and j not in gj:
            mi.add(i), gj.add(j)
            errs.append(dist)
            match[i] = j
    errs.sort()
    # Row assignment: mapped row order vs GT row order for matched trees
    gt_row = {j: g[2] for j, g in enumerate(gt_trees)}
    rows_ok = sum(1 for i, j in match.items() if mapped[i].row_id == f"R{gt_row[j] + 1:02d}")
    return {
        "gt_trees": len(gt_trees), "mapped_trees": len(mapped),
        "recall_pct": round(100 * len(gj) / max(1, len(gt_trees)), 1),
        "false_trees": len(mapped) - len(mi),
        "false_trees_on_trellis_posts": sum(1 for i, t in enumerate(mapped) if i not in mi and any(
            math.hypot(t.xy[0] - p[0], t.xy[1] - p[1]) < 0.4 for p in posts)),
        "false_posts_marked_confirmed": sum(1 for i, t in enumerate(mapped) if i not in mi and t.status == "mapped"),
        "pos_err_cm_mean": round(100 * float(np.mean(errs)), 1) if errs else None,
        "pos_err_cm_p95": round(100 * errs[int(0.95 * (len(errs) - 1))], 1) if errs else None,
        "rows_found": len(fmap.rows),
        "row_assignment_pct": round(100 * rows_ok / max(1, len(match)), 1),
        "confirmed_with_fruit": sum(t.status == "mapped" for t in mapped),
        "unconfirmed": sum(t.status == "unconfirmed" for t in mapped),
    }


def draw_map(path_png, fmap, gt_trees, true_path, est_path):
    xs = [p[0] for p in fmap.boundary] + [g[0] for g in gt_trees] + [p[0] for p in true_path]
    ys = [p[1] for p in fmap.boundary] + [g[1] for g in gt_trees] + [p[1] for p in true_path]
    x0, x1, y0, y1 = min(xs) - 1, max(xs) + 1, min(ys) - 1, max(ys) + 1
    s = min(1600 / (x1 - x0), 900 / (y1 - y0))
    W, H = int((x1 - x0) * s), int((y1 - y0) * s)
    img = np.full((H, W, 3), (24, 28, 34), np.uint8)
    P = lambda x, y: (int((x - x0) * s), int(H - (y - y0) * s))
    if fmap.boundary:
        cv2.polylines(img, [np.array([P(*p) for p in fmap.boundary], np.int32)], True, (90, 90, 90), 1, cv2.LINE_AA)
    for a, b in zip(true_path, true_path[1:]):
        cv2.line(img, P(*a), P(*b), (70, 120, 70), 1, cv2.LINE_AA)
    for a, b in zip(est_path, est_path[1:]):
        cv2.line(img, P(*a), P(*b), (200, 160, 60), 1, cv2.LINE_AA)
    for r in fmap.rows:
        cv2.line(img, P(*r.p0), P(*r.p1), (120, 120, 200), 1, cv2.LINE_AA)
        cv2.putText(img, r.row_id, P(r.p0[0] - 1.5, r.p0[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160, 160, 230), 1)
    for g in gt_trees:
        cv2.circle(img, P(g[0], g[1]), 6, (255, 255, 255), 1, cv2.LINE_AA)
    for t in fmap.trees:
        col = (80, 220, 120) if t.status == "mapped" else (60, 180, 255)
        cv2.circle(img, P(*t.xy), 4, col, -1, cv2.LINE_AA)
    cv2.putText(img, f"{fmap.farm_id} [{fmap.localization_mode}]  white=true trees  green=mapped  orange=unconfirmed  "
                f"green line=true path  gold=estimated path", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 230), 1)
    cv2.imwrite(str(path_png), img)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=301)
    ap.add_argument("--rows", type=int, default=2)
    ap.add_argument("--trees", type=int, default=10)
    ap.add_argument("--pattern", choices=["serpentine", "skip"], default="serpentine")
    ap.add_argument("--modes", nargs="+", default=["odometry", "gps", "rtk"])
    ap.add_argument("--farm-id", default="farm1")
    ap.add_argument("--percept-every", type=int, default=3)
    ap.add_argument("--weights", default="models/sim_yolo/best_sim_seg.pt")
    ap.add_argument("--out", default=None)
    ap.add_argument("--layout", action="store_true", help="realistic hedgerow farm (random spacing, posts, ragged rows)")
    ap.add_argument("--row-length", type=float, default=None)
    args = ap.parse_args()
    tag = (f"survey_farm{args.rows}rows_s{args.seed}_{args.pattern}" if args.layout
           else f"survey_{args.rows}x{args.trees}_s{args.seed}_{args.pattern}")
    out = Path(args.out or f"output/{tag}")
    out.mkdir(parents=True, exist_ok=True)

    lay = random_farm_layout(args.seed, args.rows, row_length_m=args.row_length) if args.layout else None
    if lay is not None:
        # Lane-centre driving puts trunks ~rs/2 away, beyond the classic 2 m clip range
        info = generate_orchard_xml(str(out / "world.xml"), seed=args.seed, layout=lay, ground="grass",
                                    map_znear=0.01, map_zfar=8.0)
    else:
        info = generate_orchard_xml(str(out / "world.xml"), seed=args.seed, n_rows=args.rows, trees_per_row=args.trees)
    posts = [(o.trunk_base_m[0], o.trunk_base_m[1]) for o in info["objects"] if o.kind == "trellis_post"]
    gt_trees = [(o.trunk_base_m[0], o.trunk_base_m[1], int(o.row_id[1:]) - 1)
                for o in info["objects"] if o.kind == "pomegranate_tree"]
    m = mujoco.MjModel.from_xml_path(str(out / "world.xml"))
    d = mujoco.MjData(m)
    d.ctrl[4:10] = ArmKinematics().home_q
    cams = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, c) for c in ("rover_orchard_cam", "rover_orchard_cam_right")]
    renderer = mujoco.Renderer(m, 480, 640)
    detector = PomegranateVisionDetector(weights_path=args.weights, confidence_threshold=0.70, nms_conf=0.22, require_yolo=True)

    wps = layout_waypoints(lay, args.pattern) if lay is not None else survey_waypoints(args.rows, args.trees, args.pattern)
    driver = WaypointDriver(wps, v_cruise=0.5)
    row_ys = ([float(np.mean([t[1] for t in r.trees])) for r in lay.rows] if lay is not None
              else [ROW_Y0 + r * ROW_SPACING for r in range(args.rows)])
    est = {mode: PoseEstimator(mode=mode, seed=101 + k) for k, mode in enumerate(args.modes)}
    mappers = {mode: SurveyMapper() for mode in args.modes}
    true_path, est_paths = [], {mode: [] for mode in args.modes}
    dt, tick, t0 = 15 * m.opt.timestep, 0, time.time()
    for _ in range(300):
        mujoco.mj_step(m, d)  # settle on the ground at the start marker
    for e in est.values():
        x, y, _, yaw = chassis_pose(d)
        e.reset(x, y, yaw)

    while not driver.done and tick < 30 * 3600:
        x, y, _, yaw = chassis_pose(d)
        v_fwd = forward_speed(float(d.qvel[0]), float(d.qvel[1]), yaw)
        wz = float(d.qvel[5])
        left, right = driver.step(x, y, yaw, v_fwd, wz)       # the farmer sees the robot: true pose
        d.ctrl[0] = d.ctrl[2] = left
        d.ctrl[1] = d.ctrl[3] = right
        for _ in range(15):
            mujoco.mj_step(m, d)
        tick += 1
        x, y, _, yaw = chassis_pose(d)
        v_fwd = forward_speed(float(d.qvel[0]), float(d.qvel[1]), yaw)
        under_canopy = any(abs(y - ry) < 1.2 for ry in row_ys) or (lay is not None and lay.x_range[0] < x < lay.x_range[1])
        for mode, e in est.items():
            e.predict(v_fwd, float(d.qvel[5]), dt)
            e.gnss_update(tick * dt, x, y, under_canopy=under_canopy)
        if tick % args.percept_every == 0:
            trunks, fruits = perceive(m, d, renderer, detector, cams, 0.70)
            for mode in args.modes:
                mappers[mode].add_frame(tick, est[mode], trunks, fruits)
        if tick % 15 == 0:
            true_path.append((x, y))
            for mode in args.modes:
                est_paths[mode].append(est[mode].pose[:2])
        if tick % 900 == 0:
            print(f"[{time.time() - t0:6.0f}s] sim {tick * dt:6.1f}s wp {driver.i}/{len(driver.waypoints)} "
                  f"x={x:6.2f} y={y:5.2f} landmarks={len(mappers[args.modes[0]].landmarks)}", flush=True)

    report = {"seed": args.seed, "rows": args.rows, "trees_per_row": args.trees, "pattern": args.pattern,
              "layout": None if lay is None else {"row_spacing_m": lay.row_spacing_m, "tree_spacing_m": lay.tree_spacing_m,
                                                  "trees": lay.n_trees, "posts": len(posts)},
              "sim_time_s": round(tick * dt, 1), "wall_s": round(time.time() - t0, 1),
              "path_length_m": round(sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(true_path, true_path[1:])), 1),
              "modes": {}}
    for mode in args.modes:
        reg = FarmRegistry(out / "farms" / mode)
        fmap = build_farm_map(args.farm_id, f"Seed {args.seed} orchard", mappers[mode].landmarks,
                              est_paths[mode], localization_mode=mode)
        path = reg.save(fmap)
        ex, ey, _ = est[mode].pose
        report["modes"][mode] = {**score(fmap, gt_trees, posts),
                                 "final_pose_drift_m": round(math.hypot(ex - true_path[-1][0], ey - true_path[-1][1]), 2),
                                 "landmark_corrections": mappers[mode].n_corrections, "map_file": str(path)}
        draw_map(out / f"map_{mode}.png", fmap, gt_trees, true_path, est_paths[mode])
    (out / "survey_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
