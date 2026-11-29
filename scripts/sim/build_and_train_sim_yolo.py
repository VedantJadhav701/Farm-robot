"""
Seed-Split MuJoCo Dataset Generator, Baseline Benchmark & Sim YOLO Fine-Tuner
==============================================================================
1. Generates seeded orchard worlds (train seeds 1..6, val seeds 7..8,
   unseen test seeds 11..13) using orchard_world_gen.py.
2. Benchmarks real models/phase4_v2/best_phase4_v2.pt on unseen test seeds first.
3. Fine-tunes a separate simulation-only model -> models/sim_yolo/best_sim.pt
   (never overwriting models/phase4_v2/best_phase4_v2.pt).
4. Evaluates unseen test seeds for fruit & trunk_base recall/precision,
   distractor FP, wrong-tree matches, and trunk-base 3D error (cm).
"""

import json
from pathlib import Path
from typing import Dict, List, Tuple, Any
import cv2
import mujoco
import numpy as np

from src.perception.pomegranate_detector import PomegranateVisionDetector
from src.perception.sim_depth_3d import (
    depth_buffer_to_meters,
    pixel_depth_to_world_xyz,
    link_fruit_and_trunk_to_same_tree,
)
from src.sim.orchard_world_gen import generate_orchard_xml


TRAIN_SEEDS = [1, 2, 3, 4, 5, 6]
VAL_SEEDS = [7, 8]
TEST_SEEDS = [11, 12, 13]

DATASET_DIR = Path("data/sim_yolo_dataset")


def _project_box(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    cam_id: int,
    center_world: np.ndarray,
    half_extents_m: Tuple[float, float, float],
    depth_m_map: np.ndarray,
    w: int = 640,
    h: int = 480,
) -> Tuple[bool, Tuple[float, float, float, float]]:
    """Project a 3D AABB onto image plane; check visibility & occlusion."""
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
    if not (12 <= uc <= w - 12 and 12 <= vc <= h - 12):
        return False, (0, 0, 0, 0)

    # Check depth occlusion (if rendered depth is much closer than object, it's occluded)
    d_rend = float(depth_m_map[int(round(vc)), int(round(uc))])
    if d_rend < (-pc[2]) - 0.14:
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
    x1 = max(0.0, min(us))
    y1 = max(0.0, min(vs))
    x2 = min(float(w - 1), max(us))
    y2 = min(float(h - 1), max(vs))
    if (x2 - x1) < 8 or (y2 - y1) < 8:
        return False, (0, 0, 0, 0)
    return True, (x1, y1, x2, y2)


def _xyxy_to_yolo(box: Tuple[float, float, float, float], w: int = 640, h: int = 480) -> str:
    x1, y1, x2, y2 = box
    cx = ((x1 + x2) / 2.0) / w
    cy = ((y1 + y2) / 2.0) / h
    bw = (x2 - x1) / w
    bh = (y2 - y1) / h
    return f"{cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"


def generate_split_frames(seeds: List[int], split_name: str) -> List[Dict[str, Any]]:
    img_dir = DATASET_DIR / "images" / split_name
    lbl_dir = DATASET_DIR / "labels" / split_name
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    meta_records: List[Dict[str, Any]] = []
    for seed in seeds:
        xml_path = DATASET_DIR / f"world_seed_{seed}.xml"
        info = generate_orchard_xml(str(xml_path), seed=seed, n_rows=1, trees_per_row=8, jitter_m=0.14)
        model = mujoco.MjModel.from_xml_path(str(xml_path))
        data = mujoco.MjData(model)
        renderer = mujoco.Renderer(model, 480, 640)
        cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "rover_orchard_cam")

        trees = [o for o in info["objects"] if o.kind == "pomegranate_tree"]
        weeds = [o for o in info["objects"] if o.kind == "weed_cluster"]

        # Sample approach, stop, and distractor-only alley poses
        offsets = [-0.35, -0.15, 0.0, 0.15, 0.35] if split_name == "train" else [-0.20, 0.0, 0.20]
        for t_i, tree in enumerate(trees):
            for off in offsets:
                data.qpos[0] = tree.pos_m[0] + off
                data.qpos[1] = 0.0
                mujoco.mj_forward(model, data)

                renderer.disable_depth_rendering()
                renderer.update_scene(data, camera=cam_id)
                bgr = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)

                renderer.enable_depth_rendering()
                renderer.update_scene(data, camera=cam_id)
                dm = depth_buffer_to_meters(model, renderer.render())
                renderer.disable_depth_rendering()

                lines: List[str] = []
                gt_boxes = []
                # Label trunk_base (class 3) + fruits (class 0) for visible trees
                for tr_j, tr in enumerate(trees):
                    tb_center = np.array(tr.trunk_base_m) + np.array([0.0, 0.0, 0.12])
                    ok_tb, box_tb = _project_box(model, data, cam_id, tb_center, (0.09, 0.09, 0.20), dm)
                    if ok_tb:
                        # Pose keypoints (1x2 + vis=2) padded to match 1-kpt pose format if needed
                        lines.append(f"3 {_xyxy_to_yolo(box_tb)}")
                        gt_boxes.append({"cls": "trunk_base", "tree": tr.obj_id, "box": box_tb, "gt_3d": tr.trunk_base_m})

                    for fp in tr.fruit_positions_m:
                        ok_f, box_f = _project_box(model, data, cam_id, np.array(fp), (0.055, 0.055, 0.055), dm)
                        if ok_f:
                            lines.append(f"0 {_xyxy_to_yolo(box_f)}")
                            gt_boxes.append({"cls": "pomegranate_fruit", "tree": tr.obj_id, "box": box_f, "gt_3d": fp})

                for wd in weeds:
                    ok_w, box_w = _project_box(model, data, cam_id, np.array(wd.pos_m) + np.array([0, 0, 0.06]), (0.08, 0.08, 0.07), dm)
                    if ok_w:
                        lines.append(f"4 {_xyxy_to_yolo(box_w)}")
                        gt_boxes.append({"cls": "weed_cluster", "tree": wd.obj_id, "box": box_w, "gt_3d": wd.pos_m})

                stem = f"s{seed}_t{t_i}_{int(round((off + 1.0)*100))}"
                img_path = img_dir / f"{stem}.jpg"
                cv2.imwrite(str(img_path), bgr)
                (lbl_dir / f"{stem}.txt").write_text("\n".join(lines), encoding="utf-8")
                meta_records.append({
                    "seed": seed,
                    "split": split_name,
                    "img_path": str(img_path),
                    "xml_path": str(xml_path),
                    "rover_x": float(data.qpos[0]),
                    "target_tree": tree.obj_id,
                    "gt_boxes": gt_boxes,
                    "is_stop": abs(off) < 1e-6,
                })

        # Add negative frames looking at opposite side (non-pomegranate bushes + soil)
        cam_right = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "rover_orchard_cam_right")
        for n_i in range(4):
            data.qpos[0] = 2.5 + n_i * 4.5
            mujoco.mj_forward(model, data)
            renderer.disable_depth_rendering()
            renderer.update_scene(data, camera=cam_right)
            bgr = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
            stem = f"s{seed}_neg_{n_i}"
            img_path = img_dir / f"{stem}.jpg"
            cv2.imwrite(str(img_path), bgr)
            (lbl_dir / f"{stem}.txt").write_text("", encoding="utf-8")
            meta_records.append({
                "seed": seed,
                "split": split_name,
                "img_path": str(img_path),
                "xml_path": str(xml_path),
                "rover_x": float(data.qpos[0]),
                "target_tree": None,
                "gt_boxes": [],
                "is_stop": False,
                "is_distractor_only": True,
            })
        renderer.close()
    return meta_records


def iou(b1, b2) -> float:
    x1, y1 = max(b1[0], b2[0]), max(b1[1], b2[1])
    x2, y2 = min(b1[2], b2[2]), min(b1[3], b2[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    a1 = max(1.0, (b1[2] - b1[0]) * (b1[3] - b1[1]))
    a2 = max(1.0, (b2[2] - b2[0]) * (b2[3] - b2[1]))
    return inter / (a1 + a2 - inter + 1e-6)


def evaluate_on_test(weights_path: str, test_records: List[Dict[str, Any]]) -> Dict[str, Any]:
    det = PomegranateVisionDetector(
        weights_path=weights_path, confidence_threshold=0.70, nms_conf=0.22, require_yolo=True
    )
    stats = {
        "pomegranate_fruit": {"tp": 0, "fp": 0, "fn": 0},
        "trunk_base": {"tp": 0, "fp": 0, "fn": 0},
    }
    distractor_fp = 0
    wrong_tree_matches = 0
    stop_total = 0
    stop_trunk_found = 0
    err_3d_cm_list: List[float] = []

    model_cache: Dict[str, Any] = {}

    for rec in test_records:
        bgr = cv2.imread(rec["img_path"])
        res = det.analyze_crop_image(bgr)

        if rec.get("is_distractor_only"):
            for d in res.all_detections:
                if d.class_name in ("pomegranate_fruit", "trunk_base") and d.confidence >= 0.40:
                    distractor_fp += 1
                    stats[d.class_name]["fp"] += 1
            continue

        for cls_name in ("pomegranate_fruit", "trunk_base"):
            gts = [g for g in rec["gt_boxes"] if g["cls"] == cls_name]
            preds = [d for d in res.all_detections if d.class_name == cls_name]
            matched_gt = set()
            for p in preds:
                best_j, best_i = -1, 0.0
                for j, g in enumerate(gts):
                    if j in matched_gt:
                        continue
                    v = iou(p.bbox_xyxy, g["box"])
                    if v > best_i:
                        best_i, best_j = v, j
                if best_i >= 0.35:
                    stats[cls_name]["tp"] += 1
                    matched_gt.add(best_j)
                else:
                    stats[cls_name]["fp"] += 1
            stats[cls_name]["fn"] += len(gts) - len(matched_gt)

        if rec["is_stop"]:
            stop_total += 1
            xp = rec["xml_path"]
            if xp not in model_cache:
                for _m, _d, _r in model_cache.values():
                    _r.close()
                model_cache.clear()
                m = mujoco.MjModel.from_xml_path(xp)
                model_cache[xp] = (m, mujoco.MjData(m), mujoco.Renderer(m, 480, 640))
            m, d_mj, rend = model_cache[xp]
            d_mj.qpos[0] = rec["rover_x"]
            mujoco.mj_forward(m, d_mj)
            cam_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "rover_orchard_cam")
            rend.enable_depth_rendering()
            rend.update_scene(d_mj, camera=cam_id)
            dm = depth_buffer_to_meters(m, rend.render())
            rend.disable_depth_rendering()

            linked = link_fruit_and_trunk_to_same_tree(m, d_mj, cam_id, dm, res.all_detections)
            if linked is not None:
                stop_trunk_found += 1
                tr_det, tw_xyz, _ = linked
                # Check if matched GT trunk belongs to target_tree
                tr_gts = [g for g in rec["gt_boxes"] if g["cls"] == "trunk_base"]
                best_g = max(tr_gts, key=lambda g: iou(tr_det.bbox_xyxy, g["box"]), default=None)
                if best_g and best_g["tree"] != rec["target_tree"]:
                    wrong_tree_matches += 1
                if best_g:
                    # 3D error vs GT trunk base (allow surface-to-center ~5 cm or compare horizontal XY!)
                    err_cm = float(np.linalg.norm(np.array(tw_xyz[:2]) - np.array(best_g["gt_3d"][:2])) * 100.0)
                    err_3d_cm_list.append(err_cm)

    for _m, _d, _r in model_cache.values():
        _r.close()

    def _pr(s):
        tp, fp, fn = s["tp"], s["fp"], s["fn"]
        p = tp / max(1, tp + fp)
        r = tp / max(1, tp + fn)
        return {"precision": round(p, 4), "recall": round(r, 4), "tp": tp, "fp": fp, "fn": fn}

    return {
        "weights": weights_path,
        "pomegranate_fruit": _pr(stats["pomegranate_fruit"]),
        "trunk_base": _pr(stats["trunk_base"]),
        "stop_total": stop_total,
        "stop_trunk_found": stop_trunk_found,
        "stop_trunk_rate": round(stop_trunk_found / max(1, stop_total), 4),
        "wrong_tree_matches": wrong_tree_matches,
        "distractor_fp": distractor_fp,
        "trunk_3d_xy_err_mean_cm": round(float(np.mean(err_3d_cm_list)), 2) if err_3d_cm_list else None,
        "trunk_3d_xy_err_median_cm": round(float(np.median(err_3d_cm_list)), 2) if err_3d_cm_list else None,
    }


def main():
    print("Generating seed-split MuJoCo dataset (train=1..6, val=7..8, test=11..13)...")
    train_recs = generate_split_frames(TRAIN_SEEDS, "train")
    val_recs = generate_split_frames(VAL_SEEDS, "val")
    test_recs = generate_split_frames(TEST_SEEDS, "test")

    yaml_path = DATASET_DIR / "data.yaml"
    yaml_path.write_text(
        f"path: {DATASET_DIR.resolve().as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "names:\n"
        "  0: pomegranate_fruit\n"
        "  1: pomegranate_flower\n"
        "  2: pomegranate_tree\n"
        "  3: trunk_base\n"
        "  4: weed_cluster\n"
        "  5: soil\n",
        encoding="utf-8",
    )

    print("1) Benchmarking REAL YOLO (models/phase4_v2/best_phase4_v2.pt) on unseen test seeds...")
    real_eval = evaluate_on_test("models/phase4_v2/best_phase4_v2.pt", test_recs)
    print("REAL YOLO EVAL:", json.dumps(real_eval, indent=2))

    # Fine-tune a separate simulation-only detection model (yolo11s.pt -> models/sim_yolo/best_sim.pt)
    # Using yolo11s.pt or warm-start detect model so pose head isn't required for box-only labels
    from ultralytics import YOLO
    print("2) Fine-tuning separate simulation model -> models/sim_yolo/best_sim.pt...")
    sim_model = YOLO("models/pretrained/yolo11s.pt")
    proj_dir = Path("runs/sim_yolo").resolve()
    sim_model.train(
        data=str(yaml_path),
        epochs=20,
        imgsz=640,
        batch=16,
        project=str(proj_dir),
        name="pomegranate_sim",
        exist_ok=True,
        verbose=False,
    )
    best_pt = proj_dir / "pomegranate_sim/weights/best.pt"
    out_dir = Path("models/sim_yolo")
    out_dir.mkdir(parents=True, exist_ok=True)
    import shutil
    shutil.copy2(best_pt, out_dir / "best_sim.pt")

    print("3) Evaluating SIM YOLO (models/sim_yolo/best_sim.pt) on unseen test seeds...")
    sim_eval = evaluate_on_test("models/sim_yolo/best_sim.pt", test_recs)
    print("SIM YOLO EVAL:", json.dumps(sim_eval, indent=2))

    Path("output/phase2a_eval_report.json").write_text(
        json.dumps({"real_yolo": real_eval, "sim_yolo": sim_eval}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
