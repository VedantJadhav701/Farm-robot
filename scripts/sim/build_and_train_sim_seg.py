"""
MuJoCo Segmentation Auto-Labeler, Dataset Validator & Clean YOLO11-Seg Trainer
===============================================================================
1. Deletes old data/sim_yolo_dataset and regenerates from scratch using
   MuJoCo segmentation rendering (exact visibility, zero hidden labels).
2. Validates every image (fails on black, blank, or invalid polygon/box labels).
3. Reports per-seed image & mask/box counts for train (1..6), val (7..8), debug (11..13).
4. Saves sample label overlays to output/phase2a_v2_samples/.
5. Trains yolo11n-seg.pt from a clean start -> models/sim_yolo/best_sim_seg.pt
   (real-field models/phase4_v2/best_phase4_v2.pt is never touched).
"""

import json
import shutil
from pathlib import Path
from typing import Dict, List, Tuple, Any
import cv2
import mujoco
import numpy as np

from src.sim.orchard_world_gen import generate_orchard_xml

TRAIN_SEEDS = list(range(1, 17))  # 16 diverse seeds
VAL_SEEDS = [17, 18, 19]
DEBUG_SEEDS = [101, 102]  # Debug only (Step 4 uses 5+ brand-new seeds 201..205)

DATASET_DIR = Path("data/sim_yolo_dataset")
SAMPLES_DIR = Path("output/phase2a_v2_samples")


def _mask_to_yolo_polygon(mask: np.ndarray, w: int = 640, h: int = 480) -> List[float]:
    """Convert binary mask to largest normalized YOLO-seg polygon [x1, y1, ...]."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []
    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < 36.0:
        return []
    eps = 0.008 * cv2.arcLength(largest, True)
    approx = cv2.approxPolyDP(largest, eps, True)
    if len(approx) < 3:
        approx = largest
    if len(approx) < 3:
        return []
    pts = approx.reshape(-1, 2)
    poly: List[float] = []
    for px, py in pts:
        poly.append(float(np.clip(px / w, 0.0, 1.0)))
        poly.append(float(np.clip(py / h, 0.0, 1.0)))
    return poly


def _validate_sample(img_path: Path, lbl_path: Path, bgr: np.ndarray):
    """Fail loudly on black, blank, or mislabelled frames."""
    if not img_path.exists() or img_path.stat().st_size == 0:
        raise AssertionError(f"Missing or empty image: {img_path}")
    mean_val = float(bgr.mean())
    std_val = float(bgr.std())
    if mean_val < 5.0 or std_val < 3.0:
        raise AssertionError(f"Black or blank image detected: {img_path} (mean={mean_val:.2f}, std={std_val:.2f})")
    txt = lbl_path.read_text(encoding="utf-8").strip()
    if txt:
        for line_no, line in enumerate(txt.splitlines(), 1):
            parts = line.split()
            cls_id = int(parts[0])
            if cls_id not in (0, 3):
                raise AssertionError(f"Unexpected class {cls_id} in {lbl_path}:{line_no}")
            coords = [float(v) for v in parts[1:]]
            if len(coords) < 6 or len(coords) % 2 != 0:
                raise AssertionError(f"Invalid polygon coords in {lbl_path}:{line_no}")
            if any(v < 0.0 or v > 1.0 for v in coords):
                raise AssertionError(f"Out-of-range coord in {lbl_path}:{line_no}")


def generate_split(seeds: List[int], split_name: str, save_samples: bool = False) -> Dict[str, Any]:
    img_dir = DATASET_DIR / "images" / split_name
    lbl_dir = DATASET_DIR / "labels" / split_name
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    per_seed_counts: Dict[int, Dict[str, int]] = {}
    samples_saved = 0

    for seed in seeds:
        xml_path = DATASET_DIR / f"world_seed_{seed}.xml"
        # 2 rows so we also capture right-side camera (-y) views for bidirectional coverage
        info = generate_orchard_xml(
            str(xml_path), seed=seed, n_rows=2, trees_per_row=6,
            row_spacing_m=4.5, tree_spacing_m=3.0, row_y_start=0.85,
            jitter_m=0.14, camera_jitter=True,
        )
        model = mujoco.MjModel.from_xml_path(str(xml_path))
        data = mujoco.MjData(model)
        renderer = mujoco.Renderer(model, 480, 640)
        cam_left = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "rover_orchard_cam")
        cam_right = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "rover_orchard_cam_right")

        trees = [o for o in info["objects"] if o.kind == "pomegranate_tree"]
        row0_trees = [t for t in trees if t.row_id == "R01"]
        row1_trees = [t for t in trees if t.row_id == "R02"]

        seed_stat = {"images": 0, "fruit_masks": 0, "trunk_masks": 0, "neg_images": 0}
        offsets = [-0.45, -0.30, -0.15, 0.0, 0.20] if split_name == "train" else [-0.20, 0.0]

        def _capture_view(rover_x: float, rover_y: float, rover_yaw: float, cam_id: int, tree_list, tag: str):
            nonlocal samples_saved
            data.qpos[0] = rover_x
            data.qpos[1] = rover_y
            data.qpos[3:7] = [np.cos(rover_yaw / 2.0), 0.0, 0.0, np.sin(rover_yaw / 2.0)]
            mujoco.mj_forward(model, data)

            renderer.disable_depth_rendering()
            renderer.disable_segmentation_rendering()
            renderer.update_scene(data, camera=cam_id)
            bgr = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)

            renderer.enable_segmentation_rendering()
            renderer.update_scene(data, camera=cam_id)
            seg = renderer.render()
            renderer.disable_segmentation_rendering()
            geom_ids = seg[:, :, 0]

            lines: List[str] = []
            overlay = bgr.copy()
            for tr in tree_list:
                # Trunk mask (combined collar + stems for this tree)
                tr_gids = [
                    mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, gn)
                    for gn in tr.trunk_geom_names
                ]
                tr_gids = [g for g in tr_gids if g >= 0]
                if tr_gids:
                    tmask = np.isin(geom_ids, tr_gids)
                    if int(tmask.sum()) >= 80:
                        poly = _mask_to_yolo_polygon(tmask)
                        if poly:
                            lines.append("3 " + " ".join(f"{v:.5f}" for v in poly))
                            seed_stat["trunk_masks"] += 1
                            pts_px = (np.array(poly).reshape(-1, 2) * [640, 480]).astype(np.int32)
                            cv2.polylines(overlay, [pts_px], True, (0, 200, 255), 2)

                for fg_name in tr.fruit_geom_names:
                    fgid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, fg_name)
                    if fgid >= 0:
                        fmask = (geom_ids == fgid)
                        if int(fmask.sum()) >= 45:
                            poly = _mask_to_yolo_polygon(fmask)
                            if poly:
                                lines.append("0 " + " ".join(f"{v:.5f}" for v in poly))
                                seed_stat["fruit_masks"] += 1
                                pts_px = (np.array(poly).reshape(-1, 2) * [640, 480]).astype(np.int32)
                                cv2.polylines(overlay, [pts_px], True, (0, 0, 255), 2)

            img_path = img_dir / f"{tag}.jpg"
            lbl_path = lbl_dir / f"{tag}.txt"
            cv2.imwrite(str(img_path), bgr)
            lbl_path.write_text("\n".join(lines), encoding="utf-8")
            _validate_sample(img_path, lbl_path, bgr)
            seed_stat["images"] += 1
            if not lines:
                seed_stat["neg_images"] += 1
            if save_samples and samples_saved < 6 and lines:
                SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(SAMPLES_DIR / f"{split_name}_{tag}.jpg"), overlay)
                samples_saved += 1

        # Forward pass (+x) in Alley 0 (y=0.0, cam_left -> Row 0 at y=0.85)
        for ti, tr in enumerate(row0_trees):
            for off in offsets:
                _capture_view(tr.pos_m[0] + off, 0.0, 0.0, cam_left, row0_trees, f"s{seed}_r0_t{ti}_{int((off+1)*100)}")

        # Reverse pass (-x, yaw=pi) in Alley 1 (y=4.50, cam_right -> Row 1 at y=5.35)
        for ti, tr in enumerate(row1_trees[:3]):
            _capture_view(tr.pos_m[0], 4.50, np.pi, cam_right, row1_trees, f"s{seed}_r1_rev_t{ti}")

        # Negative distractor-only views (facing bushes/soil across alley)
        for ni in range(3):
            _capture_view(2.5 + ni * 4.5, 0.0, 0.0, cam_right, [], f"s{seed}_neg_{ni}")

        renderer.close()
        per_seed_counts[seed] = seed_stat
    return per_seed_counts


def main():
    if DATASET_DIR.exists():
        shutil.rmtree(DATASET_DIR)
    if SAMPLES_DIR.exists():
        shutil.rmtree(SAMPLES_DIR)

    print("Generating & validating segmentation dataset (MuJoCo geom masks)...")
    train_counts = generate_split(TRAIN_SEEDS, "train", save_samples=True)
    val_counts = generate_split(VAL_SEEDS, "val", save_samples=True)
    debug_counts = generate_split(DEBUG_SEEDS, "debug", save_samples=True)

    summary = {"train": train_counts, "val": val_counts, "debug": debug_counts}
    print("DATASET SUMMARY:", json.dumps(summary, indent=2))
    Path("output/phase2a_v2_dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    yaml_path = DATASET_DIR / "data.yaml"
    yaml_path.write_text(
        f"path: {DATASET_DIR.resolve().as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/debug\n"
        "names:\n"
        "  0: pomegranate_fruit\n"
        "  1: pomegranate_flower\n"
        "  2: pomegranate_tree\n"
        "  3: trunk_base\n"
        "  4: weed_cluster\n"
        "  5: soil\n",
        encoding="utf-8",
    )

    from ultralytics import YOLO
    print("Training YOLO11n-seg from clean start -> models/sim_yolo/best_sim_seg.pt...")
    model = YOLO("models/pretrained/yolo11n-seg.pt")
    proj = Path("runs/sim_seg").resolve()
    model.train(
        data=str(yaml_path.resolve()),
        epochs=40,
        imgsz=640,
        batch=16,
        project=str(proj),
        name="pomegranate_sim_seg",
        exist_ok=True,
        verbose=False,
    )
    out_dir = Path("models/sim_yolo")
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(proj / "pomegranate_sim_seg/weights/best.pt", out_dir / "best_sim_seg.pt")
    print("Saved models/sim_yolo/best_sim_seg.pt successfully.")

    # Print learning curve from results.csv
    res_csv = proj / "pomegranate_sim_seg/results.csv"
    if res_csv.exists():
        import csv
        rows = list(csv.DictReader(res_csv.open(encoding="utf-8")))
        curve = []
        for r in rows:
            ep = int(float(r["epoch"].strip()))
            if ep in (1, 5, 10, 15, 20, 25, 30, 35, 40):
                curve.append({
                    "epoch": ep,
                    "box_mAP50": round(float(r.get("metrics/mAP50(B)", 0.0)), 4),
                    "mask_mAP50": round(float(r.get("metrics/mAP50(M)", 0.0)), 4),
                    "box_R": round(float(r.get("metrics/recall(B)", 0.0)), 4),
                    "mask_R": round(float(r.get("metrics/recall(M)", 0.0)), 4),
                })
        Path("output/phase2a_v3_learning_curve.json").write_text(json.dumps(curve, indent=2), encoding="utf-8")
        print("LEARNING CURVE:", json.dumps(curve, indent=2))


if __name__ == "__main__":
    main()
