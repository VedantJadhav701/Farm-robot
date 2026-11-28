"""
Phase 4 Vision Pipeline (MI300X) — Contiguous Time-Split + Grounding-DINO
+ PG-YOLO Merge + YOLOv11x-Pose (960px, trunk_base keypoint)
==========================================================================
"""

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from typing import List, Dict, Tuple

import cv2
import torch
import yaml
from PIL import Image


CLASS_NAMES = {
    0: "pomegranate_fruit",
    1: "trunk_base",
    2: "weed_cluster",
}

TEACHER_PROMPTS = "pomegranate fruit. tree trunk. weed."


def _box_to_pose_line(cls_id: int, cx: float, cy: float, w: float, h: float) -> str:
    """Format YOLO-pose line with kpt_shape=[1, 3]. Trunk base gets visible soil-contact keypoint."""
    if cls_id == 1:  # trunk_base -> soil contact point near bottom-center
        kx = max(0.0, min(1.0, cx))
        ky = max(0.0, min(1.0, cy + 0.45 * h))
        vis = 2
    else:
        kx, ky, vis = 0.0, 0.0, 0
    return f"{cls_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f} {kx:.6f} {ky:.6f} {vis}"


def autolabel_real_frames_contiguous(
    raw_frames_dir: Path,
    out_root: Path,
    model_id: str = "IDEA-Research/grounding-dino-base",
    box_thresh: float = 0.28,
    text_thresh: float = 0.25,
) -> Dict[str, int]:
    """
    Contiguous time-segment split on extracted orchard frames (prevents frame leakage):
      0..449   -> train (450 frames)
      450..464 -> gap (15 frames dropped)
      465..524 -> valid (60 frames)
      525..539 -> gap (15 frames dropped)
      540..599 -> test  (60 frames)
    """
    from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection

    frames = sorted(raw_frames_dir.glob("*.jpg"))
    n = len(frames)
    print(f"[1/4] Contiguous split & Grounding-DINO labeling on {n} real orchard frames...")

    splits: List[Tuple[str, List[Path]]] = [
        ("train", frames[: int(n * 0.75)]),
        ("valid", frames[int(n * 0.775) : int(n * 0.875)]),
        ("test", frames[int(n * 0.90) :]),
    ]

    for sp, _ in splits:
        (out_root / sp / "images").mkdir(parents=True, exist_ok=True)
        (out_root / sp / "labels").mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(device)
    model.eval()

    counts = {"train": 0, "valid": 0, "test": 0, "boxes_fruit": 0, "boxes_trunk": 0, "boxes_weed": 0}
    for sp, sp_frames in splits:
        for img_p in sp_frames:
            pil_img = Image.open(img_p).convert("RGB")
            w, h = pil_img.size
            inputs = processor(images=pil_img, text=TEACHER_PROMPTS, return_tensors="pt").to(device)
            with torch.no_grad():
                outputs = model(**inputs)
            res = processor.post_process_grounded_object_detection(
                outputs,
                inputs.input_ids,
                threshold=box_thresh,
                text_threshold=text_thresh,
                target_sizes=[(h, w)],
            )[0]

            lines: List[str] = []
            for score, label, box in zip(res["scores"], res["labels"], res["boxes"]):
                lbl = label.lower()
                if "pomegranate" in lbl or "fruit" in lbl:
                    cid = 0
                    counts["boxes_fruit"] += 1
                elif "trunk" in lbl or "tree" in lbl:
                    cid = 1
                    counts["boxes_trunk"] += 1
                elif "weed" in lbl:
                    cid = 2
                    counts["boxes_weed"] += 1
                else:
                    continue
                x1, y1, x2, y2 = [float(v) for v in box.tolist()]
                bw = max(0.0, (x2 - x1) / w)
                bh = max(0.0, (y2 - y1) / h)
                area = bw * bh
                if area < 0.0002 or area > 0.65:
                    continue
                cx = max(0.0, min(1.0, (x1 + x2) / (2.0 * w)))
                cy = max(0.0, min(1.0, (y1 + y2) / (2.0 * h)))
                lines.append(_box_to_pose_line(cid, cx, cy, bw, bh))

            dst_img = out_root / sp / "images" / f"real_{img_p.name}"
            dst_lbl = out_root / sp / "labels" / f"real_{img_p.stem}.txt"
            shutil.copy2(img_p, dst_img)
            dst_lbl.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            counts[sp] += 1

    print("[OK] Real orchard contiguous labeling:", counts)
    return counts


def merge_pg_yolo_as_pose(pg_root: Path, out_root: Path) -> Dict[str, int]:
    """Merge PG-YOLO-Dataset (class 0 = pomegranate_fruit) into pose format."""
    print(f"[2/4] Merging PG-YOLO-Dataset from {pg_root}...")
    merged = {"train": 0, "valid": 0, "test": 0}
    for sp_src, sp_dst in [("train", "train"), ("valid", "valid"), ("val", "valid"), ("test", "test")]:
        candidates = [
            (pg_root / "images" / sp_src, pg_root / "labels" / sp_src),
            (pg_root / sp_src / "images", pg_root / sp_src / "labels"),
        ]
        for img_dir, lbl_dir in candidates:
            if not img_dir.exists():
                continue
            for img_p in img_dir.glob("*.*"):
                if img_p.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                    continue
                lbl_p = lbl_dir / f"{img_p.stem}.txt"
                lines: List[str] = []
                if lbl_p.exists():
                    for raw in lbl_p.read_text(encoding="utf-8").splitlines():
                        parts = raw.strip().split()
                        if len(parts) >= 5:
                            cx, cy, w, h = [float(x) for x in parts[1:5]]
                            lines.append(_box_to_pose_line(0, cx, cy, w, h))
                shutil.copy2(img_p, out_root / sp_dst / "images" / f"pg_{img_p.name}")
                (out_root / sp_dst / "labels" / f"pg_{img_p.stem}.txt").write_text(
                    "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
                )
                merged[sp_dst] += 1
    print("[OK] Merged PG-YOLO:", merged)
    return merged


def add_hard_negatives(neg_dir: Path, out_root: Path):
    """Add hard negatives (bare soil, etc.) with empty label files."""
    if not neg_dir.exists():
        return
    for img_p in neg_dir.glob("*.*"):
        if img_p.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        for sp in ("train", "valid"):
            shutil.copy2(img_p, out_root / sp / "images" / f"neg_{img_p.name}")
            (out_root / sp / "labels" / f"neg_{img_p.stem}.txt").write_text("", encoding="utf-8")


def write_pose_yaml(out_root: Path) -> Path:
    yaml_path = out_root / "phase4_pose.yaml"
    cfg = {
        "path": str(out_root.resolve()),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "kpt_shape": [1, 3],
        "names": CLASS_NAMES,
    }
    yaml_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return yaml_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-frames", default="/workspace/phase4/raw_frames")
    parser.add_argument("--pg-root", default="/workspace/phase4/PG-YOLO-Dataset")
    parser.add_argument("--neg-dir", default="/workspace/phase4/negative")
    parser.add_argument("--dataset-out", default="/workspace/phase4/dataset")
    parser.add_argument("--run-out", default="/workspace/phase4/runs")
    parser.add_argument("--model", default="yolo11x-pose.pt")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--skip-autolabel", action="store_true")
    args = parser.parse_args()

    out_root = Path(args.dataset_out)
    if not args.skip_autolabel:
        autolabel_real_frames_contiguous(Path(args.raw_frames), out_root)
    else:
        print("[1/4] Skipping Grounding-DINO autolabel (already verified).")
    merge_pg_yolo_as_pose(Path(args.pg_root), out_root)
    add_hard_negatives(Path(args.neg_dir), out_root)
    yaml_path = write_pose_yaml(out_root)

    from ultralytics import YOLO

    print(f"[3/4] Training {args.model} @ imgsz={args.imgsz}, batch={args.batch}, epochs={args.epochs}...")
    mdl = YOLO(args.model)
    mdl.train(
        data=str(yaml_path),
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        device=0,
        workers=12,
        patience=25,
        cos_lr=True,
        close_mosaic=15,
        mosaic=1.0,
        mixup=0.15,
        copy_paste=0.15,
        hsv_h=0.015,
        hsv_s=0.6,
        hsv_v=0.4,
        degrees=8.0,
        translate=0.1,
        scale=0.5,
        project=args.run_out,
        name="phase4_yolo11x_pose",
        exist_ok=True,
    )

    best_pt = Path(args.run_out) / "phase4_yolo11x_pose" / "weights" / "best.pt"
    best_mdl = YOLO(str(best_pt))

    print("[4/4] Evaluating on validation and frozen real-orchard test splits...")
    val_metrics = best_mdl.val(data=str(yaml_path), split="val", imgsz=args.imgsz)
    test_metrics = best_mdl.val(data=str(yaml_path), split="test", imgsz=args.imgsz)

    onnx_path = best_mdl.export(format="onnx", imgsz=args.imgsz, simplify=True)
    sha = hashlib.sha256(best_pt.read_bytes()).hexdigest()

    report = {
        "model": args.model,
        "imgsz": args.imgsz,
        "names": best_mdl.names,
        "best_pt_sha256": sha,
        "onnx_path": str(onnx_path),
        "val": {
            "box_mAP50": round(float(val_metrics.box.map50), 4),
            "box_mAP50_95": round(float(val_metrics.box.map), 4),
            "precision": round(float(val_metrics.box.mp), 4),
            "recall": round(float(val_metrics.box.mr), 4),
            "pose_mAP50": round(float(val_metrics.pose.map50), 4) if hasattr(val_metrics, "pose") else None,
            "per_class_ap50": {
                best_mdl.names[i]: round(float(ap), 4)
                for i, ap in enumerate(val_metrics.box.ap50)
            },
        },
        "frozen_real_test": {
            "box_mAP50": round(float(test_metrics.box.map50), 4),
            "box_mAP50_95": round(float(test_metrics.box.map), 4),
            "precision": round(float(test_metrics.box.mp), 4),
            "recall": round(float(test_metrics.box.mr), 4),
            "pose_mAP50": round(float(test_metrics.pose.map50), 4) if hasattr(test_metrics, "pose") else None,
        },
    }
    rep_path = Path(args.run_out) / "evaluation_report_phase4.json"
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("[PHASE 4 REPORT]", json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
