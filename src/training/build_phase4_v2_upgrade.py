#!/usr/bin/env python3
"""
Phase 4.1 Upgrade Pipeline on MI300X:
  1. Qwen2.5-VL-32B-Instruct Root-Collar Keypoint Refiner for trunk_base (kpt_shape=[1,3])
  2. CropAndWeed (harpreetsahota/CropAndWeed) weed_cluster merge (2,000 train + 300 valid)
  3. Fourier Domain Adaptation (FDA) Amplitude-Mix synthesis (1,500 domain-randomized copies)
  4. Warm-start YOLOv11x-Pose fine-tuning from Phase 4 best.pt + ONNX export + eval
"""

import argparse
import hashlib
import json
import random
import re
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

ARABLE_CROP_SUBSTRINGS = (
    "maize", "sugar beet", "soybean", "sunflower", "potato", "pea", "bean",
    "pumpkin", "wheat", "barley", "oat", "rye", "rape", "clover", "alfalfa",
    "carrot", "onion", "tomato", "pepper", "cabbage", "lettuce", "spinach",
)


def _is_weed_label(label: str) -> bool:
    low = (label or "").strip().lower()
    if not low or "unknown" in low:
        return False
    return not any(crop in low for crop in ARABLE_CROP_SUBSTRINGS)


def _parse_xy_1000(text: str) -> Optional[Tuple[float, float]]:
    nums = re.findall(r"\d+(?:\.\d+)?", text)
    if len(nums) >= 2:
        x = float(nums[0])
        y = float(nums[1])
        if 0.0 <= x <= 1000.0 and 0.0 <= y <= 1000.0:
            return x / 1000.0, y / 1000.0
    return None


@torch.inference_mode()
def refine_trunk_keypoints_vlm(dataset_dir: Path, vlm_model_id: str, report_path: Path) -> Dict[str, int]:
    """Use Qwen2.5-VL-32B-Instruct to locate exact trunk-meets-soil root-collar keypoints."""
    print(f"[4.1-A] Loading {vlm_model_id} for root-collar keypoint refinement...")
    processor = AutoProcessor.from_pretrained(vlm_model_id)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        vlm_model_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()

    stats = {"trunk_boxes": 0, "vlm_refined": 0, "fallback": 0}
    prompt = (
        "This crop shows the lower woody trunk of a pomegranate tree meeting the orchard soil. "
        "Identify the exact root-collar point where the trunk base touches the ground. "
        "Reply ONLY with two integers x,y in [0, 1000] normalized to this cropped image (example: 512,840)."
    )

    for sp in ("train", "valid", "test"):
        lbl_dir = dataset_dir / sp / "labels"
        img_dir = dataset_dir / sp / "images"
        if not lbl_dir.exists():
            continue
        for lbl_p in sorted(lbl_dir.glob("real_*.txt")):
            lines = [ln.strip() for ln in lbl_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if not any(ln.startswith("1 ") for ln in lines):
                continue
            img_p = next((img_dir / f"{lbl_p.stem}{ext}" for ext in (".jpg", ".jpeg", ".png") if (img_dir / f"{lbl_p.stem}{ext}").exists()), None)
            if img_p is None:
                continue
            img = Image.open(img_p).convert("RGB")
            W, H = img.size
            new_lines: List[str] = []

            for ln in lines:
                parts = ln.split()
                cid = int(parts[0])
                if cid != 1 or len(parts) < 5:
                    new_lines.append(ln)
                    continue
                stats["trunk_boxes"] += 1
                cx, cy, bw, bh = [float(v) for v in parts[1:5]]
                x1 = max(0, int((cx - bw * 0.8) * W))
                y1 = max(0, int((cy - bh * 0.6) * H))
                x2 = min(W, int((cx + bw * 0.8) * W))
                y2 = min(H, int((cy + bh * 0.9) * H))
                crop = img.crop((x1, y1, max(x1 + 16, x2), max(y1 + 16, y2)))

                messages = [{"role": "user", "content": [{"type": "image", "image": crop}, {"type": "text", "text": prompt}]}]
                text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                inputs = processor(text=[text], images=[crop], padding=True, return_tensors="pt").to(model.device)
                out_ids = model.generate(**inputs, max_new_tokens=16, do_sample=False)
                ans = processor.batch_decode(out_ids[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0].strip()
                parsed = _parse_xy_1000(ans)

                if parsed is not None:
                    rx, ry = parsed
                    kx = max(0.0, min(1.0, (x1 + rx * (x2 - x1)) / W))
                    ky = max(0.0, min(1.0, (y1 + ry * (y2 - y1)) / H))
                    stats["vlm_refined"] += 1
                else:
                    kx = cx
                    ky = min(1.0, cy + bh * 0.48)
                    stats["fallback"] += 1
                new_lines.append(f"1 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f} {kx:.6f} {ky:.6f} 2")

            lbl_p.write_text("\n".join(new_lines) + "\n", encoding="utf-8")

    del model
    torch.cuda.empty_cache()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print("[OK] Root-collar keypoints refined:", stats)
    return stats


def merge_crop_and_weed(dataset_dir: Path, max_train: int = 2000, max_val: int = 300) -> Dict[str, int]:
    """Download weed-rich CropAndWeed samples and merge as class 2 (weed_cluster)."""
    print("[4.1-B] Merging CropAndWeed (harpreetsahota/CropAndWeed)...")
    samples_path = hf_hub_download("harpreetsahota/CropAndWeed", "samples.json", repo_type="dataset")
    raw = json.load(open(samples_path, encoding="utf-8"))
    samples = raw.get("samples", raw) if isinstance(raw, dict) else raw

    candidates: List[Tuple[str, List[str]]] = []
    for s in samples:
        fp = s.get("filepath", "")
        dets = (s.get("ground_truth") or {}).get("detections") or []
        lines: List[str] = []
        for d in dets:
            if not _is_weed_label(d.get("label", "")):
                continue
            bbox = d.get("bounding_box") or []
            if len(bbox) != 4:
                continue
            x_tl, y_tl, bw, bh = [float(v) for v in bbox]
            if bw * bh < 0.0004 or bw <= 0 or bh <= 0:
                continue
            cx = max(0.0, min(1.0, x_tl + bw / 2.0))
            cy = max(0.0, min(1.0, y_tl + bh / 2.0))
            lines.append(f"2 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f} 0.000000 0.000000 0")
        if len(lines) >= 2 and fp.startswith("data/"):
            candidates.append((fp, lines))

    rng = random.Random(42)
    rng.shuffle(candidates)
    selected = candidates[: max_train + max_val]
    splits = [("train", fp, lns) for fp, lns in selected[:max_train]] + [
        ("valid", fp, lns) for fp, lns in selected[max_train : max_train + max_val]
    ]

    def _fetch_one(item: Tuple[str, str, List[str]]) -> str:
        sp, fp, lns = item
        local_p = hf_hub_download("harpreetsahota/CropAndWeed", fp, repo_type="dataset")
        stem = "caw_" + Path(fp).stem
        shutil.copy2(local_p, dataset_dir / sp / "images" / f"{stem}.jpg")
        (dataset_dir / sp / "labels" / f"{stem}.txt").write_text("\n".join(lns) + "\n", encoding="utf-8")
        return sp

    counts = {"train": 0, "valid": 0}
    with ThreadPoolExecutor(max_workers=12) as ex:
        for sp in ex.map(_fetch_one, splits):
            counts[sp] += 1
    print("[OK] Merged CropAndWeed:", counts)
    return counts


def _fda_swap(src_bgr: np.ndarray, trg_bgr: np.ndarray, beta: float = 0.08) -> np.ndarray:
    """Fourier Domain Adaptation: swap low-frequency amplitude spectrum from target to source."""
    h, w = src_bgr.shape[:2]
    trg_resized = cv2.resize(trg_bgr, (w, h), interpolation=cv2.INTER_LINEAR)

    src_f = np.fft.fft2(src_bgr.astype(np.float32), axes=(0, 1))
    trg_f = np.fft.fft2(trg_resized.astype(np.float32), axes=(0, 1))

    src_amp, src_pha = np.abs(src_f), np.angle(src_f)
    trg_amp = np.abs(trg_f)

    src_amp_shift = np.fft.fftshift(src_amp, axes=(0, 1))
    trg_amp_shift = np.fft.fftshift(trg_amp, axes=(0, 1))

    bh, bw = max(1, int(h * beta)), max(1, int(w * beta))
    cy, cx = h // 2, w // 2
    src_amp_shift[cy - bh : cy + bh, cx - bw : cx + bw, :] = trg_amp_shift[
        cy - bh : cy + bh, cx - bw : cx + bw, :
    ]

    mixed_amp = np.fft.ifftshift(src_amp_shift, axes=(0, 1))
    mixed_f = mixed_amp * np.exp(1j * src_pha)
    out = np.fft.ifft2(mixed_f, axes=(0, 1)).real
    return np.clip(out, 0, 255).astype(np.uint8)


def generate_fda_amplitude_mix(dataset_dir: Path, num_samples: int = 1500) -> int:
    """Synthesize FDA Amplitude-Mix domain-generalized training images (preserving exact labels)."""
    print(f"[4.1-C] Generating {num_samples} FDA Amplitude-Mix training samples...")
    img_dir = dataset_dir / "train" / "images"
    lbl_dir = dataset_dir / "train" / "labels"

    all_imgs = [p for p in sorted(img_dir.glob("*.*")) if not p.name.startswith("fda_") and not p.name.startswith("neg_")]
    rng = random.Random(123)
    sources = rng.sample(all_imgs, min(num_samples, len(all_imgs)))
    created = 0

    for idx, src_p in enumerate(sources):
        lbl_p = lbl_dir / f"{src_p.stem}.txt"
        if not lbl_p.exists() or not lbl_p.read_text(encoding="utf-8").strip():
            continue
        trg_p = rng.choice(all_imgs)
        src_bgr = cv2.imread(str(src_p))
        trg_bgr = cv2.imread(str(trg_p))
        if src_bgr is None or trg_bgr is None:
            continue
        beta = rng.uniform(0.05, 0.11)
        fda_bgr = _fda_swap(src_bgr, trg_bgr, beta=beta)
        out_stem = f"fda_{idx:04d}_{src_p.stem}"
        cv2.imwrite(str(img_dir / f"{out_stem}.jpg"), fda_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        shutil.copy2(lbl_p, lbl_dir / f"{out_stem}.txt")
        created += 1

    print(f"[OK] FDA Amplitude-Mix created {created} domain-generalized samples.")
    return created


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", default="/workspace/phase4/dataset")
    parser.add_argument("--init-weights", default="/workspace/phase4/runs/phase4_yolo11x_pose/weights/best.pt")
    parser.add_argument("--run-out", default="/workspace/phase4/runs")
    parser.add_argument("--vlm-model", default="Qwen/Qwen2.5-VL-32B-Instruct")
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--skip-prep", action="store_true")
    args = parser.parse_args()

    dataset_dir = Path(args.dataset_dir)
    run_out = Path(args.run_out)

    if not args.skip_prep:
        refine_trunk_keypoints_vlm(dataset_dir, args.vlm_model, run_out / "vlm_keypoint_report_v2.json")
        merge_crop_and_weed(dataset_dir, max_train=2000, max_val=300)
        generate_fda_amplitude_mix(dataset_dir, num_samples=1500)
    else:
        print("[4.1] Skipping data prep (--skip-prep).")

    for cache_p in dataset_dir.rglob("*.cache"):
        cache_p.unlink(missing_ok=True)

    from ultralytics import YOLO

    print(f"[4.1-D] Fine-tuning YOLOv11x-Pose from {args.init_weights} for {args.epochs} epochs...")
    mdl = YOLO(args.init_weights)
    mdl.train(
        data=str(dataset_dir / "phase4_pose.yaml"),
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        lr0=0.002,
        lrf=0.01,
        device=0,
        workers=12,
        patience=12,
        cos_lr=True,
        close_mosaic=8,
        mosaic=0.8,
        mixup=0.10,
        copy_paste=0.10,
        hsv_h=0.015,
        hsv_s=0.6,
        hsv_v=0.4,
        degrees=8.0,
        translate=0.1,
        scale=0.5,
        project=str(run_out),
        name="phase4_v2_yolo11x_pose",
        exist_ok=True,
    )

    best_pt = run_out / "phase4_v2_yolo11x_pose" / "weights" / "best.pt"
    best_mdl = YOLO(str(best_pt))
    val_m = best_mdl.val(data=str(dataset_dir / "phase4_pose.yaml"), split="val", imgsz=args.imgsz, device=0)
    test_m = best_mdl.val(data=str(dataset_dir / "phase4_pose.yaml"), split="test", imgsz=args.imgsz, device=0)
    onnx_path = best_mdl.export(format="onnx", imgsz=args.imgsz, simplify=True)

    sha = hashlib.sha256(best_pt.read_bytes()).hexdigest()
    report = {
        "model": "yolo11x-pose (phase4_v2: CropAndWeed + VLM keypoints + FDA)",
        "imgsz": args.imgsz,
        "best_pt_sha256": sha,
        "onnx_path": str(onnx_path),
        "val": {
            "box_mAP50": round(float(val_m.box.map50), 4),
            "box_mAP50_95": round(float(val_m.box.map), 4),
            "precision": round(float(val_m.box.mp), 4),
            "recall": round(float(val_m.box.mr), 4),
            "pose_mAP50": round(float(val_m.pose.map50), 4) if getattr(val_m, "pose", None) else None,
            "per_class_ap50": {
                "pomegranate_fruit": round(float(val_m.box.ap50[0]), 4),
                "trunk_base": round(float(val_m.box.ap50[1]), 4),
                "weed_cluster": round(float(val_m.box.ap50[2]), 4),
            },
        },
        "frozen_real_test": {
            "box_mAP50": round(float(test_m.box.map50), 4),
            "box_mAP50_95": round(float(test_m.box.map), 4),
            "precision": round(float(test_m.box.mp), 4),
            "recall": round(float(test_m.box.mr), 4),
            "pose_mAP50": round(float(test_m.pose.map50), 4) if getattr(test_m, "pose", None) else None,
        },
    }
    (run_out / "evaluation_report_phase4_v2.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("[PHASE 4.1 REPORT]", json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
