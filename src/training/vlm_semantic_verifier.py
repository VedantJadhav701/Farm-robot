#!/usr/bin/env python3
"""
Hybrid Vision Teacher — Stage 1B: VLM Semantic Verifier (Qwen2.5-VL-32B-Instruct).

Grounding-DINO (~233M) provides high-recall, continuous bounding-box proposals.
Qwen2.5-VL-32B-Instruct provides strong semantic verification to prune
Grounding-DINO false positives on ambiguous orchard classes:
  - Class 1: trunk_base (rejects irrigation pipes, wooden stakes, shadows)
  - Class 2: weed_cluster (rejects fallen leaves, canopy foliage, bare soil)
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List

import torch
from PIL import Image, ImageDraw
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration


PROMPTS = {
    1: (
        "Look at the object inside the red bounding box. Is this genuinely the woody trunk "
        "or base of a pomegranate tree near or touching the orchard ground (and NOT an "
        "irrigation pipe, wooden stake, shadow, or isolated upper twig)? Reply ONLY with YES or NO."
    ),
    2: (
        "Look at the vegetation inside the red bounding box. Is this genuinely weeds or "
        "grass growing on the orchard floor/soil (and NOT tree canopy foliage, fruit, or bare dirt)? "
        "Reply ONLY with YES or NO."
    ),
}


def _crop_with_box(img: Image.Image, cx: float, cy: float, bw: float, bh: float) -> Image.Image:
    W, H = img.size
    x1 = max(0, int((cx - bw / 2.0) * W))
    y1 = max(0, int((cy - bh / 2.0) * H))
    x2 = min(W, int((cx + bw / 2.0) * W))
    y2 = min(H, int((cy + bh / 2.0) * H))

    pad_x = max(48, int((x2 - x1) * 0.45))
    pad_y = max(48, int((y2 - y1) * 0.45))
    cx1 = max(0, x1 - pad_x)
    cy1 = max(0, y1 - pad_y)
    cx2 = min(W, x2 + pad_x)
    cy2 = min(H, y2 + pad_y)

    crop = img.crop((cx1, cy1, cx2, cy2)).convert("RGB")
    draw = ImageDraw.Draw(crop)
    draw.rectangle([x1 - cx1, y1 - cy1, x2 - cx1, y2 - cy1], outline=(255, 40, 40), width=3)

    max_side = max(crop.size)
    if max_side > 448:
        scale = 448.0 / max_side
        crop = crop.resize((max(32, int(crop.width * scale)), max(32, int(crop.height * scale))))
    return crop


@torch.inference_mode()
def verify_box(model, processor, crop: Image.Image, cid: int) -> bool:
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": crop},
                {"type": "text", "text": PROMPTS[cid]},
            ],
        }
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[crop], padding=True, return_tensors="pt").to(model.device)
    out_ids = model.generate(**inputs, max_new_tokens=4, do_sample=False)
    gen_ids = out_ids[:, inputs.input_ids.shape[1]:]
    ans = processor.batch_decode(gen_ids, skip_special_tokens=True)[0].strip().upper()
    return ans.startswith("YES")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", default="/workspace/phase4/dataset")
    parser.add_argument("--vlm-model", default="Qwen/Qwen2.5-VL-32B-Instruct")
    parser.add_argument("--report-out", default="/workspace/phase4/runs/vlm_verifier_report.json")
    args = parser.parse_args()

    dataset_dir = Path(args.dataset_dir)
    print(f"[VLM-1/2] Loading {args.vlm_model} in bfloat16 for semantic verification...")
    processor = AutoProcessor.from_pretrained(args.vlm_model)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.vlm_model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()

    stats: Dict[str, Dict[str, int]] = {
        "trunk_base": {"total": 0, "kept": 0, "rejected": 0},
        "weed_cluster": {"total": 0, "kept": 0, "rejected": 0},
        "fruit_passthrough": {"total": 0},
    }

    for sp in ("train", "valid", "test"):
        lbl_dir = dataset_dir / sp / "labels"
        img_dir = dataset_dir / sp / "images"
        if not lbl_dir.exists():
            continue
        lbl_files = sorted(lbl_dir.glob("real_*.txt"))
        print(f"[VLM-2/2] Verifying {len(lbl_files)} real frames in split={sp}...")
        for idx, lbl_p in enumerate(lbl_files, 1):
            raw_lines = [ln.strip() for ln in lbl_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if not raw_lines:
                continue
            img_p = None
            for ext in (".jpg", ".jpeg", ".png"):
                cand = img_dir / f"{lbl_p.stem}{ext}"
                if cand.exists():
                    img_p = cand
                    break
            if img_p is None:
                continue

            img = Image.open(img_p).convert("RGB")
            kept_lines: List[str] = []
            for ln in raw_lines:
                parts = ln.split()
                if len(parts) < 5:
                    continue
                cid = int(parts[0])
                if cid == 0:
                    stats["fruit_passthrough"]["total"] += 1
                    kept_lines.append(ln)
                    continue
                if cid not in PROMPTS:
                    kept_lines.append(ln)
                    continue

                key = "trunk_base" if cid == 1 else "weed_cluster"
                stats[key]["total"] += 1
                cx, cy, bw, bh = [float(v) for v in parts[1:5]]
                crop = _crop_with_box(img, cx, cy, bw, bh)
                if verify_box(model, processor, crop, cid):
                    stats[key]["kept"] += 1
                    kept_lines.append(ln)
                else:
                    stats[key]["rejected"] += 1

            lbl_p.write_text("\n".join(kept_lines) + ("\n" if kept_lines else ""), encoding="utf-8")
            if idx % 100 == 0:
                print(f"  [{sp}] {idx}/{len(lbl_files)} -> {stats}")

    for cache_p in dataset_dir.rglob("*.cache"):
        cache_p.unlink(missing_ok=True)

    rep_p = Path(args.report_out)
    rep_p.parent.mkdir(parents=True, exist_ok=True)
    rep_p.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print("[OK] VLM semantic verification complete:", json.dumps(stats))


if __name__ == "__main__":
    main()
