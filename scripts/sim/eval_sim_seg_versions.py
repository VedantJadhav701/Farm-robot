"""
Compare sim YOLO versions on held-out images: per-class recall / precision at the
runtime gate (conf >= 0.70), matching predicted boxes to label-polygon boxes at IoU >= 0.3.

Usage:
  python scripts/sim/eval_sim_seg_versions.py --models models/sim_yolo/best_sim_seg.pt models/sim_yolo/best_sim_seg_v2.pt
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

CLASSES = {0: "pomegranate_fruit", 3: "trunk_base"}


def label_boxes(path: Path):
    out = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        v = ln.split()
        if not v:
            continue
        c, pts = int(v[0]), np.array(v[1:], float).reshape(-1, 2) * [640, 480]
        out.append((c, pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()))
    return out


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / max(1e-9, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def evaluate(weights, images, conf=0.70):
    from ultralytics import YOLO
    model = YOLO(weights)
    tp, fn, fp = defaultdict(int), defaultdict(int), defaultdict(int)
    for img in images:
        gts = label_boxes(img.parent.parent.parent / "labels" / img.parent.name / f"{img.stem}.txt")
        res = model.predict(str(img), conf=conf, verbose=False)[0]
        preds = [(int(c), *b) for c, b in zip(res.boxes.cls.tolist(), res.boxes.xyxy.tolist())]
        for cls in CLASSES:
            g = [x[1:] for x in gts if x[0] == cls]
            p = [x[1:] for x in preds if x[0] == cls]
            used = set()
            for gb in g:
                j = max(range(len(p)), key=lambda k: iou(gb, p[k]), default=None)
                if j is not None and j not in used and iou(gb, p[j]) >= 0.3:
                    used.add(j)
                    tp[cls] += 1
                else:
                    fn[cls] += 1
            fp[cls] += len(p) - len(used)
    return {CLASSES[c]: {"recall_pct": round(100 * tp[c] / max(1, tp[c] + fn[c]), 1),
                         "precision_pct": round(100 * tp[c] / max(1, tp[c] + fp[c]), 1),
                         "gt": tp[c] + fn[c]} for c in CLASSES}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--dataset", default="data/sim_yolo_dataset_v2")
    ap.add_argument("--out", default="output/sim_seg_versions_eval.json")
    args = ap.parse_args()
    root = Path(args.dataset) / "images"
    sets = {"held_out_farms": sorted((root / "test_farm").glob("*.jpg")),
            "classic_val": sorted(p for p in (root / "val").glob("*.jpg") if not p.name.startswith("farm"))}
    report = {Path(w).name: {name: evaluate(w, imgs) for name, imgs in sets.items()} for w in args.models}
    report["n_images"] = {k: len(v) for k, v in sets.items()}
    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
