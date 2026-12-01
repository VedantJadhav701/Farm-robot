"""
Sim YOLO11n-seg v2: classic + realistic hedgerow farms (lane-centre views)
=========================================================================
Why: the v1 sim model (models/sim_yolo/best_sim_seg.pt) was trained only on trunks ~0.85 m
away on bare soil. From a hedgerow lane centre (trunks ~2-2.5 m away, taller canopy, grass,
trellis posts) it found only 2 confident trunks in 40 frames, so mapping failed.

Dataset (exact MuJoCo segmentation labels, same classes/ids as v1):
  - classic grid views: the v1 generator, unchanged (keeps the dosing-distance skill)
  - hedgerow farms: random_farm_layout seeds, interior lane centres, heading +x and -x,
    both side cameras, lateral (+/-0.35 m) and yaw (+/-4 deg) jitter. Trellis posts are present
    but NOT labelled, so they are learned as background (posts were mapped as trees).
Splits: farm seeds 1001-1024 train, 1025-1028 val, 1029-1031 held-out test (never trained).
Fine-tunes from v1 and writes models/sim_yolo/best_sim_seg_v2.pt (v1 and the real-field
model models/phase4_v2/best_phase4_v2.pt are never overwritten).
"""

import json
import random
import shutil
import sys
from pathlib import Path

import cv2
import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import scripts.sim.build_and_train_sim_seg as v1  # noqa: E402
from src.sim.farm_layout import random_farm_layout  # noqa: E402
from src.sim.orchard_world_gen import generate_orchard_xml  # noqa: E402

DATASET_DIR = Path("data/sim_yolo_dataset_v2")
FARM_SPLITS = {"train": range(1001, 1025), "val": range(1025, 1029), "test_farm": range(1029, 1032)}


def farm_views(seeds, split, save_samples=False):
    img_dir, lbl_dir = DATASET_DIR / "images" / split, DATASET_DIR / "labels" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    stats = {}
    for seed in seeds:
        rng = random.Random(seed)
        lay = random_farm_layout(seed, 3, row_length_m=rng.uniform(14.0, 20.0))
        xml = DATASET_DIR / f"farm_{seed}.xml"
        info = generate_orchard_xml(str(xml), seed=seed, layout=lay, ground="grass", map_znear=0.01, map_zfar=8.0)
        m = mujoco.MjModel.from_xml_path(str(xml))
        d = mujoco.MjData(m)
        r = mujoco.Renderer(m, 480, 640)
        cams = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, c) for c in ("rover_orchard_cam", "rover_orchard_cam_right")]
        trees = [o for o in info["objects"] if o.kind == "pomegranate_tree"]
        st = {"images": 0, "trunk_masks": 0, "fruit_masks": 0, "neg_images": 0}
        step = 1.1 if split == "train" else 2.2
        for lane in lay.lanes_y[1:-1]:
            for heading in (0.0, np.pi):
                for x in np.arange(lay.x_range[0] + 1.0, lay.x_range[1] - 0.5, step):
                    y = lane + rng.uniform(-0.35, 0.35)
                    yaw = heading + np.radians(rng.uniform(-4.0, 4.0))
                    d.qpos[0], d.qpos[1] = x, y
                    d.qpos[3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
                    mujoco.mj_forward(m, d)
                    for ci, cam in enumerate(cams):
                        r.disable_segmentation_rendering()
                        r.update_scene(d, camera=cam)
                        bgr = cv2.cvtColor(r.render(), cv2.COLOR_RGB2BGR)
                        r.enable_segmentation_rendering()
                        r.update_scene(d, camera=cam)
                        gid = r.render()[:, :, 0]
                        r.disable_segmentation_rendering()
                        lines = []
                        for tr in trees:
                            tg = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, g) for g in tr.trunk_geom_names]
                            tmask = np.isin(gid, [g for g in tg if g >= 0])
                            if int(tmask.sum()) >= 60:
                                poly = v1._mask_to_yolo_polygon(tmask)
                                if poly:
                                    lines.append("3 " + " ".join(f"{v:.5f}" for v in poly))
                                    st["trunk_masks"] += 1
                            for fg in tr.fruit_geom_names:
                                fmask = gid == mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, fg)
                                if int(fmask.sum()) >= 35:
                                    poly = v1._mask_to_yolo_polygon(fmask)
                                    if poly:
                                        lines.append("0 " + " ".join(f"{v:.5f}" for v in poly))
                                        st["fruit_masks"] += 1
                        tag = f"farm{seed}_y{lane:.1f}_h{int(heading > 0)}_x{x:.1f}_c{ci}"
                        ip, lp = img_dir / f"{tag}.jpg", lbl_dir / f"{tag}.txt"
                        cv2.imwrite(str(ip), bgr)
                        lp.write_text("\n".join(lines), encoding="utf-8")
                        v1._validate_sample(ip, lp, bgr)
                        st["images"] += 1
                        st["neg_images"] += int(not lines)
                        if save_samples and st["images"] in (7, 40) and lines:
                            ov = bgr.copy()
                            for ln in lines:
                                pts = (np.array(ln.split()[1:], float).reshape(-1, 2) * [640, 480]).astype(np.int32)
                                cv2.polylines(ov, [pts], True, (0, 200, 255) if ln[0] == "3" else (0, 0, 255), 2)
                            Path("output/sim_seg_v2_samples").mkdir(parents=True, exist_ok=True)
                            cv2.imwrite(f"output/sim_seg_v2_samples/{split}_{tag}.jpg", ov)
        r.close()
        stats[seed] = st
    return stats


def main():
    if DATASET_DIR.exists():
        shutil.rmtree(DATASET_DIR)
    v1.DATASET_DIR = DATASET_DIR                       # classic views go into the v2 dataset
    summary = {
        "classic_train": v1.generate_split(v1.TRAIN_SEEDS, "train"),
        "classic_val": v1.generate_split(v1.VAL_SEEDS, "val"),
        "farm_train": farm_views(FARM_SPLITS["train"], "train", save_samples=True),
        "farm_val": farm_views(FARM_SPLITS["val"], "val"),
        "farm_test": farm_views(FARM_SPLITS["test_farm"], "test_farm"),
    }
    totals = {k: {f: sum(s[f] for s in v.values()) for f in ("images", "trunk_masks", "fruit_masks", "neg_images")}
              for k, v in summary.items()}
    print("DATASET TOTALS:", json.dumps(totals, indent=2), flush=True)
    Path("output/sim_seg_v2_dataset_summary.json").write_text(json.dumps({"totals": totals, "per_seed": summary}, indent=2))

    yaml_path = DATASET_DIR / "data.yaml"
    yaml_path.write_text(
        f"path: {DATASET_DIR.resolve().as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test_farm\n"
        "names:\n  0: pomegranate_fruit\n  1: pomegranate_flower\n  2: pomegranate_tree\n  3: trunk_base\n"
        "  4: weed_cluster\n  5: soil\n", encoding="utf-8")

    from ultralytics import YOLO
    proj = Path("runs/sim_seg").resolve()
    YOLO("models/sim_yolo/best_sim_seg.pt").train(
        data=str(yaml_path.resolve()), epochs=40, imgsz=640, batch=16, patience=12,
        project=str(proj), name="pomegranate_sim_seg_v2", exist_ok=True, verbose=False)
    shutil.copy2(proj / "pomegranate_sim_seg_v2/weights/best.pt", "models/sim_yolo/best_sim_seg_v2.pt")
    print("Saved models/sim_yolo/best_sim_seg_v2.pt", flush=True)


if __name__ == "__main__":
    main()
