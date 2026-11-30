"""
Phase 3 — Full-Field Autonomous Run (n_rows x trees_per_row, serpentine)
========================================================================
Drives the exact LiveOrchardSimEngine control loop headless (no wall-clock pacing),
records an MP4 (Follow view | robot camera + YOLO) with a HUD, and writes a per-tree
report. Ground truth is used ONLY here, after the fact, to score the brain's own
crop memory — never fed to System 1/2.

Usage:
  python scripts/sim/run_phase3_field.py --config configs/sim_100tree_phase3.json
"""

import argparse
import csv
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np

from src.memory import CropMemoryStore, CropStatus
from src.sim.live_sim_engine import LiveOrchardSimEngine
from src.sim.sim_config import load_sim_config

TERMINAL = ("FIELD COMPLETE", "STALL_FAULT", "INSTABILITY_FAULT", "E-STOP")


def _commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/sim_100tree_phase3.json")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--max-sim-s", type=float, default=7200.0)
    ap.add_argument("--frame-stride", type=int, default=2, help="write every Nth 30 Hz sim frame")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--no-mp4", action="store_true")
    args = ap.parse_args()

    os.environ["ORCHARD_SIM_CONFIG"] = args.config
    cfg = load_sim_config(args.config)
    tag = f"phase3_{cfg.n_rows}x{cfg.trees_per_row}_s{cfg.world_seed}"
    out_dir = Path(args.out_dir or f"output/{tag}")
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    commit = _commit()

    eng = LiveOrchardSimEngine(config=cfg)
    # Fresh, run-local crop memory so the report reflects only this mission
    eng.memory_store = CropMemoryStore(db_path=str(out_dir / "crop_memory.db"), json_dir=str(out_dir / "crop_records"))
    eng.crop_registry.memory = eng.memory_store
    eng.reset_simulation(keep_running=False, clear_memory=False)
    eng.mode = "AUTO"

    # Read-only instrumentation: full log + every per-tree outcome with the S2 decision at that moment
    full_log, outcomes = [], []
    orig_log, orig_audit = eng._log, eng._add_audit_row

    def log_hook(msg):
        full_log.append({"sim_t": round(float(eng.data.time), 2), "msg": msg})
        orig_log(msg)

    def audit_hook(tree_id, outcome, dose_ml, servo_cm, gates, s2_conf):
        auth = eng._active_auth
        outcomes.append({
            "sim_t": round(float(eng.data.time), 2), "visit": tree_id, "row_id": eng.row_id,
            "crop_id": eng.active_crop_id, "outcome": outcome, "dose_ml": round(float(dose_ml), 2),
            "tool_error_cm": servo_cm, "gates": gates, "s2_conf": round(float(s2_conf), 3),
            "s2_reason": auth.decision_reasoning if auth else None,
            "trunk_est_xyz": list(eng._last_linked_trunk_xyz) if eng._last_linked_trunk_xyz else None,
            "rover_xy": [round(float(eng.data.qpos[0]), 3), round(float(eng.data.qpos[1]), 3)],
        })
        orig_audit(tree_id, outcome, dose_ml, servo_cm, gates, s2_conf)

    eng._log, eng._add_audit_row = log_hook, audit_hook

    writer = None
    hud_h = 84
    if not args.no_mp4:
        writer = cv2.VideoWriter(str(out_dir / f"{tag}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (1280, 480 + hud_h))

    stops, prev_phase, t_wall0, n_frames = [], eng.phase, time.monotonic(), 0
    with eng._lock:
        eng.running = True
        eng.phase = "DRIVE"
        eng._mission_start_mono = time.monotonic()
    last_event = ""
    while float(eng.data.time) < args.max_sim_s:
        with eng._lock:
            eng._render_one_frame_locked(step_physics=True)
        n_frames += 1
        phase = eng.phase
        if prev_phase != "VERIFY" and phase == "VERIFY":
            stops.append({"row_id": eng.row_id, "x": round(float(eng.data.qpos[0]), 3), "crop_id": eng.active_crop_id})
        prev_phase = phase
        for e in reversed(full_log[-6:]):
            if any(k in e["msg"] for k in ("[SKIP", "[POUR]", "[RECHECK]", "[NAV]", "[REVIEW]", "[ABORT]")):
                last_event = e["msg"]
                break
        if writer is not None and (n_frames % args.frame_stride == 0 or phase in TERMINAL):
            panel = cv2.imdecode(np.frombuffer(eng.get_latest_jpeg(), dtype=np.uint8), cv2.IMREAD_COLOR)
            hud = np.full((hud_h, 1280, 3), (18, 22, 28), dtype=np.uint8)
            err = f"{eng._ibvs_error_cm:.1f}cm" if eng._ibvs_error_cm is not None else "n/a"
            flow = f"{eng._poured_flow_ml:.0f}mL" if (eng._pumping_active or eng._poured_flow_ml > 0) else "n/a"
            cv2.putText(hud, f"Commit {commit} | Seed {cfg.world_seed} ({cfg.n_rows}x{cfg.trees_per_row}) | Phase 3 | "
                             f"S1 {Path(cfg.weights_path).name} | S2 {cfg.slm_model}",
                        (14, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (100, 255, 160), 1, cv2.LINE_AA)
            cv2.putText(hud, f"{eng.row_id} {'+x' if eng._heading > 0 else '-x'} | {phase} | {eng.active_crop_id or '-'} | "
                             f"x={eng.data.qpos[0]:.2f} y={eng.data.qpos[1]:.2f} | Poured {eng.trees_poured} | "
                             f"Skipped {eng.trees_skipped} | Err {err} | Flow {flow} | t={eng.data.time:.0f}s",
                        (14, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (230, 240, 245), 1, cv2.LINE_AA)
            cv2.putText(hud, f"Event: {last_event[:125]}", (14, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (180, 200, 210), 1, cv2.LINE_AA)
            writer.write(np.vstack([hud, panel]))
        if n_frames % 900 == 0:
            print(f"[{time.monotonic() - t_wall0:7.0f}s wall] sim={eng.data.time:7.1f}s {eng.row_id} {phase:14s} "
                  f"poured={eng.trees_poured} skipped={eng.trees_skipped} stops={len(stops)}", flush=True)
        if phase in TERMINAL:
            break
    if writer is not None:
        writer.release()
    wall_s = time.monotonic() - t_wall0

    # ── Per-tree report (GT used for scoring only) ─────────────────────────
    gt_trees = [o for o in eng._world_info["objects"] if o.kind == "pomegranate_tree"]
    crops = eng.memory_store.get_all_by_field("F01")
    out_by_crop = {}
    for o in outcomes:
        if o["crop_id"]:
            out_by_crop.setdefault(o["crop_id"], []).append(o)
    skip_uncertain = [e for e in full_log if e["msg"].startswith("[SKIP_UNCERTAIN]")]

    def nearest_crop(gt):
        best, bd = None, 9.0
        for c in crops:
            pos = c.trunk_base_m or c.position_m
            d = float(np.hypot(pos[0] - gt.trunk_base_m[0], pos[1] - gt.trunk_base_m[1]))
            if d < bd:
                best, bd = c, d
        return (best, bd) if bd <= 0.60 else (None, None)

    rows, matched_crop_ids = [], set()
    for gt in gt_trees:
        c, d = nearest_crop(gt)
        row = {"gt_tree": gt.obj_id, "row_id": gt.row_id, "gt_x": gt.trunk_base_m[0], "gt_y": gt.trunk_base_m[1],
               "n_fruits_gt": len(gt.fruit_positions_m)}
        if c is None:
            unc = [e for e in skip_uncertain if f"x={gt.trunk_base_m[0]:.2f}"[:5] in e["msg"]]
            row.update({"crop_id": None, "status": "missed", "trunk_err_cm": None, "dose_ml": 0.0,
                        "detail": unc[0]["msg"] if unc else "never registered (no trunk+fruit 3D evidence)"})
        else:
            matched_crop_ids.add(c.crop_id)
            visits = out_by_crop.get(c.crop_id, [])
            last = visits[-1] if visits else {}
            row.update({
                "crop_id": c.crop_id, "status": c.status.value, "trunk_err_cm": round(d * 100.0, 2),
                "dose_ml": round(c.total_dose_ml, 2), "doses_count": c.total_doses_count, "visits": len(visits),
                "tool_error_cm": last.get("tool_error_cm"), "gates": last.get("gates"),
                "s2_conf": last.get("s2_conf"), "detail": last.get("s2_reason"),
            })
        rows.append(row)
    false_targets = [c.crop_id for c in crops if c.crop_id not in matched_crop_ids]

    poured = [r for r in rows if r["status"] in (CropStatus.DOSED.value, CropStatus.COMPLETED.value)]
    errs = sorted(r["trunk_err_cm"] for r in rows if r["trunk_err_cm"] is not None)
    tool = sorted(float(r["tool_error_cm"]) for r in poured if r.get("tool_error_cm") is not None)
    stop_ids = [s["crop_id"] for s in stops if s["crop_id"]]
    summary = {
        "commit": commit, "seed": cfg.world_seed, "rows": cfg.n_rows, "trees_per_row": cfg.trees_per_row,
        "vision_model": cfg.weights_path, "slm_model": cfg.slm_model, "slm_backend": eng.brain.backend,
        "final_phase": eng.phase, "rows_completed": eng.row_idx + (1 if eng.phase == "FIELD COMPLETE" else 0),
        "sim_time_s": round(float(eng.data.time), 1), "wall_time_s": round(wall_s, 1), "frames": n_frames,
        "gt_trees": len(gt_trees), "registered_crops": len(crops), "false_targets": len(false_targets),
        "stops": len(stops), "unique_stops": len(set(stop_ids)), "double_stops": len(stop_ids) - len(set(stop_ids)),
        "poured_trees": len(poured), "poured_ml_total": round(sum(r["dose_ml"] for r in poured), 1),
        "multi_dosed_trees": sum(1 for r in rows if r.get("doses_count", 0) > 1),
        "missed_trees": sum(1 for r in rows if r["status"] == "missed"),
        "status_counts": {s: sum(1 for r in rows if r["status"] == s) for s in sorted({r["status"] for r in rows})},
        "trunk_3d_err_cm_p50": errs[len(errs) // 2] if errs else None,
        "trunk_3d_err_cm_p95": errs[int(0.95 * (len(errs) - 1))] if errs else None,
        "tool_error_cm_max_on_pour": tool[-1] if tool else None,
        "mp4": None if args.no_mp4 else str((out_dir / f"{tag}.mp4").resolve()),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "per_tree_report.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    (out_dir / "visits.json").write_text(json.dumps(outcomes, indent=2), encoding="utf-8")
    (out_dir / "mission_log.json").write_text(json.dumps(full_log, indent=2), encoding="utf-8")
    (out_dir / "false_targets.json").write_text(json.dumps(false_targets, indent=2), encoding="utf-8")
    with open(out_dir / "per_tree_report.csv", "w", newline="", encoding="utf-8") as f:
        keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
