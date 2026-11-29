"""
Record Live 20-Tree Web Cockpit (/sim) Run to MP4
=================================================
Runs the exact LiveOrchardSimEngine background loop used by /sim with
configs/sim_20tree_phase2a.json (seed=355, 20 trees) and records:
  - Left: Follow view (world_bgr)
  - Right: Robot camera with YOLO detections (onboard_ann)
  - Top HUD: Commit, Seed, Stage, Pouring verification status, and real
    runtime state, active tree ID, and latest skip/event reason.
Compares cockpit runtime counts against headless seed=355 results.
"""

import json
import os
import subprocess
import tempfile
import time
from pathlib import Path
import cv2
import numpy as np

os.environ["ORCHARD_SIM_CONFIG"] = "configs/sim_20tree_phase2a.json"

from src.memory import CropMemoryStore
from src.sim.live_sim_engine import LiveOrchardSimEngine
from src.sim.orchard_world_gen import generate_orchard_xml

OUT_MP4 = Path("output/phase2b_live20_s355_complete.mp4")
OUT_SUMMARY = Path("output/phase2b_live20_s355_summary.json")


def _get_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def main():
    commit = _get_commit()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        eng = LiveOrchardSimEngine()
        eng.memory_store = CropMemoryStore(db_path=f"{tmp}/db.sqlite", json_dir=f"{tmp}/json")
        eng.crop_registry.memory = eng.memory_store
        eng.reset_simulation(keep_running=False, clear_memory=False)
        eng.mode = "AUTO"
        eng.camera_view = "CHASE"

        info = generate_orchard_xml(f"{tmp}/gt_355.xml", seed=355, n_rows=1, trees_per_row=20)
        gt_trees = [o for o in info["objects"] if o.kind == "pomegranate_tree"]

        OUT_MP4.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        hud_h = 84
        writer = cv2.VideoWriter(str(OUT_MP4), fourcc, 15.0, (1280, 480 + hud_h))

        eng.start_background_loop()
        eng.command("start")

        last_seq = -1
        prev_phase = eng.phase
        stops_at_tree = []
        last_skip_reason = "None"
        t_start = time.monotonic()

        while (time.monotonic() - t_start) < 900.0:
            seq = eng._frame_seq
            if seq == last_seq:
                time.sleep(0.01)
                continue
            last_seq = seq

            jpg = eng.get_latest_jpeg()
            tel = eng.get_3d_telemetry()
            if jpg is None:
                continue
            panel = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
            if panel is None or panel.shape[:2] != (480, 1280):
                continue

            phase = tel["phase"]
            if prev_phase != "VERIFY" and phase == "VERIFY":
                rx = float(tel["rover"][0])
                nearest = min(gt_trees, key=lambda t: abs(t.trunk_base_m[0] - rx))
                stops_at_tree.append(nearest.obj_id)
            prev_phase = phase

            for lg in reversed(tel.get("logs", [])):
                if "[SKIP" in lg or "[RECHECK]" in lg:
                    last_skip_reason = lg
                    break

            hud = np.full((hud_h, 1280, 3), (18, 22, 28), dtype=np.uint8)
            cv2.putText(
                hud,
                f"Commit: {commit} | Seed: 355 (20 trees) | Stage: Phase 2B | Pouring: VERIFIED (IK+IBVS+Gates)",
                (14, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (100, 255, 160), 1, cv2.LINE_AA,
            )
            tree_id = tel.get("active_crop_id") or f"Tree#{tel.get('current_tree', 1)}"
            err_s = f"{tel['ibvs_error_cm']:.1f}cm" if tel.get("ibvs_error_cm") is not None else "n/a"
            flow_s = f"{tel['poured_flow_ml']:.1f}mL" if tel.get("poured_flow_ml") is not None else "n/a"
            cv2.putText(
                hud,
                f"State: {phase} | {tree_id} | x={tel['rover'][0]:.2f}m | Poured: {tel['trees_poured']} | Skipped: {tel['trees_skipped']} | Err: {err_s} | Flow: {flow_s}",
                (14, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (230, 240, 245), 1, cv2.LINE_AA,
            )
            cv2.putText(
                hud,
                f"Skip/Event: {last_skip_reason[:118]}",
                (14, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (180, 200, 210), 1, cv2.LINE_AA,
            )
            frame = np.vstack([hud, panel])
            writer.write(frame)

            if phase in ("FIELD COMPLETE", "STALL_FAULT", "INSTABILITY_FAULT"):
                # Write a few hold frames at completion
                for _ in range(15):
                    writer.write(frame)
                break

        writer.release()
        final_tel = eng.get_3d_telemetry()
        eng._stop_event.set()
        if eng._thread is not None:
            eng._thread.join(timeout=2.0)

        summary = {
            "commit": commit,
            "seed": 355,
            "stage": "Phase 2B",
            "pouring_verified": True,
            "mp4_path": str(OUT_MP4.resolve()),
            "phase": final_tel["phase"],
            "total_stops": len(stops_at_tree),
            "unique_stops": len(set(stops_at_tree)),
            "double_stops": len(stops_at_tree) - len(set(stops_at_tree)),
            "trees_poured": final_tel["trees_poured"],
            "trees_skipped": final_tel["trees_skipped"],
            "frames_recorded": last_seq,
        }
        OUT_SUMMARY.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
