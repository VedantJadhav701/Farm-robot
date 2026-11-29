"""
Requirement 5 Proof: Run the same seed with /sim3d open vs closed,
reporting runtime speed and any change in results.
"""

import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from playwright.sync_api import sync_playwright


def _get_json(url: str, body=None, timeout: float = 15.0) -> dict:
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"} if data else {})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def run_seed(seed: int, with_viewer_open: bool, port: int) -> dict:
    print(f"Starting seed={seed} viewer_open={with_viewer_open} on port {port}...", flush=True)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        cfg_path = Path(tmp) / "cfg.json"
        cfg_path.write_text(json.dumps({
            "weights_path": "models/sim_yolo/best_sim_seg.pt",
            "require_yolo": True,
            "require_llm": True,
            "confidence_threshold": 0.70,
            "nms_conf": 0.22,
            "world_seed": seed,
            "n_rows": 1,
            "trees_per_row": 3,
            "memory_db_path": f"{tmp}/db.sqlite",
            "memory_json_dir": f"{tmp}/json",
        }), encoding="utf-8")

        env = os.environ.copy()
        env["PYTHONPATH"] = "."
        env["ORCHARD_SIM_CONFIG"] = str(cfg_path)
        log_f = open(Path(tmp) / "uvicorn.log", "w", encoding="utf-8")
        proc = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "src.api.mission_server:app", "--host", "127.0.0.1", "--port", str(port)],
            env=env, stdout=log_f, stderr=subprocess.STDOUT,
        )
        pw = None
        browser = None
        try:
            for _ in range(30):
                try:
                    _get_json(f"http://127.0.0.1:{port}/sim/viz", timeout=15.0)
                    break
                except Exception:
                    time.sleep(0.5)

            if with_viewer_open:
                pw = sync_playwright().start()
                browser = pw.chromium.launch(headless=True, args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-webgl"])
                page = browser.new_page(viewport={"width": 1280, "height": 760})
                page.goto(f"http://127.0.0.1:{port}/sim3d", wait_until="domcontentloaded")
                page.wait_for_timeout(1200)

            t0 = time.perf_counter()
            _get_json(f"http://127.0.0.1:{port}/sim/control", {"action": "start"}, timeout=15.0)

            stops = 0
            prev_phase = ""
            viz_last = None
            last_hb = t0
            while (time.perf_counter() - t0) < 800.0:
                viz_last = _get_json(f"http://127.0.0.1:{port}/sim/viz", timeout=10.0)
                st = viz_last["brain"]["state"]
                msg = viz_last["brain"]["message"]
                if prev_phase != "VERIFY" and st == "VERIFY":
                    stops += 1
                prev_phase = st
                if (time.perf_counter() - last_hb) >= 15.0:
                    print(f"  [hb viewer={with_viewer_open}] t={viz_last['meta']['sim_time']}s x={viz_last['robot']['x']}m state={st} stops={stops}", flush=True)
                    last_hb = time.perf_counter()
                if "[FIELD COMPLETE]" in msg or "[STALL_FAULT]" in msg or "[INSTABILITY_FAULT]" in msg:
                    break
                time.sleep(0.2)
            dt = time.perf_counter() - t0
            st_final = _get_json(f"http://127.0.0.1:{port}/sim/state", timeout=30.0)
            return {
                "viewer_open": with_viewer_open,
                "seed": seed,
                "trees_per_row": 3,
                "wall_s": round(dt, 2),
                "sim_time": viz_last["meta"]["sim_time"],
                "phase": st_final["phase"],
                "stops": stops,
                "trees_poured": st_final["trees_poured"],
                "trees_skipped": st_final["trees_skipped"],
                "delivered_ml": viz_last["mission"]["delivered_ml"],
            }
        finally:
            if browser is not None:
                browser.close()
            if pw is not None:
                pw.stop()
            proc.terminate()
            proc.wait(timeout=5)
            log_f.close()
            if Path(tmp, "uvicorn.log").exists():
                txt = Path(tmp, "uvicorn.log").read_text(encoding="utf-8", errors="ignore")
                if "Traceback" in txt or "Error" in txt:
                    print(f"SERVER LOG EXCERPT (viewer={with_viewer_open}):\n{txt[-1200:]}", flush=True)


if __name__ == "__main__":
    closed_res = run_seed(42, with_viewer_open=False, port=8014)
    print("CLOSED:", json.dumps(closed_res), flush=True)
    open_res = run_seed(42, with_viewer_open=True, port=8015)
    print("OPEN:", json.dumps(open_res), flush=True)
    Path("output/sim3d_open_vs_closed.json").write_text(json.dumps({"closed": closed_res, "open": open_res}, indent=2))
