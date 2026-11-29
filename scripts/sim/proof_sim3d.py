"""
Capture /sim3d next to the MuJoCo render at the EXACT same moment + save sample /sim/viz JSON.
"""

import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
import cv2
import numpy as np
from playwright.sync_api import sync_playwright

OUT_DIR = Path("output")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _req_json(url: str, body=None, timeout: float = 25.0):
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"} if data else {})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _get_mujoco_snapshot(url: str) -> np.ndarray:
    import requests
    buf = b""
    with requests.get(url, stream=True, timeout=10) as resp:
        for chunk in resp.iter_content(chunk_size=2048):
            if not chunk:
                continue
            buf += chunk
            s = buf.find(b"\xff\xd8")
            e = buf.find(b"\xff\xd9", s + 2) if s != -1 else -1
            if s != -1 and e != -1:
                arr = np.frombuffer(buf[s:e + 2], dtype=np.uint8)
                return cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if len(buf) > 800000:
                break
    raise RuntimeError("Failed to read JPEG frame from /sim/stream")


def main():
    env = os.environ.copy()
    env["PYTHONPATH"] = "."
    env["ORCHARD_SIM_CONFIG"] = "configs/sim_20tree_phase2a.json"
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "src.api.mission_server:app", "--host", "127.0.0.1", "--port", "8012"],
        env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    try:
        for _ in range(60):
            try:
                _req_json("http://127.0.0.1:8012/sim/viz")
                break
            except Exception:
                time.sleep(0.5)

        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True, args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-webgl"])
            page = browser.new_page(viewport={"width": 1280, "height": 760})
            page.goto("http://127.0.0.1:8012/sim3d", wait_until="domcontentloaded")
            page.wait_for_timeout(1500)
            _req_json("http://127.0.0.1:8012/sim/control", {"action": "start"})

            # Wait until robot is actively approaching/stopping at Tree 1 (skip initial PAUSED->BRAKE before start)
            t0 = time.monotonic()
            while (time.monotonic() - t0) < 40.0:
                v = _req_json("http://127.0.0.1:8012/sim/viz")
                if v["meta"]["running"] and v["robot"]["x"] >= 1.25 and v["brain"]["state"] in ("BRAKE", "VERIFY", "ALIGN"):
                    break
                if v["robot"]["x"] >= 1.75:
                    break
                time.sleep(0.1)

            # Pause so MuJoCo and /sim3d freeze at the EXACT same moment
            _req_json("http://127.0.0.1:8012/sim/control", {"action": "pause"})
            page.wait_for_timeout(800)

            viz_snap = _req_json("http://127.0.0.1:8012/sim/viz")
            (OUT_DIR / "sample_sim_viz.json").write_text(json.dumps(viz_snap, indent=2), encoding="utf-8")

            sim3d_png = OUT_DIR / "_tmp_sim3d.png"
            page.screenshot(path=str(sim3d_png), full_page=False)
            browser.close()

        mj_img = _get_mujoco_snapshot("http://127.0.0.1:8012/sim/stream")
        s3d_img = cv2.imread(str(OUT_DIR / "_tmp_sim3d.png"))
        # Resize MuJoCo (follow+onboard 1280x480) to match height 760 for clean side-by-side proof
        th = s3d_img.shape[0]
        mj_resized = cv2.resize(mj_img, (int(mj_img.shape[1] * th / mj_img.shape[0]), th))
        # Add concise moment labels
        lbl = f"t={viz_snap['meta']['sim_time']}s x={viz_snap['robot']['x']}m state={viz_snap['brain']['state']}"
        cv2.putText(s3d_img, f"/sim3d ({lbl})", (16, th - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(mj_resized, f"MuJoCo render ({lbl})", (16, th - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        combined = np.hstack([s3d_img, mj_resized])
        out_path = OUT_DIR / "sim3d_vs_mujoco_side_by_side.png"
        cv2.imwrite(str(out_path), combined)
        (OUT_DIR / "_tmp_sim3d.png").unlink(missing_ok=True)
        print(f"Saved {out_path}", flush=True)
    finally:
        proc.terminate()
        proc.wait(timeout=5)


if __name__ == "__main__":
    main()
