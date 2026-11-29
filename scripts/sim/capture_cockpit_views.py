"""Capture real browser screenshots of /sim across all 4 camera views."""

import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from playwright.sync_api import sync_playwright

OUT_DIR = Path("output")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    env = os.environ.copy()
    env["PYTHONPATH"] = "."
    env["ORCHARD_SIM_CONFIG"] = "configs/sim_20tree_phase2a.json"
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "src.api.mission_server:app", "--host", "127.0.0.1", "--port", "8011"],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        for _ in range(60):
            try:
                if urllib.request.urlopen("http://127.0.0.1:8011/sim/scene", timeout=2).status == 200:
                    break
            except Exception:
                time.sleep(0.5)

        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True, args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-webgl"])
            page = browser.new_page(viewport={"width": 1440, "height": 920})
            page.goto("http://127.0.0.1:8011/sim", wait_until="domcontentloaded")
            page.wait_for_timeout(2500)
            page.click("button:has-text('Start')")
            page.wait_for_timeout(4500)

            for btn_id, fname in [
                ("#camFOLLOW", "cockpit_view_follow.png"),
                ("#camFIELD", "cockpit_view_field.png"),
                ("#camTOP", "cockpit_view_top.png"),
                ("#camROBOT", "cockpit_view_robot.png"),
            ]:
                page.click(btn_id)
                page.wait_for_timeout(700)
                page.screenshot(path=str(OUT_DIR / fname), full_page=False)
                print(f"Saved {OUT_DIR / fname}", flush=True)
            browser.close()
    finally:
        proc.terminate()
        proc.wait(timeout=5)


if __name__ == "__main__":
    main()
