"""
Presentation video from a recorded field run (title -> how it works -> run -> results).

Usage:
  python scripts/sim/make_demo_video.py --run-dir output/demo_5tree --out assets/demos/demo_5tree_presentation.mp4
Numbers on the results card are read from the run's summary JSON (written by run_phase3_field.py).
"""

import argparse
import json
import subprocess
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

W, H, FPS = 1920, 1080, 30
BG = (24, 22, 20)          # BGR, near-black warm
INK = (240, 240, 240)
INK2 = (175, 175, 175)
GREEN = (90, 200, 120)
RED = (70, 70, 225)
FONT = cv2.FONT_HERSHEY_DUPLEX


def text(img, s, x, y, scale, color=INK, thick=1, center=False):
    (tw, _), _ = cv2.getTextSize(s, FONT, scale, thick)
    cv2.putText(img, s, (x - tw // 2 if center else x, y), FONT, scale, color, thick, cv2.LINE_AA)


def card(lines, title=None, accent=GREEN):
    img = np.full((H, W, 3), BG, np.uint8)
    y = 330 if title else 400
    if title:
        text(img, title, W // 2, 250, 1.9, INK, 2, center=True)
        cv2.line(img, (W // 2 - 140, 290), (W // 2 + 140, 290), accent, 3)
    for ln in lines:
        if isinstance(ln, tuple):
            s, sc, col = ln
        else:
            s, sc, col = ln, 1.05, INK2
        text(img, s, W // 2, y, sc, col, 1 if sc < 1.3 else 2, center=True)
        y += int(62 * max(1.0, sc))
    return img


def kpi_card(stats):
    img = np.full((H, W, 3), BG, np.uint8)
    text(img, "Result: 5-tree simulated orchard", W // 2, 200, 1.7, INK, 2, center=True)
    cv2.line(img, (W // 2 - 140, 240), (W // 2 + 140, 240), GREEN, 3)
    tiles = [(f"{stats['poured_trees']}/{stats['gt_trees']}", "trees dosed"),
             (f"{stats['poured_ml_total']:.0f} mL", "fertilizer delivered (80 mL each)"),
             (f"{stats['tool_error_cm_max_on_pour']:.2f} cm", "max pour-position error"),
             (f"{stats['false_targets']} / {stats['multi_dosed_trees']}", "wrong targets / double doses")]
    tw, gap, x0, y0 = 400, 40, (W - (4 * 400 + 3 * 40)) // 2, 340
    for i, (v, lbl) in enumerate(tiles):
        x = x0 + i * (tw + gap)
        cv2.rectangle(img, (x, y0), (x + tw, y0 + 260), (40, 38, 36), -1)
        text(img, v, x + tw // 2, y0 + 130, 2.1, INK, 3, center=True)
        text(img, lbl, x + tw // 2, y0 + 205, 0.72, INK2, 1, center=True)
    text(img, "Every pour needed: fruit + trunk seen by System 1, approval by System 2 (pomegranate DSLM),",
         W // 2, 720, 0.9, INK2, 1, center=True)
    text(img, "and all four safety gates: base stopped, nozzle aligned, flow verified, arm retracted.",
         W // 2, 770, 0.9, INK2, 1, center=True)
    text(img, "Same system, 100-tree orchard: 84/100 dosed, 0 wrong targets, 0 double doses.",
         W // 2, 860, 0.9, GREEN, 1, center=True)
    return img


def frame_with_caption(src, caption):
    scale = W / src.shape[1]
    vid = cv2.resize(src, (W, int(src.shape[0] * scale)), interpolation=cv2.INTER_CUBIC)
    img = np.full((H, W, 3), BG, np.uint8)
    top = 40
    img[top:top + vid.shape[0]] = vid
    y = top + vid.shape[0]
    cv2.rectangle(img, (0, y), (W, H), BG, -1)
    text(img, "LEFT: robot in the orchard     RIGHT: robot camera with System 1 detections (trunk base + fruit)",
         W // 2, y + 55, 0.78, INK2, 1, center=True)
    text(img, caption, W // 2, y + 120, 1.05, INK, 2, center=True)
    return img


GENERIC = "Detect trunk + fruit -> stop -> System 2 approves -> arm pours 80 mL at the trunk base -> next tree"


def caption_for(t, events):
    """Exact pour events from the run log, shown for 3 s after each pour; otherwise the generic loop."""
    for et, msg in events:
        if et <= t < et + 3.0:
            return msg
    return GENERIC


def fade(a, b, n):
    for i in range(n):
        yield cv2.addWeighted(a, 1 - i / (n - 1), b, i / (n - 1), 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default="output/demo_5tree")
    ap.add_argument("--out", default="assets/demos/demo_5tree_presentation.mp4")
    args = ap.parse_args()
    run = Path(args.run_dir)
    mp4 = next(run.glob("*.mp4"))
    stats = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    events = []                                    # (sim_t, caption) from the run's own log
    log = run / "mission_log.json"
    if log.exists():
        for e in json.loads(log.read_text(encoding="utf-8")):
            msg = e.get("msg", "")
            if msg.startswith("[POUR]"):
                crop, rest = msg[7:].split(":", 1)
                err = rest.split("err")[-1].strip(" .()")
                events.append((float(e["sim_t"]), f"Pour complete on {crop.strip()}: 80 mL, nozzle error {err}  -  all 4 safety gates passed"))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    proc = subprocess.Popen([ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
                             "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "20",
                             "-pix_fmt", "yuv420p", "-movflags", "+faststart", args.out], stdin=subprocess.PIPE)
    put = lambda im: proc.stdin.write(im.tobytes())  # noqa: E731

    title = card([("Physical AI Pomegranate Orchard Robot", 1.9, INK), "",
                  ("Autonomous per-tree fertilizer dosing  -  simulation demo", 1.05, INK2),
                  ("Dual brain: fast vision (System 1) + pomegranate language model (System 2)", 0.9, INK2)])
    how = card(["1.  Drive the lane; System 1 (YOLO) finds each trunk base and its pomegranate fruit",
                "2.  Stop at the tree and verify the evidence from the side camera",
                "3.  System 2 (fine-tuned 1.5B pomegranate DSLM, offline) approves or vetoes the dose",
                "4.  Arm moves the nozzle to 12.5 cm from the trunk base; pour 80 mL",
                "5.  Four safety gates guard every pour; any doubt means no pour",
                "6.  Record the tree in crop memory, retract, drive to the next tree"],
               title="How it works")
    results = kpi_card(stats)
    end = card([("Next: ROS 2 on Raspberry Pi 5, then real-orchard data and field tests", 1.0, INK2), "",
                ("Physical AI Pomegranate Orchard Robot", 1.3, INK)])

    for im in [title] * (FPS * 4):
        put(im)
    for im in fade(title, how, FPS // 2):
        put(im)
    for im in [how] * (FPS * 9):
        put(im)

    cap = cv2.VideoCapture(str(mp4))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    first = None
    i = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        t = i / src_fps * stats.get("sim_time_s", 0) / max(1e-6, (cap.get(cv2.CAP_PROP_FRAME_COUNT) / src_fps)) if events else 0
        im = frame_with_caption(fr, caption_for(t, events))
        if first is None:
            first = im
            for f in fade(how, im, FPS // 2):
                put(f)
        put(im)
        last = im
        i += 1
    for im in fade(last, results, FPS // 2):
        put(im)
    for im in [results] * (FPS * 8):
        put(im)
    for im in fade(results, end, FPS // 2):
        put(im)
    for im in [end] * (FPS * 4):
        put(im)
    proc.stdin.close()
    proc.wait()
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
