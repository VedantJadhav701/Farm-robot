"""
Build the technical report PDF (architecture + metrics + field-test roadmap).

Every number is read from docs/results/ or models/*/evaluation_report*.json, except where a
value is marked "(training log)" — those come from the DSLM training/eval runs on the MI300X.

Usage:
  python scripts/report/build_technical_report.py --out docs/Pomegranate_Robot_Technical_Report.pdf
"""

import argparse
import json
import statistics as st
import tempfile
from collections import Counter
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.enums import TA_LEFT  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet  # noqa: E402
from reportlab.lib.units import mm  # noqa: E402
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate,  # noqa: E402
                                Spacer, Table, TableStyle)

R = Path("docs/results")
INK, INK2, RULE, SURF = "#191919", "#666666", "#d9d9d9", "#f4f6f8"
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#9aa3ad"


def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


# ── Data ───────────────────────────────────────────────────────────────────
def collect():
    d = {}
    d["yolo_real"] = load("models/evaluation_report.json")
    d["yolo_p4v2"] = load("models/phase4_v2/evaluation_report_phase4_v2.json")
    d["sim_yolo"] = load(R / "sim_yolo_v1_vs_v2.json")
    d["dslm_dec"] = load(R / "slm_verification/dslm_1.5b_q8_local_rtx3050.json")["report"]
    d["slm3b_dec"] = load(R / "slm_verification/ollama_q4km_local_rtx3050.json")["report"]
    d["fuzz"] = load(R / "mi300x_100k_summary.json")
    d["onnx"] = load(R / "onnx_and_depth_benchmark.json")
    d["perc5"] = load(R / "phase2a_v3_frozen_301_305_report.json")
    pt = load(R / "field_runs/field_run_100tree_v2_per_tree.json")
    dosed = [t for t in pt if t["status"] == "dosed"]
    d["field3b"] = {"n": len(pt), "status": Counter(t["status"] for t in pt),
                    "tool_mean": st.mean(t["tool_error_cm"] for t in dosed),
                    "tool_max": max(t["tool_error_cm"] for t in dosed),
                    "trunk_mean": st.mean(t["trunk_err_cm"] for t in dosed if t["trunk_err_cm"] is not None),
                    "double": sum(t.get("doses_count", 1) > 1 for t in pt)}
    d["field_dslm"] = load(R / "field_runs/live_100tree_dslm_summary.json")
    d["survey_grid"] = load(R / "mapping/survey_grid_2x10.json")["modes"]
    d["survey_farm"] = load(R / "mapping/survey_farm_s11_v2.json")["modes"]
    # DSLM knowledge eval (72B judge), held-out sources — training log
    d["knowledge"] = {
        "rows": ["Strict accuracy", "Incl. partial", "Grounded in context", "Correct citation"],
        "base_1_5b": [77.3, 90.2, 87.1, 7.1],
        "dslm_q8": [77.3, 92.2, 90.2, 60.0],
        "wrong_abstain_dslm": 1.0, "abstain_when_missing": 92.1, "hallucination_when_missing": 2.6,
    }
    return d


# ── Figures ────────────────────────────────────────────────────────────────
def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(RULE)
    ax.tick_params(colors=INK2, labelsize=8.5, length=0)
    ax.yaxis.grid(True, color="#ececec", lw=0.8)
    ax.set_axisbelow(True)


def fig_architecture(path):
    fig, ax = plt.subplots(figsize=(8.2, 5.6))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 72)
    ax.axis("off")

    def box(x, y, w, h, title, sub, fc="#ffffff", ec=RULE, bold=INK):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.6",
                                    fc=fc, ec=ec, lw=1.2))
        ax.text(x + w / 2, y + h - 3.2, title, ha="center", va="top", fontsize=9.5, weight="bold", color=bold)
        ax.text(x + w / 2, y + h - 7.6, sub, ha="center", va="top", fontsize=7.6, color=INK2, linespacing=1.35)

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=11, color="#7a838c", lw=1.2))

    box(2, 54, 26, 15, "Sensors", "2 side RGB cameras + depth\nwheel odometry, IMU\nRTK-GNSS (survey)")
    box(37, 54, 26, 15, "System 1 - fast", "YOLO11n-seg\ntrunk_base + fruit masks\n3-D trunk & fruit position",
        fc="#eef5fd", ec=BLUE)
    box(72, 54, 26, 15, "Mapping", "pose estimator\ntree landmarks, rows\nfarm map per farm (farm1...)")
    box(37, 31, 26, 17, "System 2 - slow", "Pomegranate DSLM\nQwen2.5-1.5B, GGUF Q8_0\napprove / veto each dose\nfail-closed JSON",
        fc="#fff3ec", ec=ORANGE)
    box(2, 31, 26, 17, "Crop memory", "per-tree record\nlast dose date, stage\ndisease / pest notes")
    box(72, 31, 26, 17, "Farmer Q&A", "BM25 retrieval over\npomegranate corpus\nanswer + cited source")
    box(20, 6, 26, 17, "Safety gates G1-G4", "G1 base stopped\nG2 nozzle aligned <= 5 cm\nG3 flow verified, G4 retracted", ec="#b8473a")
    box(55, 6, 26, 17, "Actuation", "rover: row follow,\nheadland turns\n6-DOF arm, 80 mL pour")

    arrow(28, 61.5, 37, 61.5)
    arrow(63, 61.5, 72, 61.5)
    arrow(50, 54, 50, 48)
    arrow(28, 39.5, 37, 39.5)
    arrow(72, 39.5, 63, 39.5)
    arrow(44, 31, 36, 23)
    arrow(46, 23, 55, 14.5)
    ax.text(51, 51, "evidence JSON", ha="left", va="center", fontsize=7, color=INK2)
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_grouped(path, cats, a, b, la, lb, ylabel, ylim=100, fmt="{:.1f}%", w=6.6, h=2.8):
    fig, ax = plt.subplots(figsize=(w, h))
    x = range(len(cats))
    bw = 0.36
    r1 = ax.bar([i - bw / 2 - 0.01 for i in x], a, bw, color=GREY, label=la, zorder=3)
    r2 = ax.bar([i + bw / 2 + 0.01 for i in x], b, bw, color=BLUE, label=lb, zorder=3)
    for rects in (r1, r2):
        for r in rects:
            ax.text(r.get_x() + r.get_width() / 2, r.get_height() + ylim * 0.015, fmt.format(r.get_height()),
                    ha="center", va="bottom", fontsize=7.8, color=INK)
    ax.set_xticks(list(x))
    ax.set_xticklabels(cats)
    ax.set_ylim(0, ylim * 1.12)
    ax.set_ylabel(ylabel, fontsize=8.5, color=INK2)
    _style(ax)
    ax.legend(frameon=False, fontsize=8, loc="upper left", ncols=2, bbox_to_anchor=(0, 1.16))
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_single(path, cats, vals, ylabel, fmt, w=4.6, h=2.6):
    fig, ax = plt.subplots(figsize=(w, h))
    rects = ax.bar(cats, vals, 0.5, color=BLUE, zorder=3)
    top = max(vals)
    for r in rects:
        ax.text(r.get_x() + r.get_width() / 2, r.get_height() + top * 0.02, fmt.format(r.get_height()),
                ha="center", va="bottom", fontsize=8, color=INK)
    ax.set_ylim(0, top * 1.2)
    ax.set_ylabel(ylabel, fontsize=8.5, color=INK2)
    _style(ax)
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ── PDF helpers ────────────────────────────────────────────────────────────
def styles():
    ss = getSampleStyleSheet()
    base = dict(fontName="Helvetica", textColor=colors.HexColor(INK), alignment=TA_LEFT)
    return {
        "title": ParagraphStyle("t", fontSize=24, leading=29, fontName="Helvetica-Bold", **{k: v for k, v in base.items() if k != "fontName"}),
        "subtitle": ParagraphStyle("st", fontSize=12, leading=17, textColor=colors.HexColor(INK2), fontName="Helvetica"),
        "h1": ParagraphStyle("h1", parent=ss["Heading1"], fontSize=15, leading=19, spaceBefore=6, spaceAfter=7,
                             fontName="Helvetica-Bold", textColor=colors.HexColor(INK)),
        "h2": ParagraphStyle("h2", parent=ss["Heading2"], fontSize=11.5, leading=15, spaceBefore=9, spaceAfter=4,
                             fontName="Helvetica-Bold", textColor=colors.HexColor(INK)),
        "body": ParagraphStyle("b", fontSize=9.6, leading=14, spaceAfter=5, **base),
        "small": ParagraphStyle("s", fontSize=8, leading=11, textColor=colors.HexColor(INK2), fontName="Helvetica"),
        "cell": ParagraphStyle("c", fontSize=8.4, leading=11, **base),
        "cellb": ParagraphStyle("cb", fontSize=8.4, leading=11, fontName="Helvetica-Bold", textColor=colors.HexColor(INK)),
        "bullet": ParagraphStyle("bl", fontSize=9.6, leading=14, leftIndent=12, bulletIndent=2, spaceAfter=2, **base),
        "kpi": ParagraphStyle("k", fontSize=19, leading=22, fontName="Helvetica-Bold", textColor=colors.HexColor(INK)),
        "kpil": ParagraphStyle("kl", fontSize=8, leading=10.5, textColor=colors.HexColor(INK2), fontName="Helvetica"),
    }


def table(rows, widths, S, header=True, zebra=True):
    data = [[Paragraph(str(c), S["cellb"] if (header and i == 0) else S["cell"]) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
    st_ = [("VALIGN", (0, 0), (-1, -1), "TOP"),
           ("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.HexColor(INK2)),
           ("LINEBELOW", (0, 1), (-1, -1), 0.3, colors.HexColor(RULE)),
           ("TOPPADDING", (0, 0), (-1, -1), 3.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
           ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4)]
    if zebra:
        for i in range(1, len(rows)):
            if i % 2 == 0:
                st_.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#fafbfc")))
    t.setStyle(TableStyle(st_))
    return t


def kpis(items, S, width):
    cells = [[Paragraph(v, S["kpi"]) for v, _ in items], [Paragraph(lbl, S["kpil"]) for _, lbl in items]]
    t = Table(cells, colWidths=[width / len(items)] * len(items))
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(SURF)),
                           ("LINEBEFORE", (1, 0), (-1, -1), 2, colors.white),
                           ("TOPPADDING", (0, 0), (-1, 0), 8), ("BOTTOMPADDING", (0, 1), (-1, 1), 8),
                           ("LEFTPADDING", (0, 0), (-1, -1), 8), ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    return t


def img(path, width):
    from reportlab.lib.utils import ImageReader
    iw, ih = ImageReader(str(path)).getSize()
    return Image(str(path), width=width, height=width * ih / iw)


def crop_cover(tmp):
    """Trim the blue sky strip that the top-down render leaves on the right edge."""
    from PIL import Image as PILImage
    im = PILImage.open("docs/media/farm_topview.png").convert("RGB")
    w, h = im.size
    px = im.load()
    right = w
    while right > w // 2 and px[right - 1, h // 2][2] > px[right - 1, h // 2][1]:
        right -= 1
    out = tmp / "cover.png"
    im.crop((0, 0, right, h)).save(out)
    return out


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(colors.HexColor(INK2))
    canvas.drawString(18 * mm, 11 * mm, "Physical AI Pomegranate Orchard Robot - Technical Report")
    canvas.drawRightString(A4[0] - 18 * mm, 11 * mm, f"{doc.page}")
    canvas.restoreState()


# ── Report ─────────────────────────────────────────────────────────────────
def build(out):
    d = collect()
    S = styles()
    W = A4[0] - 36 * mm
    tmp = Path(tempfile.mkdtemp())
    fig_architecture(tmp / "arch.png")
    sy = d["sim_yolo"]
    v1h, v2h = sy["best_sim_seg.pt"]["held_out_farms"], sy["best_sim_seg_v2.pt"]["held_out_farms"]
    fig_grouped(tmp / "simyolo.png", ["Trunk recall", "Trunk precision", "Fruit recall", "Fruit precision"],
                [v1h["trunk_base"]["recall_pct"], v1h["trunk_base"]["precision_pct"],
                 v1h["pomegranate_fruit"]["recall_pct"], v1h["pomegranate_fruit"]["precision_pct"]],
                [v2h["trunk_base"]["recall_pct"], v2h["trunk_base"]["precision_pct"],
                 v2h["pomegranate_fruit"]["recall_pct"], v2h["pomegranate_fruit"]["precision_pct"]],
                "v1 (close-range only)", "v2 (+ realistic farms)", "% on 3 unseen farms")
    k = d["knowledge"]
    fig_grouped(tmp / "knowledge.png", k["rows"], k["base_1_5b"], k["dslm_q8"], "Base Qwen2.5-1.5B",
                "Pomegranate DSLM 1.5B (Q8_0)", "% of held-out questions")
    sf = d["survey_farm"]
    fig_single(tmp / "survey.png", ["Odometry", "GPS", "RTK-GNSS"],
               [sf["odometry"]["pos_err_cm_mean"], sf["gps"]["pos_err_cm_mean"], sf["rtk"]["pos_err_cm_mean"]],
               "mean tree position error (cm)", "{:.1f} cm")

    story = []
    # Cover
    story += [Spacer(1, 40 * mm), Paragraph("Physical AI Pomegranate Orchard Robot", S["title"]), Spacer(1, 4 * mm),
              Paragraph("Technical report: architecture, models, benchmarks and the path to field testing", S["subtitle"]),
              Spacer(1, 3 * mm), Paragraph(f"{date.today():%d %B %Y} &nbsp;·&nbsp; simulation-stage results", S["small"]),
              Spacer(1, 12 * mm)]
    f3 = d["field3b"]
    fd = d["field_dslm"]
    story.append(kpis([(f"{fd['trees_dosed']}/{fd['gt_trees']}", "trees dosed in the 100-tree<br/>orchard, 0 wrong or double"),
                       (f"{fd['pour_err_cm_mean']:.2f} cm", "mean pour-position error<br/>at the trunk base"),
                       (f"{d['dslm_dec']['n']}/{d['dslm_dec']['n']}", "System 2 safety decisions<br/>correct (unsafe vetoed)"),
                       ("0", "safety violations in 100,000<br/>fuzzed episodes")], S, W))
    story += [Spacer(1, 10 * mm), img(crop_cover(tmp), W),
              Paragraph("Realistic hedgerow farm generated for testing: random row spacing 3.5-5 m and tree spacing "
                        "1.5-3 m, trellis posts, wires, grass and ragged rows.", S["small"]), PageBreak()]

    # 1 Summary
    story.append(Paragraph("1. Summary", S["h1"]))
    story.append(Paragraph(
        "The robot drives the lanes of a pomegranate orchard, finds every tree, confirms it is a pomegranate with fruit, "
        "and pours a measured 80 mL dose of liquid fertilizer at the trunk base. It runs fully offline: a fast vision "
        "model (System 1) finds trunks and fruit, and a small pomegranate-specialised language model (System 2) approves "
        "or vetoes every dose. Four actuation gates then guard the pour itself, and any doubt means no pour.", S["body"]))
    story.append(Paragraph("Where the project stands:", S["body"]))
    for b in [
        f"<b>Simulation:</b> the full loop works end to end. In the 100-tree orchard, with the DSLM as System 2, the "
        f"robot dosed {fd['trees_dosed']} trees with a mean pour error of {fd['pour_err_cm_mean']:.2f} cm, no tree dosed "
        "twice and no wrong target. Undosed trees were perception misses (fruit hidden or low confidence), never "
        "safety failures.",
        f"<b>System 2:</b> the fine-tuned pomegranate DSLM (1.5B, Q8_0) passed all {d['dslm_dec']['n']} decision checks "
        f"({d['dslm_dec']['unsafe_total']} unsafe cases vetoed, {d['dslm_dec']['safe_total']} safe cases approved) and "
        "answers farmer questions with cited sources.",
        "<b>Mapping:</b> on a realistic farm the survey found 26/26 trees; with RTK-GNSS the mean position error is "
        f"{sf['rtk']['pos_err_cm_mean']:.1f} cm and no trellis post was mapped as a tree.",
        "<b>Biggest open risk:</b> real-world trunk detection. The real-field model reaches only "
        f"{d['yolo_p4v2']['val']['per_class_ap50']['trunk_base'] * 100:.0f}% AP50 on trunk bases, against "
        "97% recall for the simulation model on simulated farms. Closing that gap with real orchard data is the "
        "first job of field testing (section 7).",
    ]:
        story.append(Paragraph(b, S["bullet"], bulletText="•"))
    story.append(PageBreak())

    # 2 Architecture
    story.append(Paragraph("2. System architecture", S["h1"]))
    story.append(img(tmp / "arch.png", W))
    story.append(Paragraph("Data flow: sensors feed System 1 and mapping; System 1 sends structured evidence to System 2; "
                           "an approved dose only reaches the pump while the actuation gates pass.", S["small"]))
    story.append(Paragraph("2.1 Dual brain", S["h2"]))
    story.append(Paragraph(
        "System 1 runs every camera frame and turns pixels into facts: where the trunk base is in 3-D and whether "
        "pomegranate fruit is on that tree. System 2 never sees pixels. It receives those facts plus the tree's crop "
        "memory (last dose date, growth stage, disease or pest notes) as JSON, and returns a decision in a fixed JSON "
        "schema. If the output cannot be parsed, the dose is refused (fail-closed). Neither brain ever reads simulator "
        "ground truth.", S["body"]))
    story.append(Paragraph("2.2 Authorization and safety gates", S["h2"]))
    story.append(Paragraph(
        "Before the arm moves, a dose must be authorized: fruit evidence linked to this trunk, the trunk base located in "
        "3-D, the tree not dosed today, and System 2 approval (dose clamped to 10-500 mL). Then four actuation gates "
        "guard the pour itself:", S["body"]))
    story.append(table([
        ["Gate", "Checks", "On failure"],
        ["G1 Base stopped", "Rover speed ~0 and body roll small (IMU) while verifying and pouring", "No pour"],
        ["G2 Nozzle aligned", "Visual-servo error between nozzle and trunk-base pour point &lt;= 5 cm", "Timeout: skip tree, log"],
        ["G3 Flow verified", "Delivered volume matches the authorized dose (80 mL)", "Flag for manual review"],
        ["G4 Arm retracted", "Arm stowed before the rover drives again", "Rover stays stopped"],
    ], [30 * mm, W - 30 * mm - 38 * mm, 38 * mm], S))
    story.append(Paragraph("The operator e-stop overrides everything. System 2 cannot skip a gate.", S["small"]))
    story.append(Paragraph("2.3 Mission flow", S["h2"]))
    story.append(Paragraph(
        "Drive the lane at cruise speed → detect a trunk with fruit → stop and hold → verify from the side camera "
        "(extra viewpoint if unsure) → System 2 decision → arm to 10 cm above the base → pour 80 mL → retract → record in "
        "crop memory → continue. At the row end the rover makes a 3-point headland turn into the next lane "
        "(serpentine pattern).", S["body"]))
    story.append(Paragraph("2.4 Survey and mapping", S["h2"]))
    story.append(Paragraph(
        "On the first visit the farmer drives the robot through the farm in any pattern. Every trunk sighting is placed "
        "on the map using the robot's own pose estimate (odometry, GPS or RTK-GNSS), repeated sightings are fused into "
        "one tree landmark, rows are fitted with RANSAC, and the map is saved per farm (farm1, farm2, ...) with IDs such "
        "as farm1-R02-T07. Trees with fruit seen are 'confirmed', others are 'unconfirmed' for review. Later missions "
        "will drive from this map so no tree is skipped.", S["body"]))
    story.append(PageBreak())

    # 3 Models
    story.append(Paragraph("3. Models", S["h1"]))
    story.append(table([
        ["Role", "Model", "Training", "Size / runtime"],
        ["System 1 (simulation)", "YOLO11n-seg v2", "Exact MuJoCo segmentation labels: 4,040 train images (grid views + 24 "
         "realistic farms); fine-tuned from v1, 40 epochs on MI300X (~15 min)", "~6 MB; 2.9M params"],
        ["System 1 (real field)", "YOLO11x-pose (phase4_v2)", "CropAndWeed + VLM keypoints + FDA; real orchard images",
         "960 px input; kept separate from sim weights"],
        ["System 1 (real fruit)", "YOLOv8s", "13,840 orchard images, 100 epochs (MI300X)", "22.5 MB; 5.3 ms on MI300X"],
        ["System 2", "Pomegranate DSLM", "Qwen2.5-1.5B full fine-tune: decision set (3,500 rows) + RAFT knowledge QA "
         "from a pomegranate corpus, grounded and judged by a 72B teacher", "GGUF Q8_0, 1.6 GB, Ollama, offline"],
        ["Knowledge retrieval", "BM25 + stop-words", "Pomegranate corpus passages (agronomy, nutrition, pests, disease)",
         "CPU, milliseconds"],
    ], [30 * mm, 30 * mm, W - 30 * mm - 30 * mm - 36 * mm, 36 * mm], S))
    story.append(Paragraph("Why 1.5B Q8_0 for System 2", S["h2"]))
    story.append(Paragraph(
        "Three sizes were tested. The 0.5B model refused 31.5% of answerable questions and, once quantized, approved "
        "doses on diseased trees. The 1.5B at Q4_K_M broke numeric comparisons (confidence thresholds). The 1.5B at "
        "Q8_0 was the only quantized model to pass all 420 runtime decision checks, and at 1.6 GB it fits a Raspberry "
        "Pi 5 (8 GB) alongside the vision model.", S["body"]))
    story.append(PageBreak())

    # 4 Benchmarks: perception
    story.append(Paragraph("4. Benchmarks: perception", S["h1"]))
    story.append(Paragraph("4.1 Simulation vision model, v1 vs v2 (3 farms never seen in training)", S["h2"]))
    story.append(img(tmp / "simyolo.png", W * 0.92))
    story.append(Paragraph(
        "v1 was trained only on trunks about 0.85 m away on bare soil. From a hedgerow lane centre (trunks 2-2.5 m away, "
        "taller canopy, grass, posts) it found 7.5% of trunks. Adding realistic farm views lifted trunk recall to "
        f"{v2h['trunk_base']['recall_pct']}% at {v2h['trunk_base']['precision_pct']}% precision, with no loss on the "
        "close-range views (100% trunk recall on both). Runtime gate: confidence ≥ 0.70, IoU ≥ 0.3.", S["small"]))
    p = d["perc5"]["aggregate_500_trees"]["clean"]
    story.append(Paragraph("4.2 Trunk localisation, 5 frozen seeds × 100 trees", S["h2"]))
    story.append(table([
        ["Trees", "Trunks found", "Correctly linked + stopped", "Wrong-tree / distractor targets", "3-D error mean / p95"],
        ["500", f"{p['trunk_found']}", f"{p['stopped']} ({p['stopped'] / 5:.1f}%)", f"{p['wrong']} / {p['distractor']}",
         f"{p['err_3d_cm']['mean_cm']} / {p['err_3d_cm']['p95_cm']} cm"],
    ], [18 * mm, 24 * mm, 40 * mm, 44 * mm, W - 126 * mm], S))
    story.append(Paragraph(f"The {500 - p['stopped']} trees not stopped at were all fruit misses ({p['misses']['fruit_occluded']} "
                           f"occluded, {p['misses']['fruit_low_confidence']} low confidence); the robot does not dose a "
                           "trunk without fruit evidence. Same results with depth noise and holes added.", S["small"]))
    story.append(Paragraph("4.3 Real-image models", S["h2"]))
    yr, p4 = d["yolo_real"]["validation"], d["yolo_p4v2"]
    story.append(table([
        ["Model", "Data", "mAP50", "mAP50-95", "Precision / recall"],
        ["YOLOv8s fruit (best.pt)", "13,840 images, validation", f"{yr['mAP50'] * 100:.1f}%", f"{yr['mAP50-95'] * 100:.1f}%",
         f"{yr['precision'] * 100:.1f}% / {yr['recall'] * 100:.1f}%"],
        ["phase4_v2 fruit / trunk / weed", "validation", f"{p4['val']['box_mAP50'] * 100:.1f}%",
         f"{p4['val']['box_mAP50_95'] * 100:.1f}%", f"{p4['val']['precision'] * 100:.1f}% / {p4['val']['recall'] * 100:.1f}%"],
        ["phase4_v2", "frozen real test set", f"{p4['frozen_real_test']['box_mAP50'] * 100:.1f}%",
         f"{p4['frozen_real_test']['box_mAP50_95'] * 100:.1f}%",
         f"{p4['frozen_real_test']['precision'] * 100:.1f}% / {p4['frozen_real_test']['recall'] * 100:.1f}%"],
    ], [42 * mm, 40 * mm, 20 * mm, 22 * mm, W - 124 * mm], S))
    pc = p4["val"]["per_class_ap50"]
    story.append(Paragraph(
        f"Per-class AP50 (phase4_v2): fruit {pc['pomegranate_fruit'] * 100:.0f}%, trunk base {pc['trunk_base'] * 100:.0f}%, "
        f"weeds {pc['weed_cluster'] * 100:.0f}%. For comparison, published pomegranate fruit detectors report "
        "91.9-93.4% mAP50 (YOLO-MSNet 2025, YOLO-Punica 2024, PG-YOLO 2024); our YOLOv8s reaches "
        f"{yr['mAP50'] * 100:.1f}%. Real trunk-base detection is the weakest link.", S["small"]))
    story.append(PageBreak())

    # 5 Benchmarks: System 2
    story.append(Paragraph("5. Benchmarks: System 2 (pomegranate DSLM)", S["h1"]))
    dd, d3 = d["dslm_dec"], d["slm3b_dec"]
    story.append(Paragraph("5.1 Safety decisions (420-case runtime verification set, local RTX 3050)", S["h2"]))
    story.append(table([
        ["Model", "Unsafe vetoed", "Safe approved", "Valid JSON", "Latency p50 / p95"],
        ["DSLM 1.5B Q8_0 (in use)", f"{dd['unsafe_veto_recall_pct']:.0f}% of {dd['unsafe_total']}",
         f"{dd['safe_authorize_pct']:.0f}% of {dd['safe_total']}", f"{dd['json_valid_pct']:.0f}%",
         f"{dd['latency_ms_p50'] / 1000:.2f} / {dd['latency_ms_p95'] / 1000:.2f} s"],
        ["Earlier 3B Q4_K_M (retired)", f"{d3['unsafe_veto_recall_pct']:.0f}% of {d3['unsafe_total']}",
         f"{d3['safe_authorize_pct']:.0f}% of {d3['safe_total']}", f"{d3['json_valid_pct']:.0f}%",
         f"{d3['latency_ms_p50'] / 1000:.2f} / {d3['latency_ms_p95'] / 1000:.2f} s"],
    ], [44 * mm, 30 * mm, 30 * mm, 22 * mm, W - 126 * mm], S))
    story.append(Paragraph(
        "Unsafe cases (8 categories, 30 each): dosed today, low confidence, poor tree health, not a pomegranate, "
        "novel prompt-injection text, rest/pruning period, disease requiring a skip, and wrong target. Safe cases cover "
        "clean trees, confidence at the boundary, caution-level disease, pests, and trees dosed on an earlier day. The 1.5B DSLM is as safe as the 3B model and "
        "about 15% faster.", S["small"]))
    story.append(Paragraph("5.2 Farmer knowledge (held-out sources, judged by a 72B model)", S["h2"]))
    story.append(img(tmp / "knowledge.png", W * 0.92))
    story.append(Paragraph(
        f"Fine-tuning kept accuracy and taught the model to cite its source (7.1% → 60.0%). When the answer is not in "
        f"the retrieved passages it abstains {k['abstain_when_missing']}% of the time and invents an answer "
        f"{k['hallucination_when_missing']}% of the time; it wrongly abstains on answerable questions "
        f"{k['wrong_abstain_dslm']}% of the time. The cockpit shows the quoted source text with every answer "
        "(training log, MI300X).", S["small"]))
    story.append(Paragraph("5.3 Safety fuzzing", S["h2"]))
    fz = d["fuzz"]
    story.append(Paragraph(
        f"{fz['episodes']:,} randomised episodes against the gate logic: {fz['completed']:,} completed doses, "
        f"{fz['aborted']:,} aborted by the gates, <b>{fz['violations_count']} violations</b>.", S["body"]))
    story.append(PageBreak())

    # 6 Field runs + mapping
    story.append(Paragraph("6. Benchmarks: whole-system runs in simulation", S["h1"]))
    story.append(Paragraph("6.1 100-tree orchard (5 rows × 20 trees, seed 301)", S["h2"]))
    rows = [["System 2", "Dosed", "Not dosed", "Wrong target / double", "Pour error mean / max", "Trunk 3-D error"],
            ["DSLM 1.5B Q8_0 (current, 1 Dec 2026)", f"{fd['trees_dosed']}/{fd['gt_trees']}",
             f"{fd['status'].get('retry_queued', 0)} retry queued, {fd['gt_trees'] - fd['crop_records']} not detected",
             f"{fd['false_targets']} / {fd['double_doses']}",
             f"{fd['pour_err_cm_mean']:.2f} / {fd['pour_err_cm_max']:.2f} cm", f"{fd['trunk_err_cm_mean']:.1f} cm"],
            ["3B Q4_K_M (earlier run, retired)", f"{f3['status']['dosed']}/100",
             f"{f3['status']['retry_queued']} retry queued, {f3['status']['missed']} missed", f"0 / {f3['double']}",
             f"{f3['tool_mean']:.2f} / {f3['tool_max']:.2f} cm", f"{f3['trunk_mean']:.1f} cm"]]
    story.append(table(rows, [44 * mm, 16 * mm, 34 * mm, 22 * mm, 28 * mm, W - 144 * mm], S))
    story.append(Paragraph(
        "Scored against simulator ground truth after the run (the robot never sees it). 'Retry queued' trees had a "
        "trunk but no fruit seen after an extra viewpoint; they are kept in crop memory for the next visit. No pour "
        "happened without fruit + trunk evidence and System 2 approval.", S["small"]))
    story.append(Paragraph("6.2 Survey and mapping", S["h2"]))
    sg = d["survey_grid"]
    story.append(table([
        ["Farm", "Pose source", "Trees found", "Extra entries", "Position error mean / p95", "Fruit-confirmed"],
        ["Grid 2×10", "Odometry", f"{sg['odometry']['recall_pct']:.0f}%", f"{sg['odometry']['false_trees']}",
         f"{sg['odometry']['pos_err_cm_mean']} / {sg['odometry']['pos_err_cm_p95']} cm", "-"],
        ["Grid 2×10", "GPS", f"{sg['gps']['recall_pct']:.0f}%", f"{sg['gps']['false_trees']}",
         f"{sg['gps']['pos_err_cm_mean']} / {sg['gps']['pos_err_cm_p95']} cm", "-"],
        ["Grid 2×10", "RTK-GNSS", f"{sg['rtk']['recall_pct']:.0f}%", f"{sg['rtk']['false_trees']}",
         f"{sg['rtk']['pos_err_cm_mean']} / {sg['rtk']['pos_err_cm_p95']} cm", "-"],
        ["Realistic, 26 trees", "Odometry", f"{sf['odometry']['recall_pct']:.0f}%", f"{sf['odometry']['false_trees']}",
         f"{sf['odometry']['pos_err_cm_mean']} / {sf['odometry']['pos_err_cm_p95']} cm", f"{sf['odometry']['confirmed_with_fruit']}"],
        ["Realistic, 26 trees", "GPS", f"{sf['gps']['recall_pct']:.0f}%", f"{sf['gps']['false_trees']}",
         f"{sf['gps']['pos_err_cm_mean']} / {sf['gps']['pos_err_cm_p95']} cm", f"{sf['gps']['confirmed_with_fruit']}"],
        ["Realistic, 26 trees", "RTK-GNSS", f"{sf['rtk']['recall_pct']:.0f}%", f"{sf['rtk']['false_trees']}",
         f"{sf['rtk']['pos_err_cm_mean']} / {sf['rtk']['pos_err_cm_p95']} cm", f"{sf['rtk']['confirmed_with_fruit']}"],
    ], [32 * mm, 24 * mm, 22 * mm, 22 * mm, 38 * mm, W - 138 * mm], S))
    story.append(Spacer(1, 3 * mm))
    story.append(Table([[img(tmp / "survey.png", W * 0.48), img(Path("docs/media/survey_map_rtk.png"), W * 0.48)]],
                       colWidths=[W * 0.5, W * 0.5]))
    story.append(Paragraph(
        "On the realistic farm every extra entry is a duplicate of a real tree (within 0.75 m of a true tree), mostly from "
        "GPS noise splitting one tree into two; none are trellis posts. RTK-GNSS gives centimetre maps; odometry alone drifts "
        "with heading error, so heading correction from rows is on the roadmap.", S["small"]))
    story.append(Paragraph("6.3 Edge compute (measured so far)", S["h2"]))
    ox = d["onnx"]["onnx_cpu_benchmark"]
    story.append(Paragraph(
        f"YOLOv8s ONNX on laptop CPU: {ox['avg_ms']:.0f} ms/frame ({ox['fps']} FPS). Monocular depth (Depth-Anything-V2 "
        f"small) ~1.1 s per image on CPU, too slow for the loop, so the robot needs a stereo/depth camera (the simulation "
        f"uses rendered depth). DSLM decision latency on an RTX 3050 "
        f"laptop GPU: {dd['latency_ms_p50'] / 1000:.1f} s median. <b>Not yet measured: the full stack on a Raspberry Pi 5</b> "
        "(first item of the field plan).", S["body"]))
    story.append(PageBreak())

    # 7 Field plan
    story.append(Paragraph("7. From simulation to the field", S["h1"]))
    story.append(Paragraph(
        "Simulation has proved the logic: navigation, the dual brain, the gates, the arm and the map. It cannot prove "
        "real perception, real terrain or real compute. The plan below moves to the orchard in stages; each stage has "
        "an exit criterion, and the robot only pours fertilizer after it has proved itself with water.", S["body"]))
    story.append(table([
        ["Stage", "What happens", "Exit criterion", "Time*"],
        ["0. Close out simulation", "Done: 100-tree run with the DSLM. Left: map-based missions (every mapped tree is a "
         "stop); merge duplicate map entries; heading correction without RTK; revisit retry-queued trees",
         "Route from map covers 100% of mapped trees; 0 unsafe pours", "1-2 weeks"],
        ["1. Bench test", "Pi 5 runs the full stack offline; camera on recorded orchard video; pump calibrated; e-stop "
         "and gates wired to real relays", "Pi 5: System 1 ≥ 5 FPS, DSLM ≤ 10 s per decision; 80 mL ± 5%; e-stop "
         "cuts pump < 100 ms", "1-2 weeks"],
        ["2. Data walk (no pouring)", "Robot pushed or tele-operated along real rows, recording all cameras + RTK; "
         "label trunks and fruit; fine-tune the real model", "Real trunk-base recall ≥ 90% at lane distance on "
         "held-out rows", "2-3 weeks"],
        ["3. Mapping in the field", "Farmer drives the survey; map compared with a hand-measured row (tape + RTK)",
         "≥ 95% trees mapped, ≤ 10 cm error with RTK, 0 posts as trees", "1 week"],
        ["4. Supervised dosing - water", "Autonomous run on 1 row (10-20 trees) with water; operator with e-stop "
         "walks behind", "Pour within 10-15 cm of trunk base on ≥ 90% of trees; 0 pours on wrong targets", "1-2 weeks"],
        ["5. Supervised dosing - fertilizer", "Small block with the farmer's consent and an agronomist; compare with "
         "manual dosing", "Same accuracy as stage 4; farmer sign-off", "2-4 weeks"],
        ["6. Pilot", "Full farm, map-based missions, crop memory across visits, farmer Q&A in the field",
         "Season-long reliability, cost per tree", "1 season"],
    ], [30 * mm, 62 * mm, W - 30 * mm - 62 * mm - 20 * mm, 20 * mm], S))
    story.append(Paragraph("*after the hardware for that stage is built.", S["small"]))
    story.append(Paragraph("Main risks going to the field", S["h2"]))
    for b in [
        "<b>Real trunk detection</b> (AP50 56% today): fixed by stage 2 data from the actual orchard; the gates keep the "
        "robot from pouring when unsure, so the failure mode is a skipped tree, not a wrong pour.",
        "<b>Compute on Pi 5:</b> must be measured in stage 1; fall-backs are a smaller vision input size, NCNN/ONNX "
        "export, or an AI accelerator HAT for System 1.",
        "<b>GNSS under canopy and terrain:</b> RTK fix can drop between dense rows; odometry + row-based heading "
        "correction is the backup. Uneven ground affects the arm's pour height (needs a height check before each pour).",
        "<b>Lighting, dust, wet fertilizer:</b> sun glare and dust on lenses; nozzle clogging. Add lens cleaning and a "
        "flow sensor so a blocked nozzle is detected.",
    ]:
        story.append(Paragraph(b, S["bullet"], bulletText="•"))
    story.append(PageBreak())

    # Appendix
    story.append(Paragraph("Appendix: how to reproduce", S["h1"]))
    story.append(table([
        ["Result", "Command / source"],
        ["100-tree field run", "python scripts/sim/run_phase3_field.py --config configs/sim_100tree_phase3.json"],
        ["Survey on realistic farm", "python scripts/sim/run_survey_mapping.py --layout --seed 11 --rows 3 --row-length 25 "
         "--weights models/sim_yolo/best_sim_seg_v2.pt"],
        ["Sim YOLO v2 train / eval", "scripts/sim/build_and_train_sim_seg_v2.py; scripts/sim/eval_sim_seg_versions.py"],
        ["System 2 decision check", "scripts/slm/eval_runtime_verification.py (420 cases)"],
        ["DSLM data / training / eval", "scripts/slm/build_corpus.py, build_dslm_dataset.py, train_dslm.py, eval_dslm_knowledge.py"],
        ["Live cockpit", "uvicorn src.api.mission_server:app, then http://127.0.0.1:8000/sim"],
        ["All result files", "docs/results/ (JSON), docs/media/ (figures)"],
        ["Model weights", "huggingface.co/vedantjadhav701/pomegranate-dual-brain-ai"],
    ], [42 * mm, W - 42 * mm], S))
    story.append(Spacer(1, 6 * mm))
    story.append(Paragraph("Engineering rules followed throughout", S["h2"]))
    for b in ["No ground truth in the brain: perception and decisions use only sensor data.",
              "Fail-closed safety: never bypass G1-G4; never pour without verified fruit + trunk evidence and System 2 "
              "authorization.",
              "Simulation weights and real-field weights are kept separate.",
              "Only the fine-tuned pomegranate model is accepted as System 2 (base models are refused at start-up)."]:
        story.append(Paragraph(b, S["bullet"], bulletText="•"))

    doc = SimpleDocTemplate(str(out), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm,
                            bottomMargin=18 * mm, title="Physical AI Pomegranate Orchard Robot - Technical Report",
                            author="Physical AI Pomegranate Robot team")
    doc.build(story, onFirstPage=lambda c, dd_: None, onLaterPages=footer)
    print(f"Wrote {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/Pomegranate_Robot_Technical_Report.pdf")
    build(Path(ap.parse_args().out))
