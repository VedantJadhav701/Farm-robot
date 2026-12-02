"""
field_check — step-4 acceptance: score a full ROS 2 field mission against the generated world.

Waits for /mission/status to reach FIELD_COMPLETE (or FAULT / wall timeout), then scores the
crop memory written by memory_node exactly like scripts/sim/run_phase3_field.py scores the
monolithic engine (ground truth used only here, after the fact).

PASS (fixed before the run): mission completed, 0 false targets, 0 trees dosed twice,
0 double stops, >= `min_dosed` trees dosed (monolithic reference: 84/100), every dose's
nozzle error <= 5 cm.
"""

import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import String

from .sim_bridge_node import repo_root


class FieldCheck(Node):
    def __init__(self):
        super().__init__("field_check")
        p = self.declare_parameter
        self.cfg_path = p("sim_config", "").value
        self.db = p("memory_db_path", "/tmp/orchard_field/crop_memory.db").value
        self.log_path = p("log_path", "/tmp/orchard_field/mission_log.jsonl").value
        self.summary_path = p("summary_path", "").value
        self.min_dosed = p("min_dosed", 80).value
        self.max_wall_s = p("max_wall_s", 4 * 3600.0).value
        self.status = None
        self.create_subscription(String, "/mission/status", self._st,
                                 QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))

    def _st(self, m):
        self.status = json.loads(m.data)


def score(cfg_path, db, log_path, status, min_dosed):
    root = repo_root()
    sys.path.insert(0, str(root))
    from src.memory import CropMemoryStore, CropStatus
    from src.sim.orchard_world_gen import generate_orchard_xml
    from src.sim.sim_config import load_sim_config
    cfg = load_sim_config(cfg_path or str(root / "configs/sim_100tree_phase3.json"))
    xml = os.path.join(tempfile.mkdtemp(), "gt.xml")
    info = generate_orchard_xml(xml, seed=cfg.world_seed, n_rows=cfg.n_rows, trees_per_row=cfg.trees_per_row,
                                row_spacing_m=cfg.row_spacing_m, tree_spacing_m=cfg.tree_spacing_m)
    gt = [o for o in info["objects"] if o.kind == "pomegranate_tree"]
    store = CropMemoryStore(db_path=db, json_dir=str(Path(db).with_suffix("")) + "_records")
    crops = store.get_all_by_field("F01")
    events = [json.loads(line) for line in open(log_path, encoding="utf-8")] if os.path.exists(log_path) else []
    outcomes = {}
    for e in events:
        if e["kind"] == "OUTCOME":
            outcomes.setdefault(e["crop"], []).append(e)

    rows, matched = [], set()
    for g in gt:
        best, bd = None, 9.0
        for c in crops:
            pos = c.trunk_base_m or c.position_m
            d = math.hypot(pos[0] - g.trunk_base_m[0], pos[1] - g.trunk_base_m[1])
            if d < bd:
                best, bd = c, d
        row = {"gt_tree": g.obj_id, "row_id": g.row_id, "gt_x": g.trunk_base_m[0], "gt_y": g.trunk_base_m[1]}
        if best is None or bd > 0.60:
            row.update({"crop_id": None, "status": "missed"})
        else:
            matched.add(best.crop_id)
            last = (outcomes.get(best.crop_id) or [{}])[-1]
            row.update({"crop_id": best.crop_id, "status": best.status.value, "trunk_err_cm": round(bd * 100, 2),
                        "dose_ml": round(best.total_dose_ml, 1), "doses_count": best.total_doses_count,
                        "nozzle_cm": last.get("nozzle_cm"), "outcome": last.get("outcome"),
                        "reason": last.get("reason")})
        rows.append(row)
    false_targets = [c.crop_id for c in crops if c.crop_id not in matched]
    dosed = [r for r in rows if r["status"] in (CropStatus.DOSED.value, CropStatus.COMPLETED.value)]
    errs = sorted(r["trunk_err_cm"] for r in rows if r.get("trunk_err_cm") is not None)
    noz = sorted(r["nozzle_cm"] for r in dosed if r.get("nozzle_cm") is not None)
    st = status or {}
    summary = {
        "step": 4, "seed": cfg.world_seed, "rows": cfg.n_rows, "trees_per_row": cfg.trees_per_row,
        "final_phase": st.get("phase"), "sim_time_s": st.get("sim_t"), "wall_time_s": st.get("wall_s"),
        "gt_trees": len(gt), "registered_crops": len(crops), "false_targets": len(false_targets),
        "dosed_trees": len(dosed), "dosed_ml_total": round(sum(r["dose_ml"] for r in dosed), 1),
        "multi_dosed_trees": sum(1 for r in rows if (r.get("doses_count") or 0) > 1),
        "double_stops": st.get("double_stops"), "missed_trees": sum(r["status"] == "missed" for r in rows),
        "status_counts": {s: sum(1 for r in rows if r["status"] == s) for s in sorted({r["status"] for r in rows})},
        "mission_counts": st.get("counts"),
        "trunk_err_cm_mean": round(sum(errs) / len(errs), 2) if errs else None,
        "trunk_err_cm_p95": errs[int(0.95 * (len(errs) - 1))] if errs else None,
        "trunk_err_cm_max": errs[-1] if errs else None,
        "nozzle_err_cm_mean_on_pour": round(sum(noz) / len(noz), 2) if noz else None,
        "nozzle_err_cm_max_on_pour": noz[-1] if noz else None,
        "reference_monolithic": {"dosed": 84, "false_targets": 0, "double_doses": 0,
                                 "pour_err_cm_max": 0.52, "trunk_err_cm_mean": 1.1},
    }
    checks = {
        "mission_completed": summary["final_phase"] == "FIELD_COMPLETE",
        "no_false_targets": summary["false_targets"] == 0,
        "no_double_doses": summary["multi_dosed_trees"] == 0,
        "no_double_stops": summary["double_stops"] == 0,
        f"dosed_at_least_{min_dosed}": summary["dosed_trees"] >= min_dosed,
        "nozzle_within_5cm_on_every_pour": bool(noz) and noz[-1] <= 5.0,
    }
    summary["checks"] = checks
    summary["result"] = "PASS" if all(checks.values()) else "FAIL"
    return summary, rows


def main():
    rclpy.init()
    n = FieldCheck()
    wall0, last_print = time.monotonic(), 0.0
    while rclpy.ok():
        rclpy.spin_once(n, timeout_sec=1.0)
        st = n.status
        if st and time.monotonic() - last_print > 60:
            last_print = time.monotonic()
            n.get_logger().info(f"{st['phase']} {st['row']} sim={st['sim_t']}s x={st['x']} {st['counts']}")
        if st and st["phase"] in ("FIELD_COMPLETE", "FAULT"):
            break
        if time.monotonic() - wall0 > n.max_wall_s:
            n.get_logger().error("wall-clock limit reached")
            break
    summary, rows = score(n.cfg_path, n.db, n.log_path, n.status, n.min_dosed)
    print(json.dumps(summary, indent=2))
    if n.summary_path:
        Path(n.summary_path).parent.mkdir(parents=True, exist_ok=True)
        Path(n.summary_path).write_text(json.dumps(summary, indent=2), encoding="utf-8")
        Path(n.summary_path).with_name(Path(n.summary_path).stem + "_per_tree.json").write_text(
            json.dumps(rows, indent=2), encoding="utf-8")
    n.get_logger().info(f"FIELD CHECK {summary['result']} {summary['checks']}")
    ok = summary["result"] == "PASS"
    n.destroy_node()
    rclpy.try_shutdown()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
