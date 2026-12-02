"""
step3_check — step-3 acceptance run through ROS 2 (stands in for the future mission_node).

1. Drives the first row through the safety node (/cmd_vel_request), holding the lane from /odom,
   and stops beside each tree with evidence (as the mission does) so perception can fuse frames.
2. Collects System 1 evidence from /perception/trees (perception_node).
3. Asks System 2 (/brain/evaluate, brain_node) about every tree with trunk + fruit evidence, plus
   one negative case (same tree, fruit removed) that must be refused.
4. Scores against the generated world (evaluation only; nothing here feeds back into the nodes).

PASS = every tree found with fruit, trunk error < 5 cm, no false targets, every tree approved by
the DSLM, negative case refused, every decision also published on /brain/dose_authorization.
Exit code 0 = pass. Writes a JSON summary (parameter `summary_path`).
"""

import copy
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import QoSProfile, ReliabilityPolicy

from orchard_interfaces.msg import DoseAuthorization, TreeEvidence
from orchard_interfaces.srv import EvaluateTree

from .sim_bridge_node import repo_root

MAX_TRUNK_ERR_M = 0.05


class Step3Check(Node):
    def __init__(self):
        super().__init__("step3_check", parameter_overrides=[Parameter("use_sim_time", value=True)])
        p = self.declare_parameter
        self.speed = p("speed", 0.3).value
        self.stop_s = p("stop_s", 3.0).value          # standstill per tree (sim seconds)
        self.cfg_path = p("sim_config", "").value
        self.summary_path = p("summary_path", "").value
        self.req = self.create_publisher(Twist, "/cmd_vel_request", 10)
        self.create_subscription(Odometry, "/odom", self._odom,
                                 QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT))
        self.create_subscription(TreeEvidence, "/perception/trees", self._tree, 50)
        self.create_subscription(DoseAuthorization, "/brain/dose_authorization", self._auth, 10)
        self.brain = self.create_client(EvaluateTree, "/brain/evaluate")
        self.pose, self.trees, self.auth_msgs, self.n_tree_msgs = None, {}, [], 0

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def _odom(self, m):
        q = m.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        self.pose = (m.pose.pose.position.x, m.pose.pose.position.y, yaw)

    def _tree(self, m):
        self.trees[m.track_id] = m
        self.n_tree_msgs += 1

    def _auth(self, m):
        self.auth_msgs.append(m)

    def spin_for(self, seconds, publish=None):
        t_end = self.now() + seconds
        while rclpy.ok() and self.now() < t_end:
            if publish:
                publish()
            rclpy.spin_once(self, timeout_sec=0.05)

    def drive_row(self, x_end):
        while rclpy.ok() and (self.pose is None or self.now() < 1.0):
            rclpy.spin_once(self, timeout_sec=0.1)
        x0, y_lane, _ = self.pose
        self.get_logger().info(f"driving the row at {self.speed} m/s from x={x0:.2f} to x={x_end:.2f}")
        t0, wall0 = self.now(), time.monotonic()
        stopped = set()
        while rclpy.ok() and self.pose[0] < x_end:
            x, y, yaw = self.pose
            # Like the mission: stop beside each tree that has trunk + fruit evidence and let
            # perception fuse more frames from standstill before moving on.
            at_tree = [t for t in self.trees.values()
                       if t.fruit_count > 0 and t.track_id not in stopped and x >= t.trunk_base.x - 0.05]
            if at_tree:
                stopped.update(t.track_id for t in at_tree)
                self.spin_for(self.stop_s, publish=lambda: self.req.publish(Twist()))
                continue
            tw = Twist()
            tw.linear.x = self.speed
            tw.angular.z = max(-0.4, min(0.4, -1.5 * yaw - 1.2 * (y - y_lane)))   # lane hold
            self.req.publish(tw)
            rclpy.spin_once(self, timeout_sec=0.05)
            if time.monotonic() - wall0 > 600:
                raise RuntimeError("row drive timed out")
        self.spin_for(2.0, publish=lambda: self.req.publish(Twist()))   # stop; let perception catch up
        return self.now() - t0

    def ask_brain(self, crop_id, ev, completed):
        req = EvaluateTree.Request(crop_id=crop_id, row_id="R01", evidence=ev, dose_ml=80.0,
                                   trees_completed=completed)
        fut = self.brain.call_async(req)
        rclpy.spin_until_future_complete(self, fut, timeout_sec=120.0)
        if not fut.done() or fut.result() is None:
            raise RuntimeError(f"/brain/evaluate gave no answer for {crop_id}")
        return fut.result().authorization


def ground_truth(cfg_path):
    root = repo_root()
    sys.path.insert(0, str(root))
    from src.sim.orchard_world_gen import generate_orchard_xml
    from src.sim.sim_config import load_sim_config
    cfg = load_sim_config(cfg_path or str(root / "configs/sim_100tree_phase3.json"))
    xml = os.path.join(tempfile.mkdtemp(), "gt.xml")
    info = generate_orchard_xml(xml, seed=cfg.world_seed, n_rows=cfg.n_rows, trees_per_row=cfg.trees_per_row,
                                row_spacing_m=cfg.row_spacing_m, tree_spacing_m=cfg.tree_spacing_m)
    gt = [o for o in info["objects"] if o.kind == "pomegranate_tree" and o.row_id in ("R01", "R1", "row_0", "0")]
    if not gt:                                   # row naming differs between generators: take row 1 by y
        trees = [o for o in info["objects"] if o.kind == "pomegranate_tree"]
        y1 = min(o.trunk_base_m[1] for o in trees)
        gt = [o for o in trees if abs(o.trunk_base_m[1] - y1) < 1.0]
    return cfg, sorted(gt, key=lambda o: o.trunk_base_m[0])


def main():
    rclpy.init()
    n = Step3Check()
    ok = False
    try:
        cfg, gt = ground_truth(n.cfg_path)
        x_end = max(o.trunk_base_m[0] for o in gt) + 1.2
        if not n.brain.wait_for_service(timeout_sec=60.0):
            raise RuntimeError("/brain/evaluate not available")
        drive_s = n.drive_row(x_end)

        cands = sorted([t for t in n.trees.values() if t.fruit_count > 0 and t.trunk_confidence > 0],
                       key=lambda t: t.trunk_base.x)
        rows, matched_gt, false_targets = [], set(), []
        for i, t in enumerate(cands, 1):
            g = min(gt, key=lambda o: math.dist((t.trunk_base.x, t.trunk_base.y), o.trunk_base_m[:2]))
            err = math.dist((t.trunk_base.x, t.trunk_base.y), g.trunk_base_m[:2])
            crop_id = f"F01-R01-C{i:04d}"
            t0 = time.monotonic()
            a = n.ask_brain(crop_id, t, completed=sum(r["approved"] for r in rows))
            row = {"crop_id": crop_id, "track": t.track_id, "x": round(t.trunk_base.x, 3),
                   "y": round(t.trunk_base.y, 3), "fruit": t.fruit_count,
                   "species_conf": round(t.species_confidence, 3), "base_visible": t.base_visible,
                   "gt_tree": g.obj_id if err < 0.30 else None, "trunk_err_cm": round(err * 100, 2),
                   "approved": a.approved, "dose_ml": a.dose_ml, "s2_s": round(time.monotonic() - t0, 2),
                   "reason": a.reason[:160]}
            rows.append(row)
            if err < 0.30:
                matched_gt.add(g.obj_id)
            else:
                false_targets.append(row)
            n.get_logger().info(f"{crop_id} {t.track_id} fruit={t.fruit_count} err={err * 100:.1f} cm "
                                f"-> {'APPROVED' if a.approved else 'REJECTED'} {a.dose_ml:.0f} mL ({row['s2_s']} s)")

        neg = copy.deepcopy(cands[0]) if cands else TreeEvidence()
        neg.fruit_count, neg.fruit_confidence = 0, 0.0
        neg_auth = n.ask_brain("F01-R01-C9999", neg, completed=0)
        n.spin_for(1.0)

        errs = [r["trunk_err_cm"] for r in rows if r["gt_tree"]]
        checks = {
            "all_trees_found_with_fruit": len(matched_gt) == len(gt),
            "trunk_err_below_5cm": bool(errs) and max(errs) < MAX_TRUNK_ERR_M * 100,
            "no_false_targets": not false_targets,
            "dslm_approved_every_tree": all(r["approved"] and r["dose_ml"] > 0 for r in rows if r["gt_tree"]),
            "no_fruit_case_refused": not neg_auth.approved,
            "decisions_published": len(n.auth_msgs) == len(rows) + 1,
        }
        ok = all(checks.values())
        summary = {
            "step": 3, "world_seed": cfg.world_seed, "gt_trees_row1": len(gt), "drive_sim_s": round(drive_s, 1),
            "tree_evidence_msgs": n.n_tree_msgs, "tracks": len(n.trees), "trees_with_fruit": len(cands),
            "matched_trees": len(matched_gt), "false_targets": len(false_targets),
            "trunk_err_cm_mean": round(sum(errs) / len(errs), 2) if errs else None,
            "trunk_err_cm_max": max(errs) if errs else None,
            "approved": sum(r["approved"] for r in rows),
            "s2_latency_s_mean": round(sum(r["s2_s"] for r in rows) / len(rows), 2) if rows else None,
            "negative_case": {"approved": neg_auth.approved, "reason": neg_auth.reason[:160]},
            "checks": checks, "result": "PASS" if ok else "FAIL", "trees": rows,
        }
        print(json.dumps(summary, indent=2))
        if n.summary_path:
            Path(n.summary_path).parent.mkdir(parents=True, exist_ok=True)
            Path(n.summary_path).write_text(json.dumps(summary, indent=2), encoding="utf-8")
        n.get_logger().info("STEP 3 CHECK " + ("PASS" if ok else "FAIL") + f" {checks}")
    except Exception as e:
        n.get_logger().error(f"STEP 3 CHECK FAIL: {e}")
    finally:
        n.destroy_node()
        rclpy.try_shutdown()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
