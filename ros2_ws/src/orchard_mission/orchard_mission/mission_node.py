"""
mission_node — the field mission (serpentine rows, stop / verify / pour / retract per tree)
==========================================================================================
Same mission as the monolithic engine (src/sim/live_sim_engine.py), split over ROS 2 nodes:

  DRIVE ──tree with trunk+fruit ahead──► BRAKE ─► VERIFY ─► POUR ─► POURING ─► RETRACT ─► DRIVE
    │  └─trunk without fruit, reached──► RECHECK (slow extra viewpoint) ─► BRAKE | skip
    └─row end─► HEADLAND (run-out, pivot, transit, pivot) ─► next row | FIELD_COMPLETE

It only REQUESTS: /cmd_vel_request (safety clamps / blocks), /brain/evaluate (System 2 decides),
/safety/request_pour (safety opens the pump), /arm/command (arm moves only while safety enables
it). Row geometry comes from the field layout (sim config); tree positions come only from
perception. Pose comes from /odom (step 5 replaces it with the EKF).

Publishes /mission/status (std_msgs/String, JSON, 1 Hz) and appends events to `log_path` (JSONL).
"""

import json
import math
import os
import sys
import time
from pathlib import Path

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Bool, Float32, String
from std_srvs.srv import Trigger

from orchard_interfaces.msg import SafetyState, TreeEvidence
from orchard_interfaces.srv import ArmCommand, EvaluateTree, RecordOutcome, RegisterTree, RequestPour

# Engine timings (src/sim/live_sim_engine.py), seconds of sim time
T_BRAKE_MAX, T_VERIFY, T_POUR_MIN, T_POUR_MAX = 3.0, 1.5, 2.0, 5.0
T_RESULT_MAX, T_RETRACT_MAX, T_HEADLAND_MAX, T_STALL = 12.0, 8.0, 120.0, 8.0
RECHECK_DIST, RECHECK_MAX_S = 0.28, 2.5


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def repo_root() -> Path:
    env = os.environ.get("ORCHARD_REPO")
    if env:
        return Path(env)
    for p in Path(__file__).resolve().parents:
        if (p / "src" / "sim" / "sim_config.py").exists():
            return p
    raise RuntimeError("Set ORCHARD_REPO to the physical-ai-robotics-venture checkout")


class MissionNode(Node):
    def __init__(self):
        super().__init__("mission_node", parameter_overrides=[Parameter("use_sim_time", value=True)])
        p = self.declare_parameter
        root = repo_root()
        sys.path.insert(0, str(root))
        from src.sim.sim_config import load_sim_config
        cfg_path = p("sim_config", "").value or str(root / "configs/sim_100tree_phase3.json")
        self.cfg = c = load_sim_config(cfg_path)
        self.dose = float(p("dose_ml", float(c.dose_ml)).value)
        self.v_cruise = p("cruise_mps", 0.45).value
        self.v_approach = p("approach_mps", 0.20).value
        self.log_path = p("log_path", str(root / "output/ros2/mission_log.jsonl")).value
        Path(self.log_path).parent.mkdir(parents=True, exist_ok=True)
        open(self.log_path, "w").close()
        # Field layout (same as the engine)
        self.spacing = c.row_spacing_m
        self.row_end_x = c.trees_per_row * c.tree_spacing_m + 3.0
        last_tree_x = 1.8 + (c.trees_per_row - 1) * c.tree_spacing_m
        self.row_start_x = 1.8 - (self.row_end_x - last_tree_x)
        self.headland_hi, self.headland_lo = self.row_end_x + 2.0, -3.0
        self.dedup = c.dedup_radius_m

        qos_be = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(Odometry, "/odom", self._odom, qos_be)
        self.create_subscription(TreeEvidence, "/perception/trees", self._tree, 100)
        self.create_subscription(SafetyState, "/safety/state", self._safety, 10)
        self.create_subscription(Float32, "/arm/nozzle_error_cm", self._nozzle, 10)
        self.create_subscription(Bool, "/arm/at_home", self._home, 10)
        self.pub_cmd = self.create_publisher(Twist, "/cmd_vel_request", 10)
        self.pub_cam = self.create_publisher(String, "/perception/camera_select", latched)
        self.pub_status = self.create_publisher(String, "/mission/status", latched)
        self.cli = {
            "brain": self.create_client(EvaluateTree, "/brain/evaluate"),
            "register": self.create_client(RegisterTree, "/memory/register_tree"),
            "record": self.create_client(RecordOutcome, "/memory/record_outcome"),
            "arm": self.create_client(ArmCommand, "/arm/command"),
            "pour": self.create_client(RequestPour, "/safety/request_pour"),
            "reset": self.create_client(Trigger, "/perception/reset"),
        }

        self.pose = None                      # x, y, yaw, v, w
        self.tracks = {}                      # track_id -> TreeEvidence (current row)
        self.safety = None
        self.nozzle, self.nozzle_t = None, -1e9
        self.at_home, self.home_t = None, -1e9
        self.phase, self.t_phase = "START", 0.0
        self.row, self.heading = 0, 1
        self.pending = None                   # (future, handler)
        self.active = None                    # dict for the tree being worked on
        self.handled_xy = []                  # positions already dealt with (dedup)
        self.uncertain = set()
        self.recheck = None
        self.turn = None
        self.stall_t = None
        self.counts = {"stops": 0, "dosed": 0, "rejected": 0, "no_evidence": 0, "g2_fail": 0,
                       "manual_review": 0, "pour_refused": 0, "uncertain_skips": 0, "already_handled": 0}
        self.stop_ids = []
        self.wall0 = time.monotonic()
        self.create_timer(0.05, self._tick)
        self.create_timer(1.0, self._publish_status)

    # ── inputs ──
    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def _odom(self, m):
        q = m.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        self.pose = (m.pose.pose.position.x, m.pose.pose.position.y, yaw,
                     m.twist.twist.linear.x, m.twist.twist.angular.z)

    def _tree(self, m):
        self.tracks[m.track_id] = m

    def _safety(self, m):
        self.safety = m

    def _nozzle(self, m):
        self.nozzle, self.nozzle_t = float(m.data), self.now()

    def _home(self, m):
        self.at_home, self.home_t = bool(m.data), self.now()

    # ── helpers ──
    def log(self, kind, **kw):
        ev = {"sim_t": round(self.now(), 2), "kind": kind, "row": self.row_id, **kw}
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(ev) + "\n")
        self.get_logger().info(f"[{kind}] " + " ".join(f"{k}={v}" for k, v in kw.items()))

    @property
    def row_id(self):
        return f"R{self.row + 1:02d}"

    def lane_y(self, r):
        return r * self.spacing

    def row_y(self, r):
        return 0.85 + r * self.spacing

    def row_end(self):
        return self.row_end_x if self.heading > 0 else self.row_start_x

    def set_phase(self, ph):
        self.phase, self.t_phase = ph, self.now()

    def t_in(self):
        return self.now() - self.t_phase

    def call(self, name, req, handler):
        self.pending = (self.cli[name].call_async(req), handler, name, self.now())

    def drive(self, v, w=0.0):
        tw = Twist()
        tw.linear.x, tw.angular.z = float(v), float(w)
        self.pub_cmd.publish(tw)

    def lane_hold(self, v, lane_y=None, heading_yaw=None, axis="x"):
        x, y, yaw, _, _ = self.pose
        if axis == "x":
            ly = self.lane_y(self.row) if lane_y is None else lane_y
            href = 0.0 if self.heading > 0 else math.pi
            lateral = (y - ly) * (1 if self.heading > 0 else -1)
        else:                                          # transit along +-y at x = lane_y (here: x_turn)
            href = heading_yaw
            lateral = -(x - lane_y) * (1 if heading_yaw > 0 else -1)
        w = max(-0.5, min(0.5, -1.5 * wrap(yaw - href) - 1.2 * lateral))
        self.drive(v, w)

    def near_handled(self, x, y):
        return any(math.hypot(x - hx, y - hy) < self.dedup for hx, hy in self.handled_xy)

    def finish_tree(self, outcome, dose=0.0, err=0.0, conf=0.0, reason=""):
        a = self.active
        self.counts[outcome.lower()] = self.counts.get(outcome.lower(), 0) + 1
        self.log("OUTCOME", crop=a["crop_id"], outcome=outcome, dose_ml=round(dose, 1),
                 nozzle_cm=round(err, 2), s2_conf=round(conf, 3), reason=reason[:160])
        req = RecordOutcome.Request(crop_id=a["crop_id"], outcome=outcome, dose_ml=float(dose),
                                    nozzle_err_cm=float(err), s2_confidence=float(conf), reason=reason[:500])
        t = self._evidence()                         # latest fused trunk base, if still tracked
        if t is not None:
            req.trunk_base = t.trunk_base
        a["outcome_req"] = req
        self.cli["arm"].call_async(ArmCommand.Request(mode="STOW"))
        self.set_phase("RETRACT")

    # ── main loop ──
    def _tick(self):
        if self.pose is None or self.safety is None:
            return
        if self.pending is not None:
            fut, handler, name, t0 = self.pending
            if fut.done():
                self.pending = None
                handler(fut.result())
            elif self.now() - t0 > 120.0:
                self.pending = None
                self.log("FAULT", reason=f"service {name} timed out")
                self.set_phase("FAULT")
            if self.phase in ("DRIVE", "RECHECK") and self.pending is not None:
                self._motion()                        # keep driving while memory answers
            else:
                self.drive(0.0)
            return
        getattr(self, "_ph_" + self.phase.lower())()

    def _motion(self):
        if self.phase == "DRIVE":
            self.lane_hold(self.v_cruise)
        else:
            self.lane_hold(self.v_approach)

    def _ph_start(self):
        self.drive(0.0)
        if not all(c.service_is_ready() for c in self.cli.values()):
            return
        self.pub_cam.publish(String(data="left"))
        self.cli["reset"].call_async(Trigger.Request())
        self.log("START", rows=self.cfg.n_rows, trees_per_row=self.cfg.trees_per_row, dose_ml=self.dose)
        self.set_phase("DRIVE")

    def _ph_drive(self):
        x, y, yaw, v, w = self.pose
        h = self.heading
        if self.active is None:
            if (x - self.row_end()) * h >= 0.0:
                return self._finish_row()
            cands = sorted([t for t in self.tracks.values()
                            if -0.12 <= (t.trunk_base.x - x) * h <= 1.15
                            and abs(t.trunk_base.y - self.row_y(self.row)) <= 1.0
                            and not self.near_handled(t.trunk_base.x, t.trunk_base.y)],
                           key=lambda t: t.trunk_base.x * h)
            for t in cands:
                if t.fruit_count > 0:
                    return self._register(t, then="DRIVE")
                if (x - t.trunk_base.x) * h >= -0.04 and t.track_id not in self.uncertain:
                    self.recheck = {"track": t.track_id, "x": t.trunk_base.x, "y": t.trunk_base.y,
                                    "target": t.trunk_base.x + RECHECK_DIST * h}
                    self.log("RECHECK", track=t.track_id, x=round(t.trunk_base.x, 2))
                    return self.set_phase("RECHECK")
            self._check_stall(v, self.v_cruise)
            return self.lane_hold(self.v_cruise)
        rem = (self.active["stop_x"] - x) * h
        if rem <= 0.0:
            self.counts["stops"] += 1
            self.stop_ids.append(self.active["crop_id"])
            self.log("STOP", crop=self.active["crop_id"], x=round(x, 2))
            return self.set_phase("BRAKE")
        self._check_stall(v, self.v_cruise)
        self.lane_hold(self.v_cruise if rem > 0.45 else self.v_approach)

    def _check_stall(self, v, v_cmd):
        if v_cmd > 0.1 and abs(v) < 0.02 and self.safety.state == "IDLE":
            self.stall_t = self.stall_t or self.now()
            if self.now() - self.stall_t > T_STALL:
                self.log("FAULT", reason="stall", x=round(self.pose[0], 2), y=round(self.pose[1], 2))
                self.set_phase("FAULT")
        else:
            self.stall_t = None

    def _register(self, t, then):
        def on(res):
            if res.already_handled or not res.crop_id:
                self.counts["already_handled"] += 1
                self.handled_xy.append((t.trunk_base.x, t.trunk_base.y))
                if then == "BRAKE":
                    self.set_phase("DRIVE")
                return
            self.active = {"crop_id": res.crop_id, "track": t.track_id, "stop_x": t.trunk_base.x,
                           "xy": (t.trunk_base.x, t.trunk_base.y)}
            self.log("TARGET", crop=res.crop_id, track=t.track_id, x=round(t.trunk_base.x, 2),
                     fruit=t.fruit_count)
            if then == "BRAKE":
                self.counts["stops"] += 1
                self.stop_ids.append(res.crop_id)
                self.set_phase("BRAKE")
        self.call("register", RegisterTree.Request(evidence=t, row_id=self.row_id), on)

    def _ph_recheck(self):
        x, y, yaw, v, w = self.pose
        rc = self.recheck
        t = self.tracks.get(rc["track"])
        if t is None:                                  # track merged / renumbered: nearest within 0.6 m
            near = [o for o in self.tracks.values() if math.hypot(o.trunk_base.x - rc["x"], o.trunk_base.y - rc["y"]) < 0.6]
            t = near[0] if near else None
        if t is not None and t.fruit_count > 0:
            self.recheck = None
            return self._register(t, then="BRAKE")
        if (x - rc["target"]) * self.heading >= 0.0 or self.t_in() >= RECHECK_MAX_S:
            self.uncertain.add(rc["track"])
            self.handled_xy.append((rc["x"], rc["y"]))
            self.counts["uncertain_skips"] += 1
            self.log("SKIP_UNCERTAIN", track=rc["track"], x=round(rc["x"], 2))
            self.recheck = None
            return self.set_phase("DRIVE")
        self.lane_hold(self.v_approach)

    def _ph_brake(self):
        self.drive(0.0)
        if self.active is None:
            return self.set_phase("DRIVE")
        settled = abs(self.pose[3]) <= 0.02
        if settled:
            self.active.setdefault("settle_t", self.now())
        else:
            self.active.pop("settle_t", None)
        if (settled and self.now() - self.active["settle_t"] >= 0.25) or self.t_in() >= T_BRAKE_MAX:
            self.set_phase("VERIFY")

    def _evidence(self):
        a = self.active
        t = self.tracks.get(a["track"])
        if t is None:
            near = sorted(self.tracks.values(), key=lambda o: math.hypot(o.trunk_base.x - a["xy"][0], o.trunk_base.y - a["xy"][1]))
            t = near[0] if near and math.hypot(near[0].trunk_base.x - a["xy"][0], near[0].trunk_base.y - a["xy"][1]) < 0.6 else None
        return t

    def _ph_verify(self):
        self.drive(0.0)
        if self.t_in() < T_VERIFY:
            return
        t = self._evidence()
        if t is None or t.fruit_count <= 0 or t.trunk_confidence <= 0.0:
            return self.finish_tree("NO_EVIDENCE", reason="trunk+fruit evidence lost at the stop")
        self.active["evidence"] = t
        self.active["xy"] = (t.trunk_base.x, t.trunk_base.y)
        done = self.counts["dosed"]

        def on(res):
            a = res.authorization
            self.active["auth"] = a
            if not a.approved:
                return self.finish_tree("REJECTED", conf=a.confidence, reason=a.reason)
            self.cli["arm"].call_async(ArmCommand.Request(mode="POUR", trunk_base=t.trunk_base))
            self.set_phase("POUR")
        self.call("brain", EvaluateTree.Request(crop_id=self.active["crop_id"], row_id=self.row_id, evidence=t,
                                                dose_ml=self.dose, trees_completed=done), on)

    def _ph_pour(self):
        self.drive(0.0)
        fresh = self.now() - self.nozzle_t < 0.5
        aligned = fresh and self.nozzle is not None and self.nozzle <= 5.0
        if self.t_in() >= T_POUR_MIN and aligned:
            def on(res):
                if res.accepted:
                    self.active["pour_err"] = self.nozzle
                    self.log("POUR_START", crop=self.active["crop_id"], nozzle_cm=round(self.nozzle, 2))
                    return self.set_phase("POURING")
                self.active["last_refusal"] = res.reason
                # Final refusals end the tree; G1/G2 refusals are retried until T_POUR_MAX
                if "vetoed" in res.reason or "expired" in res.reason or "already dosed" in res.reason:
                    self.finish_tree("POUR_REFUSED", conf=self.active["auth"].confidence, reason=res.reason)
            return self.call("pour", RequestPour.Request(crop_id=self.active["crop_id"], dose_ml=self.dose), on)
        if self.t_in() >= T_POUR_MAX:
            err = self.nozzle if fresh and self.nozzle is not None else -1.0
            self.finish_tree("G2_FAIL", err=err, conf=self.active["auth"].confidence,
                             reason=self.active.get("last_refusal", "nozzle did not converge to <= 5 cm"))

    def _ph_pouring(self):
        self.drive(0.0)
        s = self.safety
        a = self.active
        if s.last_result_crop_id == a["crop_id"] and s.state not in ("POURING", "VERIFY_FLOW"):
            if s.last_result == "COMPLETED":
                return self.finish_tree("DOSED", dose=s.last_delivered_ml, err=a.get("pour_err", 0.0),
                                        conf=a["auth"].confidence, reason=a["auth"].reason)
            return self.finish_tree("MANUAL_REVIEW", dose=s.last_delivered_ml, err=a.get("pour_err", 0.0),
                                    conf=a["auth"].confidence, reason=f"pour ended {s.last_result}")
        if s.state == "ESTOP":
            return self.set_phase("FAULT")
        if self.t_in() > T_RESULT_MAX:
            self.finish_tree("MANUAL_REVIEW", conf=a["auth"].confidence, reason="no pour result from safety")

    def _ph_retract(self):
        self.drive(0.0)
        a = self.active
        if "outcome_req" in a:
            req = a.pop("outcome_req")
            return self.call("record", req, lambda res: None)
        home = self.at_home is True and self.now() - self.home_t < 0.5
        if home or self.t_in() > T_RETRACT_MAX:
            if not home:
                self.log("WARN", reason="arm not confirmed home; safety keeps the base locked")
            self.handled_xy.append(a["xy"])
            self.active = None
            self.set_phase("DRIVE")

    def _finish_row(self):
        self.drive(0.0)
        if self.row >= self.cfg.n_rows - 1:
            self.log("FIELD_COMPLETE", **self.counts)
            return self.set_phase("FIELD_COMPLETE")
        self.turn = {"stage": "RUNOUT", "x_turn": self.headland_hi if self.heading > 0 else self.headland_lo,
                     "from_y": self.lane_y(self.row), "to_y": self.lane_y(self.row + 1), "settle": 0}
        self.log("HEADLAND", to_row=f"R{self.row + 2:02d}")
        self.set_phase("HEADLAND")

    def _ph_headland(self):
        x, y, yaw, v, w = self.pose
        tr = self.turn
        transit_yaw = math.pi / 2 if tr["to_y"] >= tr["from_y"] else -math.pi / 2
        if self.t_in() > T_HEADLAND_MAX:
            self.log("FAULT", reason=f"headland {tr['stage']} timeout")
            return self.set_phase("FAULT")
        st = tr["stage"]
        if st == "RUNOUT":
            rem = (tr["x_turn"] - x) * self.heading
            if rem <= 0.0:
                return self._stop_then("PIVOT_OUT")
            return self.lane_hold(0.45 if rem > 0.8 else 0.2, lane_y=tr["from_y"])
        if st == "PIVOT_OUT":
            return self._pivot(transit_yaw, "TRANSIT")
        if st == "TRANSIT":
            rem = (tr["to_y"] - y) * (1 if transit_yaw > 0 else -1)
            if rem <= 0.0:
                return self._stop_then("PIVOT_IN")
            return self.lane_hold(0.4 if rem > 0.8 else 0.2, lane_y=tr["x_turn"], heading_yaw=transit_yaw, axis="y")
        if st == "PIVOT_IN":
            return self._pivot(0.0 if self.heading < 0 else math.pi, "DONE")
        # DONE: next row
        self.row += 1
        self.heading = -self.heading
        self.tracks.clear()
        self.uncertain.clear()
        self.pub_cam.publish(String(data="left" if self.heading > 0 else "right"))
        self.cli["reset"].call_async(Trigger.Request())
        self.log("ROW", row=self.row_id, heading="+x" if self.heading > 0 else "-x",
                 camera="left" if self.heading > 0 else "right")
        self.set_phase("DRIVE")

    def _stop_then(self, nxt):
        self.drive(0.0)
        if abs(self.pose[3]) <= 0.03:
            self.turn["stage"] = nxt

    def _pivot(self, target, nxt):
        err = wrap(target - self.pose[2])
        if abs(err) < 0.03:
            self.drive(0.0)
            if abs(self.pose[4]) < 0.05:
                self.turn["settle"] += 1
                if self.turn["settle"] >= 5:
                    self.turn["settle"], self.turn["stage"] = 0, nxt
            return
        self.turn["settle"] = 0
        self.drive(0.0, max(-0.6, min(0.6, 1.2 * err)))

    def _ph_field_complete(self):
        self.drive(0.0)

    def _ph_fault(self):
        self.drive(0.0)

    def _publish_status(self):
        st = {"phase": self.phase, "row": self.row_id, "sim_t": round(self.now(), 1),
              "wall_s": round(time.monotonic() - self.wall0, 1), "counts": self.counts,
              "double_stops": len(self.stop_ids) - len(set(self.stop_ids)),
              "x": round(self.pose[0], 2) if self.pose else None, "y": round(self.pose[1], 2) if self.pose else None}
        self.pub_status.publish(String(data=json.dumps(st)))


def main():
    rclpy.init()
    node = MissionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.drive(0.0)
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
