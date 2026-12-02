"""
memory_node — persistent crop memory (one record per physical tree) as a ROS 2 node
====================================================================================
Services
  /memory/register_tree   orchard_interfaces/RegisterTree   evidence -> persistent crop_id
  /memory/record_outcome  orchard_interfaces/RecordOutcome  write what happened at a tree
Wraps the SAME store and registry the monolithic simulation uses (src/memory: SQLite + JSON),
so crop IDs, dose history and "dosed today" survive restarts and are shared with brain_node,
which reads the same database.

A tree is reported `already_handled` (the mission must not stop again) when its record was
dosed today, completed, is in manual review or was already skipped / retried this mission.
"""

import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import rclpy
from rclpy.node import Node

from orchard_interfaces.srv import RecordOutcome, RegisterTree


def repo_root() -> Path:
    env = os.environ.get("ORCHARD_REPO")
    if env:
        return Path(env)
    for p in Path(__file__).resolve().parents:
        if (p / "src" / "memory" / "__init__.py").exists():
            return p
    raise RuntimeError("Set ORCHARD_REPO to the physical-ai-robotics-venture checkout")


class _Det:
    """Minimal detection stand-in: CropRegistry only counts class names."""
    def __init__(self, cls):
        self.class_name = cls


class MemoryNode(Node):
    def __init__(self):
        super().__init__("memory_node")
        p = self.declare_parameter
        root = repo_root()
        sys.path.insert(0, str(root))
        from src.brain import PomegranateKnowledgeBase
        from src.memory import CropMemoryStore, CropRegistry, CropStatus, DoseEvent
        self.CropStatus, self.DoseEvent = CropStatus, DoseEvent
        db = p("memory_db_path", str(root / "output/ros2/crop_memory.db")).value
        Path(db).parent.mkdir(parents=True, exist_ok=True)
        self.field_id = p("field_id", "F01").value
        self.dedup_m = p("dedup_radius_m", 0.60).value
        self.store = CropMemoryStore(db_path=db, json_dir=str(Path(db).with_suffix("")) + "_records")
        self.registry = CropRegistry(field_id=self.field_id, memory_store=self.store)
        self.kb = PomegranateKnowledgeBase(kb_path=str(root / "data/knowledge/pomegranate_kb.json"))
        self.handled = set()                       # crop_ids with an outcome in this mission
        self.create_service(RegisterTree, "/memory/register_tree", self._register)
        self.create_service(RecordOutcome, "/memory/record_outcome", self._record)
        self.get_logger().info(f"crop memory: {db}")

    def _register(self, req, res):
        try:
            e = req.evidence
            pos = (float(e.trunk_base.x), float(e.trunk_base.y), float(e.trunk_base.z))
            S = self.CropStatus
            done = (S.DOSED, S.COMPLETED, S.MANUAL_REVIEW, S.IN_PROGRESS, S.RETRY_QUEUED, S.SKIPPED)
            existing = self.store.find_nearest(pos, radius_m=self.dedup_m)
            if existing is not None and (existing.crop_id in self.handled or existing.status in done
                                         or existing.was_dosed_today()):
                res.crop_id, res.already_handled, res.status = existing.crop_id, True, existing.status.value
                return res
            dets = [_Det("pomegranate_fruit")] * int(e.fruit_count) + [_Det("trunk_base")]
            rec = self.registry.register_or_update(position_3d_m=pos, detections=dets, frame_id=0,
                                                   row_id=req.row_id, confidence=float(e.species_confidence))
            rec.trunk_base_m = pos
            self.store.save(rec)
            res.crop_id, res.already_handled, res.status = rec.crop_id, False, rec.status.value
        except Exception as ex:                    # unknown memory state: tell the mission not to stop
            self.get_logger().error(f"register failed: {ex}")
            res.crop_id, res.already_handled, res.status = "", True, "error"
        return res

    def _record(self, req, res):
        try:
            rec = self.store.get(req.crop_id)
            if rec is None:
                res.ok = False
                return res
            now = datetime.now(timezone.utc).isoformat()
            stage = rec.growth_stage.value
            ev = self.DoseEvent(timestamp=now, dose_ml=round(float(req.dose_ml), 2),
                                fertilizer_type=self.kb.get_recommended_fertilizer(stage),
                                outcome="COMPLETED" if req.outcome == "DOSED" else req.outcome,
                                gates_passed="4/4" if req.outcome == "DOSED" else req.outcome,
                                ibvs_error_cm=float(req.nozzle_err_cm), s2_confidence=float(req.s2_confidence),
                                s2_reasoning=req.reason[:500], growth_stage_at_dose=stage)
            tb = req.trunk_base
            if (tb.x, tb.y, tb.z) != (0.0, 0.0, 0.0):    # refined at the stop (multi-frame, standstill)
                rec.trunk_base_m = (float(tb.x), float(tb.y), float(tb.z))
            if req.outcome == "DOSED":
                rec.record_dose(ev)
            elif req.outcome == "MANUAL_REVIEW":
                rec.record_manual_review(ev)
            else:
                rec.record_skip(req.reason)
            self.store.save(rec)
            self.handled.add(req.crop_id)
            self.get_logger().info(f"{req.crop_id}: {req.outcome} {req.dose_ml:.1f} mL -> {rec.status.value}")
            res.ok = True
        except Exception as ex:
            self.get_logger().error(f"record failed: {ex}")
            res.ok = False
        return res


def main():
    rclpy.init()
    node = MemoryNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
