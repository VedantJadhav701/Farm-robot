"""
brain_node — System 2 (pomegranate DSLM 1.5B Q8_0 via Ollama) as a ROS 2 node
=============================================================================
Services                                         Publishes
  /brain/evaluate  orchard_interfaces/EvaluateTree   /brain/dose_authorization  DoseAuthorization
                                                     (every decision, approved or not; the safety
                                                      node turns an approval into a single-use,
                                                      10 s pour permit for that crop_id)
The brain never commands an actuator. Any failure answers approved = false.

Parameters: ollama_url (default http://localhost:11434/api/generate; from WSL use the Windows
host IP), model (only the pomegranate fine-tune is accepted), dose_ml, memory_db_path (optional).
"""

import os
import sys
import time
from pathlib import Path

import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter

from orchard_interfaces.msg import DoseAuthorization
from orchard_interfaces.srv import EvaluateTree

from .brain_core import BrainCore, Evidence


def repo_root() -> Path:
    env = os.environ.get("ORCHARD_REPO")
    if env:
        return Path(env)
    for p in Path(__file__).resolve().parents:
        if (p / "src" / "brain" / "decision_maker.py").exists():
            return p
    raise RuntimeError("Set ORCHARD_REPO to the physical-ai-robotics-venture checkout")


class BrainNode(Node):
    def __init__(self):
        super().__init__("brain_node", parameter_overrides=[Parameter("use_sim_time", value=True)])
        p = self.declare_parameter
        root = repo_root()
        sys.path.insert(0, str(root))
        url = p("ollama_url", "http://localhost:11434/api/generate").value
        model = p("model", "pomegranate-dslm:1.5b-q8_0").value
        memory = None
        db = p("memory_db_path", "").value
        if db:
            from src.memory import CropMemoryStore
            memory = CropMemoryStore(db_path=db, json_dir=str(Path(db).with_suffix("")) + "_records")
        self.core = BrainCore(str(root), url, model, dose_ml=p("dose_ml", 80.0).value, memory_store=memory)
        self.pub = self.create_publisher(DoseAuthorization, "/brain/dose_authorization", 10)
        self.create_service(EvaluateTree, "/brain/evaluate", self._evaluate)
        self.get_logger().info(f"System 2 ready: {model} at {url}")

    def _evaluate(self, req, res):
        e = req.evidence
        ev = Evidence(trunk_xyz=(e.trunk_base.x, e.trunk_base.y, e.trunk_base.z),
                      trunk_confidence=e.trunk_confidence, base_visible=e.base_visible,
                      fruit_count=e.fruit_count, fruit_confidence=e.fruit_confidence,
                      species_confidence=e.species_confidence)
        t0 = time.monotonic()
        d = self.core.decide(req.crop_id, req.row_id, ev, req.dose_ml, req.trees_completed)
        a = DoseAuthorization()
        a.header.stamp = self.get_clock().now().to_msg()
        a.crop_id, a.approved, a.dose_ml = req.crop_id, d.approved, d.dose_ml
        a.confidence, a.reason, a.model = d.confidence, d.reason[:500], d.model
        self.pub.publish(a)
        self.get_logger().info(f"{req.crop_id}: {'APPROVED' if d.approved else 'REJECTED'} {d.dose_ml:.0f} mL "
                               f"in {time.monotonic() - t0:.2f} s - {d.reason[:140]}")
        res.authorization = a
        return res


def main():
    rclpy.init()
    node = BrainNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
