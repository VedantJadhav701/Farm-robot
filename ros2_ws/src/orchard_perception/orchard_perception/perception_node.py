"""
perception_node — System 1 (YOLO) as a ROS 2 node
=================================================
Subscribes                                       Publishes
  /camera/<cam>/image_raw    sensor_msgs/Image     /perception/trees   orchard_interfaces/TreeEvidence
  /camera/<cam>/depth        sensor_msgs/Image       (one message per tree updated by a frame,
  /camera/<cam>/camera_info  sensor_msgs/CameraInfo   trunk base in the odom frame)
  TF  odom -> <camera optical frame>               /perception/image_annotated  (only if subscribed)
Services
  /perception/reset  std_srvs/Trigger   forget all tracks (new row / new mission)

Frames are processed latest-first: if YOLO is slower than the camera, old frames are dropped,
never queued. A frame without a matching depth image, intrinsics or camera pose is skipped.
"""

import os
import sys
import time
from pathlib import Path

import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformListener

from orchard_interfaces.msg import TreeEvidence

from .perception_core import PerceptionCore, PinholeView, quat_to_mat


def repo_root() -> Path:
    env = os.environ.get("ORCHARD_REPO")
    if env:
        return Path(env)
    for p in Path(__file__).resolve().parents:
        if (p / "src" / "perception" / "sim_depth_3d.py").exists():
            return p
    raise RuntimeError("Set ORCHARD_REPO to the physical-ai-robotics-venture checkout")


def _key(stamp) -> int:
    return stamp.sec * 1_000_000_000 + stamp.nanosec


class PerceptionNode(Node):
    def __init__(self):
        super().__init__("perception_node", parameter_overrides=[Parameter("use_sim_time", value=True)])
        p = self.declare_parameter
        cam = p("camera", "left").value
        self.odom_frame = p("odom_frame", "odom").value
        root = repo_root()
        sys.path.insert(0, str(root))
        from src.perception.pomegranate_detector import PomegranateVisionDetector
        from src.sim.sim_config import load_sim_config
        cfg_path = p("sim_config", "").value
        cfg = load_sim_config(cfg_path) if cfg_path else load_sim_config(str(root / "configs/sim_5tree_demo.json"))
        weights = p("weights_path", "").value or str(root / cfg.weights_path)
        conf = p("confidence_threshold", float(cfg.confidence_threshold)).value
        detector = PomegranateVisionDetector(weights_path=weights, confidence_threshold=conf,
                                             nms_conf=cfg.nms_conf, require_yolo=True,
                                             device=p("device", "cpu").value)
        self.core = PerceptionCore(detector, confidence_threshold=conf)
        self.get_logger().info(f"System 1 ready: {Path(weights).name} on camera '{cam}', conf {conf:.2f}")

        # TF on a separate helper node with its own thread. (spin_thread on THIS node let the TF
        # thread also run the YOLO timer, so poses arrived up to 1 s late and 29% of frames
        # were dropped as "no pose".)
        self.tf_node = rclpy.create_node("perception_tf", parameter_overrides=[Parameter("use_sim_time", value=True)])
        self.tf = Buffer(node=self.tf_node)
        self.tf_listener = TransformListener(self.tf, self.tf_node, spin_thread=True)
        # RELIABLE: a ~1 MB depth frame sent best-effort is lost whenever one UDP fragment drops
        self.cam_qos = QoSProfile(depth=2, reliability=ReliabilityPolicy.RELIABLE)
        self.cam, self.cam_subs = None, []
        self.latest_img, self.depths, self.info = None, {}, None
        self._subscribe(cam)
        # Mission selects the camera facing the row (left when driving +x, right when driving -x)
        self.create_subscription(String, "/perception/camera_select", self._select,
                                 QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.pub = self.create_publisher(TreeEvidence, "/perception/trees", 50)
        self.pub_ann = self.create_publisher(Image, "/perception/image_annotated", 2)
        self.create_service(Trigger, "/perception/reset", self._reset)
        self.last_done = -1
        self.frames = 0
        self.stats = {"images": 0, "processed": 0, "no_pose": 0, "dropped": 0, "proc_s": 0.0, "with_det": 0}
        self.create_timer(0.02, self._process)
        self._wall_stats = time.monotonic()
        self.create_timer(1.0, self._log_stats)

    def _log_stats(self):
        if time.monotonic() - self._wall_stats < 10.0:
            return
        s, self._wall_stats = self.stats, time.monotonic()
        mean_ms = 1000.0 * s["proc_s"] / max(1, s["processed"])
        self.get_logger().info(
            f"frames in {s['images']}, processed {s['processed']} ({s['with_det']} with detections, "
            f"{mean_ms:.0f} ms each), unprocessed {s['dropped']}, no pose {s['no_pose']}, "
            f"trees {len(self.core.tracker.tracks)}")

    def _subscribe(self, cam):
        for sub in self.cam_subs:
            self.destroy_subscription(sub)       # unsubscribed camera is no longer rendered
        q = self.cam_qos
        self.cam_subs = [self.create_subscription(Image, f"/camera/{cam}/image_raw", self._img, q),
                         self.create_subscription(Image, f"/camera/{cam}/depth", self._depth, q),
                         self.create_subscription(CameraInfo, f"/camera/{cam}/camera_info", self._info, q)]
        self.cam, self.latest_img, self.depths, self.info = cam, None, {}, None

    def _select(self, m):
        if m.data in ("left", "right") and m.data != self.cam:
            self._subscribe(m.data)
            self.core.reset()                    # tracks belong to the previous row
            self.get_logger().info(f"camera -> {m.data}, tracks cleared")

    def _img(self, m):
        prev = self.latest_img
        if prev is not None and _key(prev.header.stamp) != self.last_done:
            self.stats["dropped"] += 1               # replaced before it could be processed
        self.latest_img = m
        self.stats["images"] += 1

    def _depth(self, m):
        self.depths[_key(m.header.stamp)] = m
        while len(self.depths) > 10:
            self.depths.pop(min(self.depths))

    def _info(self, m):
        self.info = m

    def _reset(self, req, res):
        self.core.reset()
        res.success, res.message = True, "tracks cleared"
        return res

    def _camera_view(self, img):
        t = self.tf.lookup_transform(self.odom_frame, img.header.frame_id, Time.from_msg(img.header.stamp),
                                     timeout=Duration(seconds=0.3))
        tr, q = t.transform.translation, t.transform.rotation
        return PinholeView(self.info.k, img.width, img.height, (tr.x, tr.y, tr.z),
                           quat_to_mat(q.x, q.y, q.z, q.w))

    def _process(self):
        img = self.latest_img
        if img is None or self.info is None or _key(img.header.stamp) == self.last_done:
            return
        k = _key(img.header.stamp)
        dmsg = self.depths.get(k)
        if dmsg is None:
            return                                   # depth for this exact frame not here yet
        try:
            view = self._camera_view(img)
        except Exception as e:                       # no pose for this instant -> no 3-D evidence
            self.stats["no_pose"] += 1
            self.last_done = k                       # give up on this frame; never guess a pose
            self.get_logger().warn(f"no camera pose: {e}", throttle_duration_sec=10.0)
            return
        self.last_done = k
        rgb = np.frombuffer(img.data, np.uint8).reshape(img.height, img.width, 3)
        bgr = np.ascontiguousarray(rgb[:, :, ::-1])
        depth = np.frombuffer(dmsg.data, np.float32).reshape(dmsg.height, dmsg.width)
        t0 = time.monotonic()
        updated = self.core.process(bgr, depth, view)
        self.stats["proc_s"] += time.monotonic() - t0
        self.stats["processed"] += 1
        if self.core.last_vision is not None and self.core.last_vision.all_detections:
            self.stats["with_det"] += 1
        self.frames += 1
        for ev in updated:
            m = TreeEvidence()
            m.header.stamp, m.header.frame_id = img.header.stamp, self.odom_frame
            m.track_id = ev.track_id
            m.trunk_base.x, m.trunk_base.y, m.trunk_base.z = ev.trunk_base
            m.trunk_confidence = ev.trunk_confidence
            m.base_visible = ev.base_visible
            m.fruit_count = ev.fruit_count
            m.fruit_confidence = ev.fruit_confidence
            m.species_confidence = ev.species_confidence
            self.pub.publish(m)
        if self.pub_ann.get_subscription_count() > 0 and self.core.last_vision is not None:
            ann = self.core.detector.draw_detections(bgr, self.core.last_vision)[:, :, ::-1]
            out = Image(height=img.height, width=img.width, encoding="rgb8", step=img.width * 3,
                        data=np.ascontiguousarray(ann).tobytes())
            out.header = img.header
            self.pub_ann.publish(out)


def main():
    rclpy.init()
    node = PerceptionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
