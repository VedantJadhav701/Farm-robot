"""
sim_bridge_node — MuJoCo orchard as a ROS 2 robot
==================================================
Publishes exactly what the real robot's drivers will publish and obeys exactly the commands
the real actuators accept, so every other node runs unchanged on hardware later.

Publishes                                   Subscribes (all come from safety_node)
  /clock                rosgraph_msgs/Clock   /cmd_vel           geometry_msgs/Twist
  /odom                 nav_msgs/Odometry     /arm/enable        std_msgs/Bool
  /imu/data             sensor_msgs/Imu       /pump/command_ml   std_msgs/Float32 (0 = close)
  /arm/joint_states     sensor_msgs/JointState
  /camera/{left,right}/image_raw   sensor_msgs/Image (rgb8)      /arm/joint_command
  /camera/{left,right}/depth       sensor_msgs/Image (32FC1, m)    std_msgs/Float64MultiArray (6)
  /camera/{left,right}/camera_info sensor_msgs/CameraInfo          (from arm_node; applied only
  /pump/flow_total_ml   std_msgs/Float32                            while /arm/enable is true)
  /pump/valve_closed    std_msgs/Bool
  /tf        odom -> base_link (from the same odometry as /odom)
  /tf_static base_link -> camera_{left,right}_optical (fixed camera mounts, ROS optical convention)

Odometry is the chassis state plus optional noise (wheel-odometry stand-in); no tree positions
or other ground truth are published.
"""

import math
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

import mujoco
import numpy as np
import rclpy
from builtin_interfaces.msg import Time
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import CameraInfo, Image, Imu, JointState
from geometry_msgs.msg import TransformStamped
from std_msgs.msg import Bool, Float32, Float64MultiArray
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster

from .base_controller import SkidSteerController

ARM_JOINTS = 6
ARM_JOINT_NAMES = ("joint_1_yaw", "joint_2_shoulder", "joint_3_elbow",
                   "joint_4_forearm_roll", "joint_5_wrist_pitch", "joint_6_wrist_roll")
CAMERAS = {"left": "rover_orchard_cam", "right": "rover_orchard_cam_right"}
# ROS optical frame (x right, y down, z forward) <-> MuJoCo/OpenGL camera (x right, y up, z back)
OPTICAL_TO_GL = np.diag([1.0, -1.0, -1.0])


def _mat_to_quat_xyzw(r):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(r, dtype=np.float64).reshape(9))
    return float(q[1]), float(q[2]), float(q[3]), float(q[0])


def repo_root() -> Path:
    env = os.environ.get("ORCHARD_REPO")
    if env:
        return Path(env)
    for p in Path(__file__).resolve().parents:
        if (p / "src" / "sim" / "orchard_world_gen.py").exists():
            return p
    raise RuntimeError("Set ORCHARD_REPO to the physical-ai-robotics-venture checkout")


def stamp(t: float) -> Time:
    sec = int(t)
    return Time(sec=sec, nanosec=int((t - sec) * 1e9))


class SimBridgeNode(Node):
    def __init__(self):
        super().__init__("sim_bridge_node")
        p = self.declare_parameter
        self.cam_hz = p("camera_hz", 5.0).value
        self.ctrl_hz = p("control_hz", 50.0).value
        self.realtime = p("realtime_factor", 1.0).value
        self.odom_noise = p("odom_speed_noise", 0.0).value
        self.flow_rate = p("pump_flow_ml_per_s", 250.0).value
        w, h = p("image_width", 640).value, p("image_height", 480).value

        root = repo_root()
        sys.path.insert(0, str(root))
        from src.sim.orchard_world_gen import generate_orchard_xml
        from src.sim.sim_config import load_sim_config
        cfg_path = p("sim_config", "").value or str(root / "configs/sim_100tree_phase3.json")
        cfg = load_sim_config(cfg_path)
        xml = os.path.join(tempfile.mkdtemp(), f"orchard_{cfg.world_seed}.xml")
        generate_orchard_xml(xml, seed=cfg.world_seed, n_rows=cfg.n_rows, trees_per_row=cfg.trees_per_row,
                             row_spacing_m=cfg.row_spacing_m, tree_spacing_m=cfg.tree_spacing_m)
        self.m = mujoco.MjModel.from_xml_path(xml)
        self.d = mujoco.MjData(self.m)
        mujoco.mj_forward(self.m, self.d)
        self.renderer = mujoco.Renderer(self.m, h, w)
        self.cam_ids = {k: mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_CAMERA, v) for k, v in CAMERAS.items()}
        jid = lambda n: mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, n)  # noqa: E731
        self.wheel_dof = {n: self.m.jnt_dofadr[jid(f"joint_wheel_{n}")] for n in ("fl", "fr", "rl", "rr")}
        arm_j = [jid(n) for n in ARM_JOINT_NAMES]
        self.arm_dofs = [int(self.m.jnt_dofadr[j]) for j in arm_j]       # for gravity compensation
        self.arm_qadr = [int(self.m.jnt_qposadr[j]) for j in arm_j]
        # Stowed pose = the engine's home (src/control/kinematics.ArmKinematics.home_q); start stowed
        from src.control.kinematics import ArmKinematics
        self.home_q = np.asarray(ArmKinematics().home_q, dtype=float)
        self.d.qpos[self.arm_qadr] = self.home_q
        self.d.ctrl[4:10] = self.home_q
        mujoco.mj_forward(self.m, self.d)
        self.arm_q = self.home_q.copy()
        self.base = SkidSteerController()
        self.rng = np.random.default_rng(0)

        self.cmd = (0.0, 0.0)
        self.arm_enabled = False
        self.pump_target, self.pump_open, self.pour_ml, self.flow_total = 0.0, False, 0.0, 0.0
        self.lock = threading.Lock()

        sensor_qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT)
        # Camera frames are ~1 MB: best-effort loses a whole frame when one UDP fragment drops,
        # so cameras publish RELIABLE (still compatible with best-effort subscribers).
        cam_qos = QoSProfile(depth=2, reliability=ReliabilityPolicy.RELIABLE)
        self.pub_clock = self.create_publisher(Clock, "/clock", 10)
        self.pub_odom = self.create_publisher(Odometry, "/odom", sensor_qos)
        self.pub_imu = self.create_publisher(Imu, "/imu/data", sensor_qos)
        self.pub_js = self.create_publisher(JointState, "/arm/joint_states", 10)
        self.pub_home = self.create_publisher(Bool, "/arm/at_home", 10)   # joint encoders vs stowed pose
        self.pub_flow = self.create_publisher(Float32, "/pump/flow_total_ml", 10)
        self.pub_valve = self.create_publisher(Bool, "/pump/valve_closed", 10)
        self.pub_img = {k: self.create_publisher(Image, f"/camera/{k}/image_raw", cam_qos) for k in CAMERAS}
        self.pub_depth = {k: self.create_publisher(Image, f"/camera/{k}/depth", cam_qos) for k in CAMERAS}
        self.pub_info = {k: self.create_publisher(CameraInfo, f"/camera/{k}/camera_info", cam_qos) for k in CAMERAS}
        self.tf_pub = TransformBroadcaster(self)
        self.tf_static = StaticTransformBroadcaster(self)
        self._publish_camera_mounts()
        self.create_subscription(Twist, "/cmd_vel", self._cmd_vel, 10)
        self.create_subscription(Bool, "/arm/enable", self._arm_enable, 10)
        self.create_subscription(Float64MultiArray, "/arm/joint_command", self._arm_cmd, 10)
        self.create_subscription(Float32, "/pump/command_ml", self._pump_cmd, 10)

        self._stop = threading.Event()
        self.thread = threading.Thread(target=self._physics_loop, daemon=True)
        self.thread.start()
        self.get_logger().info(f"MuJoCo orchard {cfg.n_rows}x{cfg.trees_per_row} (seed {cfg.world_seed}) running")

    # ── commands (from safety_node / arm_node) ──
    def _cmd_vel(self, m):
        with self.lock:
            self.cmd = (m.linear.x, m.angular.z)

    def _arm_enable(self, m):
        with self.lock:
            self.arm_enabled = bool(m.data)

    def _arm_cmd(self, m):
        if len(m.data) == ARM_JOINTS:
            with self.lock:
                if self.arm_enabled:                       # disabled arm holds its last pose (brakes)
                    self.arm_q = np.asarray(m.data, dtype=float)

    def _pump_cmd(self, m):
        with self.lock:
            target = float(m.data)
            if target <= 0.0:
                self.pump_open = False
            elif not self.pump_open and target != self.pump_target:
                self.pump_open, self.pour_ml = True, 0.0     # new pour
            self.pump_target = max(0.0, target)

    # ── physics + sensors ──
    def _physics_loop(self):
        dt = self.m.opt.timestep
        ctrl_every = max(1, int(round(1.0 / (self.ctrl_hz * dt))))
        cam_every = max(1, int(round(1.0 / (self.cam_hz * dt))))
        k, wall0, sim0 = 0, time.perf_counter(), self.d.time
        while not self._stop.is_set() and rclpy.ok():
            with self.lock:
                if k % ctrl_every == 0:
                    self._control(dt * ctrl_every)
                self.d.qfrc_applied[self.arm_dofs] = self.d.qfrc_bias[self.arm_dofs]   # arm gravity comp
                mujoco.mj_step(self.m, self.d)
                if self.pump_open:
                    step = self.flow_rate * dt
                    self.pour_ml += step
                    self.flow_total += step
                    if self.pour_ml >= self.pump_target:
                        self.pump_open = False
                t = self.d.time
            if k % ctrl_every == 0 or k % cam_every == 0:     # camera frames always have a pose
                self._publish_state(t)
            if k % cam_every == 0:
                self._publish_cameras(t)
            k += 1
            if self.realtime > 0:
                ahead = (t - sim0) / self.realtime - (time.perf_counter() - wall0)
                if ahead > 0.002:
                    time.sleep(ahead)

    def _control(self, dt):
        d = self.d
        qw, qx, qy, qz = d.qpos[3:7]
        yaw = math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
        v_fwd = math.cos(yaw) * d.qvel[0] + math.sin(yaw) * d.qvel[1]
        wl = (d.qvel[self.wheel_dof["fl"]] + d.qvel[self.wheel_dof["rl"]]) / 2.0
        wr = (d.qvel[self.wheel_dof["fr"]] + d.qvel[self.wheel_dof["rr"]]) / 2.0
        cl, cr = self.base.step(*self.cmd, wl, wr, dt, yaw_rate_meas=d.qvel[5], v_meas=v_fwd)
        d.ctrl[0] = d.ctrl[2] = cl
        d.ctrl[1] = d.ctrl[3] = cr
        d.ctrl[4:10] = self.arm_q

    def _publish_state(self, t):
        st = stamp(t)
        self.pub_clock.publish(Clock(clock=st))
        with self.lock:
            q, v = self.d.qpos[:7].copy(), self.d.qvel[:6].copy()
            arm_pos = self.d.qpos[self.arm_qadr].copy()
            flow, closed = self.flow_total, not self.pump_open
        o = Odometry()
        o.header.stamp, o.header.frame_id, o.child_frame_id = st, "odom", "base_link"
        o.pose.pose.position.x, o.pose.pose.position.y, o.pose.pose.position.z = map(float, q[:3])
        o.pose.pose.orientation.w, o.pose.pose.orientation.x, o.pose.pose.orientation.y, o.pose.pose.orientation.z = map(float, q[3:7])
        qw, qx, qy, qz = q[3:7]
        yaw = math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
        v_fwd = math.cos(yaw) * v[0] + math.sin(yaw) * v[1]
        v_fwd += self.rng.normal(0.0, self.odom_noise) if self.odom_noise > 0 else 0.0
        o.twist.twist.linear.x, o.twist.twist.angular.z = float(v_fwd), float(v[5])
        self.pub_odom.publish(o)
        tf = TransformStamped()
        tf.header.stamp, tf.header.frame_id, tf.child_frame_id = st, "odom", "base_link"
        tf.transform.translation.x, tf.transform.translation.y, tf.transform.translation.z = map(float, q[:3])
        tf.transform.rotation = o.pose.pose.orientation
        self.tf_pub.sendTransform(tf)
        imu = Imu()
        imu.header.stamp, imu.header.frame_id = st, "base_link"
        imu.orientation.w, imu.orientation.x, imu.orientation.y, imu.orientation.z = map(float, q[3:7])
        imu.angular_velocity.x, imu.angular_velocity.y, imu.angular_velocity.z = map(float, v[3:6])
        self.pub_imu.publish(imu)
        js = JointState()
        js.header.stamp = st
        js.name = list(ARM_JOINT_NAMES)
        js.position = [float(a) for a in arm_pos]
        self.pub_js.publish(js)
        self.pub_home.publish(Bool(data=bool(np.max(np.abs(arm_pos - self.home_q)) < 0.05)))
        self.pub_flow.publish(Float32(data=float(flow)))
        self.pub_valve.publish(Bool(data=closed))

    def _publish_cameras(self, t):
        st = stamp(t)
        for name, cid in self.cam_ids.items():
            if cid < 0 or (self.pub_img[name].get_subscription_count() == 0
                           and self.pub_depth[name].get_subscription_count() == 0):
                continue                                  # do not render for nobody
            with self.lock:
                self.renderer.update_scene(self.d, camera=cid)
                rgb = self.renderer.render().copy()
                self.renderer.enable_depth_rendering()
                self.renderer.update_scene(self.d, camera=cid)
                depth = self.renderer.render().astype(np.float32)
                self.renderer.disable_depth_rendering()
                fovy = float(self.m.cam_fovy[cid])
            h, w = rgb.shape[:2]
            frame = f"camera_{name}_optical"
            img = Image(height=h, width=w, encoding="rgb8", step=w * 3, data=rgb.tobytes())
            img.header.stamp, img.header.frame_id = st, frame
            self.pub_img[name].publish(img)
            dimg = Image(height=h, width=w, encoding="32FC1", step=w * 4, data=depth.tobytes())
            dimg.header.stamp, dimg.header.frame_id = st, frame
            self.pub_depth[name].publish(dimg)
            f = 0.5 * h / math.tan(math.radians(fovy) / 2.0)
            info = CameraInfo(height=h, width=w, k=[f, 0.0, w / 2.0, 0.0, f, h / 2.0, 0.0, 0.0, 1.0])
            info.header.stamp, info.header.frame_id = st, frame
            self.pub_info[name].publish(info)

    def _publish_camera_mounts(self):
        chassis = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "rover_chassis")
        mounts = []
        for name, cid in self.cam_ids.items():
            if cid < 0:
                continue
            if int(self.m.cam_bodyid[cid]) != chassis:
                raise RuntimeError(f"camera {name} is not mounted on rover_chassis")
            r_gl = np.zeros(9)
            mujoco.mju_quat2Mat(r_gl, self.m.cam_quat[cid])
            t = TransformStamped()
            t.header.stamp = stamp(self.d.time)
            t.header.frame_id, t.child_frame_id = "base_link", f"camera_{name}_optical"
            t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = map(float, self.m.cam_pos[cid])
            (t.transform.rotation.x, t.transform.rotation.y, t.transform.rotation.z,
             t.transform.rotation.w) = _mat_to_quat_xyzw(r_gl.reshape(3, 3) @ OPTICAL_TO_GL)
            mounts.append(t)
        self.tf_static.sendTransform(mounts)

    def destroy_node(self):
        self._stop.set()
        self.thread.join(timeout=2.0)
        super().destroy_node()


def main():
    rclpy.init()
    node = SimBridgeNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
