"""
safety_node — the only node with authority over the wheels, the arm and the pump.

Subscribes (sensors + requests)          Publishes (to actuator drivers)
  /odom                nav_msgs/Odometry   /cmd_vel           geometry_msgs/Twist  (limited, 0 when unsafe)
  /imu/data            sensor_msgs/Imu     /pump/command_ml   std_msgs/Float32     (target mL, 0 = closed)
  /arm/nozzle_error_cm std_msgs/Float32    /arm/enable        std_msgs/Bool
  /pump/flow_total_ml  std_msgs/Float32    /safety/state      orchard_interfaces/SafetyState
  /pump/valve_closed   std_msgs/Bool
  /arm/at_home         std_msgs/Bool       Services
  /brain/dose_authorization  DoseAuthorization   /safety/request_pour  orchard_interfaces/RequestPour
  /cmd_vel_request     geometry_msgs/Twist          /safety/reset_estop   std_srvs/Trigger
  /safety/estop        std_msgs/Bool  (true = stop; latches)

All decisions are made by SafetyCore (pure Python, unit-tested). If anything in this node raises,
it publishes stop / pump closed and latches e-stop.
"""

import math

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Imu
from std_msgs.msg import Bool, Float32
from std_srvs.srv import Trigger

from orchard_interfaces.msg import DoseAuthorization, SafetyState
from orchard_interfaces.srv import RequestPour

from .safety_core import Limits, SafetyCore


def _gate(v):
    return -1 if v is None else int(bool(v))


def roll_pitch_deg(q):
    sinr = 2.0 * (q.w * q.x + q.y * q.z)
    cosr = 1.0 - 2.0 * (q.x * q.x + q.y * q.y)
    sinp = max(-1.0, min(1.0, 2.0 * (q.w * q.y - q.z * q.x)))
    return math.degrees(math.atan2(sinr, cosr)), math.degrees(math.asin(sinp))


class SafetyNode(Node):
    def __init__(self):
        super().__init__("safety_node")
        p = self.declare_parameter
        lim = Limits(
            max_speed_mps=p("max_speed_mps", 0.02).value,
            max_tilt_deg=p("max_tilt_deg", 12.0).value,
            max_nozzle_err_cm=p("max_nozzle_err_cm", 5.0).value,
            auth_ttl_s=p("auth_ttl_s", 10.0).value,
            sensor_ttl_s=p("sensor_ttl_s", 0.5).value,
            max_pour_s=p("max_pour_s", 5.0).value,
            max_speed_cmd_mps=p("max_speed_cmd_mps", 0.6).value,
        )
        self.core = SafetyCore(limits=lim)
        self.cmd_req = (0.0, 0.0)
        self.cmd_req_t = -1e9

        sensor_qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(Odometry, "/odom", self._odom, sensor_qos)
        self.create_subscription(Imu, "/imu/data", self._imu, sensor_qos)
        self.create_subscription(Float32, "/arm/nozzle_error_cm", self._nozzle, 10)
        self.create_subscription(Float32, "/pump/flow_total_ml", self._flow, 10)
        self.create_subscription(Bool, "/pump/valve_closed", self._valve, 10)
        self.create_subscription(Bool, "/arm/at_home", self._arm_home, 10)
        self.create_subscription(DoseAuthorization, "/brain/dose_authorization", self._auth, 10)
        self.create_subscription(Twist, "/cmd_vel_request", self._cmd_req, 10)
        self.create_subscription(Bool, "/safety/estop", self._estop, 10)

        self.pub_cmd = self.create_publisher(Twist, "/cmd_vel", 10)
        self.pub_pump = self.create_publisher(Float32, "/pump/command_ml", 10)
        self.pub_arm = self.create_publisher(Bool, "/arm/enable", 10)
        self.pub_state = self.create_publisher(SafetyState, "/safety/state", 10)
        self.reported, self.last_result = set(), ("", "", 0.0)
        self.create_service(RequestPour, "/safety/request_pour", self._request_pour)
        self.create_service(Trigger, "/safety/reset_estop", self._reset)
        self.create_timer(1.0 / p("rate_hz", 50.0).value, self._tick)
        self.get_logger().info("safety_node up: wheels, arm and pump are gated here")

    def now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    # ── inputs ──
    def _odom(self, m):
        v = m.twist.twist.linear
        self.core.inp.speed_mps, self.core.inp.speed_t = math.hypot(v.x, v.y), self.now()

    def _imu(self, m):
        r, p = roll_pitch_deg(m.orientation)
        self.core.inp.roll_deg, self.core.inp.pitch_deg, self.core.inp.imu_t = r, p, self.now()

    def _nozzle(self, m):
        self.core.inp.nozzle_err_cm = None if math.isnan(m.data) else float(m.data)
        self.core.inp.nozzle_t = self.now()

    def _flow(self, m):
        self.core.inp.flow_total_ml = float(m.data)

    def _valve(self, m):
        self.core.inp.valve_closed = bool(m.data)

    def _arm_home(self, m):
        self.core.inp.arm_at_home = bool(m.data)

    def _auth(self, m):
        self.core.on_authorization(m.crop_id, m.approved, m.dose_ml, self.now())

    def _cmd_req(self, m):
        self.cmd_req, self.cmd_req_t = (m.linear.x, m.angular.z), self.now()

    def _estop(self, m):
        if m.data:
            self.core.estop("e-stop topic")
            self._publish_stop()

    # ── services ──
    def _request_pour(self, req, res):
        res.accepted, res.reason = self.core.request_pour(req.crop_id, float(req.dose_ml), self.now())
        self.get_logger().info(f"pour {req.crop_id} {req.dose_ml:.0f} mL: {res.reason}")
        return res

    def _reset(self, _req, res):
        res.success, res.message = self.core.reset_estop(self.now())
        return res

    # ── outputs ──
    def _publish_stop(self):
        self.pub_cmd.publish(Twist())
        self.pub_pump.publish(Float32(data=0.0))
        self.pub_arm.publish(Bool(data=False))

    def _tick(self):
        try:
            now = self.now()
            req = self.cmd_req if now - self.cmd_req_t < 0.5 else (0.0, 0.0)   # stale request = stop
            out = self.core.tick(now, cmd_vel_request=req)
            tw = Twist()
            tw.linear.x, tw.angular.z = out.cmd_vel
            self.pub_cmd.publish(tw)
            self.pub_pump.publish(Float32(data=out.pump_target_ml if out.pump_open else 0.0))
            self.pub_arm.publish(Bool(data=out.arm_enabled))
            c = self.core
            st = SafetyState(state=c.state.value, reason=c.reason, g1=_gate(c.gates["G1"]), g2=_gate(c.gates["G2"]),
                             g3=_gate(c.gates["G3"]), g4=_gate(c.gates["G4"]), pour_crop_id=c.pour_crop or "",
                             delivered_ml=float(c.delivered_ml() or 0.0) if c.pour_crop else 0.0,
                             trees_dosed=sum(r == "COMPLETED" for r in c.results.values()))
            # Report each finished pour once the flow/valve check is over (delivered volume is final)
            if c.state.value not in ("POURING", "VERIFY_FLOW"):
                for crop, res in c.results.items():
                    if crop not in self.reported:
                        self.reported.add(crop)
                        self.last_result = (crop, res, float(c.delivered_ml() or 0.0))
            st.last_result_crop_id, st.last_result, st.last_delivered_ml = self.last_result
            st.header.stamp = self.get_clock().now().to_msg()
            self.pub_state.publish(st)
        except Exception as e:                     # fail closed
            self._publish_stop()
            self.core.estop(f"safety_node exception: {e}")
            self.get_logger().error(f"fail-closed: {e}")


def main():
    rclpy.init()
    node = SafetyNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node._publish_stop()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
