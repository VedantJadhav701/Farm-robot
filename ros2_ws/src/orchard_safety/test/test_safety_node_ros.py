"""ROS 2 integration test: real safety_node, fake sensors, pour request over the service.

Runs only where rclpy is available (colcon test in the ROS 2 workspace)."""

import time

import pytest

rclpy = pytest.importorskip("rclpy")

from geometry_msgs.msg import Twist  # noqa: E402
from nav_msgs.msg import Odometry  # noqa: E402
from rclpy.executors import SingleThreadedExecutor  # noqa: E402
from sensor_msgs.msg import Imu  # noqa: E402
from std_msgs.msg import Bool, Float32  # noqa: E402

from orchard_interfaces.msg import DoseAuthorization, SafetyState  # noqa: E402
from orchard_interfaces.srv import RequestPour  # noqa: E402
from orchard_safety.safety_node import SafetyNode  # noqa: E402


class FakeRobot:
    def __init__(self, node):
        self.n = node
        self.odom = node.create_publisher(Odometry, "/odom", 10)
        self.imu = node.create_publisher(Imu, "/imu/data", 10)
        self.nozzle = node.create_publisher(Float32, "/arm/nozzle_error_cm", 10)
        self.flow = node.create_publisher(Float32, "/pump/flow_total_ml", 10)
        self.valve = node.create_publisher(Bool, "/pump/valve_closed", 10)
        self.home = node.create_publisher(Bool, "/arm/at_home", 10)
        self.auth = node.create_publisher(DoseAuthorization, "/brain/dose_authorization", 10)
        self.cmd = node.create_publisher(Twist, "/cmd_vel_request", 10)
        self.pump_cmd, self.cmd_vel, self.state = [], [], []
        node.create_subscription(Float32, "/pump/command_ml", lambda m: self.pump_cmd.append(m.data), 10)
        node.create_subscription(Twist, "/cmd_vel", lambda m: self.cmd_vel.append(m.linear.x), 10)
        node.create_subscription(SafetyState, "/safety/state", lambda m: self.state.append(m), 10)
        self.cli = node.create_client(RequestPour, "/safety/request_pour")
        self.flow_ml, self.speed, self.at_home = 0.0, 0.0, True

    def sense(self):
        o = Odometry()
        o.twist.twist.linear.x = self.speed
        self.odom.publish(o)
        i = Imu()
        i.orientation.w = 1.0
        self.imu.publish(i)
        self.nozzle.publish(Float32(data=1.2))
        self.flow.publish(Float32(data=self.flow_ml))
        self.valve.publish(Bool(data=True))
        self.home.publish(Bool(data=self.at_home))


@pytest.fixture
def world():
    rclpy.init()
    safety, test = SafetyNode(), rclpy.create_node("fake_robot")
    ex = SingleThreadedExecutor()
    ex.add_node(safety)
    ex.add_node(test)
    yield ex, FakeRobot(test)
    ex.shutdown()
    safety.destroy_node()
    test.destroy_node()
    rclpy.shutdown()


def spin(ex, robot, seconds):
    end = time.time() + seconds
    while time.time() < end:
        robot.sense()
        ex.spin_once(timeout_sec=0.01)


def call(ex, robot, req):
    fut = robot.cli.call_async(req)
    end = time.time() + 3.0
    while not fut.done() and time.time() < end:
        robot.sense()
        ex.spin_once(timeout_sec=0.01)
    return fut.result()


def test_pour_only_with_authorization_and_exact_dose(world):
    ex, r = world
    spin(ex, r, 0.3)
    res = call(ex, r, RequestPour.Request(crop_id="F01-R01-C0001", dose_ml=80.0))
    assert not res.accepted and "authorization" in res.reason
    r.auth.publish(DoseAuthorization(crop_id="F01-R01-C0001", approved=True, dose_ml=80.0, confidence=0.93))
    spin(ex, r, 0.2)
    res = call(ex, r, RequestPour.Request(crop_id="F01-R01-C0001", dose_ml=80.0))
    assert res.accepted, res.reason
    spin(ex, r, 0.2)
    assert max(r.pump_cmd) == pytest.approx(80.0)
    r.flow_ml = 80.0
    spin(ex, r, 1.5)
    assert r.pump_cmd[-1] == 0.0
    assert r.state[-1].trees_dosed == 1 and r.state[-1].g3 == 1


def test_drive_request_is_limited_and_blocked_without_sensors(world):
    ex, r = world
    r.cmd.publish(Twist())
    end = time.time() + 0.3
    while time.time() < end:                       # no sensor data at all
        tw = Twist()
        tw.linear.x = 2.0
        r.cmd.publish(tw)
        ex.spin_once(timeout_sec=0.01)
    assert all(v == 0.0 for v in r.cmd_vel[-5:]) or r.state[-1].g1 != 1
    end = time.time() + 0.4
    while time.time() < end:
        tw = Twist()
        tw.linear.x = 2.0
        r.cmd.publish(tw)
        r.sense()
        ex.spin_once(timeout_sec=0.01)
    assert max(r.cmd_vel) == pytest.approx(0.6)    # speed limit applied
