"""Safety supervisor core: every way a pour can go wrong must end with the pump closed."""

from orchard_safety.safety_core import SafetyCore, State


def ready(core, now, flow=0.0, nozzle=1.0, arm_home=False):
    i = core.inp
    i.speed_mps, i.speed_t = 0.0, now
    i.roll_deg, i.pitch_deg, i.imu_t = 1.0, -0.5, now
    i.nozzle_err_cm, i.nozzle_t = nozzle, now
    i.flow_total_ml, i.valve_closed, i.arm_at_home = flow, True, arm_home


def pour(core, t=0.0, crop="F01-R01-C0001", dose=80.0):
    ready(core, t)
    core.on_authorization(crop, True, dose, t)
    return core.request_pour(crop, dose, t)


def test_happy_path_pours_exact_dose_then_requires_retract_before_driving():
    c = SafetyCore()
    assert pour(c) == (True, "accepted")
    out = c.tick(0.1)
    assert out.pump_open and out.pump_target_ml == 80.0 and out.cmd_vel == (0.0, 0.0)
    ready(c, 0.5, flow=80.0)
    c.inp.valve_closed = True
    c.tick(0.5)                                      # dose reached -> VERIFY_FLOW
    out = c.tick(0.6)
    assert c.results["F01-R01-C0001"] == "COMPLETED" and not out.pump_open
    out = c.tick(0.7, cmd_vel_request=(0.4, 0.0))    # arm still out: base locked
    assert out.cmd_vel == (0.0, 0.0) and c.state == State.ARM_ACTIVE
    c.inp.arm_at_home = True
    ready(c, 0.8, flow=80.0, arm_home=True)
    out = c.tick(0.8, cmd_vel_request=(0.4, 0.0))
    assert out.cmd_vel == (0.4, 0.0) and c.state == State.IDLE


def test_no_authorization_veto_expired_or_wrong_dose_is_rejected():
    c = SafetyCore()
    ready(c, 0.0)
    assert not c.request_pour("A", 80.0, 0.0)[0]                    # no authorization
    c.on_authorization("A", False, 80.0, 0.0)
    assert "vetoed" in c.request_pour("A", 80.0, 0.0)[1]
    c.on_authorization("B", True, 80.0, 0.0)
    ready(c, 20.0)
    assert "expired" in c.request_pour("B", 80.0, 20.0)[1]
    c.on_authorization("C", True, 80.0, 20.0)
    assert "clamp" in c.request_pour("C", 120.0, 20.0)[1]           # not the approved dose
    c.on_authorization("D", True, 900.0, 20.0)
    assert "clamp" in c.request_pour("D", 900.0, 20.0)[1]           # outside 10-500 mL


def test_same_tree_never_dosed_twice_and_authorization_is_single_use():
    c = SafetyCore()
    assert pour(c)[0]
    c.tick(0.1)
    ready(c, 0.5, flow=80.0)
    c.tick(0.5)
    c.tick(0.6)
    ready(c, 1.0, flow=80.0)
    c.on_authorization("F01-R01-C0001", True, 80.0, 1.0)
    assert "already dosed" in c.request_pour("F01-R01-C0001", 80.0, 1.0)[1]


def test_base_moving_or_tilted_or_stale_sensors_block_the_pour():
    c = SafetyCore()
    ready(c, 0.0)
    c.inp.speed_mps = 0.1
    c.on_authorization("A", True, 80.0, 0.0)
    assert "G1" in c.request_pour("A", 80.0, 0.0)[1]
    ready(c, 0.0)
    c.inp.roll_deg = 20.0
    assert "tilt" in c.request_pour("A", 80.0, 0.0)[1]
    ready(c, 0.0)
    assert "stale" in c.request_pour("A", 80.0, 2.0)[1]             # sensors 2 s old


def test_nozzle_misaligned_or_unmeasured_blocks_the_pour():
    c = SafetyCore()
    ready(c, 0.0, nozzle=7.5)
    c.on_authorization("A", True, 80.0, 0.0)
    assert "G2" in c.request_pour("A", 80.0, 0.0)[1]
    ready(c, 0.0)
    c.inp.nozzle_err_cm = None
    assert "unmeasured" in c.request_pour("A", 80.0, 0.0)[1]


def test_base_moves_mid_pour_closes_pump_and_never_retries():
    c = SafetyCore()
    assert pour(c)[0]
    ready(c, 0.2, flow=30.0)
    c.inp.speed_mps = 0.2
    out = c.tick(0.2)
    assert not out.pump_open and c.results["F01-R01-C0001"] == "ABORTED_G1"
    assert "F01-R01-C0001" in c.dosed                                # partial dose: no automatic re-pour


def test_pour_timeout_closes_pump():
    c = SafetyCore()
    assert pour(c)[0]
    ready(c, 6.0, flow=20.0)                                          # nozzle clogged: flow too slow
    out = c.tick(6.0)
    assert not out.pump_open and c.results["F01-R01-C0001"] == "ABORTED_TIMEOUT"


def test_flow_mismatch_is_pump_fault_and_stuck_valve_latches_estop():
    c = SafetyCore()
    assert pour(c, crop="A")[0]
    ready(c, 0.5, flow=80.0)
    c.tick(0.5)
    ready(c, 0.6, flow=120.0)                                         # over-delivered
    c.tick(0.6)                                                       # still inside settle window
    c.tick(1.7)
    assert c.results["A"] == "PUMP_FAULT" and c.state == State.ARM_ACTIVE
    c2 = SafetyCore()
    assert pour(c2, crop="B")[0]
    ready(c2, 0.5, flow=80.0)
    c2.tick(0.5)
    c2.inp.valve_closed = False
    c2.tick(1.7)
    assert c2.state == State.ESTOP


def test_flow_meter_total_is_a_baseline_not_reset():
    c = SafetyCore()
    ready(c, 0.0, flow=1000.0)                                        # meter already counted 1 L earlier
    c.on_authorization("A", True, 80.0, 0.0)
    assert c.request_pour("A", 80.0, 0.0)[0]
    ready(c, 0.3, flow=1040.0)
    assert c.tick(0.3).pump_open                                      # only 40 mL delivered so far
    ready(c, 0.6, flow=1080.0)
    c.tick(0.6)
    c.tick(0.7)
    assert c.results["A"] == "COMPLETED"


def test_estop_latches_everything_and_reset_needs_a_stopped_base():
    c = SafetyCore()
    assert pour(c)[0]
    c.estop()
    out = c.tick(0.1, cmd_vel_request=(0.5, 0.0))
    assert out.cmd_vel == (0.0, 0.0) and not out.pump_open and not out.arm_enabled
    assert c.results["F01-R01-C0001"] == "ABORTED_ESTOP"
    ready(c, 0.2)
    c.inp.speed_mps = 0.3
    assert not c.reset_estop(0.2)[0]
    ready(c, 0.3, arm_home=True)
    assert c.reset_estop(0.3)[0] and c.state == State.IDLE


def test_drive_command_is_speed_limited_and_arm_locked_while_moving():
    c = SafetyCore()
    ready(c, 0.0, arm_home=True)
    out = c.tick(0.0, cmd_vel_request=(3.0, 0.2))
    assert out.cmd_vel == (0.6, 0.2) and out.arm_enabled            # stopped -> arm may move
    c.inp.speed_mps = 0.4
    out = c.tick(0.0, cmd_vel_request=(0.4, 0.0))
    assert not out.arm_enabled                                       # moving -> arm locked
