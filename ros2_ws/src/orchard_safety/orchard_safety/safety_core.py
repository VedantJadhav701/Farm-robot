"""
Deterministic safety supervisor core (no ROS imports, unit-testable anywhere)
=============================================================================
The ONLY component allowed to command the pump, the arm and the wheels. Planners (mission,
System 2, operator cockpit) can only *request*; this core decides.

Gates (same thresholds as src/hardware/ros2_actuator_bridge.py):
  G1 base stopped   |speed| <= 0.02 m/s and |roll|,|pitch| <= 12 deg  (checked continuously)
  G2 nozzle aligned measured nozzle error <= 5 cm (None = unmeasured = fail)
  G3 flow verified  delivered within max(5 mL, 15%) of the dose AND valve confirmed closed
  G4 arm retracted  arm at home before the base may move again

Pre-pour authorization (all required): System 2 approval for this crop_id, fresh (<= auth_ttl_s),
dose inside [10, 500] mL and equal to the approved dose, crop not already dosed this session.

Fail-closed rules: any missing/stale input counts as unsafe; e-stop latches until an explicit
reset while stopped; an exception in the node must leave outputs at "stop, pump closed".
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Optional, Set, Tuple

MIN_DOSE_ML, MAX_DOSE_ML = 10.0, 500.0


class State(str, Enum):
    IDLE = "IDLE"              # base may drive (arm home), no pour in progress
    ARM_ACTIVE = "ARM_ACTIVE"  # arm away from home: base locked
    POURING = "POURING"        # pump open: base + arm locked, G1/G2 watched every tick
    VERIFY_FLOW = "VERIFY_FLOW"  # pump closed, waiting for flow/valve confirmation (G3)
    ESTOP = "ESTOP"            # latched: everything stopped until reset


@dataclass
class Limits:
    max_speed_mps: float = 0.02
    max_tilt_deg: float = 12.0
    max_nozzle_err_cm: float = 5.0
    flow_tol_frac: float = 0.15
    flow_tol_min_ml: float = 5.0
    auth_ttl_s: float = 10.0
    sensor_ttl_s: float = 0.5
    max_pour_s: float = 5.0
    max_speed_cmd_mps: float = 0.6
    verify_settle_s: float = 1.0


@dataclass
class Inputs:
    """Latest sensor values with their receive times (seconds, same clock as `now`)."""
    speed_mps: Optional[float] = None
    speed_t: float = -1e9
    roll_deg: Optional[float] = None
    pitch_deg: Optional[float] = None
    imu_t: float = -1e9
    nozzle_err_cm: Optional[float] = None
    nozzle_t: float = -1e9
    flow_total_ml: Optional[float] = None    # cumulative flow-meter total (never reset by the pump)
    valve_closed: Optional[bool] = None
    arm_at_home: Optional[bool] = None


@dataclass
class Authorization:
    crop_id: str
    approved: bool
    dose_ml: float
    t: float


@dataclass
class Outputs:
    cmd_vel: Tuple[float, float] = (0.0, 0.0)   # (linear m/s, angular rad/s) actually sent to the base
    pump_open: bool = False
    pump_target_ml: float = 0.0
    arm_enabled: bool = False                    # arm commands are forwarded only when True


@dataclass
class SafetyCore:
    limits: Limits = field(default_factory=Limits)
    inp: Inputs = field(default_factory=Inputs)
    state: State = State.IDLE
    reason: str = "startup"
    gates: Dict[str, Optional[bool]] = field(default_factory=lambda: {"G1": None, "G2": None, "G3": None, "G4": None})
    auths: Dict[str, Authorization] = field(default_factory=dict)
    dosed: Set[str] = field(default_factory=set)
    pour_crop: Optional[str] = None
    pour_dose_ml: float = 0.0
    pour_t0: float = 0.0
    flow_base_ml: float = 0.0
    verify_t0: float = 0.0
    results: Dict[str, str] = field(default_factory=dict)   # crop_id -> COMPLETED / PUMP_FAULT / ABORTED_*

    # ── gate checks ────────────────────────────────────────────────────────
    def g1(self, now: float) -> Tuple[bool, str]:
        i, L = self.inp, self.limits
        if i.speed_mps is None or now - i.speed_t > L.sensor_ttl_s:
            return False, "G1: odometry missing or stale"
        if i.roll_deg is None or i.pitch_deg is None or now - i.imu_t > L.sensor_ttl_s:
            return False, "G1: IMU missing or stale"
        if abs(i.speed_mps) > L.max_speed_mps:
            return False, f"G1: base moving ({i.speed_mps:.3f} m/s)"
        if abs(i.roll_deg) > L.max_tilt_deg or abs(i.pitch_deg) > L.max_tilt_deg:
            return False, f"G1: tilt {i.roll_deg:.1f}/{i.pitch_deg:.1f} deg > {L.max_tilt_deg}"
        return True, "G1: base stopped and level"

    def g2(self, now: float) -> Tuple[bool, str]:
        i, L = self.inp, self.limits
        if i.nozzle_err_cm is None or now - i.nozzle_t > L.sensor_ttl_s:
            return False, "G2: nozzle error unmeasured or stale"
        if i.nozzle_err_cm > L.max_nozzle_err_cm:
            return False, f"G2: nozzle {i.nozzle_err_cm:.1f} cm > {L.max_nozzle_err_cm} cm"
        return True, f"G2: nozzle aligned ({i.nozzle_err_cm:.1f} cm)"

    def delivered_ml(self) -> Optional[float]:
        t = self.inp.flow_total_ml
        return None if t is None else t - self.flow_base_ml

    def g3(self) -> Tuple[bool, str]:
        i, L = self.inp, self.limits
        got = self.delivered_ml()
        if got is None:
            return False, "G3: no flow measurement"
        tol = max(L.flow_tol_min_ml, self.pour_dose_ml * L.flow_tol_frac)
        if abs(got - self.pour_dose_ml) > tol:
            return False, f"G3: delivered {got:.1f} mL vs {self.pour_dose_ml:.1f} mL"
        if i.valve_closed is not True:
            return False, "G3: valve not confirmed closed"
        return True, f"G3: delivered {got:.1f} mL, valve closed"

    def g4(self) -> Tuple[bool, str]:
        return (True, "G4: arm at home") if self.inp.arm_at_home is True else (False, "G4: arm not at home")

    # ── requests from planners ─────────────────────────────────────────────
    def on_authorization(self, crop_id: str, approved: bool, dose_ml: float, now: float):
        self.auths[crop_id] = Authorization(crop_id, bool(approved), float(dose_ml), now)

    def request_pour(self, crop_id: str, dose_ml: float, now: float) -> Tuple[bool, str]:
        """Mission asks to open the pump for crop_id. Returns (accepted, reason)."""
        if self.state == State.ESTOP:
            return False, "rejected: e-stop latched"
        if self.state in (State.POURING, State.VERIFY_FLOW):
            return False, "rejected: another pour in progress"
        if crop_id in self.dosed:
            return False, f"rejected: {crop_id} already dosed this session"
        a = self.auths.get(crop_id)
        if a is None:
            return False, f"rejected: no System 2 authorization for {crop_id}"
        if not a.approved:
            return False, f"rejected: System 2 vetoed {crop_id}"
        if now - a.t > self.limits.auth_ttl_s:
            return False, "rejected: authorization expired"
        if not (MIN_DOSE_ML <= dose_ml <= MAX_DOSE_ML) or abs(dose_ml - a.dose_ml) > 1e-6:
            return False, f"rejected: dose {dose_ml} mL outside clamp or not the approved {a.dose_ml} mL"
        ok1, r1 = self.g1(now)
        ok2, r2 = self.g2(now)
        self.gates["G1"], self.gates["G2"] = ok1, ok2
        if not ok1:
            return False, "rejected: " + r1
        if not ok2:
            return False, "rejected: " + r2
        if self.inp.flow_total_ml is None:
            return False, "rejected: flow meter not reporting"
        self.flow_base_ml = self.inp.flow_total_ml
        self.state, self.pour_crop, self.pour_dose_ml, self.pour_t0 = State.POURING, crop_id, float(dose_ml), now
        self.gates["G3"], self.gates["G4"] = None, False
        del self.auths[crop_id]                      # an authorization is single-use
        self.reason = f"pouring {dose_ml:.0f} mL on {crop_id}"
        return True, "accepted"

    def estop(self, reason: str = "operator e-stop"):
        if self.state == State.POURING and self.pour_crop:
            self.results[self.pour_crop] = "ABORTED_ESTOP"
            self.dosed.add(self.pour_crop)           # partial dose: never re-pour automatically
        self.state, self.reason = State.ESTOP, reason

    def reset_estop(self, now: float) -> Tuple[bool, str]:
        if self.state != State.ESTOP:
            return False, "not in e-stop"
        ok1, r1 = self.g1(now)
        if not ok1:
            return False, "cannot reset: " + r1
        self.state, self.reason = (State.IDLE if self.inp.arm_at_home else State.ARM_ACTIVE), "e-stop reset"
        self.pour_crop = None
        return True, "reset"

    # ── periodic evaluation ────────────────────────────────────────────────
    def tick(self, now: float, cmd_vel_request: Tuple[float, float] = (0.0, 0.0),
             arm_request_active: bool = False) -> Outputs:
        """Called at a fixed rate. Returns what may actually reach the actuators."""
        out = Outputs()
        if self.state == State.ESTOP:
            return out                                 # everything stopped
        ok1, r1 = self.g1(now)
        self.gates["G1"] = ok1
        g4ok, _ = self.g4()
        self.gates["G4"] = g4ok

        if self.state == State.POURING:
            ok2, r2 = self.g2(now)
            self.gates["G2"] = ok2
            delivered = self.delivered_ml() or 0.0
            timeout = now - self.pour_t0 > self.limits.max_pour_s
            if not ok1 or not ok2 or timeout:
                why = r1 if not ok1 else (r2 if not ok2 else "pour timeout")
                self.results[self.pour_crop] = "ABORTED_" + ("G1" if not ok1 else "G2" if not ok2 else "TIMEOUT")
                self.dosed.add(self.pour_crop)
                self.state, self.reason, self.verify_t0 = State.VERIFY_FLOW, "pour aborted: " + why, now
                return out
            if delivered >= self.pour_dose_ml:
                self.state, self.reason, self.verify_t0 = State.VERIFY_FLOW, "dose delivered, verifying valve", now
                return out
            out.pump_open, out.pump_target_ml = True, self.pour_dose_ml
            return out

        if self.state == State.VERIFY_FLOW:
            ok3, r3 = self.g3()
            self.gates["G3"] = ok3
            if not ok3 and now - self.verify_t0 < self.limits.verify_settle_s:
                self.reason = "waiting for flow/valve confirmation"
                return out                             # pump stays closed while confirmation settles
            if self.pour_crop and self.pour_crop not in self.results:
                self.results[self.pour_crop] = "COMPLETED" if ok3 else "PUMP_FAULT"
                self.dosed.add(self.pour_crop)
            if not ok3 and self.inp.valve_closed is not True:
                self.estop("G3: valve stuck open")     # cannot make safe by software: latch
                return Outputs()
            self.pour_crop = None
            self.state, self.reason = State.ARM_ACTIVE, r3
            out.arm_enabled = ok1
            return out

        # IDLE / ARM_ACTIVE
        if not g4ok:
            self.state = State.ARM_ACTIVE
            out.arm_enabled = ok1
            self.reason = "base locked: arm not at home"
            return out
        self.state = State.IDLE
        lin, ang = cmd_vel_request
        lim = self.limits.max_speed_cmd_mps
        out.cmd_vel = (max(-lim, min(lim, lin)), ang)
        out.arm_enabled = ok1                          # arm may only leave home while base is stopped
        self.reason = "ready"
        return out
