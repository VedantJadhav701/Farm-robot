"""
arm_core — pour-arm control without ROS (unit-testable).

Same control law as the monolithic engine's EXTEND_POUR / RETRACT phases:
  * pour point = 12.5 cm from the trunk base toward the rover, 10 cm above the base
  * joint goal = analytic IK (src/control/kinematics.py) toward pour point + trim
  * commanded joints low-pass filtered: q <- 0.65 q + 0.35 q_goal (the engine's servo step)
  * after 0.8 s, when the nozzle is within 12 cm, trim += 0.06 * error (clamped to ±6 cm)
  * stow: linear blend from the last commanded pose to home over 1.2 s

Difference from the engine, on purpose: the nozzle error (gate G2) is measured from the
arm's joint ENCODERS + chassis odometry through forward kinematics, as on the real robot,
not read from the simulator's tool-tip site.
"""

from typing import Optional, Sequence, Tuple

import numpy as np

RING_OFFSET_M = 0.125
POUR_HEIGHT_ABOVE_BASE_M = 0.10
PITCH = -0.6
TRIM_AFTER_S = 0.8
STOW_S = 1.2
ROLL_TOL_RAD = 0.05


def quat_wxyz_to_mat(w: float, x: float, y: float, z: float) -> np.ndarray:
    n = np.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


class ArmCore:
    def __init__(self, kin, home_q: Optional[Sequence[float]] = None):
        self.kin = kin                                   # src.control.kinematics.ArmKinematics
        self.home_q = np.asarray(home_q if home_q is not None else kin.home_q, dtype=np.float64)
        self.q_cmd = self.home_q.copy()
        self.mode = "STOW"
        self.trunk: Optional[np.ndarray] = None
        self.trim = np.zeros(3)
        self.t_mode = 0.0
        self.stow_from = self.home_q.copy()
        self.target: Optional[np.ndarray] = None

    # ── geometry ──
    def nozzle_world(self, pos: Sequence[float], quat_wxyz: Sequence[float], q_meas: Sequence[float]) -> np.ndarray:
        """Nozzle (tool tip) in the odom frame from chassis pose + measured joint angles."""
        r = quat_wxyz_to_mat(*quat_wxyz)
        local = self.kin.arm_base_local + self.kin.fk_tool_tip_local(np.asarray(q_meas, dtype=np.float64))
        return np.asarray(pos, dtype=np.float64) + r @ local

    def pour_target(self, rover_xy: Tuple[float, float]) -> np.ndarray:
        pt = self.kin.compute_precision_pour_target(self.trunk, ring_offset_m=RING_OFFSET_M, rover_xy=rover_xy)
        pt[2] = float(self.trunk[2]) + POUR_HEIGHT_ABOVE_BASE_M
        return pt

    # ── commands ──
    def command_pour(self, trunk_xyz: Sequence[float], t: float):
        self.mode, self.trunk, self.trim, self.t_mode = "POUR", np.asarray(trunk_xyz, dtype=np.float64), np.zeros(3), t

    def command_stow(self, t: float):
        if self.mode != "STOW":
            self.stow_from = self.q_cmd.copy()
        self.mode, self.t_mode, self.target = "STOW", t, None

    # ── control step ──
    def step(self, t: float, pos, quat_wxyz, q_meas) -> Tuple[np.ndarray, Optional[float]]:
        """Returns (joint command, nozzle error cm or None)."""
        if self.mode == "STOW":
            a = min(1.0, (t - self.t_mode) / STOW_S)
            self.q_cmd = (1.0 - a) * self.stow_from + a * self.home_q
            return self.q_cmd.copy(), None
        w, x, y, z = quat_wxyz
        yaw = float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))
        self.target = self.pour_target((float(pos[0]), float(pos[1])))
        q_meas = np.asarray(q_meas, dtype=np.float64)
        err_cm = None
        # FK models the arm with both roll joints at 0 (they are always commanded to 0). If an
        # encoder says otherwise the nozzle position is unknown -> unmeasured -> G2 fails.
        if abs(q_meas[3]) <= ROLL_TOL_RAD and abs(q_meas[5]) <= ROLL_TOL_RAD:
            err_vec = self.target - self.nozzle_world(pos, quat_wxyz, q_meas)
            err_cm = float(np.linalg.norm(err_vec) * 100.0)
        if err_cm is not None and t - self.t_mode >= TRIM_AFTER_S and err_cm < 12.0:
            self.trim = np.clip(self.trim + 0.06 * err_vec, -0.06, 0.06)
        goal = self.kin.solve_ik_world((float(pos[0]), float(pos[1]), float(pos[2]), yaw), self.target + self.trim,
                                       target_pitch=PITCH)
        self.q_cmd = 0.65 * self.q_cmd + 0.35 * goal
        return self.q_cmd.copy(), err_cm
