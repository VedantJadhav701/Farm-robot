"""
Multi-Row Serpentine Navigation (Phase 3)
=========================================
Skid-steer helpers for driving a seeded n_rows x trees_per_row orchard:
  - Lane following along +x (heading=+1, yaw 0) or -x (heading=-1, yaw pi).
  - Headland U-turn: run-out past the bed end, pivot 90 deg, cross the
    headland to the next lane, pivot 90 deg into the reversed heading.

Skid-steer pivoting needs breakaway torque above the 0.9 cruise clip
(measured: +/-0.9 -> 0.07 rad/s, +/-1.2 -> 0.46 rad/s on the 85 kg rover),
so pivots use PIVOT_CMD_MAX; straight driving keeps the 0.9 clip.

Uses only rover pose (odometry/IMU); never reads tree ground truth.
"""

from dataclasses import dataclass
from typing import List, Tuple
import numpy as np

CRUISE_CMD_MAX = 0.9
PIVOT_CMD_MAX = 1.3
PIVOT_BREAKAWAY_CMD = 1.02


def wrap_angle(a: float) -> float:
    return float((a + np.pi) % (2.0 * np.pi) - np.pi)


def heading_yaw(heading: int) -> float:
    return 0.0 if heading >= 0 else float(np.pi)


def forward_speed(vx: float, vy: float, yaw: float) -> float:
    return float(vx * np.cos(yaw) + vy * np.sin(yaw))


def line_follow_cmd(
    x: float,
    y: float,
    yaw: float,
    v_fwd: float,
    line_xy: Tuple[float, float],
    line_yaw: float,
    v_target: float,
    k_v: float = 0.8,
    ff: float = 0.18,
    throttle_lim: Tuple[float, float] = (-0.4, 0.75),
) -> Tuple[float, float]:
    """(left, right) wheel commands tracking the line through line_xy with direction line_yaw."""
    throttle = float(np.clip(k_v * (v_target - v_fwd) + ff, *throttle_lim))
    # Signed cross-track error, positive = left of the line direction
    e_lat = -np.sin(line_yaw) * (x - line_xy[0]) + np.cos(line_yaw) * (y - line_xy[1])
    yaw_des = line_yaw - float(np.clip(1.4 * e_lat, -0.55, 0.55))
    steer = float(np.clip(4.5 * wrap_angle(yaw - yaw_des), -CRUISE_CMD_MAX, CRUISE_CMD_MAX))
    return (
        float(np.clip(throttle + steer, -CRUISE_CMD_MAX, CRUISE_CMD_MAX)),
        float(np.clip(throttle - steer, -CRUISE_CMD_MAX, CRUISE_CMD_MAX)),
    )


def lane_follow_cmd(
    x: float, y: float, yaw: float, v_fwd: float, lane_y: float, heading: int, v_target: float, **kw
) -> Tuple[float, float]:
    return line_follow_cmd(x, y, yaw, v_fwd, (0.0, lane_y), heading_yaw(heading), v_target, **kw)


@dataclass
class HeadlandTurn:
    """RUNOUT -> PIVOT_OUT -> TRANSIT -> PIVOT_IN -> done."""
    x_turn: float
    lane_from_y: float
    lane_to_y: float
    heading: int  # direction driven in the finishing lane
    stage: str = "RUNOUT"
    done: bool = False
    _settle: int = 0

    @property
    def transit_yaw(self) -> float:
        return float(np.pi / 2.0) if self.lane_to_y >= self.lane_from_y else float(-np.pi / 2.0)

    def step(self, x: float, y: float, yaw: float, v_fwd: float, yaw_rate: float) -> Tuple[float, float]:
        if self.done:
            return 0.0, 0.0
        if self.stage == "RUNOUT":
            rem = (self.x_turn - x) * self.heading
            if rem <= 0.0:
                return self._stop_then(v_fwd, "PIVOT_OUT")
            return lane_follow_cmd(x, y, yaw, v_fwd, self.lane_from_y, self.heading, 0.55 if rem > 0.8 else 0.2)
        if self.stage == "PIVOT_OUT":
            return self._pivot(yaw, yaw_rate, self.transit_yaw, "TRANSIT")
        if self.stage == "TRANSIT":
            rem = (self.lane_to_y - y) * (1.0 if self.transit_yaw > 0 else -1.0)
            if rem <= 0.0:
                return self._stop_then(v_fwd, "PIVOT_IN")
            return line_follow_cmd(x, y, yaw, v_fwd, (self.x_turn, 0.0), self.transit_yaw, 0.5 if rem > 0.8 else 0.2)
        if self.stage == "PIVOT_IN":
            return self._pivot(yaw, yaw_rate, heading_yaw(-self.heading), "DONE")
        return 0.0, 0.0

    def _stop_then(self, v_fwd: float, next_stage: str) -> Tuple[float, float]:
        if abs(v_fwd) <= 0.03:
            self.stage = next_stage
            return 0.0, 0.0
        brake = float(np.clip(-2.5 * v_fwd, -0.8, 0.8))
        return brake, brake

    def _pivot(self, yaw: float, yaw_rate: float, target_yaw: float, next_stage: str) -> Tuple[float, float]:
        err = wrap_angle(target_yaw - yaw)
        if abs(err) < 0.03:
            if abs(yaw_rate) < 0.05:
                self._settle += 1
                if self._settle >= 5:
                    self._settle = 0
                    self.stage = next_stage
                    self.done = next_stage == "DONE"
            return 0.0, 0.0
        self._settle = 0
        return pivot_cmd(err, yaw_rate)


def pivot_cmd(err: float, yaw_rate: float) -> Tuple[float, float]:
    """(left, right) for an in-place skid-steer pivot toward a heading error (rad)."""
    mag = min(PIVOT_CMD_MAX, PIVOT_BREAKAWAY_CMD + 0.35 * abs(err))
    # Ease off when already rotating fast toward the target
    if abs(yaw_rate) > 0.6 and np.sign(yaw_rate) == np.sign(err):
        mag = PIVOT_BREAKAWAY_CMD * 0.9
    cmd = float(np.sign(err)) * mag
    # CCW (positive err) -> left wheels back, right wheels forward
    return -cmd, cmd


@dataclass
class WaypointDriver:
    """Follows an arbitrary polyline (e.g. a farmer driving the survey with the remote):
    stop, pivot onto each segment, then line-follow it to the next waypoint."""
    waypoints: List[Tuple[float, float]]
    v_cruise: float = 0.5
    i: int = 1
    stage: str = "PIVOT"
    done: bool = False
    _settle: int = 0

    def step(self, x: float, y: float, yaw: float, v_fwd: float, yaw_rate: float) -> Tuple[float, float]:
        if self.done or self.i >= len(self.waypoints):
            self.done = True
            return 0.0, 0.0
        (x0, y0), (x1, y1) = self.waypoints[self.i - 1], self.waypoints[self.i]
        seg_yaw = float(np.arctan2(y1 - y0, x1 - x0))
        if self.stage == "PIVOT":
            if abs(v_fwd) > 0.03:
                brake = float(np.clip(-2.5 * v_fwd, -0.8, 0.8))
                return brake, brake
            err = wrap_angle(seg_yaw - yaw)
            if abs(err) < 0.04 and abs(yaw_rate) < 0.05:
                self._settle += 1
                if self._settle >= 5:
                    self._settle, self.stage = 0, "DRIVE"
                return 0.0, 0.0
            self._settle = 0
            return pivot_cmd(err, yaw_rate)
        rem = (x1 - x) * np.cos(seg_yaw) + (y1 - y) * np.sin(seg_yaw)
        if rem <= 0.05:
            self.i += 1
            self.stage = "PIVOT"
            return 0.0, 0.0
        return line_follow_cmd(x, y, yaw, v_fwd, (x0, y0), seg_yaw, self.v_cruise if rem > 0.8 else 0.2)
