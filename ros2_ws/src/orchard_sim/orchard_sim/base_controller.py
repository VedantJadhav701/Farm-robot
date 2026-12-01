"""
Skid-steer base velocity controller (cmd_vel -> wheel motor commands)
=====================================================================
Plays the role of the real robot's motor driver: tracks a commanded body velocity
(linear m/s, angular rad/s) by running a PI loop on each side's wheel speed and outputs
normalised motor commands in [-cmd_max, cmd_max] (MuJoCo motors with gear 25).

Pure numpy, no ROS: unit-tested directly against the MuJoCo rover.
"""

from dataclasses import dataclass

WHEEL_RADIUS_M = 0.15
TRACK_M = 0.68


@dataclass
class SkidSteerController:
    kp: float = 0.35
    ki: float = 1.2
    cmd_max: float = 1.3
    i_max: float = 1.3
    yaw_ki: float = 6.0          # outer loop on measured body yaw rate (IMU gyro): skid-steer slips
    yaw_i_max: float = 3.0
    v_ki: float = 1.5            # outer loop on measured forward speed (odometry)
    v_i_max: float = 0.5
    radius: float = WHEEL_RADIUS_M
    track: float = TRACK_M
    _il: float = 0.0
    _ir: float = 0.0
    _iw: float = 0.0
    _iv: float = 0.0

    def wheel_targets(self, v: float, w: float):
        """Wheel angular speeds (rad/s) for body (v, w); skid-steer slip is absorbed by the PI loop."""
        return (v - w * self.track / 2.0) / self.radius, (v + w * self.track / 2.0) / self.radius

    def reset(self):
        self._il = self._ir = self._iw = self._iv = 0.0

    def step(self, v: float, w: float, wl_meas: float, wr_meas: float, dt: float, yaw_rate_meas=None,
             v_meas=None):
        """Returns (left_cmd, right_cmd). Zero command -> integrators bleed off.
        yaw_rate_meas (IMU gyro z): an outer integral loop raises the wheel speed difference
        until the BODY turns at w, compensating skid-steer slip."""
        if yaw_rate_meas is not None and w != 0.0:
            self._iw = max(-self.yaw_i_max, min(self.yaw_i_max, self._iw + self.yaw_ki * (w - yaw_rate_meas) * dt))
        elif w == 0.0:
            self._iw *= 0.9
        if v_meas is not None and v != 0.0:
            self._iv = max(-self.v_i_max, min(self.v_i_max, self._iv + self.v_ki * (v - v_meas) * dt))
        elif v == 0.0:
            self._iv *= 0.9
        tl, tr = self.wheel_targets(v + self._iv, w + self._iw)
        el, er = tl - wl_meas, tr - wr_meas
        self._il = max(-self.i_max, min(self.i_max, self._il + self.ki * el * dt))
        self._ir = max(-self.i_max, min(self.i_max, self._ir + self.ki * er * dt))
        if v == 0.0 and w == 0.0:
            self._il *= 0.9
            self._ir *= 0.9
        cl = max(-self.cmd_max, min(self.cmd_max, self.kp * el + self._il))
        cr = max(-self.cmd_max, min(self.cmd_max, self.kp * er + self._ir))
        return cl, cr
