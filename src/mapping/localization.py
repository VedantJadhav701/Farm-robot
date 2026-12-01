"""
Robot pose estimation for mapping (no simulator ground truth)
=============================================================
Dead reckoning from wheel odometry + gyro, optionally corrected by GNSS fixes:
  mode "odometry" : wheels + IMU only (drifts; the pilot's no-infrastructure option)
  mode "gps"      : + plain GNSS, ~2.5 m 1-sigma at 1 Hz (offline, no corrections)
  mode "rtk"      : + RTK GNSS, ~2 cm 1-sigma at 5 Hz, dropping out under canopy

The simulated sensors corrupt true body-frame speed / yaw rate with a fixed scale error,
gyro bias and white noise, so drift behaves like real wheel encoders + MEMS IMU. Fusion is a
per-axis Kalman-style blend whose gain follows the sensor variances.
"""

import math
from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np


@dataclass
class SensorNoise:
    wheel_scale_error: float = 0.015      # 1.5% systematic encoder scale error (tyre wear, slip)
    wheel_speed_sigma: float = 0.01       # m/s white noise
    gyro_bias: float = 0.0005             # rad/s residual bias after calibration (~1.7 deg/min)
    gyro_sigma: float = 0.003             # rad/s white noise
    gps_sigma_m: float = 2.5
    gps_period_s: float = 1.0
    rtk_sigma_m: float = 0.02
    rtk_period_s: float = 0.2
    rtk_dropout_prob: float = 0.15        # fraction of RTK epochs lost (canopy / multipath)


@dataclass
class PoseEstimator:
    mode: str = "odometry"
    noise: SensorNoise = field(default_factory=SensorNoise)
    seed: int = 0
    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0
    var_xy: float = 0.0                   # position variance of the estimate (m^2)

    def __post_init__(self):
        assert self.mode in ("odometry", "gps", "rtk"), self.mode
        self._rng = np.random.default_rng(self.seed)
        self._t_last_fix = 0.0

    def reset(self, x: float = 0.0, y: float = 0.0, yaw: float = 0.0):
        self.x, self.y, self.yaw, self.var_xy, self._t_last_fix = x, y, yaw, 0.0, 0.0

    @property
    def pose(self) -> Tuple[float, float, float]:
        return self.x, self.y, self.yaw

    def predict(self, v_fwd_true: float, yaw_rate_true: float, dt: float):
        """Integrate one step from (simulated) wheel encoders and gyro."""
        n = self.noise
        v = v_fwd_true * (1.0 + n.wheel_scale_error) + self._rng.normal(0.0, n.wheel_speed_sigma)
        w = yaw_rate_true + n.gyro_bias + self._rng.normal(0.0, n.gyro_sigma)
        self.yaw = math.atan2(math.sin(self.yaw + w * dt), math.cos(self.yaw + w * dt))
        self.x += v * math.cos(self.yaw) * dt
        self.y += v * math.sin(self.yaw) * dt
        # Process noise per second. Scale error and gyro bias are systematic, so drift grows much
        # faster than white noise alone; modelling it as a 3 cm/s floor + scale + heading term keeps
        # the filter from over-trusting odometry (otherwise RTK fixes get too little weight).
        q = (0.03 + n.wheel_scale_error * abs(v)) ** 2 + (abs(v) * 0.02) ** 2
        self.var_xy += q * dt

    def gnss_update(self, t: float, x_true: float, y_true: float, under_canopy: bool = False) -> Optional[Tuple[float, float]]:
        """Simulated GNSS fix at the receiver's rate; returns the fix used (map frame) or None."""
        if self.mode == "odometry":
            return None
        n = self.noise
        period, sigma = (n.gps_period_s, n.gps_sigma_m) if self.mode == "gps" else (n.rtk_period_s, n.rtk_sigma_m)
        if t - self._t_last_fix < period:
            return None
        self._t_last_fix = t
        if self.mode == "rtk" and under_canopy and self._rng.random() < n.rtk_dropout_prob * 3:
            return None
        if self.mode == "rtk" and self._rng.random() < n.rtk_dropout_prob:
            return None
        fx, fy = x_true + self._rng.normal(0.0, sigma), y_true + self._rng.normal(0.0, sigma)
        k = self.var_xy / (self.var_xy + sigma ** 2) if (self.var_xy + sigma ** 2) > 0 else 0.0
        self.x += k * (fx - self.x)
        self.y += k * (fy - self.y)
        self.var_xy *= (1.0 - k)
        return fx, fy

    def landmark_correction(self, dx: float, dy: float, dyaw: float, gain: float):
        """Apply a correction from re-observed mapped trunks (see SurveyMapper)."""
        self.x += gain * dx
        self.y += gain * dy
        self.yaw = math.atan2(math.sin(self.yaw + gain * dyaw), math.cos(self.yaw + gain * dyaw))
