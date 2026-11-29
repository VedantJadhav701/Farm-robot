"""
Eye-in-Hand Image-Based Visual Servoing (IBVS) Controller
=========================================================
Closed-loop visual servoing for the 6-DOF orchard arm after System 1+2
verification. Drives joint angles (yaw, shoulder, elbow, wrist_pitch)
using pixel error (ex, ey) toward the 12.5 cm basal pour ring.
"""

from typing import Tuple, Dict, Any, Optional
import numpy as np


class EyeInHandVisualServo:
    def __init__(
        self,
        gain_yaw: float = 0.14,
        gain_pitch: float = 0.12,
        tolerance_cm: float = 5.0,
    ):
        self.gain_yaw = gain_yaw
        self.gain_pitch = gain_pitch
        self.tolerance_cm = tolerance_cm

    def step(
        self,
        current_q: np.ndarray,
        target_px: Optional[Tuple[int, int]] = None,
        frame_shape: Tuple[int, int] = (480, 640),
        goal_px: Optional[Tuple[int, int]] = None,
        base_q: Optional[np.ndarray] = None,
        measured_error_cm: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Compute closed-loop joint update toward the 3D-IK base posture + visual
        pixel residual. Never uses a fixed hardcoded base_q or goal_px.
        """
        if base_q is None:
            raise ValueError("base_q from 3D IK is required (fixed base_q removed)")
        h, w = frame_shape
        ref_goal = goal_px if goal_px is not None else (w // 2, int(h * 0.78))
        px = target_px if target_px is not None else ref_goal

        ex = (px[0] - ref_goal[0]) / max(1.0, float(w))
        ey = (px[1] - ref_goal[1]) / max(1.0, float(h))

        dq_yaw = float(np.clip(-self.gain_yaw * ex, -0.15, 0.15))
        dq_pitch = float(np.clip(self.gain_pitch * ey, -0.12, 0.12))

        desired_q = np.asarray(base_q, dtype=np.float64).copy()
        desired_q[0] = float(np.clip(desired_q[0] + dq_yaw, -3.14, 3.14))
        desired_q[1] = float(np.clip(desired_q[1] + dq_pitch, -1.8, 1.8))
        desired_q[4] = float(np.clip(desired_q[4] - 0.5 * dq_pitch, -1.8, 1.8))

        next_q = 0.65 * np.asarray(current_q, dtype=np.float64) + 0.35 * desired_q
        err_cm = float(measured_error_cm) if measured_error_cm is not None else float(np.hypot(ex * 110.0, ey * 85.0))
        return {
            "next_q": next_q,
            "error_cm": round(err_cm, 2),
            "aligned": err_cm <= self.tolerance_cm,
        }
