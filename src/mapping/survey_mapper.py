"""
Online tree-landmark mapping during the survey run
==================================================
Input per perception frame (all in the ROBOT BODY frame, i.e. what the sensors measure):
  trunk observations (x, y, z, confidence, base_visible) and fruit observations (x, y, z).
They are placed in the map frame with the ESTIMATED pose (PoseEstimator), associated to
existing tree landmarks (nearest within a gate, one-to-one per frame) and fused.
Fruit observations are many-to-one: each fruit counts as evidence for its nearest landmark
within the canopy radius (hedgerow pomegranate fruit hangs up to ~1.6 m from the trunk).

Drift correction (lightweight landmark SLAM): trunks re-observed on a LATER pass (seen
before, then not seen for a while) give a pose correction — translation from the mean
residual, rotation from 2-D Procrustes — applied with a small gain. Same-pass
re-observations are not used, because they are self-consistent with the drifting pose.
"""

import math
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class TreeLandmark:
    lid: int
    obs_xy: List[Tuple[float, float]] = field(default_factory=list)
    obs_z: List[float] = field(default_factory=list)
    base_visible_obs: int = 0
    max_conf: float = 0.0
    fruit_obs: int = 0
    first_frame: int = 0
    last_frame: int = 0

    @property
    def xy(self) -> Tuple[float, float]:
        a = np.asarray(self.obs_xy)
        return float(np.median(a[:, 0])), float(np.median(a[:, 1]))

    @property
    def sigma_m(self) -> float:
        a = np.asarray(self.obs_xy)
        if len(a) < 2:
            return 0.5
        spread = float(np.sqrt(np.mean(np.sum((a - np.median(a, axis=0)) ** 2, axis=1))))
        return spread / math.sqrt(len(a))


def body_to_map(pose: Tuple[float, float, float], p_body: Sequence[float]) -> Tuple[float, float]:
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    return x + c * p_body[0] - s * p_body[1], y + s * p_body[0] + c * p_body[1]


class SurveyMapper:
    def __init__(self, gate_m: float = 0.6, fruit_gate_m: float = 1.6, revisit_gap_frames: int = 150,
                 min_obs_for_correction: int = 5, correction_gain: float = 0.25):
        self.landmarks: List[TreeLandmark] = []
        self.gate_m = gate_m
        self.fruit_gate_m = fruit_gate_m
        self.revisit_gap_frames = revisit_gap_frames
        self.min_obs_for_correction = min_obs_for_correction
        self.correction_gain = correction_gain
        self.n_corrections = 0
        self._next = 0

    def _nearest(self, pts: List[Tuple[float, float]], gate: float) -> List[Optional[int]]:
        """Many-to-one: index of the nearest landmark within the gate, per point."""
        out: List[Optional[int]] = []
        for p in pts:
            best = min(((math.hypot(p[0] - lm.xy[0], p[1] - lm.xy[1]), j) for j, lm in enumerate(self.landmarks)),
                       default=None)
            out.append(best[1] if best is not None and best[0] <= gate else None)
        return out

    def _associate(self, pts: List[Tuple[float, float]], gate: float) -> List[Optional[int]]:
        """Greedy one-to-one nearest association of map-frame points to landmarks."""
        pairs = []
        for i, p in enumerate(pts):
            for j, lm in enumerate(self.landmarks):
                lx, ly = lm.xy
                d = math.hypot(p[0] - lx, p[1] - ly)
                if d <= gate:
                    pairs.append((d, i, j))
        pairs.sort()
        out: List[Optional[int]] = [None] * len(pts)
        used = set()
        for _, i, j in pairs:
            if out[i] is None and j not in used:
                out[i] = j
                used.add(j)
        return out

    def _pose_correction(self, obs_map, matched, frame) -> Optional[Tuple[float, float, float]]:
        pairs = [(o, self.landmarks[j].xy) for o, j in zip(obs_map, matched)
                 if j is not None
                 and len(self.landmarks[j].obs_xy) >= self.min_obs_for_correction
                 and frame - self.landmarks[j].last_frame > self.revisit_gap_frames]
        if len(pairs) < 2:
            return None
        o = np.array([p[0] for p in pairs])
        m = np.array([p[1] for p in pairs])
        oc, mc = o.mean(axis=0), m.mean(axis=0)
        h = (o - oc).T @ (m - mc)
        dyaw = math.atan2(h[0, 1] - h[1, 0], h[0, 0] + h[1, 1])
        return float(mc[0] - oc[0]), float(mc[1] - oc[1]), dyaw

    def add_frame(self, frame: int, estimator, trunks_body: Sequence[Tuple[float, float, float, float, bool]],
                  fruits_body: Sequence[Tuple[float, float, float]] = ()) -> int:
        """Returns the number of trunk observations fused this frame."""
        if not trunks_body and not fruits_body:
            return 0
        obs_map = [body_to_map(estimator.pose, t[:2]) for t in trunks_body]
        matched = self._associate(obs_map, self.gate_m)
        corr = self._pose_correction(obs_map, matched, frame)
        if corr is not None:
            estimator.landmark_correction(*corr, gain=self.correction_gain)
            self.n_corrections += 1
            obs_map = [body_to_map(estimator.pose, t[:2]) for t in trunks_body]
            matched = self._associate(obs_map, self.gate_m)
        for (bx, by, bz, conf, base_visible), p, j in zip(trunks_body, obs_map, matched):
            if j is None:
                lm = TreeLandmark(lid=self._next, first_frame=frame)
                self._next += 1
                self.landmarks.append(lm)
            else:
                lm = self.landmarks[j]
            lm.obs_xy.append(p)
            lm.obs_z.append(bz)
            lm.base_visible_obs += int(base_visible)
            lm.max_conf = max(lm.max_conf, conf)
            lm.last_frame = frame
        fruit_map = [body_to_map(estimator.pose, f[:2]) for f in fruits_body if f[2] > 0.25]
        for j in self._nearest(fruit_map, self.fruit_gate_m):
            if j is not None:
                self.landmarks[j].fruit_obs += 1
        return len(trunks_body)
