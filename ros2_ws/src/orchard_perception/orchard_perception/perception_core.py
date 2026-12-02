"""
perception_core — System 1 evidence from ROS-style inputs (no ROS imports, unit-testable).

Inputs are what a real robot has: an RGB frame, a metric depth frame, the camera intrinsics
(CameraInfo K) and the camera pose in the odometry frame (from TF). The 3-D trunk / fruit
geometry and the multi-frame tree tracker are the SAME code the monolithic simulation uses
(src/perception/sim_depth_3d.py), so the ROS node reproduces its evidence exactly.

sim_depth_3d reads three MuJoCo fields: model.cam_fovy[cam], data.cam_xpos[cam] and
data.cam_xmat[cam]. `PinholeView` supplies exactly those for camera index 0, built from
CameraInfo + TF instead of the simulator state. No ground truth is involved: in the sim the
camera pose comes from /odom (chassis odometry) composed with the fixed camera mount.
"""

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

# ROS optical frame (x right, y down, z forward) -> OpenGL/MuJoCo camera frame (x right, y up,
# z backward). The same diagonal matrix converts in both directions.
OPTICAL_TO_GL = np.diag([1.0, -1.0, -1.0])


def quat_to_mat(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if n < 1e-12:
        raise ValueError("zero quaternion")
    x, y, z, w = qx / n, qy / n, qz / n, qw / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def mat_to_quat(r: np.ndarray) -> Tuple[float, float, float, float]:
    """Rotation matrix -> (x, y, z, w)."""
    t = float(np.trace(r))
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        return ((r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s, 0.25 * s)
    i = int(np.argmax(np.diag(r)))
    if i == 0:
        s = math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2
        return (0.25 * s, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s, (r[2, 1] - r[1, 2]) / s)
    if i == 1:
        s = math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2
        return ((r[0, 1] + r[1, 0]) / s, 0.25 * s, (r[1, 2] + r[2, 1]) / s, (r[0, 2] - r[2, 0]) / s)
    s = math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2
    return ((r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, 0.25 * s, (r[1, 0] - r[0, 1]) / s)


class PinholeView:
    """The three camera fields sim_depth_3d reads, for camera index 0, from CameraInfo + TF.

    sim_depth_3d models an undistorted pinhole with fx == fy and the principal point at the
    image centre (true for the simulated cameras). Any other calibration is refused rather
    than silently producing wrong 3-D positions; a real camera needs rectified images first.
    """

    def __init__(self, k: Sequence[float], width: int, height: int,
                 t_odom_cam: Sequence[float], r_odom_optical: np.ndarray):
        fx, fy, cx, cy = float(k[0]), float(k[4]), float(k[2]), float(k[5])
        if fy <= 0 or abs(fx - fy) > 0.5 or abs(cx - width / 2.0) > 0.5 or abs(cy - height / 2.0) > 0.5:
            raise ValueError(f"unsupported intrinsics fx={fx} fy={fy} cx={cx} cy={cy} for {width}x{height}")
        self.cam_fovy = np.array([math.degrees(2.0 * math.atan((height / 2.0) / fy))])
        self.cam_xpos = np.asarray(t_odom_cam, dtype=np.float64).reshape(1, 3)
        self.cam_xmat = (np.asarray(r_odom_optical, dtype=np.float64) @ OPTICAL_TO_GL).reshape(1, 9)


@dataclass
class TreeEvidenceOut:
    """One tree as seen so far (mirrors orchard_interfaces/TreeEvidence)."""
    track_id: str
    trunk_base: Tuple[float, float, float]     # odom frame, metres
    trunk_confidence: float
    base_visible: bool
    fruit_count: int                           # distinct fruit (repeat sightings merged)
    fruit_confidence: float
    species_confidence: float


def count_distinct(points: List[Tuple[float, float, float]], radius_m: float = 0.08) -> int:
    """The tracker stores one fruit position per sighting; merge sightings of the same fruit."""
    centers: List[np.ndarray] = []
    for p in points:
        a = np.asarray(p, dtype=np.float64)
        if not any(np.linalg.norm(a - c) <= radius_m for c in centers):
            centers.append(a)
    return len(centers)


def track_to_evidence(trk) -> TreeEvidenceOut:
    best_fruit = max(trk.fruit_confs, default=0.0)
    # Same identity confidence the monolithic engine gives System 2 for a confirmed track
    species = round(0.5 * trk.max_trunk_conf + 0.5 * best_fruit, 3) if trk.fruit_confs else 0.0
    return TreeEvidenceOut(
        track_id=f"T{trk.track_id:04d}",
        trunk_base=tuple(float(v) for v in trk.trunk_xyz_m),
        trunk_confidence=float(trk.max_trunk_conf),
        base_visible=bool(trk.has_non_hidden_trunk),
        fruit_count=count_distinct(trk.fruit_xyzs),
        fruit_confidence=float(best_fruit),
        species_confidence=float(species),
    )


class PerceptionCore:
    """YOLO detector + the simulation's TreeEvidenceTracker, driven frame by frame."""

    def __init__(self, detector, confidence_threshold: float = 0.70):
        from src.perception.sim_depth_3d import TreeEvidenceTracker
        self.detector = detector
        self.conf = confidence_threshold
        self.tracker = TreeEvidenceTracker()
        self.seq = 0
        self.last_vision = None

    def reset(self):
        self.tracker.reset()

    def process(self, image_bgr: np.ndarray, depth_m: np.ndarray, view: PinholeView,
                detections: Optional[list] = None) -> List[TreeEvidenceOut]:
        """Add one frame; return evidence for every tree updated by it."""
        self.seq += 1
        if detections is None:
            self.last_vision = self.detector.analyze_crop_image(image_bgr)
            detections = self.last_vision.all_detections
        if not detections:                     # engine only feeds frames that have detections
            return []
        before = {t.track_id: (t.last_frame_seq, len(t.fruit_xyzs)) for t in self.tracker.tracks}
        self.tracker.add_frame(view, view, 0, depth_m.astype(np.float64), detections, self.seq,
                               confidence_threshold=self.conf)
        return [track_to_evidence(t) for t in self.tracker.tracks
                if before.get(t.track_id) != (t.last_frame_seq, len(t.fruit_xyzs))]

    def all_evidence(self) -> List[TreeEvidenceOut]:
        return [track_to_evidence(t) for t in self.tracker.tracks]
