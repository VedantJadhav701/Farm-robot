"""
MuJoCo Depth + Intrinsics/Extrinsics 3D Projection, Mask-Based Trunk Base
==========================================================================
Estimation & Multi-Frame Braking Fusion
=======================================
1. Old box method (`estimate_trunk_3d_box`): fixed 0.055 m offset (kept for A/B comparison).
2. Mask + dynamic width + ground-plane method (`estimate_trunk_3d_from_mask`):
   - Rejects edge-clipped, too-high, or too-far trunks.
   - Back-projects ONLY trunk-mask depth pixels; drops invalid/out-of-range/MAD outliers.
   - Estimates trunk width from points and shifts away from camera by width/2.
   - Fits ground plane from lower-image non-trunk depth pixels.
   - Estimates base from lowest quarter of trunk points intersected with ground plane;
     reports if base is hidden.
3. Multi-frame fusion (`MultiFrameTrunkFuser`): median + MAD outlier rejection across braking frames.
4. Links fruit and trunk detections to one physical tree.
"""

from dataclasses import dataclass
from typing import Optional, Tuple, List, Dict, Any
import cv2
import numpy as np
import mujoco

from src.perception.pomegranate_detector import DetectedObject


@dataclass
class TrunkBaseEstimate:
    xyz_m: Tuple[float, float, float]
    estimated_width_m: float
    base_hidden: bool
    n_mask_points: int
    n_ground_points: int
    median_depth_m: float


def depth_buffer_to_meters(model: mujoco.MjModel, depth_buf: np.ndarray) -> np.ndarray:
    """Return metric depth map in meters (MuJoCo >= 3.x renders depth directly in meters)."""
    return depth_buf.astype(np.float64)


def _camera_intrinsics(model: mujoco.MjModel, cam_id: int, w: int, h: int) -> Tuple[float, float, float, float]:
    fovy = float(model.cam_fovy[cam_id])
    fy = (h / 2.0) / np.tan(np.deg2rad(fovy / 2.0))
    fx = fy
    return fx, fy, w / 2.0, h / 2.0


def _backproject_pixels(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    cam_id: int,
    us: np.ndarray,
    vs: np.ndarray,
    depths: np.ndarray,
    w: int,
    h: int,
) -> np.ndarray:
    """Vectorized back-projection of (u, v, depth) -> (N, 3) world XYZ."""
    fx, fy, cx, cy = _camera_intrinsics(model, cam_id, w, h)
    x_cam = ((us - cx) / fx) * depths
    y_cam = -((vs - cy) / fy) * depths
    z_cam = -depths
    p_cam = np.stack([x_cam, y_cam, z_cam], axis=-1)
    cpos = np.asarray(data.cam_xpos[cam_id], dtype=np.float64)
    cmat = np.asarray(data.cam_xmat[cam_id], dtype=np.float64).reshape(3, 3)
    return cpos + p_cam @ cmat.T


def pixel_depth_to_world_xyz(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    cam_id: int,
    pixel_uv: Tuple[int, int],
    depth_m_map: np.ndarray,
    patch_radius: int = 2,
    surface_offset_m: float = 0.0,
) -> Optional[Tuple[float, float, float]]:
    """Unproject single (u, v) + depth map to world (x, y, z)."""
    h, w = depth_m_map.shape[:2]
    u = int(np.clip(pixel_uv[0], 0, w - 1))
    v = int(np.clip(pixel_uv[1], 0, h - 1))

    y0, y1 = max(0, v - patch_radius), min(h, v + patch_radius + 1)
    x0, x1 = max(0, u - patch_radius), min(w, u + patch_radius + 1)
    patch = depth_m_map[y0:y1, x0:x1]
    valid = patch[np.isfinite(patch) & (patch > 0.05) & (patch < 15.0)]
    if valid.size == 0:
        return None
    z_depth = float(np.median(valid))

    fx, fy, cx, cy = _camera_intrinsics(model, cam_id, w, h)
    p_cam = np.array([((u - cx) / fx) * z_depth, -((v - cy) / fy) * z_depth, -z_depth], dtype=np.float64)
    if surface_offset_m > 0.0:
        norm = float(np.linalg.norm(p_cam))
        if norm > 1e-6:
            p_cam = p_cam + (p_cam / norm) * surface_offset_m

    cpos = np.asarray(data.cam_xpos[cam_id], dtype=np.float64)
    cmat = np.asarray(data.cam_xmat[cam_id], dtype=np.float64).reshape(3, 3)
    pw = cpos + cmat @ p_cam
    return (round(float(pw[0]), 4), round(float(pw[1]), 4), round(float(pw[2]), 4))


def fit_ground_plane_from_depth(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    cam_id: int,
    depth_m_map: np.ndarray,
    exclude_mask: Optional[np.ndarray] = None,
) -> Optional[Tuple[float, float, float, int]]:
    """
    Fit ground plane z = a*x + b*y + c from lower-image non-trunk depth pixels.
    Returns (a, b, c, n_inliers) or None.
    """
    h, w = depth_m_map.shape[:2]
    v_start = int(0.65 * h)
    vs_grid, us_grid = np.mgrid[v_start:h:4, 0:w:4]
    ds = depth_m_map[v_start:h:4, 0:w:4]
    ok = np.isfinite(ds) & (ds > 0.25) & (ds < 4.5)
    if exclude_mask is not None:
        ok &= ~exclude_mask[v_start:h:4, 0:w:4]
    if int(ok.sum()) < 20:
        return None

    pts = _backproject_pixels(
        model, data, cam_id,
        us_grid[ok].astype(np.float64),
        vs_grid[ok].astype(np.float64),
        ds[ok].astype(np.float64),
        w, h,
    )
    # Initial robust filter: keep lowest 60% by z (ground rather than soil ridges/stems)
    z_cut = np.percentile(pts[:, 2], 60.0)
    g_pts = pts[pts[:, 2] <= z_cut + 0.04]
    if len(g_pts) < 12:
        g_pts = pts

    A = np.column_stack([g_pts[:, 0], g_pts[:, 1], np.ones(len(g_pts))])
    coef, _, _, _ = np.linalg.lstsq(A, g_pts[:, 2], rcond=None)
    res = np.abs(g_pts[:, 2] - A @ coef)
    mad = max(1e-3, float(np.median(res)))
    inliers = g_pts[res <= 2.5 * mad]
    if len(inliers) >= 12:
        A2 = np.column_stack([inliers[:, 0], inliers[:, 1], np.ones(len(inliers))])
        coef, _, _, _ = np.linalg.lstsq(A2, inliers[:, 2], rcond=None)
        return float(coef[0]), float(coef[1]), float(coef[2]), len(inliers)
    return float(coef[0]), float(coef[1]), float(coef[2]), len(g_pts)


def is_valid_trunk_detection(
    trunk_det: DetectedObject,
    w: int = 640,
    h: int = 480,
    edge_margin_px: int = 4,
    min_bottom_frac: float = 0.45,
) -> bool:
    """Reject edge-clipped (left/right) or too-high trunks."""
    x1, y1, x2, y2 = trunk_det.bbox_xyxy
    if x1 <= edge_margin_px or x2 >= (w - edge_margin_px):
        return False
    if y2 < int(min_bottom_frac * h):
        return False
    return True


def estimate_trunk_3d_box(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    cam_id: int,
    depth_m_map: np.ndarray,
    trunk_det: DetectedObject,
) -> Optional[Tuple[float, float, float]]:
    """Old box method (with fixed 0.055 m offset) kept strictly for A/B comparison."""
    h, w = depth_m_map.shape[:2]
    if not is_valid_trunk_detection(trunk_det, w, h):
        return None
    tr_px = (trunk_det.bbox_center[0], max(trunk_det.bbox_center[1], trunk_det.bbox_xyxy[3] - 4))
    return pixel_depth_to_world_xyz(model, data, cam_id, tr_px, depth_m_map, surface_offset_m=0.055)


def estimate_trunk_3d_from_mask(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    cam_id: int,
    depth_m_map: np.ndarray,
    trunk_det: DetectedObject,
    all_trunk_dets: Optional[List[DetectedObject]] = None,
    max_range_m: float = 2.5,
) -> Optional[TrunkBaseEstimate]:
    """
    Estimate 3D trunk base using ONLY trunk-mask depth pixels, dynamic width
    estimation, lowest-quarter point selection, and a depth-fitted ground plane.
    """
    h, w = depth_m_map.shape[:2]
    if not is_valid_trunk_detection(trunk_det, w, h):
        return None
    if not trunk_det.mask_polygon or len(trunk_det.mask_polygon) < 3:
        return None

    mask = np.zeros((h, w), dtype=np.uint8)
    pts_poly = np.asarray(trunk_det.mask_polygon, dtype=np.int32).reshape(-1, 1, 2)
    cv2.fillPoly(mask, [pts_poly], 1)

    exclude_mask = mask.astype(bool).copy()
    if all_trunk_dets:
        for od in all_trunk_dets:
            if od.mask_polygon and len(od.mask_polygon) >= 3:
                m2 = np.zeros((h, w), dtype=np.uint8)
                cv2.fillPoly(m2, [np.asarray(od.mask_polygon, dtype=np.int32).reshape(-1, 1, 2)], 1)
                exclude_mask |= m2.astype(bool)

    vs, us = np.where(mask > 0)
    if len(us) < 15:
        return None
    ds = depth_m_map[vs, us]
    valid = np.isfinite(ds) & (ds > 0.10) & (ds < 4.0)
    if int(valid.sum()) < 15:
        return None
    us_v, vs_v, ds_v = us[valid].astype(np.float64), vs[valid].astype(np.float64), ds[valid].astype(np.float64)

    med_d = float(np.median(ds_v))
    if med_d > max_range_m:
        return None
    mad_d = max(0.015, float(np.median(np.abs(ds_v - med_d))))
    inlier = np.abs(ds_v - med_d) <= 2.5 * mad_d
    if int(inlier.sum()) < 10:
        return None
    us_i, vs_i, ds_i = us_v[inlier], vs_v[inlier], ds_v[inlier]

    pts_3d = _backproject_pixels(model, data, cam_id, us_i, vs_i, ds_i, w, h)

    # Estimate trunk width perpendicular to camera viewing direction in XY
    cpos = np.asarray(data.cam_xpos[cam_id], dtype=np.float64)
    cmat = np.asarray(data.cam_xmat[cam_id], dtype=np.float64).reshape(3, 3)
    cam_fwd_xy = -cmat[:2, 2]
    nrm = float(np.linalg.norm(cam_fwd_xy))
    cam_fwd_xy = cam_fwd_xy / nrm if nrm > 1e-6 else np.array([0.0, 1.0])
    cam_right_xy = np.array([-cam_fwd_xy[1], cam_fwd_xy[0]])

    # Use lowest quarter of trunk points by Z for base center & width
    z_q25 = float(np.percentile(pts_3d[:, 2], 25.0))
    low_pts = pts_3d[pts_3d[:, 2] <= z_q25 + 1e-6]
    if len(low_pts) < 4:
        low_pts = pts_3d

    lat_proj = low_pts[:, :2] @ cam_right_xy
    est_width = float(np.clip(np.percentile(lat_proj, 90.0) - np.percentile(lat_proj, 10.0), 0.04, 0.22))

    # Surface center of lowest quarter, shifted away from camera along viewing ray by half-width
    surf_xy = np.median(low_pts[:, :2], axis=0)
    ray_xy = surf_xy - cpos[:2]
    ray_norm = float(np.linalg.norm(ray_xy))
    ray_dir_xy = ray_xy / ray_norm if ray_norm > 1e-6 else cam_fwd_xy
    center_xy = surf_xy + ray_dir_xy * (est_width * 0.5)

    # Fit ground plane from lower-image non-trunk pixels
    plane = fit_ground_plane_from_depth(model, data, cam_id, depth_m_map, exclude_mask=exclude_mask)
    if plane is not None:
        a, b, c, n_gnd = plane
        z_ground = a * center_xy[0] + b * center_xy[1] + c
    else:
        n_gnd = 0
        z_ground = float(np.min(low_pts[:, 2]))

    min_trunk_z = float(np.percentile(low_pts[:, 2], 5.0))
    bottom_clipped = trunk_det.bbox_xyxy[3] >= (h - 4)
    base_hidden = bool(bottom_clipped or (min_trunk_z - z_ground) > 0.12)

    return TrunkBaseEstimate(
        xyz_m=(round(float(center_xy[0]), 4), round(float(center_xy[1]), 4), round(float(z_ground), 4)),
        estimated_width_m=round(est_width, 4),
        base_hidden=base_hidden,
        n_mask_points=len(pts_3d),
        n_ground_points=n_gnd,
        median_depth_m=round(med_d, 3),
    )


class MultiFrameTrunkFuser:
    """Fuse multiple trunk-base 3D estimates during braking using median + MAD."""

    def __init__(self, mad_k: float = 2.5):
        self.mad_k = mad_k
        self._samples: List[np.ndarray] = []

    def reset(self):
        self._samples.clear()

    def add(self, xyz_m: Tuple[float, float, float]):
        self._samples.append(np.asarray(xyz_m, dtype=np.float64))

    def fuse(self) -> Optional[Tuple[float, float, float]]:
        if not self._samples:
            return None
        arr = np.vstack(self._samples)
        if len(arr) == 1:
            return (round(float(arr[0, 0]), 4), round(float(arr[0, 1]), 4), round(float(arr[0, 2]), 4))
        med = np.median(arr, axis=0)
        mad = np.maximum(0.005, np.median(np.abs(arr - med), axis=0))
        inliers = arr[np.all(np.abs(arr - med) <= self.mad_k * mad, axis=1)]
        fused = np.median(inliers, axis=0) if len(inliers) > 0 else med
        return (round(float(fused[0]), 4), round(float(fused[1]), 4), round(float(fused[2]), 4))


def link_fruit_and_trunk_to_same_tree(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    cam_id: int,
    depth_m_map: np.ndarray,
    detections: List[DetectedObject],
    max_xy_dist_m: float = 0.75,
) -> Optional[Tuple[DetectedObject, Tuple[float, float, float], List[DetectedObject]]]:
    """
    Link pomegranate_fruit and trunk_base detections to one physical tree.
    Uses mask-based 3D trunk estimation when mask_polygon is present, else box fallback.
    """
    h, w = depth_m_map.shape[:2]
    trunks = [d for d in detections if d.class_name == "trunk_base" and is_valid_trunk_detection(d, w, h)]
    fruits = [d for d in detections if d.class_name == "pomegranate_fruit"]
    if not trunks or not fruits:
        return None

    fruit_world: List[Tuple[DetectedObject, Tuple[float, float, float]]] = []
    for f in fruits:
        fw = pixel_depth_to_world_xyz(model, data, cam_id, f.bbox_center, depth_m_map)
        if fw is not None and fw[2] > 0.25:
            fruit_world.append((f, fw))

    best_match = None
    best_score = -1.0
    for tr in trunks:
        est = estimate_trunk_3d_from_mask(model, data, cam_id, depth_m_map, tr, all_trunk_dets=trunks)
        if est is not None:
            tw = est.xyz_m
        else:
            tw = estimate_trunk_3d_box(model, data, cam_id, depth_m_map, tr)
        if tw is None:
            continue
        linked = [
            f for f, fw in fruit_world
            if np.hypot(fw[0] - tw[0], fw[1] - tw[1]) <= max_xy_dist_m
        ]
        if not linked:
            continue
        score = tr.confidence * len(linked)
        if score > best_score:
            best_score = score
            best_match = (tr, tw, linked)
    return best_match


@dataclass
class TreeTrack:
    track_id: int
    trunk_fuser: MultiFrameTrunkFuser
    trunk_xyz_m: Tuple[float, float, float]
    max_trunk_conf: float
    fruit_xyzs: List[Tuple[float, float, float]]
    fruit_confs: List[float]
    last_frame_seq: int
    has_non_hidden_trunk: bool = False

    @property
    def has_fruit_evidence(self) -> bool:
        return len(self.fruit_xyzs) > 0


class TreeEvidenceTracker:
    """
    Collects 3D trunk-base and 3D pomegranate-fruit evidence across approach,
    braking, and recheck frames, associating them by 3D world position and
    tree track without borrowing a neighbour's fruit.
    """

    def __init__(
        self,
        track_radius_m: float = 0.60,
        fruit_link_radius_m: float = 0.70,
        fruit_buffer_frames: int = 30,
    ):
        self.track_radius_m = track_radius_m
        self.fruit_link_radius_m = fruit_link_radius_m
        self.fruit_buffer_frames = fruit_buffer_frames
        self.tracks: List[TreeTrack] = []
        self._next_id: int = 1
        # Buffer of (frame_seq, conf, xyz) for fruits seen before trunk enters frame
        self._pending_fruits: List[Tuple[int, float, Tuple[float, float, float]]] = []

    def reset(self):
        self.tracks.clear()
        self._pending_fruits.clear()
        self._next_id = 1

    def _find_nearest_track(self, xy: Tuple[float, float], max_r: float) -> Optional[TreeTrack]:
        best_t = None
        best_d = max_r
        for t in self.tracks:
            d = float(np.hypot(xy[0] - t.trunk_xyz_m[0], xy[1] - t.trunk_xyz_m[1]))
            if d <= best_d:
                best_d = d
                best_t = t
        return best_t

    def add_frame(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        cam_id: int,
        depth_m_map: np.ndarray,
        detections: List[DetectedObject],
        frame_seq: int,
        confidence_threshold: float = 0.70,
    ) -> None:
        h, w = depth_m_map.shape[:2]
        trunks = [
            d for d in detections
            if d.class_name == "trunk_base"
            and d.confidence >= confidence_threshold
            and is_valid_trunk_detection(d, w, h)
        ]
        for tr in trunks:
            est = estimate_trunk_3d_from_mask(model, data, cam_id, depth_m_map, tr, all_trunk_dets=trunks)
            if est is not None:
                tw = est.xyz_m
                non_hidden = not est.base_hidden
            else:
                tw = estimate_trunk_3d_box(model, data, cam_id, depth_m_map, tr)
                non_hidden = False
            if tw is None:
                continue

            matched = self._find_nearest_track((tw[0], tw[1]), self.track_radius_m)
            if matched is None:
                fuser = MultiFrameTrunkFuser()
                fuser.add(tw)
                matched = TreeTrack(
                    track_id=self._next_id,
                    trunk_fuser=fuser,
                    trunk_xyz_m=tw,
                    max_trunk_conf=tr.confidence,
                    fruit_xyzs=[],
                    fruit_confs=[],
                    last_frame_seq=frame_seq,
                    has_non_hidden_trunk=non_hidden,
                )
                self._next_id += 1
                self.tracks.append(matched)
            else:
                if non_hidden or not matched.has_non_hidden_trunk:
                    if non_hidden and not matched.has_non_hidden_trunk:
                        matched.trunk_fuser.reset()
                        matched.has_non_hidden_trunk = True
                    matched.trunk_fuser.add(tw)
                    fused = matched.trunk_fuser.fuse()
                    if fused is not None:
                        matched.trunk_xyz_m = fused
                matched.max_trunk_conf = max(matched.max_trunk_conf, tr.confidence)
                matched.last_frame_seq = frame_seq

        # Collect fruit 3D observations and assign each ONLY to its single nearest track
        fruits = [
            d for d in detections
            if d.class_name == "pomegranate_fruit" and d.confidence >= confidence_threshold
        ]
        for fd in fruits:
            fw = pixel_depth_to_world_xyz(model, data, cam_id, fd.bbox_center, depth_m_map)
            if fw is not None and fw[2] > 0.25:
                self._pending_fruits.append((frame_seq, fd.confidence, fw))

        # Prune stale pending fruits and associate any within fruit_link_radius_m to single nearest track
        still_pending: List[Tuple[int, float, Tuple[float, float, float]]] = []
        for f_seq, f_conf, fw in self._pending_fruits:
            if (frame_seq - f_seq) > self.fruit_buffer_frames:
                continue
            nearest = self._find_nearest_track((fw[0], fw[1]), self.fruit_link_radius_m)
            if nearest is not None:
                nearest.fruit_xyzs.append(fw)
                nearest.fruit_confs.append(f_conf)
            else:
                still_pending.append((f_seq, f_conf, fw))
        self._pending_fruits = still_pending
