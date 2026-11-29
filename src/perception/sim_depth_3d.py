"""
MuJoCo Depth + Intrinsics/Extrinsics 3D Projection & Tree Association
=====================================================================
Converts 2D image pixels (u, v) + MuJoCo normalized depth buffer into
metric 3D world coordinates (x, y, z) using exact camera intrinsics
(fovy, width, height) and extrinsics (cam_xpos, cam_xmat).

Also links detected pomegranate fruits and trunk_base detections belonging
to the same physical tree based on 3D horizontal proximity.
"""

from typing import Optional, Tuple, List
import numpy as np
import mujoco

from src.perception.pomegranate_detector import DetectedObject


def depth_buffer_to_meters(model: mujoco.MjModel, depth_buf: np.ndarray) -> np.ndarray:
    """Return metric depth map in meters (MuJoCo >= 3.x renders depth directly in meters)."""
    return depth_buf.astype(np.float64)


def pixel_depth_to_world_xyz(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    cam_id: int,
    pixel_uv: Tuple[int, int],
    depth_m_map: np.ndarray,
    patch_radius: int = 2,
    surface_offset_m: float = 0.0,
) -> Optional[Tuple[float, float, float]]:
    """
    Unproject (u, v) + metric depth map to world (x, y, z) using MuJoCo
    camera intrinsics (fovy) and extrinsics (cam_xpos, cam_xmat).
    """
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

    fovy = float(model.cam_fovy[cam_id])
    fy = (h / 2.0) / np.tan(np.deg2rad(fovy / 2.0))
    fx = fy
    cx, cy = w / 2.0, h / 2.0

    # MuJoCo camera frame: +X right, +Y up, -Z forward
    x_cam = ((u - cx) / fx) * z_depth
    y_cam = -((v - cy) / fy) * z_depth
    z_cam = -z_depth
    p_cam = np.array([x_cam, y_cam, z_cam], dtype=np.float64)
    if surface_offset_m > 0.0:
        norm = float(np.linalg.norm(p_cam))
        if norm > 1e-6:
            p_cam = p_cam + (p_cam / norm) * surface_offset_m

    cpos = np.asarray(data.cam_xpos[cam_id], dtype=np.float64)
    cmat = np.asarray(data.cam_xmat[cam_id], dtype=np.float64).reshape(3, 3)
    p_world = cpos + cmat @ p_cam
    return (round(float(p_world[0]), 4), round(float(p_world[1]), 4), round(float(p_world[2]), 4))


def link_fruit_and_trunk_to_same_tree(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    cam_id: int,
    depth_m_map: np.ndarray,
    detections: List[DetectedObject],
    max_xy_dist_m: float = 0.75,
) -> Optional[Tuple[DetectedObject, Tuple[float, float, float], List[DetectedObject]]]:
    """
    Link pomegranate_fruit and trunk_base detections to the same physical tree.
    Returns (best_trunk_det, trunk_world_xyz, linked_fruit_dets) or None if no
    valid linked pair is found.
    """
    trunks = [d for d in detections if d.class_name == "trunk_base"]
    fruits = [d for d in detections if d.class_name == "pomegranate_fruit"]
    if not trunks or not fruits:
        return None

    fruit_world: List[Tuple[DetectedObject, Tuple[float, float, float]]] = []
    for f in fruits:
        fw = pixel_depth_to_world_xyz(model, data, cam_id, f.bbox_center, depth_m_map)
        if fw is not None:
            fruit_world.append((f, fw))

    best_match = None
    best_score = -1.0
    for tr in trunks:
        # Use lower-center of trunk_base box (root collar) + ~5.5cm cylinder radius offset to center
        tr_px = (tr.bbox_center[0], max(tr.bbox_center[1], tr.bbox_xyxy[3] - 4))
        tw = pixel_depth_to_world_xyz(model, data, cam_id, tr_px, depth_m_map, surface_offset_m=0.055)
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
