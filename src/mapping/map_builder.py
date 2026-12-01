"""
Build a FarmMap from survey landmarks
=====================================
1. Keep landmarks with >= min_obs sightings; trunk-only ones become "unconfirmed" so the
   farmer reviews them (never silently dosed).
2. Rows: sequential RANSAC line fits (inlier band 0.45 m, >= 3 trees) — robust to gaps,
   missing trees and slight curvature; rows are ordered across the field, trees along it.
3. Lane side per row from where the survey actually drove relative to the row line.
4. Boundary: convex hull of trees + survey path, expanded by a margin (headland space).
5. Stable IDs: <farm_id>-R<row>-T<tree>.
"""

import math
from typing import List, Sequence, Tuple

import numpy as np

from src.mapping.farm_map import FarmMap, MappedRow, MappedTree
from src.mapping.survey_mapper import TreeLandmark


def _fit_line(pts: np.ndarray):
    c = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - c)
    d = vt[0]
    return c, d / np.linalg.norm(d)


def _ransac_rows(pts: np.ndarray, band: float, min_pts: int, rng: np.random.Generator, iters: int = 400):
    remaining = list(range(len(pts)))
    rows = []
    while len(remaining) >= min_pts:
        best = []
        idx = np.array(remaining)
        for _ in range(iters):
            a, b = rng.choice(idx, 2, replace=False)
            d = pts[b] - pts[a]
            n = np.linalg.norm(d)
            if n < 1.0:
                continue
            nrm = np.array([-d[1], d[0]]) / n
            dist = np.abs((pts[idx] - pts[a]) @ nrm)
            inl = idx[dist <= band].tolist()
            if len(inl) > len(best):
                best = inl
        if len(best) < min_pts:
            break
        c, d = _fit_line(pts[best])
        nrm = np.array([-d[1], d[0]])
        best = idx[np.abs((pts[idx] - c) @ nrm) <= band].tolist()   # refit inliers on the LSQ line
        rows.append(best)
        remaining = [i for i in remaining if i not in best]
    return rows, remaining


def _convex_hull(points: np.ndarray) -> np.ndarray:
    pts = sorted(map(tuple, points))
    if len(pts) <= 2:
        return np.array(pts)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.array(lower[:-1] + upper[:-1])


def build_farm_map(farm_id: str, name: str, landmarks: Sequence[TreeLandmark],
                   survey_path: Sequence[Tuple[float, float]], localization_mode: str,
                   min_obs: int = 3, row_band_m: float = 0.45, boundary_margin_m: float = 2.0,
                   seed: int = 0) -> FarmMap:
    keep = [lm for lm in landmarks if len(lm.obs_xy) >= min_obs]
    fmap = FarmMap(farm_id=farm_id, name=name, localization_mode=localization_mode,
                   survey_path=[(round(x, 3), round(y, 3)) for x, y in survey_path[::5]])
    if not keep:
        fmap.notes.append("no trees mapped")
        return fmap
    pts = np.array([lm.xy for lm in keep])
    rows_idx, leftover = _ransac_rows(pts, row_band_m, 3, np.random.default_rng(seed))

    # Order rows across the field along the dominant row normal
    fits = [_fit_line(pts[r]) for r in rows_idx]
    d_ref = fits[0][1] if fits else np.array([1.0, 0.0])
    if d_ref[0] < 0:
        d_ref = -d_ref
    n_ref = np.array([-d_ref[1], d_ref[0]])
    order = sorted(range(len(rows_idx)), key=lambda k: float(fits[k][0] @ n_ref))
    path = np.asarray(survey_path) if len(survey_path) else np.zeros((0, 2))

    for r_no, k in enumerate(order, 1):
        c, d = fits[k]
        if d @ d_ref < 0:
            d = -d
        members = sorted(rows_idx[k], key=lambda i: float((pts[i] - c) @ d))
        proj = [(pts[i] - c) @ d for i in members]
        p0, p1 = c + d * min(proj), c + d * max(proj)
        nrm = np.array([-d[1], d[0]])
        near = path[np.abs((path - c) @ nrm) < 1.6] if len(path) else path
        side = float(np.sign(np.median((near - c) @ nrm))) if len(near) else -1.0
        row_id = f"R{r_no:02d}"
        tree_ids = []
        for t_no, i in enumerate(members, 1):
            lm = keep[i]
            tid = f"{farm_id}-{row_id}-T{t_no:02d}"
            tree_ids.append(tid)
            fmap.trees.append(MappedTree(
                tree_id=tid, xy=(round(pts[i][0], 3), round(pts[i][1], 3)),
                z=round(float(np.median(lm.obs_z)), 3), sigma_m=round(lm.sigma_m, 3), n_obs=len(lm.obs_xy),
                fruit_evidence=lm.fruit_obs > 0, row_id=row_id,
                status="mapped" if lm.fruit_obs > 0 else "unconfirmed"))
        # robot drives on the -side lane when the row is on its left (side < 0 means lane at -normal)
        fmap.rows.append(MappedRow(row_id=row_id, tree_ids=tree_ids,
                                   p0=(round(p0[0], 3), round(p0[1], 3)), p1=(round(p1[0], 3), round(p1[1], 3)),
                                   lane_side=-side if side else 1.0))
    for n, i in enumerate(leftover, 1):
        lm = keep[i]
        fmap.trees.append(MappedTree(tree_id=f"{farm_id}-X-T{n:02d}", xy=(round(pts[i][0], 3), round(pts[i][1], 3)),
                                     z=round(float(np.median(lm.obs_z)), 3), sigma_m=round(lm.sigma_m, 3),
                                     n_obs=len(lm.obs_xy), fruit_evidence=lm.fruit_obs > 0, row_id=None,
                                     status="unconfirmed"))
    if leftover:
        fmap.notes.append(f"{len(leftover)} trees not on any row: marked unconfirmed for farmer review")

    hull_src = np.vstack([pts, path]) if len(path) else pts
    hull = _convex_hull(hull_src)
    cen = hull.mean(axis=0)
    grown = [cen + (p - cen) * (1.0 + boundary_margin_m / max(1e-6, np.linalg.norm(p - cen))) for p in hull]
    fmap.boundary = [(round(p[0], 2), round(p[1], 2)) for p in grown]
    return fmap
