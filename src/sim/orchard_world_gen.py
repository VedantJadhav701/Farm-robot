"""
Seeded Realistic MuJoCo Orchard World Generator
================================================
Generates realistic pomegranate orchard MuJoCo XML worlds from a random seed:
  - Scales to any (n_rows x trees_per_row), e.g., 5 x 20 = 100 trees.
  - Multi-stem woody pomegranate trees with randomized trunk radius (0.032..0.068 m),
    root-collar flare, layered foliage (with occasional low occlusion), and
    named pomegranate fruit geoms for exact MuJoCo segmentation auto-labeling.
  - Unlabelled distractors: weed clusters, non-pomegranate bushes, rocks.
  - Randomized lighting direction/intensity/color, camera pose jitter, soil/bark/leaf/fruit
    textures, position jitter, and optional gaps.
  - Dual side-looking cameras (left +y and right -y) covering the tree side in
    both driving directions.
"""

from dataclasses import dataclass
from pathlib import Path
import random
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from src.sim.farm_layout import FarmLayout


@dataclass
class WorldObjectGT:
    obj_id: str
    kind: str  # "pomegranate_tree" | "non_pomegranate_bush" | "weed_cluster" | "rock"
    row_id: str
    pos_m: Tuple[float, float, float]
    trunk_base_m: Tuple[float, float, float]
    trunk_radius_m: float
    trunk_geom_names: List[str]
    fruit_geom_names: List[str]
    fruit_positions_m: List[Tuple[float, float, float]]


def _camera_xyaxes_looking_y(
    sign_y: float = 1.0,
    pitch_down_deg: float = 16.0,
    yaw_jitter_deg: float = 0.0,
    roll_jitter_deg: float = 0.0,
) -> str:
    """Compute MuJoCo camera xyaxes looking toward +y (sign_y=+1) or -y (sign_y=-1) with optional jitter."""
    p = np.deg2rad(pitch_down_deg)
    x_cam = np.array([sign_y, 0.0, 0.0], dtype=np.float64)
    z_cam = np.array([0.0, -sign_y * np.cos(p), np.sin(p)], dtype=np.float64)
    y_cam = np.cross(z_cam, x_cam)
    y_cam /= np.linalg.norm(y_cam)

    if abs(yaw_jitter_deg) > 1e-4:
        ry = np.deg2rad(yaw_jitter_deg)
        c, s = np.cos(ry), np.sin(ry)
        Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        x_cam = Rz @ x_cam
        y_cam = Rz @ y_cam
    if abs(roll_jitter_deg) > 1e-4:
        rr = np.deg2rad(roll_jitter_deg)
        c, s = np.cos(rr), np.sin(rr)
        x_new = c * x_cam + s * y_cam
        y_new = -s * x_cam + c * y_cam
        x_cam, y_cam = x_new, y_new

    x_cam /= np.linalg.norm(x_cam)
    y_cam /= np.linalg.norm(y_cam)
    return " ".join(f"{v:.4f}" for v in [*x_cam, *y_cam])


def _tree_body(rng: random.Random, tid: str, tx: float, ty: float, row_label: str,
               canopy_spread: float = 1.0, canopy_height: float = 1.0) -> Tuple[str, WorldObjectGT]:
    """One pomegranate tree body (multi-stem trunk, canopy, fruits). canopy_spread widens the
    canopy in x/y only so neighbouring trees merge into a hedgerow; 1.0 = classic world."""
    tz = 0.08

    # Randomized trunk radius & multi-stem geometry
    trunk_h = rng.uniform(0.44, 0.60)
    trunk_r = rng.uniform(0.032, 0.068)
    s1_dx, s1_dy = rng.uniform(-0.06, 0.06), rng.uniform(-0.05, 0.05)
    s2_dx, s2_dy = rng.uniform(0.05, 0.15), rng.uniform(-0.08, 0.08)

    c_z = trunk_h + rng.uniform(0.15, 0.22)
    c_scale = rng.uniform(0.88, 1.15)
    fruits_xml = []
    fruit_geom_names: List[str] = []
    fruit_world_list: List[Tuple[float, float, float]] = []
    n_fruits = rng.randint(4, 7)
    for f_i in range(n_fruits):
        ang = (2.0 * np.pi * f_i / n_fruits) + rng.uniform(-0.35, 0.35)
        fr_r = rng.uniform(0.18, 0.34) * c_scale * canopy_spread
        fy_off = -abs(np.sin(ang)) * fr_r if f_i % 2 == 0 else np.sin(ang) * fr_r
        fx_off = np.cos(ang) * fr_r
        fz_off = c_z + rng.uniform(-0.14, 0.20)
        fr_sz = rng.uniform(0.040, 0.056)
        fg_name = f"{tid}_fruit_{f_i}"
        fruit_geom_names.append(fg_name)
        fruits_xml.append(
            f'      <geom name="{fg_name}" type="sphere" size="{fr_sz:.3f}" pos="{fx_off:.3f} {fy_off:.3f} {fz_off:.3f}" material="mat_fruit"/>'
        )
        fruit_world_list.append((round(tx + fx_off, 4), round(ty + fy_off, 4), round(tz + fz_off, 4)))

    # Optional low foliage occlusion near stem on ~30% of trees.
    # All tree foliage is visual-only (contype/conaffinity 0): real leaves are compliant,
    # and as rigid solids they blocked the arm at the root ring and shoved the rover
    # (all G2 timeouts in the seed-301 100-tree run). Stems, collar, bed stay rigid.
    occ_xml = ""
    if rng.random() < 0.30:
        occ_x = rng.uniform(-0.16, 0.16)
        occ_y = rng.uniform(-0.22, -0.10)
        occ_z = rng.uniform(0.24, 0.36)
        occ_xml = f'\n      <geom type="ellipsoid" size="0.14 0.11 0.09" pos="{occ_x:.3f} {occ_y:.3f} {occ_z:.3f}" contype="0" conaffinity="0" material="mat_leaf"/>'

    trunk_geoms = [f"{tid}_collar", f"{tid}_stem1", f"{tid}_stem2", f"{tid}_stem3"]
    tree_xml = f"""    <body name="{tid}" pos="{tx:.3f} {ty:.3f} {tz:.3f}">
      <geom name="{tid}_collar" type="cylinder" size="{trunk_r * 1.25:.3f} 0.055" pos="0 0 0.04" material="mat_collar"/>
      <geom name="{tid}_stem1" type="capsule" fromto="0 0 0 {s1_dx:.3f} {s1_dy:.3f} {trunk_h:.3f}" size="{trunk_r:.3f}" material="mat_bark"/>
      <geom name="{tid}_stem2" type="capsule" fromto="0.02 0 0.05 {s2_dx:.3f} {s2_dy:.3f} {trunk_h + 0.08:.3f}" size="{trunk_r * 0.72:.3f}" material="mat_bark"/>
      <geom name="{tid}_stem3" type="capsule" fromto="-0.02 -0.01 0.05 {-s2_dx * 0.8:.3f} {-0.08:.3f} {trunk_h + 0.04:.3f}" size="{trunk_r * 0.65:.3f}" material="mat_bark"/>
      <geom type="ellipsoid" size="{0.34*c_scale*canopy_spread:.3f} {0.32*c_scale*canopy_spread:.3f} {0.24*c_scale*canopy_height:.3f}" pos="0 0 {c_z:.3f}" contype="0" conaffinity="0" material="mat_leaf_dark"/>
      <geom type="ellipsoid" size="{0.28*c_scale*canopy_spread:.3f} {0.26*c_scale*canopy_spread:.3f} {0.20*c_scale*canopy_height:.3f}" pos="-0.12 -0.06 {c_z + 0.14:.3f}" contype="0" conaffinity="0" material="mat_leaf"/>
      <geom type="ellipsoid" size="{0.26*c_scale*canopy_spread:.3f} {0.26*c_scale*canopy_spread:.3f} {0.20*c_scale*canopy_height:.3f}" pos="0.14 0.06 {c_z + 0.12:.3f}" contype="0" conaffinity="0" material="mat_leaf"/>
      <geom type="ellipsoid" size="{0.24*c_scale*canopy_spread:.3f} {0.22*c_scale*canopy_spread:.3f} {0.18*c_scale*canopy_height:.3f}" pos="0.02 -0.14 {c_z - 0.04:.3f}" contype="0" conaffinity="0" material="mat_leaf"/>{occ_xml}
{chr(10).join(fruits_xml)}
    </body>"""
    return tree_xml, WorldObjectGT(
        obj_id=tid,
        kind="pomegranate_tree",
        row_id=row_label,
        pos_m=(round(tx, 4), round(ty, 4), tz),
        trunk_base_m=(round(tx, 4), round(ty, 4), round(tz + 0.01, 4)),
        trunk_radius_m=round(trunk_r, 4),
        trunk_geom_names=trunk_geoms,
        fruit_geom_names=fruit_geom_names,
        fruit_positions_m=fruit_world_list,
    )


def _layout_bodies(layout: FarmLayout, rng: random.Random, bodies_xml: List[str],
                   gt_objects: List[WorldObjectGT]) -> Tuple[float, float]:
    """Hedgerow farm from a FarmLayout: trees, drip pipe and trellis (posts + visual-only wires)
    per row, weeds/rocks along rows, bushes outside the field. Returns (max_x, max_y)."""
    lrng = np.random.default_rng(layout.seed * 104729 + 3)

    def gt(obj_id, kind, row_label, x, y, z):
        return WorldObjectGT(obj_id=obj_id, kind=kind, row_id=row_label, pos_m=(round(x, 4), round(y, 4), z),
                             trunk_base_m=(round(x, 4), round(y, 4), z), trunk_radius_m=0.0,
                             trunk_geom_names=[], fruit_geom_names=[], fruit_positions_m=[])

    for row in layout.rows:
        label = f"R{row.row_idx + 1:02d}"
        for (ax, ay), (bx, by) in zip(row.line, row.line[1:]):
            bodies_xml.append(f'    <geom type="capsule" fromto="{ax:.3f} {ay - 0.04:.3f} 0.03 {bx:.3f} {by - 0.04:.3f} 0.03" '
                              f'size="0.012" material="mat_pipe"/>')
        for t_idx, (tx, ty) in enumerate(row.trees):
            tree_xml, tree_gt = _tree_body(rng, f"tree_r{row.row_idx}_t{t_idx}", tx, ty, label,
                                           canopy_spread=layout.canopy_spread,
                                           canopy_height=layout.canopy_height)
            bodies_xml.append(tree_xml)
            gt_objects.append(tree_gt)
        for p_idx, (px, py) in enumerate(row.posts):
            pid = f"post_r{row.row_idx}_{p_idx}"
            bodies_xml.append(f'    <body name="{pid}" pos="{px:.3f} {py:.3f} 0">\n'
                              f'      <geom type="cylinder" size="0.035 0.65" pos="0 0 0.65" material="mat_post"/>\n    </body>')
            gt_objects.append(gt(pid, "trellis_post", label, px, py, 0.0))
        for (ax, ay), (bx, by) in zip(row.posts, row.posts[1:]):
            for wz in (0.55, 1.05):
                bodies_xml.append(f'    <geom type="capsule" fromto="{ax:.3f} {ay:.3f} {wz} {bx:.3f} {by:.3f} {wz}" size="0.004" '
                                  f'contype="0" conaffinity="0" material="mat_wire"/>')
        xs = [t[0] for t in row.trees]
        for k in range(max(2, len(row.trees) // 5)):
            wx = float(lrng.uniform(min(xs), max(xs)))
            side = 1.0 if lrng.random() < 0.5 else -1.0
            wy = float(np.interp(wx, [p[0] for p in row.line], [p[1] for p in row.line])) + side * lrng.uniform(0.25, 0.45)
            wid = f"weed_r{row.row_idx}_{k}"
            bodies_xml.append(f'    <body name="{wid}" pos="{wx:.3f} {wy:.3f} 0.01">\n'
                              f'      <geom type="capsule" fromto="0 0 0 -0.05 0.03 0.12" size="0.015" material="mat_weed"/>\n'
                              f'      <geom type="capsule" fromto="0 0 0 0.06 -0.02 0.14" size="0.015" material="mat_weed"/>\n    </body>')
            gt_objects.append(gt(wid, "weed_cluster", label, wx, wy, 0.01))
        for k in range(max(1, len(row.trees) // 10)):
            kx = float(lrng.uniform(min(xs), max(xs)))
            ky = float(np.interp(kx, [p[0] for p in row.line], [p[1] for p in row.line])) + float(lrng.choice([-1, 1])) * lrng.uniform(0.3, 0.5)
            kid = f"rock_r{row.row_idx}_{k}"
            bodies_xml.append(f'    <body name="{kid}" pos="{kx:.3f} {ky:.3f} 0.04">\n'
                              f'      <geom type="ellipsoid" size="0.09 0.07 0.05" material="mat_rock"/>\n    </body>')
            gt_objects.append(gt(kid, "rock", label, kx, ky, 0.04))
    x0, x1 = layout.x_range
    y_top = layout.lanes_y[-1]
    for b_i in range(4):                                      # non-pomegranate bushes outside the field
        bx = float(lrng.uniform(x0, x1))
        by = -layout.row_spacing_m * 0.5 - 2.5 if b_i % 2 == 0 else y_top + layout.row_spacing_m * 0.5 + 2.5
        bid = f"bush_out_{b_i}"
        bodies_xml.append(f'    <body name="{bid}" pos="{bx:.3f} {by:.3f} 0.02">\n'
                          f'      <geom type="cylinder" size="0.03 0.15" pos="0 0 0.15" material="mat_bark"/>\n'
                          f'      <geom type="ellipsoid" size="0.32 0.32 0.25" pos="0 0 0.42" material="mat_leaf_dark"/>\n    </body>')
        gt_objects.append(gt(bid, "non_pomegranate_bush", "outside", bx, by, 0.02))
    return x1 + 3.0, y_top + 3.0


def generate_orchard_xml(
    out_xml_path: str,
    seed: int = 42,
    n_rows: int = 1,
    trees_per_row: int = 8,
    row_spacing_m: float = 4.5,
    tree_spacing_m: float = 3.0,
    row_y_start: float = 0.85,
    jitter_m: float = 0.14,
    gap_prob: float = 0.0,
    n_weeds: int = 6,
    n_bushes: int = 3,
    n_rocks: int = 4,
    camera_jitter: bool = True,
    layout: Optional["FarmLayout"] = None,
    ground: str = "soil",
    map_znear: float = 0.0005,
    map_zfar: float = 2.0,
) -> Dict[str, Any]:
    """Generate a seeded MuJoCo orchard XML and return ground-truth metadata.

    layout: a FarmLayout (src/sim/farm_layout.py) for realistic hedgerow farms; when None the
    classic grid world is produced byte-identically. ground="grass" for grass lanes.
    map_znear/map_zfar: camera clip range (lane-centre driving needs > 2 m).
    """
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    # Randomized lighting direction, intensity, and color tint
    amb = rng.uniform(0.32, 0.56)
    diff = rng.uniform(0.68, 0.98)
    tint_r, tint_g, tint_b = rng.uniform(0.92, 1.05), rng.uniform(0.88, 1.0), rng.uniform(0.78, 0.96)
    sun_dx = rng.uniform(-0.55, 0.45)
    sun_dy = rng.uniform(0.15, 0.65)
    sun_dz = -1.0

    # Randomized soil, bark, leaf, and fruit colors
    soil_r = 0.42 + rng.uniform(-0.07, 0.07)
    soil_g = 0.28 + rng.uniform(-0.05, 0.05)
    soil_b = 0.18 + rng.uniform(-0.04, 0.04)
    bark_r = 0.34 + rng.uniform(-0.06, 0.06)
    bark_g = 0.23 + rng.uniform(-0.04, 0.04)
    bark_b = 0.15 + rng.uniform(-0.03, 0.03)
    leaf_g = 0.45 + rng.uniform(-0.07, 0.07)
    fruit_r = 0.82 + rng.uniform(-0.08, 0.08)

    # Camera pose jitter per seed (realistic mounting/vibration tolerance)
    if camera_jitter:
        cam_dx = rng.uniform(-0.02, 0.02)
        cam_dy = rng.uniform(-0.015, 0.015)
        cam_dz = rng.uniform(-0.02, 0.02)
        pitch_j = rng.uniform(-2.0, 2.0)
        yaw_j = rng.uniform(-2.5, 2.5)
        roll_j = rng.uniform(-1.5, 1.5)
    else:
        cam_dx = cam_dy = cam_dz = pitch_j = yaw_j = roll_j = 0.0

    cam_left_axes = _camera_xyaxes_looking_y(
        sign_y=1.0, pitch_down_deg=18.0 + pitch_j, yaw_jitter_deg=yaw_j, roll_jitter_deg=roll_j
    )
    cam_right_axes = _camera_xyaxes_looking_y(
        sign_y=-1.0, pitch_down_deg=18.0 - pitch_j, yaw_jitter_deg=-yaw_j, roll_jitter_deg=-roll_j
    )

    gt_objects: List[WorldObjectGT] = []
    bodies_xml: List[str] = []

    max_x = trees_per_row * tree_spacing_m + 3.0
    max_y = row_y_start + max(0, n_rows - 1) * row_spacing_m + 3.0
    bed_half_x = max_x / 2.0 + 1.5
    bed_cx = max_x / 2.0 - 0.5

    for r_idx in (range(n_rows) if layout is None else ()):
        ry = row_y_start + r_idx * row_spacing_m
        bodies_xml.append(
            f'    <geom name="bed_r{r_idx}" type="box" size="{bed_half_x:.2f} 0.34 0.045" '
            f'pos="{bed_cx:.2f} {ry:.2f} 0.045" material="mat_ridge"/>'
        )
        bodies_xml.append(
            f'    <geom name="drip_r{r_idx}" type="capsule" '
            f'fromto="-1.0 {ry - 0.04:.2f} 0.10 {max_x + 1.0:.2f} {ry - 0.04:.2f} 0.10" '
            f'size="0.012" material="mat_pipe"/>'
        )

        for t_idx in range(trees_per_row):
            if gap_prob > 0.0 and rng.random() < gap_prob:
                continue
            tx = 1.8 + t_idx * tree_spacing_m + float(np_rng.uniform(-jitter_m, jitter_m))
            ty = ry + float(np_rng.uniform(-jitter_m * 0.5, jitter_m * 0.5))
            tree_xml, tree_gt = _tree_body(rng, f"tree_r{r_idx}_t{t_idx}", tx, ty, f"R{r_idx + 1:02d}")
            bodies_xml.append(tree_xml)
            gt_objects.append(tree_gt)

    if layout is not None:
        max_x, max_y = _layout_bodies(layout, rng, bodies_xml, gt_objects)
        bed_cx = (layout.x_range[0] + layout.x_range[1]) / 2.0
        if ground == "grass":
            soil_r, soil_g, soil_b = 0.32, 0.46, 0.20

    # Unlabelled distractors per row
    for r_idx in (range(n_rows) if layout is None else ()):
        ry = row_y_start + r_idx * row_spacing_m
        for w_i in range(n_weeds):
            wx = rng.uniform(1.0, max_x - 1.5)
            wy = ry - rng.uniform(0.16, 0.32)
            wid = f"weed_r{r_idx}_{w_i}"
            bodies_xml.append(f"""    <body name="{wid}" pos="{wx:.3f} {wy:.3f} 0.01">
      <geom type="capsule" fromto="0 0 0 -0.05 0.03 0.12" size="0.015" material="mat_weed"/>
      <geom type="capsule" fromto="0 0 0 0.06 -0.02 0.14" size="0.015" material="mat_weed"/>
      <geom type="capsule" fromto="0 0 0 0.01 0.05 0.11" size="0.015" material="mat_weed"/>
    </body>""")
            gt_objects.append(WorldObjectGT(
                obj_id=wid, kind="weed_cluster", row_id=f"R{r_idx+1:02d}",
                pos_m=(round(wx, 4), round(wy, 4), 0.01),
                trunk_base_m=(round(wx, 4), round(wy, 4), 0.01),
                trunk_radius_m=0.0, trunk_geom_names=[], fruit_geom_names=[], fruit_positions_m=[],
            ))

        for b_i in range(n_bushes):
            bx = rng.uniform(2.0, max_x - 2.0)
            by = ry - rng.uniform(2.35, 3.00)
            bid = f"bush_r{r_idx}_{b_i}"
            bodies_xml.append(f"""    <body name="{bid}" pos="{bx:.3f} {by:.3f} 0.02">
      <geom type="cylinder" size="0.03 0.15" pos="0 0 0.15" material="mat_bark"/>
      <geom type="ellipsoid" size="0.32 0.32 0.25" pos="0 0 0.42" material="mat_leaf_dark"/>
      <geom type="ellipsoid" size="0.22 0.22 0.18" pos="0.10 0.05 0.56" material="mat_weed"/>
    </body>""")
            gt_objects.append(WorldObjectGT(
                obj_id=bid, kind="non_pomegranate_bush", row_id=f"R{r_idx+1:02d}",
                pos_m=(round(bx, 4), round(by, 4), 0.02),
                trunk_base_m=(round(bx, 4), round(by, 4), 0.02),
                trunk_radius_m=0.0, trunk_geom_names=[], fruit_geom_names=[], fruit_positions_m=[],
            ))

        for k_i in range(n_rocks):
            kx = rng.uniform(1.2, max_x - 1.2)
            ky = ry - rng.uniform(0.16, 0.28)
            kid = f"rock_r{r_idx}_{k_i}"
            bodies_xml.append(f"""    <body name="{kid}" pos="{kx:.3f} {ky:.3f} 0.04">
      <geom type="ellipsoid" size="0.09 0.07 0.05" material="mat_rock"/>
    </body>""")
            gt_objects.append(WorldObjectGT(
                obj_id=kid, kind="rock", row_id=f"R{r_idx+1:02d}",
                pos_m=(round(kx, 4), round(ky, 4), 0.04),
                trunk_base_m=(round(kx, 4), round(ky, 4), 0.04),
                trunk_radius_m=0.0, trunk_geom_names=[], fruit_geom_names=[], fruit_positions_m=[],
            ))

    soil_builtin, soil_random = ("checker", "0.14") if ground != "grass" else ("flat", "0.35")
    # Only emitted for layout farms, so classic grid worlds stay byte-identical
    extra_materials = "" if layout is None else (
        '\n    <material name="mat_post" rgba="0.55 0.45 0.32 1" roughness="0.9"/>'
        '\n    <material name="mat_wire" rgba="0.35 0.36 0.38 1" specular="0.6"/>')
    ground_sx = max(60.0, max_x + 15.0)
    ground_sy = max(40.0, max_y + 15.0)
    xml = f"""<mujoco model="orchard_seeded_{seed}">
  <compiler angle="radian" coordinate="local"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>

  <visual>
    <map znear="{map_znear}" zfar="{map_zfar}"/>
    <headlight ambient="{amb:.2f} {amb:.2f} {amb:.2f}" diffuse="{diff*tint_r:.2f} {diff*tint_g:.2f} {diff*tint_b:.2f}" specular="0.25 0.25 0.25"/>
    <rgba haze="0.82 0.88 0.94 1"/>
    <global fovy="68" offwidth="1280" offheight="720"/>
  </visual>

  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.48 0.74 0.96" rgb2="0.88 0.94 1.0" width="512" height="512"/>
    <texture name="tex_soil" type="2d" builtin="{soil_builtin}" rgb1="{soil_r:.2f} {soil_g:.2f} {soil_b:.2f}" rgb2="{soil_r*0.84:.2f} {soil_g*0.84:.2f} {soil_b*0.84:.2f}" width="512" height="512" random="{soil_random}"/>
    <texture name="tex_ridge" type="2d" builtin="flat" rgb1="{soil_r*0.78:.2f} {soil_g*0.76:.2f} {soil_b*0.74:.2f}" width="256" height="256" random="0.12"/>
    <texture name="tex_bark" type="2d" builtin="flat" rgb1="{bark_r:.2f} {bark_g:.2f} {bark_b:.2f}" width="128" height="128" random="0.14"/>
    <texture name="tex_collar" type="2d" builtin="flat" rgb1="{bark_r*0.82:.2f} {bark_g*0.82:.2f} {bark_b*0.80:.2f}" width="128" height="128" random="0.10"/>
    <texture name="tex_leaf" type="2d" builtin="flat" rgb1="0.13 {leaf_g:.2f} 0.13" width="128" height="128" random="0.10"/>
    <texture name="tex_leaf_dark" type="2d" builtin="flat" rgb1="0.09 {leaf_g*0.76:.2f} 0.10" width="128" height="128" random="0.09"/>
    <texture name="tex_weed" type="2d" builtin="flat" rgb1="0.26 0.60 0.14" width="128" height="128" random="0.08"/>
    <texture name="tex_fruit" type="2d" builtin="flat" rgb1="{fruit_r:.2f} 0.10 0.09" width="128" height="128" random="0.05"/>
    <texture name="tex_chassis" type="2d" builtin="flat" rgb1="0.14 0.16 0.19" width="128" height="128"/>
    <texture name="tex_arm" type="2d" builtin="flat" rgb1="0.92 0.94 0.96" width="128" height="128"/>

    <material name="mat_soil" texture="tex_soil" texrepeat="16 16" roughness="0.96" reflectance="0.01"/>
    <material name="mat_ridge" texture="tex_ridge" roughness="0.96"/>
    <material name="mat_pipe" rgba="0.07 0.07 0.08 1" roughness="0.6"/>
    <material name="mat_rock" rgba="0.48 0.47 0.45 1" roughness="0.95"/>{extra_materials}
    <material name="mat_chassis" texture="tex_chassis" specular="0.4" shininess="0.3"/>
    <material name="mat_arm" texture="tex_arm" specular="0.6" shininess="0.5"/>
    <material name="mat_metal" rgba="0.72 0.76 0.82 1" specular="0.8" shininess="0.8"/>
    <material name="mat_tire" rgba="0.10 0.10 0.10 1" roughness="0.9"/>
    <material name="mat_tank" rgba="0.88 0.95 1.0 0.88"/>
    <material name="mat_bark" texture="tex_bark" roughness="0.92"/>
    <material name="mat_collar" texture="tex_collar" roughness="0.94"/>
    <material name="mat_leaf" texture="tex_leaf" roughness="0.85"/>
    <material name="mat_leaf_dark" texture="tex_leaf_dark" roughness="0.88"/>
    <material name="mat_weed" texture="tex_weed"/>
    <material name="mat_fruit" texture="tex_fruit" specular="0.45" shininess="0.35"/>
    <material name="mat_nozzle" rgba="0.95 0.72 0.10 1"/>
  </asset>

  <worldbody>
    <geom name="ground" type="plane" size="{ground_sx:.1f} {ground_sy:.1f} 0.1" material="mat_soil" friction="1.3 0.05 0.005"/>
    <light directional="true" pos="6 -6 10" dir="{sun_dx:.2f} {sun_dy:.2f} {sun_dz:.2f}" castshadow="true" diffuse="{diff*tint_r:.2f} {diff*tint_g:.2f} {diff*tint_b:.2f}"/>
    <camera name="field_overview_cam" pos="{bed_cx:.1f} -7.2 6.8" xyaxes="1.0 0.0 0.0 0.0 0.62 0.78"/>

{chr(10).join(bodies_xml)}

    <body name="rover_chassis" pos="0 0 0.17">
      <freejoint name="chassis_freejoint"/>
      <geom name="chassis_geom" type="box" size="0.45 0.28 0.11" material="mat_chassis" mass="38"/>
      <geom name="top_plate" type="box" size="0.42 0.26 0.01" pos="0 0 0.12" material="mat_metal" mass="5"/>
      <geom name="liquid_tank" type="cylinder" size="0.13 0.14" pos="-0.22 0 0.24" zaxis="0 1 0" material="mat_tank" mass="10"/>

      <body name="wheel_fl" pos="0.28 0.34 -0.02">
        <joint name="joint_wheel_fl" type="hinge" axis="0 1 0" damping="0.45"/>
        <geom name="geom_wheel_fl" type="cylinder" size="0.15 0.055" zaxis="0 1 0" material="mat_tire" mass="4" friction="1.5 0.05 0.01"/>
      </body>
      <body name="wheel_fr" pos="0.28 -0.34 -0.02">
        <joint name="joint_wheel_fr" type="hinge" axis="0 1 0" damping="0.45"/>
        <geom name="geom_wheel_fr" type="cylinder" size="0.15 0.055" zaxis="0 1 0" material="mat_tire" mass="4" friction="1.5 0.05 0.01"/>
      </body>
      <body name="wheel_rl" pos="-0.28 0.34 -0.02">
        <joint name="joint_wheel_rl" type="hinge" axis="0 1 0" damping="0.45"/>
        <geom name="geom_wheel_rl" type="cylinder" size="0.15 0.055" zaxis="0 1 0" material="mat_tire" mass="4" friction="1.5 0.05 0.01"/>
      </body>
      <body name="wheel_rr" pos="-0.28 -0.34 -0.02">
        <joint name="joint_wheel_rr" type="hinge" axis="0 1 0" damping="0.45"/>
        <geom name="geom_wheel_rr" type="cylinder" size="0.15 0.055" zaxis="0 1 0" material="mat_tire" mass="4" friction="1.5 0.05 0.01"/>
      </body>

      <camera name="rover_orchard_cam" pos="{cam_dx:.3f} {0.14 + cam_dy:.3f} {0.68 + cam_dz:.3f}" fovy="78" xyaxes="{cam_left_axes}"/>
      <camera name="rover_orchard_cam_right" pos="{cam_dx:.3f} {-0.14 - cam_dy:.3f} {0.68 + cam_dz:.3f}" fovy="78" xyaxes="{cam_right_axes}"/>
      <camera name="rover_follow_cam" pos="-1.45 -0.95 1.05" xyaxes="0.65 -0.76 0.0 0.30 0.26 0.92"/>

      <body name="arm_base" pos="0.15 0 0.13">
        <geom name="arm_base_mount" type="cylinder" size="0.08 0.04" material="mat_arm" mass="3"/>
        <body name="link_1" pos="0 0 0.05">
          <joint name="joint_1_yaw" type="hinge" axis="0 0 1" range="-3.14 3.14" damping="1.5"/>
          <geom name="link_1_geom" type="cylinder" size="0.07 0.07" pos="0 0 0.07" material="mat_arm" mass="2.5"/>
          <body name="link_2" pos="0 0 0.15">
            <joint name="joint_2_shoulder" type="hinge" axis="0 1 0" range="-1.8 1.8" damping="1.5"/>
            <geom name="link_2_geom" type="capsule" fromto="0 0 0 0 0 0.38" size="0.055" material="mat_arm" mass="3.5"/>
            <body name="link_3" pos="0 0 0.38">
              <joint name="joint_3_elbow" type="hinge" axis="0 1 0" range="-2.4 2.4" damping="1.2"/>
              <geom name="link_3_geom" type="capsule" fromto="0 0 0 0.35 0 0" size="0.045" material="mat_arm" mass="2.8"/>
              <body name="link_4" pos="0.35 0 0">
                <joint name="joint_4_forearm_roll" type="hinge" axis="1 0 0" range="-3.14 3.14" damping="0.8"/>
                <geom name="link_4_geom" type="cylinder" size="0.04 0.045" pos="0.05 0 0" zaxis="1 0 0" material="mat_arm" mass="1.8"/>
                <body name="link_5" pos="0.10 0 0">
                  <joint name="joint_5_wrist_pitch" type="hinge" axis="0 1 0" range="-1.8 1.8" damping="0.6"/>
                  <geom name="link_5_geom" type="capsule" fromto="0 0 0 0.08 0 0" size="0.035" material="mat_arm" mass="1.2"/>
                  <body name="link_6_flange" pos="0.08 0 0">
                    <joint name="joint_6_wrist_roll" type="hinge" axis="1 0 0" range="-3.14 3.14" damping="0.4"/>
                    <geom name="link_6_geom" type="cylinder" size="0.035 0.03" pos="0.03 0 0" zaxis="1 0 0" material="mat_arm" mass="0.8"/>
                    <body name="dual_action_toolhead" pos="0.06 0 0">
                      <geom name="tool_housing" type="box" size="0.035 0.035 0.05" pos="0 0 -0.04" material="mat_chassis" mass="0.5"/>
                      <geom name="spray_nozzle" type="cylinder" size="0.012 0.02" pos="0.03 0.02 -0.06" zaxis="1 1 -1" material="mat_nozzle"/>
                      <site name="tool_tip" pos="0.04 0.03 -0.08" size="0.015" rgba="0 1 1 0.9"/>
                    </body>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>

  <actuator>
    <motor name="act_wheel_fl" joint="joint_wheel_fl" gear="25"/>
    <motor name="act_wheel_fr" joint="joint_wheel_fr" gear="25"/>
    <motor name="act_wheel_rl" joint="joint_wheel_rl" gear="25"/>
    <motor name="act_wheel_rr" joint="joint_wheel_rr" gear="25"/>
    <position name="act_joint_1" joint="joint_1_yaw" kp="250" kv="20"/>
    <position name="act_joint_2" joint="joint_2_shoulder" kp="350" kv="25"/>
    <position name="act_joint_3" joint="joint_3_elbow" kp="280" kv="20"/>
    <position name="act_joint_4" joint="joint_4_forearm_roll" kp="150" kv="12"/>
    <position name="act_joint_5" joint="joint_5_wrist_pitch" kp="120" kv="10"/>
    <position name="act_joint_6" joint="joint_6_wrist_roll" kp="80" kv="8"/>
  </actuator>
</mujoco>
"""
    Path(out_xml_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_xml_path).write_text(xml, encoding="utf-8")
    return {
        "seed": seed,
        "xml_path": str(out_xml_path),
        "n_rows": n_rows,
        "trees_per_row": trees_per_row,
        "row_spacing_m": row_spacing_m,
        "tree_spacing_m": tree_spacing_m,
        "objects": gt_objects,
    }
