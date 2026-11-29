"""
Seeded Realistic MuJoCo Orchard World Generator
================================================
Generates realistic pomegranate orchard MuJoCo XML worlds from a random seed:
  - Multi-stem woody pomegranate trees with root-collar flare, textured bark,
    layered foliage, and pomegranate fruits with calyx crowns.
  - Distractors: weed clusters, non-pomegranate bushes (no pomegranates), rocks.
  - Per-seed position jitter, missing-tree gaps, and lighting/soil/bark variation.
  - Dual side-looking cameras (left +y and right -y) with wide 68 deg FOV so
    both trunk_base and canopy/fruit remain centered during braking and stops
    in both driving directions.
"""

from dataclasses import dataclass
from pathlib import Path
import random
from typing import List, Dict, Any, Tuple
import numpy as np


@dataclass
class WorldObjectGT:
    obj_id: str
    kind: str  # "pomegranate_tree" | "non_pomegranate_bush" | "weed_cluster" | "rock"
    row_id: str
    pos_m: Tuple[float, float, float]
    trunk_base_m: Tuple[float, float, float]
    fruit_positions_m: List[Tuple[float, float, float]]


def _camera_xyaxes_looking_y(sign_y: float = 1.0, pitch_down_deg: float = 10.0) -> str:
    """Compute MuJoCo camera xyaxes looking toward +y (sign_y=+1) or -y (sign_y=-1)."""
    p = np.deg2rad(pitch_down_deg)
    # Forward = (0, sign_y * cos(p), -sin(p))
    # Right (camera +x): (-sign_y, 0, 0) for +y so +x_world is left-to-right?
    # Wait: if rover moves +x and camera looks +y (left side of rover):
    #   camera +x (right on image) should point -x_world (rearward) or +x_world (forward)?
    #   If camera +x = (-1, 0, 0) (looking left out of rover, forward is left on screen)
    #   or camera +x = (+1, 0, 0)? Let's check right-hand rule: z_cam = x_cam cross y_cam.
    #   Camera looks along -z_cam, so -z_cam = forward_look = (0, sign_y*cos(p), -sin(p)).
    #   Thus z_cam = (0, -sign_y*cos(p), sin(p)).
    #   Pick x_cam = (sign_y, 0, 0) -> y_cam = z_cam cross x_cam = (0, sin(p)*sign_y, cos(p)).
    x_cam = np.array([sign_y, 0.0, 0.0])
    z_cam = np.array([0.0, -sign_y * np.cos(p), np.sin(p)])
    y_cam = np.cross(z_cam, x_cam)
    y_cam /= np.linalg.norm(y_cam)
    return " ".join(f"{v:.4f}" for v in [*x_cam, *y_cam])


def generate_orchard_xml(
    out_xml_path: str,
    seed: int = 42,
    n_rows: int = 1,
    trees_per_row: int = 8,
    row_spacing_m: float = 4.5,
    tree_spacing_m: float = 3.0,
    row_y_start: float = 0.85,
    jitter_m: float = 0.12,
    gap_prob: float = 0.0,
    n_weeds: int = 6,
    n_bushes: int = 3,
    n_rocks: int = 4,
) -> Dict[str, Any]:
    """Generate a seeded MuJoCo orchard XML and return ground-truth metadata."""
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    # Lighting & material variations per seed
    amb = rng.uniform(0.38, 0.52)
    diff = rng.uniform(0.75, 0.95)
    sun_dx = rng.uniform(-0.45, 0.35)
    sun_dy = rng.uniform(0.25, 0.55)
    soil_r, soil_g, soil_b = 0.42 + rng.uniform(-0.05, 0.05), 0.28 + rng.uniform(-0.04, 0.04), 0.18 + rng.uniform(-0.03, 0.03)
    bark_r, bark_g, bark_b = 0.34 + rng.uniform(-0.04, 0.04), 0.23 + rng.uniform(-0.03, 0.03), 0.15 + rng.uniform(-0.02, 0.02)

    cam_left_axes = _camera_xyaxes_looking_y(sign_y=1.0, pitch_down_deg=16.0)
    cam_right_axes = _camera_xyaxes_looking_y(sign_y=-1.0, pitch_down_deg=16.0)

    gt_objects: List[WorldObjectGT] = []
    bodies_xml: List[str] = []

    max_x = trees_per_row * tree_spacing_m + 3.0
    bed_half_x = max_x / 2.0 + 1.0
    bed_cx = max_x / 2.0 - 0.5

    # Soil ridges & drip lines for each row
    for r_idx in range(n_rows):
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
            tz = 0.08
            tid = f"tree_r{r_idx}_t{t_idx}"

            # Multi-stem woody trunk + root collar flare
            trunk_h = rng.uniform(0.46, 0.58)
            trunk_r = rng.uniform(0.042, 0.054)
            s1_dx, s1_dy = rng.uniform(-0.05, 0.05), rng.uniform(-0.04, 0.04)
            s2_dx, s2_dy = rng.uniform(0.06, 0.14), rng.uniform(-0.08, 0.08)

            # Canopy clusters (layered dark + bright green)
            c_z = trunk_h + 0.18
            fruits_xml = []
            fruit_world_list: List[Tuple[float, float, float]] = []
            n_fruits = rng.randint(4, 7)
            for f_i in range(n_fruits):
                ang = (2.0 * np.pi * f_i / n_fruits) + rng.uniform(-0.3, 0.3)
                fr_r = rng.uniform(0.20, 0.34)
                # Bias some fruits onto the rover-facing (-y) side for visibility
                fy_off = -abs(np.sin(ang)) * fr_r if f_i % 2 == 0 else np.sin(ang) * fr_r
                fx_off = np.cos(ang) * fr_r
                fz_off = c_z + rng.uniform(-0.14, 0.20)
                fr_sz = rng.uniform(0.042, 0.055)
                fruits_xml.append(
                    f'      <geom type="sphere" size="{fr_sz:.3f}" pos="{fx_off:.3f} {fy_off:.3f} {fz_off:.3f}" material="mat_fruit"/>'
                )
                # Small dark calyx crown on fruit
                fruits_xml.append(
                    f'      <geom type="cylinder" size="0.012 0.008" pos="{fx_off:.3f} {fy_off - fr_sz * 0.85:.3f} {fz_off:.3f}" zaxis="0 1 0" material="mat_bark"/>'
                )
                fruit_world_list.append((round(tx + fx_off, 4), round(ty + fy_off, 4), round(tz + fz_off, 4)))

            tree_xml = f"""    <body name="{tid}" pos="{tx:.3f} {ty:.3f} {tz:.3f}">
      <!-- Root collar flare & multi-stem woody trunk -->
      <geom name="{tid}_collar" type="cylinder" size="{trunk_r * 1.35:.3f} 0.06" pos="0 0 0.04" material="mat_collar"/>
      <geom name="{tid}_stem1" type="capsule" fromto="0 0 0 {s1_dx:.3f} {s1_dy:.3f} {trunk_h:.3f}" size="{trunk_r:.3f}" material="mat_bark"/>
      <geom name="{tid}_stem2" type="capsule" fromto="0.02 0 0.05 {s2_dx:.3f} {s2_dy:.3f} {trunk_h + 0.08:.3f}" size="{trunk_r * 0.72:.3f}" material="mat_bark"/>
      <geom name="{tid}_stem3" type="capsule" fromto="-0.02 -0.01 0.05 {-s2_dx * 0.8:.3f} {-0.08:.3f} {trunk_h + 0.04:.3f}" size="{trunk_r * 0.65:.3f}" material="mat_bark"/>
      <!-- Layered canopy foliage -->
      <geom type="ellipsoid" size="0.34 0.32 0.24" pos="0 0 {c_z:.3f}" material="mat_leaf_dark"/>
      <geom type="ellipsoid" size="0.28 0.26 0.20" pos="-0.12 -0.06 {c_z + 0.14:.3f}" material="mat_leaf"/>
      <geom type="ellipsoid" size="0.26 0.26 0.20" pos="0.14 0.06 {c_z + 0.12:.3f}" material="mat_leaf"/>
      <geom type="ellipsoid" size="0.24 0.22 0.18" pos="0.02 -0.14 {c_z - 0.04:.3f}" material="mat_leaf"/>
{chr(10).join(fruits_xml)}
    </body>"""
            bodies_xml.append(tree_xml)
            gt_objects.append(WorldObjectGT(
                obj_id=tid,
                kind="pomegranate_tree",
                row_id=f"R{r_idx + 1:02d}",
                pos_m=(round(tx, 4), round(ty, 4), tz),
                trunk_base_m=(round(tx, 4), round(ty, 4), round(tz + 0.08, 4)),
                fruit_positions_m=fruit_world_list,
            ))

    # Distractor 1: Weed clusters along alley/bed edge
    for w_i in range(n_weeds):
        wx = rng.uniform(1.0, max_x - 1.5)
        wy = row_y_start - rng.uniform(0.28, 0.55)
        wid = f"weed_{w_i}"
        bodies_xml.append(f"""    <body name="{wid}" pos="{wx:.3f} {wy:.3f} 0.01">
      <geom type="capsule" fromto="0 0 0 -0.05 0.03 0.12" size="0.015" material="mat_weed"/>
      <geom type="capsule" fromto="0 0 0 0.06 -0.02 0.14" size="0.015" material="mat_weed"/>
      <geom type="capsule" fromto="0 0 0 0.01 0.05 0.11" size="0.015" material="mat_weed"/>
    </body>""")
        gt_objects.append(WorldObjectGT(
            obj_id=wid, kind="weed_cluster", row_id="ALLEY",
            pos_m=(round(wx, 4), round(wy, 4), 0.01),
            trunk_base_m=(round(wx, 4), round(wy, 4), 0.01),
            fruit_positions_m=[],
        ))

    # Distractor 2: Non-pomegranate green bushes (no red fruits, different shape)
    for b_i in range(n_bushes):
        bx = rng.uniform(2.0, max_x - 2.0)
        by = row_y_start - rng.uniform(1.65, 2.15)  # opposite side of alley
        bid = f"bush_{b_i}"
        bodies_xml.append(f"""    <body name="{bid}" pos="{bx:.3f} {by:.3f} 0.02">
      <geom type="cylinder" size="0.03 0.15" pos="0 0 0.15" material="mat_bark"/>
      <geom type="ellipsoid" size="0.32 0.32 0.25" pos="0 0 0.42" material="mat_leaf_dark"/>
      <geom type="ellipsoid" size="0.22 0.22 0.18" pos="0.10 0.05 0.56" material="mat_weed"/>
    </body>""")
        gt_objects.append(WorldObjectGT(
            obj_id=bid, kind="non_pomegranate_bush", row_id="OPP",
            pos_m=(round(bx, 4), round(by, 4), 0.02),
            trunk_base_m=(round(bx, 4), round(by, 4), 0.02),
            fruit_positions_m=[],
        ))

    # Distractor 3: Rocks
    for k_i in range(n_rocks):
        kx = rng.uniform(1.2, max_x - 1.2)
        ky = rng.uniform(0.30, 0.52)
        kid = f"rock_{k_i}"
        bodies_xml.append(f"""    <body name="{kid}" pos="{kx:.3f} {ky:.3f} 0.04">
      <geom type="ellipsoid" size="0.09 0.07 0.05" material="mat_rock"/>
    </body>""")
        gt_objects.append(WorldObjectGT(
            obj_id=kid, kind="rock", row_id="ALLEY",
            pos_m=(round(kx, 4), round(ky, 4), 0.04),
            trunk_base_m=(round(kx, 4), round(ky, 4), 0.04),
            fruit_positions_m=[],
        ))

    xml = f"""<mujoco model="orchard_seeded_{seed}">
  <compiler angle="radian" coordinate="local"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>

  <visual>
    <headlight ambient="{amb:.2f} {amb:.2f} {amb:.2f}" diffuse="{diff:.2f} {diff * 0.96:.2f} {diff * 0.88:.2f}" specular="0.25 0.25 0.25"/>
    <rgba haze="0.82 0.88 0.94 1"/>
    <global fovy="68" offwidth="1280" offheight="720"/>
  </visual>

  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.48 0.74 0.96" rgb2="0.88 0.94 1.0" width="512" height="512"/>
    <texture name="tex_soil" type="2d" builtin="checker" rgb1="{soil_r:.2f} {soil_g:.2f} {soil_b:.2f}" rgb2="{soil_r*0.85:.2f} {soil_g*0.85:.2f} {soil_b*0.85:.2f}" width="512" height="512" random="0.12"/>
    <texture name="tex_ridge" type="2d" builtin="flat" rgb1="{soil_r*0.78:.2f} {soil_g*0.76:.2f} {soil_b*0.74:.2f}" width="256" height="256" random="0.10"/>
    <texture name="tex_bark" type="2d" builtin="flat" rgb1="{bark_r:.2f} {bark_g:.2f} {bark_b:.2f}" width="128" height="128" random="0.12"/>
    <texture name="tex_collar" type="2d" builtin="flat" rgb1="{bark_r*0.82:.2f} {bark_g*0.82:.2f} {bark_b*0.80:.2f}" width="128" height="128" random="0.08"/>
    <texture name="tex_leaf" type="2d" builtin="flat" rgb1="0.13 0.46 0.13" width="128" height="128" random="0.09"/>
    <texture name="tex_leaf_dark" type="2d" builtin="flat" rgb1="0.09 0.34 0.10" width="128" height="128" random="0.08"/>
    <texture name="tex_weed" type="2d" builtin="flat" rgb1="0.26 0.60 0.14" width="128" height="128" random="0.06"/>
    <texture name="tex_fruit" type="2d" builtin="flat" rgb1="0.84 0.10 0.09" width="128" height="128" random="0.04"/>
    <texture name="tex_chassis" type="2d" builtin="flat" rgb1="0.14 0.16 0.19" width="128" height="128"/>
    <texture name="tex_arm" type="2d" builtin="flat" rgb1="0.92 0.94 0.96" width="128" height="128"/>

    <material name="mat_soil" texture="tex_soil" texrepeat="12 12" roughness="0.96" reflectance="0.01"/>
    <material name="mat_ridge" texture="tex_ridge" roughness="0.96"/>
    <material name="mat_pipe" rgba="0.07 0.07 0.08 1" roughness="0.6"/>
    <material name="mat_rock" rgba="0.48 0.47 0.45 1" roughness="0.95"/>
    <material name="mat_chassis" texture="tex_chassis" specular="0.4" shininess="0.3"/>
    <material name="mat_arm" texture="tex_arm" specular="0.6" shininess="0.5"/>
    <material name="mat_metal" rgba="0.72 0.76 0.82 1" specular="0.8" shininess="0.8"/>
    <material name="mat_tire" rgba="0.10 0.10 0.10 1" roughness="0.9"/>
    <material name="mat_tank" rgba="0.88 0.95 1.0 0.88"/>
    <material name="mat_bark" texture="tex_bark" texrepeat="2 4" roughness="0.92"/>
    <material name="mat_collar" texture="tex_collar" roughness="0.94"/>
    <material name="mat_leaf" texture="tex_leaf" roughness="0.85"/>
    <material name="mat_leaf_dark" texture="tex_leaf_dark" roughness="0.88"/>
    <material name="mat_weed" texture="tex_weed"/>
    <material name="mat_fruit" texture="tex_fruit" specular="0.45" shininess="0.35"/>
    <material name="mat_nozzle" rgba="0.95 0.72 0.10 1"/>
  </asset>

  <worldbody>
    <geom name="ground" type="plane" size="60 40 0.1" material="mat_soil" friction="1.3 0.05 0.005"/>
    <light directional="true" pos="6 -6 10" dir="{sun_dx:.2f} {sun_dy:.2f} -1" castshadow="true" diffuse="{diff:.2f} {diff*0.95:.2f} {diff*0.88:.2f}"/>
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

      <!-- Dual side-looking orchard cameras (68 deg FOV) for both driving directions -->
      <camera name="rover_orchard_cam" pos="0.0 0.14 0.68" fovy="68" xyaxes="{cam_left_axes}"/>
      <camera name="rover_orchard_cam_right" pos="0.0 -0.14 0.68" fovy="68" xyaxes="{cam_right_axes}"/>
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
        "objects": gt_objects,
    }
