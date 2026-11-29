"""
Inverse Kinematics and Collision-Free Trajectory Planner for Agricultural Mobile Manipulator.
Computes smooth 3D trajectory curves (the blue arc from the reference video)
avoiding sapling tree trunks and positioning the dual-action toolhead at weed targets.
"""

import numpy as np

class ArmKinematics:
    def __init__(self):
        # Link lengths in meters matching the MuJoCo model (orchard_world_gen.py)
        self.arm_base_local = np.array([0.15, 0.0, 0.13], dtype=np.float64)
        self.d1 = 0.20        # arm_base (0) -> link_1 (0.05) -> link_2 shoulder (0.15)
        self.a2 = 0.38        # link_2 upper arm (+Z at q2=0)
        self.a3 = 0.35        # link_3 forearm (+X at q3=0)
        self.a3_fore = 0.45   # link_3 (0.35) + link_4 (0.10) to wrist_pitch
        self.d5 = 0.18        # link_5 (0.08) + link_6 (0.06) + tool_tip_x (0.04)
        self.tip_y_off = 0.03 # tool_tip lateral Y offset
        self.tip_z_off = -0.08

        # Home pose joint angles (stowed transit position)
        self.home_q = np.array([0.0, -0.6, 1.2, 0.0, -0.6, 0.0])

        # Tree trunk keep-out barrier cylinder (X, Y, radius)
        self.trunk_obstacle = {'x': 0.85, 'y': 0.45, 'radius': 0.12}

    def fk_tool_tip_local(self, q: np.ndarray) -> np.ndarray:
        """Exact forward kinematics of MuJoCo tool_tip relative to arm_base."""
        q1, q2, q3, _q4, q5, _q6 = [float(v) for v in q]
        phi = q2 + q3
        psi = q2 + q3 + q5
        r_tip = self.a2 * np.sin(q2) + self.a3_fore * np.cos(phi) + self.d5 * np.cos(psi) + self.tip_z_off * np.sin(psi)
        z_tip = self.d1 + self.a2 * np.cos(q2) - self.a3_fore * np.sin(phi) - self.d5 * np.sin(psi) + self.tip_z_off * np.cos(psi)
        c1, s1 = np.cos(q1), np.sin(q1)
        x_tip = r_tip * c1 - self.tip_y_off * s1
        y_tip = r_tip * s1 + self.tip_y_off * c1
        return np.array([x_tip, y_tip, z_tip], dtype=np.float64)

    def solve_ik_target(self, target_pos, target_pitch=-0.6):
        """
        Solves inverse kinematics for target end-effector 3D position (relative to arm_base),
        matching the MuJoCo arm chain on both +Y and -Y sides of the rover.
        target_pitch: negative = angled downward (e.g. -0.6 rad down, -1.57 = vertical down).
        """
        x, y, z = [float(v) for v in target_pos]
        d_xy = float(np.hypot(x, y))
        r_total = float(np.sqrt(max(1e-6, d_xy**2 - self.tip_y_off**2)))
        q1 = float(np.arctan2(y, x) - np.arctan2(self.tip_y_off, r_total))

        # Tool pitch angle psi = q2 + q3 + q5 (positive = downward from +r)
        psi = float(-target_pitch)
        r_wrist = r_total - (self.d5 * np.cos(psi) + self.tip_z_off * np.sin(psi))
        z_wrist = (z - self.d1) - (-self.d5 * np.sin(psi) + self.tip_z_off * np.cos(psi))

        # Clamp wrist target into reachable (a2, a3_fore) annulus
        dist = float(np.hypot(r_wrist, z_wrist))
        max_reach = self.a2 + self.a3_fore - 1e-3
        min_reach = abs(self.a2 - self.a3_fore) + 1e-3
        if dist > max_reach:
            scale = max_reach / dist
            r_wrist *= scale
            z_wrist *= scale
        elif dist < min_reach and dist > 1e-6:
            scale = min_reach / dist
            r_wrist *= scale
            z_wrist *= scale

        # In (r, z_rel), link_2 is at angle q2 from +Z (so alpha2 = pi/2 - q2 from +r),
        # and link_3 is at angle -phi from +r (so elbow angle beta_e = -(pi/2 + q3))
        D_sq = r_wrist**2 + z_wrist**2
        cos_e = float(np.clip((D_sq - self.a2**2 - self.a3_fore**2) / (2.0 * self.a2 * self.a3_fore), -1.0, 1.0))
        # Elbow-up branch: sin_e < 0
        sin_e = -float(np.sqrt(max(0.0, 1.0 - cos_e**2)))
        alpha_sum = float(np.arctan2(z_wrist, r_wrist) - np.arctan2(self.a3_fore * sin_e, self.a2 + self.a3_fore * cos_e))
        q2 = float(np.clip(np.pi / 2.0 - alpha_sum, -1.8, 1.8))
        elbow_ang = float(np.arctan2(sin_e, cos_e))
        phi = -(alpha_sum + elbow_ang)
        q3 = float(np.clip(phi - q2, -2.4, 2.4))
        q5 = float(np.clip(psi - (q2 + q3), -1.8, 1.8))

        return np.array([q1, q2, q3, 0.0, q5, 0.0], dtype=np.float64)

    def solve_ik_world(self, rover_xyz_yaw, target_world_xyz, target_pitch=-0.6) -> np.ndarray:
        """Transform world XYZ target into arm_base frame and solve 6-DOF IK."""
        rx, ry, rz, yaw = [float(v) for v in rover_xyz_yaw]
        c, s = np.cos(yaw), np.sin(yaw)
        # arm_base world position
        bx = rx + c * self.arm_base_local[0] - s * self.arm_base_local[1]
        by = ry + s * self.arm_base_local[0] + c * self.arm_base_local[1]
        bz = rz + self.arm_base_local[2]
        dx, dy, dz = float(target_world_xyz[0]) - bx, float(target_world_xyz[1]) - by, float(target_world_xyz[2]) - bz
        # Rotate world delta into rover local frame
        lx = c * dx + s * dy
        ly = -s * dx + c * dy
        return self.solve_ik_target((lx, ly, dz), target_pitch=target_pitch)

    def generate_trajectory_arc(self, start_pos, target_pos, num_waypoints=40, clearance_height=0.15):
        """
        Generates a smooth 3D curved trajectory (the blue glowing spline from the video),
        lifting upward first to clear obstacles, then arcing down smoothly to ground weeds.
        """
        waypoints = []
        for i in range(num_waypoints):
            s = i / float(num_waypoints - 1)
            # Cubic easing for smooth acceleration and deceleration
            t = 3 * (s**2) - 2 * (s**3)
            
            # Linear horizontal interpolation
            x = (1.0 - t) * start_pos[0] + t * target_pos[0]
            y = (1.0 - t) * start_pos[1] + t * target_pos[1]
            
            # Parabolic arc height for collision avoidance above branches/roots
            arc = 4.0 * s * (1.0 - s) * clearance_height
            z = (1.0 - t) * start_pos[2] + t * target_pos[2] + arc

            waypoints.append(np.array([x, y, z]))
            
        return waypoints

    @staticmethod
    def compute_precision_pour_target(trunk_3d, ring_offset_m: float = 0.125, rover_xy=None):
        """
        Compute exact root-zone pour point 10-15 cm (default 12.5 cm) from
        the trunk collar toward the rover side (works on both +Y and -Y rows).
        """
        ring_offset_m = float(np.clip(ring_offset_m, 0.10, 0.15))
        tx, ty, tz = float(trunk_3d[0]), float(trunk_3d[1]), float(trunk_3d[2])
        if rover_xy is not None:
            vx, vy = float(rover_xy[0]) - tx, float(rover_xy[1]) - ty
            nrm = float(np.hypot(vx, vy))
            if nrm > 1e-4:
                return np.array([tx + (vx / nrm) * ring_offset_m, ty + (vy / nrm) * ring_offset_m, tz])
        return np.array([tx, max(0.30, ty - ring_offset_m), tz])

    @staticmethod
    def analyze_low_branch_obstacles(detections, norm_disp, depth_localizer):
        """
        Use YOLOv8s fruit boxes + Depth-Anything-V2 disparity to measure:
          - lowest hanging fruit/branch height above ground
          - closest foreground canopy distance (for arm collision avoidance)
        """
        if not detections:
            return {"min_branch_height_m": 0.60, "canopy_front_y_m": 1.20, "low_branch_risk": False}

        h, w = norm_disp.shape[:2]
        fruit_zs, fruit_ys = [], []
        for det in detections:
            x1, y1, x2, y2 = det.bbox_xyxy
            bottom_px = ((x1 + x2) // 2, min(h - 1, y2))
            _, fy, fz = depth_localizer.pixel_to_3d(bottom_px, norm_disp)
            fruit_ys.append(fy)
            fruit_zs.append(fz)

        # Estimate ground Z at bottom-center of image
        _, _, ground_z = depth_localizer.pixel_to_3d((w // 2, int(h * 0.92)), norm_disp)
        clearances = [max(0.05, fz - ground_z) for fz in fruit_zs]
        min_clearance = float(min(clearances))
        canopy_front_y = float(min(fruit_ys))

        return {
            "min_branch_height_m": round(min_clearance, 3),
            "canopy_front_y_m": round(canopy_front_y, 3),
            "low_branch_risk": min_clearance < 0.45,
        }

    def plan_collision_free_approach(self, start_pos, pour_pos, obstacle_info):
        """
        Selects a collision-free approach strategy around low-hanging branches:
          - LOW_UNDER_CANOPY: keeps arm below lowest fruit/branch clearance
          - STANDOFF_JET: stops outside canopy and angles nozzle if clearance < 0.22 m
          - STANDARD_ARC: normal parabolic clearance when canopy is high (>= 0.45 m)
        """
        min_h = obstacle_info.get("min_branch_height_m", 0.60)
        if min_h < 0.22:
            # Too low for arm entry without hitting fruit: stop 25 cm back and angle jet
            standoff = np.array([
                pour_pos[0],
                max(0.35, min(pour_pos[1] - 0.25, obstacle_info["canopy_front_y_m"] - 0.15)),
                pour_pos[2] + 0.12,
            ])
            waypoints = self.generate_trajectory_arc(start_pos, standoff, num_waypoints=25, clearance_height=0.05)
            return {
                "strategy": "STANDOFF_ANGLED_JET",
                "target_end_effector_m": np.round(standoff, 3).tolist(),
                "pour_target_m": np.round(pour_pos, 3).tolist(),
                "nozzle_pitch_rad": -0.85,  # Angled forward-downward micro-jet
                "waypoints": waypoints,
            }
        elif min_h < 0.45:
            # Low branches present: suppress upward arc so wrist stays beneath canopy
            safe_clearance = max(0.03, min(0.08, min_h - 0.12))
            waypoints = self.generate_trajectory_arc(start_pos, pour_pos, num_waypoints=30, clearance_height=safe_clearance)
            return {
                "strategy": "LOW_UNDER_CANOPY_ARC",
                "target_end_effector_m": np.round(pour_pos, 3).tolist(),
                "pour_target_m": np.round(pour_pos, 3).tolist(),
                "nozzle_pitch_rad": -1.35,
                "waypoints": waypoints,
            }
        else:
            waypoints = self.generate_trajectory_arc(start_pos, pour_pos, num_waypoints=35, clearance_height=0.15)
            return {
                "strategy": "STANDARD_CLEARANCE_ARC",
                "target_end_effector_m": np.round(pour_pos, 3).tolist(),
                "pour_target_m": np.round(pour_pos, 3).tolist(),
                "nozzle_pitch_rad": -1.57,
                "waypoints": waypoints,
            }
