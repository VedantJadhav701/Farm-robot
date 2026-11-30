"""
Phase 3 Serpentine Navigation Tests (physics only, no vision / SLM)
===================================================================
  1. Lane following + two headland U-turns cover 3 rows in alternating directions,
     holding each lane within 10 cm after settling, with each turn < 45 s sim time.
  2. Pivot turns never touch tree beds or drip lines (stay beyond bed ends).
"""

import mujoco
import numpy as np

from src.control.kinematics import ArmKinematics
from src.control.row_navigation import HeadlandTurn, forward_speed, lane_follow_cmd
from src.sim.orchard_world_gen import generate_orchard_xml

ROW_SPACING, TREE_SPACING, TPR, N_ROWS = 4.5, 3.0, 3, 3


def test_serpentine_three_rows_with_headland_turns(tmp_path):
    xml = tmp_path / "nav.xml"
    generate_orchard_xml(str(xml), seed=301, n_rows=N_ROWS, trees_per_row=TPR)
    m = mujoco.MjModel.from_xml_path(str(xml))
    d = mujoco.MjData(m)
    d.ctrl[4:10] = ArmKinematics().home_q

    row_end = TPR * TREE_SPACING + 3.0
    row_start = 1.8 - (row_end - (1.8 + (TPR - 1) * TREE_SPACING))
    bed_lo, bed_hi = -2.0, row_end + 1.0
    x_hi, x_lo = row_end + 2.0, -3.0

    row, heading, turn = 0, 1, None
    tick, lane_entry, turn_ticks, max_lat = 0, 0, [], 0.0
    turn_start = 0
    while tick < 30 * 400:
        qw, qx, qy, qz = d.qpos[3:7]
        yaw = float(np.arctan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz)))
        x, y = float(d.qpos[0]), float(d.qpos[1])
        vf = forward_speed(float(d.qvel[0]), float(d.qvel[1]), yaw)
        if turn is None:
            lane = row * ROW_SPACING
            if tick - lane_entry > 150:
                max_lat = max(max_lat, abs(y - lane))
            end = row_end if heading > 0 else row_start
            if (x - end) * heading >= 0:
                if row == N_ROWS - 1:
                    break
                turn = HeadlandTurn(x_hi if heading > 0 else x_lo, lane, lane + ROW_SPACING, heading)
                turn_start = tick
                left = right = 0.0
            else:
                left, right = lane_follow_cmd(x, y, yaw, vf, lane, heading, 0.65)
        else:
            # Pivot/transit region must stay clear of beds and drip lines
            if turn.stage in ("PIVOT_OUT", "TRANSIT", "PIVOT_IN"):
                assert x > bed_hi + 0.4 or x < bed_lo - 0.4, (turn.stage, x)
            left, right = turn.step(x, y, yaw, vf, float(d.qvel[5]))
            if turn.done:
                turn_ticks.append(tick - turn_start)
                row, heading, turn, lane_entry = row + 1, -heading, None, tick
        d.ctrl[0] = d.ctrl[2] = left
        d.ctrl[1] = d.ctrl[3] = right
        for _ in range(15):
            mujoco.mj_step(m, d)
        tick += 1

    assert row == N_ROWS - 1, f"only reached row {row}"
    assert len(turn_ticks) == N_ROWS - 1
    assert max(turn_ticks) / 30.0 < 45.0, turn_ticks
    assert max_lat < 0.10, max_lat
