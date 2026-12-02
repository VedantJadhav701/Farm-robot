"""The cmd_vel -> wheel controller tracks speed and turn rate on the real MuJoCo rover."""

import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
REPO = Path(os.environ.get("ORCHARD_REPO", Path(__file__).resolve().parents[4]))
sys.path.insert(0, str(REPO))

from orchard_sim.base_controller import SkidSteerController  # noqa: E402
from src.sim.orchard_world_gen import generate_orchard_xml  # noqa: E402


def rover():
    """The real rover MJCF on open flat ground (trees, beds, rocks removed: this tests the
    drive controller, not collisions)."""
    import xml.etree.ElementTree as ET
    path = os.path.join(tempfile.mkdtemp(), "w.xml")
    generate_orchard_xml(path, seed=42, n_rows=1, trees_per_row=2)
    tree = ET.parse(path)
    wb = tree.getroot().find("worldbody")
    for el in list(wb):
        if el.get("name") not in ("ground", "rover_chassis") and el.tag != "light":
            wb.remove(el)
    tree.write(path)
    m = mujoco.MjModel.from_xml_path(path)
    return m, mujoco.MjData(m)


def wheel_speeds(m, d):
    q = lambda n: d.qvel[m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)]]  # noqa: E731
    return (q("joint_wheel_fl") + q("joint_wheel_rl")) / 2.0, (q("joint_wheel_fr") + q("joint_wheel_rr")) / 2.0


def run(v, w, seconds):
    m, d = rover()
    c = SkidSteerController()
    dt = m.opt.timestep
    log = []
    for k in range(int(seconds / dt)):
        qw, qx, qy, qz = d.qpos[3:7]
        yaw = np.arctan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
        v_fwd = np.cos(yaw) * d.qvel[0] + np.sin(yaw) * d.qvel[1]
        if k % 10 == 0:                                       # controller at 1/10 of physics rate
            wl, wr = wheel_speeds(m, d)
            cl, cr = c.step(v, w, wl, wr, dt * 10, yaw_rate_meas=d.qvel[5], v_meas=v_fwd)
            d.ctrl[0] = d.ctrl[2] = cl
            d.ctrl[1] = d.ctrl[3] = cr
        mujoco.mj_step(m, d)
        log.append((v_fwd, d.qvel[5]))
    return np.array(log), dt


def test_tracks_forward_speed():
    log, dt = run(0.5, 0.0, 6.0)
    settled = log[int(3.0 / dt):, 0]
    assert abs(settled.mean() - 0.5) < 0.05 and abs(log[int(3.0 / dt):, 1]).max() < 0.1


def test_tracks_turn_rate_in_place():
    log, dt = run(0.0, 0.4, 8.0)
    settled = log[int(4.0 / dt):, 1]
    assert abs(settled.mean() - 0.4) < 0.05


def test_tracks_an_arc():
    log, dt = run(0.3, 0.3, 8.0)
    v, w = log[int(4.0 / dt):].mean(axis=0)
    assert abs(v - 0.3) < 0.05 and abs(w - 0.3) < 0.05


def test_zero_command_stops_the_rover():
    m, d = rover()
    c = SkidSteerController()
    dt = m.opt.timestep
    for k in range(int(6.0 / dt)):
        v = 0.5 if k * dt < 3.0 else 0.0
        if k % 10 == 0:
            wl, wr = wheel_speeds(m, d)
            cl, cr = c.step(v, 0.0, wl, wr, dt * 10)
            d.ctrl[0] = d.ctrl[2] = cl
            d.ctrl[1] = d.ctrl[3] = cr
        mujoco.mj_step(m, d)
    assert np.hypot(d.qvel[0], d.qvel[1]) < 0.02                  # G1 threshold
