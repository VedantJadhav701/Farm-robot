"""
arm_core against the MuJoCo arm:
  * nozzle from encoders + chassis pose (FK) == MuJoCo's tool_tip site, incl. a tilted chassis
  * closed loop in MuJoCo (base fixed beside a tree) converges below the 5 cm G2 limit
"""

import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

from orchard_arm.arm_core import ArmCore


def _repo() -> Path:
    env = os.environ.get("ORCHARD_REPO")
    if env:
        return Path(env)
    for p in Path(__file__).resolve().parents:
        if (p / "src" / "control" / "kinematics.py").exists():
            return p
    pytest.skip("ORCHARD_REPO not set")


REPO = _repo()
sys.path.insert(0, str(REPO))
JOINTS = ("joint_1_yaw", "joint_2_shoulder", "joint_3_elbow",
          "joint_4_forearm_roll", "joint_5_wrist_pitch", "joint_6_wrist_roll")


def _world():
    mujoco = pytest.importorskip("mujoco")
    from src.sim.orchard_world_gen import generate_orchard_xml
    xml = os.path.join(tempfile.mkdtemp(), "w.xml")
    info = generate_orchard_xml(xml, seed=301, n_rows=1, trees_per_row=5)
    m = mujoco.MjModel.from_xml_path(xml)
    d = mujoco.MjData(m)
    qadr = [int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)]) for n in JOINTS]
    dadr = [int(m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)]) for n in JOINTS]
    tip = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "tool_tip")
    return mujoco, info, m, d, qadr, dadr, tip


def _core():
    from src.control.kinematics import ArmKinematics
    return ArmCore(ArmKinematics())


def test_fk_matches_mujoco_tool_tip():
    mujoco, _, m, d, qadr, _, tip = _world()
    core = _core()
    rng = np.random.default_rng(3)
    worst = 0.0
    for _ in range(40):
        d.qpos[0:3] = rng.uniform([-2, -2, 0.1], [8, 2, 0.3])
        ax = rng.normal(size=3)
        ax /= np.linalg.norm(ax)
        ang = rng.uniform(-0.15, 0.15)                     # small roll/pitch + yaw
        yaw = rng.uniform(-np.pi, np.pi)
        q_tilt = np.r_[np.cos(ang / 2), np.sin(ang / 2) * ax]
        q_yaw = np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
        quat = np.zeros(4)
        mujoco.mju_mulQuat(quat, q_yaw, q_tilt)
        d.qpos[3:7] = quat
        q = rng.uniform([-1.5, -1.0, -1.0, 0.0, -1.0, 0.0], [1.5, 1.2, 1.8, 0.0, 1.0, 0.0])   # rolls held at 0
        d.qpos[qadr] = q
        mujoco.mj_forward(m, d)
        est = core.nozzle_world(d.qpos[0:3], d.qpos[3:7], q)
        worst = max(worst, float(np.linalg.norm(est - d.site_xpos[tip])))
    assert worst < 0.003, f"FK vs MuJoCo tool_tip worst error {worst * 100:.2f} cm"


def test_closed_loop_reaches_pour_ring():
    mujoco, info, m, d, qadr, dadr, tip = _world()
    core = _core()
    tree = sorted([o for o in info["objects"] if o.kind == "pomegranate_tree"], key=lambda o: o.trunk_base_m[0])[1]
    d.qpos[0] = tree.trunk_base_m[0]                       # rover stopped beside the tree
    mujoco.mj_forward(m, d)
    core.q_cmd = d.ctrl[4:10].copy()
    core.command_pour(tree.trunk_base_m, t=0.0)
    dt, t, err = 1.0 / 30.0, 0.0, None
    for _ in range(int(4.0 / dt)):
        q_meas = d.qpos[qadr].copy()
        q_cmd, err = core.step(t, d.qpos[0:3].copy(), d.qpos[3:7].copy(), q_meas)
        d.ctrl[4:10] = q_cmd
        d.ctrl[0:4] = 0.0
        for _ in range(int(round(dt / m.opt.timestep))):
            d.qfrc_applied[dadr] = d.qfrc_bias[dadr]
            mujoco.mj_step(m, d)
        t += dt
    true_err = float(np.linalg.norm(core.target - d.site_xpos[tip]) * 100.0)
    assert err is not None and err <= 5.0, f"measured nozzle error {err:.2f} cm"
    assert true_err <= 5.0, f"true nozzle error {true_err:.2f} cm"
    assert abs(err - true_err) < 1.0, (err, true_err)


def test_roll_joint_off_zero_means_unmeasured():
    core = _core()
    core.command_pour((2.0, 0.85, 0.0), t=0.0)
    q = core.home_q.copy()
    q[3] = 0.2                                             # forearm roll not where FK assumes
    _, err = core.step(0.1, (2.0, 0.0, 0.17), (1.0, 0.0, 0.0, 0.0), q)
    assert err is None


def test_stow_returns_home():
    core = _core()
    core.q_cmd = np.array([1.0, 0.5, -0.3, 0.0, -0.4, 0.0])
    core.mode = "POUR"
    core.command_stow(t=0.0)
    q, err = core.step(1.3, (0, 0, 0.17), (1, 0, 0, 0), core.q_cmd)
    assert err is None and np.allclose(q, core.home_q)
