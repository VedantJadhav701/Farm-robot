"""
Realistic farm layout tests
===========================
  1. Spacing stays in the requested pomegranate ranges across many seeds; layouts are
     deterministic per seed and differ between seeds.
  2. Geometry: lanes sit between rows, rows start after the robot start point, posts lie
     on the row line, trees are ordered along each row.
  3. The MuJoCo world builds, contains trees/posts/wires, keeps the robot clear of objects,
     and classic grid worlds are unaffected by the layout code path.
"""

import mujoco
import numpy as np

from src.sim.farm_layout import random_farm_layout
from src.sim.orchard_world_gen import generate_orchard_xml


def test_spacing_ranges_and_determinism():
    for seed in range(40):
        lay = random_farm_layout(seed, 4)
        assert 3.5 <= lay.row_spacing_m <= 5.0
        assert 1.5 <= lay.tree_spacing_m <= 3.0
        assert lay.canopy_spread >= 1.0
    a, b, c = random_farm_layout(5, 3), random_farm_layout(5, 3), random_farm_layout(6, 3)
    assert a.rows[0].trees == b.rows[0].trees
    assert a.rows[0].trees != c.rows[0].trees


def test_geometry_lanes_rows_posts():
    lay = random_farm_layout(3, 5, row_length_m=30.0)
    assert len(lay.rows) == 5 and len(lay.lanes_y) == 6 and lay.lanes_y[0] == 0.0
    for r in lay.rows:
        xs = [t[0] for t in r.trees]
        assert xs == sorted(xs) and min(xs) > 1.0                       # rows start ahead of the start point
        ys = [t[1] for t in r.trees]
        lo, hi = lay.lanes_y[r.row_idx], lay.lanes_y[r.row_idx + 1]
        assert all(lo + 0.8 < y < hi - 0.8 for y in ys)                 # trees well clear of both lane centres
        line_x, line_y = zip(*r.line)
        for px, py in r.posts:
            assert abs(py - np.interp(px, line_x, line_y)) < 1e-3       # posts on the row line
        assert len(r.posts) >= 2


def test_world_builds_with_trellis_and_robot_clear(tmp_path):
    lay = random_farm_layout(9, 3, row_length_m=15.0)
    info = generate_orchard_xml(str(tmp_path / "farm.xml"), seed=9, layout=lay, ground="grass",
                                map_znear=0.01, map_zfar=8.0)
    kinds = [o.kind for o in info["objects"]]
    assert kinds.count("pomegranate_tree") == lay.n_trees
    assert kinds.count("trellis_post") == sum(len(r.posts) for r in lay.rows)
    m = mujoco.MjModel.from_xml_path(str(tmp_path / "farm.xml"))
    d = mujoco.MjData(m)
    for _ in range(300):
        mujoco.mj_step(m, d)
    assert abs(d.qpos[0]) < 0.05 and abs(d.qpos[1]) < 0.05              # rover settles at the start marker
    assert m.vis.map.zfar == 8.0
    xml = (tmp_path / "farm.xml").read_text()
    assert 'material="mat_wire"' in xml and 'builtin="flat"' in xml


def test_grid_world_has_no_layout_artifacts(tmp_path):
    generate_orchard_xml(str(tmp_path / "grid.xml"), seed=42, n_rows=1, trees_per_row=4)
    xml = (tmp_path / "grid.xml").read_text()
    assert "mat_post" not in xml and "mat_wire" not in xml and 'zfar="2.0"' in xml and 'builtin="checker"' in xml
