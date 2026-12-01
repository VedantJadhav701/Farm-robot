"""
Survey-and-map core tests (no MuJoCo)
=====================================
  1. Map builder: noisy synthetic orchard (3 rows x 8, one missing tree) -> 3 ordered rows,
     ordered trees, stable IDs, correct lane side, boundary enclosing everything.
  2. Trunk-only landmarks are "unconfirmed" (never silently dosed); off-row ones are kept
     for farmer review.
  3. Registry: versioned save/load per farm, GNSS farm recognition.
  4. Localization: odometry drifts; RTK keeps the estimate within centimetres.
  5. SurveyMapper fuses repeated sightings of the same trunk into one landmark.
"""

import math

import numpy as np

from src.mapping import FarmRegistry, PoseEstimator, SurveyMapper, TreeLandmark, build_farm_map


def _landmarks(rng, missing=(1, 4), noise=0.05, with_fruit=True):
    lms, lid = [], 0
    for r in range(3):
        for t in range(8):
            if (r, t) == missing:
                continue
            gx, gy = 1.8 + 3.0 * t, 0.85 + 4.5 * r
            lm = TreeLandmark(lid=lid, fruit_obs=1 if with_fruit else 0)
            lm.obs_xy = [(gx + rng.normal(0, noise), gy + rng.normal(0, noise)) for _ in range(6)]
            lm.obs_z = [0.09] * 6
            lms.append(lm)
            lid += 1
    return lms


def _path(rows=3):
    return [(x, 0.85 + 4.5 * r - 0.85) for r in range(rows) for x in np.linspace(-2, 26, 60)]


def test_builder_rows_ids_lane_side_and_boundary():
    fmap = build_farm_map("farm1", "test", _landmarks(np.random.default_rng(0)), _path(), "rtk")
    assert len(fmap.rows) == 3
    assert [r.row_id for r in fmap.rows] == ["R01", "R02", "R03"]
    assert [len(r.tree_ids) for r in fmap.rows] == [8, 7, 8]          # R02 has the missing tree
    ys = [np.mean([fmap.tree(t).xy[1] for t in r.tree_ids]) for r in fmap.rows]
    assert ys == sorted(ys)
    r1 = [fmap.tree(t).xy[0] for t in fmap.rows[0].tree_ids]
    assert r1 == sorted(r1) and fmap.rows[0].tree_ids[0] == "farm1-R01-T01"
    assert all(r.lane_side == 1.0 for r in fmap.rows)                   # lane on the -y side: row on robot's left
    bx, by = zip(*fmap.boundary)
    assert min(bx) < 0 and max(bx) > 23 and min(by) < 0 and max(by) > 9.85


def test_trunk_only_trees_are_unconfirmed_and_offrow_kept_for_review():
    lms = _landmarks(np.random.default_rng(1), with_fruit=False)
    stray = TreeLandmark(lid=999, fruit_obs=1)
    stray.obs_xy, stray.obs_z = [(12.0, 2.9)] * 5, [0.09] * 5
    fmap = build_farm_map("farm1", "test", lms + [stray], _path(), "odometry")
    assert all(t.status == "unconfirmed" for t in fmap.trees if t.row_id)
    off = [t for t in fmap.trees if t.row_id is None]
    assert len(off) == 1 and off[0].status == "unconfirmed" and fmap.notes


def test_registry_versions_and_farm_recognition(tmp_path):
    reg = FarmRegistry(tmp_path)
    fmap = build_farm_map("farm1", "A", _landmarks(np.random.default_rng(2)), _path(), "rtk")
    fmap.gnss_origin = (17.6599, 75.9064)                               # Solapur
    reg.save(fmap)
    fmap2 = reg.load("farm1")
    reg.save(fmap2)
    assert reg.load("farm1").version == 2 and reg.load("farm1", version=1).version == 1
    other = build_farm_map("farm2", "B", _landmarks(np.random.default_rng(3)), _path(), "gps")
    other.gnss_origin = (20.0110, 73.7900)                              # Nashik
    reg.save(other)
    assert reg.farms() == ["farm1", "farm2"]
    assert reg.recognize((17.6600, 75.9066)) == "farm1"
    assert reg.recognize((20.0112, 73.7902)) == "farm2"
    assert reg.recognize((18.5, 73.8)) is None                          # unknown farm -> survey needed


def test_odometry_drifts_but_rtk_stays_centimetre_level():
    def run(mode):
        e = PoseEstimator(mode=mode, seed=7)
        x = y = 0.0
        for k in range(6000):                                           # 200 s at 30 Hz, 0.5 m/s straight
            x += 0.5 / 30
            e.predict(0.5, 0.0, 1 / 30)
            e.gnss_update(k / 30, x, y)
        return math.hypot(e.x - x, e.y - y)
    assert run("odometry") > 1.0
    assert run("rtk") < 0.1


def test_mapper_fuses_repeated_sightings():
    m, e = SurveyMapper(), PoseEstimator(mode="rtk", seed=0)
    for f in range(10):
        m.add_frame(f, e, [(2.0 + 0.01 * (f % 3), 0.85, 0.09, 0.9, True)], [(2.1, 0.9, 0.7)])
    assert len(m.landmarks) == 1 and len(m.landmarks[0].obs_xy) == 10 and m.landmarks[0].fruit_obs == 10


def test_hedgerow_fruit_goes_to_nearest_tree_many_to_one():
    """Several fruits per frame, hanging ~1.3 m out in a wide canopy, all confirm their own tree."""
    m, e = SurveyMapper(), PoseEstimator(mode="rtk", seed=0)
    trunks = [(2.0, 1.9, 0.09, 0.9, True), (4.6, 1.9, 0.09, 0.9, True)]       # 2.6 m apart in-row
    fruits = [(2.0 + 1.0, 1.1, 0.8), (2.0 - 0.9, 1.0, 0.9), (2.0, 0.6, 0.7)]  # all belong to tree 0
    for f in range(5):
        m.add_frame(f, e, trunks, fruits)
    near = min(m.landmarks, key=lambda lm: lm.xy[0])
    far = max(m.landmarks, key=lambda lm: lm.xy[0])
    assert near.fruit_obs == 15 and far.fruit_obs == 0
    m.add_frame(5, e, [], [(9.0, 1.9, 0.8)])                                   # beyond any canopy: ignored
    assert sum(lm.fruit_obs for lm in m.landmarks) == 15
