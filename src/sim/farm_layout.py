"""
Randomized realistic pomegranate farm layouts (hedgerow orchards)
=================================================================
Modelled on a real top-down orchard photo: continuous hedgerows on wide grass lanes,
straight-but-not-perfect rows, ragged row ends, trellis posts with wires, missing trees.

  row spacing   U(3.5, 5.0) m        (typical pomegranate inter-row)
  tree spacing  U(1.5, 3.0) m        (typical in-row, high density at the low end)
  per-row       small yaw (+/-0.8 deg), bow (+/-0.25 m sagitta), length 85-100 %,
                ragged start offset, 5 % missing trees, positional jitter
  posts         at both row ends and every 4-6 trees, on the row line between trees
  lanes         lane k centre between rows k-1 and k (lane 0 / n are the outer lanes);
                the robot starts at (0, 0) on lane 0, heading +x, before every row start

Layouts use their own RNG stream, so the classic grid worlds (and everything trained or
benchmarked on them) are unchanged.
"""

import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np


@dataclass
class RowSpec:
    row_idx: int
    trees: List[Tuple[float, float]]          # trunk positions along the row
    line: List[Tuple[float, float]]           # polyline through the row (for drip pipe / wires)
    posts: List[Tuple[float, float]]


@dataclass
class FarmLayout:
    seed: int
    row_spacing_m: float
    tree_spacing_m: float
    rows: List[RowSpec] = field(default_factory=list)
    lanes_y: List[float] = field(default_factory=list)
    x_range: Tuple[float, float] = (0.0, 0.0)
    canopy_spread: float = 1.0                # canopy x/y scale so neighbouring canopies merge into a hedge
    canopy_height: float = 1.8                # taller hedge wall (~0.3-1.2 m), trunk base still visible

    @property
    def n_trees(self) -> int:
        return sum(len(r.trees) for r in self.rows)


def random_farm_layout(seed: int, n_rows: int, row_length_m: Optional[float] = None,
                       row_spacing_m: Optional[float] = None, tree_spacing_m: Optional[float] = None,
                       missing_prob: float = 0.05) -> FarmLayout:
    rng = np.random.default_rng(seed * 7919 + 17)
    rs = float(row_spacing_m or rng.uniform(3.5, 5.0))
    ts = float(tree_spacing_m or rng.uniform(1.5, 3.0))
    base_len = float(row_length_m or rng.uniform(30.0, 55.0))
    lay = FarmLayout(seed=seed, row_spacing_m=round(rs, 3), tree_spacing_m=round(ts, 3),
                     lanes_y=[round(k * rs, 3) for k in range(n_rows + 1)],
                     # canopies ~10 % wider than the gap between trunks -> continuous hedge
                     canopy_spread=round(max(1.0, 0.55 * ts / 0.34), 3))
    x_min, x_max = 1e9, -1e9
    for r in range(n_rows):
        y_c = (r + 0.5) * rs + rng.uniform(-0.10, 0.10)
        length = base_len * rng.uniform(0.85, 1.0)
        x0 = 2.0 + rng.uniform(0.0, 2.0 * ts)                       # ragged row starts
        yaw = math.radians(rng.uniform(-0.8, 0.8))
        bow = rng.uniform(-0.25, 0.25)
        x_mid = x0 + length / 2.0

        def row_y(x):
            u = (x - x_mid) / (length / 2.0)
            return y_c + math.tan(yaw) * (x - x_mid) + bow * (1.0 - u * u)

        n = max(3, int(length // ts) + 1)
        trees, posts = [], []
        for k in range(n):
            x = x0 + k * ts + rng.normal(0.0, 0.06)
            if rng.random() < missing_prob and 0 < k < n - 1:
                continue
            trees.append((round(x, 4), round(row_y(x) + rng.normal(0.0, 0.04), 4)))
        for x in (x0 - ts / 2.0, x0 + (n - 1) * ts + ts / 2.0):     # end posts
            posts.append((round(x, 4), round(row_y(x), 4)))
        k = int(rng.integers(4, 7))
        while k < n - 1:                                           # line posts between trees
            x = x0 + (k + 0.5) * ts
            posts.append((round(x, 4), round(row_y(x), 4)))
            k += int(rng.integers(4, 7))
        posts.sort()
        xs = np.linspace(x0 - ts / 2.0, x0 + (n - 1) * ts + ts / 2.0, 12)
        lay.rows.append(RowSpec(row_idx=r, trees=trees, posts=posts,
                                line=[(round(float(x), 3), round(row_y(float(x)), 3)) for x in xs]))
        x_min, x_max = min(x_min, x0 - ts), max(x_max, x0 + n * ts)
    lay.x_range = (round(x_min, 2), round(x_max, 2))
    return lay
