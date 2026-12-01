"""
Farm map data model and multi-farm registry
===========================================
A FarmMap is what the survey run produces and every later mission trusts:
  - farm identity (farm_id, name) and a local map frame anchored at the start marker,
    optionally geo-referenced by a GNSS origin (for "which farm am I in?"),
  - trees with fused coordinates, uncertainty, observation count and fruit evidence,
  - rows (ordered tree lists + fitted line), field boundary, headland lanes,
  - a version number; every rebuild or farmer edit writes a new version.

Maps are stored per farm under output/farms/<farm_id>/map_v<N>.json (+ GeoJSON).
Built only from the robot's own perception and odometry — never from simulator truth.
"""

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

FARMS_DIR = Path("output/farms")


@dataclass
class MappedTree:
    tree_id: str                     # e.g. "farm1-R03-T12"
    xy: Tuple[float, float]          # map frame, metres
    z: float
    sigma_m: float                   # 1-sigma position uncertainty of the fused estimate
    n_obs: int                       # number of fused trunk sightings
    fruit_evidence: bool             # pomegranate fruit linked in 3D at least once
    row_id: Optional[str] = None
    status: str = "mapped"           # mapped | unconfirmed (trunk only) | farmer_added | farmer_removed


@dataclass
class MappedRow:
    row_id: str
    tree_ids: List[str]              # ordered along the row direction
    p0: Tuple[float, float]          # fitted row line endpoints (map frame)
    p1: Tuple[float, float]
    lane_side: float                 # +1: drive with the row on the robot's left when going p0->p1


@dataclass
class FarmMap:
    farm_id: str
    name: str
    version: int = 1
    created_at: float = field(default_factory=time.time)
    frame: str = "local: origin = survey start marker, x = initial heading"
    gnss_origin: Optional[Tuple[float, float]] = None     # (lat, lon) of the start marker, if known
    localization_mode: str = "odometry"
    trees: List[MappedTree] = field(default_factory=list)
    rows: List[MappedRow] = field(default_factory=list)
    boundary: List[Tuple[float, float]] = field(default_factory=list)   # polygon, map frame
    survey_path: List[Tuple[float, float]] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    def tree(self, tree_id: str) -> Optional[MappedTree]:
        return next((t for t in self.trees if t.tree_id == tree_id), None)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "FarmMap":
        d = dict(d)
        d["trees"] = [MappedTree(**t) for t in d.get("trees", [])]
        d["rows"] = [MappedRow(**r) for r in d.get("rows", [])]
        return cls(**d)

    def to_geojson(self) -> Dict[str, Any]:
        feats = [{
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": list(t.xy)},
            "properties": {"tree_id": t.tree_id, "row_id": t.row_id, "status": t.status,
                           "sigma_m": t.sigma_m, "n_obs": t.n_obs, "fruit_evidence": t.fruit_evidence},
        } for t in self.trees]
        feats += [{
            "type": "Feature",
            "geometry": {"type": "LineString", "coordinates": [list(r.p0), list(r.p1)]},
            "properties": {"row_id": r.row_id, "n_trees": len(r.tree_ids)},
        } for r in self.rows]
        if self.boundary:
            feats.append({"type": "Feature",
                          "geometry": {"type": "Polygon", "coordinates": [[list(p) for p in self.boundary + self.boundary[:1]]]},
                          "properties": {"kind": "field_boundary"}})
        return {"type": "FeatureCollection", "properties": {"farm_id": self.farm_id, "version": self.version,
                                                            "frame": self.frame}, "features": feats}


class FarmRegistry:
    """Per-farm, versioned map storage. One directory per farm."""

    def __init__(self, root: Path = FARMS_DIR):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def farms(self) -> List[str]:
        return sorted(p.name for p in self.root.iterdir() if p.is_dir())

    def _versions(self, farm_id: str) -> List[int]:
        d = self.root / farm_id
        return sorted(int(p.stem.split("_v")[1]) for p in d.glob("map_v*.json")) if d.exists() else []

    def save(self, fmap: FarmMap) -> Path:
        d = self.root / fmap.farm_id
        d.mkdir(parents=True, exist_ok=True)
        versions = self._versions(fmap.farm_id)
        fmap.version = (versions[-1] + 1) if versions else 1
        path = d / f"map_v{fmap.version}.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(fmap.to_dict(), indent=2), encoding="utf-8")
        tmp.replace(path)  # atomic publish
        (d / f"map_v{fmap.version}.geojson").write_text(json.dumps(fmap.to_geojson(), indent=2), encoding="utf-8")
        return path

    def load(self, farm_id: str, version: Optional[int] = None) -> Optional[FarmMap]:
        versions = self._versions(farm_id)
        if not versions:
            return None
        v = version if version is not None else versions[-1]
        return FarmMap.from_dict(json.loads((self.root / farm_id / f"map_v{v}.json").read_text(encoding="utf-8")))

    def recognize(self, gnss_latlon: Optional[Tuple[float, float]], radius_m: float = 300.0) -> Optional[str]:
        """Which known farm is the robot in? Uses plain (non-RTK) GNSS against each farm's origin."""
        if gnss_latlon is None:
            return None
        import math
        best, best_d = None, radius_m
        for fid in self.farms():
            m = self.load(fid)
            if m is None or m.gnss_origin is None:
                continue
            dlat = math.radians(gnss_latlon[0] - m.gnss_origin[0])
            dlon = math.radians(gnss_latlon[1] - m.gnss_origin[1]) * math.cos(math.radians(m.gnss_origin[0]))
            d = 6371000.0 * math.hypot(dlat, dlon)
            if d < best_d:
                best, best_d = fid, d
        return best
