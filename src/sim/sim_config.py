"""
Simulation Configuration Loader
===============================
Centralized config for MuJoCo orchard simulations. Simulation runs use the simulation-only
vision weights (models/sim_yolo/); the real-field model (models/phase4_v2/) is kept separate.
Required weights must exist (runners fail loudly otherwise).
"""

from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Optional

DEFAULT_SIM_WEIGHTS_PATH = "models/sim_yolo/best_sim_seg.pt"


@dataclass
class SimConfig:
    weights_path: str = DEFAULT_SIM_WEIGHTS_PATH
    require_yolo: bool = True
    require_llm: bool = True
    slm_model: str = "pomegranate-dslm:1.5b-q8_0"  # pomegranate DSLM v2 (Q8_0 GGUF); base models refused
    confidence_threshold: float = 0.70
    nms_conf: float = 0.22
    dose_ml: float = 80.0
    pump_flow_rate_ml_per_sec: float = 250.0
    dedup_radius_m: float = 0.60
    world_seed: int = 42
    n_rows: int = 1
    trees_per_row: int = 8
    row_spacing_m: float = 4.5
    tree_spacing_m: float = 3.0
    memory_db_path: str = "output/crop_memory.db"
    memory_json_dir: str = "output/crop_records"

def load_sim_config(config_path: Optional[str] = None) -> SimConfig:
    """Load SimConfig from JSON file (or ORCHARD_SIM_CONFIG env var), or defaults."""
    cfg = SimConfig()
    path_str = config_path or os.environ.get("ORCHARD_SIM_CONFIG")
    if path_str:
        p = Path(path_str)
        if not p.exists():
            raise FileNotFoundError(f"Simulation config file not found: {p}")
        raw = json.loads(p.read_text(encoding="utf-8"))
        for k, v in raw.items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)
    return cfg
