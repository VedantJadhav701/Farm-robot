# Orchard Pilot — Persistent Crop Memory & Intelligent Brain Architecture

> **Phase 1 Architecture Blueprint**
> Transforms the existing 8-tree dosing loop into a **field-scale autonomous system** with persistent per-crop memory, full field mapping, an agronomic knowledge SLM, and replay-safe ID tracking.

---

## 1. The Problem with the Current Design

```mermaid
flowchart LR
    A["Camera Frame"] --> B["YOLOv8 Detect"]
    B --> C["Tracker (pixel EMA)"]
    C --> D["SLM Decision Gate"]
    D --> E["Pour / Skip"]
    E --> F["Next tree_idx++"]
    style A fill:#1e293b,stroke:#334155,color:#e2e8f0
    style F fill:#1e293b,stroke:#334155,color:#e2e8f0
```

> [!WARNING]
> **What's missing today:**
> - **No memory:** The robot has no record of individual crops. `tree_idx` is just a counter (0–7) hard-coded to 8 fixed X positions. If the rover restarts, all state is lost.
> - **No field map:** There is no concept of a field, rows, or georeferenced crop locations. The 8 trees are `self.tree_x_targets = [1.20, 3.00, ... 13.80]`, never persisted.
> - **No crop identity:** Each tree is `tree_statuses[i] = "pending" | "active" | "poured" | "skipped"`. There is no health data, fruit count, historical dosing, or growth stage.
> - **No agronomic knowledge:** System 2 (`llm_brain.py`) only decides "pour or not pour" using confidence + crop identity. It knows nothing about pomegranate agronomy — when to dose, how much per growth stage, NPK ratios, disease recognition, or seasonal timing.
> - **Re-visit risk:** If a tree is skipped (IBVS timeout), it's gone forever. There's no retry queue, no "come back later" logic.

---

## 2. Target Architecture — Five Pillars

```mermaid
flowchart TD
    subgraph PILLAR1["① VISION"]
        CAM["Camera (RGB + Depth)"]
        DET["YOLOv8 Detector<br/>Phase 3 / Phase 4"]
        DEPTH["Depth-Anything-V2<br/>or Ground-Plane Geometry"]
    end

    subgraph PILLAR2["② PERCEPTION → CROP IDENTITY"]
        TRACK["Multi-Object Tracker<br/>(DeepSORT / ByteTrack)"]
        CREG["Crop Registry<br/>Assigns persistent crop_id"]
    end

    subgraph PILLAR3["③ FIELD MAP"]
        FMAP["Field Map Store<br/>(GeoJSON + SQLite)"]
        PLAN["Mission Planner<br/>Path + Visit Queue"]
    end

    subgraph PILLAR4["④ BRAIN (SLM)"]
        KQA["Knowledge Q/A Module<br/>Pomegranate Agronomy RAG"]
        DEC["Decision Maker<br/>DosingAuthorization v2"]
    end

    subgraph PILLAR5["⑤ ACTUATION + MEMORY"]
        ACT["4-Gate Safety → Valve"]
        MEM["Crop Memory Store<br/>(JSON + SQLite)"]
        AUDIT["Audit Log"]
    end

    CAM --> DET --> TRACK
    CAM --> DEPTH --> TRACK
    TRACK --> CREG
    CREG -->|"crop_id + bbox + 3D pos"| FMAP
    CREG -->|"crop_id + detections"| DEC
    FMAP --> PLAN
    PLAN -->|"next target crop_id"| DEC
    KQA -->|"agro context"| DEC
    DEC -->|"DosingAuth v2"| ACT
    ACT -->|"outcome"| MEM
    MEM -->|"history lookup"| DEC
    ACT --> AUDIT

    style PILLAR1 fill:#0f172a,stroke:#22d3ee,color:#e2e8f0
    style PILLAR2 fill:#0f172a,stroke:#a78bfa,color:#e2e8f0
    style PILLAR3 fill:#0f172a,stroke:#22c55e,color:#e2e8f0
    style PILLAR4 fill:#0f172a,stroke:#f59e0b,color:#e2e8f0
    style PILLAR5 fill:#0f172a,stroke:#ef4444,color:#e2e8f0
```

---

## 3. Pillar ① — Vision (Camera + Detection)

**Existing:** `src/perception/pomegranate_detector.py` (YOLOv8 Phase 3)
**What changes:** Almost nothing at this layer. The detector stays the same. We add a **frame_id** and **timestamp** to every `CropDetectionResult` for temporal association.

```python
# CHANGE: Add frame metadata to CropDetectionResult
class CropDetectionResult(BaseModel):
    frame_id: int = 0                    # monotonic frame counter
    timestamp_mono: float = 0.0          # time.monotonic()
    rover_pose_m: Tuple[float, float, float, float] = (0,0,0,0)  # x, y, z, yaw
    # ... existing fields unchanged ...
```

---

## 4. Pillar ② — Persistent Crop Identity (the big new piece)

### 4.1 Why This Matters

Today: The tracker uses pixel-space EMA smoothing. When the rover moves to tree 2, tree 1 is forgotten. There is no concept of "this is the same pomegranate tree I saw 10 minutes ago."

**New:** Every physical crop gets a **permanent `crop_id`** the first time it's detected. That ID follows it through the entire pipeline — detection → decision → dosing → memory — and is never reused.

### 4.2 Data Model — `CropRecord`

```python
# NEW: src/memory/crop_registry.py

from pydantic import BaseModel, Field
from typing import Optional, List, Tuple
from enum import Enum
from datetime import datetime

class CropStatus(str, Enum):
    DISCOVERED   = "discovered"      # Seen but not yet visited
    QUEUED       = "queued"          # In the visit queue
    APPROACHING  = "approaching"     # Rover driving toward it
    INSPECTING   = "inspecting"      # IBVS + System 2 evaluating
    DOSED        = "dosed"           # Successfully dosed
    SKIPPED      = "skipped"         # Skipped (IBVS fail, low conf, etc.)
    RETRY_QUEUED = "retry_queued"    # Failed but will retry
    COMPLETED    = "completed"       # Dosed + verified, final

class CropRecord(BaseModel):
    """Persistent record for one physical crop (tree/plant) in the field."""
    crop_id: str                        # e.g. "F01-R03-C042" (field-row-crop)
    crop_type: str = "pomegranate"
    status: CropStatus = CropStatus.DISCOVERED

    # ── Spatial (world-frame) ──────────────────────
    position_m: Tuple[float, float, float]          # (x, y, z) in field frame
    trunk_base_m: Optional[Tuple[float, float, float]] = None
    canopy_radius_m: float = 0.0
    row_id: str = ""                                # e.g. "R03"
    field_id: str = ""                               # e.g. "F01"

    # ── Detection history ──────────────────────────
    first_seen_frame: int = 0
    first_seen_at: Optional[datetime] = None
    last_seen_frame: int = 0
    last_seen_at: Optional[datetime] = None
    total_detections: int = 0
    avg_confidence: float = 0.0
    best_confidence: float = 0.0
    fruit_count_estimate: int = 0

    # ── Health & agronomy ──────────────────────────
    growth_stage: str = "unknown"           # flowering / fruiting / harvest-ready
    health_score: float = 1.0               # 0.0 (dead) to 1.0 (healthy)
    disease_flags: List[str] = Field(default_factory=list)   # ["bacterial_blight"]
    weeds_at_base: bool = False
    canopy_density: str = "normal"          # sparse / normal / dense

    # ── Dosing history ─────────────────────────────
    doses_applied: List[dict] = Field(default_factory=list)
    # Each entry: {"timestamp", "dose_ml", "fertilizer_type", "outcome",
    #              "gates_passed", "ibvs_error_cm", "s2_confidence"}
    total_dose_ml: float = 0.0
    last_dosed_at: Optional[datetime] = None
    retry_count: int = 0
    max_retries: int = 2

    # ── Visual reference ───────────────────────────
    thumbnail_path: Optional[str] = None    # cropped image for future re-ID
    bbox_history: List[dict] = Field(default_factory=list)   # last N bboxes
```

### 4.3 Crop Registry — The Persistent ID Assigner

```mermaid
sequenceDiagram
    participant D as YOLOv8 Detector
    participant T as Multi-Object Tracker
    participant R as Crop Registry
    participant M as Crop Memory (JSON/SQLite)

    D->>T: DetectedObject[] + frame_id
    T->>T: Associate detections to tracks (IoU + ReID)
    T->>R: track_id + bbox + 3D position
    R->>R: Is this track near an existing crop_id?
    alt New crop (no match within 0.5m)
        R->>M: Create CropRecord(crop_id=next_id)
        R-->>T: crop_id assigned
    else Known crop (position match)
        R->>M: Update existing CropRecord
        R-->>T: existing crop_id
    end
```

**Key logic:**

```python
# NEW: src/memory/crop_registry.py

class CropRegistry:
    """Assigns and manages persistent crop IDs across the entire mission."""

    def __init__(self, field_id: str = "F01", memory_store: "CropMemoryStore" = None):
        self.field_id = field_id
        self.memory = memory_store or CropMemoryStore()
        self._next_seq = self.memory.get_max_seq() + 1
        self.MATCH_RADIUS_M = 0.50  # Same physical crop if within 50 cm

    def register_or_update(
        self, track_id: int, position_3d_m: Tuple[float, float, float],
        detections: List[DetectedObject], frame_id: int, row_id: str = ""
    ) -> CropRecord:
        """
        Called every frame for every active track.
        Returns the persistent CropRecord (new or existing).
        """
        # 1. Search existing crops by spatial proximity
        existing = self.memory.find_nearest(position_3d_m, radius_m=self.MATCH_RADIUS_M)

        if existing:
            # Update the record with latest observation
            existing.last_seen_frame = frame_id
            existing.last_seen_at = datetime.now()
            existing.total_detections += 1
            existing.position_m = self._ema_position(existing.position_m, position_3d_m)
            existing.fruit_count_estimate = sum(
                1 for d in detections if d.class_name == "pomegranate_fruit"
            )
            confs = [d.confidence for d in detections]
            if confs:
                existing.avg_confidence = (
                    existing.avg_confidence * 0.9 + max(confs) * 0.1
                )
                existing.best_confidence = max(existing.best_confidence, max(confs))
            self.memory.save(existing)
            return existing
        else:
            # Mint a new crop_id
            crop_id = f"{self.field_id}-{row_id or 'R00'}-C{self._next_seq:04d}"
            self._next_seq += 1
            record = CropRecord(
                crop_id=crop_id,
                position_m=position_3d_m,
                row_id=row_id,
                field_id=self.field_id,
                first_seen_frame=frame_id,
                first_seen_at=datetime.now(),
                last_seen_frame=frame_id,
                last_seen_at=datetime.now(),
                total_detections=1,
                fruit_count_estimate=sum(
                    1 for d in detections if d.class_name == "pomegranate_fruit"
                ),
            )
            self.memory.save(record)
            return record
```

---

## 5. Pillar ③ — Field Map

### 5.1 Data Model — `FieldMap`

```python
# NEW: src/memory/field_map.py

class FieldMap(BaseModel):
    """Complete spatial map of the orchard field."""
    field_id: str = "F01"
    field_name: str = "Main Pomegranate Orchard"

    # ── Geometry ──────────────────────────────────
    boundary_polygon_m: List[Tuple[float, float]] = []  # Field perimeter
    rows: List["RowDefinition"] = []
    total_area_m2: float = 0.0
    coordinate_system: str = "local_ENU"   # or "WGS84" with GPS

    # ── Rover coverage ────────────────────────────
    rover_path_history: List[Tuple[float, float, float]] = []  # (x, y, timestamp)
    coverage_percent: float = 0.0

class RowDefinition(BaseModel):
    row_id: str              # "R01", "R02", ...
    start_m: Tuple[float, float] = (0.0, 0.0)
    end_m: Tuple[float, float] = (0.0, 0.0)
    row_spacing_m: float = 1.8
    crop_ids: List[str] = []  # ordered list of crop_ids in this row
    direction: str = "east"   # driving direction
    status: str = "pending"   # pending / in_progress / completed
```

### 5.2 Field Map Visualisation

```
     ┌──────────────────────────────────────────────────┐
     │  FIELD F01 — Main Pomegranate Orchard            │
     │                                                   │
     │  R01  🟢──🟢──🟢──🟢──🟢──🟢──🟢──🟢  ✅ done  │
     │                                                   │
     │  R02  🟢──🟢──🟢──🟡──⬜──⬜──⬜──⬜  ▶ active  │
     │                       ↑                           │
     │                    rover                          │
     │  R03  ⬜──⬜──⬜──⬜──⬜──⬜──⬜──⬜  ⏳ queued  │
     │                                                   │
     │  R04  ⬜──⬜──⬜──⬜──⬜──⬜──⬜──⬜  ⏳ queued  │
     │                                                   │
     │  🟢 = dosed  🟡 = inspecting  ⬜ = pending       │
     │  🔴 = skipped/retry  ◉ = retry_queued            │
     └──────────────────────────────────────────────────┘
```

### 5.3 Mission Planner — Smart Visit Queue

```python
# NEW: src/control/mission_planner.py

class MissionPlanner:
    """
    Generates an ordered visit queue from the field map.
    Handles: row-by-row traversal, skip-and-retry, priority overrides.
    """

    def __init__(self, field_map: FieldMap, crop_memory: CropMemoryStore):
        self.field_map = field_map
        self.memory = crop_memory
        self.visit_queue: List[str] = []       # ordered crop_ids
        self.retry_queue: List[str] = []       # crops that need a second pass
        self.completed: Set[str] = set()

    def plan_mission(self, strategy: str = "row_sequential") -> List[str]:
        """Generate the visit order for all crops."""
        all_crops = self.memory.get_all_by_field(self.field_map.field_id)

        if strategy == "row_sequential":
            # Visit row by row, left to right, top to bottom
            for row in sorted(self.field_map.rows, key=lambda r: r.row_id):
                for crop_id in row.crop_ids:
                    record = self.memory.get(crop_id)
                    if record and record.status not in (
                        CropStatus.DOSED, CropStatus.COMPLETED
                    ):
                        self.visit_queue.append(crop_id)

        return self.visit_queue

    def get_next_target(self) -> Optional[str]:
        """Pop the next crop_id to visit (skipping already-completed)."""
        while self.visit_queue:
            crop_id = self.visit_queue.pop(0)
            record = self.memory.get(crop_id)
            if record and record.status not in (CropStatus.DOSED, CropStatus.COMPLETED):
                return crop_id
        # Check retry queue
        if self.retry_queue:
            return self.retry_queue.pop(0)
        return None  # Mission complete

    def mark_outcome(self, crop_id: str, outcome: str):
        """Record the result of visiting a crop."""
        record = self.memory.get(crop_id)
        if not record:
            return
        if outcome == "DOSED":
            record.status = CropStatus.DOSED
            self.completed.add(crop_id)
        elif outcome in ("SKIPPED", "IBVS_TIMEOUT", "LOW_CONF"):
            if record.retry_count < record.max_retries:
                record.status = CropStatus.RETRY_QUEUED
                record.retry_count += 1
                self.retry_queue.append(crop_id)
            else:
                record.status = CropStatus.SKIPPED
        self.memory.save(record)
```

---

## 6. Pillar ④ — Brain (SLM: Knowledge Q/A + Decision Maker)

### 6.1 Two-Module Brain

```mermaid
flowchart LR
    subgraph BRAIN["System 2 — Intelligent Brain"]
        direction TB
        KQA["Knowledge Q/A Module<br/><i>Pomegranate agronomy RAG</i><br/><br/>• Growth stages<br/>• NPK per stage<br/>• Disease ID<br/>• Seasonal timing<br/>• Dosing protocols"]
        DEC["Decision Maker<br/><i>Enhanced DosingAuthorization</i><br/><br/>• Crop history check<br/>• Growth-stage-aware dose<br/>• Field-level context<br/>• Safety gates<br/>• Retry logic"]
        KQA -->|"agro_context"| DEC
    end

    CROP["Crop Record<br/>(from Memory)"] --> DEC
    VIS["Vision Result<br/>(from System 1)"] --> DEC
    MAP["Field Context<br/>(from Field Map)"] --> DEC
    OP["Operator Intent"] --> DEC
    DEC --> AUTH["DosingAuthorization v2"]

    style BRAIN fill:#0f172a,stroke:#f59e0b,color:#e2e8f0
```

### 6.2 Knowledge Q/A Module — Pomegranate Agronomy RAG

```python
# NEW: src/brain/knowledge_qa.py

class PomegranateKnowledgeBase:
    """
    Domain-specific agronomic knowledge for pomegranate cultivation.
    Loaded from a structured JSON knowledge base, queryable by the SLM.
    """

    def __init__(self, kb_path: str = "data/knowledge/pomegranate_kb.json"):
        self.kb = self._load_knowledge_base(kb_path)

    def get_dosing_protocol(
        self, growth_stage: str, soil_type: str = "loamy", season: str = "monsoon"
    ) -> dict:
        """Return recommended dose, NPK ratio, frequency for this stage."""
        return self.kb["dosing_protocols"].get(growth_stage, self.kb["dosing_protocols"]["default"])

    def get_disease_advice(self, disease_name: str) -> dict:
        """Return treatment protocol for a detected disease."""
        return self.kb["diseases"].get(disease_name, {"action": "flag_for_expert"})

    def assess_growth_stage(self, fruit_count: int, flower_count: int, canopy_density: str) -> str:
        """Estimate growth stage from visual observations."""
        if flower_count > fruit_count * 2:
            return "flowering"
        elif fruit_count > 0 and canopy_density in ("normal", "dense"):
            return "fruiting"
        elif fruit_count > 20:
            return "harvest_ready"
        return "vegetative"

    def build_context_for_slm(self, crop: "CropRecord") -> str:
        """Build an agronomic context string for the SLM prompt."""
        protocol = self.get_dosing_protocol(crop.growth_stage)
        history = f"Previously dosed {len(crop.doses_applied)} times, total {crop.total_dose_ml} mL."
        return (
            f"Crop: {crop.crop_type} ({crop.crop_id}), Stage: {crop.growth_stage}. "
            f"{history} "
            f"Recommended dose: {protocol['dose_ml']} mL of {protocol['fertilizer']}. "
            f"Fruit count: {crop.fruit_count_estimate}. Health: {crop.health_score:.0%}. "
            f"Diseases: {', '.join(crop.disease_flags) or 'none'}."
        )
```

**Knowledge base structure** (`data/knowledge/pomegranate_kb.json`):

```json
{
  "crop": "pomegranate",
  "scientific_name": "Punica granatum",
  "dosing_protocols": {
    "vegetative": {
      "dose_ml": 100, "fertilizer": "NPK 19:19:19",
      "frequency_days": 15, "notes": "Promote canopy growth"
    },
    "flowering": {
      "dose_ml": 80, "fertilizer": "NPK 0:52:34 + Boron",
      "frequency_days": 10, "notes": "Promote fruit set, avoid nitrogen excess"
    },
    "fruiting": {
      "dose_ml": 120, "fertilizer": "NPK 13:0:45 + Ca",
      "frequency_days": 12, "notes": "Fruit sizing, prevent cracking"
    },
    "harvest_ready": {
      "dose_ml": 50, "fertilizer": "K₂SO₄ only",
      "frequency_days": 20, "notes": "Color development, reduce water"
    },
    "default": {
      "dose_ml": 80, "fertilizer": "NPK 19:19:19",
      "frequency_days": 15, "notes": "General maintenance"
    }
  },
  "diseases": {
    "bacterial_blight": {
      "action": "skip_dosing", "treatment": "Copper oxychloride spray",
      "severity": "high", "notes": "Oily spots on fruit, cankers on bark"
    },
    "cercospora_leaf_spot": {
      "action": "dose_with_fungicide", "treatment": "Mancozeb 75% WP",
      "severity": "medium"
    },
    "fruit_borer": {
      "action": "flag_for_expert", "treatment": "Neem oil + Bt spray",
      "severity": "high"
    }
  },
  "growth_stage_calendar": {
    "Jan-Feb": "rest_pruning",
    "Mar-Apr": "vegetative",
    "May-Jun": "flowering",
    "Jul-Sep": "fruiting",
    "Oct-Nov": "harvest_ready",
    "Dec": "post_harvest"
  }
}
```

### 6.3 Enhanced Decision Maker

```python
# ENHANCED: src/brain/decision_maker.py (replaces parts of llm_brain.py)

SYSTEM_PROMPT_V2 = (
    "You are the System 2 Agricultural Intelligence Brain of an autonomous pomegranate "
    "orchard robot. You have access to:\n"
    "1. VISION: Real-time YOLO detections from the onboard camera.\n"
    "2. CROP MEMORY: Historical data for the specific crop_id being inspected.\n"
    "3. AGRONOMY: Pomegranate-specific dosing protocols per growth stage.\n"
    "4. FIELD CONTEXT: Position in field, nearby crops, mission progress.\n\n"
    "Your decision MUST consider:\n"
    "- Has this crop already been dosed today? (prevent double-dosing)\n"
    "- Is the growth stage appropriate for this fertilizer?\n"
    "- Are there disease signs that contraindicate dosing?\n"
    "- Is the detection confidence sufficient (>= 0.80)?\n\n"
    "Return ONLY valid JSON:\n"
    '{"authorized": bool, "reasoning": str, "recommended_dose_ml": float, '
    '"growth_stage": str, "skip_reason": str | null}'
)

class EnhancedDecisionMaker:
    """
    Brain v2: Makes dosing decisions using crop history + agronomic knowledge + vision.
    """
    def evaluate(
        self,
        intent: OperatorIntent,
        vision: CropDetectionResult,
        crop_record: CropRecord,         # ← NEW: persistent memory
        agro_context: str,                # ← NEW: knowledge base context
        field_context: dict,              # ← NEW: field-level info
    ) -> DosingAuthorization:

        # Hard gate: already dosed today?
        if crop_record.last_dosed_at and crop_record.last_dosed_at.date() == date.today():
            return self._reject(f"Crop {crop_record.crop_id} already dosed today.")

        # Hard gate: disease contraindication?
        for disease in crop_record.disease_flags:
            advice = self.knowledge.get_disease_advice(disease)
            if advice.get("action") == "skip_dosing":
                return self._reject(
                    f"Crop {crop_record.crop_id} has {disease}: dosing contraindicated."
                )

        # Existing hard gates (crop identity, confidence) unchanged...
        # ... then SLM enrichment with agro_context in prompt ...
```

---

## 7. Pillar ⑤ — Persistent Memory Store

### 7.1 Storage Architecture

```mermaid
flowchart TD
    subgraph STORAGE["Persistent Storage Layer"]
        direction LR
        JSON["crop_records/<br/>F01-R01-C0001.json<br/>F01-R01-C0002.json<br/>...<br/><i>Human-readable, git-friendly</i>"]
        DB["crop_memory.db<br/>(SQLite)<br/><i>Fast queries, spatial index,<br/>field-wide aggregation</i>"]
        FMAP["field_maps/<br/>F01_map.geojson<br/><i>GIS-compatible field geometry</i>"]
    end

    JSON <-->|"sync"| DB
    DB -->|"spatial queries"| FMAP

    style STORAGE fill:#0f172a,stroke:#ef4444,color:#e2e8f0
```

### 7.2 CropMemoryStore

```python
# NEW: src/memory/crop_memory_store.py

class CropMemoryStore:
    """
    Dual-write persistent storage: SQLite (fast queries) + JSON (human-readable).
    """
    def __init__(
        self,
        db_path: str = "output/crop_memory.db",
        json_dir: str = "output/crop_records",
    ):
        self.db_path = db_path
        self.json_dir = Path(json_dir)
        self.json_dir.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS crops (
                    crop_id TEXT PRIMARY KEY,
                    crop_type TEXT NOT NULL,
                    status TEXT NOT NULL,
                    pos_x REAL, pos_y REAL, pos_z REAL,
                    row_id TEXT, field_id TEXT,
                    fruit_count INT DEFAULT 0,
                    total_dose_ml REAL DEFAULT 0.0,
                    health_score REAL DEFAULT 1.0,
                    growth_stage TEXT DEFAULT 'unknown',
                    doses_applied TEXT DEFAULT '[]',      -- JSON array
                    disease_flags TEXT DEFAULT '[]',
                    first_seen_at TEXT,
                    last_seen_at TEXT,
                    last_dosed_at TEXT,
                    retry_count INT DEFAULT 0,
                    best_confidence REAL DEFAULT 0.0,
                    data_json TEXT                        -- full CropRecord JSON
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_crops_field_row
                ON crops(field_id, row_id)
            """)

    def save(self, record: CropRecord):
        """Write to both SQLite and JSON."""
        # SQLite
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                INSERT OR REPLACE INTO crops
                (crop_id, crop_type, status, pos_x, pos_y, pos_z,
                 row_id, field_id, fruit_count, total_dose_ml,
                 health_score, growth_stage, doses_applied, disease_flags,
                 first_seen_at, last_seen_at, last_dosed_at,
                 retry_count, best_confidence, data_json)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """, (
                record.crop_id, record.crop_type, record.status.value,
                record.position_m[0], record.position_m[1], record.position_m[2],
                record.row_id, record.field_id,
                record.fruit_count_estimate, record.total_dose_ml,
                record.health_score, record.growth_stage,
                json.dumps(record.doses_applied),
                json.dumps(record.disease_flags),
                record.first_seen_at.isoformat() if record.first_seen_at else None,
                record.last_seen_at.isoformat() if record.last_seen_at else None,
                record.last_dosed_at.isoformat() if record.last_dosed_at else None,
                record.retry_count, record.best_confidence,
                record.model_dump_json(),
            ))
        # JSON file
        json_path = self.json_dir / f"{record.crop_id}.json"
        json_path.write_text(record.model_dump_json(indent=2))

    def find_nearest(
        self, pos: Tuple[float, float, float], radius_m: float = 0.5
    ) -> Optional[CropRecord]:
        """Find the nearest existing crop within radius."""
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(
                "SELECT data_json, pos_x, pos_y, pos_z FROM crops"
            ).fetchall()
        best, best_dist = None, radius_m
        for data_json, px, py, pz in rows:
            d = ((pos[0]-px)**2 + (pos[1]-py)**2 + (pos[2]-pz)**2) ** 0.5
            if d < best_dist:
                best_dist = d
                best = CropRecord.model_validate_json(data_json)
        return best

    def get_field_summary(self, field_id: str) -> dict:
        """Aggregate statistics for the entire field."""
        with sqlite3.connect(self.db_path) as conn:
            total = conn.execute(
                "SELECT COUNT(*) FROM crops WHERE field_id=?", (field_id,)
            ).fetchone()[0]
            dosed = conn.execute(
                "SELECT COUNT(*) FROM crops WHERE field_id=? AND status IN ('dosed','completed')",
                (field_id,)
            ).fetchone()[0]
            skipped = conn.execute(
                "SELECT COUNT(*) FROM crops WHERE field_id=? AND status='skipped'",
                (field_id,)
            ).fetchone()[0]
            total_ml = conn.execute(
                "SELECT COALESCE(SUM(total_dose_ml), 0) FROM crops WHERE field_id=?",
                (field_id,)
            ).fetchone()[0]
        return {
            "field_id": field_id, "total_crops": total,
            "dosed": dosed, "skipped": skipped,
            "pending": total - dosed - skipped,
            "completion_percent": round(dosed / max(1, total) * 100, 1),
            "total_fertilizer_ml": round(total_ml, 1),
        }
```

---

## 8. End-to-End Data Flow — One Tree Visit

```mermaid
sequenceDiagram
    participant R as Rover
    participant C as Camera
    participant D as YOLOv8 Detector
    participant T as Tracker
    participant REG as Crop Registry
    participant MEM as Crop Memory
    participant MP as Mission Planner
    participant KB as Knowledge Q/A
    participant BR as Decision Brain
    participant G as 4-Gate Safety
    participant V as Valve

    MP->>R: Navigate to crop_id "F01-R01-C0003"
    R->>C: Frame captured (frame_id=1042)
    C->>D: RGB frame
    D->>T: 12 detections (8 fruit, 2 trunk, 1 flower, 1 weed)
    T->>REG: track_42 at (4.82, 0.72, 0.0)
    REG->>MEM: find_nearest(4.82, 0.72, 0.0)
    MEM-->>REG: Match! crop_id="F01-R01-C0003"
    REG->>MEM: Update: total_detections++, fruit_count=8

    Note over BR: Brain assembles context
    MEM-->>BR: CropRecord (history, 0 prior doses, health=0.95)
    KB-->>BR: "Fruiting stage → 120 mL NPK 13:0:45, no diseases"
    D-->>BR: Vision result (conf=0.87, 8 fruits)

    BR->>BR: Check: not dosed today ✓, no disease ✓, conf ≥ 0.80 ✓
    BR->>G: DosingAuth(authorized=true, dose=120mL, crop_id="F01-R01-C0003")
    G->>G: Gate 1: base stopped ✓
    G->>G: Gate 2: nozzle aligned (2.1 cm) ✓
    G->>V: VALVE OPEN (480 ms)
    V-->>G: Flow sensor: 118.5 mL ✓
    G->>G: Gate 3: flow verified ✓
    G->>G: Gate 4: arm retracted ✓

    G->>MEM: Record dose: {120mL, COMPLETED, gates=4/4, ibvs=2.1cm}
    MEM->>MEM: Update crop status → DOSED, total_dose_ml += 120
    MP->>MP: mark_outcome("F01-R01-C0003", "DOSED")
    MP->>R: Next target: "F01-R01-C0004"
```

---

## 9. New Folder Structure

```
physical-ai-robotics-venture/
├── src/
│   ├── memory/                          # ← NEW PILLAR
│   │   ├── __init__.py
│   │   ├── crop_registry.py             # Persistent crop ID assignment
│   │   ├── crop_memory_store.py         # SQLite + JSON dual-write store
│   │   └── field_map.py                 # Field/row/boundary definitions
│   │
│   ├── brain/                           # ← NEW: Upgraded System 2
│   │   ├── __init__.py
│   │   ├── knowledge_qa.py             # Pomegranate agronomy RAG
│   │   └── decision_maker.py           # Enhanced decision engine
│   │
│   ├── control/
│   │   ├── mission_planner.py           # ← NEW: Smart visit queue
│   │   ├── mission_fsm.py              # ← NEW: Single state machine
│   │   ├── target_tracker.py           # (upgraded: multi-object)
│   │   ├── visual_servoing.py
│   │   ├── kinematics.py
│   │   └── fertilizer_controller.py    # (now writes to CropMemory too)
│   │
│   ├── perception/
│   │   ├── pomegranate_detector.py     # (unchanged, adds frame metadata)
│   │   └── depth_localizer.py
│   │
│   ├── api/
│   │   ├── llm_brain.py                # (delegates to brain/decision_maker.py)
│   │   ├── mission_server.py           # (new endpoints: /field-map, /crop/{id})
│   │   └── static/sim.html            # (upgraded: field map view, crop cards)
│   │
│   ├── sim/
│   │   └── live_sim_engine.py          # (uses CropRegistry + MissionPlanner)
│   │
│   └── hardware/
│       └── ros2_actuator_bridge.py
│
├── data/
│   └── knowledge/
│       └── pomegranate_kb.json          # ← NEW: Agronomy knowledge base
│
├── output/
│   ├── crop_memory.db                   # ← NEW: Persistent crop database
│   ├── crop_records/                    # ← NEW: Per-crop JSON files
│   │   ├── F01-R01-C0001.json
│   │   ├── F01-R01-C0002.json
│   │   └── ...
│   ├── field_maps/                      # ← NEW: Field geometry
│   │   └── F01_map.geojson
│   └── dosing_audit_log.db             # (existing, now linked to crop_ids)
```

---

## 10. New API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/field-map` | GET | Full field map with all rows and crop positions |
| `/field-map/summary` | GET | Aggregate stats: total crops, dosed, skipped, fertilizer used |
| `/crop/{crop_id}` | GET | Full CropRecord for one crop |
| `/crop/{crop_id}/history` | GET | Dosing history timeline for one crop |
| `/crops` | GET | List all crops with filtering (`?status=dosed&row=R01`) |
| `/mission/plan` | POST | Generate/regenerate mission visit queue |
| `/mission/progress` | GET | Current mission progress with ETA |
| `/knowledge/query` | POST | Ask the agronomy knowledge base a question |

---

## 11. WebGL Cockpit Upgrades

The existing `/sim` cockpit gains:

1. **Field Map Tab** — 2D overhead view showing all rows, all crops (colored by status), rover position, and planned path.
2. **Crop Inspector Panel** — Click any crop in the 3D view or field map → shows CropRecord card with photo, detection history, dosing history, health score, and growth stage.
3. **Mission Timeline** — Horizontal timeline showing every crop visit (green = dosed, amber = skipped, red = retry, gray = pending).
4. **Knowledge Panel** — Live agronomy context being fed to System 2 for the current crop.

---

## 12. Implementation Plan — Phased Execution

> [!IMPORTANT]
> Phase 1 builds the memory and mapping foundation. No MI300X needed. All local.

| Sprint | What | New Files | Effort | Depends On |
|--------|------|-----------|--------|------------|
| **1** | `CropRecord` + `CropMemoryStore` + `CropRegistry` | `src/memory/*.py` | 3–4 h | — |
| **2** | `FieldMap` + `MissionPlanner` + `MissionFSM` | `src/memory/field_map.py`, `src/control/mission_planner.py`, `src/control/mission_fsm.py` | 3–4 h | Sprint 1 |
| **3** | `PomegranateKnowledgeBase` + `pomegranate_kb.json` | `src/brain/knowledge_qa.py`, `data/knowledge/pomegranate_kb.json` | 2–3 h | — |
| **4** | `EnhancedDecisionMaker` (replaces inline `evaluate_dosing_decision`) | `src/brain/decision_maker.py` | 3–4 h | Sprints 1 + 3 |
| **5** | Integrate into `live_sim_engine.py` — replace `tree_idx` counter with `CropRegistry` + `MissionPlanner` | Modify existing | 4–5 h | Sprints 1–4 |
| **6** | New API endpoints + WebGL cockpit field map | `mission_server.py`, `sim.html` | 4–5 h | Sprint 5 |
| **7** | Tests + documentation | `tests/test_memory.py`, `tests/test_planner.py` | 2–3 h | Sprint 6 |

**Total estimated effort: ~22–28 hours (3–4 days of focused work)**

> [!TIP]
> **Quick win order:** Start with Sprint 1 (CropRecord + store) → Sprint 3 (knowledge base) → Sprint 5 (integrate into sim). This gives you a working demo with memory in ~10 hours.

---

## 13. What This Enables (Beyond Phase 1)

| Future Capability | How Memory Enables It |
|---|---|
| **Multi-day missions** | Robot resumes from where it stopped; never re-doses |
| **Seasonal tracking** | Same crop_id across months → growth stage history |
| **Yield prediction** | Fruit count over time per crop → harvest forecasting |
| **Disease outbreak mapping** | Spatial clustering of disease flags → alert zones |
| **Precision dosing** | Per-crop dose history → adaptive dose based on response |
| **Fleet coordination** | Multiple rovers share the CropMemoryStore → no collisions |
| **Farmer dashboard** | Per-crop and per-row analytics → mobile app |
| **Regulatory compliance** | Complete audit trail: what was dosed, where, when, how much |
