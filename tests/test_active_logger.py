import json
from pathlib import Path
import numpy as np

from src.perception.active_logger import FieldActiveLearningLogger
from src.perception.pomegranate_detector import CropDetectionResult, DetectedObject


def _dummy_result(conf: float, classes: list[str]) -> CropDetectionResult:
    dets = [
        DetectedObject(
            class_id=i,
            class_name=c,
            confidence=conf,
            bbox_xyxy=(10, 10, 50, 50),
            bbox_center=(30, 30),
            area_px=1600,
        )
        for i, c in enumerate(classes)
    ]
    return CropDetectionResult(
        is_pomegranate=conf >= 0.68,
        confidence=conf,
        species_name="Punica granatum" if conf >= 0.68 else "Unverified",
        trunk_base_pixel=(30, 50),
        target_3d_offset_m=(0.0, 1.0, 0.0),
        canopy_bounding_box=(10, 10, 40, 40),
        soil_contact_point=(30, 50),
        all_detections=dets,
    )


def test_active_logger_triggers_and_disk_cap(tmp_path: Path):
    logger = FieldActiveLearningLogger(log_dir=str(tmp_path), audit_rate=0.0, max_disk_mb=1.0)
    img = np.zeros((120, 160, 3), dtype=np.uint8)

    # 1. Uncertain confidence -> logged to 'uncertain'
    p1 = logger.maybe_log(img, _dummy_result(0.52, ["pomegranate_fruit"]))
    assert p1 is not None and p1.parent.name == "uncertain"
    meta = json.loads(p1.with_suffix(".json").read_text(encoding="utf-8"))
    assert meta["trigger"] == "uncertain"

    # 2. High-conf fruit without trunk_base -> logged to 'mismatch'
    p2 = logger.maybe_log(img, _dummy_result(0.90, ["pomegranate_fruit"]))
    assert p2 is not None and p2.parent.name == "mismatch"

    # 3. High-conf fruit + trunk_base -> NOT logged (redundant confident frame)
    p3 = logger.maybe_log(img, _dummy_result(0.90, ["pomegranate_fruit", "trunk_base"]))
    assert p3 is None
