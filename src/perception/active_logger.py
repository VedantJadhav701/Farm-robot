"""
Self-Evolving Field Active-Learning Logger (Edge System 1 -> Post-Shift VLM Audit).

Implements the edge capture stage of the arXiv-backed VLM-PL / Per-Object Co-Teaching
data flywheel (arXiv:2403.05346, arXiv:2511.09955):
  - Never saves redundant frames.
  - Captures only:
      1. 'uncertain': 0.35 <= confidence < confidence_threshold (hard/occluded fruit)
      2. 'mismatch':  pomegranate detected but trunk_base missing (structural gap)
      3. 'audit':     periodic random audit sample (catches silent false negatives)
  - Enforces a strict disk budget (max_disk_mb) for Jetson/Pi edge storage safety.
"""

import json
import random
import time
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
import numpy as np


class FieldActiveLearningLogger:
    """Bounded edge logger for uncertain, mismatched, and audit orchard frames."""

    def __init__(
        self,
        log_dir: str = "output/field_active_log",
        uncertain_low: float = 0.35,
        uncertain_high: float = 0.68,
        audit_rate: float = 0.02,
        max_disk_mb: float = 500.0,
        seed: int = 42,
    ):
        self.log_dir = Path(log_dir)
        self.uncertain_low = uncertain_low
        self.uncertain_high = uncertain_high
        self.audit_rate = audit_rate
        self.max_bytes = int(max_disk_mb * 1024 * 1024)
        self._rng = random.Random(seed)
        for bucket in ("uncertain", "mismatch", "audit"):
            (self.log_dir / bucket).mkdir(parents=True, exist_ok=True)

    def _current_bytes(self) -> int:
        return sum(p.stat().st_size for p in self.log_dir.rglob("*") if p.is_file())

    def classify_trigger(self, result: Any) -> Optional[str]:
        """Decide whether a CropDetectionResult should be logged and into which bucket."""
        conf = float(getattr(result, "confidence", 0.0))
        all_dets = getattr(result, "all_detections", []) or []
        has_fruit = any(d.class_name == "pomegranate_fruit" for d in all_dets)
        has_trunk = any(d.class_name == "trunk_base" for d in all_dets)

        if self.uncertain_low <= conf < self.uncertain_high:
            return "uncertain"
        if has_fruit and not has_trunk:
            return "mismatch"
        if self.audit_rate > 0.0 and self._rng.random() < self.audit_rate:
            return "audit"
        return None

    def maybe_log(
        self,
        image_bgr: np.ndarray,
        result: Any,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Optional[Path]:
        """Log image + JSON sidecar if triggered and within disk budget."""
        bucket = self.classify_trigger(result)
        if bucket is None:
            return None
        if self._current_bytes() >= self.max_bytes:
            return None

        ts = int(time.time() * 1000)
        stem = f"{bucket}_{ts}_{self._rng.randint(1000, 9999)}"
        img_path = self.log_dir / bucket / f"{stem}.jpg"
        meta_path = self.log_dir / bucket / f"{stem}.json"

        cv2.imwrite(str(img_path), image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        payload = {
            "timestamp_ms": ts,
            "trigger": bucket,
            "is_pomegranate": bool(getattr(result, "is_pomegranate", False)),
            "confidence": float(getattr(result, "confidence", 0.0)),
            "trunk_base_pixel": list(getattr(result, "trunk_base_pixel", (0, 0))),
            "detections": [
                {
                    "class_name": d.class_name,
                    "confidence": round(float(d.confidence), 4),
                    "bbox_xyxy": list(d.bbox_xyxy),
                }
                for d in (getattr(result, "all_detections", []) or [])
            ],
            "extra": metadata or {},
        }
        meta_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return img_path
