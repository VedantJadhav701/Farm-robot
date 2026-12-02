"""
brain_core — System 2 dose decision from tree evidence (no ROS imports, unit-testable).

Wraps the SAME decision pipeline the monolithic simulation uses
(src/brain/decision_maker.EnhancedDecisionMaker -> pomegranate DSLM via Ollama), so a tree
gets the same answer through ROS 2 as in the simulation.

Fail-closed rules:
  * any exception, an unreachable / wrong model, or an unreadable reply -> approved = False
  * an approval is accepted only if it came through the fine-tuned DSLM (backend "ollama")
  * no trunk or no fruit evidence -> rejected before the model is asked
"""

import logging
from dataclasses import dataclass
from datetime import datetime
from typing import Optional

log = logging.getLogger(__name__)

COMMAND_TEXT = "Pour {dose:.0f} mL at the 12.5 cm root ring of every verified tree."


@dataclass
class Evidence:
    """Fields of orchard_interfaces/TreeEvidence the decision uses."""
    trunk_xyz: tuple
    trunk_confidence: float
    base_visible: bool
    fruit_count: int
    fruit_confidence: float
    species_confidence: float


@dataclass
class Decision:
    approved: bool
    dose_ml: float
    confidence: float
    reason: str
    model: str


def evidence_to_vision(ev: Evidence, species_label: str):
    """System 1 evidence -> the CropDetectionResult System 2 was trained on."""
    from src.perception.pomegranate_detector import CropDetectionResult, DetectedObject

    has_trunk = ev.trunk_confidence > 0.0
    is_pom = has_trunk and ev.fruit_count > 0
    dets = [DetectedObject(class_id=3, class_name="trunk_base", confidence=ev.trunk_confidence,
                           bbox_xyxy=(0, 0, 0, 0), bbox_center=(0, 0), area_px=0)] if has_trunk else []
    # One entry per distinct fruit so the prompt's num_fruits matches what was seen
    dets += [DetectedObject(class_id=0, class_name="pomegranate_fruit", confidence=ev.fruit_confidence,
                            bbox_xyxy=(0, 0, 0, 0), bbox_center=(0, 0), area_px=0)
             for _ in range(ev.fruit_count)]
    return CropDetectionResult(
        is_pomegranate=is_pom,
        confidence=ev.species_confidence if is_pom else 0.0,
        species_name=species_label if is_pom else "Unverified",
        trunk_base_pixel=(0, 0),
        target_3d_offset_m=tuple(float(v) for v in ev.trunk_xyz),
        canopy_bounding_box=(0, 0, 0, 0),
        soil_contact_point=(0, 0),
        all_detections=dets,
        detection_backend="ros2_perception_node",
    )


class BrainCore:
    def __init__(self, repo_root: str, ollama_url: str, model: str, dose_ml: float = 80.0,
                 flow_ml_s: float = 250.0, memory_store=None):
        self.root = repo_root
        self.ollama_url = ollama_url
        self.model = model
        self.default_dose = dose_ml
        self.flow = flow_ml_s
        self.memory = memory_store          # optional CropMemoryStore (memory_node owns it later)
        self._dm = None

    def _decision_maker(self):
        """Created lazily and retried on every request, so a brain that starts before Ollama
        recovers by itself; until then every request is refused."""
        if self._dm is None:
            from src.api.llm_brain import LLMBrainSupervisor
            from src.brain import PomegranateKnowledgeBase
            from src.brain.decision_maker import EnhancedDecisionMaker
            brain = LLMBrainSupervisor(pump_flow_rate_ml_per_sec=self.flow, backend="ollama",
                                       ollama_model=self.model, ollama_url=self.ollama_url,
                                       require_llm=True)
            kb = PomegranateKnowledgeBase(kb_path=f"{self.root}/data/knowledge/pomegranate_kb.json")
            self._dm = EnhancedDecisionMaker(brain=brain, knowledge=kb)
        return self._dm

    def _crop_record(self, crop_id: str, row_id: str, ev: Evidence, kb):
        from src.memory import CropRecord, CropStatus, GrowthStage
        rec = self.memory.get(crop_id) if self.memory is not None else None
        if rec is None:
            field_id = crop_id.split("-")[0] if "-" in crop_id else "F01"
            rec = CropRecord(crop_id=crop_id, row_id=row_id, field_id=field_id,
                             position_m=tuple(ev.trunk_xyz), trunk_base_m=tuple(ev.trunk_xyz),
                             best_confidence=ev.species_confidence, avg_confidence=ev.species_confidence)
        rec.fruit_count_estimate = int(ev.fruit_count)
        rec.status = CropStatus.INSPECTING
        stage = kb.assess_growth_stage(fruit_count=rec.fruit_count_estimate,
                                       flower_count=rec.flower_count_estimate,
                                       canopy_density=rec.canopy_density, month=datetime.now().month)
        try:
            rec.growth_stage = GrowthStage(stage)
        except ValueError:
            rec.growth_stage = GrowthStage.FRUITING
        return rec

    def decide(self, crop_id: str, row_id: str, ev: Evidence, dose_ml: Optional[float] = None,
               trees_completed: int = 0) -> Decision:
        dose = float(dose_ml) if dose_ml and dose_ml > 0 else self.default_dose
        try:
            if not crop_id:
                return Decision(False, 0.0, 0.0, "REJECTED: no crop_id", self.model)
            if ev.trunk_confidence <= 0.0 or ev.fruit_count <= 0:
                return Decision(False, 0.0, ev.species_confidence,
                                "REJECTED: needs both trunk-base and pomegranate-fruit evidence", self.model)
            from src.api.llm_brain import OperatorIntent
            dm = self._decision_maker()
            vision = evidence_to_vision(ev, "Pomegranate (Punica granatum)")
            rec = self._crop_record(crop_id, row_id, ev, dm.knowledge)
            intent = OperatorIntent(command_text=COMMAND_TEXT.format(dose=dose), target_crop="pomegranate",
                                    dose_volume_ml=dose, min_confidence=0.80)
            auth = dm.evaluate(intent, vision, crop_record=rec, field_context={"dosed": int(trees_completed)})
            if auth.authorized and auth.slm_backend != "ollama":
                return Decision(False, 0.0, auth.confidence_score,
                                f"REJECTED: approval did not come from the DSLM ({auth.slm_backend})", self.model)
            return Decision(bool(auth.authorized), float(auth.dose_volume_ml) if auth.authorized else 0.0,
                            float(auth.confidence_score), auth.decision_reasoning, self.model)
        except Exception as e:                       # fail closed on anything unexpected
            self._dm = None                          # rebuild (re-check Ollama) next time
            log.warning("System 2 failed closed: %s", e)
            return Decision(False, 0.0, 0.0, f"REJECTED: SLM_UNAVAILABLE ({type(e).__name__}: {e})", self.model)
