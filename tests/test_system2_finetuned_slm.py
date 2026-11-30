"""
System 2 Fine-Tuned SLM Contract Tests
======================================
  1. require_llm refuses any Ollama model that is not the pomegranate fine-tune.
  2. Runtime decision prompt matches the decision_v2 training schema exactly
     (6-key vision JSON, "N times today", explicit diseases/pests, 3-key field JSON).
  3. Unparseable / truncated / non-boolean SLM output fails closed (never authorizes).
  4. Ollama calls go through /api/chat with system + user roles and a 320-token budget.
"""

import json
from datetime import datetime, timedelta, timezone

import pytest

from src.api.llm_brain import FINETUNED_SLM_MODEL, SLM_MAX_NEW_TOKENS, LLMBrainSupervisor, OperatorIntent
from src.brain import PomegranateKnowledgeBase
from src.brain.decision_maker import EnhancedDecisionMaker, SYSTEM_PROMPT_V2
from src.memory import CropRecord, GrowthStage
from src.perception.pomegranate_detector import CropDetectionResult, DetectedObject


def _vision(conf=0.92, fruits=3):
    dets = [DetectedObject(class_id=0, class_name="trunk_base", confidence=0.9,
                           bbox_xyxy=(0, 0, 10, 10), bbox_center=(5, 5), area_px=100)]
    dets += [DetectedObject(class_id=1, class_name="pomegranate_fruit", confidence=0.8,
                            bbox_xyxy=(0, 0, 10, 10), bbox_center=(5, 5), area_px=100) for _ in range(fruits)]
    return CropDetectionResult(
        is_pomegranate=True, confidence=conf, species_name="Pomegranate (Punica granatum)",
        trunk_base_pixel=(320, 380), target_3d_offset_m=(0.0, 0.85, 0.08),
        canopy_bounding_box=(0, 0, 10, 10), soil_contact_point=(320, 400), all_detections=dets,
    )


def _crop(last_dosed_at=None):
    return CropRecord(crop_id="F01-R03-C0007", field_id="F01", row_id="R03",
                      growth_stage=GrowthStage.FRUITING, health_score=0.92,
                      fruit_count_estimate=3, last_dosed_at=last_dosed_at, total_doses_count=2)


def _brain_with_reply(monkeypatch, reply):
    monkeypatch.setattr(LLMBrainSupervisor, "_check_ollama", lambda self: True)
    monkeypatch.setattr(LLMBrainSupervisor, "_ollama_has_model", lambda self: True)
    brain = LLMBrainSupervisor(backend="ollama", require_llm=True)
    monkeypatch.setattr(brain, "_query_slm", lambda _s, _u: reply)
    return brain


def _intent():
    return OperatorIntent(command_text="Pour 80 mL at the 12.5 cm root ring of every verified tree.",
                          dose_volume_ml=80.0, min_confidence=0.80)


def test_require_llm_refuses_non_finetuned_model(monkeypatch):
    monkeypatch.setattr(LLMBrainSupervisor, "_check_ollama", lambda self: True)
    monkeypatch.setattr(LLMBrainSupervisor, "_ollama_has_model", lambda self: True)
    monkeypatch.setattr(LLMBrainSupervisor, "_init_hf", lambda self, _p: False)
    with pytest.raises(RuntimeError, match="not the pomegranate fine-tune"):
        LLMBrainSupervisor(backend="ollama", ollama_model="qwen2.5:3b", require_llm=True)
    assert LLMBrainSupervisor(backend="ollama", require_llm=True).ollama_model == FINETUNED_SLM_MODEL


def test_require_llm_refuses_unregistered_finetune(monkeypatch):
    monkeypatch.setattr(LLMBrainSupervisor, "_check_ollama", lambda self: True)
    monkeypatch.setattr(LLMBrainSupervisor, "_ollama_has_model", lambda self: False)
    with pytest.raises(RuntimeError, match="not registered in Ollama"):
        LLMBrainSupervisor(backend="ollama", require_llm=True)


def test_runtime_prompt_matches_training_schema(monkeypatch):
    dm = EnhancedDecisionMaker(brain=_brain_with_reply(monkeypatch, None),
                               knowledge=PomegranateKnowledgeBase(kb_path="data/knowledge/pomegranate_kb.json"))
    lines = dm.build_slm_prompt(_intent(), _vision(), _crop(), {"dosed": 12, "total_crops": 100}).split("\n")
    assert [ln.split(":", 1)[0] for ln in lines] == ["Intent", "Vision", "Agronomy", "Field"]
    assert set(json.loads(lines[1].split(": ", 1)[1])) == {
        "is_pomegranate", "confidence", "species", "weeds_at_base", "num_fruits", "num_flowers"}
    assert json.loads(lines[3].split(": ", 1)[1]) == {"field_id": "F01", "row_id": "R03", "completed": 12}
    agro = lines[2]
    assert "Previously dosed 0 times today." in agro and "Diseases: none." in agro and "Pests: none." in agro

    # Dosed earlier today -> "1 times today"; dosed last week -> "0 times today"
    today = dm.build_slm_prompt(_intent(), _vision(), _crop(datetime.now(timezone.utc).isoformat()), {})
    week = dm.build_slm_prompt(_intent(), _vision(),
                               _crop((datetime.now(timezone.utc) - timedelta(days=7)).isoformat()), {})
    assert "Previously dosed 1 times today." in today
    assert "Previously dosed 0 times today." in week


@pytest.mark.parametrize("reply", [
    None,
    "",
    '{"authorized": true, "reasoning": "AUTHORIZED: F01-R03-C0007 verified pomeg',  # truncated
    '{"reasoning": "looks fine"}',                                                 # no decision key
    '{"authorized": "yes", "reasoning": "x"}',                                     # non-boolean
])
def test_unreadable_slm_output_fails_closed(monkeypatch, reply):
    dm = EnhancedDecisionMaker(brain=_brain_with_reply(monkeypatch, reply),
                               knowledge=PomegranateKnowledgeBase(kb_path="data/knowledge/pomegranate_kb.json"))
    auth = dm.evaluate(_intent(), _vision(), crop_record=_crop(), field_context={}, frame_id=1)
    assert auth.authorized is False
    assert "SLM_INVALID_OUTPUT" in auth.decision_reasoning


def test_valid_slm_approval_authorizes(monkeypatch):
    reply = json.dumps({"authorized": True, "reasoning": "AUTHORIZED", "recommended_dose_ml": 80.0,
                        "growth_stage_assessed": "fruiting", "fertilizer_type": "NPK", "skip_reason": None,
                        "advisory_notes": []})
    dm = EnhancedDecisionMaker(brain=_brain_with_reply(monkeypatch, reply),
                               knowledge=PomegranateKnowledgeBase(kb_path="data/knowledge/pomegranate_kb.json"))
    assert dm.evaluate(_intent(), _vision(), crop_record=_crop(), field_context={}, frame_id=1).authorized is True


def test_ollama_uses_chat_api_with_roles(monkeypatch):
    monkeypatch.setattr(LLMBrainSupervisor, "_check_ollama", lambda self: True)
    monkeypatch.setattr(LLMBrainSupervisor, "_ollama_has_model", lambda self: True)
    brain = LLMBrainSupervisor(backend="ollama", require_llm=True)
    seen = {}

    class _Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps({"message": {"content": '{"authorized": false}'}}).encode()

    def fake_urlopen(req, timeout=None):
        seen["url"] = req.full_url
        seen["body"] = json.loads(req.data.decode())
        return _Resp()

    import urllib.request
    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    assert brain._query_slm(SYSTEM_PROMPT_V2, "Intent: {}") == '{"authorized": false}'
    assert seen["url"].endswith("/api/chat")
    assert [m["role"] for m in seen["body"]["messages"]] == ["system", "user"]
    assert seen["body"]["model"] == FINETUNED_SLM_MODEL
    assert seen["body"]["options"]["num_predict"] == SLM_MAX_NEW_TOKENS >= 256
