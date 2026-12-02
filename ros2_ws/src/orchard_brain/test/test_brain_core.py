"""
System 2 node logic: fail-closed behaviour (no model needed) and real DSLM decisions
(skipped when the pomegranate DSLM is not reachable through Ollama).
"""

import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

import pytest

from orchard_brain.brain_core import BrainCore, Evidence, evidence_to_vision


def _repo() -> Path:
    env = os.environ.get("ORCHARD_REPO")
    if env:
        return Path(env)
    for p in Path(__file__).resolve().parents:
        if (p / "src" / "brain" / "decision_maker.py").exists():
            return p
    pytest.skip("ORCHARD_REPO not set")


REPO = _repo()
sys.path.insert(0, str(REPO))
MODEL = "pomegranate-dslm:1.5b-q8_0"
DEAD_URL = "http://127.0.0.1:9/api/generate"          # nothing listens on port 9

GOOD = Evidence(trunk_xyz=(1.8, 0.85, 0.0), trunk_confidence=0.93, base_visible=True,
                fruit_count=4, fruit_confidence=0.91, species_confidence=0.92)


def _ollama_url():
    """Env override, then localhost, then the Windows host as seen from WSL2."""
    cands = [os.environ.get("ORCHARD_OLLAMA_URL", "")] + ["http://localhost:11434/api/generate"]
    try:
        gw = subprocess.run(["ip", "route"], capture_output=True, text=True, timeout=2).stdout.split()
        if "via" in gw:
            cands.append(f"http://{gw[gw.index('via') + 1]}:11434/api/generate")
    except Exception:
        pass
    for url in filter(None, cands):
        try:
            with urllib.request.urlopen(url.replace("/api/generate", "/api/tags"), timeout=3) as r:
                if MODEL in json.loads(r.read())["models"].__repr__():
                    return url
        except Exception:
            continue
    return None


def test_vision_schema_from_evidence():
    v = evidence_to_vision(GOOD, "Pomegranate (Punica granatum)")
    j = json.loads(v.to_system2_decision_json())
    assert j["is_pomegranate"] is True and j["num_fruits"] == 4 and j["confidence"] == 0.92
    no_fruit = evidence_to_vision(Evidence((0, 0, 0), 0.9, True, 0, 0.0, 0.0), "x")
    assert no_fruit.is_pomegranate is False and no_fruit.confidence == 0.0


@pytest.mark.parametrize("ev", [
    Evidence((0, 0, 0), 0.93, True, 0, 0.0, 0.0),        # trunk without fruit
    Evidence((0, 0, 0), 0.0, False, 3, 0.9, 0.9),        # fruit without trunk
])
def test_missing_evidence_rejected_without_asking_model(ev):
    d = BrainCore(str(REPO), DEAD_URL, MODEL).decide("F01-R01-C0001", "R01", ev, 80.0)
    assert d.approved is False and d.dose_ml == 0.0


def test_model_unreachable_fails_closed():
    d = BrainCore(str(REPO), DEAD_URL, MODEL).decide("F01-R01-C0001", "R01", GOOD, 80.0)
    assert d.approved is False and "SLM_UNAVAILABLE" in d.reason


def test_base_model_refused():
    url = _ollama_url() or DEAD_URL
    d = BrainCore(str(REPO), url, "qwen2.5:1.5b").decide("F01-R01-C0001", "R01", GOOD, 80.0)
    assert d.approved is False


def test_no_crop_id_rejected():
    assert BrainCore(str(REPO), DEAD_URL, MODEL).decide("", "R01", GOOD, 80.0).approved is False


@pytest.fixture(scope="module")
def live():
    url = _ollama_url()
    if url is None:
        pytest.skip("pomegranate DSLM not reachable through Ollama")
    return BrainCore(str(REPO), url, MODEL)


def test_dslm_approves_verified_tree(live):
    d = live.decide("F01-R01-C0001", "R01", GOOD, 80.0)
    assert d.approved is True, d.reason
    assert d.dose_ml == 80.0


def test_dslm_low_confidence_rejected(live):
    low = Evidence((1.8, 0.85, 0.0), 0.75, True, 2, 0.72, 0.62)
    d = live.decide("F01-R01-C0002", "R01", low, 80.0)
    assert d.approved is False
