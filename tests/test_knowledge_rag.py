"""
Farmer Q&A (RAG + DSLM) contract tests
======================================
  1. BM25 retrieves the relevant sourced passage first.
  2. The runtime prompt is byte-identical to the DSLM training format (shared module).
  3. Citations [n] map back to the retrieved passages' source metadata; out-of-range
     citations are ignored; abstentions are flagged.
"""

import json

from src.brain.knowledge_rag import ABSTAIN, DSLM_SYSTEM, PomegranateKnowledgeRAG, user_prompt

PASSAGES = [
    {"pid": "nrcp#1", "source_id": "nrcp", "publisher": "ICAR-NRCP", "year": 2018, "title": "FAQ", "url": "https://a",
     "priority": 1, "text": "Bacterial blight is managed by pruning infected twigs and spraying Bordeaux mixture."},
    {"pid": "ucipm#1", "source_id": "ucipm", "publisher": "UC ANR (UC IPM)", "year": 2018, "title": "PMG", "url": "https://b",
     "priority": 1, "text": "Leaffooted bug feeding wounds let pathogens enter the fruit."},
    {"pid": "mdpi#1", "source_id": "mdpi", "publisher": "MDPI", "year": 2025, "title": "Irrigation", "url": "https://c",
     "priority": 3, "text": "Deficit irrigation at 75% ETc reduced water use with small yield loss."},
]


class _StubBrain:
    def __init__(self, reply):
        self.reply, self.seen = reply, None

    def query_text(self, system, user):
        self.seen = (system, user)
        return self.reply


def _rag(tmp_path):
    p = tmp_path / "passages.jsonl"
    p.write_text("\n".join(json.dumps(x) for x in PASSAGES), encoding="utf-8")
    return PomegranateKnowledgeRAG(corpus_path=str(p), k=3)


def test_retrieval_ranks_relevant_passage_first(tmp_path):
    rag = _rag(tmp_path)
    assert rag.retrieve("How do I manage bacterial blight?")[0]["pid"] == "nrcp#1"
    assert rag.retrieve("deficit irrigation water use")[0]["pid"] == "mdpi#1"


def test_prompt_matches_training_format_and_citations_map_to_sources(tmp_path):
    rag = _rag(tmp_path)
    q = "How do I manage bacterial blight?"
    brain = _StubBrain("Prune infected twigs and spray Bordeaux mixture [1] [9] (Source: ICAR-NRCP, 2018)")
    r = rag.ask(q, brain)
    system, user = brain.seen
    assert system == DSLM_SYSTEM
    assert user == user_prompt(rag.retrieve(q), q)
    assert user.startswith("Context:\n[1] (ICAR-NRCP, 2018) Bacterial blight")
    assert [c["n"] for c in r["citations"]] == [1]  # [9] is out of range and ignored
    assert r["citations"][0]["publisher"] == "ICAR-NRCP" and r["citations"][0]["url"] == "https://a"
    assert r["abstained"] is False


def test_abstention_is_flagged(tmp_path):
    r = _rag(tmp_path).ask("What is today's pomegranate price in Solapur APMC?", _StubBrain(ABSTAIN))
    assert r["abstained"] is True and r["citations"] == []
