"""
Pomegranate Knowledge Retrieval (RAG) for the DSLM
==================================================
Single source of truth for the farmer-Q&A prompt, shared by training
(scripts/slm/build_dslm_dataset.py) and runtime (System 2 /knowledge/query):
  - DSLM_SYSTEM, ABSTAIN and the "[n] (publisher, year) text" context format,
  - a dependency-free BM25 over data/pomegranate_corpus/passages.jsonl
    (built by scripts/slm/build_corpus.py; every passage keeps its source).

The DSLM answers ONLY from the retrieved passages, cites [n], and abstains when the
passages do not contain the answer. Runs on a Raspberry Pi 5 (no embeddings needed).
"""

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

DEFAULT_CORPUS = "data/pomegranate_corpus/passages.jsonl"
K_CONTEXT = 4

DSLM_SYSTEM = (
    "You are AnarMitra, a pomegranate (Punica granatum) crop expert for farmers, agronomists and an "
    "autonomous orchard robot. Answer ONLY from the numbered context passages. Cite the passage you used "
    "like [2]. If the passages do not contain the answer, say: \"I don't have that information in my "
    "pomegranate knowledge sources.\" For pesticide, antibiotic or fertilizer doses, name the source and "
    "year and advise checking current product labels and local regulations. Only answer questions about "
    "pomegranate."
)
ABSTAIN = "I don't have that information in my pomegranate knowledge sources."


# Function words dropped from BM25: farmer phrasing ("how should I ... my orchard") otherwise
# matched testimonial passages. Recall@4 of the source passage on 2,739 grounded questions:
# formal 84.7% -> 86.6%, farmer-phrased 70.9% -> 85.2%.
STOPWORDS = frozenset("""
a an the and or but if of to in on at by for with from as is are was were be been being do does did
how what when where which who whom why should could would can will shall may might must i me my mine
we our ours you your yours he she it its they them their this that these those there here please tell
about give any some much many get got
""".split())


def tokenize(s: str) -> List[str]:
    return [t for t in re.findall(r"[a-z0-9]+", s.lower()) if t not in STOPWORDS]


class BM25:
    def __init__(self, docs: Iterable[str], k1: float = 1.5, b: float = 0.75):
        self.docs = [tokenize(d) for d in docs]
        self.k1, self.b = k1, b
        self.avg = sum(map(len, self.docs)) / max(1, len(self.docs))
        df = Counter(t for d in self.docs for t in set(d))
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.tf = [Counter(d) for d in self.docs]

    def scores(self, query: str, allowed: Optional[set] = None):
        q = tokenize(query)
        out = []
        for i, (tf, d) in enumerate(zip(self.tf, self.docs)):
            if allowed is not None and i not in allowed:
                continue
            s = 0.0
            for t in q:
                if t in tf:
                    s += self.idf[t] * tf[t] * (self.k1 + 1) / (tf[t] + self.k1 * (1 - self.b + self.b * len(d) / self.avg))
            out.append((s, i))
        out.sort(reverse=True)
        return out

    def top(self, query: str, k: int, allowed: Optional[set] = None) -> List[int]:
        return [i for _, i in self.scores(query, allowed)[:k]]


def ctx_block(passages: List[Dict[str, Any]]) -> str:
    return "\n\n".join(
        f"[{n}] ({p['publisher']}, {p['year'] or 'n.d.'}) {p['text']}" for n, p in enumerate(passages, 1)
    )


def user_prompt(passages: List[Dict[str, Any]], question: str) -> str:
    return f"Context:\n{ctx_block(passages)}\n\nQuestion: {question}"


class PomegranateKnowledgeRAG:
    """Retrieve top-k sourced passages and ask the DSLM for a cited, grounded answer."""

    def __init__(self, corpus_path: str = DEFAULT_CORPUS, k: int = K_CONTEXT):
        path = Path(corpus_path)
        if not path.exists():
            raise FileNotFoundError(
                f"Pomegranate corpus not found at {path}; build it with scripts/slm/build_corpus.py"
            )
        self.passages = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
        self.bm25 = BM25(p["text"] for p in self.passages)
        self.k = k

    def retrieve(self, question: str) -> List[Dict[str, Any]]:
        return [self.passages[i] for i in self.bm25.top(question, self.k)]

    def ask(self, question: str, brain) -> Dict[str, Any]:
        """brain: LLMBrainSupervisor (uses its fine-tuned DSLM backend)."""
        ctx = self.retrieve(question)
        answer = brain.query_text(DSLM_SYSTEM, user_prompt(ctx, question))
        cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", answer or "") if 1 <= int(n) <= len(ctx)})
        return {
            "question": question,
            "answer": (answer or "").strip() or ABSTAIN,
            "abstained": bool(answer) and ABSTAIN.lower()[:40] in answer.lower(),
            "citations": [
                {"n": n, "publisher": ctx[n - 1]["publisher"], "year": ctx[n - 1]["year"],
                 "title": ctx[n - 1]["title"], "url": ctx[n - 1]["url"], "passage_id": ctx[n - 1]["pid"],
                 # Verbatim source text so the reader can check the answer against the original wording
                 "quote": ctx[n - 1]["text"]}
                for n in cited
            ],
            "retrieved": [{"n": n, "passage_id": p["pid"], "publisher": p["publisher"], "year": p["year"]}
                          for n, p in enumerate(ctx, 1)],
        }
