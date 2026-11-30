"""
Grounded pomegranate Q&A generation with a large teacher (vLLM)
================================================================
For each corpus passage the teacher (Qwen2.5-72B-Instruct) writes up to 4 question/answer
pairs that a farmer, agronomist or robot operator would ask, each with a verbatim evidence
quote. Pairs are kept only if they pass mechanical grounding checks:
  - the evidence quote occurs in the passage (whitespace/case-normalized),
  - every number in the answer occurs in the passage,
  - sane lengths, no "the passage/text says" meta-language.
Output: qa_raw.jsonl (all teacher output) and qa_grounded.jsonl (kept pairs).

Usage (inside the rocm/vllm container):
  python3 gen_knowledge_qa.py --passages corpus/passages.jsonl --model /models/Qwen2.5-72B-Instruct --out qa/
"""

import argparse
import json
import re
from pathlib import Path

SYSTEM = (
    "You write training data for a pomegranate (Punica granatum) crop expert assistant used by "
    "Indian farmers, agronomists and an autonomous fertilizer-dosing robot. You are given ONE passage "
    "from a published source. Write question-answer pairs that are answerable ONLY from this passage.\n"
    "Rules:\n"
    "- 0 to 4 pairs. Return 0 pairs if the passage is references, acknowledgements, a table of contents, "
    "author lists, garbled text, or has no practical pomegranate knowledge.\n"
    "- Questions must be natural and specific (what a farmer or agronomist would actually ask), "
    "self-contained, and must not mention 'the passage', 'the text', 'the study' or 'the author'.\n"
    "- Prefer practical knowledge: varieties, propagation, planting, bahar/flowering, irrigation, nutrition, "
    "pests, diseases, pruning, harvest, post-harvest, quality, markets, health value. Skip lab-only trivia "
    "(single treatment-specific measurements) and non-pomegranate side facts.\n"
    "- Keep necessary context in the answer (conditions, location, stage) so it is not misleading.\n"
    "- Answers must be complete sentences, factually supported by the passage, and copy numbers, units, "
    "doses, product names and timings EXACTLY. Do not add facts that are not in the passage.\n"
    "- For pesticide, fungicide, antibiotic or fertilizer doses, state that it is the recommendation of the "
    "source (e.g. 'ICAR-NRCP recommends ...').\n"
    "- evidence: a verbatim quote copied from the passage (max 300 characters) that supports the answer.\n"
    'Return ONLY JSON: {"qa": [{"question": str, "answer": str, "evidence": str}]}'
)

JUDGE = (
    "You audit training data for a pomegranate crop expert assistant. Given a source passage and one "
    "question-answer pair, judge it strictly.\n"
    "faithful: every claim in the answer is supported by the passage (no added facts, numbers correct).\n"
    "complete: the answer keeps the context needed not to mislead (conditions, stage, location, dose units).\n"
    "useful: 1-5, how useful this is for someone growing or managing pomegranate (5 = core practical "
    "knowledge, 1 = irrelevant trivia).\n"
    'Return ONLY JSON: {"faithful": bool, "complete": bool, "useful": int, "reason": str}'
)

META = re.compile(r"\b(the|this) (passage|text|study|paper|document|author|authors)\b", re.I)
NUM = re.compile(r"\d+(?:[.,]\d+)?")


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def nums(s: str):
    return {n.replace(",", "") for n in NUM.findall(s)}


def check(qa: dict, passage: str):
    q, a, ev = (str(qa.get(k, "")).strip() for k in ("question", "answer", "evidence"))
    if not (12 <= len(q) <= 300 and 20 <= len(a) <= 900 and 10 <= len(ev) <= 400):
        return "length"
    if META.search(q) or META.search(a):
        return "meta_language"
    if norm(ev) not in norm(passage):
        return "evidence_not_in_passage"
    missing = nums(a) - nums(passage)
    if missing:
        return f"numbers_not_in_passage:{sorted(missing)[:3]}"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--passages", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    from vllm import LLM, SamplingParams

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    passages = [json.loads(l) for l in open(args.passages, encoding="utf-8")]
    passages = [p for p in passages if p["priority"] <= 3]
    if args.limit:
        import random
        passages = random.Random(11).sample(passages, min(args.limit, len(passages)))

    llm = LLM(model=args.model, dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=0.92)
    tok = llm.get_tokenizer()
    prompts = [
        tok.apply_chat_template(
            [{"role": "system", "content": SYSTEM},
             {"role": "user", "content": f"Source: {p['publisher']} ({p['year']}), \"{p['title']}\"\n\nPassage:\n{p['text']}"}],
            tokenize=False, add_generation_prompt=True,
        )
        for p in passages
    ]
    outs = llm.generate(prompts, SamplingParams(temperature=0.3, top_p=0.9, max_tokens=900, seed=7))

    kept, raw, reasons = [], [], {}
    for p, o in zip(passages, outs):
        text = o.outputs[0].text
        raw.append({"pid": p["pid"], "output": text})
        m = re.search(r"\{.*\}", text, re.S)
        try:
            items = json.loads(m.group(0)).get("qa", []) if m else []
        except json.JSONDecodeError:
            reasons["bad_json"] = reasons.get("bad_json", 0) + 1
            continue
        for qa in items:
            why = check(qa, p["text"])
            if why:
                key = why.split(":")[0]
                reasons[key] = reasons.get(key, 0) + 1
                continue
            kept.append({"pid": p["pid"], "source_id": p["source_id"], "publisher": p["publisher"],
                         "year": p["year"], "title": p["title"], "question": qa["question"].strip(),
                         "answer": qa["answer"].strip(), "evidence": qa["evidence"].strip()})

    # Second teacher pass: judge faithfulness / completeness / usefulness of each surviving pair
    by_pid = {p["pid"]: p for p in passages}
    judge_prompts = [
        tok.apply_chat_template(
            [{"role": "system", "content": JUDGE},
             {"role": "user", "content": f"Passage:\n{by_pid[k['pid']]['text']}\n\nQuestion: {k['question']}\nAnswer: {k['answer']}"}],
            tokenize=False, add_generation_prompt=True,
        )
        for k in kept
    ]
    verdicts = llm.generate(judge_prompts, SamplingParams(temperature=0.0, max_tokens=200)) if kept else []
    judged = []
    for k, v in zip(kept, verdicts):
        m = re.search(r"\{.*\}", v.outputs[0].text, re.S)
        try:
            j = json.loads(m.group(0)) if m else {}
        except json.JSONDecodeError:
            j = {}
        k["judge"] = j
        if j.get("faithful") is True and j.get("complete") is True and int(j.get("useful", 0)) >= 3:
            judged.append(k)
        else:
            key = ("judge_unfaithful" if j.get("faithful") is not True else
                   "judge_incomplete" if j.get("complete") is not True else "judge_low_usefulness")
            reasons[key] = reasons.get(key, 0) + 1
    kept = judged

    seen, uniq = set(), []
    for k in kept:
        key = norm(k["question"])
        if key not in seen:
            seen.add(key)
            uniq.append(k)
    with open(out / "qa_raw.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in raw)
    with open(out / "qa_grounded.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in uniq)
    stats = {"passages": len(passages), "kept_pairs": len(uniq), "rejected": reasons}
    json.dump(stats, open(out / "qa_stats.json", "w"), indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
