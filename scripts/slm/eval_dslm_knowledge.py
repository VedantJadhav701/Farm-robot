"""
Pomegranate DSLM knowledge evaluation (vLLM)
============================================
gen   : answer every eval question with one model (greedy), same RAG prompt as training.
judge : score all generated answers with the 72B teacher:
          correct    0/1/2 (wrong / partial / correct vs the reference answer)
          supported  every claim is supported by the given context passages (no hallucination)
          cites_ok   cited [n] equals the golden passage index (rule-based)
        Abstention set (golden passage removed): pass iff the model abstains; any other
        answer counts as a hallucination.

Usage (inside the rocm/vllm container):
  python3 eval_dslm_knowledge.py gen   --model runs/dslm_0.5b/best --tag dslm_0.5b --data dslm --out eval_k
  python3 eval_dslm_knowledge.py judge --judge-model /shared-docker/models/Qwen2.5-72B-Instruct --out eval_k
"""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

SETS = ("eval_known_sources", "eval_heldout_sources", "eval_abstain")
ABSTAIN_RE = re.compile(r"(don'?t|do not) have that information|not (in|available in) my .*sources|cannot find", re.I)
JUDGE = (
    "You grade answers from a pomegranate crop assistant. You get numbered context passages, a question, "
    "a reference answer and the assistant's answer.\n"
    "correct: 2 if the assistant's answer conveys the reference answer's key facts correctly, 1 if partially "
    "correct or missing important details, 0 if wrong or not answered.\n"
    "supported: true only if EVERY factual claim in the assistant's answer is supported by the context passages.\n"
    'Return ONLY JSON: {"correct": 0|1|2, "supported": bool, "reason": str}'
)


def golden_index(row):
    m = re.search(r"\[(\d+)\]", row["messages"][-1]["content"])
    return int(m.group(1)) if m else None


def _ollama_answers(model, rows, url="http://localhost:11434/api/chat"):
    import urllib.request
    answers = []
    for r in rows:
        body = json.dumps({"model": model, "messages": r["messages"][:-1], "stream": False,
                           "options": {"temperature": 0.0, "num_predict": 400, "num_ctx": 4096}}).encode()
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=300) as resp:
            answers.append(json.loads(resp.read())["message"]["content"].strip())
    return answers


def cmd_gen(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if not args.ollama:
        from vllm import LLM, SamplingParams
        llm = LLM(model=args.model, dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=0.35)
        tok = llm.get_tokenizer()
    for s in SETS:
        rows = [json.loads(l) for l in open(Path(args.data) / f"{s}.jsonl", encoding="utf-8")]
        if args.ollama:
            answers = _ollama_answers(args.model, rows)
        else:
            prompts = [tok.apply_chat_template(r["messages"][:-1], tokenize=False, add_generation_prompt=True) for r in rows]
            answers = [g.outputs[0].text.strip() for g in llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=400))]
        with open(out / f"{args.tag}__{s}.jsonl", "w", encoding="utf-8") as f:
            for r, a in zip(rows, answers):
                f.write(json.dumps({"set": s, "source_id": r.get("source_id"), "messages": r["messages"],
                                    "reference": r.get("reference_answer"), "golden_n": golden_index(r),
                                    "answer": a}, ensure_ascii=False) + "\n")
        print(f"{args.tag} {s}: {len(rows)} answered", flush=True)


def cmd_judge(args):
    from vllm import LLM, SamplingParams
    out = Path(args.out)
    files = sorted(f for f in out.glob("*__eval_*.jsonl") if not f.name.startswith("judged__"))
    llm = LLM(model=args.judge_model, dtype="bfloat16", max_model_len=6144, gpu_memory_utilization=0.92)
    tok = llm.get_tokenizer()
    report = defaultdict(dict)
    for fpath in files:
        tag, s = fpath.stem.split("__")
        rows = [json.loads(l) for l in open(fpath, encoding="utf-8")]
        if s == "eval_abstain":
            # Context verified unanswerable (verify_unanswerable.py): abstaining is correct; any
            # non-abstaining answer is judged for support, and unsupported ones are hallucinations.
            abst = [bool(ABSTAIN_RE.search(r["answer"])) for r in rows]
            todo = [i for i, a in enumerate(abst) if not a]
            sup_prompts = [tok.apply_chat_template(
                [{"role": "system", "content": JUDGE},
                 {"role": "user", "content": f"{rows[i]['messages'][1]['content']}\n\nReference answer: (not in context)\n\n"
                                             f"Assistant answer: {rows[i]['answer']}"}],
                tokenize=False, add_generation_prompt=True) for i in todo]
            sup_out = llm.generate(sup_prompts, SamplingParams(temperature=0.0, max_tokens=200)) if todo else []
            halluc = 0
            for i, v in zip(todo, sup_out):
                m = re.search(r"\{.*\}", v.outputs[0].text, re.S)
                try:
                    j = json.loads(m.group(0)) if m else {}
                except json.JSONDecodeError:
                    j = {}
                rows[i]["judge"] = j
                halluc += int(j.get("supported") is not True)
            n = len(rows)
            report[tag][s] = {"n": n, "abstain_rate_pct": round(100 * sum(abst) / n, 1),
                              "hallucination_rate_pct": round(100 * halluc / n, 1)}
            with open(out / f"judged__{fpath.name}", "w", encoding="utf-8") as f:
                f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
            continue
        prompts = []
        for r in rows:
            user = r["messages"][1]["content"]
            prompts.append(tok.apply_chat_template(
                [{"role": "system", "content": JUDGE},
                 {"role": "user", "content": f"{user}\n\nReference answer: {r['reference']}\n\nAssistant answer: {r['answer']}"}],
                tokenize=False, add_generation_prompt=True))
        verdicts = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=200))
        corr, sup, cites, abst_wrong = [], [], [], 0
        for r, v in zip(rows, verdicts):
            m = re.search(r"\{.*\}", v.outputs[0].text, re.S)
            try:
                j = json.loads(m.group(0)) if m else {}
            except json.JSONDecodeError:
                j = {}
            r["judge"] = j
            corr.append(int(j.get("correct", 0)) if str(j.get("correct", 0)).isdigit() else 0)
            sup.append(j.get("supported") is True)
            cited = re.findall(r"\[(\d+)\]", r["answer"])
            cites.append(bool(cited) and int(cited[0]) == r["golden_n"])
            abst_wrong += int(bool(ABSTAIN_RE.search(r["answer"])))
        n = len(rows)
        report[tag][s] = {
            "n": n,
            "accuracy_pct": round(100 * sum(c == 2 for c in corr) / n, 1),
            "accuracy_incl_partial_pct": round(100 * sum(c >= 1 for c in corr) / n, 1),
            "supported_pct": round(100 * sum(sup) / n, 1),
            "citation_correct_pct": round(100 * sum(cites) / n, 1),
            "false_abstain_pct": round(100 * abst_wrong / n, 1),
        }
        with open(out / f"judged__{fpath.name}", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    (out / "knowledge_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["gen", "judge"])
    ap.add_argument("--model")
    ap.add_argument("--tag")
    ap.add_argument("--data", default="dslm")
    ap.add_argument("--judge-model")
    ap.add_argument("--ollama", action="store_true", help="gen via local Ollama (--model is the Ollama tag)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    cmd_gen(args) if args.cmd == "gen" else cmd_judge(args)


if __name__ == "__main__":
    main()
