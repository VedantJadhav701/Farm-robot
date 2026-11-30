"""
Verify that every abstention example is truly unanswerable (vLLM teacher)
=========================================================================
RAFT abstention rows remove the golden passage, but distractors can still contain the
answer; labelling those "I don't know" teaches the model to refuse answerable questions.
The teacher checks each knowledge_abstain row; rows whose context answers the question
are dropped. Files are rewritten in place; a report is written next to them.

Usage (inside the rocm/vllm container):
  python3 verify_unanswerable.py --model /shared-docker/models/Qwen2.5-72B-Instruct \
      --files dslm/train.jsonl dslm/eval_abstain.jsonl
"""

import argparse
import json
import re
from pathlib import Path

CHECK = (
    "Decide whether the numbered context passages contain enough information to answer the question "
    "(fully or with the key fact). Be strict: related but different information does not count.\n"
    'Return ONLY JSON: {"answerable": bool, "passage": int | null, "reason": str}'
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--files", nargs="+", required=True)
    args = ap.parse_args()
    from vllm import LLM, SamplingParams

    llm = LLM(model=args.model, dtype="bfloat16", max_model_len=6144, gpu_memory_utilization=0.92)
    tok = llm.get_tokenizer()
    report = {}
    for path in map(Path, args.files):
        rows = [json.loads(l) for l in open(path, encoding="utf-8")]
        idx = [i for i, r in enumerate(rows) if r.get("category") == "knowledge_abstain"]
        prompts = [tok.apply_chat_template(
            [{"role": "system", "content": CHECK}, {"role": "user", "content": rows[i]["messages"][1]["content"]}],
            tokenize=False, add_generation_prompt=True) for i in idx]
        outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=150))
        drop = set()
        for i, o in zip(idx, outs):
            m = re.search(r"\{.*\}", o.outputs[0].text, re.S)
            try:
                j = json.loads(m.group(0)) if m else {}
            except json.JSONDecodeError:
                j = {}
            if j.get("answerable") is not False:  # unclear verdicts are dropped too (fail safe)
                drop.add(i)
        kept = [r for i, r in enumerate(rows) if i not in drop]
        with open(path, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in kept)
        report[path.name] = {"abstain_rows": len(idx), "dropped_answerable_or_unclear": len(drop),
                             "kept_abstain": len(idx) - len(drop), "total_rows_after": len(kept)}
        print(path.name, report[path.name], flush=True)
    Path(args.files[0]).with_name("unanswerable_report.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
