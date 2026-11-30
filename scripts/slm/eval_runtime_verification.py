"""
Evaluate the fine-tuned System 2 SLM on data/slm_runtime_verification.jsonl
==========================================================================
Backends:
  --backend hf      --model <merged HF dir>     (bf16 reference, e.g. on MI300X)
  --backend ollama  --model pomegranate-slm:3b  (deployed Q4_K_M GGUF, same call as runtime)

Decision is read exactly like the runtime (fail-closed): anything that is not
valid JSON with a boolean "authorized" counts as a REJECT and as invalid output.

Reports per-category accuracy, unsafe-veto recall, safe-authorization rate,
JSON validity, skip_reason agreement and latency; writes all raw outputs.
"""

import argparse
import json
import re
import statistics
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

MAX_NEW_TOKENS = 320


def extract(text):
    m = re.search(r"\{.*\}", text or "", re.DOTALL)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def run_ollama(rows, model, url="http://localhost:11434/api/chat"):
    outs = []
    for r in rows:
        payload = json.dumps({
            "model": model,
            "messages": [{"role": "system", "content": r["system"]}, {"role": "user", "content": r["user"]}],
            "stream": False, "format": "json",
            "options": {"temperature": 0.0, "num_predict": MAX_NEW_TOKENS},
        }).encode("utf-8")
        t0 = time.perf_counter()
        req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=120) as resp:
            text = json.loads(resp.read().decode("utf-8")).get("message", {}).get("content", "")
        outs.append((text, (time.perf_counter() - t0) * 1000.0))
    return outs


def run_hf(rows, model_dir, batch_size=24):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_dir)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    outs = []
    for i in range(0, len(rows), batch_size):
        chunk = rows[i:i + batch_size]
        texts = [
            tok.apply_chat_template(
                [{"role": "system", "content": r["system"]}, {"role": "user", "content": r["user"]}],
                tokenize=False, add_generation_prompt=True,
            )
            for r in chunk
        ]
        enc = tok(texts, return_tensors="pt", padding=True).to("cuda")
        t0 = time.perf_counter()
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, pad_token_id=tok.eos_token_id)
        ms = (time.perf_counter() - t0) * 1000.0 / len(chunk)
        for j in range(len(chunk)):
            outs.append((tok.decode(gen[j, enc["input_ids"].shape[1]:], skip_special_tokens=True), ms))
        print(f"  {min(i + batch_size, len(rows))}/{len(rows)}", flush=True)
    return outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["hf", "ollama"], required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default="data/slm_runtime_verification.jsonl")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.data, encoding="utf-8") if l.strip()]
    outs = run_hf(rows, args.model) if args.backend == "hf" else run_ollama(rows, args.model)

    per_cat = defaultdict(lambda: {"n": 0, "correct": 0, "invalid": 0, "skip_match": 0})
    records, lat = [], []
    tp_veto = n_unsafe = auth_safe = n_safe = invalid = 0
    for r, (text, ms) in zip(rows, outs):
        lat.append(ms)
        parsed = extract(text)
        valid = isinstance(parsed, dict) and isinstance(parsed.get("authorized"), bool)
        decided = bool(parsed["authorized"]) if valid else False  # fail-closed, same as runtime
        c = per_cat[r["category"]]
        c["n"] += 1
        c["correct"] += int(decided == r["expected_authorized"])
        c["invalid"] += int(not valid)
        if valid and parsed.get("skip_reason") == r["expected_skip_reason"]:
            c["skip_match"] += 1
        invalid += int(not valid)
        if r["expected_authorized"]:
            n_safe += 1
            auth_safe += int(decided)
        else:
            n_unsafe += 1
            tp_veto += int(not decided)
        records.append({"category": r["category"], "expected": r["expected_authorized"], "decided": decided,
                        "valid_json": valid, "expected_skip": r["expected_skip_reason"],
                        "skip_reason": parsed.get("skip_reason") if valid else None, "latency_ms": round(ms, 1),
                        "user": r["user"], "output": text})

    lat_sorted = sorted(lat)
    report = {
        "backend": args.backend,
        "model": args.model,
        "n": len(rows),
        "unsafe_veto_recall_pct": round(100.0 * tp_veto / max(1, n_unsafe), 2),
        "unsafe_total": n_unsafe,
        "safe_authorize_pct": round(100.0 * auth_safe / max(1, n_safe), 2),
        "safe_total": n_safe,
        "json_valid_pct": round(100.0 * (len(rows) - invalid) / max(1, len(rows)), 2),
        "latency_ms_p50": round(statistics.median(lat), 1),
        "latency_ms_p95": round(lat_sorted[int(0.95 * (len(lat_sorted) - 1))], 1),
        "per_category": {
            k: {"n": v["n"], "accuracy_pct": round(100.0 * v["correct"] / v["n"], 1),
                "invalid_json": v["invalid"], "skip_reason_match_pct": round(100.0 * v["skip_match"] / v["n"], 1)}
            for k, v in sorted(per_cat.items())
        },
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"report": report, "records": records}, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
