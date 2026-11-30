"""
Full fine-tune of a small Qwen2.5 Instruct model into the pomegranate DSLM (MI300X)
==================================================================================
- Full-parameter bf16 fine-tune (0.5B / 1.5B fit easily on one MI300X).
- Assistant-only loss: prompt tokens (system + context + question) are masked out.
- Examples longer than --max-length are dropped, never truncated (a truncated
  RAG context or decision JSON would teach the wrong target).
- Early stopping on eval loss over held-in dev questions; saves the best model.

Usage (inside the slm container):
  python3 train_dslm.py --model /shared-docker/models/Qwen2.5-0.5B-Instruct \
      --train dslm/train.jsonl --dev dslm/eval_known_sources.jsonl --out runs/dslm_0.5b
"""

import argparse
import json
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import (AutoModelForCausalLM, AutoTokenizer, DataCollatorForSeq2Seq,
                          EarlyStoppingCallback, Trainer, TrainingArguments)


def encode(example, tok, max_length):
    msgs = example["messages"]
    prompt = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
    full = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    ids = tok(full, add_special_tokens=False)["input_ids"]
    keep = len(ids) <= max_length and ids[: len(p_ids)] == p_ids
    return {"input_ids": ids, "attention_mask": [1] * len(ids),
            "labels": [-100] * len(p_ids) + ids[len(p_ids):], "keep": keep}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--dev", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=1.5e-5)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--max-length", type=int, default=2048)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None or tok.pad_token_id == tok.eos_token_id:
        tok.pad_token = "<|endoftext|>"
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16)
    model.config.use_cache = False

    def prep(path):
        raw = load_dataset("json", data_files=path, split="train")
        ds = raw.map(lambda ex: encode(ex, tok, args.max_length), remove_columns=raw.column_names)
        n0 = len(ds)
        ds = ds.filter(lambda ex: ex["keep"]).remove_columns(["keep"])
        print(f"{path}: kept {len(ds)}/{n0} (dropped {n0 - len(ds)} over {args.max_length} tokens or template mismatch)")
        return ds

    train_ds, dev_ds = prep(args.train), prep(args.dev)
    targs = TrainingArguments(
        output_dir=str(out / "checkpoints"), num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum, learning_rate=args.lr, weight_decay=0.05,
        lr_scheduler_type="cosine", warmup_steps=30, max_grad_norm=1.0, bf16=True,
        logging_steps=20, eval_strategy="steps", eval_steps=100, save_strategy="steps", save_steps=100,
        save_total_limit=2, load_best_model_at_end=True, metric_for_best_model="eval_loss",
        greater_is_better=False, report_to="none", dataloader_num_workers=4,
        gradient_checkpointing=True, seed=42,
    )
    trainer = Trainer(
        model=model, args=targs, train_dataset=train_ds, eval_dataset=dev_ds,
        data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
    )
    res = trainer.train()
    best = out / "best"
    trainer.save_model(str(best))
    tok.save_pretrained(str(best))
    metrics = {"train": res.metrics, "eval": trainer.evaluate(), "best_checkpoint": trainer.state.best_model_checkpoint,
               "n_train": len(train_ds), "n_dev": len(dev_ds), "args": vars(args)}
    (out / "train_metrics.json").write_text(json.dumps(metrics, indent=2, default=str), encoding="utf-8")
    print(json.dumps(metrics, indent=2, default=str))


if __name__ == "__main__":
    main()
