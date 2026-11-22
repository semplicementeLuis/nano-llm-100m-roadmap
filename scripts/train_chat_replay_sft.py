"""
Chat + Math/Logic Replay SFT (~20-25 min su RTX 3060 Ti, 0 CUs):
Ripristina la conversazione inglese naturale (HuggingFaceTB/smoltalk: everyday-conversations + smol-magpie-ultra)
mantenendo le capacita' di matematica e logica (60% sft_train.parquet) su RecurrentMobileLLM (85.48M).
"""
import math
import os
import random
import time

import torch
from datasets import concatenate_datasets, load_dataset
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from recurrent_mobilellm import RecurrentMobileLLM

INIT_CKPT = os.environ.get("INIT_CKPT", "./ckpts/recurrent_85m_cycle2_adaptive")
SHARD_PATH = os.environ.get("SHARD_PATH", "./data_shards/sft_train.parquet")
OUT_DIR = os.environ.get("OUT_DIR", "./ckpts/nano_85m_chat_math")
MAX_STEPS = int(os.environ.get("MAX_STEPS", "600"))
MAX_LEN = 1024
BATCH_SIZE = 4
GRAD_ACCUM = 4


def keep_clean_msgs(row):
    msgs = row.get("messages") or []
    return len(msgs) >= 2 and msgs[-1].get("role") == "assistant" and bool(msgs[-1].get("content"))


def build_example(row, tok, max_len):
    msgs = [{"role": m["role"], "content": str(m["content"])} for m in row["messages"]]
    full_txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
    prompt_txt = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
    full_ids = tok(full_txt, add_special_tokens=False, truncation=True, max_length=max_len)["input_ids"]
    prompt_ids = tok(prompt_txt, add_special_tokens=False, truncation=True, max_length=max_len)["input_ids"]
    cut = min(len(prompt_ids), len(full_ids))
    labels = [-100] * cut + full_ids[cut:]
    return {"input_ids": full_ids, "labels": labels}


def make_collate(pad_id):
    def collate(batch):
        max_l = ((max(len(x["input_ids"]) for x in batch) + 7) // 8) * 8
        input_ids = torch.full((len(batch), max_l), pad_id, dtype=torch.long)
        attention_mask = torch.zeros((len(batch), max_l), dtype=torch.long)
        labels = torch.full((len(batch), max_l), -100, dtype=torch.long)
        for i, x in enumerate(batch):
            l = len(x["input_ids"])
            input_ids[i, :l] = torch.tensor(x["input_ids"], dtype=torch.long)
            attention_mask[i, :l] = 1
            labels[i, :l] = torch.tensor(x["labels"], dtype=torch.long)
        return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}
    return collate


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    random.seed(42)
    torch.manual_seed(42)

    tok = AutoTokenizer.from_pretrained(INIT_CKPT)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = RecurrentMobileLLM.from_pretrained_recurrent(INIT_CKPT, dtype=torch.bfloat16, device="cuda")
    model.base_model.gradient_checkpointing_enable()
    for p in model.parameters():
        p.requires_grad = True
    for p in model.halting_head.parameters():
        p.requires_grad = False

    # 1. Conversazioni quotidiane + Q&A generale inglese (HuggingFaceTB/smoltalk)
    ev = load_dataset("HuggingFaceTB/smoltalk", "everyday-conversations", split="train").filter(keep_clean_msgs)
    ev = ev.remove_columns([c for c in ev.column_names if c != "messages"])
    # Upsample 2x everyday-conversations per saluti e dialoghi brevi super naturali
    mg = load_dataset("HuggingFaceTB/smoltalk", "smol-magpie-ultra", split="train[:12000]").filter(keep_clean_msgs)
    mg = mg.remove_columns([c for c in mg.column_names if c != "messages"])

    # 2. Replay matematica/logica (60%)
    math_ds = load_dataset("parquet", data_files=SHARD_PATH, split="train").shuffle(seed=77).select(range(24000))
    math_ds = math_ds.remove_columns([c for c in math_ds.column_names if c != "messages"])

    merged = concatenate_datasets([ev, ev, mg, math_ds]).shuffle(seed=42)
    print(f"Dataset Chat+Math Replay: {len(merged):,} esempi (everyday={len(ev)*2:,}, magpie={len(mg):,}, math/logic={len(math_ds):,})")

    tok_ds = merged.map(lambda r: build_example(r, tok, MAX_LEN), remove_columns=merged.column_names, num_proc=8)
    tok_ds = tok_ds.filter(lambda r: any(x != -100 for x in r["labels"]), num_proc=8)

    loader = DataLoader(tok_ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=make_collate(tok.pad_token_id), num_workers=4, pin_memory=True, drop_last=True)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=3e-5,
        weight_decay=0.01,
        betas=(0.9, 0.95),
    )
    warmup = max(1, int(0.08 * MAX_STEPS))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: (s + 1) / warmup if s < warmup else 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(1, MAX_STEPS - warmup))),
    )

    model.train()
    it = iter(loader)
    t0 = time.perf_counter()
    k_choices = [1, 2, 4]

    for step in range(1, MAX_STEPS + 1):
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(GRAD_ACCUM):
            try:
                batch = next(it)
            except StopIteration:
                it = iter(loader)
                batch = next(it)
            k = random.choice(k_choices)
            out = model(
                input_ids=batch["input_ids"].to("cuda", non_blocking=True),
                attention_mask=batch["attention_mask"].to("cuda", non_blocking=True),
                labels=batch["labels"].to("cuda", non_blocking=True),
                num_loops=k,
                truncated_bptt_steps=2,
            )
            (out["loss"] / GRAD_ACCUM).backward()
            step_loss += out["loss"].item() / GRAD_ACCUM

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if step % 25 == 0 or step == 1:
            eta_m = ((time.perf_counter() - t0) / step) * (MAX_STEPS - step) / 60.0
            print(f"[Chat+Math Replay {step:3d}/{MAX_STEPS}] loss={step_loss:.4f} | ETA={eta_m:.1f}m")

    model.save_recurrent(OUT_DIR, tokenizer=tok)
    print(f"Salvato modello bilanciato in {OUT_DIR}")

    # Test immediato post-replay
    model.eval()
    for q in ["Hi there!", "Who are you?", "What is 15 * 12?", "Solve step by step: If 3x + 7 = 22, find x."]:
        p = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
        inp = tok(p, return_tensors="pt").to("cuda")
        out, _ = model.generate_recurrent(
            inp["input_ids"], inp["attention_mask"], max_new_tokens=128, num_loops=2,
            do_sample=False, eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id, use_cache=True,
        )
        ans = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
        print(f"\nQ: {q}\nA (K=2): {ans}")


if __name__ == "__main__":
    main()
