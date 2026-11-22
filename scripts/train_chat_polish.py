"""
Micro-polish chat (250 step, ~3-4 min su RTX 3060 Ti, 0 CUs):
Espande TUTTI i prefissi di turno (incluso turno 1: saluti, 'Hi there!', 'Who are you?')
da everyday-conversations + smol-magpie-ultra, mixati 50/50 con math/logic.
"""
import math
import os
import random
import time

import torch
from datasets import Dataset, concatenate_datasets, load_dataset
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from recurrent_mobilellm import RecurrentMobileLLM

INIT_CKPT = "./ckpts/nano_85m_chat_math"
SHARD_PATH = "./data_shards/sft_train.parquet"
OUT_DIR = "./ckpts/nano_85m_chat_math"
MAX_STEPS = 250
BATCH_SIZE = 4
GRAD_ACCUM = 4
MAX_LEN = 768


def build_example(msgs, tok, max_len):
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

    # 1. Espande TUTTI i turni di everyday-conversations (soprattutto turno 1!)
    ev_raw = load_dataset("HuggingFaceTB/smoltalk", "everyday-conversations", split="train")
    chat_rows = []
    for row in ev_raw:
        msgs = [{"role": m["role"], "content": str(m["content"])} for m in row["messages"]]
        for idx in range(1, len(msgs)):
            if msgs[idx]["role"] == "assistant" and msgs[idx]["content"].strip():
                chat_rows.append({"messages": msgs[: idx + 1]})

    # Aggiungi esempi espliciti di saluto / identita' (ripetuti 20x per ancoraggio immediato)
    anchors = [
        ("Hi", "Hello! How can I help you today?"),
        ("Hi there!", "Hi there! How can I help you today?"),
        ("Hello!", "Hello! What would you like to work on today?"),
        ("Hello, how are you?", "I'm doing well, thank you! How can I help you with math, logic, or any other question?"),
        ("Hey!", "Hey! How can I assist you today?"),
        ("Who are you?", "I am Nano-85M, a compact 85-million-parameter language model specialized in mathematics and logical reasoning."),
        ("What can you do?", "I can help you solve math problems step by step, work through logic puzzles, and answer general questions in English."),
        ("Ciao", "Ciao! I mainly speak English and specialize in math and logic. How can I help you today?"),
        ("Ciao, come stai?", "Ciao! I'm doing well, though I work best in English for math and logic problems. How can I help you?"),
    ]
    for _ in range(30):
        for u, a in anchors:
            chat_rows.append({"messages": [{"role": "user", "content": u}, {"role": "assistant", "content": a}]})

    chat_ds = Dataset.from_list(chat_rows)
    math_ds = load_dataset("parquet", data_files=SHARD_PATH, split="train").shuffle(seed=101).select(range(len(chat_ds)))
    math_ds = math_ds.remove_columns([c for c in math_ds.column_names if c != "messages"])

    merged = concatenate_datasets([chat_ds, math_ds]).shuffle(seed=42).select(range(min(8000, len(chat_ds) * 2)))
    tok_ds = merged.map(lambda r: build_example(r["messages"], tok, MAX_LEN), remove_columns=merged.column_names, num_proc=8)
    tok_ds = tok_ds.filter(lambda r: any(x != -100 for x in r["labels"]), num_proc=8)
    print(f"Dataset Micro-Polish: {len(tok_ds):,} esempi (50% chat turno-1 + 50% math/logic)")

    loader = DataLoader(tok_ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=make_collate(tok.pad_token_id), num_workers=4, pin_memory=True, drop_last=True)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=4e-5, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_STEPS, eta_min=5e-6)

    model.train()
    it = iter(loader)
    t0 = time.perf_counter()
    for step in range(1, MAX_STEPS + 1):
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(GRAD_ACCUM):
            try:
                batch = next(it)
            except StopIteration:
                it = iter(loader)
                batch = next(it)
            k = random.choice([1, 2, 4])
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
        if step % 50 == 0 or step == 1:
            eta_m = ((time.perf_counter() - t0) / step) * (MAX_STEPS - step) / 60.0
            print(f"[Polish {step:3d}/{MAX_STEPS}] loss={step_loss:.4f} | ETA={eta_m:.1f}m")

    model.save_recurrent(OUT_DIR, tokenizer=tok)

    model.eval()
    for q in ["Hi there!", "Ciao, come stai?", "Who are you?", "What is 15 * 12?", "Solve step by step: If 3x + 7 = 22, find x."]:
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
