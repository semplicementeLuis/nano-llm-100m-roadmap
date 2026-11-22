import math
import os
import random
import time

import torch
from datasets import load_dataset
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from recurrent_mobilellm import RecurrentMobileLLM

SFT_CKPT = os.environ.get("SFT_CKPT", "./ckpts/nano_100m_sft")
SHARD_PATH = os.environ.get("SHARD_PATH", "./data_shards/sft_train.parquet")
OUT_DIR = os.environ.get("OUT_DIR", "./ckpts/recurrent_85m_warmup")
MAX_STEPS = int(os.environ.get("MAX_STEPS", "1500"))
MAX_LEN = int(os.environ.get("MAX_LEN", "1024"))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "4"))
GRAD_ACCUM = int(os.environ.get("GRAD_ACCUM", "8"))
LOG_EVERY = 25
SAVE_EVERY = 500

# Distribuzione di campionamento K per step di training
K_CHOICES = [1, 2, 4, 8]
K_WEIGHTS = [0.15, 0.30, 0.35, 0.20]


def build_example(row, tok, max_len):
    msgs = row["messages"]
    full_txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
    prompt_txt = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
    full_ids = tok(full_txt, add_special_tokens=False, truncation=True, max_length=max_len)["input_ids"]
    prompt_ids = tok(prompt_txt, add_special_tokens=False, truncation=True, max_length=max_len)["input_ids"]
    labels = [-100] * min(len(prompt_ids), len(full_ids)) + full_ids[min(len(prompt_ids), len(full_ids)):]
    return {"input_ids": full_ids, "labels": labels}


def make_collate(pad_id):
    def collate(batch):
        max_l = max(len(x["input_ids"]) for x in batch)
        # Allinea a multiplo di 8 per Tensor Core
        max_l = ((max_l + 7) // 8) * 8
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

    tok = AutoTokenizer.from_pretrained(SFT_CKPT)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = RecurrentMobileLLM.from_pretrained_recurrent(SFT_CKPT, dtype=torch.bfloat16, device="cuda")
    model.base_model.gradient_checkpointing_enable()
    total_p, added_p = model.count_parameters()
    print(f"Modello RecurrentMobileLLM pronto: {total_p:,} params (+{added_p:,} aggiunti, <=100M OK)")

    # Carichiamo 60k esempi shufflati da sft_train.parquet (sufficienti per 1500*32 = 48k esempi)
    raw_ds = load_dataset("parquet", data_files=SHARD_PATH, split="train").shuffle(seed=42).select(range(60000))
    tok_ds = raw_ds.map(
        lambda r: build_example(r, tok, MAX_LEN),
        remove_columns=raw_ds.column_names,
        num_proc=8,
    )
    tok_ds = tok_ds.filter(lambda r: any(x != -100 for x in r["labels"]), num_proc=8)
    print(f"Dataset warm-up pronto: {len(tok_ds):,} esempi (max_len={MAX_LEN})")

    loader = DataLoader(
        tok_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=make_collate(tok.pad_token_id),
        num_workers=4,
        pin_memory=True,
        drop_last=True,
    )

    # Differential LR: lr piu' alto sui nuovi parametri ricorsivi, lr delicato sul backbone SFT
    rec_params = [
        model.loop_step_embeddings,
        model.loop_gates,
        *model.loop_norms.parameters(),
        *model.input_anchor_down.parameters(),
        *model.input_anchor_up.parameters(),
    ]
    rec_ids = {id(p) for p in rec_params}
    base_params = [p for p in model.base_model.parameters() if p.requires_grad and id(p) not in rec_ids]
    # Congeliamo la halting_head durante Fase 2A (verra' addestrata in Fase 2B via RL GRPO)
    for p in model.halting_head.parameters():
        p.requires_grad = False

    optimizer = torch.optim.AdamW(
        [
            {"params": rec_params, "lr": 3e-4, "weight_decay": 0.01},
            {"params": base_params, "lr": 2e-5, "weight_decay": 0.01},
        ],
        betas=(0.9, 0.95),
    )

    warmup_steps = max(1, int(0.05 * MAX_STEPS))

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = (step - warmup_steps) / max(1, MAX_STEPS - warmup_steps)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    model.train()
    optimizer.zero_grad(set_to_none=True)
    it = iter(loader)
    t_start = time.perf_counter()
    running_loss = 0.0
    loss_by_k = {k: [] for k in K_CHOICES}

    for step in range(1, MAX_STEPS + 1):
        step_loss = 0.0
        for _ in range(GRAD_ACCUM):
            try:
                batch = next(it)
            except StopIteration:
                it = iter(loader)
                batch = next(it)

            k = random.choices(K_CHOICES, weights=K_WEIGHTS, k=1)[0]
            input_ids = batch["input_ids"].to("cuda", non_blocking=True)
            attention_mask = batch["attention_mask"].to("cuda", non_blocking=True)
            labels = batch["labels"].to("cuda", non_blocking=True)

            out = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
                num_loops=k,
                truncated_bptt_steps=2,
            )
            loss = out["loss"] / GRAD_ACCUM
            loss.backward()
            val = out["loss"].item()
            step_loss += val / GRAD_ACCUM
            loss_by_k[k].append(val)

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        running_loss += step_loss

        if step % LOG_EVERY == 0 or step == 1:
            elapsed = time.perf_counter() - t_start
            avg_loss = running_loss / (LOG_EVERY if step >= LOG_EVERY else 1)
            running_loss = 0.0
            gates = torch.tanh(model.loop_gates.detach().float()).abs().mean(dim=-1).tolist()
            gates_str = ", ".join(f"k{i+2}={g:.4f}" for i, g in enumerate(gates))
            k_str = " | ".join(
                f"K{k}={sum(loss_by_k[k])/len(loss_by_k[k]):.3f}"
                for k in K_CHOICES
                if loss_by_k[k]
            )
            loss_by_k = {k: [] for k in K_CHOICES}
            eta_min = (elapsed / step) * (MAX_STEPS - step) / 60.0
            vram = torch.cuda.max_memory_allocated() / (1024**3)
            print(
                f"[Step {step:4d}/{MAX_STEPS}] loss={avg_loss:.4f} ({k_str}) | "
                f"|gate|=[{gates_str}] | VRAM={vram:.2f}GiB | ETA={eta_min:.1f}m"
            )

        if step % SAVE_EVERY == 0:
            ckpt_dir = os.path.join(OUT_DIR, f"checkpoint-{step}")
            model.save_recurrent(ckpt_dir, tokenizer=tok)
            print(f"  -> Salvato checkpoint intermedio: {ckpt_dir}")

    model.save_recurrent(OUT_DIR, tokenizer=tok)
    print(f"Fase 2A Recurrent-Depth Warm-up completata! Modello salvato in: {OUT_DIR}")


if __name__ == "__main__":
    main()
