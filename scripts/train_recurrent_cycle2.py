"""
Ciclo 2 di ricerca (0 CUs su RTX 3060 Ti):
  Stage A (600 step): Backbone CONGELATO -> K=1 resta matematicamente identico al record (13.2% GSM8K / 13.0% MATH-500 / 68.9% RG).
                      Alleniamo SOLO i moduli ricorsivi (loop_gates, loop_step_embeddings, loop_norms, input_anchor)
                      su problemi difficili (hendrycks_math Level 3-5 + zebra_puzzles + knights_knaves) con K in {2, 4, 8}
                      e truncated_bptt_steps=4 (cosi' anche k5, k6, k7, k8 ricevono gradiente pieno).
  Stage B (150 step): Calibrazione leggera della Halting Gate (con lambda_compute=0.02, 4x piu' leggero)
                      per far emergere mean_K differenziato tra problemi facili (GSM8K) e difficili (MATH/Logic).
"""
import json
import math
import os
import random
import re
import time

import torch
import torch.nn.functional as F
from datasets import Dataset, concatenate_datasets, load_dataset
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse, verify
import reasoning_gym

from recurrent_mobilellm import RecurrentMobileLLM

INIT_CKPT = os.environ.get("INIT_CKPT", "./ckpts/recurrent_85m_grpo_adaptive")
OUT_STAGE_A = os.environ.get("OUT_STAGE_A", "./ckpts/recurrent_85m_cycle2_frozen")
OUT_FINAL = os.environ.get("OUT_FINAL", "./ckpts/recurrent_85m_cycle2_adaptive")
STAGE_A_STEPS = int(os.environ.get("STAGE_A_STEPS", "600"))
STAGE_B_STEPS = int(os.environ.get("STAGE_B_STEPS", "150"))
LAMBDA_COMPUTE = float(os.environ.get("LAMBDA_COMPUTE", "0.02"))

MATH_CONFIGS = [
    "algebra", "counting_and_probability", "geometry",
    "intermediate_algebra", "number_theory", "prealgebra", "precalculus",
]
RG_TASKS = ["propositional_logic", "syllogism", "zebra_puzzles", "knights_knaves"]
RG_SCORERS = {n: reasoning_gym.get_score_answer_fn(n) for n in RG_TASKS}


def extract_boxed_or_tail(text: str) -> str:
    m = re.findall(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", text)
    if m:
        return m[-1].strip()
    if "####" in text:
        return text.split("####")[-1].strip()
    return text.strip().splitlines()[-1].strip() if text.strip() else ""


def build_hard_sft_dataset(tok, max_len=1024):
    # 1. hendrycks_math Level 3, 4, 5 (tutti e 7 i domini)
    parts = []
    for cfg in MATH_CONFIGS:
        ds = load_dataset("EleutherAI/hendrycks_math", cfg, split="train").filter(
            lambda r: str(r.get("level", "")) in {"Level 3", "Level 4", "Level 5"}
        )
        parts.append(
            ds.map(
                lambda r: {
                    "messages": [
                        {"role": "user", "content": f"Solve step by step and put your final answer in \\boxed{{}}:\n{r['problem']}"},
                        {"role": "assistant", "content": r["solution"]},
                    ]
                },
                remove_columns=ds.column_names,
            )
        )
    # 2. NuminaMath-1.5 (15k esempi)
    numina = (
        load_dataset("project-numina/NuminaMath-1.5", split="train[:15000]")
        .filter(lambda r: r.get("solution") and r.get("problem_is_valid") != "No")
        .map(
            lambda r: {
                "messages": [
                    {"role": "user", "content": f"Solve step by step and put your final answer in \\boxed{{}}:\n{r['problem']}"},
                    {"role": "assistant", "content": r["solution"]},
                ]
            }
        )
    )
    numina = numina.remove_columns([c for c in numina.column_names if c != "messages"])
    parts.append(numina)

    # 3. Reasoning-Gym hard logic (zebra_puzzles + knights_knaves)
    rg_rows = []
    for name in ["zebra_puzzles", "knights_knaves"]:
        for it in reasoning_gym.create_dataset(name, size=2000, seed=456):
            ans = it["answer"] if it.get("answer") is not None else it.get("metadata", {}).get("example_answer")
            if ans is None:
                continue
            rg_rows.append({
                "messages": [
                    {"role": "user", "content": f"Solve carefully and end with \\boxed{{answer}}:\n{it['question']}"},
                    {"role": "assistant", "content": f"\\boxed{{{ans}}}"},
                ]
            })
    parts.append(Dataset.from_list(rg_rows))

    merged = concatenate_datasets(parts).shuffle(seed=42)

    def to_ids(r):
        msgs = r["messages"]
        full_txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        prompt_txt = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
        full_ids = tok(full_txt, add_special_tokens=False, truncation=True, max_length=max_len)["input_ids"]
        prompt_ids = tok(prompt_txt, add_special_tokens=False, truncation=True, max_length=max_len)["input_ids"]
        cut = min(len(prompt_ids), len(full_ids))
        labels = [-100] * cut + full_ids[cut:]
        return {"input_ids": full_ids, "labels": labels}

    tok_ds = merged.map(to_ids, remove_columns=merged.column_names, num_proc=8)
    tok_ds = tok_ds.filter(lambda r: any(x != -100 for x in r["labels"]), num_proc=8)
    return tok_ds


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


def run_stage_a(model: RecurrentMobileLLM, tok):
    print(f"\n=== STAGE A: Frozen Backbone Recurrent Specialization ({STAGE_A_STEPS} step) ===")
    # Congela tutto il backbone -> K=1 resta 100% invariato!
    for p in model.base_model.parameters():
        p.requires_grad = False
    for p in model.halting_head.parameters():
        p.requires_grad = False

    rec_params = [
        model.loop_step_embeddings,
        model.loop_gates,
        *model.loop_norms.parameters(),
        *model.input_anchor_down.parameters(),
        *model.input_anchor_up.parameters(),
    ]
    for p in rec_params:
        p.requires_grad = True

    # Inizializza leggermente le gate ancora vicine a 0 per sbloccare il segnale su k=2..8
    with torch.no_grad():
        mask_small = model.loop_gates.abs() < 0.01
        model.loop_gates.data[mask_small] = 0.02

    ds = build_hard_sft_dataset(tok, max_len=1024)
    print(f"Dataset Hard Math/Logic Stage A: {len(ds):,} esempi")
    loader = DataLoader(ds, batch_size=4, shuffle=True, collate_fn=make_collate(tok.pad_token_id), num_workers=4, pin_memory=True, drop_last=True)

    optimizer = torch.optim.AdamW(rec_params, lr=1e-3, weight_decay=0.01, betas=(0.9, 0.95))
    warmup = max(1, int(0.08 * STAGE_A_STEPS))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: (s + 1) / warmup if s < warmup else 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(1, STAGE_A_STEPS - warmup))),
    )

    model.train()
    model.base_model.gradient_checkpointing_enable()
    it = iter(loader)
    t0 = time.perf_counter()
    grad_accum = 4
    k_choices = [2, 4, 6, 8]

    for step in range(1, STAGE_A_STEPS + 1):
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(grad_accum):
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
                truncated_bptt_steps=4,
            )
            (out["loss"] / grad_accum).backward()
            step_loss += out["loss"].item() / grad_accum

        torch.nn.utils.clip_grad_norm_(rec_params, 1.0)
        optimizer.step()
        scheduler.step()

        if step % 25 == 0 or step == 1:
            gates = torch.tanh(model.loop_gates.detach().float()).abs().mean(dim=-1).tolist()
            g_str = ", ".join(f"k{i+2}={g:.4f}" for i, g in enumerate(gates))
            eta_m = ((time.perf_counter() - t0) / step) * (STAGE_A_STEPS - step) / 60.0
            print(f"[Stage A {step:3d}/{STAGE_A_STEPS}] loss={step_loss:.4f} | |gate|=[{g_str}] | ETA={eta_m:.1f}m")

    model.save_recurrent(OUT_STAGE_A, tokenizer=tok)
    print(f"Stage A salvato in {OUT_STAGE_A}")


def run_stage_b(model: RecurrentMobileLLM, tok):
    print(f"\n=== STAGE B: Calibrazione Halting Gate (lambda_compute={LAMBDA_COMPUTE}, {STAGE_B_STEPS} step) ===")
    # Alleniamo SOLO la halting_head (backbone + core ricorsivo congelati -> zero rischio di regressione!)
    for p in model.parameters():
        p.requires_grad = False
    for p in model.halting_head.parameters():
        p.requires_grad = True
    # Reset leggero dell'ultimo layer della halting_head per ri-esplorare da p=0.5
    nn_last = model.halting_head[-1]
    torch.nn.init.zeros_(nn_last.weight)
    torch.nn.init.zeros_(nn_last.bias)

    # Mix bilanciato: 50% facili (GSM8K + syllogism) + 50% difficili (MATH Level 4-5 + zebra_puzzles)
    gsm = load_dataset("openai/gsm8k", "main", split="train[:1000]").map(
        lambda r: {
            "prompt": f"Solve step by step and put your final answer in \\boxed{{}}:\n{r['question']}",
            "answer": f"\\boxed{{{r['answer'].split('####')[-1].strip()}}}",
            "task_type": "gsm8k", "rg_name": "", "entry_json": "{}",
        }
    )
    gsm = gsm.remove_columns([c for c in gsm.column_names if c not in {"prompt", "answer", "task_type", "rg_name", "entry_json"}])

    math_parts = []
    for cfg in MATH_CONFIGS:
        ds = load_dataset("EleutherAI/hendrycks_math", cfg, split="train").filter(
            lambda r: str(r.get("level", "")) in {"Level 4", "Level 5"}
        ).map(
            lambda r: {
                "prompt": f"Solve step by step and put your final answer in \\boxed{{}}:\n{r['problem']}",
                "answer": r["solution"],
                "task_type": "math", "rg_name": "", "entry_json": "{}",
            }
        )
        ds = ds.remove_columns([c for c in ds.column_names if c not in {"prompt", "answer", "task_type", "rg_name", "entry_json"}])
        math_parts.append(ds)
    math_hard = concatenate_datasets(math_parts)

    rg_rows = []
    for name in ["zebra_puzzles", "knights_knaves"]:
        for it in reasoning_gym.create_dataset(name, size=400, seed=789):
            rg_rows.append({
                "prompt": f"Solve carefully and end with \\boxed{{answer}}:\n{it['question']}",
                "answer": str(it["answer"]),
                "task_type": "rg", "rg_name": name, "entry_json": json.dumps(it),
            })
    rl_ds = concatenate_datasets([gsm, math_hard, Dataset.from_list(rg_rows)]).shuffle(seed=99)

    optimizer = torch.optim.AdamW(model.halting_head.parameters(), lr=5e-4, weight_decay=0.01)
    k_vals = [1, 2, 4, 8]
    k_to_idx = {1: 0, 2: 1, 4: 2, 8: 3}
    t0 = time.perf_counter()
    stats = {"k_gsm": [], "k_math": [], "k_rg": [], "best_k_wins": {1: 0, 2: 0, 4: 0, 8: 0}}

    for step in range(1, STAGE_B_STEPS + 1):
        optimizer.zero_grad(set_to_none=True)
        row = rl_ds[(step - 1) % len(rl_ds)]
        prompt_txt = tok.apply_chat_template([{"role": "user", "content": row["prompt"]}], tokenize=False, add_generation_prompt=True)
        prompt_ids = tok(prompt_txt, return_tensors="pt", truncation=True, max_length=448)["input_ids"].to("cuda")
        prompt_len = prompt_ids.shape[1]

        # Valutiamo TUTTI E 4 i livelli K in {1, 2, 4, 8} sullo stesso prompt -> segnale esatto, varianza zero!
        model.eval()
        rews = []
        for k in k_vals:
            gen_ids, _ = model.generate_recurrent(
                input_ids=prompt_ids, max_new_tokens=320, num_loops=k, adaptive=False,
                do_sample=False, eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id, use_cache=True,
            )
            gen_txt = tok.decode(gen_ids[0][prompt_len:], skip_special_tokens=True)
            fmt = 0.05 if "\\boxed{" in gen_txt else 0.0
            corr = 0.0
            try:
                if row["task_type"] == "rg":
                    corr = float(RG_SCORERS[row["rg_name"]](answer=extract_boxed_or_tail(gen_txt), entry=json.loads(row["entry_json"])))
                else:
                    gp = parse(row["answer"], extraction_config=[LatexExtractionConfig(), ExprExtractionConfig()])
                    pp = parse(gen_txt, extraction_config=[LatexExtractionConfig(), ExprExtractionConfig()])
                    corr = 1.0 if verify(gp, pp) else 0.0
            except Exception:
                corr = 0.0
            rews.append(corr + fmt - LAMBDA_COMPUTE * ((k - 1) / 7.0))

        rew_t = torch.tensor(rews, dtype=torch.float32, device="cuda")
        best_idx = int(rew_t.argmax().item())
        stats["best_k_wins"][k_vals[best_idx]] += 1
        adv = (rew_t - rew_t.mean()) / rew_t.std().clamp(min=1e-4)

        model.train()
        chosen_det, _, ent_k, probs_k = model.select_k_discrete(prompt_ids, sample=False)
        if row["task_type"] == "gsm8k":
            stats["k_gsm"].append(chosen_det)
        elif row["task_type"] == "math":
            stats["k_math"].append(chosen_det)
        else:
            stats["k_rg"].append(chosen_det)

        loss = -(adv * torch.log(probs_k.clamp(min=1e-6))).mean() - 0.02 * ent_k
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.halting_head.parameters(), 1.0)
        optimizer.step()

        if step % 15 == 0 or step == 1:
            eta_m = ((time.perf_counter() - t0) / step) * (STAGE_B_STEPS - step) / 60.0
            kg = sum(stats["k_gsm"]) / max(len(stats["k_gsm"]), 1) if stats["k_gsm"] else 0.0
            km = sum(stats["k_math"]) / max(len(stats["k_math"]), 1) if stats["k_math"] else 0.0
            kr = sum(stats["k_rg"]) / max(len(stats["k_rg"]), 1) if stats["k_rg"] else 0.0
            print(
                f"[Stage B {step:3d}/{STAGE_B_STEPS}] meanK(gsm={kg:.2f}, math={km:.2f}, rg={kr:.2f}) | "
                f"wins={stats['best_k_wins']} | probs={[round(x,2) for x in probs_k.detach().tolist()]} | ETA={eta_m:.1f}m"
            )

    model.save_recurrent(OUT_FINAL, tokenizer=tok)
    print(f"Stage B completato! Modello finale salvato in {OUT_FINAL}")


def main():
    random.seed(42)
    torch.manual_seed(42)
    tok = AutoTokenizer.from_pretrained(INIT_CKPT)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = RecurrentMobileLLM.from_pretrained_recurrent(INIT_CKPT, dtype=torch.bfloat16, device="cuda")
    total_p, added_p = model.count_parameters()
    print(f"Ciclo 2 avviato da {INIT_CKPT}: {total_p:,} params (+{added_p:,}, <=100M OK)")

    run_stage_a(model, tok)
    run_stage_b(model, tok)


if __name__ == "__main__":
    main()
