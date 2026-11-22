import copy
import json
import math
import os
import random
import re
import time

import torch
import torch.nn.functional as F
from datasets import Dataset, concatenate_datasets, load_dataset
from transformers import AutoTokenizer
from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse, verify
import reasoning_gym

from recurrent_mobilellm import RecurrentMobileLLM

INIT_CKPT = os.environ.get("INIT_CKPT", "./ckpts/recurrent_85m_warmup")
OUT_DIR = os.environ.get("OUT_DIR", "./ckpts/recurrent_85m_grpo_adaptive")
MAX_STEPS = int(os.environ.get("MAX_STEPS", "400"))
PROMPTS_PER_STEP = int(os.environ.get("PROMPTS_PER_STEP", "4"))
GROUP_SIZE = int(os.environ.get("GROUP_SIZE", "4"))
MAX_NEW_TOKENS = int(os.environ.get("MAX_NEW_TOKENS", "384"))
LAMBDA_COMPUTE = float(os.environ.get("LAMBDA_COMPUTE", "0.08"))
BETA_KL = float(os.environ.get("BETA_KL", "0.02"))
ALPHA_ENT = float(os.environ.get("ALPHA_ENT", "0.01"))
EPS_EXPLORE = float(os.environ.get("EPS_EXPLORE", "0.25"))
LOG_EVERY = 10
SAVE_EVERY = 100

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


def score_completion(text: str, gold: str, task_type: str, rg_name: str, entry_json: str, chosen_k: int) -> tuple[float, float]:
    fmt_bonus = 0.1 if "\\boxed{" in text else 0.0
    correct = 0.0
    try:
        if task_type == "rg" and rg_name in RG_SCORERS:
            pred_clean = extract_boxed_or_tail(text)
            correct = float(RG_SCORERS[rg_name](answer=pred_clean, entry=json.loads(entry_json)))
        else:
            gp = parse(gold, extraction_config=[LatexExtractionConfig(), ExprExtractionConfig()])
            pp = parse(text, extraction_config=[LatexExtractionConfig(), ExprExtractionConfig()])
            correct = 1.0 if verify(gp, pp) else 0.0
    except Exception:
        correct = 0.0
    compute_pen = LAMBDA_COMPUTE * ((chosen_k - 1) / 7.0)
    return correct + fmt_bonus - compute_pen, correct


def build_rl_dataset(tok):
    # 1. GSM8K (4000 esempi)
    gsm = load_dataset("openai/gsm8k", "main", split="train[:4000]").map(
        lambda r: {
            "prompt": f"Solve step by step and put your final answer in \\boxed{{}}:\n{r['question']}",
            "answer": f"\\boxed{{{r['answer'].split('####')[-1].strip()}}}",
            "task_type": "gsm8k",
            "rg_name": "",
            "entry_json": "{}",
        }
    )
    gsm = gsm.remove_columns([c for c in gsm.column_names if c not in {"prompt", "answer", "task_type", "rg_name", "entry_json"}])

    # 2. Tutti e 7 i domini hendrycks_math (train)
    math_parts = []
    for cfg in MATH_CONFIGS:
        ds = load_dataset("EleutherAI/hendrycks_math", cfg, split="train").map(
            lambda r: {
                "prompt": f"Solve step by step and put your final answer in \\boxed{{}}:\n{r['problem']}",
                "answer": r["solution"],
                "task_type": "math",
                "rg_name": "",
                "entry_json": "{}",
            }
        )
        ds = ds.remove_columns([c for c in ds.column_names if c not in {"prompt", "answer", "task_type", "rg_name", "entry_json"}])
        math_parts.append(ds)
    math_ds = concatenate_datasets(math_parts)

    # 3. Reasoning-Gym (seed=123, disgiunto da seed=999 di eval)
    rg_rows = []
    for name in RG_TASKS:
        for item in reasoning_gym.create_dataset(name, size=1000, seed=123):
            rg_rows.append({
                "prompt": f"Solve carefully and end with \\boxed{{answer}}:\n{item['question']}",
                "answer": str(item["answer"]),
                "task_type": "rg",
                "rg_name": name,
                "entry_json": json.dumps(item),
            })
    rg_ds = Dataset.from_list(rg_rows)

    merged = concatenate_datasets([gsm, math_ds, rg_ds]).shuffle(seed=42)
    merged = merged.filter(
        lambda r: len(tok(tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], tokenize=False, add_generation_prompt=True))["input_ids"]) <= 448,
        num_proc=8,
    )
    return merged


def completion_logprobs(model: RecurrentMobileLLM, full_ids: torch.Tensor, prompt_len: int, num_loops: int, grad: bool):
    ctx = torch.enable_grad() if grad else torch.no_grad()
    with ctx:
        out = model(
            input_ids=full_ids,
            attention_mask=torch.ones_like(full_ids),
            num_loops=num_loops,
            truncated_bptt_steps=2 if grad else None,
        )
        # Logits per i token generati [prompt_len-1 .. -2] -> target [prompt_len .. -1]
        logits = out["logits"][:, prompt_len - 1 : -1, :].float()
        targets = full_ids[:, prompt_len:]
        log_p = F.log_softmax(logits, dim=-1)
        tok_logp = log_p.gather(-1, targets.unsqueeze(-1)).squeeze(-1)  # [1, gen_len]
    return tok_logp


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    random.seed(42)
    torch.manual_seed(42)

    tok = AutoTokenizer.from_pretrained(INIT_CKPT)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = RecurrentMobileLLM.from_pretrained_recurrent(INIT_CKPT, dtype=torch.bfloat16, device="cuda")
    model.base_model.gradient_checkpointing_enable()
    # Sblocca halting_head per RL
    for p in model.halting_head.parameters():
        p.requires_grad = True

    # Modello di riferimento frozen per KL penalty (0.17 GiB in BF16!)
    ref_model = copy.deepcopy(model).eval()
    for p in ref_model.parameters():
        p.requires_grad = False

    total_p, added_p = model.count_parameters()
    print(f"Fase 2B RL Adaptive Halting pronta: {total_p:,} params (+{added_p:,}) | beta_KL={BETA_KL} | lambda_compute={LAMBDA_COMPUTE}")

    ds = build_rl_dataset(tok)
    print(f"Dataset RL pronto: {len(ds):,} prompt (GSM8K + 7x MATH + 4x Reasoning-Gym)")

    halt_params = list(model.halting_head.parameters())
    rec_params = [
        model.loop_step_embeddings,
        model.loop_gates,
        *model.loop_norms.parameters(),
        *model.input_anchor_down.parameters(),
        *model.input_anchor_up.parameters(),
    ]
    special_ids = {id(p) for p in halt_params + rec_params}
    base_params = [p for p in model.base_model.parameters() if p.requires_grad and id(p) not in special_ids]

    optimizer = torch.optim.AdamW(
        [
            {"params": halt_params, "lr": 2e-4, "weight_decay": 0.01},
            {"params": rec_params, "lr": 1e-4, "weight_decay": 0.01},
            {"params": base_params, "lr": 5e-6, "weight_decay": 0.01},
        ],
        betas=(0.9, 0.95),
    )

    t0 = time.perf_counter()
    ds_idx = 0
    stats = {"reward": [], "correct": [], "kl": [], "k_gsm": [], "k_math": [], "k_rg": []}

    for step in range(1, MAX_STEPS + 1):
        optimizer.zero_grad(set_to_none=True)
        step_loss_val = 0.0

        for _ in range(PROMPTS_PER_STEP):
            row = ds[ds_idx % len(ds)]
            ds_idx += 1

            prompt_txt = tok.apply_chat_template(
                [{"role": "user", "content": row["prompt"]}],
                tokenize=False,
                add_generation_prompt=True,
            )
            prompt_ids = tok(prompt_txt, return_tensors="pt")["input_ids"].to("cuda")
            prompt_len = prompt_ids.shape[1]

            # 1. Campioniamo G=4 rollout con K campionati dalla halting policy (+ esplorazione garantita)
            model.eval()
            rollouts = []
            sampled_ks = []
            for g in range(GROUP_SIZE):
                with torch.no_grad():
                    k_g, _, _, _ = model.select_k_discrete(prompt_ids, sample=True, eps_explore=EPS_EXPLORE)
                # Garantisce esplorazione di almeno 2 K distinti nel gruppo
                if g == GROUP_SIZE - 1 and len(set(sampled_ks + [k_g])) == 1:
                    k_g = random.choice([k for k in (1, 2, 4, 8) if k != k_g])
                sampled_ks.append(k_g)

                gen_ids, _ = model.generate_recurrent(
                    input_ids=prompt_ids,
                    max_new_tokens=MAX_NEW_TOKENS,
                    num_loops=k_g,
                    adaptive=False,
                    do_sample=True,
                    temperature=0.8,
                    eos_token_id=tok.eos_token_id,
                    pad_token_id=tok.pad_token_id,
                    use_cache=True,
                )
                gen_txt = tok.decode(gen_ids[0][prompt_len:], skip_special_tokens=True)
                rew, corr = score_completion(gen_txt, row["answer"], row["task_type"], row["rg_name"], row["entry_json"], k_g)
                rollouts.append((k_g, gen_ids, rew, corr))

            rewards = torch.tensor([r[2] for r in rollouts], dtype=torch.float32, device="cuda")
            mean_r = rewards.mean()
            std_r = rewards.std().clamp(min=1e-4)
            advs = (rewards - mean_r) / std_r

            stats["reward"].append(mean_r.item())
            stats["correct"].append(sum(r[3] for r in rollouts) / GROUP_SIZE)
            mean_k = sum(sampled_ks) / GROUP_SIZE
            if row["task_type"] == "gsm8k":
                stats["k_gsm"].append(mean_k)
            elif row["task_type"] == "math":
                stats["k_math"].append(mean_k)
            else:
                stats["k_rg"].append(mean_k)

            # 2. Aggiornamento GRPO congiunto (halting_head + token policy + KL penalty)
            model.train()
            # 2a. Backward una volta sola sul grafo della halting_head (condiviso dai G rollout)
            _, _, ent_k, probs_k = model.select_k_discrete(prompt_ids, sample=False)
            k_to_idx = {1: 0, 2: 1, 4: 2, 8: 3}
            halt_loss = torch.zeros((), device="cuda")
            for (k_g, gen_ids, _, _), adv in zip(rollouts, advs):
                if gen_ids.shape[1] <= prompt_len:
                    continue
                logp_k = torch.log(probs_k[k_to_idx[k_g]].clamp(min=1e-6))
                halt_loss = halt_loss + (-adv * logp_k - ALPHA_ENT * ent_k) / (PROMPTS_PER_STEP * GROUP_SIZE)
            if halt_loss.requires_grad:
                halt_loss.backward()
                step_loss_val += halt_loss.item()

            # 2b. Backward indipendente per ciascun rollout sulla token policy + KL penalty
            for (k_g, gen_ids, _, _), adv in zip(rollouts, advs):
                if gen_ids.shape[1] <= prompt_len:
                    continue
                tok_logp = completion_logprobs(model, gen_ids, prompt_len, num_loops=k_g, grad=True)
                ref_logp = completion_logprobs(ref_model, gen_ids, prompt_len, num_loops=k_g, grad=False)

                # Approssimazione KL non negativa (Schulman k3): exp(ref - cur) - (ref - cur) - 1
                diff = (ref_logp - tok_logp).clamp(-10.0, 10.0)
                kl = (torch.exp(diff) - diff - 1.0).mean()
                stats["kl"].append(kl.item())

                tok_loss = (-adv * tok_logp.mean() + BETA_KL * kl) / (PROMPTS_PER_STEP * GROUP_SIZE)
                tok_loss.backward()
                step_loss_val += tok_loss.item()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step % LOG_EVERY == 0 or step == 1:
            elapsed = time.perf_counter() - t0
            eta_m = (elapsed / step) * (MAX_STEPS - step) / 60.0
            mr = sum(stats["reward"]) / max(len(stats["reward"]), 1)
            mc = sum(stats["correct"]) / max(len(stats["correct"]), 1)
            mkl = sum(stats["kl"]) / max(len(stats["kl"]), 1)
            kg = sum(stats["k_gsm"]) / max(len(stats["k_gsm"]), 1) if stats["k_gsm"] else 0.0
            km = sum(stats["k_math"]) / max(len(stats["k_math"]), 1) if stats["k_math"] else 0.0
            kr = sum(stats["k_rg"]) / max(len(stats["k_rg"]), 1) if stats["k_rg"] else 0.0
            gates = torch.tanh(model.loop_gates.detach().float()).abs().mean(dim=-1).tolist()
            g_mean = sum(gates) / len(gates)
            vram = torch.cuda.max_memory_allocated() / (1024**3)
            print(
                f"[Step {step:3d}/{MAX_STEPS}] rew={mr:.3f} | corr={100*mc:.1f}% | KL={mkl:.4f} | "
                f"meanK(gsm={kg:.2f}, math={km:.2f}, rg={kr:.2f}) | |gate|={g_mean:.4f} | VRAM={vram:.2f}GiB | ETA={eta_m:.1f}m"
            )
            stats = {"reward": [], "correct": [], "kl": [], "k_gsm": [], "k_math": [], "k_rg": []}

        if step % SAVE_EVERY == 0:
            ckpt_dir = os.path.join(OUT_DIR, f"checkpoint-{step}")
            model.save_recurrent(ckpt_dir, tokenizer=tok)
            print(f"  -> Salvato checkpoint RL: {ckpt_dir}")

    model.save_recurrent(OUT_DIR, tokenizer=tok)
    print(f"Fase 2B RL Adaptive Halting completata! Modello salvato in: {OUT_DIR}")


if __name__ == "__main__":
    main()
