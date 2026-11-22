import argparse
import json
import re
import time
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoTokenizer
from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse, verify
import reasoning_gym

from recurrent_mobilellm import RecurrentMobileLLM

RG_TASKS = ["propositional_logic", "syllogism", "zebra_puzzles", "knights_knaves"]


def extract_boxed_or_tail(text: str) -> str:
    m = re.findall(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", text)
    if m:
        return m[-1].strip()
    if "####" in text:
        return text.split("####")[-1].strip()
    return text.strip().splitlines()[-1].strip() if text.strip() else ""


def eval_math_list(preds, golds):
    correct = 0
    boxed_ok = 0
    for pred, gold in zip(preds, golds):
        if "\\boxed{" in pred:
            boxed_ok += 1
        try:
            gp = parse(gold, extraction_config=[LatexExtractionConfig(), ExprExtractionConfig()])
            pp = parse(pred, extraction_config=[LatexExtractionConfig(), ExprExtractionConfig()])
            if verify(gp, pp):
                correct += 1
        except Exception:
            pass
    n = len(golds)
    return {
        "acc": round(100.0 * correct / n, 2),
        "correct": correct,
        "total": n,
        "boxed_pct": round(100.0 * boxed_ok / n, 1),
    }


def generate_batch_recurrent(
    model: RecurrentMobileLLM,
    tok,
    prompts,
    max_new_tokens=384,
    batch_size=16,
    num_loops=1,
    adaptive=False,
    halt_threshold=0.5,
):
    outputs = []
    ks = []
    # In modalita' adaptive usiamo batch_size=1 (o micro-batch) per misurare il K scelto per singolo problema
    eff_bs = 1 if adaptive else batch_size
    for i in range(0, len(prompts), eff_bs):
        batch = prompts[i : i + eff_bs]
        texts = [
            tok.apply_chat_template(
                [{"role": "user", "content": p}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for p in batch
        ]
        enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=1024).to("cuda")
        in_len = enc["input_ids"].shape[1]
        gen, chosen_k = model.generate_recurrent(
            input_ids=enc["input_ids"],
            attention_mask=enc["attention_mask"],
            max_new_tokens=max_new_tokens,
            num_loops=num_loops,
            adaptive=adaptive,
            halt_threshold=halt_threshold,
            do_sample=False,
            eos_token_id=tok.eos_token_id,
            pad_token_id=tok.pad_token_id,
            use_cache=True,
        )
        ks.extend([chosen_k] * len(batch))
        for row in gen:
            outputs.append(tok.decode(row[in_len:], skip_special_tokens=True))
    mean_k = round(sum(ks) / max(len(ks), 1), 2)
    return outputs, mean_k


def bench_speed_recurrent(model: RecurrentMobileLLM, tok, num_loops=1, adaptive=False, n_tokens=128):
    prompt = tok.apply_chat_template(
        [{"role": "user", "content": "Solve step by step: If 3x + 7 = 22, find x."}],
        tokenize=False,
        add_generation_prompt=True,
    )
    inp = tok(prompt, return_tensors="pt").to("cuda")
    # Warmup
    _ = model.generate_recurrent(
        inp["input_ids"],
        inp["attention_mask"],
        max_new_tokens=16,
        num_loops=num_loops,
        adaptive=adaptive,
        do_sample=False,
        eos_token_id=None,
        use_cache=True,
    )
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out, chosen_k = model.generate_recurrent(
        inp["input_ids"],
        inp["attention_mask"],
        max_new_tokens=n_tokens,
        num_loops=num_loops,
        adaptive=adaptive,
        do_sample=False,
        eos_token_id=None,
        use_cache=True,
    )
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    gen_len = out.shape[1] - inp["input_ids"].shape[1]
    return round(gen_len / max(dt, 1e-6), 1), chosen_k


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--modes", nargs="+", default=["K1", "K2", "K4", "K8"])
    parser.add_argument("--out", default="./eval_results/recurrent_eval.json")
    parser.add_argument("--gsm_n", type=int, default=250)
    parser.add_argument("--math500_n", type=int, default=200)
    parser.add_argument("--rg_per_task", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--halt_threshold", type=float, default=0.5)
    args = parser.parse_args()

    tok = AutoTokenizer.from_pretrained(args.ckpt)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = RecurrentMobileLLM.from_pretrained_recurrent(args.ckpt, dtype=torch.bfloat16, device="cuda").eval()
    total_p, added_p = model.count_parameters()
    print(f"Loaded RecurrentMobileLLM from {args.ckpt}: {total_p:,} params (+{added_p:,})")

    # Precaricamento dataset identici a eval_benchmark.py
    gsm = load_dataset("openai/gsm8k", "main", split=f"test[:{args.gsm_n}]")
    gsm_prompts = [f"Solve step by step and put your final answer in \\boxed{{}}:\n{r['question']}" for r in gsm]
    gsm_golds = [f"\\boxed{{{r['answer'].split('####')[-1].strip()}}}" for r in gsm]

    m500 = load_dataset("HuggingFaceH4/MATH-500", split=f"test[:{args.math500_n}]")
    m500_prompts = [f"Solve step by step and put your final answer in \\boxed{{}}:\n{r['problem']}" for r in m500]
    m500_golds = [f"\\boxed{{{r['answer']}}}" for r in m500]

    rg_data = {}
    for task_name in RG_TASKS:
        ds = reasoning_gym.create_dataset(task_name, size=args.rg_per_task, seed=999)
        rg_data[task_name] = (list(ds), reasoning_gym.get_score_answer_fn(task_name))

    results = []
    for mode in args.modes:
        adaptive = mode.lower() == "adaptive"
        num_loops = 8 if adaptive else int(mode.upper().lstrip("K"))
        print(f"\n=== Mode: {mode} (adaptive={adaptive}, num_loops={num_loops}) ===")

        gsm_preds, gsm_k = generate_batch_recurrent(
            model, tok, gsm_prompts, max_new_tokens=384, batch_size=args.batch_size,
            num_loops=num_loops, adaptive=adaptive, halt_threshold=args.halt_threshold,
        )
        gsm_res = eval_math_list(gsm_preds, gsm_golds)
        print(f"  GSM8K ({args.gsm_n}): {gsm_res['acc']}% | boxed={gsm_res['boxed_pct']}% | mean_K={gsm_k}")

        m500_preds, m500_k = generate_batch_recurrent(
            model, tok, m500_prompts, max_new_tokens=512, batch_size=args.batch_size,
            num_loops=num_loops, adaptive=adaptive, halt_threshold=args.halt_threshold,
        )
        m500_res = eval_math_list(m500_preds, m500_golds)
        print(f"  MATH-500 ({args.math500_n}): {m500_res['acc']}% | boxed={m500_res['boxed_pct']}% | mean_K={m500_k}")

        rg_scores = {}
        rg_ks = []
        tot_s, tot_n = 0.0, 0
        for task_name in RG_TASKS:
            items, scorer = rg_data[task_name]
            prompts = [f"Solve carefully and end with \\boxed{{answer}}:\n{it['question']}" for it in items]
            preds, tk = generate_batch_recurrent(
                model, tok, prompts, max_new_tokens=384, batch_size=args.batch_size,
                num_loops=num_loops, adaptive=adaptive, halt_threshold=args.halt_threshold,
            )
            rg_ks.append(tk)
            s = 0.0
            for pred, it in zip(preds, items):
                try:
                    s += float(scorer(answer=extract_boxed_or_tail(pred), entry=it))
                except Exception:
                    pass
            rg_scores[task_name] = round(100.0 * s / len(items), 2)
            tot_s += s
            tot_n += len(items)
        rg_avg = round(100.0 * tot_s / tot_n, 2)
        rg_k = round(sum(rg_ks) / len(rg_ks), 2)
        print(f"  Reasoning-Gym ({tot_n}, seed=999): avg={rg_avg}% | {rg_scores} | mean_K={rg_k}")

        tok_s, bench_k = bench_speed_recurrent(model, tok, num_loops=num_loops, adaptive=adaptive)
        print(f"  RTX 3060 Ti BF16 b=1 speed: {tok_s} tok/s (K={bench_k})")

        results.append({
            "ckpt": args.ckpt,
            "mode": mode,
            "params": total_p,
            "gsm8k": gsm_res,
            "gsm8k_mean_k": gsm_k,
            "math500": m500_res,
            "math500_mean_k": m500_k,
            "reasoning_gym": {"avg": rg_avg, "per_task": rg_scores, "mean_k": rg_k},
            "rtx3060ti_bf16_b1_tok_s": tok_s,
        })

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nRisultati salvati in {args.out}")


if __name__ == "__main__":
    main()
