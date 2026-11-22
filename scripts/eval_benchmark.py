import argparse
import json
import os
import re
import time
from pathlib import Path
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse, verify
import reasoning_gym

RG_TASKS = ["propositional_logic", "syllogism", "zebra_puzzles", "knights_knaves"]


def extract_boxed_or_tail(text: str) -> str:
    m = re.findall(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", text)
    if m:
        return m[-1].strip()
    if "####" in text:
        return text.split("####")[-1].strip()
    return text.strip().splitlines()[-1].strip() if text.strip() else ""


def generate_batch(model, tok, prompts, max_new_tokens=512, batch_size=16):
    outputs = []
    total_gen_tokens = 0
    t0 = time.perf_counter()
    for i in range(0, len(prompts), batch_size):
        batch = prompts[i : i + batch_size]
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
        with torch.no_grad():
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )
        for row in gen:
            new_toks = row[in_len:]
            total_gen_tokens += int((new_toks != tok.pad_token_id).sum().item())
            outputs.append(tok.decode(new_toks, skip_special_tokens=True))
    dt = time.perf_counter() - t0
    return outputs, total_gen_tokens / max(dt, 1e-6)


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
    return {"acc": round(100.0 * correct / n, 2), "correct": correct, "total": n, "boxed_pct": round(100.0 * boxed_ok / n, 1)}


def bench_single_stream_tok_s(model, tok, n_tokens=128):
    prompt = tok.apply_chat_template(
        [{"role": "user", "content": "Solve step by step: If 3x + 7 = 22, find x."}],
        tokenize=False,
        add_generation_prompt=True,
    )
    inp = tok(prompt, return_tensors="pt").to("cuda")
    # Warmup
    with torch.no_grad():
        _ = model.generate(**inp, max_new_tokens=16, do_sample=False, pad_token_id=tok.pad_token_id)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model.generate(**inp, max_new_tokens=n_tokens, min_new_tokens=n_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    gen_len = out.shape[1] - inp["input_ids"].shape[1]
    return round(gen_len / max(dt, 1e-6), 1)


def evaluate_model(model_path: str, gsm_n=250, math500_n=200, rg_per_task=50, batch_size=16):
    print(f"\n================ EVAL: {model_path} ================")
    tok = AutoTokenizer.from_pretrained(model_path)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16, device_map="cuda").eval()
    n_params = sum(p.numel() for p in set(model.parameters()))
    print(f"Params: {n_params:,} | Vocab: {len(tok)}")

    # 1. GSM8K
    gsm = load_dataset("openai/gsm8k", "main", split=f"test[:{gsm_n}]")
    gsm_prompts = [f"Solve step by step and put your final answer in \\boxed{{}}:\n{r['question']}" for r in gsm]
    gsm_golds = [f"\\boxed{{{r['answer'].split('####')[-1].strip()}}}" for r in gsm]
    gsm_preds, gsm_tps = generate_batch(model, tok, gsm_prompts, max_new_tokens=384, batch_size=batch_size)
    gsm_res = eval_math_list(gsm_preds, gsm_golds)
    print(f"GSM8K ({gsm_n}): {gsm_res['acc']}% ({gsm_res['correct']}/{gsm_n}) | boxed={gsm_res['boxed_pct']}% | batch_tok/s={gsm_tps:.0f}")

    # 2. MATH-500
    m500 = load_dataset("HuggingFaceH4/MATH-500", split=f"test[:{math500_n}]")
    m500_prompts = [f"Solve step by step and put your final answer in \\boxed{{}}:\n{r['problem']}" for r in m500]
    m500_golds = [f"\\boxed{{{r['answer']}}}" for r in m500]
    m500_preds, _ = generate_batch(model, tok, m500_prompts, max_new_tokens=512, batch_size=batch_size)
    m500_res = eval_math_list(m500_preds, m500_golds)
    print(f"MATH-500 ({math500_n}): {m500_res['acc']}% ({m500_res['correct']}/{math500_n}) | boxed={m500_res['boxed_pct']}%")

    # 3. Reasoning-Gym (held-out seed=999)
    rg_scores = {}
    rg_total_score = 0.0
    rg_total_n = 0
    for task_name in RG_TASKS:
        ds = reasoning_gym.create_dataset(task_name, size=rg_per_task, seed=999)
        scorer = reasoning_gym.get_score_answer_fn(task_name)
        items = list(ds)
        prompts = [f"Solve carefully and end with \\boxed{{answer}}:\n{it['question']}" for it in items]
        preds, _ = generate_batch(model, tok, prompts, max_new_tokens=384, batch_size=batch_size)
        s = 0.0
        for pred, it in zip(preds, items):
            try:
                s += float(scorer(answer=extract_boxed_or_tail(pred), entry=it))
            except Exception:
                pass
        rg_scores[task_name] = round(100.0 * s / len(items), 2)
        rg_total_score += s
        rg_total_n += len(items)
    rg_avg = round(100.0 * rg_total_score / rg_total_n, 2)
    print(f"Reasoning-Gym ({rg_total_n}, seed=999): avg={rg_avg}% | {rg_scores}")

    # 4. Single-stream speed on RTX 3060 Ti (BF16 PyTorch eager)
    tok_s_b1 = bench_single_stream_tok_s(model, tok, n_tokens=128)
    print(f"RTX 3060 Ti BF16 batch=1 speed: {tok_s_b1} tok/s")

    del model
    torch.cuda.empty_cache()

    return {
        "model_path": model_path,
        "params": n_params,
        "vocab_size": len(tok),
        "gsm8k": gsm_res,
        "math500": m500_res,
        "reasoning_gym": {"avg": rg_avg, "per_task": rg_scores},
        "rtx3060ti_bf16_b1_tok_s": tok_s_b1,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--out", default="./eval_results/baseline_eval.json")
    parser.add_argument("--gsm_n", type=int, default=250)
    parser.add_argument("--math500_n", type=int, default=200)
    parser.add_argument("--rg_per_task", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=16)
    args = parser.parse_args()

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    results = []
    for mp in args.models:
        results.append(
            evaluate_model(
                mp,
                gsm_n=args.gsm_n,
                math500_n=args.math500_n,
                rg_per_task=args.rg_per_task,
                batch_size=args.batch_size,
            )
        )
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nRisultati salvati in {args.out}")


if __name__ == "__main__":
    main()
