"""
Benchmark inferenza locale su Mac Mini M4 (16GB UMA, Apple Silicon MPS) o CUDA/CPU
per il modello Recurrent-Depth + Adaptive Halting (85,482,113 parametri).

Uso su Mac Mini M4:
  python3 scripts/bench_mac_m4.py --ckpt ./ckpts/recurrent_85m_grpo_adaptive
"""
import argparse
import platform
import time

import torch
from transformers import AutoTokenizer

from recurrent_mobilellm import RecurrentMobileLLM


def pick_device():
    if torch.cuda.is_available():
        return "cuda", torch.bfloat16
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        # Su Apple Silicon M4 float16 / bfloat16 su MPS
        return "mps", torch.float16
    return "cpu", torch.float32


def sync(device: str):
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default="./ckpts/recurrent_85m_grpo_adaptive")
    parser.add_argument("--n_tokens", type=int, default=128)
    args = parser.parse_args()

    device, dtype = pick_device()
    print(f"Host: {platform.machine()} ({platform.system()}) | Device: {device} | Dtype: {dtype}")

    tok = AutoTokenizer.from_pretrained(args.ckpt)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = RecurrentMobileLLM.from_pretrained_recurrent(args.ckpt, dtype=dtype, device=device).eval()
    total_p, added_p = model.count_parameters()
    print(f"Modello: {args.ckpt} | Params: {total_p:,} (+{added_p:,} recurrent, <= 100M OK)")

    prompt = tok.apply_chat_template(
        [{"role": "user", "content": "Solve step by step and put your final answer in \\boxed{}:\nIf 3x + 7 = 22, find x."}],
        tokenize=False,
        add_generation_prompt=True,
    )
    inp = tok(prompt, return_tensors="pt").to(device)

    for mode, k, adaptive in [("K=1", 1, False), ("K=2", 2, False), ("K=4", 4, False), ("K=8", 8, False), ("Adaptive", 8, True)]:
        # Warmup
        _ = model.generate_recurrent(
            inp["input_ids"], inp["attention_mask"], max_new_tokens=16,
            num_loops=k, adaptive=adaptive, do_sample=False, eos_token_id=None, use_cache=True,
        )
        sync(device)
        t0 = time.perf_counter()
        out, chosen_k = model.generate_recurrent(
            inp["input_ids"], inp["attention_mask"], max_new_tokens=args.n_tokens,
            num_loops=k, adaptive=adaptive, do_sample=False, eos_token_id=None, use_cache=True,
        )
        sync(device)
        dt = time.perf_counter() - t0
        gen_len = out.shape[1] - inp["input_ids"].shape[1]
        tps = gen_len / max(dt, 1e-6)
        print(f"  [{mode:8s}] chosen_K={chosen_k} | {gen_len} tok in {dt:.2f}s -> {tps:.1f} tok/s")

    # Stampa anche una generazione reale completa in modalita' Adaptive
    out, chosen_k = model.generate_recurrent(
        inp["input_ids"], inp["attention_mask"], max_new_tokens=256,
        num_loops=8, adaptive=True, do_sample=False,
        eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id, use_cache=True,
    )
    ans = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
    print(f"\n--- Sample Output (Adaptive, K={chosen_k}) ---\n{ans}")


if __name__ == "__main__":
    main()
