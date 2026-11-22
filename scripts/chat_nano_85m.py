"""
Chat interattiva da terminale con Nano-LLM Recurrent-Depth (85.48M params).

Uso:
  python3 scripts/chat_nano_85m.py --k 4        # GSM8K / math multi-step (42L eff.)
  python3 scripts/chat_nano_85m.py --k 2        # Logica veloce (24L eff.)
  python3 scripts/chat_nano_85m.py --adaptive   # Adaptive Halting
"""
import argparse
import time
import torch
from transformers import AutoTokenizer
from recurrent_mobilellm import RecurrentMobileLLM


def pick_device():
    if torch.cuda.is_available():
        return "cuda", torch.bfloat16
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps", torch.float16
    return "cpu", torch.float32


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default="./ckpts/nano_85m_chat_math")
    parser.add_argument("--k", type=int, default=2, choices=[1, 2, 4, 8])
    parser.add_argument("--adaptive", action="store_true")
    parser.add_argument("--max_tokens", type=int, default=384)
    args = parser.parse_args()

    device, dtype = pick_device()
    tok = AutoTokenizer.from_pretrained(args.ckpt)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = RecurrentMobileLLM.from_pretrained_recurrent(args.ckpt, dtype=dtype, device=device).eval()
    total_p, _ = model.count_parameters()
    mode_str = "ADAPTIVE (1..8)" if args.adaptive else f"FIXED K={args.k} ({3 + 9*args.k + 3}L eff.)"
    print(f"\nNano-LLM Recurrent-Depth pronto ({total_p:,} params | {device} | {mode_str})")
    print("Scrivi un problema di matematica/logica in inglese (oppure 'exit' per uscire).\n")

    while True:
        try:
            q = input("Tu > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nCiao!")
            break
        if not q or q.lower() in {"exit", "quit"}:
            break

        prompt = tok.apply_chat_template(
            [{"role": "user", "content": q}],
            tokenize=False,
            add_generation_prompt=True,
        )
        inp = tok(prompt, return_tensors="pt").to(device)
        eos_ids = getattr(model.base_model.generation_config, "eos_token_id", tok.eos_token_id)
        t0 = time.perf_counter()
        out, used_k = model.generate_recurrent(
            inp["input_ids"],
            inp["attention_mask"],
            max_new_tokens=args.max_tokens,
            num_loops=args.k,
            adaptive=args.adaptive,
            do_sample=False,
            repetition_penalty=1.15,
            eos_token_id=eos_ids,
            pad_token_id=tok.pad_token_id,
            use_cache=True,
        )
        dt = time.perf_counter() - t0
        gen_toks = out.shape[1] - inp["input_ids"].shape[1]
        ans = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
        print(f"\nNano-85M [K={used_k}, {gen_toks} tok in {dt:.2f}s = {gen_toks/max(dt,1e-6):.1f} tok/s]:\n{ans}\n")


if __name__ == "__main__":
    main()
