import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from math_verify import parse, verify

MODELS = [
    "facebook/MobileLLM-R1.5-140M",
    "facebook/MobileLLM-R1-140M-base",
]

ds = load_dataset("openai/gsm8k", "main", split="test[:100]")


def extract_gold(answer_str: str) -> str:
    if "####" in answer_str:
        return answer_str.split("####")[-1].strip()
    return answer_str.strip()


for model_id in MODELS:
    print(f"\n=== Smoke Test (100 GSM8K): {model_id} ===")
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if not tok.chat_template:
        tok.chat_template = (
            "{% for m in messages %}"
            "{{ '<|im_start|>' + m['role'] + '\n' + m['content'] + '<|im_end|>\n' }}"
            "{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
        )

    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, device_map="cuda"
    )
    model.eval()

    correct = 0
    for i, row in enumerate(ds):
        prompt = tok.apply_chat_template(
            [{"role": "user", "content": row["question"] + "\nPut your final answer in \\boxed{}."}],
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = tok(prompt, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=256,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
            )
        gen = tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        gold = extract_gold(row["answer"])
        try:
            if verify(parse(f"\\boxed{{{gold}}}"), parse(gen)):
                correct += 1
        except Exception:
            pass
        if (i + 1) % 25 == 0:
            print(f"  [{i+1}/100] acc parziale: {correct}/{i+1}")

    print(f"RISULTATO {model_id}: {correct}/100 ({correct}%)")
    del model
    torch.cuda.empty_cache()
