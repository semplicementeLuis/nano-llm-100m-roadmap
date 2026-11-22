import json
import os
import re
import torch
from datasets import Dataset, concatenate_datasets, load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.trainer_utils import get_last_checkpoint
from trl import GRPOConfig, GRPOTrainer
from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse, verify
import reasoning_gym

SFT_DIR = "./ckpts/nano_100m_sft"
OUT_DIR = "./ckpts/nano_100m_grpo"
os.makedirs(OUT_DIR, exist_ok=True)

tok = AutoTokenizer.from_pretrained(SFT_DIR)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
if not tok.chat_template:
    tok.chat_template = (
        "{% for m in messages %}"
        "{{ '<|im_start|>' + m['role'] + '\n' + m['content'] + '<|im_end|>\n' }}"
        "{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
    )

# 1. Costruzione dataset verificabile (Math + Reasoning-Gym) con filtro prompt <= 512 token
gsm = load_dataset("openai/gsm8k", "main", split="train").map(
    lambda r: {
        "prompt": [{"role": "user", "content": f"Solve step by step and put your final answer in \\boxed{{}}:\n{r['question']}"}],
        "answer": r["answer"].split("####")[-1].strip(),
        "task_type": "math",
        "rg_name": "",
        "entry_json": "{}",
    }
)
gsm = gsm.remove_columns([c for c in gsm.column_names if c not in {"prompt", "answer", "task_type", "rg_name", "entry_json"}])

hendrycks_alg = load_dataset("EleutherAI/hendrycks_math", "algebra", split="train").map(
    lambda r: {
        "prompt": [{"role": "user", "content": f"Solve step by step and put your final answer in \\boxed{{}}:\n{r['problem']}"}],
        "answer": r["solution"],
        "task_type": "math",
        "rg_name": "",
        "entry_json": "{}",
    }
)
hendrycks_alg = hendrycks_alg.remove_columns([c for c in hendrycks_alg.column_names if c not in {"prompt", "answer", "task_type", "rg_name", "entry_json"}])

rg_items = []
for name in ["propositional_logic", "syllogism", "zebra_puzzles", "knights_knaves"]:
    for item in reasoning_gym.create_dataset(name, size=1000, seed=123):
        rg_items.append({
            "prompt": [{"role": "user", "content": f"Solve carefully and end with \\boxed{{answer}}:\n{item['question']}"}],
            "answer": str(item["answer"]),
            "task_type": "rg",
            "rg_name": name,
            "entry_json": json.dumps(item),
        })

grpo_ds = concatenate_datasets([gsm, hendrycks_alg, Dataset.from_list(rg_items)]).shuffle(seed=42)
grpo_ds = grpo_ds.filter(
    lambda r: len(tok.apply_chat_template(r["prompt"], tokenize=True, add_generation_prompt=True, return_dict=False)) <= 512
)

# 2. Reward combinata: math_verify (#### + \boxed{}) + reasoning_gym.get_score_answer_fn
RG_SCORERS = {n: reasoning_gym.get_score_answer_fn(n) for n in ["propositional_logic", "syllogism", "zebra_puzzles", "knights_knaves"]}


def extract_boxed_or_tail(text: str) -> str:
    m = re.findall(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", text)
    if m:
        return m[-1].strip()
    if "####" in text:
        return text.split("####")[-1].strip()
    return text.strip().splitlines()[-1].strip() if text.strip() else ""


def combined_reward_func(completions, answer, task_type, rg_name, entry_json, **kwargs):
    rewards = []
    for comp, gold, ttype, rname, ej in zip(completions, answer, task_type, rg_name, entry_json):
        text = comp[0]["content"] if isinstance(comp, list) else comp
        fmt_bonus = 0.1 if "\\boxed{" in text else 0.0
        try:
            if ttype == "rg" and rname in RG_SCORERS:
                pred_clean = extract_boxed_or_tail(text)
                score = float(RG_SCORERS[rname](answer=pred_clean, entry=json.loads(ej)))
                rewards.append(score + fmt_bonus)
            else:
                gold_p = parse(gold, extraction_config=[LatexExtractionConfig(), ExprExtractionConfig()])
                pred_p = parse(text, extraction_config=[LatexExtractionConfig(), ExprExtractionConfig()])
                rewards.append((1.0 if verify(gold_p, pred_p) else 0.0) + fmt_bonus)
        except Exception:
            rewards.append(fmt_bonus)
    return rewards


# 3. GRPOConfig conforme a trl==1.18.2 (senza max_prompt_length e use_liger_loss!)
MAX_STEPS = int(os.environ.get("MAX_STEPS", "1200"))
cfg = GRPOConfig(
    output_dir=OUT_DIR,
    bf16=True,
    learning_rate=1e-5,
    max_steps=MAX_STEPS,
    num_generations=8,
    max_completion_length=512,
    per_device_train_batch_size=8,
    gradient_accumulation_steps=4,
    gradient_checkpointing=True,
    use_liger_kernel=True,
    save_steps=200,
    save_total_limit=3,
    logging_steps=10,
)

model = AutoModelForCausalLM.from_pretrained(SFT_DIR, dtype=torch.bfloat16)
if hasattr(model, "model") and getattr(model, "base_model_prefix", None) != "model":
    model.base_model_prefix = "model"

trainer = GRPOTrainer(
    model=model,
    args=cfg,
    train_dataset=grpo_ds,
    processing_class=tok,
    reward_funcs=combined_reward_func,
)
last_ckpt = get_last_checkpoint(OUT_DIR)
if last_ckpt is not None:
    print(f"Ripresa automatica dal checkpoint: {last_ckpt}")
trainer.train(resume_from_checkpoint=last_ckpt)
trainer.save_model(OUT_DIR)
tok.save_pretrained(OUT_DIR)
print(f"Fase 2.3 GRPO completata! Modello salvato in: {OUT_DIR}")
