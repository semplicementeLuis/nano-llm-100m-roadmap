from pathlib import Path
from datasets import Dataset, concatenate_datasets, load_dataset
from transformers import AutoTokenizer
import reasoning_gym

MODEL_ID = "facebook/MobileLLM-R1.5-140M"
OUT_DIR = Path("./data_shards")
OUT_DIR.mkdir(parents=True, exist_ok=True)

print(f"Caricamento tokenizer: {MODEL_ID}")
tok = AutoTokenizer.from_pretrained(MODEL_ID)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
if not tok.chat_template:
    tok.chat_template = (
        "{% for m in messages %}"
        "{{ '<|im_start|>' + m['role'] + '\n' + m['content'] + '<|im_end|>\n' }}"
        "{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
    )


def to_msg(user_text: str, assistant_text: str) -> dict:
    return {
        "messages": [
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": assistant_text},
        ]
    }


print("1/5 Caricamento EleutherAI/hendrycks_math (7 configurazioni, split train)...")
MATH_CONFIGS = [
    "algebra",
    "counting_and_probability",
    "geometry",
    "intermediate_algebra",
    "number_theory",
    "prealgebra",
    "precalculus",
]
math_train = concatenate_datasets(
    [load_dataset("EleutherAI/hendrycks_math", cfg, split="train") for cfg in MATH_CONFIGS]
).map(
    lambda r: to_msg(r["problem"], r["solution"]),
    remove_columns=["problem", "level", "type", "solution"],
)

print("2/5 Generazione open-thought/reasoning-gym...")
rg_rows = []
for task_name in ["propositional_logic", "syllogism", "zebra_puzzles", "knights_knaves"]:
    rg_ds = reasoning_gym.create_dataset(task_name, size=5000, seed=42)
    for item in rg_ds:
        ans = (
            item["answer"]
            if item.get("answer") is not None
            else item.get("metadata", {}).get("example_answer")
        )
        if ans is None:
            continue
        rg_rows.append(to_msg(item["question"], f"\\boxed{{{ans}}}"))
rg_hf = Dataset.from_list(rg_rows)

print("3/5 Caricamento nvidia/OpenMathInstruct-2 (train_1M[:200000])...")
omi2 = load_dataset("nvidia/OpenMathInstruct-2", split="train_1M[:200000]").map(
    lambda r: to_msg(r["problem"], r["generated_solution"]),
    remove_columns=["problem", "generated_solution", "expected_answer", "problem_source"],
)

print("4/5 Caricamento microsoft/orca-math-word-problems-200k (train[:150000])...")
orca = load_dataset("microsoft/orca-math-word-problems-200k", split="train[:150000]").map(
    lambda r: to_msg(r["question"], r["answer"]),
    remove_columns=["question", "answer"],
)

print("5/5 Caricamento project-numina/NuminaMath-1.5 (train[:150000])...")
numina = (
    load_dataset("project-numina/NuminaMath-1.5", split="train[:150000]")
    .filter(lambda r: r.get("solution") and r.get("problem_is_valid") != "No")
    .map(lambda r: to_msg(r["problem"], r["solution"]))
)
numina = numina.remove_columns([c for c in numina.column_names if c != "messages"])

merged = concatenate_datasets([math_train, rg_hf, omi2, orca, numina]).shuffle(seed=42)
print(f"Totale esempi uniti prima del filtro lunghezza: {len(merged):,}")


def within_len(row, max_tok: int) -> bool:
    txt = tok.apply_chat_template(
        row["messages"], tokenize=False, add_generation_prompt=False
    )
    return len(tok(txt, add_special_tokens=False)["input_ids"]) <= max_tok


sft_ds = merged.filter(lambda r: within_len(r, 1536), num_proc=8)
gkd_ds = sft_ds.filter(lambda r: within_len(r, 1024), num_proc=8)

sft_path = OUT_DIR / "sft_train.parquet"
gkd_path = OUT_DIR / "gkd_train.parquet"
sft_ds.to_parquet(str(sft_path))
gkd_ds.to_parquet(str(gkd_path))
print(f"Salvati shard: SFT={len(sft_ds):,} ({sft_path}) | GKD={len(gkd_ds):,} ({gkd_path})")
