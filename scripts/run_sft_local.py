import os
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.trainer_utils import get_last_checkpoint
from trl import SFTConfig, SFTTrainer

MODEL_PATH = os.environ.get("MODEL_PATH", "./ckpts/mobilellm_85m_trimmed")
SHARD_PATH = os.environ.get("SHARD_PATH", "./data_shards/sft_train.parquet")
OUT_DIR = os.environ.get("OUT_DIR", "./ckpts/nano_100m_sft")
# ~131M token packed (2000 step * 32 seq * 2048 tok); modificabile via env MAX_STEPS
MAX_STEPS = int(os.environ.get("MAX_STEPS", "2000"))

os.makedirs(OUT_DIR, exist_ok=True)

tok = AutoTokenizer.from_pretrained(MODEL_PATH)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
if not tok.chat_template:
    tok.chat_template = (
        "{% for m in messages %}"
        "{{ '<|im_start|>' + m['role'] + '\n' + m['content'] + '<|im_end|>\n' }}"
        "{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
    )

ds = load_dataset("parquet", data_files=SHARD_PATH, split="train")

# Configurazione sicura ed efficiente per RTX 3060 Ti (8.0 GiB, ~2.5-3.1 GiB VRAM di picco)
cfg = SFTConfig(
    output_dir=OUT_DIR,
    bf16=True,
    max_length=2048,
    packing=True,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=8,   # batch effettivo = 32 seq = 65,536 tok/step
    max_steps=MAX_STEPS,
    learning_rate=5e-5,
    lr_scheduler_type="cosine",
    warmup_steps=0.05,
    gradient_checkpointing=True,
    use_liger_kernel=True,
    save_strategy="steps",
    save_steps=250,
    save_total_limit=3,
    logging_steps=20,
    dataloader_num_workers=4,
)

model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, dtype=torch.bfloat16)
# Workaround bug transformers/trl su Llama4ForCausalLM: base_model_prefix='language_model' punta a self,
# mentre il backbone effettivo (che restituisce last_hidden_state) e' 'model'.
if hasattr(model, "model") and getattr(model, "base_model_prefix", None) != "model":
    model.base_model_prefix = "model"
n_params = sum(p.numel() for p in set(model.parameters()))
assert n_params <= 100_000_000, f"Superato limite 100M: {n_params:,}"
print(f"Avvio Recovery SFT locale (0 CUs) su {MODEL_PATH} ({n_params:,} params, max_steps={MAX_STEPS})...")

trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok)

last_ckpt = get_last_checkpoint(OUT_DIR)
if last_ckpt is not None:
    print(f"Ripresa automatica dal checkpoint: {last_ckpt}")
trainer.train(resume_from_checkpoint=last_ckpt)
trainer.save_model(OUT_DIR)
tok.save_pretrained(OUT_DIR)
print(f"Fase 1B Recovery SFT completata! Modello salvato in: {OUT_DIR}")
