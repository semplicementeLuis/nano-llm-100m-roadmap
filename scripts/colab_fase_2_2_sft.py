import os
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.trainer_utils import get_last_checkpoint
from trl import SFTConfig, SFTTrainer

MODEL_PATH = "/content/drive/MyDrive/nano_llm_ckpt/mobilellm_85m_trimmed"
SHARD_PATH = "/content/drive/MyDrive/nano_llm_ckpt/data_shards/sft_train.parquet"
OUT_DIR = "/content/drive/MyDrive/nano_llm_ckpt/nano_100m_sft"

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

cfg = SFTConfig(
    output_dir=OUT_DIR,
    bf16=True,
    max_length=2048,
    packing=True,
    per_device_train_batch_size=8,
    gradient_accumulation_steps=4,
    num_train_epochs=2,
    learning_rate=5e-5,
    lr_scheduler_type="cosine",
    warmup_steps=0.05,
    gradient_checkpointing=True,
    use_liger_kernel=True,
    save_strategy="steps",
    save_steps=250,
    save_total_limit=2,
    logging_steps=20,
)

model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, dtype=torch.bfloat16)
trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok)

last_ckpt = get_last_checkpoint(OUT_DIR)
if last_ckpt is not None:
    print(f"Ripresa automatica dal checkpoint: {last_ckpt}")
trainer.train(resume_from_checkpoint=last_ckpt)
trainer.save_model(OUT_DIR)
tok.save_pretrained(OUT_DIR)
print(f"Fase 2.2 SFT completata! Modello salvato in: {OUT_DIR}")
