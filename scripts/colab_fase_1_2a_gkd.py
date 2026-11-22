import os
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.trainer_utils import get_last_checkpoint
from trl.experimental.gkd import GKDConfig, GKDTrainer

STUDENT_PATH = "facebook/MobileLLM-R1.5-140M"
TEACHER_PATH = "facebook/MobileLLM-R1.5-950M"
SHARD_PATH = "/content/drive/MyDrive/nano_llm_ckpt/data_shards/gkd_train.parquet"
OUT_DIR = "/content/drive/MyDrive/nano_llm_ckpt/gkd_pretrim"

os.makedirs(OUT_DIR, exist_ok=True)

tok = AutoTokenizer.from_pretrained(STUDENT_PATH)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
if not tok.chat_template:
    tok.chat_template = (
        "{% for m in messages %}"
        "{{ '<|im_start|>' + m['role'] + '\n' + m['content'] + '<|im_end|>\n' }}"
        "{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
    )

train_ds = load_dataset("parquet", data_files=SHARD_PATH, split="train")

cfg = GKDConfig(
    output_dir=OUT_DIR,
    bf16=True,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8,
    max_length=1024,
    max_new_tokens=256,
    lmbda=0.25,
    beta=0.5,
    temperature=0.9,
    learning_rate=2e-5,
    lr_scheduler_type="cosine",
    warmup_steps=0.05,
    max_steps=12200,
    gradient_checkpointing=False,
    save_strategy="steps",
    save_steps=250,
    save_total_limit=2,
    logging_steps=20,
    teacher_model_init_kwargs={"dtype": "bfloat16"},
)

student = AutoModelForCausalLM.from_pretrained(STUDENT_PATH, dtype=torch.bfloat16)
trainer = GKDTrainer(
    model=student,
    teacher_model=TEACHER_PATH,
    args=cfg,
    train_dataset=train_ds,
    processing_class=tok,
)

last_ckpt = get_last_checkpoint(OUT_DIR)
if last_ckpt is not None:
    print(f"Ripresa automatica dal checkpoint: {last_ckpt}")
trainer.train(resume_from_checkpoint=last_ckpt)
trainer.save_model(OUT_DIR)
tok.save_pretrained(OUT_DIR)
print(f"Fase 1.2A completata! Modello salvato in: {OUT_DIR}")
