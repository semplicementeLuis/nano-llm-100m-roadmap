import collections
import json
import os
import shutil
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from ai_model_explorer._tok import read_file as ame_read_tok
from ai_model_explorer._trim import trim_tokenizer_json
from ai_model_explorer.model import Model as AMEModel

SRC_DIR = os.environ.get(
    "SRC_DIR",
    "/content/drive/MyDrive/nano_llm_ckpt/gkd_pretrim"
    if os.path.exists("/content/drive/MyDrive/nano_llm_ckpt/gkd_pretrim")
    else "./ckpts/gkd_pretrim",
)
OUT_DIR = os.environ.get(
    "OUT_DIR",
    "/content/drive/MyDrive/nano_llm_ckpt/mobilellm_85m_trimmed"
    if os.path.exists("/content/drive/MyDrive/nano_llm_ckpt")
    else "./ckpts/mobilellm_85m_trimmed",
)
SFT_PARQUET = os.environ.get(
    "SFT_PARQUET",
    "/content/drive/MyDrive/nano_llm_ckpt/data_shards/sft_train.parquet"
    if os.path.exists("/content/drive/MyDrive/nano_llm_ckpt/data_shards/sft_train.parquet")
    else "./data_shards/sft_train.parquet",
)
TARGET_VOCAB = 32_768

os.makedirs(OUT_DIR, exist_ok=True)
tok_path = os.path.join(SRC_DIR, "tokenizer.json")
with open(tok_path, encoding="utf-8") as f:
    raw_tj = json.load(f)

ame_tok = ame_read_tok(tok_path)
n_vocab = len(ame_tok.pieces)
added_ids = {a["id"] for a in (raw_tj.get("added_tokens") or [])}

# 1. Whitelist obbligatoria: special tokens, singoli caratteri/byte, ASCII stampabile, math & LaTeX
MATH_WHITELIST = {
    "\\frac", "\\sqrt", "\\boxed", "\\cdot", "\\times", "\\div", "\\pm", "\\leq", "\\geq",
    "\\neq", "\\approx", "\\sum", "\\prod", "\\int", "\\infty", "\\pi", "\\theta", "\\alpha",
    "\\beta", "\\Delta", "\\text", "\\left", "\\right", "\\begin", "\\end", "####", "=>", "<=", ">=", "!=",
}
mandatory = set(added_ids)
for i, piece in enumerate(ame_tok.pieces):
    clean = piece.replace("\u2581", "").replace("\u0120", "")
    if len(clean) <= 1 or clean in MATH_WHITELIST:
        mandatory.add(i)
    elif all(32 <= ord(ch) < 127 or ch in "≤≥≠≈±×÷√π∑∏∞∈∉∀∃∧∨¬→↔" for ch in clean) and len(clean) <= 3:
        mandatory.add(i)

# 2. Conteggio frequenze su corpus di calibrazione (50% math/logic + 30% FineWeb-Edu + 20% python-edu)
enc = ame_tok.encoder()
counts = collections.Counter()
sft_sample = load_dataset("parquet", data_files=SFT_PARQUET, split="train[:20000]")
for row in sft_sample:
    for m in row["messages"]:
        counts.update(enc(m["content"]))
fw_sample = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
for idx, row in enumerate(fw_sample):
    if idx >= 12000:
        break
    counts.update(enc(row["text"][:2000]))

# Filtra candidati ASCII/math/code con merge closure sicura
ranked = [
    i for i, _ in counts.most_common()
    if i not in mandatory and all(ord(c) < 256 or c in "≤≥≠≈±×÷√π∑∏∞∈∉∀∃∧∨¬→↔\u0120\u2581" for c in ame_tok.pieces[i])
]

# 3. Ricerca binaria top-K + chiusura ricorsiva merge BPE (Model._close_merges) fino a esattamente 32,768
lo, hi = 0, len(ranked)
best_keep, _ = AMEModel._close_merges(ame_tok, [i in mandatory for i in range(n_vocab)])
assert sum(best_keep) <= TARGET_VOCAB, f"Mandatory + closure supera {TARGET_VOCAB}: {sum(best_keep)}"

while lo <= hi:
    mid = (lo + hi) // 2
    cand = [i in mandatory for i in range(n_vocab)]
    for tid in ranked[:mid]:
        cand[tid] = True
    closed, _ = AMEModel._close_merges(ame_tok, cand)
    if sum(closed) <= TARGET_VOCAB:
        best_keep = closed
        lo = mid + 1
    else:
        hi = mid - 1

# Riempimento esatto degli slot residui con token foglia (tutti i padri gia' inclusi)
parents = ame_tok.merge_parents()
for tid in ranked + [i for i in range(n_vocab) if i not in mandatory]:
    if sum(best_keep) >= TARGET_VOCAB:
        break
    if not best_keep[tid] and all(best_keep[p] for p in parents.get(tid, ())):
        best_keep[tid] = True

new_tj, kept_ids = trim_tokenizer_json(raw_tj, best_keep)
assert len(kept_ids) == TARGET_VOCAB, f"Attesi {TARGET_VOCAB}, ottenuti {len(kept_ids)}"

# 4. Salvataggio tokenizer rimappato e slicing tied embeddings su Llama4ForCausalLM
id_map = {old: new for new, old in enumerate(kept_ids)}


def remap_id(val):
    if isinstance(val, int):
        return id_map.get(val)
    if isinstance(val, list):
        mapped = [id_map[x] for x in val if x in id_map]
        return mapped if mapped else None
    return val


for extra_file in ("special_tokens_map.json", "chat_template.jinja"):
    src_f = os.path.join(SRC_DIR, extra_file)
    if os.path.exists(src_f):
        shutil.copy2(src_f, os.path.join(OUT_DIR, extra_file))

tc_src = os.path.join(SRC_DIR, "tokenizer_config.json")
if os.path.exists(tc_src):
    with open(tc_src, encoding="utf-8") as f:
        tc = json.load(f)
    if isinstance(tc.get("added_tokens_decoder"), dict):
        tc["added_tokens_decoder"] = {
            str(id_map[int(old_id)]): tok_meta
            for old_id, tok_meta in tc["added_tokens_decoder"].items()
            if int(old_id) in id_map
        }
    for k in ("bos_token_id", "eos_token_id", "pad_token_id", "unk_token_id"):
        if k in tc and tc[k] is not None:
            tc[k] = remap_id(tc[k])
    with open(os.path.join(OUT_DIR, "tokenizer_config.json"), "w", encoding="utf-8") as f:
        json.dump(tc, f, ensure_ascii=False, indent=2)

with open(os.path.join(OUT_DIR, "tokenizer.json"), "w", encoding="utf-8") as f:
    json.dump(new_tj, f, ensure_ascii=False)
with open(os.path.join(OUT_DIR, "kept_ids.json"), "w") as f:
    json.dump(kept_ids, f)

model = AutoModelForCausalLM.from_pretrained(SRC_DIR, dtype=torch.bfloat16)
keep_t = torch.tensor(kept_ids, dtype=torch.long)
emb = model.get_input_embeddings()
emb.weight = torch.nn.Parameter(emb.weight.data[keep_t].clone())
emb.num_embeddings = TARGET_VOCAB
head = model.get_output_embeddings()
if head is not None and head.weight.data_ptr() != emb.weight.data_ptr():
    head.weight = torch.nn.Parameter(head.weight.data[keep_t].clone())
    head.out_features = TARGET_VOCAB
model.config.vocab_size = TARGET_VOCAB
for attr in ["bos_token_id", "eos_token_id", "pad_token_id"]:
    val = getattr(model.config, attr, None)
    if val is not None:
        setattr(model.config, attr, remap_id(val))
    if getattr(model, "generation_config", None) is not None:
        gval = getattr(model.generation_config, attr, None)
        if gval is not None:
            setattr(model.generation_config, attr, remap_id(gval))
model.tie_weights()
model.save_pretrained(OUT_DIR)

# 5. Verifica finale vincolo <= 100M, esatto len(new_tok) == 32,768 e round-trip LaTeX
reloaded = AutoModelForCausalLM.from_pretrained(OUT_DIR, dtype=torch.bfloat16)
total_params = sum(p.numel() for p in set(reloaded.parameters()))
assert reloaded.config.vocab_size == TARGET_VOCAB
assert total_params == 85_247_424, f"Attesi 85,247,424, ottenuti {total_params:,}"
new_tok = AutoTokenizer.from_pretrained(OUT_DIR)
assert len(new_tok) == TARGET_VOCAB, f"Attesi {TARGET_VOCAB}, ottenuti {len(new_tok)}"
assert new_tok.chat_template is not None, "chat_template mancante dopo vocab trim!"
sample_expr = r"Solve \frac{3x + \sqrt{16}}{2} \leq 10 => \boxed{x \leq \frac{16}{3}}"
assert new_tok.decode(new_tok.encode(sample_expr), skip_special_tokens=True) == sample_expr
print(f"OK! {OUT_DIR}: vocab_size={reloaded.config.vocab_size}, total_params={total_params:,}")
