# 02 — Catalogo Completo delle Risorse Verificate e Protocollo di Valutazione Oggettivo

Questo documento soddisfa il requisito **R2**: fornisce un inventario completo, privo di segnaposto generici, con identificativi esatti, URL primari e licenze SPDX verificate al `2026-11-20` su Hugging Face Hub API, PyPI e GitHub, insieme al protocollo di valutazione deterministico a 4 livelli con soglie numeriche di successo.

---

## 1. Avvisi Critici su Licenze, Gating e Integrità dei Dataset

Prima di avviare i download, vanno applicate quattro regole operative verificate direttamente sulle API Hugging Face:

1. **`hendrycks/competition_math` è DISABILITATO (`disabled=True`):** non utilizzare questo ID negli script perché fallisce il download. Usare sempre **`EleutherAI/hendrycks_math`** (`7,500` train / `5,000` test, `MIT`) e **`HuggingFaceH4/MATH-500`** (`500` test, `MIT`).
2. **Segregazione rigorosa delle licenze (`Commercial-Clean` vs `Eval-Only NC-SA`):**
   - Lo stack `SmolLM2` (`Apache-2.0`) consente pesi finali **100% utilizzabili anche commercialmente** solo se si escludono dal training i dataset Non-Commercial / ShareAlike: **`K-and-K/knights-and-knaves`** (`cc-by-nc-sa-4.0`), **`EleutherAI/asdiv`** (`CC-BY-NC-4.0`) e **`LogiQA 2.0`** (`datatune/LogiQA2.0` / `baber/logiqa2`, la cui licenza upstream dei creatori è `CC-BY-NC-SA-4.0` nonostante tag discordanti su mirror HF). Questi tre dataset vanno confinati **esclusivamente alla valutazione (Eval-Only)**.
   - Per il training su puzzle logici e deduttivi in modo **100% commerciale-pulito (`Apache-2.0`)**, sostituire Knights & Knaves / Zebra privati con **`open-thought/reasoning-gym`** (`Apache-2.0`).
   - Sul **Track Primario (`MobileLLM-R1.5`)**, i pesi base sono già sotto `FAIR Noncommercial Research License v1` (coerente con lo scopo di vetrina tecnica non commerciale dichiarato dall'utente, ma incompatibile con uso commerciale).
3. **Filtro lunghezza tracce CoT (`<= 1024–2048` token):** dataset come `open-r1/OpenR1-Math-220k` e `nvidia/OpenMathReasoning` contengono tracce lunghe `4k–16k` token. Un modello `<= 100M` addestrato in 3 giorni va in collasso/troncamento su tracce eccessivamente prolisse: filtrare o troncare in modo pulito a `<= 1024–2048` token e privilegiare `nvidia/OpenMathInstruct-2`, `microsoft/orca-math-word-problems-200k` e `project-numina/NuminaMath-CoT`.
4. **Accesso ai repository Gated:**
   - **`gated="manual"` (richiede approvazione umana Meta/Google):** `facebook/MobileLLM-R1*`, `facebook/MobileLLM-R1.5*`, `google/gemma-3-270m*`.
   - **`gated=auto` (accettazione istantanea via click + `HF_TOKEN`):** `SynthLabsAI/Big-Math-RL-Verified`, `yale-nlp/FOLIO`.
   - **`allenai/ZebraLogicBench-private` è privato/chiuso:** usare il benchmark pubblico **`WildEval/ZebraLogic`** (licenza non dichiarata nei metadati HF API [`license: None`]; il paper arXiv/pagina progetto indica `CC-BY-4.0` — trattare come **eval-only** per sicurezza).

---

## 2. Catalogo Verificato dei Dataset (Training, Distillazione, Logica & RL)

### 2.1 Dataset Commercially Clean (`Apache-2.0`, `MIT`, `CC-BY-4.0`, `ODC-By 1.0`)

| Nome Risorsa | Exact HF / GitHub ID | URL Verificato | Dimensione Verificata (Righe / Token) | Licenza SPDX Verificata | Ruolo nella Pipeline |
|---|---|---|---|---|---|
| **FineMath** | `HuggingFaceTB/finemath` | https://huggingface.co/datasets/HuggingFaceTB/finemath | `finemath-4plus`: 6,699,493 doc (9.6B tok); `finemath-3plus`: 21,405,610 doc (34B tok); `infiwebmath-3plus`: 13,882,669 doc (20.5B tok) | `odc-by` (ODC-By 1.0) | Math Continued Pre-Training (CPT / healing Fallback `SmolLM2-20L`) |
| **SmolLM Corpus** | `HuggingFaceTB/smollm-corpus` | https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus | `cosmopedia-v2`: 39,134,000 righe; `fineweb-edu-dedup`: 190,168,005 righe (220B tok); `python-edu`: 7,678,448 righe | `odc-by` (ODC-By 1.0) | Replay inglese educativo & codice (15% mix anti-forgetting) |
| **FineWeb-Edu** | `HuggingFaceFW/fineweb-edu` | https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu | `default` train: 1,525,223,056 righe | `odc-by` (ODC-By 1.0) | Replay inglese generale ad alta qualità & corpus per Vocab Trimming |
| **OpenWebMath** | `open-web-math/open-web-math` | https://huggingface.co/datasets/open-web-math/open-web-math | `train`: 6,315,233 doc (56.65 GB text) | `odc-by` + CommonCrawl ToU | Corpus LaTeX/math per CPT e calibrazione vocabolario |
| **OpenMathInstruct-2** | `nvidia/OpenMathInstruct-2` | https://huggingface.co/datasets/nvidia/OpenMathInstruct-2 | `default`: 13,972,791 righe (subset `train_1M`, `train_2M`, `train_5M`) | `cc-by-4.0` | **Primario SFT / GKD prompt+CoT** su matematica inglese |
| **OpenMathReasoning** | `nvidia/OpenMathReasoning` | https://huggingface.co/datasets/nvidia/OpenMathReasoning | `cot`: 3,201,061; `tir`: 1,718,466; `genselect`: 565,620 | `cc-by-4.0` | CoT/TIR matematico avanzato (filtrare lunghezza `<= 1536–2048` tok) |
| **NuminaMath-CoT** | `project-numina/NuminaMath-CoT` *(redirect da `AI-MO/`)* | https://huggingface.co/datasets/project-numina/NuminaMath-CoT | `train`: 859,494 righe; `test`: 100 righe | `apache-2.0` | Step-by-step CoT SFT pulito |
| **NuminaMath-1.5** | `project-numina/NuminaMath-1.5` *(redirect da `AI-MO/`)* | https://huggingface.co/datasets/project-numina/NuminaMath-1.5 | `train`: 896,215 righe | `apache-2.0` | Pool SFT & prompt RL matematico curato |
| **OpenR1-Math-220k** | `open-r1/OpenR1-Math-220k` | https://huggingface.co/datasets/open-r1/OpenR1-Math-220k | `default`: 93,733; `extended`: 131,396; `all`: 225,129 (~12.6 GB) | `apache-2.0` | Tracce verificate stile R1 (filtrare/troncare tracce lunghe!) |
| **Orca-Math-200k** | `microsoft/orca-math-word-problems-200k` | https://huggingface.co/datasets/microsoft/orca-math-word-problems-200k | `train`: 200,035 righe | `mit` | **Ideale per `<=100M`**: word-problem compatti e diretti |
| **MetaMathQA** | `meta-math/MetaMathQA` | https://huggingface.co/datasets/meta-math/MetaMathQA | `train`: 395,000 righe | `mit` | Data augmentation GSM8K/MATH (rephrasing & backward) |
| **Bespoke-Stratos-17k** | `bespokelabs/Bespoke-Stratos-17k` | https://huggingface.co/datasets/bespokelabs/Bespoke-Stratos-17k | `train`: 16,710 righe | `apache-2.0` | SFT compatto ad alto segnale (filtrato per lunghezza) |
| **OpenThoughts-114k** | `open-thoughts/OpenThoughts-114k` | https://huggingface.co/datasets/open-thoughts/OpenThoughts-114k | `train`: 113,957 righe | `apache-2.0` | SFT multi-dominio matematica / logica / codice |
| **Big-Math-RL-Verified** | `SynthLabsAI/Big-Math-RL-Verified` (`gated=auto`) | https://huggingface.co/datasets/SynthLabsAI/Big-Math-RL-Verified | `100K < n < 1M` | `apache-2.0` | Problemi matematici verificabili per **`GRPOTrainer`** |
| **GSM8K (`train` split)** | `openai/gsm8k` | https://huggingface.co/datasets/openai/gsm8k | `main`: 7,473 train / 1,319 test; `socratic`: 7,473 / 1,319 | `mit` | SFT + GRPO RL (**usare SOLO `train`**, mai `test`) |
| **SVAMP** | `ChilleD/SVAMP` | https://huggingface.co/datasets/ChilleD/SVAMP | `train`: 700 righe; `test`: 300 righe | `mit` | Valutazione Tier 1 word-problem puliti (`test`) & SFT (`train`) |
| **Hendrycks MATH (`train` split)** | `EleutherAI/hendrycks_math` *(NO `hendrycks/competition_math`)* | https://huggingface.co/datasets/EleutherAI/hendrycks_math | 7 config; totale 7,500 train / 5,000 test | `mit` | SFT + GRPO RL (**usare SOLO `train`**, mai `test`) |
| **PRM800K** | `openai/prm800k` *(GitHub; mirror HF HTTP 401)* | https://github.com/openai/prm800k | 800K etichette step-level su MATH | `MIT` | Verifica step-level / selezione CoT |
| **FOLIO** | `yale-nlp/FOLIO` (`gated=auto`) / `tasksource/folio` | https://huggingface.co/datasets/yale-nlp/FOLIO | ~1,001 train / ~203 val | `mit` (`yale-nlp`) / `cc` (`tasksource`) | Logica del primo ordine (NLI formale) |
| **ProofWriter** | `tasksource/proofwriter` | https://huggingface.co/datasets/tasksource/proofwriter | `train`: 585,552; `val`: 85,468; `test`: 174,476 | `cc-by-4.0` | Deduzione multi-hop basata su regole (SFT & RL) |
| **LogicBench** | `Mihir3009/LogicBench` *(GitHub; HF 401)* | https://github.com/Mihir3009/LogicBench | 25 pattern (proposizionale, FOL, non-monotona) | `MIT` | Deduzione logica formale (SFT & eval mirata) |
| **PrOntoQA** | `renma/ProntoQA` | https://huggingface.co/datasets/renma/ProntoQA | `n < 1K` | `mit` | Catene deduttive ontologiche sintetiche |
| **Reasoning-Gym** | `open-thought/reasoning-gym` (PyPI `0.1.25`) | https://github.com/open-thought/reasoning-gym | Generazione procedurale illimitata (100+ task con verifier deterministici) | `Apache-2.0` | **Generatore SFT + GRPO RL commerciale-clean** (proposizionale, Zebra, K&K, aritmetica) |
| **Tulu-3 SFT / SmolTalk** | `allenai/tulu-3-sft-mixture`, `HuggingFaceTB/smoltalk` | https://huggingface.co/datasets/HuggingFaceTB/smoltalk | `smoltalk`: 1,043,917 train; `tulu-3`: 100K–1M | `odc-by` / `apache-2.0` | Piccola quota (`5–10%`) per formattazione chat & istruzioni |

### 2.2 Dataset Segregati Eval-Only (`NC` / `NC-SA`)

| Nome Risorsa | Exact HF ID | URL Verificato | Dimensione | Licenza Reale Upstream | Politica d'Uso nel Progetto |
|---|---|---|---|---|---|
| **Knights & Knaves** | `K-and-K/knights-and-knaves` | https://huggingface.co/datasets/K-and-K/knights-and-knaves | `train`: 6,200; `test`: 700 | `cc-by-nc-sa-4.0` | **EVAL-ONLY** (non inserire nei pesi di training; usare `reasoning-gym` per il training) |
| **LogiQA / LogiQA 2.0** | `lucasmccabe/logiqa`, `baber/logiqa2`, `datatune/LogiQA2.0` | https://huggingface.co/datasets/baber/logiqa2 | `logiqa` test: 651; `logiqa2` test: ~1,572 | Upstream **`CC-BY-NC-SA-4.0`** *(tag HF incoerenti)* | **EVAL-ONLY** (`lm-eval`: `logiqa`, `logiqa2`) |
| **ASDiv** | `EleutherAI/asdiv` | https://huggingface.co/datasets/EleutherAI/asdiv | `validation`: 2,305 | `CC-BY-NC-4.0` | **EVAL-ONLY** (`lm-eval`: `asdiv`) |
| **ZebraLogic** | `WildEval/ZebraLogic` | https://huggingface.co/datasets/WildEval/ZebraLogic | `grid_mode`: 1,000 test; `mc_mode`: 3,259 test | Non dichiarata nei metadati HF API (`license: None`); paper arXiv/project indica `CC-BY-4.0` | **EVAL-ONLY** per sicurezza (griglie piccole `2*2`–`3*3` in Tier 2) |

---

## 3. Catalogo Verificato di Modelli Base, Student, Teacher e Tokenizer

| Ruolo | Modello / Exact HF Repo ID | URL Verificato | Parametri Esatti (`safetensors.total`) | Architettura & Vocab (`config.json`) | Gating & Licenza SPDX | Note di Compatibilità |
|---|---|---|---|---|---|---|
| **Student Primario (Pre-Trim)** | `facebook/MobileLLM-R1.5-140M` *(+ smoke check vs `facebook/MobileLLM-R1-140M-base`)* | https://huggingface.co/facebook/MobileLLM-R1.5-140M | **`140,248,512`** (`BF16`; post-trim `V=32,768` -> **`85,247,424`**) | `Llama4ForCausalLM` (`L=15, h=576, ffn=2048, GQA 9/3, use_qk_norm=True, ctx=32k, V=128,256`) | **`gated="manual"`** / `FAIR NC v1` | Richiede approvazione Meta a Ora 0–2; distillare con `GKDTrainer` prima del vocab trim! |
| **Teacher Primario** | `facebook/MobileLLM-R1.5-950M` | https://huggingface.co/facebook/MobileLLM-R1.5-950M | **`949,685,760`** (`BF16`) | `Llama4ForCausalLM` (`L=22, h=1536, ffn=6144, GQA 24/6, V=128,256`) | **`gated="manual"`** / `FAIR NC v1` | Identico tokenizer Llama-3.2 (`128,256`) dello student `140M` -> `GKDTrainer` 1:1. |
| **Student Fallback (Pre-Prune)** | `HuggingFaceTB/SmolLM2-135M` *(ref `-Instruct`)* | https://huggingface.co/HuggingFaceTB/SmolLM2-135M | **`134,515,008`** (`BF16`; 20L prune -> **`99,114,048`**) | `LlamaForCausalLM` (`L=30 -> 20, h=576, ffn=1536, GQA 9/3, ctx=8k, V=49,152`) | **`gated=False`** / `Apache-2.0` | **Zero-Risk Fallback**: `20L` mantiene esatto `V=49,152` e `< 100M` (`99.11M`). |
| **Teacher Fallback (Same-Vocab GKD)** | `HuggingFaceTB/SmolLM2-1.7B-Instruct` *(oppure `360M-Instruct`)* | https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct | **`1,711,376,384`** / `361,821,120` | `LlamaForCausalLM` (`L=24, h=2048, V=49,152`) | **`gated=False`** / `Apache-2.0` | Condivide esattamente il `GPT2Tokenizer` (`49,152`) di `SmolLM2-135M` per `GKDTrainer`. |
| **Teacher Offline CoT / Synthetic Data** | `Qwen/Qwen2.5-Math-7B-Instruct` (`7.62B`) & `Qwen/Qwen2.5-Math-1.5B-Instruct` (`1.54B`) | https://huggingface.co/Qwen/Qwen2.5-Math-7B-Instruct | `7,615,616,512` / `1,543,714,304` | `Qwen2ForCausalLM` (`V=151,936`, `ctx=4096`) | **`gated=False`** / `Apache-2.0` | Generazione CoT / rejection sampling offline (vocab `151,936` incompatibile con GKD diretto su `<=100M`). |
| **Teacher Offline Reasoning** | `Qwen/Qwen3-4B` (`4.02B`), `Qwen/Qwen3-8B` (`8.19B`), `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` (`1.78B`) | https://huggingface.co/Qwen/Qwen3-4B | `4.02B` / `8.19B` / `1,777,088,000` | `Qwen3ForCausalLM` / `Qwen2ForCausalLM` | **`gated=False`** / `Apache-2.0` (`Qwen`), `MIT` (`DeepSeek`) | `1.5B` gira anche su RTX 3060 Ti 8GB; `Qwen3-4B/8B` su Colab L4/A100. |
| **Riferimento Densità Mercato** | `google/gemma-3-270m` (`-it`), `Qwen/Qwen3-0.6B`, `Qwen/Qwen2.5-0.5B-Instruct`, `EleutherAI/pythia-70m-deduped` | https://huggingface.co/Qwen/Qwen3-0.6B | `268.10M` / `751.6M` / `494.03M` / `70.43M` | `Gemma3` / `Qwen3` / `Qwen2` / `GPTNeoX` | `gemma` (`manual`) / `Apache-2.0` (`False`) | Solo benchmark di confronto (tutti `>100M` tranne `Pythia-70M`). |

---

## 4. Catalogo Verificato di Tool, Librerie e Runtime

| Categoria | Libreria / Tool | Exact GitHub / PyPI ID | URL Verificato | Versione PyPI & Licenza SPDX (`2026-11-20`) | Ruolo nella Pipeline |
|---|---|---|---|---|---|
| **Vocab Trimming (Merge-Closure)** | `ai-model-explorer` | `JoesSattes/ai-model-explorer` (PyPI: `ai-model-explorer`) | https://github.com/JoesSattes/ai-model-explorer | PyPI **`1.0.10`** / `MIT` | Espone i primitive BPE merge-closure (`merge_parents`, `_close_merges`, `trim_tokenizer_json`) + helper di slicing per ridurre `tokenizer.json` (`128,256 -> 32,768`) |
| **Core Architecture & Trainer** | `transformers` | `huggingface/transformers` (PyPI: `transformers`) | https://github.com/huggingface/transformers | PyPI **`5.23.0`** / `Apache-2.0` | `Llama4ForCausalLM`, `LlamaForCausalLM`, `AutoTokenizer`, `Trainer` |
| **Post-Training / KD / RL** | `trl` | `huggingface/trl` (PyPI: `trl`) | https://github.com/huggingface/trl | PyPI **`1.18.2`** / `Apache-2.0` | `SFTTrainer`, `trl.experimental.gkd.GKDTrainer`, `GRPOTrainer` (`add_fused_lm_head` integrato in SFT/GRPO) |
| **Kernel Chunked Cross-Entropy** | `liger-kernel` | `linkedin/Liger-Kernel` (PyPI: `liger-kernel`) | https://github.com/linkedin/Liger-Kernel | PyPI **`0.8.5`** / `BSD-2-Clause` | Kernel Liger RMSNorm/RoPE/SwiGLU (`use_liger_kernel=True`); notare che `trl==1.18.2` usa il proprio `add_fused_lm_head` in SFT/GRPO e vieta `fused_linear_cross_entropy=True` |
| **Accelerazione SFT / GRPO** | `unsloth`, `accelerate`, `peft` | `unslothai/unsloth`, `huggingface/accelerate`, `huggingface/peft` | https://github.com/unslothai/unsloth | `unsloth 2026.11.8`, `accelerate 1.16.0`, `peft 0.22.0` / `Apache-2.0` | Speedup kernel NVIDIA su Colab & 3060 Ti; mixed precision BF16/FP16 |
| **Dati & Tokenizzazione** | `datasets`, `tokenizers` | `huggingface/datasets`, `huggingface/tokenizers` | https://github.com/huggingface/datasets | `datasets 5.2.0`, `tokenizers 0.23.3` / `Apache-2.0` | Streaming, packing `S=2048` e validazione tokenizer |
| **Pruning Strutturale (Opzionale)** | `NVIDIA/Model-Optimizer`, `LLM-Pruner` | `NVIDIA/Model-Optimizer`, `horseee/LLM-Pruner` | https://github.com/NVIDIA/Model-Optimizer | `Apache-2.0` | Analisi importanza layer Minitron per depth-pruning `SmolLM2` (`30L -> 20L`) |
| **Rollout Engine & Server** | `vllm` | `vllm-project/vllm` (PyPI: `vllm`) | https://github.com/vllm-project/vllm | PyPI **`0.34.0`** / `Apache-2.0` | Generazione rapida CoT e rollout `GRPOTrainer` / `lighteval` |
| **Quantizzazione & Inferenza RTX/CPU** | `llama.cpp`, `gguf`, `bitsandbytes`, `optimum` | `ggml-org/llama.cpp` (PyPI: `gguf`, `llama-cpp-python`) | https://github.com/ggml-org/llama.cpp | `llama.cpp` `MIT`, `gguf 0.19.0`, `bitsandbytes 0.50.2` `MIT`, `optimum 2.3.0` `Apache-2.0` | Conversione HF -> GGUF (`F16`, `Q8_0`, `Q4_K_M`), `llama-bench` e `llama-server` su RTX 3060 Ti |
| **Inferenza Apple Silicon M4** | `mlx-lm` | `ml-explore/mlx-lm` (PyPI: `mlx-lm`) | https://github.com/ml-explore/mlx-lm | PyPI **`0.32.2`** / `MIT` | Conversione e inferenza Metal nativa su **Mac Mini M4 16GB** |
| **UI Locale Demo** | `ollama` | `ollama/ollama` | https://github.com/ollama/ollama | `MIT` | Serving locale immediato del GGUF per vetrina dimostrativa |
| **Harness & Verifier Eval** | `lm-eval`, `lighteval`, `math-verify`, `reasoning-gym` | `EleutherAI/lm-evaluation-harness`, `huggingface/lighteval`, `huggingface/Math-Verify`, `open-thought/reasoning-gym` | https://github.com/EleutherAI/lm-evaluation-harness | `lm-eval 0.4.13` `MIT`, `lighteval 0.13.0` `MIT`, `math-verify 0.9.0` `Apache-2.0`, `reasoning-gym 0.1.25` `Apache-2.0` | Valutazione oggettiva deterministica e reward simbolica GRPO |

---

## 5. Protocollo di Valutazione Oggettivo (4 Livelli + Soglie Numeriche)

Tutte le valutazioni sul checkpoint finale HF (`BF16`) devono essere eseguite in modo **deterministico** (`temperature=0.0`, `do_sample=False`, `greedy pass@1`, seed fisso) e replicate sui binari quantizzati locali (`GGUF Q8_0` e `MLX 8-bit`/`F16`) per certificare l'assenza di degrado.

### 5.1 Comandi CLI Riproducibili

```bash
# 0. Installazione stack di valutazione verificato
pip install "lm-eval[math,vllm]==0.4.13" "math-verify==0.9.0" "lighteval==0.13.0" "reasoning-gym==0.1.25" "llama-cpp-python==0.3.37"

# 1. Tier 1 & Tier 2 Core (Matematica & Logica su checkpoint BF16 finale <= 100M)
lm_eval --model hf \
  --model_args pretrained=./final_nano_100m,dtype=bfloat16 \
  --tasks gsm8k_cot_zeroshot,gsm8k,minerva_math500,arc_easy,arc_challenge,logiqa2,boolq \
  --apply_chat_template \
  --batch_size auto \
  --output_path ./eval_results/tier1_2_core

# 2. Tier 2 Mirato: BBH Logic & Math (8 subtask formali)
lm_eval --model hf \
  --model_args pretrained=./final_nano_100m,dtype=bfloat16 \
  --tasks bbh_cot_fewshot_boolean_expressions,bbh_cot_fewshot_logical_deduction_three_objects,bbh_cot_fewshot_logical_deduction_five_objects,bbh_cot_fewshot_formal_fallacies,bbh_cot_fewshot_multistep_arithmetic_two,bbh_cot_fewshot_object_counting,bbh_cot_fewshot_date_understanding,bbh_cot_fewshot_penguins_in_a_table \
  --batch_size auto \
  --output_path ./eval_results/tier2_bbh

# 3. Tier 2 Cross-Check simbolico con Lighteval==0.13.0 (sintassi 2-field task|few_shot, chat template in model_args)
lighteval accelerate \
  "model_name=./final_nano_100m,dtype=bfloat16,override_chat_template=True" \
  "gsm8k|5,math_500|0,arc:challenge|0" \
  --output-dir ./eval_results/tier2_lighteval

# 4. Tier 3: General English Regression Sanity Check (verifica assenza collasso linguistico)
lm_eval --model hf \
  --model_args pretrained=./final_nano_100m,dtype=bfloat16 \
  --tasks hellaswag,winogrande,piqa \
  --batch_size auto \
  --output_path ./eval_results/tier3_sanity_english

# 5A. Tier 4 (RTX 3060 Ti): Parita' Generativa GGUF Q8_0 (SOLO task generativi su llama-server!)
# Nota: NON usare local-completions per arc_challenge (llama-server /v1/completions non emette echo logprobs compatibili).
# Avviare: ./build/bin/llama-server -m ./final_nano_100m-q8_0.gguf -ngl 99 --port 8080
lm_eval --model local-completions \
  --model_args model=final_nano_100m-q8_0,base_url=http://127.0.0.1:8080/v1/completions,num_concurrent=8 \
  --tasks gsm8k_cot_zeroshot,gsm8k \
  --output_path ./eval_results/tier4_gguf_gen_parity

# 5B. Tier 4 (RTX 3060 Ti): Sanity Check Perplexity/MC nativo llama.cpp (e hf+gguf_file per Fallback SmolLM2)
./build/bin/llama-perplexity -m ./final_nano_100m-q8_0.gguf -ngl 99 --hellaswag --hellaswag-tasks 400

# 5C. Tier 4 (Mac Mini M4, mlx-lm==0.32.2): Parita' MLX 8-bit nativa via lm-eval
mlx_lm evaluate \
  --model ./mlx_nano_100m \
  --tasks gsm8k_cot_zeroshot gsm8k minerva_math500 arc_challenge arc_easy \
  --batch-size 8 \
  --temp 0.0 \
  --output-dir ./eval_results/tier4_mlx_parity
```

#### Script Python Riproducibile: `ChilleD/SVAMP`, `WildEval/ZebraLogic` (`2*2`–`3*3`) e Parità Loglikelihood GGUF (`ARC-Challenge`)

```python
import json
import re
import numpy as np
import torch
from datasets import load_dataset
from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse, verify
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_DIR = "./final_nano_100m"


def greedy_generate(model, tok, user_prompt: str, max_new_tokens: int = 384) -> str:
    msgs = [{"role": "user", "content": user_prompt}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    enc = tok(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False)
    return tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)


def eval_svamp(model, tok) -> float:
    ds = load_dataset("ChilleD/SVAMP", split="test")
    ok = 0
    for row in ds:
        pred = greedy_generate(model, tok, f"Solve step by step and end with \\boxed{{answer}}:\n{row['question_concat']}")
        gold_parsed = parse(str(row["Answer"]), extraction_config=[ExprExtractionConfig()])
        pred_parsed = parse(pred, extraction_config=[LatexExtractionConfig(), ExprExtractionConfig()])
        ok += int(verify(gold_parsed, pred_parsed))
    acc = ok / len(ds)
    print(f"SVAMP (test, n={len(ds)}): {acc:.2%}")
    return acc


def eval_zebralogic_small(model, tok) -> float:
    ds = load_dataset("WildEval/ZebraLogic", "grid_mode", split="test")
    small = [r for r in ds if r["size"] in {"2*2", "2*3", "3*2", "3*3"}]
    ok = 0
    for row in small:
        header = row["solution"]["header"]
        prompt = (
            f"{row['puzzle']}\n\n"
            f"Return ONLY a valid JSON array of rows matching header {header} "
            f"(no markdown commentary outside JSON)."
        )
        raw = greedy_generate(model, tok, prompt, max_new_tokens=512)
        m = re.search(r"\[\s*\[.*\]\s*\]", raw, flags=re.S)
        try:
            pred_rows = json.loads(m.group(0)) if m else []
            norm_pred = [[str(c).strip().lower() for c in r] for r in pred_rows]
            norm_gold = [[str(c).strip().lower() for c in r] for r in row["solution"]["rows"]]
            ok += int(norm_pred == norm_gold)
        except Exception:
            pass
    acc = ok / max(len(small), 1)
    print(f"ZebraLogic small grids (n={len(small)}): {acc:.2%}")
    return acc


def eval_gguf_arc_challenge(gguf_path: str = "./final_nano_100m-q8_0.gguf") -> float:
    """Calcola acc_norm esatta su ARC-Challenge tramite logprobs diretti llama-cpp-python."""
    from llama_cpp import Llama

    llm = Llama(model_path=gguf_path, logits_all=True, n_ctx=2048, n_gpu_layers=-1, verbose=False)
    ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    correct = 0
    for row in ds:
        ctx_ids = llm.tokenize(f"Question: {row['question']}\nAnswer:".encode("utf-8"), add_bos=True)
        gold_idx = row["choices"]["label"].index(row["answerKey"])
        scores = []
        for choice in row["choices"]["text"]:
            cont_text = f" {choice}"
            cont_ids = llm.tokenize(cont_text.encode("utf-8"), add_bos=False)
            llm.reset()
            llm.eval(ctx_ids + cont_ids)
            ll = 0.0
            start = len(ctx_ids) - 1
            for j, tok_id in enumerate(cont_ids):
                logits = llm._scores[start + j]
                log_z = float(np.logaddexp.reduce(logits))
                ll += float(logits[tok_id]) - log_z
            scores.append(ll / max(len(cont_text), 1))  # acc_norm (bytes/char length norm)
        pred_idx = max(range(len(scores)), key=lambda i: scores[i])
        correct += int(pred_idx == gold_idx)
    acc = correct / len(ds)
    print(f"GGUF Q8_0 ARC-Challenge acc_norm (n={len(ds)}): {acc:.2%}")
    return acc


if __name__ == "__main__":
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, torch_dtype=torch.bfloat16, device_map="auto").eval()
    eval_svamp(model, tok)
    eval_zebralogic_small(model, tok)
    eval_gguf_arc_challenge("./final_nano_100m-q8_0.gguf")
```

### 5.2 Tabella delle Soglie Numeriche di Successo (`<= 100M` Specialist vs Baselines)

| Livello | Benchmark (`lm-eval` / Suite) | Metrica | `Pythia-70M` (`70.4M`) | `SmolLM2-135M-Instruct` (`134.5M`) | `MobileLLM-R1.5-140M` *(pre-trim ref)* | `SmolLM2-360M-Instruct` (`361.8M`) | `Qwen2.5-0.5B-Instruct` (`494M`) | **Target Minimo (`<= 100M` Pass)** | **Stretch Target (Vetrina SOTA)** |
|---|---|---|---|---|---|---|---|---|---|
| **Tier 1: Math Core** | `gsm8k` (5-shot) / `gsm8k_cot_zeroshot` | `exact_match` (`pass@1`) | ~0.3% | 1.4%–2.4% | 8.3% *(Base R1: 16.3%)* | 7.43% | 26.8%–33.4% | **>= 15.0%** *(>=6x–10x SmolLM2-135M)* | **>= 25.0%** *(NL puro)* |
| **Tier 1: Math Hard** | `minerva_math500` (`MATH-500`) | `math_verify` (`pass@1`) | ~0% | 3.0% | 16.0% *(Base R1: 4.6%)* | **3.4%** *(base 1.8%)* | **31.2%** *(0-shot)* | **>= 10.0%** *(Primario)* / **>= 5.0%** *(Fallback)* | **>= 18.0%–22.0%** *(supera R1.5-140M [`16.0%`] e SmolLM2-360M-Instruct [`3.4%`] a `<= 100M`; `Qwen2.5-0.5B-Instruct` è `31.2%`)* |
| **Tier 1: Math Clean Word** | `SVAMP` (`ChilleD/SVAMP`, 300 test) | Exact Match | — | — | — | — | — | **>= 25.0%** | **>= 40.0%** |
| **Tier 2: Science/Logic** | `arc_challenge` / `arc_easy` | `acc_norm` | ~21.6% (Easy) | 37.3% (avg) | ~44.3% (CommonSense avg) | 43.7% (avg) | 37.3% (avg) | **>= 30.0% Chal / >= 52.0% Easy** | **>= 36.0% Chal / >= 60.0% Easy** |
| **Tier 2: Formal Logic** | BBH Logic+Math (8 subtask) | `exact_match` avg | ~25% | 28.2% (full) | — | 27.3% (full) | 30.7% (full) | **>= 28.0%** | **>= 33.0%** *(competitivo/superiore a 360M–500M)* |
| **Tier 2: Deductive NLI** | `logiqa2` (`baber/logiqa2`, eval-only) | `acc` (random=25%) | ~25% | — | — | — | — | **>= 28.0%** | **>= 32.0%** |
| **Tier 2: Boolean QA** | `boolq` | `acc` (random=50%) | — | — | — | — | — | **>= 60.0%** | **>= 65.0%** |
| **Tier 2: Procedural Logic** | `WildEval/ZebraLogic` (2×2–3×3) / `reasoning-gym` | Exact Solve Rate | ~0% | — | — | — | — | **>= 15.0%** *(griglie piccole)* | **>= 30.0%** *(griglie piccole)* |
| **Tier 3: Sanity EN** | `hellaswag`, `winogrande`, `piqa` | `acc_norm` / `acc` | HS ~27.3% | HS 40.9%, PIQA 66.3% | — | — | — | **HS >= 32%, WG >= 50%, PIQA >= 60%** | **HS >= 38%, WG >= 52%, PIQA >= 65%** |
| **Tier 4: Quant & Local** | BF16 vs `Q8_0` (`llama.cpp`) & `8-bit` (`mlx-lm`) | Ritenzione % + `tok/s` | — | — | — | — | — | **>= 98% ritenzione; >= 80 tok/s** su 3060 Ti & M4 | **>= 99% ritenzione; >= 250 tok/s** |
