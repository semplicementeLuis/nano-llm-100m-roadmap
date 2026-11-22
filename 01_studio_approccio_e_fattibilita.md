# 01 — Studio Tecnico dell'Approccio Ottimale, Densità di Intelligenza e Fattibilità Hardware (`<= 100M` Parametri)

Questo documento affronta il requisito **R1**: individua e giustifica l'architettura e la strategia di addestramento ottimali per ottenere un nano-LLM in lingua inglese con **massimo `100,000,000` parametri totali**, specializzato su **logica e matematica**, competitivo per densità di intelligenza con lo stato dell'arte sub-1B e compatibile con inferenza locale fluida su **NVIDIA RTX 3060 Ti (8 GB)** e **Apple Mac Mini M4 (16 GB UMA)**.

---

## 1. Sintesi della Strategia Scelta (Dual-Track con Gate a Ora 0–2)

Dall'analisi quantitativa dei modelli aperti e delle leggi di scaling sui nano-LLM emerge un risultato netto: **il pre-training puro da zero in 3 giorni non può competere** con modelli sovra-addestrati su `2T–6T` di token, mentre il **pruning strutturale aggressivo (5x–6x)** di modelli da `0.5B–0.6B` distrugge la capacità di ragionamento multi-step.

La soluzione ottimale adotta una strategia **Dual-Track** governata da una verifica di accesso nelle prime 2 ore del Giorno 1:

1. **Track Primario (Massima Densità di Intelligenza — `85,247,424` parametri [`85.25M`], `FAIR Noncommercial Research License v1`):**
   - **Modello di partenza:** `facebook/MobileLLM-R1.5-140M` (`140,248,512` parametri totali, di cui **solo `66,373,056` nel corpo Transformer** a 15 layer e `73,875,456` sprecati negli embedding legati su un vocabolario multilingue da `128,256` token; da confrontare a Ora 2 con `facebook/MobileLLM-R1-140M-base`).
   - **Sequenza critica:**
     1. *Pre-Trim On-Policy Knowledge Distillation (`trl.experimental.gkd.GKDTrainer`)* + CoT SFT iniziale **a `140.25M`**, sfruttando il fatto che il teacher `facebook/MobileLLM-R1.5-950M` (`MATH500 >= 74%`, `GSM8K >= 67.5%`) condivide lo **stesso identico tokenizer Llama-3.2 (`128,256`)**;
     2. *Merge-Closure BPE Vocabulary Trimming* (`128,256 -> 32,768` token inglese + matematica + logica + codice tramite i primitive `_close_merges` / `merge_parents` / `trim_tokenizer_json` di `ai-model-explorer==1.0.10`, `arXiv:2611.19913`), che abbatte gli embedding da `73.88M` a **`18.87M`** portando il modello a **`85,247,424` parametri (`85.25M <= 100M`)** con **zero layer rimossi**;
     3. *Post-Trim Recovery SFT* (`100M–150M` token) + *Verifiable RL (`trl.GRPOTrainer` + `math-verify` + `reasoning-gym`)*;
     4. *Quantizzazione GGUF/MLX e Benchmark a 4 livelli*.
   - **Condizione di attivazione:** `facebook/MobileLLM-R1.5-140M` e `950M` sono `gated="manual"` su Hugging Face. L'accesso va richiesto a Ora 0 e verificato entro 2 ore.

2. **Track Fallback Zero-Risk & Commercial-Clean (`99,114,048` parametri [`99.11M`], `Apache-2.0`, `gated=False`):**
   - **Trigger immediato:** ritardo `> 2 ore` (o rifiuto) dell'approvazione manuale Meta, oppure necessità di una licenza **100% permissiva/commerciale (`Apache-2.0`)**.
   - **Architettura:** `HuggingFaceTB/SmolLM2-135M` (`134,515,008` parametri, `30` layer, `V=49,152`) sottoposto a **depth-pruning a `20` layer = `99,114,048` parametri (`99.11M <= 100M`)**.
   - **Vantaggio strutturale:** mantiene **intatto al 100%** il vocabolario `49,152`, consentendo distillazione on-policy `trl.experimental.gkd.GKDTrainer` 1:1 dal teacher `HuggingFaceTB/SmolLM2-1.7B-Instruct` (`Apache-2.0`, `gated=False`), preceduta da *healing CPT* su `FineMath-4plus` e seguita da CoT SFT e `trl.GRPOTrainer`.

> **Nota di conformità:** i modelli `MobileLLM-R1.5-140M` (`140.25M`) e `SmolLM2-135M` (`134.52M`) superano `100M` allo stato grezzo e sono utilizzati **esclusivamente come stadi intermedi pre-trim/pre-prune**. Ogni artefatto finale deployato rispetta rigorosamente `total_params <= 100,000,000`.

---

## 2. Confronto di Mercato: Densità di Intelligenza (<= 150M e Riferimenti Sub-1B)

La tabella seguente confronta i principali riferimenti verificati su fonti primarie (`arXiv`, Hugging Face Hub API, repository ufficiali). I modelli `> 100M` servono a mappare la frontiera Pareto e la "tassa del vocabolario".

| Modello | Parametri Totali (Esatti / Stima) | Body Non-Embedding | Tied Emb? (Vocab) | Token Pre-training | Benchmark Chiave Logica & Matematica (EN) | Licenza / Gate | Fonti Primarie Verificate |
|---|---|---|---|---|---|---|---|
| **`MobileLLM-R1-140M-base`** | `140,248,512` (~140.2M) | `66,373,056` (~66.4M) | Sì (`128,256`) | ~2T HQ / <4.2T tot. | **GSM8K (8-shot): 16.3%**, **MATH500 (4-shot): 4.6%**, HumanEval: 15.9%, CommonSense Avg: 44.3% | `FAIR NC v1` (`gated="manual"`) | [arXiv:2509.24945](https://arxiv.org/abs/2509.24945), [HF Repo](https://huggingface.co/facebook/MobileLLM-R1-140M-base), [GitHub](https://github.com/facebookresearch/MobileLLM-R1) |
| **`MobileLLM-R1-140M`** *(SFT)* | `140,248,512` (~140.2M) | `66,373,056` (~66.4M) | Sì (`128,256`) | ~4.2T + SFT | **MATH500 (0-shot): 6.2%**, **GSM8K (0-shot): 4.1%**, LiveCodeBench-v6: 1.7% | `FAIR NC v1` (`gated="manual"`) | [arXiv:2509.24945](https://arxiv.org/abs/2509.24945), [HF Repo](https://huggingface.co/facebook/MobileLLM-R1-140M) |
| **`MobileLLM-R1.5-140M`** *(On-Policy KD)* | `140,248,512` (~140.2M) | `66,373,056` (~66.4M) | Sì (`128,256`) | ~4.2T + On-Policy KD | **MATH500 (0-shot pass@1): 16.0%**, **GSM8K (0-shot pass@1): 8.3%**, LCBv6: 1.5% | `FAIR NC v1` (`gated="manual"`) | [HF Repo](https://huggingface.co/facebook/MobileLLM-R1.5-140M) |
| **`SmolLM2-135M`** / **`-Instruct`** | `134,515,008` (~134.5M) | `106,203,456` (~106.2M) | Sì (`49,152`) | 2T token | Base: **GSM8K: 1.4% (5s) / 1.8% (8s)**, **MATH500: 0.4%**, ARC Avg: 43.9%, PIQA: 68.4%; Instruct: **GSM8K: 1.4%–2.4%**, **MATH500: 3.0%**, ARC Avg: 37.3%, **BBH (3s): 28.2%** | `Apache-2.0` (`gated=False`) | [arXiv:2502.02737](https://arxiv.org/abs/2502.02737), [HF Base](https://huggingface.co/HuggingFaceTB/SmolLM2-135M), [HF Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) |
| **`MobileLLM-125M`** / **`-LS-125M`** | `124,635,456` (~124.6M) | `106,203,456` (~106.2M) | Sì (`32,000`) | 1T token | Zero-shot: **ARC-e: 43.9% (LS: 45.8%)**, **ARC-c: 27.1% (LS: 28.7%)**, **BoolQ: 60.2% (LS: 60.4%)**, 8-task Avg: 46.3% (LS: 47.3%) | `FAIR NC` (`gated="manual"`) | [arXiv:2402.14905](https://arxiv.org/abs/2402.14905), [HF Repo](https://huggingface.co/facebook/MobileLLM-125M) |
| **`Gemma-3-270M`** / **`-IT`** | `268,098,176` (~268.1M) | `100,326,016` (~100.3M) | Sì (`262,144`) | 6T token | PT: ARC-c (25s) 29.0%, ARC-e (0s) 57.7%, BoolQ 61.4%; IT (0s): **MATH500 6.8%**, **GSM8K 8.4%**, ARC-c 28.2% | `Gemma Terms` (`gated="manual"`) | [arXiv:2503.19786](https://arxiv.org/abs/2503.19786), [HF Repo](https://huggingface.co/google/gemma-3-270m) |
| **`Pythia-70M`** *(Deduped)* | `70,426,672` F16 (+25.2M mask) | `18,915,328` (~18.9M) | No (`50,304`) | 300B (The Pile) | **ARC-c: ~18–20%**, **ARC-e: ~35–37%**, **MMLU: ~24–25%**, **GSM8K: ~0.0–0.3%** | `Apache-2.0` (`gated=False`) | [HF Repo](https://huggingface.co/EleutherAI/pythia-70m-deduped) |
| **`Pythia-160M`** | ~162M | ~110M | No (`50,304`) | 300B (The Pile) | **ARC-c: 25.3%**, **ARC-e: 38–40%**, **BoolQ: 59.5%**, **GSM8K: 0.0–0.4%** | `Apache-2.0` (`gated=False`) | [arXiv:2402.14905](https://arxiv.org/abs/2402.14905) |
| **`GPT-2 Small`** | `137,022,720` (F32; ~124M nom.) | ~85M | Sì (`50,257`) | WebText | **ARC-c: ~21–24%**, **MMLU: ~26%**, **GSM8K: ~0.0–0.1%** | `MIT` (`gated=False`) | [HF Repo](https://huggingface.co/openai-community/gpt2) |
| **`Paramanu-Ganita`** *(Math-only)* | 208M | Custom | Custom math | 31.5B math tok | **GSM8K Pass@1: 36.77%** (solo corpus matematico + CoT SFT) | Research | [arXiv:2404.14395](https://arxiv.org/abs/2404.14395) |
| **`TinyGSM`** *(Python+Exec)* | 125M | — | CodeGen/small | 1.8B Python-GSM | **GSM8K: 63.1%** *(generazione codice Python + esecuzione interprete, NON NL puro)* | MIT / Research | [arXiv:2312.09241](https://arxiv.org/abs/2312.09241) |
| **`MobileLLM-R1.5-360M` / `950M`** *(Upper Ref)* | `359,431,168` / `949,685,760` | `228.1M` / `752.7M` | Sì (`128,256`) | ~4.2T + KD | **360M:** MATH ~63.4%, GSM8K ~52.8%; **950M (R1):** MATH500 74.0%, GSM8K 67.5%, AIME24 15.5% | `FAIR NC v1` (`gated="manual"`) | [HF 360M](https://huggingface.co/facebook/MobileLLM-R1.5-360M), [HF 950M](https://huggingface.co/facebook/MobileLLM-R1.5-950M) |
| **`Qwen2.5-0.5B` / `-Instruct`** *(Upper Ref)* | `494,032,768` (~494M) | ~358M | Sì (`151,936`) | 18T token | Base GSM8K: 41.6%, MATH: 19.5%; Instruct: **GSM8K 26.8%–33.4%** (eval suite) / 49.6%, **MATH500: 31.2%** (`0-shot`), BBH: 30.7% | `Apache-2.0` (`gated=False`) | [HF Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) |
| **`Qwen3-0.6B`** *(Upper Ref)* | ~600M (`751.6M` untied) | ~440M | No (`151,936`) | 36T token | **Base:** GSM8K **59.6%**; **Thinking:** GSM8K **79.2%**, **MATH-500: 77.6%** (`arXiv:2505.09388` Tab. 18; `73.0%` in `MobileLLM-R1`), **MMLU-Redux: 55.6%**, **AIME'24: 10.7%–11.3%** | `Apache-2.0` (`gated=False`) | [arXiv:2505.09388](https://arxiv.org/abs/2505.09388), [Qwen3 Blog](https://qwenlm.github.io/blog/qwen3/), [HF Repo](https://huggingface.co/Qwen/Qwen3-0.6B) |
| **`HRM (27M)` / `TRM (7M)`** *(Non-LLM)* | 27M / 7M | — | Griglie/puzzle | Scratch su puzzle | SOTA su ARC-AGI / Sudoku-Extreme / Maze-Hard via ricorsione latente; **non** gestiscono testo inglese/word-problem | Research | [arXiv:2506.21734](https://arxiv.org/abs/2506.21734), [arXiv:2510.04871](https://arxiv.org/abs/2510.04871) |

### Osservazioni chiave dalla mappa di mercato
- **Il paradosso degli embedding nei nano-LLM:** `Pythia-70M` (unico modello mainstream nativo `<100M`) spreca il **73%** dei suoi pesi in embedding non legati (`50,304 × 512 × 2 = 51.5M`), lasciando solo `18.9M` a 6 layer poco profondi (`~0%` GSM8K). Analogamente, `Gemma-3-270M` spreca il **62.6%** (`167.8M / 268.1M`) in `262,144` token multilingue, e `MobileLLM-R1.5-140M` il **52.7%** (`73.88M / 140.25M`) in `128,256` token.
- **L'anomalia positiva `MobileLLM-R1.5-140M`:** ha già raggiunto **`16.0%` su MATH500** (`0-shot pass@1`, superiore perfino a `Gemma-3-270M-it` da 268M al `6.8%` e a `SmolLM2-360M-Instruct` al **`3.4%`** [`1.8%` base]!), pur avendo un corpo Transformer compatto di soli **`66.37M` parametri** (`15` layer deep-and-thin, `h=576`, `ffn=2048`, GQA `9/3`, `use_qk_norm=True`).
- **Perché `TinyGSM` e `HRM/TRM` non sono alternative dirette:** `TinyGSM` (63.1% GSM8K) delega l'aritmetica a un interprete Python esterno e non copre logica generale inglese; `HRM`/`TRM` lavorano su token discreti di griglie bidimensionali e non sono modelli linguistici testuali.

---

## 3. Confronto Rigoroso tra Approcci Tecnici (<= 100M in 3 Giorni)

| Approccio | Parametri Finali | Token Richiesti vs Budget 3 Giorni | Risultato Atteso Logica & Matematica | Verdetto |
|---|---|---|---|---|
| **(a) Pre-training puro da zero** | `83M–99M` | Richiede `1T–2T` token per competere; in 3 giorni (100 CUs Colab + 3060 Ti) il tetto fisico è **`2B–5B` token** (`200x–400x` sotto i SOTA) | Sintassi base e aritmetica debole; `~0%–3%` su GSM8K/MATH500 NL puro e scarso su BBH/LogiQA2 | **SCARTATO** |
| **(b) Pruning aggressivo 5x–6x (Minitron) da `0.5B–0.6B`** (`Qwen2.5-0.5B` / `Qwen3-0.6B`) | `<= 100M` | NVIDIA Minitron è validato a compressione `2x–3.75x`; un taglio `5x–6x` distrugge le catene CoT multi-step e richiede `>20B–50B` token di recovery + mismatch vocabolario `151,936` (`77.8M` solo embedding a `h=512`!) | Crollo drastico su ragionamento multi-step, impossibile da recuperare in 3 giorni | **SCARTATO** |
| **(c) Merge-Closure Vocab Trim + Pre-Trim GKD + CoT SFT + GRPO su `MobileLLM-R1.5-140M`** *(Track Primario)* | **`85,247,424`** (`85.25M`, `V=32,768`) o `94.68M` (`V=49,152`) | **`100M` token GKD pre-trim** + **`100M–150M` token recovery/CoT SFT** + **GRPO (~20M token rollout)**: **`32.0–41.8 CUs`** su Colab L4 + RTX 3060 Ti ($0 CU) | Conserva il **100%** del backbone da `66.37M` addestrato su 4.2T token; punta a **`>= 15%–25%+` GSM8K** e **`>= 10%–18%+` MATH500** a `85.25M` | **OTTIMALE (se gate OK entro 2h)** |
| **(d) Depth-Pruning `SmolLM2-135M` (`30L -> 20L`) + CPT + GKD + SFT + GRPO** *(Track Fallback Apache-2.0)* | **`99,114,048`** (`99.11M`, `V=49,152`) | **`1.2B` token FineMath-4plus CPT** + **`100M` token GKD** (`SmolLM2-1.7B-Instruct`) + **SFT + GRPO**: **`60.0–67.0 CUs`** su L4 + RTX 3060 Ti | Richiede *healing* per i 10 layer rimossi e parte da prior math più basso (`1.4%` GSM8K), ma è **`Apache-2.0` e `gated=False`** con GKD 1:1 immediato | **OTTIMALE PERMISSIVO (Fallback Zero-Risk)** |

### Dettagli tecnici critici sugli approcci (c) e (d)

1. **Perché il Merge-Closure BPE Trimming (`arXiv:2611.19913`) evita il collasso da vocabolario tagliato:**
   Eliminare arbitrariamente righe dalla matrice di embedding corrompe le catene di fusione BPE (un token composto tenuto nel vocabolario diventa irraggiungibile se uno dei suoi sotto-token intermedi viene rimosso). I primitive di `ai-model-explorer==1.0.10` (`MIT`: `Tok.merge_parents()`, `Model._close_merges()`, `_trim.trim_tokenizer_json()`) calcolano la **chiusura ricorsiva dei merge parents**. Poiché la CLI `ai-model-explorer tax --export` usa una soglia `min_count`/`--target` (tolleranza di re-split) senza fissare un tetto numerico esatto `V=32,768`, nella Fase 2.1A (`03_*`) avvolgiamo `_close_merges()` e `trim_tokenizer_json()` in uno script deterministico con **whitelist esplicita** (byte-fallback, token speciali `<|begin_of_text|>`, `<|eot_id|>`, cifre `0–9`, operatori `≤ ≥ ≠ π √`, comandi LaTeX `\frac`, `\sqrt`, `\boxed`) e ricerca binaria su top-K frequenze per tagliare esattamente `128,256 -> 32,768` token senza frammentare matematica e inglese.
2. **Perché il `GKDTrainer` su `MobileLLM-R1.5` va eseguito PRIMA del Vocab Trim:**
   Dopo il trimming `128,256 -> 32,768`, gli ID dei token dello studente non coincidono più 1:1 con il teacher `MobileLLM-R1.5-950M` (`128,256`). Eseguire **prima** la distillazione on-policy (`trl.experimental.gkd.GKDTrainer` con divergenza JSD tra student `140M` e teacher `950M`) trasferisce la distribuzione matematica a pieno vocabolario; **poi** si applica lo script merge-closure (che taglia via i token multilingue/rari non usati preservando al 100% i 15 layer Transformer) e si esegue *Recovery SFT* (`100M–150M` token) + `trl.GRPOTrainer` direttamente a **`85.25M`**!
3. **Perché nel Fallback `SmolLM2` scegliamo `20L` (`V=49,152` = `99.11M`) rispetto a `22L + V=32k` (`96.76M`):**
   Mantenere `V=49,152` con `20` layer (`99,114,048` parametri, margine `-0.89M` sotto `100M`) preserva l'identità esatta di vocabolario con `SmolLM2-1.7B-Instruct`, permettendo `GKDTrainer` diretto senza mappatura dei logit; tagliare a `32,768` consentirebbe solo 2 layer extra (`22L = 96.76M`), ma romperebbe la compatibilità diretta con `SmolLM2-1.7B-Instruct`.

---

## 4. Formule Esatte di Conteggio Parametri (`diff = 0`) e Configurazioni `<= 100M`

Per un'architettura decoder-only stile Llama / SmolLM2 / MobileLLM-R1 (`RMSNorm`, RoPE, GQA con `n_q` query head, `n_kv` KV head, `head_dim = d_h`, FFN SwiGLU con dimensione intermedia `d_ffn`, `tie_word_embeddings=True`):

$$N_{\text{total}} = \underbrace{V \cdot h}_{\text{Tied Embeddings}} + L \cdot \Big[ \underbrace{2 h (n_q d_h) + 2 h (n_{kv} d_h)}_{\text{Attenzione } Q,K,V,O} + \underbrace{3 h \cdot d_{\text{ffn}}}_{\text{SwiGLU } (W_{\text{gate}}, W_{\text{up}}, W_{\text{down}})} + \underbrace{2h}_{\text{2 RMSNorm}} \Big] + \underbrace{h}_{\text{Final Norm}}$$

*(Nota verificata su `MobileLLM-R1/R1.5` [`Llama4ForCausalLM`]: `use_qk_norm=True` utilizza RMSNorm non-affine priva di parametri appresi, per cui la formula produce esattamente `diff = 0` rispetto a `safetensors.total`. Per `Gemma-3-270M` [`Gemma3ForCausalLM`], vanno aggiunti `L * (2h + 2 d_h)` per le 4 RMSNorm per layer e `q_norm`/`k_norm` affini, ottenendo comunque `diff = 0`.)*

Tabella di verifica generata e asserita da `scripts/verify_feasibility_math.py`:

| Configurazione | Vocab (`V`) | Layer (`L`) | `h` / `d_ffn` | `n_q / n_kv (d_h)` | Embedding | Body Non-Emb | **Totale Esatto** | `Diff` vs HF `safetensors` | **`<= 100M`?** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `facebook/MobileLLM-R1.5-140M` *(pre-trim)* | 128,256 | 15 | 576 / 2048 | 9 / 3 (64) | 73,875,456 | 66,373,056 | **140,248,512** | **`+0`** | No (stadio intermedio) |
| `facebook/MobileLLM-R1.5-360M` *(ref)* | 128,256 | 15 | 1024 / 4096 | 16 / 4 (64) | 131,334,144 | 228,097,024 | **359,431,168** | **`+0`** | No (ref) |
| `facebook/MobileLLM-R1.5-950M` *(teacher)* | 128,256 | 22 | 1536 / 6144 | 24 / 6 (64) | 197,001,216 | 752,684,544 | **949,685,760** | **`+0`** | No (teacher) |
| `HuggingFaceTB/SmolLM2-135M` *(pre-prune)* | 49,152 | 30 | 576 / 1536 | 9 / 3 (64) | 28,311,552 | 106,203,456 | **134,515,008** | **`+0`** | No (stadio intermedio) |
| `HuggingFaceTB/SmolLM2-1.7B-Instruct` *(teacher)* | 49,152 | 24 | 2048 / 8192 | 32 / 32 (64) | 100,663,296 | 1,610,713,088 | **1,711,376,384** | **`+0`** | No (teacher) |
| `google/gemma-3-270m` *(ref)* | 262,144 | 18 | 640 / 2048 | 4 / 1 (256) | 167,772,160 | 100,326,016 | **268,098,176** | **`+0`** | No (ref) |
| **PRIMARY A1: `MobileLLM-R1.5-Trim-85M`** | **32,768** | **15** | **576 / 2048** | **9 / 3 (64)** | **18,874,368** | **66,373,056** | **85,247,424** | N/A | **PASS (`-14.75M`)** |
| **PRIMARY A2: `MobileLLM-R1.5-Trim-95M`** | **49,152** | **15** | **576 / 2048** | **9 / 3 (64)** | **28,311,552** | **66,373,056** | **94,684,608** | N/A | **PASS (`-5.32M`)** |
| **FALLBACK B1: `SmolLM2-Pruned-20L-99M`** | **49,152** | **20** | **576 / 1536** | **9 / 3 (64)** | **28,311,552** | **70,802,496** | **99,114,048** | N/A | **PASS (`-0.89M`)** |
| **FALLBACK B2: `SmolLM2-Pruned-22L-V32k-97M`** | **32,768** | **22** | **576 / 1536** | **9 / 3 (64)** | **18,874,368** | **77,882,688** | **96,757,056** | N/A | **PASS (`-3.24M`)** |
| `Gemma-3-Pruned-15L-V24k-99M` *(Alt)* | 24,576 | 15 | 640 / 2048 | 4 / 1 (256) | 15,728,640 | 83,605,120 | **99,333,760** | N/A | PASS (`-0.67M`) |
| `Custom-Scratch-DeepThin-83M` *(Alt)* | 32,768 | 22 | 512 / 1536 | 8 / 2 (64) | 16,777,216 | 66,345,472 | **83,122,688** | N/A | PASS (`-16.88M`) |

*(Verifica di taglio SmolLM2: ogni layer aggiunge `3,540,096` parametri; con `V=49,152`, `21L = 102,654,144 > 100M`, quindi `20L` è il massimo ammissibile; con `V=32,768`, `23L = 100,297,152 > 100M`, quindi `22L` è il massimo ammissibile.)*

---

## 5. Calcoli Espliciti di Memoria (VRAM/RAM) e Velocità di Inferenza Locale

### 5.1 Specifiche Hardware Locali dell'Utente
- **NVIDIA RTX 3060 Ti (Desktop):** Ampere GA104, **8.0 GiB GDDR6**, banda memoria **`448 GB/s`**, `32.4 TFLOPS` FP16/BF16 con accumulo FP32 (`64.8 TFLOPS` FP16-acc).
- **Apple Mac Mini M4 (Base 16 GB):** Apple Silicon M4, GPU 10-core (`~8.5 TFLOPS` FP16), **16.0 GiB LPDDR5X-7500 UMA** con banda **`120 GB/s`**. Dopo ~`3.5–4.5 GiB` riservati a macOS, il **tetto GPU sicuro (working-set cap)** è **`~11–12 GiB`**.

### 5.2 Occupazione Pesi e KV Cache (`FP16`, `Q8_0`, `Q4_K_M`)

La KV cache in `FP16` (batch = 1) vale $\text{KV}_{\text{bytes}} = 2 \times L \times (n_{kv} \cdot d_h) \times S \times 2\text{ byte}$:
- **`MobileLLM-R1.5-Trim-85M` (`85.25M`, `L=15`, `n_kv=3`, `d_h=64` -> `11,520 B/tok`):**
  - Pesi: `FP16` = **`162.6 MiB`** | `Q8_0` (`1.0625 B/p`) = **`86.4 MiB`** | `Q4_K_M` (`Q8/Q6` emb + `4.5 bpw` body) = **`54.7 MiB`** (`~45.7 MiB` con emb Q4).
  - KV Cache `FP16`: `ctx=2048` = **`22.5 MiB`** | `ctx=4096` = **`45.0 MiB`** | `ctx=32768` = **`360.0 MiB`**.
- **`SmolLM2-Pruned-20L-99M` (`99.11M`, `L=20`, `n_kv=3`, `d_h=64` -> `15,360 B/tok`):**
  - Pesi: `FP16` = **`189.0 MiB`** | `Q8_0` = **`100.4 MiB`** | `Q4_K_M` = **`66.7 MiB`**.
  - KV Cache `FP16`: `ctx=2048` = **`30.0 MiB`** | `ctx=4096` = **`60.0 MiB`** | `ctx=32768` = **`480.0 MiB`**.

### 5.3 Impronta Totale di Sistema e Velocità di Inferenza: Banda DRAM vs Latenza di Kernel-Launch

Un modello da `85M–99M` legge appena `55–249 MiB` per token generato: su RTX 3060 Ti (`448 GB/s`) il trasferimento puro in memoria dura **`0.12–0.56 ms`**, e su Mac Mini M4 (`120 GB/s`) dura **`0.46–2.08 ms`**. Di conseguenza, a `batch = 1`, la latenza di lancio dei kernel CUDA/Metal attraverso 15–20 layer (`~0.5–1.5 ms/token` senza CUDA/Metal Graphs) limita la velocità reale **prima** della saturazione della banda DRAM (`tok/s_BW = 0.65 * BW / (Pesi + KV)`):

| Modello & Formato (`ctx=4096`) | Pesi + KV (`4k`) | VRAM Totale RTX 3060 Ti *(+0.25 GiB runtime)* | RAM Totale Mac Mini M4 *(+4.20 GiB macOS+MLX)* | Ceiling Banda 3060 Ti *(65% eff.)* | **Decode Reale `batch=1` RTX 3060 Ti** | Ceiling Banda Mac Mini M4 *(65% eff.)* | **Decode Reale `batch=1` Mac Mini M4** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`MobileLLM-R1.5-Trim-85M` FP16** | `207.6 MiB` | **`0.45 GiB` / 8.0 GiB** (`5.6%`) | **`4.40 GiB` / 16.0 GiB** (`<40%` cap GPU) | `1,338 tok/s` *(1,708 a ctx=0)* | **`~450 – 950 tok/s`** | `358 tok/s` *(457 a ctx=0)* | **`~220 – 340 tok/s`** |
| **`MobileLLM-R1.5-Trim-85M` Q8_0** | `131.4 MiB` | **`0.38 GiB` / 8.0 GiB** (`4.8%`) | **`4.33 GiB` / 16.0 GiB** | `2,114 tok/s` *(3,213 a ctx=0)* | **`~600 – 1,100+ tok/s`** | `566 tok/s` *(861 a ctx=0)* | **`~280 – 450 tok/s`** |
| **`MobileLLM-R1.5-Trim-85M` Q4_K_M** | `99.7 MiB` | **`0.35 GiB` / 8.0 GiB** (`4.4%`) | **`4.30 GiB` / 16.0 GiB** | `2,785 tok/s` | **`~650 – 1,200+ tok/s`** | `746 tok/s` | **`~300 – 500 tok/s`** |
| **`SmolLM2-Pruned-20L-99M` FP16** | `249.0 MiB` | **`0.49 GiB` / 8.0 GiB** (`6.1%`) | **`4.44 GiB` / 16.0 GiB** | `1,115 tok/s` | **`~400 – 850 tok/s`** | `299 tok/s` | **`~200 – 290 tok/s`** |
| **`SmolLM2-Pruned-20L-99M` Q8_0** | `160.4 MiB` | **`0.41 GiB` / 8.0 GiB** (`5.1%`) | **`4.36 GiB` / 16.0 GiB** | `1,731 tok/s` | **`~550 – 1,000 tok/s`** | `464 tok/s` | **`~260 – 410 tok/s`** |
| **`SmolLM2-Pruned-20L-99M` Q4_K_M** | `126.7 MiB` | **`0.37 GiB` / 8.0 GiB** (`4.6%`) | **`4.32 GiB` / 16.0 GiB** | `2,192 tok/s` | **`~600 – 1,100 tok/s`** | `587 tok/s` | **`~290 – 480 tok/s`** |

- **Anche al massimo contesto `32,768` in `FP16`:** `MobileLLM-R1.5-Trim-85M` consuma `162.6 + 360.0 = 522.6 MiB` (`< 0.80 GiB` con runtime su RTX 3060 Ti, `< 4.75 GiB` totali su Mac Mini M4).
- **Regime batched (`batch = 16–32` per valutazioni `lm-eval` / rollout `GRPO`):** l'ammortamento della latenza di kernel-launch sposta entrambi i sistemi in regime compute/bandwidth, raggiungendo **`2,000 – 8,000+ tok/s` aggregati**.
- **Raccomandazione per la vetrina locale:** usare **`Q8_0` (o `FP16`)** invece di `Q4_K_M`, poiché a `85M–99M` il modello in `Q8_0` occupa comunque `< 0.42 GiB` di VRAM e garantisce `>= 99%` di fedeltà sui passaggi matematici senza degrado da quantizzazione a 4 bit.
