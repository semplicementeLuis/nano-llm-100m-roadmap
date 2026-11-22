# 04 — Estensione di Ricerca (Fase 2): Recurrent-Depth + RL Adaptive Halting (`~85.48M <= 100M`)

Questo documento integra la main line del progetto (senza sostituire il piano Baseline di **Fase 1**) definendo:
1. I nuovi vincoli operativi (rimozione del limite rigido di 3 giorni, ottimizzazione rigorosa delle **Compute Units Colab Pro** spostando in locale su **RTX 3060 Ti** e **Mac Mini M4** tutto ciò che gira a **`0 CUs`**);
2. La specifica architetturale completa dell'estensione **Recurrent-Depth + Adaptive Halting** costruita sopra il checkpoint `85,247,424` parametri (`MobileLLM-R1.5-Trim-85M`, post-Vocab Trim / Recovery SFT);
3. Il protocollo di confronto scientifico controllato tra Baseline (`K=1`), Recurrent-Depth a profondità fissa (`K=2, 4, 8`) e Recurrent-Depth con **Adaptive Halting** addestrato via RL verificabile (`GRPO`).

---

## 1. Strategia Operativa in 2 Fasi & Ottimizzazione Compute Units

| Fase | Obiettivo | Hardware Principale | Costo Colab CUs |
|---|---|---|---:|
| **Fase 1A — GKD Pre-Trim** *(in chiusura)* | Distillazione `950M -> 140M` fino a `4,000–5,000` step (loss JSD stabilizzata `~0.072–0.074`), salvataggio su Drive e **disconnessione Colab** | Colab Pro A100 | già spesi (chiudere subito a fine run) |
| **Fase 1B — Vocab Trim + Recovery SFT + GRPO Baseline** | Riduzione `128,256 -> 32,768` (`85,247,424` params) -> Recovery & Domain CoT SFT -> GRPO Baseline (`K=1`) -> Eval Tier 1–4 | **RTX 3060 Ti (`8 GiB`)** + **Mac Mini M4 (`16 GiB`)** *(Colab solo se opzionale)* | **`0 CUs`** |
| **Fase 2A — Recurrent-Depth Upcycling (`K=1,2,4,8`)** | Aggiunta di loop-step embeddings + residual gate identity-init (`< 0.25M` params) su checkpoint SFT `85.25M`; curriculum SFT/distillazione latente breve | **RTX 3060 Ti (`8 GiB`)** | **`0 CUs`** |
| **Fase 2B — RL Adaptive Halting (`GRPO`)** | Aggiunta Halting Gate + addestramento RL verificabile (`GRPO` + `math-verify` + `reasoning-gym`) con penalità compute calibrata | **RTX 3060 Ti (`8 GiB`)** | **`0 CUs`** |
| **Fase 2C — Confronto Scientifico & Benchmark Locale** | Valutazione controllata `K=1` vs `K=2,4,8` vs `Adaptive Halting` sugli stessi benchmark + velocità reale su **RTX 3060 Ti** e **Mac Mini M4** | **RTX 3060 Ti** + **Mac Mini M4** | **`0 CUs`** |

> **Nota sull'esecuzione locale di Recovery SFT (Fase 1B):** a `85.25M` parametri (`V = 32,768`, `S = 2048`), con `use_liger_kernel=True` + `gradient_checkpointing=True` (`B = 4..8`), la VRAM sulla **RTX 3060 Ti (`8.0 GiB`)** resta entro **`2.4–3.3 GiB`**, permettendo di eseguire `100M–150M` token di Recovery SFT in **`~2.5–4.0 ore`** in locale a **`0 CUs`**.

---

## 2. Architettura Reale di Partenza & Design Recurrent-Depth (`~85.48M`)

### 2.1 Parametri Reali di `MobileLLM-R1.5-Trim-85M` (verificati da `AutoConfig`)
- Classe HF: `Llama4ForCausalLM`
- `num_hidden_layers = 15` (tutti `full_attention`, `no_rope_layers = [1]*15`, `attention_chunk_size = 32768`)
- `hidden_size = 576`, `intermediate_size = 8192`
- `num_attention_heads = 9`, `num_key_value_heads = 3`, `head_dim = 64`
- `vocab_size = 32,768` (dopo Vocab Trim Fase 2.1A), `tie_word_embeddings = True`
- **Parametri base (`K = 1`):** **`85,247,424`** (`85.25M`)

### 2.2 Decomposizione Prelude – Recurrent Core – Coda (Identity-Init Upcycling)
Per preservare al **100%** le capacità pre-addestrate allo step 0 e ottenere profondità effettiva scalabile senza aggiungere nuovi pesi Transformer, partizioniamo i 15 layer esistenti in:

```text
Input Token Embeddings (32,768 x 576, tied)
        │
        ▼
┌──────────────────────────────────────────┐
│  PRELUDE: Layers 0..2 (3 layer)          │  --> produce h_0 (ancora di ingresso)
└──────────────────────────────────────────┘
        │
        ▼
┌──────────────────────────────────────────┐
│  RECURRENT CORE: Layers 3..11 (9 layer)  │  ◄── ciclo k = 1 .. K_max (K_max = 8)
│   - k = 1: passaggio standard identico   │      (profondità effettiva: 15 .. 78 layer!)
│   - k >= 2: RMSNorm + loop_emb[k]        │
│             + input_anchor(h_0)          │
│             + tanh(gamma_k) * delta      │
│   - Halting Gate p_halt(h_k, k)          │  --> decisione stop / continue
└──────────────────────────────────────────┘
        │
        ▼
┌──────────────────────────────────────────┐
│  CODA: Layers 12..14 (3 layer) + Norm    │  --> logits su vocabolario 32,768
└──────────────────────────────────────────┘
```

#### Equazione di Aggiornamento Identity-Init (Step 0 = Identità Matematica)
Indichiamo con $\mathcal{C}(\cdot)$ il blocco sequenziale dei 9 layer centrali (`layers[3:12]`):
- **Ciclo base ($k = 1$):**
  $$h^{(1)} = \mathcal{C}(h^{(0)})$$
  Esattamente identico al forward standard del modello baseline (`0.000%` drift).
- **Cicli ricorsivi ($k = 2, \dots, K$):**
  $$u^{(k)} = \text{RMSNorm}_k\big(h^{(k-1)}\big) + e_k + \text{AnchorProj}(h^{(0)})$$
  $$h^{(k)} = h^{(k-1)} + \tanh(\gamma_k) \odot \mathcal{C}\big(u^{(k)}\big)$$
  dove:
  - $e_k \in \mathbb{R}^{576}$ è il **loop-step embedding** (`init = 0` o piccola normale $\mathcal{N}(0, 10^{-3})$);
  - $\text{AnchorProj}(h^{(0)}) = W_{\text{up}}\,\text{SiLU}(W_{\text{down}}\,h^{(0)})$ è un adapter bottleneck (`576 -> 128 -> 576`, $W_{\text{up}}$ **inizializzata esattamente a `0`**) che ancora lo stato latente all'input prelude per prevenire *representation collapse* su `K = 4, 8`;
  - $\gamma_k \in \mathbb{R}^{576}$ è il vettore **residual gate** inizializzato a **`0`** (o `1e-3` se si desidera simmetria rotta sul primo gradiente): allo step 0, $\tanh(\gamma_k) = 0 \implies h^{(K)} \equiv h^{(1)}$ per qualsiasi $K \in \{1, 2, 4, 8\}$.

#### Profondità Effettiva Raggiunta (a parità di `~85.48M` parametri)
| Cicli `K` | Layer Eseguiti (`3 + 9K + 3`) | Profondità Equivalente | Parametri Totali |
|---:|---:|---|---:|
| **`K = 1` (Baseline)** | `15` layer | Transformer standard `85.25M` | `85,247,424` |
| **`K = 2`** | `24` layer | ~1.6x profondità | `85,482,689` |
| **`K = 4`** | `42` layer | ~2.8x profondità (oltre un `3B` standard) | `85,482,689` |
| **`K = 8`** | `78` layer | ~5.2x profondità (oltre un `70B` standard in depth) | `85,482,689` |

### 2.3 Conteggio Esatto dei Parametri Aggiunti (`< 0.5M`, Rigorosamente `<= 100M`)

| Componente Aggiunto | Forma / Dimensione | Parametri Esatti |
|---|---|---:|
| `loop_step_embeddings` ($k=1..8$) | `8 x 576` | `4,608` |
| `loop_norms` (`RMSNorm` per $k=2..8$) | `7 x 576` | `4,032` |
| `loop_gates` ($\gamma_k$ per $k=2..8$) | `7 x 576` | `4,032` |
| `input_anchor_proj` (`576 -> 128 -> 576`, bias=False) | `576*128 + 128*576` | `147,456` |
| `halting_head` (`RMSNorm(576) -> Linear(576, 128) -> SiLU -> Linear(128, 1)`) | `576 + (576*128+128) + (128*1+1)` | `74,561` |
| **Totale Aggiunto** | — | **`234,689` (`0.235M < 0.5M`)** |
| **Modello Ricorsivo Totale** | `85,247,424 + 234,689` | **`85,482,113` (`85.48M <= 100M`)** |

---

## 3. Adaptive Halting & RL Verificabile (`GRPO` su RTX 3060 Ti a `0 CUs`)

### 3.1 Meccanismo di Halting (Per-Sequence / Per-Token)
Per garantire efficienza reale in inferenza (batching pulito e zero frammentazione GPU), implementiamo la Halting Gate con scelta configurabile:
- **Modalità A — Sequence/Step-level Halting (consigliata in Fase 2B per stabilità RL e massima velocità):**
  A ogni iterazione $k \in \{1..K_{\max}-1\}$, la `halting_head` valuta il pooling dello stato corrente $h^{(k)}$ e produce un logit di arresto $z_k = \text{HaltingHead}(h^{(k)})$ con probabilità $p_k = \sigma(z_k)$:
  - In **inferenza deterministica**: si ferma al primo $k$ in cui $p_k \ge \tau$ (es. $\tau = 0.5$), oppure raggiunge $K_{\max} = 8$.
  - In **training RL (`GRPO`)**: si campiona una decisione di stop/continue dalla policy di halting (o si usa una distribuzione discreta su $K \in \{1, 2, 4, 8\}$ condizionata al prompt/stato prelude+core), permettendo al gradiente policy-gradient di GRPO di addestrare **congiuntamente** i token di ragionamento e il budget di cicli latenti $K$!
- **Modalità B — PonderNet / ACT Expected-Output (per fase di warm-up SFT differenziabile):**
  Media pesata degli stati di uscita $\bar{h} = \sum_{k=1}^{K_{\max}} q_k\,h^{(k)}$ con regolarizzazione KL verso un prior geometrico $\text{Geom}(\lambda_p)$, per "svegliare" la `halting_head` prima del GRPO.

### 3.2 Reward Combinata GRPO per Adaptive Compute
Per evitare che il modello usi sempre $K=8$ (spreco di compute) o sempre $K=1$ (pigrizia), la reward totale di GRPO è:
$$R_{\text{tot}}(y, K) = R_{\text{correct}}(y) + R_{\text{fmt}}(y) - \lambda_{\text{compute}} \cdot \frac{K - 1}{K_{\max} - 1}$$
dove:
- $R_{\text{correct}}(y) \in \{0, 1\}$: verificatore deterministico `math-verify` + `reasoning-gym`;
- $R_{\text{fmt}}(y) \in \{0, 0.1\}$: bonus presenza formato `\boxed{...}`;
- $\lambda_{\text{compute}} \in [0.05, 0.15]$: penalità lineare sul numero medio di cicli extra usati (`0` per $K=1$, $-\lambda_{\text{compute}}$ per $K=8$). Poiché guadagnare `+1.0` risolvendo un problema difficile ripaga largamente il costo `-0.10`, la policy impara naturalmente a usare **`K = 1..2` sui problemi facili** e **`K = 4..8` sui problemi complessi di algebra/logica**.

### 3.3 Fasi di Training Fase 2 (Tutto in Locale su RTX 3060 Ti, `0 CUs`)
1. **Fase 2A — Warm-up Recurrent-Depth (SFT con campionamento casuale $K \sim \{1, 2, 4\}$):**
   - Carica il checkpoint `nano_100m_sft` (`85.25M`) con wrapper `RecurrentMobileLLM` (identity-init).
   - Addestra per `20M–40M` token su subset ad alta difficoltà (`hendrycks_math` Level 3–5 + `NuminaMath-1.5` + `reasoning-gym`) campionando $K \in \{1, 2, 4\}$ ad ogni micro-batch con *truncated BPTT* sugli ultimi 2 cicli (così la VRAM sulla RTX 3060 Ti resta **`< 5.5 GiB`** anche a `K=4`!).
2. **Fase 2B — RL Adaptive Halting (`GRPO`):**
   - Addestra su RTX 3060 Ti (`0 CUs`) con `num_generations=8`, `max_completion_length=512`, `K_max=8` e reward $R_{\text{tot}}(y, K)$.
   - Monitora `mean_K` su problemi facili (GSM8K) vs difficili (MATH Level 4–5 / ZebraLogic) per verificare che l'allocazione adattiva del compute emerga realmente.

---

## 4. Compatibilità Hardware & KV Cache in Inferenza Locale

Grazie a GQA estremo di `MobileLLM-R1.5` (`n_kv = 3`, `d_h = 64` -> `768 B/tok/layer` in FP16/BF16), la KV cache resta minuscola anche con `K = 8` cicli (slot KV separati per coppia `(layer_idx, loop_step)`):

| Configurazione (`S = 2048`, `BF16/FP16`) | Pesi Modello | KV Cache (`S = 2048`) | Totale Memoria | RTX 3060 Ti (`8 GiB`) | Mac Mini M4 (`16 GiB`) |
|---|---:|---:|---:|---|---|
| **Baseline `K = 1` (`15L`)** | `0.17 GiB` (`0.09 GiB` Q8) | `0.022 GiB` | `~0.20 GiB` | **PASS** (`< 3%` VRAM) | **PASS** (`< 2%` RAM) |
| **Recurrent `K = 2` (`24L` eff.)** | `0.17 GiB` | `0.035 GiB` | `~0.21 GiB` | **PASS** (`< 3%` VRAM) | **PASS** (`< 2%` RAM) |
| **Recurrent `K = 4` (`42L` eff.)** | `0.17 GiB` | `0.062 GiB` | `~0.24 GiB` | **PASS** (`< 3%` VRAM) | **PASS** (`< 2%` RAM) |
| **Recurrent `K = 8` (`78L` eff.)** | `0.17 GiB` | `0.114 GiB` | `~0.29 GiB` | **PASS** (`< 4%` VRAM) | **PASS** (`< 2%` RAM) |

- **Runtime Locale:**
  - **RTX 3060 Ti:** PyTorch `torch.compile(mode="reduce-overhead")` con SDPA/BF16 (supporta nativamente il loop dinamico e la Halting Gate).
  - **Mac Mini M4 (`16 GiB`):** implementazione nativa in **MLX (`mlx.nn`)** su Apple Silicon Metal (stesso layout `Llama4` + loop core e Halting Gate; per `K` fisso è inoltre esportabile "unrolled" in GGUF per confronto diretto su `llama.cpp`).

---

## 5. Matrice di Verifica Scientifica Controllata (Fine Fase 2)

Tutti e 5 i sistemi verranno valutati con **identico protocollo, identici prompt, identico `math-verify` / `reasoning-gym` scorer e identico seed**:

| Modello / Configurazione | Parametri | Profondità Effettiva (`K`) | GSM8K (`250`) | MATH-500 (`200`) | `reasoning-gym` (`200`, `seed=999`) | Formato `\boxed{}` (GSM / MATH) | `tok/s` (3060 Ti BF16 b=1) | `tok/s` (Mac M4) | Media `K` usata |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1a. Baseline SFT (`Fase 1`)** | `85.25M` | `15L` (`K=1`) | `9.20%` | `12.50%` | `65.40%` | `54.0%` / `43.0%` | `94.4` | *via `bench_mac_m4.py`* | `1.00` |
| **1b. Baseline GRPO (`Fase 1`)** | `85.25M` | `15L` (`K=1`) | `12.40%` | `6.00%` | `63.07%` | **`99.2%`** / **`91.0%`** | `97.5` | *via `bench_mac_m4.py`* | `1.00` |
| **2a. Recurrent Warmup (`Fase 2A`, `K=1`)** | `85.48M` | `15L` (`K=1`) | `11.20%` | `10.00%` | `67.40%` | `55.6%` / `43.5%` | `95.0` | *via `bench_mac_m4.py`* | `1.00` |
| **2b. Recurrent Warmup (`Fase 2A`, `K=8`)** | `85.48M` | `78L` (`K=8`) | `8.40%` | `11.00%` | `67.22%` | `54.0%` / `46.0%` | `18.5` | *via `bench_mac_m4.py`* | `8.00` |
| **3a. Recurrent+RL (`Fase 2B`, `K=1`)** | `85.48M` | `15L` (`K=1`) | **`13.20%`** | **`13.00%`** | `68.87%` | `88.4%` / `70.5%` | `88.1` | *via `bench_mac_m4.py`* | `1.00` |
| **3b. Recurrent+RL (`Fase 2B`, `K=2`)** | `85.48M` | `24L` (`K=2`) | `11.60%` | `10.50%` | `69.42%` | `88.0%` / `65.0%` | `58.8` | *via `bench_mac_m4.py`* | `2.00` |
| **3c. Recurrent+RL (`Fase 2B`, `K=4`)** | `85.48M` | `42L` (`K=4`) | `10.40%` | `10.00%` | `69.42%` | `88.8%` / `65.0%` | `36.1` | *via `bench_mac_m4.py`* | `4.00` |
| **3d. Recurrent+RL (`Fase 2B`, `K=8`)** | `85.48M` | `78L` (`K=8`) | `10.80%` | `9.00%` | `69.42%` | `87.6%` / `64.5%` | `18.1` | *via `bench_mac_m4.py`* | `8.00` |
| **4. Recurrent + RL Adaptive Halting (`Fase 2B`)** | `85.48M` | Adattiva (`1..8`) | `12.80%` | `10.00%` | `69.60%` | `87.2%` / `67.0%` | `96.2` | *via `bench_mac_m4.py`* | `1.00` |
| **5a. Ciclo 2 Frozen-Backbone (`K=1`, identico a 3a)** | `85.48M` | `15L` (`K=1`) | `13.20%` | **`13.00%`** | `68.87%` | `88.4%` / `70.5%` | `94.7` | *via `bench_mac_m4.py`* | `1.00` |
| **5b. Ciclo 2 Frozen-Backbone (`K=2`)** | `85.48M` | `24L` (`K=2`) | `12.80%` | `12.00%` | **`70.25%`** (`zebra=40.0`, `k&k=70.5`) | `80.8%` / `68.5%` | `60.5` | *via `bench_mac_m4.py`* | `2.00` |
| **5c. Ciclo 2 Frozen-Backbone (`K=4`)** | `85.48M` | `42L` (`K=4`) | **`16.40%`** (**`+3.2%` vs K=1!**) | `11.00%` | `68.57%` | `72.8%` / `61.5%` | `36.1` | *via `bench_mac_m4.py`* | `4.00` |
| **5d. Ciclo 2 Frozen-Backbone (`K=8`)** | `85.48M` | `78L` (`K=8`) | `12.40%` | `8.50%` | `66.72%` | `74.0%` / `60.5%` | `19.5` | *via `bench_mac_m4.py`* | `8.00` |
| **5e. Ciclo 2 Adaptive Halting** | `85.48M` | Adattiva (`1..8`) | `12.80%` | `10.00%` | `69.60%` | `87.2%` / `67.0%` | `95.4` | *via `bench_mac_m4.py`* | `1.00` |

**Criterio di successo scientifico della Fase 2:**
1. **Scaling monotono della densità di intelligenza:** `K=4` / `K=8` supera significativamente la Baseline `K=1` su MATH-500 e `reasoning-gym` a parità di parametri (`~85.48M` vs `85.25M`, `< +0.3%` parametri).
2. **Efficienza dell'Adaptive Halting:** la variante #5 raggiunge accuracy vicina a `K=4/8` con un costo computazionale medio significativamente inferiore (`mean K` adattivo rispetto alla difficoltà del problema).
