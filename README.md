# Nano LLM `<= 100M` (Logica & Matematica in Inglese) — Studio Tecnico & Roadmap Operativa 3 Giorni

Progetto di studio tecnico comparativo, inventario completo delle risorse verificate e roadmap operativa eseguibile in **massimo 3 giorni** per realizzare un nano-LLM da **massimo `100,000,000` parametri** in lingua inglese focalizzato su **logica e matematica**, competitivo per densità di intelligenza con i riferimenti SOTA sub-1B e pronto per inferenza locale ad alta velocità su **NVIDIA RTX 3060 Ti (`8.0 GiB`)** e **Apple Mac Mini M4 (`16.0 GiB` UMA)**.

---

## 1. Sintesi Esecutiva dell'Approccio Ottimale (Dual-Track con Gate Ora 0–2)

L'analisi comparativa dei riferimenti di mercato e delle leggi di compute dimostra che:
1. **Il pre-training da zero in 3 giorni** è fisicamente limitato a `~2B–5B` token su Colab Pro (`100 CUs`) + RTX 3060 Ti, ovvero **`200x–400x` sotto** i modelli moderni (`2T–4.2T` token).
2. **Il pruning strutturale 5x–6x** da modelli `0.5B–0.6B` (`Qwen2.5-0.5B` / `Qwen3-0.6B`) distrugge le catene di ragionamento multi-step e richiede decine di miliardi di token di recovery.
3. **La strategia ottimale è un'architettura Dual-Track** governata dalla verifica del gating Meta nelle prime 2 ore del Giorno 1:

- **Track Primario (Massima Densità di Intelligenza — `85,247,424` parametri [`85.25M`], `FAIR Noncommercial Research License v1`):**
  - **Base di partenza:** `facebook/MobileLLM-R1.5-140M` (`140,248,512` parametri totali: solo **`66,373,056` nel corpo Transformer** a 15 layer + `73,875,456` sprecati negli embedding legati su vocabolario multilingue `128,256`; smoke check a Ora 2 vs `facebook/MobileLLM-R1-140M-base`).
  - **Pipeline esatta:** (1) **Pre-Trim On-Policy KD** (`trl.experimental.gkd.GKDTrainer` dal teacher `facebook/MobileLLM-R1.5-950M` con `B=2, S=1024, max_new_tokens=256, lmbda=0.25` su Colab L4, `7.09–7.58 GiB` VRAM) + CoT SFT iniziale a `140M` -> (2) **Merge-Closure BPE Vocab Trimming (`128,256 -> 32,768`)** tramite i primitive `merge_parents` / `_close_merges` / `trim_tokenizer_json` di `ai-model-explorer==1.0.10` (`arXiv:2611.19913`) con whitelist math/LaTeX, ottenendo **`85,247,424` parametri (`85.25M <= 100M`)** con **zero layer rimossi** -> (3) **Recovery SFT** (`100M–150M` token) -> (4) **Verifiable RL (`trl.GRPOTrainer` + `math-verify` + `reasoning-gym`)** -> (5) **Quantizzazione GGUF/MLX & Benchmark Tier 1–4**.
  - **Condizione:** approvazione manuale Meta (`gated="manual"`) completata entro **Giorno 1, Ore 0–2**.

- **Track Fallback Zero-Risk & Commercial-Clean (`99,114,048` parametri [`99.11M`], `Apache-2.0`, `gated=False`):**
  - **Trigger:** ritardo `> 2h` / rifiuto del gate Meta, oppure requisito di licenza commerciale permissiva **`Apache-2.0`**.
  - **Architettura:** `HuggingFaceTB/SmolLM2-135M` (`134,515,008` params, `30L`, `V=49,152`) sottoposto a **depth-pruning a `20` layer = `99,114,048` parametri (`99.11M <= 100M`)**, mantenendo identico il vocabolario `49,152` per **1:1 `trl.experimental.gkd.GKDTrainer`** da `HuggingFaceTB/SmolLM2-1.7B-Instruct` (`B=2, S=1024`, `6.48–6.67 GiB` VRAM su L4), abbinato a *healing CPT* (`FineMath-4plus`), CoT SFT e `trl.GRPOTrainer`.

---

## 2. Matrice Decisionale Rapida

| Opzione | Modello & Config Finale | Parametri Totali (`<= 100M`?) | Licenza & Gate | Costo Colab Pro (3 Giorni, incl. Step 0 & 2.1A) | Velocità Locale (`Q8_0`, `batch=1`) | Verdetto |
|---|---|---:|---|---:|---:|---|
| **Track Primario** | `MobileLLM-R1.5-Trim-85M` (`15L, V=32,768`) | **`85,247,424`** (`PASS`, `-14.75M`) | `FAIR NC v1` (`gated="manual"`) | **`32.0–41.8 CUs`** (`~9–12h` L4) + RTX 3060 Ti | **~600–1,100 tok/s** (3060 Ti) / **~280–450 tok/s** (M4) | **Scelta #1** se gate OK entro 2h |
| **Track Fallback** | `SmolLM2-Pruned-20L-99M` (`20L, V=49,152`) | **`99,114,048`** (`PASS`, `-0.89M`) | **`Apache-2.0`** (`gated=False`) | **`60.0–67.0 CUs`** (`~17–19h` L4) + RTX 3060 Ti | **~550–1,000 tok/s** (3060 Ti) / **~260–410 tok/s** (M4) | **Fallback Zero-Risk** & commerciale |
| *Scartata 1* | Pre-training da zero (`2B–5B` token) | `83M–99M` | `Apache-2.0` | `100 CUs` | — | Sotto-addestrato `200x–400x` |
| *Scartata 2* | Pruning 5x–6x da `Qwen2.5-0.5B` / `Qwen3-0.6B` | `<= 100M` | `Apache-2.0` | `> 100 CUs` | — | Distrugge CoT multi-step |

---

## 3. Indice dei File del Progetto

| File | Contenuto Principale | Requisito Coperto |
|---|---|---|
| `README.md` | Sintesi esecutiva, matrice decisionale, indice e checklist di conformità | Panoramica R1–R3 |
| [`01_studio_approccio_e_fattibilita.md`](./01_studio_approccio_e_fattibilita.md) | Benchmark di mercato densità di intelligenza, confronto approcci, formule esatte parametri (`diff = 0`), calcoli VRAM/RAM, KV cache e throughput su RTX 3060 Ti e Mac Mini M4 | **R1** |
| [`02_risorse_e_protocollo_valutazione.md`](./02_risorse_e_protocollo_valutazione.md) | Catalogo verificato di dataset (con segregazione `NC-SA`, `ChilleD/SVAMP`, avviso `hendrycks/competition_math` disabilitato e nota `WildEval/ZebraLogic`), modelli student/teacher, tool/librerie (`liger-kernel==0.8.5`, `trl==1.18.2`, `lighteval==0.13.0`) e protocollo oggettivo Tier 1–4 (incl. `mlx_lm evaluate` e parità GGUF) | **R2** |
| [`03_roadmap_operativa_3_giorni.md`](./03_roadmap_operativa_3_giorni.md) | Step 0 (`hf auth login`) + script diagnostico Colab Pro, modellazione FLOPs/CU/rollout `GKDTrainer`, matrice esatta VRAM dual-logits `[B, S, V]`, script Python completi per ogni fase (`prep_datasets`, `GKDTrainer`, `SmolLM2` 20L pruning, `ai-model-explorer` trim `32,768`, `SFTTrainer`, `GRPOTrainer`, `llama.cpp` CMake, `mlx_lm`) e Fallback A/B/C/D | **R3** |
| [`04_estensione_recurrent_depth_adaptive_halting.md`](./04_estensione_recurrent_depth_adaptive_halting.md) | **Estensione Fase 2:** politica `0 CUs` in locale (senza vincolo rigido 3 giorni), architettura **Recurrent-Depth** (`Prelude 3L + Recurrent Core 9L x K=1..8 + Coda 3L`, `+0.235M` params -> **`85.48M <= 100M`**), **RL Adaptive Halting (`GRPO`)** e matrice di confronto scientifico `K=1` vs `K=2,4,8` vs `Adaptive Halting` | **Fase 2 (Ricerca)** |
| [`scripts/verify_feasibility_math.py`](./scripts/verify_feasibility_math.py) | Script Python 3 stdlib-only che verifica e asserisce tutti i conteggi parametri (`diff == 0`), FLOPs (`6L*q_dim*S`, GradCkpt `8L`, Full `12L`), rollout `GKDTrainer`, CUs (`<= 100`), VRAM training (`SFT` + `GKD` `[B, S, V]`) e memoria/banda inferenza (`RTX 3060 Ti` e `Mac Mini M4`) | Verifica R1 & R3 |

### Esecuzione della Verifica Matematica
```bash
python3 scripts/verify_feasibility_math.py
```

---

## 4. Checklist di Conformità ai Requisiti (R1 / R2 / R3)

- [x] **Vincolo rigido `<= 100,000,000` parametri:** verificato per tutte le configurazioni finali (`85,247,424`, `94,684,608`, `99,114,048`, `96,757,056`); `MobileLLM-R1.5-140M` e `SmolLM2-135M` marcati esplicitamente come stadi intermedi pre-trim/pre-prune.
- [x] **R1 — Confronto mercato & fattibilità locale:** 15+ riferimenti verificati su fonti primarie (`arXiv` / HF), analisi comparativa di 4 approcci, memoria `< 0.5 GiB` VRAM su RTX 3060 Ti (`8.0 GiB`) e `< 4.5 GiB` RAM su Mac Mini M4 (`16.0 GiB`), analisi banda DRAM vs latenza kernel-launch.
- [x] **R2 — Risorse verificate & igiene licenze:** zero segnaposto; `hendrycks/competition_math` segnalato come `disabled=True` (`EleutherAI/hendrycks_math` + `HuggingFaceH4/MATH-500` in sostituzione); dataset `NC-SA` (`K-and-K`, `ASDiv`, `LogiQA2.0`) e `WildEval/ZebraLogic` (`license: None` su HF API) segregati come eval-only; protocollo `lm-eval` / `lighteval==0.13.0` / `SVAMP` / `ZebraLogic` / parità `GGUF` (`local-completions` + `llama-cpp-python`) & `MLX` (`mlx_lm evaluate`) con soglie numeriche minime e stretch.
- [x] **R3 — Roadmap 3 giorni & Colab Pro:** Step 0 (`hf auth login`) + script Python diagnostico + gate Meta a Ora 0–2, calcolo `6N + 6*L*(n_q*d_h)*S` (`0.713 GFLOPs/tok` a `100M`, **`0.618`** a `85.25M`, **`0.948`** a `140.25M`), matrice completa VRAM `[B, S, V]` per `GKDTrainer` (`B=2, S=1024` a `6.48–7.58 GiB` su L4) e `add_fused_lm_head` in SFT/GRPO (`2.34–4.43 GiB` su RTX 3060 Ti), split hardware entro **`32.0–41.8 CUs` / `100 CUs`** (Primario) e **`60.0–67.0 CUs` / `100 CUs`** (Fallback), script Python completi e Fallback A/B/C/D.

---

## 5. Evoluzione della Strategia Operativa (2 Fasi & Politica `0 CUs` in Locale)

Senza modificare il rigore della baseline originale, l'esecuzione del progetto segue ora una struttura in **2 fasi** ottimizzata per preservare le **Compute Units di Colab Pro** (rimosso il limite rigido dei 3 giorni):

1. **Fase 1 — Baseline Verificata (`85.25M`, `K = 1`):**
   - Chiusura del run **GKD pre-trim** su Colab al target `4,000–5,000` step (loss JSD stabilizzata `~0.072–0.074`), salvataggio su Drive e **disconnessione Colab**.
   - **Vocab Trim (`128,256 -> 32,768`, `85,247,424` parametri)** -> **Recovery & Domain CoT SFT** -> **GRPO Baseline** -> **Benchmark oggettivi** (GSM8K, MATH-500, `reasoning-gym`, BBH), eseguiti prevalentemente in locale sulla **RTX 3060 Ti** a **`0 CUs`** (e verifica locale su **Mac Mini M4**).
2. **Fase 2 — Estensione Innovativa (`Recurrent-Depth + RL Adaptive Halting`, `~85.48M <= 100M`):**
   - Upcycling del checkpoint `85.25M` con core ricorsivo centrale (`layers[3:12]` ripetuti `K = 1, 2, 4, 8` volte) tramite loop-step embeddings, anchor projection e residual gate **identity-init** (`+234,689` parametri, totale **`85,482,113 <= 100M`**).
   - **Halting Gate** + addestramento con **RL verificabile (`GRPO` + `math-verify` + `reasoning-gym`)** in locale sulla **RTX 3060 Ti (`0 CUs`)**.
   - Confronto scientifico controllato `K = 1` (Baseline) vs `K = 2, 4, 8` (Fixed Recurrent) vs `Adaptive Halting`, più benchmark di velocità su **RTX 3060 Ti** e **Mac Mini M4**.
   - Dettagli completi in [`04_estensione_recurrent_depth_adaptive_halting.md`](./04_estensione_recurrent_depth_adaptive_halting.md).
