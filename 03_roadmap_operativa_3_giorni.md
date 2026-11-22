# 03 — Roadmap Operativa Eseguibile in 3 Giorni (`<= 100M` Parametri)

Questo documento soddisfa il requisito **R3**: fornisce il piano operativo passo-passo dalle basi alla verifica finale in massimo **3 giorni**, integrando la verifica iniziale di **Google Colab Pro** e del **gating Hugging Face**, i calcoli esatti di compute/throughput/CU/VRAM (inclusi i tensori `[B, S, V]` di `GKDTrainer` e i tempi di rollout autoregressivo) e i piani di fallback per ogni collo di bottiglia.

---

## 1. Step 0 (Giorno 1, Ore 0–2): Verifica Google Colab Pro, Hardware Locale & Gating HF

Prima di avviare qualsiasi download o addestramento, eseguire questa verifica in **30 minuti** per bloccare la configurazione hardware e decidere il Track (Primario `MobileLLM-R1.5` vs Fallback `SmolLM2`).

### 1.1 Checklist UI Google Colab Pro (30 secondi, 0 CU extra)
1. Aprire un notebook su Colab -> menu `Runtime -> Change runtime type`: verificare quali GPU sono effettivamente selezionabili (**`A100`**, **`L4`**, **`T4`**) e attivare il toggle **`High-RAM`** se disponibile.
2. Cliccare in alto a destra sulle barre **`RAM / Disk` -> `View resources`**: annotare il saldo esatto di **Available Compute Units** (piano Pro standard = `100 CUs/mese`) e il **burn rate orario (`CUs/hour`)** della GPU selezionata.
3. Controllare su `drive.google.com` di avere almeno **`>= 15 GB` (`~14.0 GiB`) liberi** per checkpoint persistenti (o preparare un token HF `write` per salvataggio su repo privato). *(Attenzione: `/content` su Colab è effimero e ogni minuto connesso consuma CUs, inclusi `pip install` e download!)*

### 1.2 Script Diagnostico Python (copiare-incollare nella prima cella Colab)

```python
import shutil
import subprocess
import time
import torch
from google.colab import drive

print("=== 1. GPU & Precisione Tensor Core ===")
assert torch.cuda.is_available(), "Nessuna GPU collegata!"
props = torch.cuda.get_device_properties(0)
print(f"GPU: {props.name} | VRAM: {props.total_memory / (1024**3):.2f} GiB | CC: {props.major}.{props.minor}")
print(f"BF16 nativo supportato: {torch.cuda.is_bf16_supported()}")
print(f"PyTorch: {torch.__version__} | CUDA: {torch.version.cuda}")

print("\n=== 2. RAM di Sistema & Disco Effimero /content ===")
print(subprocess.check_output(["free", "-h"]).decode())
tot, used, free = shutil.disk_usage("/content")
print(f"/content libero: {free / (1024**3):.1f} GiB / {tot / (1024**3):.1f} GiB")

print("\n=== 3. Persistenza Google Drive ===")
drive.mount("/content/drive")
d_tot, d_used, d_free = shutil.disk_usage("/content/drive/MyDrive")
print(f"Google Drive libero: {d_free / (1024**3):.2f} GiB / {d_tot / (1024**3):.2f} GiB")

print("\n=== 4. Micro-Benchmark GEMM BF16/FP16 (4096^3) ===")
dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
a = torch.randn(4096, 4096, device="cuda", dtype=dtype)
b = torch.randn(4096, 4096, device="cuda", dtype=dtype)
for _ in range(5):
    torch.matmul(a, b)
torch.cuda.synchronize()
t0 = time.perf_counter()
for _ in range(50):
    torch.matmul(a, b)
torch.cuda.synchronize()
dt = (time.perf_counter() - t0) / 50
tflops = (2 * 4096**3) / (dt * 1e12)
print(f"Throughput GEMM {dtype} misurato: {tflops:.1f} TFLOPS")
```

### 1.3 Verifica Hardware Locale & Regola Decisionale Meta `gated="manual"` (Ora 0–2)

1. **Verifica locale simultanea (0 CU):**
   - Su **RTX 3060 Ti (`8.0 GiB`)**: `nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv` e `python3 -c "import torch; print(torch.cuda.get_device_name(0), 'BF16:', torch.cuda.is_bf16_supported())"`.
   - Su **Mac Mini M4 (`16.0 GiB` UMA)**: `sysctl hw.memsize machdep.cpu.brand_string` e installazione `pip install mlx-lm==0.32.2 datasets==5.2.0`.
2. **Sottomissione & Test Gate Meta (`facebook/MobileLLM-R1.5-140M` e `950M`):**
   - Accedere su Hugging Face alle pagine `facebook/MobileLLM-R1.5-140M`, `facebook/MobileLLM-R1-140M-base` e `facebook/MobileLLM-R1.5-950M`, compilare il modulo `FAIR Noncommercial Research License v1` con nome legale completo, data di nascita e affiliazione **senza acronimi né caratteri speciali** (il form non è modificabile dopo l'invio).
   - Verificare con token autenticato (`hf auth login`, poiché `huggingface-cli` è rimosso in `huggingface_hub >= 1.0`):
     ```bash
     hf auth login
     python3 -c "from transformers import AutoConfig; AutoConfig.from_pretrained('facebook/MobileLLM-R1.5-140M'); print('GATE OK')"
     ```
   - **Regola di decisione automatica a Ora 2:** se entro **2 ore** dall'invio il check restituisce ancora `401 Unauthorized` (o se si desidera licenza commerciale `Apache-2.0`), attivare **immediatamente** il **Track Fallback Zero-Risk (`SmolLM2-135M -> 20L = 99.11M`, `Apache-2.0`, `gated=False`)** senza attendere oltre.

---

## 2. Calcoli di Compute, Throughput, Compute Units (CUs) e VRAM di Training

### 2.1 Costo FLOPs/token (`6N + 6*L*(n_q*d_h)*S`) e Throughput per GPU

Per un Transformer denso a lunghezza di sequenza $S = 2048$, utilizzando la dimensione delle query heads $q_{\text{dim}} = n_q \cdot d_h$:
- **Formula standard (`fwd+bwd`, skip triangolare causale `0.5x`):** $C_{\text{std}} = 6N + 6 \cdot L \cdot (n_q d_h) \cdot S$
- **Con `Gradient Checkpointing` (ricomputo forward):** $C_{\text{ckpt}} = 8N + 8 \cdot L \cdot (n_q d_h) \cdot S$ (`+33%` FLOPs)
- **Attenzione piena senza skip triangolare causale (`12L`):** $C_{\text{full-attn}} = 6N + 12 \cdot L \cdot (n_q d_h) \cdot S$

Valori esatti verificati da `scripts/verify_feasibility_math.py` a $S = 2048$:

| Modello | `N` | `L` / `q_dim = n_q*d_h` | `6N + 6*L*q_dim*S` | `8N + 8*L*q_dim*S` *(GradCkpt)* | `6N + 12*L*q_dim*S` *(Full Attn)* |
|---|---:|---|---:|---:|---:|
| **Riferimento `100M`** | `100,000,000` | `L=18, q_dim=512` | **`0.713 GFLOPs/tok`** | `0.951 GFLOPs/tok` | `0.826 GFLOPs/tok` |
| **`MobileLLM-R1.5-Trim-85M`** | `85,247,424` | `L=15, q_dim=576` | **`0.618 GFLOPs/tok`** | `0.824 GFLOPs/tok` | `0.724 GFLOPs/tok` |
| **`MobileLLM-R1.5-140M` *(pre-trim)*** | `140,248,512` | `L=15, q_dim=576` | **`0.948 GFLOPs/tok`** | `1.264 GFLOPs/tok` | `1.054 GFLOPs/tok` |
| **`SmolLM2-Pruned-20L-99M`** | `99,114,048` | `L=20, q_dim=576` | **`0.736 GFLOPs/tok`** | `0.982 GFLOPs/tok` | `0.878 GFLOPs/tok` |
| **`Gemma-3-270M` *(nota `q_dim != h`)*** | `268,098,176` | `L=18, q_dim=1024 (h=640)` | `1.835 GFLOPs/tok` | `2.447 GFLOPs/tok` | `2.062 GFLOPs/tok` |

*Nota MFU su modelli nano:* a `h=512–576`, batch piccoli (`B=2–8`) senza packing restano a **15–22% MFU** per latenza di lancio dei kernel. Per raggiungere **25%–35% MFU** in CPT/SFT sono obbligatori **sequence packing a `S=2048`**, **`micro_batch_size >= 16`**, **SDPA/FlashAttention** e **TRL `add_fused_lm_head` / `use_liger_kernel=True`**.

Tabella hardware su riferimento `N=100M` (`0.713 GFLOPs/tok`):

| GPU | Picco Tensor (FP32-acc) | Burn Rate Colab Pro (stima media) | `25% MFU` (`tok/s` / `B tok/h`) | `35% MFU` (`tok/s` / `B tok/h`) | Token per **`100 CUs`** (`@30% MFU`) |
|---|---:|---:|---:|---:|---:|
| **RTX 3060 Ti (`8.0 GiB`, locale)** | `32.4 TFLOPS` | `$0 CU` (illimitato) | `11,357` (`0.041 B/h`) | `15,899` (`0.057 B/h`) | `$0 CU` (`0.33–0.46 B` per 8h notte) |
| **Colab T4 (`16.0 GiB`, solo FP16)** | `65.0 TFLOPS` *(NO BF16)* | `~1.4 CU/h` (`1.1–1.7`) | `22,783` (`0.082 B/h`) | `31,896` (`0.115 B/h`) | `~7.03 B` (`~71.4h`) |
| **Colab L4 (`24.0 GiB`, BF16)** | `121.0 TFLOPS` | `~3.5 CU/h` (`3.0–4.8`) | `42,412` (`0.153 B/h`) | `59,376` (`0.214 B/h`) | **`~5.23 B`** (`~28.6h`) — **miglior resa/CU** |
| **Colab A100 (`40.0 GiB`, BF16)** | `312.0 TFLOPS` | `~12.5 CU/h` (`10.5–15.0`) | `109,359` (`0.394 B/h`) | `153,103` (`0.551 B/h`) | `~3.78 B` (`~8.0h`) — **2.58x più rapida** |

#### Modellazione Esplicita `GKDTrainer` (Teacher Forward FLOPs + Rollout Autoregressivo `model.generate()`)
In `trl.experimental.gkd.GKDTrainer` (`trl==1.18.2`), ogni step esegue:
1. **Student fwd+bwd** ($6N_s + 6 L_s q_{\text{dim},s} S$) + **Teacher forward-only** ($2N_t + 2 L_t q_{\text{dim},t} S$);
2. **Rollout on-policy `model.generate()`** con probabilità `lmbda`: con `gradient_checkpointing=False` (sicuro a `B=2, S=1024` grazie ad appena `~0.29–0.38 GiB` di attivazioni!), `GKDTrainer` mantiene `use_cache=True` (`gkd_trainer.py` L174) evitando il crollo di velocità della generazione senza KV cache.

Con la configurazione sicura per Colab L4 (**`per_device_train_batch_size=2`, `gradient_accumulation_steps=8`, `max_length=1024`, `max_new_tokens=256`, `lmbda=0.25`**, `max_steps=12200` -> `~99.94M` [`~100M`] token effettivi ad `avg 512 tok/seq` senza packing, `24,400` chiamate rollout = `~8.78M` token generati on-policy):
- **Fase 1.2A Primario (`140.25M` + `949.69M`, `S=1024`, `15L`):** `0.895` (stud) + `1.969` (teach fwd) = **`2.863 GFLOPs/tok`** -> `2.99h` fwd/bwd (`22% MFU` su L4) + `2.03–2.12h` `model.generate()` (`1,150–1,200 tok/s` a `B=2` con KV cache; sensitività fino a `800 tok/s` = `3.05h`) + `0.60h` smoke A/B = **`5.62–5.71h`** (`6.64h` a `800 tok/s`) -> budget **`7.0h` = `24.5 CUs`** (include `0.4–1.3h` buffer decode).
- **Fase 2.1B Fallback (`99.11M` + `1.71B`, `S=1024`, `20L`):** `0.665` (stud) + `3.523` (teach fwd) = **`4.189 GFLOPs/tok`** -> `4.37h` fwd/bwd (`22% MFU` su L4) + `2.44–2.57h` `model.generate()` (`950–1,000 tok/s` a `B=2`, `~20%` più lento di `15L` per `+33%` kernel launch; sensitività fino a `800 tok/s` = `3.05h`) = **`6.81–6.94h`** (`7.42h` a `800 tok/s`) -> budget **`8.0h` = `28.0 CUs`** (include `0.6–1.1h` buffer decode).

> **Strategia Colab Pro (L4 vs A100):** **L4** produce **`+38%` token per 100 CUs** rispetto ad A100 ed è la scelta di default; usare **A100** solo se si vuole comprimere il tempo orologio su distillazione online tenendo d'occhio il contatore CUs.

---

### 2.2 VRAM di Training: Trappola Logits `[B, S, V]` in SFT vs Dual-Logits JSD in `GKDTrainer`

*(Convenzione unità: tutte le capacità VRAM/RAM in questa sezione usano **GiB binari** `1024^3`; le dimensioni decimali `10^9` sono indicate esplicitamente in `GB`.)*

- **Stati statici (`N=100M`):** BF16 pesi (`2N`) + gradienti (`2N`) + AdamW mixed-precision (`12N`) = **`16N = 1.60 GB (1.49 GiB)`** (`18N = 1.80 GB / 1.68 GiB` se si abilita una `ref_model` frozen in `GRPOTrainer` con `beta > 0`; con il default `GRPOConfig.beta=0.0` in `trl==1.18.2`, `ref_model` è omesso e restano `16N = 1.49 GiB`).
- **La trappola dei logit `[B, S, V]` a `B=8, S=2048`:** in Hugging Face standard i logit FP32 occupano **`3.22 GB (3.00 GiB)`** per `V=49,152`, **`8.41 GB (7.83 GiB)`** per `V=128,256` e **`9.96 GB (9.27 GiB)`** per `V=151,936`.
- **SFT & GRPO (`trl==1.18.2`):** `SFTTrainer` e `GRPOTrainer` chiamano internamente **`add_fused_lm_head(...)`** quando `use_liger_kernel=True` (o `model_init_kwargs={"use_kernels": True}`), evitando di materializzare `[B, S, V]` su RTX 3060 Ti (`8.0 GiB`). **Attenzione:** in `trl==1.18.2` NON passare `liger_kernel_config={"fused_linear_cross_entropy": True}` (solleva `ValueError`).

#### A. Tabella VRAM SFT (`N=100M, S=2048, L=22, d=512, V=49,152`)

| Configurazione SFT | `B = 2` | `B = 4` | `B = 8` | `B = 16` | `B = 32` | Compatibilità GPU |
|---|---:|---:|---:|---:|---:|---|
| **GradCkpt + TRL `add_fused_lm_head` / Liger** | `2.34 GiB` | `2.48 GiB` | `2.76 GiB` | `3.31 GiB` | `4.43 GiB` | **Tutte** (RTX 3060 Ti `8.0 GiB` fino a `B=32`!) |
| **Standard HF + FP32 Logits (senza Ckpt)** | `3.92 GiB` | `5.79 GiB` | **`9.52 GiB` (OOM)** | `16.99 GiB` | `31.93 GiB` | RTX 3060 Ti max `B=4`; T4 max `B=8` |

#### B. Tabella Esatta VRAM `GKDTrainer` Dual-Logits `[B, S, V]` (`5x–6x` Tensori Live in `generalized_jsd_loss`)

**Critico:** `add_fused_lm_head` di TRL **NON** si applica a `trl.experimental.gkd.GKDTrainer`. `compute_loss()` materializza sia `student_logits` che `teacher_logits` `[B, S, V]`, e `generalized_jsd_loss` genera `student_log_probs`, `teacher_log_probs`, `mixture_log_probs` / termini `kl_div` e `grad_student_logits` — mantenendo **`5–6` tensori `[B, S, V]` live simultaneamente**!

| Track (`V`, Statico Student+Teacher) | `S` | `B` | `1×[B,S,V]` BF16 | `5×–6×` JSD BF16 | **Totale GradCkpt** | **Totale No-Ckpt (`use_cache=True`)** | Verdetto Hardware |
|---|---:|---:|---:|---:|---:|---:|---|
| **Primario** (`V=128,256`, Static `3.86 GiB`) | `1024` | `1` | `0.24 GiB` | `1.22–1.47 GiB` | `5.61–5.85 GiB` | **`5.72–5.97 GiB`** | L4 Safe (`< 8 GiB`) |
| **Primario** (`V=128,256`, Static `3.86 GiB`) | **`1024`** | **`2`** | `0.49 GiB` | `2.45–2.94 GiB` | `6.86–7.35 GiB` | **`7.09–7.58 GiB`** | **TARGET L4 (`< 12 GiB`!)** |
| **Primario** (`V=128,256`, Static `3.86 GiB`) | `1024` | `4` | `0.98 GiB` | `4.89–5.87 GiB` | `9.36–10.34 GiB` | `9.82–10.80 GiB` | 3060 Ti OOM / L4 OK |
| **Primario** (`V=128,256`, Static `3.86 GiB`) | `1024` | `8` | `1.96 GiB` | `9.79–11.74 GiB` | `14.36–16.31 GiB` | `15.28–17.24 GiB` | T4 OOM / L4 Tight |
| **Primario** (`V=128,256`, Static `3.86 GiB`) | `2048` | `1` | `0.49 GiB` | `2.45–2.94 GiB` | `6.86–7.35 GiB` | `7.09–7.58 GiB` | L4 Safe (`< 8 GiB`) |
| **Primario** (`V=128,256`, Static `3.86 GiB`) | `2048` | `2` | `0.98 GiB` | `4.89–5.87 GiB` | `9.36–10.34 GiB` | `9.82–10.80 GiB` | 3060 Ti OOM / L4 OK |
| **Primario** (`V=128,256`, Static `3.86 GiB`) | `2048` | `4` | `1.96 GiB` | `9.79–11.74 GiB` | `14.36–16.31 GiB` | `15.28–17.24 GiB` | T4 OOM / L4 Tight |
| **Primario** (`V=128,256`, Static `3.86 GiB`) | `2048` | `8` | `3.91 GiB` | `19.57–23.48 GiB` | **`24.36–28.27 GiB`** | **`26.21–30.12 GiB`** | **OOM GARANTITO su L4 (`24 GiB`)!** |
| **Fallback** (`V=49,152`, Static `4.66 GiB`) | `1024` | `1` | `0.09 GiB` | `0.47–0.56 GiB` | `5.67–5.76 GiB` | **`5.82–5.92 GiB`** | L4 Safe (`< 8 GiB`) |
| **Fallback** (`V=49,152`, Static `4.66 GiB`) | **`1024`** | **`2`** | `0.19 GiB` | `0.94–1.12 GiB` | `6.17–6.36 GiB` | **`6.48–6.67 GiB`** | **TARGET L4 (`< 12 GiB`!)** |
| **Fallback** (`V=49,152`, Static `4.66 GiB`) | `1024` | `4` | `0.38 GiB` | `1.88–2.25 GiB` | `7.18–7.56 GiB` | `7.80–8.17 GiB` | L4 Safe / 3060 Ti limite |
| **Fallback** (`V=49,152`, Static `4.66 GiB`) | `1024` | `8` | `0.75 GiB` | `3.75–4.50 GiB` | `9.20–9.95 GiB` | `10.43–11.18 GiB` | **3060 Ti OOM** / L4 OK |
| **Fallback** (`V=49,152`, Static `4.66 GiB`) | `2048` | `1` | `0.19 GiB` | `0.94–1.12 GiB` | `6.17–6.36 GiB` | `6.48–6.67 GiB` | L4 Safe |
| **Fallback** (`V=49,152`, Static `4.66 GiB`) | `2048` | `2` | `0.38 GiB` | `1.88–2.25 GiB` | `7.18–7.56 GiB` | `7.80–8.17 GiB` | 3060 Ti limite / L4 Safe |
| **Fallback** (`V=49,152`, Static `4.66 GiB`) | `2048` | `4` | `0.75 GiB` | `3.75–4.50 GiB` | **`9.20–9.95 GiB`** | `10.43–11.18 GiB` | **3060 Ti OOM** / L4 OK |
| **Fallback** (`V=49,152`, Static `4.66 GiB`) | `2048` | `8` | `1.50 GiB` | `7.50–9.00 GiB` | **`13.23–14.73 GiB`** | `15.70–17.20 GiB` | **3060 Ti OOM** / L4 OK (`BF16`) |

*Nota:* Online KD su RTX 3060 Ti (`8.0 GiB`) non va mai eseguita a `B >= 4` (`S=2048`): la distillazione online gira sempre su **Colab L4 (`24.0 GiB`)** con `B=2, S=1024, grad_accum=8` (`6.48–7.58 GiB` di picco), mentre la RTX 3060 Ti esegue SFT Liger/FusedLM e `GRPOTrainer` a `2.76–4.50 GiB`.

---

## 3. Piano Orario Passo-Passo su 3 Giorni

### Riepilogo Split Hardware e Budget CUs (`<= 100 CUs`)
- **Google Colab Pro (L4 `24.0 GiB` @ `~3.5 CU/h`):**
  - **Track Primario:** `0.5` (Step 0) + `24.5` (Fase 1.2A `7.0h`) + `0–1.0` (Fase 2.1A se su Colab) + `7.0` (Fase 2.2 `2.0h`) + `0–8.8` (Fase 3.1 opzionale `2.5h`) = **`32.0 CUs` core / `41.8 CUs` max** su `100 CUs`.
  - **Track Fallback (`Apache-2.0`):** `0.5` (Step 0) + `24.5` (Fase 1.2B `7.0h`) + `28.0` (Fase 2.1B `8.0h`) + `7.0` (Fase 2.2 `2.0h`) + `0–7.0` (Fase 3.1 buffer `2.0h`) = **`60.0 CUs` core / `67.0 CUs` max** su `100 CUs`.
- **RTX 3060 Ti Locale (`8.0 GiB`, `$0 CU`):** `GRPOTrainer` notturno (Day 2->3), ablazioni SFT con `add_fused_lm_head` / Liger, quantizzazione GGUF, suite `lm-eval` / `llama-bench`.
- **Mac Mini M4 Locale (`16.0 GiB` UMA, `$0 CU`):** download/filtraggio/packing dataset in parallelo, Vocab Trim Fase 2.1A, conversione `mlx_lm`, inferenza Metal dimostrativa e verifica Tier 4 `mlx_lm evaluate`.

---

### GIORNO 1 — Setup, Verifica Gate, Preparazione Dati & Pre-Trim GKD / Healing CPT

| Fase & Finestra | Hardware | Prerequisiti | Azioni Concrete & Comandi | Stima CUs | Criterio di Uscita Verificabile |
|---|---|---|---|---|---|
| **Fase 1.0: Step 0 Verifica & Gate** *(Ore 0–2)* | Colab Pro + 3060 Ti + M4 | Account Colab Pro, HF Token | Eseguire checklist UI (§1.1), script diagnostico (§1.2), check hardware locale (`hf auth login`) e inviare richiesta gate Meta (`MobileLLM-R1.5-140M` & `950M`) (§1.3). | **`0.5 CU`** | Log GPU/BF16/TFLOPS salvato; Drive `>= 15 GB` montato; decisione presa a Ora 2 (**Primario** vs **Fallback**). |
| **Fase 1.1: Curation & Packing Dataset** *(Ore 2–5, in parallelo)* | **Mac Mini M4** (`$0 CU`) | `datasets==5.2.0`, `transformers==5.23.0`, `reasoning-gym==0.1.25` | Eseguire lo script `prep_datasets.py` sotto: carica `EleutherAI/hendrycks_math` (7 config), `reasoning_gym.create_dataset(...)`, `OpenMathInstruct-2`, `Orca-Math-200k`, `NuminaMath-1.5`, `gsm8k` (`train`), `proofwriter`, `smoltalk`; normalizza in `{"messages": ...}`, filtra `<= 1536` tok (`<= 1024` per GKD) e verifica `tokenizer.chat_template`. Segregare `K-and-K`, `ASDiv`, `LogiQA2.0`, `ZebraLogic` solo in `eval_only/`. | `0 CUs` | Shard `.parquet` pronti su Drive (`gkd_train.parquet`, `sft_train.parquet`); zero riferimento a `hendrycks/competition_math` o `test` split nei training shard. |
| **Fase 1.2A (TRACK PRIMARIO): Smoke A/B + Pre-Trim `GKDTrainer`** *(Ore 2–9, ~7.0h)* | **Colab L4** *(o A100 ~2.6h)* | Gate Meta OK (`MobileLLM-R1.5-140M` & `950M`) | 1. Smoke eval su 100 esempi GSM8K/MATH500 confrontando `MobileLLM-R1.5-140M` vs `R1-140M-base`;<br>2. Eseguire lo script `run_gkd.py` sotto (`from trl.experimental.gkd import GKDConfig, GKDTrainer`) con `student=MobileLLM-R1.5-140M`, `teacher=MobileLLM-R1.5-950M`, **`per_device_train_batch_size=2`**, **`gradient_accumulation_steps=8`**, **`max_length=1024`**, **`max_new_tokens=256`**, **`lmbda=0.25`**, `beta=0.5`, **`max_steps=12200`**, `gradient_checkpointing=False` (`7.09–7.58 GiB` VRAM, `~100M` token). | **`24.5 CUs`** *(L4 7.0h)* | Checkpoint `mobilellm_140m_gkd` salvato su Drive ogni 20 min; loss JSD decrescente e smoke score MATH500/GSM8K migliorato rispetto al baseline. |
| **Fase 1.2B (TRACK FALLBACK): Depth-Pruning `20L` + `FineMath` CPT** *(Ore 2–9, ~7.0h)* | **Colab L4** | `SmolLM2-135M` (`Apache-2.0`, `gated=False`) | 1. Eseguire `prune_smollm2_20l.py` sotto (stride uniforme 20/30 layer, re-indicizzazione `layer_idx`, `num_hidden_layers=20`, assert **`99,114,048`** parametri);<br>2. Eseguire **Healing CPT** (`1.2B` token = `85% HuggingFaceTB/finemath` [`finemath-4plus`] + `15% smollm-corpus`, `S=2048`, `B=16`, `torch.compile`, `use_liger_kernel=True`, lr `3e-4` cosine, checkpoint su Drive ogni 20 min). | **`24.5 CUs`** *(L4 7.0h)* | Checkpoint `smollm2_20L_99m_cpt` su Drive con `99,114,048` parametri verificati e perplexity stabile su `FineMath` val. |

#### Script Python Fase 1.1: Normalizzazione Dataset, `hendrycks_math` (7 config), `reasoning-gym` & `chat_template`
```python
from datasets import concatenate_datasets, load_dataset
from transformers import AutoTokenizer
import reasoning_gym

MODEL_ID = "facebook/MobileLLM-R1.5-140M"  # o "HuggingFaceTB/SmolLM2-135M"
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
    return {"messages": [{"role": "user", "content": user_text}, {"role": "assistant", "content": assistant_text}]}

# 1. EleutherAI/hendrycks_math: iterare esplicitamente tutte e 7 le configurazioni (SOLO split 'train')
MATH_CONFIGS = [
    "algebra", "counting_and_probability", "geometry",
    "intermediate_algebra", "number_theory", "prealgebra", "precalculus",
]
math_train = concatenate_datasets([
    load_dataset("EleutherAI/hendrycks_math", cfg, split="train") for cfg in MATH_CONFIGS
]).map(lambda r: to_msg(r["problem"], r["solution"]), remove_columns=["problem", "level", "type", "solution"])

# 2. open-thought/reasoning-gym: generatore procedurale (NON load_dataset)
rg_rows = []
for task_name in ["propositional_logic", "syllogism", "zebra_puzzles", "knights_knaves"]:
    rg_ds = reasoning_gym.create_dataset(task_name, size=5000, seed=42)
    for item in rg_ds:
        ans = item["answer"] if item.get("answer") is not None else item.get("metadata", {}).get("example_answer")
        if ans is None:
            continue
        rg_rows.append(to_msg(item["question"], f"\\boxed{{{ans}}}"))

# 3. Fonti primarie math CoT & replay chat (SOLO split train)
omi2 = load_dataset("nvidia/OpenMathInstruct-2", split="train_1M[:200000]").map(
    lambda r: to_msg(r["problem"], r["generated_solution"]),
    remove_columns=["problem", "generated_solution", "expected_answer", "problem_source"],
)
orca = load_dataset("microsoft/orca-math-word-problems-200k", split="train[:150000]").map(
    lambda r: to_msg(r["question"], r["answer"]), remove_columns=["question", "answer"]
)
numina = load_dataset("project-numina/NuminaMath-1.5", split="train[:150000]").filter(
    lambda r: r.get("solution") and r.get("problem_is_valid") != "No"
).map(lambda r: to_msg(r["problem"], r["solution"]))
numina = numina.remove_columns([c for c in numina.column_names if c != "messages"])

from datasets import Dataset
rg_hf = Dataset.from_list(rg_rows)
merged = concatenate_datasets([math_train, rg_hf, omi2, orca, numina]).shuffle(seed=42)

def within_len(row, max_tok: int) -> bool:
    txt = tok.apply_chat_template(row["messages"], tokenize=False, add_generation_prompt=False)
    return len(tok(txt, add_special_tokens=False)["input_ids"]) <= max_tok

sft_ds = merged.filter(lambda r: within_len(r, 1536), num_proc=4)
gkd_ds = sft_ds.filter(lambda r: within_len(r, 1024), num_proc=4)
sft_ds.to_parquet("./data_shards/sft_train.parquet")
gkd_ds.to_parquet("./data_shards/gkd_train.parquet")
print(f"Salvati shard: SFT={len(sft_ds):,} | GKD={len(gkd_ds):,}")
```

#### Script Python Fase 1.2B (Fallback): Depth-Pruning `SmolLM2-135M` (`30L -> 20L = 99,114,048` parametri)
```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SRC = "HuggingFaceTB/SmolLM2-135M"
OUT = "./smollm2_20L_99m_init"
KEEP_LAYERS = [0, 1, 3, 4, 6, 7, 9, 10, 12, 13, 15, 16, 18, 19, 21, 22, 24, 25, 27, 29]
assert len(KEEP_LAYERS) == 20

tok = AutoTokenizer.from_pretrained(SRC)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
if not tok.chat_template:
    tok.chat_template = (
        "{% for m in messages %}"
        "{{ '<|im_start|>' + m['role'] + '\n' + m['content'] + '<|im_end|>\n' }}"
        "{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
    )
model = AutoModelForCausalLM.from_pretrained(SRC, torch_dtype=torch.bfloat16)

sliced = torch.nn.ModuleList([model.model.layers[i] for i in KEEP_LAYERS])
for new_idx, layer in enumerate(sliced):
    if hasattr(layer, "self_attn") and hasattr(layer.self_attn, "layer_idx"):
        layer.self_attn.layer_idx = new_idx
model.model.layers = sliced
model.config.num_hidden_layers = 20

n_params = sum(p.numel() for p in set(model.parameters()))
assert n_params == 99_114_048, f"Attesi 99,114,048 params, ottenuti {n_params:,}"
assert n_params <= 100_000_000
model.save_pretrained(OUT)
tok.save_pretrained(OUT)
print(f"Salvato {OUT} con {n_params:,} parametri (20L, V={model.config.vocab_size}).")
```

---

### GIORNO 2 — Vocab Trimming / GKD, Recovery & CoT SFT, Avvio GRPO Notturno

| Fase & Finestra | Hardware | Prerequisiti | Azioni Concrete & Comandi | Stima CUs | Criterio di Uscita Verificabile |
|---|---|---|---|---|---|
| **Fase 2.1A (PRIMARIO): Merge-Closure Vocab Trim -> `85.25M`** *(Ore 0–2)* | **Mac Mini M4** (`0 CU`) o **Colab** (`<=1.0 CU`) | Checkpoint `mobilellm_140m_gkd` (`140.25M`) | 1. Installare `pip install ai-model-explorer==1.0.10`;<br>2. Eseguire lo script `vocab_trim_85m.py` sotto: utilizza gli helper reali di `ai-model-explorer` (`_tok.read_file`, `Model._close_merges`, `_trim.trim_tokenizer_json`), whitelist esplicita (byte-fallback, special token, ASCII, cifre `0–9`, operatori `≤ ≥ ≠ π √ ± × ÷`, comandi LaTeX `\frac \sqrt \boxed`) e ricerca binaria su frequenze corpus per ottenere **esattamente `32,768` token** (`<= 32,768`), poi affetta `embed_tokens` su `Llama4ForCausalLM` legato e aggiorna `vocab_size=32768`;<br>3. Verificare `assert vocab_size == 32768` e `assert total_params == 85_247_424`. | **`0–1.0 CU`** | Modello `mobilellm_85m_trimmed` con **`85,247,424`** parametri (`diff=0`), `vocab_size=32768`, 0 token `<unk>` su 50 espressioni LaTeX/Python. |
| **Fase 2.1B (FALLBACK): On-Policy `GKDTrainer` (`1.7B -> 99.11M`)** *(Ore 0–8, ~8.0h)* | **Colab L4** | Checkpoint `smollm2_20L_99m_cpt` | Eseguire `run_gkd.py` (`from trl.experimental.gkd import GKDConfig, GKDTrainer`) con `student=smollm2_20L_99m_cpt`, `teacher=HuggingFaceTB/SmolLM2-1.7B-Instruct` (**identico `V=49,152`**), `per_device_train_batch_size=2`, `gradient_accumulation_steps=8`, `max_length=1024`, `max_new_tokens=256`, `lmbda=0.25`, `beta=0.5`, **`max_steps=12200`**, `gradient_checkpointing=False` (`6.48–6.67 GiB` VRAM, `~100M` token). | **`28.0 CUs`** *(L4 8.0h)* | Checkpoint `smollm2_99m_gkd` su Drive; loss JSD convergente e capacità CoT chat acquisita. |
| **Fase 2.2: Recovery & Domain CoT SFT (`100M–150M` token)** *(Ore 4–7 / 8–10)* | **Colab L4** *(o **RTX 3060 Ti**)* | `mobilellm_85m_trimmed` *(o `smollm2_99m_gkd`)* | Eseguire `run_sft.py` sotto (`SFTConfig` + `SFTTrainer`, `max_length=2048`, `packing=True`, `use_liger_kernel=True` senza `fused_linear_cross_entropy=True`, `gradient_checkpointing=True`, `bf16=True`, lr `5e-5` -> `0`). *(Su RTX 3060 Ti occupa `2.76–3.31 GiB` di VRAM!)* | **`7.0 CUs`** *(L4 2.0h; `0 CU` su 3060 Ti)* | Checkpoint `nano_100m_sft` con formato risposta `\boxed{...}` consistente (`>95%` su sample check). |
| **Fase 2.3 (Notturna): Verifiable RL (`trl.GRPOTrainer`)** *(Ore 7–17 / 10–19 Notte)* | **RTX 3060 Ti (`8.0 GiB`)** (`$0 CU`) | `nano_100m_sft` in locale; `math-verify==0.9.0`, `reasoning-gym==0.1.25` | Eseguire `run_grpo.py` sotto su **`~12k` prompt filtrati `<= 512` token** (`gsm8k` train + `hendrycks_math` train + `Big-Math-RL-Verified` + `reasoning-gym`): `per_device_train_batch_size=8`, `gradient_accumulation_steps=4`, `num_generations=8`, `max_completion_length=512`, `bf16=True`, `use_liger_kernel=True` (no `max_prompt_length`, no `use_liger_loss`). Reward combinata `math_verify` (`####` + `\boxed{}`) + `reasoning_gym.get_score_answer_fn`. | **`0 CUs`** | Al risveglio del Giorno 3: ~`1,200–2,000` step GRPO completati con reward medio in crescita e senza collasso lunghezza. |

#### Script Python Fase 1.2A & 2.1B: `GKDConfig` + `GKDTrainer` (`trl==1.18.2`)
```python
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl.experimental.gkd import GKDConfig, GKDTrainer

STUDENT_PATH = "facebook/MobileLLM-R1.5-140M"       # Fallback: "./smollm2_20L_99m_cpt"
TEACHER_PATH = "facebook/MobileLLM-R1.5-950M"       # Fallback: "HuggingFaceTB/SmolLM2-1.7B-Instruct"
OUT_DIR = "/content/drive/MyDrive/nano_llm_ckpt/gkd_pretrim"

tok = AutoTokenizer.from_pretrained(STUDENT_PATH)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
if not tok.chat_template:
    tok.chat_template = (
        "{% for m in messages %}"
        "{{ '<|im_start|>' + m['role'] + '\n' + m['content'] + '<|im_end|>\n' }}"
        "{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
    )

train_ds = load_dataset("parquet", data_files="./data_shards/gkd_train.parquet", split="train")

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
    max_steps=12200,                 # 12200 * 16 seq * ~512 avg tok/seq = ~99.94M (~100M) token effettivi
    gradient_checkpointing=False,    # mantiene use_cache=True in generate(); VRAM L4 ~7.1-7.6 GiB
    save_strategy="steps",
    save_steps=250,
    save_total_limit=2,
    logging_steps=20,
    teacher_model_init_kwargs={"dtype": "bfloat16"},
)

student = AutoModelForCausalLM.from_pretrained(STUDENT_PATH, torch_dtype=torch.bfloat16)
trainer = GKDTrainer(
    model=student,
    teacher_model=TEACHER_PATH,
    args=cfg,
    train_dataset=train_ds,
    processing_class=tok,
)
trainer.train()
trainer.save_model(OUT_DIR)
tok.save_pretrained(OUT_DIR)
```

#### Script Python Fase 2.1A (Track Primario): Vocab Trim Deterministico `128,256 -> 32,768` (`85,247,424` params)
```python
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

SRC_DIR = "/content/drive/MyDrive/nano_llm_ckpt/gkd_pretrim"
OUT_DIR = "./mobilellm_85m_trimmed"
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
sft_sample = load_dataset("parquet", data_files="./data_shards/sft_train.parquet", split="train[:20000]")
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

model = AutoModelForCausalLM.from_pretrained(SRC_DIR, torch_dtype=torch.bfloat16)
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
reloaded = AutoModelForCausalLM.from_pretrained(OUT_DIR, torch_dtype=torch.bfloat16)
total_params = sum(p.numel() for p in set(reloaded.parameters()))
assert reloaded.config.vocab_size == TARGET_VOCAB
assert total_params == 85_247_424, f"Attesi 85,247,424, ottenuti {total_params:,}"
new_tok = AutoTokenizer.from_pretrained(OUT_DIR)
assert len(new_tok) == TARGET_VOCAB, f"Attesi {TARGET_VOCAB}, ottenuti {len(new_tok)}"
assert new_tok.chat_template is not None, "chat_template mancante dopo vocab trim!"
sample_expr = r"Solve \frac{3x + \sqrt{16}}{2} \leq 10 => \boxed{x \leq \frac{16}{3}}"
assert new_tok.decode(new_tok.encode(sample_expr), skip_special_tokens=True) == sample_expr
print(f"OK! {OUT_DIR}: vocab_size={reloaded.config.vocab_size}, total_params={total_params:,}")
```

#### Script Python Fase 2.2: `SFTConfig` + `SFTTrainer` (`trl==1.18.2`)
```python
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

MODEL_PATH = "./mobilellm_85m_trimmed"  # Fallback: "./smollm2_99m_gkd"
OUT_DIR = "./ckpts/nano_100m_sft"

tok = AutoTokenizer.from_pretrained(MODEL_PATH)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
if not tok.chat_template:
    tok.chat_template = (
        "{% for m in messages %}"
        "{{ '<|im_start|>' + m['role'] + '\n' + m['content'] + '<|im_end|>\n' }}"
        "{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
    )
ds = load_dataset("parquet", data_files="./data_shards/sft_train.parquet", split="train")

# Nota trl==1.18.2: use_liger_kernel=True (deprecato in v2.0 a favore di model_init_kwargs={"use_kernels": True})
# attiva internamente TRL add_fused_lm_head(); NON impostare liger_kernel_config={"fused_linear_cross_entropy": True}!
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

model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, torch_dtype=torch.bfloat16)
trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok)
trainer.train()
trainer.save_model(OUT_DIR)
tok.save_pretrained(OUT_DIR)
```

#### Script Python Fase 2.3 (Notturna su RTX 3060 Ti `8.0 GiB`): `GRPOConfig` + `GRPOTrainer` (`trl==1.18.2`)
```python
import json
import re
import torch
from datasets import Dataset, concatenate_datasets, load_dataset
from transformers import AutoTokenizer
from trl import GRPOConfig, GRPOTrainer
from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse, verify
import reasoning_gym

SFT_DIR = "./ckpts/nano_100m_sft"
OUT_DIR = "./ckpts/nano_100m_grpo"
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
cfg = GRPOConfig(
    output_dir=OUT_DIR,
    bf16=True,
    learning_rate=1e-5,
    num_generations=8,
    max_completion_length=512,
    per_device_train_batch_size=8,      # divisibile per num_generations=8
    gradient_accumulation_steps=4,
    gradient_checkpointing=True,
    use_liger_kernel=True,              # attiva TRL add_fused_lm_head(); NO fused_linear_cross_entropy=True
    save_steps=200,
    logging_steps=10,
)

trainer = GRPOTrainer(
    model=SFT_DIR,
    args=cfg,
    train_dataset=grpo_ds,
    processing_class=tok,
    reward_funcs=combined_reward_func,
)
trainer.train()
trainer.save_model(OUT_DIR)
tok.save_pretrained(OUT_DIR)
```

---

### GIORNO 3 — Selezione Checkpoint, Esportazione GGUF/MLX & Valutazione Finale Tier 1–4

| Fase & Finestra | Hardware | Prerequisiti | Azioni Concrete & Comandi | Stima CUs | Criterio di Uscita Verificabile |
|---|---|---|---|---|---|
| **Fase 3.1: Selezione Checkpoint & Ablazione Logica** *(Ore 0–3)* | **RTX 3060 Ti** *(+ opzionale **Colab L4**)* | Checkpoint `nano_100m_grpo` | Valutare gli ultimi 3 checkpoint su subset rapido (100 GSM8K + 100 BBH/ZebraLogic) per scegliere il picco prima di eventuale *reward hacking*; opzionale ciclo GRPO focalizzato solo su logica (`ProofWriter` + `reasoning-gym`, `2.0–2.5h`). | **`0–8.8 CUs`** *(L4 opz.)* | Checkpoint finale selezionato (`./final_nano_100m`) e verifica `sum(p.numel()) <= 100_000_000`. |
| **Fase 3.2: Build `llama.cpp`, Conversione GGUF & MLX + Benchmark Velocità** *(Ore 3–5)* | **RTX 3060 Ti** (`llama.cpp`) & **Mac Mini M4** (`mlx-lm==0.32.2`) | `./final_nano_100m` | 1. **RTX 3060 Ti (`llama.cpp` build CMake + CUDA):**<br>`git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp`<br>`cmake -B build -DGGML_CUDA=ON && cmake --build build -j`<br>`python3 convert_hf_to_gguf.py ../final_nano_100m --outtype f16 --outfile ../final_nano_100m-f16.gguf`<br>`./build/bin/llama-quantize ../final_nano_100m-f16.gguf ../final_nano_100m-q8_0.gguf Q8_0`<br>`./build/bin/llama-bench -m ../final_nano_100m-q8_0.gguf -p 512 -n 128 -ngl 99`<br>2. **Mac Mini M4 (`mlx-lm==0.32.2` CLI v0.32):**<br>`mlx_lm convert --hf-path ./final_nano_100m --mlx-path ./mlx_nano_100m -q --q-bits 8`<br>`mlx_lm generate --model ./mlx_nano_100m --prompt "Solve step by step: If 3x + 7 = 22, find x." --max-tokens 256` | `0 CUs` | `llama-bench` & `mlx_lm generate` passano con **`< 0.5 GiB` VRAM** su 3060 Ti, **`< 4.5 GiB` RAM** su M4 e **`>= 200+ tok/s`**. |
| **Fase 3.3: Valutazione Oggettiva Completa (Tier 1–4)** *(Ore 5–8)* | **RTX 3060 Ti** + **Mac Mini M4** | Suite `lm-eval==0.4.13`, `lighteval==0.13.0`, `math-verify==0.9.0`, `llama-cpp-python==0.3.37`, `mlx-lm==0.32.2` | Eseguire integralmente i comandi CLI e lo script Python del Protocollo (§5.1 di `02_risorse_e_protocollo_valutazione.md`): Core Math/Logic (`lm-eval`), BBH Logic+Math, `lighteval` (`gsm8k\|5,math_500\|0,arc:challenge\|0`), `SVAMP` + `WildEval/ZebraLogic`, Sanity Check EN (`hellaswag`, `winogrande`, `piqa`), parità GGUF (`local-completions` su `gsm8k` + `llama-cpp-python` logprobs su `arc_challenge`) e parità MLX (`mlx_lm evaluate`). | `0 CUs` | Tabella risultati salvata in `./eval_results/`; soglie minime Tier 1–4 soddisfatte (`GSM8K >= 15%`, `MATH500 >= 5–10%`, `BBH >= 28%`, `tok/s >= 80`). |

---

## 4. Piani di Fallback Completi per Colli di Bottiglia

| Scenario di Collo di Bottiglia | Condizione di Trigger | Azioni Immediate di Mitigazione | Impatto su Tempi & Risultato |
|---|---|---|---|
| **Fallback A: Colab Pro alloca solo T4 (`16.0 GiB`, no L4/A100)** | Step 0 rileva `Tesla T4` (`is_bf16_supported() == False`) | 1. Sostituire `bf16=True` con **`fp16=True` + `GradScaler`** e attenzione `sdpa`;<br>2. Per `GKDTrainer`, su T4 (`16.0 GiB`) usare **`per_device_train_batch_size=1, gradient_accumulation_steps=16, max_length=1024`** (`5.72–5.97 GiB` su Primario, `5.82–5.92 GiB` su Fallback) per evitare OOM;<br>3. Ridurre CPT Fallback a `1.0B` token su T4 (`~11h = ~15.4 CUs`) + `0.5B` overnight su RTX 3060 Ti; SFT e GRPO interamente su RTX 3060 Ti. | Consumo CUs ridotto; tempo orologio leggermente più lungo ma completo entro i 3 giorni. |
| **Fallback B: CUs Colab Pro quasi esauriti (`< 20 CUs`) o throttling** | Saldo CUs `< 20` o disconnessione quota GPU Pro | 1. Salvare immediatamente checkpoint + stato optimizer su Google Drive e scaricare su **RTX 3060 Ti (`8.0 GiB`)**;<br>2. Spostare SFT + ablazioni + GRPO su **RTX 3060 Ti overnight** (`~0.45–0.55B` token per notte da 10h con `add_fused_lm_head` + `GradCkpt` a `~2.76–3.31 GiB` VRAM);<br>3. Ridurre eventuale CPT a `0.8B` token ultra-curati (`FineMath-4plus`) e allocare il massimo budget su **GRPO/RLVR** (`10M–30M` token di rollout); usare **Mac Mini M4** (`mlx_lm lora`) per ablazioni secondarie ed eval. | Zero dipendenza dal cloud dal momento dello switch; mantiene il target minimo Tier 1–4. |
| **Fallback C: Disconnessione sessione Colab o limite `15 GB (~14.0 GiB)` Google Drive** | Chiusura tab browser (>90 min idle) o errore spazio su `/content/drive` | 1. Impostare `save_strategy="steps"` ogni **`15–20 minuti`** direttamente su `/content/drive/MyDrive/nano_llm_ckpt/` con **`save_total_limit=2`** (un checkpoint `<=140M` in BF16 + optimizer AdamW pesa ~`2.2 GB / 2.05 GiB`, quindi 2 checkpoint = `4.4 GB / 4.1 GiB < 14.0 GiB` Drive!);<br>2. Riprendere con `trainer.train(resume_from_checkpoint=True)` e dataset deterministico (`seed=42`, `.skip(...)`). | Perdita massima per crash `< 20 minuti` di calcolo. |
| **Fallback D: Gate manuale Meta (`MobileLLM-R1.5`) ritardato `> 2h` o rifiutato** | Ora 2 del Giorno 1 restituisce ancora `HTTP 401` su `MobileLLM-R1.5-140M` | Attivare immediatamente il **Track Fallback `SmolLM2-135M -> 20L` (`99,114,048` params, `Apache-2.0`, `gated=False`)** descritto in Fase 1.2B e 2.1B, guadagnando inoltre una licenza 100% utilizzabile commercialmente. | Nessun blocco del giorno 1; garantisce consegna completa in 3 giorni. |
