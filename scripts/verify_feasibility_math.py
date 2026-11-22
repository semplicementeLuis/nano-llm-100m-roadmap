#!/usr/bin/env python3
"""
Verifica matematica riproducibile per lo studio Nano LLM <= 100M (Logica & Matematica in Inglese).
Utilizza esclusivamente la standard library Python 3 (zero dipendenze esterne).

Verifica e stampa:
1. Conteggio esatto dei parametri (diff == 0 rispetto a Hugging Face safetensors.total)
   e conformita' rigorosa <= 100,000,000 per tutti i modelli target/fallback.
2. Costo computazionale di training (6N + attenzione causale con q_dim = n_q * d_h),
   overhead GradCkpt (8N + 8*L*q_dim*S) e attenzione piena (6N + 12*L*q_dim*S),
   throughput hardware, modellazione esplicita GKD (teacher forward + rollout autoregressivo
   model.generate() a lmbda=0.25, max_new_tokens=256) e budget CU su 3 giorni (<= 100 CUs).
3. Occupazione VRAM in training:
   - SFT/GRPO: GradCkpt + Liger/TRL add_fused_lm_head vs Standard HF + FP32 Logits (RTX 3060 Ti 8 GiB).
   - GKDTrainer (trl.experimental.gkd.GKDTrainer): 5x-6x tensori live [B, S, V] in generalized_jsd_loss
     per B=1,2,4,8 e S=1024,2048 su Primary (V=128,256) e Fallback (V=49,152).
4. Occupazione pesi + KV cache (ctx=2048, 4096, 32768) + VRAM/RAM totale e ceiling di banda
   in inferenza (FP16, Q8_0, Q4_K_M) su RTX 3060 Ti (8 GiB) e Mac Mini M4 (16 GiB UMA).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelArch:
    name: str
    vocab_size: int
    num_layers: int
    hidden_size: int
    ffn_size: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    tied_embeddings: bool = True
    is_gemma3: bool = False
    hf_safetensors_total: int | None = None
    must_be_le_100m: bool = False


def count_params(arch: ModelArch) -> tuple[int, int, int]:
    """Restituisce (emb_params, body_params, total_params)."""
    h = arch.hidden_size
    emb_params = arch.vocab_size * h if arch.tied_embeddings else 2 * arch.vocab_size * h
    attn_per_layer = 2 * h * (arch.num_q_heads * arch.head_dim) + 2 * h * (
        arch.num_kv_heads * arch.head_dim
    )
    mlp_per_layer = 3 * h * arch.ffn_size  # SwiGLU / GeGLU (gate, up, down)
    if arch.is_gemma3:
        # Gemma-3: 4 RMSNorm per layer (pre/post attn, pre/post mlp) + q_norm + k_norm
        norms_per_layer = 4 * h + 2 * arch.head_dim
    else:
        # Llama / SmolLM2 / MobileLLM-R1/R1.5 (Llama4ForCausalLM QK-norm non-affine)
        norms_per_layer = 2 * h
    per_layer = attn_per_layer + mlp_per_layer + norms_per_layer
    body_params = arch.num_layers * per_layer + h  # + final RMSNorm
    total_params = emb_params + body_params
    return emb_params, body_params, total_params


def verify_parameters() -> dict[str, tuple[ModelArch, int, int, int]]:
    models = [
        # --- Riferimenti verificati HF safetensors.total ---
        ModelArch(
            name="facebook/MobileLLM-R1.5-140M (pre-trim)",
            vocab_size=128_256,
            num_layers=15,
            hidden_size=576,
            ffn_size=2048,
            num_q_heads=9,
            num_kv_heads=3,
            head_dim=64,
            hf_safetensors_total=140_248_512,
            must_be_le_100m=False,
        ),
        ModelArch(
            name="facebook/MobileLLM-R1.5-360M (ref)",
            vocab_size=128_256,
            num_layers=15,
            hidden_size=1024,
            ffn_size=4096,
            num_q_heads=16,
            num_kv_heads=4,
            head_dim=64,
            hf_safetensors_total=359_431_168,
            must_be_le_100m=False,
        ),
        ModelArch(
            name="facebook/MobileLLM-R1.5-950M (teacher)",
            vocab_size=128_256,
            num_layers=22,
            hidden_size=1536,
            ffn_size=6144,
            num_q_heads=24,
            num_kv_heads=6,
            head_dim=64,
            hf_safetensors_total=949_685_760,
            must_be_le_100m=False,
        ),
        ModelArch(
            name="HuggingFaceTB/SmolLM2-135M (pre-prune)",
            vocab_size=49_152,
            num_layers=30,
            hidden_size=576,
            ffn_size=1536,
            num_q_heads=9,
            num_kv_heads=3,
            head_dim=64,
            hf_safetensors_total=134_515_008,
            must_be_le_100m=False,
        ),
        ModelArch(
            name="HuggingFaceTB/SmolLM2-1.7B-Instruct (teacher)",
            vocab_size=49_152,
            num_layers=24,
            hidden_size=2048,
            ffn_size=8192,
            num_q_heads=32,
            num_kv_heads=32,
            head_dim=64,
            hf_safetensors_total=1_711_376_384,
            must_be_le_100m=False,
        ),
        ModelArch(
            name="google/gemma-3-270m (ref)",
            vocab_size=262_144,
            num_layers=18,
            hidden_size=640,
            ffn_size=2048,
            num_q_heads=4,
            num_kv_heads=1,
            head_dim=256,
            is_gemma3=True,
            hf_safetensors_total=268_098_176,
            must_be_le_100m=False,
        ),
        # --- Configurazioni finali deployate <= 100M ---
        ModelArch(
            name="MobileLLM-R1.5-Trim-85M (PRIMARY A1)",
            vocab_size=32_768,
            num_layers=15,
            hidden_size=576,
            ffn_size=2048,
            num_q_heads=9,
            num_kv_heads=3,
            head_dim=64,
            must_be_le_100m=True,
        ),
        ModelArch(
            name="MobileLLM-R1.5-Trim-95M (PRIMARY A2)",
            vocab_size=49_152,
            num_layers=15,
            hidden_size=576,
            ffn_size=2048,
            num_q_heads=9,
            num_kv_heads=3,
            head_dim=64,
            must_be_le_100m=True,
        ),
        ModelArch(
            name="SmolLM2-Pruned-20L-99M (FALLBACK B1 Apache-2.0)",
            vocab_size=49_152,
            num_layers=20,
            hidden_size=576,
            ffn_size=1536,
            num_q_heads=9,
            num_kv_heads=3,
            head_dim=64,
            must_be_le_100m=True,
        ),
        ModelArch(
            name="SmolLM2-Pruned-22L-V32k-97M (FALLBACK B2)",
            vocab_size=32_768,
            num_layers=22,
            hidden_size=576,
            ffn_size=1536,
            num_q_heads=9,
            num_kv_heads=3,
            head_dim=64,
            must_be_le_100m=True,
        ),
        ModelArch(
            name="Gemma-3-Pruned-15L-V24k-99M (Alt)",
            vocab_size=24_576,
            num_layers=15,
            hidden_size=640,
            ffn_size=2048,
            num_q_heads=4,
            num_kv_heads=1,
            head_dim=256,
            is_gemma3=True,
            must_be_le_100m=True,
        ),
        ModelArch(
            name="Custom-Scratch-DeepThin-83M (Alt)",
            vocab_size=32_768,
            num_layers=22,
            hidden_size=512,
            ffn_size=1536,
            num_q_heads=8,
            num_kv_heads=2,
            head_dim=64,
            must_be_le_100m=True,
        ),
    ]

    print("=" * 100)
    print("1. VERIFICA ESATTA CONTEGGIO PARAMETRI (Formula vs HF safetensors.total)")
    print("=" * 100)
    print(
        f"{'Modello':<46} {'Emb':>12} {'Body':>12} {'Totale':>13} {'Diff HF':>9} {'<=100M':>8}"
    )
    print("-" * 100)

    results: dict[str, tuple[ModelArch, int, int, int]] = {}
    for m in models:
        emb, body, tot = count_params(m)
        diff_str = "N/A"
        if m.hf_safetensors_total is not None:
            diff = tot - m.hf_safetensors_total
            assert diff == 0, f"Mismatch su {m.name}: {tot} != {m.hf_safetensors_total}"
            diff_str = f"{diff:+d}"
        if m.must_be_le_100m:
            assert tot <= 100_000_000, f"Violazione <= 100M su {m.name}: {tot:,}"
        le_str = "PASS" if tot <= 100_000_000 else "NO (>100M)"
        print(f"{m.name:<46} {emb:>12,} {body:>12,} {tot:>13,} {diff_str:>9} {le_str:>8}")
        results[m.name] = (m, emb, body, tot)

    # Assert esatti valori attesi
    assert results["MobileLLM-R1.5-Trim-85M (PRIMARY A1)"][3] == 85_247_424
    assert results["MobileLLM-R1.5-Trim-95M (PRIMARY A2)"][3] == 94_684_608
    assert results["SmolLM2-Pruned-20L-99M (FALLBACK B1 Apache-2.0)"][3] == 99_114_048
    assert results["SmolLM2-Pruned-22L-V32k-97M (FALLBACK B2)"][3] == 96_757_056
    assert results["Gemma-3-Pruned-15L-V24k-99M (Alt)"][3] == 99_333_760
    assert results["Custom-Scratch-DeepThin-83M (Alt)"][3] == 83_122_688

    # Verifica che 21L SmolLM2 (V=49152) e 23L SmolLM2 (V=32768) superino 100M
    _, _, smol_21l = count_params(
        ModelArch("SmolLM2-21L", 49_152, 21, 576, 1536, 9, 3, 64)
    )
    _, _, smol_23l = count_params(
        ModelArch("SmolLM2-23L-V32k", 32_768, 23, 576, 1536, 9, 3, 64)
    )
    assert smol_21l == 102_654_144 and smol_21l > 100_000_000
    assert smol_23l == 100_297_152 and smol_23l > 100_000_000

    # Verifica Pythia-70M non-embedding body (GPTNeoX, untied V=50304, h=512, L=6, ffn=2048)
    pythia_emb = 2 * 50_304 * 512
    pythia_body = 6 * (4 * 512 + 3 * 512 * 512 + 3 * 512 + 512 * 512 + 512 + 512 * 2048 + 2048 + 2048 * 512 + 512) + 2 * 512
    assert pythia_emb == 51_511_296 and pythia_body == 18_915_328
    print("-" * 100)
    print(
        f"Verifica soglia layer SmolLM2: 21L (V=49152) = {smol_21l:,} (>100M), "
        f"23L (V=32768) = {smol_23l:,} (>100M)."
    )
    print(
        f"Verifica Pythia-70M: Emb untied = {pythia_emb:,} (51.5M), Body non-emb = {pythia_body:,} (18.9M)."
    )
    return results


def flops_per_token(
    params: int,
    layers: int,
    q_dim: int,
    seq_len: int = 2048,
    param_coeff: float = 6.0,
    attn_coeff: float = 6.0,
) -> float:
    """FLOPs/token di training: param_coeff*N + attn_coeff * L * (n_q * d_h) * S."""
    return param_coeff * params + attn_coeff * layers * q_dim * seq_len


def teacher_fwd_flops_per_token(params: int, layers: int, q_dim: int, seq_len: int) -> float:
    """FLOPs/token di solo forward del teacher (2N + 2*L*(n_q*d_h)*S)."""
    return 2.0 * params + 2.0 * layers * q_dim * seq_len


def verify_compute_and_cu() -> None:
    print("\n" + "=" * 100)
    print("2. VERIFICA FLOPs/TOKEN (6L*q_dim*S, GradCkpt 8L, Full Attn 12L), GKD ROLLOUT & BUDGET CU")
    print("=" * 100)

    configs = [
        ("Ref 100M (L=18, q_dim=512)", 100_000_000, 18, 512),
        ("MobileLLM-R1.5-Trim-85M (L=15, q_dim=576)", 85_247_424, 15, 576),
        ("MobileLLM-R1.5-140M pre-trim (L=15, q_dim=576)", 140_248_512, 15, 576),
        ("SmolLM2-Pruned-20L-99M (L=20, q_dim=576)", 99_114_048, 20, 576),
        ("Gemma-3-270M (L=18, q_dim=1024 != h=640)", 268_098_176, 18, 1024),
    ]

    print(
        f"{'Modello (S=2048)':<46} {'6N+6LqS':>11} {'8N+8LqS (Ckpt)':>16} {'6N+12LqS (Full)':>17}"
    )
    print("-" * 100)
    for label, p, l, qd in configs:
        c6 = flops_per_token(p, l, qd, 2048, 6.0, 6.0) / 1e9
        c8 = flops_per_token(p, l, qd, 2048, 8.0, 8.0) / 1e9
        c12 = flops_per_token(p, l, qd, 2048, 6.0, 12.0) / 1e9
        print(f"{label:<46} {c6:>11.3f} {c8:>16.3f} {c12:>17.3f}")

    c_100m = flops_per_token(100_000_000, 18, 512, 2048)
    c_85m_exact = flops_per_token(85_247_424, 15, 576, 2048)
    c_140m_exact = flops_per_token(140_248_512, 15, 576, 2048)
    c_99m_exact = flops_per_token(99_114_048, 20, 576, 2048)

    assert abs(c_100m / 1e9 - 0.713) < 1e-3
    assert abs(c_85m_exact / 1e9 - 0.618) < 1e-3
    assert abs(c_140m_exact / 1e9 - 0.948) < 1e-3
    assert abs(c_99m_exact / 1e9 - 0.736) < 1e-3

    gpus = [
        ("RTX 3060 Ti (8 GiB, locale)", 32.4, 0.0),
        ("Colab T4 (16 GiB, solo FP16)", 65.0, 1.4),
        ("Colab L4 (24 GiB, BF16)", 121.0, 3.5),
        ("Colab A100 (40 GiB, BF16)", 312.0, 12.5),
    ]

    print("\n--- Throughput su modello di riferimento N=100M (0.713 GFLOPs/tok) ---")
    print(
        f"{'GPU':<29} {'TFLOPS':>7} {'25% MFU tok/s (B/h)':>22} {'35% MFU tok/s (B/h)':>22} {'100 CUs @30% MFU':>20}"
    )
    print("-" * 100)
    for name, tflops, cu_h in gpus:
        tps_25 = (tflops * 1e12 * 0.25) / c_100m
        tps_35 = (tflops * 1e12 * 0.35) / c_100m
        tps_30 = (tflops * 1e12 * 0.30) / c_100m
        b_hr_25 = tps_25 * 3600 / 1e9
        b_hr_35 = tps_35 * 3600 / 1e9
        if cu_h > 0:
            hrs_100cu = 100.0 / cu_h
            b_100cu = (tps_30 * 3600 * hrs_100cu) / 1e9
            cu_str = f"{b_100cu:.2f} B ({hrs_100cu:.1f}h)"
        else:
            cu_str = "$0 CU (illimitato)"
        print(
            f"{name:<29} {tflops:>7.1f} "
            f"{tps_25:>9,.0f} ({b_hr_25:.3f} B/h) "
            f"{tps_35:>9,.0f} ({b_hr_35:.3f} B/h) "
            f"{cu_str:>20}"
        )

    # --- Modellazione esplicita GKDTrainer su Colab L4 (B=2, grad_accum=8, max_length=1024, max_new_tokens=256, lmbda=0.25) ---
    # Nota: gradient_checkpointing=False a B=2, S=1024 mantiene use_cache=True in GKDTrainer (~0.29-0.38 GiB act).
    l4_tflops = 121.0
    gkd_mfu = 0.22  # realistico per micro-batch B=2, S=1024 senza sequence packing
    gkd_max_steps = 12_200
    gkd_seq_per_step = 2 * 8  # B=2 * grad_accum=8 = 16 seq/step
    gkd_avg_seq_len = 512     # media conversazioni filtrate <= 1024 tok (DataCollatorForChatML)
    gkd_tokens = gkd_max_steps * gkd_seq_per_step * gkd_avg_seq_len  # 99,942,400 (~100M token effettivi)
    assert abs(gkd_tokens - 100_000_000) < 100_000
    gen_calls = (gkd_max_steps * 8) * 0.25  # 24,400 chiamate rollout (lmbda = 0.25)
    avg_gen_tok_per_call = 2 * 180          # B=2, media 180 tok generati (tetto max_new_tokens=256)
    gen_tokens_total = gen_calls * avg_gen_tok_per_call  # 8.784M tok generati

    # Primary Fase 1.2A: 140.25M student (15L) + 949.69M teacher (S=1024)
    p_stud_flops = flops_per_token(140_248_512, 15, 576, 1024) / 1e9
    p_teach_flops = teacher_fwd_flops_per_token(949_685_760, 22, 1536, 1024) / 1e9
    p_comb_flops = p_stud_flops + p_teach_flops
    p_fwdbwd_h = (gkd_tokens * p_comb_flops * 1e9) / (l4_tflops * 1e12 * gkd_mfu) / 3600.0
    p_decode_nom = 1150.0  # 1,150-1,200 tok/s (15L B=2 con KV cache su L4)
    p_gen_hi_h = gen_tokens_total / 1200.0 / 3600.0
    p_gen_nom_h = gen_tokens_total / p_decode_nom / 3600.0
    p_gen_slow_h = gen_tokens_total / 800.0 / 3600.0   # sensitivita' eager 800 tok/s
    p_smoke_h = 0.60  # smoke eval 100 GSM8K + 100 MATH500 su 2 checkpoint + setup
    p_gkd_hi_h = p_fwdbwd_h + p_gen_hi_h + p_smoke_h
    p_gkd_nom_h = p_fwdbwd_h + p_gen_nom_h + p_smoke_h
    p_gkd_slow_h = p_fwdbwd_h + p_gen_slow_h + p_smoke_h

    # Fallback Fase 2.1B: 99.11M student (20L) + 1.71B teacher (S=1024)
    # 20L lancia ~33% piu' kernel CUDA/token rispetto a 15L a B=2 -> decode piu' lento (950-1,000 vs 1,150-1,200 tok/s)
    f_stud_flops = flops_per_token(99_114_048, 20, 576, 1024) / 1e9
    f_teach_flops = teacher_fwd_flops_per_token(1_711_376_384, 24, 2048, 1024) / 1e9
    f_comb_flops = f_stud_flops + f_teach_flops
    f_fwdbwd_h = (gkd_tokens * f_comb_flops * 1e9) / (l4_tflops * 1e12 * gkd_mfu) / 3600.0
    f_decode_nom = 950.0   # 950-1,000 tok/s (20L B=2 su L4, ~20% piu' lento di 15L)
    assert f_decode_nom < p_decode_nom
    f_gen_hi_h = gen_tokens_total / 1000.0 / 3600.0
    f_gen_nom_h = gen_tokens_total / f_decode_nom / 3600.0
    f_gen_slow_h = gen_tokens_total / 800.0 / 3600.0   # sensitivita' eager 800 tok/s
    f_gkd_hi_h = f_fwdbwd_h + f_gen_hi_h
    f_gkd_nom_h = f_fwdbwd_h + f_gen_nom_h
    f_gkd_slow_h = f_fwdbwd_h + f_gen_slow_h

    print("\n--- Modellazione Esplicita GKDTrainer (L4, B=2, grad_accum=8, max_steps=12200, S=1024, max_new_tokens=256, lmbda=0.25) ---")
    print(
        f"Primary 1.2A (15L, {gkd_tokens/1e6:.2f}M tok): stud={p_stud_flops:.3f} + teach={p_teach_flops:.3f} = {p_comb_flops:.3f} GFLOPs/tok | "
        f"fwd/bwd={p_fwdbwd_h:.2f}h + gen({gen_tokens_total/1e6:.2f}M tok)={p_gen_hi_h:.2f}-{p_gen_nom_h:.2f}h (slow 800 tok/s: {p_gen_slow_h:.2f}h) + smoke={p_smoke_h:.2f}h -> "
        f"{p_gkd_hi_h:.2f}-{p_gkd_nom_h:.2f}h (slow: {p_gkd_slow_h:.2f}h | budget: 7.0h)"
    )
    print(
        f"Fallback 2.1B (20L, {gkd_tokens/1e6:.2f}M tok): stud={f_stud_flops:.3f} + teach={f_teach_flops:.3f} = {f_comb_flops:.3f} GFLOPs/tok | "
        f"fwd/bwd={f_fwdbwd_h:.2f}h + gen({gen_tokens_total/1e6:.2f}M tok)={f_gen_hi_h:.2f}-{f_gen_nom_h:.2f}h (slow 800 tok/s: {f_gen_slow_h:.2f}h) -> "
        f"{f_gkd_hi_h:.2f}-{f_gkd_nom_h:.2f}h (slow: {f_gkd_slow_h:.2f}h | budget: 8.0h)"
    )

    assert p_gkd_slow_h <= 7.0, f"Primary 1.2A supera budget 7.0h anche a 800 tok/s: {p_gkd_slow_h:.2f}h"
    assert f_gkd_slow_h <= 8.0, f"Fallback 2.1B supera budget 8.0h anche a 800 tok/s: {f_gkd_slow_h:.2f}h"

    # --- Budget CU completo su 3 giorni (L4 @ 3.5 CU/h, inclusi Step 0 = 0.5 CU e Fase 2.1A = 0-1.0 CU) ---
    primary_step0_cu = 0.5
    primary_12a_cu = 7.0 * 3.5     # 24.5 CUs (incl. buffer decode)
    primary_21a_cu = 1.0           # 0 CU se su Mac Mini M4, max 1.0 CU se su Colab
    primary_22_cu = 2.0 * 3.5      # 7.0 CUs (SFT 150M tok su L4; 0 CU se su 3060 Ti)
    primary_31_cu = 2.5 * 3.5      # 8.75 CUs (~8.8 CUs opzionale L4)
    primary_cus_core = primary_step0_cu + primary_12a_cu + primary_22_cu
    primary_cus_max = primary_cus_core + primary_21a_cu + primary_31_cu

    fallback_step0_cu = 0.5
    fallback_12b_cu = 7.0 * 3.5    # 24.5 CUs (CPT 1.2B tok FineMath su L4)
    fallback_21b_cu = 8.0 * 3.5    # 28.0 CUs (GKD 100M tok su L4, incl. buffer decode)
    fallback_22_cu = 2.0 * 3.5     # 7.0 CUs (SFT 150M tok su L4)
    fallback_31_cu = 2.0 * 3.5     # 7.0 CUs (buffer opzionale L4)
    fallback_cus_core = fallback_step0_cu + fallback_12b_cu + fallback_21b_cu + fallback_22_cu
    fallback_cus_max = fallback_cus_core + fallback_31_cu

    assert primary_cus_max <= 100.0 and primary_cus_max < 45.0
    assert fallback_cus_max <= 100.0 and fallback_cus_max < 70.0
    print("-" * 100)
    print(
        f"Budget Colab Pro 3 Giorni (L4 @ 3.5 CU/h, incl. Step 0=0.5 CU & 2.1A=0-1.0 CU):\n"
        f"  - Track Primario : core={primary_cus_core:.2f} CUs | max con 2.1A+3.1 opzionali={primary_cus_max:.2f} CUs (<= 100 CUs)\n"
        f"  - Track Fallback : core={fallback_cus_core:.2f} CUs | max con 3.1 opzionale     ={fallback_cus_max:.2f} CUs (<= 100 CUs)"
    )


def verify_training_vram() -> None:
    print("\n" + "=" * 100)
    print("3. VERIFICA VRAM TRAINING — SFT/GRPO (Liger/TRL Fused Head) vs GKDTrainer (5x-6x [B, S, V])")
    print("=" * 100)

    # A. SFT / GRPO su RTX 3060 Ti (8.0 GiB)
    n = 100_000_000
    static_gib = (16 * n) / (1024**3)       # 1.490 GiB (16N: pesi+grad+AdamW, GRPO beta=0.0)
    static_ref_gib = (18 * n) / (1024**3)   # 1.676 GiB (18N: se ref_model frozen con beta > 0)
    assert abs(static_gib - 1.49) < 0.005
    assert abs(static_ref_gib - 1.68) < 0.005
    cuda_overhead_gib = 0.50
    v_smol = 49_152
    s = 2048
    d = 512
    layers = 22

    print("--- A. SFT (N=100M, S=2048, L=22, d=512, V=49,152) ---")
    print(f"{'Batch B':>8} {'GradCkpt + Liger/FusedLM (GiB)':>32} {'Standard HF + FP32 Logits (GiB)':>33} {'8 GiB 3060 Ti?':>20}")
    print("-" * 96)
    for b in [2, 4, 8, 16, 32]:
        act_ckpt_gib = (1.62 * b * s * d * 2 * layers) / (1024**3)
        liger_total = static_gib + cuda_overhead_gib + 0.21 + act_ckpt_gib
        logits_fp32_gib = (b * s * v_smol * 4) / (1024**3)
        grad_logits_bf16_gib = (b * s * v_smol * 2) / (1024**3)
        act_no_ckpt_gib = (8.64 * b * s * d * 2 * layers) / (1024**3)
        std_total = static_gib + 0.56 + logits_fp32_gib + grad_logits_bf16_gib + act_no_ckpt_gib
        ok_str = "Liger YES / Std OOM" if (liger_total < 8.0 and std_total > 8.0) else (
            "Liger YES / Std YES" if std_total < 8.0 else "Liger OOM"
        )
        print(f"{b:>8} {liger_total:>32.2f} {std_total:>33.2f} {ok_str:>20}")
        assert liger_total < 5.0
        if b >= 8:
            assert std_total > 8.0

    # B. GKDTrainer (trl.experimental.gkd.GKDTrainer) Dual-Logits [B, S, V] JSD VRAM Matrix
    # TRL add_fused_lm_head NON si applica a GKDTrainer: generalized_jsd_loss mantiene 5-6 tensori [B, S, V] live
    # (student_logits, teacher_logits, student_log_probs, teacher_log_probs, mixture_log_probs/kl, grad_logits).
    gkd_tracks = [
        ("Primary (140.25M + 949.69M, V=128,256)", 140_248_512, 949_685_760, 128_256, 15, 576),
        ("Fallback (99.11M + 1.71B, V=49,152)", 99_114_048, 1_711_376_384, 49_152, 20, 576),
    ]

    print("\n--- B. GKDTrainer Dual-Logits JSD VRAM (BF16, 5x-6x [B, S, V] + Static + GradCkpt / No-Ckpt) ---")
    for label, n_s, n_t, v, l_s, d_s in gkd_tracks:
        static_s = (16 * n_s) / (1024**3)
        static_t = (2 * n_t) / (1024**3)
        static_tot = static_s + static_t
        print(f"\n>>> {label} | Static={static_tot:.2f} GiB (Student={static_s:.2f} + Teacher={static_t:.2f})")
        print(
            f"{'S':>6} {'B':>4} {'1x[B,S,V] BF16':>15} {'5x-6x JSD (GiB)':>18} "
            f"{'Tot GradCkpt (GiB)':>20} {'Tot No-Ckpt (GiB)':>20} {'Verdetto Hardware':>24}"
        )
        print("-" * 114)
        for s_len in [1024, 2048]:
            for b in [1, 2, 4, 8]:
                one_tensor_gib = (b * s_len * v * 2) / (1024**3)
                jsd_5x = 5.0 * one_tensor_gib
                jsd_6x = 6.0 * one_tensor_gib
                act_ckpt = (1.62 * b * s_len * d_s * 2 * l_s) / (1024**3)
                act_nockpt = (8.64 * b * s_len * d_s * 2 * l_s) / (1024**3)
                tot_ckpt_lo = static_tot + 0.50 + act_ckpt + jsd_5x
                tot_ckpt_hi = static_tot + 0.50 + act_ckpt + jsd_6x
                tot_nockpt_lo = static_tot + 0.50 + act_nockpt + jsd_5x
                tot_nockpt_hi = static_tot + 0.50 + act_nockpt + jsd_6x
                if tot_ckpt_hi > 24.0:
                    verdict = "OOM L4 (24 GiB)!"
                elif tot_ckpt_hi > 15.0:
                    verdict = "T4 OOM / L4 Tight"
                elif tot_ckpt_hi > 8.0:
                    verdict = "3060Ti OOM / L4 OK"
                else:
                    verdict = "L4 SAFE (<8 GiB)"
                print(
                    f"{s_len:>6} {b:>4} {one_tensor_gib:>12.2f} GiB "
                    f"{jsd_5x:>6.2f}-{jsd_6x:<6.2f} GiB "
                    f"{tot_ckpt_lo:>7.2f}-{tot_ckpt_hi:<7.2f} GiB "
                    f"{tot_nockpt_lo:>7.2f}-{tot_nockpt_hi:<7.2f} GiB "
                    f"{verdict:>24}"
                )
                # Asserzioni chiave:
                if v == 128_256 and s_len == 2048 and b == 8:
                    assert tot_ckpt_lo > 24.0, "Primary B=8, S=2048 deve risultare OOM su L4 24 GiB"
                if v == 49_152 and s_len == 2048 and b >= 4:
                    assert tot_ckpt_lo > 8.0, "Fallback B>=4, S=2048 deve superare 8 GiB RTX 3060 Ti"
                if s_len == 1024 and b <= 2:
                    assert tot_nockpt_hi < 12.0, "Configurazione target B<=2, S=1024 deve stare sotto 12 GiB su L4"


def verify_inference() -> None:
    print("\n" + "=" * 100)
    print("4. VERIFICA MEMORIA E VELOCITA' INFERENZA LOCALE (RTX 3060 Ti 8 GiB vs Mac Mini M4 16 GiB)")
    print("=" * 100)

    candidates = [
        ("MobileLLM-R1.5-Trim-85M (PRIMARY)", 85_247_424, 18_874_368, 15, 3, 64),
        ("SmolLM2-Pruned-20L-99M (FALLBACK)", 99_114_048, 28_311_552, 20, 3, 64),
    ]

    bw_3060ti = 448.0e9
    bw_m4 = 120.0e9

    for name, tot_p, emb_p, layers, kv_h, h_dim in candidates:
        body_p = tot_p - emb_p
        w_fp16_mib = (tot_p * 2.0) / (1024**2)
        w_q8_mib = (tot_p * 1.0625) / (1024**2)
        w_q4km_mib = (emb_p * 1.0625 + body_p * 0.5625) / (1024**2)

        print(f"\n>>> {name} ({tot_p:,} params | L={layers}, KV={kv_h}x{h_dim})")
        print(f"    Pesi: FP16 = {w_fp16_mib:.1f} MiB | Q8_0 = {w_q8_mib:.1f} MiB | Q4_K_M = {w_q4km_mib:.1f} MiB")

        for ctx in [2048, 4096, 32768]:
            kv_bytes = 2 * layers * (kv_h * h_dim) * ctx * 2
            kv_mib = kv_bytes / (1024**2)
            print(f"    KV Cache FP16 (ctx={ctx:>5}): {kv_mib:>6.1f} MiB ({kv_bytes / ctx:,.0f} B/tok)")

        print(
            f"    {'Formato':<8} {'W+KV(4k) MiB':>13} {'3060Ti Tot VRAM':>16} "
            f"{'M4 Tot RAM':>13} {'3060Ti BW Ceil':>15} {'M4 BW Ceil':>12}"
        )
        kv_4k_bytes = 2 * layers * (kv_h * h_dim) * 4096 * 2
        for fmt, w_mib in [("FP16", w_fp16_mib), ("Q8_0", w_q8_mib), ("Q4_K_M", w_q4km_mib)]:
            w_bytes = w_mib * (1024**2)
            tot_bytes = w_bytes + kv_4k_bytes
            tot_mib = tot_bytes / (1024**2)
            vram_3060_gib = tot_mib / 1024.0 + 0.25
            ram_m4_gib = tot_mib / 1024.0 + 4.20
            assert vram_3060_gib < 1.0
            assert ram_m4_gib < 11.0
            bw_ceil_3060 = (bw_3060ti * 0.65) / tot_bytes
            bw_ceil_m4 = (bw_m4 * 0.65) / tot_bytes
            print(
                f"    {fmt:<8} {tot_mib:>13.1f} {vram_3060_gib:>12.2f} GiB "
                f"{ram_m4_gib:>9.2f} GiB {bw_ceil_3060:>11,.0f} tok/s {bw_ceil_m4:>8,.0f} tok/s"
            )


def main() -> None:
    verify_parameters()
    verify_compute_and_cu()
    verify_training_vram()
    verify_inference()
    print("\n[OK] Tutte le asserzioni matematiche e i vincoli <= 100M / <= 100 CUs / 8 GiB / 16 GiB / 24 GiB sono VERIFICATI.")


if __name__ == "__main__":
    main()
