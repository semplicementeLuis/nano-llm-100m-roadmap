import json
import os
from dataclasses import asdict, dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import create_causal_mask, create_chunked_causal_mask


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(x.dtype) * self.weight


class OffsetDynamicCache:
    """View leggera su DynamicCache che rimappa layer_idx -> slot_offset + layer_idx."""

    def __init__(self, base_cache: DynamicCache, slot_offset: int):
        self.base_cache = base_cache
        self.slot_offset = slot_offset

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        return self.base_cache.update(
            key_states, value_states, self.slot_offset + layer_idx, cache_kwargs=cache_kwargs
        )

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return self.base_cache.get_seq_length(self.slot_offset + layer_idx)

    def get_mask_sizes(self, cache_position, layer_idx: int = 0):
        return self.base_cache.get_mask_sizes(cache_position, self.slot_offset + layer_idx)

    def __getattr__(self, name):
        return getattr(self.base_cache, name)


@dataclass
class RecurrentConfig:
    prelude_layers: int = 3       # layers[0:3]
    core_start: int = 3           # layers[3:12] (9 layer ricorsivi)
    core_end: int = 12
    coda_start: int = 12          # layers[12:15] (3 layer)
    k_max: int = 8
    anchor_rank: int = 128
    halting_hidden: int = 128
    halt_threshold: float = 0.5


class RecurrentMobileLLM(nn.Module):
    """
    Wrapper Recurrent-Depth + Adaptive Halting sopra MobileLLM-R1.5-Trim-85M (Llama4ForCausalLM).
    - Step 0 = identita' matematica esatta rispetto al checkpoint baseline per ogni K in 1..K_max.
    - Parametri aggiunti: +234,689 (~0.235M) -> totale 85,482,113 (<= 100M).
    """

    def __init__(self, base_model: nn.Module, rcfg: Optional[RecurrentConfig] = None):
        super().__init__()
        self.base_model = base_model
        self.config = base_model.config
        self.rcfg = rcfg or RecurrentConfig()

        h = self.config.hidden_size
        k_max = self.rcfg.k_max
        assert self.config.num_hidden_layers == 15, f"Attesi 15 layer, trovati {self.config.num_hidden_layers}"
        assert self.rcfg.prelude_layers == self.rcfg.core_start
        assert self.rcfg.core_end == self.rcfg.coda_start

        # 1. Loop-step embeddings (k=1..K_max) -> 8 * 576 = 4,608 params
        self.loop_step_embeddings = nn.Parameter(torch.zeros(k_max, h))

        # 2. Pre-loop RMSNorm per step k=2..K_max -> 7 * 576 = 4,032 params
        self.loop_norms = nn.ModuleList([RMSNorm(h) for _ in range(k_max - 1)])

        # 3. Residual gates zero-init per k=2..K_max -> 7 * 576 = 4,032 params
        self.loop_gates = nn.Parameter(torch.zeros(k_max - 1, h))

        # 4. Input anchor projection (576 -> 128 -> 576, up-proj zero-init) -> 147,456 params
        self.input_anchor_down = nn.Linear(h, self.rcfg.anchor_rank, bias=False)
        self.input_anchor_up = nn.Linear(self.rcfg.anchor_rank, h, bias=False)
        nn.init.zeros_(self.input_anchor_up.weight)

        # 5. Halting head (RMSNorm(576) -> Linear(576,128) -> SiLU -> Linear(128,1)) -> 74,561 params
        self.halting_head = nn.Sequential(
            RMSNorm(h),
            nn.Linear(h, self.rcfg.halting_hidden),
            nn.SiLU(),
            nn.Linear(self.rcfg.halting_hidden, 1),
        )
        nn.init.zeros_(self.halting_head[-1].weight)
        nn.init.zeros_(self.halting_head[-1].bias)

    def count_parameters(self) -> Tuple[int, int]:
        base_p = sum(p.numel() for p in set(self.base_model.parameters()))
        total_p = sum(p.numel() for p in set(self.parameters()))
        return total_p, total_p - base_p

    def _run_layers(
        self,
        hidden_states: torch.Tensor,
        layer_indices,
        causal_mask_mapping,
        position_ids: torch.Tensor,
        freq_cis,
        past_key_values: Optional[DynamicCache],
        slot_offset: int,
        use_cache: bool,
    ) -> torch.Tensor:
        layers = self.base_model.model.layers
        cache_view = OffsetDynamicCache(past_key_values, slot_offset) if (use_cache and past_key_values is not None) else None
        for idx in layer_indices:
            layer = layers[idx]
            mask = causal_mask_mapping[self.config.layer_types[idx]]
            hidden_states = layer(
                hidden_states,
                attention_mask=mask,
                position_ids=position_ids,
                past_key_values=cache_view,
                use_cache=use_cache,
                position_embeddings=freq_cis,
            )
        return hidden_states

    def _halting_logit(self, hidden_states: torch.Tensor, attention_mask: Optional[torch.Tensor]) -> torch.Tensor:
        # Mean-pooling sui token validi -> [B, H] -> [B]
        if attention_mask is not None and attention_mask.ndim == 2:
            m = attention_mask.to(hidden_states.dtype).unsqueeze(-1)
            pooled = (hidden_states * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        else:
            pooled = hidden_states.mean(dim=1)
        return self.halting_head(pooled).squeeze(-1)

    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        past_key_values: Optional[DynamicCache] = None,
        use_cache: bool = False,
        num_loops: int = 1,
        adaptive: bool = False,
        sample_halt: bool = False,
        halt_threshold: Optional[float] = None,
        truncated_bptt_steps: Optional[int] = None,
        labels: Optional[torch.LongTensor] = None,
    ):
        assert 1 <= num_loops <= self.rcfg.k_max
        core_len = self.rcfg.core_end - self.rcfg.core_start
        base_inner = self.base_model.model

        inputs_embeds = base_inner.embed_tokens(input_ids)
        if use_cache and past_key_values is None:
            past_key_values = DynamicCache()

        if position_ids is None:
            past_seen = past_key_values.get_seq_length(0) if past_key_values is not None else 0
            if past_seen == 0 and attention_mask is not None and attention_mask.ndim == 2:
                position_ids = (attention_mask.long().cumsum(dim=-1) - 1).clamp(min=0)
            else:
                position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen
                position_ids = position_ids.unsqueeze(0).expand(inputs_embeds.shape[0], -1)

        mask_kwargs = {
            "config": self.config,
            "inputs_embeds": inputs_embeds,
            "attention_mask": attention_mask,
            "past_key_values": past_key_values,
            "position_ids": position_ids,
        }
        causal_mask_mapping = {
            "full_attention": create_causal_mask(**mask_kwargs),
            "chunked_attention": create_chunked_causal_mask(**mask_kwargs),
        }
        freq_cis = base_inner.rotary_emb(inputs_embeds, position_ids)

        # 1. PRELUDE (layers 0..2, cache slots 0..2)
        h0 = self._run_layers(
            inputs_embeds,
            range(0, self.rcfg.prelude_layers),
            causal_mask_mapping,
            position_ids,
            freq_cis,
            past_key_values,
            slot_offset=0,
            use_cache=use_cache,
        )

        # 2. RECURRENT CORE (layers 3..11)
        # Slot mapping per cache:
        #   step k=1: slot_offset = 0  -> usa slot 3..11
        #   step k>=2: slot_offset = (k - 1) * core_len -> usa slot 12..20, 21..29, ...
        #   coda: slot_offset = (k_max - 1) * core_len  -> usa slot 75..77
        max_k = self.rcfg.k_max if adaptive else num_loops
        tau = self.rcfg.halt_threshold if halt_threshold is None else halt_threshold

        # Ciclo k = 1 (identico al modello baseline)
        h = self._run_layers(
            h0,
            range(self.rcfg.core_start, self.rcfg.core_end),
            causal_mask_mapping,
            position_ids,
            freq_cis,
            past_key_values,
            slot_offset=0,
            use_cache=use_cache,
        )
        used_k = 1
        halt_logits_list = []
        halt_log_prob = torch.zeros(input_ids.shape[0], device=input_ids.device, dtype=torch.float32)

        anchor = self.input_anchor_up(F.silu(self.input_anchor_down(h0)))

        for k in range(2, max_k + 1):
            if adaptive:
                z_k = self._halting_logit(h, attention_mask)
                halt_logits_list.append(z_k)
                p_halt = torch.sigmoid(z_k.float())
                if sample_halt:
                    # Decisione batch-level (per compatibilita' pulita con KV cache e GRPO)
                    p_mean = p_halt.mean().clamp(1e-4, 1.0 - 1e-4)
                    stop = bool(torch.bernoulli(p_mean).item() > 0.5)
                    halt_log_prob = halt_log_prob + (torch.log(p_mean) if stop else torch.log(1.0 - p_mean))
                else:
                    stop = bool(p_halt.mean().item() >= tau)
                if stop:
                    break

            # Truncated BPTT opzionale durante training per limitare VRAM su 3060 Ti
            if self.training and truncated_bptt_steps is not None and (max_k - k + 1) > truncated_bptt_steps:
                with torch.no_grad():
                    u = self.loop_norms[k - 2](h) + self.loop_step_embeddings[k - 1].to(h.dtype) + anchor
                    delta = self._run_layers(
                        u,
                        range(self.rcfg.core_start, self.rcfg.core_end),
                        causal_mask_mapping,
                        position_ids,
                        freq_cis,
                        past_key_values,
                        slot_offset=(k - 1) * core_len,
                        use_cache=use_cache,
                    )
                    gate = torch.tanh(self.loop_gates[k - 2]).to(h.dtype)
                    h = (h + gate * delta).detach()
            else:
                u = self.loop_norms[k - 2](h) + self.loop_step_embeddings[k - 1].to(h.dtype) + anchor
                delta = self._run_layers(
                    u,
                    range(self.rcfg.core_start, self.rcfg.core_end),
                    causal_mask_mapping,
                    position_ids,
                    freq_cis,
                    past_key_values,
                    slot_offset=(k - 1) * core_len,
                    use_cache=use_cache,
                )
                gate = torch.tanh(self.loop_gates[k - 2]).to(h.dtype)
                h = h + gate * delta
            used_k = k

        # 3. CODA (layers 12..14, slot fissi in fondo alla cache)
        coda_offset = (self.rcfg.k_max - 1) * core_len
        h = self._run_layers(
            h,
            range(self.rcfg.coda_start, self.config.num_hidden_layers),
            causal_mask_mapping,
            position_ids,
            freq_cis,
            past_key_values,
            slot_offset=coda_offset,
            use_cache=use_cache,
        )
        h = base_inner.norm(h)
        logits = self.base_model.lm_head(h)

        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )

        return {
            "loss": loss,
            "logits": logits,
            "past_key_values": past_key_values if use_cache else None,
            "used_k": used_k,
            "halt_log_prob": halt_log_prob,
            "halt_logits": halt_logits_list,
        }

    def select_k_discrete(
        self,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor] = None,
        sample: bool = False,
        eps_explore: float = 0.0,
        halt_threshold: Optional[float] = None,
    ):
        """
        Policy Adaptive Halting sui 4 regimi K in {1, 2, 4, 8} basata su self.halting_head
        valutata dopo i cicli k=1, k=2, k=4 sul prompt (prefill):
          P(K=1) = p1
          P(K=2) = (1-p1) * p2
          P(K=4) = (1-p1) * (1-p2) * p4
          P(K=8) = (1-p1) * (1-p2) * (1-p4)
        Restituisce (chosen_k, log_prob_k, entropy_k, probs_4).
        """
        base_inner = self.base_model.model
        inputs_embeds = base_inner.embed_tokens(input_ids)
        if attention_mask is not None and attention_mask.ndim == 2:
            position_ids = (attention_mask.long().cumsum(dim=-1) - 1).clamp(min=0)
        else:
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device).unsqueeze(0).expand(inputs_embeds.shape[0], -1)

        mask_kwargs = {
            "config": self.config,
            "inputs_embeds": inputs_embeds,
            "attention_mask": attention_mask,
            "past_key_values": None,
            "position_ids": position_ids,
        }
        causal_mask_mapping = {
            "full_attention": create_causal_mask(**mask_kwargs),
            "chunked_attention": create_chunked_causal_mask(**mask_kwargs),
        }
        freq_cis = base_inner.rotary_emb(inputs_embeds, position_ids)

        # Prefill leggero senza gradienti sul backbone per la sola decisione K (i gradienti passano in halting_head)
        with torch.no_grad():
            h0 = self._run_layers(
                inputs_embeds, range(0, self.rcfg.prelude_layers),
                causal_mask_mapping, position_ids, freq_cis, None, 0, False,
            )
            anchor = self.input_anchor_up(F.silu(self.input_anchor_down(h0)))
            h1 = self._run_layers(
                h0, range(self.rcfg.core_start, self.rcfg.core_end),
                causal_mask_mapping, position_ids, freq_cis, None, 0, False,
            )
            # Ciclo k=2
            u2 = self.loop_norms[0](h1) + self.loop_step_embeddings[1].to(h1.dtype) + anchor
            h2 = h1 + torch.tanh(self.loop_gates[0]).to(h1.dtype) * self._run_layers(
                u2, range(self.rcfg.core_start, self.rcfg.core_end),
                causal_mask_mapping, position_ids, freq_cis, None, 0, False,
            )
            # Cicli k=3, 4
            h = h2
            for k in (3, 4):
                uk = self.loop_norms[k - 2](h) + self.loop_step_embeddings[k - 1].to(h.dtype) + anchor
                h = h + torch.tanh(self.loop_gates[k - 2]).to(h.dtype) * self._run_layers(
                    uk, range(self.rcfg.core_start, self.rcfg.core_end),
                    causal_mask_mapping, position_ids, freq_cis, None, 0, False,
                )
            h4 = h

        p1 = torch.sigmoid(self._halting_logit(h1.detach(), attention_mask).float()).mean().clamp(1e-4, 1.0 - 1e-4)
        p2 = torch.sigmoid(self._halting_logit(h2.detach(), attention_mask).float()).mean().clamp(1e-4, 1.0 - 1e-4)
        p4 = torch.sigmoid(self._halting_logit(h4.detach(), attention_mask).float()).mean().clamp(1e-4, 1.0 - 1e-4)

        probs = torch.stack([
            p1,
            (1.0 - p1) * p2,
            (1.0 - p1) * (1.0 - p2) * p4,
            (1.0 - p1) * (1.0 - p2) * (1.0 - p4),
        ]).clamp(min=1e-6)
        probs = probs / probs.sum()

        k_vals = [1, 2, 4, 8]
        if sample:
            if eps_explore > 0.0 and torch.rand(1).item() < eps_explore:
                idx = int(torch.randint(0, 4, (1,)).item())
            else:
                idx = int(torch.multinomial(probs, 1).item())
        else:
            tau = self.rcfg.halt_threshold if halt_threshold is None else halt_threshold
            if p1.item() >= tau:
                idx = 0
            elif p2.item() >= tau:
                idx = 1
            elif p4.item() >= tau:
                idx = 2
            else:
                idx = 3

        log_prob = torch.log(probs[idx])
        entropy = -(probs * torch.log(probs)).sum()
        return k_vals[idx], log_prob, entropy, probs

    @torch.no_grad()
    def generate_recurrent(
        self,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor] = None,
        max_new_tokens: int = 256,
        num_loops: int = 1,
        adaptive: bool = False,
        halt_threshold: Optional[float] = None,
        do_sample: bool = False,
        temperature: float = 1.0,
        repetition_penalty: float = 1.0,
        eos_token_id=None,
        pad_token_id: Optional[int] = None,
        use_cache: bool = True,
    ):
        """Generazione autoregressiva con KV cache multi-step. In modalita' adaptive, K* viene deciso sul prefill."""
        device = input_ids.device
        bsz = input_ids.shape[0]
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)

        if eos_token_id is None:
            eos_ids = None
        elif isinstance(eos_token_id, (list, tuple, set)):
            eos_ids = torch.tensor(list(eos_token_id), device=device, dtype=torch.long)
        else:
            eos_ids = torch.tensor([int(eos_token_id)], device=device, dtype=torch.long)

        if adaptive:
            chosen_k, _, _, _ = self.select_k_discrete(
                input_ids, attention_mask, sample=False, halt_threshold=halt_threshold
            )
        else:
            chosen_k = num_loops

        # Prefill con chosen_k
        out = self.forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=use_cache,
            num_loops=chosen_k,
            adaptive=False,
        )
        past_kv = out["past_key_values"]
        next_logits = out["logits"][:, -1, :]

        generated = input_ids
        finished = torch.zeros(bsz, dtype=torch.bool, device=device)

        for _ in range(max_new_tokens):
            step_logits = next_logits.float()
            if repetition_penalty != 1.0:
                for b_i in range(bsz):
                    prev_toks = generated[b_i].unique()
                    scores = step_logits[b_i, prev_toks]
                    step_logits[b_i, prev_toks] = torch.where(
                        scores < 0, scores * repetition_penalty, scores / repetition_penalty
                    )

            if do_sample and temperature > 0:
                probs = F.softmax(step_logits / temperature, dim=-1)
                next_tok = torch.multinomial(probs, num_samples=1)
            else:
                next_tok = step_logits.argmax(dim=-1, keepdim=True)

            if eos_ids is not None:
                if pad_token_id is not None:
                    next_tok = torch.where(finished.unsqueeze(-1), torch.full_like(next_tok, pad_token_id), next_tok)
                is_eos = (next_tok == eos_ids.view(1, -1)).any(dim=-1)
                finished = finished | is_eos

            generated = torch.cat([generated, next_tok], dim=-1)
            attention_mask = torch.cat([attention_mask, (~finished).long().unsqueeze(-1)], dim=-1)

            if finished.all():
                break

            if use_cache:
                step_pos = (attention_mask.sum(dim=-1, keepdim=True) - 1).clamp(min=0)
                out = self.forward(
                    input_ids=next_tok,
                    attention_mask=attention_mask,
                    position_ids=step_pos,
                    past_key_values=past_kv,
                    use_cache=True,
                    num_loops=chosen_k,
                    adaptive=False,
                )
                past_kv = out["past_key_values"]
            else:
                out = self.forward(
                    input_ids=generated,
                    attention_mask=attention_mask,
                    use_cache=False,
                    num_loops=chosen_k,
                    adaptive=False,
                )
            next_logits = out["logits"][:, -1, :]

        return generated, chosen_k

    def save_recurrent(self, out_dir: str, tokenizer=None):
        os.makedirs(out_dir, exist_ok=True)
        self.base_model.save_pretrained(out_dir)
        if tokenizer is not None:
            tokenizer.save_pretrained(out_dir)
        rec_state = {
            "loop_step_embeddings": self.loop_step_embeddings.detach().cpu(),
            "loop_norms": self.loop_norms.state_dict(),
            "loop_gates": self.loop_gates.detach().cpu(),
            "input_anchor_down": self.input_anchor_down.state_dict(),
            "input_anchor_up": self.input_anchor_up.state_dict(),
            "halting_head": self.halting_head.state_dict(),
        }
        torch.save(rec_state, os.path.join(out_dir, "recurrent_modules.pt"))
        with open(os.path.join(out_dir, "recurrent_config.json"), "w", encoding="utf-8") as f:
            json.dump(asdict(self.rcfg), f, indent=2)

    @classmethod
    def from_pretrained_recurrent(cls, path: str, dtype=torch.bfloat16, device="cuda"):
        base = AutoModelForCausalLM.from_pretrained(path, dtype=dtype)
        rcfg_path = os.path.join(path, "recurrent_config.json")
        rcfg = RecurrentConfig(**json.load(open(rcfg_path))) if os.path.exists(rcfg_path) else RecurrentConfig()
        model = cls(base, rcfg)
        rec_path = os.path.join(path, "recurrent_modules.pt")
        if os.path.exists(rec_path):
            st = torch.load(rec_path, map_location="cpu", weights_only=True)
            model.loop_step_embeddings.data.copy_(st["loop_step_embeddings"])
            model.loop_norms.load_state_dict(st["loop_norms"])
            model.loop_gates.data.copy_(st["loop_gates"])
            model.input_anchor_down.load_state_dict(st["input_anchor_down"])
            model.input_anchor_up.load_state_dict(st["input_anchor_up"])
            model.halting_head.load_state_dict(st["halting_head"])
        return model.to(device=device, dtype=dtype)


if __name__ == "__main__":
    print("=== Unit Test RecurrentMobileLLM (Identity-Init, Params, KV Cache, Grad Flow) ===")
    ckpt = "./ckpts/nano_100m_sft"
    tok = AutoTokenizer.from_pretrained(ckpt)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = RecurrentMobileLLM.from_pretrained_recurrent(ckpt, dtype=torch.bfloat16, device="cuda").eval()
    total_p, added_p = model.count_parameters()
    print(f"1. Params: total={total_p:,} | added={added_p:,} | <=100M: {total_p <= 100_000_000}")
    assert total_p == 85_482_113, f"Attesi 85,482,113, ottenuti {total_p:,}"
    assert added_p == 234_689, f"Attesi 234,689, ottenuti {added_p:,}"
    assert total_p <= 100_000_000

    # 2. Identity-Init test: K=1 vs K=2, 4, 8 devono avere diff=0.0 allo step 0!
    inp = tok("Solve: 3x + 7 = 22. Step 1:", return_tensors="pt").to("cuda")
    with torch.no_grad():
        base_out = model.base_model(**inp).logits
        l1 = model(inp["input_ids"], inp["attention_mask"], num_loops=1)["logits"]
        for k in (2, 4, 8):
            lk = model(inp["input_ids"], inp["attention_mask"], num_loops=k)["logits"]
            diff = (lk - l1).abs().max().item()
            print(f"2. Identity-Init max|logits(K={k}) - logits(K=1)| = {diff:.6f}")
            assert diff == 0.0, f"Drift non zero per K={k}: {diff}"
        diff_base = (l1 - base_out).abs().max().item()
        print(f"   max|logits(K=1) - base_model| = {diff_base:.6f}")
        assert diff_base < 1e-4

    # 3. KV Cache parity test a K=4 (con gate non-zero per testare davvero i cicli ricorsivi!)
    with torch.no_grad():
        model.loop_gates.data.fill_(0.05)
        g_cache, k_c = model.generate_recurrent(inp["input_ids"], max_new_tokens=16, num_loops=4, use_cache=True)
        g_nocache, _ = model.generate_recurrent(inp["input_ids"], max_new_tokens=16, num_loops=4, use_cache=False)
        match = torch.equal(g_cache, g_nocache)
        print(f"3. KV Cache Parity (K=4, gate=0.05, 16 tok): exact_match={match} | chosen_k={k_c}")
        assert match, f"Mismatch cache vs no-cache!\ncache:   {g_cache}\nnocache: {g_nocache}"
        model.loop_gates.data.zero_()

    # 4. Backward & VRAM test a K=4 con truncated BPTT=2 su S=512, B=2
    model.train()
    model.base_model.gradient_checkpointing_enable()
    torch.cuda.reset_peak_memory_stats()
    x = torch.randint(0, 32768, (2, 512), device="cuda")
    out = model(x, num_loops=4, truncated_bptt_steps=2, labels=x)
    out["loss"].backward()
    peak_gib = torch.cuda.max_memory_allocated() / (1024**3)
    gate_grad = model.loop_gates.grad.abs().sum().item()
    print(f"4. Backward K=4 (B=2, S=512, tBPTT=2): loss={out['loss'].item():.4f} | peak_VRAM={peak_gib:.2f} GiB | |grad(loop_gates)|={gate_grad:.4f}")
    assert peak_gib < 6.0, f"VRAM troppo alta: {peak_gib:.2f} GiB"
    assert gate_grad > 0.0, "Gradiente nullo su loop_gates!"
    print("ALL UNIT TESTS PASSED!")
