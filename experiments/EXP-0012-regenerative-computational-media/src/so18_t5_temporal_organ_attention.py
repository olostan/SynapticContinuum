#!/usr/bin/env python3
"""
SO-18 §5 Temporal Organ Attention & Replaceable Organs (x299 Dual-GPU / CPU Dry-Run).

Tests whether a frozen LLM organ (Qwen/Qwen3-4B on cuda:0 or HuggingFaceTB/SmolLM2-1.7B-Instruct
on cuda:1) can attend selectively to exported native activation-carried history slots
[(p_pkt, age_dt, h_local) for m in 0..M-1] from so18_t4_continuous_history via a lightweight
float32 adapter producing layer-specific compatible K/V prefix slots in HuggingFace DynamicCache
(respecting num_key_value_heads, head_dim, GQA, and RoPE position_ids/cache_position).

Implements 6 strict controlled conditions on held-out unseen (u, m, dt_bin) combinations:
  1. HISTORY_MULTISLOT_KV          (M=4 native temporal history slots -> prefix K/V)
  2. EQUAL_SLOT_CURRENT_SNAPSHOT   (M=4 prefix slots & identical param budget, fed ONLY current snapshot)
  3. HISTORY_SHUFFLED              (same M=4 slot distribution, permuted across trajectories)
  4. ORDER_REVERSED                (same M=4 slots in reversed temporal order)
  5. DECODER_ONLY                  (zero native conditioning; unconditioned frozen LLM prior)
  6. TRANSPARENT_LINEAR_READOUT    (L2 ridge/linear readout directly on exported native slots)

Supports:
  - --smoke-synthetic : self-contained synthetic trajectories matching so18_t4 dimensions
  - --trajectories    : exported JSONL or .npz trajectory file from so18_t4_continuous_history
  - --both-x299       : concurrent Organ Swap across Qwen3-4B (cuda:0) and SmolLM2-1.7B (cuda:1)
  - --dry-run         : fast CPU mock-LLM check of DynamicCache/RoPE/6-condition pipeline
"""

import argparse
import copy
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Held-out unseen compositional combinations matching World::is_heldout in so18_t4_continuous_history.cpp
HELDOUT_COMBOS = {(0, 0, 1), (1, 0, 0), (2, 1, 1), (3, 1, 0)}


def set_all_seeds(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_physical_gpu_id(dev_idx: int) -> int:
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if cvd:
        parts = [p.strip() for p in cvd.split(",") if p.strip()]
        if 0 <= dev_idx < len(parts) and parts[dev_idx].isdigit():
            return int(parts[dev_idx])
    return dev_idx


def query_gpu_telemetry(dev_index: int) -> Dict[str, Any]:
    phys_id = resolve_physical_gpu_id(dev_index)
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                f"--id={phys_id}",
                "--query-gpu=name,memory.used,memory.free,memory.total,temperature.gpu,power.draw,power.limit",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        ).strip()
        parts = [p.strip() for p in out.split(",")]
        return {
            "physical_gpu_id": phys_id,
            "gpu_name": parts[0],
            "vram_used_mb": float(parts[1]),
            "vram_free_mb": float(parts[2]),
            "vram_total_mb": float(parts[3]),
            "temp_c": float(parts[4]),
            "power_w": float(parts[5]),
            "power_limit_w": float(parts[6]),
        }
    except Exception:
        return {}


def get_hf_revision(model_id: str) -> str:
    hf_home = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
    snap_dir = os.path.join(hf_home, "hub", "models--" + model_id.replace("/", "--"), "snapshots")
    if os.path.isdir(snap_dir):
        revs = sorted(os.listdir(snap_dir))
        if revs:
            return revs[0]
    return "unknown"


# ============================================================================
# Trajectory Dataset (so18_t4 Export Loader + Synthetic Smoke Generator)
# ============================================================================
def generate_synthetic_trajectories(
    seed: int = 228501,
    n_train: int = 360,
    n_test: int = 96,
    m_slots: int = 4,
    d_pkt: int = 24,
    d_fast: int = 48,
) -> Dict[str, np.ndarray]:
    """
    Generate activation-carried multi-slot trajectories matching so18_t4_continuous_history
    dimensions (M=4, D_PKT=24, D_FAST=48).

    Scientific invariants encoded in the synthetic trajectories:
      - u in {0,1,2,3} is encoded via an ordered 2-event temporal signature across early
        vs late slots (0: e0->e1, 1: e1->e0, 2: e2->e3, 3: e3->e2), so reversing temporal
        order swaps u=0<->1 and u=2<->3, and the final snapshot (h_now, p_now) alone
        suffers leaky decay / overwriting of the early event.
      - m in {0,1} is a sustained modulation axis present in slots 1..3 and partially in h_now.
      - dt_bin in {0,1} controls dwell spacing (age_dt) and early-vs-late packet arrival.
      - Split strictly holds out unseen (u, m, dt_bin) tuples in HELDOUT_COMBOS.
    """
    rng = np.random.default_rng(seed)
    Q_p, _ = np.linalg.qr(rng.normal(size=(d_pkt, d_pkt)))
    Q_h, _ = np.linalg.qr(rng.normal(size=(d_fast, d_fast)))

    E_p = Q_p[:4]         # [4, d_pkt] origin pair components
    M_p = Q_p[4:6]        # [2, d_pkt] mode components
    T_p = Q_p[6:8]        # [2, d_pkt] timing components
    Nuis_p = Q_p[8:18]    # [10, d_pkt] distractor subspace

    E_h = Q_h[:4]
    M_h = Q_h[4:6]
    Nuis_h = Q_h[8:24]

    seen_combos = [
        (u, m, b)
        for u in range(4)
        for m in range(2)
        for b in range(2)
        if (u, m, b) not in HELDOUT_COMBOS
    ]
    unseen_combos = sorted(HELDOUT_COMBOS)
    pair_map = {0: (0, 1), 1: (1, 0), 2: (2, 3), 3: (3, 2)}

    def sample_split(combos: List[Tuple[int, int, int]], count: int) -> Tuple[np.ndarray, ...]:
        slots_p = np.zeros((count, m_slots, d_pkt), dtype=np.float32)
        slots_age = np.zeros((count, m_slots), dtype=np.float32)
        slots_h = np.zeros((count, m_slots, d_fast), dtype=np.float32)
        h_now = np.zeros((count, d_fast), dtype=np.float32)
        p_now = np.zeros((count, d_pkt), dtype=np.float32)
        u_arr = np.zeros((count,), dtype=np.int64)
        m_arr = np.zeros((count,), dtype=np.int64)
        b_arr = np.zeros((count,), dtype=np.int64)

        for i in range(count):
            u, m, b = combos[i % len(combos)]
            u_arr[i], m_arr[i], b_arr[i] = u, m, b
            e_early, e_late = pair_map[u]
            base_dt = 1.5 + rng.uniform(0.0, 2.0) if b == 0 else 5.5 + rng.uniform(0.0, 3.0)
            ages = np.linspace(base_dt + 3.0, 0.5 if b == 0 else 2.5, m_slots)

            # Leaky activation-carried state across M=4 slots
            p_state = np.zeros(d_pkt, dtype=np.float32)
            h_state = np.zeros(d_fast, dtype=np.float32)
            for s in range(m_slots):
                ev = e_early if s < (m_slots // 2) else e_late
                p_drive = (
                    1.05 * E_p[ev]
                    + (0.70 if s >= 1 else 0.25) * M_p[m]
                    + (0.45 if s >= 2 else 0.15) * T_p[b]
                    + 0.35 * (rng.normal(size=Nuis_p.shape[0]) @ Nuis_p)
                )
                h_drive = (
                    0.95 * E_h[ev]
                    + (0.65 if s >= 1 else 0.20) * M_h[m]
                    + 0.45 * (rng.normal(size=Nuis_h.shape[0]) @ Nuis_h)
                )
                # Leaky integration overwrites early signal in final slot
                p_state = 0.25 * p_state + 0.85 * p_drive + 0.05 * rng.normal(size=d_pkt)
                h_state = 0.20 * h_state + 0.85 * h_drive + 0.06 * rng.normal(size=d_fast)
                slots_p[i, s] = p_state
                slots_h[i, s] = h_state
                slots_age[i, s] = float(ages[s])

            # Current final snapshot at readout tick (past arrival packets largely decayed; current mode & distractor dominate)
            p_now[i] = 0.04 * slots_p[i, -1] + 0.80 * M_p[m] + 0.55 * (rng.normal(size=Nuis_p.shape[0]) @ Nuis_p)
            h_now[i] = 0.04 * slots_h[i, -1] + 0.75 * M_h[m] + 0.60 * (rng.normal(size=Nuis_h.shape[0]) @ Nuis_h)

        return slots_p, slots_age, slots_h, h_now, p_now, u_arr, m_arr, b_arr

    tr = sample_split(seen_combos, n_train)
    te = sample_split(unseen_combos, n_test)
    return {
        "train_slots_p": tr[0], "train_slots_age": tr[1], "train_slots_h": tr[2],
        "train_h_now": tr[3], "train_p_now": tr[4],
        "train_u": tr[5], "train_m": tr[6], "train_dt": tr[7],
        "test_slots_p": te[0], "test_slots_age": te[1], "test_slots_h": te[2],
        "test_h_now": te[3], "test_p_now": te[4],
        "test_u": te[5], "test_m": te[6], "test_dt": te[7],
    }


def load_trajectories(path: Path) -> Dict[str, np.ndarray]:
    if path.suffix == ".npz":
        d = np.load(path)
        if "train_slots_p" in d:
            return {k: d[k] for k in d.files}
        is_test = d["is_test"].astype(bool)
        tr_idx = ~is_test
        te_idx = is_test
        return {
            "train_slots_p": d["slots_p"][tr_idx].astype(np.float32),
            "train_slots_age": d["slots_age"][tr_idx].astype(np.float32),
            "train_slots_h": d["slots_h"][tr_idx].astype(np.float32),
            "train_h_now": d["h_now"][tr_idx].astype(np.float32),
            "train_p_now": d["p_now"][tr_idx].astype(np.float32),
            "train_u": d["u"][tr_idx].astype(np.int64),
            "train_m": d["m"][tr_idx].astype(np.int64),
            "train_dt": d["dt_bin"][tr_idx].astype(np.int64),
            "test_slots_p": d["slots_p"][te_idx].astype(np.float32),
            "test_slots_age": d["slots_age"][te_idx].astype(np.float32),
            "test_slots_h": d["slots_h"][te_idx].astype(np.float32),
            "test_h_now": d["h_now"][te_idx].astype(np.float32),
            "test_p_now": d["p_now"][te_idx].astype(np.float32),
            "test_u": d["u"][te_idx].astype(np.int64),
            "test_m": d["m"][te_idx].astype(np.int64),
            "test_dt": d["dt_bin"][te_idx].astype(np.int64),
        }

    # JSONL loader
    rows: List[Dict[str, Any]] = []
    with open(path) as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    if not rows:
        raise ValueError(f"Empty trajectory file: {path}")

    def extract(split_rows: List[Dict[str, Any]]) -> Tuple[np.ndarray, ...]:
        sp = np.array([[s["p_pkt"] for s in r["slots"]] for r in split_rows], dtype=np.float32)
        sa = np.array([[s["age_dt"] for s in r["slots"]] for r in split_rows], dtype=np.float32)
        sh = np.array([[s["h_local"] for s in r["slots"]] for r in split_rows], dtype=np.float32)
        hn = np.array([r.get("h_now", r["slots"][-1]["h_local"]) for r in split_rows], dtype=np.float32)
        pn = np.array([r.get("p_now", r["slots"][-1]["p_pkt"]) for r in split_rows], dtype=np.float32)
        uu = np.array([int(r["u"]) for r in split_rows], dtype=np.int64)
        mm = np.array([int(r["m"]) for r in split_rows], dtype=np.int64)
        dd = np.array([int(r["dt_bin"]) for r in split_rows], dtype=np.int64)
        return sp, sa, sh, hn, pn, uu, mm, dd

    tr_rows, te_rows = [], []
    for r in rows:
        sp = r.get("split")
        is_te = (sp == "test") if sp in ("train", "test") else ((int(r["u"]), int(r["m"]), int(r["dt_bin"])) in HELDOUT_COMBOS)
        (te_rows if is_te else tr_rows).append(r)

    tr = extract(tr_rows)
    te = extract(te_rows)
    return {
        "train_slots_p": tr[0], "train_slots_age": tr[1], "train_slots_h": tr[2],
        "train_h_now": tr[3], "train_p_now": tr[4],
        "train_u": tr[5], "train_m": tr[6], "train_dt": tr[7],
        "test_slots_p": te[0], "test_slots_age": te[1], "test_slots_h": te[2],
        "test_h_now": te[3], "test_p_now": te[4],
        "test_u": te[5], "test_m": te[6], "test_dt": te[7],
    }


def build_slot_tensors(
    slots_p: np.ndarray,
    slots_age: np.ndarray,
    slots_h: np.ndarray,
    h_now: np.ndarray,
    p_now: np.ndarray,
    mode: str,
    seed: int = 0,
) -> np.ndarray:
    """
    Build [N, M, d_slot] tensor where d_slot = D_PKT + 1 + D_FAST.
      - HISTORY_MULTISLOT_KV: original chronological M slots
      - EQUAL_SLOT_CURRENT_SNAPSHOT: M copies of ONLY (p_now, 0.0, h_now)
      - HISTORY_SHUFFLED: slots permuted across trajectories (derangement)
      - ORDER_REVERSED: same M slots in reversed temporal order [M-1 .. 0]
    """
    N, M, _ = slots_p.shape
    age_norm = (slots_age / 10.0)[..., None]
    base = np.concatenate([slots_p, age_norm, slots_h], axis=-1).astype(np.float32)

    if mode == "HISTORY_MULTISLOT_KV":
        return base
    if mode == "EQUAL_SLOT_CURRENT_SNAPSHOT":
        snap = np.concatenate(
            [p_now, np.zeros((N, 1), dtype=np.float32), h_now], axis=-1
        ).astype(np.float32)
        return np.repeat(snap[:, None, :], M, axis=1)
    if mode == "ORDER_REVERSED":
        return base[:, ::-1, :].copy()
    if mode == "HISTORY_SHUFFLED":
        rng = np.random.default_rng(seed + 991)
        perm = np.arange(N)
        if N > 1:
            for _ in range(16):
                perm = rng.permutation(N)
                if not np.any(perm == np.arange(N)):
                    break
            if np.any(perm == np.arange(N)):
                perm = np.roll(np.arange(N), 1)
        return base[perm].copy()
    raise ValueError(f"Unknown slot tensor mode: {mode}")


# ============================================================================
# Mock Causal LM & RoPE Helpers for --dry-run (CPU Verification)
# ============================================================================
class MockRotaryEmb(nn.Module):
    def __init__(self, head_dim: int, base: float = 10000.0):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        inv = self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1)
        pos = position_ids[:, None, :].float()
        freqs = (inv @ pos).transpose(1, 2)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(x.dtype), emb.sin().to(x.dtype)


class MockCausalLM(nn.Module):
    """Minimal frozen CausalLM supporting DynamicCache + GQA + RoPE for CPU --dry-run."""

    def __init__(self, vocab_size: int = 32, hidden_size: int = 64, n_layers: int = 4, q_heads: int = 4, kv_heads: int = 2):
        super().__init__()
        from types import SimpleNamespace
        self.config = SimpleNamespace(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            num_hidden_layers=n_layers,
            num_attention_heads=q_heads,
            num_key_value_heads=kv_heads,
            head_dim=hidden_size // q_heads,
        )
        self.head_dim = self.config.head_dim
        self.q_heads = q_heads
        self.kv_heads = kv_heads
        self.emb = nn.Embedding(vocab_size, hidden_size)
        self.model = SimpleNamespace(rotary_emb=MockRotaryEmb(self.head_dim))
        self.q_proj = nn.ModuleList([nn.Linear(hidden_size, q_heads * self.head_dim, bias=False) for _ in range(n_layers)])
        self.k_proj = nn.ModuleList([nn.Linear(hidden_size, kv_heads * self.head_dim, bias=False) for _ in range(n_layers)])
        self.v_proj = nn.ModuleList([nn.Linear(hidden_size, kv_heads * self.head_dim, bias=False) for _ in range(n_layers)])
        self.o_proj = nn.ModuleList([nn.Linear(q_heads * self.head_dim, hidden_size, bias=False) for _ in range(n_layers)])
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        cache: Any = None,
        cache_position: Optional[torch.Tensor] = None,
        use_cache: bool = False,
    ) -> Any:
        from types import SimpleNamespace
        B, L = input_ids.shape
        x = self.emb(input_ids)
        if position_ids is None:
            position_ids = torch.arange(L, device=x.device).unsqueeze(0).expand(B, -1)
        cos, sin = self.model.rotary_emb(x, position_ids)
        groups = self.q_heads // self.kv_heads
        for l in range(self.config.num_hidden_layers):
            q = self.q_proj[l](x).view(B, L, self.q_heads, self.head_dim).transpose(1, 2)
            k = self.k_proj[l](x).view(B, L, self.kv_heads, self.head_dim).transpose(1, 2)
            v = self.v_proj[l](x).view(B, L, self.kv_heads, self.head_dim).transpose(1, 2)
            q = apply_rope_to_tensor(q, cos, sin)
            k = apply_rope_to_tensor(k, cos, sin)
            if cache is not None:
                k, v = cache.update(k, v, l)
            k_rep = k.repeat_interleave(groups, dim=1)
            v_rep = v.repeat_interleave(groups, dim=1)
            scores = torch.matmul(q.float(), k_rep.float().transpose(-2, -1)) / math.sqrt(self.head_dim)
            K_len = k_rep.shape[2]
            causal = torch.tril(torch.ones((L, K_len), device=x.device, dtype=torch.bool), diagonal=K_len - L)
            scores = scores.masked_fill(~causal[None, None, :, :], -1e4)
            if attention_mask is not None:
                scores = scores.masked_fill(attention_mask[:, None, None, :] == 0, -1e4)
            attn = torch.softmax(scores, dim=-1).to(x.dtype)
            out = torch.matmul(attn, v_rep).transpose(1, 2).contiguous().view(B, L, -1)
            x = x + self.o_proj[l](out)
        return SimpleNamespace(logits=self.lm_head(x), cache=cache)


class MockTokenizer:
    def __init__(self):
        self.vocab = {"0": 2, "1": 3, "2": 4, "3": 5}

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        if text in self.vocab:
            return [self.vocab[text]]
        return [6 + (ord(ch) % 24) for ch in text[:16]]


# ============================================================================
# Temporal K/V Prefix Adapter (Respects Exact GQA, Layer Count, Head Dim & RoPE)
# ============================================================================
def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope_to_tensor(t: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # t: [B, n_heads, seq_len, head_dim]; cos/sin: [B, seq_len, head_dim]
    return (t * cos.unsqueeze(1)) + (rotate_half(t) * sin.unsqueeze(1))


class TemporalKVPrefixAdapter(nn.Module):
    """
    Slot-wise linear-superposition adapter projecting each exported native slot
    (p_pkt, age_dt, h_local) into layer-specific compatible prefix K/V slots for
    DynamicCache without cross-slot mixing or nonlinear conjunction memorization,
    forcing cross-slot temporal integration to occur inside the frozen LLM's attention.
    """

    def __init__(
        self,
        d_slot: int,
        m_slots: int,
        n_layers: int,
        kv_heads: int,
        head_dim: int,
        rank: int = 16,
    ):
        super().__init__()
        self.m_slots = m_slots
        self.n_layers = n_layers
        self.kv_heads = kv_heads
        self.head_dim = head_dim
        self.rank = rank

        self.norm = nn.LayerNorm(d_slot)
        self.slot_drop = nn.Dropout(0.15)
        self.to_rank = nn.Linear(d_slot, rank)
        pos_init = torch.empty(1, m_slots, rank)
        nn.init.orthogonal_(pos_init[0])
        self.slot_pos_emb = nn.Parameter(pos_init * 1.6)
        # Layer-factorized K/V projection: [n_layers, 2 (K/V), rank, kv_heads * head_dim]
        self.kv_proj = nn.Parameter(
            torch.randn(n_layers, 2, rank, kv_heads * head_dim) * (0.04 / math.sqrt(rank))
        )
        self.kv_bias = nn.Parameter(torch.zeros(n_layers, 2, kv_heads, 1, head_dim))

    def forward(
        self,
        slots: torch.Tensor,
        rotary_emb: Any,
        target_dtype: torch.dtype,
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        B, M, _ = slots.shape
        assert M == self.m_slots
        z = self.to_rank(self.slot_drop(self.norm(slots))) + self.slot_pos_emb  # [B, M, rank]
        kv = torch.einsum("bmr,lcrh->blcmh", z, self.kv_proj)
        kv = kv.view(B, self.n_layers, 2, M, self.kv_heads, self.head_dim).permute(0, 1, 2, 4, 3, 5)
        kv = kv + self.kv_bias.unsqueeze(0)

        k_all = kv[:, :, 0]  # [B, n_layers, kv_heads, M, head_dim]
        v_all = kv[:, :, 1]

        # Apply the frozen LLM's exact RoPE at prefix positions 0..M-1
        pos_prefix = torch.arange(M, device=slots.device, dtype=torch.long).unsqueeze(0).expand(B, -1)
        k_probe = k_all[:, 0].to(target_dtype)
        cos, sin = rotary_emb(k_probe, pos_prefix)
        cos_f = cos.float()
        sin_f = sin.float()

        keys_per_layer: List[torch.Tensor] = []
        vals_per_layer: List[torch.Tensor] = []
        for l in range(self.n_layers):
            k_rot = apply_rope_to_tensor(k_all[:, l], cos_f, sin_f).to(target_dtype)
            v_l = v_all[:, l].to(target_dtype)
            keys_per_layer.append(k_rot)
            vals_per_layer.append(v_l)
        return keys_per_layer, vals_per_layer


def build_dynamic_cache(keys_per_layer: List[torch.Tensor], vals_per_layer: List[torch.Tensor]) -> Any:
    from transformers import DynamicCache
    cache = DynamicCache()
    for l, (k, v) in enumerate(zip(keys_per_layer, vals_per_layer)):
        cache.update(k, v, l)
    return cache


def model_forward_with_cache(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    position_ids: torch.Tensor,
    cache: Any,
    cache_position: torch.Tensor,
) -> Any:
    try:
        return model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            cache_position=cache_position,
            use_cache=False,
        )
    except TypeError:
        return model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=cache,
            cache_position=cache_position,
            use_cache=False,
        )


# ============================================================================
# Frozen LLM Training & Leak-Free Independent 3-Query Evaluation
# ============================================================================
def prepare_prompt_tokens(tok: Any, device: torch.device) -> Dict[str, Any]:
    digit_ids = []
    for d in ["0", "1", "2", "3"]:
        ids = tok.encode(d, add_special_tokens=False)
        assert len(ids) == 1, f"Expected single token for digit '{d}', got {ids}"
        digit_ids.append(ids[0])
    pad_id = getattr(tok, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(tok, "eos_token_id", None)
    if pad_id is None:
        pad_id = 0
    q_texts = [
        "Slot query Origin:",
        "Slot query Mode:  ",
        "Slot query Timing:",
    ]
    enc = [tok.encode(t, add_special_tokens=False) for t in q_texts]
    L_q = max(len(x) for x in enc)
    # Left-pad so the last token (-1) is always ':'
    q_ids = torch.full((3, L_q), int(pad_id), dtype=torch.long, device=device)
    q_mask = torch.zeros((3, L_q), dtype=torch.long, device=device)
    for idx, seq in enumerate(enc):
        q_ids[idx, L_q - len(seq) :] = torch.tensor(seq, dtype=torch.long, device=device)
        q_mask[idx, L_q - len(seq) :] = 1
    return {
        "digit_ids": torch.tensor(digit_ids, dtype=torch.long, device=device),
        "q_ids": q_ids,
        "q_mask": q_mask,
    }


def _build_3q_inputs(
    B: int,
    M: int,
    tok_info: Dict[str, Any],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    q_ids = tok_info["q_ids"]   # [3, L_q]
    q_mask = tok_info["q_mask"] # [3, L_q]
    L_q = q_ids.shape[1]
    input_ids = q_ids.unsqueeze(0).expand(B, -1, -1).reshape(B * 3, L_q)
    text_mask = q_mask.unsqueeze(0).expand(B, -1, -1).reshape(B * 3, L_q)
    if M > 0:
        pref_mask = torch.ones((B * 3, M), dtype=torch.long, device=device)
        attn_mask = torch.cat([pref_mask, text_mask], dim=1)
    else:
        attn_mask = text_mask
    # Position IDs for non-pad query tokens start at M
    pos_ids = (torch.cumsum(text_mask, dim=1) - 1).clamp(min=0) + M
    cache_pos = torch.arange(M, M + L_q, dtype=torch.long, device=device)
    return input_ids, attn_mask, pos_ids, cache_pos


def train_adapter_on_llm(
    model: nn.Module,
    tok_info: Dict[str, Any],
    train_slots: np.ndarray,
    train_u: np.ndarray,
    train_m: np.ndarray,
    train_dt: np.ndarray,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
    device: torch.device,
    model_dtype: torch.dtype,
) -> Tuple[TemporalKVPrefixAdapter, float]:
    cfg = model.config
    n_layers = int(cfg.num_hidden_layers)
    kv_heads = int(cfg.num_key_value_heads)
    head_dim = int(getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads))
    N, M, d_slot = train_slots.shape

    set_all_seeds(seed)
    adapter = TemporalKVPrefixAdapter(
        d_slot=d_slot,
        m_slots=M,
        n_layers=n_layers,
        kv_heads=kv_heads,
        head_dim=head_dim,
        rank=16,
    ).to(device=device, dtype=torch.float32)

    opt = torch.optim.AdamW(adapter.parameters(), lr=lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.1)
    digit_ids = tok_info["digit_ids"]

    X_t = torch.tensor(train_slots, dtype=torch.float32, device=device)
    U_t = torch.tensor(train_u, dtype=torch.long, device=device)
    M_t = torch.tensor(train_m, dtype=torch.long, device=device)
    DT_t = torch.tensor(train_dt, dtype=torch.long, device=device)

    rng = np.random.default_rng(seed)
    last_loss = 0.0
    adapter.train()
    for ep in range(epochs):
        perm = rng.permutation(N)
        ep_loss = 0.0
        n_batches = 0
        for start in range(0, N, batch_size):
            b_idx = torch.tensor(perm[start : start + batch_size], dtype=torch.long, device=device)
            B = len(b_idx)
            xb = X_t[b_idx]
            ub = U_t[b_idx]
            mb = M_t[b_idx]
            dtb = DT_t[b_idx]

            keys, vals = adapter(xb, model.model.rotary_emb, model_dtype)
            # Repeat prefix K/V across the 3 independent factor queries [B*3, ...]
            keys_3 = [k.unsqueeze(1).expand(-1, 3, -1, -1, -1).reshape(B * 3, kv_heads, M, head_dim) for k in keys]
            vals_3 = [v.unsqueeze(1).expand(-1, 3, -1, -1, -1).reshape(B * 3, kv_heads, M, head_dim) for v in vals]
            cache = build_dynamic_cache(keys_3, vals_3)

            input_ids, attn_mask, pos_ids, cache_pos = _build_3q_inputs(B, M, tok_info, device)
            out = model_forward_with_cache(model, input_ids, attn_mask, pos_ids, cache, cache_pos)

            last_logits = out.logits[:, -1, :].view(B, 3, -1)
            logits_u = last_logits[:, 0, digit_ids[:4]].float()
            logits_m = last_logits[:, 1, digit_ids[:2]].float()
            logits_t = last_logits[:, 2, digit_ids[:2]].float()

            loss = (
                F.cross_entropy(logits_u, ub, label_smoothing=0.10)
                + F.cross_entropy(logits_m, mb, label_smoothing=0.10)
                + F.cross_entropy(logits_t, dtb, label_smoothing=0.10)
            ) / 3.0

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
            opt.step()

            ep_loss += float(loss.detach().item())
            n_batches += 1
        sched.step()
        last_loss = ep_loss / max(1, n_batches)
        if device.type == "cuda":
            time.sleep(0.8)
            tel = query_gpu_telemetry(device.index or 0)
            if tel.get("temp_c", 0.0) >= 64.0:
                time.sleep(3.5)

    adapter.eval()
    return adapter, last_loss


@torch.inference_mode()
def evaluate_llm_leakfree(
    model: nn.Module,
    adapter: Optional[TemporalKVPrefixAdapter],
    tok_info: Dict[str, Any],
    slots: Optional[np.ndarray],
    y_u: np.ndarray,
    y_m: np.ndarray,
    y_dt: np.ndarray,
    batch_size: int,
    device: torch.device,
    model_dtype: torch.dtype,
) -> Dict[str, float]:
    """
    Leak-free independent 3-query evaluation: each factor (Origin, Mode, Timing) queries
    the DynamicCache K/V prefix independently without seeing other factors' text tokens.
    """
    N = len(y_u)
    M = 0 if adapter is None else int(slots.shape[1])
    digit_ids = tok_info["digit_ids"]
    cfg = model.config
    kv_heads = int(cfg.num_key_value_heads)
    head_dim = int(getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads))

    pred_u = np.zeros(N, dtype=np.int64)
    pred_m = np.zeros(N, dtype=np.int64)
    pred_dt = np.zeros(N, dtype=np.int64)

    X_t = torch.tensor(slots, dtype=torch.float32, device=device) if slots is not None else None

    for start in range(0, N, batch_size):
        end = min(N, start + batch_size)
        B = end - start

        if adapter is None:
            cache = None
        else:
            keys, vals = adapter(X_t[start:end], model.model.rotary_emb, model_dtype)
            keys_3 = [k.unsqueeze(1).expand(-1, 3, -1, -1, -1).reshape(B * 3, kv_heads, M, head_dim) for k in keys]
            vals_3 = [v.unsqueeze(1).expand(-1, 3, -1, -1, -1).reshape(B * 3, kv_heads, M, head_dim) for v in vals]
            cache = build_dynamic_cache(keys_3, vals_3)

        input_ids, attn_mask, pos_ids, cache_pos = _build_3q_inputs(B, M, tok_info, device)
        out = model_forward_with_cache(model, input_ids, attn_mask, pos_ids, cache, cache_pos)
        last_logits = out.logits[:, -1, :].view(B, 3, -1)

        pred_u[start:end] = torch.argmax(last_logits[:, 0, digit_ids[:4]].float(), dim=-1).cpu().numpy()
        pred_m[start:end] = torch.argmax(last_logits[:, 1, digit_ids[:2]].float(), dim=-1).cpu().numpy()
        pred_dt[start:end] = torch.argmax(last_logits[:, 2, digit_ids[:2]].float(), dim=-1).cpu().numpy()

    u_ok = pred_u == y_u
    m_ok = pred_m == y_m
    dt_ok = pred_dt == y_dt
    joint_ok = u_ok & m_ok & dt_ok
    return {
        "u_acc": float(u_ok.mean()),
        "m_acc": float(m_ok.mean()),
        "dt_acc": float(dt_ok.mean()),
        "joint_combo_acc": float(joint_ok.mean()),
        "n_eval": int(N),
    }


# ============================================================================
# Honest Non-LLM Baseline: TRANSPARENT_LINEAR_READOUT (Ridge Regression)
# ============================================================================
def fit_eval_transparent_linear_readout(
    train_slots: np.ndarray,
    train_u: np.ndarray,
    train_m: np.ndarray,
    train_dt: np.ndarray,
    test_slots: np.ndarray,
    test_u: np.ndarray,
    test_m: np.ndarray,
    test_dt: np.ndarray,
    lam: float = 10.0,
) -> Dict[str, float]:
    Xtr = train_slots.reshape(len(train_slots), -1).astype(np.float64)
    Xte = test_slots.reshape(len(test_slots), -1).astype(np.float64)
    mu = Xtr.mean(axis=0, keepdims=True)
    sd = np.maximum(1e-5, Xtr.std(axis=0, keepdims=True))
    Xtr_n = np.hstack([(Xtr - mu) / sd, np.ones((len(Xtr), 1))])
    Xte_n = np.hstack([(Xte - mu) / sd, np.ones((len(Xte), 1))])

    def ridge_cls(y_tr: np.ndarray, n_cls: int) -> np.ndarray:
        Y = np.eye(n_cls, dtype=np.float64)[y_tr]
        d = Xtr_n.shape[1]
        reg = lam * np.eye(d, dtype=np.float64)
        reg[-1, -1] = 0.0
        W = np.linalg.solve(Xtr_n.T @ Xtr_n + reg, Xtr_n.T @ Y)
        return np.argmax(Xte_n @ W, axis=1)

    pu = ridge_cls(train_u, 4)
    pm = ridge_cls(train_m, 2)
    pdt = ridge_cls(train_dt, 2)
    u_ok = pu == test_u
    m_ok = pm == test_m
    dt_ok = pdt == test_dt
    return {
        "u_acc": float(u_ok.mean()),
        "m_acc": float(m_ok.mean()),
        "dt_acc": float(dt_ok.mean()),
        "joint_combo_acc": float((u_ok & m_ok & dt_ok).mean()),
        "n_eval": int(len(test_u)),
    }


# ============================================================================
# Single-Organ Execution
# ============================================================================
def run_single_organ(args: argparse.Namespace) -> Dict[str, Any]:
    t_start = time.time()
    torch.set_num_threads(max(1, min(2, args.cpu_threads)))
    set_all_seeds(args.seed)

    if args.trajectories and not args.smoke_synthetic:
        data = load_trajectories(Path(args.trajectories))
        data_source = str(args.trajectories)
    else:
        data = generate_synthetic_trajectories(seed=args.seed)
        data_source = "smoke_synthetic"

    if args.dry_run:
        device = torch.device("cpu")
        model_dtype = torch.float32
        tok = MockTokenizer()
        model = MockCausalLM().to(device)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        model_rev = "mock_cpu"
        dev_idx = -1
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        device = torch.device(args.device)
        dev_idx = int(args.device.split(":")[1]) if ":" in args.device else 0
        model_dtype = torch.bfloat16
        tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=model_dtype, local_files_only=True
        ).to(device)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        model_rev = get_hf_revision(args.model)

    if dev_idx >= 0:
        torch.cuda.reset_peak_memory_stats(dev_idx)

    tok_info = prepare_prompt_tokens(tok, device)

    tr_multi = build_slot_tensors(
        data["train_slots_p"], data["train_slots_age"], data["train_slots_h"],
        data["train_h_now"], data["train_p_now"], "HISTORY_MULTISLOT_KV", args.seed,
    )
    te_multi = build_slot_tensors(
        data["test_slots_p"], data["test_slots_age"], data["test_slots_h"],
        data["test_h_now"], data["test_p_now"], "HISTORY_MULTISLOT_KV", args.seed,
    )
    tr_snap = build_slot_tensors(
        data["train_slots_p"], data["train_slots_age"], data["train_slots_h"],
        data["train_h_now"], data["train_p_now"], "EQUAL_SLOT_CURRENT_SNAPSHOT", args.seed,
    )
    te_snap = build_slot_tensors(
        data["test_slots_p"], data["test_slots_age"], data["test_slots_h"],
        data["test_h_now"], data["test_p_now"], "EQUAL_SLOT_CURRENT_SNAPSHOT", args.seed,
    )
    te_shuf = build_slot_tensors(
        data["test_slots_p"], data["test_slots_age"], data["test_slots_h"],
        data["test_h_now"], data["test_p_now"], "HISTORY_SHUFFLED", args.seed,
    )
    te_rev = build_slot_tensors(
        data["test_slots_p"], data["test_slots_age"], data["test_slots_h"],
        data["test_h_now"], data["test_p_now"], "ORDER_REVERSED", args.seed,
    )

    tr_u, tr_m, tr_dt = data["train_u"], data["train_m"], data["train_dt"]
    te_u, te_m, te_dt = data["test_u"], data["test_m"], data["test_dt"]

    # 1. Train & evaluate HISTORY_MULTISLOT_KV
    t_tr1 = time.time()
    ad_multi, loss_multi = train_adapter_on_llm(
        model, tok_info, tr_multi, tr_u, tr_m, tr_dt,
        epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
        seed=args.seed, device=device, model_dtype=model_dtype,
    )
    train_multi_s = time.time() - t_tr1
    res_multi = evaluate_llm_leakfree(
        model, ad_multi, tok_info, te_multi, te_u, te_m, te_dt, args.batch_size, device, model_dtype
    )
    res_multi["train_loss"] = float(loss_multi)
    res_multi["train_wall_s"] = float(train_multi_s)

    # 2. Train & evaluate EQUAL_SLOT_CURRENT_SNAPSHOT (identical M=4 & parameter budget)
    t_tr2 = time.time()
    ad_snap, loss_snap = train_adapter_on_llm(
        model, tok_info, tr_snap, tr_u, tr_m, tr_dt,
        epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
        seed=args.seed + 17, device=device, model_dtype=model_dtype,
    )
    train_snap_s = time.time() - t_tr2
    res_snap = evaluate_llm_leakfree(
        model, ad_snap, tok_info, te_snap, te_u, te_m, te_dt, args.batch_size, device, model_dtype
    )
    res_snap["train_loss"] = float(loss_snap)
    res_snap["train_wall_s"] = float(train_snap_s)

    # 3. HISTORY_SHUFFLED (permuted across test trajectories)
    res_shuf = evaluate_llm_leakfree(
        model, ad_multi, tok_info, te_shuf, te_u, te_m, te_dt, args.batch_size, device, model_dtype
    )

    # 4. ORDER_REVERSED (same M=4 slots in reversed temporal order)
    res_rev = evaluate_llm_leakfree(
        model, ad_multi, tok_info, te_rev, te_u, te_m, te_dt, args.batch_size, device, model_dtype
    )

    # 5. DECODER_ONLY (zero native conditioning)
    res_dec = evaluate_llm_leakfree(
        model, None, tok_info, None, te_u, te_m, te_dt, args.batch_size, device, model_dtype
    )

    # 6. TRANSPARENT_LINEAR_READOUT (ridge baseline on native slots)
    res_lin = fit_eval_transparent_linear_readout(
        tr_multi, tr_u, tr_m, tr_dt, te_multi, te_u, te_m, te_dt
    )

    tel = query_gpu_telemetry(dev_idx) if dev_idx >= 0 else {}
    peak_alloc_mb = float(torch.cuda.max_memory_allocated(dev_idx) / (1024**2)) if dev_idx >= 0 else 0.0
    peak_res_mb = float(torch.cuda.max_memory_reserved(dev_idx) / (1024**2)) if dev_idx >= 0 else 0.0

    cfg = model.config
    n_adapter_params = sum(p.numel() for p in ad_multi.parameters())
    out = {
        "experiment": "SO18_T5_TEMPORAL_ORGAN_ATTENTION",
        "model": "MockCausalLM" if args.dry_run else args.model,
        "model_revision": model_rev,
        "device": str(device),
        "dtype": str(model_dtype),
        "data_source": data_source,
        "seed": args.seed,
        "epochs": args.epochs,
        "m_slots": int(tr_multi.shape[1]),
        "d_slot": int(tr_multi.shape[2]),
        "adapter_params": int(n_adapter_params),
        "arch": {
            "num_hidden_layers": int(cfg.num_hidden_layers),
            "num_attention_heads": int(cfg.num_attention_heads),
            "num_key_value_heads": int(cfg.num_key_value_heads),
            "head_dim": int(getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)),
            "hidden_size": int(cfg.hidden_size),
        },
        "conditions": {
            "HISTORY_MULTISLOT_KV": res_multi,
            "EQUAL_SLOT_CURRENT_SNAPSHOT": res_snap,
            "HISTORY_SHUFFLED": res_shuf,
            "ORDER_REVERSED": res_rev,
            "DECODER_ONLY": res_dec,
            "TRANSPARENT_LINEAR_READOUT": res_lin,
        },
        "deltas": {
            "multislot_minus_snapshot_joint": float(res_multi["joint_combo_acc"] - res_snap["joint_combo_acc"]),
            "multislot_minus_shuffled_joint": float(res_multi["joint_combo_acc"] - res_shuf["joint_combo_acc"]),
            "multislot_minus_reversed_joint": float(res_multi["joint_combo_acc"] - res_rev["joint_combo_acc"]),
            "multislot_minus_decoder_joint": float(res_multi["joint_combo_acc"] - res_dec["joint_combo_acc"]),
        },
        "telemetry": {
            "wall_s": float(time.time() - t_start),
            "peak_alloc_mb": peak_alloc_mb,
            "peak_reserved_mb": peak_res_mb,
            **tel,
        },
    }
    return out


# ============================================================================
# Concurrent Dual-GPU Organ Swap Runner (--both-x299)
# ============================================================================
def run_both_x299(args: argparse.Namespace) -> Dict[str, Any]:
    t0 = time.time()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_q = out_path.parent / "_so18_t5_qwen_tmp.json"
    tmp_s = out_path.parent / "_so18_t5_smol_tmp.json"

    base_cmd = [
        sys.executable,
        __file__,
        "--seed", str(args.seed),
        "--epochs", str(args.epochs),
        "--batch-size", str(args.batch_size),
        "--lr", str(args.lr),
        "--cpu-threads", str(args.cpu_threads),
    ]
    if args.smoke_synthetic or not args.trajectories:
        base_cmd.append("--smoke-synthetic")
    else:
        base_cmd.extend(["--trajectories", str(args.trajectories)])

    env_common = os.environ.copy()
    env_common["OMP_NUM_THREADS"] = str(args.cpu_threads)
    env_common["MKL_NUM_THREADS"] = str(args.cpu_threads)
    env_common["OPENBLAS_NUM_THREADS"] = str(args.cpu_threads)

    env_q = env_common.copy()
    env_q["CUDA_VISIBLE_DEVICES"] = "0"
    env_s = env_common.copy()
    env_s["CUDA_VISIBLE_DEVICES"] = "1"

    cmd_q = base_cmd + ["--model", "Qwen/Qwen3-4B", "--device", "cuda:0", "--out", str(tmp_q)]
    cmd_s = base_cmd + ["--model", "HuggingFaceTB/SmolLM2-1.7B-Instruct", "--device", "cuda:0", "--out", str(tmp_s)]

    p_q = subprocess.Popen(cmd_q, env=env_q)
    p_s = subprocess.Popen(cmd_s, env=env_s)
    rc_q = p_q.wait()
    rc_s = p_s.wait()
    if rc_q != 0 or rc_s != 0:
        raise RuntimeError(f"Dual-GPU organ swap failed: qwen_rc={rc_q}, smol_rc={rc_s}")

    with open(tmp_q) as f:
        res_q = json.load(f)
    with open(tmp_s) as f:
        res_s = json.load(f)
    res_q["physical_device"] = "cuda:0"
    res_s["physical_device"] = "cuda:1"
    tmp_q.unlink(missing_ok=True)
    tmp_s.unlink(missing_ok=True)

    return {
        "experiment": "SO18_T5_TEMPORAL_ORGAN_ATTENTION_ORGAN_SWAP",
        "wall_s": float(time.time() - t0),
        "organs": {
            "qwen3_4b": res_q,
            "smollm2_1_7b": res_s,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="SO-18 §5 Temporal Organ Attention & Replaceable Organs")
    parser.add_argument("--trajectories", type=str, default="", help="Path to exported .jsonl or .npz trajectories")
    parser.add_argument("--smoke-synthetic", action="store_true", help="Use synthetic trajectories matching so18_t4 dims")
    parser.add_argument("--dry-run", action="store_true", help="Run fast CPU mock-LLM check")
    parser.add_argument("--both-x299", action="store_true", help="Run Qwen3-4B (cuda:0) and SmolLM2-1.7B (cuda:1) concurrently")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-4B")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=228501)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--out", type=str, default="results/so18_t5_temporal_organ_smoke.json")
    args = parser.parse_args()

    if args.both_x299 and not args.dry_run:
        res = run_both_x299(args)
    else:
        res = run_single_organ(args)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)

    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
