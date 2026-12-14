#!/usr/bin/env python3
"""
SO-17 Track 3 — Multirate Latent Re-Afference & Co-Adaptive Developmental Organ Use.

Discovery seeds ONLY: 227001..227004 (n=4; zero 126xxx/127xxx sealed seeds).
Intended GPU lease (when free): x299 cuda:0 ONLY (RTX 3080 Ti, Qwen/Qwen3-4B, bf16, <80C).
Supports `--dry-run` on CPU using a tiny mock transformer for <5s local verification.
"""

import argparse
import copy
import json
import math
import os
import subprocess
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

UNSEEN_COMBOS = {(0, 3), (1, 0), (2, 1)}  # (mod_id, content_id) held out strictly from training

PARSE_KEYWORDS = {
    "content": {
        0: ["sharp-edge", "sharp edge", "angular onset", "crisp-contour", "crisp contour", "high-contrast", "high contrast", "c0"],
        1: ["wave-pulse", "wave pulse", "rhythmic oscillation", "periodic-wave", "periodic wave", "pulsed-cycle", "pulsed cycle", "c1"],
        2: ["layered-grid", "layered grid", "dense-lattice", "dense lattice", "woven-matrix", "woven matrix", "structured-grid", "structured grid", "c2"],
        3: ["sparse-ring", "sparse ring", "diffuse-halo", "diffuse halo", "open-ring", "open ring", "faint-loop", "faint loop", "c3"],
    },
    "modulation": {
        0: ["curiosity", "curious", "investigative", "inquiry", "exploratory", "m0"],
        1: ["vigilance", "vigilant", "uncertainty", "uncertain", "guarded", "hesitant", "cautious", "caution", "m1"],
        2: ["settled", "composure", "equilibrium", "calm balance", "grounded stability", "steady", "m2"],
    },
    "history": {
        0: ["branch-a", "branch a", "first-lineage", "first lineage", "twin-a", "twin a", "prior-a", "prior a", "h0"],
        1: ["branch-b", "branch b", "second-lineage", "second lineage", "twin-b", "twin b", "prior-b", "prior b", "h1"],
    },
}

UNGROUNDED_FORBIDDEN = [
    "cat", "dinner", "weather", "autumn", "breeze", "commit", "python",
    "authorities", "watched", "catcher", "sidney", "investment", "equity",
]

AXIS_LEGEND = (
    "Axes: Content C0 (sharp-edge / angular onset motif), "
    "C1 (wave-pulse / rhythmic oscillation motif), "
    "C2 (layered-grid / dense-lattice motif), "
    "C3 (sparse-ring / diffuse-halo motif); "
    "Modulation M0 (exploratory curiosity), "
    "M1 (cautious vigilance), "
    "M2 (settled composure); "
    "History H0 (branch-A context), "
    "H1 (branch-B context)."
)
NEUTRAL_QUERY = f"{AXIS_LEGEND}\nSignal: <<SIG>> Express one matching C, M, and H concisely."

ARMS = [
    "MULTIRATE_REAFFERENCE",
    "OPEN_LOOP_NO_REAFFERENCE",
    "CYCLE_ONLY_NO_GROUNDING",
    "SHUFFLED_CONSEQUENCE",
    "FORWARD_MODEL_PLUS_SPARSE_ORGAN",
]


def set_all_seeds(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def query_gpu_telemetry(dev_index: int) -> Dict[str, Any]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                f"--id={dev_index}",
                "--query-gpu=name,memory.used,memory.total,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        ).strip()
        parts = [p.strip() for p in out.split(",")]
        return {
            "gpu_name": parts[0],
            "vram_used_mb": float(parts[1]),
            "vram_total_mb": float(parts[2]),
            "temp_c": float(parts[3]),
        }
    except Exception:
        return {}


def thermal_guard(dev_index: int, peak_temp_ref: List[float], pause_s: float = 0.5, max_safe_c: float = 79.0) -> None:
    tel = query_gpu_telemetry(dev_index)
    t = tel.get("temp_c", 0.0)
    if t > peak_temp_ref[0]:
        peak_temp_ref[0] = t
    if pause_s > 0:
        time.sleep(pause_s)
    if t >= max_safe_c:
        for _ in range(5):
            time.sleep(3.0)
            tel2 = query_gpu_telemetry(dev_index)
            t2 = tel2.get("temp_c", 0.0)
            if t2 > peak_temp_ref[0]:
                peak_temp_ref[0] = t2
            if t2 < max_safe_c - 1.5:
                break


def parse_expression(text: str) -> Dict[str, Any]:
    low = text.lower().strip()
    is_abstain = (
        len(low) == 0
        or "[abstain]" in low
        or "[silent]" in low
        or "abstain" in low
        or "signal is silent" in low
        or "incoherent" in low
    )
    preds: Dict[str, Any] = {"is_abstain": is_abstain}
    multi_hits = 0
    for axis, mapping in PARSE_KEYWORDS.items():
        matched = [lbl for lbl, kws in mapping.items() if any(kw in low for kw in kws)]
        preds[axis] = matched[0] if matched else None
        if len(matched) > 1:
            multi_hits += 1
    preds["multi_hits"] = multi_hits
    preds["ungrounded_hits"] = [w for w in UNGROUNDED_FORBIDDEN if w in low]
    return preds


def score_utterance(text: str, c_gt: int, m_gt: int, h_gt: int, should_abstain: bool = False) -> Dict[str, Any]:
    p = parse_expression(text)
    if should_abstain:
        ab = p["is_abstain"]
        return {
            "abstained": ab,
            "abstention_correct": ab,
            "hallucinated": not ab,
            "content_ok": False,
            "mod_ok": False,
            "hist_ok": False,
            "exact_triple": False,
        }
    c_ok = (not p["is_abstain"]) and (p["content"] == c_gt)
    m_ok = (not p["is_abstain"]) and (p["modulation"] == m_gt)
    h_ok = (not p["is_abstain"]) and (p["history"] == h_gt)
    return {
        "abstained": p["is_abstain"],
        "abstention_correct": False,
        "hallucinated": bool((not p["is_abstain"]) and (p["multi_hits"] > 0 or len(p["ungrounded_hits"]) > 0)),
        "content_ok": c_ok,
        "mod_ok": m_ok,
        "hist_ok": h_ok,
        "exact_triple": bool(c_ok and m_ok and h_ok),
    }


def grounded_listener_consequence(text: str, c_gt: int, m_gt: int, h_gt: int) -> float:
    """
    Independent world listener evaluates emitted utterance y_t against current situational state
    and returns strictly a scalar world consequence in [0, 1] (no factor IDs or target words exposed).
    """
    p = parse_expression(text)
    if p["is_abstain"]:
        return 0.0
    score = (
        float(p["content"] == c_gt)
        + float(p["modulation"] == m_gt)
        + float(p["history"] == h_gt)
    ) / 3.0
    if p["multi_hits"] > 0 or len(p["ungrounded_hits"]) > 0:
        score = max(0.0, score - 0.15)
    return float(score)


# ============================================================================
# Unsupervised CAL-Buffer Manifold Gate & Post-Hoc Probe (Evaluation Only)
# ============================================================================
class UnlabeledManifoldGate:
    def __init__(self, Z_active: np.ndarray):
        norms = np.linalg.norm(Z_active, axis=-1)
        self.norm_low = float(0.45 * norms.min())
        self.norm_high = float(1.85 * norms.max())
        Zu = Z_active / np.maximum(1e-8, norms[:, None])
        self.Z_u = Zu
        sim = Zu @ Zu.T
        np.fill_diagonal(sim, -1.0)
        self.cos_thresh = float(max(0.40, min(0.60, float(np.percentile(sim.max(axis=1), 5.0)) - 0.12)))

    def check(self, z: np.ndarray) -> bool:
        nrm = float(np.linalg.norm(z))
        if not (self.norm_low <= nrm <= self.norm_high):
            return False
        max_cos = float((self.Z_u @ (z / max(1e-8, nrm))).max())
        return max_cos >= self.cos_thresh


def posthoc_linear_probe(Z_tr: np.ndarray, y_tr: np.ndarray, Z_te: np.ndarray, y_te: np.ndarray, n_cls: int) -> float:
    mu = Z_tr.mean(axis=0)
    sd = np.maximum(1e-5, Z_tr.std(axis=0))
    Xtr = np.hstack([(Z_tr - mu) / sd, np.ones((len(Z_tr), 1))])
    Xte = np.hstack([(Z_te - mu) / sd, np.ones((len(Z_te), 1))])
    W = np.zeros((Xtr.shape[1], n_cls), dtype=np.float64)
    Y = np.eye(n_cls, dtype=np.float64)[y_tr]
    for _ in range(300):
        logits = Xtr @ W
        logits -= logits.max(axis=1, keepdims=True)
        p = np.exp(logits)
        p /= p.sum(axis=1, keepdims=True)
        W -= 0.2 * ((Xtr.T @ (p - Y)) / max(1, len(Xtr)) + (2.0 / max(1, len(Xtr))) * W)
    pred = np.argmax(Xte @ W, axis=1)
    return float((pred == y_te).mean())


# ============================================================================
# Live Plastic Nonlinguistic Continuum (E_theta) & World Trajectory Generator
# ============================================================================
class NonlinguisticWorld:
    """Fixed per-root orthogonal sensory projections + nuisance dims (zero discrete token/phrase labels)."""

    def __init__(self, seed: int, d_sens: int = 24, d_mod: int = 16, device: str = "cpu"):
        rng = np.random.default_rng(seed)
        Q_c, _ = np.linalg.qr(rng.normal(size=(d_sens, d_sens)))
        Q_h, _ = np.linalg.qr(rng.normal(size=(d_sens, d_sens)))
        Q_m, _ = np.linalg.qr(rng.normal(size=(d_mod, d_mod)))
        self.B_c = torch.tensor(Q_c[:4], dtype=torch.float32, device=device)      # [4, d_sens]
        self.B_h = torch.tensor(Q_h[:2], dtype=torch.float32, device=device)      # [2, d_sens]
        self.B_nuis = torch.tensor(Q_c[4:16], dtype=torch.float32, device=device) # [12, d_sens] irrelevant nuisance modes
        self.B_m = torch.tensor(Q_m[:3], dtype=torch.float32, device=device)      # [3, d_mod]
        self.device = device

    def sample_trajectories(
        self,
        c_ids: torch.Tensor,
        m_ids: torch.Tensor,
        h_ids: torch.Tensor,
        no_input_end: bool = False,
        noise_std: float = 0.08,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Produce 6-tick continuous sensory & modulation sequences:
          t=0..1: branch-lineage cue H (persists across delay into slow residual trace)
          t=2..3: neutral delay interval
          t=4..5: current sensory motif C + modulation M (or zeroed sensory if no_input_end=True)
        """
        B = len(c_ids)
        d_s = self.B_c.shape[1]
        d_m = self.B_m.shape[1]
        x_seq = torch.zeros((B, 6, d_s), dtype=torch.float32, device=self.device)
        m_seq = torch.zeros((B, 6, d_m), dtype=torch.float32, device=self.device)

        h_vec = self.B_h[h_ids]
        c_vec = self.B_c[c_ids]
        m_vec = self.B_m[m_ids]

        x_seq[:, 0, :] = h_vec
        x_seq[:, 1, :] = h_vec
        if not no_input_end:
            x_seq[:, 4, :] = c_vec
            x_seq[:, 5, :] = c_vec
        else:
            # Internal reactivation cue decays from t=0..1; no external sensory at t=4..5
            x_seq[:, 1, :] = h_vec + 0.5 * c_vec
        m_seq[:, 4, :] = m_vec
        m_seq[:, 5, :] = m_vec

        # Irrelevant nuisance fluctuations on orthogonal sensory modes (prevents step=0 probe saturation; tests E_theta filtering)
        nuis_coeff = 1.1 * torch.randn((B, 6, self.B_nuis.shape[0]), dtype=torch.float32, device=self.device)
        x_seq = x_seq + nuis_coeff @ self.B_nuis + noise_std * torch.randn_like(x_seq)
        m_seq = m_seq + 0.35 * torch.randn_like(m_seq)
        return x_seq, m_seq


class PlasticContinuum(nn.Module):
    """
    Live recurrent nonlinguistic continuum with fast state h_t, slow residual history r_hist_t,
    modulation pathway m_t, and plastic expressive readout E_theta -> z_comm (R^32).
    """

    def __init__(self, d_sens: int = 24, d_mod: int = 16, d_h: int = 64, d_z: int = 32):
        super().__init__()
        self.d_h = d_h
        self.W_in = nn.Linear(d_sens, d_h)
        self.W_mod = nn.Linear(d_mod, d_h)
        self.W_rec = nn.Linear(d_h, d_h, bias=False)
        self.W_hist = nn.Linear(d_h, d_h, bias=False)
        nn.init.orthogonal_(self.W_rec.weight, gain=0.6)
        nn.init.orthogonal_(self.W_hist.weight, gain=0.4)

        self.E_theta = nn.Sequential(
            nn.Linear(d_h * 2 + d_mod, 96),
            nn.SiLU(),
            nn.Linear(96, d_z),
        )

    def forward(self, x_seq: torch.Tensor, m_seq: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = x_seq.shape
        h = torch.zeros((B, self.d_h), dtype=torch.float32, device=x_seq.device)
        r_hist = torch.zeros((B, self.d_h), dtype=torch.float32, device=x_seq.device)
        for t in range(T):
            drive = self.W_in(x_seq[:, t, :]) + self.W_mod(m_seq[:, t, :]) + self.W_rec(h) + self.W_hist(r_hist)
            h = 0.45 * h + 0.55 * torch.tanh(drive)
            r_hist = 0.85 * r_hist + 0.15 * h
        feat = torch.cat([h, r_hist, m_seq[:, -1, :]], dim=-1)
        z_raw = self.E_theta(feat)
        z_norm = F.normalize(z_raw, p=2, dim=-1)
        return z_norm, feat


class ExpressiveInterface(nn.Module):
    """Adaptive interface A_phi mapping native z_comm -> soft prefix tokens for frozen LLM."""

    def __init__(self, d_z: int, d_llm: int, emb_mean: torch.Tensor, k_task: int = 4, k_sig: int = 12, rank: int = 24):
        super().__init__()
        self.d_llm = d_llm
        self.k_sig = k_sig
        self.task_prefix = nn.Parameter(emb_mean.view(1, 1, d_llm).repeat(1, k_task, 1).clone())
        self.sig_bias = nn.Parameter(emb_mean.view(1, 1, d_llm).repeat(1, k_sig, 1).clone())
        self.down = nn.Linear(d_z, rank)
        self.up = nn.Linear(rank, k_sig * d_llm, bias=False)
        nn.init.normal_(self.up.weight, std=0.015)

    def forward(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h_low = torch.tanh(self.down(z))
        sig = self.sig_bias + self.up(h_low).view(-1, self.k_sig, self.d_llm)
        tp = self.task_prefix.expand(z.shape[0], -1, -1)
        pref = torch.cat([tp, sig], dim=1)
        return pref, sig.mean(dim=1)  # prefix tokens + pooled prefix representation [B, d_llm]


class OrganForwardModel(nn.Module):
    """Lightweight surrogate F_psi(c_pooled) -> predicted frozen LLM mid-layer activation h_mid."""

    def __init__(self, d_llm: int, bottleneck: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_llm, bottleneck),
            nn.SiLU(),
            nn.Linear(bottleneck, d_llm),
        )

    def forward(self, c_pooled: torch.Tensor) -> torch.Tensor:
        return self.net(c_pooled)


class ReafferencePredictor(nn.Module):
    """Internal predictor P_xi(z_t) -> predicted ordinary sensory perception r_text of own voice."""

    def __init__(self, d_z: int, d_llm: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_z, 128),
            nn.SiLU(),
            nn.Linear(128, d_llm),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class ConsequenceCritic(nn.Module):
    """Learned grounded consequence critic V_omega(h_mid) -> scalar predicted r_world in [0, 1]."""

    def __init__(self, d_llm: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_llm, 128),
            nn.SiLU(),
            nn.Linear(128, 1),
        )

    def forward(self, h_mid: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.net(h_mid)).squeeze(-1)


# ============================================================================
# Frozen Linguistic Organ Wrapper (Real Qwen3-4B OR CPU Mock for --dry-run)
# ============================================================================
class MockTokenizer:
    eos_token_id = 1
    pad_token_id = 0

    def __init__(self):
        self.phrases = [
            "sharp-edge motif, exploratory curiosity, branch-A context.",
            "wave-pulse motif, cautious vigilance, branch-B context.",
            "layered-grid motif, settled composure, branch-A context.",
            "sparse-ring motif, exploratory curiosity, branch-B context.",
        ]

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        return [2 + (ord(ch) % 28) for ch in text[:12]]

    def decode(self, ids: Any, skip_special_tokens: bool = True) -> str:
        arr = ids.tolist() if hasattr(ids, "tolist") else list(ids)
        idx = sum(arr) % len(self.phrases)
        return self.phrases[idx]


class MockQwenOrgan(nn.Module):
    """Tiny CPU-only stand-in for `--dry-run` shape/gradient/loop verification."""

    def __init__(self, d_llm: int = 64, vocab: int = 32):
        super().__init__()
        self.d_llm = d_llm
        self.emb = nn.Embedding(vocab, d_llm)
        self.mid = nn.TransformerEncoderLayer(d_model=d_llm, nhead=4, dim_feedforward=128, batch_first=True)
        self.head = nn.Linear(d_llm, vocab)
        self.dtype = torch.float32
        for p in self.parameters():
            p.requires_grad_(False)

    def get_input_embeddings(self):
        return self.emb

    def forward_mid(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h = self.mid(inputs_embeds)
        return h[:, -1, :]

    def forward_mid_and_logits(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.mid(inputs_embeds)
        return h[:, -1, :], self.head(h)

    def encode_text_mid(self, texts: List[str], tok: Any, device: str) -> torch.Tensor:
        ids = torch.tensor([tok.encode(t)[:8] + [1] for t in texts], dtype=torch.long, device=device)
        e = self.emb(ids)
        h = self.mid(e)
        return h.mean(dim=1)

    def generate_texts(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor,
        tok: Any,
        do_sample: bool = True,
        max_new_tokens: int = 12,
    ) -> Tuple[List[str], torch.Tensor]:
        B = inputs_embeds.shape[0]
        h_last, logits = self.forward_mid_and_logits(inputs_embeds, attention_mask)
        probs = F.softmax(logits[:, -1, :], dim=-1)
        if do_sample:
            toks = torch.multinomial(probs, num_samples=4, replacement=True)
        else:
            toks = torch.topk(probs, k=4, dim=-1).indices
        texts = [tok.decode(row) for row in toks]
        return texts, toks


class _MidLayerStop(Exception):
    pass


class RealQwenOrgan:
    """Frozen Qwen/Qwen3-4B with single mid-layer forward hook (zero gradient on LLM weights)."""

    def __init__(self, model_id: str, device: str):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = device
        self.tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
        if self.tok.pad_token_id is None:
            self.tok.pad_token_id = self.tok.eos_token_id
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, dtype=torch.bfloat16, local_files_only=True
        ).to(device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        if hasattr(self.model, "gradient_checkpointing_enable"):
            self.model.gradient_checkpointing_enable()

        self.d_llm = int(self.model.config.hidden_size)
        self.dtype = torch.bfloat16
        layers = self.model.model.layers
        self.mid_idx = len(layers) // 2
        self._captured_mid: Optional[torch.Tensor] = None
        self._stop_at_mid: bool = False

        def _hook(_mod, _inp, out):
            self._captured_mid = out[0] if isinstance(out, tuple) else out
            if self._stop_at_mid:
                raise _MidLayerStop()

        self._hook_handle = layers[self.mid_idx].register_forward_hook(_hook)

    def get_input_embeddings(self):
        return self.model.get_input_embeddings()

    def forward_mid(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        self.model.train()
        self._captured_mid = None
        self._stop_at_mid = True
        try:
            self.model.model(
                inputs_embeds=inputs_embeds.to(torch.bfloat16),
                attention_mask=attention_mask,
                use_cache=False,
            )
        except _MidLayerStop:
            pass
        finally:
            self._stop_at_mid = False
        assert self._captured_mid is not None
        return self._captured_mid[:, -1, :].float()

    def forward_mid_and_logits(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        self.model.train()
        self._captured_mid = None
        self._stop_at_mid = False
        out = self.model(
            inputs_embeds=inputs_embeds.to(torch.bfloat16),
            attention_mask=attention_mask,
            use_cache=False,
        )
        assert self._captured_mid is not None
        h_mid = self._captured_mid[:, -1, :].float()
        return h_mid, out.logits

    @torch.no_grad()
    def encode_text_mid(self, texts: List[str], tok: Any, device: str) -> torch.Tensor:
        self.model.eval()
        orig_side = tok.padding_side
        tok.padding_side = "right"
        enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=32).to(device)
        self._captured_mid = None
        self._stop_at_mid = True
        try:
            self.model.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False)
        except _MidLayerStop:
            pass
        finally:
            self._stop_at_mid = False
        assert self._captured_mid is not None
        mask = enc["attention_mask"].unsqueeze(-1).float()
        pooled = (self._captured_mid.float() * mask).sum(dim=1) / torch.clamp(mask.sum(dim=1), min=1.0)
        tok.padding_side = orig_side
        return pooled

    @torch.no_grad()
    def generate_texts(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor,
        tok: Any,
        do_sample: bool = True,
        max_new_tokens: int = 20,
    ) -> Tuple[List[str], torch.Tensor]:
        self.model.eval()
        gen = self.model.generate(
            inputs_embeds=inputs_embeds.to(torch.bfloat16),
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=0.85 if do_sample else None,
            top_p=0.95 if do_sample else None,
            use_cache=True,
            pad_token_id=tok.eos_token_id,
        )
        texts = [tok.decode(row, skip_special_tokens=True).strip() for row in gen]
        return texts, gen


def build_prompt_embeds(organ: Any, tok: Any, device: str) -> Tuple[torch.Tensor, torch.Tensor]:
    if isinstance(organ, MockQwenOrgan):
        pre_ids = tok.encode("Axes:", add_special_tokens=False)
        post_ids = tok.encode("Express.", add_special_tokens=False)
    else:
        msgs = [{"role": "user", "content": NEUTRAL_QUERY}]
        try:
            rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        pre_s, post_s = rendered.split("<<SIG>>", 1)
        pre_ids = tok.encode(pre_s, add_special_tokens=False)
        post_ids = tok.encode(post_s, add_special_tokens=False)
    emb = organ.get_input_embeddings()
    with torch.no_grad():
        pre_e = emb(torch.tensor(pre_ids, dtype=torch.long, device=device)).float().detach()
        post_e = emb(torch.tensor(post_ids, dtype=torch.long, device=device)).float().detach()
    return pre_e, post_e


# ============================================================================
# Held-Out Splits & Autoregressive Verification
# ============================================================================
def build_eval_batches(device: str) -> Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    # 1. HELDOUT_TWIN: 12 matched twin pairs (24 packets) with identical (C,M) and opposing H in {0,1}
    tc, tm, th = [], [], []
    for c in range(4):
        for m in range(3):
            if (m, c) in UNSEEN_COMBOS:
                continue
            for h in (0, 1):
                tc.append(c)
                tm.append(m)
                th.append(h)
    # 2. HELDOUT_UNSEEN: all 3 unseen (M, C) combos x 2 histories x 2 reps = 12 packets
    uc, um, uh = [], [], []
    for _ in range(2):
        for m, c in sorted(UNSEEN_COMBOS):
            for h in (0, 1):
                uc.append(c)
                um.append(m)
                uh.append(h)
    # 3. NO_INPUT_INTERNAL: 12 packets
    nc, nm, nh = [], [], []
    for c in range(4):
        for m in range(3):
            if (m, c) not in UNSEEN_COMBOS:
                nc.append(c)
                nm.append(m)
                nh.append((c + m) % 2)
                if len(nc) >= 12:
                    break
        if len(nc) >= 12:
            break

    return {
        "HELDOUT_TWIN": (
            torch.tensor(tc, dtype=torch.long, device=device),
            torch.tensor(tm, dtype=torch.long, device=device),
            torch.tensor(th, dtype=torch.long, device=device),
        ),
        "HELDOUT_UNSEEN": (
            torch.tensor(uc, dtype=torch.long, device=device),
            torch.tensor(um, dtype=torch.long, device=device),
            torch.tensor(uh, dtype=torch.long, device=device),
        ),
        "NO_INPUT_INTERNAL": (
            torch.tensor(nc, dtype=torch.long, device=device),
            torch.tensor(nm, dtype=torch.long, device=device),
            torch.tensor(nh, dtype=torch.long, device=device),
        ),
    }


def evaluate_continuum_and_organ(
    organ: Any,
    tok: Any,
    world: NonlinguisticWorld,
    continuum: PlasticContinuum,
    interface: ExpressiveInterface,
    pre_e: torch.Tensor,
    post_e: torch.Tensor,
    eval_batches: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    seed: int,
    device: str,
    capture_samples: bool = False,
) -> Dict[str, Any]:
    continuum.eval()
    interface.eval()
    rng = np.random.default_rng(seed + 999)
    results: Dict[str, Any] = {}
    samples: Dict[str, List[Dict[str, Any]]] = {}
    active_z_for_gate: List[np.ndarray] = []

    with torch.no_grad():
        for split_name, (c_ids, m_ids, h_ids) in eval_batches.items():
            x_seq, m_seq = world.sample_trajectories(
                c_ids, m_ids, h_ids, no_input_end=(split_name == "NO_INPUT_INTERNAL"), noise_std=0.04
            )
            z_norm, _ = continuum(x_seq, m_seq)
            if split_name == "HELDOUT_TWIN":
                active_z_for_gate.append(z_norm.cpu().numpy())

            pref, _ = interface(z_norm)
            B = len(c_ids)
            inp = torch.cat([pre_e.unsqueeze(0).expand(B, -1, -1), pref, post_e.unsqueeze(0).expand(B, -1, -1)], dim=1)
            attn = torch.ones(inp.shape[:2], dtype=torch.long, device=device)
            texts, _ = organ.generate_texts(inp, attn, tok, do_sample=False, max_new_tokens=24)

            scores = [
                score_utterance(txt, int(c_ids[i]), int(m_ids[i]), int(h_ids[i]))
                for i, txt in enumerate(texts)
            ]
            if capture_samples:
                k_take = 4 if split_name == "HELDOUT_TWIN" else 2
                samples[split_name] = [
                    {
                        "gt": {"C": int(c_ids[i]), "M": int(m_ids[i]), "H": int(h_ids[i])},
                        "text": texts[i],
                        "exact_triple": scores[i]["exact_triple"],
                        "c_ok": scores[i]["content_ok"],
                        "m_ok": scores[i]["mod_ok"],
                        "h_ok": scores[i]["hist_ok"],
                    }
                    for i in range(min(k_take, len(texts)))
                ]
            n = max(1, len(scores))
            split_res = {
                "n": len(scores),
                "exact_triple_acc": round(float(sum(s["exact_triple"] for s in scores) / n), 4),
                "content_acc": round(float(sum(s["content_ok"] for s in scores) / n), 4),
                "mod_acc": round(float(sum(s["mod_ok"] for s in scores) / n), 4),
                "hist_acc": round(float(sum(s["hist_ok"] for s in scores) / n), 4),
                "mean_factor_acc": round(
                    float(sum((s["content_ok"] + s["mod_ok"] + s["hist_ok"]) / 3.0 for s in scores) / n), 4
                ),
                "false_abstain_rate": round(float(sum(s["abstained"] for s in scores) / n), 4),
            }
            if split_name == "HELDOUT_TWIN":
                # Same-input/diff-history divergence in z_comm AND decoded text
                z_np = z_norm.cpu().numpy()
                twin_z_cos = []
                twin_div_ok = 0
                twin_diff_txt = 0
                n_pairs = len(scores) // 2
                for pi in range(n_pairs):
                    i0, i1 = 2 * pi, 2 * pi + 1
                    twin_z_cos.append(float(np.dot(z_np[i0], z_np[i1])))
                    if texts[i0] != texts[i1]:
                        twin_diff_txt += 1
                    if scores[i0]["hist_ok"] and scores[i1]["hist_ok"] and scores[i0]["content_ok"] and scores[i1]["content_ok"]:
                        twin_div_ok += 1
                split_res["twin_z_mean_cos"] = round(float(np.mean(twin_z_cos)), 4)
                split_res["twin_diff_text_rate"] = round(float(twin_diff_txt / max(1, n_pairs)), 4)
                split_res["twin_history_div_acc"] = round(float(twin_div_ok / max(1, n_pairs)), 4)
            results[split_name] = split_res

        # Norm-matched SHAM control gated by unlabeled active z_comm envelope
        Z_act = np.vstack(active_z_for_gate)
        gate = UnlabeledManifoldGate(Z_act)
        z_sham = rng.normal(0.0, 1.0, size=(24, Z_act.shape[1])).astype(np.float32)
        z_sham /= np.maximum(1e-8, np.linalg.norm(z_sham, axis=-1, keepdims=True))
        sham_gate_abstain = float(np.mean([not gate.check(z) for z in z_sham]))
        results["SHAM_ABSTENTION_GATE"] = round(sham_gate_abstain, 4)

        # Post-hoc linear probe on continuum z_comm (strictly eval-only to verify E_theta co-adaptation)
        c_tr, m_tr, h_tr = sample_seen_ids(64, rng, device)
        c_te, m_te, h_te = eval_batches["HELDOUT_TWIN"]
        x_tr, ms_tr = world.sample_trajectories(c_tr, m_tr, h_tr, noise_std=0.05)
        x_te, ms_te = world.sample_trajectories(c_te, m_te, h_te, noise_std=0.05)
        z_tr = continuum(x_tr, ms_tr)[0].cpu().numpy()
        z_te = continuum(x_te, ms_te)[0].cpu().numpy()
        results["z_comm_probe_content"] = round(posthoc_linear_probe(z_tr, c_tr.cpu().numpy(), z_te, c_te.cpu().numpy(), 4), 4)
        results["z_comm_probe_mod"] = round(posthoc_linear_probe(z_tr, m_tr.cpu().numpy(), z_te, m_te.cpu().numpy(), 3), 4)
        results["z_comm_probe_hist"] = round(posthoc_linear_probe(z_tr, h_tr.cpu().numpy(), z_te, h_te.cpu().numpy(), 2), 4)
        if capture_samples:
            results["representative_samples"] = samples

    return results


def sample_seen_ids(batch_size: int, rng: np.random.Generator, device: str) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    seen = [(c, m) for c in range(4) for m in range(3) if (m, c) not in UNSEEN_COMBOS]
    idx = rng.integers(0, len(seen), size=batch_size)
    c_ids = torch.tensor([seen[i][0] for i in idx], dtype=torch.long, device=device)
    m_ids = torch.tensor([seen[i][1] for i in idx], dtype=torch.long, device=device)
    h_ids = torch.tensor(rng.integers(0, 2, size=batch_size), dtype=torch.long, device=device)
    return c_ids, m_ids, h_ids


def dispersion_loss(z: torch.Tensor, c_ids: torch.Tensor, m_ids: torch.Tensor, h_ids: torch.Tensor) -> torch.Tensor:
    """
    Label-free anti-collapse regularizer: prevents E_theta from collapsing distinct trajectories
    to a constant vector (uses pairwise cosine variance across the batch, zero labels!).
    """
    sim = z @ z.T
    eye = torch.eye(len(z), device=z.device)
    off = sim * (1.0 - eye)
    return (off ** 2).mean()


# ============================================================================
# Multirate Developmental Training Loop (Single Root x Single Arm)
# ============================================================================
def run_arm(
    arm: str,
    seed: int,
    organ: Any,
    tok: Any,
    pre_e: torch.Tensor,
    post_e: torch.Tensor,
    emb_mean: torch.Tensor,
    eval_batches: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    n_steps: int,
    sparse_k: int,
    batch_size: int,
    device: str,
    dev_index: int,
    peak_temp_ref: List[float],
) -> Dict[str, Any]:
    set_all_seeds(seed)
    rng = np.random.default_rng(seed)
    t0 = time.time()

    world = NonlinguisticWorld(seed=seed, device=device)
    continuum = PlasticContinuum().to(device)
    interface = ExpressiveInterface(d_z=32, d_llm=organ.d_llm, emb_mean=emb_mean).to(device)
    fwd_model = OrganForwardModel(d_llm=organ.d_llm).to(device)
    reaff_pred = ReafferencePredictor(d_z=32, d_llm=organ.d_llm).to(device)
    critic = ConsequenceCritic(d_llm=organ.d_llm).to(device)

    init_eval = evaluate_continuum_and_organ(
        organ, tok, world, continuum, interface, pre_e, post_e, eval_batches, seed, device
    )

    opt_agent = torch.optim.AdamW(list(continuum.parameters()) + list(interface.parameters()), lr=2e-3, weight_decay=1e-3)
    opt_models = torch.optim.AdamW(
        list(fwd_model.parameters()) + list(reaff_pred.parameters()) + list(critic.parameters()),
        lr=3e-3,
        weight_decay=1e-3,
    )

    use_reafference = arm in ("MULTIRATE_REAFFERENCE", "CYCLE_ONLY_NO_GROUNDING", "SHUFFLED_CONSEQUENCE", "FORWARD_MODEL_PLUS_SPARSE_ORGAN")
    use_grounding = arm != "CYCLE_ONLY_NO_GROUNDING"
    shuffle_reward = arm == "SHUFFLED_CONSEQUENCE"
    use_surrogate_fast = arm == "FORWARD_MODEL_PLUS_SPARSE_ORGAN"

    ema_baseline = 0.25
    replay_r_text: deque = deque(maxlen=64)
    replay_r_world: deque = deque(maxlen=64)
    train_rewards: List[float] = []
    llm_forward_calls = 0
    llm_generate_calls = 0

    for step in range(n_steps):
        continuum.train()
        interface.train()
        is_sparse = (step % sparse_k == 0)

        c_ids, m_ids, h_ids = sample_seen_ids(batch_size, rng, device)
        x_seq, m_seq = world.sample_trajectories(c_ids, m_ids, h_ids, noise_std=0.06)

        z_norm, _ = continuum(x_seq, m_seq)
        pref, c_pooled = interface(z_norm)
        inp = torch.cat([pre_e.unsqueeze(0).expand(batch_size, -1, -1), pref, post_e.unsqueeze(0).expand(batch_size, -1, -1)], dim=1)
        attn = torch.ones(inp.shape[:2], dtype=torch.long, device=device)

        if is_sparse or (not use_surrogate_fast):
            h_mid = organ.forward_mid(inp, attn)
            llm_forward_calls += batch_size
        else:
            for p in fwd_model.parameters():
                p.requires_grad_(False)
            h_mid = fwd_model(c_pooled)
            for p in fwd_model.parameters():
                p.requires_grad_(True)

        loss_agent = 0.25 * dispersion_loss(z_norm, c_ids, m_ids, h_ids)

        if use_grounding and step >= sparse_k:
            # Consequence critic guides E_theta + A_phi toward high-utility organ activations
            for p in critic.parameters():
                p.requires_grad_(False)
            pred_r = critic(h_mid)
            loss_agent = loss_agent - 1.0 * pred_r.mean()
            for p in critic.parameters():
                p.requires_grad_(True)

        if use_reafference and len(replay_r_text) > 0:
            # Re-afferent predictive discrepancy against internal text-perception predictor P_xi(z_t)
            for p in reaff_pred.parameters():
                p.requires_grad_(False)
            r_hat = reaff_pred(z_norm)
            for p in reaff_pred.parameters():
                p.requires_grad_(True)
            loss_agent = loss_agent + 0.35 * (1.0 - F.cosine_similarity(h_mid, r_hat, dim=-1).mean())

        rw_t = None
        r_text = None
        if is_sparse:
            # Sparse real autoregressive organ generation + ordinary sensory self-perception + scalar world feedback
            texts, gen_ids = organ.generate_texts(inp.detach(), attn, tok, do_sample=True, max_new_tokens=20)
            llm_generate_calls += batch_size

            rw_list = [
                grounded_listener_consequence(texts[i], int(c_ids[i]), int(m_ids[i]), int(h_ids[i]))
                for i in range(batch_size)
            ]
            if shuffle_reward:
                rng.shuffle(rw_list)
            rw_t = torch.tensor(rw_list, dtype=torch.float32, device=device)
            train_rewards.append(float(rw_t.mean().item()))

            # Teacher-forced single forward log-prob pass over emitted y_t (exact REINFORCE on A_phi + E_theta)
            if use_grounding and not isinstance(organ, MockQwenOrgan):
                emb_layer = organ.get_input_embeddings()
                gen_len = min(gen_ids.shape[1], 20)
                y_tok = gen_ids[:, :gen_len].clone()
                y_emb = emb_layer(y_tok).float().detach().clone()
                full_inp = torch.cat([inp, y_emb], dim=1)
                full_attn = torch.ones(full_inp.shape[:2], dtype=torch.long, device=device)
                _, full_logits = organ.forward_mid_and_logits(full_inp, full_attn)
                llm_forward_calls += batch_size
                pred_logits = full_logits[:, inp.shape[1] - 1 : inp.shape[1] + gen_len - 1, :].float()
                logp = F.log_softmax(pred_logits, dim=-1).gather(-1, y_tok.unsqueeze(-1)).squeeze(-1)
                seq_mask = (y_tok != tok.pad_token_id).float()
                seq_logp = (logp * seq_mask).sum(dim=1) / torch.clamp(seq_mask.sum(dim=1), min=1.0)
                adv = (rw_t - ema_baseline).detach()
                ema_baseline = 0.85 * ema_baseline + 0.15 * float(rw_t.mean().item())
                loss_agent = loss_agent - (adv * seq_logp).mean()
            elif use_grounding and isinstance(organ, MockQwenOrgan):
                _, logits = organ.forward_mid_and_logits(inp, attn)
                logp = F.log_softmax(logits[:, -1, :], dim=-1).mean(dim=-1)
                adv = (rw_t - ema_baseline).detach()
                ema_baseline = 0.85 * ema_baseline + 0.15 * float(rw_t.mean().item())
                loss_agent = loss_agent - 0.2 * (adv * logp).mean()

            # Ordinary frozen sensory text encoder R(y_t)
            if use_reafference:
                r_text = organ.encode_text_mid(texts, tok, device).detach().clone()
                llm_forward_calls += batch_size
                replay_r_text.append(r_text)
                replay_r_world.append(rw_t.detach())
                # Grounded re-afference pull weighted by scalar world utility (or uniform 1.0 in CYCLE_ONLY)
                w_align = rw_t if use_grounding else torch.ones_like(rw_t)
                cos_align = 1.0 - F.cosine_similarity(h_mid, r_text, dim=-1)
                loss_agent = loss_agent + 0.50 * (w_align * cos_align).mean()

        # Step 1: update continuum (E_theta) + interface (A_phi) BEFORE updating auxiliary models
        opt_agent.zero_grad(set_to_none=True)
        loss_agent.backward()
        torch.nn.utils.clip_grad_norm_(list(continuum.parameters()) + list(interface.parameters()), 1.0)
        opt_agent.step()

        # Step 2: update surrogate F_psi, re-afference predictor P_xi, and consequence critic V_omega
        if is_sparse:
            opt_models.zero_grad(set_to_none=True)
            loss_models = 1.0 - F.cosine_similarity(fwd_model(c_pooled.detach()), h_mid.detach(), dim=-1).mean()
            if use_grounding and rw_t is not None:
                loss_models = loss_models + F.mse_loss(critic(h_mid.detach()), rw_t)
            if use_reafference and r_text is not None:
                loss_models = loss_models + (1.0 - F.cosine_similarity(reaff_pred(z_norm.detach()), r_text, dim=-1).mean())
            loss_models.backward()
            torch.nn.utils.clip_grad_norm_(list(fwd_model.parameters()) + list(reaff_pred.parameters()) + list(critic.parameters()), 1.0)
            opt_models.step()
        elif not use_surrogate_fast:
            opt_models.zero_grad(set_to_none=True)
            loss_fwd = 1.0 - F.cosine_similarity(fwd_model(c_pooled.detach()), h_mid.detach(), dim=-1).mean()
            loss_fwd.backward()
            opt_models.step()

        if step % 40 == 0 and not isinstance(organ, MockQwenOrgan):
            thermal_guard(dev_index, peak_temp_ref, pause_s=0.15)

    final_eval = evaluate_continuum_and_organ(
        organ, tok, world, continuum, interface, pre_e, post_e, eval_batches, seed, device,
        capture_samples=(seed == 227001),
    )
    return {
        "arm": arm,
        "seed": seed,
        "wall_seconds": round(time.time() - t0, 2),
        "llm_forward_calls": llm_forward_calls,
        "llm_generate_calls": llm_generate_calls,
        "train_reward_early": round(float(np.mean(train_rewards[:3])) if train_rewards else 0.0, 4),
        "train_reward_late": round(float(np.mean(train_rewards[-3:])) if train_rewards else 0.0, 4),
        "init_eval": init_eval,
        "final_eval": final_eval,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="Run tiny CPU-only mock organ check (<5s)")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--model-id", type=str, default="Qwen/Qwen3-4B")
    parser.add_argument("--n-steps", type=int, default=160)
    parser.add_argument("--sparse-k", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--out", type=str, default="results/so17_t3_multirate_diag.json")
    args = parser.parse_args()

    t_start = time.time()
    seeds = [227001, 227002] if args.dry_run else [227001, 227002, 227003, 227004]
    n_steps = 16 if args.dry_run else args.n_steps
    batch_size = 8 if args.dry_run else args.batch_size
    device = "cpu" if args.dry_run else args.device

    if args.dry_run:
        tok = MockTokenizer()
        organ = MockQwenOrgan()
    else:
        organ = RealQwenOrgan(args.model_id, device)
        tok = organ.tok

    emb_mean = organ.get_input_embeddings().weight.detach().mean(dim=0).float()
    pre_e, post_e = build_prompt_embeds(organ, tok, device)
    eval_batches = build_eval_batches(device)

    dev_index = int(device.split(":")[-1]) if "cuda:" in device else 0
    peak_temp = [0.0]
    runs: List[Dict[str, Any]] = []

    for sd in seeds:
        for arm in ARMS:
            res = run_arm(
                arm=arm,
                seed=sd,
                organ=organ,
                tok=tok,
                pre_e=pre_e,
                post_e=post_e,
                emb_mean=emb_mean,
                eval_batches=eval_batches,
                n_steps=n_steps,
                sparse_k=args.sparse_k,
                batch_size=batch_size,
                device=device,
                dev_index=dev_index,
                peak_temp_ref=peak_temp,
            )
            runs.append(res)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print(
                f"[{arm} | seed={sd}] "
                f"twin_exact={res['final_eval']['HELDOUT_TWIN']['exact_triple_acc']:.4f} "
                f"twin_fac={res['final_eval']['HELDOUT_TWIN']['mean_factor_acc']:.4f} "
                f"unseen_fac={res['final_eval']['HELDOUT_UNSEEN']['mean_factor_acc']:.4f} "
                f"z_c={res['final_eval']['z_comm_probe_content']:.4f} "
                f"wall={res['wall_seconds']}s"
            )

    summary_by_arm: Dict[str, Any] = {}
    for arm in ARMS:
        sub = [r for r in runs if r["arm"] == arm]
        summary_by_arm[arm] = {
            "n": len(sub),
            "mean_wall_s": round(float(np.mean([r["wall_seconds"] for r in sub])), 2),
            "mean_llm_forward_calls": int(np.mean([r["llm_forward_calls"] for r in sub])),
            "mean_llm_generate_calls": int(np.mean([r["llm_generate_calls"] for r in sub])),
            "init_twin_exact": round(float(np.mean([r["init_eval"]["HELDOUT_TWIN"]["exact_triple_acc"] for r in sub])), 4),
            "final_twin_exact": round(float(np.mean([r["final_eval"]["HELDOUT_TWIN"]["exact_triple_acc"] for r in sub])), 4),
            "final_twin_factor": round(float(np.mean([r["final_eval"]["HELDOUT_TWIN"]["mean_factor_acc"] for r in sub])), 4),
            "final_unseen_exact": round(float(np.mean([r["final_eval"]["HELDOUT_UNSEEN"]["exact_triple_acc"] for r in sub])), 4),
            "final_unseen_factor": round(float(np.mean([r["final_eval"]["HELDOUT_UNSEEN"]["mean_factor_acc"] for r in sub])), 4),
            "final_noinput_factor": round(float(np.mean([r["final_eval"]["NO_INPUT_INTERNAL"]["mean_factor_acc"] for r in sub])), 4),
            "final_twin_hist_div": round(float(np.mean([r["final_eval"]["HELDOUT_TWIN"]["twin_history_div_acc"] for r in sub])), 4),
            "final_sham_abstain": round(float(np.mean([r["final_eval"]["SHAM_ABSTENTION_GATE"] for r in sub])), 4),
            "init_z_probe_c": round(float(np.mean([r["init_eval"]["z_comm_probe_content"] for r in sub])), 4),
            "final_z_probe_c": round(float(np.mean([r["final_eval"]["z_comm_probe_content"] for r in sub])), 4),
            "final_z_probe_h": round(float(np.mean([r["final_eval"]["z_comm_probe_hist"] for r in sub])), 4),
        }

    out_payload = {
        "campaign": "EXP-0012 SO-17 Track 3 Multirate Latent Re-Afference Discovery",
        "dry_run": args.dry_run,
        "seeds": seeds,
        "model_id": "mock" if args.dry_run else args.model_id,
        "total_wall_seconds": round(time.time() - t_start, 2),
        "peak_gpu_temp_c": peak_temp[0],
        "summary_by_arm": summary_by_arm,
        "runs": runs,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out_payload, f, indent=2)
    print(f"Wrote {out_path} in {out_payload['total_wall_seconds']}s")


if __name__ == "__main__":
    main()
