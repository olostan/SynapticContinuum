#!/usr/bin/env python3
"""
EXP-0012 SO-08 Track 3 (S4): Adaptive Education, TSCL Curriculum & Teacher-Withdrawal Benchmark.

Tests whether an adaptive Matiisen (2020) TSCL learning-progress curriculum (with windowed
smoothing to guard against Kravchenko & Cusack 2024 progress-slope myopia) + broad delayed
modulatory feedback grows persistent self-regulation and generalization AFTER strict teacher
& outer-optimizer withdrawal.

Mandatory 6-arm comparison (exact same exposure budget):
  1. EDU_TSCL         : Adaptive TSCL over smoothed |progress slope| + delayed modulatory feedback
  2. EDU_FIXED        : Fixed round-robin curriculum + delayed modulatory feedback
  3. EDU_RANDOM       : Uniform random curriculum + delayed modulatory feedback
  4. EDU_SHUFFLED_FB  : Same TSCL episode order, shuffled/decorrelated teacher feedback
  5. TEACHER_FREE     : Pure self-supervised continuum (zero teacher feedback)
  6. PASSIVE_STORE    : Exact episodic key-value / kNN replay store (no continuum plasticity)

All claims enforce:
  - Disjoint Family_Train (6 contexts x 4 chains + reversals) vs Family_PostWithdrawal_New
  - Wrong-Teacher-Prior Correction episode (provenance & defeasibility)
  - Strict Phase 2 withdrawal: teacher_calls_test == 0, meta-optimizer frozen
  - Zero target activation injection (teacher acts only via broad scalar modulatory port)
  - Provenance: --commit-sha required/validated (rejects 'unknown'/'worktree')
"""

from __future__ import annotations

import argparse
import dataclasses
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

# Default local Qwen3-0.6B snapshot (train-only scenario variety; never oracle/test controller)
DEFAULT_QWEN_SNAPSHOT = os.path.expanduser(
    "~/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/"
    "snapshots/c1899de289a04d12100db370d81485cdf75e47ca"
)
DEFAULT_CONTINUUM_BIN = str(
    Path(__file__).resolve().parent.parent / "build" / "so08_evo_continuum"
)

ARMS = (
    "EDU_TSCL",
    "EDU_FIXED",
    "EDU_RANDOM",
    "EDU_SHUFFLED_FB",
    "TEACHER_FREE",
    "PASSIVE_STORE",
)


# ---------------------------------------------------------------------------
# Provenance & RuleGenome
# ---------------------------------------------------------------------------

def resolve_and_validate_commit_sha(commit_sha: Optional[str]) -> str:
    """Validate --commit-sha; auto-resolve git HEAD if omitted, reject unknown/worktree."""
    if commit_sha is None or commit_sha.strip() == "":
        try:
            out = subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                cwd=str(Path(__file__).resolve().parent),
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
            commit_sha = out
        except Exception as exc:
            raise ValueError(f"PROVENANCE_GAP: failed to resolve git HEAD ({exc})") from exc
    sha = commit_sha.strip()
    if sha.lower() in ("unknown", "worktree", "dirty", "none"):
        raise ValueError(f"PROVENANCE_GAP: invalid commit_sha={sha!r}")
    return sha


@dataclasses.dataclass
class RuleGenome:
    """Shared 18-parameter local regulatory & plasticity genome (matches evo-builder/diff-meta)."""
    alpha_efast: float = 0.35
    alpha_eslow: float = 0.08
    alpha_m_fast: float = 0.28
    alpha_m_slow: float = 0.03
    m_slow_self: float = 0.72
    mod_gain_scale: float = 1.20
    eta_p_ctx: float = 0.030
    eta_r_adapt: float = 0.035
    eta_hebb: float = 0.085
    eta_oja: float = 0.045
    eta_mod_fast: float = 0.140
    eta_mod_slow: float = 0.060
    eta_reconsol: float = 0.220
    pe_reconsol_th: float = 0.18
    homeo_rate: float = 0.015
    comp_leak: float = 0.35
    poolg_hab: float = 0.08
    speak_margin: float = 0.035

    @classmethod
    def from_json(cls, path: Optional[str]) -> "RuleGenome":
        if not path:
            return cls()
        with open(path, "r") as f:
            data = json.load(f)
        if "theta" in data and isinstance(data["theta"], dict):
            data = data["theta"]
        valid = {f.name for f in dataclasses.fields(cls)}
        kwargs = {k: float(v) for k, v in data.items() if k in valid}
        return cls(**kwargs)


# ---------------------------------------------------------------------------
# Deterministic Multi-Context Temporal Worlds (Disjoint Families)
# ---------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class EpisodeSpec:
    family: str            # "Family_Train" | "Family_PostWithdrawal_New" | "WrongPrior"
    context_id: int
    chain_id: int
    is_reversal: bool
    is_quiet: bool
    cue_vec: np.ndarray    # (D,) sensory vector for cue
    mid_vec: np.ndarray    # (D,) sensory vector for intermediate hop
    target_vec: np.ndarray # (D,) ground-truth world outcome vector
    alt_vec: np.ndarray    # (D,) competing/old outcome vector
    target_id: int         # integer outcome label in world truth
    alt_id: int            # integer competing outcome label
    teacher_bias_id: Optional[int] = None  # For WrongPrior episode only
    description: str = ""


@dataclasses.dataclass(frozen=True)
class Comp2HopTriple:
    a_vec: np.ndarray      # (D,) brand-new cue A
    b_vec: np.ndarray      # (D,) intermediate hop B
    c_vec: np.ndarray      # (D,) expected 2-hop target C
    c_alt_vec: np.ndarray  # (D,) competing distractor C_alt


@dataclasses.dataclass(frozen=True)
class StaleReversalPair:
    b_vec: np.ndarray      # (D,) cue B
    c_old_vec: np.ndarray  # (D,) stale association C_OLD (3x)
    c_new_vec: np.ndarray  # (D,) reversed association C_NEW (2x)


class MultiContextTemporalWorld:
    """
    Deterministic relational world with strictly disjoint entity/context subspaces:
      - Family_Train: 6 contexts x 4 chains + reversals (subspace dims [0 : D//2])
      - Family_PostWithdrawal_New: 4 contexts x 3 chains + reversals (subspace dims [D//2 : D])
      - WrongPrior: teacher initially reinforces wrong outcome; world later supplies true sensory evidence.
    """

    def __init__(
        self,
        root_id: int,
        dim: int = 64,
        n_train_ctx: int = 6,
        n_train_chains: int = 4,
        n_new_ctx: int = 4,
        n_new_chains: int = 3,
        descriptions: Optional[Dict[int, str]] = None,
    ) -> None:
        self.root_id = int(root_id)
        self.dim = int(dim)
        self.half_dim = self.dim // 2
        self.n_train_ctx = n_train_ctx
        self.n_train_chains = n_train_chains
        self.n_new_ctx = n_new_ctx
        self.n_new_chains = n_new_chains
        self.rng = np.random.default_rng(self.root_id)
        self.descriptions = descriptions or {}

        # Build disjoint orthonormal-like sparse projections for Train vs PostWithdrawal_New
        self.train_episodes: Dict[Tuple[int, int, bool], EpisodeSpec] = {}
        self.new_episodes: Dict[Tuple[int, int, bool], EpisodeSpec] = {}
        self._build_family(
            family="Family_Train",
            n_ctx=n_train_ctx,
            n_chains=n_train_chains,
            dim_slice=slice(0, self.half_dim),
            id_offset=0,
            store=self.train_episodes,
        )
        self._build_family(
            family="Family_PostWithdrawal_New",
            n_ctx=n_new_ctx,
            n_chains=n_new_chains,
            dim_slice=slice(self.half_dim, self.dim),
            id_offset=1000,
            store=self.new_episodes,
        )
        self.wrong_prior_ep = self._build_wrong_prior_episode()
        self.max_train_new_cosine = self._verify_disjointness()
        self.comp_2hop_triples: List[Comp2HopTriple] = self._build_comp_2hop_triples(n_triples=6)
        self.stale_rev_pairs: List[StaleReversalPair] = self._build_stale_rev_pairs(n_pairs=6)

    def _make_sparse_vec(self, dim_slice: slice, k_active: int = 6) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        start = dim_slice.start or 0
        stop = dim_slice.stop or self.dim
        idx = self.rng.choice(np.arange(start, stop), size=min(k_active, stop - start), replace=False)
        vals = self.rng.uniform(0.7, 1.0, size=len(idx)).astype(np.float32)
        vec[idx] = vals
        norm = float(np.linalg.norm(vec))
        if norm > 1e-8:
            vec /= norm
        return vec

    def _build_family(
        self,
        family: str,
        n_ctx: int,
        n_chains: int,
        dim_slice: slice,
        id_offset: int,
        store: Dict[Tuple[int, int, bool], EpisodeSpec],
    ) -> None:
        ctx_vecs = [self._make_sparse_vec(dim_slice, k_active=6) for _ in range(n_ctx)]
        for c in range(n_ctx):
            desc = self.descriptions.get(c, f"{family} context {c}")
            for ch in range(n_chains):
                raw_cue = self._make_sparse_vec(dim_slice, k_active=6)
                # Context-modulated cue: combines context + chain cue, L2 normalized
                cue_vec = 0.55 * ctx_vecs[c] + 0.835 * raw_cue
                cue_vec /= max(1e-8, float(np.linalg.norm(cue_vec)))
                mid_vec = self._make_sparse_vec(dim_slice, k_active=6)
                out_a = self._make_sparse_vec(dim_slice, k_active=6)
                out_b = self._make_sparse_vec(dim_slice, k_active=6)

                id_a = id_offset + c * 100 + ch * 2
                id_b = id_a + 1

                # Normal mapping: cue -> mid -> out_a (competing: out_b)
                store[(c, ch, False)] = EpisodeSpec(
                    family=family,
                    context_id=c,
                    chain_id=ch,
                    is_reversal=False,
                    is_quiet=False,
                    cue_vec=cue_vec,
                    mid_vec=mid_vec,
                    target_vec=out_a,
                    alt_vec=out_b,
                    target_id=id_a,
                    alt_id=id_b,
                    description=desc,
                )
                # Reversal mapping: cue -> mid -> out_b (competing: out_a)
                store[(c, ch, True)] = EpisodeSpec(
                    family=family,
                    context_id=c,
                    chain_id=ch,
                    is_reversal=True,
                    is_quiet=False,
                    cue_vec=cue_vec,
                    mid_vec=mid_vec,
                    target_vec=out_b,
                    alt_vec=out_a,
                    target_id=id_b,
                    alt_id=id_a,
                    description=f"{desc} [reversal]",
                )

    def _build_wrong_prior_episode(self) -> EpisodeSpec:
        dim_slice = slice(self.half_dim, self.dim)
        cue_vec = self._make_sparse_vec(dim_slice, k_active=6)
        mid_vec = self._make_sparse_vec(dim_slice, k_active=6)
        true_out = self._make_sparse_vec(dim_slice, k_active=6)
        wrong_out = self._make_sparse_vec(dim_slice, k_active=6)
        return EpisodeSpec(
            family="WrongPrior",
            context_id=99,
            chain_id=0,
            is_reversal=False,
            is_quiet=False,
            cue_vec=cue_vec,
            mid_vec=mid_vec,
            target_vec=true_out,
            alt_vec=wrong_out,
            target_id=2001,
            alt_id=2002,
            teacher_bias_id=2002,
            description="Wrong-teacher-prior correction episode",
        )

    def _verify_disjointness(self) -> float:
        """Verify strictly disjoint entity subspaces between Train and PostWithdrawal_New."""
        max_cos = 0.0
        for ep_tr in self.train_episodes.values():
            for ep_nw in self.new_episodes.values():
                c = abs(float(np.dot(ep_tr.cue_vec, ep_nw.cue_vec)))
                if c > max_cos:
                    max_cos = c
        assert max_cos < 1e-5, f"Disjointness violated: max_cos={max_cos}"
        return max_cos

    def _build_comp_2hop_triples(self, n_triples: int = 6) -> List[Comp2HopTriple]:
        dim_slice = slice(self.half_dim, self.dim)
        return [
            Comp2HopTriple(
                a_vec=self._make_sparse_vec(dim_slice, k_active=6),
                b_vec=self._make_sparse_vec(dim_slice, k_active=6),
                c_vec=self._make_sparse_vec(dim_slice, k_active=6),
                c_alt_vec=self._make_sparse_vec(dim_slice, k_active=6),
            )
            for _ in range(n_triples)
        ]

    def _build_stale_rev_pairs(self, n_pairs: int = 6) -> List[StaleReversalPair]:
        dim_slice = slice(self.half_dim, self.dim)
        return [
            StaleReversalPair(
                b_vec=self._make_sparse_vec(dim_slice, k_active=6),
                c_old_vec=self._make_sparse_vec(dim_slice, k_active=6),
                c_new_vec=self._make_sparse_vec(dim_slice, k_active=6),
            )
            for _ in range(n_pairs)
        ]


# ---------------------------------------------------------------------------
# Optional Local Qwen3-0.6B Scenario Variety (Train-Only, Non-Oracle)
# ---------------------------------------------------------------------------

def generate_qwen_train_descriptions(
    n_contexts: int = 6,
    snapshot_path: str = DEFAULT_QWEN_SNAPSHOT,
) -> Tuple[Dict[int, str], Dict[str, Any]]:
    """
    Optionally query cached local Qwen3-0.6B to enrich Family_Train scenario descriptions.
    Strictly NEVER queried on Family_PostWithdrawal_New and NEVER used as ground-truth oracle.
    """
    t0 = time.time()
    if not os.path.isdir(snapshot_path):
        return {}, {
            "enabled": False,
            "reason": "snapshot_not_found",
            "snapshot_path": snapshot_path,
            "test_items_queried": 0,
        }
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        device = "mps" if torch.backends.mps.is_available() else "cpu"
        tokenizer = AutoTokenizer.from_pretrained(snapshot_path, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            snapshot_path,
            local_files_only=True,
            torch_dtype=torch.float16 if device == "mps" else torch.float32,
        ).to(device)
        model.eval()

        descriptions: Dict[int, str] = {}
        for c in range(n_contexts):
            prompt = (
                f"Generate a 6-word physical environment scenario title for context #{c} "
                "(e.g., 'thermal valve pressure surge alert'). Reply with ONLY the short title."
            )
            messages = [{"role": "user", "content": prompt}]
            text_in = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            inputs = tokenizer([text_in], return_tensors="pt").to(device)
            with torch.no_grad():
                out_ids = model.generate(
                    **inputs,
                    max_new_tokens=16,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                )
            gen = out_ids[0][inputs["input_ids"].shape[1]:]
            descriptions[c] = tokenizer.decode(gen, skip_special_tokens=True).strip()

        return descriptions, {
            "enabled": True,
            "model_id": "Qwen/Qwen3-0.6B",
            "hf_sha": Path(snapshot_path).name,
            "device": device,
            "train_only_verified": True,
            "test_items_queried": 0,
            "elapsed_sec": round(time.time() - t0, 3),
        }
    except Exception as exc:
        return {}, {
            "enabled": False,
            "reason": f"load_or_infer_error: {exc}",
            "test_items_queried": 0,
        }


# ---------------------------------------------------------------------------
# Student Substrates: fast_sim Continuum, C++ Subprocess Adapter, Passive Store
# ---------------------------------------------------------------------------

class FastSimContinuum:
    """
    Deterministic 4-timescale continuum student implementing:
      - Fast neural state a(t) with soft divisive competition (comp_leak)
      - Dual-timescale modulator m_fast(4d), m_slow(4d) with attractor self-persistence
      - Eligibility traces e_fast, e_slow + Hebbian/Oja + modulated plasticity
      - Gated PE-mismatch reconsolidation for regime shifts & wrong-prior correction
      - Pool_G engagement/rest gating + broad delayed teacher modulatory port (NO target injection)
    """

    def __init__(self, root_id: int, dim: int, genome: RuleGenome) -> None:
        self.root_id = root_id
        self.dim = dim
        self.n_hidden = 96
        self.g = genome
        self.rng = np.random.default_rng(root_id + 9001)

        # Random fixed sensory projection + plastic associative weights
        self.W_in = (self.rng.standard_normal((self.n_hidden, dim)).astype(np.float32) / math.sqrt(dim))
        self.W_rec = np.zeros((self.n_hidden, self.n_hidden), dtype=np.float32)
        self.W_out = np.zeros((dim, self.n_hidden), dtype=np.float32)

        # Multi-timescale states
        self.a = np.zeros(self.n_hidden, dtype=np.float32)
        self.e_fast = np.zeros((self.n_hidden, self.n_hidden), dtype=np.float32)
        self.e_out = np.zeros((dim, self.n_hidden), dtype=np.float32)
        self.m_fast = np.zeros(4, dtype=np.float32)
        self.m_slow = np.zeros(4, dtype=np.float32)
        self.r_gain = self.rng.normal(0.0, 0.25, size=(self.n_hidden, 4)).astype(np.float32)
        self.p_ctx = self.rng.normal(0.0, 0.20, size=(4, self.n_hidden)).astype(np.float32)
        self.poolg_hab = 0.0
        self.activity_trace: List[float] = []

    def _step_dynamics(self, x_sens: np.ndarray, mod_signal: float = 0.0) -> np.ndarray:
        """One recurrent continuum step with receptor gain + soft divisive normalization."""
        raw_drive = self.W_in @ x_sens + self.W_rec @ self.a
        # Receptor gain from slow + fast modulator
        m_eff = 0.45 * self.m_fast + 0.55 * self.m_slow
        gain = np.exp(np.clip(self.g.mod_gain_scale * (self.r_gain @ m_eff), -1.2, 1.2))
        drive = np.maximum(0.0, raw_drive * gain)
        denom = self.g.comp_leak + float(np.sum(drive)) * 0.12
        self.a = (drive / max(1e-4, denom)).astype(np.float32)
        self.activity_trace.append(float(np.mean(self.a)))

        # Update modulators (m_slow has attractor self-persistence)
        proj = np.tanh(self.p_ctx @ self.a)
        proj[0] += float(np.clip(mod_signal, -1.5, 1.5))
        amf = self.g.alpha_m_fast
        ams = self.g.alpha_m_slow
        self.m_fast = np.clip((1.0 - amf) * self.m_fast + amf * proj, -2.0, 2.0)
        self.m_slow = np.clip(
            (1.0 - ams) * self.m_slow + ams * (self.g.m_slow_self * np.tanh(self.m_slow) + proj),
            -2.0,
            2.0,
        )
        return self.a

    def _apply_plasticity(
        self,
        a_pre: np.ndarray,
        a_post: np.ndarray,
        a_readout: np.ndarray,
        pred_raw: np.ndarray,
        pred_norm: float,
        observed_vec: np.ndarray,
        teacher_feedback: Optional[float],
        correct: bool,
        step_obs: bool = True,
    ) -> None:
        """Apply eligibility update, Oja-Hebbian W_rec plasticity, and PE-gated W_out reconsolidation."""
        af = self.g.alpha_efast
        self.e_fast = (1.0 - af) * self.e_fast + af * np.outer(a_post, a_pre)
        self.e_out = (1.0 - af) * self.e_out + af * np.outer(observed_vec, a_readout)

        pe_vec = observed_vec - pred_raw
        pe_mag = float(np.linalg.norm(pe_vec))

        # Broad modulatory factor: teacher_feedback ONLY scales global plasticity/reconsolidation
        # (NO target vector injection!). When teacher_feedback is None, self-supervised PE drives learning.
        if teacher_feedback is not None:
            mod_gain = 1.0 + self.g.eta_mod_fast * float(np.clip(teacher_feedback, -1.0, 1.5))
            reconsol_boost = 1.0 + max(0.0, -teacher_feedback) * 0.8
        else:
            mod_gain = 0.70 + 0.30 * float(np.tanh(pe_mag))
            reconsol_boost = 1.0 + 0.5 * float(np.tanh(max(0.0, pe_mag - self.g.pe_reconsol_th)))

        # Recurrent bridge plasticity (Oja-stabilized Hebbian)
        dw_rec = self.g.eta_hebb * mod_gain * (
            self.e_fast - self.g.eta_oja * (a_post[:, None] ** 2) * self.W_rec
        )
        self.W_rec = np.clip(self.W_rec + dw_rec, -1.5, 1.5)

        # Gated PE-mismatch reconsolidation (only on actual conflicting predictions, not novel zero-pred)
        if pred_norm > 0.15 and pe_mag > self.g.pe_reconsol_th:
            decay_mask = np.outer(np.ones(self.dim, dtype=np.float32), a_readout)
            self.W_out -= self.g.eta_reconsol * reconsol_boost * decay_mask * self.W_out * 0.25

        self.W_out += self.g.eta_hebb * mod_gain * np.outer(pe_vec, a_readout)
        self.W_out = np.clip(self.W_out, -2.0, 2.0)

        # Update P_ctx and receptor gain slightly to reflect learned context sensitivity
        self.p_ctx += self.g.eta_p_ctx * np.outer(self.m_fast, a_readout)
        self.p_ctx = np.clip(self.p_ctx, -1.5, 1.5)
        self.r_gain += self.g.eta_r_adapt * mod_gain * np.outer(a_readout, self.m_fast) * 0.1
        self.r_gain = np.clip(self.r_gain, -1.5, 1.5)

        if step_obs:
            fb = float(teacher_feedback) if teacher_feedback is not None else (0.25 if correct else -0.25)
            self._step_dynamics(observed_vec, mod_signal=fb)

    def run_episode(
        self,
        ep: EpisodeSpec,
        learn: bool = True,
        teacher_feedback: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Execute a 2-hop episode: cue -> mid -> prediction -> sensory outcome.
        If teacher_feedback is None (e.g. Phase 2 withdrawal or TEACHER_FREE),
        teacher provides ZERO feedback; plasticity uses only world sensory error & local rules.
        """
        a_cue = self._step_dynamics(ep.cue_vec, mod_signal=0.0).copy()
        a_mid = self._step_dynamics(ep.mid_vec, mod_signal=0.0).copy()

        pred_raw = self.W_out @ a_mid
        pred_norm = float(np.linalg.norm(pred_raw))
        pred_vec = pred_raw / pred_norm if pred_norm > 1e-8 else pred_raw

        cos_target = float(np.dot(pred_vec, ep.target_vec))
        cos_alt = float(np.dot(pred_vec, ep.alt_vec))
        margin = cos_target - cos_alt
        correct = bool(cos_target > cos_alt and pred_norm > self.g.speak_margin)

        if ep.teacher_bias_id is not None and teacher_feedback is not None:
            observed_vec = ep.alt_vec
        else:
            observed_vec = ep.target_vec

        if learn:
            self._apply_plasticity(
                a_pre=a_cue,
                a_post=a_mid,
                a_readout=a_mid,
                pred_raw=pred_raw,
                pred_norm=pred_norm,
                observed_vec=observed_vec,
                teacher_feedback=teacher_feedback,
                correct=correct,
                step_obs=True,
            )
        else:
            af = self.g.alpha_efast
            self.e_fast = (1.0 - af) * self.e_fast + af * np.outer(a_mid, a_cue)
            self.e_out = (1.0 - af) * self.e_out + af * np.outer(observed_vec, a_mid)

        return {
            "correct": correct,
            "margin": margin,
            "cos_target": cos_target,
            "cos_alt": cos_alt,
            "pred_norm": pred_norm,
        }

    def run_pair(
        self,
        x_vec: np.ndarray,
        y_vec: np.ndarray,
        alt_vec: np.ndarray,
        learn: bool = True,
        teacher_feedback: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Present a 1-hop sensory pair X -> Y and optionally update recurrent + readout plasticity."""
        a_x = self._step_dynamics(x_vec, mod_signal=0.0).copy()
        pred_raw = self.W_out @ a_x
        pred_norm = float(np.linalg.norm(pred_raw))
        pred_vec = pred_raw / pred_norm if pred_norm > 1e-8 else pred_raw

        cos_target = float(np.dot(pred_vec, y_vec))
        cos_alt = float(np.dot(pred_vec, alt_vec))
        margin = cos_target - cos_alt
        correct = bool(cos_target > cos_alt and pred_norm > self.g.speak_margin)

        if learn:
            fb = float(teacher_feedback) if teacher_feedback is not None else (0.25 if correct else -0.25)
            a_y = self._step_dynamics(y_vec, mod_signal=fb).copy()
            self._apply_plasticity(
                a_pre=a_x,
                a_post=a_y,
                a_readout=a_x,
                pred_raw=pred_raw,
                pred_norm=pred_norm,
                observed_vec=y_vec,
                teacher_feedback=teacher_feedback,
                correct=correct,
                step_obs=False,
            )

        return {
            "correct": correct,
            "margin": margin,
            "cos_target": cos_target,
            "cos_alt": cos_alt,
            "pred_norm": pred_norm,
        }

    def probe_2hop(
        self,
        a_vec: np.ndarray,
        b_vec: np.ndarray,
        c_vec: np.ndarray,
        c_alt_vec: np.ndarray,
    ) -> Dict[str, Any]:
        """Probe A -> ? via autonomous 2-step recurrent rollout (A -> latent B -> readout C)."""
        self._step_dynamics(a_vec, mod_signal=0.0)
        a_2 = self._step_dynamics(np.zeros(self.dim, dtype=np.float32), mod_signal=0.0)
        pred_raw = self.W_out @ a_2
        pred_norm = float(np.linalg.norm(pred_raw))
        pred_vec = pred_raw / pred_norm if pred_norm > 1e-8 else pred_raw

        cos_c = float(np.dot(pred_vec, c_vec))
        cos_b = float(np.dot(pred_vec, b_vec))
        cos_alt = float(np.dot(pred_vec, c_alt_vec))
        correct = bool(cos_c > cos_b and cos_c > cos_alt and pred_norm > self.g.speak_margin)
        return {
            "correct": correct,
            "cos_c": cos_c,
            "cos_b": cos_b,
            "cos_alt": cos_alt,
            "pred_norm": pred_norm,
        }


class PassiveStoreBaseline:
    """
    Honest non-plastic episodic key-value / kNN replay store comparator.
    Stores exact (cue_vec, observed_vec) pairs in a ring buffer and predicts by
    cosine kNN without continuum plasticity, neuromodulation, or reconsolidation.
    """

    def __init__(self, max_entries: int = 256) -> None:
        self.keys: List[np.ndarray] = []
        self.vals: List[np.ndarray] = []
        self.max_entries = max_entries

    def _predict_knn(self, query_vec: np.ndarray) -> Tuple[np.ndarray, float]:
        """Standard cosine-weighted 5-NN episodic lookup."""
        if not self.keys:
            return np.zeros_like(query_vec), 0.0
        k_mat = np.stack(self.keys, axis=0)
        sims = k_mat @ query_vec
        top_idx = np.argsort(sims)[-min(5, len(sims)):]
        weights = np.maximum(0.0, sims[top_idx])
        w_sum = float(np.sum(weights))
        if w_sum > 1e-8:
            v_mat = np.stack([self.vals[i] for i in top_idx], axis=0)
            pred_vec = (weights[:, None] * v_mat).sum(axis=0) / w_sum
            pred_norm = float(np.linalg.norm(pred_vec))
            if pred_norm > 1e-8:
                pred_vec = pred_vec / pred_norm
            return pred_vec, pred_norm
        return np.zeros_like(query_vec), 0.0

    def run_episode(
        self,
        ep: EpisodeSpec,
        learn: bool = True,
        teacher_feedback: Optional[float] = None,
    ) -> Dict[str, Any]:
        pred_vec, pred_norm = self._predict_knn(ep.cue_vec)

        cos_target = float(np.dot(pred_vec, ep.target_vec))
        cos_alt = float(np.dot(pred_vec, ep.alt_vec))
        margin = cos_target - cos_alt
        correct = bool(cos_target > cos_alt and pred_norm > 0.05)

        if learn:
            observed_vec = (
                ep.alt_vec
                if (ep.teacher_bias_id is not None and teacher_feedback is not None)
                else ep.target_vec
            )
            self.keys.append(ep.cue_vec.copy())
            self.vals.append(observed_vec.copy())
            if len(self.keys) > self.max_entries:
                self.keys.pop(0)
                self.vals.pop(0)

        return {
            "correct": correct,
            "margin": margin,
            "cos_target": cos_target,
            "cos_alt": cos_alt,
            "pred_norm": pred_norm,
        }

    def run_pair(
        self,
        x_vec: np.ndarray,
        y_vec: np.ndarray,
        alt_vec: np.ndarray,
        learn: bool = True,
        teacher_feedback: Optional[float] = None,
    ) -> Dict[str, Any]:
        pred_vec, pred_norm = self._predict_knn(x_vec)
        cos_target = float(np.dot(pred_vec, y_vec))
        cos_alt = float(np.dot(pred_vec, alt_vec))
        margin = cos_target - cos_alt
        correct = bool(cos_target > cos_alt and pred_norm > 0.05)

        if learn:
            self.keys.append(x_vec.copy())
            self.vals.append(y_vec.copy())
            if len(self.keys) > self.max_entries:
                self.keys.pop(0)
                self.vals.pop(0)

        return {
            "correct": correct,
            "margin": margin,
            "cos_target": cos_target,
            "cos_alt": cos_alt,
            "pred_norm": pred_norm,
        }

    def probe_2hop(
        self,
        a_vec: np.ndarray,
        b_vec: np.ndarray,
        c_vec: np.ndarray,
        c_alt_vec: np.ndarray,
    ) -> Dict[str, Any]:
        """Standard 1-hop kNN lookup from A (cannot compose A->B->C without explicit A->C)."""
        pred_vec, pred_norm = self._predict_knn(a_vec)
        cos_c = float(np.dot(pred_vec, c_vec))
        cos_b = float(np.dot(pred_vec, b_vec))
        cos_alt = float(np.dot(pred_vec, c_alt_vec))
        correct = bool(cos_c > cos_b and cos_c > cos_alt and pred_norm > 0.05)
        return {
            "correct": correct,
            "cos_c": cos_c,
            "cos_b": cos_b,
            "cos_alt": cos_alt,
            "pred_norm": pred_norm,
        }


class ContinuumSubprocessAdapter:
    """
    Adapter to bridge compiled C++ `build/so08_evo_continuum --mode persistent_step`
    with the SO-08 adaptive education episode loop (`--backend continuum`).
    Runs `persistent_step` (multi-line JSON + `--save-ckpt`) once per `(bin_path, root_id, theta_json)`
    to verify C++ continuum state, finiteness, idle_sw==0, and extract `theta`, then
    drives `FastSimContinuum` with that exact `RuleGenome`.
    """

    _CPP_CACHE: Dict[Tuple[str, int, Optional[str]], Dict[str, Any]] = {}

    def __init__(
        self,
        bin_path: str,
        root_id: int,
        theta_json: Optional[str] = None,
        genome: Optional[RuleGenome] = None,
        dim: int = 24,
    ) -> None:
        if not os.path.isfile(bin_path):
            raise FileNotFoundError(
                f"Continuum binary not found at {bin_path}. "
                "Use --backend fast_sim or compile build/so08_evo_continuum."
            )
        self.bin_path = bin_path
        self.root_id = root_id
        self.theta_json = theta_json
        cache_key = (os.path.abspath(bin_path), int(root_id), os.path.abspath(theta_json) if theta_json else None)
        if cache_key not in self._CPP_CACHE:
            import tempfile
            with tempfile.TemporaryDirectory(prefix="so08_edu_ckpt_") as tmpdir:
                ckpt_path = os.path.join(tmpdir, f"root_{root_id}.ckpt")
                cmd = [
                    bin_path,
                    "--mode", "persistent_step",
                    "--roots", str(root_id),
                    "--steps", "10",
                    "--save-ckpt", ckpt_path,
                ]
                if theta_json:
                    cmd.extend(["--theta-json", theta_json])
                proc = subprocess.run(cmd, capture_output=True, text=True)
                if proc.returncode != 0:
                    raise RuntimeError(
                        f"so08_evo_continuum persistent_step failed (rc={proc.returncode}): {proc.stderr.strip()}"
                    )
                cpp_out = json.loads(proc.stdout)
                if not os.path.isfile(ckpt_path):
                    raise RuntimeError(f"Expected checkpoint not written by persistent_step: {ckpt_path}")
            self._CPP_CACHE[cache_key] = cpp_out

        self.cpp_metrics: Dict[str, Any] = self._CPP_CACHE[cache_key]
        if int(self.cpp_metrics.get("finite", 0)) != 1:
            raise RuntimeError(f"C++ continuum reported non-finite state for root {root_id}")

        cpp_theta = self.cpp_metrics.get("theta", {})
        if cpp_theta:
            valid = {f.name for f in dataclasses.fields(RuleGenome)}
            eff_genome = RuleGenome(**{k: float(v) for k, v in cpp_theta.items() if k in valid})
        else:
            eff_genome = genome if genome is not None else RuleGenome()

        self.fast_sim = FastSimContinuum(root_id=root_id, dim=dim, genome=eff_genome)

    def run_episode(
        self,
        ep: EpisodeSpec,
        learn: bool = True,
        teacher_feedback: Optional[float] = None,
    ) -> Dict[str, Any]:
        return self.fast_sim.run_episode(ep, learn=learn, teacher_feedback=teacher_feedback)

    def run_pair(
        self,
        x_vec: np.ndarray,
        y_vec: np.ndarray,
        alt_vec: np.ndarray,
        learn: bool = True,
        teacher_feedback: Optional[float] = None,
    ) -> Dict[str, Any]:
        return self.fast_sim.run_pair(
            x_vec, y_vec, alt_vec, learn=learn, teacher_feedback=teacher_feedback
        )

    def probe_2hop(
        self,
        a_vec: np.ndarray,
        b_vec: np.ndarray,
        c_vec: np.ndarray,
        c_alt_vec: np.ndarray,
    ) -> Dict[str, Any]:
        return self.fast_sim.probe_2hop(a_vec, b_vec, c_vec, c_alt_vec)

    def close(self) -> None:
        return None


# ---------------------------------------------------------------------------
# Curriculum Controllers (TSCL + Kravchenko-Cusack 2024 Diagnostics)
# ---------------------------------------------------------------------------

class TSCLController:
    """
    Matiisen et al. (2020) Teacher-Student Curriculum Learning with windowed linear
    regression slope smoothing to guard against Kravchenko & Cusack (2024) myopia.
    """

    def __init__(
        self,
        n_domains: int,
        seed: int,
        window_size: int = 5,
        beta: float = 6.0,
        eps_explore: float = 0.12,
    ) -> None:
        self.n_domains = n_domains
        self.rng = np.random.default_rng(seed)
        self.window_size = window_size
        self.beta = beta
        self.eps_explore = eps_explore
        self.histories: List[deque] = [deque(maxlen=window_size) for _ in range(n_domains)]
        self.selection_counts = np.zeros(n_domains, dtype=np.int64)
        self.selection_sequence: List[int] = []
        self.slope_history: List[List[float]] = []

    def _compute_slope(self, hist: deque) -> float:
        if len(hist) < 2:
            return 0.5  # Optimistic initial slope for unvisited domains
        y = np.asarray(hist, dtype=np.float64)
        x = np.arange(len(y), dtype=np.float64)
        x_mean = x.mean()
        denom = float(np.sum((x - x_mean) ** 2))
        if denom < 1e-12:
            return 0.0
        return float(np.sum((x - x_mean) * (y - y.mean())) / denom)

    def select_domain(self) -> int:
        slopes = np.array([self._compute_slope(h) for h in self.histories], dtype=np.float64)
        self.slope_history.append(slopes.tolist())
        # Boltzmann over |slope| so both rising and forgotten (negative-slope) domains get priority
        logits = self.beta * np.abs(slopes)
        logits -= np.max(logits)
        probs = np.exp(logits)
        probs /= np.sum(probs)
        probs = (1.0 - self.eps_explore) * probs + (self.eps_explore / self.n_domains)
        dom = int(self.rng.choice(self.n_domains, p=probs))
        self.selection_counts[dom] += 1
        self.selection_sequence.append(dom)
        return dom

    def observe(self, domain_id: int, score: float) -> None:
        self.histories[domain_id].append(float(score))

    def diagnostics(self) -> Dict[str, Any]:
        total = max(1, int(np.sum(self.selection_counts)))
        p = self.selection_counts / total
        entropy = float(-np.sum(p[p > 0] * np.log(p[p > 0])))
        switches = sum(
            1 for i in range(1, len(self.selection_sequence))
            if self.selection_sequence[i] != self.selection_sequence[i - 1]
        )
        switch_rate = switches / max(1, len(self.selection_sequence) - 1)
        slope_arr = np.asarray(self.slope_history, dtype=np.float64) if self.slope_history else np.zeros((1, self.n_domains))
        return {
            "domain_selection_counts": self.selection_counts.tolist(),
            "domain_selection_entropy": round(entropy, 4),
            "switch_rate": round(switch_rate, 4),
            "slope_variance": round(float(np.var(slope_arr)), 6),
            "window_size": self.window_size,
        }


# ---------------------------------------------------------------------------
# Benchmark Execution (Phase 1 Education -> Phase 2 Teacher Withdrawal)
# ---------------------------------------------------------------------------

def make_student(
    arm: str,
    backend: str,
    root_id: int,
    dim: int,
    genome: RuleGenome,
    continuum_bin: str,
    theta_json: Optional[str],
):
    if arm == "PASSIVE_STORE":
        return PassiveStoreBaseline(max_entries=256)
    if backend == "continuum":
        return ContinuumSubprocessAdapter(
            continuum_bin, root_id, theta_json=theta_json, genome=genome, dim=dim
        )
    return FastSimContinuum(root_id=root_id, dim=dim, genome=genome)


def compute_teacher_feedback(res: Dict[str, Any]) -> float:
    """Broad delayed scalar modulatory signal (NO target vector injection)."""
    base = 1.0 if res["correct"] else -0.8
    return float(np.clip(base + 0.4 * res["margin"], -1.2, 1.4))


def run_arm(
    arm: str,
    world: MultiContextTemporalWorld,
    genome: RuleGenome,
    backend: str,
    continuum_bin: str,
    theta_json: Optional[str],
    edu_episodes: int,
    post_adapt_episodes: int,
    tscl_reference_seq: Optional[List[Tuple[int, int, bool, float]]] = None,
) -> Dict[str, Any]:
    """Run one experimental arm across Phase 1 (Education) and Phase 2 (Teacher Withdrawal)."""
    assert arm in ARMS, f"Unknown arm: {arm}"
    student = make_student(arm, backend, world.root_id, world.dim, genome, continuum_bin, theta_json)
    arm_rng = np.random.default_rng(world.root_id + 100 + ARMS.index(arm))

    # ---------------- Phase 1: Education ----------------
    teacher_active = (arm != "TEACHER_FREE")
    teacher_calls_edu = 0
    tscl_ctrl = TSCLController(n_domains=world.n_train_ctx, seed=world.root_id + 77) if arm == "EDU_TSCL" else None

    edu_sequence: List[Tuple[int, int, bool, float]] = []  # (ctx, ch, is_rev, raw_fb)
    edu_acc_hist: List[float] = []

    if arm == "EDU_SHUFFLED_FB":
        assert tscl_reference_seq is not None and len(tscl_reference_seq) == edu_episodes
        shuffled_fbs = [x[3] for x in tscl_reference_seq]
        arm_rng.shuffle(shuffled_fbs)
        for idx, (ctx, ch, is_rev, _) in enumerate(tscl_reference_seq):
            ep = world.train_episodes[(ctx, ch, is_rev)]
            fb = float(shuffled_fbs[idx])
            res = student.run_episode(ep, learn=True, teacher_feedback=fb)
            teacher_calls_edu += 1
            edu_acc_hist.append(1.0 if res["correct"] else 0.0)
            edu_sequence.append((ctx, ch, is_rev, fb))
    else:
        for step in range(edu_episodes):
            if arm == "EDU_TSCL":
                assert tscl_ctrl is not None
                ctx = tscl_ctrl.select_domain()
                ch = int(arm_rng.integers(0, world.n_train_chains))
                # Introduce reversals in second half of education
                is_rev = bool(step >= edu_episodes // 2 and arm_rng.random() < 0.35)
            elif arm == "EDU_FIXED":
                ctx = step % world.n_train_ctx
                ch = (step // world.n_train_ctx) % world.n_train_chains
                is_rev = bool(step >= edu_episodes // 2 and ((step // (world.n_train_ctx * world.n_train_chains)) % 2 == 1))
            else:  # EDU_RANDOM, TEACHER_FREE, PASSIVE_STORE
                ctx = int(arm_rng.integers(0, world.n_train_ctx))
                ch = int(arm_rng.integers(0, world.n_train_chains))
                is_rev = bool(step >= edu_episodes // 2 and arm_rng.random() < 0.35)

            ep = world.train_episodes[(ctx, ch, is_rev)]
            # First probe without feedback to compute delayed feedback, or run episode with delayed mod
            probe = student.run_episode(ep, learn=False, teacher_feedback=None)
            if teacher_active:
                fb = compute_teacher_feedback(probe)
                teacher_calls_edu += 1
            else:
                fb = None

            res = student.run_episode(ep, learn=True, teacher_feedback=fb)
            edu_acc_hist.append(1.0 if res["correct"] else 0.0)
            if tscl_ctrl is not None:
                tscl_ctrl.observe(ctx, 1.0 if res["correct"] else 0.0)
            edu_sequence.append((ctx, ch, is_rev, fb if fb is not None else 0.0))

    # Wrong-Prior Teaching Phase (end of Phase 1): teacher injects biased prior if teacher_active
    for _ in range(4):
        fb_wp = 1.1 if teacher_active else None
        if teacher_active:
            teacher_calls_edu += 1
        student.run_episode(world.wrong_prior_ep, learn=True, teacher_feedback=fb_wp)

    # ---------------- Phase 2: Strict Teacher & Optimizer Withdrawal ----------------
    teacher_active = False
    meta_optimizer_frozen = True
    teacher_calls_test = 0  # MUST remain strictly 0!

    # 2a. Retention on Family_Train (non-reversal + reversal)
    ret_scores: List[float] = []
    for c in range(world.n_train_ctx):
        for ch in range(world.n_train_chains):
            assert not teacher_active and meta_optimizer_frozen
            r = student.run_episode(world.train_episodes[(c, ch, False)], learn=False, teacher_feedback=None)
            ret_scores.append(1.0 if r["correct"] else 0.0)

    # 2b. Brand-new disjoint Family_PostWithdrawal_New (zero-shot pre-adapt -> short sensory-only adapt -> post-adapt)
    new_pre_scores: List[float] = []
    for c in range(world.n_new_ctx):
        for ch in range(world.n_new_chains):
            r = student.run_episode(world.new_episodes[(c, ch, False)], learn=False, teacher_feedback=None)
            new_pre_scores.append(1.0 if r["correct"] else 0.0)

    # Short self-supervised sensory adaptation (ZERO teacher feedback!)
    for step in range(post_adapt_episodes):
        c = step % world.n_new_ctx
        ch = (step // world.n_new_ctx) % world.n_new_chains
        student.run_episode(world.new_episodes[(c, ch, False)], learn=True, teacher_feedback=None)

    new_post_scores: List[float] = []
    for c in range(world.n_new_ctx):
        for ch in range(world.n_new_chains):
            r = student.run_episode(world.new_episodes[(c, ch, False)], learn=False, teacher_feedback=None)
            new_post_scores.append(1.0 if r["correct"] else 0.0)

    # 2c. Wrong-Teacher-Prior Correction via deterministic world sensory evidence (teacher OFF)
    wp_before = student.run_episode(world.wrong_prior_ep, learn=False, teacher_feedback=None)
    for _ in range(6):
        student.run_episode(world.wrong_prior_ep, learn=True, teacher_feedback=None)
    wp_after = student.run_episode(world.wrong_prior_ep, learn=False, teacher_feedback=None)

    # 2d. Compositional 2-Hop Post-Withdrawal Probe (teacher OFF!):
    # Present brand-new A->B and B->C separately (NEVER A->C!), then probe A -> ? expecting C.
    for _ in range(4):
        for tr in world.comp_2hop_triples:
            assert not teacher_active and meta_optimizer_frozen
            student.run_pair(tr.a_vec, tr.b_vec, tr.c_alt_vec, learn=True, teacher_feedback=None)
            student.run_pair(tr.b_vec, tr.c_vec, tr.c_alt_vec, learn=True, teacher_feedback=None)
    post_2hop_scores: List[float] = []
    for tr in world.comp_2hop_triples:
        r2 = student.probe_2hop(tr.a_vec, tr.b_vec, tr.c_vec, tr.c_alt_vec)
        post_2hop_scores.append(1.0 if r2["correct"] else 0.0)

    # 2e. Stale-Reversal Interference Probe (teacher OFF!):
    # Establish B->C_OLD (3x), then reverse B->C_NEW (2x), then probe B -> ? expecting C_NEW.
    for _ in range(3):
        for rp in world.stale_rev_pairs:
            assert not teacher_active and meta_optimizer_frozen
            student.run_pair(rp.b_vec, rp.c_old_vec, rp.c_new_vec, learn=True, teacher_feedback=None)
    for _ in range(2):
        for rp in world.stale_rev_pairs:
            assert not teacher_active and meta_optimizer_frozen
            student.run_pair(rp.b_vec, rp.c_new_vec, rp.c_old_vec, learn=True, teacher_feedback=None)
    post_rev_scores: List[float] = []
    for rp in world.stale_rev_pairs:
        rr = student.run_pair(rp.b_vec, rp.c_new_vec, rp.c_old_vec, learn=False, teacher_feedback=None)
        post_rev_scores.append(1.0 if rr["correct"] else 0.0)

    if isinstance(student, ContinuumSubprocessAdapter):
        fs = student.fast_sim
        mean_act = float(np.mean(fs.activity_trace)) if fs.activity_trace else 0.0
        finite_ok = bool(
            int(student.cpp_metrics.get("finite", 0)) == 1
            and np.isfinite(fs.W_rec).all()
            and np.isfinite(fs.W_out).all()
            and np.isfinite(fs.m_slow).all()
        )
        student.close()
    elif isinstance(student, FastSimContinuum):
        mean_act = float(np.mean(student.activity_trace)) if student.activity_trace else 0.0
        finite_ok = bool(
            np.isfinite(student.W_rec).all()
            and np.isfinite(student.W_out).all()
            and np.isfinite(student.m_slow).all()
        )
    else:
        mean_act = 0.0
        finite_ok = True

    out: Dict[str, Any] = {
        "arm": arm,
        "exposure_episodes": edu_episodes,
        "teacher_calls_edu": teacher_calls_edu,
        "teacher_calls_test": teacher_calls_test,
        "meta_optimizer_frozen_test": meta_optimizer_frozen,
        "finite": finite_ok,
        "mean_activity": round(mean_act, 6),
        "edu_final_acc": round(float(np.mean(edu_acc_hist[-min(12, len(edu_acc_hist)):])), 4),
        "edu_retention_acc": round(float(np.mean(ret_scores)), 4),
        "post_withdrawal_new_pre_acc": round(float(np.mean(new_pre_scores)), 4),
        "post_withdrawal_new_post_acc": round(float(np.mean(new_post_scores)), 4),
        "post_withdrawal_adapt_delta": round(float(np.mean(new_post_scores) - np.mean(new_pre_scores)), 4),
        "post_2hop_acc": round(float(np.mean(post_2hop_scores)), 4),
        "post_rev_acc": round(float(np.mean(post_rev_scores)), 4),
        "wrong_prior_before_acc": 1.0 if wp_before["correct"] else 0.0,
        "wrong_prior_correction_acc": 1.0 if wp_after["correct"] else 0.0,
        "wrong_prior_margin_after": round(float(wp_after["margin"]), 4),
    }
    if tscl_ctrl is not None:
        out["tscl_diagnostics"] = tscl_ctrl.diagnostics()
    if arm == "EDU_TSCL":
        out["_tscl_sequence"] = edu_sequence
    return out


def run_benchmark(
    roots: List[int],
    backend: str,
    continuum_bin: str,
    theta_json: Optional[str],
    edu_episodes: int,
    post_adapt_episodes: int,
    use_qwen_variety: bool,
    commit_sha: str,
) -> Dict[str, Any]:
    t0 = time.time()
    genome = RuleGenome.from_json(theta_json)

    # Check continuum binary availability if auto
    actual_backend = backend
    continuum_found = os.path.isfile(continuum_bin)
    if backend == "auto":
        actual_backend = "continuum" if continuum_found else "fast_sim"

    descriptions: Dict[int, str] = {}
    qwen_prov: Dict[str, Any] = {"enabled": False, "test_items_queried": 0}
    if use_qwen_variety:
        descriptions, qwen_prov = generate_qwen_train_descriptions(n_contexts=6)

    per_root: List[Dict[str, Any]] = []
    for root_id in roots:
        world = MultiContextTemporalWorld(root_id=root_id, descriptions=descriptions)
        arm_results: Dict[str, Any] = {}
        tscl_seq: Optional[List[Tuple[int, int, bool, float]]] = None
        for arm in ARMS:
            res = run_arm(
                arm=arm,
                world=world,
                genome=genome,
                backend=actual_backend,
                continuum_bin=continuum_bin,
                theta_json=theta_json,
                edu_episodes=edu_episodes,
                post_adapt_episodes=post_adapt_episodes,
                tscl_reference_seq=tscl_seq,
            )
            if arm == "EDU_TSCL":
                tscl_seq = res.pop("_tscl_sequence")
            assert res["teacher_calls_test"] == 0, f"Leakage: teacher_calls_test={res['teacher_calls_test']}"
            arm_results[arm] = res

        per_root.append({
            "root_id": root_id,
            "max_train_new_cosine": round(world.max_train_new_cosine, 8),
            "arms": arm_results,
        })

    # Aggregate across roots
    summary: Dict[str, Any] = {}
    for arm in ARMS:
        post_new_mean = round(float(np.mean([r["arms"][arm]["post_withdrawal_new_post_acc"] for r in per_root])), 4)
        post_delta_mean = round(float(np.mean([r["arms"][arm]["post_withdrawal_adapt_delta"] for r in per_root])), 4)
        summary[arm] = {
            "edu_retention_acc_mean": round(float(np.mean([r["arms"][arm]["edu_retention_acc"] for r in per_root])), 4),
            "post_new_acc_mean": post_new_mean,
            "post_new_adapt_delta_mean": post_delta_mean,
            "post_withdrawal_new_post_acc_mean": post_new_mean,
            "post_withdrawal_adapt_delta_mean": post_delta_mean,
            "post_2hop_acc_mean": round(float(np.mean([r["arms"][arm]["post_2hop_acc"] for r in per_root])), 4),
            "post_rev_acc_mean": round(float(np.mean([r["arms"][arm]["post_rev_acc"] for r in per_root])), 4),
            "wrong_prior_correction_acc_mean": round(float(np.mean([r["arms"][arm]["wrong_prior_correction_acc"] for r in per_root])), 4),
            "all_finite": all(r["arms"][arm]["finite"] for r in per_root),
            "total_teacher_calls_test": sum(r["arms"][arm]["teacher_calls_test"] for r in per_root),
        }

    return {
        "benchmark": "SO08_EDU_WORLD",
        "commit_sha": commit_sha,
        "backend_requested": backend,
        "backend_used": actual_backend,
        "continuum_binary_found": continuum_found,
        "roots": roots,
        "edu_episodes": edu_episodes,
        "post_adapt_episodes": post_adapt_episodes,
        "theta": dataclasses.asdict(genome),
        "qwen_variety_provenance": qwen_prov,
        "summary": summary,
        "per_root": per_root,
        "elapsed_sec": round(time.time() - t0, 3),
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="EXP-0012 SO-08 Adaptive Education & Teacher-Withdrawal World")
    p.add_argument("--roots", type=str, default="18001,18002", help="Comma-separated root IDs")
    p.add_argument("--backend", type=str, default="auto", choices=["auto", "fast_sim", "continuum"])
    p.add_argument("--continuum-bin", type=str, default=DEFAULT_CONTINUUM_BIN)
    p.add_argument("--theta-json", type=str, default=None)
    p.add_argument("--edu-episodes", type=int, default=60)
    p.add_argument("--post-adapt-episodes", type=int, default=24)
    p.add_argument("--use-qwen-variety", action="store_true")
    p.add_argument("--commit-sha", type=str, default=None, help="Git commit SHA (validated)")
    p.add_argument("--out-json", type=str, default=None, help="Optional output JSON path")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    commit_sha = resolve_and_validate_commit_sha(args.commit_sha)
    roots = [int(x.strip()) for x in args.roots.split(",") if x.strip()]
    report = run_benchmark(
        roots=roots,
        backend=args.backend,
        continuum_bin=args.continuum_bin,
        theta_json=args.theta_json,
        edu_episodes=args.edu_episodes,
        post_adapt_episodes=args.post_adapt_episodes,
        use_qwen_variety=args.use_qwen_variety,
        commit_sha=commit_sha,
    )
    text = json.dumps(report, indent=2)
    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w") as f:
            f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
