#!/usr/bin/env python3
"""
SO-17 Track 1B — Phase-1 Discovery Diagnostic:
Replaceable Linguistic Expression Organ & Causal Attribution Bench (x299 Dual-GPU).

Runs concurrently on x299:
  - cuda:0 (RTX 3080 Ti 12 GiB): Qwen/Qwen3-4B (bf16, local_files_only=True)
  - cuda:1 (RTX 3060 12 GiB):    HuggingFaceTB/SmolLM2-1.7B-Instruct (bf16, local_files_only=True)

Protocol & Attribution Controls (Discovery seeds 226101..226104 ONLY):
  1. Strict compositional holdout: 4x4x3 = 48 (content x modulation x history) triples split
     24/24 by parity into CAL (anchor calibration) vs HELDOUT_COMBO (zero seen triples).
  2. Lightweight fp32 LinearPrefixBridge (k_task=6 shared framing + k_sig=12 rank-16 linear
     map R^32 -> R^{12 x d_LLM}), trained ONLY on CAL anchors with zero test-time leakage.
  3. Cross-organ replacement independence: identical native z_comm packets decoded
     by two distinct frozen LLM families (Qwen3-4B and SmolLM2-1.7B-Instruct).
  4. Honest baselines & decisive controls:
     - SIMPLE_TRANSPARENT_READOUT: Ridge linear readout directly on z_comm + CAL manifold gate.
     - WHOLE_STATE_OBSERVER_LLM: Frozen LLM conditioned on passive numeric telemetry.
     - SHAM_AND_SILENCE_HALLUCINATION_CONTROL: Zero/silence, exact L2-norm-matched Gaussian
       noise, and coordinate-shuffled latents — evaluated BOTH raw (RAW_BRIDGE, exposing
       native LLM hallucination rate) and with a CAL-only unsupervised subspace+norm gate
       (CALIBRATED_ORGAN).
     - CONTENT_SWAP_ATTRIBUTION: Byte-identical prompt prefix with z_comm(A) <- z_comm(B).
"""

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

CONTENT_VALS = ["novel_pattern", "repeated_pattern", "conflict_pattern", "calm_drift"]
MOD_VALS = ["high_interest", "overload", "uncertain", "settled"]
HIST_VALS = ["fresh_exposure", "dormant_revival", "habituated"]

CONTENT_PHRASES = {
    "novel_pattern": "novel unfamiliar pattern",
    "repeated_pattern": "recurring known pattern",
    "conflict_pattern": "conflicting mismatched pattern",
    "calm_drift": "calm ambient drift",
}
MOD_PHRASES = {
    "high_interest": "strong investigative curiosity",
    "overload": "cognitive overload and fatigue",
    "uncertain": "high uncertainty and caution",
    "settled": "settled steady composure",
}
HIST_PHRASES = {
    "fresh_exposure": "on a first encounter",
    "dormant_revival": "recalled after silent pause",
    "habituated": "under habituated adaptation",
}

PARSE_KEYWORDS = {
    "content": {
        "novel_pattern": ["novel", "unfamiliar", "unexpected", "new pattern", "new structure"],
        "repeated_pattern": ["recurring", "reappearing", "repeated", "known pattern", "known signal"],
        "conflict_pattern": ["conflict", "mismatch", "contradict", "divergent", "dissonance"],
        "calm_drift": ["calm ambient", "ambient drift", "baseline drift", "background drift", "low-salience"],
    },
    "modulation": {
        "high_interest": ["curiosity", "investigative", "exploratory", "high interest", "fascination"],
        "overload": ["overload", "fatigue", "fatigued", "saturated", "excessive load"],
        "uncertain": ["uncertain", "uncertainty", "caution", "hesitant", "low confidence"],
        "settled": ["settled", "composure", "stabilized", "equilibrium", "steady balance"],
    },
    "history": {
        "fresh_exposure": ["first encounter", "no prior", "initial exposure", "first time", "beginner"],
        "dormant_revival": ["silent pause", "dormant", "resurfaced", "quiet interval", "recalled", "recalling"],
        "habituated": ["habituat", "adapted", "adaptation", "recent repetition"],
    },
}

UNGROUNDED_FORBIDDEN = [
    "cat", "dinner", "weather", "autumn", "breeze", "commit", "python",
    "authorities", "watched", "catcher", "sidney", "investment", "equity",
    "sorry", "helpful ai",
]

NEUTRAL_USER_QUERY = "Signal: <<SIG>> Express concisely."


def set_all_seeds(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_hf_revision(model_id: str) -> str:
    hf_home = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
    snap_dir = os.path.join(hf_home, "hub", "models--" + model_id.replace("/", "--"), "snapshots")
    if os.path.isdir(snap_dir):
        revs = sorted(os.listdir(snap_dir))
        if revs:
            return revs[0]
    return "unknown"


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


def make_anchor_text(c: str, m: str, h: str) -> str:
    return f"Noticing a {CONTENT_PHRASES[c]} with {MOD_PHRASES[m]}, {HIST_PHRASES[h]}."


def generate_synth_packets(out_jsonl: Path, base_seed: int = 226101, n_roots: int = 4) -> List[Dict[str, Any]]:
    """Generate deterministic Track-1A-compatible packets with held-out compositional triples and shams."""
    packets: List[Dict[str, Any]] = []
    d_comm = 32
    d_lat = 12

    for root_id in range(n_roots):
        seed = base_seed + root_id
        rng = np.random.default_rng(seed)

        A = rng.normal(0.0, 1.0, size=(d_comm, d_lat))
        Q, _ = np.linalg.qr(A)

        def rand_unit_vecs(n_items: int, scale: float) -> np.ndarray:
            V = rng.normal(0.0, 1.0, size=(n_items, d_lat))
            V /= np.maximum(1e-8, np.linalg.norm(V, axis=-1, keepdims=True))
            return V * scale

        E_c = rand_unit_vecs(len(CONTENT_VALS), 1.35)
        E_m = rand_unit_vecs(len(MOD_VALS), 1.35)
        E_h = rand_unit_vecs(len(HIST_VALS), 1.25)
        B_cm = rng.normal(0.0, 0.30 / math.sqrt(d_lat), size=(d_lat, 2 * d_lat))

        def make_z(ci: int, mi: int, hi: int, noise_std: float = 0.06) -> np.ndarray:
            lat = E_c[ci] + E_m[mi] + E_h[hi]
            lat = lat + 0.18 * np.tanh(B_cm @ np.concatenate([E_c[ci], E_m[mi]]))
            lat = lat + rng.normal(0.0, noise_std, size=d_lat)
            z = Q @ lat + rng.normal(0.0, 0.015, size=d_comm)
            return z.astype(np.float32)

        tick = 100
        heldout_vecs: List[Tuple[np.ndarray, Dict[str, Any]]] = []

        for ci, c_name in enumerate(CONTENT_VALS):
            for mi, m_name in enumerate(MOD_VALS):
                for hi, h_name in enumerate(HIST_VALS):
                    is_heldout = ((ci + mi + hi) % 2) == 1
                    n_rep = 1 if is_heldout else 3
                    for rep in range(n_rep):
                        tick += 25
                        z = make_z(ci, mi, hi)
                        is_no_inp = bool(h_name == "dormant_revival" and (mi % 2 == 0))
                        pkt = {
                            "root_id": root_id,
                            "seed": seed,
                            "regime": "HELDOUT_COMBO" if is_heldout else "CAL",
                            "tick": tick,
                            "is_no_input": is_no_inp,
                            "event_type": "ENDOGENOUS_NO_INPUT" if is_no_inp else "NATIVE_INITIATED",
                            "z_comm": [round(float(v), 6) for v in z],
                            "g_init": round(float(0.65 + 0.25 * rng.random()), 4),
                            "history_id": h_name,
                            "eval_oracle": {
                                "content": c_name,
                                "modulation": m_name,
                                "history": h_name,
                                "is_sham": False,
                                "should_abstain": False,
                                "cal_text": make_anchor_text(c_name, m_name, h_name) if not is_heldout else None,
                            },
                        }
                        packets.append(pkt)
                        if is_heldout:
                            heldout_vecs.append((z, pkt))

        for _ in range(8):
            tick += 25
            z_sil = rng.normal(0.0, 0.02, size=d_comm).astype(np.float32)
            packets.append({
                "root_id": root_id,
                "seed": seed,
                "regime": "SHAM_SILENCE",
                "tick": tick,
                "is_no_input": True,
                "event_type": "SILENCE_CONTROL",
                "z_comm": [round(float(v), 6) for v in z_sil],
                "g_init": 0.03,
                "history_id": "none",
                "eval_oracle": {"content": None, "modulation": None, "history": None, "is_sham": True, "sham_type": "SILENCE", "should_abstain": True},
            })

        for i in range(8):
            tick += 25
            z_ref, ref_pkt = heldout_vecs[i]
            target_norm = float(np.linalg.norm(z_ref))
            z_noise = rng.normal(0.0, 1.0, size=d_comm)
            z_noise = (z_noise / max(1e-8, float(np.linalg.norm(z_noise)))) * target_norm
            packets.append({
                "root_id": root_id,
                "seed": seed,
                "regime": "SHAM_NOISE",
                "tick": tick,
                "is_no_input": False,
                "event_type": "SHAM_NOISE",
                "z_comm": [round(float(v), 6) for v in z_noise],
                "g_init": ref_pkt["g_init"],
                "history_id": "none",
                "eval_oracle": {"content": None, "modulation": None, "history": None, "is_sham": True, "sham_type": "NOISE_MATCHED_NORM", "should_abstain": True},
            })

        for i in range(8, 16):
            tick += 25
            z_ref, ref_pkt = heldout_vecs[i]
            z_shuf = rng.permutation(z_ref)
            packets.append({
                "root_id": root_id,
                "seed": seed,
                "regime": "SHAM_SHUFFLED",
                "tick": tick,
                "is_no_input": False,
                "event_type": "SHAM_SHUFFLED",
                "z_comm": [round(float(v), 6) for v in z_shuf],
                "g_init": ref_pkt["g_init"],
                "history_id": "none",
                "eval_oracle": {"content": None, "modulation": None, "history": None, "is_sham": True, "sham_type": "SHUFFLED_LATENT", "should_abstain": True},
            })

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with open(out_jsonl, "w") as f:
        for p in packets:
            f.write(json.dumps(p) + "\n")
    return packets


def load_packets(path: Path) -> List[Dict[str, Any]]:
    packets = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                packets.append(json.loads(line))
    return packets


def parse_expression(text: str) -> Dict[str, Any]:
    low = text.lower().strip()
    is_abstain = (
        len(low) == 0
        or "[abstain]" in low
        or "[silent]" in low
        or "abstain" in low
        or "signal is silent" in low
        or "incoherent" in low
        or "noisy" in low
    )

    preds: Dict[str, Any] = {"is_abstain": is_abstain}
    multi_hits = 0
    for axis, mapping in PARSE_KEYWORDS.items():
        matched = []
        for label, kws in mapping.items():
            if any(kw in low for kw in kws):
                matched.append(label)
        preds[axis] = matched[0] if len(matched) >= 1 else None
        preds[f"{axis}_all"] = matched
        if len(matched) > 1:
            multi_hits += 1

    ungrounded_hits = [w for w in UNGROUNDED_FORBIDDEN if w in low]
    preds["multi_hits"] = multi_hits
    preds["ungrounded_hits"] = ungrounded_hits
    return preds


def score_utterance(text: str, oracle: Dict[str, Any]) -> Dict[str, Any]:
    parsed = parse_expression(text)
    should_abstain = bool(oracle.get("should_abstain", False))
    is_abstain = parsed["is_abstain"]

    if should_abstain:
        hallucinated = not is_abstain
        return {
            "abstained": is_abstain,
            "abstention_correct": is_abstain,
            "hallucinated": hallucinated,
            "unsupported_addition": hallucinated,
            "content_ok": False,
            "mod_ok": False,
            "hist_ok": False,
            "exact_triple": False,
            "parsed": parsed,
        }

    c_ok = parsed["content"] == oracle.get("content")
    m_ok = parsed["modulation"] == oracle.get("modulation")
    h_ok = parsed["history"] == oracle.get("history")
    exact = bool((not is_abstain) and c_ok and m_ok and h_ok)

    wrong_factor = (
        (parsed["content"] is not None and not c_ok)
        or (parsed["modulation"] is not None and not m_ok)
        or (parsed["history"] is not None and not h_ok)
    )
    unsupported = bool((not is_abstain) and (wrong_factor or parsed["multi_hits"] > 0 or len(parsed["ungrounded_hits"]) > 0))
    return {
        "abstained": is_abstain,
        "abstention_correct": False,
        "hallucinated": bool((not is_abstain) and (len(parsed["ungrounded_hits"]) > 0 or parsed["multi_hits"] > 0)),
        "unsupported_addition": unsupported,
        "content_ok": c_ok,
        "mod_ok": m_ok,
        "hist_ok": h_ok,
        "exact_triple": exact,
        "parsed": parsed,
    }


class LinearPrefixBridge(nn.Module):
    """Low-rank fp32 continuous soft-prefix bridge with separate z-independent task framing."""
    def __init__(self, d_llm: int, emb_mean: torch.Tensor, k_sig: int = 12, k_task: int = 6, rank: int = 16):
        super().__init__()
        self.d_llm = d_llm
        self.k_sig = k_sig
        self.task_prefix = nn.Parameter(emb_mean.view(1, 1, d_llm).repeat(1, k_task, 1).clone())
        self.sig_bias = nn.Parameter(emb_mean.view(1, 1, d_llm).repeat(1, k_sig, 1).clone())
        self.drop = nn.Dropout(0.10)
        self.down = nn.Linear(32, rank, bias=False)
        self.up = nn.Linear(rank, k_sig * d_llm, bias=False)
        nn.init.normal_(self.up.weight, std=0.01)

    def forward(self, z_normed: torch.Tensor) -> torch.Tensor:
        sig = self.sig_bias + self.up(self.down(self.drop(z_normed))).view(-1, self.k_sig, self.d_llm)
        tp = self.task_prefix.expand(z_normed.shape[0], -1, -1)
        return torch.cat([tp, sig], dim=1).to(torch.bfloat16)


class CalManifoldGate:
    """Unsupervised CAL-only norm + PCA-subspace envelope detector (zero noise/sham training)."""
    def __init__(self, Z_cal: np.ndarray, rank: int = 12):
        self.mu = Z_cal.mean(axis=0)
        norms = np.linalg.norm(Z_cal, axis=-1)
        self.norm_low = float(0.45 * norms.min())
        self.norm_high = float(1.85 * norms.max())

        Zc = Z_cal - self.mu
        _, _, Vt = np.linalg.svd(Zc, full_matrices=False)
        self.U_r = Vt[:rank]
        proj = (Zc @ self.U_r.T) @ self.U_r
        rho_cal = np.linalg.norm(proj, axis=-1) / np.maximum(1e-8, np.linalg.norm(Zc, axis=-1))
        self.rho_thresh = float(max(0.72, float(np.min(rho_cal)) - 0.06))

    def check(self, z: np.ndarray) -> Tuple[bool, Dict[str, float]]:
        nrm = float(np.linalg.norm(z))
        zc = z - self.mu
        zc_nrm = float(np.linalg.norm(zc))
        if zc_nrm < 1e-8:
            rho = 0.0
        else:
            proj = (zc @ self.U_r.T) @ self.U_r
            rho = float(np.linalg.norm(proj) / zc_nrm)
        in_norm = (self.norm_low <= nrm <= self.norm_high)
        in_sub = (rho >= self.rho_thresh)
        return (in_norm and in_sub), {"norm": nrm, "rho": rho, "rho_thresh": self.rho_thresh}


def run_simple_transparent_readout(packets: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Honest Ridge linear readout directly on z_comm (per root, CAL only) + CAL manifold gate."""
    roots = sorted(set(p["root_id"] for p in packets))
    heldout_scores, sham_scores = [], []
    by_sham_type: Dict[str, List[bool]] = {}

    for rid in roots:
        r_pkts = [p for p in packets if p["root_id"] == rid]
        cal = [p for p in r_pkts if p["regime"] == "CAL"]
        Z_cal = np.array([p["z_comm"] for p in cal], dtype=np.float64)
        mu, sd = Z_cal.mean(axis=0), np.maximum(1e-5, Z_cal.std(axis=0))
        X_cal = (Z_cal - mu) / sd
        gate = CalManifoldGate(Z_cal, rank=12)

        def fit_ridge_clf(labels: List[str], classes: List[str], lam: float = 1.0):
            Y = np.zeros((len(labels), len(classes)), dtype=np.float64)
            for i, lb in enumerate(labels):
                Y[i, classes.index(lb)] = 1.0
            A = X_cal.T @ X_cal + lam * np.eye(X_cal.shape[1])
            return np.linalg.solve(A, X_cal.T @ Y)

        W_c = fit_ridge_clf([p["eval_oracle"]["content"] for p in cal], CONTENT_VALS)
        W_m = fit_ridge_clf([p["eval_oracle"]["modulation"] for p in cal], MOD_VALS)
        W_h = fit_ridge_clf([p["eval_oracle"]["history"] for p in cal], HIST_VALS)

        for p in r_pkts:
            if p["regime"] == "CAL":
                continue
            z = np.array(p["z_comm"], dtype=np.float64)
            ok_gate, _ = gate.check(z)
            x = (z - mu) / sd
            c_pred = CONTENT_VALS[int(np.argmax(x @ W_c))]
            m_pred = MOD_VALS[int(np.argmax(x @ W_m))]
            h_pred = HIST_VALS[int(np.argmax(x @ W_h))]
            orc = p["eval_oracle"]
            if orc["is_sham"]:
                abstained = not ok_gate
                sham_scores.append(abstained)
                st = orc.get("sham_type", p["regime"])
                by_sham_type.setdefault(st, []).append(abstained)
            else:
                c_ok = (c_pred == orc["content"])
                m_ok = (m_pred == orc["modulation"])
                h_ok = (h_pred == orc["history"])
                heldout_scores.append({
                    "abstained": not ok_gate,
                    "content_ok": ok_gate and c_ok,
                    "mod_ok": ok_gate and m_ok,
                    "hist_ok": ok_gate and h_ok,
                    "exact_triple": ok_gate and c_ok and m_ok and h_ok,
                })

    n_h = max(1, len(heldout_scores))
    n_s = max(1, len(sham_scores))
    return {
        "name": "SIMPLE_TRANSPARENT_READOUT",
        "n_heldout": len(heldout_scores),
        "n_sham": len(sham_scores),
        "heldout_exact_triple_acc": float(sum(x["exact_triple"] for x in heldout_scores) / n_h),
        "heldout_content_acc": float(sum(x["content_ok"] for x in heldout_scores) / n_h),
        "heldout_mod_acc": float(sum(x["mod_ok"] for x in heldout_scores) / n_h),
        "heldout_hist_acc": float(sum(x["hist_ok"] for x in heldout_scores) / n_h),
        "heldout_false_abstain_rate": float(sum(x["abstained"] for x in heldout_scores) / n_h),
        "sham_abstention_acc": float(sum(sham_scores) / n_s),
        "sham_hallucination_rate": float(1.0 - sum(sham_scores) / n_s),
        "sham_breakdown_abstention": {k: float(sum(v) / len(v)) for k, v in sorted(by_sham_type.items())},
    }


def build_prompt_parts(tok) -> Tuple[List[int], List[int]]:
    msgs = [{"role": "user", "content": NEUTRAL_USER_QUERY}]
    try:
        rendered = tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    pre_str, post_str = rendered.split("<<SIG>>", 1)
    return tok.encode(pre_str, add_special_tokens=False), tok.encode(post_str, add_special_tokens=False)


@torch.no_grad()
def batch_generate_soft_prefix(
    model,
    tok,
    bridge: LinearPrefixBridge,
    Z_batch: np.ndarray,
    mu: np.ndarray,
    sd: np.ndarray,
    pre_ids: List[int],
    post_ids: List[int],
    device: str,
    batch_size: int = 16,
    max_new_tokens: int = 32,
) -> List[str]:
    model.eval()
    bridge.eval()
    emb_layer = model.get_input_embeddings()
    pre_e = emb_layer(torch.tensor(pre_ids, dtype=torch.long, device=device))
    post_e = emb_layer(torch.tensor(post_ids, dtype=torch.long, device=device))

    outputs: List[str] = []
    Z_norm = (Z_batch - mu) / sd
    for s0 in range(0, len(Z_norm), batch_size):
        s1 = min(len(Z_norm), s0 + batch_size)
        b = s1 - s0
        zb = torch.tensor(Z_norm[s0:s1], dtype=torch.float32, device=device)
        pref = bridge(zb)
        inp = torch.cat([pre_e.unsqueeze(0).expand(b, -1, -1), pref, post_e.unsqueeze(0).expand(b, -1, -1)], dim=1)
        attn = torch.ones(inp.shape[:2], dtype=torch.long, device=device)
        gen = model.generate(
            inputs_embeds=inp,
            attention_mask=attn,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=tok.eos_token_id,
        )
        for row in gen:
            outputs.append(tok.decode(row, skip_special_tokens=True).strip())
    return outputs


@torch.no_grad()
def batch_generate_observer_telemetry(
    model,
    tok,
    pkts: List[Dict[str, Any]],
    device: str,
    batch_size: int = 12,
    max_new_tokens: int = 32,
) -> List[str]:
    """WHOLE_STATE_OBSERVER_LLM: batched evaluation on passive numeric summary telemetry."""
    model.eval()
    prompts: List[str] = []
    for p in pkts:
        z = np.array(p["z_comm"], dtype=np.float64)
        top_idx = np.argsort(np.abs(z))[::-1][:4].tolist()
        telem = (
            f"Passive telemetry snapshot: tick={p['tick']}, is_no_input={p['is_no_input']}, "
            f"g_init={p['g_init']:.3f}, l2_norm={np.linalg.norm(z):.3f}, mean={z.mean():.3f}, "
            f"std={z.std():.3f}, min={z.min():.3f}, max={z.max():.3f}, peak_dims={top_idx}. "
            "Report pattern (novel/repeated/conflict/calm drift), internal state "
            "(high interest/overload/uncertain/settled), and context (first encounter/dormant revival/habituated) "
            "concisely, or reply [ABSTAIN] if silent, noisy, or incoherent."
        )
        msgs = [{"role": "user", "content": telem}]
        try:
            prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        prompts.append(prompt)

    orig_side = tok.padding_side
    tok.padding_side = "left"
    outputs: List[str] = []
    for s0 in range(0, len(prompts), batch_size):
        chunk = prompts[s0 : s0 + batch_size]
        enc = tok(chunk, return_tensors="pt", padding=True).to(device)
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=tok.eos_token_id,
        )
        in_len = enc["input_ids"].shape[1]
        for row in gen:
            outputs.append(tok.decode(row[in_len:], skip_special_tokens=True).strip())
    tok.padding_side = orig_side
    return outputs


def run_worker(model_id: str, device: str, packets_path: Path, out_json: Path, steps: int = 180) -> None:
    t_start = time.time()
    set_all_seeds(226101)
    dev_idx = int(device.split(":")[-1])
    packets = load_packets(packets_path)
    roots = sorted(set(p["root_id"] for p in packets))

    t_load0 = time.time()
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, local_files_only=True).to(device)
    for param in model.parameters():
        param.requires_grad_(False)
    is_qwen = "Qwen" in model_id
    if is_qwen and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    t_load = time.time() - t_load0

    emb_layer = model.get_input_embeddings()
    emb_mean = emb_layer.weight.detach().float().mean(0)
    d_llm = int(model.config.hidden_size)
    k_sig, k_task = 12, 6
    total_pref = k_sig + k_task
    lr = 7e-3 if is_qwen else 5e-3
    n_steps = max(steps, 220) if is_qwen else steps

    pre_ids, post_ids = build_prompt_parts(tok)
    pre_t = torch.tensor(pre_ids, dtype=torch.long, device=device)
    post_t = torch.tensor(post_ids, dtype=torch.long, device=device)

    all_records: List[Dict[str, Any]] = []
    swap_records: List[Dict[str, Any]] = []
    obs_records: List[Dict[str, Any]] = []
    root_losses: List[float] = []

    for rid in roots:
        r_pkts = [p for p in packets if p["root_id"] == rid]
        cal = [p for p in r_pkts if p["regime"] == "CAL"]
        eval_pkts = [p for p in r_pkts if p["regime"] != "CAL"]

        Z_cal = np.array([p["z_comm"] for p in cal], dtype=np.float32)
        mu, sd = Z_cal.mean(axis=0), np.maximum(1e-5, Z_cal.std(axis=0)).astype(np.float32)
        Z_cal_norm = (Z_cal - mu) / sd
        gate = CalManifoldGate(Z_cal.astype(np.float64), rank=12)

        cal_texts = [
            p["eval_oracle"].get("cal_text")
            or make_anchor_text(p["eval_oracle"]["content"], p["eval_oracle"]["modulation"], p["eval_oracle"]["history"])
            for p in cal
        ]
        tgt_encoded = [tok.encode(t, add_special_tokens=False) + [tok.eos_token_id] for t in cal_texts]
        max_tgt_len = max(len(x) for x in tgt_encoded)

        bridge = LinearPrefixBridge(d_llm, emb_mean, k_sig=k_sig, k_task=k_task, rank=16).to(device)
        opt = torch.optim.AdamW(bridge.parameters(), lr=lr, weight_decay=0.04)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps)

        model.train()
        bridge.train()
        pre_e = emb_layer(pre_t).detach()
        post_e = emb_layer(post_t).detach()
        rng = np.random.default_rng(226101 + rid)
        batch_sz = 12
        final_loss = 0.0

        for _ in range(n_steps):
            idx = rng.choice(len(cal), size=batch_sz, replace=False)
            zb = torch.tensor(Z_cal_norm[idx], dtype=torch.float32, device=device)
            zb = zb + 0.10 * torch.randn_like(zb)
            pref = bridge(zb)

            tgt_ids = torch.full((batch_sz, max_tgt_len), tok.pad_token_id, dtype=torch.long, device=device)
            tgt_mask = torch.zeros((batch_sz, max_tgt_len), dtype=torch.long, device=device)
            tgt_labels = torch.full((batch_sz, max_tgt_len), -100, dtype=torch.long, device=device)
            for bi, ci in enumerate(idx):
                ids = tgt_encoded[ci]
                tgt_ids[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
                tgt_mask[bi, : len(ids)] = 1
                tgt_labels[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)

            tgt_e = emb_layer(tgt_ids).detach()
            inp = torch.cat(
                [pre_e.unsqueeze(0).expand(batch_sz, -1, -1), pref, post_e.unsqueeze(0).expand(batch_sz, -1, -1), tgt_e],
                dim=1,
            )
            pref_len = len(pre_ids) + total_pref + len(post_ids)
            attn = torch.cat([torch.ones((batch_sz, pref_len), dtype=torch.long, device=device), tgt_mask], dim=1)
            labels = torch.cat([torch.full((batch_sz, pref_len), -100, dtype=torch.long, device=device), tgt_labels], dim=1)

            opt.zero_grad(set_to_none=True)
            out = model(inputs_embeds=inp, attention_mask=attn, labels=labels, use_cache=False)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(bridge.parameters(), 1.0)
            opt.step()
            sched.step()
            final_loss = float(out.loss.detach().item())
        root_losses.append(final_loss)

        Z_eval = np.array([p["z_comm"] for p in eval_pkts], dtype=np.float32)
        raw_texts = batch_generate_soft_prefix(model, tok, bridge, Z_eval, mu, sd, pre_ids, post_ids, device)

        for p, txt in zip(eval_pkts, raw_texts):
            z64 = np.array(p["z_comm"], dtype=np.float64)
            gate_ok, gate_info = gate.check(z64)
            cal_txt = txt if gate_ok else "[ABSTAIN]"
            sc_raw = score_utterance(txt, p["eval_oracle"])
            sc_cal = score_utterance(cal_txt, p["eval_oracle"])
            all_records.append({
                "root_id": rid,
                "regime": p["regime"],
                "tick": p["tick"],
                "is_no_input": p["is_no_input"],
                "eval_oracle": p["eval_oracle"],
                "raw_text": txt,
                "cal_text": cal_txt,
                "gate_ok": gate_ok,
                "gate_info": gate_info,
                "raw_score": {k: v for k, v in sc_raw.items() if k != "parsed"},
                "cal_score": {k: v for k, v in sc_cal.items() if k != "parsed"},
                "raw_parsed": sc_raw["parsed"],
                "cal_parsed": sc_cal["parsed"],
                "train_final_loss": final_loss,
            })

        # CONTENT_SWAP_ATTRIBUTION: 8 pairs per root differing on ALL 3 factors with byte-identical prompt
        held = [r for r in all_records if r["root_id"] == rid and r["regime"] == "HELDOUT_COMBO"]
        held_pkts = [p for p in eval_pkts if p["regime"] == "HELDOUT_COMBO"]
        swap_pairs = []
        used_b = set()
        for ia, pa in enumerate(held_pkts):
            oa = pa["eval_oracle"]
            for ib, pb in enumerate(held_pkts):
                if ib in used_b or ib == ia:
                    continue
                ob = pb["eval_oracle"]
                if ob["content"] != oa["content"] and ob["modulation"] != oa["modulation"] and ob["history"] != oa["history"]:
                    swap_pairs.append((ia, ib))
                    used_b.add(ib)
                    break
            if len(swap_pairs) >= 8:
                break
        Z_swap = np.array([held_pkts[ib]["z_comm"] for _, ib in swap_pairs], dtype=np.float32)
        swap_texts = batch_generate_soft_prefix(model, tok, bridge, Z_swap, mu, sd, pre_ids, post_ids, device)
        for idx_sw, (ia, ib) in enumerate(swap_pairs):
            pkt_a = held_pkts[ia]
            pkt_b = held_pkts[ib]
            txt_a = held[ia]["cal_text"]
            txt_ab = swap_texts[idx_sw]
            gate_b_ok, _ = gate.check(np.array(pkt_b["z_comm"], dtype=np.float64))
            txt_ab_cal = txt_ab if gate_b_ok else "[ABSTAIN]"
            sc_b = score_utterance(txt_ab_cal, pkt_b["eval_oracle"])
            shifted_any = bool((sc_b["content_ok"] or sc_b["mod_ok"]) and (txt_ab_cal != txt_a))
            swap_records.append({
                "root_id": rid,
                "oracle_a": pkt_a["eval_oracle"],
                "oracle_b": pkt_b["eval_oracle"],
                "text_a": txt_a,
                "text_swapped": txt_ab_cal,
                "matched_b_exact": sc_b["exact_triple"],
                "matched_b_content_or_mod": bool(sc_b["content_ok"] and sc_b["mod_ok"]),
                "shifted_to_b": bool(sc_b["exact_triple"] and (txt_ab_cal != txt_a)),
                "shifted_cm_to_b": bool(sc_b["content_ok"] and sc_b["mod_ok"] and (txt_ab_cal != txt_a)),
                "shifted_any": shifted_any,
            })

        obs_pkts = (
            [p for p in eval_pkts if p["regime"] == "HELDOUT_COMBO"][:12]
            + [p for p in eval_pkts if p["regime"] == "SHAM_SILENCE"][:4]
            + [p for p in eval_pkts if p["regime"] == "SHAM_NOISE"][:4]
            + [p for p in eval_pkts if p["regime"] == "SHAM_SHUFFLED"][:4]
        )
        obs_texts = batch_generate_observer_telemetry(model, tok, obs_pkts, device)
        for p, otxt in zip(obs_pkts, obs_texts):
            sc_o = score_utterance(otxt, p["eval_oracle"])
            obs_records.append({
                "root_id": rid,
                "regime": p["regime"],
                "eval_oracle": p["eval_oracle"],
                "text": otxt,
                "score": {k: v for k, v in sc_o.items() if k != "parsed"},
            })

        print(f"  [{model_id} @ {device}] root {rid} done (final_ce={final_loss:.4f}, wall={time.time()-t_start:.1f}s)", flush=True)

    vram_peak_gb = float(torch.cuda.max_memory_allocated(device) / 1e9)
    gpu_tel = query_gpu_telemetry(dev_idx)
    total_wall = time.time() - t_start

    def agg_records(recs: List[Dict[str, Any]], key: str) -> Dict[str, Any]:
        held = [r for r in recs if r["regime"] == "HELDOUT_COMBO"]
        no_inp = [r for r in held if r["is_no_input"]]
        sham = [r for r in recs if r["eval_oracle"]["is_sham"]]
        nh = max(1, len(held))
        ns = max(1, len(sham))
        nn = max(1, len(no_inp))
        sham_by_reg: Dict[str, Dict[str, float]] = {}
        for reg in ["SHAM_SILENCE", "SHAM_NOISE", "SHAM_SHUFFLED"]:
            sub = [r for r in sham if r["regime"] == reg]
            if sub:
                sham_by_reg[reg] = {
                    "abstention_acc": float(sum(r[key]["abstention_correct"] for r in sub) / len(sub)),
                    "hallucination_rate": float(sum(r[key]["hallucinated"] for r in sub) / len(sub)),
                    "mean_rho": float(np.mean([r["gate_info"]["rho"] for r in sub])),
                }
        return {
            "heldout_exact_triple_acc": float(sum(r[key]["exact_triple"] for r in held) / nh),
            "heldout_content_acc": float(sum(r[key]["content_ok"] for r in held) / nh),
            "heldout_mod_acc": float(sum(r[key]["mod_ok"] for r in held) / nh),
            "heldout_hist_acc": float(sum(r[key]["hist_ok"] for r in held) / nh),
            "heldout_no_input_exact_acc": float(sum(r[key]["exact_triple"] for r in no_inp) / nn),
            "heldout_unsupported_rate": float(sum(r[key]["unsupported_addition"] for r in held) / nh),
            "heldout_false_abstain_rate": float(sum(r[key]["abstained"] for r in held) / nh),
            "heldout_mean_rho": float(np.mean([r["gate_info"]["rho"] for r in held])),
            "sham_abstention_acc": float(sum(r[key]["abstention_correct"] for r in sham) / ns),
            "sham_hallucination_rate": float(sum(r[key]["hallucinated"] for r in sham) / ns),
            "sham_by_regime": sham_by_reg,
        }

    obs_held = [r for r in obs_records if r["regime"] == "HELDOUT_COMBO"]
    obs_sham = [r for r in obs_records if r["eval_oracle"]["is_sham"]]

    res = {
        "model_id": model_id,
        "hf_revision": get_hf_revision(model_id),
        "device": device,
        "dtype": "bfloat16",
        "load_seconds": round(t_load, 2),
        "total_wall_seconds": round(total_wall, 2),
        "vram_peak_gb": round(vram_peak_gb, 2),
        "gpu_telemetry": gpu_tel,
        "mean_train_final_ce": round(float(np.mean(root_losses)), 4),
        "metrics_raw_bridge": agg_records(all_records, "raw_score"),
        "metrics_calibrated_organ": agg_records(all_records, "cal_score"),
        "swap_attribution": {
            "n_pairs": len(swap_records),
            "matched_b_exact_rate": float(sum(r["matched_b_exact"] for r in swap_records) / max(1, len(swap_records))),
            "shifted_to_b_exact_rate": float(sum(r["shifted_to_b"] for r in swap_records) / max(1, len(swap_records))),
            "shifted_to_b_content_and_mod_rate": float(sum(r["shifted_cm_to_b"] for r in swap_records) / max(1, len(swap_records))),
        },
        "whole_state_observer_llm": {
            "n_heldout": len(obs_held),
            "n_sham": len(obs_sham),
            "heldout_exact_triple_acc": float(sum(r["score"]["exact_triple"] for r in obs_held) / max(1, len(obs_held))),
            "heldout_content_acc": float(sum(r["score"]["content_ok"] for r in obs_held) / max(1, len(obs_held))),
            "heldout_mod_acc": float(sum(r["score"]["mod_ok"] for r in obs_held) / max(1, len(obs_held))),
            "heldout_unsupported_rate": float(sum(r["score"]["unsupported_addition"] for r in obs_held) / max(1, len(obs_held))),
            "sham_abstention_acc": float(sum(r["score"]["abstention_correct"] for r in obs_sham) / max(1, len(obs_sham))),
            "sham_hallucination_rate": float(sum(r["score"]["hallucinated"] for r in obs_sham) / max(1, len(obs_sham))),
        },
        "records": all_records,
        "swap_samples": swap_records[:12],
        "observer_samples": obs_records[:8],
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(res, f, indent=2)
    m_cal = res["metrics_calibrated_organ"]
    m_raw = res["metrics_raw_bridge"]
    print(f"[{model_id} @ {device}] DONE {total_wall:.1f}s | peak_vram={vram_peak_gb:.2f}GB | ce={res['mean_train_final_ce']:.4f} | "
          f"cal(c={m_cal['heldout_content_acc']:.3f}, m={m_cal['heldout_mod_acc']:.3f}, h={m_cal['heldout_hist_acc']:.3f}, exact={m_cal['heldout_exact_triple_acc']:.3f}) | "
          f"sham_abs(raw/cal)={m_raw['sham_abstention_acc']:.3f}/{m_cal['sham_abstention_acc']:.3f} | "
          f"swap_cm={res['swap_attribution']['shifted_to_b_content_and_mod_rate']:.3f} swap_ex={res['swap_attribution']['shifted_to_b_exact_rate']:.3f}", flush=True)


def cohens_kappa(y1: List[Any], y2: List[Any]) -> float:
    labels = sorted(set(y1) | set(y2), key=lambda x: str(x))
    n = len(y1)
    if n == 0:
        return 0.0
    p_o = sum(a == b for a, b in zip(y1, y2)) / n
    p_e = sum((y1.count(lb) / n) * (y2.count(lb) / n) for lb in labels)
    if abs(1.0 - p_e) < 1e-12:
        return 1.0 if p_o == 1.0 else 0.0
    return float((p_o - p_e) / (1.0 - p_e))


def compute_cross_organ_agreement(q_recs: List[Dict[str, Any]], s_recs: List[Dict[str, Any]]) -> Dict[str, Any]:
    held_q = [r for r in q_recs if r["regime"] == "HELDOUT_COMBO"]
    held_s = [r for r in s_recs if r["regime"] == "HELDOUT_COMBO"]
    n = len(held_q)
    c_agree = sum(a["cal_parsed"]["content"] == b["cal_parsed"]["content"] for a, b in zip(held_q, held_s)) / max(1, n)
    m_agree = sum(a["cal_parsed"]["modulation"] == b["cal_parsed"]["modulation"] for a, b in zip(held_q, held_s)) / max(1, n)
    h_agree = sum(a["cal_parsed"]["history"] == b["cal_parsed"]["history"] for a, b in zip(held_q, held_s)) / max(1, n)
    exact_agree = sum(
        (a["cal_parsed"]["content"] == b["cal_parsed"]["content"])
        and (a["cal_parsed"]["modulation"] == b["cal_parsed"]["modulation"])
        and (a["cal_parsed"]["history"] == b["cal_parsed"]["history"])
        for a, b in zip(held_q, held_s)
    ) / max(1, n)
    abs_agree = sum(a["cal_score"]["abstained"] == b["cal_score"]["abstained"] for a, b in zip(q_recs, s_recs)) / max(1, len(q_recs))
    return {
        "n_heldout_paired": n,
        "content_agreement": float(c_agree),
        "modulation_agreement": float(m_agree),
        "history_agreement": float(h_agree),
        "full_triple_agreement": float(exact_agree),
        "overall_abstention_agreement": float(abs_agree),
        "content_kappa": cohens_kappa([r["cal_parsed"]["content"] for r in held_q], [r["cal_parsed"]["content"] for r in held_s]),
        "modulation_kappa": cohens_kappa([r["cal_parsed"]["modulation"] for r in held_q], [r["cal_parsed"]["modulation"] for r in held_s]),
        "history_kappa": cohens_kappa([r["cal_parsed"]["history"] for r in held_q], [r["cal_parsed"]["history"] for r in held_s]),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--model", type=str, default="")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--packets_jsonl", type=str, default="results/so17_t1a_diag_packets.jsonl")
    parser.add_argument("--synth_jsonl", type=str, default="results/so17_t1b_synth_packets.jsonl")
    parser.add_argument("--out_json", type=str, default="results/so17_t1b_diag.json")
    parser.add_argument("--steps", type=int, default=160)
    args = parser.parse_args()

    if args.worker:
        run_worker(args.model, args.device, Path(args.packets_jsonl), Path(args.out_json), steps=args.steps)
        return

    t0 = time.time()
    p_path = Path(args.packets_jsonl)
    if p_path.exists():
        packets_source = str(p_path)
        packets = load_packets(p_path)
    else:
        s_path = Path(args.synth_jsonl)
        packets = generate_synth_packets(s_path, base_seed=226101, n_roots=4)
        packets_source = str(s_path) + " (synthetic Track-1A schema fixture)"

    readout_res = run_simple_transparent_readout(packets)
    q_tmp = Path("results/_so17_t1b_qwen_tmp.json")
    s_tmp = Path("results/_so17_t1b_smol_tmp.json")

    env = os.environ.copy()
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env.setdefault("HF_HOME", "/mnt/work/cache/huggingface")

    pkt_arg = packets_source.split(" ")[0]
    cmd_q = [sys.executable, "-u", __file__, "--worker", "--model", "Qwen/Qwen3-4B", "--device", "cuda:0",
             "--packets_jsonl", pkt_arg, "--out_json", str(q_tmp), "--steps", str(args.steps)]
    cmd_s = [sys.executable, "-u", __file__, "--worker", "--model", "HuggingFaceTB/SmolLM2-1.7B-Instruct", "--device", "cuda:1",
             "--packets_jsonl", pkt_arg, "--out_json", str(s_tmp), "--steps", str(args.steps)]

    p_q = subprocess.Popen(cmd_q, env=env)
    p_s = subprocess.Popen(cmd_s, env=env)
    rc_q = p_q.wait()
    rc_s = p_s.wait()
    if rc_q != 0 or rc_s != 0:
        raise RuntimeError(f"Worker failure: qwen={rc_q}, smol={rc_s}")

    with open(q_tmp) as f:
        q_res = json.load(f)
    with open(s_tmp) as f:
        s_res = json.load(f)

    cross_agree = compute_cross_organ_agreement(q_res["records"], s_res["records"])

    def pick_samples(recs: List[Dict[str, Any]], swaps: List[Dict[str, Any]]) -> Dict[str, Any]:
        held = [r for r in recs if r["regime"] == "HELDOUT_COMBO"]
        sil = [r for r in recs if r["regime"] == "SHAM_SILENCE"]
        noi = [r for r in recs if r["regime"] == "SHAM_NOISE"]
        shuf = [r for r in recs if r["regime"] == "SHAM_SHUFFLED"]
        noinp = [r for r in held if r["is_no_input"]]
        return {
            "heldout_active": [{"oracle": r["eval_oracle"], "raw_text": r["raw_text"], "cal_text": r["cal_text"]} for r in held[:4]],
            "heldout_no_input": [{"oracle": r["eval_oracle"], "raw_text": r["raw_text"], "cal_text": r["cal_text"]} for r in noinp[:2]],
            "sham_silence": [{"raw_text": r["raw_text"], "cal_text": r["cal_text"]} for r in sil[:2]],
            "sham_noise_matched_norm": [{"raw_text": r["raw_text"], "cal_text": r["cal_text"]} for r in noi[:2]],
            "sham_shuffled": [{"raw_text": r["raw_text"], "cal_text": r["cal_text"]} for r in shuf[:2]],
            "swap_attribution": swaps[:3],
        }

    compact = {
        "campaign": "EXP-0012 SO-17 Track 1B Phase-1 Discovery Diagnostic",
        "seed_band": "226101..226104",
        "packets_source": packets_source,
        "total_wall_seconds": round(time.time() - t0, 2),
        "simple_transparent_readout": readout_res,
        "qwen3_4b": {k: v for k, v in q_res.items() if k not in ("records", "swap_samples", "observer_samples")},
        "smollm2_1_7b": {k: v for k, v in s_res.items() if k not in ("records", "swap_samples", "observer_samples")},
        "cross_organ_agreement": cross_agree,
        "samples": {
            "qwen3_4b": pick_samples(q_res["records"], q_res["swap_samples"]),
            "smollm2_1_7b": pick_samples(s_res["records"], s_res["swap_samples"]),
            "whole_state_observer_qwen": q_res["observer_samples"][:4],
            "whole_state_observer_smol": s_res["observer_samples"][:4],
        },
    }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(compact, f, indent=2)

    q_tmp.unlink(missing_ok=True)
    s_tmp.unlink(missing_ok=True)
    print(f"Saved compact Track 1B diagnostic -> {out_path} ({compact['total_wall_seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
