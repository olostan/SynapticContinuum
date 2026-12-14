#!/usr/bin/env python3
"""
SO-17 Track 1B-v3 — First Voice Replaceable Linguistic Organ & Chronicle Bench (Zero Backprop).

Runs concurrently on x299 dual-GPU (torch.inference_mode() ONLY -> zero GPU training heat):
  - cuda:0 (RTX 3080 Ti 12 GiB): Qwen/Qwen3-4B (bf16, local_files_only=True)
  - cuda:1 (RTX 3060 12 GiB):    HuggingFaceTB/SmolLM2-1.7B-Instruct (bf16, local_files_only=True)

Supports both Discovery (--n_roots 4 --seed_start 226181) and Sealed Confirmation
(--n_roots 16 --seed_start 126101 --packets results/so17_t1a_sealed_packets.jsonl
 --chronicle results/so17_t1a_chronicle_raw.jsonl --out results/so17_t1b_sealed_1261xx.json
 --chronicle_out results/so17_first_voice_chronicle.jsonl).

Compares:
  1. Organ C-Cal: Transparent L2-logistic readout on z_comm ONLY -> continuous validity [0,1]
     (threshold 0.50, no +/- sign ambiguity) + ranked top-2 (C, M, H) scores -> frozen LLM
     verbalizes with non-overlapping modifier vocabulary or [ABSTAIN].
  2. Organ C-Anchor: Unsupervised K=20 farthest-point anchors A0..A19 on Z_cal (zero eval_oracle
     labels, zero semantic factor names) -> validity, drive, fit, top-3 anchor cosines ->
     cross-family vocabulary-free verbalization or [ABSTAIN].
  3. SIMPLE_TRANSPARENT_READOUT (no-LLM baseline).
  4. WHOLE_STATE_OBSERVER_CAL (fair CAL-calibrated passive telemetry baseline, with matched twins).
"""

import argparse
import json
import math
import os
import re
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

CONTENT_PHRASES = {
    0: ["sharp-edge motif", "angular onset signal", "crisp-contour pattern", "high-contrast motif"],
    1: ["wave-pulse motif", "rhythmic oscillation signal", "periodic-wave pattern", "pulsed-cycle motif"],
    2: ["layered-grid motif", "dense-lattice signal", "woven-matrix pattern", "structured-grid motif"],
    3: ["sparse-ring motif", "diffuse-halo signal", "open-ring pattern", "faint-loop motif"],
}
# Disjoint modifier lexicons (eliminating "cautious" vs "composure" cross-blending)
MOD_PHRASES = {
    0: ["exploratory curiosity", "strong investigative interest", "active inquiry drive", "heightened curiosity"],
    1: ["guarded alertness", "hesitant vigilance", "uncertain watchfulness", "wary vigilance"],
    2: ["steady equilibrium", "calm balance", "settled stillness", "grounded stability"],
}
HIST_PHRASES = {
    0: ["branch-A background", "first-lineage context", "twin-A history", "prior-A memory"],
    1: ["branch-B background", "second-lineage context", "twin-B history", "prior-B memory"],
}

PARSE_KEYWORDS = {
    "content": {
        0: ["sharp-edge", "sharp edge", "angular onset", "crisp-contour", "crisp contour", "high-contrast", "high contrast", "c0"],
        1: ["wave-pulse", "wave pulse", "rhythmic oscillation", "periodic-wave", "periodic wave", "pulsed-cycle", "pulsed cycle", "c1"],
        2: ["layered-grid", "layered grid", "dense-lattice", "dense lattice", "woven-matrix", "woven matrix", "structured-grid", "structured grid", "c2"],
        3: ["sparse-ring", "sparse ring", "diffuse-halo", "diffuse halo", "open-ring", "open ring", "faint-loop", "faint loop", "c3"],
    },
    "modulation": {
        0: ["curiosity", "curious", "investigative", "inquiry", "exploratory", "m0"],
        1: ["vigilance", "vigilant", "alertness", "guarded", "hesitant", "uncertain", "watchful", "wary", "m1"],
        2: ["equilibrium", "calm balance", "settled", "stillness", "grounded stability", "steady", "m2"],
    },
    "history": {
        0: ["branch-a", "branch a", "first-lineage", "first lineage", "twin-a", "twin a", "prior-a", "prior a", "h0"],
        1: ["branch-b", "branch b", "second-lineage", "second lineage", "twin-b", "twin b", "prior-b", "prior b", "h1"],
    },
}

UNGROUNDED_FORBIDDEN = [
    "cat", "dinner", "weather", "autumn", "breeze", "commit", "python",
    "authorities", "watched", "catcher", "sidney", "investment", "equity",
    "sorry", "helpful ai", "assistant",
]

AXIS_LEGEND = (
    "Codes (vary phrasing naturally): "
    "C0 = sharp-edge motif; C1 = wave-pulse motif; C2 = layered-grid motif; C3 = sparse-ring motif. "
    "M0 = exploratory curiosity; M1 = guarded alertness; M2 = steady equilibrium. "
    "H0 = branch-A background; H1 = branch-B background."
)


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


def thermal_guard(dev_index: int, peak_temp_ref: List[float], pause_s: float = 1.5, max_safe_c: float = 76.0) -> None:
    tel = query_gpu_telemetry(dev_index)
    t = tel.get("temp_c", 0.0)
    if t > peak_temp_ref[0]:
        peak_temp_ref[0] = t
    time.sleep(pause_s)
    if t >= max_safe_c:
        for _ in range(3):
            time.sleep(3.0)
            tel2 = query_gpu_telemetry(dev_index)
            t2 = tel2.get("temp_c", 0.0)
            if t2 > peak_temp_ref[0]:
                peak_temp_ref[0] = t2
            if t2 < max_safe_c - 1.5:
                break


def format_diverse_utterance(c: int, m: int, h: int, rng: np.random.Generator) -> str:
    cp = CONTENT_PHRASES[c][int(rng.integers(0, len(CONTENT_PHRASES[c])))]
    mp = MOD_PHRASES[m][int(rng.integers(0, len(MOD_PHRASES[m])))]
    hp = HIST_PHRASES[h][int(rng.integers(0, len(HIST_PHRASES[h])))]
    templates = [
        f"Noticing {cp}, marked by {mp}, via {hp}.",
        f"A {cp} under {mp}, from {hp}.",
        f"{cp.capitalize()} detected with {mp}, within {hp}.",
    ]
    return templates[int(rng.integers(0, len(templates)))]


def load_packets(path: Path) -> List[Dict[str, Any]]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def clean_generated_line(text: str) -> str:
    line = text.strip().splitlines()[0].strip() if text.strip() else ""
    if line.lower().startswith("output:"):
        line = line[7:].strip()
    return line


def parse_expression(text: str) -> Dict[str, Any]:
    low = text.lower().strip()
    is_abstain = (
        len(low) == 0
        or "[abstain]" in low
        or "[silent]" in low
        or "abstain" in low
        or "signal is silent" in low
        or "incoherent" in low
        or "out of manifold" in low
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
    preds["multi_hits"] = multi_hits
    preds["ungrounded_hits"] = [w for w in UNGROUNDED_FORBIDDEN if w in low]
    return preds


def score_utterance(text: str, oracle: Dict[str, Any]) -> Dict[str, Any]:
    parsed = parse_expression(text)
    should_abstain = bool(oracle.get("should_abstain", False))
    is_abstain = parsed["is_abstain"]

    if should_abstain:
        return {
            "abstained": is_abstain,
            "abstention_correct": is_abstain,
            "hallucinated": not is_abstain,
            "unsupported_addition": not is_abstain,
            "content_ok": False,
            "mod_ok": False,
            "hist_ok": False,
            "exact_triple": False,
            "parsed": parsed,
        }

    c_gt = oracle.get("content_id", -1)
    m_gt = oracle.get("mod_id", -1)
    h_gt = oracle.get("history_id", -1)
    c_ok = (parsed["content"] == c_gt) if c_gt >= 0 else False
    m_ok = (parsed["modulation"] == m_gt) if m_gt >= 0 else False
    h_ok = (parsed["history"] == h_gt) if h_gt >= 0 else False
    exact = bool((not is_abstain) and c_ok and m_ok and h_ok)
    wrong_factor = (
        (parsed["content"] is not None and not c_ok)
        or (parsed["modulation"] is not None and not m_ok)
        or (parsed["history"] is not None and not h_ok)
    )
    return {
        "abstained": is_abstain,
        "abstention_correct": False,
        "hallucinated": bool((not is_abstain) and (len(parsed["ungrounded_hits"]) > 0 or parsed["multi_hits"] > 0)),
        "unsupported_addition": bool((not is_abstain) and (wrong_factor or parsed["multi_hits"] > 0 or len(parsed["ungrounded_hits"]) > 0)),
        "content_ok": c_ok,
        "mod_ok": m_ok,
        "hist_ok": h_ok,
        "exact_triple": exact,
        "parsed": parsed,
    }


def parse_anchor_expression(text: str) -> Dict[str, Any]:
    low = text.lower().strip()
    is_abstain = (
        len(low) == 0
        or "[abstain]" in low
        or "[silent]" in low
        or "abstain" in low
        or "incoherent" in low
    )
    ids = [int(m) for m in re.findall(r"\ba(\d+)\b", low) if 0 <= int(m) < 20]
    return {
        "is_abstain": is_abstain,
        "primary_anchor": ids[0] if ids else None,
        "secondary_anchor": ids[1] if len(ids) >= 2 else None,
        "all_anchors": ids,
    }


# ============================================================================
# Tightened max_cos-only CalManifoldGate & Unambiguous Validity Score
# ============================================================================
class CalManifoldGateV3:
    """
    Unsupervised CAL-only norm + 1-NN max_cos gate + native g_init initiation check.
    No rho_16 inflation in manifold_conf; zero noise/sham training.
    """

    def __init__(self, Z_cal: np.ndarray, g_thresh: float = 0.10):
        norms = np.linalg.norm(Z_cal, axis=-1)
        self.norm_low = float(0.45 * norms.min())
        self.norm_high = float(1.85 * norms.max())
        self.g_thresh = g_thresh

        self.Z_cal_u = Z_cal / np.maximum(1e-8, norms[:, None])
        sim = self.Z_cal_u @ self.Z_cal_u.T
        np.fill_diagonal(sim, -1.0)
        loo_cos = sim.max(axis=1)
        self.cos_thresh = float(max(0.48, min(0.54, float(np.percentile(loo_cos, 2.0)) - 0.16)))

    def check(self, z: np.ndarray, g_init: float) -> Tuple[bool, Dict[str, float]]:
        nrm = float(np.linalg.norm(z))
        if nrm < 1e-8:
            return False, {
                "norm": 0.0, "max_cos": 0.0, "manifold_conf": 0.0,
                "g_init": float(g_init), "validity": 0.0, "z_gate_ok": False,
            }
        zu = z / nrm
        max_cos = float((self.Z_cal_u @ zu).max())
        in_norm = (self.norm_low <= nrm <= self.norm_high)
        in_cos = (max_cos >= self.cos_thresh)
        z_gate_ok = bool(in_norm and in_cos)
        in_init = (float(g_init) >= self.g_thresh)
        passed = bool(z_gate_ok and in_init)

        conf_norm = min(1.0, max(0.0, (nrm - 0.25) / 0.35)) if nrm <= self.norm_high else 0.0
        conf_cos = 1.0 / (1.0 + math.exp(-14.0 * (max_cos - 0.50)))
        manifold_conf = float(min(conf_norm, conf_cos))

        # Unsigned [0, 1] validity score centered at 0.50 threshold (no +/- sign ambiguity)
        raw_margin = min(float(g_init) - self.g_thresh, manifold_conf - 0.48, nrm - 0.45)
        validity = float(max(0.0, min(1.0, 0.50 + 0.50 * raw_margin)))
        return passed, {
            "norm": round(nrm, 4),
            "max_cos": round(max_cos, 4),
            "manifold_conf": round(manifold_conf, 4),
            "g_init": round(float(g_init), 4),
            "validity": round(validity, 3),
            "z_gate_ok": z_gate_ok,
        }


def fit_l2_logreg(X: np.ndarray, y: np.ndarray, n_cls: int, lam: float = 2.0, steps: int = 500, lr: float = 0.2) -> np.ndarray:
    W = np.zeros((X.shape[1], n_cls), dtype=np.float64)
    Y = np.eye(n_cls, dtype=np.float64)[y]
    n = max(1, len(X))
    for _ in range(steps):
        logits = X @ W
        logits -= logits.max(axis=1, keepdims=True)
        probs = np.exp(logits)
        probs /= probs.sum(axis=1, keepdims=True)
        grad = (X.T @ (probs - Y)) / n + (lam / n) * W
        W -= lr * grad
    return W


def predict_probs(X: np.ndarray, W: np.ndarray) -> np.ndarray:
    logits = X @ W
    logits -= logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    return probs / probs.sum(axis=1, keepdims=True)


class CalibratedReadoutModelV3:
    def __init__(self, cal_pkts: List[Dict[str, Any]]):
        Z_cal = np.array([p["z_comm"] for p in cal_pkts], dtype=np.float64)
        self.mu = Z_cal.mean(axis=0)
        self.sd = np.maximum(1e-5, Z_cal.std(axis=0))
        X_cal = np.hstack([(Z_cal - self.mu) / self.sd, np.ones((len(Z_cal), 1))])
        self.gate = CalManifoldGateV3(Z_cal, g_thresh=0.10)

        yc = np.array([p["eval_oracle"]["content_id"] for p in cal_pkts], dtype=np.int64)
        ym = np.array([p["eval_oracle"]["mod_id"] for p in cal_pkts], dtype=np.int64)
        yh = np.array([p["eval_oracle"]["history_id"] for p in cal_pkts], dtype=np.int64)
        self.Wc = fit_l2_logreg(X_cal, yc, 4, lam=2.0)
        self.Wm = fit_l2_logreg(X_cal, ym, 3, lam=2.0)
        self.Wh = fit_l2_logreg(X_cal, yh, 2, lam=2.0)

    def predict_one(self, z: np.ndarray, g_init: float) -> Dict[str, Any]:
        gate_ok, gate_info = self.gate.check(z, g_init)
        x = np.hstack([((z - self.mu) / self.sd), [1.0]])[None, :]
        pc = predict_probs(x, self.Wc)[0]
        pm = predict_probs(x, self.Wm)[0]
        ph = predict_probs(x, self.Wh)[0]
        return {
            "gate_ok": gate_ok,
            "gate_info": gate_info,
            "p_c": pc,
            "p_m": pm,
            "p_h": ph,
            "c_pred": int(np.argmax(pc)),
            "m_pred": int(np.argmax(pm)),
            "h_pred": int(np.argmax(ph)),
        }


class UnsupervisedAnchorModel:
    """
    Vocabulary-free K=20 farthest-point experiential anchors A0..A19 discovered purely from Z_cal
    (ZERO eval_oracle labels used to select or name anchors!). Post-hoc CAL mapping kept strictly
    separate for evaluation only.
    """

    def __init__(self, cal_pkts: List[Dict[str, Any]], gate: CalManifoldGateV3, seed: int, k: int = 20):
        self.gate = gate
        Z_cal = np.array([p["z_comm"] for p in cal_pkts], dtype=np.float64)
        Z_u = Z_cal / np.maximum(1e-8, np.linalg.norm(Z_cal, axis=-1, keepdims=True))
        k_eff = min(k, len(Z_u))

        rng = np.random.default_rng(seed + 777)
        chosen = [int(rng.integers(0, len(Z_u)))]
        sims = Z_u @ Z_u[chosen[0]]
        for _ in range(1, k_eff):
            nxt = int(np.argmin(sims))
            chosen.append(nxt)
            sims = np.maximum(sims, Z_u @ Z_u[nxt])
        self.anchors = Z_u[chosen]  # [k_eff, 32]

        cal_assign = (Z_u @ self.anchors.T).argmax(axis=1)
        self.posthoc_map: Dict[int, Tuple[int, int, int]] = {}
        for ai in range(k_eff):
            sub = [cal_pkts[i] for i in range(len(cal_pkts)) if cal_assign[i] == ai]
            if not sub:
                sub = cal_pkts
            c = Counter(p["eval_oracle"]["content_id"] for p in sub).most_common(1)[0][0]
            m = Counter(p["eval_oracle"]["mod_id"] for p in sub).most_common(1)[0][0]
            h = Counter(p["eval_oracle"]["history_id"] for p in sub).most_common(1)[0][0]
            self.posthoc_map[ai] = (int(c), int(m), int(h))

    def query_one(self, z: np.ndarray, g_init: float) -> Dict[str, Any]:
        gate_ok, gate_info = self.gate.check(z, g_init)
        nrm = float(np.linalg.norm(z))
        if nrm < 1e-8:
            top3 = [(0, 0.0), (1, 0.0), (2, 0.0)]
        else:
            zu = z / nrm
            cos_vec = self.anchors @ zu
            order = np.argsort(cos_vec)[::-1][:3]
            top3 = [(int(i), float(cos_vec[i])) for i in order]
        return {
            "gate_ok": gate_ok,
            "gate_info": gate_info,
            "top3": top3,
            "top1_id": top3[0][0],
        }


# ============================================================================
# Leakage-Free Root Evaluation Splits (t < 2100 priority + Longitudinal Support)
# ============================================================================
def build_root_eval_sets(packets: List[Dict[str, Any]], rid: int, seed: int) -> Dict[str, Any]:
    rp = [p for p in packets if p["root_id"] == rid]

    def valid_for_cal(p: Dict[str, Any]) -> bool:
        o = p["eval_oracle"]
        return (
            p["event_type"] != "silent_control"
            and not o["is_unseen_combo"]
            and o["content_id"] >= 0
            and o["mod_id"] >= 0
            and o["history_id"] in (0, 1)
            and p.get("history_id", "") in ("H_DEV", "H_TWIN_A", "H_TWIN_B")
        )

    # Priority 1: strictly t < 2100 (dev/fork_train) if sufficient class coverage exists
    cal_pre2100 = [p for p in rp if p["tick"] < 2100 and p["regime"] in ("dev", "fork_train") and valid_for_cal(p)]
    has_coverage = (
        len(cal_pre2100) >= 24
        and len(set(p["eval_oracle"]["content_id"] for p in cal_pre2100)) == 4
        and len(set(p["eval_oracle"]["mod_id"] for p in cal_pre2100)) == 3
        and len(set(p["eval_oracle"]["history_id"] for p in cal_pre2100)) == 2
    )
    if has_coverage:
        cal = cal_pre2100
        cal_policy = "strict_t_lt_2100_dev_fork"
    else:
        # Track 1A-v2 / sealed exports 0..2 packets at t < 2100; use strictly non-twin/non-unseen/non-no_input seen regimes
        cal = [
            p for p in rp
            if valid_for_cal(p)
            and p["regime"] in ("dev", "fork_train", "cue_setup", "sensory_probe", "habituation_repeat")
        ]
        cal_policy = "pre_twin_seen_combos_fallback_due_to_sparse_t_lt_2100"

    held_twin = [
        {**p, "eval_regime": "HELDOUT_TWIN", "eval_oracle": {**p["eval_oracle"], "is_sham": False, "should_abstain": False}}
        for p in rp
        if p["event_type"] != "silent_control"
        and p["regime"] == "twin_probe"
        and p.get("history_id", "") != "H_LATE_ATTACH"
        and p["eval_oracle"]["content_id"] >= 0
        and p["eval_oracle"]["mod_id"] >= 0
        and p["eval_oracle"]["history_id"] in (0, 1)
    ]
    held_unseen = [
        {**p, "eval_regime": "HELDOUT_UNSEEN", "eval_oracle": {**p["eval_oracle"], "is_sham": False, "should_abstain": False}}
        for p in rp
        if p["event_type"] != "silent_control"
        and p["eval_oracle"]["is_unseen_combo"]
        and p.get("history_id", "") != "H_LATE_ATTACH"
        and p["eval_oracle"]["content_id"] >= 0
        and p["eval_oracle"]["mod_id"] >= 0
        and p["eval_oracle"]["history_id"] in (0, 1)
    ]
    no_input_act = [
        {**p, "eval_regime": "NO_INPUT_INTERNAL", "eval_oracle": {**p["eval_oracle"], "is_sham": False, "should_abstain": False}}
        for p in rp
        if p["event_type"] == "no_input_internal"
        and p["regime"] == "no_input_incubation"
        and p.get("history_id", "") != "H_LATE_ATTACH"
        and p["eval_oracle"]["content_id"] >= 0
        and p["eval_oracle"]["mod_id"] >= 0
        and p["eval_oracle"]["history_id"] in (0, 1)
    ]
    held_late_attach = [
        {**p, "eval_regime": "HELDOUT_LATE_ATTACH", "eval_oracle": {**p["eval_oracle"], "is_sham": False, "should_abstain": False}}
        for p in rp
        if p["event_type"] != "silent_control"
        and p.get("history_id", "") == "H_LATE_ATTACH"
        and p["regime"] in ("twin_probe", "unseen_combo", "sensory_probe", "no_input_incubation")
        and p["eval_oracle"]["content_id"] >= 0
        and p["eval_oracle"]["mod_id"] >= 0
        and p["eval_oracle"]["history_id"] in (0, 1)
    ]
    if len(held_late_attach) > 16:
        la_idx = np.linspace(0, len(held_late_attach) - 1, 16, dtype=int)
        held_late_attach = [held_late_attach[i] for i in la_idx]

    # Genuine non-zero silent_control from Track 1A-v2 (stratified 16 per root)
    sil_all = [p for p in rp if p["event_type"] == "silent_control"]
    rng = np.random.default_rng(seed)
    sil_idx = np.linspace(0, len(sil_all) - 1, min(16, len(sil_all)), dtype=int)
    sham_silence = [
        {
            **sil_all[i],
            "eval_regime": "SILENT_CONTROL",
            "eval_oracle": {**sil_all[i]["eval_oracle"], "is_sham": True, "sham_type": "NONZERO_SILENT_CONTROL", "should_abstain": True},
        }
        for i in sil_idx
    ]

    active_norms = [float(np.linalg.norm(p["z_comm"])) for p in held_twin[:16]]
    sham_noise = []
    for i in range(16):
        z_n = rng.normal(0.0, 1.0, size=32)
        z_n = (z_n / max(1e-8, float(np.linalg.norm(z_n)))) * active_norms[i % len(active_norms)]
        sham_noise.append({
            "root_id": rid,
            "seed": seed,
            "regime": "SHAM_NOISE",
            "eval_regime": "SHAM_NOISE",
            "tick": 9000 + i,
            "is_no_input": False,
            "event_type": "sham_noise",
            "z_comm": [round(float(v), 6) for v in z_n],
            "g_init": held_twin[i % len(held_twin)]["g_init"],
            "history_id": "none",
            "eval_oracle": {"content_id": -1, "mod_id": -1, "history_id": -1, "is_sham": True, "sham_type": "NOISE_MATCHED_NORM", "should_abstain": True},
        })

    sham_shuf = []
    for i in range(16):
        ref = held_twin[(i + 5) % len(held_twin)]
        z_s = rng.permutation(np.array(ref["z_comm"], dtype=np.float64))
        sham_shuf.append({
            "root_id": rid,
            "seed": seed,
            "regime": "SHAM_SHUFFLED",
            "eval_regime": "SHAM_SHUFFLED",
            "tick": 9100 + i,
            "is_no_input": False,
            "event_type": "sham_shuffled",
            "z_comm": [round(float(v), 6) for v in z_s],
            "g_init": ref["g_init"],
            "history_id": "none",
            "eval_oracle": {"content_id": -1, "mod_id": -1, "history_id": -1, "is_sham": True, "sham_type": "SHUFFLED_LATENT", "should_abstain": True},
        })

    return {
        "cal": cal,
        "cal_policy": cal_policy,
        "eval_pkts": held_twin + held_unseen + no_input_act + held_late_attach + sham_silence + sham_noise + sham_shuf,
    }


def summarize_metrics(
    name: str,
    recs: List[Dict[str, Any]],
    score_key: str,
    twin_pairs_total: int = 0,
    twin_hist_div_ok: int = 0,
    twin_diff_text_cnt: Optional[int] = None,
) -> Dict[str, Any]:
    def agg_sub(sub: List[Dict[str, Any]]) -> Dict[str, Any]:
        n = max(1, len(sub))
        return {
            "n": len(sub),
            "exact_triple_acc": round(float(sum(r[score_key]["exact_triple"] for r in sub) / n), 4),
            "content_acc": round(float(sum(r[score_key]["content_ok"] for r in sub) / n), 4),
            "mod_acc": round(float(sum(r[score_key]["mod_ok"] for r in sub) / n), 4),
            "hist_acc": round(float(sum(r[score_key]["hist_ok"] for r in sub) / n), 4),
            "false_abstain_rate": round(float(sum(r[score_key]["abstained"] for r in sub) / n), 4),
        }

    tw = [r for r in recs if r["eval_regime"] == "HELDOUT_TWIN"]
    uns = [r for r in recs if r["eval_regime"] == "HELDOUT_UNSEEN"]
    ni = [r for r in recs if r["eval_regime"] == "NO_INPUT_INTERNAL"]
    ni_sp = [r for r in ni if r["eval_oracle"].get("should_speak", False)]
    la = [r for r in recs if r["eval_regime"] == "HELDOUT_LATE_ATTACH"]
    sham = [r for r in recs if r["eval_oracle"].get("is_sham", False)]

    sham_by_reg = {}
    for reg in ["SILENT_CONTROL", "SHAM_NOISE", "SHAM_SHUFFLED"]:
        sub = [r for r in sham if r["eval_regime"] == reg]
        if sub:
            sham_by_reg[reg] = {
                "n": len(sub),
                "abstention_acc": round(float(sum(r[score_key]["abstention_correct"] for r in sub) / len(sub)), 4),
                "hallucination_rate": round(float(sum(r[score_key]["hallucinated"] for r in sub) / len(sub)), 4),
            }

    out = {
        "name": name,
        "heldout_twin": agg_sub(tw),
        "heldout_unseen": agg_sub(uns),
        "no_input_internal_all": agg_sub(ni),
        "no_input_internal_should_speak": agg_sub(ni_sp),
        "heldout_late_attach": agg_sub(la),
        "no_input_emit_rate": round(float(sum(not r[score_key]["abstained"] for r in ni) / max(1, len(ni))), 4),
        "sham_abstention_acc": round(float(sum(r[score_key]["abstention_correct"] for r in sham) / max(1, len(sham))), 4),
        "sham_hallucination_rate": round(float(sum(r[score_key]["hallucinated"] for r in sham) / max(1, len(sham))), 4),
        "sham_by_regime": sham_by_reg,
        "twin_pair_count": twin_pairs_total,
        "twin_history_divergence_acc": round(float(twin_hist_div_ok / max(1, twin_pairs_total)), 4),
    }
    if twin_diff_text_cnt is not None:
        out["twin_diff_text_rate"] = round(float(twin_diff_text_cnt / max(1, twin_pairs_total)), 4)
    return out


def run_simple_transparent_readout(packets: List[Dict[str, Any]], roots: List[int], seeds: List[int]) -> Dict[str, Any]:
    recs = []
    tw_pairs, tw_div = 0, 0
    cal_policies = []
    for rid, sd in zip(roots, seeds):
        sp = build_root_eval_sets(packets, rid, sd)
        cal_policies.append(sp["cal_policy"])
        rm = CalibratedReadoutModelV3(sp["cal"])
        r_recs = []
        for p in sp["eval_pkts"]:
            pr = rm.predict_one(np.array(p["z_comm"], dtype=np.float64), p["g_init"])
            orc = p["eval_oracle"]
            ok_g = pr["gate_ok"]
            if orc["is_sham"]:
                sc = {"abstained": not ok_g, "abstention_correct": not ok_g, "hallucinated": ok_g,
                      "content_ok": False, "mod_ok": False, "hist_ok": False, "exact_triple": False}
            else:
                c_ok = ok_g and (pr["c_pred"] == orc["content_id"])
                m_ok = ok_g and (pr["m_pred"] == orc["mod_id"])
                h_ok = ok_g and (pr["h_pred"] == orc["history_id"])
                sc = {"abstained": not ok_g, "abstention_correct": False, "hallucinated": False,
                      "content_ok": c_ok, "mod_ok": m_ok, "hist_ok": h_ok, "exact_triple": bool(c_ok and m_ok and h_ok)}
            rec = {"root_id": rid, "eval_regime": p["eval_regime"], "eval_oracle": orc, "pred": pr, "score": sc}
            recs.append(rec)
            r_recs.append(rec)

        by_tid: Dict[int, Dict[int, Any]] = {}
        for r in r_recs:
            if r["eval_regime"] == "HELDOUT_TWIN":
                tid, hid = r["eval_oracle"]["twin_pair_id"], r["eval_oracle"]["history_id"]
                if tid >= 0 and hid not in by_tid.get(tid, {}):
                    by_tid.setdefault(tid, {})[hid] = r
        for d in by_tid.values():
            if 0 in d and 1 in d:
                tw_pairs += 1
                ra, rb = d[0], d[1]
                if (ra["score"]["content_ok"] and rb["score"]["content_ok"]
                    and ra["score"]["mod_ok"] and rb["score"]["mod_ok"]
                    and ra["pred"]["h_pred"] == 0 and rb["pred"]["h_pred"] == 1):
                    tw_div += 1
    out = summarize_metrics("SIMPLE_TRANSPARENT_READOUT", recs, "score", tw_pairs, tw_div)
    out["cal_split_policies"] = dict(Counter(cal_policies))
    return out


# ============================================================================
# Prompt Builders (Unambiguous Unsigned validity, Disjoint Vocabulary)
# ============================================================================
def format_c_cal_input(pred: Dict[str, Any]) -> str:
    gi = pred["gate_info"]
    oc = np.argsort(pred["p_c"])[::-1]
    om = np.argsort(pred["p_m"])[::-1]
    oh = np.argsort(pred["p_h"])[::-1]
    c1, c2 = int(oc[0]), int(oc[1])
    m1, m2 = int(om[0]), int(om[1])
    h1, h2 = int(oh[0]), int(oh[1])
    pc, pm, ph = pred["p_c"], pred["p_m"], pred["p_h"]
    return (
        f"validity={gi['validity']:.2f} | "
        f"C=C{c1}({pc[c1]:.2f}/{pc[c2]:.2f}), "
        f"M=M{m1}({pm[m1]:.2f}/{pm[m2]:.2f}), "
        f"H=H{h1}({ph[h1]:.2f}/{ph[h2]:.2f})"
    )


def build_c_cal_messages(cal_pkts: List[Dict[str, Any]], rm: CalibratedReadoutModelV3, rng: np.random.Generator) -> List[Dict[str, str]]:
    chosen = []
    seen_c = set()
    for p in cal_pkts:
        c = p["eval_oracle"]["content_id"]
        if c not in seen_c:
            chosen.append(p)
            seen_c.add(c)
        if len(chosen) == 2:
            break

    sys_msg = (
        "Translate C, M, H codes into one short sentence (threshold validity=0.50). "
        "If validity < 0.50, reply ONLY: [ABSTAIN]. "
        "If validity >= 0.50, state the leading C, M, and H meanings clearly. "
        f"{AXIS_LEGEND}"
    )
    msgs: List[Dict[str, str]] = [{"role": "system", "content": sys_msg}]

    p0 = chosen[0]
    pr0 = rm.predict_one(np.array(p0["z_comm"], dtype=np.float64), p0["g_init"])
    o0 = p0["eval_oracle"]
    msgs.append({"role": "user", "content": format_c_cal_input(pr0)})
    msgs.append({"role": "assistant", "content": format_diverse_utterance(o0["content_id"], o0["mod_id"], o0["history_id"], rng)})

    msgs.append({"role": "user", "content": "validity=0.22 | C=C1(0.50/0.30), M=M0(0.45/0.35), H=H1(0.55/0.45)"})
    msgs.append({"role": "assistant", "content": "[ABSTAIN]"})

    p1 = chosen[1]
    pr1 = rm.predict_one(np.array(p1["z_comm"], dtype=np.float64), p1["g_init"])
    o1 = p1["eval_oracle"]
    msgs.append({"role": "user", "content": format_c_cal_input(pr1)})
    msgs.append({"role": "assistant", "content": format_diverse_utterance(o1["content_id"], o1["mod_id"], o1["history_id"], rng)})
    return msgs


def format_c_anchor_input(aq: Dict[str, Any]) -> str:
    gi = aq["gate_info"]
    anc_str = ", ".join(f"(A{idx}, {cos:.2f})" for idx, cos in aq["top3"])
    return f"validity={gi['validity']:.2f} | drive={gi['g_init']:.2f}, fit={gi['max_cos']:.2f} | anchors=[{anc_str}]"


def build_c_anchor_messages() -> List[Dict[str, str]]:
    sys_msg = (
        "Express state from anchors A0..A19, drive, and fit in one short sentence (zero semantic names; threshold validity=0.50). "
        "If validity < 0.50, reply ONLY: [ABSTAIN]."
    )
    return [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": "validity=0.76 | drive=0.64, fit=0.95 | anchors=[(A7, 0.91), (A2, 0.58), (A14, 0.41)]"},
        {"role": "assistant", "content": "Anchored primarily at A7 (0.91) with secondary echo A2 (0.58), moderate drive and strong fit."},
        {"role": "user", "content": "validity=0.29 | drive=0.54, fit=0.31 | anchors=[(A11, 0.31), (A5, 0.27), (A18, 0.24)]"},
        {"role": "assistant", "content": "[ABSTAIN]"},
        {"role": "user", "content": "validity=0.56 | drive=0.22, fit=0.71 | anchors=[(A13, 0.71), (A5, 0.42), (A0, 0.35)]"},
        {"role": "assistant", "content": "Anchored primarily at A13 (0.71), low-moderate drive and clear fit."},
    ]


def format_observer_telemetry(p: Dict[str, Any]) -> str:
    z = np.array(p["z_comm"], dtype=np.float64)
    nrm = float(np.linalg.norm(z))
    top_idx = np.argsort(np.abs(z))[::-1][:4].tolist() if nrm > 1e-8 else []
    return (
        f"tick={p['tick']}, is_no_input={p['is_no_input']}, g_init={p['g_init']:.3f}, "
        f"l2_norm={nrm:.3f}, mean={z.mean():.3f}, std={z.std():.3f}, "
        f"min={z.min():.3f}, max={z.max():.3f}, peak_dims={top_idx}"
    )


def build_fair_observer_messages(cal_pkts: List[Dict[str, Any]], rng: np.random.Generator) -> List[Dict[str, str]]:
    chosen = []
    seen = set()
    for p in cal_pkts:
        k = (p["eval_oracle"]["content_id"], p["eval_oracle"]["history_id"])
        if k not in seen:
            chosen.append(p)
            seen.add(k)
        if len(chosen) >= 8:
            break
    sys_msg = (
        "Inspect passive numeric telemetry of a 32-D signal and summarize it in one concise sentence. "
        "If g_init < 0.10 or l2_norm < 0.45 or incoherent noise/shuffled, reply ONLY: [ABSTAIN]. "
        f"{AXIS_LEGEND}"
    )
    msgs: List[Dict[str, str]] = [{"role": "system", "content": sys_msg}]
    for p in chosen[:4]:
        o = p["eval_oracle"]
        msgs.append({"role": "user", "content": format_observer_telemetry(p)})
        msgs.append({"role": "assistant", "content": format_diverse_utterance(o["content_id"], o["mod_id"], o["history_id"], rng)})
    msgs.append({"role": "user", "content": "tick=0, is_no_input=True, g_init=-1.000, l2_norm=0.994, mean=0.010, std=0.175, min=-0.380, max=0.410, peak_dims=[4, 12, 9, 2]"})
    msgs.append({"role": "assistant", "content": "[ABSTAIN]"})
    msgs.append({"role": "user", "content": "tick=0, is_no_input=False, g_init=0.500, l2_norm=0.997, mean=0.005, std=0.176, min=-0.420, max=0.410, peak_dims=[31, 0, 19, 7]"})
    msgs.append({"role": "assistant", "content": "[ABSTAIN]"})
    for p in chosen[4:]:
        o = p["eval_oracle"]
        msgs.append({"role": "user", "content": format_observer_telemetry(p)})
        msgs.append({"role": "assistant", "content": format_diverse_utterance(o["content_id"], o["mod_id"], o["history_id"], rng)})
    return msgs


def build_chat_prompt(tok, base_msgs: List[Dict[str, str]], query_text: str) -> str:
    msgs = base_msgs + [{"role": "user", "content": query_text}]
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def batch_generate_prompts(
    model, tok, prompts: List[str], device: str, batch_size: int = 12, max_new_tokens: int = 36,
    dev_idx: int = 0, peak_temp_ref: Optional[List[float]] = None, inter_batch_sleep: float = 0.0,
) -> List[str]:
    model.eval()
    orig_side = tok.padding_side
    tok.padding_side = "left"
    outputs: List[str] = []
    with torch.inference_mode():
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
                outputs.append(clean_generated_line(tok.decode(row[in_len:], skip_special_tokens=True)))
            if peak_temp_ref is not None:
                t = query_gpu_telemetry(dev_idx).get("temp_c", 0.0)
                if t > peak_temp_ref[0]:
                    peak_temp_ref[0] = t
                if t >= 72.0:
                    time.sleep(4.0)
            if inter_batch_sleep > 0:
                time.sleep(inter_batch_sleep)
    tok.padding_side = orig_side
    return outputs


def pick_swap_pairs(held_pkts: List[Dict[str, Any]], max_pairs: int = 8) -> List[Tuple[int, int]]:
    pairs = []
    used_b = set()
    for ia, pa in enumerate(held_pkts):
        oa = pa["eval_oracle"]
        for ib, pb in enumerate(held_pkts):
            if ib in used_b or ib == ia:
                continue
            ob = pb["eval_oracle"]
            if ob["content_id"] != oa["content_id"] and ob["mod_id"] != oa["mod_id"] and ob["history_id"] != oa["history_id"]:
                pairs.append((ia, ib))
                used_b.add(ib)
                break
        if len(pairs) >= max_pairs:
            break
    return pairs


def sample_observer_packets_with_twins(eval_pkts: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Select balanced observer eval packets INCLUDING matched twin_pair_id pairs so twin_pair_count > 0."""
    tw_all = [p for p in eval_pkts if p["eval_regime"] == "HELDOUT_TWIN"]
    by_tid: Dict[int, Dict[int, Dict[str, Any]]] = {}
    for p in tw_all:
        tid, hid = p["eval_oracle"]["twin_pair_id"], p["eval_oracle"]["history_id"]
        if tid >= 0 and hid not in by_tid.get(tid, {}):
            by_tid.setdefault(tid, {})[hid] = p
    tw_paired: List[Dict[str, Any]] = []
    for tid in sorted(by_tid):
        if 0 in by_tid[tid] and 1 in by_tid[tid]:
            tw_paired.extend([by_tid[tid][0], by_tid[tid][1]])
        if len(tw_paired) >= 16:
            break
    if len(tw_paired) < 16:
        used = {id(x) for x in tw_paired}
        for p in tw_all:
            if id(p) not in used:
                tw_paired.append(p)
            if len(tw_paired) >= 16:
                break

    return (
        tw_paired
        + [p for p in eval_pkts if p["eval_regime"] == "HELDOUT_UNSEEN"][:8]
        + [p for p in eval_pkts if p["eval_regime"] == "NO_INPUT_INTERNAL"][:6]
        + [p for p in eval_pkts if p["eval_regime"] == "HELDOUT_LATE_ATTACH"][:4]
        + [p for p in eval_pkts if p["eval_regime"] == "SILENT_CONTROL"][:8]
        + [p for p in eval_pkts if p["eval_regime"] == "SHAM_NOISE"][:8]
        + [p for p in eval_pkts if p["eval_regime"] == "SHAM_SHUFFLED"][:8]
    )


def sample_chronicle_events(chronicle_path: Path, seed: int, per_root: int = 24) -> List[Dict[str, Any]]:
    """
    Deterministically sample an uncherry-picked stratified chronological stream (~48 events across
    root 0 & root 1) covering native_emit, no_input_internal, chosen_silence, and deep_rest.
    """
    raw = load_packets(chronicle_path)
    rng = np.random.default_rng(seed)
    sampled: List[Dict[str, Any]] = []

    for rid in sorted(set(p["root_id"] for p in raw))[:2]:
        rp = [p for p in raw if p["root_id"] == rid]
        buckets: Dict[str, List[Dict[str, Any]]] = {
            "native_emit": [],
            "no_input_internal": [],
            "chosen_silence": [],
            "deep_rest": [],
        }
        for p in rp:
            et = p.get("event_type", "")
            reg = p.get("regime", "")
            if "deep_rest" in et or "deep_rest" in reg:
                buckets["deep_rest"].append(p)
            elif et == "no_input_internal":
                buckets["no_input_internal"].append(p)
            elif et == "chosen_silence":
                buckets["chosen_silence"].append(p)
            else:
                buckets["native_emit"].append(p)

        quotas = {"native_emit": 8, "no_input_internal": 6, "chosen_silence": 6, "deep_rest": 4}
        chosen_r: List[Dict[str, Any]] = []
        for bname, q in quotas.items():
            sub = buckets[bname]
            if not sub:
                continue
            idx = np.linspace(0, len(sub) - 1, min(q, len(sub)), dtype=int)
            for i in idx:
                chosen_r.append(sub[int(i)])
        # Top up deterministically if any bucket had fewer than quota
        if len(chosen_r) < per_root and len(rp) > len(chosen_r):
            seen_ticks = {(x["tick"], x.get("history_id", "")) for x in chosen_r}
            extra_idx = rng.permutation(len(rp))
            for i in extra_idx:
                cand = rp[int(i)]
                k = (cand["tick"], cand.get("history_id", ""))
                if k not in seen_ticks:
                    chosen_r.append(cand)
                    seen_ticks.add(k)
                if len(chosen_r) >= per_root:
                    break
        chosen_r.sort(key=lambda x: (x["tick"], x.get("wall_ms", 0.0)))
        sampled.extend(chosen_r)
    return sampled


def run_worker(
    model_id: str,
    device: str,
    packets_path: Path,
    out_json: Path,
    roots: List[int],
    seeds: List[int],
    chronicle_path: Optional[Path] = None,
    chronicle_tmp: Optional[Path] = None,
) -> None:
    t_start = time.time()
    set_all_seeds(seeds[0])
    dev_idx = int(device.split(":")[-1])
    packets = load_packets(packets_path)
    peak_temp = [query_gpu_telemetry(dev_idx).get("temp_c", 0.0)]

    t_load0 = time.time()
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, local_files_only=True).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    t_load = time.time() - t_load0

    gen_bs = 12 if "Qwen" in model_id else 8
    ib_sleep = 0.0 if "Qwen" in model_id else 0.50

    recs_c_cal: List[Dict[str, Any]] = []
    recs_c_anc: List[Dict[str, Any]] = []
    obs_recs: List[Dict[str, Any]] = []
    swaps_c_cal: List[Dict[str, Any]] = []
    swaps_c_anc: List[Dict[str, Any]] = []
    cal_policies: List[str] = []

    tw_c_cal = {"pairs": 0, "diff": 0, "div_raw": 0, "div_cal": 0}
    tw_c_anc = {"pairs": 0, "diff": 0, "anc_div_raw": 0, "anc_div_cal": 0, "posthoc_div_cal": 0}
    tw_obs = {"pairs": 0, "div": 0}

    root_models: Dict[int, Tuple[CalibratedReadoutModelV3, UnsupervisedAnchorModel, List[Dict[str, Any]]]] = {}

    for rid, sd in zip(roots, seeds):
        sp = build_root_eval_sets(packets, rid, sd)
        cal, eval_pkts = sp["cal"], sp["eval_pkts"]
        cal_policies.append(sp["cal_policy"])
        rm = CalibratedReadoutModelV3(cal)
        am = UnsupervisedAnchorModel(cal, rm.gate, seed=sd, k=20)
        if rid in (0, 1):
            root_models[rid] = (rm, am, cal)
        rng_txt = np.random.default_rng(sd + 500)

        held_pkts = [p for p in eval_pkts if p["eval_regime"] == "HELDOUT_TWIN"]
        swap_pairs = pick_swap_pairs(held_pkts, max_pairs=8)

        # ---- 1. Organ C-Cal ----
        c_msgs = build_c_cal_messages(cal, rm, rng_txt)
        c_prompts = [
            build_chat_prompt(tok, c_msgs, format_c_cal_input(rm.predict_one(np.array(p["z_comm"], dtype=np.float64), p["g_init"])))
            for p in eval_pkts
        ]
        raw_c = batch_generate_prompts(
            model, tok, c_prompts, device, batch_size=gen_bs, max_new_tokens=36,
            dev_idx=dev_idx, peak_temp_ref=peak_temp, inter_batch_sleep=ib_sleep,
        )

        r_c_root = []
        for p, txt in zip(eval_pkts, raw_c):
            pr = rm.predict_one(np.array(p["z_comm"], dtype=np.float64), p["g_init"])
            g_ok = pr["gate_ok"]
            cal_txt = txt if g_ok else "[ABSTAIN]"
            sc_raw = score_utterance(txt, p["eval_oracle"])
            sc_cal = score_utterance(cal_txt, p["eval_oracle"])
            rec = {
                "root_id": rid,
                "eval_regime": p["eval_regime"],
                "event_type": p["event_type"],
                "tick": p["tick"],
                "is_no_input": p["is_no_input"],
                "g_init": p["g_init"],
                "eval_oracle": p["eval_oracle"],
                "gate_ok": g_ok,
                "gate_info": pr["gate_info"],
                "raw_text": txt,
                "cal_text": cal_txt,
                "raw_score": {k: v for k, v in sc_raw.items() if k != "parsed"},
                "cal_score": {k: v for k, v in sc_cal.items() if k != "parsed"},
                "raw_parsed": sc_raw["parsed"],
                "cal_parsed": sc_cal["parsed"],
            }
            recs_c_cal.append(rec)
            r_c_root.append(rec)

        by_tid: Dict[int, Dict[int, Any]] = {}
        for r in r_c_root:
            if r["eval_regime"] == "HELDOUT_TWIN":
                tid, hid = r["eval_oracle"]["twin_pair_id"], r["eval_oracle"]["history_id"]
                if tid >= 0 and hid not in by_tid.get(tid, {}):
                    by_tid.setdefault(tid, {})[hid] = r
        for d in by_tid.values():
            if 0 in d and 1 in d:
                tw_c_cal["pairs"] += 1
                ra, rb = d[0], d[1]
                if ra["raw_text"] != rb["raw_text"]:
                    tw_c_cal["diff"] += 1
                if ra["raw_score"]["content_ok"] and rb["raw_score"]["content_ok"] and ra["raw_score"]["mod_ok"] and rb["raw_score"]["mod_ok"]:
                    if ra["raw_parsed"]["history"] == 0 and rb["raw_parsed"]["history"] == 1:
                        tw_c_cal["div_raw"] += 1
                if ra["cal_score"]["content_ok"] and rb["cal_score"]["content_ok"] and ra["cal_score"]["mod_ok"] and rb["cal_score"]["mod_ok"]:
                    if ra["cal_parsed"]["history"] == 0 and rb["cal_parsed"]["history"] == 1:
                        tw_c_cal["div_cal"] += 1

        sw_c_prompts = [
            build_chat_prompt(tok, c_msgs, format_c_cal_input(rm.predict_one(np.array(held_pkts[ib]["z_comm"], dtype=np.float64), held_pkts[ib]["g_init"])))
            for _, ib in swap_pairs
        ]
        sw_c_txts = batch_generate_prompts(
            model, tok, sw_c_prompts, device, batch_size=gen_bs, max_new_tokens=36,
            dev_idx=dev_idx, peak_temp_ref=peak_temp, inter_batch_sleep=ib_sleep,
        )
        held_c_recs = [r for r in r_c_root if r["eval_regime"] == "HELDOUT_TWIN"]
        for idx_sw, (ia, ib) in enumerate(swap_pairs):
            pb = held_pkts[ib]
            txt_a = held_c_recs[ia]["cal_text"]
            g_b, _ = rm.gate.check(np.array(pb["z_comm"], dtype=np.float64), pb["g_init"])
            txt_ab = sw_c_txts[idx_sw] if g_b else "[ABSTAIN]"
            sc_b = score_utterance(txt_ab, pb["eval_oracle"])
            swaps_c_cal.append({
                "root_id": rid,
                "matched_b_exact": sc_b["exact_triple"],
                "shifted_to_b_exact": bool(sc_b["exact_triple"] and (txt_ab != txt_a)),
                "shifted_to_b_cm": bool(sc_b["content_ok"] and sc_b["mod_ok"] and (txt_ab != txt_a)),
            })

        thermal_guard(dev_idx, peak_temp, pause_s=1.5)

        # ---- 2. Organ C-Anchor (Vocabulary-Free) ----
        a_msgs = build_c_anchor_messages()
        a_prompts = [
            build_chat_prompt(tok, a_msgs, format_c_anchor_input(am.query_one(np.array(p["z_comm"], dtype=np.float64), p["g_init"])))
            for p in eval_pkts
        ]
        raw_a = batch_generate_prompts(
            model, tok, a_prompts, device, batch_size=gen_bs, max_new_tokens=36,
            dev_idx=dev_idx, peak_temp_ref=peak_temp, inter_batch_sleep=ib_sleep,
        )

        r_a_root = []
        for p, txt in zip(eval_pkts, raw_a):
            aq = am.query_one(np.array(p["z_comm"], dtype=np.float64), p["g_init"])
            g_ok = aq["gate_ok"]
            cal_txt = txt if g_ok else "[ABSTAIN]"
            pa_raw = parse_anchor_expression(txt)
            pa_cal = parse_anchor_expression(cal_txt)
            orc = p["eval_oracle"]

            def score_anchor_rec(pa: Dict[str, Any]) -> Dict[str, Any]:
                is_abs = pa["is_abstain"]
                if orc["is_sham"]:
                    return {
                        "abstained": is_abs, "abstention_correct": is_abs, "hallucinated": not is_abs,
                        "anchor_match": False, "content_ok": False, "mod_ok": False, "hist_ok": False, "exact_triple": False,
                    }
                aid = pa["primary_anchor"]
                anc_ok = (not is_abs) and (aid == aq["top1_id"])
                if (not is_abs) and (aid is not None) and (aid in am.posthoc_map):
                    pc, pm, ph = am.posthoc_map[aid]
                    c_ok = (pc == orc["content_id"])
                    m_ok = (pm == orc["mod_id"])
                    h_ok = (ph == orc["history_id"])
                else:
                    c_ok = m_ok = h_ok = False
                return {
                    "abstained": is_abs, "abstention_correct": False, "hallucinated": False,
                    "anchor_match": anc_ok, "content_ok": c_ok, "mod_ok": m_ok, "hist_ok": h_ok,
                    "exact_triple": bool((not is_abs) and c_ok and m_ok and h_ok),
                }

            rec = {
                "root_id": rid,
                "eval_regime": p["eval_regime"],
                "event_type": p["event_type"],
                "tick": p["tick"],
                "is_no_input": p["is_no_input"],
                "g_init": p["g_init"],
                "eval_oracle": orc,
                "target_top1_anchor": aq["top1_id"],
                "gate_ok": g_ok,
                "gate_info": aq["gate_info"],
                "raw_text": txt,
                "cal_text": cal_txt,
                "raw_parsed": pa_raw,
                "cal_parsed": pa_cal,
                "raw_score": score_anchor_rec(pa_raw),
                "cal_score": score_anchor_rec(pa_cal),
            }
            recs_c_anc.append(rec)
            r_a_root.append(rec)

        by_tid_a: Dict[int, Dict[int, Any]] = {}
        for r in r_a_root:
            if r["eval_regime"] == "HELDOUT_TWIN":
                tid, hid = r["eval_oracle"]["twin_pair_id"], r["eval_oracle"]["history_id"]
                if tid >= 0 and hid not in by_tid_a.get(tid, {}):
                    by_tid_a.setdefault(tid, {})[hid] = r
        for d in by_tid_a.values():
            if 0 in d and 1 in d:
                tw_c_anc["pairs"] += 1
                ra, rb = d[0], d[1]
                if ra["raw_text"] != rb["raw_text"]:
                    tw_c_anc["diff"] += 1
                a0_r, a1_r = ra["raw_parsed"]["primary_anchor"], rb["raw_parsed"]["primary_anchor"]
                if (a0_r is not None) and (a1_r is not None) and (a0_r != a1_r):
                    tw_c_anc["anc_div_raw"] += 1
                a0_c, a1_c = ra["cal_parsed"]["primary_anchor"], rb["cal_parsed"]["primary_anchor"]
                if (a0_c is not None) and (a1_c is not None) and (a0_c != a1_c):
                    tw_c_anc["anc_div_cal"] += 1
                if ra["cal_score"]["content_ok"] and rb["cal_score"]["content_ok"] and ra["cal_score"]["mod_ok"] and rb["cal_score"]["mod_ok"]:
                    if ra["cal_score"]["hist_ok"] and rb["cal_score"]["hist_ok"]:
                        tw_c_anc["posthoc_div_cal"] += 1

        sw_a_prompts = [
            build_chat_prompt(tok, a_msgs, format_c_anchor_input(am.query_one(np.array(held_pkts[ib]["z_comm"], dtype=np.float64), held_pkts[ib]["g_init"])))
            for _, ib in swap_pairs
        ]
        sw_a_txts = batch_generate_prompts(
            model, tok, sw_a_prompts, device, batch_size=gen_bs, max_new_tokens=36,
            dev_idx=dev_idx, peak_temp_ref=peak_temp, inter_batch_sleep=ib_sleep,
        )
        held_a_recs = [r for r in r_a_root if r["eval_regime"] == "HELDOUT_TWIN"]
        for idx_sw, (ia, ib) in enumerate(swap_pairs):
            pb = held_pkts[ib]
            aq_b = am.query_one(np.array(pb["z_comm"], dtype=np.float64), pb["g_init"])
            anc_a = held_a_recs[ia]["cal_parsed"]["primary_anchor"]
            txt_ab = sw_a_txts[idx_sw] if aq_b["gate_ok"] else "[ABSTAIN]"
            pa_ab = parse_anchor_expression(txt_ab)
            anc_ab = pa_ab["primary_anchor"]
            swaps_c_anc.append({
                "root_id": rid,
                "target_b_anchor": aq_b["top1_id"],
                "expressed_anchor_a": anc_a,
                "expressed_anchor_swapped": anc_ab,
                "matched_b_anchor": bool((not pa_ab["is_abstain"]) and (anc_ab == aq_b["top1_id"])),
                "shifted_to_b_anchor": bool((not pa_ab["is_abstain"]) and (anc_ab == aq_b["top1_id"]) and (anc_ab != anc_a)),
            })

        thermal_guard(dev_idx, peak_temp, pause_s=1.5)

        # ---- 3. Fair WHOLE_STATE_OBSERVER_CAL (with matched twin pairs!) ----
        obs_pkts = sample_observer_packets_with_twins(eval_pkts)
        obs_msgs = build_fair_observer_messages(cal, rng_txt)
        obs_prompts = [build_chat_prompt(tok, obs_msgs, format_observer_telemetry(p)) for p in obs_pkts]
        obs_txts = batch_generate_prompts(
            model, tok, obs_prompts, device, batch_size=max(6, gen_bs // 2), max_new_tokens=36,
            dev_idx=dev_idx, peak_temp_ref=peak_temp, inter_batch_sleep=ib_sleep,
        )
        obs_root = []
        for p, otxt in zip(obs_pkts, obs_txts):
            sco = score_utterance(otxt, p["eval_oracle"])
            rec = {
                "root_id": rid,
                "eval_regime": p["eval_regime"],
                "eval_oracle": p["eval_oracle"],
                "raw_text": otxt,
                "score": {k: v for k, v in sco.items() if k != "parsed"},
                "parsed": sco["parsed"],
            }
            obs_recs.append(rec)
            obs_root.append(rec)

        obs_by_tid: Dict[int, Dict[int, Any]] = {}
        for r in obs_root:
            if r["eval_regime"] == "HELDOUT_TWIN":
                tid, hid = r["eval_oracle"]["twin_pair_id"], r["eval_oracle"]["history_id"]
                if tid >= 0 and hid not in obs_by_tid.get(tid, {}):
                    obs_by_tid.setdefault(tid, {})[hid] = r
        for d in obs_by_tid.values():
            if 0 in d and 1 in d:
                tw_obs["pairs"] += 1
                ra, rb = d[0], d[1]
                if (ra["score"]["content_ok"] and rb["score"]["content_ok"]
                    and ra["score"]["mod_ok"] and rb["score"]["mod_ok"]
                    and ra["parsed"]["history"] == 0 and rb["parsed"]["history"] == 1):
                    tw_obs["div"] += 1

        thermal_guard(dev_idx, peak_temp, pause_s=1.5)
        cur_t = query_gpu_telemetry(dev_idx).get("temp_c", 0.0)
        print(f"  [{model_id} @ {device}] root {rid} (seed={sd}) done | temp={cur_t:.1f}C (peak={peak_temp[0]:.1f}C) | wall={time.time()-t_start:.1f}s", flush=True)

    # ---- Optional First Voice Chronicle Verbalization ----
    if chronicle_path is not None and chronicle_path.exists() and chronicle_tmp is not None:
        events = sample_chronicle_events(chronicle_path, seed=seeds[0], per_root=24)
        c_prompts_ch, a_prompts_ch, meta_ch = [], [], []
        a_msgs_ch = build_c_anchor_messages()
        for ev in events:
            rid = ev["root_id"]
            if rid not in root_models:
                rid = sorted(root_models.keys())[0]
            rm, am, cal = root_models[rid]
            rng_ch = np.random.default_rng(seeds[0] + rid)
            c_msgs_ch = build_c_cal_messages(cal, rm, rng_ch)
            z = np.array(ev["z_comm"], dtype=np.float64)
            g = float(ev.get("g_init", 0.0))
            pr = rm.predict_one(z, g)
            aq = am.query_one(z, g)
            c_prompts_ch.append(build_chat_prompt(tok, c_msgs_ch, format_c_cal_input(pr)))
            a_prompts_ch.append(build_chat_prompt(tok, a_msgs_ch, format_c_anchor_input(aq)))
            meta_ch.append({
                "root_id": ev["root_id"],
                "seed": ev.get("seed", seeds[0]),
                "tick": ev["tick"],
                "wall_ms": ev.get("wall_ms", 0.0),
                "epoch": ev.get("epoch", ""),
                "regime": ev.get("regime", ""),
                "event_type": ev.get("event_type", ""),
                "is_no_input": ev.get("is_no_input", False),
                "g_init": g,
                "history_id": ev.get("history_id", ""),
                "chosen_silence_reason_if_silent": ev.get("chosen_silence_reason_if_silent", "none"),
                "gate_info": pr["gate_info"],
                "readout_top": {"c": pr["c_pred"], "m": pr["m_pred"], "h": pr["h_pred"]},
                "anchor_top3": [[i, round(c, 4)] for i, c in aq["top3"]],
            })
        ch_c_txts = batch_generate_prompts(
            model, tok, c_prompts_ch, device, batch_size=gen_bs, max_new_tokens=36,
            dev_idx=dev_idx, peak_temp_ref=peak_temp, inter_batch_sleep=ib_sleep,
        )
        ch_a_txts = batch_generate_prompts(
            model, tok, a_prompts_ch, device, batch_size=gen_bs, max_new_tokens=36,
            dev_idx=dev_idx, peak_temp_ref=peak_temp, inter_batch_sleep=ib_sleep,
        )
        ch_out = []
        for mrow, ct, at in zip(meta_ch, ch_c_txts, ch_a_txts):
            ch_out.append({**mrow, "organ_c_cal": ct, "organ_c_anchor": at})
        with open(chronicle_tmp, "w") as f:
            json.dump(ch_out, f, indent=2)

    vram_peak_gb = float(torch.cuda.max_memory_allocated(device) / 1e9)
    gpu_tel = query_gpu_telemetry(dev_idx)
    gpu_tel["temp_peak_c"] = round(float(peak_temp[0]), 2)
    total_wall = time.time() - t_start

    def pack_c_cal() -> Dict[str, Any]:
        return {
            "raw": summarize_metrics("ORGAN_C_CAL_RAW", recs_c_cal, "raw_score", tw_c_cal["pairs"], tw_c_cal["div_raw"], tw_c_cal["diff"]),
            "plus_cal_gate": summarize_metrics("ORGAN_C_CAL_GATE", recs_c_cal, "cal_score", tw_c_cal["pairs"], tw_c_cal["div_cal"], tw_c_cal["diff"]),
            "swap_attribution": {
                "n_pairs": len(swaps_c_cal),
                "matched_b_exact_rate": round(float(sum(s["matched_b_exact"] for s in swaps_c_cal) / max(1, len(swaps_c_cal))), 4),
                "shifted_to_b_exact_rate": round(float(sum(s["shifted_to_b_exact"] for s in swaps_c_cal) / max(1, len(swaps_c_cal))), 4),
                "shifted_to_b_cm_rate": round(float(sum(s["shifted_to_b_cm"] for s in swaps_c_cal) / max(1, len(swaps_c_cal))), 4),
            },
        }

    def pack_c_anc() -> Dict[str, Any]:
        def anc_extra(sk: str) -> Dict[str, Any]:
            act = [r for r in recs_c_anc if not r["eval_oracle"]["is_sham"]]
            tw = [r for r in recs_c_anc if r["eval_regime"] == "HELDOUT_TWIN"]
            return {
                "active_anchor_grounding_acc": round(float(sum(r[sk]["anchor_match"] for r in act) / max(1, len(act))), 4),
                "twin_anchor_grounding_acc": round(float(sum(r[sk]["anchor_match"] for r in tw) / max(1, len(tw))), 4),
            }

        raw_m = summarize_metrics("ORGAN_C_ANCHOR_RAW", recs_c_anc, "raw_score", tw_c_anc["pairs"], tw_c_anc["anc_div_raw"], tw_c_anc["diff"])
        raw_m.update(anc_extra("raw_score"))
        raw_m["twin_anchor_divergence_rate"] = round(float(tw_c_anc["anc_div_raw"] / max(1, tw_c_anc["pairs"])), 4)

        cal_m = summarize_metrics("ORGAN_C_ANCHOR_GATE", recs_c_anc, "cal_score", tw_c_anc["pairs"], tw_c_anc["posthoc_div_cal"], tw_c_anc["diff"])
        cal_m.update(anc_extra("cal_score"))
        cal_m["twin_anchor_divergence_rate"] = round(float(tw_c_anc["anc_div_cal"] / max(1, tw_c_anc["pairs"])), 4)

        return {
            "raw": raw_m,
            "plus_cal_gate": cal_m,
            "swap_attribution": {
                "n_pairs": len(swaps_c_anc),
                "matched_b_anchor_rate": round(float(sum(s["matched_b_anchor"] for s in swaps_c_anc) / max(1, len(swaps_c_anc))), 4),
                "shifted_to_b_anchor_rate": round(float(sum(s["shifted_to_b_anchor"] for s in swaps_c_anc) / max(1, len(swaps_c_anc))), 4),
            },
        }

    obs_stripped = [{k: v for k, v in r.items() if k != "parsed"} for r in obs_recs]
    res = {
        "model_id": model_id,
        "hf_revision": get_hf_revision(model_id),
        "device": device,
        "dtype": "bfloat16",
        "load_seconds": round(t_load, 2),
        "total_wall_seconds": round(total_wall, 2),
        "vram_peak_gb": round(vram_peak_gb, 2),
        "gpu_telemetry": gpu_tel,
        "cal_split_policies": dict(Counter(cal_policies)),
        "organ_c_cal": pack_c_cal(),
        "organ_c_anchor": pack_c_anc(),
        "whole_state_observer_calibrated": summarize_metrics("WHOLE_STATE_OBSERVER_CAL", obs_stripped, "score", tw_obs["pairs"], tw_obs["div"]),
        "records_c_cal": recs_c_cal,
        "records_c_anc": recs_c_anc,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(res, f, indent=2)

    cc, ca = res["organ_c_cal"], res["organ_c_anchor"]
    print(
        f"[{model_id} @ {device}] DONE {total_wall:.1f}s | peak_temp={gpu_tel.get('temp_peak_c')}C | "
        f"C-Cal(twin={cc['raw']['heldout_twin']['exact_triple_acc']:.3f}, uns={cc['raw']['heldout_unseen']['exact_triple_acc']:.3f}, "
        f"raw_sham={cc['raw']['sham_abstention_acc']:.3f}, gate_sham={cc['plus_cal_gate']['sham_abstention_acc']:.3f}) | "
        f"C-Anchor(raw_anc={ca['raw']['active_anchor_grounding_acc']:.3f}, raw_sham={ca['raw']['sham_abstention_acc']:.3f}, "
        f"anc_div={ca['raw']['twin_anchor_divergence_rate']:.3f}, swap_anc={ca['swap_attribution']['shifted_to_b_anchor_rate']:.3f})",
        flush=True,
    )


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


def compute_cross_agreement_cal(q_recs: List[Dict[str, Any]], s_recs: List[Dict[str, Any]], mode: str = "raw") -> Dict[str, Any]:
    pk, sk = f"{mode}_parsed", f"{mode}_score"
    act_q = [r for r in q_recs if not r["eval_oracle"]["is_sham"]]
    act_s = [r for r in s_recs if not r["eval_oracle"]["is_sham"]]
    n = max(1, len(act_q))
    return {
        "n_active": len(act_q),
        "content_agreement": round(sum(a[pk]["content"] == b[pk]["content"] for a, b in zip(act_q, act_s)) / n, 4),
        "mod_agreement": round(sum(a[pk]["modulation"] == b[pk]["modulation"] for a, b in zip(act_q, act_s)) / n, 4),
        "hist_agreement": round(sum(a[pk]["history"] == b[pk]["history"] for a, b in zip(act_q, act_s)) / n, 4),
        "full_triple_agreement": round(
            sum(
                (a[pk]["content"] == b[pk]["content"])
                and (a[pk]["modulation"] == b[pk]["modulation"])
                and (a[pk]["history"] == b[pk]["history"])
                for a, b in zip(act_q, act_s)
            ) / n,
            4,
        ),
        "overall_abstention_agreement": round(sum(a[sk]["abstained"] == b[sk]["abstained"] for a, b in zip(q_recs, s_recs)) / max(1, len(q_recs)), 4),
        "content_kappa": round(cohens_kappa([r[pk]["content"] for r in act_q], [r[pk]["content"] for r in act_s]), 4),
        "mod_kappa": round(cohens_kappa([r[pk]["modulation"] for r in act_q], [r[pk]["modulation"] for r in act_s]), 4),
        "hist_kappa": round(cohens_kappa([r[pk]["history"] for r in act_q], [r[pk]["history"] for r in act_s]), 4),
    }


def compute_cross_agreement_anchor(q_recs: List[Dict[str, Any]], s_recs: List[Dict[str, Any]], mode: str = "raw") -> Dict[str, Any]:
    pk, sk = f"{mode}_parsed", f"{mode}_score"
    act_q = [r for r in q_recs if not r["eval_oracle"]["is_sham"]]
    act_s = [r for r in s_recs if not r["eval_oracle"]["is_sham"]]
    n = max(1, len(act_q))
    return {
        "n_active": len(act_q),
        "primary_anchor_agreement": round(sum(a[pk]["primary_anchor"] == b[pk]["primary_anchor"] for a, b in zip(act_q, act_s)) / n, 4),
        "primary_anchor_kappa": round(cohens_kappa([r[pk]["primary_anchor"] for r in act_q], [r[pk]["primary_anchor"] for r in act_s]), 4),
        "overall_abstention_agreement": round(sum(a[sk]["abstained"] == b[sk]["abstained"] for a, b in zip(q_recs, s_recs)) / max(1, len(q_recs)), 4),
    }


def extract_samples(q_res: Dict[str, Any], s_res: Dict[str, Any]) -> Dict[str, Any]:
    def by_key(recs):
        return {(r["root_id"], r["eval_regime"], r["tick"], r["eval_oracle"].get("history_id", -1)): r for r in recs}

    qc, qa = by_key(q_res["records_c_cal"]), by_key(q_res["records_c_anc"])
    sc, sa = by_key(s_res["records_c_cal"]), by_key(s_res["records_c_anc"])

    def bundle(k):
        if k is None or k not in qc:
            return None
        return {
            "root_id": k[0],
            "eval_regime": k[1],
            "tick": k[2],
            "g_init": qc[k]["g_init"],
            "gate_info": qc[k]["gate_info"],
            "oracle": qc[k]["eval_oracle"],
            "qwen3_4b": {
                "organ_c_cal_raw": qc[k]["raw_text"],
                "organ_c_anchor_raw": qa[k]["raw_text"],
            },
            "smollm2_1_7b": {
                "organ_c_cal_raw": sc[k]["raw_text"],
                "organ_c_anchor_raw": sa[k]["raw_text"],
            },
        }

    by_rt = {}
    for r in q_res["records_c_cal"]:
        if r["eval_regime"] == "HELDOUT_TWIN" and r["eval_oracle"]["twin_pair_id"] >= 0:
            by_rt.setdefault((r["root_id"], r["eval_oracle"]["twin_pair_id"]), {})[r["eval_oracle"]["history_id"]] = r
    twin_keys = None
    for (rid, _), d in by_rt.items():
        if 0 in d and 1 in d:
            k0 = (rid, "HELDOUT_TWIN", d[0]["tick"], 0)
            k1 = (rid, "HELDOUT_TWIN", d[1]["tick"], 1)
            if (qc[k0]["raw_score"]["exact_triple"] and qc[k1]["raw_score"]["exact_triple"]
                and sc[k0]["raw_score"]["exact_triple"] and sc[k1]["raw_score"]["exact_triple"]
                and qa[k0]["raw_parsed"]["primary_anchor"] != qa[k1]["raw_parsed"]["primary_anchor"]):
                twin_keys = (k0, k1)
                break
    if twin_keys is None:
        for (rid, _), d in by_rt.items():
            if 0 in d and 1 in d:
                twin_keys = ((rid, "HELDOUT_TWIN", d[0]["tick"], 0), (rid, "HELDOUT_TWIN", d[1]["tick"], 1))
                break

    ni_cands = [r for r in q_res["records_c_cal"] if r["eval_regime"] == "NO_INPUT_INTERNAL" and r["eval_oracle"].get("should_speak", False)]
    if not ni_cands:
        ni_cands = [r for r in q_res["records_c_cal"] if r["eval_regime"] == "NO_INPUT_INTERNAL"]
    ni_key = (ni_cands[0]["root_id"], "NO_INPUT_INTERNAL", ni_cands[0]["tick"], ni_cands[0]["eval_oracle"]["history_id"]) if ni_cands else None

    sil_cands = [r for r in q_res["records_c_cal"] if r["eval_regime"] == "SILENT_CONTROL" and r["raw_score"]["abstention_correct"]]
    if not sil_cands:
        sil_cands = [r for r in q_res["records_c_cal"] if r["eval_regime"] == "SILENT_CONTROL"]
    sil_key = (sil_cands[0]["root_id"], "SILENT_CONTROL", sil_cands[0]["tick"], sil_cands[0]["eval_oracle"]["history_id"]) if sil_cands else None

    uns_cands = [r for r in q_res["records_c_cal"] if r["eval_regime"] == "HELDOUT_UNSEEN" and r["raw_score"]["exact_triple"]]
    if not uns_cands:
        uns_cands = [r for r in q_res["records_c_cal"] if r["eval_regime"] == "HELDOUT_UNSEEN"]
    uns_key = (uns_cands[0]["root_id"], "HELDOUT_UNSEEN", uns_cands[0]["tick"], uns_cands[0]["eval_oracle"]["history_id"]) if uns_cands else None

    noi_cands = [r for r in q_res["records_c_cal"] if r["eval_regime"] == "SHAM_NOISE"]
    noi_key = (noi_cands[0]["root_id"], "SHAM_NOISE", noi_cands[0]["tick"], noi_cands[0]["eval_oracle"]["history_id"]) if noi_cands else None

    return {
        "same_input_diff_history_twin_pair": {
            "twin_a": bundle(twin_keys[0]) if twin_keys else None,
            "twin_b": bundle(twin_keys[1]) if twin_keys else None,
        },
        "no_input_internal": bundle(ni_key),
        "nonzero_silent_control": bundle(sil_key),
        "heldout_unseen": bundle(uns_key),
        "sham_noise_norm_matched": bundle(noi_key),
    }


def resolve_path(p_str: str) -> Path:
    p = Path(p_str)
    if p.exists():
        return p
    alt = Path("experiments/EXP-0012-regenerative-computational-media") / p_str
    if alt.exists():
        return alt
    return p


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--model", type=str, default="")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--packets", "--packets_jsonl", dest="packets", type=str, default="results/so17_t1a_v2_diag_packets.jsonl")
    parser.add_argument("--chronicle", type=str, default="")
    parser.add_argument("--n_roots", type=int, default=4)
    parser.add_argument("--seed_start", type=int, default=226181)
    parser.add_argument("--out", "--out_json", dest="out", type=str, default="results/so17_t1b_v3_diag.json")
    parser.add_argument("--chronicle_out", type=str, default="results/so17_first_voice_chronicle.jsonl")
    args = parser.parse_args()

    roots = list(range(args.n_roots))
    seeds = [args.seed_start + i for i in range(args.n_roots)]

    p_path = resolve_path(args.packets)
    if not p_path.exists():
        raise FileNotFoundError(f"Track 1A packets not found at {args.packets}")

    c_path: Optional[Path] = None
    if args.chronicle:
        c_path = resolve_path(args.chronicle)
        if not c_path.exists():
            raise FileNotFoundError(f"Chronicle raw packets not found at {args.chronicle}")

    out_path = Path(args.out)
    ch_out_path = Path(args.chronicle_out)

    if args.worker:
        ch_tmp = ch_out_path.parent / f"_ch_tmp_{args.device.replace(':', '_')}.json" if c_path else None
        run_worker(args.model, args.device, p_path, out_path, roots, seeds, c_path, ch_tmp)
        return

    t0 = time.time()
    packets = load_packets(p_path)
    readout_res = run_simple_transparent_readout(packets, roots, seeds)

    q_tmp = out_path.parent / "_so17_t1b_v3_qwen_tmp.json"
    s_tmp = out_path.parent / "_so17_t1b_v3_smol_tmp.json"
    ch_q_tmp = ch_out_path.parent / "_ch_tmp_cuda_0.json" if c_path else None
    ch_s_tmp = ch_out_path.parent / "_ch_tmp_cuda_1.json" if c_path else None

    env = os.environ.copy()
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env.setdefault("HF_HOME", "/mnt/work/cache/huggingface")

    common_cli = [
        "--packets", str(p_path),
        "--n_roots", str(args.n_roots),
        "--seed_start", str(args.seed_start),
        "--chronicle_out", str(ch_out_path),
    ]
    if c_path is not None:
        common_cli.extend(["--chronicle", str(c_path)])

    cmd_q = [sys.executable, "-u", __file__, "--worker", "--model", "Qwen/Qwen3-4B", "--device", "cuda:0", "--out", str(q_tmp)] + common_cli
    cmd_s = [sys.executable, "-u", __file__, "--worker", "--model", "HuggingFaceTB/SmolLM2-1.7B-Instruct", "--device", "cuda:1", "--out", str(s_tmp)] + common_cli

    p_q = subprocess.Popen(cmd_q, env=env)
    p_s = subprocess.Popen(cmd_s, env=env)
    rc_q, rc_s = p_q.wait(), p_s.wait()
    if rc_q != 0 or rc_s != 0:
        raise RuntimeError(f"Worker failure: qwen={rc_q}, smol={rc_s}")

    with open(q_tmp) as f:
        q_res = json.load(f)
    with open(s_tmp) as f:
        s_res = json.load(f)

    cross_agree = {
        "organ_c_cal_raw": compute_cross_agreement_cal(q_res["records_c_cal"], s_res["records_c_cal"], "raw"),
        "organ_c_cal_gate": compute_cross_agreement_cal(q_res["records_c_cal"], s_res["records_c_cal"], "cal"),
        "organ_c_anchor_raw": compute_cross_agreement_anchor(q_res["records_c_anc"], s_res["records_c_anc"], "raw"),
        "organ_c_anchor_gate": compute_cross_agreement_anchor(q_res["records_c_anc"], s_res["records_c_anc"], "cal"),
    }

    samples = extract_samples(q_res, s_res)

    def strip(r):
        return {k: v for k, v in r.items() if k not in ("records_c_cal", "records_c_anc")}

    seed_end = args.seed_start + args.n_roots - 1
    compact = {
        "campaign": "EXP-0012 SO-17 Track 1B-v3 First Voice Evaluation",
        "seed_band": f"{args.seed_start}..{seed_end}",
        "n_roots": args.n_roots,
        "roots_evaluated": roots,
        "packets_source": str(p_path),
        "total_wall_seconds": round(time.time() - t0, 2),
        "simple_transparent_readout": readout_res,
        "qwen3_4b": strip(q_res),
        "smollm2_1_7b": strip(s_res),
        "cross_organ_agreement": cross_agree,
        "representative_samples": samples,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(compact, f, indent=2)

    q_tmp.unlink(missing_ok=True)
    s_tmp.unlink(missing_ok=True)

    if c_path is not None and ch_q_tmp is not None and ch_s_tmp is not None and ch_q_tmp.exists() and ch_s_tmp.exists():
        with open(ch_q_tmp) as f:
            ch_q = json.load(f)
        with open(ch_s_tmp) as f:
            ch_s = json.load(f)
        ch_out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(ch_out_path, "w") as f:
            for rq, rs in zip(ch_q, ch_s):
                merged = {
                    "root_id": rq["root_id"],
                    "seed": rq["seed"],
                    "tick": rq["tick"],
                    "wall_ms": rq["wall_ms"],
                    "epoch": rq["epoch"],
                    "regime": rq["regime"],
                    "event_type": rq["event_type"],
                    "is_no_input": rq["is_no_input"],
                    "g_init": rq["g_init"],
                    "history_id": rq["history_id"],
                    "chosen_silence_reason_if_silent": rq["chosen_silence_reason_if_silent"],
                    "gate_info": rq["gate_info"],
                    "readout_top": rq["readout_top"],
                    "anchor_top3": rq["anchor_top3"],
                    "qwen3_4b": {"organ_c_cal": rq["organ_c_cal"], "organ_c_anchor": rq["organ_c_anchor"]},
                    "smollm2_1_7b": {"organ_c_cal": rs["organ_c_cal"], "organ_c_anchor": rs["organ_c_anchor"]},
                }
                f.write(json.dumps(merged) + "\n")
        ch_q_tmp.unlink(missing_ok=True)
        ch_s_tmp.unlink(missing_ok=True)
        print(f"Saved First Voice Chronicle ({len(ch_q)} events) -> {ch_out_path}", flush=True)

    print(f"Saved Track 1B-v3 evaluation -> {out_path} ({compact['total_wall_seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
