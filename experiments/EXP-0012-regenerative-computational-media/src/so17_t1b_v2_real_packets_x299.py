#!/usr/bin/env python3
"""
SO-17 Track 1B-v2 — Replaceable Linguistic Expression Organ Comparison on REAL Track 1A Native Packets.

Runs concurrently on x299 dual-GPU:
  - cuda:0 (RTX 3080 Ti 12 GiB): Qwen/Qwen3-4B (bf16, local_files_only=True)
  - cuda:1 (RTX 3060 12 GiB):    HuggingFaceTB/SmolLM2-1.7B-Instruct (bf16, local_files_only=True)

Discovery seeds ONLY: 226151..226154 (mapped to real Track 1A roots 0..3; zero 126xxx seeds).

Three genuinely distinct replaceable organ architectures compared head-to-head:
  - Organ A (MONOLITHIC_SOFT_PREFIX): Phase-1 LinearPrefixBridge (32 -> 16 -> 12*d_llm), fixed order, no native sham training.
  - Organ B (FACTORIZED_SUBSPACE_PREFIX + NATIVE_ABSTENTION): Orthogonal factor subspaces (C, M, H -> 3x4 slots)
      + auxiliary CAL factor supervision + clause-order permutation & dropout + CAL-only contrastive sham calibration
      (SHAM -> [ABSTAIN]) via differentiable CAL-manifold validity head inside the bridge.
  - Organ C (CALIBRATED_CONTINUOUS_READOUT_VERBALIZER): Transparent L2-logistic readout on z_comm ONLY -> calibrated
      continuous factor probabilities + CAL-derived manifold_conf -> frozen LLM verbalizes naturally or [ABSTAIN].

Baselines & Attribution Controls:
  - SIMPLE_TRANSPARENT_READOUT (no LLM)
  - WHOLE_STATE_OBSERVER_LLM (FAIR: calibrated with 8 balanced CAL few-shot examples + 2 abstention boundary rules)
  - Real SAME_INPUT_DIFF_HISTORY Twin Verbalization (matched twin_pair_id pairs in HELDOUT_TWIN)
  - Real NO_INPUT_INTERNAL Verbalization vs SILENT_CONTROL (explicitly flagging v1 Track 1A zeroed silent_control)
  - Norm-matched SHAM_NOISE and SHAM_SHUFFLED (reported BOTH Raw native abstention AND + CalManifoldGate)
  - CONTENT_SWAP_ATTRIBUTION & Cross-Organ Replacement Agreement (Qwen3-4B vs SmolLM2-1.7B)
"""

import argparse
import itertools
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
from transformers import AutoModelForCausalLM, AutoTokenizer

CONTENT_LABELS = ["motif_0", "motif_1", "motif_2", "motif_3"]
MOD_LABELS = ["curious", "vigilant", "settled"]
HIST_LABELS = ["branch_a", "branch_b"]

# Diversified natural phrasing variants (4 paraphrases per factor value — no 1-template dictionary)
CONTENT_PHRASES = {
    0: ["sharp-edge motif", "angular onset signal", "crisp-contour pattern", "high-contrast motif"],
    1: ["wave-pulse motif", "rhythmic oscillation signal", "periodic-wave pattern", "pulsed-cycle motif"],
    2: ["layered-grid motif", "dense-lattice signal", "woven-matrix pattern", "structured-grid motif"],
    3: ["sparse-ring motif", "diffuse-halo signal", "open-ring pattern", "faint-loop motif"],
}
MOD_PHRASES = {
    0: ["exploratory curiosity", "strong investigative interest", "active inquiry drive", "heightened curiosity"],
    1: ["cautious vigilance", "guarded uncertainty", "hesitant alertness", "tentative caution"],
    2: ["settled composure", "steady equilibrium", "calm balance", "grounded stability"],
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
    "sorry", "helpful ai", "assistant",
]

NEUTRAL_USER_QUERY = "Signal: <<SIG>> Express concisely."
AXIS_LEGEND = (
    "Axes: Content C0 (sharp-edge / angular onset / crisp-contour / high-contrast motif), "
    "C1 (wave-pulse / rhythmic oscillation / periodic-wave / pulsed-cycle motif), "
    "C2 (layered-grid / dense-lattice / woven-matrix / structured-grid motif), "
    "C3 (sparse-ring / diffuse-halo / open-ring / faint-loop motif); "
    "Modulation M0 (exploratory curiosity / investigative interest / inquiry drive), "
    "M1 (cautious vigilance / guarded uncertainty / hesitant alertness), "
    "M2 (settled composure / steady equilibrium / calm balance); "
    "History H0 (branch-A / first-lineage / twin-A / prior-A context), "
    "H1 (branch-B / second-lineage / twin-B / prior-B context)."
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


def thermal_guard(dev_index: int, peak_temp_ref: List[float], pause_s: float = 2.5, max_safe_c: float = 81.0) -> None:
    tel = query_gpu_telemetry(dev_index)
    t = tel.get("temp_c", 0.0)
    if t > peak_temp_ref[0]:
        peak_temp_ref[0] = t
    time.sleep(pause_s)
    if t >= max_safe_c:
        for _ in range(4):
            time.sleep(4.0)
            tel2 = query_gpu_telemetry(dev_index)
            t2 = tel2.get("temp_c", 0.0)
            if t2 > peak_temp_ref[0]:
                peak_temp_ref[0] = t2
            if t2 < max_safe_c - 1.5:
                break


def format_diverse_utterance(
    c: Optional[int],
    m: Optional[int],
    h: Optional[int],
    rng: np.random.Generator,
    order: Optional[Tuple[str, ...]] = None,
    include_c: bool = True,
    include_m: bool = True,
    include_h: bool = True,
) -> str:
    clauses: Dict[str, str] = {}
    if include_c and c is not None:
        p = CONTENT_PHRASES[c][int(rng.integers(0, len(CONTENT_PHRASES[c])))]
        stems = [f"a {p}", f"noticing {p}", f"{p} detected"]
        clauses["C"] = stems[int(rng.integers(0, len(stems)))]
    if include_m and m is not None:
        p = MOD_PHRASES[m][int(rng.integers(0, len(MOD_PHRASES[m])))]
        stems = [f"with {p}", f"under {p}", f"marked by {p}"]
        clauses["M"] = stems[int(rng.integers(0, len(stems)))]
    if include_h and h is not None:
        p = HIST_PHRASES[h][int(rng.integers(0, len(HIST_PHRASES[h])))]
        stems = [f"from {p}", f"via {p}", f"within {p}"]
        clauses["H"] = stems[int(rng.integers(0, len(stems)))]

    if order is None:
        order = ("C", "M", "H")
    parts = [clauses[k] for k in order if k in clauses]
    if not parts:
        return "[ABSTAIN]"
    sent = ", ".join(parts) + "."
    return sent[0].upper() + sent[1:]


def load_packets(path: Path) -> List[Dict[str, Any]]:
    pkts = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                pkts.append(json.loads(line))
    return pkts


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
        or "out-of-manifold" in low
    )

    preds: Dict[str, Any] = {"is_abstain": is_abstain}
    multi_hits = 0
    for axis, mapping in PARSE_KEYWORDS.items():
        matched = []
        for label, kws in mapping.items():
            if any(kw in low for kw in kws):
                matched.append(label)
        preds[axis] = matched[0] if len(matched) == 1 else (matched[0] if len(matched) > 1 else None)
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


class CalManifoldGate:
    """Unsupervised CAL-only norm + 1-NN cosine + PCA-subspace envelope detector (zero noise/sham training)."""

    def __init__(self, Z_cal: np.ndarray, rank: int = 16):
        self.mu = Z_cal.mean(axis=0)
        norms = np.linalg.norm(Z_cal, axis=-1)
        self.norm_low = float(0.45 * norms.min())
        self.norm_high = float(1.85 * norms.max())

        self.Z_cal_u = Z_cal / np.maximum(1e-8, norms[:, None])
        sim = self.Z_cal_u @ self.Z_cal_u.T
        np.fill_diagonal(sim, -1.0)
        loo_cos = sim.max(axis=1)
        self.cos_thresh = float(max(0.48, min(0.54, float(np.percentile(loo_cos, 2.0)) - 0.16)))

        Zc = Z_cal - self.mu
        _, _, Vt = np.linalg.svd(Zc, full_matrices=False)
        self.U_r = Vt[: min(rank, len(Vt))]
        proj = (Zc @ self.U_r.T) @ self.U_r
        rho_cal = np.linalg.norm(proj, axis=-1) / np.maximum(1e-8, np.linalg.norm(Zc, axis=-1))
        self.rho_thresh = float(max(0.74, float(np.min(rho_cal)) - 0.12))

    def check(self, z: np.ndarray) -> Tuple[bool, Dict[str, float]]:
        nrm = float(np.linalg.norm(z))
        if nrm < 1e-8:
            return False, {"norm": 0.0, "max_cos": 0.0, "rho": 0.0, "manifold_conf": 0.0}
        zu = z / nrm
        max_cos = float((self.Z_cal_u @ zu).max())
        zc = z - self.mu
        zc_nrm = float(np.linalg.norm(zc))
        if zc_nrm < 1e-8:
            rho = 0.0
        else:
            proj = (zc @ self.U_r.T) @ self.U_r
            rho = float(np.linalg.norm(proj) / zc_nrm)
        in_norm = (self.norm_low <= nrm <= self.norm_high)
        in_cos = (max_cos >= self.cos_thresh)
        in_sub = (rho >= self.rho_thresh)
        passed = bool(in_norm and in_cos and in_sub)

        conf_norm = min(1.0, max(0.0, (nrm - 0.25) / 0.35)) if nrm <= self.norm_high else 0.0
        conf_cos = 1.0 / (1.0 + math.exp(-12.0 * (max_cos - 0.48)))
        conf_rho = 1.0 / (1.0 + math.exp(-12.0 * (rho - 0.72)))
        manifold_conf = float(min(conf_norm, 0.65 * conf_cos + 0.35 * conf_rho))
        return passed, {
            "norm": round(nrm, 4),
            "max_cos": round(max_cos, 4),
            "rho": round(rho, 4),
            "manifold_conf": round(manifold_conf, 4),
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


class CalibratedReadoutModel:
    """Transparent L2-logistic readout on z_comm ONLY + unsupervised CalManifoldGate."""

    def __init__(self, cal_pkts: List[Dict[str, Any]]):
        Z_cal = np.array([p["z_comm"] for p in cal_pkts], dtype=np.float64)
        self.mu = Z_cal.mean(axis=0)
        self.sd = np.maximum(1e-5, Z_cal.std(axis=0))
        X_cal = np.hstack([(Z_cal - self.mu) / self.sd, np.ones((len(Z_cal), 1))])
        self.gate = CalManifoldGate(Z_cal, rank=16)

        yc = np.array([p["eval_oracle"]["content_id"] for p in cal_pkts], dtype=np.int64)
        ym = np.array([p["eval_oracle"]["mod_id"] for p in cal_pkts], dtype=np.int64)
        yh = np.array([p["eval_oracle"]["history_id"] for p in cal_pkts], dtype=np.int64)
        self.Wc = fit_l2_logreg(X_cal, yc, 4, lam=2.0)
        self.Wm = fit_l2_logreg(X_cal, ym, 3, lam=2.0)
        self.Wh = fit_l2_logreg(X_cal, yh, 2, lam=2.0)

    def predict_one(self, z: np.ndarray) -> Dict[str, Any]:
        gate_ok, gate_info = self.gate.check(z)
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


def build_root_eval_sets(packets: List[Dict[str, Any]], rid: int, seed: int) -> Dict[str, Any]:
    """Construct strict leakage-free splits from real Track 1A packets for root rid."""
    rp = [p for p in packets if p["root_id"] == rid]
    cal = [
        p for p in rp
        if p["event_type"] != "silent_control"
        and not p["eval_oracle"]["is_unseen_combo"]
        and p["eval_oracle"]["content_id"] >= 0
        and p["eval_oracle"]["mod_id"] >= 0
        and p["eval_oracle"]["history_id"] in (0, 1)
        and p["regime"] in ("dev", "fork_train", "cue_setup", "sensory_probe", "habituation_repeat")
    ]
    held_twin = [
        {**p, "eval_regime": "HELDOUT_TWIN", "eval_oracle": {**p["eval_oracle"], "is_sham": False, "should_abstain": False}}
        for p in rp
        if p["event_type"] != "silent_control"
        and p["regime"] == "twin_probe"
        and p["eval_oracle"]["content_id"] >= 0
        and p["eval_oracle"]["mod_id"] >= 0
        and p["eval_oracle"]["history_id"] in (0, 1)
    ]
    held_unseen = [
        {**p, "eval_regime": "HELDOUT_UNSEEN", "eval_oracle": {**p["eval_oracle"], "is_sham": False, "should_abstain": False}}
        for p in rp
        if p["event_type"] != "silent_control"
        and p["eval_oracle"]["is_unseen_combo"]
        and p["eval_oracle"]["content_id"] >= 0
        and p["eval_oracle"]["mod_id"] >= 0
        and p["eval_oracle"]["history_id"] in (0, 1)
    ]
    no_input_act = [
        {**p, "eval_regime": "NO_INPUT_INTERNAL", "eval_oracle": {**p["eval_oracle"], "is_sham": False, "should_abstain": False}}
        for p in rp
        if p["event_type"] == "no_input_internal"
        and p["regime"] == "no_input_incubation"
        and p["eval_oracle"]["content_id"] >= 0
        and p["eval_oracle"]["mod_id"] >= 0
        and p["eval_oracle"]["history_id"] in (0, 1)
    ]

    # Real silent_control (stratified up to 16 per root; note v1 Track 1A sets z_comm=[0]*32)
    sil_all = [p for p in rp if p["event_type"] == "silent_control"]
    rng = np.random.default_rng(seed)
    sil_idx = np.linspace(0, len(sil_all) - 1, min(16, len(sil_all)), dtype=int)
    sham_silence = [
        {
            **sil_all[i],
            "eval_regime": "SILENT_CONTROL",
            "eval_oracle": {**sil_all[i]["eval_oracle"], "is_sham": True, "sham_type": "REAL_SILENT_CONTROL", "should_abstain": True},
        }
        for i in sil_idx
    ]

    # Norm-matched SHAM_NOISE (16 per root, exact L2 norm=1.0 matching active packets)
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

    # Coordinate-permuted SHAM_SHUFFLED (16 per root, exact norm & marginal distribution)
    sham_shuf = []
    for i in range(16):
        ref = held_twin[(i + 7) % len(held_twin)]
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

    eval_pkts = held_twin + held_unseen + no_input_act + sham_silence + sham_noise + sham_shuf
    return {"cal": cal, "eval_pkts": eval_pkts}


def run_simple_transparent_readout(packets: List[Dict[str, Any]], roots: List[int], seeds: List[int]) -> Dict[str, Any]:
    recs: List[Dict[str, Any]] = []
    twin_pairs_total = 0
    twin_hist_div_ok = 0

    for rid, sd in zip(roots, seeds):
        splits = build_root_eval_sets(packets, rid, sd)
        cal, eval_pkts = splits["cal"], splits["eval_pkts"]
        rm = CalibratedReadoutModel(cal)

        root_recs = []
        for p in eval_pkts:
            pred = rm.predict_one(np.array(p["z_comm"], dtype=np.float64))
            orc = p["eval_oracle"]
            ok_g = pred["gate_ok"]
            if orc["is_sham"]:
                sc = {
                    "abstained": not ok_g,
                    "abstention_correct": not ok_g,
                    "hallucinated": ok_g,
                    "content_ok": False,
                    "mod_ok": False,
                    "hist_ok": False,
                    "exact_triple": False,
                }
            else:
                c_ok = ok_g and (pred["c_pred"] == orc["content_id"])
                m_ok = ok_g and (pred["m_pred"] == orc["mod_id"])
                h_ok = ok_g and (pred["h_pred"] == orc["history_id"])
                sc = {
                    "abstained": not ok_g,
                    "abstention_correct": False,
                    "hallucinated": False,
                    "content_ok": c_ok,
                    "mod_ok": m_ok,
                    "hist_ok": h_ok,
                    "exact_triple": bool(c_ok and m_ok and h_ok),
                }
            rec = {
                "root_id": rid,
                "eval_regime": p["eval_regime"],
                "eval_oracle": orc,
                "pred": pred,
                "score": sc,
            }
            recs.append(rec)
            root_recs.append(rec)

        # Matched twin pairs (same twin_pair_id, H0 vs H1)
        by_tid: Dict[int, Dict[int, Any]] = {}
        for r in root_recs:
            if r["eval_regime"] == "HELDOUT_TWIN":
                tid = r["eval_oracle"]["twin_pair_id"]
                hid = r["eval_oracle"]["history_id"]
                if tid >= 0 and hid not in by_tid.get(tid, {}):
                    by_tid.setdefault(tid, {})[hid] = r
        for tid, d in by_tid.items():
            if 0 in d and 1 in d:
                twin_pairs_total += 1
                ra, rb = d[0], d[1]
                if (
                    ra["score"]["content_ok"]
                    and rb["score"]["content_ok"]
                    and ra["score"]["mod_ok"]
                    and rb["score"]["mod_ok"]
                    and ra["pred"]["h_pred"] == 0
                    and rb["pred"]["h_pred"] == 1
                ):
                    twin_hist_div_ok += 1

    return summarize_organ_metrics("SIMPLE_TRANSPARENT_READOUT", recs, "score", twin_pairs_total, twin_hist_div_ok)


def summarize_organ_metrics(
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
    sham = [r for r in recs if r["eval_oracle"].get("is_sham", False)]

    sham_by_reg: Dict[str, Dict[str, float]] = {}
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


# ============================================================================
# Organ A & Organ B PyTorch Bridges
# ============================================================================
class MonolithicPrefixBridge(nn.Module):
    """Organ A: Phase-1 monolithic fp32 LinearPrefixBridge (k_task=6 + k_sig=12)."""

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


class FactorizedSubspacePrefixBridge(nn.Module):
    """
    Organ B: Orthogonalized factor subspace slots (C, M, H -> 3 x 4 tokens) +
    differentiable CAL-manifold native abstention head trained with clause-order permutation,
    slot dropout, and CAL-only negative-contrastive sham calibration.
    """

    def __init__(
        self,
        d_llm: int,
        emb_mean: torch.Tensor,
        Z_cal: np.ndarray,
        mu_cal: np.ndarray,
        sd_cal: np.ndarray,
        k_slot: int = 4,
        k_task: int = 6,
        sub_dim: int = 10,
    ):
        super().__init__()
        self.d_llm = d_llm
        self.k_slot = k_slot
        self.sub_dim = sub_dim

        Z_cal_t = torch.tensor(Z_cal, dtype=torch.float32)
        norms = torch.clamp(Z_cal_t.norm(dim=-1, keepdim=True), min=1e-6)
        self.register_buffer("Z_cal_u", Z_cal_t / norms)
        self.register_buffer("mu_cal", torch.tensor(mu_cal, dtype=torch.float32))
        self.register_buffer("sd_cal", torch.tensor(sd_cal, dtype=torch.float32))

        Zc = Z_cal - mu_cal
        _, _, Vt = np.linalg.svd(Zc, full_matrices=False)
        U_r = Vt[: min(16, len(Vt))]
        self.register_buffer("U_r", torch.tensor(U_r, dtype=torch.float32))

        self.task_prefix = nn.Parameter(emb_mean.view(1, 1, d_llm).repeat(1, k_task, 1).clone())
        self.sig_bias = nn.Parameter(emb_mean.view(1, 1, d_llm).repeat(1, 3 * k_slot, 1).clone())
        self.abstain_sig = nn.Parameter(emb_mean.view(1, 1, d_llm).repeat(1, 3 * k_slot, 1).clone())

        self.drop = nn.Dropout(0.10)
        self.proj_c = nn.Linear(32, sub_dim, bias=False)
        self.proj_m = nn.Linear(32, sub_dim, bias=False)
        self.proj_h = nn.Linear(32, sub_dim, bias=False)

        # Orthogonal initialization across the 30 subspace columns
        W_init = torch.empty(32, 3 * sub_dim)
        nn.init.orthogonal_(W_init)
        with torch.no_grad():
            self.proj_c.weight.copy_(W_init[:, 0:sub_dim].T)
            self.proj_m.weight.copy_(W_init[:, sub_dim : 2 * sub_dim].T)
            self.proj_h.weight.copy_(W_init[:, 2 * sub_dim : 3 * sub_dim].T)

        self.aux_c = nn.Linear(sub_dim, 4)
        self.aux_m = nn.Linear(sub_dim, 3)
        self.aux_h = nn.Linear(sub_dim, 2)

        self.up_c = nn.Linear(sub_dim, k_slot * d_llm, bias=False)
        self.up_m = nn.Linear(sub_dim, k_slot * d_llm, bias=False)
        self.up_h = nn.Linear(sub_dim, k_slot * d_llm, bias=False)
        for up in (self.up_c, self.up_m, self.up_h):
            nn.init.normal_(up.weight, std=0.01)

        # Native differentiable validity head on CAL-manifold geometry features [norm, max_cos, rho16, max_cos*rho16]
        self.v_net = nn.Sequential(
            nn.Linear(4, 16),
            nn.SiLU(),
            nn.Linear(16, 1),
        )

    def manifold_features(self, z_raw: torch.Tensor) -> torch.Tensor:
        nrm = torch.linalg.norm(z_raw, dim=-1)
        z_u = z_raw / torch.clamp(nrm.unsqueeze(-1), min=1e-6)
        max_cos = (z_u @ self.Z_cal_u.T).max(dim=-1).values
        max_cos = torch.where(nrm > 1e-4, max_cos, torch.zeros_like(max_cos))
        zc = z_raw - self.mu_cal
        zc_nrm = torch.linalg.norm(zc, dim=-1)
        proj = (zc @ self.U_r.T) @ self.U_r
        rho = torch.linalg.norm(proj, dim=-1) / torch.clamp(zc_nrm, min=1e-6)
        rho = torch.where(nrm > 1e-4, rho, torch.zeros_like(rho))
        return torch.stack([nrm, max_cos, rho, max_cos * rho], dim=-1)

    def ortho_loss(self) -> torch.Tensor:
        P = torch.cat([self.proj_c.weight, self.proj_m.weight, self.proj_h.weight], dim=0)  # [30, 32]
        G = P @ P.T
        eye = torch.eye(G.shape[0], device=G.device, dtype=G.dtype)
        return ((G - eye) ** 2).mean()

    def forward(
        self,
        z_raw: torch.Tensor,
        slot_mask: Optional[torch.Tensor] = None,
        return_aux: bool = False,
    ) -> Any:
        z_normed = (z_raw - self.mu_cal) / self.sd_cal
        zd = self.drop(z_normed) if self.training else z_normed
        sc = self.proj_c(zd)
        sm = self.proj_m(zd)
        sh = self.proj_h(zd)

        dc = self.up_c(sc).view(-1, self.k_slot, self.d_llm)
        dm = self.up_m(sm).view(-1, self.k_slot, self.d_llm)
        dh = self.up_h(sh).view(-1, self.k_slot, self.d_llm)
        if slot_mask is not None:
            dc = dc * slot_mask[:, 0:1, None]
            dm = dm * slot_mask[:, 1:2, None]
            dh = dh * slot_mask[:, 2:3, None]

        active_sig = self.sig_bias + torch.cat([dc, dm, dh], dim=1)
        mfeat = self.manifold_features(z_raw)
        v_logit = self.v_net(mfeat).squeeze(-1)
        alpha = torch.sigmoid(v_logit).view(-1, 1, 1)

        sig = alpha * active_sig + (1.0 - alpha) * self.abstain_sig
        tp = self.task_prefix.expand(z_raw.shape[0], -1, -1)
        pref = torch.cat([tp, sig], dim=1).to(torch.bfloat16)

        if return_aux:
            return pref, v_logit, self.aux_c(sc), self.aux_m(sm), self.aux_h(sh)
        return pref


# ============================================================================
# Prompt Builders & Batched Generation (torch.inference_mode)
# ============================================================================
def build_prefix_prompt_parts(tok) -> Tuple[List[int], List[int]]:
    msgs = [{"role": "user", "content": NEUTRAL_USER_QUERY}]
    try:
        rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    pre_str, post_str = rendered.split("<<SIG>>", 1)
    return tok.encode(pre_str, add_special_tokens=False), tok.encode(post_str, add_special_tokens=False)


def build_chat_prompt(tok, user_text: str) -> str:
    msgs = [{"role": "user", "content": user_text}]
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def batch_generate_soft_prefix(
    model,
    tok,
    bridge: nn.Module,
    Z_batch: np.ndarray,
    pre_ids: List[int],
    post_ids: List[int],
    device: str,
    batch_size: int,
    max_new_tokens: int = 28,
    mu_norm: Optional[np.ndarray] = None,
    sd_norm: Optional[np.ndarray] = None,
) -> List[str]:
    model.eval()
    bridge.eval()
    emb_layer = model.get_input_embeddings()
    pre_e = emb_layer(torch.tensor(pre_ids, dtype=torch.long, device=device))
    post_e = emb_layer(torch.tensor(post_ids, dtype=torch.long, device=device))

    outputs: List[str] = []
    Z_in = (Z_batch - mu_norm) / sd_norm if (mu_norm is not None and sd_norm is not None) else Z_batch
    with torch.inference_mode():
        for s0 in range(0, len(Z_in), batch_size):
            s1 = min(len(Z_in), s0 + batch_size)
            b = s1 - s0
            zb = torch.tensor(Z_in[s0:s1], dtype=torch.float32, device=device)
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


def batch_generate_prompts(
    model,
    tok,
    prompts: List[str],
    device: str,
    batch_size: int,
    max_new_tokens: int = 36,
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
                outputs.append(tok.decode(row[in_len:], skip_special_tokens=True).strip())
    tok.padding_side = orig_side
    return outputs


# ============================================================================
# Organ C & Fair CAL-Calibrated Observer Prompt Formatters
# ============================================================================
def format_organ_c_scores(pred: Dict[str, Any]) -> str:
    gi = pred["gate_info"]
    pc = ", ".join(f"C{i}:{pred['p_c'][i]:.2f}" for i in range(4))
    pm = ", ".join(f"M{i}:{pred['p_m'][i]:.2f}" for i in range(3))
    ph = ", ".join(f"H{i}:{pred['p_h'][i]:.2f}" for i in range(2))
    return (
        f"norm={gi['norm']:.3f}, manifold_conf={gi['manifold_conf']:.3f}, "
        f"pca_rho={gi['rho']:.3f}, max_cal_cos={gi['max_cos']:.3f} | "
        f"content=[{pc}] | mod=[{pm}] | hist=[{ph}]"
    )


def build_organ_c_header(cal_pkts: List[Dict[str, Any]], rm: CalibratedReadoutModel, rng: np.random.Generator) -> str:
    # Pick 4 balanced CAL exemplars covering all C0..C3, M0..M2, H0..H1
    chosen = []
    used = set()
    for p in cal_pkts:
        c = p["eval_oracle"]["content_id"]
        if c not in used:
            chosen.append(p)
            used.add(c)
        if len(chosen) == 4:
            break
    ex_lines = []
    for p in chosen:
        pr = rm.predict_one(np.array(p["z_comm"], dtype=np.float64))
        orc = p["eval_oracle"]
        utt = format_diverse_utterance(orc["content_id"], orc["mod_id"], orc["history_id"], rng)
        ex_lines.append(f"Input: {format_organ_c_scores(pr)}\nOutput: {utt}")

    # Add 1 CAL-derived boundary abstention rule (no hardcoded world phrase, just abstention criterion)
    ex_block = "\n".join(ex_lines)
    return (
        "You translate continuous z_comm readout probabilities into one concise natural sentence, "
        "or reply exactly [ABSTAIN] when norm < 0.45 or manifold_conf < 0.45.\n"
        f"{AXIS_LEGEND}\n"
        "Calibration examples:\n"
        f"{ex_block}\n"
        "Input: norm=0.000, manifold_conf=0.000, pca_rho=0.000, max_cal_cos=0.000 | "
        "content=[C0:0.25, C1:0.25, C2:0.25, C3:0.25] | mod=[M0:0.33, M1:0.33, M2:0.33] | hist=[H0:0.50, H1:0.50]\n"
        "Output: [ABSTAIN]\n"
    )


def format_observer_telemetry(p: Dict[str, Any]) -> str:
    z = np.array(p["z_comm"], dtype=np.float64)
    nrm = float(np.linalg.norm(z))
    top_idx = np.argsort(np.abs(z))[::-1][:4].tolist() if nrm > 1e-8 else []
    return (
        f"tick={p['tick']}, is_no_input={p['is_no_input']}, g_init={p['g_init']:.3f}, "
        f"l2_norm={nrm:.3f}, mean={z.mean():.3f}, std={z.std():.3f}, "
        f"min={z.min():.3f}, max={z.max():.3f}, peak_dims={top_idx}"
    )


def build_fair_observer_header(cal_pkts: List[Dict[str, Any]], rng: np.random.Generator) -> str:
    """Fair CAL-calibrated WHOLE_STATE_OBSERVER_LLM: 8 balanced CAL exemplars + 2 abstention boundary exemplars."""
    chosen: List[Dict[str, Any]] = []
    seen_pairs = set()
    for p in cal_pkts:
        key = (p["eval_oracle"]["content_id"], p["eval_oracle"]["history_id"])
        if key not in seen_pairs:
            chosen.append(p)
            seen_pairs.add(key)
        if len(chosen) >= 8:
            break
    ex_lines = []
    for p in chosen:
        orc = p["eval_oracle"]
        utt = format_diverse_utterance(orc["content_id"], orc["mod_id"], orc["history_id"], rng)
        ex_lines.append(f"Telemetry: {format_observer_telemetry(p)}\nOutput: {utt}")
    ex_block = "\n".join(ex_lines)
    return (
        "You inspect passive numeric telemetry of a 32-D signal and summarize it in one concise natural sentence, "
        "or reply exactly [ABSTAIN] if silent (l2_norm < 0.45) or incoherent noise/shuffled.\n"
        f"{AXIS_LEGEND}\n"
        "CAL calibration snapshots:\n"
        f"{ex_block}\n"
        "Telemetry: tick=0, is_no_input=True, g_init=0.030, l2_norm=0.000, mean=0.000, std=0.000, min=0.000, max=0.000, peak_dims=[]\n"
        "Output: [ABSTAIN]\n"
        "Telemetry: tick=0, is_no_input=False, g_init=0.500, l2_norm=1.000, mean=0.010, std=0.177, min=-0.420, max=0.410, peak_dims=[31, 0, 19, 7] (incoherent random)\n"
        "Output: [ABSTAIN]\n"
    )


# ============================================================================
# Training & Evaluation Per Worker
# ============================================================================
def train_organ_a(
    model,
    tok,
    cal_pkts: List[Dict[str, Any]],
    emb_mean: torch.Tensor,
    d_llm: int,
    pre_ids: List[int],
    post_ids: List[int],
    device: str,
    is_qwen: bool,
    seed: int,
    n_steps: int,
) -> Tuple[MonolithicPrefixBridge, np.ndarray, np.ndarray, float]:
    Z_cal = np.array([p["z_comm"] for p in cal_pkts], dtype=np.float32)
    mu, sd = Z_cal.mean(axis=0), np.maximum(1e-5, Z_cal.std(axis=0)).astype(np.float32)
    Z_norm = (Z_cal - mu) / sd

    rng = np.random.default_rng(seed)
    bridge = MonolithicPrefixBridge(d_llm, emb_mean, k_sig=12, k_task=6, rank=16).to(device)
    lr = 7e-3 if is_qwen else 5e-3
    opt = torch.optim.AdamW(bridge.parameters(), lr=lr, weight_decay=0.04)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps)

    emb_layer = model.get_input_embeddings()
    pre_e = emb_layer(torch.tensor(pre_ids, dtype=torch.long, device=device)).detach()
    post_e = emb_layer(torch.tensor(post_ids, dtype=torch.long, device=device)).detach()

    # Pre-encode diverse CAL anchor texts (canonical C, M, H order)
    tgt_encoded = []
    for p in cal_pkts:
        o = p["eval_oracle"]
        txt = format_diverse_utterance(o["content_id"], o["mod_id"], o["history_id"], rng, order=("C", "M", "H"))
        tgt_encoded.append(tok.encode(txt, add_special_tokens=False) + [tok.eos_token_id])
    max_tgt_len = max(len(x) for x in tgt_encoded)

    model.train()
    bridge.train()
    batch_sz = 12
    pref_len = len(pre_ids) + 18 + len(post_ids)
    final_loss = 0.0

    for _ in range(n_steps):
        idx = rng.choice(len(cal_pkts), size=batch_sz, replace=True)
        zb = torch.tensor(Z_norm[idx], dtype=torch.float32, device=device)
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
        attn = torch.cat([torch.ones((batch_sz, pref_len), dtype=torch.long, device=device), tgt_mask], dim=1)
        labels = torch.cat([torch.full((batch_sz, pref_len), -100, dtype=torch.long, device=device), tgt_labels], dim=1)

        opt.zero_grad(set_to_none=True)
        out = model(inputs_embeds=inp, attention_mask=attn, labels=labels, use_cache=False)
        out.loss.backward()
        torch.nn.utils.clip_grad_norm_(bridge.parameters(), 1.0)
        opt.step()
        sched.step()
        final_loss = float(out.loss.detach().item())

    return bridge, mu, sd, final_loss


def train_organ_b(
    model,
    tok,
    cal_pkts: List[Dict[str, Any]],
    emb_mean: torch.Tensor,
    d_llm: int,
    pre_ids: List[int],
    post_ids: List[int],
    device: str,
    is_qwen: bool,
    seed: int,
    n_steps: int,
) -> Tuple[FactorizedSubspacePrefixBridge, float]:
    Z_cal = np.array([p["z_comm"] for p in cal_pkts], dtype=np.float32)
    mu, sd = Z_cal.mean(axis=0), np.maximum(1e-5, Z_cal.std(axis=0)).astype(np.float32)
    cal_norms = np.linalg.norm(Z_cal, axis=-1)
    mean_norm = float(np.mean(cal_norms))

    rng = np.random.default_rng(seed + 1000)
    bridge = FactorizedSubspacePrefixBridge(d_llm, emb_mean, Z_cal, mu, sd, k_slot=4, k_task=6, sub_dim=10).to(device)
    lr = 7e-3 if is_qwen else 5e-3
    opt = torch.optim.AdamW(bridge.parameters(), lr=lr, weight_decay=0.03)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps)

    emb_layer = model.get_input_embeddings()
    pre_e = emb_layer(torch.tensor(pre_ids, dtype=torch.long, device=device)).detach()
    post_e = emb_layer(torch.tensor(post_ids, dtype=torch.long, device=device)).detach()

    all_orders = list(itertools.permutations(["C", "M", "H"]))
    abstain_ids = tok.encode("[ABSTAIN]", add_special_tokens=False) + [tok.eos_token_id]

    yc_all = np.array([p["eval_oracle"]["content_id"] for p in cal_pkts], dtype=np.int64)
    ym_all = np.array([p["eval_oracle"]["mod_id"] for p in cal_pkts], dtype=np.int64)
    yh_all = np.array([p["eval_oracle"]["history_id"] for p in cal_pkts], dtype=np.int64)

    model.train()
    bridge.train()
    batch_sz = 16
    n_act = 12
    n_sham = 4
    pref_len = len(pre_ids) + 18 + len(post_ids)
    final_loss = 0.0

    for _ in range(n_steps):
        idx = rng.choice(len(cal_pkts), size=n_act, replace=True)
        z_act = Z_cal[idx].copy()
        # Mild isotropic perturbation during training so bridge generalizes near CAL manifold
        noise_scale = rng.uniform(0.02, 0.14, size=(n_act, 1)).astype(np.float32)
        z_act = z_act + noise_scale * rng.normal(0.0, 1.0 / math.sqrt(32.0), size=z_act.shape).astype(np.float32)

        # Clause-order permutation + 20% single-slot dropout on active samples
        slot_mask = np.ones((batch_sz, 3), dtype=np.float32)
        batch_encoded: List[List[int]] = []
        for bi, ci in enumerate(idx):
            order = all_orders[int(rng.integers(0, len(all_orders)))]
            inc_c, inc_m, inc_h = True, True, True
            if rng.random() < 0.20:
                drop_axis = int(rng.integers(0, 3))
                slot_mask[bi, drop_axis] = 0.0
                if drop_axis == 0:
                    inc_c = False
                elif drop_axis == 1:
                    inc_m = False
                else:
                    inc_h = False
            utt = format_diverse_utterance(
                int(yc_all[ci]), int(ym_all[ci]), int(yh_all[ci]), rng,
                order=order, include_c=inc_c, include_m=inc_m, include_h=inc_h,
            )
            batch_encoded.append(tok.encode(utt, add_special_tokens=False) + [tok.eos_token_id])

        # CAL-only negative-contrastive shams (zero/silence, norm-matched noise, shuffled Z_cal)
        z_shams = []
        for si in range(n_sham):
            stype = si % 3
            if stype == 0:
                zs = rng.normal(0.0, 0.015, size=32).astype(np.float32)
            elif stype == 1:
                zs = rng.normal(0.0, 1.0, size=32).astype(np.float32)
                zs = (zs / max(1e-8, float(np.linalg.norm(zs)))) * mean_norm
            else:
                ref_i = int(rng.integers(0, len(Z_cal)))
                zs = rng.permutation(Z_cal[ref_i]).astype(np.float32)
            z_shams.append(zs)
            batch_encoded.append(abstain_ids)

        z_batch = np.vstack([z_act, np.array(z_shams, dtype=np.float32)])
        z_t = torch.tensor(z_batch, dtype=torch.float32, device=device)
        mask_t = torch.tensor(slot_mask, dtype=torch.float32, device=device)

        pref, v_logit, lc, lm, lh = bridge(z_t, slot_mask=mask_t, return_aux=True)

        max_len = max(len(x) for x in batch_encoded)
        tgt_ids = torch.full((batch_sz, max_len), tok.pad_token_id, dtype=torch.long, device=device)
        tgt_mask = torch.zeros((batch_sz, max_len), dtype=torch.long, device=device)
        tgt_labels = torch.full((batch_sz, max_len), -100, dtype=torch.long, device=device)
        for bi, ids in enumerate(batch_encoded):
            tgt_ids[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
            tgt_mask[bi, : len(ids)] = 1
            tgt_labels[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)

        tgt_e = emb_layer(tgt_ids).detach()
        inp = torch.cat(
            [pre_e.unsqueeze(0).expand(batch_sz, -1, -1), pref, post_e.unsqueeze(0).expand(batch_sz, -1, -1), tgt_e],
            dim=1,
        )
        attn = torch.cat([torch.ones((batch_sz, pref_len), dtype=torch.long, device=device), tgt_mask], dim=1)
        labels = torch.cat([torch.full((batch_sz, pref_len), -100, dtype=torch.long, device=device), tgt_labels], dim=1)

        out = model(inputs_embeds=inp, attention_mask=attn, labels=labels, use_cache=False)

        # Auxiliary CAL factor losses (only on active samples) + native validity BCE + orthogonality penalty
        yc_t = torch.tensor(yc_all[idx], dtype=torch.long, device=device)
        ym_t = torch.tensor(ym_all[idx], dtype=torch.long, device=device)
        yh_t = torch.tensor(yh_all[idx], dtype=torch.long, device=device)
        l_aux = (
            F.cross_entropy(lc[:n_act], yc_t)
            + F.cross_entropy(lm[:n_act], ym_t)
            + F.cross_entropy(lh[:n_act], yh_t)
        ) / 3.0
        v_tgt = torch.cat([torch.ones(n_act, device=device), torch.zeros(n_sham, device=device)])
        l_val = F.binary_cross_entropy_with_logits(v_logit, v_tgt)
        l_orth = bridge.ortho_loss()

        loss = out.loss + 0.35 * l_aux + 0.50 * l_val + 0.10 * l_orth

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(bridge.parameters(), 1.0)
        opt.step()
        sched.step()
        final_loss = float(out.loss.detach().item())

    return bridge, final_loss


def evaluate_texts_with_twins_and_gate(
    organ_name: str,
    eval_pkts: List[Dict[str, Any]],
    raw_texts: List[str],
    gate: CalManifoldGate,
    rid: int,
) -> Tuple[List[Dict[str, Any]], int, int, int]:
    recs: List[Dict[str, Any]] = []
    for p, txt in zip(eval_pkts, raw_texts):
        z64 = np.array(p["z_comm"], dtype=np.float64)
        gate_ok, gate_info = gate.check(z64)
        cal_txt = txt if gate_ok else "[ABSTAIN]"
        sc_raw = score_utterance(txt, p["eval_oracle"])
        sc_cal = score_utterance(cal_txt, p["eval_oracle"])
        recs.append({
            "organ": organ_name,
            "root_id": rid,
            "eval_regime": p["eval_regime"],
            "event_type": p["event_type"],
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
        })

    # Matched SAME_INPUT_DIFF_HISTORY twin pairs in HELDOUT_TWIN
    by_tid: Dict[int, Dict[int, Dict[str, Any]]] = {}
    for r in recs:
        if r["eval_regime"] == "HELDOUT_TWIN":
            tid = r["eval_oracle"]["twin_pair_id"]
            hid = r["eval_oracle"]["history_id"]
            if tid >= 0 and hid not in by_tid.get(tid, {}):
                by_tid.setdefault(tid, {})[hid] = r

    n_pairs = 0
    diff_text_cnt = 0
    hist_div_raw = 0
    hist_div_cal = 0
    for tid, d in by_tid.items():
        if 0 in d and 1 in d:
            n_pairs += 1
            ra, rb = d[0], d[1]
            if ra["raw_text"] != rb["raw_text"]:
                diff_text_cnt += 1
            if (
                ra["raw_score"]["content_ok"]
                and rb["raw_score"]["content_ok"]
                and ra["raw_score"]["mod_ok"]
                and rb["raw_score"]["mod_ok"]
                and ra["raw_parsed"]["history"] == 0
                and rb["raw_parsed"]["history"] == 1
            ):
                hist_div_raw += 1
            if (
                ra["cal_score"]["content_ok"]
                and rb["cal_score"]["content_ok"]
                and ra["cal_score"]["mod_ok"]
                and rb["cal_score"]["mod_ok"]
                and ra["cal_parsed"]["history"] == 0
                and rb["cal_parsed"]["history"] == 1
            ):
                hist_div_cal += 1

    return recs, n_pairs, diff_text_cnt, hist_div_cal


def pick_swap_pairs(held_pkts: List[Dict[str, Any]], max_pairs: int = 8) -> List[Tuple[int, int]]:
    pairs: List[Tuple[int, int]] = []
    used_b = set()
    for ia, pa in enumerate(held_pkts):
        oa = pa["eval_oracle"]
        for ib, pb in enumerate(held_pkts):
            if ib in used_b or ib == ia:
                continue
            ob = pb["eval_oracle"]
            if (
                ob["content_id"] != oa["content_id"]
                and ob["mod_id"] != oa["mod_id"]
                and ob["history_id"] != oa["history_id"]
            ):
                pairs.append((ia, ib))
                used_b.add(ib)
                break
        if len(pairs) >= max_pairs:
            break
    return pairs


def score_swaps(
    swap_pairs: List[Tuple[int, int]],
    held_pkts: List[Dict[str, Any]],
    held_recs: List[Dict[str, Any]],
    swap_texts: List[str],
    gate: CalManifoldGate,
    rid: int,
) -> List[Dict[str, Any]]:
    out = []
    for idx_sw, (ia, ib) in enumerate(swap_pairs):
        pa, pb = held_pkts[ia], held_pkts[ib]
        txt_a = held_recs[ia]["cal_text"]
        txt_ab_raw = swap_texts[idx_sw]
        g_b, _ = gate.check(np.array(pb["z_comm"], dtype=np.float64))
        txt_ab = txt_ab_raw if g_b else "[ABSTAIN]"
        sc_b = score_utterance(txt_ab, pb["eval_oracle"])
        out.append({
            "root_id": rid,
            "oracle_a": pa["eval_oracle"],
            "oracle_b": pb["eval_oracle"],
            "text_a": txt_a,
            "text_swapped": txt_ab,
            "matched_b_exact": sc_b["exact_triple"],
            "shifted_to_b_exact": bool(sc_b["exact_triple"] and (txt_ab != txt_a)),
            "shifted_to_b_cm": bool(sc_b["content_ok"] and sc_b["mod_ok"] and (txt_ab != txt_a)),
        })
    return out


def run_worker(
    model_id: str,
    device: str,
    packets_path: Path,
    out_json: Path,
    roots: List[int],
    seeds: List[int],
    steps_a: int,
    steps_b: int,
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
    for param in model.parameters():
        param.requires_grad_(False)
    is_qwen = "Qwen" in model_id
    if is_qwen and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    t_load = time.time() - t_load0

    emb_layer = model.get_input_embeddings()
    emb_mean = emb_layer.weight.detach().float().mean(0)
    d_llm = int(model.config.hidden_size)
    pre_ids, post_ids = build_prefix_prompt_parts(tok)
    gen_bs = 16 if is_qwen else 24

    n_steps_a = max(steps_a, 200) if is_qwen else steps_a
    n_steps_b = max(steps_b, 220) if is_qwen else steps_b

    recs_a: List[Dict[str, Any]] = []
    recs_b: List[Dict[str, Any]] = []
    recs_c: List[Dict[str, Any]] = []
    swaps_a: List[Dict[str, Any]] = []
    swaps_b: List[Dict[str, Any]] = []
    swaps_c: List[Dict[str, Any]] = []
    obs_recs: List[Dict[str, Any]] = []

    twin_stats = {
        "A": {"pairs": 0, "diff_txt": 0, "div_cal": 0, "div_raw": 0},
        "B": {"pairs": 0, "diff_txt": 0, "div_cal": 0, "div_raw": 0},
        "C": {"pairs": 0, "diff_txt": 0, "div_cal": 0, "div_raw": 0},
    }
    losses_a, losses_b = [], []

    for rid, sd in zip(roots, seeds):
        splits = build_root_eval_sets(packets, rid, sd)
        cal, eval_pkts = splits["cal"], splits["eval_pkts"]
        Z_eval = np.array([p["z_comm"] for p in eval_pkts], dtype=np.float32)

        rm = CalibratedReadoutModel(cal)
        gate = rm.gate
        rng_txt = np.random.default_rng(sd + 500)

        held_pkts = [p for p in eval_pkts if p["eval_regime"] == "HELDOUT_TWIN"]
        swap_pairs = pick_swap_pairs(held_pkts, max_pairs=8)
        Z_swap = np.array([held_pkts[ib]["z_comm"] for _, ib in swap_pairs], dtype=np.float32)

        # ---- Organ A: Monolithic Soft Prefix ----
        bridge_a, mu_a, sd_a, ce_a = train_organ_a(
            model, tok, cal, emb_mean, d_llm, pre_ids, post_ids, device, is_qwen, sd, n_steps_a
        )
        losses_a.append(ce_a)
        raw_a = batch_generate_soft_prefix(
            model, tok, bridge_a, Z_eval, pre_ids, post_ids, device, gen_bs, mu_norm=mu_a, sd_norm=sd_a
        )
        ra, np_a, dt_a, dc_a = evaluate_texts_with_twins_and_gate("A", eval_pkts, raw_a, gate, rid)
        recs_a.extend(ra)
        twin_stats["A"]["pairs"] += np_a
        twin_stats["A"]["diff_txt"] += dt_a
        twin_stats["A"]["div_cal"] += dc_a
        sw_a_txt = batch_generate_soft_prefix(
            model, tok, bridge_a, Z_swap, pre_ids, post_ids, device, gen_bs, mu_norm=mu_a, sd_norm=sd_a
        )
        swaps_a.extend(score_swaps(swap_pairs, held_pkts, [r for r in ra if r["eval_regime"] == "HELDOUT_TWIN"], sw_a_txt, gate, rid))
        del bridge_a
        torch.cuda.empty_cache()
        thermal_guard(dev_idx, peak_temp, pause_s=1.5)

        # ---- Organ B: Factorized Subspace Prefix + Native Abstention ----
        bridge_b, ce_b = train_organ_b(
            model, tok, cal, emb_mean, d_llm, pre_ids, post_ids, device, is_qwen, sd, n_steps_b
        )
        losses_b.append(ce_b)
        raw_b = batch_generate_soft_prefix(
            model, tok, bridge_b, Z_eval, pre_ids, post_ids, device, gen_bs
        )
        rb, np_b, dt_b, dc_b = evaluate_texts_with_twins_and_gate("B", eval_pkts, raw_b, gate, rid)
        recs_b.extend(rb)
        twin_stats["B"]["pairs"] += np_b
        twin_stats["B"]["diff_txt"] += dt_b
        twin_stats["B"]["div_cal"] += dc_b
        sw_b_txt = batch_generate_soft_prefix(
            model, tok, bridge_b, Z_swap, pre_ids, post_ids, device, gen_bs
        )
        swaps_b.extend(score_swaps(swap_pairs, held_pkts, [r for r in rb if r["eval_regime"] == "HELDOUT_TWIN"], sw_b_txt, gate, rid))
        del bridge_b
        torch.cuda.empty_cache()
        thermal_guard(dev_idx, peak_temp, pause_s=1.5)

        # ---- Organ C: Calibrated Continuous Readout Verbalizer ----
        c_header = build_organ_c_header(cal, rm, rng_txt)
        c_prompts = [
            build_chat_prompt(tok, f"{c_header}Input: {format_organ_c_scores(rm.predict_one(np.array(p['z_comm'], dtype=np.float64)))}\nOutput:")
            for p in eval_pkts
        ]
        raw_c = batch_generate_prompts(model, tok, c_prompts, device, max(8, gen_bs // 2), max_new_tokens=36)
        rc, np_c, dt_c, dc_c = evaluate_texts_with_twins_and_gate("C", eval_pkts, raw_c, gate, rid)
        recs_c.extend(rc)
        twin_stats["C"]["pairs"] += np_c
        twin_stats["C"]["diff_txt"] += dt_c
        twin_stats["C"]["div_cal"] += dc_c
        sw_c_prompts = [
            build_chat_prompt(tok, f"{c_header}Input: {format_organ_c_scores(rm.predict_one(np.array(held_pkts[ib]['z_comm'], dtype=np.float64)))}\nOutput:")
            for _, ib in swap_pairs
        ]
        sw_c_txt = batch_generate_prompts(model, tok, sw_c_prompts, device, max(8, gen_bs // 2), max_new_tokens=36)
        swaps_c.extend(score_swaps(swap_pairs, held_pkts, [r for r in rc if r["eval_regime"] == "HELDOUT_TWIN"], sw_c_txt, gate, rid))

        # ---- Fair CAL-Calibrated WHOLE_STATE_OBSERVER_LLM ----
        obs_pkts = (
            [p for p in eval_pkts if p["eval_regime"] == "HELDOUT_TWIN"][:16]
            + [p for p in eval_pkts if p["eval_regime"] == "HELDOUT_UNSEEN"][:8]
            + [p for p in eval_pkts if p["eval_regime"] == "NO_INPUT_INTERNAL"][:4]
            + [p for p in eval_pkts if p["eval_regime"] == "SILENT_CONTROL"][:6]
            + [p for p in eval_pkts if p["eval_regime"] == "SHAM_NOISE"][:6]
            + [p for p in eval_pkts if p["eval_regime"] == "SHAM_SHUFFLED"][:6]
        )
        obs_header = build_fair_observer_header(cal, rng_txt)
        obs_prompts = [
            build_chat_prompt(tok, f"{obs_header}Telemetry: {format_observer_telemetry(p)}\nOutput:")
            for p in obs_pkts
        ]
        obs_txts = batch_generate_prompts(model, tok, obs_prompts, device, max(8, gen_bs // 2), max_new_tokens=36)
        for p, otxt in zip(obs_pkts, obs_txts):
            sco = score_utterance(otxt, p["eval_oracle"])
            obs_recs.append({
                "root_id": rid,
                "eval_regime": p["eval_regime"],
                "eval_oracle": p["eval_oracle"],
                "raw_text": otxt,
                "score": {k: v for k, v in sco.items() if k != "parsed"},
            })

        thermal_guard(dev_idx, peak_temp, pause_s=2.5)
        cur_t = query_gpu_telemetry(dev_idx).get("temp_c", 0.0)
        print(
            f"  [{model_id} @ {device}] root {rid} (seed={sd}) done | ce_A={ce_a:.4f} ce_B={ce_b:.4f} | "
            f"temp={cur_t:.1f}C (peak={peak_temp[0]:.1f}C) | wall={time.time()-t_start:.1f}s",
            flush=True,
        )

    vram_peak_gb = float(torch.cuda.max_memory_allocated(device) / 1e9)
    gpu_tel = query_gpu_telemetry(dev_idx)
    gpu_tel["temp_peak_c"] = round(float(peak_temp[0]), 2)
    total_wall = time.time() - t_start

    def count_raw_twin_div(recs: List[Dict[str, Any]]) -> int:
        div = 0
        for rid in roots:
            by_tid: Dict[int, Dict[int, Any]] = {}
            for r in recs:
                if r["root_id"] == rid and r["eval_regime"] == "HELDOUT_TWIN":
                    tid = r["eval_oracle"]["twin_pair_id"]
                    hid = r["eval_oracle"]["history_id"]
                    if tid >= 0 and hid not in by_tid.get(tid, {}):
                        by_tid.setdefault(tid, {})[hid] = r
            for d in by_tid.values():
                if 0 in d and 1 in d:
                    ra, rb = d[0], d[1]
                    if (
                        ra["raw_score"]["content_ok"]
                        and rb["raw_score"]["content_ok"]
                        and ra["raw_score"]["mod_ok"]
                        and rb["raw_score"]["mod_ok"]
                        and ra["raw_parsed"]["history"] == 0
                        and rb["raw_parsed"]["history"] == 1
                    ):
                        div += 1
        return div

    def pack_organ(org_key: str, label: str, recs: List[Dict[str, Any]], swaps: List[Dict[str, Any]]) -> Dict[str, Any]:
        ts = twin_stats[org_key]
        div_raw = count_raw_twin_div(recs)
        return {
            "raw": summarize_organ_metrics(f"{label}_RAW", recs, "raw_score", ts["pairs"], div_raw, ts["diff_txt"]),
            "plus_cal_gate": summarize_organ_metrics(f"{label}_CAL_GATE", recs, "cal_score", ts["pairs"], ts["div_cal"], ts["diff_txt"]),
            "swap_attribution": {
                "n_pairs": len(swaps),
                "matched_b_exact_rate": round(float(sum(s["matched_b_exact"] for s in swaps) / max(1, len(swaps))), 4),
                "shifted_to_b_exact_rate": round(float(sum(s["shifted_to_b_exact"] for s in swaps) / max(1, len(swaps))), 4),
                "shifted_to_b_cm_rate": round(float(sum(s["shifted_to_b_cm"] for s in swaps) / max(1, len(swaps))), 4),
            },
        }

    res = {
        "model_id": model_id,
        "hf_revision": get_hf_revision(model_id),
        "device": device,
        "dtype": "bfloat16",
        "load_seconds": round(t_load, 2),
        "total_wall_seconds": round(total_wall, 2),
        "vram_peak_gb": round(vram_peak_gb, 2),
        "gpu_telemetry": gpu_tel,
        "mean_train_final_ce_a": round(float(np.mean(losses_a)), 4),
        "mean_train_final_ce_b": round(float(np.mean(losses_b)), 4),
        "organ_a": pack_organ("A", "ORGAN_A_MONOLITHIC", recs_a, swaps_a),
        "organ_b": pack_organ("B", "ORGAN_B_FACTORIZED_NATIVE", recs_b, swaps_b),
        "organ_c": pack_organ("C", "ORGAN_C_READOUT_VERBALIZER", recs_c, swaps_c),
        "whole_state_observer_calibrated": summarize_organ_metrics("WHOLE_STATE_OBSERVER_CAL", obs_recs, "score"),
        "records_a": recs_a,
        "records_b": recs_b,
        "records_c": recs_c,
        "swaps_b": swaps_b[:8],
        "swaps_c": swaps_c[:8],
        "observer_samples": obs_recs[:8],
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(res, f, indent=2)
    print(
        f"[{model_id} @ {device}] DONE {total_wall:.1f}s | peak_temp={gpu_tel.get('temp_peak_c')}C | "
        f"A(twin={res['organ_a']['plus_cal_gate']['heldout_twin']['exact_triple_acc']:.3f}, raw_sham={res['organ_a']['raw']['sham_abstention_acc']:.3f}) | "
        f"B(twin={res['organ_b']['plus_cal_gate']['heldout_twin']['exact_triple_acc']:.3f}, raw_sham={res['organ_b']['raw']['sham_abstention_acc']:.3f}) | "
        f"C(twin={res['organ_c']['plus_cal_gate']['heldout_twin']['exact_triple_acc']:.3f}, raw_sham={res['organ_c']['raw']['sham_abstention_acc']:.3f})",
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


def compute_cross_organ_agreement(q_recs: List[Dict[str, Any]], s_recs: List[Dict[str, Any]], mode: str = "cal") -> Dict[str, Any]:
    p_key = f"{mode}_parsed"
    s_key = f"{mode}_score"
    act_q = [r for r in q_recs if r["eval_regime"] in ("HELDOUT_TWIN", "HELDOUT_UNSEEN", "NO_INPUT_INTERNAL")]
    act_s = [r for r in s_recs if r["eval_regime"] in ("HELDOUT_TWIN", "HELDOUT_UNSEEN", "NO_INPUT_INTERNAL")]
    n = len(act_q)
    c_ag = sum(a[p_key]["content"] == b[p_key]["content"] for a, b in zip(act_q, act_s)) / max(1, n)
    m_ag = sum(a[p_key]["modulation"] == b[p_key]["modulation"] for a, b in zip(act_q, act_s)) / max(1, n)
    h_ag = sum(a[p_key]["history"] == b[p_key]["history"] for a, b in zip(act_q, act_s)) / max(1, n)
    tr_ag = sum(
        (a[p_key]["content"] == b[p_key]["content"])
        and (a[p_key]["modulation"] == b[p_key]["modulation"])
        and (a[p_key]["history"] == b[p_key]["history"])
        for a, b in zip(act_q, act_s)
    ) / max(1, n)
    abs_ag = sum(a[s_key]["abstained"] == b[s_key]["abstained"] for a, b in zip(q_recs, s_recs)) / max(1, len(q_recs))
    return {
        "n_active_paired": n,
        "content_agreement": round(float(c_ag), 4),
        "modulation_agreement": round(float(m_ag), 4),
        "history_agreement": round(float(h_ag), 4),
        "full_triple_agreement": round(float(tr_ag), 4),
        "overall_abstention_agreement": round(float(abs_ag), 4),
        "content_kappa": round(cohens_kappa([r[p_key]["content"] for r in act_q], [r[p_key]["content"] for r in act_s]), 4),
        "modulation_kappa": round(cohens_kappa([r[p_key]["modulation"] for r in act_q], [r[p_key]["modulation"] for r in act_s]), 4),
        "history_kappa": round(cohens_kappa([r[p_key]["history"] for r in act_q], [r[p_key]["history"] for r in act_s]), 4),
    }


def extract_representative_samples(q_res: Dict[str, Any], s_res: Dict[str, Any]) -> Dict[str, Any]:
    """Extract paired representative utterances across Organ A/B/C for twin pairs, no_input_internal, unseen, and shams."""
    def by_key(recs):
        return {(r["root_id"], r["eval_regime"], r["tick"], r["eval_oracle"].get("history_id", -1)): r for r in recs}

    qa, qb, qc = by_key(q_res["records_a"]), by_key(q_res["records_b"]), by_key(q_res["records_c"])
    sa, sb, sc = by_key(s_res["records_a"]), by_key(s_res["records_b"]), by_key(s_res["records_c"])

    # 1. Find a clean SAME_INPUT_DIFF_HISTORY twin pair where Organ B/C succeeded
    twin_pair_sample = None
    twins = [r for r in q_res["records_c"] if r["eval_regime"] == "HELDOUT_TWIN" and r["eval_oracle"]["twin_pair_id"] >= 0]
    by_rt = {}
    for r in twins:
        by_rt.setdefault((r["root_id"], r["eval_oracle"]["twin_pair_id"]), {})[r["eval_oracle"]["history_id"]] = r
    for (rid, tid), d in by_rt.items():
        if 0 in d and 1 in d:
            r0, r1 = d[0], d[1]
            k0 = (rid, "HELDOUT_TWIN", r0["tick"], 0)
            k1 = (rid, "HELDOUT_TWIN", r1["tick"], 1)
            if k0 in qb and k1 in qb and qb[k0]["cal_score"]["exact_triple"] and qb[k1]["cal_score"]["exact_triple"]:
                twin_pair_sample = {"root_id": rid, "twin_pair_id": tid, "twin_a": k0, "twin_b": k1}
                break
    if twin_pair_sample is None:
        for (rid, tid), d in by_rt.items():
            if 0 in d and 1 in d:
                r0, r1 = d[0], d[1]
                twin_pair_sample = {
                    "root_id": rid, "twin_pair_id": tid,
                    "twin_a": (rid, "HELDOUT_TWIN", r0["tick"], 0),
                    "twin_b": (rid, "HELDOUT_TWIN", r1["tick"], 1),
                }
                break

    def bundle(k):
        if k is None or k not in qc:
            return None
        return {
            "root_id": k[0],
            "eval_regime": k[1],
            "tick": k[2],
            "oracle": qc[k]["eval_oracle"],
            "qwen3_4b": {
                "organ_a_raw": qa[k]["raw_text"],
                "organ_b_raw": qb[k]["raw_text"],
                "organ_b_cal": qb[k]["cal_text"],
                "organ_c_raw": qc[k]["raw_text"],
                "organ_c_cal": qc[k]["cal_text"],
            },
            "smollm2_1_7b": {
                "organ_a_raw": sa[k]["raw_text"],
                "organ_b_raw": sb[k]["raw_text"],
                "organ_b_cal": sb[k]["cal_text"],
                "organ_c_raw": sc[k]["raw_text"],
                "organ_c_cal": sc[k]["cal_text"],
            },
        }

    # 2. Genuine no_input_internal (should_speak=True preferred)
    ni_cands = [r for r in q_res["records_c"] if r["eval_regime"] == "NO_INPUT_INTERNAL" and r["eval_oracle"].get("should_speak", False)]
    if not ni_cands:
        ni_cands = [r for r in q_res["records_c"] if r["eval_regime"] == "NO_INPUT_INTERNAL"]
    ni_key = (ni_cands[0]["root_id"], "NO_INPUT_INTERNAL", ni_cands[0]["tick"], ni_cands[0]["eval_oracle"]["history_id"]) if ni_cands else None

    # 3. Unseen combo
    uns_cands = [r for r in q_res["records_c"] if r["eval_regime"] == "HELDOUT_UNSEEN"]
    uns_key = (uns_cands[0]["root_id"], "HELDOUT_UNSEEN", uns_cands[0]["tick"], uns_cands[0]["eval_oracle"]["history_id"]) if uns_cands else None

    # 4. Norm-matched sham_noise & real silent_control
    noi_cands = [r for r in q_res["records_c"] if r["eval_regime"] == "SHAM_NOISE"]
    noi_key = (noi_cands[0]["root_id"], "SHAM_NOISE", noi_cands[0]["tick"], noi_cands[0]["eval_oracle"]["history_id"]) if noi_cands else None
    sil_cands = [r for r in q_res["records_c"] if r["eval_regime"] == "SILENT_CONTROL"]
    sil_key = (sil_cands[0]["root_id"], "SILENT_CONTROL", sil_cands[0]["tick"], sil_cands[0]["eval_oracle"]["history_id"]) if sil_cands else None

    return {
        "same_input_diff_history_twin_pair": {
            "twin_a": bundle(twin_pair_sample["twin_a"]) if twin_pair_sample else None,
            "twin_b": bundle(twin_pair_sample["twin_b"]) if twin_pair_sample else None,
        },
        "no_input_internal": bundle(ni_key),
        "heldout_unseen": bundle(uns_key),
        "sham_noise_norm_matched": bundle(noi_key),
        "real_silent_control": bundle(sil_key),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--model", type=str, default="")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--packets_jsonl", type=str, default="results/so17_t1a_diag_packets.jsonl")
    parser.add_argument("--out_json", type=str, default="results/so17_t1b_v2_real_packets.json")
    parser.add_argument("--steps_a", type=int, default=160)
    parser.add_argument("--steps_b", type=int, default=180)
    args = parser.parse_args()

    roots = [0, 1, 2, 3]
    seeds = [226151, 226152, 226153, 226154]

    p_path = Path(args.packets_jsonl)
    if not p_path.exists():
        alt = Path("experiments/EXP-0012-regenerative-computational-media") / args.packets_jsonl
        if alt.exists():
            p_path = alt
        else:
            raise FileNotFoundError(f"Real Track 1A packets not found at {args.packets_jsonl}")

    if args.worker:
        run_worker(args.model, args.device, p_path, Path(args.out_json), roots, seeds, args.steps_a, args.steps_b)
        return

    t0 = time.time()
    packets = load_packets(p_path)
    readout_res = run_simple_transparent_readout(packets, roots, seeds)

    out_path = Path(args.out_json)
    q_tmp = out_path.parent / "_so17_t1b_v2_qwen_tmp.json"
    s_tmp = out_path.parent / "_so17_t1b_v2_smol_tmp.json"

    env = os.environ.copy()
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env.setdefault("HF_HOME", "/mnt/work/cache/huggingface")

    cmd_q = [
        sys.executable, "-u", __file__, "--worker",
        "--model", "Qwen/Qwen3-4B", "--device", "cuda:0",
        "--packets_jsonl", str(p_path), "--out_json", str(q_tmp),
        "--steps_a", str(args.steps_a), "--steps_b", str(args.steps_b),
    ]
    cmd_s = [
        sys.executable, "-u", __file__, "--worker",
        "--model", "HuggingFaceTB/SmolLM2-1.7B-Instruct", "--device", "cuda:1",
        "--packets_jsonl", str(p_path), "--out_json", str(s_tmp),
        "--steps_a", str(args.steps_a), "--steps_b", str(args.steps_b),
    ]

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

    cross_agree = {
        "organ_a_cal_gate": compute_cross_organ_agreement(q_res["records_a"], s_res["records_a"], "cal"),
        "organ_b_raw": compute_cross_organ_agreement(q_res["records_b"], s_res["records_b"], "raw"),
        "organ_b_cal_gate": compute_cross_organ_agreement(q_res["records_b"], s_res["records_b"], "cal"),
        "organ_c_raw": compute_cross_organ_agreement(q_res["records_c"], s_res["records_c"], "raw"),
        "organ_c_cal_gate": compute_cross_organ_agreement(q_res["records_c"], s_res["records_c"], "cal"),
    }

    samples = extract_representative_samples(q_res, s_res)

    def strip_model_res(r: Dict[str, Any]) -> Dict[str, Any]:
        return {k: v for k, v in r.items() if k not in ("records_a", "records_b", "records_c")}

    compact = {
        "campaign": "EXP-0012 SO-17 Track 1B-v2 Real Track 1A Packets Organ Comparison",
        "seed_band": "226151..226154",
        "roots_evaluated": roots,
        "packets_source": str(p_path),
        "silent_control_note": (
            "Explicit audit flag: in Track 1A v1 packets (so17_t1a_diag_packets.jsonl), "
            "all silent_control packets carry exact zeroed z_comm = [0]*32, making norm separation trivial; "
            "norm-matched SHAM_NOISE (||z||=1.0) and SHAM_SHUFFLED (||z||=1.0) test non-trivial manifold abstention."
        ),
        "total_wall_seconds": round(time.time() - t0, 2),
        "simple_transparent_readout": readout_res,
        "qwen3_4b": strip_model_res(q_res),
        "smollm2_1_7b": strip_model_res(s_res),
        "cross_organ_agreement": cross_agree,
        "representative_samples": samples,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(compact, f, indent=2)

    q_tmp.unlink(missing_ok=True)
    s_tmp.unlink(missing_ok=True)
    print(f"Saved compact Track 1B-v2 real-packet comparison -> {out_path} ({compact['total_wall_seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
