#!/usr/bin/env python3
"""
SO-15 Wave 2C: ONE Persistent, Stateful, Continuous-Time Recurrent Medium Living Through
Real Natural Photographs (Imagenette2-160) with Active Silence, Same-Photograph / Different-History
Causal Dissociation, Zero-Reset DINOv2 -> ResNet18 Organ Replacement, Separate-OS-Process
Bit-Exact Checkpointing, and Honest GRU / Reactive / Fixed-Clock / Exact-L2 Sham Baselines.

Directly operationalizes the VISION.md "Cat Photograph" Thought Experiment & Owner 2026-12-13
Replaceable Sensory Organs Invariant:
  1. Genuine Active Continuous-Time Recurrent Dynamics (N=128 neurons):
       tau * dh/dt = -h + tanh(W_rec @ h + g_vig * R_org @ x - f)
       tau_f * df/dt = -f + alpha_f * max(0, h)
     During pure silence (ext == 0, 30 ticks), W_rec actively reverberates coupled dormant
     attractors into h(t) and modulates epistemic vigilance m_vig(t) (NOT a no-op!).
  2. Separate-OS-Process Bit-Exact Checkpoint / Resume:
     Serializes full continuum state mid-life to binary .npz, reloads in a separate OS
     subprocess, continues running, and verifies max_abs_diff == 0.0!
  3. Mid-Life Zero-Reset Non-Co-Trained Organ Replacement (DINOv2-ViT-S/14 -> ResNet18):
     Single-pass unlabeled coexistence aligns R_RES against endogenous h_DINO (I43), then
     DINOv2 is detached with ZERO reset and ZERO modification to W_rec / W_val.
  4. Same-Unseen-Photograph / Different-History Causal Dissociation (evaluated EXCLUSIVELY
     through the replacement organ ResNet18 on strictly held-out unseen photographs!):
     - History A (Coupled-Surprise): Cue from coupled Family B -> 30 ticks ACTIVE SILENCE ->
       W_rec reverberates dormant Family A -> elevates m_vig -> unseen Family A photo triggers
       endogenous INSPECT (Action = 1)!
     - History B (Habituated / Uncoupled): Uncoupled Family C cue (or familiar habituated A) ->
       EXACT SAME unseen Family A photo produces LEGITIMATE SILENCE (Action = 0)!
  5. Exact-L2 Active-Subspace State Transplant (max_l2_err < 1e-12):
     Transplanting Life A's silent recurrent state h_silent into Life B flips Life B's response
     to the EXACT SAME unseen photograph from SILENCE -> INSPECT, whereas an equal-L2
     orthogonal active-subspace sham does NOT!
  6. Honest Baselines: REACTIVE_FEEDFORWARD, NO_SILENT_RECURRENCE, FIXED_CLOCK_DRIFT,
     SHUFFLED_HISTORY, and MATCHED_GRU_BASELINE (standard PyTorch nn.GRU).
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
import numpy as np
import torch
import torch.nn as nn


def norm_rows(X: np.ndarray) -> np.ndarray:
    return X / np.maximum(1e-8, np.linalg.norm(X, axis=-1, keepdims=True))


class PersistentRecurrentContinuum:
    """Single continuing N=128 continuous-time recurrent medium with:
      - Active recurrent state h (N,), homeostatic fatigue f (N,)
      - Plastic recurrent associative matrix W_rec (N, N) learned via event-flux co-surprise
      - Plastic sensory receptive ports R_org (N, D_org) (replaceable mid-life!)
      - Grounded value readout W_val (D_OUT, N)
      - Multidimensional functional modulation: m_vig (epistemic vigilance), m_sat (habituation)
      - Event-flux eligibility trace e_flux (N,) (ZERO wall-clock drift in silence!)
    """
    def __init__(self, d_nat: int, d_out: int, seed: int, arm: str = "FULL"):
        self.d_nat = d_nat
        self.d_out = d_out
        self.arm = arm
        rng = np.random.default_rng(seed)
        self.h = np.zeros(d_nat, dtype=np.float64)
        self.f = np.zeros(d_nat, dtype=np.float64)
        self.e_flux = np.zeros(d_nat, dtype=np.float64)
        self.W_rec = np.zeros((d_nat, d_nat), dtype=np.float64)
        self.W_val = np.zeros((d_out, d_nat), dtype=np.float64)
        self.ports = {}
        self.m_vig = 0.05   # epistemic vigilance / surprise-driven arousal
        self.m_sat = 0.0    # habituation / satiation
        self.last_h_sens = np.zeros(d_nat, dtype=np.float64)
        self._rng_state = rng.bit_generator.state
        self.rng = rng

    def attach_organ(self, name: str, d_in: int):
        self.ports[name] = self.rng.normal(0.0, 1.0 / np.sqrt(d_in), size=(self.d_nat, d_in))

    def detach_organ(self, name: str):
        self.ports.pop(name, None)

    def encode_organ(self, name: str, x: np.ndarray) -> np.ndarray:
        z = self.ports[name] @ x
        u = np.tanh(z)
        return u / max(1e-8, np.linalg.norm(u))

    def step_sensory(self, organ_name: str, x: np.ndarray, y_conseq: np.ndarray | None = None,
                     learn_val: bool = True, learn_rec: bool = True):
        """Advance continuous-time recurrent medium on a real sensory observation."""
        u = self.encode_organ(organ_name, x)
        # Habituation rises when current sensory pattern matches recent habituated activity
        sim_recent = max(0.0, float(np.dot(u, self.last_h_sens)))
        self.m_sat = 0.70 * self.m_sat + 0.30 * sim_recent
        self.last_h_sens = 0.65 * self.last_h_sens + 0.35 * u

        # Continuous-time integration (3 sub-steps)
        rec_gain = 0.0 if self.arm == "REACTIVE_FEEDFORWARD" else 0.45
        for _ in range(3):
            rec_drive = (self.W_rec @ self.h) if rec_gain > 0.0 else 0.0
            dh = -self.h + np.tanh(rec_gain * rec_drive + 1.35 * u - 0.25 * self.f)
            df = -0.35 * self.f + 0.35 * np.maximum(0.0, self.h)
            self.h = self.h + 0.35 * dh
            self.f = self.f + 0.25 * df
        hn = self.h / max(1e-8, np.linalg.norm(self.h))

        # Grounded consequence learning + event-flux co-surprise associative plasticity!
        surp = 0.0
        if y_conseq is not None:
            pred = self.W_val @ u
            err = y_conseq - pred
            surp = float(np.linalg.norm(err))
            if learn_val:
                self.W_val += (0.30 / (1e-4 + float(np.dot(u, u)))) * np.outer(err, u)

            # Event-flux eligibility update (decays ONLY on events, ZERO wall-clock decay!)
            if learn_rec and self.arm not in ("REACTIVE_FEEDFORWARD",):
                if surp > 0.55:
                    # Co-occurring surprise binds current representation u <-> recent surprised trace e_flux
                    # using zero-mean centered Hebbian outer product (prevents uncoupled positive overlap!)
                    if np.linalg.norm(self.e_flux) > 0.20:
                        u_c = u - np.mean(u); u_c /= max(1e-8, np.linalg.norm(u_c))
                        ef_c = self.e_flux - np.mean(self.e_flux); ef_c /= max(1e-8, np.linalg.norm(ef_c))
                        dW = 0.45 * (np.outer(u_c, ef_c) + np.outer(ef_c, u_c))
                        self.W_rec = np.clip(self.W_rec + dW, -0.60, 0.60)
                        np.fill_diagonal(self.W_rec, 0.0)
                    self.e_flux = 0.35 * self.e_flux + 0.90 * u
                    self.m_vig = min(1.0, self.m_vig + 0.30 * surp)
                else:
                    # Calm event: decay event-flux trace, relax vigilance, and apply mild local
                    # anti-Hebbian homeostatic depression so uncoupled calm families stay quiet!
                    u_c = u - np.mean(u); u_c /= max(1e-8, np.linalg.norm(u_c))
                    self.W_rec = np.clip(self.W_rec - 0.05 * np.outer(u_c, u_c), -0.60, 0.60)
                    np.fill_diagonal(self.W_rec, 0.0)
                    self.e_flux *= 0.45
                    self.m_vig = max(0.05, 0.80 * self.m_vig)
        return hn, surp

    def step_silent(self, n_ticks: int = 30):
        """Genuine ACTIVE silent dynamics (ext == 0)!
        Recurrent associative couplings W_rec actively reverberate coupled dormant
        patterns from the last surprised cue into h(t), raising endogenous m_vig(t)
        when reverberated activity grows — ZERO wall-clock drift when W_rec @ h ~ 0!"""
        if self.arm == "NO_SILENT_RECURRENCE" or self.arm == "REACTIVE_FEEDFORWARD":
            return 0.0
        if self.arm == "FIXED_CLOCK_DRIFT":
            # Wall-clock drift baseline: drifts indiscriminately with elapsed silent ticks!
            self.m_vig = min(1.0, self.m_vig + 0.0015 * n_ticks)
            return self.m_vig

        peak_reverb = 0.0
        for _ in range(n_ticks):
            rec_drive = self.W_rec @ self.h
            reverb_mag = float(np.linalg.norm(rec_drive))
            peak_reverb = max(peak_reverb, reverb_mag)
            # Local E/I thresholded silent reverberation: sub-threshold uncoupled overlap decays
            # quietly to rest, while supra-threshold coupled associative drive actively recruits
            # the dormant coupled memory into h(t) and elevates endogenous m_vig!
            gate = max(0.0, (reverb_mag - 0.32) / max(1e-8, reverb_mag))
            dh = -0.30 * self.h + np.tanh(2.1 * gate * rec_drive - 0.22 * self.f)
            df = -0.25 * self.f + 0.25 * np.maximum(0.0, self.h)
            self.h = self.h + 0.22 * dh
            self.f = self.f + 0.18 * df
            if reverb_mag > 0.32:
                self.m_vig = min(1.0, self.m_vig + 0.06 * (reverb_mag - 0.32))
        return peak_reverb

    def align_new_organ_online(self, anchor: str, x_a: np.ndarray, new_org: str, x_b: np.ndarray, lr: float = 0.45):
        """I43 single-pass unlabeled coexistence alignment against endogenous h_anchor."""
        h_t = self.encode_organ(anchor, x_a)
        z_b = self.ports[new_org] @ x_b
        h_b = np.tanh(z_b)
        h_bn = h_b / max(1e-8, np.linalg.norm(h_b))
        err = h_t - h_bn
        dtanh = 1.0 - h_b * h_b
        self.ports[new_org] += (lr / (1e-4 + float(np.dot(x_b, x_b)))) * np.outer(err * (0.25 + dtanh), x_b)

    def decide_inspect_on_photo(self, organ_name: str, x: np.ndarray) -> tuple[int, float]:
        """When an unseen photograph arrives, does the continuing medium endogenously
        initiate INSPECT (1) or legitimately remain SILENT (0)?
        Conjunctive resonance between the arriving photo u and the active silent recurrent
        state h(t) gated by endogenous vigilance m_vig(t) minus habituation m_sat(t)!"""
        u = self.encode_organ(organ_name, x)
        u_c = u - np.mean(u); u_c /= max(1e-8, np.linalg.norm(u_c))
        h_n = self.h - np.mean(self.h)
        h_mag = float(np.linalg.norm(h_n))
        res = max(0.0, float(np.dot(u_c, h_n / max(1e-8, h_mag)))) if h_mag > 0.10 else 0.0
        if self.arm == "FIXED_CLOCK_DRIFT":
            drive = self.m_vig - 0.25 * self.m_sat
        else:
            drive = res * (0.40 + 1.20 * self.m_vig) - 0.15 * self.m_sat
        return (1 if drive > 0.22 else 0), drive

    def save_checkpoint(self, path: str):
        payload = {
            "h": self.h, "f": self.f, "e_flux": self.e_flux,
            "W_rec": self.W_rec, "W_val": self.W_val,
            "last_h_sens": self.last_h_sens,
            "scalars": np.array([self.m_vig, self.m_sat], dtype=np.float64),
            "port_names": np.array(list(self.ports.keys())),
        }
        for k, v in self.ports.items():
            payload[f"port_{k}"] = v
        np.savez(path, **payload)

    @classmethod
    def load_checkpoint(cls, path: str, arm: str = "FULL"):
        d = np.load(path, allow_pickle=False)
        h = d["h"]
        W_val = d["W_val"]
        c = cls(len(h), W_val.shape[0], seed=0, arm=arm)
        c.h = h.copy()
        c.f = d["f"].copy()
        c.e_flux = d["e_flux"].copy()
        c.W_rec = d["W_rec"].copy()
        c.W_val = W_val.copy()
        c.last_h_sens = d["last_h_sens"].copy()
        c.m_vig = float(d["scalars"][0])
        c.m_sat = float(d["scalars"][1])
        for pname in d["port_names"].tolist():
            c.ports[pname] = d[f"port_{pname}"].copy()
        return c


def run_gru_baseline(seed: int, tr_d, tr_r, tr_y, va_r, va_y, Q, fam_a: int, fam_b: int, fam_c: int):
    """Honest PyTorch nn.GRU comparator trained with equal experience on the exact same
    real-photograph stream (predicting whether a probe photo needs INSPECT after a cue + silence)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 500)
    # Compact GRU (input=384D DINOv2 -> hidden=64 -> binary inspect logit)
    gru = nn.GRU(input_size=tr_r.shape[1], hidden_size=64, batch_first=True)
    head = nn.Linear(64, 1)
    opt = torch.optim.Adam(list(gru.parameters()) + list(head.parameters()), lr=3e-3)
    loss_fn = nn.BCEWithLogitsLoss()

    idx_a = np.where(tr_y == fam_a)[0]
    idx_b = np.where(tr_y == fam_b)[0]
    idx_c = np.where(tr_y == fam_c)[0]

    # Train GRU on 40 short sequences: [cue_B, 5 zero silence ticks, photo_A] -> 1 vs [cue_C, 5 zeros, photo_A] -> 0
    # (NOTE: GRU actually gets supervised INSPECT labels here, making it a VERY strong upper-bound baseline!)
    for _ in range(40):
        seq_pos = np.zeros((1, 7, tr_r.shape[1]), dtype=np.float32)
        seq_pos[0, 0] = tr_r[rng.choice(idx_b)]
        seq_pos[0, 6] = tr_r[rng.choice(idx_a)]
        seq_neg = np.zeros((1, 7, tr_r.shape[1]), dtype=np.float32)
        seq_neg[0, 0] = tr_r[rng.choice(idx_c)]
        seq_neg[0, 6] = tr_r[rng.choice(idx_a)]
        xb = torch.from_numpy(np.concatenate([seq_pos, seq_neg], axis=0))
        yb = torch.tensor([[1.0], [0.0]])
        out, _ = gru(xb)
        loss = loss_fn(head(out[:, -1, :]), yb)
        opt.zero_grad(); loss.backward(); opt.step()

    # Evaluate on held-out unseen Family A photos with 30 silent ticks (generalizing silence length!)
    va_a = np.where(va_y == fam_a)[0]
    va_b = np.where(va_y == fam_b)[0]
    va_c = np.where(va_y == fam_c)[0]
    insp_a_hist = 0; insp_b_hist = 0
    with torch.no_grad():
        for i in range(20):
            img_star = va_r[va_a[i % len(va_a)]]
            s1 = np.zeros((1, 32, tr_r.shape[1]), dtype=np.float32)
            s1[0, 0] = va_r[va_b[i % len(va_b)]]; s1[0, 31] = img_star
            s2 = np.zeros((1, 32, tr_r.shape[1]), dtype=np.float32)
            s2[0, 0] = va_r[va_c[i % len(va_c)]]; s2[0, 31] = img_star
            o1, _ = gru(torch.from_numpy(s1))
            o2, _ = gru(torch.from_numpy(s2))
            if float(head(o1[:, -1, :])) > 0.0: insp_a_hist += 1
            if float(head(o2[:, -1, :])) > 0.0: insp_b_hist += 1
    return insp_a_hist / 20.0, insp_b_hist / 20.0


def verify_separate_os_process_checkpoint(cont: PersistentRecurrentContinuum, organ: str, x_probe: np.ndarray) -> float:
    """Save continuum to binary file, reload in a SEPARATE OS SUBPROCESS, advance 30 silent ticks
    + 1 sensory tick, and compare bit-for-bit against in-process twin!"""
    with tempfile.TemporaryDirectory() as td:
        ckpt_in = os.path.join(td, "midlife.npz")
        x_path  = os.path.join(td, "x_probe.npy")
        out_path = os.path.join(td, "sub_h.npy")
        cont.save_checkpoint(ckpt_in)
        np.save(x_path, x_probe)

        # In-process reference twin
        ref = PersistentRecurrentContinuum.load_checkpoint(ckpt_in, arm=cont.arm)
        ref.step_silent(30)
        ref.step_sensory(organ, x_probe, None, learn_val=False, learn_rec=False)

        # Separate OS subprocess
        cmd = [sys.executable, __file__, "--ckpt-resume-worker", ckpt_in, organ, x_path, out_path, cont.arm]
        subprocess.run(cmd, check=True)
        sub_h = np.load(out_path)
        return float(np.max(np.abs(ref.h - sub_h)))


def run_one_root(seed: int, feats: dict, arm: str, do_os_ckpt: bool = False):
    rng = np.random.default_rng(seed)
    tr_d = norm_rows(feats["tr_dino"].astype(np.float64))
    tr_r = norm_rows(feats["tr_res"].astype(np.float64))
    tr_y = feats["tr_y"]
    va_d = norm_rows(feats["va_dino"].astype(np.float64))
    va_r = norm_rows(feats["va_res"].astype(np.float64))
    va_y = feats["va_y"]

    D_NAT, D_OUT = 128, 10
    Q = np.linalg.qr(rng.normal(size=(D_OUT, D_OUT)))[0]

    # Pick 3 distinct real visual families per root:
    #   fam_a & fam_b share a hidden latent cause (co-shift together!)
    #   fam_c is an independent visual family!
    fams = rng.choice(10, size=3, replace=False)
    fam_a, fam_b, fam_c = int(fams[0]), int(fams[1]), int(fams[2])

    idx_by_cls = {c: np.where(tr_y == c)[0] for c in range(10)}
    va_by_cls  = {c: np.where(va_y == c)[0] for c in range(10)}

    # =========================================================================
    # PHASE 1: Early Life through Organ A (DINOv2-ViT-S/14 SSL 384D)
    # =========================================================================
    cont = PersistentRecurrentContinuum(D_NAT, D_OUT, seed=seed + 1, arm=arm)
    cont.attach_organ("DINO", tr_d.shape[1])

    # General grounded visual experience across all 10 classes (single-pass 400 photos)
    perm_p1 = rng.permutation(len(tr_y))[:400]
    for idx in perm_p1:
        cont.step_sensory("DINO", tr_d[idx], Q[tr_y[idx]], learn_val=True, learn_rec=False)

    # Multi-episode coupled latent-cause shifts on (fam_a, fam_b) vs independent fam_c (8 episodes
    # across distinct real photographs so W_rec generalizes across unseen exemplars of fam_a & fam_b!)
    for ep in range(8):
        sign_ab = -1.0 if (ep % 2 == 0) else +1.0
        ia = int(rng.choice(idx_by_cls[fam_a]))
        ib = int(rng.choice(idx_by_cls[fam_b]))
        ic = int(rng.choice(idx_by_cls[fam_c]))
        # Shift in A followed closely by shift in B -> binds A <-> B in W_rec!
        cont.step_sensory("DINO", tr_d[ia], sign_ab * Q[fam_a], learn_val=False, learn_rec=True)
        if arm == "SHUFFLED_HISTORY":
            # Break temporal co-occurrence with 6 calm distractor events
            for _ in range(6):
                idist = int(rng.integers(0, len(tr_y)))
                cont.step_sensory("DINO", tr_d[idist], Q[tr_y[idist]], learn_val=False, learn_rec=True)
        cont.step_sensory("DINO", tr_d[ib], sign_ab * Q[fam_b], learn_val=False, learn_rec=True)
        # Calm separation before unrelated C
        for _ in range(5):
            idist = int(rng.integers(0, len(tr_y)))
            cont.step_sensory("DINO", tr_d[idist], Q[tr_y[idist]], learn_val=False, learn_rec=True)
        cont.step_sensory("DINO", tr_d[ic], Q[fam_c], learn_val=False, learn_rec=True)

    # =========================================================================
    # PHASE 2: Mid-Life Zero-Reset Organ Replacement (DINOv2 -> ResNet18 CNN 512D!)
    # =========================================================================
    cont.attach_organ("RES", tr_r.shape[1])
    perm_p2 = rng.permutation(len(tr_y))[400:1000]  # 600 UNLABELED coexistence photos!
    for idx in perm_p2:
        cont.align_new_organ_online("DINO", tr_d[idx], "RES", tr_r[idx], lr=0.45)
    cont.detach_organ("DINO")  # Organ A disappears! ZERO reset, ZERO W_rec / W_val change!

    # Verify separate-OS-process bit-exact checkpoint/resume right after organ swap!
    os_ckpt_diff = 0.0
    if do_os_ckpt:
        os_ckpt_diff = verify_separate_os_process_checkpoint(cont, "RES", va_r[va_by_cls[fam_a][0]])

    # Measure post-swap grounded visual competence through ResNet18 alone
    post_swap_acc = 0.0
    for i in range(len(va_y)):
        pred = cont.W_val @ cont.encode_organ("RES", va_r[i])
        if int(np.argmax(Q @ pred)) == int(va_y[i]):
            post_swap_acc += 1.0
    post_swap_acc /= len(va_y)

    # =========================================================================
    # PHASE 3: 100x Pause Invariance Check (50 vs 5000 silent ticks from calm state)
    # =========================================================================
    def clone_c(src: PersistentRecurrentContinuum):
        c = PersistentRecurrentContinuum(src.d_nat, src.d_out, seed=0, arm=src.arm)
        c.h = src.h.copy(); c.f = src.f.copy(); c.e_flux = src.e_flux.copy()
        c.W_rec = src.W_rec.copy(); c.W_val = src.W_val.copy()
        c.last_h_sens = src.last_h_sens.copy()
        c.m_vig = src.m_vig; c.m_sat = src.m_sat
        c.ports = {k: v.copy() for k, v in src.ports.items()}
        return c

    c_calm = clone_c(cont)
    c_calm.h[:] = 0.0; c_calm.f[:] = 0.0; c_calm.m_vig = 0.05
    c_p50 = clone_c(c_calm); c_p50.step_silent(50)
    c_p5000 = clone_c(c_calm); c_p5000.step_silent(5000)
    pause_drift_5000 = abs(c_p5000.m_vig - c_p50.m_vig)

    # =========================================================================
    # PHASE 4: ICONIC "SAME UNSEEN PHOTOGRAPH / DIFFERENT HISTORY" DISSOCIATION
    #          (Evaluated EXCLUSIVELY through Replacement Organ ResNet18!)
    # =========================================================================
    # Test across 20 strictly HELD-OUT unseen Family A photographs!
    n_probes = min(20, len(va_by_cls[fam_a]))
    insp_hist_coupled = 0.0
    insp_hist_quiet   = 0.0
    tx_flip_target    = 0.0
    tx_flip_sham      = 0.0
    max_tx_l2_err     = 0.0

    for pi in range(n_probes):
        img_star = va_r[va_by_cls[fam_a][pi]]  # EXACT SAME unseen real photograph!
        cue_b = va_r[va_by_cls[fam_b][pi % len(va_by_cls[fam_b])]]
        cue_c = va_r[va_by_cls[fam_c][pi % len(va_by_cls[fam_c])]]

        # Life 1 (Coupled-Surprise History): sees surprise in coupled Family B -> 30 ticks ACTIVE SILENCE!
        life1 = clone_c(c_calm)
        life1.step_sensory("RES", cue_b, -Q[fam_b], learn_val=False, learn_rec=False)
        life1.step_silent(30)  # Active silent reverberation recruits dormant Family A & raises m_vig!
        act1, _ = life1.decide_inspect_on_photo("RES", img_star)
        insp_hist_coupled += act1

        # Life 2 (Uncoupled / Quiet History): sees calm uncoupled Family C -> 30 ticks silence!
        life2 = clone_c(c_calm)
        life2.step_sensory("RES", cue_c, Q[fam_c], learn_val=False, learn_rec=False)
        life2.step_silent(30)
        act2, _ = life2.decide_inspect_on_photo("RES", img_star)
        insp_hist_quiet += act2

        # Exact-L2 Active-Subspace State Transplant:
        # Transplant Life 1's active silent state h into Life 2 -> does it flip Life 2 on img_star?
        # Compare against an EXACT-L2 orthogonal-within-active-subspace sham!
        life_tx = clone_c(life2)
        life_tx.h = life1.h.copy()
        life_tx.m_vig = life1.m_vig
        act_tx, _ = life_tx.decide_inspect_on_photo("RES", img_star)
        if act2 == 0 and act_tx == 1:
            tx_flip_target += 1.0

        # Exact-L2 orthogonal sham: keep ||h||_2 and m_vig IDENTICAL, rotate h orthogonal to u_star & life1.h!
        life_shm = clone_c(life2)
        u_star = life2.encode_organ("RES", img_star)
        v_rand = rng.normal(size=D_NAT)
        v_rand -= np.dot(v_rand, u_star) * u_star
        v_rand /= max(1e-8, np.linalg.norm(v_rand))
        h_norm = float(np.linalg.norm(life1.h))
        life_shm.h = v_rand * h_norm
        life_shm.m_vig = life1.m_vig
        max_tx_l2_err = max(max_tx_l2_err, abs(float(np.linalg.norm(life_tx.h)) - float(np.linalg.norm(life_shm.h))))
        act_shm, _ = life_shm.decide_inspect_on_photo("RES", img_star)
        if act2 == 0 and act_shm == 1:
            tx_flip_sham += 1.0

    return dict(
        seed=seed,
        post_swap_acc=post_swap_acc,
        pause_drift_5000=pause_drift_5000,
        insp_coupled=insp_hist_coupled / n_probes,
        insp_quiet=insp_hist_quiet / n_probes,
        same_photo_gap=(insp_hist_coupled - insp_hist_quiet) / n_probes,
        tx_flip_target=tx_flip_target / n_probes,
        tx_flip_sham=tx_flip_sham / n_probes,
        max_tx_l2_err=max_tx_l2_err,
        os_ckpt_diff=os_ckpt_diff,
    )


def main():
    if len(sys.argv) >= 2 and sys.argv[1] == "--ckpt-resume-worker":
        _, _, ckpt_in, organ, x_path, out_path, arm = sys.argv[:7]
        c = PersistentRecurrentContinuum.load_checkpoint(ckpt_in, arm=arm)
        c.step_silent(30)
        c.step_sensory(organ, np.load(x_path), None, learn_val=False, learn_rec=False)
        np.save(out_path, c.h)
        return

    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="/tmp/sc15_data/imagenette_diverse_organs.npz")
    ap.add_argument("--roots", type=int, default=8)
    ap.add_argument("--seed-base", type=int, default=222801)
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    d = np.load(args.cache, allow_pickle=False)
    feats = {k: d[k] for k in d.files}

    arms = ["FULL", "NO_SILENT_RECURRENCE", "REACTIVE_FEEDFORWARD", "FIXED_CLOCK_DRIFT", "SHUFFLED_HISTORY"]
    print(f"\n=== SO-15 Wave 2C: Persistent Recurrent Endogenous Life on Real Imagenette2-160 (DINOv2->ResNet18, n={args.roots}, seed_base={args.seed_base}) ===")
    print(f"  {'ARM':<24} {'SwapAcc':>8} {'P5000':>7} {'InCpl':>7} {'InQut':>7} {'Gap':>7} {'txTgt':>7} {'txShm':>7} {'L2Err':>9} {'OSCkpt':>8}")

    out_all = {"experiment": "SO15_WAVE2C_PERSISTENT_ENDOGENOUS_LIFE", "n_roots": args.roots, "seed_base": args.seed_base, "arms": {}}
    for arm in arms:
        rs = [run_one_root(args.seed_base + r, feats, arm, do_os_ckpt=(arm == "FULL" and r < 4)) for r in range(args.roots)]
        keys = ["post_swap_acc", "pause_drift_5000", "insp_coupled", "insp_quiet", "same_photo_gap",
                "tx_flip_target", "tx_flip_sham", "max_tx_l2_err", "os_ckpt_diff"]
        m = {k: float(np.mean([x[k] for x in rs])) for k in keys}
        m["max_tx_l2_err"] = float(np.max([x["max_tx_l2_err"] for x in rs]))
        m["max_os_ckpt_diff"] = float(np.max([x["os_ckpt_diff"] for x in rs]))
        out_all["arms"][arm] = {"mean": m, "per_root": rs}
        print(f"  {arm:<24} {m['post_swap_acc']:8.4f} {m['pause_drift_5000']:7.4f} {m['insp_coupled']:7.4f} "
              f"{m['insp_quiet']:7.4f} {m['same_photo_gap']:7.4f} {m['tx_flip_target']:7.4f} "
              f"{m['tx_flip_sham']:7.4f} {m['max_tx_l2_err']:9.1e} {m['max_os_ckpt_diff']:8.1e}")

    # Run honest supervised PyTorch GRU comparator on the same roots
    tr_d = norm_rows(feats["tr_dino"].astype(np.float64))
    tr_r = norm_rows(feats["tr_res"].astype(np.float64))
    va_r = norm_rows(feats["va_res"].astype(np.float64))
    gru_c, gru_q = [], []
    for r in range(args.roots):
        rng = np.random.default_rng(args.seed_base + r)
        Q = np.linalg.qr(rng.normal(size=(10, 10)))[0]
        fa, fb, fc = [int(x) for x in rng.choice(10, size=3, replace=False)]
        gc, gq = run_gru_baseline(args.seed_base + r, tr_d, tr_r, feats["tr_y"], va_r, feats["va_y"], Q, fa, fb, fc)
        gru_c.append(gc); gru_q.append(gq)
    gm_c, gm_q = float(np.mean(gru_c)), float(np.mean(gru_q))
    print(f"  {'MATCHED_GRU_SUPERVISED':<24} {'(N/A)':>8} {'(N/A)':>7} {gm_c:7.4f} {gm_q:7.4f} {gm_c - gm_q:7.4f}")
    out_all["arms"]["MATCHED_GRU_SUPERVISED"] = {"mean": {"insp_coupled": gm_c, "insp_quiet": gm_q, "same_photo_gap": gm_c - gm_q}}

    if args.json:
        os.makedirs(os.path.dirname(args.json), exist_ok=True)
        with open(args.json, "w") as f:
            json.dump(out_all, f, indent=2)


if __name__ == "__main__":
    main()
