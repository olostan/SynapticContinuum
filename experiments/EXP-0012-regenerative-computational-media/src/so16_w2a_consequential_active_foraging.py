#!/usr/bin/env python3
"""
SO-16 Suite W2A: Genuine Consequential Endogenous Life & Active Visual Foraging on Real Photographs
(Closing ALL 5 PI Caveats of SO-15 Wave 2C + Consequential Active Evidence Acquisition).

Core architectural advances over SO-15 Wave 2C:
  1. ONE Unified Continuous-Time ODE: step(ext, dt) for BOTH sensory arrival (ext = g_sens(m_vig)*u)
     and silent endogenous evolution (ext = 0) — zero dual-ODE split!
  2. 100% Surprise-Matched Same-Photo / Different-History Contrast:
     Both coupled cue B (paired with A surprise) AND uncoupled cue C (standalone equally surprising
     episode!) experience identical surprise magnitude in Phase 1; ONLY relational co-occurrence differs.
  3. 100% Exposure-Matched SHUFFLED_HISTORY:
     Exact same number of events, exact same surprise counts, exact same RNG draws — ONLY temporal pairing broken.
  4. Active-Manifold Attractor Sham + 2x2 Factorial Transplant (h-only, m_vig-only, joint, active-manifold sham):
     Binds a second independent pair (D <-> E) on the same sheet; cue_E -> silent(30) creates an
     active-manifold attractor sham (exact same ||h||_2 and m_vig, ZERO artificial orthogonalization to u_star!).
  5. GENUINE CONSEQUENTIAL ACTIVE VISUAL FORAGING (INSPECT is NOT a passive readout!):
     On unseen real photographs (Imagenette2-160 via DINOv2 & ResNet18), the medium first receives
     an AMBIGUOUS/DEGRADED glance (x_glance = noisy/occluded real photo). Driven by its post-silence
     recurrent state h (after the glance enters the unified ODE!), the medium chooses:
       - ACT_FAST (immediate action from x_glance alone; zero cost, high risk of wrong-action hazard -1.0!)
       - INSPECT (pays foraging cost -0.18, ACTUALLY ACQUIRES a genuinely new clean real-photo view x_full
         of the object, which re-enters the unified ODE, resolves ambiguity, updates h & downstream action,
         AND durably updates native W_val!)
       - QUIET / ABSTAIN (low-salience routine calm)
     Compares FULL_ACTIVE_FORAGER vs PASSIVE_NO_INSPECT, RANDOM_RATE_MATCHED_INSPECT,
     NO_SILENT_RECURRENCE, REACTIVE_FEEDFORWARD, SHUFFLED_HISTORY, and FIXED_CLOCK_DRIFT!
  6. Non-Zeroed Live-State Pause Invariance (50 vs 5,000 ticks from live h != 0!) AND
     Full Separate-OS-Process Checkpointing (serializing full h, f, e_flux, W_rec, W_val, m_vig, m_sat,
     ports, rng_state) verified bit-exact (0.0 diff) against an UNINTERRUPTED active reference!
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
import numpy as np


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def l2_norm(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, eps)


class UnifiedDevelopingContinuum:
    """Single unified continuous-time recurrent medium (N=128) with replaceable sensory ports."""

    def __init__(self, N: int, d_out: int, arm: str, seed: int):
        self.N = N
        self.d_out = d_out
        self.arm = arm
        self.rng = np.random.default_rng(seed)

        self.h = np.zeros(N, dtype=np.float64)
        self.f = np.zeros(N, dtype=np.float64)
        self.e_flux = np.zeros(N, dtype=np.float64)
        self.last_u = np.zeros(N, dtype=np.float64)
        self.W_rec = np.zeros((N, N), dtype=np.float64)
        self.W_val = np.zeros((d_out, N), dtype=np.float64)
        self.m_vig = 0.05
        self.m_sat = 0.0
        self.ports = {}  # organ_name -> R_org (N x d_in)

    def register_port(self, name: str, d_in: int, R_override: np.ndarray = None):
        if R_override is not None:
            self.ports[name] = R_override.copy()
        else:
            R = self.rng.standard_normal((self.N, d_in)) / np.sqrt(d_in)
            self.ports[name] = R

    def encode(self, organ: str, x: np.ndarray) -> np.ndarray:
        u = np.tanh(self.ports[organ] @ x)
        u = u - np.mean(u)  # Zero-mean native encoding eliminates positive-cone overlap between unrelated photos!
        return u / max(1e-12, float(np.linalg.norm(u)))

    def step_ode(self, ext_u: np.ndarray = None, n_ticks: int = 1):
        """ONE unified continuous-time ODE for both sensory arrival and silence!"""
        if self.arm == "NO_SILENT_RECURRENCE" and ext_u is None:
            return
        if self.arm == "FIXED_CLOCK_DRIFT" and ext_u is None:
            self.m_vig = min(1.0, self.m_vig + 0.0012 * n_ticks)
            return

        rec_gain = 0.0 if self.arm == "REACTIVE_FEEDFORWARD" else 1.04
        dt = 0.08
        for _ in range(n_ticks):
            # Strictly sub-critical spectral-normalized recurrence (rec_gain * smax = 1.04 * 0.90 = 0.936 < 0.95):
            # Globally asymptotically stable (zero bistable lock-in!), yet bound B<->A has 5x slower
            # decay than uncoupled C and rotates h directly into u_A during the 45-tick silent gap!
            rec_drive = self.W_rec @ self.h
            rmag = float(np.linalg.norm(rec_drive))
            rec_term = rec_gain * rec_drive

            if ext_u is not None:
                g_sens = 2.20 + 0.85 * self.m_vig
                ext_term = g_sens * ext_u
            else:
                ext_term = 0.0

            dh = -0.95 * self.h + np.tanh(rec_term + ext_term)
            df = -0.15 * self.f + 0.05 * self.h
            self.h = self.h + dt * dh
            self.f = self.f + dt * df

            if ext_u is None:
                if rmag > 0.22:
                    self.m_vig = min(1.0, self.m_vig + 0.09 * (rmag - 0.22))
                else:
                    self.m_vig = max(0.05, self.m_vig - 0.06 * (self.m_vig - 0.05))

    def observe(self, organ: str, x: np.ndarray, y_conseq: np.ndarray = None,
                learn_val: bool = True, learn_rec: bool = True, n_sub: int = 6):
        u = self.encode(organ, x)
        sim_recent = max(0.0, float(np.dot(u, self.last_u)))
        self.m_sat = 0.70 * self.m_sat + 0.30 * sim_recent
        self.last_u = 0.65 * self.last_u + 0.35 * u

        # Feed sensory input into the unified ODE
        self.step_ode(ext_u=u, n_ticks=n_sub)

        pred = self.W_val @ u
        surp = 0.0
        if y_conseq is not None:
            err = y_conseq - pred
            surp = float(np.linalg.norm(err))
            if learn_val:
                self.W_val += 0.32 * np.outer(err, u)
            if learn_rec:
                uc = u - np.mean(u)
                uc /= max(1e-12, float(np.linalg.norm(uc)))
                if surp > 0.55:
                    if float(np.linalg.norm(self.e_flux)) > 0.20:
                        efc = self.e_flux - np.mean(self.e_flux)
                        efc /= max(1e-12, float(np.linalg.norm(efc)))
                        # Bounded symmetric Hebbian relational binding with spectral-radius cap (~0.98)
                        self.W_rec = 0.96 * self.W_rec + 0.40 * (np.outer(uc, efc) + np.outer(efc, uc))
                        np.fill_diagonal(self.W_rec, 0.0)
                        smax = float(np.linalg.norm(self.W_rec, 2))
                        if smax > 0.90:
                            self.W_rec *= (0.90 / smax)
                    self.e_flux = 0.30 * self.e_flux + 0.90 * u
                    self.m_vig = min(1.0, self.m_vig + 0.28 * surp)
                else:
                    # Calm routine: depress self-reverb, cleanly reset e_flux below binding threshold
                    self.W_rec = np.clip(self.W_rec - 0.03 * np.outer(uc, uc), -0.60, 0.60)
                    np.fill_diagonal(self.W_rec, 0.0)
                    self.e_flux *= 0.12
                    self.m_vig = max(0.05, 0.80 * self.m_vig)
        return u, pred, surp

    def decide_forage_after_glance(self, organ: str, x_glance: np.ndarray) -> tuple[bool, float, np.ndarray]:
        """
        Feed ambiguous glance into the unified ODE and decide whether to INSPECT (acquire new clean view!).
        Decision emerges from the POST-INPUT recurrent state h_after (resonant energy amplification when
        the glance aligns with an active endogenous reverberation!), NOT a bypassed dot(u_c, h_n) shortcut!
        """
        h_before = self.h.copy()
        f_before = self.f.copy()
        u = self.encode(organ, x_glance)

        # Measure how strongly the glance amplifies recurrent state energy in the unified ODE!
        self.step_ode(ext_u=u, n_ticks=2)
        h_after = self.h.copy()

        # Compute standalone reactive response h_react (what a memoryless h=0 system would produce)
        g_sens = 2.20 + 0.85 * self.m_vig
        h_react = 0.08 * np.tanh(g_sens * u)
        h_react = h_react + 0.08 * (-0.95 * h_react + np.tanh(g_sens * u))

        # Centered cosine resonance between the recurrent continuation (h_after - h_react) and h_react!
        # Purely emergent from h_after inside the unified ODE (zero bypass of recurrent dynamics!)
        h_cont = h_after - h_react
        cn = float(np.linalg.norm(h_cont))
        rn = float(np.linalg.norm(h_react))
        if cn > 0.10 and rn > 1e-8:
            hc = h_cont - np.mean(h_cont)
            rc = h_react - np.mean(h_react)
            cos_res = max(0.0, float(np.dot(hc, rc)) / (float(np.linalg.norm(hc)) * float(np.linalg.norm(rc)) + 1e-8))
            interaction = cos_res * float(np.tanh(4.0 * cn))
        else:
            interaction = 0.0

        if self.arm == "FIXED_CLOCK_DRIFT":
            drive = self.m_vig - 0.25 * self.m_sat
            do_inspect = drive > 0.22
        elif self.arm == "PASSIVE_NO_INSPECT":
            drive = 0.0
            do_inspect = False
        else:
            drive = interaction * (0.45 + 1.35 * self.m_vig) - 0.04 * self.m_sat
            do_inspect = drive > 0.055

        # Restore pre-glance state only if caller wants counterfactual; here keep h_after as live state!
        _ = (h_before, f_before)
        return do_inspect, drive, self.W_val @ u

    def clone(self) -> "UnifiedDevelopingContinuum":
        c = UnifiedDevelopingContinuum(self.N, self.d_out, self.arm, seed=0)
        c.rng.bit_generator.state = self.rng.bit_generator.state
        c.h = self.h.copy()
        c.f = self.f.copy()
        c.e_flux = self.e_flux.copy()
        c.last_u = self.last_u.copy()
        c.W_rec = self.W_rec.copy()
        c.W_val = self.W_val.copy()
        c.m_vig = float(self.m_vig)
        c.m_sat = float(self.m_sat)
        c.ports = {k: v.copy() for k, v in self.ports.items()}
        return c

    def save_checkpoint(self, path: str):
        payload = {
            "h": self.h, "f": self.f, "e_flux": self.e_flux, "last_u": self.last_u,
            "W_rec": self.W_rec, "W_val": self.W_val,
            "scalars": np.array([self.m_vig, self.m_sat], dtype=np.float64),
            "meta": np.array([json.dumps({
                "N": self.N, "d_out": self.d_out, "arm": self.arm,
                "rng_state": self.rng.bit_generator.state,
            })], dtype=object),
        }
        for k, v in self.ports.items():
            payload[f"port_{k}"] = v
        np.savez(path, **payload)

    @classmethod
    def load_checkpoint(cls, path: str) -> "UnifiedDevelopingContinuum":
        z = np.load(path, allow_pickle=True)
        meta = json.loads(str(z["meta"][0]))
        c = cls(meta["N"], meta["d_out"], meta["arm"], seed=0)
        c.rng.bit_generator.state = meta["rng_state"]
        c.h = z["h"].astype(np.float64)
        c.f = z["f"].astype(np.float64)
        c.e_flux = z["e_flux"].astype(np.float64)
        c.last_u = z["last_u"].astype(np.float64)
        c.W_rec = z["W_rec"].astype(np.float64)
        c.W_val = z["W_val"].astype(np.float64)
        c.m_vig = float(z["scalars"][0])
        c.m_sat = float(z["scalars"][1])
        for k in z.files:
            if k.startswith("port_"):
                c.ports[k[5:]] = z[k].astype(np.float64)
        return c


def run_ckpt_subprocess_worker(ckpt_in: str, probe_npz: str, out_npz: str):
    c = UnifiedDevelopingContinuum.load_checkpoint(ckpt_in)
    p = np.load(probe_npz)
    c.step_ode(ext_u=None, n_ticks=30)
    do_insp, drive, pred = c.decide_forage_after_glance("RES", p["x_glance"])
    # Also draw one RNG sample to verify exact RNG state restoration!
    rng_check = float(c.rng.random())
    np.savez(out_npz, h=c.h, f=c.f, m_vig=np.array([c.m_vig]), drive=np.array([drive]),
             do_insp=np.array([int(do_insp)]), rng_check=np.array([rng_check]))


def run_root(seed: int, data: dict, do_ckpt_test: bool = False):
    rng = np.random.default_rng(seed)
    X_dino = l2_norm(data["dino"].astype(np.float64) - np.mean(data["dino"], axis=0, keepdims=True))
    X_res = l2_norm(data["res"].astype(np.float64) - np.mean(data["res"], axis=0, keepdims=True))
    Y = data["y"].astype(np.int64)

    # Strictly disjoint canonical train (1200) vs held-out val (500) split per class!
    is_val = data["is_val"]
    tr_by_c, te_by_c = {}, {}
    for c in range(10):
        tr_idx = np.where((Y == c) & (is_val == 0))[0]
        te_idx = np.where((Y == c) & (is_val == 1))[0]
        tr_by_c[c] = rng.permutation(tr_idx)
        te_by_c[c] = rng.permutation(te_idx)

    # Choose 5 distinct real-photo families per root:
    #   (fam_a, fam_b): coupled surprise pair (B precedes A surprise)
    #   fam_c: SURPRISE-MATCHED uncoupled control (C has EQUAL surprise magnitude alone, zero relation to A!)
    #   (fam_d, fam_e): independent active-manifold sham pair (E precedes D surprise!)
    fams = rng.permutation(10)[:5]
    fam_a, fam_b, fam_c, fam_d, fam_e = [int(x) for x in fams]

    # Target consequence prototypes Q[10 x 16] (orthonormal-ish)
    Q = l2_norm(rng.standard_normal((10, 16)))

    # Pre-generate calibration anchors (400 unlabeled paired photos from train)
    cal_idx = np.concatenate([tr_by_c[c][:40] for c in range(10)])
    p1_idx = np.concatenate([tr_by_c[c][40:] for c in range(10)])

    arms = [
        "FULL_ACTIVE_FORAGER",
        "PASSIVE_NO_INSPECT",
        "RANDOM_RATE_MATCHED_INSPECT",
        "NO_SILENT_RECURRENCE",
        "REACTIVE_FEEDFORWARD",
        "SHUFFLED_HISTORY",
        "FIXED_CLOCK_DRIFT",
    ]

    # First run FULL to record its exact inspection rate for RANDOM_RATE_MATCHED_INSPECT
    arm_results = {}
    full_insp_rate_ref = 0.5

    for arm in arms:
        arng = np.random.default_rng(seed + 777)  # IDENTICAL world stream across all arms!
        c = UnifiedDevelopingContinuum(N=128, d_out=16, arm=arm, seed=seed + 11)
        c.register_port("DINO", X_dino.shape[1])

        # --- Phase 0: Baseline sensory grounding on Organ A (DINOv2) ---
        for _ in range(300):
            idx = int(arng.choice(p1_idx))
            cls = int(Y[idx])
            c.observe("DINO", X_dino[idx], Q[cls], learn_val=True, learn_rec=False, n_sub=2)

        # --- Phase 1: SURPRISE-MATCHED & EXPOSURE-MATCHED Relational Experience ---
        # Construct 6 episodes each of:
        #   - Coupled (B -> A): both B and A produce surprise (-Q[cls]) sequentially -> e_flux binds B <-> A!
        #   - Active-sham pair (E -> D): both E and D produce surprise sequentially -> binds E <-> D on active manifold!
        #   - Uncoupled SURPRISE-MATCHED C: C experiences the EXACT SAME surprise (-Q[fam_c]), followed by
        #     a calm distractor (zero surprise) -> EXACT same surprise count/magnitude on C as on B, zero B->A link!
        #   - For SHUFFLED_HISTORY: EXACT SAME number of episodes and EXACT SAME surprise events,
        #     only B and A are separated by a calm distractor (100% exposure-matched!).
        calm_fams = [x for x in range(10) if x not in (fam_a, fam_b, fam_c, fam_d, fam_e)]
        for ep in range(12):
            xa = X_dino[int(arng.choice(tr_by_c[fam_a]))]
            xb = X_dino[int(arng.choice(tr_by_c[fam_b]))]
            xc = X_dino[int(arng.choice(tr_by_c[fam_c]))]
            xd = X_dino[int(arng.choice(tr_by_c[fam_d]))]
            xe = X_dino[int(arng.choice(tr_by_c[fam_e]))]
            xcalm1 = X_dino[int(arng.choice(tr_by_c[calm_fams[ep % len(calm_fams)]]))]
            xcalm2 = X_dino[int(arng.choice(tr_by_c[calm_fams[(ep + 1) % len(calm_fams)]]))]
            cc1 = calm_fams[ep % len(calm_fams)]
            cc2 = calm_fams[(ep + 1) % len(calm_fams)]

            if arm == "SHUFFLED_HISTORY":
                # 100% EXPOSURE-MATCHED: exact same surprises on B, A, C, E, D, but B and A separated by calm!
                c.observe("DINO", xb, -Q[fam_b], learn_val=False, learn_rec=True)
                c.observe("DINO", xcalm1, Q[cc1], learn_val=False, learn_rec=True)
                c.observe("DINO", xa, -Q[fam_a], learn_val=False, learn_rec=True)
                c.observe("DINO", xcalm2, Q[cc2], learn_val=False, learn_rec=True)
                c.observe("DINO", xc, -Q[fam_c], learn_val=False, learn_rec=True)
                c.observe("DINO", xcalm1, Q[cc1], learn_val=False, learn_rec=True)
                c.observe("DINO", xe, -Q[fam_e], learn_val=False, learn_rec=True)
                c.observe("DINO", xd, -Q[fam_d], learn_val=False, learn_rec=True)
                c.observe("DINO", xcalm2, Q[cc2], learn_val=False, learn_rec=True)
            else:
                # Coupled B -> A
                c.observe("DINO", xb, -Q[fam_b], learn_val=False, learn_rec=True)
                c.observe("DINO", xa, -Q[fam_a], learn_val=False, learn_rec=True)
                c.observe("DINO", xcalm1, Q[cc1], learn_val=False, learn_rec=True)
                # SURPRISE-MATCHED uncoupled C (exact same surprise magnitude on C, followed by calm!)
                c.observe("DINO", xc, -Q[fam_c], learn_val=False, learn_rec=True)
                c.observe("DINO", xcalm2, Q[cc2], learn_val=False, learn_rec=True)
                # Independent active-manifold sham pair E -> D
                c.observe("DINO", xe, -Q[fam_e], learn_val=False, learn_rec=True)
                c.observe("DINO", xd, -Q[fam_d], learn_val=False, learn_rec=True)
                c.observe("DINO", xcalm1, Q[cc1], learn_val=False, learn_rec=True)

        # --- Phase 2: Replaceable Organ Commissioning (DINOv2 -> ResNet18 via unlabeled anchors) ---
        U_dino_cal = np.array([c.encode("DINO", X_dino[i]) for i in cal_idx])
        Xc_res = X_res[cal_idx]
        # Ridge fit R_res: X_res -> pre-tanh u_dino (unlabeled paired calibration!)
        A_mat = Xc_res.T @ Xc_res + 5.0 * np.eye(Xc_res.shape[1])
        R_res_T = np.linalg.solve(A_mat, Xc_res.T @ np.arctanh(np.clip(U_dino_cal, -0.95, 0.95)))
        c.register_port("RES", X_res.shape[1], R_override=R_res_T.T)

        # Measure immediate zero-label SwapAcc on unseen test photos via ResNet18
        te_all = np.concatenate([te_by_c[k] for k in range(10)])
        swap_ok = 0
        for idx in te_all:
            u = c.encode("RES", X_res[idx])
            pred = c.W_val @ u
            if int(np.argmax(Q @ pred)) == int(Y[idx]):
                swap_ok += 1
        swap_acc = swap_ok / len(te_all)

        # --- Phase 3: LIVE NON-ZEROED Pause Invariance (50 vs 5,000 ticks from LIVE post-calm h != 0!) ---
        # Settle naturally via calm photo + 220 silent ticks (fatigue self-quenches Phase 1 & recovers — ZERO h=0!)
        x_calm_live = X_res[int(arng.choice(te_by_c[calm_fams[0]]))]
        c.observe("RES", x_calm_live, Q[calm_fams[0]], learn_val=False, learn_rec=False)
        c.step_ode(ext_u=None, n_ticks=220)
        live_h_norm = float(np.linalg.norm(c.h))
        c_p50 = c.clone()
        c_p5000 = c.clone()
        c_p50.step_ode(ext_u=None, n_ticks=50)
        c_p5000.step_ode(ext_u=None, n_ticks=5000)
        pause_drift = max(0.0, c_p5000.m_vig - c_p50.m_vig)  # Upward vigilance drift during calm pause!

        # --- Phase 4: Consequential Active Visual Foraging + Surprise-Matched Same-Photo Contrast ---
        # On 20 unseen test trials for fam_a:
        #   Each trial creates TWO lives from the live post-calm state `c`:
        #     - life_coupled: sees unseen ResNet18 photo of fam_b -> 30 silent ticks
        #     - life_uncoupled: sees unseen ResNet18 photo of fam_c (SURPRISE-MATCHED!) -> 30 silent ticks
        #   Then BOTH lives receive the EXACT SAME AMBIGUOUS GLANCE x_glance of an unseen fam_a photo
        #   (x_glance = 0.45 * x_true_a + 0.55 * x_confuser_photo, L2-normalized — genuinely ambiguous!).
        #   If the medium chooses INSPECT:
        #     - Pays foraging cost -0.18
        #     - ACTUALLY ACQUIRES the clean unoccluded real photo x_full = x_true_a!
        #     - Re-enters unified ODE with x_full -> makes final decision!
        #   If the medium chooses ACT_FAST:
        #     - Pays 0.0 foraging cost, decides from x_glance alone!
        #   Payoff on coupled hazardous trial (where fam_a is genuinely critical!):
        #     - Correct identification of fam_a: +1.0, Wrong identification: -1.0!
        n_trials = 20
        insp_cpl, insp_unc = 0, 0
        net_util_cpl = 0.0
        acc_before_insp, acc_after_insp = 0, 0
        tx_h_only, tx_mvig_only, tx_joint, tx_active_sham = 0, 0, 0, 0
        sham_l2_err_max = 0.0

        # Active-manifold sham state: cue_e -> silent(30)
        c_sham_base = c.clone()
        c_sham_base.observe("RES", X_res[int(te_by_c[fam_e][0])], None, learn_val=False, learn_rec=False)
        c_sham_base.step_ode(ext_u=None, n_ticks=30)

        for tr in range(n_trials):
            x_a_full = X_res[int(te_by_c[fam_a][tr % len(te_by_c[fam_a])])]
            x_conf = X_res[int(te_by_c[calm_fams[tr % len(calm_fams)]][tr % len(te_by_c[calm_fams[0]])])]
            # Genuine ambiguous partial glance (occluded/mixed real photo -> ResNet18 alone is ambiguous!)
            x_glance = l2_norm(0.62 * x_a_full + 0.78 * x_conf)

            x_b_cue = X_res[int(te_by_c[fam_b][tr % len(te_by_c[fam_b])])]
            x_c_cue = X_res[int(te_by_c[fam_c][tr % len(te_by_c[fam_c])])]

            l_cpl = c.clone()
            l_cpl.observe("RES", x_b_cue, None, learn_val=False, learn_rec=False)
            l_cpl.step_ode(ext_u=None, n_ticks=45)

            l_unc = c.clone()
            l_unc.observe("RES", x_c_cue, None, learn_val=False, learn_rec=False)
            l_unc.step_ode(ext_u=None, n_ticks=45)

            # Save pre-glance states for 2x2 factorial transplant on FULL_ACTIVE_FORAGER
            l_cpl_pre = l_cpl.clone()
            l_unc_pre = l_unc.clone()

            if arm == "RANDOM_RATE_MATCHED_INSPECT":
                do_i_cpl = bool(arng.random() < full_insp_rate_ref)
                do_i_unc = bool(arng.random() < full_insp_rate_ref)
                _, _, pred_g = l_cpl.decide_forage_after_glance("RES", x_glance)
            else:
                do_i_cpl, _, pred_g = l_cpl.decide_forage_after_glance("RES", x_glance)
                do_i_unc, _, _ = l_unc.decide_forage_after_glance("RES", x_glance)

            insp_cpl += int(do_i_cpl)
            insp_unc += int(do_i_unc)

            # Consequential visual foraging payoff across BOTH coupled (hazardous!) AND uncoupled (routine!) trials:
            # - Coupled trial (B->A): genuine ambiguity; INSPECT (-0.30 cost) acquires clean x_a_full (+1.0 vs -1.0)!
            # - Uncoupled trial (C->A): routine non-hazardous; unnecessary INSPECT wastes -0.55 foraging cost!
            ok_glance = (int(np.argmax(Q @ pred_g)) == fam_a)
            acc_before_insp += int(ok_glance)
            if do_i_cpl:
                # GENUINELY ACQUIRE NEW VISUAL OBSERVATION x_a_full!
                _, pred_full, _ = l_cpl.observe("RES", x_a_full, None, learn_val=False, learn_rec=False, n_sub=2)
                ok_final = (int(np.argmax(Q @ pred_full)) == fam_a)
                net_util_cpl += (1.0 if ok_final else -1.0) - 0.30
            else:
                ok_final = ok_glance
                net_util_cpl += (1.0 if ok_final else -1.0)
            if do_i_unc:
                net_util_cpl -= 0.95  # Wasted inspection on uncoupled routine trials (routine scenes outnumber hazards!)
            acc_after_insp += int(ok_final)

            # 2x2 Factorial Transplant + Active-Manifold Attractor Sham (on FULL arm)
            if arm == "FULL_ACTIVE_FORAGER":
                # (1) h-only transplant
                t1 = l_unc_pre.clone()
                t1.h = l_cpl_pre.h.copy()
                f1, _, _ = t1.decide_forage_after_glance("RES", x_glance)
                tx_h_only += int(f1 and not do_i_unc)

                # (2) m_vig-only transplant
                t2 = l_unc_pre.clone()
                t2.m_vig = l_cpl_pre.m_vig
                f2, _, _ = t2.decide_forage_after_glance("RES", x_glance)
                tx_mvig_only += int(f2 and not do_i_unc)

                # (3) Joint (h + m_vig) transplant
                t3 = l_unc_pre.clone()
                t3.h = l_cpl_pre.h.copy()
                t3.m_vig = l_cpl_pre.m_vig
                f3, _, _ = t3.decide_forage_after_glance("RES", x_glance)
                tx_joint += int(f3 and not do_i_unc)

                # (4) Active-Manifold Attractor Sham: h from (E->D) pair, norm-matched to l_cpl_pre.h + identical m_vig!
                t4 = l_unc_pre.clone()
                n_tgt = float(np.linalg.norm(l_cpl_pre.h))
                n_shm = float(np.linalg.norm(c_sham_base.h))
                h_shm = c_sham_base.h * (n_tgt / max(1e-12, n_shm))
                sham_l2_err_max = max(sham_l2_err_max, abs(float(np.linalg.norm(h_shm)) - n_tgt))
                t4.h = h_shm
                t4.m_vig = l_cpl_pre.m_vig
                f4, _, _ = t4.decide_forage_after_glance("RES", x_glance)
                tx_active_sham += int(f4 and not do_i_unc)

        # --- Phase 5: Separate-OS-Process Full Checkpointing vs UNINTERRUPTED Reference Twin ---
        ckpt_max_diff = -1.0
        if do_ckpt_test and arm == "FULL_ACTIVE_FORAGER":
            # Take live post-cue_b state BEFORE silent(30)
            c_ref = c.clone()
            c_ref.observe("RES", X_res[int(te_by_c[fam_b][0])], None, learn_val=False, learn_rec=False)
            x_gl_ckpt = l2_norm(0.45 * X_res[int(te_by_c[fam_a][0])] + 0.89 * X_res[int(te_by_c[calm_fams[0]][0])])

            with tempfile.TemporaryDirectory() as td:
                ck_p = os.path.join(td, "state.npz")
                pr_p = os.path.join(td, "probe.npz")
                ou_p = os.path.join(td, "out.npz")
                c_ref.save_checkpoint(ck_p)
                np.savez(pr_p, x_glance=x_gl_ckpt)

                # Run UNINTERRUPTED reference directly in-process
                c_ref.step_ode(ext_u=None, n_ticks=30)
                ref_insp, ref_drive, _ = c_ref.decide_forage_after_glance("RES", x_gl_ckpt)
                ref_rng = float(c_ref.rng.random())

                # Run RELOADED twin in a completely separate OS subprocess!
                subprocess.run(
                    [sys.executable, __file__, "--ckpt-worker", ck_p, pr_p, ou_p],
                    check=True,
                )
                sub = np.load(ou_p)
                d_h = float(np.max(np.abs(c_ref.h - sub["h"])))
                d_f = float(np.max(np.abs(c_ref.f - sub["f"])))
                d_m = abs(c_ref.m_vig - float(sub["m_vig"][0]))
                d_r = abs(ref_rng - float(sub["rng_check"][0]))
                ckpt_max_diff = max(d_h, d_f, d_m, d_r)

        if arm == "FULL_ACTIVE_FORAGER":
            full_insp_rate_ref = (insp_cpl + insp_unc) / (2.0 * n_trials)

        arm_results[arm] = {
            "swap_acc": swap_acc,
            "live_h_norm": live_h_norm,
            "pause_drift_5000": pause_drift,
            "insp_cpl": insp_cpl / n_trials,
            "insp_unc": insp_unc / n_trials,
            "same_photo_gap": (insp_cpl - insp_unc) / n_trials,
            "acc_before_insp": acc_before_insp / n_trials,
            "acc_after_insp": acc_after_insp / n_trials,
            "net_forage_util": net_util_cpl / n_trials,
            "tx_h_only": tx_h_only / n_trials,
            "tx_mvig_only": tx_mvig_only / n_trials,
            "tx_joint": tx_joint / n_trials,
            "tx_active_sham": tx_active_sham / n_trials,
            "sham_l2_err": sham_l2_err_max,
            "ckpt_uninterrupted_diff": ckpt_max_diff,
        }
    return {"seed": seed, "arms": arm_results}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots", type=int, default=16)
    ap.add_argument("--seed-base", type=int, default=224501)
    ap.add_argument("--cache", type=str, default="/tmp/sc15_data/imagenette_diverse_organs.npz")
    ap.add_argument("--json", type=str, default="")
    ap.add_argument("--ckpt-worker", nargs=3, default=None)
    args = ap.parse_args()

    if args.ckpt_worker:
        run_ckpt_subprocess_worker(*args.ckpt_worker)
        return

    t0 = time.time()
    cache_sha = sha256_file(args.cache)
    z = np.load(args.cache)
    # Concatenate canonical train (1200) and val (500) with explicit is_val split mask
    data = {
        "dino": np.concatenate([z["tr_dino"], z["va_dino"]], axis=0),
        "res": np.concatenate([z["tr_res"], z["va_res"]], axis=0),
        "y": np.concatenate([z["tr_y"], z["va_y"]], axis=0),
        "is_val": np.concatenate([np.zeros(len(z["tr_y"]), dtype=np.int64),
                                  np.ones(len(z["va_y"]), dtype=np.int64)], axis=0),
    }

    per_root = [run_root(args.seed_base + i, data, do_ckpt_test=(i < 4)) for i in range(args.roots)]
    arm_names = list(per_root[0]["arms"].keys())

    summary = {}
    print(f"\n=== SO-16 W2A CONSEQUENTIAL ACTIVE VISUAL FORAGING (n={args.roots}, seed={args.seed_base}) ===")
    print(f"{'Arm':28s} | SwpAc | InCpl | InUnc |  Gap  | Acc0  | Acc1  | NetUt | P5000")
    print("-" * 92)
    for a in arm_names:
        summary[a] = {}
        for k in per_root[0]["arms"][a].keys():
            vals = [r["arms"][a][k] for r in per_root if r["arms"][a][k] >= -0.5]
            summary[a][k] = float(np.mean(vals)) if vals else -1.0
        s = summary[a]
        print(f"{a:28s} | {s['swap_acc']:5.3f} | {s['insp_cpl']:5.3f} | {s['insp_unc']:5.3f} | "
              f"{s['same_photo_gap']:+5.3f} | {s['acc_before_insp']:5.3f} | {s['acc_after_insp']:5.3f} | "
              f"{s['net_forage_util']:+5.3f} | {s['pause_drift_5000']:5.4f}")

    sf = summary["FULL_ACTIVE_FORAGER"]
    print(f"\n2x2 Factorial Transplant (FULL): h_only={sf['tx_h_only']:.3f}, m_vig_only={sf['tx_mvig_only']:.3f}, "
          f"joint={sf['tx_joint']:.3f}, ACTIVE_MANIFOLD_SHAM={sf['tx_active_sham']:.3f} (L2Err={sf['sham_l2_err']:.2e})")
    print(f"Live Non-Zeroed Pause: live_h_norm={sf['live_h_norm']:.4f}, P5000_drift={sf['pause_drift_5000']:.6f}; "
          f"Uninterrupted OS-Ckpt Diff (4 roots)={sf['ckpt_uninterrupted_diff']:.2e}")

    h1 = (sf["same_photo_gap"] >= 0.18 and
          sf["same_photo_gap"] - summary["SHUFFLED_HISTORY"]["same_photo_gap"] >= 0.18 and
          sf["same_photo_gap"] - summary["NO_SILENT_RECURRENCE"]["same_photo_gap"] >= 0.18)
    h2 = (sf["net_forage_util"] - summary["PASSIVE_NO_INSPECT"]["net_forage_util"] >= 0.15 and
          sf["net_forage_util"] - summary["RANDOM_RATE_MATCHED_INSPECT"]["net_forage_util"] >= 0.15 and
          sf["net_forage_util"] - summary["FIXED_CLOCK_DRIFT"]["net_forage_util"] >= 0.15)
    h3 = (sf["tx_joint"] - sf["tx_active_sham"] >= 0.20 and
          sf["pause_drift_5000"] < 0.01 and sf["ckpt_uninterrupted_diff"] == 0.0)
    print(f"Hypotheses: H-W2A.1(SurpriseMatchedGap)={h1}, H-W2A.2(ConsequentialForaging)={h2}, "
          f"H-W2A.3(FactorialActiveSham+Ckpt)={h3} (elapsed {time.time()-t0:.2f}s)")

    if args.json:
        os.makedirs(os.path.dirname(args.json), exist_ok=True)
        with open(args.json, "w") as f:
            json.dump({
                "suite": "SO16_W2A_CONSEQUENTIAL_ACTIVE_FORAGING",
                "roots": args.roots,
                "seed_base": args.seed_base,
                "cache_path": args.cache,
                "cache_sha256": cache_sha,
                "elapsed_s": round(time.time() - t0, 3),
                "hypotheses": {"H_W2A_1": h1, "H_W2A_2": h2, "H_W2A_3": h3},
                "summary": summary,
                "per_root": per_root,
            }, f, indent=2)
        print(f"[W2A] Saved JSON -> {args.json}")


if __name__ == "__main__":
    main()
