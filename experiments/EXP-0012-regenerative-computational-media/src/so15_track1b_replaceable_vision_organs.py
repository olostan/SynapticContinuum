#!/usr/bin/env python3
"""
SO-15 Track 1B: Lifelong Replaceable Pretrained Vision Organs, Spatial Active Foveation
(Noisy-TV Rejection) & Correlated-Organ Epistemic Vigilance on Real Imagenette2-160 Photographs.

Directly implements Valentyn's 2026-12-13 Architectural Invariant:
  - Raw pixels live strictly inside replaceable pretrained external vision organs:
      * Organ A: Frozen ResNet18 intermediate layer4 activations (512-dim, NO logits!)
      * Organ B: Frozen MobileNetV3-Large intermediate features (960-dim, completely
                 different architecture & incompatible latent space, NO logits!)
      * External Comparator: RAW_PIXEL_COMPARATOR (downsampled raw RGB patches, as
                 recommended in VISION.md as an external comparator, not target interface).
  - Single continuing native lifetime (ZERO reset, ZERO forced memory remapping, ZERO
    modification to native dynamical laws, ZERO host class labels fed to native medium):
      * Phase 1 (Organ A Only): Native continuum acquires grounded predictive behavioral
        associations (continuous latent consequence vectors tied to real visual categories)
        and active spatial foveation over 4 quadrants (3 real + 1 Irreducible Noisy-TV
        corrupted quadrant!) exclusively through Organ A.
      * Phase 2 (Coexistence — Organ A + Organ B): Organ B appears mid-lifetime alongside
        Organ A on unlabeled natural photographs! The native continuum aligns its plastic
        receptive interface R_B directly against its OWN ongoing endogenous predictive
        state (discovered in Track 1A!) via strictly local Hebbian/NLMS discrepancy —
        ZERO external labels during coexistence!
      * Phase 3 (Organ A Disappears — Organ B Alone, ZERO Reset!): Organ A is unplugged.
        We evaluate ZERO-SHOT RETENTION & TRANSFER on strictly HELD-OUT unseen Imagenette2-160
        photographs perceived EXCLUSIVELY through Organ B!
      * Phase 4 (Correlated-Organ Epistemic Vigilance): Organ B (truthful) coexists with
        two Correlated Misleading Organs (C1, C2 — perturbed/misaligned activation streams
        sharing 0.95 correlated error). Tests whether I42 cross-horizon consistency preserves
        grounded competence where UNIFORM_ORGAN_FUSION collapses.

Controls & Comparators:
  1. CONTINUUM_COEXIST_SWAP: Full continuing native lifetime (Organ A -> A+B unlabeled coexistence -> B only).
  2. NO_OVERLAP_COLD_SWAP: Organ A unplugged immediately when Organ B appears (zero coexistence).
  3. SHUFFLED_COEXISTENCE: Organ A and Organ B coexist on temporally shuffled/mismatched photographs.
  4. RESET_ORGAN_B_SCRATCH: Fresh continuum initialized at Phase 3 with Organ B only (no Phase-1 memory).
  5. SAME_MODEL_SHAM_SWAP: Organ A replaced by an identical copy of Organ A (upper bound).
  6. RAW_PIXEL_COMPARATOR: External raw downsampled RGB patch comparator (no pretrained organ).
  7. Active Foveation controls: LP_ACTIVE_FOVEATOR (Learning-Progress / reducible error) vs
     RAW_SURPRISE_FOVEATOR (Noisy-TV trap!) vs PASSIVE_RANDOM_FOVEATOR.
"""

import argparse
import hashlib
import json
import os
import ssl
import time
from pathlib import Path

import certifi
import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as T
from PIL import Image

ssl._create_default_https_context = lambda: ssl.create_default_context(cafile=certifi.where())


def extract_or_load_features(data_dir: str, cache_path: str, max_per_class: int = 80):
    """Extract intermediate spatial & pooled activations from frozen ResNet18 (Organ A),
    frozen MobileNetV3-Large (Organ B), and raw downsampled RGB comparator on real
    Imagenette2-160 natural photographs. Cached locally in /tmp (never committed to Git)."""
    if os.path.exists(cache_path):
        d = np.load(cache_path, allow_pickle=False)
        return {k: d[k] for k in d.files}

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[Track 1B] Extracting real Imagenette2-160 organ activations on {device} ...")
    t0 = time.time()

    # Organ A: Frozen ResNet18 up to layer4 (512D pooled + 2x2 spatial quadrants)
    r18 = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    organ_a = nn.Sequential(
        r18.conv1, r18.bn1, r18.relu, r18.maxpool,
        r18.layer1, r18.layer2, r18.layer3, r18.layer4
    ).to(device).eval()

    # Organ B: Frozen MobileNetV3-Large intermediate features (960D pooled, incompatible space!)
    mv3 = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.IMAGENET1K_V1)
    organ_b = mv3.features.to(device).eval()

    tfm = T.Compose([
        T.Resize((160, 160)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    tfm_raw = T.Compose([
        T.Resize((16, 16)),
        T.ToTensor(),
    ])

    root = Path(data_dir)
    classes = sorted([p.name for p in (root / "train").iterdir() if p.is_dir()])
    assert len(classes) == 10, f"Expected 10 Imagenette classes, got {len(classes)}"

    def process_split(split_name: str, limit: int):
        xs_a, xs_b, xs_raw, xs_quads, ys = [], [], [], [], []
        batch_imgs, batch_raw, batch_y = [], [], []
        for ci, cname in enumerate(classes):
            files = sorted((root / split_name / cname).glob("*.JPEG"))[:limit]
            for fp in files:
                img = Image.open(fp).convert("RGB")
                batch_imgs.append(tfm(img))
                batch_raw.append(tfm_raw(img).numpy().reshape(-1))
                batch_y.append(ci)
                if len(batch_imgs) == 64:
                    with torch.no_grad():
                        bt = torch.stack(batch_imgs).to(device)
                        fa = organ_a(bt)  # [B, 512, 5, 5]
                        fb = organ_b(bt)  # [B, 960, 5, 5]
                        pa = fa.mean(dim=(2, 3)).cpu().numpy()
                        pb = fb.mean(dim=(2, 3)).cpu().numpy()
                        # 4 spatial quadrants from Organ A's 5x5 intermediate activation grid
                        q0 = fa[:, :, :3, :3].mean(dim=(2, 3))
                        q1 = fa[:, :, :3, 2:].mean(dim=(2, 3))
                        q2 = fa[:, :, 2:, :3].mean(dim=(2, 3))
                        q3 = fa[:, :, 2:, 2:].mean(dim=(2, 3))
                        qs = torch.stack([q0, q1, q2, q3], dim=1).cpu().numpy()  # [B, 4, 512]
                    xs_a.append(pa)
                    xs_b.append(pb)
                    xs_quads.append(qs)
                    xs_raw.append(np.stack(batch_raw))
                    ys.append(np.array(batch_y, dtype=np.int64))
                    batch_imgs, batch_raw, batch_y = [], [], []
        if batch_imgs:
            with torch.no_grad():
                bt = torch.stack(batch_imgs).to(device)
                fa = organ_a(bt)
                fb = organ_b(bt)
                pa = fa.mean(dim=(2, 3)).cpu().numpy()
                pb = fb.mean(dim=(2, 3)).cpu().numpy()
                q0 = fa[:, :, :3, :3].mean(dim=(2, 3))
                q1 = fa[:, :, :3, 2:].mean(dim=(2, 3))
                q2 = fa[:, :, 2:, :3].mean(dim=(2, 3))
                q3 = fa[:, :, 2:, 2:].mean(dim=(2, 3))
                qs = torch.stack([q0, q1, q2, q3], dim=1).cpu().numpy()
            xs_a.append(pa)
            xs_b.append(pb)
            xs_quads.append(qs)
            xs_raw.append(np.stack(batch_raw))
            ys.append(np.array(batch_y, dtype=np.int64))
        return (
            np.concatenate(xs_a, axis=0).astype(np.float32),
            np.concatenate(xs_b, axis=0).astype(np.float32),
            np.concatenate(xs_raw, axis=0).astype(np.float32),
            np.concatenate(xs_quads, axis=0).astype(np.float32),
            np.concatenate(ys, axis=0),
        )

    tr_a, tr_b, tr_raw, tr_q, tr_y = process_split("train", max_per_class)
    va_a, va_b, va_raw, va_q, va_y = process_split("val", max_per_class // 2)
    print(f"[Track 1B] Extracted train={len(tr_y)}, val={len(va_y)} in {time.time()-t0:.2f}s "
          f"(OrganA={tr_a.shape[1]}D, OrganB={tr_b.shape[1]}D, Raw={tr_raw.shape[1]}D)")
    np.savez_compressed(
        cache_path,
        tr_a=tr_a, tr_b=tr_b, tr_raw=tr_raw, tr_q=tr_q, tr_y=tr_y,
        va_a=va_a, va_b=va_b, va_raw=va_raw, va_q=va_q, va_y=va_y,
    )
    return dict(tr_a=tr_a, tr_b=tr_b, tr_raw=tr_raw, tr_q=tr_q, tr_y=tr_y,
                va_a=va_a, va_b=va_b, va_raw=va_raw, va_q=va_q, va_y=va_y)


def normalize_rows(X: np.ndarray) -> np.ndarray:
    nrm = np.linalg.norm(X, axis=-1, keepdims=True)
    return X / np.maximum(1e-8, nrm)


class NativeContinuum:
    """Continuing native computational medium with:
      - Fixed native latent space D_NAT (invariant across organ appearance/disappearance!)
      - Dynamic registry of plastic receptive ports R_organ (D_NAT x D_organ)
      - Native recurrent/predictive association memory W_val (D_OUT x D_NAT)
      - Strictly local NLMS / Hebbian updates (ZERO backprop, ZERO reset on organ swap!).
    """
    def __init__(self, d_nat: int, d_out: int, rng: np.random.Generator):
        self.d_nat = d_nat
        self.d_out = d_out
        self.rng = rng
        self.ports = {}          # organ_name -> R (d_nat x d_in)
        self.W_val = np.zeros((d_out, d_nat), dtype=np.float64)
        self.h_state = np.zeros(d_nat, dtype=np.float64)

    def attach_organ(self, name: str, d_in: int, R_init: np.ndarray | None = None):
        if R_init is not None:
            self.ports[name] = R_init.copy()
        else:
            R = self.rng.normal(0.0, 1.0 / np.sqrt(d_in), size=(self.d_nat, d_in))
            self.ports[name] = R

    def detach_organ(self, name: str):
        if name in self.ports:
            del self.ports[name]

    def project(self, organ_name: str, x: np.ndarray) -> np.ndarray:
        z = self.ports[organ_name] @ x
        h = np.tanh(z)
        return h / max(1e-8, np.linalg.norm(h))

    def predict_from_h(self, h: np.ndarray) -> np.ndarray:
        return self.W_val @ h

    def learn_grounded(self, organ_name: str, x: np.ndarray, y_conseq: np.ndarray, lr_w: float = 0.25):
        h = self.project(organ_name, x)
        # Update continuing state (leaky integration)
        self.h_state = 0.2 * self.h_state + 0.8 * h
        pred = self.W_val @ h
        err = y_conseq - pred
        denom = 1e-4 + float(np.dot(h, h))
        self.W_val += (lr_w / denom) * np.outer(err, h)

    def align_new_organ_via_coexistence(self, anchor_organ: str, x_anchor: np.ndarray,
                                        new_organ: str, x_new: np.ndarray, lr_r: float = 0.20):
        """Endogenous cross-organ receptive alignment during UNLABELED coexistence:
        Aligns R_new so that tanh(R_new @ x_new) reproduces the continuing native
        activity h_anchor = project(anchor_organ, x_anchor) — ZERO external labels,
        ZERO modification to W_val or native dynamical laws!"""
        h_target = self.project(anchor_organ, x_anchor)
        z_new = self.ports[new_organ] @ x_new
        h_new = np.tanh(z_new)
        h_new_n = h_new / max(1e-8, np.linalg.norm(h_new))
        # Local delta-rule error in native coordinates (pre-activation target = atanh-clamped)
        err = h_target - h_new_n
        denom = 1e-4 + float(np.dot(x_new, x_new))
        # Local pre-post Hebbian discrepancy weighted by tanh'(z)
        dtanh = 1.0 - h_new * h_new
        self.ports[new_organ] += (lr_r / denom) * np.outer(err * (0.2 + dtanh), x_new)


def run_one_root(seed: int, feats: dict):
    rng = np.random.default_rng(seed)
    tr_a = normalize_rows(feats["tr_a"].astype(np.float64))
    tr_b = normalize_rows(feats["tr_b"].astype(np.float64))
    tr_raw = normalize_rows(feats["tr_raw"].astype(np.float64))
    tr_q = normalize_rows(feats["tr_q"].astype(np.float64))
    tr_y = feats["tr_y"]

    va_a = normalize_rows(feats["va_a"].astype(np.float64))
    va_b = normalize_rows(feats["va_b"].astype(np.float64))
    va_raw = normalize_rows(feats["va_raw"].astype(np.float64))
    va_q = normalize_rows(feats["va_q"].astype(np.float64))
    va_y = feats["va_y"]

    # Grounded continuous consequence vectors (10D orthogonal prototypes, NEVER passed as class IDs)
    # Represent physical behavioral consequences associated with the 10 visual object families
    D_OUT = 10
    D_NAT = 128
    Q_conseq = np.linalg.qr(rng.normal(size=(D_OUT, D_OUT)))[0]

    # Split training indices deterministically per root into:
    #   - Phase 1 (400 grounded experiences via Organ A only)
    #   - Phase 2 (400 UNLABELED coexistence experiences via Organ A + Organ B)
    perm = rng.permutation(len(tr_y))
    idx_p1 = perm[:400]
    idx_p2 = perm[400:800]

    def eval_organ(cont: NativeContinuum, organ_name: str, X_va: np.ndarray, y_va: np.ndarray):
        cos_sum = 0.0
        acc_sum = 0.0
        for i in range(len(y_va)):
            h = cont.project(organ_name, X_va[i])
            pred = cont.predict_from_h(h)
            target = Q_conseq[y_va[i]]
            c = float(np.dot(pred, target)) / (max(1e-8, np.linalg.norm(pred)) * max(1e-8, np.linalg.norm(target)))
            cos_sum += c
            # Nearest-consequence match (10-way chance = 0.10)
            sims = Q_conseq @ pred
            if int(np.argmax(sims)) == int(y_va[i]):
                acc_sum += 1.0
        return cos_sum / len(y_va), acc_sum / len(y_va)

    # 1. Train Phase 1 (Organ A Only) on a single base continuum, then fork for exact controlled swap!
    base = NativeContinuum(D_NAT, D_OUT, np.random.default_rng(seed + 1))
    base.attach_organ("A", tr_a.shape[1])
    for ep in range(3):
        order = rng.permutation(idx_p1)
        for idx in order:
            base.learn_grounded("A", tr_a[idx], Q_conseq[tr_y[idx]], lr_w=0.22)
    p1_cos_a, p1_acc_a = eval_organ(base, "A", va_a, va_y)

    def clone_continuum(src: NativeContinuum, s_off: int) -> NativeContinuum:
        c = NativeContinuum(src.d_nat, src.d_out, np.random.default_rng(seed + s_off))
        c.W_val = src.W_val.copy()
        c.h_state = src.h_state.copy()
        for k, v in src.ports.items():
            c.ports[k] = v.copy()
        return c

    # Arm 1: CONTINUUM_COEXIST_SWAP (Organ A + B unlabeled coexistence -> detach A -> zero-shot eval on B!)
    arm_coex = clone_continuum(base, 10)
    arm_coex.attach_organ("B", tr_b.shape[1])
    for ep in range(4):
        order = rng.permutation(idx_p2)
        for idx in order:
            arm_coex.align_new_organ_via_coexistence("A", tr_a[idx], "B", tr_b[idx], lr_r=0.30)
    arm_coex.detach_organ("A")  # Organ A disappears! ZERO reset, ZERO W_val modification!
    coex_cos_b, coex_acc_b = eval_organ(arm_coex, "B", va_b, va_y)

    # Arm 2: NO_OVERLAP_COLD_SWAP (Organ A unplugged immediately, Organ B attached cold)
    arm_cold = clone_continuum(base, 20)
    arm_cold.detach_organ("A")
    arm_cold.attach_organ("B", tr_b.shape[1])
    cold_cos_b, cold_acc_b = eval_organ(arm_cold, "B", va_b, va_y)

    # Arm 3: SHUFFLED_COEXISTENCE (Organ A & B coexist on mismatched/shuffled photos -> falsifier!)
    arm_shuf = clone_continuum(base, 30)
    arm_shuf.attach_organ("B", tr_b.shape[1])
    for ep in range(4):
        order_a = rng.permutation(idx_p2)
        order_b = rng.permutation(idx_p2)
        for ia, ib in zip(order_a, order_b):
            arm_shuf.align_new_organ_via_coexistence("A", tr_a[ia], "B", tr_b[ib], lr_r=0.30)
    arm_shuf.detach_organ("A")
    shuf_cos_b, shuf_acc_b = eval_organ(arm_shuf, "B", va_b, va_y)

    # Arm 4: SAME_MODEL_SHAM_SWAP (Organ A replaced by fresh random port to same Organ A, unlabeled coexistence)
    arm_same = clone_continuum(base, 40)
    arm_same.attach_organ("A2", tr_a.shape[1])
    for ep in range(4):
        order = rng.permutation(idx_p2)
        for idx in order:
            arm_same.align_new_organ_via_coexistence("A", tr_a[idx], "A2", tr_a[idx], lr_r=0.30)
    arm_same.detach_organ("A")
    same_cos, same_acc = eval_organ(arm_same, "A2", va_a, va_y)

    # Arm 5: RAW_PIXEL_COMPARATOR (external raw downsampled RGB comparator trained identically in Phase 1)
    arm_raw = NativeContinuum(D_NAT, D_OUT, np.random.default_rng(seed + 50))
    arm_raw.attach_organ("RAW", tr_raw.shape[1])
    for ep in range(3):
        order = rng.permutation(idx_p1)
        for idx in order:
            arm_raw.learn_grounded("RAW", tr_raw[idx], Q_conseq[tr_y[idx]], lr_w=0.22)
    raw_cos, raw_acc = eval_organ(arm_raw, "RAW", va_raw, va_y)

    # =========================================================================
    # Part 2: Spatial Active Foveation with Irreducible Noisy-TV Quadrant
    # =========================================================================
    # Each photograph exposes 4 spatial quadrants from Organ A's 5x5 activation grid,
    # EXCEPT quadrant `noisy_q` (randomly chosen per root!) is replaced by irreducible
    # white-noise activations (the Noisy-TV trap!).
    # Can a Learning-Progress (reducible-error) epistemic foveator avoid the Noisy-TV
    # quadrant and selectively foveate informative quadrants to improve downstream
    # consequence prediction, whereas RAW_SURPRISE gets trapped staring at Noisy-TV?
    noisy_q = int(rng.integers(0, 4))

    def run_foveation(mode: str):
        frng = np.random.default_rng(seed + 100 + hash(mode) % 1000)
        # Per-quadrant local predictors W_q[q] (D_OUT x 64) + reducible-error LP tracker
        P_q = frng.normal(0.0, 1.0 / np.sqrt(512.0), size=(64, 512))
        W_q = np.zeros((4, D_OUT, 64), dtype=np.float64)
        err_ema_fast = np.ones(4, dtype=np.float64)
        err_ema_slow = np.ones(4, dtype=np.float64)
        lp_score = np.zeros(4, dtype=np.float64)
        noisy_picks = 0
        total_picks = 0

        # Online stream of 360 photographs; agent can foveate ONLY 1 quadrant per image!
        stream = frng.permutation(len(tr_y))[:360]
        for step, idx in enumerate(stream):
            if mode == "PASSIVE_RANDOM":
                q = int(frng.integers(0, 4))
            elif mode == "RAW_SURPRISE_NOISY_TV":
                # Greedy raw prediction error -> classic Noisy-TV trap!
                if step < 12:
                    q = step % 4
                else:
                    probs = np.exp(6.0 * err_ema_fast)
                    probs /= probs.sum()
                    q = int(frng.choice(4, p=probs))
            elif mode == "LP_ACTIVE_FOVEATOR":
                # Learning Progress = slow_err - fast_err (positive when error is REDUCIBLE,
                # near 0 for irreducible Noisy-TV!) + mild uncertainty bonus
                if step < 12:
                    q = step % 4
                else:
                    # Reducible progress: how much error has dropped from initial/slow baseline
                    score = 4.0 * lp_score + 0.5 * (1.0 - err_ema_fast)
                    probs = np.exp(6.0 * (score - np.max(score)))
                    probs /= probs.sum()
                    q = int(frng.choice(4, p=probs))
            else:
                raise ValueError(mode)

            total_picks += 1
            if q == noisy_q:
                noisy_picks += 1
                feat_q = frng.normal(0.0, 1.0, size=512)
                feat_q /= max(1e-8, np.linalg.norm(feat_q))
            else:
                feat_q = tr_q[idx, q]

            h_q = np.tanh(P_q @ feat_q)
            h_q /= max(1e-8, np.linalg.norm(h_q))
            pred = W_q[q] @ h_q
            target = Q_conseq[tr_y[idx]]
            e_vec = target - pred
            e_mag = float(np.linalg.norm(e_vec))
            # Update slow/fast error EMAs and Learning Progress (reducible error)
            old_slow = err_ema_slow[q]
            err_ema_fast[q] = 0.85 * err_ema_fast[q] + 0.15 * e_mag
            err_ema_slow[q] = 0.97 * err_ema_slow[q] + 0.03 * e_mag
            lp_score[q] = 0.85 * lp_score[q] + 0.15 * (old_slow - err_ema_fast[q])
            # Local NLMS update
            W_q[q] += (0.25 / (1e-4 + float(np.dot(h_q, h_q)))) * np.outer(e_vec, h_q)

        # Evaluate held-out accuracy using the foveator's learned preferred quadrant!
        if mode == "PASSIVE_RANDOM":
            pref_q = int(frng.integers(0, 4))
        elif mode == "RAW_SURPRISE_NOISY_TV":
            pref_q = int(np.argmax(err_ema_fast))
        else:
            pref_q = int(np.argmax(4.0 * lp_score + 0.5 * (1.0 - err_ema_fast)))

        acc = 0.0
        for i in range(len(va_y)):
            if pref_q == noisy_q:
                fq = frng.normal(0.0, 1.0, size=512)
                fq /= max(1e-8, np.linalg.norm(fq))
            else:
                fq = va_q[i, pref_q]
            hq = np.tanh(P_q @ fq)
            hq /= max(1e-8, np.linalg.norm(hq))
            pred = W_q[pref_q] @ hq
            if int(np.argmax(Q_conseq @ pred)) == int(va_y[i]):
                acc += 1.0
        return noisy_picks / total_picks, acc / len(va_y)

    fov_rand_ntv, fov_rand_acc = run_foveation("PASSIVE_RANDOM")
    fov_surp_ntv, fov_surp_acc = run_foveation("RAW_SURPRISE_NOISY_TV")
    fov_lp_ntv, fov_lp_acc     = run_foveation("LP_ACTIVE_FOVEATOR")

    # =========================================================================
    # Part 3: Correlated-Organ Epistemic Vigilance on Real Imagenette2-160
    # =========================================================================
    # Continuing native lifetime (starting from arm_coex.W_val, ZERO reset!):
    # Organ B (truthful) vs 2 Correlated Misleading Organs (C1, C2 sharing 0.95
    # correlated random-photograph distractor activations — non-invertible!).
    # Tests whether I42 cross-horizon consistency + fast collinearity penalty
    # rejects the 2-vs-1 correlated echo where UNIFORM_ORGAN_FUSION degrades.
    def run_vigilance(use_i42: bool):
        vrng = np.random.default_rng(seed + 200)
        W_v = arm_coex.W_val.copy()  # Continuing native memory!
        ev = np.zeros(3, dtype=np.float64)
        gain = np.ones(3, dtype=np.float64) / 3.0
        fcorr = np.eye(3, dtype=np.float64)

        for idx in idx_p1[:200]:
            # Channel 0: truthful Organ B; Channels 1 & 2: 2 echoing misleading organs
            # sharing an identical wrong-class photograph (non-invertible across trials!)
            h0 = arm_coex.project("B", tr_b[idx])
            wrong_idx = int(vrng.integers(0, len(tr_y)))
            while tr_y[wrong_idx] == tr_y[idx]:
                wrong_idx = int(vrng.integers(0, len(tr_y)))
            h_lie = arm_coex.project("B", tr_b[wrong_idx])
            h1 = h_lie + 0.05 * vrng.normal(size=D_NAT); h1 /= np.linalg.norm(h1)
            h2 = h_lie + 0.05 * vrng.normal(size=D_NAT); h2 /= np.linalg.norm(h2)
            hs = [h0, h1, h2]

            for i in range(3):
                for j in range(3):
                    if i != j:
                        c_ij = max(0.0, float(np.dot(hs[i], hs[j])))
                        fcorr[i, j] = 0.90 * fcorr[i, j] + 0.10 * c_ij

            if use_i42:
                h_mix = gain[0] * h0 + gain[1] * h1 + gain[2] * h2
            else:
                h_mix = (h0 + h1 + h2) / 3.0
            h_mix /= max(1e-8, np.linalg.norm(h_mix))

            target = Q_conseq[tr_y[idx]]
            if use_i42:
                # Cross-horizon consistency: how well does each organ's native projection
                # predict the grounded consequence, minus fast collinearity redundancy?
                for c in range(3):
                    pc = W_v @ hs[c]
                    align = float(np.dot(pc, target)) / (max(1e-8, np.linalg.norm(pc)) * max(1e-8, np.linalg.norm(target)))
                    red = sum(fcorr[c, j] for j in range(3) if j != c)
                    ev[c] = 0.80 * ev[c] + 0.20 * (align - 0.30 * red)
                logits = np.exp(8.0 * (ev - np.max(ev)))
                gain = logits / logits.sum()

        # Held-out accuracy under 2-vs-1 correlated misleading organs
        acc = 0.0
        for i in range(len(va_y)):
            h0 = arm_coex.project("B", va_b[i])
            wrong_idx = int(vrng.integers(0, len(va_y)))
            while va_y[wrong_idx] == va_y[i]:
                wrong_idx = int(vrng.integers(0, len(va_y)))
            h_lie = arm_coex.project("B", va_b[wrong_idx])
            h1 = h_lie + 0.05 * vrng.normal(size=D_NAT); h1 /= np.linalg.norm(h1)
            h2 = h_lie + 0.05 * vrng.normal(size=D_NAT); h2 /= np.linalg.norm(h2)
            h_mix = (gain[0] * h0 + gain[1] * h1 + gain[2] * h2) if use_i42 else ((h0 + h1 + h2) / 3.0)
            pred = W_v @ h_mix
            if int(np.argmax(Q_conseq @ pred)) == int(va_y[i]):
                acc += 1.0
        return acc / len(va_y), float(gain[0])

    vig_unif_acc, _ = run_vigilance(use_i42=False)
    vig_i42_acc, vig_i42_trust0 = run_vigilance(use_i42=True)

    return dict(
        seed=seed,
        p1_organ_a_acc=p1_acc_a, p1_organ_a_cos=p1_cos_a,
        coex_swap_b_acc=coex_acc_b, coex_swap_b_cos=coex_cos_b,
        cold_swap_b_acc=cold_acc_b, cold_swap_b_cos=cold_cos_b,
        shuf_coex_b_acc=shuf_acc_b, shuf_coex_b_cos=shuf_cos_b,
        same_model_sham_acc=same_acc, same_model_sham_cos=same_cos,
        raw_pixel_comp_acc=raw_acc, raw_pixel_comp_cos=raw_cos,
        fov_rand_ntv=fov_rand_ntv, fov_rand_acc=fov_rand_acc,
        fov_surp_ntv=fov_surp_ntv, fov_surp_acc=fov_surp_acc,
        fov_lp_ntv=fov_lp_ntv, fov_lp_acc=fov_lp_acc,
        vig_unif_acc=vig_unif_acc, vig_i42_acc=vig_i42_acc, vig_i42_trust0=vig_i42_trust0,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/tmp/sc15_data/imagenette2-160")
    ap.add_argument("--cache", default="/tmp/sc15_data/imagenette_organs_cache.npz")
    ap.add_argument("--roots", type=int, default=8)
    ap.add_argument("--seed-base", type=int, default=222201)
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    feats = extract_or_load_features(args.data_dir, args.cache, max_per_class=80)
    results = [run_one_root(args.seed_base + r, feats) for r in range(args.roots)]

    keys = [k for k in results[0].keys() if k != "seed"]
    means = {k: float(np.mean([r[k] for r in results])) for k in keys}
    stds  = {k: float(np.std([r[k] for r in results])) for k in keys}

    print(f"\n=== SO-15 Track 1B: Lifelong Replaceable Vision Organs on Real Imagenette2-160 (n={args.roots}, seed_base={args.seed_base}) ===")
    print(f"  Phase 1 Organ A (ResNet18 512D):            Acc={means['p1_organ_a_acc']:.4f}  Cos={means['p1_organ_a_cos']:.4f}")
    print(f"  Phase 3 CONTINUUM_COEXIST_SWAP (A->B 960D): Acc={means['coex_swap_b_acc']:.4f}  Cos={means['coex_swap_b_cos']:.4f}  [ZERO reset, ZERO labels!]")
    print(f"  Phase 3 SAME_MODEL_SHAM_SWAP (A->A2 512D):  Acc={means['same_model_sham_acc']:.4f}  Cos={means['same_model_sham_cos']:.4f}")
    print(f"  Phase 3 NO_OVERLAP_COLD_SWAP (cold B):      Acc={means['cold_swap_b_acc']:.4f}  Cos={means['cold_swap_b_cos']:.4f}")
    print(f"  Phase 3 SHUFFLED_COEXISTENCE (mismatched):  Acc={means['shuf_coex_b_acc']:.4f}  Cos={means['shuf_coex_b_cos']:.4f}")
    print(f"  External RAW_PIXEL_COMPARATOR (16x16 RGB):  Acc={means['raw_pixel_comp_acc']:.4f}  Cos={means['raw_pixel_comp_cos']:.4f}")
    print(f"  Foveation LP_ACTIVE_FOVEATOR:               NoisyTV={means['fov_lp_ntv']:.4f}  HO_Acc={means['fov_lp_acc']:.4f}")
    print(f"  Foveation RAW_SURPRISE_NOISY_TV (trap):     NoisyTV={means['fov_surp_ntv']:.4f}  HO_Acc={means['fov_surp_acc']:.4f}")
    print(f"  Foveation PASSIVE_RANDOM:                   NoisyTV={means['fov_rand_ntv']:.4f}  HO_Acc={means['fov_rand_acc']:.4f}")
    print(f"  Vigilance I42_MULTI_HORIZON (2v1 trap):     HO_Acc={means['vig_i42_acc']:.4f}  Trust0={means['vig_i42_trust0']:.4f}")
    print(f"  Vigilance UNIFORM_ORGAN_FUSION (2v1 trap):  HO_Acc={means['vig_unif_acc']:.4f}")

    if args.json:
        out = {
            "experiment": "SO15_TRACK1B_REPLACEABLE_VISION_ORGANS_IMAGENETTE",
            "dataset_recipe": "configs/datasets/imagenette2_160_recipe.json",
            "n_roots": args.roots,
            "seed_base": args.seed_base,
            "mean": means,
            "std": stds,
            "per_root": results,
        }
        os.makedirs(os.path.dirname(args.json), exist_ok=True)
        with open(args.json, "w") as f:
            json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
