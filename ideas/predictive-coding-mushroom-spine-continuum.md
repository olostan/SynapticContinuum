# I27 — Negative-Feedback Predictive Coding, Mushroom-Spine Consolidation, and Dyadic Reciprocal Emergence

- **Date:** 2026-12-08
- **Provenance:** Emerged empirically during EXP-0012 SO-12 Waves 2–7 (PR #72) after prospectively falsifying the hypothesis that scaling dimension or adding dentate-gyrus-like sparse expansion (`SPARSE_DG`) would break positive-feedback Hebbian interference.
- **Status:** Scoped multi-wave sealed positive (Waves 2B, 3, 4A, 4B, 5, 6, 7) with explicit real-CLIP continuous-clustering limitation carried forward to SO-13.

## 1. Scientific Hypothesis & Mechanism

1. **Negative-Feedback Predictive Coding (`PC_RECIPROCAL`) over Positive-Feedback Hebbian Recurrence:**
   - Positive-feedback Hebbian loops (`R_sens <-> R_deep` with positive-mean `W_sd`, `W_ds`, `W_dd`) collapse multi-pattern representations within 5–6 episodes (`ep6_cos -> 0.9999`), even when initialized with near-orthogonal sparse expansion (`ep1_cos = 0.0255`) or scaled to `N = 1024`.
   - Replacing positive feedback with Rao–Ballard negative-feedback predictive coding (`err_s = a_s - W_ds * a_d`, `dW_ds ~ err_s * a_d`) self-explains sensory input, maintains `~4.4%` sparse orthogonal assemblies, yields `100%` legitimate quiet rest with zero seizure, and breaks the multi-pattern interference wall (`M4_ACC = 0.9531` at `N=384`, `n=16` vs `DENSE 0.0000`, `SPARSE_DG 0.2812`, `ONLINE_MLP_EWC 0.5312`, `STRONG_GRU 0.5156`).
2. **Local Mushroom-Spine Structural Consolidation (`imp_d` + zero passive decay):**
   - Passive weight decay (`mat_decay = 0.99992`) causes total catastrophic collapse over `T = 200,000` uninterrupted ticks (`HM_200k = 0.0000`, `Dead = 0.3105`).
   - Setting passive decay to `1.0` and gating plasticity on `w_val_mat`, `w_sd_mat`, and `w_ds_mat` by a strictly local per-unit structural importance `imp_d[d]` stabilizes consolidated engram units while leaving virgin units plastic for new eras (`HM_200k = 0.7292`, `E1 = 0.6250`, `E10 = 0.9375`, `Dead = 0.0481`, `Seize = 0.0`, `Ckpt = 0.0` at `t = 100k`).
3. **Reciprocal Dyadic Emergence & Developmental Individuality:**
   - Two independent `PC_RECIPROCAL` organisms (`Org A <-> Org B`, zero shared weights, zero scripted vocabulary, zero external caregiver) co-develop a private arbitrary dialect (`DYAD_ACC = 0.6875`, `DIAL_MI = 1.2763 bits`, `B_CONS = 1.0000`, `DIAL_DIV = 0.7646`) that collapses to chance without bidirectional feedback (`ONEWAY = 0.3262`, `SHUFFLED = 0.2480`).
   - Genetically identical `PC_RECIPROCAL` twins in an identical symmetric two-niche world spontaneously diverge into stable individual preferences (`PREF_GAP = 0.2676`, `SELF_CON = 0.5918`, `AMBIG_DV = 0.1054`) vs `FORCED_YOKED (0.0)` and `NO_PLASTICITY (0.0027)`.
4. **Zero-Mean Perirhinal Familiarity (`M_fam`) for Selective I26 Organ Consultation:**
   - A local zero-mean sensory familiarity matrix (`M_fam[ns x ns]`) separates grounded familiar cues (`CNS_FM = 0.0000`) from novel compositional cues (`CNS_NV = 1.0000`), allowing native C++20 `PC_RECIPROCAL` to consult an isolated live `Qwen/Qwen3-0.6B` L24 MPS server over a POSIX pipe only when unfamiliar (`ONL_AC = 0.8073`, `PW_ACC = 0.7396` after closing the pipe vs `NOOP 0.5365`).

## 2. Falsifiers, Resolution & Open Frontier (SO-13)

- **Real-CLIP Continuous Clustering Gap (Wave 4A -> Wave 8A -> Wave 8B):**
  - Wave 4A (`T=50k` pinned CIFAR-100 CLIP, `n=8`) exposed that projecting 512-d CLIP through a fixed random `256 x 512` Gaussian matrix crushed open-set `MAC_F1` (`0.1847` vs `KNN 0.7162`), despite `3.0x` stronger reciprocal visual reappraisal (`+0.1283` vs `FF +0.0430`, `DENSE -0.0010`).
  - Wave 8A (`T=50k`, `n=12`, full-resolution `512`-d opponent-channel retinotopic `PC_RECIPROCAL` with unnormalized `W_dd`) hit `MAC_F1 = 0.5590` at `T=20k`, then **prospectively falsified** unnormalized `W_dd` at `T=50k` via late-life spectral runaway (`MAC_F1 = 0.0083`, `QUIET = 0.346`, `REL_TW = 8.7..18.8`).
  - Wave 8B (`T=50k`, `n=12` across M5+Lenobox+Gamian) added ONE local biological law — **Turrigiano L1 homeostatic synaptic scaling (`sum_j w_dd[d,j] <= 0.45f`)** — completely curing runaway and lifting `RETINO_PC_SCALED_FULL` to **`MAC_F1 = 0.5595`** (`67x` Wave 8A, `3.0x` Wave 4A; vs `FF_ONLY 0.5034`, `SHAM 0.5287`), **`STR_FP = 0.2833`** (beating raw-512-d `KNN 0.4000` and `FF_ONLY 0.5083`!), **`REAP_A = 0.5886`**, **`REL_TW / UNR_TW = 1.27x`**, **`QUIET = 0.8156`**, `Ckpt = 0.0`.
- **Open SO-13 Frontier:** Close the remaining static `MacroF1` gap (`0.56 -> >= 0.72`) and strengthen `A -> B` real-photograph reappraisal magnitude (`VAL_GP` & `REL_TW / UNR_TW >= 3x`), plus couple multi-organism dyads (`Wave 5`) to real visual streams (`Wave 8B`) and multi-organ I26 swaps (`Wave 6`).
