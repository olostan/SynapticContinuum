# EXP-0012 SO-14 Track E — Prospective Experimental Specification
## Epistemic Saccades & Predictive Organ Learning — Synthetic Grounded Discriminator (`epistemic-saccades-and-predictive-organ-learning.md`)

- **Date:** 2026-12-13
- **Parent Campaign:** EXP-0012 SO-14 (Issue #75 + Owner/PI Epistemic Saccades Brainstorming Paper)
- **Frozen Source:** `experiments/EXP-0012-regenerative-computational-media/src/so14_track_e_epistemic_saccades.cpp`
- **Sealed Evaluation Host & Seeds:** Lenobox (`12c`, `g++ -O3 -std=c++20 -pthread`, 8 threads), `n = 16` disjoint sealed roots `121901..121916` (disjoint from discovery `221901..221904` and all prior SO-14 sealed bands `1201xx..1217xx`).
- **Sealed Output Artifact:** `experiments/EXP-0012-regenerative-computational-media/runs/so14_sealed/track_e_epistemic_saccades_lenobox.json`

---

## 1. Scientific Question & Minimal Discriminator Design

Following `ideas/epistemic-saccades-and-predictive-organ-learning.md`, Track E tests whether a native continuum can:
1. Commit a pre-consultation prediction `y_hat_org` before consulting a budget-limited (`B = 60`), delayed (`Δt = 8` ticks), rotated/nonlinear, partially fallible (`6/24` systematically inverted lies) synthetic organ;
2. Learn compositional relational structure from the **transsaccadic prediction error (`δ_org = y_org_aligned - y_hat_org`)** across the asynchronous delay via query-time eligibility traces;
3. Separate **predicting the organ** from **predicting objective world truth** (slashing organ trust when sparse world feedback disconfirms the organ's lies);
4. Co-adapt a partially misaligned egress adapter (`Ad_Algn = 0.50 -> >0.55`) online without representational collapse;
5. Generalize to **24 strictly held-out compositional pairs** after **complete organ withdrawal** (`zero` organ calls).

### 8 Discriminating Arms (Strictly Budget-Matched, `B = 60` Saccades)
1. `EPISTEMIC_SACCADE_FULL` — Active uncertainty-gated saccades, committed prior prediction `y_hat_org`, `Δt=8` eligibility trace, local RLS delta-rule, separate world-truth predictor & trust gating `g_trust`.
2. `EPISTEMIC_COADAPT` — Starts from 50% rotation error (`Ad_Algn = 0.50`) and co-adapts `W_adapt` + `W_nat` online with variance/orthogonality regularization.
3. `NAIVE_COADAPT_COLLAPSE` — Unregularized joint `W_nat + W_adapt` co-adaptation (collapse control).
4. `RESPONSE_ONLY_HEBB` — Same active saccades & `g_trust`, **no committed prior prediction** (Hebbian/EMA overwrite).
5. `PASSIVE_RANDOM_SACCADE` — Same `B = 60` budget & delta-rule, random query selection.
6. `NO_SOURCE_SEP_IMITATE` — Updates world predictor directly from `δ_org` without source separation (sycophancy control).
7. `NO_ELIG_DELAY_NAIVE` — Compares delayed `y_org(t - 8)` against current `y_hat(t)` without eligibility trace (stale-context control).
8. `NO_ORGAN_WORLD_ONLY` — Zero organ consultations (sparse direct world feedback only).

---

## 2. Pre-Registered Hypotheses & Falsification Criteria

- **`H-E1` (Post-Withdrawal Compositional Transfer & Predict-Before-Consult Causality):**
  - `16/16` finite across all 8 arms; causal pre-consultation prediction intervention `max_l2_err < 1e-6`.
  - After complete organ withdrawal, `EPISTEMIC_SACCADE_FULL` achieves `HO_Cos >= 0.68` and `HO_Acc >= 0.78`, beating:
    - `NO_ORGAN_WORLD_ONLY` by `>= +0.12` in `HO_Cos`,
    - `RESPONSE_ONLY_HEBB` by `>= +0.15` in `HO_Cos`,
    - `PASSIVE_RANDOM_SACCADE` by `>= +0.04` in `HO_Cos` (at identical `60.0` saccades),
    - `NO_ELIG_DELAY_NAIVE` by `>= +0.25` in `HO_Cos`.
  - Pre-consultation prediction intervention: `EPISTEMIC_SACCADE_FULL` shows `dW_Int >= 0.40` vs `dW_Shm < 1e-4`, whereas `RESPONSE_ONLY_HEBB` and `NO_ELIG_DELAY_NAIVE` show `dW_Int < 1e-4`.
- **`H-E2` (Source Separation — Resisting Organ Lies While Modeling the Organ):**
  - On the `6` systematically misleading relations, `EPISTEMIC_SACCADE_FULL` maintains `MisW_Acc >= 0.80` (beating `NO_SOURCE_SEP_IMITATE` by `>= +0.10` in `MisW_Acc` and lowering `Mis_Imit` by `>= 10 pp`) while maintaining positive organ modeling (`Org_Cos >= 0.55`) and positive trust separation (`Tr_Gap >= +0.15`).
- **`H-E3` (Online Adapter Co-Adaptation Without Representational Collapse):**
  - Starting from `Ad_Algn = 0.5000`, `EPISTEMIC_COADAPT` improves adapter alignment (`Ad_Algn >= 0.55`), maintains `Var_Yh >= 0.09`, and beats `NO_ORGAN_WORLD_ONLY` on `HO_Cos` by `>= +0.05`.
  - Unregularized `NAIVE_COADAPT_COLLAPSE` degrades adapter alignment (`Ad_Algn <= 0.45`, trailing `EPISTEMIC_COADAPT` by `>= 0.15`) and suffers variance shrinkage (`Var_Yh <= 0.07`, `< 0.65×` of `EPISTEMIC_COADAPT`).

---

## 3. Reproducible Command

```bash
g++ -O3 -std=c++20 -pthread \
  experiments/EXP-0012-regenerative-computational-media/src/so14_track_e_epistemic_saccades.cpp \
  -o /tmp/so14_track_e_epistemic_saccades

/tmp/so14_track_e_epistemic_saccades \
  --seed-start 121901 --seed-count 16 --threads 8 \
  --out-json experiments/EXP-0012-regenerative-computational-media/runs/so14_sealed/track_e_epistemic_saccades_lenobox.json
```
