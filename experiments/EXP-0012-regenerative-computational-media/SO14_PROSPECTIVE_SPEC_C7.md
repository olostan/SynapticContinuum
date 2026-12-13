# EXP-0012 SO-14 Track C7 — Prospective Experimental Specification
## Closing the Embodied L1–L4 Causal Loop in `MicrocosmWorld` via Complex-Phase CTC & Strictly Norm-Preserving Unitary Shams (`I30` / `I33`)

- **Date:** 2026-12-13
- **Parent Campaign:** EXP-0012 SO-14 (Issue #75 + Open Exploration Extension)
- **Frozen Source:** `experiments/EXP-0012-regenerative-computational-media/src/so14_track_c7_embodied_ctc_loop.cpp`
- **Sealed Evaluation Host & Seeds:** Lenobox (`12c`, `g++ -O3 -std=c++20 -pthread`, 8 threads), `n = 16` disjoint sealed roots `121401..121416`, `T = 4000` ticks (disjoint from discovery `221401..221404` and all prior SO-14 sealed bands `1201xx..1212xx`).
- **Sealed Output Artifact:** `experiments/EXP-0012-regenerative-computational-media/runs/so14_sealed/track_c7_embodied_ctc_loop_lenobox.json`

---

## 1. Scientific Problem Being Solved

Tracks C1, C3B, and C3B-v2 all **falsified L3–L4** (`CH_I > CH_S`, `WO_I > WO_S`) in `MicrocosmWorld` for rate-coded and additive-sham substrates due to:
1. Global cross-bleed in rate-coded recurrence without selective routing;
2. Norm inflation (`||z_sham|| > ||z||`) in additive orthogonal sham perturbations (`z + delta_orth`).

Track C7 tests whether **embodying our Track C4/C5 complex-phase Communication Through Coherence (CTC) mechanism directly into `MicrocosmWorld`** — with **zero `u_fac`**, **zero host labels**, and **strictly norm-preserving unitary phase-rotation shams** (`||z_int|| == ||z_sham|| == ||z||` and `||Δz_sham|| == ||Δz_int||` to `< 1e-6`) — finally closes the full L1–L4 embodied causal loop.

---

## 2. Experimental Arms (4 Arms, Identical Streams, Identical `row_cap = 0.82`)

1. **`CTC_COMPLEX_PHASE`**: Complex-valued field `R_field` (`N = 256`, `z ∈ C^N`, phase-gated complex STDP `w_dd`, local amplitude adaptation `adapt_b`, zero `u_fac`) + rectified CTC executive phase gate `R_exec` (`drv_a = Σ w_da[a,i] * max(0, Re(z_i * conj(p_exec)))`). Unitary `±pi/2` phase rotation applied to CTC-coherent `S_target` (intervened) vs equal-energy `S_orth` (sham, sign-aligned so `S_orth` remains inside the non-coherent half-circle).
2. **`CTC_BLIND_UNITARY_SHAM`**: Identical `CTC_COMPLEX_PHASE` organism on identical streams, but using **100% sign-blind** unitary rotations (`+pi/2` uniform on `S_target`, blind index-parity alternating `±pi/2` on `S_orth`). Controls against any sign-alignment objection.
3. **`RATE_CODED_CTRL`**: Matched real-valued rate-coded continuum with strictly norm-preserving 2D Givens rotations (`pi/2`) on `S_target` vs `S_orth`.
4. **`CTC_PHASE_BLIND_CTRL`**: Identical complex `R_field`, `w_dd`, and unitary perturbation/sham as `CTC_COMPLEX_PHASE`, except `R_exec` reads amplitude `|z_i|` instead of CTC phase projection. Tests causal necessity of CTC phase coherence for L3 action gating.

---

## 3. Pre-Registered Hypotheses & Falsification Criteria

- **`H-C7.1` (Zero-Confound Unitary Geometry & L1/L2 Stability Without `u_fac`):**
  - Across all 4 arms on `n = 16` roots: `finite_ok == true`, `norm_err_max < 1e-6`, `delta_l2_err_max < 1e-6`, and `maxWR < 0.05`.
  - `CTC_COMPLEX_PHASE` passes L2: `RES >= +0.15` and `RSp >= +0.20`, decisively beating `RATE_CODED_CTRL` (`RES <= 0.02`, `RSp <= 0.15`).
- **`H-C7.2` (L3 Action-Choice Causality Requires CTC Phase Coherence):**
  - `CTC_COMPLEX_PHASE` achieves `CH_I > CH_S` with `CH_I >= 0.25`, `CH_S <= 0.05`, and `CH_I - CH_S >= +0.20`.
  - `CTC_PHASE_BLIND_CTRL` collapses on L3 (`CH_I <= 0.05`, `CH_I - CH_S <= 0.05`), proving that CTC phase coherence in `R_exec` — not merely complex `R_field` dynamics — is causally necessary for L3.
- **`H-C7.3` (L4 Downstream Weight/Holdout Causality Under Both Zero-Leakage & Blind-Sign Unitary Shams):**
  - `CTC_COMPLEX_PHASE` achieves `WO_I >= 5.0 * WO_S` (with `WO_I >= 0.008`) and compositional holdout `WHO_I >= 5.0 * WHO_S` (with `WHO_I >= 0.003`), decisively beating `RATE_CODED_CTRL` (`WO_I <= 0.002`).
  - `CTC_BLIND_UNITARY_SHAM` ALSO preserves directional L3–L4 selectivity (`CH_I > CH_S`, `WO_I >= 5.0 * WO_S`), confirming the causal loop is not an artifact of half-plane sham sign alignment.

---

## 4. Reproducible Command

```bash
g++ -O3 -std=c++20 -pthread \
  experiments/EXP-0012-regenerative-computational-media/src/so14_track_c7_embodied_ctc_loop.cpp \
  -o /tmp/so14_track_c7_embodied_ctc_loop

/tmp/so14_track_c7_embodied_ctc_loop \
  --threads 8 --seed-start 121401 --n-seeds 16 --ticks 4000 \
  --out experiments/EXP-0012-regenerative-computational-media/runs/so14_sealed/track_c7_embodied_ctc_loop_lenobox.json
```
