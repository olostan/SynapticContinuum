# EXP-0012 SO-14 Track C5 — Prospective Experimental Specification
## Phase-Crowding Capacity Boundary (`M = 2, 3, 4`) & 3-Way Zero-Rewiring CTC Routing on Apple M5 Pro Metal GPU (`I30` / `I33`)

- **Date:** 2026-12-13
- **Parent Campaign:** EXP-0012 SO-14 (Issue #75 + PI Intermediate Feedback)
- **Frozen Source:** `experiments/EXP-0012-regenerative-computational-media/src/so14_track_c5_capacity_boundary_metal.mm`
- **Sealed Evaluation Host & Seeds:** Apple M5 Pro Metal GPU (`MTLResourceStorageModeShared`), `n = 8` disjoint sealed roots `121201..121208` (disjoint from discovery `221201..221204` and all prior SO-14 sealed bands `1201xx..1211xx`).
- **Sealed Output Artifact:** `experiments/EXP-0012-regenerative-computational-media/runs/so14_sealed/track_c5_capacity_metal_m5pro.json`

---

## 1. Scientific Motivation & Adversarial Question

Track C4 (`491b168`) proved that a dual-compartment (`K = 2`) complex-valued continuum with local `2×2` phase-gated STDP learns non-excising compositional hub binding for `M = 2` overlapping hypotheses (`w_ph = 1.06`, zero cross-bleed) and zero-rewiring 2-way CTC routing. An independent adversarial review raised the exact scaling question:

> **What happens when the number of simultaneously overlapping hypotheses `M` exceeds the compartment count `K = 2` (`M = 3, 4`), and does this boundary depend on field size `N` (`2048 -> 4096`) or reflect a fundamental geometric/pigeonhole law? And does zero-rewiring CTC scale to 3-way routing (`A -> B -> C`)?**

Track C5 is designed to establish **both** where `K = 2` succeeds (`M = 2`, graceful saturation at `M = 3`, 3-way CTC) **and** where it honestly breaks (`M = 4` phase crowding and cross-bleed).

---

## 2. Experimental Design

### Experiment C5A — Shared-Hub Capacity Boundary (`M = 2, 3, 4`; `N = 2048, 4096`)
`M` hypotheses `H_0..H_{M-1}` all share the **same 25% hub** (plus an unpresented `R_decoy`), learned online from `W = 0`:
1. **`DUAL_COMP_COMPLEX_STDP` (`K = 2`)**: 2 complex compartments with local `2×2` phase-gated STDP.
2. **`SINGLE_COMP_COMPLEX_STDP` (`K = 1`)**: 1 complex compartment with identical non-excising local `1×1` phase-gated STDP.

Probed after full `z = 0` reset for:
- Compositional cue `Private_m -> Shared_Hub` recall (`hub_recall`) and maximum cross-pattern private bleed (`max_bleed`).
- Simultaneous `M`-way coexistence: `n_alive/M`, `min_cos`, `min_dtheta_deg`, `min_sin_dtheta`, `adj_min_sin_dtheta`, `R_decoy`, and sustained Metal memory bandwidth (`GB/s`).

### Experiment C5B — 3-Way Zero-Rewiring CTC Routing (`A -> B -> C`, `N = 2048`)
With 3 hypotheses simultaneously active in `R_field` (~120° phase spacing), test whether `R_exec` cleanly switches `A -> B -> C` with **zero synaptic rewiring**:
1. **`CTC_3WAY_PAIRWISE_HUB`**: Pairwise hubs `(A,B), (B,C), (C,A)` (hub degree `2 <= K=2`).
2. **`CTC_3WAY_SHARED3_HUB`**: Single 25% hub shared by all 3 hypotheses (hub degree `3 > K=2`).
3. **`RATE_3WAY_NO_CTC`**: Phase-blind amplitude coupling control (expected 3-way blend `~0.333`).

---

## 3. Pre-Registered Hypotheses & Falsification Criteria

- **`H-C5A.1` (Pigeonhole `K/M` Capacity Law & `K=2 > K=1` Dominance for `M=2, 3`):**
  - All runs `finite_ok == true` and `R_decoy < 1e-3`.
  - At `M = 2` (both `N = 2048` and `N = 4096`): `DUAL_COMP` achieves `hub_recall >= 1.00`, `max_bleed < 0.05`, `min_sin_dtheta >= 0.85`, beating `SINGLE_COMP` `hub_recall` by `>= +0.40`.
  - At `M = 3` (both `N = 2048` and `N = 4096`): `DUAL_COMP` exhibits graceful pigeonhole saturation (`0.65 <= hub_recall <= 0.90`, `max_bleed < 0.05`, `n_alive == 3.00`, `min_sin_dtheta >= 0.65`), still beating `SINGLE_COMP` `hub_recall` by `>= +0.30`.
- **`H-C5A.2` (Honest `M = 4` Breakdown & Scale-Invariance `N = 2048 -> 4096`):**
  - At `M = 4` (both `N = 2048` and `N = 4096`): **BOTH** `DUAL_COMP` and `SINGLE_COMP` exhibit catastrophic private-to-private bleed (`max_bleed >= 1.00`) and phase crowding (`min_sin_dtheta < 0.60`), proving a hard geometric/pigeonhole capacity ceiling on `S^1` with `K <= 2`.
  - Scale-invariance check: `|hub_recall(N=4096) - hub_recall(N=2048)| <= 0.05` and `|max_bleed(N=4096) - max_bleed(N=2048)| <= 0.05` across all `(model, M)` pairs, confirming the ceiling is geometric/compartmental rather than finite-size noise.
- **`H-C5B.1` (3-Way Zero-Rewiring CTC Routing `A -> B -> C`):**
  - Both `CTC_3WAY_PAIRWISE_HUB` and `CTC_3WAY_SHARED3_HUB` achieve `sel >= 0.95` and `max_leak <= 0.05` on all three contexts (`A, B, C`) while keeping `R_field` `n_alive == 3.00` with zero weight rewiring.
  - Phase-blind `RATE_3WAY_NO_CTC` collapses to `sel <= 0.40` and `max_leak >= 0.25` on all three contexts.

---

## 4. Reproducible Command

```bash
clang++ -O3 -std=c++20 -fobjc-arc -framework Metal -framework Foundation -pthread \
  experiments/EXP-0012-regenerative-computational-media/src/so14_track_c5_capacity_boundary_metal.mm \
  -o /tmp/so14_track_c5_capacity_boundary_metal

/tmp/so14_track_c5_capacity_boundary_metal \
  --seed-start 121201 --n-seeds 8 \
  --out experiments/EXP-0012-regenerative-computational-media/runs/so14_sealed/track_c5_capacity_metal_m5pro.json
```
