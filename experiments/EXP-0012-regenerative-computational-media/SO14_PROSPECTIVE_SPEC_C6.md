# EXP-0012 SO-14 Track C6 — Prospective Experimental Specification
## Breaking the `S^1` Phase-Crowding & 5-Way CTC Walls via Higher-Dimensional Phase Manifolds (`S^3` Quaternions & `T^2` Dual-Band Nesting) on Apple M5 Pro Metal GPU (`I30` / `I33`)

- **Date:** 2026-12-13
- **Parent Campaign:** EXP-0012 SO-14 (Issue #75 + Open Exploration Extension)
- **Frozen Source:** `experiments/EXP-0012-regenerative-computational-media/src/so14_track_c6_higher_dim_phase_metal.mm`
- **Sealed Evaluation Host & Seeds:** Apple M5 Pro Metal GPU (`MTLResourceStorageModeShared`), `N = 2048`, `n = 8` disjoint sealed roots `121501..121508` (disjoint from discovery `221501..221504` and all prior SO-14 sealed bands `1201xx..1214xx`).
- **Sealed Output Artifact:** `experiments/EXP-0012-regenerative-computational-media/runs/so14_sealed/track_c6_higher_dim_phase_metal_m5pro.json`

---

## 1. Scientific Motivation & Two Orthogonal Geometric Laws

Track C5 (`a1203d7`) proved that 1D complex phase (`S^1 = U(1)`) hits a scale-invariant geometric crowding wall at `M = 4` (`maxBleed = 1.31`, `minDth -> 53°`), because on a 1D circle at most `3` unit vectors can be mutually obtuse (`cos(Δθ) < 0`).

Track C6 tests whether moving from `S^1` (`K=2` complex = `float4`/neuron, `32 B/synapse`) to **higher-dimensional phase manifolds at strictly matched `float4`/neuron state budget and `8×` LESS synaptic memory (`4 B/synapse`)**:
1. **`S3_QUATERNION` (`K=1`, `q ∈ H`, 4D unit spinor):** `SO(4)` double-rotation + `4×4` traceless quadrupole repulsion on `S^3` (theoretical simplex capacity `M = 5` mutually obtuse hypotheses at `104.5°`, `cos = -1/4`).
2. **`T2_DUAL_BAND` (`K=1`, `S^1 × S^1`, dual-frequency theta-gamma nesting):** two independent phase bands with product-coherence gating.
3. **`S1_COMPLEX_K2` (`K=2`, C5 baseline):** dual-compartment `S^1` complex continuum (`float4`/neuron, `32 B/synapse`).

Track C6 cleanly separates **two orthogonal architectural laws**:
- **Law 1 (Phase-Manifold Dimension `d`):** Governs phase-crowding avoidance, simplex geometry, disjoint coexistence up to `M = 6`, and `M = 5` zero-rewiring CTC routing.
- **Law 2 (Compartment Count `K`):** Independently governs shared-hub compositional recall (`hubRec ≈ min(1, K/M)`), which remains lower for `K = 1` (`S^3`/`T^2`) than `K = 2` (`S^1`) on 25% shared hubs at `M = 2, 3`.

---

## 2. Pre-Registered Hypotheses & Falsification Criteria

- **`H-C6.1` (Parity, Stability & Zero Decoy Leakage):**
  - CPU↔Metal parity `max_abs_diff < 1e-5`, `finite_ok == true` on `8/8` seeds across all arms, and `R_decoy < 1e-3` everywhere.
- **`H-C6.2` (Breaking the `S^1` `M = 4, 5, 6` Coexistence & Shared-Hub Bleed Walls):**
  - **Disjoint Coexistence (`C6B-1`, `M = 4, 5, 6`):** Both `S3_QUATERNION` and `T2_DUAL_BAND` maintain `maxBleed < 0.05` across `M = 4, 5, 6` (with `S3_QUATERNION` achieving `minAng >= 100°` at `M = 4, 5` and `>= 80°` at `M = 6`), whereas `S1_COMPLEX_K2` collapses at `M = 6` (`maxBleed >= 1.00`, `minAng <= 45°`).
  - **25% Shared-Hub (`C6A`, `M = 4`):** `T2_DUAL_BAND` eliminates shared-hub cross-bleed at `M = 4` (`maxBleed < 0.05`, `minAng >= 90°`) where `S1_COMPLEX_K2` breaks (`maxBleed >= 1.00`, `minAng <= 60°`).
  - **Honest Orthogonal Compartment Law Check:** At `M = 2, 3` on 25% shared hubs, `K=1` `S3_QUATERNION` / `T2_DUAL_BAND` exhibit `hubRec < 0.70` (confirming `K/M` pigeonhole scaling is orthogonal to phase dimension `d`).
- **`H-C6.3` (5-Way Zero-Rewiring CTC Routing Where `S^1` Breaks):**
  - At `M = 5` (`C6B-2`), both `S3_QUATERNION_CTC` and `T2_DUAL_BAND_CTC` achieve `minSel >= 0.95` and `maxLeak <= 0.05` across all 5 simultaneously active hypotheses with zero synaptic rewiring.
  - `S1_COMPLEX_K2_CTC` breaks at `M = 5` (`minSel <= 0.65`, `maxLeak >= 0.15`), and phase-blind `RATE_NO_CTC` collapses to `minSel <= 0.25`.

---

## 3. Reproducible Command

```bash
clang++ -O3 -std=c++20 -fobjc-arc -framework Metal -framework Foundation -pthread \
  experiments/EXP-0012-regenerative-computational-media/src/so14_track_c6_higher_dim_phase_metal.mm \
  -o /tmp/so14_track_c6_higher_dim_phase_metal

/tmp/so14_track_c6_higher_dim_phase_metal \
  --seed-start 121501 --n-seeds 8 \
  --out experiments/EXP-0012-regenerative-computational-media/runs/so14_sealed/track_c6_higher_dim_phase_metal_m5pro.json
```
