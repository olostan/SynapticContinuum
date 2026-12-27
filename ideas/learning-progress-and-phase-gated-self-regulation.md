# I62 — Breaking the Saturation-vs-Growth Trade-Off: Learning-Progress Regulation, Divisive Conservation & Supercritical Kuramoto CTC

**Status:** Proposed & GPU-verified in V4 Campaign 07 Waves 13–14 ([PR #118](https://github.com/olostan/SynapticContinuum/pull/118), `2026-12-26`, branch `feat/v4-dev-campaign-07`, `RTX 5060 Ti` + `RTX 3080 Ti`). Builds on [I30](phase-multiplexed-complex-continuum.md), [I33](ctc-phase-routing-and-compositional-binding.md), [I59](continuous-modulated-regime-itinerancy.md), [I60](heterogeneous-adaptive-regime-dynamics.md), and [I61](homeostatic-metaregulation.md). No claim of subjective experience or consciousness.

## Root Cause of Wave 12's Paradox

Wave 12 (`I61`) cured tension saturation (`MaxU_End: 1.000 → 0.067`) but killed structural growth (`NewBridges: 18 → 0`). **This was not merely a timescale bug:**
1. A single scalar `u_k` conflated **unresolved opportunity** (high tension while *still learning*) with **diminishing returns / exhaustion** (high tension while *stalled*).
2. Continuous all-at-once coupling lacked either **physical synaptic conservation** or **transient temporal gating** (phase coherence windows).

## Three Competing Solutions Tested Breadth-First on Both GPUs

### A. Learning-Progress-Gated Regulation (`LP_GATED_I62A`, `RTX 5060 Ti`, `wave13a_lp_vs_divnorm.json`)
- Tracks per-assembly bridge-discovery yield EMA (`lp_n`, Oudeyer & Kaplan 2007). Damps ONLY when `u > 0.72` **and** `lp_n` is stalled.
- Results: `PeakU = 0.954`, **`MaxU_End = 0.093`**, **`MeanU_End = 0.003`**, **`NewBridges = 2` (`1.00` prec)** vs `LP_GATED_SHAM` (`22` noisy bridges, `0.32` prec).

### B. Multiplicative Conservation & Divisive Normalization (`DIVISIVE_NORM_I62B`, `RTX 5060 Ti`, `wave13a_lp_vs_divnorm.json`)
- Zero integral thermostat! Enforces Turrigiano multiplicative row conservation (`sum C_kj <= 3.20`) and Carandini-Heeger divisive activity normalization.
- Results: strictly conserved **`C_MaxRow = 3.20`** (vs `4.91` unregulated), halved **`MeanU_End: 0.353 → 0.180`**, **`NewBridges = 6` (`1.00` prec)**.

### C. Supercritical Kuramoto Phase-Gated CTC (`PHASE_CTC_REAL`, `RTX 3080 Ti`, `wave13b_kuramoto_ctc.json`)
- Heterogeneous natural frequencies `omega_k` with coupling weighted by acquired `C_kj`.
- **Subcritical finding (`K_cpl = 0.14`):** cut `MeanU_End` `3×` (`0.562 → 0.188`) but `0` distant pairs crossed `coh > 0.72` (below Kuramoto synchronization threshold $K_c$).
- **Supercritical breakthrough (`K_cpl = 0.55`, `coh > 0.65`, zero thermostat, zero fatigue cap, zero timer):**
  - `PHASE_BLIND`: `PeakU = 1.000`, `MaxU_End = 1.000`, `MeanU_End = 0.562`, `NewBridges = 48` (`1.00`).
  - **`PHASE_CTC_REAL`**: **`PeakU = 0.330`**, **`MaxU_End = 0.000`**, **`MeanU_End = 0.000`**, **`NewBridges = 4` (`1.00` prec)**, `Bursts = 1`!
  - `PHASE_SHAM`: `PeakU = 0.406`, `MaxU_End = 0.000`, **`NewBridges = 0` (`0.00` prec)**!

## Scientific Takeaway
Supercritical Kuramoto phase gating (`I62C`) broke the Wave 12 trade-off without *any* thermostat or manual tension cap: genuine acquired structure locks transiently into a brief coherent synthesis burst, forms `100%`-coherent new bridges (`4` vs `0` sham), and relaxes cleanly to **`0.000` earned quiet**.
