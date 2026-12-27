# I61 — Three-Timescale Local Homeostatic Metaregulation (Self-Regulating Modulation)

**Status:** Proposed & GPU-verified in V4 Campaign 07 Wave 12 ([PR #118](https://github.com/olostan/SynapticContinuum/pull/118), `2026-12-26`, branch `feat/v4-dev-campaign-07`, `RTX 5060 Ti` `sm_120`). Builds on [I59](continuous-modulated-regime-itinerancy.md) and [I60](heterogeneous-adaptive-regime-dynamics.md). Inspired by Marder & Goaillard (2006) / O'Leary et al. (2014) integral conductance homeostasis, BCM (1982) sliding thresholds, and Turrigiano (2008) synaptic scaling. No claim of subjective experience or consciousness.

## Scientific Question

Rather than manually tuning `u_endo_birth` / `u_resolve` to fix Wave 11's `MaxU_End = 1.000` saturation, can **every local assembly `k` carry a slow third timescale** of integral-feedback regulatory variables (`sat_int`, `stag_int`, `fail_int`) that detect persistent saturation, stagnation, or unproductive exploration and **progressively adapt its own local modulation parameters** (`rho_damp`, `eps_recep`, `theta_loc[k, 0..3]`) — **without a centralized thermostat or predefined target firing rate**?

## Verified Evidence (`docs/campaign07_evidence/wave12_homeostatic_metaregulation_i61.json`, `RTX 5060 Ti` `sm_120`, 600 zero-input steps, EXACT unfixed Wave 11 coeffs `0.18 / 0.16 / 0.012`)

| Law | `PeakU` | `MaxU_End` | `MeanU_End` | `NewBridges` | `MeanRho` | `MeanEps` | `MetaDiv` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `UNREGULATED_I60` | `1.000` | `1.000` | `0.353` | `18` | `0.000` | `0.000` | `0.000` |
| `GLOBAL_THERMOSTAT` | `1.000` | `1.000` | `0.346` | `18` | `0.000` | `0.000` | `0.000` |
| `LOCAL_NO_RECIP` | `0.984` | `0.071` | `0.004` | `0` | `0.000` | `0.062` | `0.339` |
| **`LOCAL_METAREG_FULL` (`I61`)** | **`0.983`** | **`0.067`** | **`0.004`** | `0` | **`0.062`** | **`0.042`** | **`0.244`** |

## Key Discoveries & Honest Trade-Off
1. **Naive `GLOBAL_THERMOSTAT` failed completely (`MaxU_End = 1.000`):** a global mean (`0.35`) is blind to locally saturated hot assemblies.
2. **Local law-pivoting self-cured saturation (`1.000 → 0.067`, `15×`) while preserving genuine intense peaks (`PeakU = 0.983`):** different assemblies developed genuinely different regulatory profiles (`MetaDiv = 0.244–0.339`). Notably, `LOCAL_NO_RECIP` cured saturation even with `MeanRho = 0.000`, proving that **adapting the local law weights `theta_k` was a stronger stabilizer than additive damping**.
3. **Honest trade-off (`NewBridges: 18 → 0`):** the current slow-timescale pivot cooled tension *before* Wave 11's slow bridge-growth window completed; separating **rapid bridge consolidation** from **slow metaregulatory cooling** (longer integration window / plasticity-rate coupling) is the direct next step for preserving both self-regulation and recombinative discovery.
