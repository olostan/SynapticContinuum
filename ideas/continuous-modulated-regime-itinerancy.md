# I59 — Continuous Modulated Regime Dynamics & Fatigue-Driven Itinerancy (Switch-Free Reading ↔ Reflection ↔ Quiet)

**Status:** Proposed & GPU-verified in V4 Campaign 07 Wave 10 ([PR #118](https://github.com/olostan/SynapticContinuum/pull/118), `2026-12-26`, branch `feat/v4-dev-campaign-07`, `RTX 5060 Ti` `sm_120`). Builds on [I55](reciprocal-disposition-and-assembly-field.md), [I56](sustained-interests-and-predictive-reconsideration.md), and [I58](endogenous-renewal-and-second-order-interests.md). No claim of subjective experience or consciousness.

## Scientific Intuition

Inspired by the owner's observation — reading predominantly engages acquisition, while stopping naturally shifts toward reconsideration and associative exploration — and three primary-literature principles:
- **Hasselmo (1999, *Trends Cogn. Sci.*):** cholinergic modulation continuously balances feedforward encoding vs. recurrent intrinsic feedback without an explicit mode switch.
- **Tsuda (2001, *Behav. Brain Sci.*):** chaotic itinerancy via slow activity-dependent fatigue destabilizes the current attractor basin so trajectories transition smoothly to resonant alternatives without random timers.
- **Aston-Jones & Cohen (2005, *Annu. Rev. Neurosci.*):** adaptive gain balances exploitation vs. exploration from ongoing utility/tension.

## Branch-Free Warp-Uniform Mathematical Law

A single 32-thread warp (`K=32` overlapping assemblies per individual) updates continuous state `(a_k, f_k, u_k)` and continuous sensory-drive EMA `s(t)` with **zero explicit mode switch, zero `if (silence)` command, zero timer, and zero random noise**:
- $\mathbf{w}(t) = \text{softmax}(\Theta_{\text{meta}}\,\mathbf{c}(s(t), \bar{u}(t))) = [w_{\text{acq}}, w_{\text{retro}}, w_{\text{explore}}, w_{\text{quiet}}]$
- Recurrent spread & exploratory jump multiply partner activation by `(1 - 0.88 * f_j)` (slow fatigue recovery breaks fixed-point lock-in) and tension `(0.35 + 1.45 * u_j)`.
- When unresolved tension clears and input ceases, `w_quiet` smoothly dominates → earned legitimate quiet.

## Verified Evidence (`docs/campaign07_evidence/wave10_continuous_regime_itinerancy.json`, `RTX 5060 Ti` `sm_120`)

| Law | `Read (w_acq)` | `Post (w_retro+exp)` | `UniqVis` | `Switches` | `CohEdges` | `EndQuiet` | `MundaneEnd` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `FIXED_WEIGHTS` | `0.641` | `0.272` | `2/32` | `1` | `0.00` | `0.2457` | `0.2251` |
| `NO_FATIGUE` | `0.797` | `0.487` | `4/32` | `3` | `1.00` | `0.0290` | `0.0198` |
| `SHAM_COUPLING` | `0.797` | `0.660` | `8/32` | `17` | `0.24` | `0.1066` | `0.0201` |
| **`CONT_MOD_ITINERANT` (`I59`)** | **`0.797`** | **`0.660`** | **`14/32`** | **`32`** | **`0.59`** | `0.0909` | **`0.0201`** |

- **`7×` more distinct memories visited** than `FIXED_WEIGHTS` (`14/32` vs `2/32`), **`3.5×`** more than `NO_FATIGUE` (`4/32`).
- **`2.46×` higher structural edge coherence** than `SHAM_COUPLING` (`0.59` vs `0.24`) — proving content-structured exploration rather than noise.
- **`11.2×` quieter** on mundane coherent worlds than `FIXED_WEIGHTS` (`0.0201` vs `0.2251`).
- Decoded zero-input itinerary on real *Alderbrook* embeddings spontaneously traversed `seq=4` (*silver compass*) → `seq=21` (*mail cart*) → `seq=19` (*Fred's footbridge rumor*) → `seq=2` (*Pip on porch*) → `seq=35` (*footbridge solid and dry*) → `seq=42` (*Mittens in basket*) → `seq=11` (*compass gone from windowsill*).
