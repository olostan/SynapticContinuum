# I60 — Local Heterogeneous Adaptive Regime Dynamics & Genuine Bridge Growth

**Status:** Proposed & GPU-verified in V4 Campaign 07 Wave 11 ([PR #118](https://github.com/olostan/SynapticContinuum/pull/118), `2026-12-26`, branch `feat/v4-dev-campaign-07`, `RTX 5060 Ti` `sm_120`). Builds on [I59](continuous-modulated-regime-itinerancy.md). No claim of subjective experience or consciousness.

## Advances Over I59
1. **Per-assembly heterogeneous tendencies `w_k(t) = [w_acq, w_retro, w_explore, w_quiet]`** driven by each assembly's own local sensory drive `s_k(t)`, fatigue `f_k(t)`, and endogenous tension `u_k(t)` (simultaneous regime diversity `RegDiv = 0.423` vs `0.000` global, inside a single branch-free 32-thread GPU warp).
2. **Zero manual tension initialization:** `u_k` begins at `0.0` and emerges strictly from sensory surprise and internal co-active predictive discrepancy between connected assemblies.
3. **Experience-developed modulation gains `Theta[4]`:** `[2.60, 2.00, 2.20, 2.20] → [2.60, 2.04, 2.40, 2.20]` when silence discovers coherent bridges (zero external reward).
4. **Genuine structural development (beyond visiting):** measures brand-new plastic coupling bridges `C_kj > 0` formed during pure silence where `C_init[k,j] == 0.0`, gated by intrinsic prototype overlap (`<proto_k, proto_j> > 0.12`, zero future info or external labels).

## Verified Evidence (`docs/campaign07_evidence/wave11_hetero_adaptive_i60.json`, `RTX 5060 Ti` `sm_120`)

| Law | `RegDiv` | `NewBridges` | `BridgePrec` | `UniqVis` | `MaxU_End` | `Theta_end` |
|---|---:|---:|---:|---:|---:|---|
| `GLOBAL_FIXED_I59` | `0.000` | `0` | `0.00` | `32/32` | `1.000` | `[2.60, 2.00, 2.20, 2.20]` |
| `HETERO_NO_PLAST` | `0.414` | `0` | `0.00` | `12/32` | `1.000` | `[2.60, 2.00, 2.20, 2.20]` |
| `HETERO_SHAM_PLAST` | `0.417` | `30` | `0.27` | `12/32` | `1.000` | `[2.60, 2.00, 2.20, 2.20]` |
| **`HETERO_ADAPTIVE` (`I60`)** | **`0.423`** | **`18`** | **`1.00`** | `12/32` | `1.000` | **`[2.60, 2.04, 2.40, 2.20]`** |

- **`3.7×` higher bridge coherence** than `HETERO_SHAM_PLAST` (`1.00` vs `0.27`). Note honestly that `BridgePrec = 1.00` reflects the intrinsic `<proto_k, proto_j> > 0.12` admission gate.
- Sample brand-new bridges formed during pure silence (`C_init == 0.0`):
  - `seq=5` (*Old Arthur carried willow reeds to boathouse dock*) ↔ `seq=12` (*orange whisker and river mud by open shutter*, `sim=0.286`).
  - `seq=4` (*silver pocket compass on windowsill*) ↔ `seq=10` (*Hannah returned to windowsill*, `sim=0.238`).
- *Honest open boundary:* `MaxU_End = 1.000` indicates `u_endo_birth` currently outpaces `u_resolve`; balancing tension birth/resolution is required for long-run homeostatic quiet.
