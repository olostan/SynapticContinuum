# SynapticContinuum — V5 Foundational Falsification Report (`Exp B1–B6`)

**Status:** Exploratory Falsification Evidence (`reproduced` / `refuted` as labeled below; NOT a V5 implementation charter).  
**Branch:** `feat/v4-c12-self-renewing` (preserving V4 `feat/v4-dev-campaign-12` at `e581632` and `main` untouched).  
**Date:** 2026-12-29  
**Purpose:** Rigorously challenge every core mathematical and computational claim in [`V5_UNIFIED_ALGEBRAIC_ARCHITECTURE_PROPOSAL.md`](V5_UNIFIED_ALGEBRAIC_ARCHITECTURE_PROPOSAL.md) — specifically testing trace orthogonalization (§2.2), spectral/population/temporal stability (§2.1/§2.4), fixed-rank SLR depth loss (§2.1), complete-runtime CUDA scaling (§4), and closed-world developmental viability scaling (§3).

---

## Executive Summary of Falsification Verdicts

| Claim Challenged | Experiment & Host | Verdict | Concrete Quantitative Finding | Architectural Consequence |
|---|---|---|---|---|
| **§2.2 Decaying trace orthogonalization ($C_\perp$) prevents re-exploration drag without limit cycles** | **`Exp B1`** (M5 Pro, `K=48, T_closed=4000, n=16`) | **`REFUTED`** | `TRACE_ORTH_ONLY` suffered **`74%` slow limit-cycle revisits**, worse `E1%=91%`, fewer late discoveries (`E5-8=0.2` vs `0.6` baseline), earlier stagnation (`lastT=918` vs `1193`), and **`100%` suppression of contradiction (`-U`)**. | **Abandon** symmetric decaying trace orthogonalization as a developmental engine. |
| **§2.1/§2.4 Non-strict $\sigma_{\max}(U) \le 1.00$ ensures temporal ISS and coupled population stability** | **`Exp B2`** (M5 Pro, `T=2000`, `K=256`) | **`REFUTED`** | At $\rho = 1.00$: temporal recurrence blew up linearly (`max||h|| = 2,000`), and 3-way coupled population with `25%` anchors sustained undamped traveling waves (`vel = 2.490`). At strict $\rho < 1$: exact $1/(1-\rho)$ ISS bound (`100/20/6.67/3.33`) and `vel = 0.000` for $\rho \le 0.90$. | Strict spectral contraction **$\sigma_{\max}(U) \le \rho < 1$** is a mandatory V5 stability invariant. |
| **§2.1 Fixed-rank SLR (`r=8`) preserves deep recursive composition (`depth 1..5`) at `D=64`** | **`Exp B3`** (M5 Pro, `D=64, n=12`) | **`REFUTED`** | On 5 composed skew rank-8 rotations: `SLR_r8` accumulated **`84.95%` relFrobErr** (`SLR_r16`: `79.62%`); `BLOCK_8x8` got `0.0000` on block-aligned but failed (`45%->83%`) on skew. **`DIST_SLR_CHAIN_r8`** (uncollapsed local factor chain) cut error nearly in half (`44.66%`, `0.0000` with fixed $s=1$). | Do **not** collapse deep compositions into one fixed-rank SLR matrix; keep deep compositions **distributed across local SLR chains**, collapsing only overlapping subspaces. |
| **§4 `Exp A14` heuristic SLR kernel predicts full runtime cost & VRAM** | **`Exp B4`** (`gpu0` RTX 3080 Ti, `K=4k..65k, D=64,256`) | **`CALIBRATED`** | Complete runtime (`U+T+staging+nbrs+exact 16×16 Gram+2-phase commit`, `fin=true` on ALL buffers, **`inact_err=0`**): `D=64, K=65,536, 5%` active = **`530.3 MB` fp32, `749.83 us/wave` (`1,334 waves/s`)**; `D=256, K=65,536, 5%` = **`2,104.7 MB` fp32, `3,079.92 us/wave` (`325 waves/s`)** (`6.7–7.2×` slower than A14 heuristic kernel). | Hardware capacity remains strong (`325–1,334` full waves/s at `K=65,536`), but all scaling tables must use B4's calibrated complete-runtime numbers. |
| **Global softmax sensory competition scales with $K$; richness & small-world topology extend viability** | **`Exp B5`** (M5 Pro, `T_closed=3000, n=12`) | **`PARTIAL` (Scaling trap found!)** | Global softmax diluted gradients by $1/K$: `K=16` (`wD=5.3, dist=35.7, lastT=2265`) collapsed at `K=128` (`wD=1.0, dist=1.5, lastT=34`!). Richness `1->3->6` lifted `dist` (`11.3->14.0->39.6`), late discoveries (`0.2->0.2->4.0`, `20×`), and `lastT` (`539->626->2370`). `SMALL_WORLD_DEG6` beat `RING_DEG4` (`lastT: 372->626`, `+68%`). | **Even sensory competition MUST be strictly local / sparse top-$m$** ($O(1)$-invariant in $K$); use bounded small-world neighborhoods (`deg=6..8`). |
| **Unblocking enduring-basis wiring alone breaks the Epoch-1 saturation ceiling** | **`Exp B6`** (M5 Pro, `K=48, deg=6, T_closed=4000, n=16`) | **`PARTIAL` / `HONEST LIMIT`** | `UNBLOCKED_ENDO_BASIS` raised `max_depth` (`3.31` vs `2.94` locked) and `deg=6` nearly doubled `dist` (`18.2->33.2`), **yet still exhausted earlier (`E1%=90%, lastT=1187`) than `NO_CONSOL_BASE` (`E1%=80%, E5-8=2.6, lastT=2197`)** — and consolidated `A^2` (`eD=1.0`) on `FLAT_SINGLE`. | Undirected pairwise multiplication $U_i U_j$ is a random walk in a semigroup; sustained closed-world development requires **structural tension / relational objectives** (intertwiners, factorizations, commutators, counterfactual disambiguation), not undirected products. |

---

## Detailed Evidence & Artifacts

1. **`Exp B1` — Trace Orthogonalization vs. Endogenous Basis Consolidation:**  
   Code: [exp_b1_trace_vs_basis_consolidation_m5.cpp](file:///home/olostan/code/SynapticContinuum/research/algebraic_medium/exp_b1_trace_vs_basis_consolidation_m5.cpp) | Evidence: [exp_b1_trace_vs_basis_consolidation_m5.json](file:///home/olostan/code/SynapticContinuum/research/algebraic_medium/exp_b1_trace_vs_basis_consolidation_m5.json).
   - `NON_ABELIAN_RICH`:
     - `TRACE_ORTH_ONLY`: `dist=17.2, E1%=91%, E5-8=0.2, revisit=74%, lastT=918, O3MSE=0.3776, contra_accept=0.0`.
     - `ENDO_BASIS_CONSOL`: `eD=12.9, dist=17.7, E1%=93%, E5-8=0.3, revisit=67%, lastT=808, O3MSE=0.4027`.
     - `COMBINED_ASYM_TRACE`: `eD=12.9, dist=17.6, E1%=93%, E5-8=0.2, revisit=67%, lastT=721, O3MSE=0.4064`.
     - `A13_MEMORYLESS_BASE`: `dist=18.2, E1%=87%, E5-8=0.6, revisit=74%, lastT=1193, O3MSE=0.3752`.
   - `NOISY_TV_NULL`: `0.000` FP across all 4 arms.

2. **`Exp B2` — Temporal ISS & Coupled Population Stability:**  
   Code: [exp_b2_stability_and_iss_m5.cpp](file:///home/olostan/code/SynapticContinuum/research/algebraic_medium/exp_b2_stability_and_iss_m5.cpp) | Evidence: [exp_b2_stability_and_iss_m5.json](file:///home/olostan/code/SynapticContinuum/research/algebraic_medium/exp_b2_stability_and_iss_m5.json).
   - Temporal ISS (`T=2000`, resonant unit input): `rho=1.02 -> 7.93e18`, `rho=1.00 -> 2000.0` (**unbounded!**), `rho=0.99 -> 100.0`, `rho=0.95 -> 20.0`, `rho=0.85 -> 6.67`, `rho=0.70 -> 3.33` (exact match to $1/(1-\rho)$).
   - Coupled 3-way population (`K=256`, `25%` anchors): `rho=1.00 -> vel=2.490` (**undamped wave!**), `rho <= 0.90 -> vel=0.000` (exact passive convergence).

3. **`Exp B3` — Recursive Depth Information Loss (`D=64`, Depth `1..5`):**  
   Code: [exp_b3_slr_vs_block_vs_distributed_m5.cpp](file:///home/olostan/code/SynapticContinuum/research/algebraic_medium/exp_b3_slr_vs_block_vs_distributed_m5.cpp) | Evidence: [exp_b3_slr_vs_block_vs_distributed_m5.json](file:///home/olostan/code/SynapticContinuum/research/algebraic_medium/exp_b3_slr_vs_block_vs_distributed_m5.json).
   - `DISJOINT_SKEW_64D` relative Frobenius error across depths `1..5`:
     - `SLR_r4`: `[0.2281, 0.5057, 0.6660, 0.7716, 0.8427]`
     - `SLR_r8`: `[0.1170, 0.3764, 0.6103, 0.7589, 0.8495]`
     - `SLR_r16`: `[0.1083, 0.2773, 0.4845, 0.6821, 0.7962]`
     - `BLOCK_8x8`: `[0.4505, 0.6051, 0.7024, 0.7729, 0.8260]` (`0.0000` on `BLOCK_ALIGNED_64D`)
     - `DIST_SLR_CHAIN_r8`: `[0.1170, 0.2138, 0.2992, 0.3785, 0.4466]` (`0.0000` when scalar $s=1$ is preserved rather than trace-averaged!)

4. **`Exp B4` — Calibrated Complete-Runtime Exact SLR CUDA Benchmark (`gpu0` RTX 3080 Ti):**  
   Code: [exp_b4_exact_slr_complete_cuda_gpu0.cu](file:///home/olostan/code/SynapticContinuum/research/algebraic_medium/exp_b4_exact_slr_complete_cuda_gpu0.cu) | Evidence: [exp_b4_exact_slr_complete_cuda_gpu0.json](file:///home/olostan/code/SynapticContinuum/research/algebraic_medium/exp_b4_exact_slr_complete_cuda_gpu0.json).
   - `D=64, r=8, 5%` active: `K=4,096` (`33.1 MB`, `77.56 us`, `12,894 waves/s`); `K=16,384` (`132.6 MB`, `192.72 us`, `5,189 waves/s`); `K=65,536` (`530.3 MB`, **`749.83 us`, `1,334 waves/s`**).
   - `D=256, r=8, 5%` active: `K=4,096` (`131.5 MB`, `250.55 us`, `3,991 waves/s`); `K=16,384` (`526.2 MB`, `857.88 us`, `1,166 waves/s`); `K=65,536` (`2,104.7 MB`, **`3,079.92 us`, `325 waves/s`**).
   - Every single run verified **`all_buffers_finite = true`** across `(s, L, R)` and **`inactive_bit_corrupted = 0`**.

5. **`Exp B5` & `Exp B6` — Developmental Viability Scaling & Unblocked Basis Wiring:**  
   Code: [exp_b5_viability_scaling_m5.cpp](file:///home/olostan/code/SynapticContinuum/research/algebraic_medium/exp_b5_viability_scaling_m5.cpp) ([JSON](file:///home/olostan/code/SynapticContinuum/research/algebraic_medium/exp_b5_viability_scaling_m5.json)), [exp_b6_unblocked_basis_wiring_m5.cpp](file:///home/olostan/code/SynapticContinuum/research/algebraic_medium/exp_b6_unblocked_basis_wiring_m5.cpp) ([JSON](file:///home/olostan/code/SynapticContinuum/research/algebraic_medium/exp_b6_unblocked_basis_wiring_m5.json)).

---

## What Changed in Our Understanding of What V5 Should Be

These six falsifications sharply narrow and strengthen the path to V5:
1. **Do NOT use symmetric decaying trace orthogonalization ($C_\perp$) to drive exploration** — it creates slow limit cycles and suppresses contradiction (`B1`).
2. **Enforce strict spectral contraction $\sigma_{\max}(U) \le \rho < 1$** for both temporal ISS and coupled population stability (`B2`).
3. **Use distributed local SLR chains rather than single-unit fixed-rank collapse** for deep compositional structure (`B3`), with complete-runtime GPU budgets calibrated to `B4` (`~325–1,334` full waves/s at `K=65,536`).
4. **Replace global softmax sensory competition with strictly local / sparse top-$m$ competition** (`B5`) and use bounded small-world local neighborhoods (`deg=6..8`).
5. **The core remaining scientific question for V5 (`B6`):** Sustained closed-world developmental viability cannot come from undirected pairwise multiplication $U_i U_j$. The next foundational wave should test **structurally directed local algebraic tensions** — specifically **intertwiner/conjugacy discovery** ($C U_a \approx U_b C$), **factorization/compression of complex observed operators into simpler local chains**, and **equivalence-class counterfactual disambiguation** (`A5`) — to determine whether *structured relational discovery* generates recurring waves of genuine functional capability after prolonged silence.
