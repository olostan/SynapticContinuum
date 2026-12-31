# Pre-Campaign-15 Foundational Investigation: Compositional Fibered Fields (`P1`, `P2`, `P3`)

**Branch:** `research/pre-c15-compositional-fibered-field` (branched cleanly from `main` `0069bfe`, completely separate from Campaign 14 PR #133 and `v4/`)  
**Status:** Exploratory Track-A foundational investigation (`partial` / `proposed` / `negative` findings preserved intact; **NOT** an accepted V5 architecture and **NOT** a Campaign 15 start).  
**Investigators:** Valentyn (Project Owner & Research Collaborator), Principal Research Investigator (PI), Neon (Autonomous Scientific Co-Investigator & Research Architect, Antigravity / Gemini Neon).  
**Compute Used:** Bounded ~90-minute authorized pre-Campaign-15 CPU exploration on `m5` (Apple M5 Pro, `arm64`) and `x299` CPU (zero GPU leases acquired; zero paid/external resources).

---

## 1. Scientific Motivation & Evolution of the Investigation

Campaign 14 (`Continuum-F v3`) demonstrated persistent streaming competence without catastrophic forgetting, silence-assisted post-return transfer, and selective retrospective splits, yet exposed a deeper architectural limitation: **`Continuum-F v3` remains predominantly reactive**. Experience initiates finite endogenous cascades, those cascades exhaust their eligible work, and the medium settles even when unresolved epistemic doubt remains.

This investigation tested whether the **representational limitation** (single-winner isolated experiential charts) and the **endogenous-development limitation** (exhaustion of self-renewing developmental opportunities) are two faces of the same underlying mathematical constraint. Below is the chronological evolution of the investigation, preserving **every negative result and pivot honestly**:

1. **Naive Sparse Coalition Failure (`src/p2_compositional_showdown.cpp`):** Replacing single-winner `SW_CF` with naive additive sparse coalitions (`ADD_SC`, `COMP_SEQ`) over uncentered raw coordinates **failed** — losing to `SW_CF` on unseen 6-pair combinations in both additive (`0.00819`/`0.00803` vs `0.00763`) and multiplicative (`0.00938`/`0.00930` vs `0.00889`) regimes, because raw $x$ mixed global baseline offset with per-factor displacement.
2. **Coalition-Centered Deviation (`src/p2_compositional_showdown_v2.cpp` & `src/p2_v3.cpp`):** Centering each active coalition's deviation (`x - c_coalition`) yielded a modest edge over `SW_CF` and `Persistence` at small shift scale (`v2`: `0.00703` vs `0.00763` `SW_CF` / `0.00750` `Persistence`), **but broke down at larger factor displacement (`v3`)** where `ADD_SC` (`0.01699`) and `COMP_SEQ` (`0.01656`) barely matched `Persistence` (`0.01688`) and spawned all `32/32` slots.
3. **Signed Affine-Barycentric Composition in Silence (`src/p2_silence_factorization.cpp`):** Allowing signed barycentric combinations $\sum_k \alpha_k c_k$ ($\sum_k \alpha_k = 1$, $\alpha_k \in \mathbb{R}$, e.g. $\hat{T}_{A+B} = T_{A+0} + T_{0+B} - T_{0+0}$) during silence delivered **`6.45×` lower zero-shot MSE** than `SW_CF` on unseen additive factor pairs (`0.00297` vs `0.01912`, `Persistence=0.00755`) and **`6.13×`** on multiplicative pairs (`0.00375` vs `0.02298`, `Persistence=0.00879`), with **zero factor labels** — at a real retention trade-off on early pairs (`0.00166` vs `0.00051` `SW_CF`).
4. **Sample Fragmentation on Real `D=256` Prose Embeddings (`src/p2_real_prose_d256.cpp`):** Testing directly on real cached `llama.cpp` `D=256` prose embeddings (`N=240`, Train `0..179`, Test `180..239`) exposed a decisive negative result: partitioning `N=180` high-dimensional samples across `M=16` local charts (`~11` samples/chart) caused severe **sample fragmentation**, making both `SW_CF` (`0.2928` / `0.2481`) and `GATED_AFF` (`0.3035` / `0.2350`) **worse** than a single global linear model `GlobLin` (`0.2647` / `0.1715`)!
5. **Shared-Trunk + Local Residual Representation (`src/p2_hier_prose.cpp`):** Resolving sample fragmentation by separating a shared statistical trunk from sparse local residual charts (`HierTrunk+Res`) beat `TrunkOnly` on `REAL_CONJ_PROSE` (`0.2598` vs `0.2638`, `delta = -0.0040`) while remaining conservatively near-neutral/slightly worse on `REAL_LIN_PROSE` (`+0.0022`) and `REAL_SHUF_PROSE` (`+0.0048`). This motivates investigating **dynamically acquired regional hierarchies** rather than either isolated flat charts or a single globally privileged trunk.
6. **Multi-Stage Compositional Silence (`src/p1_autonomous_comp_silence.cpp`):** In a constructed Depth-3 compositional world (`D, E, F`) with 3-fold validation and Bonferroni threshold control (`n=16`), acquiring a compositional operator unlocked previously invisible higher-stage operators in silence (`48/48` resolved, `16/16` exact `1->2->3`, MSE `0.1573 -> 0.0136`), while remaining quiet (`0/48`, `mean_rnds = 1.00`) on `NOISY_TV`, `FLAT`, and `INCOMPAT_NONLINEAR` nulls. *(Calibrated in [`MATHEMATICAL_NOTES_AND_CALIBRATIONS.md`](MATHEMATICAL_NOTES_AND_CALIBRATIONS.md): this is recursive discovery in a constructed compositional world, not proof of open-ended development.)*
7. **4-Way Holonomy Disambiguation (`src/p3_holonomy_4way.cpp`):** Tested whether held-out CV diagnostics (`sameX_rat`, `S_bi`, `parR2`) could distinguish `FLAT_NOISY`, `NONLINEAR_DET`, `LATENT_SHEET`, and `PATH_HYSTERESIS` (`n=16` seeds/condition). Result: strong separation of `LATENT_SHEET` (`15/16`) and `PATH_HYSTERESIS` (`13/16`) from `FLAT_NOISY` (`16/16`), **but a clear negative failure on `NONLINEAR_DET` (`0/16` detected — all `16/16` misclassified as `FLAT_NOISY`)** because the local linear residual test lacked a nonlinear smoothness/curvature comparator!

---

## 2. Preserved Source Files & Exact Reproducible Commands

All source files are preserved verbatim from `m5:/tmp/` and `x299:/tmp/pre_c15_labs/` in [`src/`](src/):

| File | Host Originally Run | Exact Compile & Run Command | Purpose |
|---|---|---|---|
| [`src/p1_autonomous_comp_silence.cpp`](src/p1_autonomous_comp_silence.cpp) | `m5` (`arm64`) | `clang++ -O3 -std=c++17 src/p1_autonomous_comp_silence.cpp -o /tmp/p1 && /tmp/p1` | Probe P1: Depth-3 compositional silence + 3-fold Bonferroni control |
| [`src/p2_compositional_showdown.cpp`](src/p2_compositional_showdown.cpp) | `m5` (`arm64`) | `clang++ -O3 -std=c++17 src/p2_compositional_showdown.cpp -o /tmp/p2_v1 && /tmp/p2_v1` | Probe P2 v1: Naive sparse coalition (negative result) |
| [`src/p2_compositional_showdown_v2.cpp`](src/p2_compositional_showdown_v2.cpp) | `m5` (`arm64`) | `clang++ -O3 -std=c++17 src/p2_compositional_showdown_v2.cpp -o /tmp/p2_v2 && /tmp/p2_v2` | Probe P2 v2: Coalition-centered deviation (small-shift gain) |
| [`src/p2_v3.cpp`](src/p2_v3.cpp) | `m5` (`arm64`) | `clang++ -O3 -std=c++17 src/p2_v3.cpp -o /tmp/p2_v3 && /tmp/p2_v3` | Probe P2 v3: Larger-shift breakdown of `ADD_SC`/`COMP_SEQ` (negative) |
| [`src/p2_silence_factorization.cpp`](src/p2_silence_factorization.cpp) | `m5` (`arm64`) | `clang++ -O3 -std=c++17 src/p2_silence_factorization.cpp -o /tmp/p2_sf && /tmp/p2_sf` | Probe P2: Signed affine-barycentric silence factorization (`6.13×–6.45×`) |
| [`src/p2_real_prose_d256.cpp`](src/p2_real_prose_d256.cpp) | `x299` (`x86_64`) | `g++ -O3 -std=c++17 src/p2_real_prose_d256.cpp -o /tmp/p2_prose && /tmp/p2_prose` | Real `D=256` prose embeddings: `M=1` vs `M=16` sample fragmentation (negative) |
| [`src/p2_hier_prose.cpp`](src/p2_hier_prose.cpp) | `x299` (`x86_64`) | `g++ -O3 -std=c++17 src/p2_hier_prose.cpp -o /tmp/p2_hier && /tmp/p2_hier` | Real `D=256` prose embeddings: Shared-trunk + local residual charts |
| [`src/p3_holonomy_4way.cpp`](src/p3_holonomy_4way.cpp) | `m5` (`arm64`) | `clang++ -O3 -std=c++17 src/p3_holonomy_4way.cpp -o /tmp/p3 && /tmp/p3` | Probe P3: 4-way holonomy disambiguation (with `NONLINEAR_DET` negative) |

*(Seeds are deterministic and hardcoded inside each `.cpp` file.)*

---

## 3. Verbatim Raw Results (Positive & Negative)

### 3.1 Probe P1 — Autonomous Compositional Silence (`src/p1_autonomous_comp_silence.cpp`)
```text
=== Pre-C15 Probe P1: Autonomous Compositional Silence + 3-Fold Bonferroni Control (n=16) ===
  Nested Depth-3 (D,E,F)     | resolved=48/48 | exact_1->2->3=16/16 | mean_rnds=4.00 | MSE 0.1573 -> 0.0136
  NOISY_TV Null              | resolved= 0/48 | exact_1->2->3= 0/16 | mean_rnds=1.00 | MSE 0.2490 -> 0.2490
  FLAT Null                  | resolved= 0/48 | exact_1->2->3= 0/16 | mean_rnds=1.00 | MSE 0.0009 -> 0.0009
  INCOMPAT_NONLINEAR Null    | resolved= 0/48 | exact_1->2->3= 0/16 | mean_rnds=1.00 | MSE 0.0940 -> 0.0940
```

### 3.2 Probe P2 v1 — Naive Sparse Coalition Failure (`src/p2_compositional_showdown.cpp`)
```text
=== Regime 2A: Additive Overlapping Multi-Factor (n=8 seeds, ZERO factor labels, sealed prospective MSE) ===
  Unseen Compositional 6-Pair MSE: SW_CF=0.00763 | ADD_SC=0.00819 | COMP_SEQ=0.00803 | GRU=0.00814
  Early-Pair (E0,S0) Retention:    SW_CF=0.00417 | ADD_SC=0.00437 | COMP_SEQ=0.00410 | GRU=0.00470
  Active Charts/Factors Used:      SW_CF=32.0  | ADD_SC= 9.4  | COMP_SEQ= 9.4  (true factors=8, train pairs=10)

=== Regime 2B: Multiplicative / Compositional Context-Modulated (n=8 seeds, ZERO factor labels, sealed prospective MSE) ===
  Unseen Compositional 6-Pair MSE: SW_CF=0.00889 | ADD_SC=0.00938 | COMP_SEQ=0.00930 | GRU=0.00932
  Early-Pair (E0,S0) Retention:    SW_CF=0.00497 | ADD_SC=0.00518 | COMP_SEQ=0.00486 | GRU=0.00548
  Active Charts/Factors Used:      SW_CF=32.0  | ADD_SC= 9.4  | COMP_SEQ= 9.4  (true factors=8, train pairs=10)
```

### 3.3 Probe P2 v2 — Coalition-Centered Deviation (`src/p2_compositional_showdown_v2.cpp`)
```text
  [Persistence y_hat=x Unseen MSE = 0.00750]
=== Regime 2A: Additive Overlapping Multi-Factor (n=8 seeds, ZERO factor labels, sealed prospective MSE) ===
  Unseen Compositional 6-Pair MSE: SW_CF=0.00763 | ADD_SC=0.00719 | COMP_SEQ=0.00703 | GRU=0.00814
  Early-Pair (E0,S0) Retention:    SW_CF=0.00417 | ADD_SC=0.00395 | COMP_SEQ=0.00368 | GRU=0.00470
  Active Charts/Factors Used:      SW_CF=32.0  | ADD_SC= 9.4  | COMP_SEQ= 9.4  (true factors=8, train pairs=10)

  [Persistence y_hat=x Unseen MSE = 0.00852]
=== Regime 2B: Multiplicative / Compositional Context-Modulated (n=8 seeds, ZERO factor labels, sealed prospective MSE) ===
  Unseen Compositional 6-Pair MSE: SW_CF=0.00889 | ADD_SC=0.00824 | COMP_SEQ=0.00815 | GRU=0.00932
  Early-Pair (E0,S0) Retention:    SW_CF=0.00497 | ADD_SC=0.00473 | COMP_SEQ=0.00441 | GRU=0.00548
  Active Charts/Factors Used:      SW_CF=32.0  | ADD_SC= 9.4  | COMP_SEQ= 9.4  (true factors=8, train pairs=10)
```

### 3.4 Probe P2 v3 — Larger-Shift Breakdown (`src/p2_v3.cpp`)
```text
  [Persistence y_hat=x Unseen MSE = 0.01688]
=== Regime 2A: Additive Overlapping Multi-Factor (n=8 seeds, ZERO factor labels, sealed prospective MSE) ===
  Unseen Compositional 6-Pair MSE: SW_CF=0.01680 | ADD_SC=0.01699 | COMP_SEQ=0.01656 | GRU=0.01751
  Early-Pair (E0,S0) Retention:    SW_CF=0.00906 | ADD_SC=0.00940 | COMP_SEQ=0.00877 | GRU=0.00990
  Active Charts/Factors Used:      SW_CF=32.0  | ADD_SC=32.0  | COMP_SEQ=32.0  (true factors=8, train pairs=10)

  [Persistence y_hat=x Unseen MSE = 0.01901]
=== Regime 2B: Multiplicative / Compositional Context-Modulated (n=8 seeds, ZERO factor labels, sealed prospective MSE) ===
  Unseen Compositional 6-Pair MSE: SW_CF=0.01882 | ADD_SC=0.01923 | COMP_SEQ=0.01909 | GRU=0.01967
  Early-Pair (E0,S0) Retention:    SW_CF=0.01049 | ADD_SC=0.01101 | COMP_SEQ=0.01030 | GRU=0.01123
  Active Charts/Factors Used:      SW_CF=32.0  | ADD_SC=32.0  | COMP_SEQ=32.0  (true factors=8, train pairs=10)
```

### 3.5 Probe P2 — Signed Affine-Barycentric Silence Factorization (`src/p2_silence_factorization.cpp`)
```text
=== Regime 2A: Additive Overlapping Multi-Factor (n=8 seeds, ZERO factor labels, 6 strictly held-out unseen combinations!) ===
  Unseen 6-Pair ZERO-SHOT MSE: Persistence=0.00755 | SW_CF=0.01912 | AFFINE_COMP=0.00297 (6.45x vs SW_CF!)
  Early-Pair (E0,S0) Retention: SW_CF=0.00051 | AFFINE_COMP=0.00166

=== Regime 2B: Multiplicative / Compositional Context-Modulated (n=8 seeds, ZERO factor labels, 6 strictly held-out unseen combinations!) ===
  Unseen 6-Pair ZERO-SHOT MSE: Persistence=0.00879 | SW_CF=0.02298 | AFFINE_COMP=0.00375 (6.13x vs SW_CF!)
  Early-Pair (E0,S0) Retention: SW_CF=0.00061 | AFFINE_COMP=0.00210
```

### 3.6 Real Cached `D=256` Prose Embeddings — Sample Fragmentation (`src/p2_real_prose_d256.cpp`)
```text
=== Pre-C15 Real Cached D=256 Prose Embeddings (Held-Out Prospective L2^2 Error, Train 0..179 / Test 180..239) ===
  REAL_CONJ_PROSE    (N=240, D=256, M= 1) | Pers=0.6332 | GlobLin=0.2647 | SW_CF=0.2614 | GATED_AFF=0.2614 (comp=0/60)
  REAL_LIN_PROSE     (N=240, D=256, M= 1) | Pers=0.7111 | GlobLin=0.1715 | SW_CF=0.1712 | GATED_AFF=0.1712 (comp=0/60)
  REAL_SHUF_PROSE    (N=240, D=256, M= 1) | Pers=0.8507 | GlobLin=0.4121 | SW_CF=0.4188 | GATED_AFF=0.4188 (comp=0/60)

=== Pre-C15 Real Cached D=256 Prose Embeddings (Held-Out Prospective L2^2 Error, Train 0..179 / Test 180..239) ===
  REAL_CONJ_PROSE    (N=240, D=256, M=16) | Pers=0.6332 | GlobLin=0.2647 | SW_CF=0.2928 | GATED_AFF=0.3035 (comp=41/60)
  REAL_LIN_PROSE     (N=240, D=256, M=16) | Pers=0.7111 | GlobLin=0.1715 | SW_CF=0.2481 | GATED_AFF=0.2350 (comp=41/60)
  REAL_SHUF_PROSE    (N=240, D=256, M=16) | Pers=0.8507 | GlobLin=0.4121 | SW_CF=0.4147 | GATED_AFF=0.4080 (comp=41/60)
```

### 3.7 Real Cached `D=256` Prose Embeddings — Shared-Trunk + Local Residual (`src/p2_hier_prose.cpp`)
```text
=== Hierarchical Shared-Trunk + Local Residual Charts on Real D=256 Prose (Held-Out 180..239) ===
  REAL_CONJ_PROSE    | TrunkOnly=0.2638 | HierTrunk+Res=0.2598 (delta=-0.0040, res_charts=16)
  REAL_LIN_PROSE     | TrunkOnly=0.1706 | HierTrunk+Res=0.1727 (delta=+0.0022, res_charts=16)
  REAL_SHUF_PROSE    | TrunkOnly=0.4112 | HierTrunk+Res=0.4160 (delta=+0.0048, res_charts=16)
```

### 3.8 Probe P3 — 4-Way Holonomy Disambiguation (`src/p3_holonomy_4way.cpp`)
```text
=== Pre-C15 Probe P3: 4-Way Holonomy Disambiguation (n=16 seeds/cond, held-out CV) ===
  True=FLAT_NOISY       -> Pred[Flat=16 NL= 0 Sheet= 0 Hyst= 0] | sameX_rat=0.76 S_bi=  2.1 parR2=0.03
  True=NONLINEAR_DET    -> Pred[Flat=16 NL= 0 Sheet= 0 Hyst= 0] | sameX_rat=0.69 S_bi=  2.4 parR2=0.05
  True=LATENT_SHEET     -> Pred[Flat= 1 NL= 0 Sheet=15 Hyst= 0] | sameX_rat=1.26 S_bi= 13.3 parR2=0.91
  True=PATH_HYSTERESIS  -> Pred[Flat= 1 NL= 2 Sheet= 0 Hyst=13] | sameX_rat=0.78 S_bi=  2.4 parR2=0.07
```

---

## 4. Data Provenance & Unavailable Artifacts

- **Cached Real `D=256` Prose Embeddings (Private Fleet Storage on `x299`):** Not committed to git. Stored at `/mnt/work/v4_scratch/campaign09/real_prose_worlds/` (generated during Campaign 09 from local `llama.cpp` prose embeddings; 240 transitions × 256 float32 = 245,768 bytes per file):
  - `conj_prev.bin`: `176e63c3421f6441d5bafb7f80ce3aa8487976e3e3b25f4e3521a9717d3e3153`
  - `conj_curr.bin`: `fdd89e30cd86b6d43301ff837bd63b9da5056dab93a43154016d8b165722e88f`
  - `lin_prev.bin`:  `176e63c3421f6441d5bafb7f80ce3aa8487976e3e3b25f4e3521a9717d3e3153`
  - `lin_curr.bin`:  `129993d465126c47cd5e750cc942e65cb1f7df441fdff4ebbe514331b9cfa1f9`
  - `shuf_prev.bin`: `176e63c3421f6441d5bafb7f80ce3aa8487976e3e3b25f4e3521a9717d3e3153`
  - `shuf_curr.bin`: `a7566a0ff660dbfb019cd8ae0a579064dc16bb209cf51e256f1ba0f80f9b0140`
- **Unavailable Artifacts (Honest Disclosure):** Transient compiled binaries in `/tmp/` on `m5` and `x299` were not archived; all source files are preserved intact in `src/` and deterministic. No JSON telemetry files were emitted by these rapid Track-A prototypes; the verbatim stdout outputs above are the complete recorded experimental evidence.

---

## 5. Companion Documents

- [`MATHEMATICAL_NOTES_AND_CALIBRATIONS.md`](MATHEMATICAL_NOTES_AND_CALIBRATIONS.md) — Mathematical derivations, all five PI critical calibrations with explicit counterexamples, and independent criticism of `Continuum-F²`.
- [`CAMPAIGN_15_HANDOFF.md`](CAMPAIGN_15_HANDOFF.md) — Foundational architectural recommendation for **Campaign 15 — The Origin of Curiosity**, including dynamically acquired regional hierarchies vs. a single globally privileged trunk.
