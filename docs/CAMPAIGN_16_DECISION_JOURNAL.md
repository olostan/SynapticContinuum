# Campaign 16 — Scientific Decision Journal (*The Living Individual*)

**Branch:** `feat/c16-living-individual` (from verified merged `main` `92076d7bf40bca63083238ccabbfb8748dd2965e`)  
**Role:** Neon (Autonomous Scientific Co-Investigator & Research Architect)

---

### D001 — Unifying `CF²` and `Continuum-G` via Dual Woodbury Fiber Ridge (Lab 1, `x299`)
- **Decision:** Rather than unioning `CF²`'s rank-8 SLR SGD and `Continuum-G`'s $O(D^2)$ primal ridge, test **Dual Woodbury Fiber Ridge** ($n \le 48$ exact dual solve shrinking toward Regional Trunk prior) against strong nonlinear `OnlineMLP+Replay` on real `D=256` 5-era prose and `D=64` non-commutative $SO(3)$.
- **Evidence:** `DualReg` beat both `DualGlobal` and `OnlineMLP+Replay` on **5/5 real `D=256` prose eras** (`0.367/0.322/0.127/0.205/0.516`) + Era-1 retention (`0.3825`, `+0.0154` drift), and achieved `3.21×` gain on `D=64` $SO(3)$ dual composition with **zero $D \times D$ chart matrices**. Adopted as the unified operator law of `Continuum-H` (`c16/core/`).

### D002 — Discovery & Cure of the *Organic Estimation Leakage Paradox* (Lab 2, `m5`)
- **What Failed:** Under 100% organic noisy overcomplete accumulation (`|G|=40 > D=32`, `noise=0.06..0.20`), raw `Sparse-OMP` produced **`33/64 (51.6%)` null false positives** because angular estimation error in noisy organic generators leaked bimodal background residuals!
- **Mathematical Cure:** **Debiased Coefficient-Regressed Sparse-OMP** (regressing centered residuals on the active $s \le 4$ OMP coefficients via exact $s \times s$ least squares, plus `init_e >= 4%` guard) cut null false positives to **`0/64 (0.0%)`** while maintaining `14–16/16` true axis recovery (`|cos| = 0.88–0.97`). Adopted in `ch_math.cuh`.

### D003 — `__noinline__` Kernel Hygiene & Integrity Verification (`14/14 PASS`, `gpu0`)
- **Diagnosis:** Initial `nvcc` build stalled inlining large device helpers into `k_endo_propose`; adding `__noinline__` cleanly built both `sm_86` and `sm_120`. First `ch_test_integrity` run caught 3 test-harness bugs (`std::exit` before `ofstream` flush in `T3d`, `sgn=-1` on `t=0` in `T4d`, and `dx` norm exceeding `new_chart_dist2` in `T5`). Fixed all 3 $\implies$ **`14 PASS, 0 FAIL`** including separate-OS-process mid-cascade bit-exact `"CH01"` parity and 1-byte corruption rejection.

### D004 — Early Launch of Uninterrupted 4.50-Hour Reference Individual `CH-Life-01` (`gpu1`)
- **Decision:** Launch `CH-Life-01` (`K=1024, D=64, seed=160501, target=16200s`, atomic checkpoints every 15 min, 100% organic acquisition, zero harness injections) early at `04:12 PST` on `gpu1` (RTX 5060 Ti) under `rlease`, keeping `gpu0` and `m5` free for live sibling forks and parallel investigations.
- **Transparency Note:** Authorized cached vision embeddings were not present on disk (`x299`/`m5`); per Charter §4, we disclosed this honestly and used all 5 verified cached `D=256` real `llama.cpp` prose streams alongside controlled synthetic domains.

### D005 — Honest Falsification of Naive Anchor Retention & Nonlinear Phase Transition (Labs 3–4, `m5`)
- **Evidence:** Naive `Residual-Core (24+24)` failed (`1.00×` vs FIFO) on both Linear (`5.32` vs `5.34`) and RBF (`5.08` vs `5.09`) kernels because early rare points were overwritten in the recent ring before eviction-promotion. Preserved honestly; kept fail-closed non-destructive chart allocation in `Continuum-H`. Meanwhile, nonlinear cross-term testing (`gamma = 0.00..0.80`) mapped an exact phase transition: at `gamma = 0.80`, Debiased-OMP exposes the multiplicative cross-term `g_cross` itself (`15/16`, `|cos|=0.937`).

### D006 — Axis-Alignment Verification for $\mathcal{G}^{(1)} \to \mathcal{G}^{(2)}$ (`Exp 1`, `gpu0`)
- **Catch:** First `Exp 1` run reported `16/16` for both WITH and WITHOUT promotion because checking `twin_idx >= 0` counted spurious `v1` twins on `M2`! Tightening the check to `|cos(twin_axis, v2)| > 0.70` immediately revealed a clean **`16/16` WITH promotion vs. `0/16` WITHOUT promotion** causal dissociation on GPU.

### D007 — Live Diagnosis of `CH-Life-01` Cross-Domain Trunk Interference (Lab 5, `m5`)
- **Observation:** At `t = 30 min`, `CH-Life-01` showed `p_conj` fluctuation (`0.387 -> 0.832`) as `trunks` hit `P_MAX=16` across mixed prose + synthetic streams.
- **Decision:** Kept `CH-Life-01` unmodified per Charter §4, and isolated the root cause in Lab 5 (`m5`, `n=16`): domain-agnostic `GlobalPost` drifted `+0.0288`, whereas `SpatiallyGatedPost` eliminated cross-domain drift completely (`+0.0000`).

### D008 — Closing C15's Inquiry Control Caveat (`Exp 4`, `gpu0`)
- **Decision:** Implemented strict matched-information 1-bit truthful inquiry control (`NATIVE_TRUTHFUL` vs. `RANDOM_TRUTHFUL` on the **exact same truthful service** and 1-bit budget).
- **Evidence:** `NATIVE_TRUTHFUL` (`MSE = 0.05856`) outperformed `NO_INQUIRY` (`0.42648`, `7.28×`) and `RANDOM_TRUTHFUL` (`0.69433`, **`11.86×`**), with `16/16` learned source credibility separation (`src0=0.740 vs src1=0.080`).

### D009 — Observing 100% Organic Subspace Ossification in the Wild (`m30 -> m90 -> m150 -> m180 -> final`, `gpu0`)
- **Discovery:** Live matched-prefix sibling forks directly from `CH-Life-01`'s checkpoints showed `SIB_GLOBAL_SPAN` working at `m30` (`parentG=37`, `late_TP=1`) and then **ossifying completely (`late_TP=0`) from `m90` (`parentG=78`) through `final` (`parentG=109`, 100% organic!)**, while `SIB_FULL_CONTINUUM_H` remained `100%` perceptive (`late_TP=1, null_FP=0`) and retained `M_child` `9.3–9.65×` better than `SIB_NO_CTX_GATE`.

### D010 — Addressing Valentyn's Mid-Campaign Critique: Cross-Memory Coherent `GEN_HYP` (Lab 6 & `Exp 5`)
- **Trigger:** Valentyn challenged `CH-Life-01`'s `~0.11%` active compute fraction and flat 2-round endogenous cascades, asking what changes in developmental dynamics with age.
- **Discovery:** Requiring unconfirmed silence exceptions to explain `>= 20%` residual variance on `>= 1` independent peer memory (`GEN_HYP`, `grounded=0`) unlocked **age-dependent self-renewing silence cascades** in Lab 6 (`m5`, `n=16`): Infant `1.00` rnd $\to$ Youth `1.94` rnds $\to$ **Mature `3.62` rnds (`3.88/4` laws, `2.88` promos)** with **`0.00` false promos** on `NoisyTV` & `Uncorrelated Isolated` nulls, and bootstrapped `CH-Life-01`'s Birth checkpoint `0/4 -> 2/4` (`3` rnds, `0` null FP) in `Exp 5`.

### D011 — Clean 4.50-Hour Completion, 3.0-Hour Restoration Check & PI Closeout Calibrations
- **Outcome (`archive/c16-initial-tip-058b20c`):** `CH-Life-01` completed `16,200.27 s` (`4.50 h`, `8,727` obs, `166` endo rounds, `19.455 s` non-empty `step_endogenous` wall time incl. host/transfers, `16,164.50 s` sleep, `7` twin revisions, `p_mdeep1=0.04084`, `109` organic generators, `finite=1, cap_exh=0`, `0` faults). Two independent OS processes restoring `ch_life01_m180.ch01` produced identical FNV-1a64 hashes (`1488613819798539355`).
- **PI Closeout Pass (`PR #138` review `6577991887`):**
  1. Tagged exact executed initial tip immutably as `archive/c16-initial-tip-058b20c` (`058b20c`) before any post-review edit.
  2. Added full 19-checkpoint SHA-256 manifest (`docs/campaign16_evidence/ch_life01_checkpoint_manifest.json`) and CPU-only read-only Gram-Schmidt rank audit (`m30: 28/64`, `m90: 61/64` partial-rank loss, `m150/m180/final: 64/64` full-span collapse).
  3. Applied narrow correctness hardening (`k_endo_propose` deterministic staging init, fail-closed `observe()` on capacity exhaustion, fail-closed `load_checkpoint()` structural validation + full `all_finite`, checked `save_checkpoint()` in runner) verified on CPU (`ch_test_closeout_hardening` `4/4 PASS`, zero unauthorized GPU re-execution).
  4. Calibrated all claims in [`CAMPAIGN_16_REPORT.md`](CAMPAIGN_16_REPORT.md) (separating Lab 6 / host-runner Exp 5 from `CH-Life-01`'s flat 1–2-round ceiling; scoping Exp 2 standalone CPU pilot, Exp 4 direction-mismatched assimilation control, supplied `ctx_h_in`, host-authoritative `ch_medium.hpp`, and `GEN_DIFF` pair-support vs. fresh external confirmation).
  5. Authored independent Campaign 17 assessment in [`CAMPAIGN_17_ASSESSMENT.md`](CAMPAIGN_17_ASSESSMENT.md) without initiating C17 implementation or GPU work.
