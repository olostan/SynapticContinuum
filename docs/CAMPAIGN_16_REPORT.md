# SynapticContinuum — Campaign 16 Report (PI-Calibrated Closeout)
## *The Living Individual: 4.5-Hour Continuous Development, Organic Subspace Ossification, and Diagnostic Sibling Studies on `Continuum-H`*

**Branch:** `feat/c16-living-individual` (branched cleanly from verified merged `main` commit `92076d7bf40bca63083238ccabbfb8748dd2965e`, PR #136)  
**Immutable Archived Initial Execution Tip:** `archive/c16-initial-tip-058b20c` (`058b20c`) — exact source revision that executed `CH-Life-01` and all GPU experiments below. Narrow post-review correctness hardening commits (PI Point 6) sit *after* `archive/c16-initial-tip-058b20c` and are explicitly separated in §3 & §6 so historical evidence is never rewritten.  
**Charter:** [Issue #137](https://github.com/olostan/SynapticContinuum/issues/137)  
**Investigators & Provenance:** Valentyn (Project Owner, Visionary & Research Collaborator); Principal Research Investigator (PI); Neon (Autonomous Scientific Co-Investigator & Research Architect, Antigravity / Gemini Neon).  
**Authorized Research Window & Actual Execution:** 8–12h active research window authorized (`2026-12-31 03:52 PST`); primary living individual **`CH-Life-01`** ran continuously and uninterrupted for **`4.50 hours` (`16,200.27 s` actual wall-clock time, `04:12 -> 08:42 PST`)**, squarely within the Charter's 4–6 hour reference target.

**Hardware Fleet Used (Breadth-First Allocation):**
- **`x299` `gpu1` (NVIDIA RTX 5060 Ti 16 GiB `sm_120`, 32 MiB L2, leased via `rlease`):** Uninterrupted 4.50-hour continuous reference lifetime of **`CH-Life-01`** (`K=1024`, `D=64`, `seed=160501`, `32.5–34.3°C`, `4.3–14.2 W`, `3.19 GiB` VRAM, `0` faults).
- **`x299` `gpu0` (NVIDIA RTX 3080 Ti 12 GiB `sm_86`, leased cooperatively via `rlease`):** `ch_test_integrity` (`14/14 PASS`), Multi-Seed GPU Causal Suite (`Exp 1`, `n=16` + scale profile `K=128..2048`), Enduring Individuality (`Exp 3`, `n=16`), Inquiry Control (`Exp 4`, `n=16`), Host-Assisted Self-Renewal Probe on `CH-Life-01` checkpoints (`Exp 5`), 5 live matched-prefix mid-life sibling forks (`m30`, `m90`, `m150`, `m180`, `final`), and separate-OS-process restoration check on `ch_life01_m180.ch01`.
- **`x299` CPU (`i9-10920X`):** Lab 1 (Dual Woodbury Fiber Ridge vs. `OnlineMLP+Replay` on real cached `D=256` prose + `D=64` $SO(3)$), Standalone Native `D=256` Real Prose Pilot (`Exp 2`), and post-review CPU-only checkpoint rank & structural hardening verification.
- **`m5` (`mac.lan`, Apple M5 Pro 18c `arm64`):** Rapid Track-A mathematical falsification labs — Lab 2 (Organic Estimation Leakage Paradox & Debiased-OMP), Labs 3–4 (honest falsification of naive anchor retention + nonlinear cross-term phase transition), Lab 5 (cross-domain trunk interference diagnosis & cure), and Lab 6 (controlled constructed-chain self-renewing silence fixture).

**Governance & Scope Calibration:**
- `v4/`, `c13/`, `c15/`, C15 milestone tags, and all historical Campaign 01–15 evidence remain **100% untouched**.
- All raw JSON/JSONL evidence is preserved in [`docs/campaign16_evidence/`](campaign16_evidence/); **all 19** atomic 38 MiB `"CH01"` checkpoints (`birth`, `m15..m255`, `final`) are archived on authorized private fleet storage (`/mnt/work/v4_scratch/c16_archive/ch_life01/`) with full SHA-256 hashes recorded in [`ch_life01_checkpoint_manifest.json`](campaign16_evidence/ch_life01_checkpoint_manifest.json) and §8.
- **Data Provenance:** No cached vision embeddings were present on disk (`x299` or `m5`); per Charter §4, we disclosed this honestly rather than running unauthorized models, and used the 5 verified cached `D=256` `llama.cpp` prose streams (`CONJ`, `LIN`, `HSTA`, `HSTB`, `SHUF`, first 180 train transitions projected via a fixed deterministic orthogonal `256 -> 64` adapter in `CH-Life-01`, and full `D=256` in standalone pilot `Exp 2`).
- **`Continuum-H` (`c16/`) remains an experimental milestone — NOT an accepted V5, with zero roadmap gate promotions and no self-merge to `main`.** No claim of subjective experience, consciousness, or autonomous open-ended development is made.

---

## 1. Executive Summary & Architectural Calibration (`Continuum-H`)

Campaign 16 established SynapticContinuum's first uninterrupted **4.50-hour continuous living reference individual (`CH-Life-01`)** and used its real developmental trajectory to drive parallel falsification labs and matched-prefix sibling forks. **Scientifically, Campaign 16 is a landmark longitudinal study, not yet an autonomous-development breakthrough:** `CH-Life-01` organically accumulated `109` generators (`66 GEN_DIFF`, `39 GEN_SEQ`, `4 GEN_EXC`), retained selected childhood competencies over 4.5 hours, and resisted organic partial-to-full-rank subspace ossification on targeted sibling forks — **yet its independent endogenous cascade depth remained flat at 1–2 rounds per stimulus cycle from infancy to hour 4.5**, confirming that the primary individual remained primarily a stimulus-triggered finite-cascade processor.

Core mathematical principles investigated in `c16/`:
1. **Dual Woodbury Fiber Ridge + Regional Trunks:** Reduces exact local ridge over $n \le N_{\text{anc}} = 48$ anchors shrinking toward a Regional Trunk prior to an $n \times n$ (`48 × 48`) dual solve independent of dimension $D$, eliminating $O(D^2)$ chart matrices.
2. **Debiased Coefficient-Regressed Sparse-OMP (Curing the *Organic Estimation Leakage Paradox*):** Regressing centered residuals on active $s \le 4$ OMP coefficients (with `init_e >= 4%` guard) eliminated bimodal angular estimation leakage from noisy organically acquired generators (`33/64 -> 0/64` null FPs in Lab 2; `0/16` in GPU `Exp 1`).
3. **Host-Authoritative SoA + GPU Neighbor/Proposal Kernels (`c16/core/`):** *Architectural Calibration (PI Point 5):* `ch_medium.hpp` (`~1,013` lines at `058b20c`) is a **host-resident authoritative SoA** that invokes GPU kernels (`k_update_neighbors` $O(MKD)$ scan with top-16 selection; `k_endo_propose` Phase-1 proposals) with synchronous full H2D/D2H copies and host-side Phase-2 commit, plus host-side `extract_localized_diff_generators` ($O(E^2 D)$ worst-case edge-pair scan over $E \le M \cdot \text{deg}$ edges). It is **not** yet a fully GPU-resident field and should not be ported whole into Campaign 17 (see [`CAMPAIGN_17_ASSESSMENT.md`](CAMPAIGN_17_ASSESSMENT.md)).
4. **Learned Contextual Gate & Hardened `"CH01"` Checkpoints:** Online L2-regularized conditional gate $p_{\text{primary}}(h) = \sigma(\langle w_{\text{gate}}, h_{\text{live}} \rangle + \text{claim})$ with atomic `tmp -> fsync -> rename` `"CH01"` checkpoints (extended with full structural validation in the post-review hardening commit).

---

## 2. Track-A Mathematical Falsification Labs (`m5` & `x299` CPU)

| Lab & Host | Hypothesis Tested | Key Quantitative Finding | Scientific Scope & Consequence |
|---|---|---|---|
| **Lab 1** (`x299`, [lab1_woodbury_vs_nonlinear.cpp](file:///home/olostan/code/SynapticContinuum/c16/labs/lab1_woodbury_vs_nonlinear.cpp)) | Dual Woodbury + Regional Trunks vs. `OnlineMLP+Replay` on cached `D=256` prose & `D=64` $SO(3)$ | `DualReg` beat `DualGlobal` & `OnlineMLP+Replay` on 5/5 prose eras (`0.367/0.322/0.127/0.205/0.516` vs `0.452/0.513/0.357/0.401/0.629`) + Era-1 retention (`0.3825`); `D=64` $SO(3)$ dual composition `3.21×` better than local (`0.1685` vs `0.5408`). | Adopted Dual Woodbury Fiber Ridge in `c16/core/`. |
| **Lab 2** (`m5`, [lab2_organic_ossification_and_gate.cpp](file:///home/olostan/code/SynapticContinuum/c16/labs/lab2_organic_ossification_and_gate.cpp), `n=16`) | 100% organic noisy overcomplete `|G|=40 > D=32`, $\mathcal{G}^{(1)} \to \mathcal{G}^{(2)}$ promotion, & contextual gate | **Organic Estimation Leakage Paradox:** Raw `Sparse-OMP` hit **`33/64 (51.6%)` Null FP** (`noise=0.06..0.20`). **Debiased-OMP** cut Null FP to **`0/64 (0.0%)`** (`14–16/16` TP, `|cos|=0.88–0.97`). Promotion: `0/16 -> 12–16/16`. Gate: `8.12×` identifiable vs `1.00×` (`conf=0.050`) unidentifiable. | Replaced raw Sparse-OMP with Debiased-OMP in `ch_math.cuh`. |
| **Labs 3–4** (`m5`, [lab3_compression_and_nonlinearity.cpp](file:///home/olostan/code/SynapticContinuum/c16/labs/lab3_compression_and_nonlinearity.cpp), [lab4_rbf_residual_core.cpp](file:///home/olostan/code/SynapticContinuum/c16/labs/lab4_rbf_residual_core.cpp), `n=16`) | Anchor retention (300 obs into `N=48`) & nonlinear cross-term boundary | **Honest Falsification:** Naive `Residual-Core (24+24)` failed (`1.00×` vs FIFO on both Linear `5.32 vs 5.34` and RBF `5.08 vs 5.09`) because early rare points were overwritten in the recent ring before eviction-promotion. **Nonlinear Phase Transition:** At `cross_gamma=0.80`, Debiased-OMP exposes the multiplicative cross-term `g_cross` itself (`15/16`, `|cos|=0.937`). | Kept non-destructive chart allocation; documented linear-residual hierarchy. |
| **Lab 5** (`m5`, [lab5_cross_domain_trunks.cpp](file:///home/olostan/code/SynapticContinuum/c16/labs/lab5_cross_domain_trunks.cpp), `n=16`) | Diagnosing `CH-Life-01`'s live `p_conj` variance in mixed prose + synthetic worlds | Domain-agnostic `GlobalPost` drifted `+0.0288`; **`SpatiallyGatedPost`** achieved **`+0.0000` zero drift** (`NoTrunk 5.4×` worse). | Explained `CH-Life-01`'s live `p_conj` variance without modifying `CH-Life-01`. |
| **Lab 6** (`m5`, [lab6_self_renewing_silence.cpp](file:///home/olostan/code/SynapticContinuum/c16/labs/lab6_self_renewing_silence.cpp), `n=16`) | Controlled constructed-chain fixture for Cross-Memory Coherent `GEN_HYP` (`grounded=0`) | On a constructed 1/2/4-memory chain fixture, requiring `>=20%` residual variance on `>=1` peer memory scaled silence rounds `1.00 -> 1.94 -> 3.62` (`3.88/4` laws, `0.00` promos on `NoisyTV` & `Uncorr`). | *Scope Calibration (PI Point 1):* Controlled constructed-fixture result — **not** an integrated `Continuum-H` law or live `CH-Life-01` age curve. |

---

## 3. Integrity, Restoration Parity, Scale & Post-Review Hardening

- **Executed on `gpu0` at archived tip `058b20c` (`ch_test_integrity`):** **`14 PASS, 0 FAIL`** — verified tight-capacity `K=4`, 0-byte read-only observatory, mid-cascade separate-OS-process `"CH01"` FNV-1a64 hash equality, 1-byte checksum corruption rejection, localized `GEN_DIFF`, Debiased-OMP, `GEN_EXC` promotion, contextual gate differentiation after 600s decay, and GPU Dual Woodbury $SO(3)$ `GEN_SEQ`.
- **Real 3.0-Hour Checkpoint Continuation Check (`ch_life01_m180.ch01`, `gpu0` at `058b20c`):** Two independent OS processes restoring `ch_life01_m180.ch01` and running identical post-restart steps produced identical serialized-state FNV-1a64 hashes (`1488613819798539355`). *Scope Calibration (PI Point 5):* FNV-1a64 equality verifies matching serialized hashes between two restored continuations (not direct byte-by-byte comparison against an unbroken live twin).
- **Scale & Overhead Profile (`gpu0`, [c16_exp1_causal_and_scale.json](file:///home/olostan/code/SynapticContinuum/docs/campaign16_evidence/c16_exp1_causal_and_scale.json), `D=64`):** `K=128..2048` (`240` active charts): `0.006–0.043 ms/obs`, `3.89–12.35 ms` per endogenous round (`finite=1`). Fixed `MAX_NBR=16` storage does not eliminate $O(MKD)$ neighbor scanning or $O(E^2 D)$ worst-case edge-pair scanning at larger `M`.
- **Post-Review Narrow Correctness Hardening (after `archive/c16-initial-tip-058b20c`, CPU-verified, ZERO unauthorized GPU re-execution):**
  1. `ch_gpu_kernels.cu` (`k_endo_propose`): deterministically initializes `stg_ep_class/sbi/spr2/shift/gain` before the `n < 12` early return; `ch_medium.hpp` commits diagnostics only when `anc_count[k] >= 12`.
  2. `ch_medium.hpp` (`observe()`): truly fails closed when a warranted new chart cannot be allocated (no fallback mutating an incompatible nearest chart).
  3. `ch_medium.hpp` (`load_checkpoint()` & `stats_ro()`): validates `cfg.K == K`, role/trunk/twin/gen/neighbor index bounds, queue membership/flag consistency, and full float finiteness (`center`, `b_mean`, `alpha`, `gate_w`, `trunks`, `gens`).
  4. `ch_living_individual.cpp`: checks return status of every `save_checkpoint()` call and discloses failures explicitly.
  5. Verified on CPU via `ch_test_closeout_hardening` (`4/4 PASS`, validating archived `ch_life01_final.ch01` and rejecting mismatched `cfg.K` and checksum corruption) + `g++ -fsyntax-only`. GPU binaries were **not** re-executed post-hardening without new GPU authorization.

---

## 4. Core Multi-Seed GPU & Standalone Prose Experiments (`Exp 1–5`, Executed at `058b20c`)

### 4.1 Exp 1 — Organic Debiased-OMP, Axis-Aligned $\mathcal{G}^{(1)} \to \mathcal{G}^{(2)}$, & $SO(3)$ Dual Pilot (`gpu0`, `n=16`)
Evidence: [`c16_exp1_causal_and_scale.json`](campaign16_evidence/c16_exp1_causal_and_scale.json) (`noise=0.06`):
- `DebiasedOMP`: **`16/16` TP, `0/16` Null FP** vs. `RawOMP` (`16/16` TP, `2/16` Null FP).
- Axis-aligned $\mathcal{G}^{(1)} \to \mathcal{G}^{(2)}$ (`|cos(twin_axis, v2)| > 0.70`): **`16/16` WITH promotion** vs. **`0/16` WITHOUT promotion**.
- Non-commutative $SO(3)$ Dual Composition Pilot: discovered **`14/16` (`87.5%`)**, MSE `0.1345 -> 0.0813` vs. wrong order `0.1049`. *Calibration (PI Point 4):* In `k_endo_propose`, the local baseline sums only the first half of `alpha` fit to all `n` anchors (not an independent half-fit baseline), and `I50` in `observe()` evaluates forecast after the target-dependent trunk update and can route to another chart; treat composition gains as promising pilot evidence and `grounded` confirmation labels as heuristic until fixed.

### 4.2 Exp 2 — Standalone CPU Native `D=256` Real Prose Pilot (`x299`)
Evidence: [`c16_exp2_prose256_showdown.json`](campaign16_evidence/c16_exp2_prose256_showdown.json). *Calibration (PI Point 4):* `ch_prose256_showdown.cpp` is a **standalone CPU Dual-Woodbury/Trunk pilot** (lazy mutable solver, selected settings), **not** the full GPU `ContinuumH` runtime. On this 5-era real cached `D=256` prose pilot (`CONJ -> LIN -> HSTA -> HSTB -> SHUF`), the Dual/Trunk candidate led all 5 eras (`0.3670/0.3224/0.1273/0.2049/0.5165`) and Era-1 return (`0.3821`, `+0.0151` drift) over `GlobalLin256` (`0.4239..0.5789`, return `0.4403`), `OnlineMLP256+Replay` (`0.4411..0.6152`, return `0.4040`), and `Persistence` (`0.5869..0.8507`). Cold and warm 5-step return were equal (`0.3821`), though this does not remove the distinction between immediate Era-1 context and final post-Era-5 state.

### 4.3 Exp 3 — Enduring History Divergence After 600s Transient Wipe (`gpu0`, `n=16`)
Evidence: [`c16_exp3_individuality.json`](campaign16_evidence/c16_exp3_individuality.json). After divergent histories (`{g0, g1}` vs. `{g2, g3}`) and a `600s` passive rest + `h_live` wipe, History A exposed `v_exc` **`16/16` (`|cos|=0.980`)** vs. History B **`0/16` (`|cos|=0.068`)**. Neutral initial credibility `0.50` gave `0` logit weight on the first answer before any confirmation.

### 4.4 Exp 4 — Inquiry Assimilation & Source Credibility (`gpu0`, `n=16`)
Evidence: [`c16_exp4_matched_inquiry.json`](campaign16_evidence/c16_exp4_matched_inquiry.json).
- `NATIVE_TRUTHFUL` (`MSE = 0.05856`) outperformed `NO_INQUIRY` (`0.42648`, **`7.28×`**) and `RANDOM_TRUTHFUL` (`0.69433`, `11.86×`).
- *Calibration (PI Point 4):* In Arm 2, the truthful bit along a random direction is delivered to the unchanged native request and decoded as a branch sign without decoding the random query geometry; thus Arm 2 is a **direction-mismatched answer-assimilation control** rather than a fair random-question policy under common semantics. The clean primary contrast is `NATIVE_TRUTHFUL` vs. `NO_INQUIRY` (`7.28×`). Also disclose: prior `source_cred[0]` was initialized to `0.75` for Arms 1–3, and Arm 4 (source vigilance, `src0=0.740 vs src1=0.080`, `16/16` from `0.50/0.50`) directly re-created `inq[0]` when open inquiries were empty.

### 4.5 Exp 5 — Host-Assisted Self-Renewal Probe on Archived `CH-Life-01` Checkpoints (`gpu0`)
Evidence: [`c16_exp5_age_and_self_renewal.json`](campaign16_evidence/c16_exp5_age_and_self_renewal.json). *Calibration (PI Point 1):* `ch_exp5_age_and_self_renewal.cpp` feeds four specially designed fresh chain memories before silence and implements cross-memory promotion **in the host experimental runner** (tracking the 4 chart IDs, scanning peers, inserting `GEN_EXC grounded=0`, and enqueueing peers). It is a valuable exploratory mechanism test — **not** a native `GEN_HYP` law integrated into `Continuum-H`, nor evidence of increasing endogenous depth with age on `CH-Life-01`'s untouched history: at `Birth (|G|=0)` host-assisted promotion reached `3 rnds / 2/4 laws` (vs. baseline `1 rnd / 0/4`), while at `Child (m30)` and `Adult (m150)` baseline already detected `3/4` laws in `1` round and host-assisted promotion reached `2 rnds / 3/4 laws` (`0` null FPs at all 3 ages).

---

## 5. Primary 4.50-Hour Continuous Reference Individual: `CH-Life-01` (`gpu1`, `K=1024`, `seed=160501`)

Evidence: [`biography_ch_life01.jsonl`](campaign16_evidence/biography_ch_life01.jsonl) (`130` read-only snapshots across `111` cycles, **`16,200.27 s` = `4.50 hours`** uninterrupted wall-clock life; `phys_s = 32,318.40 s` due to consequential harness double-clocking documented in §6; `19.455 s` elapsed duration of non-empty `step_endogenous()` including host work/H2D/D2H transfers; `16,164.50 s` accumulated 0.25s silence sleep; `finite = 1`, `cap_exh = 0`, `3` waiting inquiries at end):

| Age (`wall_s`) | Obs | Endo Rnds | `active_endo_s` (`ms/rnd`) | Charts (`tw`, `rev`) | Organic `|G|` (`df/sq/ex`, `g_conf*`) | `EntZS` | `mChildId` | `mChildUnid` (`conf†`) | `mDeep1` | `SO3_ba` |
|---:|---:|---:|---:|---|---|---:|---:|---|---:|---:|
| `0.0 m` (`0.0s`) | `0` | `0` | `0.000 s (0.0)` | `0 (0, 0)` | `0 (0/0/0, 0)` | `4.1753` | `0.4225` | `0.4225 (1.00)` | `0.4225` | `0.0813` |
| `1.0 m` (`60.1s`) | `115` | `2` | `0.023 s (11.5)` | `10 (2, 0)` | `3 (2/1/0, 2)` | `0.0097` | `0.4255` | `0.4252 (0.00)` | `0.5446` | `0.4363` |
| `6.5 m` (`390.7s`) | `613` | `10` | `0.345 s (34.5)` | `36 (3, 3)` | `18 (8/7/3, 11)` | `0.0097` | `0.0864` | `0.4234 (0.00)` | `0.1251` | `0.0813` |
| `30.0 m` (`1800.6s`) | `1,631` | `30` | `1.237 s (41.2)` | `78 (5, 5)` | `37 (24/9/4, 29)` | `0.0097` | `0.0450` | `0.4238 (0.00)` | `0.0419` | `0.0781` |
| `90.0 m` (`5401.1s`) | `4,035` | `78` | `5.161 s (66.2)` | `174 (5, 6)` | `78 (57/17/4, 62)` | `0.0097` | `0.0444` | `0.4235 (0.00)` | `0.0413` | `0.0879` |
| `150.0 m` (`9001.6s`) | `5,839` | `112` | `10.300 s (92.0)` | `210 (5, 6)` | `94 (66/24/4, 71)` | `0.0097` | `0.0445` | `0.4237 (0.00)` | `0.0418` | `0.0968` |
| `180.0 m` (`10801.8s`) | `6,571` | `126` | `12.653 s (100.4)` | `210 (5, 6)` | `99 (66/29/4, 71)` | `0.0097` | `0.0445` | `0.4235 (0.00)` | `0.0414` | `0.1007` |
| **`270.0 m` (`16200.27s`)** | **`8,727`** | **`166`** | **`19.455 s (117.2)`** | **`210 (5, 7)`** | **`109 (66/39/4, 71)`** | **`0.0097`** | **`0.0435`** | **`0.4238 (0.00)`** | **`0.04084`** | **`0.1262`** |

*\*`g_conf = 71` counts `GEN_DIFF` (`66`, grounded via same-history pair support, NOT fresh external confirmation) + `GEN_EXC` (`4`) + `GEN_SEQ` (`1` heuristic). †`mChildUnid conf = 0.00` evaluates the probe at `h = 0`, where zero logit gives `p = 0.50` by construction (conditional gate given supplied `ctx_h_in`, not general uncertainty calibration).*

### 5.1 Retrospective Subspace Rank Audit & Longitudinal Live Sibling Forks (`m30 -> final`)
CPU-only read-only Gram-Schmidt rank audit of the archived `"CH01"` checkpoints (zero GPU, zero mutation) paired with the 5 live matched-prefix forks ([m30](campaign16_evidence/c16_live_fork_m30.json), [m90](campaign16_evidence/c16_live_fork_m90.json), [m150](campaign16_evidence/c16_live_fork_m150.json), [m180](campaign16_evidence/c16_live_fork_m180.json), [final](campaign16_evidence/c16_live_fork_final.json)):

| Archived Checkpoint (`|G|`) | `diff+exc` | **GS Rank `/ 64`** | Residual Subspace | `SIB_FULL` (`TP*/FP`, `mChild`) | `SIB_GLOBAL_SPAN` (`TP*`) | `SIB_NO_CTX_GATE` (`mChild`) | `SIB_NO_SILENCE` (`TP*`) |
|---|---:|---:|---:|---|---|---|---|
| `m30` (`37`) | `28` | **`28 / 64`** | `56.2%` | `1 / 0`, `0.0451` | `1` *(sub-rank)* | `0.4237` (`9.4×` worse) | `0` |
| **`m90` (`78`)** | `61` | **`61 / 64`** *(partial!)* | `4.7%` | `1 / 0`, `0.0446` | **`0`** *(partial-rank loss!)* | `0.4238` (`9.5×` worse) | `0` |
| **`m150` (`94`)** | `70` | **`64 / 64`** *(full!)* | `0.0%` | `1 / 0`, `0.0458` | **`0`** *(full-span collapse!)* | `0.4250` (`9.3×` worse) | `0` |
| **`m180` (`99`)** | `70` | **`64 / 64`** *(full!)* | `0.0%` | `1 / 0`, `0.0449` | **`0`** *(full-span collapse!)* | `0.4241` (`9.4×` worse) | `0` |
| **`final` (`109`)** | `70` | **`64 / 64`** *(full!)* | `0.0%` | **`1 / 0`**, **`0.0440`** | **`0`** *(full-span collapse!)* | **`0.4244` (`9.65×` worse)** | **`0`** |

*\*Scope Calibration (PI Point 3):* `TP` checks nearby retrospective twin spawn on one targeted late-life probe (`M_late`) plus one null (`M_null`) per fork of a single lineage (not direct exception-axis cosine alignment or general full-distribution perceptiveness). Notice how the retrospective rank audit sharpens the finding: loss of detection on `SIB_GLOBAL_SPAN` already occurs at **partial rank `61/64`** (`4.7%` residual subspace, below `buried_var_thresh = 0.08`) at `m90`, and reaches **exact full-rank `64/64` (`0.0%` residual subspace)** from `m150` through `final`.

---

## 6. Candid Limitations, Consequential Caveats & Architectural Boundaries

1. **Flat 1–2-Round Endogenous Ceiling (Primary Negative Result):** `CH-Life-01` executed `166` endogenous rounds across `111` cycles (`19.455 s` non-empty `step_endogenous` wall time including host/transfers out of `16,200.27 s`, `16,164.50 s` sleep). Its *perceptual/interpretive* repertoire grew organically (`|G|: 0 -> 109`), but its *independent silence cascade depth* did not grow with age.
2. **Consequential Runner & Context Caveats (PI Point 2):**
   - *Double-clocking (`phys_s = 32,318.4 s` vs `wall_s = 16,200.27 s`):* `observe_physical_time` ran both inside silence ticks and at top-of-cycle, accelerating provisional claim decay by `~2×`.
   - *Fixed-branch inquiry service:* `answer_inquiry` returned a fixed `+1` branch sign rather than the upcoming cycle's `-1` sign, inverting `CH-Life-01`'s learned credibility (`src1=0.74 > src0=0.24`).
   - *Supplied contextual cue:* `living_world.hpp` explicitly supplied branch-correlated `ctx_h_in` overwritten into `h_live`, and the probe evaluated noiseless `±ctx` and `h=0` for unidentifiable context. This demonstrates acquisition of a **conditional gate given an informative sensory cue**, not autonomously learned delayed temporal context or general uncertainty calibration.
   - *Bounded storage vs. `cap_exh = 0`:* `cap_exh = 0` reflects unused chart slots (`210/1024`), NOT unsaturated capacity overall — `trunks` saturated at `P_MAX = 16` by `cycle_8`, `gens` is capped at `128`, `anc_x/y` rotates a `48`-slot ring, and `inq` is bounded at `24`.
3. **Inquiry Lifecycle & Late-Life Drift:** Curvature inquiries without twins are not resolved by `observe()`, answered requests are not tallied separately in `open/wait/res/ref`, and an older request can survive twin axis revision with mismatched semantics. On `CH-Life-01`, `p_conj` fluctuated (`0.36–0.97`, cross-domain trunk interference diagnosed in Lab 5) and `p_so3_ba` drifted late-life (`0.071 -> 0.126`).
4. **Architecture Limit (`ch_medium.hpp` ~1,013 lines):** Host-authoritative SoA with full synchronous H2D/D2H transfers and $O(MKD)$ / $O(E^2D)$ scans — must be replaced by a genuinely modular, GPU-resident architecture in Campaign 17 (see [`CAMPAIGN_17_ASSESSMENT.md`](CAMPAIGN_17_ASSESSMENT.md)).

---

## 7. Independent Scientific Assessment for Campaign 17

See our full independent assessment in **[`docs/CAMPAIGN_17_ASSESSMENT.md`](CAMPAIGN_17_ASSESSMENT.md)**, examining: (1) whether to continue `CH-Life-01` via a controlled architectural transition paired with unmodified and fresh-birth siblings (and how to distinguish genuine developmental continuity from knowledge transfer), (2) a candidate **unified predictive-residual coherence law** from which cross-memory hypotheses, relevance, doubt, and higher-order relations emerge without specialized ladders, (3) strongest counterarguments, and (4) a clean `<300`-line/module GPU-resident blueprint.

---

## 8. Reproducibility Commands & Complete 19-Checkpoint Manifest

- **Complete 19-Checkpoint Private-Fleet Manifest (all 39,425,640 bytes each, `/mnt/work/v4_scratch/c16_archive/ch_life01/`):** Machine-readable manifest committed at [`docs/campaign16_evidence/ch_life01_checkpoint_manifest.json`](campaign16_evidence/ch_life01_checkpoint_manifest.json):
  - `ch_life01_birth.ch01`: `13f6b88832bb3ea15e16ce9ef9fd693648d5e3999ef6171031f6aa53c7f931c1`
  - `ch_life01_m15.ch01`: `98c0a90f9508fc8f18da04cc58c67ef10d20d9b7b478a84db08f067c989a0e9a`
  - `ch_life01_m30.ch01`: `e967eea230af4e8021ba3249eeac0fd4ea3c85e1bc3badeef4685fe04f440478`
  - `ch_life01_m45.ch01`: `7c345f79ecb64676367e861cb7aef236ed06f550286520c4b8e00d6a1de9fe50`
  - `ch_life01_m60.ch01`: `30fb7ca7bb7670f1bca2572340fc7f332141a3bc2aa66d996c90596152f1944f`
  - `ch_life01_m75.ch01`: `8a032ebb8d137857ea7e87a338519f78ff97061d1e784c4f7420f6aefdd36362`
  - `ch_life01_m90.ch01`: `3d1fb598d86506ef4ac49c858c5bd4f6ed8a9e33971031f64746d5ffa310cff64`
  - `ch_life01_m105.ch01`: `b1c178d528ed81f809c407a6e7d097ff3c2a640cfd8033ee69d4c948ce72a6c8`
  - `ch_life01_m120.ch01`: `0c91cd67fb1e49ae011af0a2256d42efafc7c0ecdbcb6a052b9fecc329ef8518`
  - `ch_life01_m135.ch01`: `a0919a4424804672f05b819c7d5762ed3be68c3016fd06de4766bdc35384a8eb`
  - `ch_life01_m150.ch01`: `49c8a20e4d755557bb0d5fe53f006c17095bf95fd02fa076688cfe4ea2498fcf`
  - `ch_life01_m165.ch01`: `9a95039b99d23f5be57196e501bf5215b28348ef79061827fb85875c8fab9f84`
  - `ch_life01_m180.ch01`: `30c8556b75b321788e5f58d7011b86993785fd1e0eae0fb3b22ed4af6ed0525e`
  - `ch_life01_m195.ch01`: `922ee0c2c4c337d708ce6ce8df1595fdea5d3d925a93281542f6be2715cdda0b`
  - `ch_life01_m210.ch01`: `b21e4a792bf61d9213c8d35ac1ff4b64c0a007c2ecd46ccf05c1624020c86898`
  - `ch_life01_m225.ch01`: `d1f2bd3be06fb6e66c78e837096da960e0077dd6c0438eaa20792e2cb3f8cdd5`
  - `ch_life01_m240.ch01`: `27b13cc5c7ebede66e4129d9649a3579c2ae1817e7281a913398cf6093115c4d`
  - `ch_life01_m255.ch01`: `12b56ed007f1f792eb53a1f541573334da5f8376662cfe1827e346308c9f6333`
  - `ch_life01_final.ch01`: `3f709ef357853247f2eaa13b954db592af6ba766c591353b6ca43824b0299070`
- **Cached Real `D=256` Prose Corpora:** `/mnt/work/v4_scratch/campaign09/real_prose_worlds/` (`conj/lin/shuf`) & `/mnt/work/v4_scratch/campaign10/real_prose_inquiry/` (`hist_a/hist_b`).

```bash
# Reproduce CPU-only closeout hardening check (zero GPU)
make -f c16/Makefile /tmp/c16_build/ch_test_closeout_hardening && /tmp/c16_build/ch_test_closeout_hardening
# Exact archived experimental revision for GPU runs: git checkout archive/c16-initial-tip-058b20c
make -f c16/Makefile all -j4
```
