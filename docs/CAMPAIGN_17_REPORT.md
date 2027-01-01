# SynapticContinuum — Campaign 17 Report
## *The Questioning Individual: Doubt Without Prediction Failure, Dual Epistemic Tension Fields (`Continuum-Q`), `CH-Life-01` Continuity, and 4.75-Hour `CH-Life-02`*

**Branch:** `feat/c17-questioning-individual` (branched cleanly from verified merged `main` commit `47b0d09`, PR #138)  
**Charter:** [Issue #139](https://github.com/olostan/SynapticContinuum/issues/139)  
**Investigators & Provenance:** Valentyn (Project Owner, Visionary & Research Collaborator); Principal Research Investigator (PI); Neon (Autonomous Scientific Co-Investigator & Research Architect, Antigravity / Gemini Neon).  
**Authorized Research Window & Actual Execution:** 8–12h active research window authorized (`2026-12-31 13:06 PST`); primary clean-room reference individual **`CH-Life-02`** ran continuously and uninterrupted for **`4.75 hours` (`17,100.7 s` wall-clock / `17,100.0 s` physical clock, `13:22 -> 18:07 PST`)**, squarely inside the 4.5–5.5h target.

**Hardware Fleet Used (Breadth-First Allocation, `rlease`-managed on `x299`):**
- **`x299` `gpu1` (RTX 5060 Ti 16 GiB `sm_120`, leased via `rlease`):** Uninterrupted 4.75-hour continuous reference lifetime of **`CH-Life-02`** (`K=1024, D=64, seed=170501`, `34.5–40.0°C`, `4.2–16.0 W`, `1.86 GiB` VRAM, `0` faults, `21` atomic `48 MiB` `"CH02"` checkpoints).
- **`x299` `gpu0` (RTX 3080 Ti 12 GiB `sm_86`, leased cooperatively via `rlease`, respecting concurrent `hearthmind` lease):** `cq_test_integrity` (`7/7 PASS`), Multi-Seed GPU Causal Showdowns (`Exp 1` & `Exp 2`, `n=16` + scale profile `K=128..2048`), Track 1 `CH-Life-01` 4-way Continuity Study + Archived Chart Audit, 4 live matched-prefix sibling forks of `CH-Life-02` (`m30`, `m90`, `m150`, `m210`, `final`), Compact Active-Chart Index Cure (`Exp 3` at `m90` & `final`), and separate-OS-process restoration parity check on `ch_life02_m150.ch02`.
- **`x299` CPU (`i9-10920X`):** Real cached `D=256` prose Rashomon & A-Optimal Leverage audits (Labs 3 & 5).
- **`m5` (Apple M5 Pro 18c `arm64`):** Track-A discriminating labs — Lab 1 (6-regime doubt without error: Principles A/B/C vs. `RESIDUAL_ONLY`), Lab 4 (`DETF` Dual LOO $R^2$ + Hybrid-RBF), Lab 6 (genuinely delayed temporal context vs. `OnlineRNN(BPTT)`), Lab 7 (natural attentional resonance & internal question transformation).
- **`lenobox` (Ryzen 5 PRO 12t):** Lab 2 (non-ladder cascading epistemic reopening) and Lab 8 (adversarial seductive analogies vs. transferable understanding).

**Governance & Scope Calibration:**
- `v4/`, `c13/`, `c15/`, `c16/`, archived `CH-Life-01` checkpoints, and all historical evidence remain **100% untouched**.
- All raw JSON/JSONL evidence is preserved in [`docs/campaign17_evidence/`](campaign17_evidence/); all **21** `CH-Life-02` + **2** `CH-Life-01-Trans` atomic `"CH02"` checkpoints are archived in `/mnt/work/v4_scratch/c17_archive/` with full SHA-256 hashes in [`ch_life02_checkpoint_manifest.json`](campaign17_evidence/ch_life02_checkpoint_manifest.json).
- **Data Provenance:** Used the 5 verified cached `D=256` `llama.cpp` prose streams (`CONJ`, `LIN`, `HSTA`, `HSTB`, `SHUF`; native `D=256` in Labs 3 & 5, fixed deterministic orthogonal `256 -> 64` projection in `CH-Life-02`). No cached vision embeddings were present on disk; no external/unauthorized models were run.
- **`Continuum-Q` (`c17/`) remains an experimental research milestone — NOT an accepted V5, with zero roadmap gate promotions and no self-merge to `main`.** No claim of subjective experience or consciousness is made.

---

## 1. Executive Summary & Theoretical Synthesis (`DETF` / `Continuum-Q`)

Campaign 17 directly tested the central challenge of [Issue #139](https://github.com/olostan/SynapticContinuum/issues/139): **can accumulated understanding itself create reasons to doubt previously acquired knowledge — even at zero prediction error?**

Falsifying our own C16-closeout variational residual proposal ($\mathcal{E}(\mathcal{T}) = \sum \|R_k\|^2 + \lambda \text{Cost}(\mathcal{T})$) in Lab 1 (`0/24` doubt at zero error, `24/24` `NoisyTV` FPs) and diagnosing naive cross-stream Rashomon anti-correlation on real `D=256` prose in Lab 3 (`r = -0.490` on `HSTB`) led to a cleaner, unified mathematical law — the **Dual Epistemic Tension Field (`DETF`)** built on **ONE Dual Woodbury kernel** (zero $D \times D$ chart matrices):

1. **Exact $O(n)$ Dual LOO $R^2$ (`r_loo = alpha_i / Kinv_ii`):** Computed for free from the same $n \times n$ ($n \le 48$) Dual Woodbury inverse. Simultaneously separates structured domains from irreducible noise (`NoisyTV`: `0/24` lab FP, `0/16` GPU FP; real prose `SHUF` `-0.115` vs. structured `+0.155..+0.481`) AND drives **heterogeneous local kernel selection** (`KERN_LINEAR` by default for exact cross-domain transfer; switches locally to `KERN_HYBRID_RBF` only when Dual LOO $R^2$ improves by `> 0.06`).
2. **Gauge-Invariant Cross-Domain Rashomon Invasion (Doubt Without Prediction Failure):** A peer operator $\tau_p$ acquired elsewhere invades memory $k$'s Rashomon rival set $\mathcal{R}_k$ iff:
   - *(a) Fit-Equivalence on $k$'s immutable raw anchors* (requires **zero prediction error** on $k$, while rejecting `4/4` out-of-domain seductive prose peers!),
   - *(b) Internal Retrospective Survival* against $k$'s contextual neighbor bridges (refuting seductive analogies in closed silence with zero external query!), and
   - *(c) Experientially-Reachable Counterfactual Disagreement* on parallel-transported states $q^* = c_k + (x_p - c_p)$ with positive Dual Posterior Predictive Variance $v_k(q^*) > 0.2$ (zero queries on unreachable nullspace dimensions!).
3. **One Tension Geometry $\implies$ Interests, Significance, Inquiry, Reliability & Reopening:** Unresolved Rashomon sets act natively as persistent interests, generate selective attentional resonance on unsolicited events (Lab 7 `AUROC = 1.0000`), track cross-context Beta transfer reliability $\rho_p = (c_p+1)/(c_p+r_p+2)$ to separate transferable laws from seductive analogies (Lab 8 `0.976` vs. `0.240` naive), and trigger **non-ladder Cascading Epistemic Reopening** when resolving memory $k_1$ exposes a newly grounded operator that invades a previously settled, zero-error memory $k_2$.

---

## 2. Track-A Discriminating Laboratories (`m5`, `lenobox`, `x299` CPU)

| Lab & Host | Scientific Question | Key Quantitative Finding | Consequence / Honest Scope |
|---|---|---|---|
| **Lab 1** (`m5`, `n=24`, [JSON](campaign17_evidence/c17_lab1_doubt_without_error.json)) | Doubt without prediction error: `RESIDUAL_ONLY` vs. Principles A, B, C across 6 regimes | `RESIDUAL_ONLY`: `0/24` R1 doubt, `24/24` NoisyTV FP. `PrinB`/`PrinC`: `24/24` Identifiable & NoisyTV FP. **`PrinA_Rashomon`**: R1 CF-MSE **`0.0045`** vs. `0.4354` Passive (**`96.8×`**) & `0.4078` RandReach, **`0/24`** R2/R3/R4 FP, **`24/24`** R5 internal retro refutation. | Falsified pure $\mathcal{E}(\mathcal{T})$; exposed R6 nonlinear gap (`5-MLP 0.4412` vs `Linear 0.4754`). |
| **Lab 2** (`lenobox`, `n=24`, [JSON](campaign17_evidence/c17_lab2_epistemic_reopening.json)) | Non-ladder Cascading Epistemic Reopening ($M_1 \to$ settled zero-error $M_2$) | $M_2$ reopened **`24/24`** vs **`0/24`** matched-prefix ablation; $M_2$ CF-MSE `0.4544 -> 0.1102`; earned quiet post-resolution `24/24`; Beta reliability `0.750` vs `0.125`. | Demonstrated non-ladder reopening of a zero-error memory. |
| **Lab 3** (`x299`, [JSON](campaign17_evidence/c17_lab3_real_prose_rashomon.json)) | Real `D=256` cached prose Rashomon audit (5 streams) | **Honest Negative:** Unfiltered cross-stream `RashDisQ` failed vs `RandQ(12)` (`r = -0.490` on `HSTB`), while Dual `PostVarQ(12)` beat `RandQ` on 4/5 streams. | Exposed why strict fit-equivalence + predictability gating are mandatory on real prose. |
| **Lab 4** (`m5`, `n=24`) | Exact Dual LOO $R^2$ gate + Hybrid Linear/RBF Dual kernel | Dual LOO $R^2$: Structured `+0.237` vs `NoisyTV -4.277` (**`0/24` FP**). `HybridLinRBF` beat both Pure Linear and 5-MLP on R6 (`0.4030` vs `0.4670`/`0.4412`). | Adopted locally adaptive Linear $\to$ Hybrid-RBF Dual kernel in `c17/core/`. |
| **Lab 5** (`x299`, [JSON](campaign17_evidence/c17_lab5_real_prose_detf.json)) | Real `D=256` prose `DETF` (strict Rashomon gate + greedy `PostVarQ` / A-Optimal Leverage) | Strict fit-equivalence rejected **`4/4` (`100%`)** out-of-domain seductive peers on all 5 streams; LOO $R^2$ separated structured (`+0.155..+0.481`) from `SHUF` (`-0.115`); greedy `PostVarQ` beat `RandQ` on **4/4** structured streams (`AOptLeverage` best on `HSTB`: `0.1816`). | Closed Lab 3's negative on real `D=256` prose. |
| **Lab 6** (`m5`, `n=24`, [JSON](campaign17_evidence/c17_lab6_delayed_temporal_context.json)) | Genuinely delayed temporal context (`k=1..8`, zero supplied `ctx_h_in`) | `OnlineRNN(BPTT)` edged traces at `k=1..4` (`1.000/0.997/0.802` vs `MultiTrace 0.981/0.895/0.758`), while **`MultiTrace(2,6,18)` beat both `SingleTrace` & `OnlineRNN` at `k=8` (`0.605` vs `0.540`/`0.519`)**. | Honest boundary vs. BPTT RNN; motivates multi-timescale traces. |
| **Lab 7** (`m5`, `n=24`, [JSON](campaign17_evidence/c17_lab7_resonance_and_transformation.json)) | Attentional resonance from tension tensor $U_k$ & internal question transformation | `RareEvent_AUROC = 1.0000` on 5% unsolicited decoupled events; zero-query capture cut CF-MSE **`0.4387 -> 0.0000`** (`TensionRatio = 0.0000` satiation); **`24/24`** internal question transformation (`cos = 0.904`). | Lab proof that one tension geometry yields resonance, satiation, and question transformation without external queries. |
| **Lab 8** (`lenobox`, `n=24`, [JSON](campaign17_evidence/c17_lab8_seductive_analogies.json)) | Adversarial seductive analogies (4 transferable vs. 12 seductive coincidences) | Late-life top-1 transferable selection: `Naive 0.240` $\to$ `BetaRel 0.955` $\to$ **`FullDETFGuard 0.976`** (`rho: 0.714 vs 0.256`). | Quantified separation of transferable understanding from seductive coincidences. |

---

## 3. Modular GPU-Native Architecture, Integrity & Multi-Seed GPU Showdowns (`gpu0`)

- **Modularity (`c17/core/`):** 7 focused files (`cq_types.hpp` 246L, `cq_math.cuh` 286L, `cq_index_kernels.cu` 130L, `cq_endo_kernels.cu` 324L, `cq_checkpoint.hpp` 337L, `cq_migration_ch01.hpp` 190L, `cq_runtime.hpp` 532L) with VRAM-resident state, GPU LSH bucketing + Compact Active-Chart Index, double-buffered device queues, 3-stage race-free GPU kernels (`k_cq_fit_local` $\to$ `k_cq_propose` $\to$ `k_cq_commit`), and one shared fail-closed `"CH02"` validator.
- **GPU Integrity (`cq_test_integrity` on `gpu0`):** **`7 PASS, 0 FAIL`** — verified tight-capacity `K=4` fail-closed `observe()`, monotonic clock + temporal `h_live` decay, zero-error GPU Rashomon invasion & resolution (`r2=1.00, tr=0.0004`), `NoisyTV` earned quiet + Adaptive-RBF switch, fail-closed `"CH02"` rejection of 1-byte corruption / `cfg.K` mismatch / dangling queue flag / `NaN`, **bit-exact separate-OS-process continuation parity at a pending-work boundary (`pre_qnext=2`, `h1 == h2 == h_parent == 13358092631128363338`)**, and verified `CH01 -> CH02` migration of `ch_life01_final.ch01`.
- **GPU Exp 1 ([c17_exp1_gpu_showdown.json](campaign17_evidence/c17_exp1_gpu_showdown.json), `n=16, D=64`):**
  - Confounded `M_conf1` CF-MSE: **`0.0046`** vs. **`0.4690` Passive (`102.0×`)** and **`0.4406` equal-budget `RandReachQ` (`95.8×`)**, **`16/16` TP**, **`0/16` Identifiable FP**, **`0/16` NoisyTV FP**.
  - Nonlinear Adaptive Hybrid-RBF: switched **`16/16`**, MSE **`1.0076 -> 0.7428` (`-26.3%`)**.
  - GPU Scale Profile (`K=128..2048`): flat **`0.013–0.014 ms/obs`** across 16× capacity; **`16.58–20.21 ms/endo_round`** at `K=512..2048`.
- **GPU Exp 2 ([c17_exp2_internal_and_reopening.json](campaign17_evidence/c17_exp2_internal_and_reopening.json), `n=16, D=64`):**
  - *Internal Retrospective Refutation (zero external query):* `16/16` seductive invasion without bridge $\to$ **`10/16` blocked internally in silence** with contextual bridge (*honest disclosure:* `6/16` missed because random-projection LSH placed the bridge outside the 7-bucket 1-bit Hamming neighborhood).
  - *Non-Ladder Cascading Epistemic Reopening (`M_conf1 -> M_conf2`):* Settled zero-error `M_conf2` reopened **`16/16`** vs. **`0/16`** matched-prefix ablation, cutting `M_conf2` CF-MSE **`0.5061 -> 0.0061` (`83.0×`)**.
  - *History-Dependent Intellectual Dispositions (identical present stimulus):* `Twin A` **`16/16` doubt (`tension=0.465`)** vs. `Twin B` **`0/16` (`tension=0.000`)**.

---

## 4. Track 1: `CH-Life-01` Developmental Continuity Study (`gpu0`)

Evidence: [`c17_continuity_ch_life01.json`](campaign17_evidence/c17_continuity_ch_life01.json) + `cq_audit_ch_life01`:
- **C1 (Zero-Step Behavioral Equivalence):** Exact **`0.000000`** MSE difference (`0.675107 == 0.675107`), preserving all `205` empirical + `5` twin charts, `109` organic generators (with `grounded=0/1` provenance), and all `3` waiting inquiries from `ch_life01_final.ch01`.
- **C2 (Closed-Silence Genesis — Honest Null & Empirical Diagnosis):** Immediately post-transition in closed silence (0 new obs), `CH-Life-01-Trans` produced **`RashomonOpens = 0`** (matching `Unmod`, `TargetedCtrl`, and `Fresh`). Auditing all `205` charts (`cq_audit_ch_life01`) revealed why: only **`11/205`** charts in archived `CH-Life-01` had `anc >= 12` (LOO $R^2 = 0.756\text{–}0.996$), and all `11` belonged to distinct, non-confounded C16 domains. Thus `0` Rashomon opens was **honest zero-false-positive quiet**, not a migration failure — while confirming that `CH-Life-01`'s legacy C16 history did not contain confounded zero-error peer pairs for `DETF` to exploit without fresh experience.

---

## 5. Track 2: 4.75-Hour Reference Individual `CH-Life-02` (`gpu1`) & Live Sibling Forks (`gpu0`)

Evidence: [`biography_ch_life02.jsonl`](campaign17_evidence/biography_ch_life02.jsonl) (`190` cycles, **`17,100.7 s` = `4.75 hours`** uninterrupted wall-clock life; **`phys_s = 17,100.0 s`** — exact monotonic clock, C16 double-clocking eliminated; `3,420` obs, `186` endo rounds, `finite = 1`, `cap_exh = 0`, `0` faults, `21` atomic `48 MiB` checkpoints):

| Age (`wall_s`) | `phys_s` | Obs | Rnds | Charts (`rbf`) | `p_conf1` | `p_conf2` | `p_ident` | `p_nonlin` | `p_conj` | `p_hsta` |
|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `0.0 m` (`0.2s`) | `0.0s` | `0` | `0` | `0 (0)` | `0.9336` | `1.0942` | `1.0909` | `0.8381` | `0.0157` | `0.0156` |
| `15.0 m` (`900.3s`) | `899.8s` | `180` | `7` | `12 (0)` | `0.0140` | `0.4454` | `1.1983` | `0.8869` | `0.0078` | `0.0045` |
| `30.0 m` (`1800.4s`) | `1799.9s` | `360` | `16` | `12 (2)` | `0.0076` | `0.4294` | `0.3056` | `1.2954` | `0.0077` | `0.0023` |
| `90.0 m` (`5400.7s`) | `5400.3s` | `1,080` | `56` | `12 (1)` | `0.0045` | `0.4401` | `0.0025` | `0.7177` | `0.0059` | `0.0010` |
| `150.0 m` (`9000.6s`) | `9000.2s` | `1,800` | `96` | `12 (1)` | `0.0050` | `0.4342` | `0.0015` | `0.7076` | `0.0059` | `0.0009` |
| `210.0 m` (`12600.5s`) | `12600.1s` | `2,520` | `136` | `12 (1)` | `0.0082` | `0.4350` | `0.0014` | `0.8105` | `0.0057` | `0.0011` |
| **`285.0 m` (`17100.7s`)** | **`17100.0s`** | **`3,420`** | **`186`** | **`12 (2)`** | **`0.0022`** | **`0.4354`** | **`0.0014`** | **`0.8040`** | **`0.0061`** | **`0.0010`** |

### 5.1 Major Live Discovery: The *Sparse-Slot Stride Blind Spot* & Controlled Fork Cure (`Exp 3`)
Observing live `CH-Life-02` (`K=1024, 12` active charts) revealed `rash_opens = 0` and flat `p_conf2 = 0.435` across its entire lifetime — a scale-dependent bug invisible in `K=64` labs! Because `k_cq_propose` strided `64` peer checks across `0..K-1` (`stride = 16` at `K=1024`), it scanned `63` empty slots and skipped `10/11` real peers. Preserving `CH-Life-02` untouched on `gpu1`, we tested the VRAM-resident **Compact Active-Chart Index Cure (`active_ids[0..num_active-1]`)** on matched-prefix forks of `ch_life02_m90.ch02` and `ch_life02_final.ch02` ([m90 JSON](campaign17_evidence/c17_exp3_compact_index_fork_m90.json), [final JSON](campaign17_evidence/c17_exp3_compact_index_fork_final.json)):
- **`SIB_UNMOD_STRIDED_K1024`:** `SilenceRash = 0`, `OwnRes = 0`, `M_conf2 = 0.4870 -> 0.4870`, `LateCF = 0.3739` (`res = 1`).
- **`SIB_COMPACT_ACTIVE_INDEX`:** **`SilenceRash = 2`, `OwnRes = 2`**, `M_conf2: 0.4870 -> 0.3782`, and **`LateCF = 0.0030` (`124.6×` better!, `res = 2`)**.

### 5.2 Longitudinal Live Matched-Prefix Sibling Forks & 2.50h Restoration Parity (`gpu0`)
Using the Compact Active-Chart Index on `m150`, `m210`, and `final` forks ([m30](campaign17_evidence/c17_live_fork_m30.json), [m90](campaign17_evidence/c17_live_fork_m90.json), [m150](campaign17_evidence/c17_live_fork_m150.json), [m210](campaign17_evidence/c17_live_fork_m210.json), [final](campaign17_evidence/c17_live_fork_final.json)):

| Archived `CH-Life-02` Ckpt | `SIB_FULL_DETF` (`CF_Conf` / `CF_NL` / `NoisyFP`) | `SIB_NO_RASHOMON` (`CF_Conf`) | `SIB_LINEAR_ONLY` (`CF_NL`) | `SIB_NO_SILENCE` (`CF_Conf`) |
|---|---|---|---|---|
| `m30` *(pre-cure strided)* | `0.3768` / `0.6265` / `0` | `0.4477` | `0.8229` | `0.9473` |
| `m90` *(pre-cure strided)* | `0.4693` / `0.7063` / `0` | `0.4749` | `0.9038` | `1.0848` |
| **`m150`** *(compact index)* | **`0.0032`** / `1.0261` / **`0`** | `0.5177` (**`161.8×`** worse) | `1.1558` | `1.1488` (**`359×`** worse) |
| **`m210`** *(compact index)* | **`0.0054`** / **`0.6830`** / **`0`** | `0.4435` (**`82.1×`** worse) | `0.8848` | `1.0089` (**`187×`** worse) |
| **`final` (4.75h)** *(compact)* | **`0.0086`** / **`0.6000`** / **`0`** | `0.4463` (**`51.9×`** worse) | `0.7826` | `1.0478` (**`122×`** worse) |

- **Real 2.50-Hour Separate-OS-Process Restoration Parity (`ch_life02_m150.ch02`, `gpu0`):** Two independent OS processes restoring `ch_life02_m150.ch02` produced identical FNV-1a64 hashes (`9611513759277718809 == 9611513759277718809`).

---

## 6. Candid Limitations, What Remains Lab-Only & Next Direction

1. **Live `CH-Life-02` vs. Fork Cure Separation:** Because we strictly preserved unmodified `CH-Life-02` on `gpu1`, live `CH-Life-02` itself experienced the Sparse-Slot Stride Blind Spot (`rash_opens = 0`); the full `K=1024` Rashomon awakening (`124.6×` / `51.9×–161.8×`) was demonstrated on controlled matched-prefix forks (`Exp 3`, `m150/m210/final`) and multi-seed GPU `Exp 1`/`Exp 2`.
2. **Lab-Only Results Not Yet Integrated Into Live GPU Runtime:** Natural attentional resonance (`Lab 7`, `AUROC = 1.0000`), internal composite question transformation (`Lab 7`, `24/24`), and multi-timescale temporal context traces (`Lab 6`, `k=8`) were verified in Track-A labs, not yet integrated into `c17/core/`.
3. **LSH Neighborhood Recall (`10/16` in `Exp 2` Part A):** Single-table 6-bit LSH missed `6/16` contextual bridges; multi-table LSH or compact active-chart distance screening is needed for `16/16` internal retrospective recall.
4. **Independent Campaign 18 Recommendation:** See [`docs/CAMPAIGN_18_ASSESSMENT.md`](CAMPAIGN_18_ASSESSMENT.md).

---

## 7. Reproducibility Commands & Checkpoint Manifest

- **Complete 23-Checkpoint SHA-256 Manifest:** [`docs/campaign17_evidence/ch_life02_checkpoint_manifest.json`](campaign17_evidence/ch_life02_checkpoint_manifest.json) (`21` `CH-Life-02` + `2` `CH-Life-01-Trans` atomic `"CH02"` files, `50,331,648` bytes each on `/mnt/work/v4_scratch/c17_archive/`).

```bash
# Build all Campaign 17 GPU binaries (sm_86 + sm_120)
make -f c17/Makefile all -j4
# Run GPU integrity suite (7/7 PASS) + multi-seed Exp 1 & Exp 2 under rlease
rlease acquire gpu0 && CUDA_VISIBLE_DEVICES=0 /tmp/c17_build/cq_test_integrity && rlease release gpu0
```
