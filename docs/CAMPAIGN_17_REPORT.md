# SynapticContinuum — Campaign 17 Report (PI-Calibrated Closeout)
## *The Questioning Individual: Doubt Without Prediction Failure, Dual Epistemic Tension Fields (`Continuum-Q`), `CH-Life-01` Transition Audit, and 4.75-Hour `CH-Life-02`*

**Branch:** `feat/c17-questioning-individual` (branched cleanly from verified merged `main` commit `47b0d09`, PR #138)  
**Immutable Archived Initial Execution Tip:** `archive/c17-initial-tip-18ead22` (`18ead22`) — exact source revision that executed `CH-Life-02` and all GPU experiments below. Post-review bounded correctness hardening commits (PI Points 3 & 4) sit *after* `archive/c17-initial-tip-18ead22` and are explicitly separated in §3 & §6 so historical evidence is never rewritten.  
**Charter:** [Issue #139](https://github.com/olostan/SynapticContinuum/issues/139)  
**Investigators & Provenance:** Valentyn (Project Owner, Visionary & Research Collaborator); Principal Research Investigator (PI); Neon (Autonomous Scientific Co-Investigator & Research Architect, Antigravity / Gemini Neon).  
**Authorized Research Window & Actual Execution:** 8–12h active research window authorized (`2026-12-31 13:06 PST`); primary clean-room reference individual **`CH-Life-02`** ran continuously and uninterrupted for **`4.75 hours` (`17,100.7 s` wall-clock / `17,100.0 s` physical clock, `13:22 -> 18:07 PST`)**.

**Hardware Fleet Used (Breadth-First Allocation, `rlease`-managed on `x299`):**
- **`x299` `gpu1` (RTX 5060 Ti 16 GiB `sm_120`, leased via `rlease`):** Uninterrupted 4.75-hour continuous reference lifetime of **`CH-Life-02`** (`K=1024, D=64, seed=170501`, `34.5–40.0°C`, `4.2–16.0 W`, `1.86 GiB` VRAM, `0` faults, `21` atomic `48 MiB` `"CH02"` checkpoints).
- **`x299` `gpu0` (RTX 3080 Ti 12 GiB `sm_86`, leased cooperatively via `rlease`, respecting concurrent `hearthmind` lease):** `cq_test_integrity` (`7/7 PASS`), Multi-Seed GPU Suites (`Exp 1` & `Exp 2`, `n=16` + sparse-occupancy scale profile `K=128..2048`), Track 1 `CH-Life-01` Migration & Silence Audit, 5 matched-prefix sibling forks of `CH-Life-02` (`m30`, `m90`, `m150`, `m210`, `final`), Compact Active-Chart Index Cure (`Exp 3` at `m90` & `final`), and separate-OS-process restoration parity check on `ch_life02_m150.ch02`.
- **`x299` CPU (`i9-10920X`):** Real cached `D=256` prose audits (Labs 3 & 5) and post-review CPU-only closeout hardening suite (`cq_test_closeout_hardening`, `5/5 PASS`, zero unauthorized GPU re-execution).
- **`m5` (Apple M5 Pro 18c `arm64`):** Track-A labs — Lab 1 (6-regime doubt without error), Lab 4 (Dual LOO $R^2$ + Hybrid-RBF), Lab 6 (delayed temporal context vs. `OnlineRNN(BPTT)`), Lab 7 (offline resonance & question transformation prototype).
- **`lenobox` (Ryzen 5 PRO 12t):** Lab 2 (cascading epistemic reopening) and Lab 8 (stylized Bernoulli seductive-analogy simulation).

**Governance & Scope Calibration:**
- `v4/`, `c13/`, `c15/`, `c16/`, archived `CH-Life-01` checkpoints, and all historical evidence remain **100% untouched**.
- All raw JSON/JSONL evidence from `archive/c17-initial-tip-18ead22` is preserved unmodified in [`docs/campaign17_evidence/`](campaign17_evidence/); all **21** `CH-Life-02` + **2** `CH-Life-01-Trans` atomic `"CH02"` checkpoints are archived in `/mnt/work/v4_scratch/c17_archive/` with full SHA-256 hashes in [`ch_life02_checkpoint_manifest.json`](campaign17_evidence/ch_life02_checkpoint_manifest.json).
- **Data Provenance:** Used the 5 verified cached `D=256` `llama.cpp` prose streams (`CONJ`, `LIN`, `HSTA`, `HSTB`, `SHUF`; native `D=256` in Labs 3 & 5, fixed deterministic orthogonal `256 -> 64` projection in `CH-Life-02`). No cached vision embeddings were present on disk; no external/unauthorized models were run.
- **`Continuum-Q` (`c17/`) remains an experimental research milestone — NOT an accepted V5, with zero roadmap gate promotions and no self-merge to `main`.** No claim of subjective experience or consciousness is made.

---

## 1. Executive Summary & Scientific Calibration (`DETF` / `Continuum-Q`)

Campaign 17 investigated whether accumulated knowledge can create reasons to doubt previously acquired understanding even in the absence of prediction failure ([Issue #139](https://github.com/olostan/SynapticContinuum/issues/139)). **Scientifically, Campaign 17 delivered strong laboratory and controlled-fork evidence for Rashomon-based cross-domain doubt, paired with an equally important honest negative on the unmodified 4.75-hour living individual:**

- **Primary Honest Negative (`CH-Life-02` Live Reference):** Across `4.75 hours` (`17,100.7 s` wall / `17,100.0 s` phys, `3,420` obs, `186` endo rounds, **`1.95529 s`** active endogenous wall time, `12` active charts), unmodified `CH-Life-02` recorded **zero Rashomon openings, zero retrospective refutations, zero cascading reopenings, and zero inquiries**. Thus the unmodified living individual did **not** demonstrate spontaneous questioning or age-dependent self-renewal. Live diagnosis caught a concrete scale-dependent root cause invisible in `K=64` labs: the **Sparse-Slot Stride Blind Spot** (`stride = K/64 = 16` at `K=1024`, scanning `63` empty slots and skipping `10/11` active charts).
- **Candidate Mathematical Principle (`DETF` — Dual Epistemic Tension Field):** Falsifying our C16-closeout residual-only functional ($\mathcal{E}(\mathcal{T})$) in Lab 1 and diagnosing unfiltered cross-stream prose anti-correlation in Lab 3 (`r = -0.490`) led to a Dual Woodbury kernel formulation combining:
  1. **Conditional Dual LOO $R^2$ (`alpha_i / Kinv_ii`):** Scored in $O(nD)$ after the $O(n^3)$ dual solve, conditional on the fixed kernel and running-mean centering (note: full-history estimated means and using the same LOO criterion for kernel selection are not fully held-out preprocessing, and this is not a universal noise-immunity theorem).
  2. **Fit-Equivalent Cross-Domain Rashomon Invasion:** Peer operators $\tau_p$ acquired elsewhere enter memory $k$'s rival set when their MSE on $k$'s raw anchors falls within `train_mse[k] + rashomon_fit_tol` (allowing low-error as well as zero-error ambiguity), survive local bridge checks, and disagree on shared-basis translated peer anchors `c_k + (x_p - c_p)` (note: shared-basis coordinate translation is not general gauge-invariant parallel transport or proof of environmental reachability).
  3. **Locally Adaptive Kernel Selection (`KERN_LINEAR` vs. `KERN_HYBRID_RBF`)** and **Cross-Context Beta Transfer Reliability** $\rho_p = (c_p+1)/(c_p+r_p+2)$.

---

## 2. Track-A Discriminating Laboratories (`m5`, `lenobox`, `x299` CPU)

| Lab & Host | Scientific Question | Key Quantitative Finding | Calibrated Scope & Honest Limits |
|---|---|---|---|
| **Lab 1** (`m5`, `n=24`, [JSON](campaign17_evidence/c17_lab1_doubt_without_error.json)) | Doubt without error: `RESIDUAL_ONLY` vs. Principles A, B, C (6 regimes) | `RESIDUAL_ONLY`: `0/24` R1 doubt, `24/24` NoisyTV FP. `PrinB`/`PrinC`: `24/24` R2 & R3 FP. **`PrinA_Rashomon`**: R1 CF-MSE **`0.0045`** vs. `0.4354` Passive (`96.8×`) & `0.4078` RandReach, `0/24` R2/R3/R4 FP, `24/24` R5 internal retro check. | Falsified pure $\mathcal{E}(\mathcal{T})$; exposed R6 nonlinear gap (`5-MLP 0.4412` vs `Linear 0.4754`). |
| **Lab 2** (`lenobox`, `n=24`, [JSON](campaign17_evidence/c17_lab2_epistemic_reopening.json)) | Conditional $M_1 \to M_2$ reopening on settled zero-error $M_2$ | $M_2$ reopened `24/24` vs `0/24` when $W_z$ is omitted from pool; $M_2$ CF-MSE `0.4544 -> 0.1102`; earned quiet `24/24`. | Controlled pool-inclusion test, not endogenous live dispatch. |
| **Lab 3** (`x299`, [JSON](campaign17_evidence/c17_lab3_real_prose_rashomon.json)) | Real `D=256` cached prose Rashomon audit (5 streams) | **Honest Negative:** Unfiltered cross-stream `RashDisQ` failed vs `RandQ(12)` (`r = -0.490` on `HSTB`); Dual `PostVarQ(12)` beat `RandQ` on 4/5 streams. | Showed out-of-domain prose peers act as seductive distractors without fit-equivalence. |
| **Lab 4** (`m5`, `n=24`) | Conditional Dual LOO $R^2$ + Hybrid Linear/RBF Dual kernel | LOO $R^2$: Structured `+0.237` vs `NoisyTV -4.277` (`0/24` FP). `HybridLinRBF` beat Linear & 5-MLP on R6 (`0.4030` vs `0.4670`/`0.4412`). | Fixed `beta_rbf=4` hurt R1 (`9/24`), motivating locally adaptive switching. |
| **Lab 5** (`x299`, [JSON](campaign17_evidence/c17_lab5_real_prose_detf.json)) | Real `D=256` prose `DETF` (strict fit gate + greedy `PostVarQ` / A-Optimal Leverage) | Strict fit-equivalence rejected **`4/4` (`100%`)** cross-domain prose peers on all 5 streams; LOO $R^2$ separated structured (`+0.155..+0.481`) from `SHUF` (`-0.115`); greedy `PostVarQ` beat `RandQ` on 4/4 structured streams. | Demonstrates **posterior variance/leverage** on real prose, NOT cross-domain reflective questioning (0 cross-domain rivals admitted). |
| **Lab 6** (`m5`, `n=24`, [JSON](campaign17_evidence/c17_lab6_delayed_temporal_context.json)) | Genuinely delayed temporal context (`k=1..8`, zero `ctx_h_in`) | `OnlineRNN(BPTT)` led at `k=1..4` (`1.000/0.997/0.802` vs `MultiTrace 0.981/0.895/0.758`); `MultiTrace(2,6,18)` led at `k=8` (`0.605` vs `0.540`/`0.519`). | Standalone lab comparator; not yet integrated in `c17/core/`. |
| **Lab 7** (`m5`, `n=24`, [JSON](campaign17_evidence/c17_lab7_resonance_and_transformation.json)) | Tension-tensor resonance & composite residual prototype | `RareEvent_AUROC = 1.0000`, `CF-MSE 0.4387 -> 0.0000`, `24/24` residual $W_w$ recovery (`cos = 0.904`). | *Calibrated scope (PI Point 5):* Supplied $W_x/W_z$, offline top-event selection, and winner substitution — promising candidate principle, not organic attention learning. |
| **Lab 8** (`lenobox`, `n=24`, [JSON](campaign17_evidence/c17_lab8_seductive_analogies.json)) | Stylized Bernoulli transferable-vs-seductive selection | Late-life top-1: `Naive 0.240` $\to$ `BetaRel 0.955` $\to$ `FullDETFGuard 0.976`. | *Calibrated scope (PI Point 5):* Stylized Bernoulli simulation with supplied transfer probabilities (`0.85/0.10`) and random `0.625` bridge rejection — not organic analogy learning. |

---

## 3. Architecture Calibration, Integrity, Multi-Seed GPU Suites & Post-Review Hardening

- **Architecture Calibration (`c17/core/`, PI Point 5):** `c17/core/` splits responsibilities across 8 focused files (`cq_types.hpp`, `cq_math.cuh`, `cq_index_kernels.cu`, `cq_endo_kernels.cu`, `cq_checkpoint.hpp`, `cq_inquiry_tx.hpp`, `cq_migration_ch01.hpp`, `cq_runtime.hpp`) with VRAM-resident chart/rival/queue/index buffers and 3-stage race-free GPU kernels (`k_cq_fit_local` $\to$ `k_cq_propose` $\to$ `k_cq_commit`). *Honest boundaries:* `observe()` chart routing still scans `K` on host; inquiry publication and `adopted_peer` routing remain host-side; `gens`, `trunks`, and `gate_w` remain largely inert in fresh `CH-Life-02` runs (`sg.has_exc` only increments a counter without committing a novel generator/twin); and bounded `<= 64` peer scanning can miss alternatives once active charts exceed `64`.
- **GPU Integrity (Executed at `archive/c17-initial-tip-18ead22`, `gpu0`):** `cq_test_integrity` passed **`7/7`** (tight-capacity `K=4` fail-closed `observe()`, monotonic clock + temporal `h_live`, zero-error GPU Rashomon invasion, `NoisyTV` quiet + Adaptive-RBF switch, fail-closed `"CH02"` validation, separate-OS-process pending-work fixture hash parity `13358092631128363338`, and `CH01 -> CH02` structural migration). *Persistence scope (PI Point 4):* `"CH02"` does not serialize `lineage` or runtime flag `use_compact_peer_index`, and `import_snapshot()` rebuilds LSH buckets via `atomicAdd` (insertion order can vary on reload when buckets exceed `BUCKET_CAP`).
- **GPU Exp 1 (Executed at `18ead22`, `gpu0`, `n=16, D=64`, [JSON](campaign17_evidence/c17_exp1_gpu_showdown.json)):**
  - `M_conf1` CF-MSE: **`0.0046`** (`DETF_Rashomon`) vs. **`0.4690` Passive (`102.0×`)** and **`0.4406` `RandReachQ`**, with **`16/16` TP**, **`0/16` Identifiable FP**, **`0/16` NoisyTV FP**, and **`16/16` Nonlinear RBF switch (`1.0076 -> 0.7428`)**.
  - *Confound Calibration (PI Point 3):* In `cq_exp1_gpu_showdown.cpp:134–151`, the `RandReachQ` arm queried untranslated absolute peer coordinates and updated a local ridge fit rather than adopting a rival; therefore the `95.8×` ratio against `RandReachQ` is a **confounded comparison**, not an isolated equal-policy query-selection advantage. Also note that `18ead22` wrote each answer `4×` into the anchor ring without updating `anc_occ` (fixed post-review below).
  - *Scale Calibration (PI Point 5):* Flat `0.013–0.014 ms/obs` across `K=128..2048` reflects **tested sparse occupancy (`600` obs)**, not flat scaling in acquired chart count.
- **GPU Exp 2 (Executed at `18ead22`, `gpu0`, `n=16, D=64`, [JSON](campaign17_evidence/c17_exp2_internal_and_reopening.json)):**
  - *Part A (Bridge Blocking):* `16/16` seductive invasion without bridge vs. **`10/16` blocked from entering** when contextual bridge was already present (`6/16` single-table LSH miss disclosed). *Calibration (PI Point 1):* Demonstrates blocking a rival with bridge present, not later refutation of an already-open request.
  - *Part B (Conditional Cross-Memory Transfer):* Reopened `M_conf2` **`16/16`** (`0.5061 -> 0.0061`) vs. **`0/16`** (`0.5061`). *Calibration (PI Point 1):* `cq_exp2_internal_and_reopening.cpp:113–135` explicitly supplied `18` decoupled `M1` observations, dispatched `c1` **then `c2` from the host**, and supplied `18` decoupled `M2` observations contingent on reopening (ablation lacked the same evidence). This establishes **conditional cross-memory transfer under supplied intervention/dispatch**, NOT native self-renewing reopening or a matched-information propagation-only ablation.
  - *Part C (History-Dependent Dispositions):* Identical present stimulus `M_conf1`: `Twin A 16/16 (tension=0.465)` vs. `Twin B 0/16 (tension=0.000)`.
- **Post-Review Narrow Correctness Hardening (after `archive/c17-initial-tip-18ead22`, CPU-verified, ZERO unauthorized GPU re-execution — PI Points 3 & 4):**
  1. **GPU Commit Receipts & Inquiry Retirement (`cq_types.hpp`, `cq_endo_kernels.cu`, `cq_inquiry_tx.hpp`, `cq_runtime.hpp`):** `k_cq_commit` now records explicit `committed_rival_slot` and `committed_retro_peer` receipts in `ProposeStage`; host inquiry publication fires ONLY for actually committed rivals; internal refutation retires matching live host inquiries to `REQ_RESOLVED_INTERNALLY`; `answer_inquiry()` validates that `(k, p)` is still active and unresolved on device before mutating any state (rejecting stale/refuted answers with zero side effects).
  2. **Single-Anchor Occurrence Provenance (`cq_runtime.hpp`):** `answer_inquiry()` now appends **one** verified anchor with a unique monotonic `++obs_count` written to `dev.anc_occ` (eliminating `4×` anchor duplication and preserving independent evidence counts). *Documented remaining limitations:* a single-response relative-error comparison (`ep < 0.65 * ek`) can still adopt a mutable peer even when both predict poorly or refute when both agree; resolved rival/inquiry slots are bounded (`MAX_RIVALS=4`, `MAX_INQ=32`) and can exhaust over long horizons; and `adopted_peer` can go stale if the peer chart later mutates.
  3. **Hardened Shared `"CH02"` Validator (`cq_checkpoint.hpp`):** `validate_snapshot()` now checks ALL 28 vector sizes BEFORE indexing any element, plus `CQConfig` finiteness/positivity bounds, all enum ranges (`inq.status/origin`, `gens.kind/grounded`, `trunks.active`), and `rival_peer`/`twin_id`/`src_a`/`src_b` index bounds, while preserving 100% compatibility with all 23 archived `.ch02` checkpoints.
  4. **Verification:** Compiled all C17 targets cleanly (`make -f c17/Makefile /tmp/c17_build/cq_test_closeout_hardening all -j4`) and ran CPU-only `cq_test_closeout_hardening` (**`5/5 PASS`**: archived `ch_life02_final.ch02`, truncated vectors before indexing, bad config/enums/bounds/NaN, overlapping failed/successful commit receipts, and refutation-before-answer rejection). **Explicit disclosure:** Post-hardening GPU binaries were compile-verified only and were **not** re-executed on GPU without new owner authorization.

---

## 4. Track 1: `CH-Life-01` Migration & Silence Audit (`gpu0`, Executed at `18ead22`)

Evidence: [`c17_continuity_ch_life01.json`](campaign17_evidence/c17_continuity_ch_life01.json) + `cq_audit_ch_life01`.  
*Calibrated Scope (PI Point 2):*
- The `CH01 -> CH02` adapter preserved structural counts (`205` empirical + `5` twin records, `109` organic generators, `3` waiting inquiries) and raw anchor arrays from `ch_life01_final.ch01`.
- **Important Caveats:** Both C1 zero-step MSE values (`0.675107 == 0.675107`) compared **migrated C17 snapshots** (`Unmod` was C17 with `rashomon_fit_tol = -1`, **not** actual C16 physics). All four post-transition prose scores were identical (`0.00544421`). `CQRuntime::predict_ro()` ignores migrated C16 regional trunks, twins, and contextual gates, and imported `alpha` represents C16's trunk-residual fit rather than C17's mean-centered dual fit; legacy waiting inquiries retain metadata but are not serviced by C17's Rashomon oracle.
- Immediately post-transition (with eligible charts explicitly queued by the adapter), closed silence yielded an **observed null (`RashomonOpens = 0`)**. Auditing the `205` empirical charts showed only `11` had `anc >= 12` (LOO $R^2 = 0.756\text{–}0.996$), all from distinct C16 domains. This is an observed null (not proof of zero latent ambiguities); a true **C16-vs-C17 behavioral continuity test** preserving trunk/twin/gate/context semantics remains **OPEN**.

---

## 5. Track 2: 4.75-Hour Reference Individual `CH-Life-02` (`gpu1`) & Controlled Forks (`gpu0`, Executed at `18ead22`)

Evidence: [`biography_ch_life02.jsonl`](campaign17_evidence/biography_ch_life02.jsonl) (`190` cycles, **`17,100.7 s` wall / `17,100.0 s` phys**, **`1.95529 s`** active endo wall time, `3,420` obs, `186` endo rounds, `12` active charts, `finite = 1`, `cap_exh = 0`, `0` faults, **`0` Rashomon openings/refutations/reopenings/inquiries**, `21` atomic `48 MiB` checkpoints):

| Age (`wall_s`) | `phys_s` | Obs | Rnds | Charts (`rbf`) | `p_conf1` | `p_conf2` | `p_ident` | `p_nonlin` | `p_conj` | `p_hsta` |
|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `0.0 m` (`0.2s`) | `0.0s` | `0` | `0` | `0 (0)` | `0.9336` | `1.0942` | `1.0909` | `0.8381` | `0.0157` | `0.0156` |
| `30.0 m` (`1800.4s`) | `1799.9s` | `360` | `16` | `12 (2)` | `0.0076` | `0.4294` | `0.3056` | `1.2954` | `0.0077` | `0.0023` |
| `90.0 m` (`5400.7s`) | `5400.3s` | `1,080` | `56` | `12 (1)` | `0.0045` | `0.4401` | `0.0025` | `0.7177` | `0.0059` | `0.0010` |
| `150.0 m` (`9000.6s`) | `9000.2s` | `1,800` | `96` | `12 (1)` | `0.0050` | `0.4342` | `0.0015` | `0.7076` | `0.0059` | `0.0009` |
| `210.0 m` (`12600.5s`) | `12600.1s` | `2,520` | `136` | `12 (1)` | `0.0082` | `0.4350` | `0.0014` | `0.8105` | `0.0057` | `0.0011` |
| **`285.0 m` (`17100.7s`)** | **`17100.0s`** | **`3,420`** | **`186`** | **`12 (2)`** | **`0.0022`** | **`0.4354`** | **`0.0014`** | **`0.8040`** | **`0.0061`** | **`0.0010`** |

### 5.1 Separating Unmodified Live Behavior, Old-Memory Fork Cure (`Exp 3`), and Fresh-Probe Forks (PI Point 1)
1. **Unmodified `CH-Life-02` (`use_compact_peer_index = 0`, strided `0..1023`):** Eliminated C16 double-clocking (`wall_s = 17,100.7 s` vs `phys_s = 17,100.0 s`) and improved direct-experience competencies (`p_ident 1.09 -> 0.0014`, `p_hsta 0.0156 -> 0.0010`, `p_conf1` via natural bridge exposure `0.93 -> 0.0022`), but exhibited **zero questioning (`rash=0`)** due to the Sparse-Slot Stride Blind Spot (`stride = 16` at `K=1024`).
2. **Old-Memory Conditional Silence Fork (`Exp 3`, [m90](campaign17_evidence/c17_exp3_compact_index_fork_m90.json), [final](campaign17_evidence/c17_exp3_compact_index_fork_final.json)):** Explicitly re-enqueueing `CH-Life-02`'s existing `12` charts from `ch_life02_final.ch02` and switching `use_compact_peer_index = 0 -> 1` opened `2` Rashomon rivals on old memories (`M_conf2: 0.4870 -> 0.3782` after oracle answers) vs. `0` under strided scan. This is **conditional evidence of latent old-memory opportunities**, not spontaneous live maturation.
3. **Fresh Designed Late-Life Probe Forks (`m30..final`, [m30](campaign17_evidence/c17_live_fork_m30.json), [m90](campaign17_evidence/c17_live_fork_m90.json), [m150](campaign17_evidence/c17_live_fork_m150.json), [m210](campaign17_evidence/c17_live_fork_m210.json), [final](campaign17_evidence/c17_live_fork_final.json)):** Exposed archived checkpoints to fresh designed late-life confounded/nonlinear/`NoisyTV` locales + oracle answers. Pre-cure strided forks (`m30`, `m90`) missed the true peer (`CF_Conf = 0.3768/0.4693`); post-cure compact-index forks (`m150`, `m210`, `final`) achieved `CF_Conf = 0.0032 / 0.0054 / 0.0086` (`51.9×–161.8×` vs. `SIB_NO_RASHOMON`, `0` `NoisyTV` FPs) and `LateCF = 0.0030` vs. `0.3739` (`124.6×`) in `Exp 3`.
4. **Separate-OS-Process Restoration Check (`ch_life02_m150.ch02`, `gpu0`):** Two independent OS processes produced identical serialized FNV-1a64 hashes (`9611513759277718809`).

---

## 6. Reproducibility, Exact Provenance & Independent Campaign 18 Assessment

- **Archived Initial Execution Tip:** `git checkout archive/c17-initial-tip-18ead22` (exact source that produced all GPU JSONs, `biography_ch_life02.jsonl`, and all 23 archived `.ch02` files in [`ch_life02_checkpoint_manifest.json`](campaign17_evidence/ch_life02_checkpoint_manifest.json)). Note: `CH-Life-02` ran on the pre-compact strided kernel (`use_compact_peer_index = 0`), whereas `Exp 3` and `m150/m210/final` forks ran with `use_compact_peer_index = 1` at `18ead22`.
- **Independent Campaign 18 Assessment:** See [`docs/CAMPAIGN_18_ASSESSMENT.md`](CAMPAIGN_18_ASSESSMENT.md).

```bash
# Reproduce post-review CPU-only hardening check (zero GPU)
make -f c17/Makefile /tmp/c17_build/cq_test_closeout_hardening && /tmp/c17_build/cq_test_closeout_hardening
# Exact archived initial execution tip for historical GPU reproduction:
# git checkout archive/c17-initial-tip-18ead22 && make -f c17/Makefile all -j4
```
