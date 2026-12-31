# SynapticContinuum — Campaign 14 Report
## *The First Childhood: Development through Experience on `Continuum-F v3`*

**Branch:** `feat/c14-first-childhood` (branched from verified merged Campaign 13 `main` baseline `0069bfeeab6665fa44e7f60239fb67ab1d1706b0`)  
**Archival Tag (Original Experimental Implementation & Evidence):** `archive/c14-initial-research-24f76ea` (commit `24f76ea`)  
**Charter:** [Issue #132](https://github.com/olostan/SynapticContinuum/issues/132)  
**Investigators & Provenance:** Valentyn (Project Owner & Research Collaborator); Principal Research Investigator (PI); Neon (Autonomous Scientific Co-Investigator & Research Architect, Antigravity / Gemini Neon).  
**Hardware Fleet Used (Breadth-First Allocation):**
- **`x299` `gpu1` (NVIDIA RTX 5060 Ti 16 GiB `sm_120`, 32 MiB L2, leased via `rlease`):** Hardened v3 integrity suite (`28/28 PASS` at `24f76ea`) and the protected real-time 12-chapter Reference Individual **`CF3-Child-01`** (`K=4,096`, `903.5s` wall / `900s` physical time).
- **`x299` `gpu0` (NVIDIA RTX 3080 Ti 12 GiB `sm_86`, leased via `rlease`):** `n=12` documented-disjoint-seed evaluation (`E1a/E1b/E2/E3/E4`), spectral/damping mismatch boundary mapping, counterfactual forks from `CF3-Child-01`'s live Ch4 checkpoint, `K=16,384` latency/memory profiling, 2-hop transitive silence probe (`Exp 5`), and C13 Suite A non-regression verification.
- **`m5` (`mac.lan`, Apple M5 Pro, 18c `arm64`):** Track-A mathematical derivation & 6,000-trial split-half retrospective ROC/noise-boundary sweep ([`c13/labs/c14_m5_roc_sweep.cpp`](../c13/labs/c14_m5_roc_sweep.cpp)).

**Governance, Provenance & Post-Review Closeout Calibration:**
- `v4/` and all historical Campaign 01–13 artifacts (`docs/campaign13_evidence/`, `archive/c13-initial-research-04b1a2f`) remain **100% untouched**.
- Original Campaign 14 JSON/JSONL evidence files in `docs/campaign14_evidence/` are preserved **unmodified** from `archive/c14-initial-research-24f76ea`, with verbatim raw stdout logs and checkpoint SHA-256 checksums added in [`docs/campaign14_evidence/c14_raw_logs_and_provenance.md`](campaign14_evidence/c14_raw_logs_and_provenance.md).
- Because all initial Campaign 14 code and evidence were committed in one PR commit (`24f76ea`), the `n=12` confirmation seeds (`145001..145408`) are **documented disjoint seeds**, not independently preregistered prior to implementation.
- **Post-Review Hardening (`PR #133` closeout):** Following PI review `6568968379`, destructive slot-recycling consolidation is now **disabled by default (`enable_consolidation = false`)** and retained only as an opt-in experimental mechanism with defensive slot/queue/twin-reference guards; `cf_childhood_eval` now fails closed (`NaN`) on invalid forecasts (`pf.valid == false`); and `OnlineLinearSSM64`'s parameter count is corrected to `12,416`. All experimental numbers below are historical measurements from `archive/c14-initial-research-24f76ea` (where `E4` explicitly enabled `enable_consolidation = true` on its experimental arm).
- **`Continuum-F v3` remains an experimental next-generation candidate — NOT an accepted V5, with zero roadmap gate promotions and no self-merge to `main`.** No claim of subjective experience, consciousness, or unbounded general autonomy is made.

---

## 1. Executive Summary & What Changed from `Continuum-F v2` to `v3`

Campaign 13 established hardened `Continuum-F v2` as a race-free, event-driven GPU substrate, but our early Campaign 14 audit identified six gaps separating v2 from a developing computational individual: (1) `observe(x, y)` required pre-packaged supervised pairs and routed using target `y`; (2) episodic anchors `anc_x/anc_y` were write-only; (3) parallel transport was one-way (`src -> dst`) and locked in premature unconverged lenses with $SO(2)$ centralizer ambiguity; (4) `doubt[k]` was a write-only scalar; (5) capacity exhaustion was fail-closed only; and (6) `cf_kernels.cu` had reached 798 lines while `MoRNN64` was an affine mixture rather than a recurrent/SSM comparator.

**`Continuum-F v3`** addresses these within a modular GPU medium (splitting `cf_kernels.cu` into [`cf_sensory_kernel.cu`](../c13/core/cf_sensory_kernel.cu), [`cf_endo_kernel.cu`](../c13/core/cf_endo_kernel.cu), and [`cf_commit_kernel.cu`](../c13/core/cf_commit_kernel.cu)):
1. **Streaming Experience & Target-Blind Forecasts (`observe_stream(z_t)`):** Forms transitions $(z_{t-1}, z_t)$ from situated streams (with host-provided episode-break markers), maintains a norm-bounded cross-chart trajectory state `h_live[D]`, and produces read-only target-blind forecasts (`sealed_prospective_forecast_ro`) prior to seeing $z_{t+1}$.
2. **Silence-Immutable Episodic Anchor Ring Buffers (`N_ANC = 32`) + Split-Half Residual-Axis Heuristic:** Each chart maintains a 32-slot ring buffer of local centered transitions `(dx, dy = y - c_k)`, **immutable while in silence** (new experience overwrites older slots and early centers move; no per-occurrence timestamp/center identity). Converging bridges transport lenses **bidirectionally** ($C$ forward and $C^\top$ backward, weighted by `1 - tension`). Gated by active-subspace resonance ($\|P_{Q_k} q\| > 0.55$), mean-centered anchor residuals undergo a **split-half residual-axis heuristic with empirical null calibration** (`0.70 Q_k u + 0.30 v_diff` fit on first half, scored on second half via Fisher bimodal discriminant $S_{\text{bimodal}}$; note `U_k/b_k` and `e_mean` use all anchors and second-half signs/means are computed on the second half — not formal unbiased independent CV or an exact James–Stein estimator). Triggering spawns a `ROLE_FIBER_TWIN` with **`grounded = 0`** in pure silence via Phase-1/Phase-2 `spawn_claimed` CAS; `grounded=1` marks origin/confirmation (single-observation residual `< 0.90`), not a truth certificate, and parent `b_k` is updated during silence.
3. **Consequential Epistemic Doubt, State-Derived Inquiry Proposal & Source Credibility:** `doubt[k]` modulates plasticity/stiffening (with a `0.45` operator floor for established twins and decoupled `b_k` vs `U_k` updates) and drives snapshot-polled **state-derived inquiry eligibility/proposal** (`extract_native_inquiry_ro`, $U_{\text{inq}}(k) = d_k (1 - \text{ref}_k) \|\hat{y}_1 - \hat{y}_2\|$). `RESP_UNAVAILABLE` preserves doubt while raising `refractory[k]`; direct grounded outcomes update `source_cred[0..7]`.
4. **Opt-In Archival Experimental Slot-Recycling Consolidation (Disabled by Default — Unsafe for Normal Developmental Use):** `enable_consolidation` defaults to `false` (fail-closed) after PI closeout review. When explicitly opted in for archival `E4`, it performs destructive approximate slot recycling (merging `rho` and discarding the victim's model/anchors) — it does **not** clear all state/learned inbound links, no competence preservation is established, and the added protected-slot/queue/twin-reference guards are defensive only (not complete lifecycle correctness). It is explicitly **unsafe for normal developmental use**; safe, competence-preserving consolidation remains an open research problem.

---

## 2. Reference Individual Biography: `CF3-Child-01` (`gpu1` RTX 5060 Ti, `K=4,096`, `24f76ea`)

Evidence: [`docs/campaign14_evidence/biography_child01.jsonl`](campaign14_evidence/biography_child01.jsonl) & [`c14_raw_logs_and_provenance.md`](campaign14_evidence/c14_raw_logs_and_provenance.md) (`seed=140401`, `D=64, R=8, N_ANC=32`, **`903.5 s` wall time / `900 s` host-scheduled silence**, `6,643` obs, `6,237` endo rounds, `30,500` active updates, `all_finite=1` throughout, final in-process `"CF01" v3` reload: `0` byte mismatches, `max_diff = 0.000e+00`; separate-OS-process cold-restart parity is verified in `cf_test_integrity` `T3`).

| Chapter | Wall / Phys | Active Charts (`emp/gtw/rtw/int/res`) | `q_len` | Meadow `M` | River `R` | Clear `C` | Orch `O` | Inquiry Proposal (`u`) | Cred `(T, L)` | Observed State |
|---|---:|---|---:|---:|---:|---:|---:|---|---|---|
| `Ch01_Meadow_Early` | `0.3s / 0s` | `1 (1/0/0/0/0)` | `13` | `0.0213` | `0.1468` | `0.1105` | `0.1172` | `OFF (0.00)` | `0.65, 0.65` | 32-slot anchor buffer populated; unsplit under nuisance |
| `Ch02_Quiet_Clearing` | `0.4s / 0s` | `2 (2/0/0/0/0)` | `22` | `0.0213` | `0.0533` | **`0.0013`** | `0.1069` | `OFF (0.00)` | `0.65, 0.65` | Calm locale learned; refrains from inquiry |
| `Ch03_Noisy_Canyon` | `0.5s / 0s` | `3 (3/0/0/0/0)` | `31` | `0.0213` | `0.1755` | `0.0013` | `0.1144` | `OFF (0.00)` | `0.65, 0.65` | Zero false splits & zero inquiries on Noisy TV |
| `Ch04_Riverbank_PreSil` | `0.9s / 0s` | `5 (4/1/0/0/0)` | `48` | `0.0213` | **`0.0148`** | `0.0013` | `0.1102` | **`ON (0.78)`** | `0.65, 0.65` | Grounded contradiction bifurcates; inquiry eligible |
| `Ch05_First_Silence` | `151.1s / 150s` | `7 (4/1/0/2/0)` | **`0`** | `0.0213` | `0.0148` | `0.0013` | `0.1102` | `ON (0.78)` | `0.65, 0.65` | `854` endo rounds, 2 bridges (`0` `< 0.08` resolved), bursts then 0 Hz quiet |
| `Ch06_MeadowRet_Inquiry` | `151.3s / 150s` | `8 (4/2/0/2/0)` | `37` | **`0.0135`** | `0.0137` | `0.0013` | `0.1237` | **`OFF (0.00)`** | `0.70, 0.65` | Meadow splits on return; harness Riverbank probe resolves inquiry |
| `Ch07a_Orchard_Init` | `151.5s / 150s` | `10 (5/3/0/2/0)` | `54` | `0.0135` | `0.0137` | `0.0013` | **`0.0096`** | `ON (1.19)` | `0.70, 0.65` | Acquires delayed-cue Orchard contradiction |
| `Ch07b_Orchard_Reversal` | `151.6s / 150s` | `10 (5/3/0/2/0)` | `54` | `0.0135` | `0.0137` | `0.0013` | **`0.0086`** | `ON (0.72)` | `0.70, 0.65` | Adapts through rule reversal; zero oracle-coverage drift on Ch1–Ch4 |
| `Ch08_Second_Silence` | `301.8s / 300s` | `13 (5/3/0/5/0)` | **`0`** | `0.0135` | `0.0137` | `0.0013` | `0.0086` | `ON (0.72)` | `0.70, 0.65` | 3 additional bridges in silence (`0` `< 0.08` resolved); settles to 0 Hz |
| `Ch09–Ch12_Expand_Sil` | `903.3s / 900s` | **`36 (13/5/0/18/0)`** | **`0`** | **`0.0135`** | **`0.0137`** | **`0.0013`** | **`0.0086`** | `ON (0.72)` | `0.70, 0.65` | 8 new locales + 13 bridges; `0` retro spawns, `0` `< 0.08` resolved bridges, `0.0000` Ch1–Ch4 drift |

> [!NOTE]
> **Calibrated Individual-Level Findings on `CF3-Child-01`:**
> 1. Across its entire 12-chapter life, `CF3-Child-01` recorded **`0` retrospective spawns (`rtw = 0`)** and **`0` bridges meeting the `< 0.08` observatory resolution threshold (`res = 0`)**. `900s` of the `903.5s` wall time were host-scheduled silence intervals characterized by brief endogenous bursts followed by quiet (real-time persistence and settlement, not sustained autonomous open-ended development).
> 2. **Unmatched-time Ch4 Fork (`gpu0`, `c14_boundary_and_fork_gpu0.json`):** Direct counterfactual forking of `CF3-Child-01`'s Ch4 checkpoint (`seed=140401`) was **not time-matched** (`SIL` ~42s passive time, `PASSIVE` 150s, `NO_SIL` 0s) and revealed that on this seed, `Riverbank` bridged to `Clearing` rather than `Meadow` (`pre-ret Meadow |cos| = 0.004`). Because the fork is time-unmatched, these results are **consistent with** passive `trace_err` relaxation explaining `Ch06`'s `-36.6%` Meadow improvement on live `CF3-Child-01` (not proof that it was driven by passive relaxation rather than bridge transfer). Matched-passive-time population testing in `E1a` below is kept strictly separate.

---

## 3. Documented Disjoint-Seed Evaluation (`n = 12`, `seed_base = 145001`, `gpu0`, `24f76ea`)

Evidence: [`docs/campaign14_evidence/c14_prospective_confirm_n12_gpu0.json`](campaign14_evidence/c14_prospective_confirm_n12_gpu0.json) & [`c14_raw_logs_and_provenance.md`](campaign14_evidence/c14_raw_logs_and_provenance.md).

### 3.1 Streaming Evaluation vs. Recurrent & SSM Comparators (`E2`, `n = 12`)
All three models consume the same situated stream $z_0, z_1, \dots$ (`OnlineGRU64`: `28,928` params; `OnlineLinearSSM64`: `12,416` params — genuine recurrent **comparators**, not memory-, active-parameter-, or replay-budget-matched controls). Metrics are explicitly separated by scoring protocol:

| Metric & Exact Evaluation Protocol (Lower is Better) | `Continuum-F v3` | `OnlineGRU64` (28,928p) | `OnlineLinearSSM64` (12,416p) | `CF v3` Ratio |
|---|---:|---:|---:|---|
| **Orchard Mid-Childhood Rule Reversal** *(actual prequential scoring)* | **`0.01071`** | `0.01861` | `0.01572` | **`1.74×` GRU / `1.47×` SSM** |
| **Riverbank Last-80** *(replay target-blind scoring on already-trained array)* | **`0.01140`** | `0.02253` | `0.01802` | **`1.98×` GRU / `1.58×` SSM** |
| **Clearing Retention** *(target-aware oracle branch-coverage probe)* | **`0.00126`** | `0.00359` | `0.00848` | **`2.85×` GRU / `6.73×` SSM** |
| **Riverbank 2-Branch Coverage** *(target-aware oracle branch-coverage probe)* | **`0.01400`** | `0.03239` | `0.03723` | **`2.31×` GRU / `2.66×` SSM** |
| **Meadow Retention Coverage** *(target-aware oracle branch-coverage probe)* | **`0.01863`** | `0.02336` | `0.02901` | **`1.25×` GRU / `1.56×` SSM** |

### 3.2 Deterministic Sibling Contrasts: Silence Transfer & Selective Pre-Return Splits (`E1a` & `E1b`, `n = 12`)

| Experiment (Imperfect Conjugacy: `damping_mismatch = 0.03`) | `FULL_V3` | `NO_RETRO_ABLAT` | `PASSIVE_ONLY` | `NO_SILENCE` | Calibrated Status & Interpretation |
|---|---:|---:|---:|---:|---|
| **`E1a` Post-Return Meadow MSE** *(independently initialized deterministic siblings, host episode breaks)* | **`0.01679`** (`0/12` retro, `11/12` post-return split) | `0.01679` | `0.02093` | `0.02067` | **`reproduced` transfer-assisted learning after return** (`-18.8%` vs `NO_SIL`, `-19.8%` vs `PASSIVE`, `0` false Canyon/Clearing splits; NOT pre-return reinterpretation since `NO_RETRO_ABLAT == FULL_V3`) |
| **`E1b` Pre-Return Retro Twin** *(`grounded=0`, explicitly paired obs, 0 new obs of A)* | **`2/12`** (`0.01288` oracle cov, `cos=0.304`) | `0/12` (`0.01366`, `cos=0.164`) | `0/12` (`0.01366`) | `0/12` (`0.01366`) | **`partial` selective causal result** (`2/12` vs `0/12` controls, `~5.7%` oracle-coverage delta on explicitly paired observations, not an unsegmented stream) |

### 3.3 Harness-Mediated Inquiry Loop & Opt-In Experimental Slot Recycling (`E3` & `E4`, `n = 12`)
- **`E3` Harness-Mediated Source-Feedback Loop (`reproduced` under harness protocol, `n=12`):**
  - Snapshot-derived inquiry eligibility refrains on Calm Clearing & Noisy Canyon: **`12/12` (`100%`)**, activates on Riverbank contradiction: **`12/12` (`100%`)** (`query_align = 0.8678`), and stops re-triggering after `RESP_UNAVAILABLE` raises `refractory[k]` while preserving doubt: **`12/12` (`100%`)**.
  - Direct grounded verification separates learned source credibility: **Truthful `src0 = 0.788` vs. Misleading `src2 = 0.162` (`4.86×`)**.
  - *Calibration:* `E3` reuses one initial snapshot-derived inquiry across 12 responses, sends 2 unavailability responses to the same request, and infers labels from the nearest fitting twin (`cf_first_childhood` uses Riverbank probes regardless of chart). These are harness-mediated source-feedback loops, not yet medium-originated persistent request events or causally bound dialog.
- **`E4` Opt-In Experimental Destructive Slot Recycling under Tight `K = 8` (`24f76ea` historical arm, now disabled by default):**
  - When explicitly enabled (`enable_consolidation = true`), recorded **`48`** slot merges, **`0` vs `1,920`** capacity exhaustion events (`FailClosed`), **`12/12`** rare-twin preservation, and **`0.00138` vs `0.01472`** contradiction MSE on previously-trained probe pairs.
  - *Calibration:* Because consolidation merges only `rho` and discards the victim's model/anchors without testing retained victim competence, it is **destructive approximate slot recycling** and has been **disabled by default (`enable_consolidation = false`)** in post-review closeout.

---

## 4. Boundary Mapping, Scale Profiling, Integrity & Honest Negative Results (`24f76ea`)

1. **M5 Pro Split-Half Retrospective ROC Sweep (`6,000` trials, [`c13/labs/c14_m5_roc_sweep.cpp`](../c13/labs/c14_m5_roc_sweep.cpp)):** At `N_ANC = 32`, `500/500 TP (100.0%, cos=0.983/0.959/0.910)` across `nuis = 0.14 / 0.22 / 0.32`, `0/500` `FLAT_FP`, and `0–1/500` (`0.0–0.2%`) `NOISY_TV_FP`.
2. **Spectral/Damping Mismatch Bridge Boundary (`gpu0`, `Part A + Exp 5b`):** Bridges form (`4/4`) up to `mismatch = 0.25` (`sig_dist2 < 0.14`) and abstain fail-closed (`0/4`) at `mismatch >= 0.30` (`sig_dist2 = 0.3291 -> 1.5081`).
3. **Honest Negative / Partial Findings:**
   - **Autoregressive constant-drift absorption (`E1a`):** Constant drift $\pm v$ inside an autoregressive episode is partially absorbed into $U_k$, leaving `0/12` pre-return retro splits in `E1a`.
   - **2-Hop Transitive Silence Transport (`Exp 5a`, `C -> B -> A`, `n=6`):** Partial 2-hop lens transfer reached `A` on `3/6` seeds (`A_QA_align = 0.428–0.481`, `A_lw = 0.369`), attenuating below the `0.55` subspace resonance gate (`0/6` 2-hop retro spawns).
   - **Real-world high-D (`D=256+`) sensory streams**, **local $O(\text{deg})$ sensory routing**, and **competence-preserving consolidation** remain open.
4. **`K = 16,384` Scale Profile (`gpu0`, `N_ANC = 32`):** `400` obs = `440.1 ms` (`1.10 ms/obs`), `300` endo rounds = `324.6 ms` (`1.08 ms/round`, **`99.99%` of candidate units skipped**), `"CF01" v3` save = `281.6 ms`, load = `238.1 ms`.
5. **Integrity & Non-Regression (`24f76ea`):**
   - [`cf_test_integrity`](../c13/runtime/cf_test_integrity.cpp) (`gpu1`): **`28 PASS, 0 FAIL`** (including separate-OS-process cold-restart `T3`, pure-silence retrospective `grounded=0` spawn `T6` [`q_cos = 0.911`], and `T7` snapshot-derived inquiry/refractory/`CF01 v3` 0-byte-mismatch checkpointing).
   - [`cf_causal_suite`](../c13/runtime/cf_causal_suite.cpp) (`gpu0`, `n=2`): C13 Suite A non-regression preserved (`Soft Retro MSE 0.0312 -> 0.0002`, `Hard H^1!=0 Doubt 0.000 -> 0.950`, `ContraBoth 0.00267 vs 0.01505`, `FLAT/NOISY_TV FP = 0/2`).

---

## 5. Answering the Charter's Closing Question (Calibrated)

> *What can this particular individual now understand, question, reinterpret or learn differently because of its own history, and what has that history made possible for its future?*

Within the tested 64D synthetic streaming and paired worlds, a `Continuum-F v3` individual demonstrates:
- **Persistent streaming competence without catastrophic erasure:** outperforms `OnlineGRU64` (28,928p) and `OnlineLinearSSM64` (12,416p) comparators on Orchard prequential rule reversal (`1.47×–1.74×`), Riverbank target-blind replay (`1.58×–1.98×`), and multi-era oracle branch-coverage retention (`1.25×–6.73×`), holding zero oracle-coverage drift across 15 minutes and 36 active charts in `CF3-Child-01`.
- **History-conditioned silence transfer and selective retrospective hypothesis formation:** preserves a 32-slot silence-immutable anchor buffer, forms approximate cross-domain bridges (`mismatch <= 0.25`), transports lenses backward ($C^\top$) to assist post-return learning (`-18.8%` to `-19.8%` in `E1a`), and selectively spawns `grounded = 0` pre-return retrospective hypotheses on explicitly paired observations (`T6`, `2/12` vs `0/12` in `E1b`), settling to 0 Hz quiet once eligible work completes.
- **State-derived inquiry eligibility, waiting, and source vigilance:** refrains on calm/Noisy-TV locales (`12/12`), proposes directional queries (`align = 0.868`) on unresolved contradictions (`12/12`), enters refractory waiting on `RESP_UNAVAILABLE` (`12/12`), and down-weights misleading sources (`0.162` vs `0.788`) under direct grounded feedback.

**Core Structural Limitation Exposed by Campaign 14:** Even with silence-based transfer and selective retrospective splits, `Continuum-F v3` remains **predominantly reactive**: experience initiates finite endogenous cascades, those cascades exhaust their eligible work, and the medium settles even when unresolved epistemic doubt remains. Addressing this deeper representational and developmental limitation is the central focus of the separate pre-Campaign-15 foundational investigation.

---

## 6. Reproducibility Manifest

```bash
# Build all modular Continuum-F v3 targets (zero edits to v4/)
export PATH="/usr/local/cuda/bin:$HOME/.local/bin:$PATH"
make -f c13/Makefile clean && make -f c13/Makefile -j4

# 1. Integrity & v3 concurrency/retro/inquiry/checkpoint regression
rlease acquire gpu1 && /tmp/c13_build/cf_test_integrity --gpu 1; rlease release gpu1

# 2. Disjoint-seed evaluation (n=12, E1a/E1b/E2/E3/E4 vs OnlineGRU64 & OnlineLinearSSM64)
rlease acquire gpu0 && /tmp/c13_build/cf_childhood_eval --gpu 0 --seeds 12 --seed-base 145001 \
  --out /tmp/c14_prospective_confirm_n12_gpu0.json; rlease release gpu0

# 3. Reference Individual CF3-Child-01 (15m real-time childhood, K=4096)
rlease acquire gpu1 && /tmp/c13_build/cf_first_childhood --gpu 1 --K 4096 --seed 140401 \
  --silence-sec 150 --out-dir /tmp/c14_child01; rlease release gpu1

# 4. Boundary sweep, Child-01 counterfactual forks & K=16,384 profile
rlease acquire gpu0 && /tmp/c13_build/cf_boundary_and_fork --gpu 0 \
  --child-ckpt /tmp/c14_child01/child01_ch4_pre_silence.cf01 \
  --out /tmp/c14_boundary_and_fork_gpu0.json; rlease release gpu0

# 5. M5 Pro 6,000-trial split-half retrospective ROC sweep (CPU)
clang++ -O3 -std=c++17 c13/labs/c14_m5_roc_sweep.cpp -o /tmp/c14_m5_roc_sweep && /tmp/c14_m5_roc_sweep
```
