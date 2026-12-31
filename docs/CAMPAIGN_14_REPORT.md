# SynapticContinuum — Campaign 14 Report
## *The First Childhood: Development through Experience on `Continuum-F v3`*

**Branch:** `feat/c14-first-childhood` (branched from verified merged Campaign 13 `main` baseline `0069bfeeab6665fa44e7f60239fb67ab1d1706b0`)  
**Charter:** [Issue #132](https://github.com/olostan/SynapticContinuum/issues/132)  
**Investigators & Provenance:** Valentyn (Project Owner & Research Collaborator); Principal Research Investigator (PI); Neon (Autonomous Scientific Co-Investigator & Research Architect, Antigravity / Gemini Neon).  
**Hardware Fleet Used (Breadth-First Allocation):**
- **`x299` `gpu1` (NVIDIA RTX 5060 Ti 16 GiB `sm_120`, 32 MiB L2, leased via `rlease`):** Hardened v3 integrity suite (`28/28 PASS`) and the protected real-time 12-chapter Reference Individual **`CF3-Child-01`** (`K=4,096`, `903.5s` wall / `900s` physical time).
- **`x299` `gpu0` (NVIDIA RTX 3080 Ti 12 GiB `sm_86`, leased via `rlease`):** `n=12` fresh-seed prospective confirmation (`E1a/E1b/E2/E3/E4`), spectral/damping mismatch boundary mapping, direct counterfactual forks from `CF3-Child-01`'s live Ch4 checkpoint, `K=16,384` latency/memory profiling, 2-hop transitive silence probe (`Exp 5`), and C13 Suite A non-regression verification.
- **`m5` (`mac.lan`, Apple M5 Pro, 18c `arm64`):** Rapid Track-A mathematical derivation & 6,000-trial split-half retrospective ROC/noise-boundary sweep (`N_ANC=16..48`, `nuis=0.14..0.32`).

**Governance & Status Calibration:** `v4/` and all historical Campaign 01–13 artifacts (`docs/campaign13_evidence/`, `archive/c13-initial-research-04b1a2f`) remain **100% untouched**. **`Continuum-F v3` remains an experimental next-generation candidate — NOT an accepted V5, with zero roadmap gate promotions and no self-merge to `main`.** No claim of subjective experience, consciousness, or unbounded general autonomy is made.

---

## 1. Executive Summary & What Changed from `Continuum-F v2` to `v3`

Campaign 13 established hardened `Continuum-F v2` as a race-free, event-driven GPU substrate, but our early Campaign 14 audit identified six gaps separating v2 from a genuinely developing computational individual: (1) `observe(x, y)` required pre-packaged supervised pairs and routed using target `y`; (2) episodic anchors `anc_x/anc_y` were write-only; (3) parallel transport was one-way (`src -> dst`) and locked in premature unconverged lenses with $SO(2)$ centralizer ambiguity; (4) `doubt[k]` was a write-only scalar; (5) capacity exhaustion was fail-closed only; and (6) `cf_kernels.cu` had reached 798 lines while `MoRNN64` was an affine mixture rather than a real recurrent/SSM baseline.

**`Continuum-F v3`** addresses all six within a single coherent, modular GPU medium (splitting `cf_kernels.cu` into three focused files, each `< 430` lines: [`cf_sensory_kernel.cu`](../c13/core/cf_sensory_kernel.cu), [`cf_endo_kernel.cu`](../c13/core/cf_endo_kernel.cu), and [`cf_commit_kernel.cu`](../c13/core/cf_commit_kernel.cu)):
1. **Streaming Prospective Experience & Sealed Multi-Branch Belief (`observe_stream(z_t)`):** Forms transitions $(z_{t-1}, z_t)$ natively from raw situated streams, maintains a norm-bounded continuous cross-chart trajectory state `h_live[D]`, and produces strictly read-only **sealed prospective forecasts** (`sealed_prospective_forecast_ro`) BEFORE seeing $z_{t+1}$.
2. **Immutable Grounded Episodic Anchors (`N_ANC = 32`) + Centralizer-Invariant Retrospective Reinterpretation in Pure Silence:** Each chart preserves immutable raw centered occurrences `(dx, dy = y - c_k)` (never subtracting mutable `b_k`, never overwritten in silence). Converging bridges transport lenses **bidirectionally** ($C$ forward and $C^\top$ backward, weighted by `1 - tension`). Gated by active-subspace resonance ($\|P_{Q_k} q\| > 0.55$, rejecting untransported/sham lenses), mean-centered anchor residuals undergo **split-half cross-validated James-Stein subspace shrinkage** (`0.70 Q_k u + 0.30 v_diff` fit on first half, scored unbiased on held-out second half via scale-invariant Fisher discriminant $S_{\text{bimodal}}$, Gaussian null $\approx 1.75$). Triggering spawns a `ROLE_FIBER_TWIN` with **`grounded = 0`** in pure silence via Phase-1/Phase-2 `spawn_claimed` CAS — strictly separating endogenous hypotheses from directly observed facts until confirmed (`grounded: 0 -> 1`).
3. **Consequential Epistemic Doubt, Native Inquiry & Fallible-Source Vigilance:** `doubt[k]` modulates plasticity/stiffening (with a `0.45` operator stiffness floor for established twins and decoupled `b_k` vs `U_k` updates so autoregressive branch shifts do not distort $U_k$'s spectrum) and drives native inquiry urgency $U_{\text{inq}}(k) = d_k (1 - \text{ref}_k) \|\hat{y}_1 - \hat{y}_2\|$ (`extract_native_inquiry_ro`). `RESP_UNAVAILABLE` preserves doubt while raising `refractory[k]` (legitimate waiting / stopping nagging); direct grounded outcomes update learned `source_cred[0..7]` to reject deliberately misleading sources.
4. **Safe Redundancy-Sensitive Consolidation:** Under finite capacity, merges unreferenced, low-doubt, non-twinned redundant empirical charts while strictly preserving rare twinned exceptions and live bridge references (failing closed if no safe merge exists).

---

## 2. Reference Individual Biography: `CF3-Child-01` (`gpu1` RTX 5060 Ti, `K=4,096`)

Evidence: [`docs/campaign14_evidence/biography_child01.jsonl`](campaign14_evidence/biography_child01.jsonl) (`seed=140401`, `D=64, R=8, N_ANC=32`, real-time 1 Hz passive physical-time closed silence: **`903.5 s` wall time, `900 s` physical time**, `all_finite=1` throughout, final `"CF01" v3` cold-restart: **`0` byte mismatches, `max_diff = 0.000e+00`**).

| Chapter | Wall / Phys | Active Charts (`emp/gtw/rtw/int`) | `q_len` | Meadow `M` | River `R` | Clear `C` | Orch `O` | Native Inquiry (`u`) | Cred `(T, L)` | Key Developmental Event |
|---|---:|---|---:|---:|---:|---:|---:|---|---|---|
| `Ch01_Meadow_Early` | `0.3s / 0s` | `1 (1/0/0/0)` | `13` | `0.0213` | `0.1468` | `0.1105` | `0.1172` | `OFF (0.00)` | `0.65, 0.65` | Preserves 32 raw grounded anchors; unsplit under nuisance |
| `Ch02_Quiet_Clearing` | `0.4s / 0s` | `2 (2/0/0/0)` | `22` | `0.0213` | `0.0533` | **`0.0013`** | `0.1069` | `OFF (0.00)` | `0.65, 0.65` | Consolidates calm locale; refrains from inquiry |
| `Ch03_Noisy_Canyon` | `0.5s / 0s` | `3 (3/0/0/0)` | `31` | `0.0213` | `0.1755` | `0.0013` | `0.1144` | `OFF (0.00)` | `0.65, 0.65` | Zero false splits & zero inquiries on Noisy TV |
| `Ch04_Riverbank_PreSil` | `0.9s / 0s` | `5 (4/1/0/0)` | `48` | `0.0213` | **`0.0148`** | `0.0013` | `0.1102` | **`ON (0.78)`** | `0.65, 0.65` | Grounded contradiction bifurcates; native inquiry raised |
| `Ch05_First_Silence` | `151.1s / 150s` | `7 (4/1/0/2)` | **`0`** | `0.0213` | `0.0148` | `0.0013` | `0.1102` | `ON (0.78)` | `0.65, 0.65` | `854` endo rounds, 2 bridges, `144s` 0 Hz quiet (`0` wakeups) |
| `Ch06_MeadowRet_Inquiry` | `151.3s / 150s` | `8 (4/2/0/2)` | `37` | **`0.0135`** | `0.0137` | `0.0013` | `0.1237` | **`OFF (0.00)`** | `0.70, 0.65` | Meadow splits (`-36.6%` MSE); inquiry resolves & quiets |
| `Ch07a_Orchard_Init` | `151.5s / 150s` | `10 (5/3/0/2)` | `54` | `0.0135` | `0.0137` | `0.0013` | **`0.0096`** | `ON (1.19)` | `0.70, 0.65` | Acquires delayed-cue Orchard contradiction |
| `Ch07b_Orchard_Reversal` | `151.6s / 150s` | `10 (5/3/0/2)` | `54` | `0.0135` | `0.0137` | `0.0013` | **`0.0086`** | `ON (0.72)` | `0.70, 0.65` | Adapts through rule reversal; zero forgetting of Ch1–Ch4 |
| `Ch08_Second_Silence` | `301.8s / 300s` | `13 (5/3/0/5)` | **`0`** | `0.0135` | `0.0137` | `0.0013` | `0.0086` | `ON (0.72)` | `0.70, 0.65` | 3 additional bridges discovered in silence; settles to 0 Hz |
| `Ch09–Ch12_Expand_Sil` | `903.3s / 900s` | **`36 (13/5/0/18)`** | **`0`** | **`0.0135`** | **`0.0137`** | **`0.0013`** | **`0.0086`** | `ON (0.72)` | `0.70, 0.65` | 8 new locales + 13 more bridges; **0.0000 forgetting** across 15m |

> [!NOTE]
> **Honest Individual-Level Fork Finding (`gpu0`, `docs/campaign14_evidence/c14_boundary_and_fork_gpu0.json`):** Direct counterfactual forking of `CF3-Child-01`'s live `Ch04` checkpoint (`seed=140401`, `K=4096`) revealed that on this specific seed, `Riverbank` bridged to `Clearing` rather than directly to `Meadow` during `Ch05` (`pre-ret Meadow |cos| = 0.004`), and `Ch06`'s `-36.6%` Meadow improvement on `CF3-Child-01` was primarily driven by passive `trace_err` relaxation during the 150s rest (whereas matched-passive-time population testing in `E1a` below isolates a genuine **`-18.8%` to `-19.8%` endogenous silence effect** on `11/12` seeds!). Preserving this individual-level discrepancy honestly is a core discipline of Campaign 14.

---

## 3. Prospective Fresh-Seed Confirmation (`n = 12` Fresh Seeds, `seed_base = 145001`, `gpu0`)

Evidence: [`docs/campaign14_evidence/c14_prospective_confirm_n12_gpu0.json`](campaign14_evidence/c14_prospective_confirm_n12_gpu0.json) (all seeds strictly disjoint from exploratory development seeds `141001..141186`).

### 3.1 Streaming Prospective Prediction vs. Matched-Capacity Recurrent & SSM Baselines (`E2`, `n = 12`)
All three learners consume the exact same raw situated stream $z_0, z_1, \dots$ and seal prospective forecasts BEFORE seeing $z_{t+1}$. (`OnlineGRU64`: `28,928` params; `OnlineLinearSSM64`: `12,544` params.)

| Metric (Lower is Better) | `Continuum-F v3` | `OnlineGRU64` (28.9k p) | `OnlineLinearSSM64` (12.5k p) | `CF v3` Advantage |
|---|---:|---:|---:|---|
| **Clearing Retention MSE** (after all intervening eras) | **`0.00126`** | `0.00359` | `0.00848` | **`2.85×` GRU / `6.73×` SSM** |
| **Riverbank Sealed Prospective MAP MSE** (delayed cue) | **`0.01140`** | `0.02253` | `0.01802` | **`1.98×` GRU / `1.58×` SSM** |
| **Riverbank 2-Branch Coverage MSE** (both branches) | **`0.01400`** | `0.03239` | `0.03723` | **`2.31×` GRU / `2.66×` SSM** |
| **Meadow Retention Coverage MSE** | **`0.01863`** | `0.02336` | `0.02901` | **`1.25×` GRU / `1.56×` SSM** |
| **Orchard Mid-Childhood Rule Reversal Prospective MSE** | **`0.01071`** | `0.01861` | `0.01572` | **`1.74×` GRU / `1.47×` SSM** |

### 3.2 Matched-Prefix Siblings: Endogenous Silence & Retrospective Reinterpretation (`E1a` & `E1b`, `n = 12`)

| Experiment (Imperfect Conjugacy: `damping_mismatch = 0.03`) | `FULL_V3` | `NO_RETRO_ABLAT` | `PASSIVE_ONLY` | `NO_SILENCE` | Status |
|---|---:|---:|---:|---:|---|
| **`E1a` Post-Return Meadow MSE** (Autoregressive stream) | **`0.01679`** (`11/12` split) | `0.01679` | `0.02093` | `0.02067` | **`reproduced`** (`-18.8%` vs `NO_SIL`, `-19.8%` vs `PASSIVE`, `0` false Canyon/Clearing splits) |
| **`E1b` Pre-Return Retro Twin (`grounded=0`, 0 new obs of A)** | **`2/12`** (`0.01288` MSE, `cos=0.304`) | `0/12` (`0.01366`, `cos=0.164`) | `0/12` (`0.01366`) | `0/12` (`0.01366`) | **`partial`** (selective pre-return split with `0/12` controls; `T6` `q_cos=0.911`) |

### 3.3 Native Epistemic Inquiry, Fallible-Source Vigilance & Finite-Capacity Consolidation (`E3` & `E4`, `n = 12`)
- **`E3` Native Epistemic Inquiry & Vigilance (`reproduced`, `n=12`):**
  - Legitimate refraining on Calm Clearing & Noisy Canyon: **`12/12` (`100%`)**.
  - Native inquiry emission on Riverbank contradiction: **`12/12` (`100%`)**, native `query_align = 0.8678`.
  - Unavailable sensor (`RESP_UNAVAILABLE`) stops nagging while preserving doubt: **`12/12` (`100%`)**.
  - Learned source credibility after direct grounded verification: **Truthful `src0 = 0.788` vs. Misleading `src2 = 0.162` (`4.86×` separation)**.
- **`E4` Redundancy-Sensitive Consolidation under Tight `K = 8` (`reproduced`, `n=12`):**
  - Safe redundant merges: **`48`**, capacity exhaustion events: **`0` vs `1,920`** (`FailClosed`), rare twinned exceptions preserved: **`12/12` (`100%`)**, contradiction MSE: **`0.00138` vs `0.01472` (`10.67×`)**.

---

## 4. Boundary Mapping, Scale Profiling, Integrity & Honest Negative Results

1. **M5 Pro Split-Half Retrospective ROC Sweep (`6,000` trials):** At `N_ANC = 32`, achieves **`500/500 TP (100.0%, cos=0.983/0.959/0.910)`** across `nuis = 0.14 / 0.22 / 0.32` (noise norm up to `2.56 = 4×` signal), with **`0/500` `FLAT_FP`** and **`0–1/500` (`0.0–0.2%`) `NOISY_TV_FP`**.
2. **Exact Spectral/Damping Mismatch Bridge Boundary (`gpu0`, `Part A + Exp 5b`):** Bridges form reliably (`4/4`) up to `mismatch = 0.25` (`sig_dist2 < 0.14`) and **abstain fail-closed (`0/4`)** at `mismatch >= 0.30` (`sig_dist2 = 0.3291 -> 1.5081`).
3. **Honest Negative / Partial Findings:**
   - **Autoregressive constant-drift absorption (`E1a`):** A 5-step constant drift $\pm v$ inside an autoregressive episode is partially absorbed into the linear operator $U_k$, attenuating pre-return anchor residuals below `gap > 0.70` (`0/12` pre-return retro splits in `E1a`, though silence still delivers `-18.8%` to `-19.8%` post-return gain).
   - **2-Hop Transitive Silence Transport (`Exp 5a`, `C -> B -> A`, `n=6`):** Partial 2-hop lens transfer reached `A` on `3/6` seeds (`A_QA_align = 0.428–0.481`, `A_lw = 0.369`), attenuating below the conservative `0.55` subspace resonance gate (`0/6` 2-hop retro spawns). Multi-hop transitive composition remains an open frontier.
   - **Real-world high-D (`D=256+`) sensory organ streams** and **local $O(\text{deg})$ sensory routing** remain open for Campaign 15.
4. **`K = 16,384` Scale Profile (`gpu0`, `N_ANC = 32`):** `400` obs = `440.1 ms` (`1.10 ms/obs`), `300` endo rounds = `324.6 ms` (`1.08 ms/round`, **`99.99%` of candidate units skipped**), `"CF01" v3` save = `281.6 ms`, load = `238.1 ms`.
5. **Integrity & Non-Regression:**
   - [`cf_test_integrity`](../c13/runtime/cf_test_integrity.cpp) (`gpu1`): **`28 PASS, 0 FAIL`** (all 20 hardened v2 concurrency/mid-queue separate-process checkpoint tests + `T6` pure-silence retrospective `grounded=0` hypothesis spawn [`q_cos = 0.911`] + `T7` native inquiry/refractory/`CF01 v3` 0-byte-mismatch checkpointing).
   - [`cf_causal_suite`](../c13/runtime/cf_causal_suite.cpp) (`gpu0`, `n=2`): All C13 Suite A phenomena preserved (`Soft Retro MSE 0.0312 -> 0.0002`, `Hard H^1!=0 Doubt 0.000 -> 0.950`, `ContraBoth 0.00267 vs 0.01505`, `FLAT/NOISY_TV FP = 0/2`).

---

## 5. Answering the Charter's Closing Question

> *What can this particular individual now understand, question, reinterpret or learn differently because of its own history, and what has that history made possible for its future?*

Because of its own accumulated history, a `Continuum-F v3` individual now:
- **Understands streaming experience prospectively without erasing the past:** beats matched-capacity `OnlineGRU64` and `OnlineLinearSSM64` on retention (`2.85×–6.73×`), delayed-cue prospective prediction (`1.58×–1.98×`), and mid-childhood rule reversals (`1.47×–1.74×`), holding zero forgetting across 15 minutes and 36 active charts in `CF3-Child-01`.
- **Reinterprets earlier preserved experiences during genuine silence:** preserves immutable raw grounded anchors (`grounded = 1`), discovers approximate cross-domain bridges (`mismatch <= 0.25`), transports lenses backward in time ($C^\top$), and selectively synthesizes `grounded = 0` retrospective hypotheses in pure silence (`T6`, `E1b`) or accelerates post-return discovery (`-18.8%` to `-19.8%` in `E1a`), then settles to literal 0 Hz earned quiet (`144s` continuous rest, `0` spurious wakeups in `CF3-Child-01`).
- **Questions selectively, waits when unanswered, and learns who to trust:** natively refrains on calm/Noisy-TV locales (`12/12`), emits targeted distinguishing queries (`align = 0.868`) when genuinely ambiguous (`12/12`), stops nagging when answers are unavailable (`12/12`), and down-weights deliberately misleading sources (`0.162` vs `0.788`) when contradicted by direct grounded experience.

**Next Research Questions for Campaign 15:** (1) Overcoming 2-hop transitive attenuation (`C -> B -> A`) via path-composed bridge chaining; (2) Grounding `Continuum-F v3` on real cached vision/text organ streams (`D = 256+`); (3) Replacing global sensory scan with $O(\text{deg})$ local routing for $K = 10^5+$; and (4) Separating autoregressive operator drift from persistent latent-state bias.

---

## 6. Reproducibility Manifest

```bash
# Build all modular Continuum-F v3 targets (zero edits to v4/)
export PATH="/usr/local/cuda/bin:$HOME/.local/bin:$PATH"
make -f c13/Makefile clean && make -f c13/Makefile -j4

# 1. Integrity & v3 concurrency/retro/inquiry/checkpoint regression (28/28 PASS)
rlease acquire gpu1 && /tmp/c13_build/cf_test_integrity --gpu 1; rlease release gpu1

# 2. Prospective fresh-seed confirmation (n=12, E1a/E1b/E2/E3/E4 vs OnlineGRU64 & OnlineLinearSSM64)
rlease acquire gpu0 && /tmp/c13_build/cf_childhood_eval --gpu 0 --seeds 12 --seed-base 145001 \
  --out /tmp/c14_prospective_confirm_n12_gpu0.json; rlease release gpu0

# 3. Reference Individual CF3-Child-01 (15m real-time childhood, K=4096)
rlease acquire gpu1 && /tmp/c13_build/cf_first_childhood --gpu 1 --K 4096 --seed 140401 \
  --silence-sec 150 --out-dir /tmp/c14_child01; rlease release gpu1

# 4. Boundary sweep, Child-01 counterfactual forks & K=16,384 profile
rlease acquire gpu0 && /tmp/c13_build/cf_boundary_and_fork --gpu 0 \
  --child-ckpt /tmp/c14_child01/child01_ch4_pre_silence.cf01 \
  --out /tmp/c14_boundary_and_fork_gpu0.json; rlease release gpu0
```
