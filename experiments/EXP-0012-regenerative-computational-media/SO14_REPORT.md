# EXP-0012 SO-14 — Final Scientific Report: Temporal Validity, Live Nonlinguistic Organ Falsification, Loop Forensics & Metal GPU Phase-Multiplexing

- **Charter:** [Issue #75](https://github.com/olostan/SynapticContinuum/issues/75) (including the 2026-12-13 Open Parallel Research Portfolio Amendment)
- **Branch:** `experiment/exp-0012-so14-temporal-validity` (single research PR; never self-merged)
- **Base `main` SHA:** `13b7e5d` (verified at launch)
- **Strict 2-Commit Prospective Provenance (`0` post-freeze edits to any frozen source/spec path across all 5 waves):**
  - **Track A Wave 1 (Temporal Validity, 8 Arms, Full Joint Byte-Hash Ckpt):** Freeze `37c56fe` $\to$ Sealed Results `aa49ed6` (+ `fe63822` verifiable `4/4` ckpt audit JSON)
  - **Track C (C1 Loop Forensics + C2 M5 Pro Metal GPU `I30` Phase Field):** Freeze `1fad4a1` $\to$ Sealed Results `01343a4`
  - **Track A Wave 2 (Grounded Epistemic Caution `I32`, `K=3` vs `K=1`, OOD Timing):** Freeze `02f6b6e` $\to$ Sealed Results `cd311d0`
  - **Track A Wave 3 (Zero-Saturation Exact-L2 Symmetric Double-Dissociation Transplant):** Freeze `4f65bd7` $\to$ Sealed Results `fe63822`
  - **Track B (Live Frozen-Model Continuous-Ingress Pilot & 4-Rung Causal Ladder):** Freeze `880236e` $\to$ Sealed Results `fcb0aa0`
- **Clock, Resources & Justified Early Stop (`$0.00` Cloud Spend):**
  - `T0 = 2026-12-13T11:05:15-08:00` (6h budget, hard deadline `17:05 PST`). Stopped cleanly after ~50 minutes by scientific judgment upon completing 5 sealed prospective waves across all 3 tracks + an independent adversarial scientific audit + Wave 3 resolution of Wave 1's sham clipping confound (preserving next-stage questions for SO-15 rather than manufacturing ad-hoc runs; see `SO14_DECISION_LOG.md`).
  - **Private 2-Node Fleet:** **M5 Pro** (18c, 64 GiB RAM, Apple `clang++ -O3 -std=c++20`, Apple M5 Pro Metal GPU via runtime shader compilation `194–195 GB/s`) + **x299** (i9-10920X 24t, 58 GiB RAM, `g++ 15.2.0`, NVIDIA RTX 3080 Ti `cuda:0` + RTX 3060 `cuda:1`, `/mnt/work/sc13_venv`, local HF cache). Lenobox & Gamian unreachable via SSH.
  - **Operational Scope Note:** Terms such as *epistemic caution*, *temporal validity*, *volatility*, and *phase multiplexing* are strictly operational labels for bounded dynamical variables in C++20/Metal simulations and frozen LLM hidden states. **No claim of consciousness, subjective feeling, universal law, or complete autonomous cognition is made.**

---

## 1. Adversarially Reconciled Scientific Synthesis (Established vs Partial vs Falsified)

Every preregistered hypothesis below was independently audited by an Adversarial Scientific Reviewer against the raw committed JSONs before drafting this report. All narrow misses, falsifications, and confounds are reported explicitly.

### 1.1 Track A — Temporal Validity, Experiential Reevaluation & Endogenous Curiosity (`I29`, `I32`)

**Wave 1 (`37c56fe -> aa49ed6` + `fe63822`, `n = 16` pooled M5 Pro + x299, `T = 9,000`, 8 paired arms):**
- **`H-A1` (Engineering & Full Joint Byte-Hash Persistence): PASS.** `16/16` finite across all 8 arms; `4/4` separate-OS-process `ckpt_save -> ckpt_resume` runs (`120201, 120202` M5 Pro; `120209, 120210` x299) matched uninterrupted runs bit-for-bit on a **FULL joint FNV-1a byte-hash** covering every field of `SC14TemporalOrganism + TemporalMicrocosmWorld + Rng64 + pending action` (`track_a_w1_ckpt_audit.json`, zero omitted fields).
- **`H-A2` (Escaping Avoidance Without Forgetting's Reckless Hazard Cost): NARROW MISS / PARTIAL.** `SC14_M1_LATENT_CTX` passed Era-B `V1` recovery over `NO_REEVAL_PERSIST` (`+0.3553 >= +0.25`) and stationary hazard safety over `ORDINARY_FORGETTING` (`0.0312` vs `0.2308`, `7.4x` safer), **but narrowly missed** the preregistered `+3.00` `net_homeo` floor over `ORDINARY_FORGETTING` at `+2.908` (`-5.659` vs `-8.567`), and trailed `NO_REEVAL_PERSIST` (`-2.45`) on raw `net_homeo`.
- **`H-A3` (Piray & Daw Stochasticity vs Volatility): PASS ON `SC14_M2_DUAL_TRACE`; NARROW MISS ON `M1`.** `M2` (sign-consistent surprise autocorrelation) passed (`In_V/In_N = 2.18x`, `In_V/In_S = 2.19x >= 1.5x`, `stat_fa_insp = 0.164` vs `FIXED_AGE 0.604`). `M1` passed `V/S = 2.21x` and `stat_fa_insp = 0.074` (`8.2x` below `FIXED_AGE`), but missed `V/N >= 1.5x` at `1.444x`.
- **`H-A4` (Physical Quiet Pause vs Experiential Flux): PASS.** `SC14_M1` (`PauseU = -0.001` vs `FluxU = 0.007`) and `SC14_M2` (`0.000` vs `0.012`) separated quiet silence from experiential transitions, whereas `FIXED_AGE_TIMER` drifted identically (`0.105 / 0.105`, ratio `1.000`).
- **`H-A5` (Wave 1 Post-Shift Causal Transplant): FALSIFIED (Sham Saturation Confound Caught by Audit).** Bisecting along sparse `pat_s_tx` saturated `u_unc` at `1.0` on `7/16` M1 and `9/16` M2 roots (`mean tx_l2_err = 0.438 / 0.630`, max `1.915 >= 1e-3`). Stratifying M1's exact roots (`n=9`) gave `sh-tr = +34.0 <= 50`. **Wave 1 `H-A5` is recorded as FALSIFIED** and prospectively resolved in Wave 3.
- **`H-A6` (Normative Comparator Honesty):** Normative `BAYES_VOL_BANDIT` (`NetH = -0.19`, `HazCst = -5.97`, `B_V1E = 0.477`, `A2_V2E = 0.724`) decisively beat both Wave 1 native arms.

**Wave 2 (`02f6b6e -> cd311d0`, `n = 16` pooled M5 Pro + x299, `T = 9,000` + OOD `T = 6,000`, 7 paired arms):**
- **`H-A2.1` (Grounded Epistemic Caution `I32`): PASS.** Gating risk-adjusted `INSPECT`-first caution on native sensory-valence grounding (`||w_sens_val||_2 > 0.35`, zero host labels) improved `SC14_W2_UNIFIED` over `SC14_W2_NO_CAUT` by **`+9.93 NetH`** (`-3.61` vs `-13.54`), reduced hazard cost by **`2.43x`** (`-7.76` vs `-18.85`), cut stationary false-alarm `INSPECT` by `2.4x` (`0.155` vs `0.371`), and cut stationary hazard `ENGAGE` by **`7.5x`** (`0.025` vs `0.187`; **`13.7x` safer than `ORDINARY_FORGET 0.342`**).
- **`H-A2.2` (`K=3` vs `K=1` Latent-Context Necessity & Era-A Preservation): PASS (with small oracle-probe magnitude caveat).** `SC14_W2_UNIFIED (K=3)` beat `SC14_W2_NO_CTX_K1 (K=1)` on `eraB_v1_eng` (`+0.275 >= +0.15`) and `eraA2_v2_eng` (`+0.210 >= +0.15`), and preserved positive `eraA_preserved_gap = +0.0180` in Context 0 at the end of Era B (vs `K=1 = 0.000` and `ORDINARY_FORGET = -0.0329`). *Caveat:* `+0.0180` is modest (~1.1% of weight range) and probed via `forced_ctx = 0` rather than autonomous reinstatement; `K=1` edged `UNIFIED` on raw `NetH` (`-3.05 vs -3.61`) by remaining more avoidant.
- **`H-A2.3` (Piray & Daw Noise Rejection Trade-Off): PARTIAL.** `SC14_W2_UNIFIED` achieved `In_V/In_N = 2.26x >= 1.4x`, **but did not beat `SC14_W2_NO_SIGN`** (`2.28x`), which also edged `UNIFIED` on `NetH` (`-2.16 vs -3.61`) and `A2_V2E` (`0.319 vs 0.222`). Grounded epistemic caution unlocked Piray & Daw separation for *both* volatility rules.
- **`H-A2.4` (OOD Fast-Shift Generalization): PASS.** On unseen 2× faster shift timing (`T=6,000`, zero retuning), `SC14_W2_UNIFIED` (`-3.11`) and `NO_SIGN` (`-3.90`) beat `NO_CAUT` (`-10.62`), `FIXED_AGE_TIMER` (`-10.89`), and `ORDINARY_FORGET` (`-12.59`), nearly matching normative `BAYES_VOL_BANDIT` (`-3.03`, gap `-0.08`). On standard-regime `NetH`, normative `BAYES_VOL_BANDIT` (`+1.27`) still led all native arms.

**Wave 3 (`4f65bd7 -> fe63822`, `n = 16` pooled M5 Pro + x299, `120501..120516`):**
- **`H-A3.1` (Zero Saturation Confound): PASS (`16/16`).** Capping `target_l2 = min(2.4, 0.85 * min(cap_v1, cap_s))` across mutually disjoint subspaces achieved **`max_l2_err = 0.000000`** across **16/16 roots on ALL 3 arms** (`16/16` finite).
- **`H-A3.2` (Symmetric Double-Dissociation Causal Specificity): PASS ON `SC14_M2_DUAL_TRACE`; PARTIAL ON `M1`.**
  - **`SC14_M2_DUAL_TRACE`:** Target `V1` `828.8 -> 502.2 (-326.6t)` vs `SHAM_S = 871.3 (+42.5t, 0% false accel)`; Orthogonal `S` `862.1 -> 286.7 (-575.4t)` vs `TRANS_V1 = 930.0 (+67.9t, 0% false accel)` — **clean symmetric double dissociation with `0.000000` L2 error**.
  - **`SC14_M1_LATENT_CTX`:** Target `V1` `1066.3 -> 492.7 (-573.6t)` vs `SHAM_S = 1024.1 (-42.2t, 7.4% < 20%)`; Orthogonal `S` `955.7 -> 310.2 (-645.5t)` vs `TRANS_V1 = 812.2 (-143.5t, 22.2%` — narrowly above the `< 20%` crosstalk sub-clause by `2.2%`).
  - **`FIXED_AGE_TIMER` (Null Control):** `< 14` ticks shift on both `V1` and `S` (`< 30` floor).

---

### 1.2 Track B — Live Frozen-Model Continuous-Ingress Pilot (`I26`, `I18`, `I19`, `I24`)

**Sealed Cross-Family Replication (`880236e -> fcb0aa0`, `n = 8`, `120301..120308`, x299 `Qwen/Qwen3-4B` `cuda:0` + `HuggingFaceTB/SmolLM2-1.7B-Instruct` `cuda:1`, `bf16`):**
- **`H-B1` (Live Continuous-Ingress Feasibility): CLEANLY FALSIFIED ACROSS BOTH MODEL FAMILIES.** Few-shot (`C=28`, strictly entity-disjoint `U=12`) cross-family `L0` `inputs_embeds` (`input_ids=None`, intermediate `L83%` readout, zero `lm_head`) failed to beat `ADAPTER_ONLY_NO_LLM` and `STATIC_RETRIEVAL_k1` in both families (`Qwen3-4B`: `LIVE_BRIDGE = 0.3958, C_ONLY = 0.2917` vs `ADAPTER_ONLY = 0.4062` & `RETRIEVAL = 0.5208`; `SmolLM2-1.7B`: `LIVE_BRIDGE = 0.3125, C_ONLY = 0.3021` vs `ADAPTER_ONLY = 0.3750`, `SCRAMBLED = 0.3438`, & `RETRIEVAL = 0.3958`).
- **`H-B2` (4-Rung Causal Degradation Ladder): PASS.** Both families replicated the exact bottleneck decomposition:
  1. `TEXT_PROMPT_REFERENCE` (`L83%` ridge `C->U`): **`0.6667`** (`Qwen3-4B`) / **`0.6667`** (`SmolLM2-1.7B`).
  2. `TRUE_L0_CARRIER` (`input_ids=None`, oracle mean-pooled L0 + carrier): **`0.5000`** / **`0.5833`** (`-8.3..-16.7 pp` from multi-subword collapse).
  3. `TRUE_L0_BARE` (no carrier framing): **`0.3333`** / **`0.3333`** (`-16.7..-25.0 pp` from loss of task-eliciting attention framing).
  4. `BRIDGE_8K_CARRIER` (`8,000` shared disjoint vocab words, cross-family L0→L0 ridge): **`0.4167`** (`cos_U = 0.4423`) / **`0.0833`** (`cos_U = 0.3552`) — proving frozen `L0` token manifolds are too sharp/non-isometric across families for linear continuous ingress.
- **`H-B3` (Post-Withdrawal Retention & Defeasibility): PASS ON `Qwen3-4B`; PARTIAL ON `SmolLM2-1.7B`.** Single-exposure post-withdrawal retention (`organ = None`) reached `0.6667` (`Qwen3-4B`) and `0.6687` (`SmolLM2-1.7B`) vs `0.2500` `NO_ORGAN` (`+41.7 pp >= +25 pp`). Provisional verification slashed trust to `0.050–0.095` on weak/misleading organs, preventing below-chance poisoning on `Qwen3-4B` (`0.2500` vs `0.0833`, `+16.7 pp`), while tying `0.2500 vs 0.2500` on `SmolLM2-1.7B`.

---

### 1.3 Track C — Open Scientific Exploration (`I30`, `I31`)

**Track C1 — SO-13 W2 Loop Forensics (`1fad4a1 -> 01343a4`, `n = 16` pooled M5 Pro + x299, `120101..120116`, `T = 4,000`):**
- **`H-C1.1` (Sham Elimination): PASS.** Confirmed SO-13's sham confound (`ORIG_SHAM maxShErr = 2.64`); exact same-subspace `R_deep` bisection achieved `shamErr <= 1e-6` (`16/16` finite).
- **`H-C1.2` (Interrupter-Capture Rescue): PASS.** `C1_FIX1_UFAC_GATE` kept `maxWR = 0.0166 < 0.05` while lifting `RSp` by `+0.185` (`0.046 -> 0.231`, `5.0x`) and `cPost` by `+0.178` (`0.187 -> 0.366`); `C1_FIX1_AND_FIX2` flipped negative resumption (`-0.107`) to positive (`+0.016`) with `BvH = 0.390`.
- **`H-C1.3` (Honest Rate-Coded Boundary): CONFIRMED.** In all 5 exact-sham arms, `CH_S > CH_I` (`0.50–0.69` vs `0.31–0.56`), confirming that positive rate-coded `R_deep` with global inhibition remains structurally prone to large-angle sham drift.

**Track C2 — M5 Pro Metal GPU `I30` Phase-Multiplexed Complex-Valued Continuum (`1fad4a1 -> 01343a4`, `n = 8`, `120101..120108`, `T = 2,000`):**
- **`H-C2.1` (Parity & Bandwidth): PASS.** At `N = 1024`, Metal GPU achieved `0.0766 s` (`110.2 GB/s`, **`18.8x`** vs 1T CPU, **`6.3x`** vs 4T CPU) with CPU↔Metal `max_abs_diff = 2.98e-7 < 1e-5`. At `N = 4096` (`134.2 GB` traffic), Metal GPU sustained **`193.9–195.2 GB/s`** (`0.69 s/run`, `8/8` finite, `R_decoy = 0.000`).
- **`H-C2.2` (Multi-Hypothesis & Interruption Survival): PASS.** On both `DISJOINT_ORTHOGONAL` and `ADV_SAME_PHASE_INT`, `PHASE_COMPLEX` preserved both hypotheses across a 1.6× exogenous interrupter and 650 quiet ticks (`POST_cA = 1.000, POST_cB = 1.000, |sin(dθ_AB)| = 0.866, 120.0 deg` 3-way multiplexing, `R_decoy = 0.000`), while `RATE_CONTROL` suffered complete wipeout (`0.000 / 0.000`).
- **`H-C2.3` (Honest Overlap Boundary): CONFIRMED.** Under `OVERLAP_25PCT` (25% 3-way shared hub), positive real Hebbian `W` acted as a Kuramoto synchronizing bridge collapsing phase separation (`|sin(dθ_AB)| = 0.113`, `POST = 0.800 / 0.748`, private cores `1.00/1.00`), while `RATE_CONTROL` fused A, B, and I into one undifferentiated blob (`0.946/0.946`). *Scope caveat:* Static outer-product `W`, zero online plasticity or actions.

---

## 2. Quantitative Summary Tables (All Sealed Pooled Results)

### 2.1 Track A Wave 1 (`37c56fe -> aa49ed6`, `n=16` Pooled) & Wave 2 (`02f6b6e -> cd311d0`, `n=16` Pooled)
| Wave / Arm (`n=16` Pooled) | `NetH` | `HazCst` | `B_V1E` | `A2_V2E` | `In_S / In_N / In_V` | `StatI / StatE` | `PauseU / FluxU` or `EraA_G / OOD` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **W1** `SC14_M1_LATENT_CTX` | `-5.66` | `-12.51` | `0.355` | `0.508` | `0.106 / 0.161 / 0.233` | `0.074 / 0.031` | `-0.001 / 0.007` |
| **W1** `SC14_M2_DUAL_TRACE` | `-6.70` | `-10.54` | `0.039` | `0.398` | `0.106 / 0.106 / 0.232` | `0.164 / 0.043` | `0.000 / 0.012` |
| **W1** `NO_REEVAL_PERSIST` | `-2.45` | `-5.04` | `0.000` | `0.000` | `0.000 / 0.000 / 0.000` | `0.000 / 0.008` | `0.000 / 0.000` |
| **W1** `ORDINARY_FORGETTING` | `-8.57` | `-19.37` | `0.682` | `0.573` | `0.000 / 0.000 / 0.000` | `0.000 / 0.231` | `0.000 / 0.000` |
| **W1** `FIXED_AGE_TIMER` | `-12.23` | `-13.41` | `0.413` | `0.669` | `0.529 / 0.537 / 0.505` | `0.604 / 0.118` | **`0.105 / 0.105`** |
| **W1** `BAYES_VOL_BANDIT` | **`-0.19`** | **`-5.97`** | `0.477` | `0.724` | `0.153 / 0.187 / 0.198` | `0.239 / 0.020` | `0.000 / 0.000` |
| **W1** `PLASTIC_GRU_ONLINE` | `-22.03` | `-7.05` | `0.116` | `0.155` | `0.111 / 0.173 / 0.110` | `0.106 / 0.060` | `0.000 / 0.000` |
| **W2** `SC14_W2_UNIFIED` (`K=3`) | `-3.61` | `-7.76` | `0.393` | `0.222` | `0.201 / 0.148 / 0.334` | `0.155 / 0.025` | `+0.018 / -3.11` |
| **W2** `SC14_W2_NO_CTX_K1` (`K=1`) | `-3.05` | `-5.33` | `0.118` | `0.013` | `0.102 / 0.123 / 0.215` | `0.156 / 0.025` | `0.000 / -3.20` |
| **W2** `SC14_W2_NO_SIGN` | `-2.16` | `-6.49` | `0.342` | `0.319` | `0.162 / 0.129 / 0.293` | `0.172 / 0.022` | `+0.020 / -3.90` |
| **W2** `SC14_W2_NO_CAUT` | `-13.54` | `-18.85` | `0.526` | `0.546` | `0.342 / 0.382 / 0.468` | `0.371 / 0.187` | `-0.009 / -10.62` |
| **W2** `ORDINARY_FORGET` | `-19.44` | `-28.97` | `0.688` | `0.563` | `0.000 / 0.000 / 0.000` | `0.000 / 0.342` | `-0.033 / -12.59` |
| **W2** `BAYES_VOL_BANDIT` | **`+1.27`** | **`-6.21`** | `0.505` | `0.740` | `0.164 / 0.159 / 0.192` | `0.226 / 0.022` | `0.000 / -3.03` |

### 2.2 Track A Wave 3 Zero-Saturation Double Dissociation (`4f65bd7 -> fe63822`, `n=16` Pooled)
| Arm (`n=16` Pooled) | `Fin` | `max_l2_err` | `V1_Int -> V1_Tr / V1_Shm` | `S_Int -> S_Tr / S_Shm` | Verdict |
|---|---:|---:|---:|---:|---|
| `SC14_M1_LATENT_CTX` | `16/16` | **`0.000000`** | `1066.3 -> 492.7 / 1024.1` (`7.4%`) | `955.7 -> 812.2 / 310.2` (`22.2%`) | Strong V1; `2.2%` S-crosstalk miss |
| **`SC14_M2_DUAL_TRACE`** | `16/16` | **`0.000000`** | **`828.8 -> 502.2 / 871.3` (`0%`)** | **`862.1 -> 930.0 / 286.7` (`0%`)** | **CLEAN SYMMETRIC PASS** |
| `FIXED_AGE_TIMER` | `16/16` | **`0.000000`** | `460.1 -> 461.6 / 473.6` | `291.4 -> 300.2 / 293.7` | Null control PASS (`< 14t`) |

### 2.3 Track B Cross-Family Live Organ Falsification (`880236e -> fcb0aa0`, `n=8` x299)
| Arm (`U = 12` entity-disjoint, chance `0.250`) | `Qwen/Qwen3-4B` (`cuda:0`, `402.1s`) | `SmolLM2-1.7B-Instruct` (`cuda:1`, `412.6s`) | Role |
|---|---:|---:|---|
| `TEXT_PROMPT_REFERENCE` (`L83%` ridge) | **`0.6667`** (logits `0.5000`) | **`0.6667`** (logits `0.2500`) | Ladder Rung 1 (Upper Ref) |
| `TRUE_L0_CARRIER` (`input_ids=None`) | `0.5000` | `0.5833` | Ladder Rung 2 (Subword collapse) |
| `TRUE_L0_BARE` (no carrier) | `0.3333` | `0.3333` | Ladder Rung 3 (Framing loss) |
| `BRIDGE_8K_CARRIER` (8k disjoint vocab) | `0.4167` (`cos=0.442`) | `0.0833` (`cos=0.355`) | Ladder Rung 4 (Cross-family L0) |
| `LIVE_FROZEN_ADAPTER_BRIDGE` / `C_ONLY` | `0.3958` / `0.2917` | `0.3125` / `0.3021` | **Falsified (`H-B1`)** |
| `ADAPTER_ONLY_NO_LLM` / `SCRAMBLED_BRIDGE` | `0.4062` / `0.2917` | `0.3750` / `0.3438` | Attribution controls |
| `STATIC_RETRIEVAL_q_nat_k1` | **`0.5208`** | **`0.3958`** | Non-LLM retrieval baseline |
| `POST_WITHDRAWAL`: `TEXT_REF` vs `NO_ORGAN` | **`0.6667`** vs `0.2500` | **`0.6687`** vs `0.2500` | Single-exposure retention |
| `MISLEADING`: `VERIFY` vs `UNVERIFIED` | **`0.2500`** (`trust=0.050`) vs `0.0833` | `0.2500` (`trust=0.060`) vs `0.2500` | Provisional defeasibility |

---

## 3. Concise Causal-Claim Ledger

| Claim / Area | Observed | Inferred (Scoped) | Alternative / Confound | Intervention / Control | Status |
|---|---|---|---|---|---|
| **Full Joint Persistence (G1)** | `4/4` bit-exact full FNV-1a match (`track_a_w1_ckpt_audit.json`); `194–195 GB/s` Metal GPU (`max_abs_diff = 2.98e-7`). | Zero-omission joint Organism+World+RNG serialization & Metal numerical parity established. | W2 JSON omitted `finite_ok`/per-root fields. | Separate OS process save/resume; CPU↔Metal check. | **ESTABLISHED (engineering seam)** |
| **Temporal Validity & Caution (I29/I32)** | W2 `+9.93 NetH`, `2.43x` lower hazard, `2.26x` V/N, `PauseU ≈ 0`, OOD `-3.11 vs BAYES -3.03`; W3 `max_l2_err=0` double dissociation (`M2 -327t/-575t`). | Local uncertainty `u_unc` causally and selectively steers `INSPECT`; grounded caution + experiential flux beat forgetting and physical timers. | Hardwired `h_phys` outcome threshold & global `||w_sens_val||` norm; `BAYES` still leads standard `NetH`; `EraA_G` (`+0.018`) oracle-probed. | `NO_CAUT`, `K=1`, `FORGET`, `FIXED_AGE`, `BAYES`, W3 exact-L2 sham. | **SCOPED POSITIVE (W1 H-A5 falsified, W3 resolved)** |
| **Live L0 `inputs_embeds` Organ (I26)** | `LIVE_BRIDGE 0.396/0.313` trailed `ADAPTER_ONLY` & `RETRIEVAL`; 4-rung ladder `0.667 -> 0.50–0.58 -> 0.33 -> 0.08–0.42`. | Few-shot cross-family `L0` continuous ingress fails due to subword collapse, framing loss, and L0 non-isometry. | Mid-layer cross-attention / Q-Former or larger calibration sets untested. | `ADAPTER_ONLY`, `SCRAMBLED_LLM`, `RETRIEVAL`, `8K_BRIDGE`, dual families. | **PROSPECTIVELY FALSIFIED (`H-B1`)** |
| **Rate-Coded Loop Forensics (I31)** | `shamErr 2.64 -> 0`, `RSp 4.6x`, `RES +0.016`, `maxWR <= 0.0166`, but `CH_S > CH_I` in 5/5 arms. | Interrupter-capture gating rescues `RSp` without attractors, but rate-coded `R_deep` still fails sham specificity. | Large-angle `nd/2` shift forces any equal-L2 sham in `R_deep` to disrupt `a_d`. | Exact same-subspace `R_deep` bisection sham. | **PARTIAL / NEGATIVE BOUNDARY** |
| **Phase-Multiplexed Field (I30)** | `1.000/1.000`, `120°` multiplexing (`R_decoy=0`) vs `RATE 0.000`; `OVERLAP_25PCT |sin|=0.113`. | Complex shunting oscillators escape rate-coded wipeout on disjoint/same-phase regimes. | Static outer-product `W` (no learning/actions); 25% hub overlap phase-locks. | `RATE_CONTROL`, `R_decoy`, `OVERLAP_25PCT`, `ADV_SAME_PHASE`. | **SCOPED DYNAMICAL POSITIVE + BOUNDARY** |

---

## 4. Roadmap Gate Assessment (Zero Premature Promotions)

All gates remain unchanged from SO-13 (`G1 PROVISIONAL`, `G2 SCOPED / PROVISIONAL`, `G3 PROVISIONAL`, `G4 PARTIAL`, `G5 OPEN`, `G6 NOT ASSESSED`). SO-14 contributes verified full-joint persistence & Metal parity (`G1`), unconfounded causal uncertainty mediation & grounded epistemic caution (`G2`), and a rigorous cross-family falsification of L0 `inputs_embeds` with a 4-rung causal ladder (`G4`).
