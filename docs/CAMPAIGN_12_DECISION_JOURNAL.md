# SynapticContinuum V4 — Campaign 12 Decision Journal

**Campaign:** Campaign 12 — *The Self-Transforming Individual: Endogenous Developmental Viability* ([Issue #128](https://github.com/olostan/SynapticContinuum/issues/128))  
**Branch:** `feat/v4-dev-campaign-12` (branched from verified `main` commit `f316ec89a18c958c26df6f8ac74ad17bfe052f1c`)  
**Window:** 2026-12-28T19:49:36-08:00 → 2026-12-29T03:49:36-08:00 (8h active research; up to 24h managed reference runtime)  
**Active Investigators:** Valentyn (Project Owner), PI (Research Architect), Neon (Autonomous Scientific Co-Investigator, Antigravity)  
**Fleet Used:** `x299` (`gpu0` RTX 3080 Ti `sm_86`, `gpu1` RTX 5060 Ti `sm_120`, all GPU runs leased via `resource-leased` / `V4_GPU_LEASE=auto`) + `m5` (`mac.lan`, Apple M5 Pro, 18 cores)

---

## Chronological Decision Log

### D1 — Establish Strictly Observer-Only Viability Microscope (`I122`) Before Launching Long Lifetimes
- **Decision:** Build and validate `v4/tools/v4_rqa_viability.py` (Marwan-RQA on non-cumulative rate & permutation-invariant state channels across $\varepsilon \in \{0.20, 0.35, 0.55\}$) *first*, keeping it strictly read-only with zero feedback into the Continuum.
- **Evidence:** `docs/campaign12_evidence/wave1a_rqa_viability_validation.json` — **`96/96` (`100.0%`)** across 6 synthetic regimes (periodic glider, random jitter, laminar earned quiet, turnover churn trap, nonstationary development, recovering local process).
- **Rationale:** Without a calibrated glider/churn detector, long silent runs risk misclassifying repetitive turnover or periodic attractors as genuine development.

### D2 — Launch Baseline Reference Individual (`C12-REF-V17`) Early on `gpu1`
- **Decision:** Start `C12-REF-V17` (`V4SF v17` baseline) on `gpu1` (RTX 5060 Ti) early in the campaign with 3-world childhood (`storyworld_c05`, `riverbend`, `REAL_CONJ_PROSE`, 180s each) followed by strictly closed silence (`obs=0, no-organs`) under predeclared passive termination (`TURNOVER_CHURN_TRAP` / `PERIODIC_GLIDER` × 3 consecutive 5-min polls).
- **Outcome & Surprise:** `C12-REF-V17` developed genuinely for `25.5 min` (`nov: 307->332`, `lawTV: 0.0249->0.0369`), then hit a real developmental phase transition: novelty froze at `333` while unconditional `1600 ms` SHY + `10 Hz` silence heartbeat recycled durable slots endlessly (`turn: 28->42`). `I122` flagged `RANDOM_NOISE_JITTER` (`haz=0.82`) at `36.0m`, and `TURNOVER_CHURN_TRAP x3` (`tail40`) cleanly terminated the run at `t=3,665.6s` (`61.1m`). Preserved intact at `docs/campaign12_evidence/ref_v17_gpu1_summary.json` and `/mnt/work/v4_scratch/campaign12/ref_v17_gpu1/`.

### D3 — Track-A Discovery of Higher-Order Heavy-Tail Masking (`I123`), Autocatalytic Scaling (`I124`), Native 256D `c_sep_256`, and Local Run-and-Tumble Metastability (`I125`)
- **Decision:** Run parallel Track-A mathematical labs (`Wave 2A`–`2E`) while `C12-REF-V17` ran on `gpu1`.
- **Key Findings & Honest Negatives:**
  - `Wave 2B v1 -> v2`: Discovered 6th-moment variance explosion masking Stage-1 OOF $t$-stats on multi-stage multiplicative worlds; cured with in-sample-scaled symmetric Huber OOF + level-crossing $\Phi$-reindexing (`9/32` 3-stage cascades vs `0/32` glider/boredom, `0.00` Noisy-TV FP).
  - `Wave 2D`: Native 256D `c_sep_256` yielded **`6.04×`** stronger alignment on `REAL_CONJ_PROSE` (`0.1356` vs `0.0225` 64D-lifted). **Honest negative:** Orthogonal hidden binary context $h \in \{-1, +1\}$ remained `0/16` under spatial Lens-Polarity splitting — preserved honestly without workarounds.
  - `Wave 2D` / Integrity: Rejected and reverted a naive residual-space `spec_excess > 5.0` Regime-2 heuristic after it caused false positives on narrow-cone `REAL_SHUF_PROSE`; replaced with calibrated clip-bimodality + Huber-Bonferroni guard (`0` FP on `REAL_LIN_PROSE`, `REAL_SHUF_PROSE`, `ISOTROPIC_NULL`).
  - `Wave 2E` (`I125`): `COUPLED_RUN_TUMBLE_I121` lifted D3 to `46.1%` and `Glider=0.0%`, but exposed an honest `75.0%` vs `100.0%` `D3_Retain` trade-off caused by cloning-pull perturbation.

### D4 — Live Integration (`V4SF v18.0`) & Diagnosis of Two Live Trade-Offs (`Wave 3A/3B/3C`)
- **Decision:** Integrate `I121 + I123 + native 256D c_sep_256` into `V4SF v18.0` (`--c12-self-transform`, `"VC12" v2` checkpoint trailer), optimize `cuda_backend.cu` 1-in-16 sampled `cudaEventRecord` (`Wave 3B`: `-56.2%` event calls, **`+10.76%`** live `B=1` throughput), and run matched-ancestor forks from `ref_v17_gpu1/ckpt_e3` (`Wave 3A`).
- **Observed Result & Honest Trade-Offs:** `V18.0` cut turnover `-30%` (`7 vs 10`) and improved frozen *C05* (`0.37502 vs 0.38724`), reverting under `--c12-disable-catalysis`. However, `V18.0` suffered two real trade-offs: `lawTV` dropped (`0.0298 -> 0.0109`) and recent *CONJ* slipped (`0.25371 -> 0.25768`).

### D5 — Novelty-Gated SHY (`I126`) Cures Baseline Churn Trap (`Wave 4A/4B/5A`) & Owner Clarification on Fixed-Point Quiet
- **Decision:** Diagnose `C12-REF-V17`'s `TURNOVER_CHURN_TRAP` via `Wave 4A` on M5 Pro (`n=128 × 5` capacities: `UNCONDITIONAL_SHY` `90.6%–96.1%` churn vs `NOVELTY_GATED_SHY_I126` `0.0%` at `M=128` + `100.0%` Era-3 assimilation). Validate live in `Wave 4B` (`32×` lower turnover, immediate Riverbend wake) and `Wave 5A` (`n=4` independent roots: `-44.0%` turnover, `-33.7%` sweeps, `+34.0%` novelty/1k-sweeps), and launch 4-hour reference individual `C12-REF-V18` on `gpu1`.
- **Owner Scientific Clarification:** Eliminating churn / making the medium quiet is *not* itself a solution to developmental stagnation — we must not trade an expensive glider for a cheap fixed point. This directly motivated `I127` and `I128`.

### D6 — Root-Cause Cure for `LawTV` & `D3_Retain` (`I127` Non-Cloning STC Catalysis) + Post-Quiet Renewal (`I128` Slow-Timescale Cross-Era Analogy)
- **Decision:** Diagnose why both `V18.0`'s `lawTV` drop and `I125`'s `D3_Retain` drop occurred: **weight-cloning pull** (`theta_j += cat*(theta_k - theta_j)`). Replace cloning pull with **non-cloning STC excitability catalysis (`I127`)** and add **slow-timescale cross-era transformation-analogy re-opening (`I128`)**.
- **Evidence:**
  - `Wave 5B` (M5 Pro, `n=64`): `I127` simultaneously achieved `D3=50.9%`, `Glider=1.0%`, **`D3_Retain=100.0%`**, and **`LawDiv=1.0909` (`100%` preserved vs `0.0486` cloning pull)**.
  - `Wave 5C` (M5 Pro, `n=64`): `I128` unlocked **`85.9%`** post-quiet renewal (`HO_Cos=0.7576`, `0.0%` null/Noisy-TV FP).
  - `Wave 6A` (Live CUDA `gpu0`, 900s closed from `ckpt_e3`): `V18.2_FULL` cured `lawTV` (`0.0267` vs `0.0109` V18.0 and `0.0262` no-catalysis), achieved live cross-era unlock (`slUn=1` vs `0`), lifted novelty (`325 vs 318`), and beat all prior versions on frozen `CONJ` (`0.25260` vs `0.26117` no-catalysis, `0.25371` V17, `0.25768` V18.0), with an honest slight *C05* drift (`0.39124 vs 0.38754`).

### D7 — Architectural Audit of Intermediate Commit `72055f7`: Eliminating Global Heartbeat & Modular Stride Gliders (`V4SF v18.3`: `I129/I129b` + `I130`)
- **Owner/PI Critique of `72055f7`:**
  1. `continuum_engine.cpp` still scheduled a global progress-dependent heartbeat (`100/500 ms`) when `has_lawful_internal_work()` was false, and modulatory ODEs in `significance_field.cpp` used fixed per-sweep increments (coupling physical developmental laws to execution cadence).
  2. `I128` used modular indexing (`wlc_tick % nd`, `(wlc_tick*7+3) % nd`), which covers only `1.57%` (`128/8128`) of pairs under a stable `M=128` bank (`0.0%` off-stride recall).
- **Decision (`V4SF v18.3`):**
  - **`I129`:** Convert local modulatory ODEs to exact physical-time `dt_wlc` exponential updates (`exp(-dt_wlc / tau)`) — verified `7.4×` lower `1 Hz–50 Hz` drift in `Wave 6B` (M5 Pro).
  - **`I129b`:** Completely remove the global progress-dependent heartbeat (`c12_last_progress_ms_`, `c12_last_seen_*`, `hb_ms`) from `continuum_engine.cpp`; delegate all readiness to per-bank `has_local_temporal_readiness(lifetime_ms)` governed solely by each bank's own local sensory-drive decay, assembly inadequacy/waking state, and local novelty recency.
  - **`I130`:** Replace modular indexing with geometry + strength + continuous-time refractory-fatigue associative competition (`Wave 6B`: `8.6%` vs `0.0%` recall in 256 probes, `0.0%` null FP; live `v4_test_c12_integrity` ASan+UBSan: **`22/22 PASS`**, `sloop_un=1` on `REAL_CONJ_PROSE`, `0` FP on null controls).
- **Multi-Era Retention Discovery (`Wave 6D` on M5 Pro, `n=64`):** Confirmed `V18.3` achieves `100%` analogy unlock, `0%` null FP, `0%` churn, `100%` `LawDiv`, `100%` Era-3 assimilation at `1.78×` fewer sweeps, while exposing the finite-capacity distant-era retention boundary (`E1_Ret = 0.062` — only analogy-refreshed traces survive Era-3 overwrite), directly explaining `Wave 6A`'s live *C05* vs *CONJ* trade-off.

### D8 — True Separation of Passive Physical-Time Awareness (`≤ 1 Hz`, `I129c`) & Distant-Era Retention Cure (`I131`, `V4SF v18.4`)
- **Owner Critique of `Wave 6C` & `Wave 6D`:**
  1. `Wave 6C` executed `~18.4 Hz` / `~18.9 Hz` aggregate sweeps because per-bank `100–500 ms` local timers acted as *several local periodic heartbeats*, and `--c11-max-metabolic-hz` throttled only the fast lane — so `Wave 6C` did not establish cadence independence.
  2. `Wave 6D`'s `E1_Ret = 0.0625` exposed unacceptable distant-era erasure under pure recency SHY.
- **Decision (`V4SF v18.4`):**
  - **`I129c`:** Strictly separate external physical-time awareness (`observe_physical_time(lifetime_ms)`, `--c12-time-awareness-ms >= 1000`, `≤ 1 Hz`) from event-driven hardware-speed native execution (`has_lawful_internal_work`). Receiving time updates passive continuous-time state ONLY and never runs a cognitive sweep unless a bank genuinely crosses a local endogenous activation threshold.
  - **`I131`:** Weight both SHY downscaling and full-bank eviction by local lateral geometric redundancy $\rho_i = \sum_{j \ne i} \max(0, |\langle k_i, k_j \rangle| - 0.50)$ (zero era labels), compressing redundant copies instead of erasing unique distant-era history.
- **Evidence:**
  - `Wave 6E` (M5 Pro, `n=64, M=64, K=12`): `I131` lifted `Era1_Ret` from **`0.062 -> 1.000`** alongside `Era2_Ret=1.000, Era3_Assim=1.000, Analogy=1.000, NullFP=0.000, Churn=0.000, LawDiv=100%` at `6.88×` fewer sweeps (`436 vs 3001`).
  - `Wave 6F` (Live CUDA `gpu0`, 300s closed): `V18_4_TIME_1HZ` cut sweeps **`15.2×`** (`18.4 Hz -> 1.21 Hz`) and simultaneously achieved Campaign 12's **best frozen `C05` (`0.36911` vs `V17 0.38724`) AND best frozen `CONJ` (`0.24464` vs `V17 0.25371`)** (`lawTV=0.0226, slRe=3, slUn=1`). `V18_4_TIME_0_2HZ` (`0.68 Hz`) also unlocked `slUn=1` and improved `CONJ` (`0.25007`), with an honest catalysis-volume drop (`cat=0` in 300s, `C05=0.39163`).
  - `v4_test_c11_integrity` (`42/42 PASS`) & `v4_test_c12_integrity` (`21/21 PASS`) both clean under ASan+UBSan.

### D9 — `C12-REF-V18` (`V4SF v18.1 / I126`) 4-Hour Completion & Explicit Version Attribution
- **Outcome:** `C12-REF-V18` completed its full `14,400s` (`14,763.5s` wall) strictly closed lifetime on `gpu1` (`rc=0, final_latest sw=19,458 [19,190 at last 5m snapshot], nov=273->292, turn=1->7, final_regime=LAMINAR_EARNED_QUIET`, zero churn traps, `17` late endogenous transitions after `t=1h`). Explicitly attributed to **`V4SF v18.1`** (`builds_v18_i126`, pre-`I127/I129c/I130/I131`) separately from `V4SF v18.4`.

### D10 — Independent Adversarial Scientific & Code Review (`pro` Subagent) & Pre-Push Fixes
- **Review Findings Fixed Before Push:**
  1. Fixed `observe_physical_time()` double-decay bug by tracking dedicated `c12_last_fatigue_ms` in `ContextBank`.
  2. Guarded `c12_raw_z_prev_256` against silent zero-padding on `v17→v18` forks and added `std::isfinite` validation on `c12_raw_z_prev_256` in `"VC12" v2` deserialize (plus explicit transient-field reload contract).
  3. Reconciled all report/journal discrepancies (`sw=19,458`, exact manifest paths, `36.0m` first warning, Section 3 `I131`/`I129c` reconciliation, and explicit caveats for `Wave 6F` `n=1/300s`, level-triggered `observe_physical_time()`, `dt_wlc` clamp, `slUn` conflation, and `tail40` vs full-window `I122`).
