# SynapticContinuum — Campaign 14 Decision Journal
## *The First Childhood: Development through Experience*

**Branch:** `feat/c14-first-childhood` (branched from verified merged Campaign 13 `main` baseline `0069bfeeab6665fa44e7f60239fb67ab1d1706b0`)  
**Charter:** [Issue #132](https://github.com/olostan/SynapticContinuum/issues/132)  
**Authorized Envelope:** 8-hour active window (`2026-12-30T16:11:36-08:00` to `2026-12-31T00:11:36-08:00`), individually leased `x299` GPUs (`gpu0` RTX 3080 Ti, `gpu1` RTX 5060 Ti) + `m5` (Apple M5 Pro). No external model execution, no paid compute, no self-merge or accepted V5 promotion.

---

### D001 — Baseline Verification & Gap Diagnosis (`16:12–16:15 PST`)
- Verified `main` (`0069bfe`) passes `cf_test_integrity` (`20/20 PASS` on `gpu1` under `rlease`) and bounded 2-seed `cf_causal_suite` on `gpu0` (`BrErr 1.000 -> 0.1416`, `ContraBoth 0.00273 vs 0.01505`, `ckpt_mm=0`, `FLAT/NOISY_TV FP = 0/2`).
- **Six structural gaps identified between C13 v2 and a genuine computational childhood:**
  1. `observe(x, y)` required pre-packaged supervised pairs and peeked at target `y` during routing.
  2. `anc_x, anc_y` grounded episodic anchors were written but **never read**, leaving no mechanism for endogenous retrospective reinterpretation in silence.
  3. Bridge parallel transport was one-way (`src -> dst` only), suffered $SO(2)$ centralizer phase ambiguity, and locked in premature lenses before bridge convergence.
  4. `doubt[k]` was a write-only telemetry scalar — it did not modulate plasticity or drive native epistemic inquiry/refraining.
  5. Capacity exhaustion was fail-closed only, with no safe redundancy-sensitive consolidation.
  6. C13's `cf_kernels.cu` had reached 798 lines (approaching the charter's ~800–1,000 line modularity boundary), and `MoRNN64` was an affine mixture rather than a real online recurrent/SSM baseline.

### D002 — Mathematical Discovery on M5 Pro: Centralizer-Invariant Retrospective Re-Evaluation (`16:16–16:20 PST`)
- Derived and tested on `m5` (Apple M5 Pro, 1,000-trial Track-A labs) a scale-invariant bimodal Fisher discriminant $S_{\text{bimodal}} = (\mu_+ - \mu_-)^2 / (4 \sigma_{\text{within}}^2)$ over immutable preserved grounded episodic anchors (`anc_x = x - c, anc_y = y - c`, never subtracting mutable `b_k`):
  - Exact analytical Gaussian null: $S_{\text{bimodal}}^{\text{Gaussian}} = (2/\pi) / (1 - 2/\pi) \approx 1.75$ (independent of $\sigma$).
  - Discovered that an $SO(2)$-invariant 2D dynamical orbit (`u1, U_k u1`) achieved `1000/1000 TP` (`|cos|=0.9957`) under worst-case 90° phase error, and generalizing to an **8D active-subspace resonance gate (`||P_{Q_k} q|| > 0.55`) + split-half residual-axis heuristic with empirical null calibration** (`0.70 Q u + 0.30 v_diff` fit on first half, evaluated on second half; note `U_k/b_k` and `e_mean` use all anchors) mitigated centralizer ambiguity while suppressing 64D noise overfitting (`N_ANC=32` across 6,000 trials on `m5`: `100.0% TP` up to `nuis=0.32`, `0.0–0.2% TV_FP`, `0.0% FLAT_FP`).

### D003 — Modular GPU Refactor (`Continuum-F v3`, Zero Monoliths) (`16:21–16:24 PST`)
- Split `cf_kernels.cu` into three clean, cohesive GPU modules: `cf_sensory_kernel.cu` (~330 lines), `cf_endo_kernel.cu` (~295 lines), and `cf_commit_kernel.cu` (~205 lines), preserving all C13 v2 2-phase barrier-separated concurrency and lossless union-queue invariants.
- Extended `"CF01" v3` fail-closed checkpointing to persist `h_live`, `last_z`, `has_last_z`, `refractory`, `source_cred[8]`, `src_claim_id/sign`, `retro_spawns`, and `consolidations`.

### D004 — Four Iterative Live-GPU Discoveries & Fixes (`16:24–17:04 PST`)
Every failure on the live GPU exposed a real physical insight:
1. **Coherence-gated stiffness protection (`T6` diag):** Raw `err_n >= 0.65` eroded `kappa` to `0.05` under isotropic nuisance noise, washing out $U_k$. Conditioning `kappa` erosion on residual coherence (`coh_now >= 0.50` or `doubt >= 0.25`) protected mature operators while keeping structured mismatches plastic.
2. **Bidirectional quality-weighted parallel transport (`T6` diag):** One-way `rel_dst == k` transport never carried later discoveries backward in time (`B -> A`) along an `A -> B` bridge. Adding symmetric $C^\top$ (`slr_apply_T`) transport weighted by `(1 - tension)` enabled backward-in-time lens transport without locking in premature unconverged lenses.
3. **Decoupled $U_k$ vs $b_k$ learning in autoregressive streams (`E1` diag):** In true autoregressive streams $z_t \to z_{t+1}$ (unlike C13's i.i.d. paired `observe(x, y)`), branch offsets $\pm v$ enter $z_{t+1}$ and correlate with subsequent `dx`. Updating $U_k$ with lens-amplified `g_err` (`3.5×`) distorted $U_k$'s spectrum (`sig_d2 = 0.4768`). Decoupling `b_k` (uses `g_err`) from $U_k$ (uses un-amplified `err`, damped when twinned, plus `0.45` twin `kappa` floor) collapsed `sig_d2(Meadow, Riverbank)` from `0.4768 -> 0.0010–0.0247` even under `0.03` damping mismatch!
4. **Autoregressive drift absorption boundary (honest scientific finding):** In `LivingValleyWorld` (`E1a`), a 5-step constant drift $\pm v$ inside an autoregressive episode is partially absorbed into the linear operator $U_k$, attenuating the residual gap below the conservative `gap > 0.70` split-half threshold (`0/12` pre-return retro splits, while still delivering **`-18.8%` to `-19.8%` post-return MSE** vs `NO_SIL` and `PASSIVE_ONLY` on `11/12` fresh seeds!). In contrast, on event-outcome ambiguity (`T6` and `E1b`), pre-return `grounded = 0` retrospective hypothesis bifurcation triggers directly in pure silence (`T6: q_cos = 0.911`, `E1b: 2/12 FULL vs 0/12 NO_RETRO/PASSIVE/NO_SIL`, `1.85×` lens alignment).

### D005 — Parallel Fleet Execution (`17:05–17:25 PST`)
- **`gpu1` (RTX 5060 Ti):** Launched Reference Individual **`CF3-Child-01`** (`K=4096`, `seed=140401`) for a genuine ~16-minute real-wall-clock childhood across 12 chapters (six 150s real-time 1 Hz closed-silence periods + open experience + native inquiry + rule reversal + mid-life checkpoints).
- **`gpu0` (RTX 3080 Ti):** Ran in parallel: (a) `n=12` fresh-seed prospective confirmation (`seed_base=145001`) of `E1a/E1b/E2/E3/E4`, (b) spectral/damping mismatch boundary sweep, (c) direct counterfactual forks from `CF3-Child-01`'s live Ch4 checkpoint (honestly observing both `PASSIVE` trace-decay sensitivity when passive time is unmatched and seed-140401's bridge routing to Clearing rather than Meadow during Ch5), (d) `K=16,384` scale/latency profiling (`1.10 ms/obs`, `1.08 ms/endo round`, `99.99%` units skipped), and (e) C13 Suite A non-regression verification.
- **`m5` (Apple M5 Pro):** Executed 6,000-trial split-half retrospective ROC & noise-boundary sweep (`N_ANC=16..48`, `nuis=0.14..0.32`, source preserved in `c13/labs/c14_m5_roc_sweep.cpp`).

### D006 — PI Closeout Review Calibration & Conservative Hardening (`PR #133` Review `6568968379`)
- Preserved the original experimental state and unmodified JSON/JSONL evidence via archival tag `archive/c14-initial-research-24f76ea` (commit `24f76ea`), and added verbatim raw logs + `CF3-Child-01` checkpoint SHA-256 hashes in `docs/campaign14_evidence/c14_raw_logs_and_provenance.md`.
- **Disabled destructive slot-recycling consolidation by default (`enable_consolidation = false`)** as an opt-in archival experimental mechanism, and added defensive protected-slot, queue/claim, twin-reference, and full-state-zeroing guards in `cf_sensory_kernel.cu` (`try_consolidate_redundant` + `s != best` contradiction-split guard).
- Made `cf_childhood_eval.cpp` fail closed (`NaN`) on `pf.valid == false`, corrected `OnlineLinearSSM64` parameter count (`12,544 -> 12,416`), updated stale `v2` labels in `cf_test_integrity.cpp`, and applied all six PI scientific calibrations across the report, idea record, and code comments.
