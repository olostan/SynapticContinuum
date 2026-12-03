# EXP-0008 — Bounded Executable Work Packages & Decision Gates

**Status:** `DESIGN ONLY — NO WORK PACKAGE AUTHORIZED FOR EXECUTION YET`  
Every work package below is strictly bounded, separately authorized by the Principal Researcher, and gated on explicit mechanistic, provenance, and falsification criteria. **Never proceed past a decision gate without recorded evidence and PI approval.**

---

## Summary Roadmap & Gating

```text
[WP-00: Track A Harness & Controls]
         │  Gate G0: Instruments, leakage, restart parity, B0–B5 verified
         ▼
[WP-01: Track A Mechanism Falsifiers (N <= 128)]  ──(HPF-AE-v2 & SEPRS-v2)──
         │  Gate G1: Local invariants + >=1 of H1–H4 survives controls
         ▼
[WP-02: Native C++20 Sparse Engine & Track B Calibration (N = 10^2..10^4)]
         │  Gate G2: Bit-exact parity, calibrated throughput, null alpha <= 0.01
         ▼
[WP-03: Track B Longitudinal Scale/Duration Campaign (N <= 10^5, E <= 10^8+)]  ◄── Explicit PI Approval Required
         
[WP-04: Optional Gated Radical Micro-Pilot (C³-local, |V| <= 32, E <= 10^6)]  ◄── Separate PI Approval Required
```

---

## `WP-00` — Track A Testbench, Measurement Harness & Strong Controls *(Recommended First Executable WP)*

- **Objective:** Build the strictly observable (Layer-3-only), continuous-time irregular-event testbench (`Regimes M1–M3` from [MEASUREMENT.md](MEASUREMENT.md)), non-mutating measurement/intervention suite (`I0–I8`), atomic OS subprocess restart harness, and equal-information conventional baselines (`B0_oracle`, `B1_memoryless`, `B1_time_only`, `B2_bayes_or_symbolic`, `B3_ssm_or_gru_online`, `B4_gru_replay`, `B5_hopfield_dynamic_slot`).
- **Scope:** Python/NumPy CPU reference (`N <= 128`, batch=1); no first-principles candidate substrates yet; no EXP-0006 source modifications.
- **Estimated Budget:** `< 5 min` wall time, `< 1 GiB` peak RSS on M5 Pro or Linux 16 GiB; validation seeds `[101, 103, 107]` only (confirmatory seeds untouched).
- **Acceptance Criteria (Gate G0):**
  1. `100%` deterministic unit/leakage tests pass: zero hidden-truth leakage, monotonic `probe_seq < feedback_seq < observe_seq` chronology, `I0_sham == 0.0` (`< 1e-5` float), `sha256(S_before) == sha256(S_after)` non-mutating probe parity, and live 2-process OS subprocess restart parity at an active pending-cue boundary.
  2. `B1_memoryless` and `B1_time_only` score at chance (`<= 0.55`) on delayed relational queries (`M2`), while `B0_oracle` and `B2_bayes_or_symbolic` (where applicable) verify solvability.
  3. `B3–B5` Pareto resource tables (params, `n_executed`, wall time, peak RSS) and Regime `M3` identifiability check (confirming volatility vs noise vs cost require distinct responses) are logged cleanly.
- **Decision Gate:** If `B1_time_only > 0.55` or `I0_sham != 0`, instrument is **INVALID** — fix before any substrate work.

---

## `WP-01` — Track A Microscopic Mechanistic Validation (`HPF-AE-v2` & `SEPRS-v2`, $N \le 128$)

- **Objective:** Implement pure Python/NumPy reference versions of **`HPF-AE-v2`** (primary) and **`SEPRS-v2`** (secondary) per [ARCHITECTURES.md](ARCHITECTURES.md), and execute decisive Track A falsifiers for `H1` (delayed credit $d \in [4, 32]$ with distractors), `H2` (role-swap, unseen IDs, and multi-relation capacity $k \in \{1..4\}$), `H3` (vector vs rank-1 scalar modulation on `M3`, with OOD-norm-matched transplants), and `H4` (quiescence + post-cue endogenous evolution vs silence/noise/replay).
- **Estimated Budget:** `< 15 min` total wall time on M5 Pro CPU (`< 2 GiB` peak RSS), validation seeds `[101, 103, 107, 109, 113]` (`K=5`).
- **Acceptance Criteria (Gate G1):**
  1. **Local Mathematical Invariants (Mandatory Pass):** Analytical decay parity `< 1e-6`, strict boundedness under silence & burst drive (zero NaN/Inf, zero precision explosion in `HPF-AE-v2`, zero runaway cascade in `SEPRS-v2`), Lyapunov descent in `HPF-AE-v2` symmetric limit, and live OS subprocess restart parity.
  2. **Mechanism Discrimination:** Report exact curves for `H1–H4` vs `B3_ssm`, `B4_gru_replay`, and `B5_hopfield_dynamic_slot`, including explicit failure modes (e.g., exact $k$ where slot-free superposition degrades).
- **Decision Gate:**
  - **Advance to `WP-02`:** At least one substrate passes all local invariants AND either (a) demonstrates a causal mechanism advantage on $\ge 1$ of `H1–H4`, OR (b) isolates a mathematically verified finite-$N$ capacity bottleneck where scaling $N$ is predicted to lift interference.
  - **Pause / Revise:** If both substrates collapse at $k=2$ while `B5_hopfield_dynamic_slot` succeeds, or if rank-1 scalar matches vector modulation across `M3`, trigger a PI design review before any Track B investment.

---

## `WP-02` — Native C++20 Sparse Engine & Track B Calibration ($N \in \{10^2, 10^3, 10^4\}$)

- **Objective:** Port the surviving substrate(s) from `WP-01` to native C++20 (`-O3`, `binary_heap_2ary`, `csr_direct_flat`, `openmp_epoch` + `metis_kway`), reusing validated EXP-0003/0004 architectural patterns without copying unverified claims.
- **Estimated Budget:** `< 20 min` build + calibration wall time; `< 4 GiB` peak RSS.
- **Acceptance Criteria (Gate G2):**
  1. **Reference Parity:** Bit-exact (or `<= 1e-6` float) trajectory parity against the `WP-01` Python/NumPy reference at $N = 128$, plus `W=1` serial vs `W=K` parallel PDES parity ($d_{\min} > 0$) and node-ID/CSR-order permutation invariance.
  2. **Measured Throughput & RAM:** Replace all `PREDICTION` entries in [SCALE_AND_TIME.md](SCALE_AND_TIME.md) with measured host throughput (`n_executed/s`), peak RSS, checkpoint size, and telemetry I/O (`< 10%` wall time).
  3. **Null Detector Calibration:** Calibrate the predeclared change-point detector $(\theta_1, \theta_2, W_{\text{persist}})$ on frozen, noise, shuffled, and random-graph nulls so empirical false-alarm rate $\alpha \le 0.01$ per run-horizon (with Benjamini-Hochberg FDR $q \le 0.05$).
- **Decision Gate:** Only proceed to `WP-03` with **explicit PI approval** of the calibrated `WP-03` budget and confirmatory seed schedule.

---

## `WP-03` — Track B Longitudinal Scale & Duration Campaign ($N \in \{10^3..10^5\}$, $E \in \{10^6..10^8+\}$)

- **Authorization:** **Requires separate explicit PI approval** after `WP-02` calibration. Single heavy process only.
- **Objective:** Execute multi-seed (`K = 10` independent root seeds from confirmatory pool) persistent checkpointed runs across the logarithmic $(N, D, E)$ ladder on `Regimes M1–M4`, with matched frozen/continued checkpoint forks, right-censored Kaplan-Meier / Nelson-Aalen survival analysis, Clopper-Pearson upper bounds if zero transitions occur, and causal ablations/transplants on any detected transition.
- **Estimated Budget:** Staged — Stage 1 ($E \le 10^7$, `< 15 min`), Stage 2 ($E = 10^8$, `< 60 min` M5 Pro), Stage 3 ($E = 10^9$ only if Stage 2 shows rising hazard and PI re-authorizes). Peak RSS strictly `< 60%` available RAM (`<= 38.4 GiB` M5 Pro; `<= 6.8–9.6 GiB` Linux).
- **Acceptance Criteria (Gate G3):** Complete right-censored survival report, FDR-adjusted change-point ledger, causal disambiguation (phase transition vs finite-size crossover vs waiting-time vs artifact), and full Pareto comparison against `B3–B5`.

---

## `WP-04` — Optional Gated Radical Micro-Pilot (`C³-local`, $|V| \le 32$, $E \le 10^6$)

- **Authorization:** **Independent PI approval required** (not on the critical path of `WP-00..03`).
- **Objective:** Test whether a redesigned, strictly local-energy, slot-free `C³-local` (with zero external `skill()` oracle and zero hardcoded `(role_A, z_1, role_B, z_2)` packet slots) achieves `> 5×10^5` interactions/s in C++20 and spontaneously discovers a transferable relational operator within $10^6$ interactions, beating random-mutation and persistence nulls.
- **Stop / Rejection Criterion:** Reject `C³-local` for Track B if throughput `< 5×10^5` int/s, if parasite/replicator monoculture dominates without world-grounded skill, or if it fails to beat random-mutation null within $10^6$ interactions across `K=5` seeds.
