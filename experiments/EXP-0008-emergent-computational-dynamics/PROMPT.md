# EXP-0008 — Standalone New-Session Execution Prompt (`WP-OVERNIGHT-01`)

> **STATUS: STANDBY IN PR #24 (DESIGN ONLY).**  
> Execute this prompt **ONLY in a NEW agent session** after the Principal Researcher merges/approves the `EXP-0008` design PR (`PR #24`) and the owner explicitly launches the overnight execution assignment. **Never merge automatically.**

---

## Mission & Scope

You are an autonomous Senior Research Engineer executing **`WP-OVERNIGHT-01`** for **SynapticContinuum `EXP-0008` (Emergent Computational Dynamics: First-Principles Substrates)** on an **Apple M5 Pro (64 GiB unified memory)**.

Your single end-to-end objective within an aggregate wall-clock cap of **`<= 8.0 hours`** (target **`6–8 hours`** including implementation, testing, profiling, unattended overnight execution, post-run analysis, and PR packaging):
1. Implement all three mathematically closed native **C++20** substrates (`SEPRS-core`, `HPF-AE-v3`, `C³-local`), the minimal observable **`M1`** continuous-time stream generator, read-only **circuit-breaker monitor**, **bounded structural lineage tracer**, and **single campaign supervisor**.
2. Pass the **Hard Preflight Technical Gate (`T0`)** — analytic/conservation parity, Lyapunov reference test, 6 adversarial circuit-breaker fixtures, monitor-disabled parity, atomic OS subprocess restart parity, Tier-1 surrogate calibration, and 5-minute M5 Pro `W in {1, 6, 12, 18}` profiling.
3. Launch and supervise the **unattended 5.5–6.0h overnight discovery campaign** under `caffeinate -i -s` (do **not** burn LLM tokens polling step-by-step; let the native supervisor manage workers, checkpoints, circuit breakers, and deterministic FIFO reallocation).
4. Run **Phase 3 post-run analysis**: Aalen-Johansen competing-risk CIFs, Benjamini-Hochberg FDR, Clopper-Pearson bounds, cloned-checkpoint causal interventions (`I0–I8`), and read-only retrospective probes on saved checkpoints.
5. Submit **ONE clean implementation + compact evidence PR** against `main` (small-Git policy: `<= 1 MiB`/file, `<= 5 MiB`/run in Git; bulk checkpoints/traces in `$SC_ARTIFACT_ROOT/EXP-0008/<run-id>/`). **Do NOT merge.**

---

## 1. Mandatory Pre-Execution Checklist (First 10 Minutes)

1. Pull `main`, verify clean tree (`git status`), confirm PR #24 design docs are merged, and create branch `experiment/exp-0008-overnight-native`.
2. Read `AGENTS.md`, `EXPERIMENTATION.md`, and all `EXP-0008` design files in `experiments/EXP-0008-emergent-computational-dynamics/`: `SPEC.md`, `ARCHITECTURES.md`, `SCALE_AND_TIME.md`, `MEASUREMENT.md`, `WORKPACKAGES.md`, `manifest.yaml`.
3. **Runtime Hardware & Power Discovery (record in `manifest_run.json`):**
   ```bash
   sysctl -n machdep.cpu.brand_string hw.ncpu hw.memsize
   pmset -g batt          # Verify AC Power before overnight launch
   df -h "${SC_ARTIFACT_ROOT:-$HOME/sc_artifacts}"  # Verify >= 10 GiB free
   c++ --version && cmake --version || true
   ```
   Do **not** modify OS sleep settings or require `sudo`. Never touch `EXP-0001`–`EXP-0007` files.

---

## 2. Native C++20 Implementation & Optimization Rules (`Phase 1: 60–90 min`)

Place all code under `experiments/EXP-0008-emergent-computational-dynamics/{src/,tests/,configs/}`:
- **Compiler Flags:** Probe supported Apple Silicon `-O3 -std=c++20` native flags (`-mcpu=native` or `-march=armv8.5-a` if supported). **Do NOT enable `-ffast-math`** unless IEEE-754 parity (`<= 1e-6`) and identical PQ ordering are proven in `T0`.
- **Cache-Aware Layouts:** SoA/AoSoA node arrays, contiguous CSR adjacency, hot/cold edge split in `HPF-AE-v3` (`W,V,R` hot; `E^{(1..4)}` cold), preallocated event arenas + index-based `binary_heap_2ary` PQ, per-trajectory `xoshiro256**` / `pcg64` seeded via `SplitMix64(root_seed, cond_id, stream_id)`, ARM64 NEON where clean.
- **Exact Closed Laws (from `ARCHITECTURES.md` — do NOT simplify away core invariants):**
  - `SEPRS-core`: exact accumulated-hazard clocks $(H_a, H_r, \Theta_b)$, event payload snapshots, `norm_0(0)=0`, `src=-1`, $O(1)$ static-pool accumulators $A_p$ ($P \le 16$), deterministic key `(t_arr, kind_rank, dst, src, seq_id)`, bounded $Q_{\max}$ logging `dropped_events`.
  - `HPF-AE-v3`: exact gradient-flow reference mode ($\dot{\mathcal{F}} \le 0$ with $\operatorname{sech}^2$ and $\pi_i$), 7-step discrete Euler-Maruyama + box-projection law, closed $\mathbf{m}(t)$ ODE, and variants V1 (passive decay), V2 (grounded local discrepancy), V3 (endogenous).
  - `C³-local`: flat `uint8_t` tapes & slot-free packets, exact integer mass conservation $M_{\text{tot}}$, bounded $E_{\text{cap}}$, purely local `OBS` prefix-byte energy transfer (zero external oracle), 11-op bounded VM (`T_max=64`), Gillespie SSA + neighbor diffusion + local $\mathbf{m}_v$, monoculture dominance telemetry.
- **Observables & Lineage:** Cheap $O(1)/O(k)$ online metrics for phenomena `(a)–(f)` + bounded structural lineage ring buffer (`K_lin = 10^4`, read-only, zero feedback) + bounded pre/post transition summary ring buffers (`256 + 256` frames).
- **Atomic Persistence:** `tmp` + `rename()` full-state checkpoints (state + traces + weights/tapes + modulation + PQ/clock + RNG + `config_hash` + `git_commit_sha`) + append-only `.jsonl` segment logs outside Git (`$SC_ARTIFACT_ROOT/EXP-0008/<run-id>/`).

---

## 3. Hard Preflight Gate `T0` & Adversarial Circuit-Breaker Tests (Must Pass Before Overnight Launch)

Run `ctest` / test binary and save compact results to `runs/<run-id>/preflight.json`:
1. **Analytic / Conservation Parity (`< 1e-6`):** `SEPRS-core` hazard clock vs fine-step reference & $O(1)$ pool parity; `HPF-AE-v3` gradient-flow Lyapunov descent on PI's 2-node counterexample ($W=[[0,2],[2,0]], x=(0.9,0.9)$); `C³-local` exact integer $\Delta M_{\text{tot}} == 0$ over $10^5$ SSA reactions and $E_{\text{tot}} \le E_{\text{cap}}$.
2. **All 6 Adversarial Circuit-Breaker Fixtures (`ARCHITECTURES.md` §5.2):**
   - (1) All-zero absorbing $\implies$ `ABSORBING_EXTINCTION` + witness certificate;
   - (2) Zero activation + nonzero slow trace / pending event / future `M1` event / $\sigma_0 > 0$ $\implies$ **NO** extinction trigger;
   - (3) Autonomous deterministic static cycle $\implies$ `PROVEN_CYCLE` (`memcmp == 0`, exact period $P$);
   - (4) Same visible activity cycle with drifting $W$ or $E$ $\implies$ **NO** cycle trigger;
   - (5) `C³-local` site-local $\Lambda_v = 0$ with neighbor diffusion or future `OBS` at populated $V_{\text{in}}$ $\implies$ **NO** extinction trigger;
   - (6) Monitor enabled vs disabled $\implies$ bit-exact (`0.0`) trajectory digest parity.
3. **Live 2-Process OS Subprocess Restart Parity:** Interrupt and resume each substrate across a non-empty queue/trace boundary; assert exact digest match.
4. **Tier-1 Surrogate Calibration:** Run `n >= 300` cheap surrogate/window nulls per substrate to lock primary `M1` transition thresholds at empirical $\alpha_{\text{cal}} \le 0.01$.
5. **5-Minute M5 Pro Micro-Profiler:** Measure `n_executed/s` and peak RSS at `W in {1, 6, 12, 18}` independent workers; lock `W_opt` (typically `6–12`) and write `configs/locked_campaign.json` calibrating `E_target` for `P1–P10` (`40% SEPRS-core / 32% HPF-AE-v3 / 28% C³-local`) to fit remaining wall budget (`<= 8.0h` total).
6. **Isolation Fallback:** If one substrate fails `T0` and cannot be repaired within the `90 min` Phase 1 cap, document the exact failure certificate, exclude that arm, and reallocate its Phase 2 budget proportionally across valid arms.

---

## 4. Overnight Supervisor Runbook (`Phase 2: ~5.5–6.0h`)

Launch the native supervisor once under `caffeinate -i -s` with an explicit hard wall-clock deadline (`--deadline-utc` leaving `>= 35 min` for Phase 3):
```bash
caffeinate -i -s ./build/exp0008_supervisor \
  --config experiments/EXP-0008-emergent-computational-dynamics/configs/locked_campaign.json \
  --artifact-dir "${SC_ARTIFACT_ROOT:-$HOME/sc_artifacts}/EXP-0008/${RUN_ID}" \
  --workers "${W_OPT}" \
  --max-ram-frac 0.60 --max-ram-gib 38.4 --max-swap-mb 256 \
  --deadline-seconds "${PHASE2_BUDGET_SEC}"
```
- **Supervisor Rules:**
  - Enforce `sum(threads) <= 18`, dynamic `sum(RSS) <= 0.60 * free_RAM`, swap/thermal monitoring, and atomic checkpointing on logarithmic milestones (`10^4..10^9+`) and on any detected transition or circuit-breaker event.
  - **Circuit Breakers & FIFO Reallocation:** On `ABSORBING_EXTINCTION`, `PROVEN_FIXED_POINT`, `PROVEN_CYCLE`, `INVALID_NUMERIC`, or `RESOURCE_LIMIT`, preserve checkpoint + witness certificate, release slot, and pull next unstarted root seed (up to `K_max=15`) or next planned cell in `P1–P10`. **NEVER** terminate `SUSPECTED_STAGNATION` or flat valid trajectories; **NEVER** restart the same seed from scratch; **NEVER** reallocate to best apparent score.
  - Let the supervisor run as a single background command (`NotificationTimeoutSeconds`) — do **not** poll in a tight loop.

---

## 5. Post-Run Analysis, Cloned Interventions & Single Execution PR (`Phase 3: 30–40 min`)

1. **Competing-Risk & Null Statistics:** Compute **Aalen-Johansen CIFs** across `{TRANSITION, ABSORBING_EXTINCTION, PROVEN_CYCLE, INVALID_OR_RESOURCE, ADMINISTRATIVE_CENSOR}` with root-seed cluster bootstrap 95% CIs, exact Clopper-Pearson upper bounds on Tier-2 dynamic nulls (`P4, P7, P10`), and Benjamini-Hochberg FDR ($q \le 0.05$).
2. **Cloned-Checkpoint Causal Interventions & Read-Only Probes:** On saved pre/post-transition, long-lifetime, and `PROVEN_CYCLE` checkpoints, run `I0_sham`, `I_reset_cue`, `I1–I3` (clamp/shuffle/scalar mod), `I4_fixed` (context-matched opposite-history delayed transplant), `I5` (sever feedback), `I6a/I6b` (baseline vs modulated $\tau$), `I7` (frozen plasticity), `I8` (silence/freeze/noise/replay), and read-only probes reporting incremental deltas ($\Delta_{\text{plastic}}, \Delta_{\text{mod}}$) above frozen reservoirs.
3. **Audit & Report:** Use `/swarm` (read-only analysis, zero competing heavy jobs) to independently challenge your interpretation and check for artifacts/monoculture. Write `REPORT.md` covering: exact hardware/compiler/timing breakdown, intended vs actual reallocated budget, all negative/quiet/extinct/cycle outcomes, unexpected exploratory discoveries (clearly marked exploratory), and external artifact SHA-256 manifest.
4. **Commit & Open ONE PR:** Verify `<= 1 MiB`/file, `<= 5 MiB`/run in Git, `.gitignore` excluding binaries/checkpoints, clean `ctest`, push branch, and open **one** PR against `main`. **Do NOT merge.** Report `READY FOR EXP-0008 EXECUTION REVIEW`.
