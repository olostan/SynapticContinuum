# EXP-0008 — Autonomous 6–8h Native C++20 Execution Plan & Technical Gates

**Status:** `DESIGN ONLY — NOT AUTHORIZED FOR EXECUTION IN PR #24`  
*(Upon PI acceptance of PR #24, the owner will launch a **NEW agent session** executing `WP-OVERNIGHT-01` via [PROMPT.md](PROMPT.md) and submitting **one** implementation + evidence PR against `main`. No human interaction or PI waiting is required between internal phases once authorized; automatic merge remains prohibited.)*

---

## 1. Unified Initial Assignment: `WP-OVERNIGHT-01` (Target: `6–8h` Total Wall Time, Hard Cap `<= 8.0h`)

```text
Phase 1: Native C++20 Build + Hard Preflight Gate + 5-min M5 Pro Profiling (60–90 min)
   │  Automatic Technical Gate T0 (Engineering Validity ONLY — NOT task accuracy!):
   │   • Closed local laws, Lyapunov reference (HPF-AE-v3), exact M_tot (C³-local)
   │   • 6 adversarial circuit-breaker fixtures + monitor-disabled bit-exact parity
   │   • Atomic OS subprocess restart parity + M1 generator determinism
   │   • W in {1, 6, 12, 18} micro-profiler -> lock W_opt & calibrated E_target
   │   (If a single variant fails T0 within budget, isolate/log & skip it; valid arms proceed!)
   ▼
Phase 2: Unattended Overnight Discovery Campaign on M5 Pro 64 GiB (~5.5–6.0h)
   │  • Single caffeinate -i -s supervisor, <= 60% free RAM, swap/thermal/disk guards
   │  • 40% SEPRS-core / 32% HPF-AE-v3 / 28% C³-local + matched nulls + long lifetimes
   │  • Sound circuit breakers (ABSORBING_EXTINCTION, PROVEN_FIXED_POINT/CYCLE, INVALID_NUMERIC,
   │    RESOURCE_LIMIT) release slots -> deterministic FIFO reallocation queue
   │  • Flat valid trajectories & SUSPECTED_STAGNATION NEVER terminated early!
   ▼
Phase 3: Post-Run Competing-Risk Analysis, Cloned Interventions & Single PR (30–40 min)
   │  • Aalen-Johansen CIFs, BH-FDR (q <= 0.05), Tier-1/2 null bounds, lineage audits
   │  • Cloned-checkpoint causal interventions (I0–I8) & read-only retrospective probes
   │  • Commit C++20 src/tests/configs/compact metrics + REPORT.md -> open ONE PR (no merge)
```

---

## 2. Automatic Technical Gate `T0` (Engineering Validity — Never Task Performance)

Before the unattended Phase 2 supervisor starts, the execution agent **must** verify all six automatic technical checks (logging exact exit codes and digests):
1. **Analytic & Conservation Parity (`< 1e-6`):**
   - `SEPRS-core`: exact accumulated-hazard lazy decay $(H_a, H_r, \Theta_b)$ vs fine-step numerical reference under time-varying $\mathbf{u}(t)$; `norm_0(0)=0` zero-NaN check; $O(1)$ pool accumulator $A_p$ parity vs explicit $O(N)$ scan.
   - `HPF-AE-v3`: exact gradient-flow reference mode proves $\mathcal{F}(t+dt) \le \mathcal{F}(t)$ on PI's 2-node counterexample ($W=[[0,2],[2,0]], x=(0.9,0.9)$) and random symmetric graphs; box projection bounds respected under noise.
   - `C³-local`: exact integer mass conservation $\Delta M_{\text{tot}} == 0$ across $10^5$ SSA steps; global energy $E_{\text{tot}} \le E_{\text{cap}}$; non-forgeable `OBS`/`INT`/`ACT` provenance invariant.
2. **Adversarial Circuit-Breaker Suite (`6/6` must pass):** All six fixtures in [ARCHITECTURES.md](ARCHITECTURES.md) §5.2 (all-zero absorbing; zero-act + nonzero trace/pending/future-`M1`/noise non-trigger; deterministic static cycle trigger; visible cycle + drifting weights non-trigger; `C³-local` neighbor-diffusion/future-`OBS` non-trigger; monitor-disabled bit-exact parity `0.0`).
3. **Causal Chronology & Atomic Restart Parity:** Monotonic `(t_arr, kind_rank, dst, src, seq_id)` ordering; zero backward-time events; live 2-process OS subprocess atomic checkpoint/resume parity across an active non-empty queue / pending-trace boundary.
4. **Tier-1 Surrogate Null Calibration:** Generate `n >= 300` cheap surrogate/window nulls per substrate to lock primary `M1` transition-detector thresholds at empirical $\alpha_{\text{cal}} \le 0.01$.
5. **M5 Pro Micro-Profiler (`<= 5 min`):** Measure actual sustained `n_executed/s`, peak RSS, and L2/DRAM scaling across `W in {1, 6, 12, 18}` workers; lock `W_opt` and calibrate `E_target` for `P1–P10` so Phase 2 finishes cleanly inside the `<= 8.0h` aggregate deadline.
6. **Isolation Rule:** If one substrate fails `T0` and cannot be fixed within Phase 1's `90 min` budget, log the exact failure certificate, skip that arm, and reallocate its Phase 2 budget proportionally across the valid arms. **Never** run an unverified substrate overnight.

---

## 3. Circuit-Breaker Operational Summary & Budget Reallocation Policy

- **Certified Terminators (Preserve Certificate + Checkpoint + Reallocate Slot):**
  - `ABSORBING_EXTINCTION`, `PROVEN_FIXED_POINT` / `PROVEN_CYCLE` (autonomous deterministic only, `memcmp == 0`), `INVALID_NUMERIC`, `RESOURCE_LIMIT`.
- **Non-Terminating States:**
  - `QUIESCENT_WAIT` (safe lazy jump to next scheduled event), `SUSPECTED_STAGNATION` (diagnostic log/checkpoint only — **NEVER** stops a run).
- **Deterministic FIFO Reallocation Queue:** Released worker slots pull (1) next unstarted independent root seed in the active cell (up to `K_max = 15`), else (2) next planned cell in `P1–P10` ([SCALE_AND_TIME.md](SCALE_AND_TIME.md) §3.1). **Never** restart the same seed from scratch; **never** reallocate based on best apparent score.

---

## 4. Conditional Follow-Up (`WP-FOLLOWUP-02` — Separate Future Authorization Only)

After PI review of `WP-OVERNIGHT-01`'s evidence PR:
- Deeper cloned-checkpoint `M2`/`M3` comparative studies (including optional `SSM`/`GRU`/`Modern Hopfield` controls where they disambiguate an observed phenomenon);
- Continuing saved high-value checkpoints to ultra-long horizons ($E \ge 10^{10}$) or scaling `SEPRS-core` to $N = 10^6$;
- Independent confirmatory replication of any exploratory `M1` discoveries on fresh unaccessed seeds.
- `EXP-0006` Gate 1 remains **paused** throughout.
