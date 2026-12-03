# EXP-0008 — `WP-OVERNIGHT-01` Pre-Campaign Amendments & Implementation Closures

**Date:** 2026-12-03  
**Scope:** Binding preflight/implementation resolutions from PR #24 Final PI Verdict (`#7375468751`) locked **prior** to launching `20261203T1058Z-m5pro-wp01`.

1. **Conservative Circuit Breakers (PI #1):**
   - `HPF-AE-v3`: `ABSORBING_EXTINCTION` requires full developmental invariance (`x==0`, `sigma_0==0`, `!has_future_obs`, `R==0`, `x_pre==0`, `delta_tilde==0`, `a_slow==0`, `E==0/eta_W==0`, `W==0/lambda_W==0`, `V==W/eta_V==0`, `log_pi==log_pi_0`, `m==m_eq`). Analytical fast-forward is **disabled** (ordinary discrete integrator retained).
   - `SEPRS-core`: `ABSORBING_EXTINCTION` requires empty `Q`, `!has_future_events`, all `(a,f,r,z,s_eff)==0`, `W_u==0`, and `u==u_base`. `QUIESCENT_WAIT` jumps strictly to `min(t_next_ext, next_mod_tick)` updating `(H_a, H_r, Theta)` including final partial intervals.
   - `C³-local`: `ABSORBING_EXTINCTION` requires global `Lambda_tot == 0.0` **AND** `!has_future_obs` **AND** zero background energy influx (never `OR`, never empty `V_in` alone). SSA uses exact piecewise-constant competing-time resampling bounded by `min(t_next_obs, next_diff_tick)`.
   - `PROVEN_CYCLE` / `PROVEN_FIXED_POINT`: **OFF by default** for all driven/stochastic campaign runs; enabled only in autonomous deterministic unit-test fixtures with bit-exact `memcmp == 0`.
2. **Minimal Closed Numerical Laws (`configs/locked_laws.json`, PI #2):**
   - `SEPRS-core`: Event payload snapshots all 3 eligibility bands `r_snap[3]` (exact per-band decay, eliminating max-of-three decay approximation). Excitatory fan-in cap (`W_fanin_max=4.0`) maintained in exact $O(1)$.
   - `C³-local`: Added exact integer mass-conserving monomer diffusion (`floor((u_v - u_nb)/8)` across 4-neighbor torus edges on `dt_diff=0.5` ticks) after `T0.1c` caught irreversible monomer pumping out of sensory sites `0..11`. Preserves `Delta M_tot == 0` exactly.
3. **Reserved Long-Lifetime Slots (PI #3):**
   - Supervisor launches all `6` long-lifetime roots (`P3, P6, P9`) immediately at `t=0` alongside `6` interleaved `P1/P2/P4/P5/P7/P8/P10` workers (`W_opt=12`) so FIFO never starves long-horizon runs.
4. **Tier-1 Surrogate Calibration (PI #4):**
   - Evaluated on strictly disjoint `n_fit=300` and `n_test=300` surrogate streams with 2-window persistence statistic. Post-run audit showed synthetic AR(1) surrogates still under-estimated real `M1` burst/silence nonstationarity; documented transparently in `REPORT.md`.
