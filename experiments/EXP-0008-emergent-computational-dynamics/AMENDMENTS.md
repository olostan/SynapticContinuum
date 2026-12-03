# EXP-0008 — Amendments & Corrective Revision Log

## Revision 1 (Pre-Campaign Lock — 2026-12-03, `WP-OVERNIGHT-01`)
Binding preflight/implementation resolutions from PR #24 Final PI Verdict (`#7375468751`) locked prior to launching `20261203T1058Z-m5pro-wp01`:
1. **Conservative Circuit Breakers (PI #1):** Full developmental invariance required for `ABSORBING_EXTINCTION` in `HPF-AE-v3` (analytical fast-forward disabled), `SEPRS-core`, and `C³-local` (`AND`, never `OR`); `PROVEN_CYCLE` OFF by default for driven/stochastic runs.
2. **Minimal Closed Numerical Laws (`configs/locked_laws.json`, PI #2):** `SEPRS-core` 3-band `r_snap[3]` exact payload decay & $O(1)$ fan-in cap; `C³-local` exact integer mass-conserving monomer diffusion (`floor((u_v - u_nb)/8)` on `dt_diff=0.5`) after `T0.1c` caught monomer pumping out of sensory sites.
3. **Reserved Long-Lifetime Slots (PI #3):** `P3, P6, P9` launched immediately at `t=0`.
4. **Tier-1 Surrogate Calibration (PI #4):** Disjoint `n_fit=300` / `n_test=300` synthetic AR(1) streams (later found insufficient for real `M1` nonstationarity; reclassified as synthetic-scope only).

## Revision 2 (Post-PI Execution Review Corrective Fixes — PR #25 `#7382612157`)
All 142 original runs in `20261203T1058Z-m5pro-wp01` are preserved untouched; no second large campaign has been launched yet.
1. **Original Run Evidence & Provenance (R1/R2):** Exported all 142 individual root summaries (`per_root_summaries.jsonl`), exact stop-witness/occupancy/drop accounting (`original_run_audit.json`), and direct read-only checkpoint diagnostics (`checkpoint_state_diagnostics.jsonl`). Disclosed provisional provenance for `20261203T1058Z-m5pro-wp01` (`b681069b` base SHA vs `aba5ad76` execution commit) and relabeled prior BH-FDR comparisons as descriptive unmatched exploratory.
2. **Budget-Aware Supervisor (R1):** Upgraded `exp0008_supervisor.cpp` to track realized worker-seconds per arm against predeclared fair quotas (`--arm-shares`), perform lawful same-state continuation (`--resume-ckpt`, doubling `t_horizon`/`E_target`, zero score-selection) on ordinary `COMPLETED_BUDGET`, and pull FIFO reserves on certified extinction/cycle (`T0.9` verified).
3. **Paired Streams, Causality & Full Telemetry Restart Parity (R2):**
   - `M1Stream`: Separated `gen_rng(seed, regime_id)` from `shuf_rng`, made `t_novel` horizon-independent, preserved motif suffixes across chunk cuts via `pending_suffixes`, fixed `peek_next` across empty silence chunks, and added running emitted-stream hash (`T0.5` verified).
   - Paired initial topology/weights/codelets across variants by seeding from `(root_seed, 0)` instead of `cond_id` (`T0.5` verified).
   - `HPF-AE-v3`: Fixed causal event delivery (`ev.t <= t_now`, `T0.6` verified) and separated `n_edges_evaluated` from `n_executed`.
   - `SEPRS-core`: Enforced hard `t_horizon`, enforced `RESOURCE_LIMIT` on `Q_max` overflow (`T0.7` verified), and added `gen_depth` causal ancestry tracking + split `I8a`/`I8b` and matched `I_reset_cue` in `exp0008_interventions.cpp`.
   - `C³-local`: Enforced strict causal `INT <= OBS` match with unique `lineage_id`, separated per-class SSA counters (`n_vm_cc, n_vm_pkt, n_diff_p, n_diff_s`), tightened `ABSORBING_EXTINCTION` closure, and added optional mass-conserving `enable_recycling` (`T0.8` verified).
   - Checkpoints (`CKPT_VERSION = 2`): Serialized `lineage` and `detector`, eliminated struct-padding bytes from state digests, and verified bit-exact `full_digest_with_telemetry` OS restart parity (`T0.2 Fixture 6` & `T0.3` verified).
4. **R3 Follow-Up Plan:** Added [WP_FOLLOWUP_02_PLAN.md](WP_FOLLOWUP_02_PLAN.md) incorporating `/swarm` R3 discoveries for PI review.
