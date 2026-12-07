# EXP-0012 SO-07 Prospective Spec — Track 1A: `CONTINUUM-1 v2` (`C1-v2`)

- **Track:** 1A (`CONTINUUM-1 v2`, `N = 8,192`, `k_rec = 256`, 8-thread CPU on `m5_heavy`)
- **Source:** `experiments/EXP-0012-regenerative-computational-media/src/so07_continuum1_v2.cpp`
- **Holdout Roots:** `107001..107008` (`n = 8`, strictly disjoint from discovery `17001..17004` and SO-01..SO-06)
- **Output Path:** `experiments/EXP-0012-regenerative-computational-media/runs/so07_holdout/so07_c1v2_holdout.json`
- **State Dump Path (for Track 2 Suite LE-2):** `~/.cache/synaptic-continuum/SO07/so07-20261207/c1v2_states_holdout.jsonl` (68-d leak-free: 64 pooled `L_assoc` regions + `coh_gate, nu_ema, mean_pa, global_sens`; zero `pre_trace` or `cos_*` leaks)

---

## 1. Architectural Changes Verified in Discovery (`17001..17004`)

1. **Zero Host Scaffolding:**
   - Removed `allow_speak`, `is_idle_window`, `hazard_learned`, and `best_c < 2` C3-exclusion from `ContinuumState::step()`.
   - `Pool_G` ticks continuously across BOTH acquisition and silence.
   - `Speak/Express` gates endogenously on `!has_sens && !last_sens_active && mean_pa < 0.085f && cur_coh > 0.50f` with sensory-settling refractory (`speak_cooldown >= 20` on sensory activity) and history-sensitive modulation.
   - Remaining observer readout interface: prototype cosine projections (`img_protos[A1,A2,A3]`, `txt_protos[C1,C2,C3]`) over `pa_a` with no role-ID filtering.
2. **Schedule & 2-Hop Preservation:**
   - `BC -> AB` ordering with `>= 72`-step ITI in Phase 2 (`PERIOD_P2 = 84`, eliminating wrap-around `B1->A1` confounds).
   - `w_cons_cap_sum = 3.60f`, `k_cons = 0.055f`, `w_decay = 0.00002f` preserve unmasked `2hop` (`108.9%` of `NO_IDLE_LITERAL` in discovery) alongside `1hop` (`93.2%`) and `C2T` (`82.1%`).
3. **History-Sensitive Modulation (Seed D, eLife 2023 IOR + Oudeyer LP):**
   - Multi-timescale occupancy (`occ_fast`, `occ_slow`) + `lp_trace` + `expr_occ` dampen repetitive false emissions and over-familiar routines (`ROUTINE_QUIET = 1.00` in discovery).
   - Causal ablations: `NO_HIST`, `LOCAL_FATIGUE_ONLY`, `SHUFFLED_HIST`.
4. **Same-History Forks & Fair Baselines:**
   - `NO_IDLE_LITERAL` shares exact acquisition history (including acquisition Rest).
   - `Graph-Transition-Agent` (exact attended stream, 2-hop/3-hop matrix materialization `T_mat`, explicit Markov rollout emission) and `Recurrent-Linear-Replay` (exact attended stream, explicit rollout emission).
5. **Checked Checkpoint/Resume & Regime-Shift Reconsolidation:**
   - Full binary checkpoint/resume (`save_full_checkpoint` / `load_full_checkpoint` with magic/version, checked I/O returns, RNGs, `readout_perm`, and `ContinuousWorld` cursor) resuming mid-acquisition with live world inputs (`max_abs_diff = 0.000e+00` in discovery).
   - Regime-shift mode (`B1->C1_old -> A1->B1 -> B1->C1_new`, `NO_RECONSOL` vs `PE_RECONSOL` at `eta_pe_reconsol = 2.40f`).

---

## 2. Predeclared Primary Endpoints & Falsifiers (`107001..107008`)

1. **Unmasked `2hop` Preservation:** `INTACT_CONTINUUM` `two_hop >= 0.85 * NO_IDLE_LITERAL two_hop` and `one_hop >= 0.85 * NO_IDLE_LITERAL one_hop`.
2. **Causal 2-Hop Shortcut (`cutB`):** `INTACT_CONTINUUM cutB > NO_IDLE_LITERAL cutB` and `lesAC < cutB` (mean drop >= 50%).
3. **Genuine Silent Plasticity Benefit:** `INTACT_CONTINUUM` beats `FREEZE_PLAST_SILENT`, `NO_IDLE_LITERAL`, `ELAPSED_PASSIVE`, `SHAM_IDLE`, `FREEZE_PLAST_ALL`, and `SHUFFLED_READOUT` on silent expression precision/recall, while `ROUTINE_QUIET >= 0.875` (`>= 7/8` quiet seeds).
4. **History-Sensitive Modulation:** `INTACT_CONTINUUM` silent precision > `NO_HIST`, `LOCAL_FATIGUE_ONLY`, and `SHUFFLED_HIST`.
5. **Checkpoint/Resume:** `checkpoint_exact == true` (`max_abs_diff == 0.0`).
6. **Honest Predeclared Regime-Shift Falsifier:** `PE_RECONSOL` reduces proactive interference (`s2_rev_cutb > NO_RECONSOL s2_rev_cutb`); full positive flip (`s2_rev_cutb > 0`) and `s2_a2c2 > 0` are reported honestly if partial (discovered `-0.0108` vs `-0.3062`, `1/4` positive flip `+0.2577`, `s2_a2c2` trade-off).
7. **Programmatic Audit:** `finite_audit == true`, `idle_sw == 0` for all arms, `per_seed` arrays (`n=8`), `commit_sha`, `wall_s`.
