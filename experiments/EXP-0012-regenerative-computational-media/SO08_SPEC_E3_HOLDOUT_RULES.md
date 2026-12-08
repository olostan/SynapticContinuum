# EXP-0012 SO-08 Prospective Freeze Spec #1 — Developmental Rule Growth, Persistent Lineages & Causal Controls (`108001..108008`)

- **Status:** PROSPECTIVE FREEZE (committed prior to executing ANY run on untouched holdout roots `108001..108008`)
- **Discovery Roots (Training / Selection ONLY):** `18001..18004` (evolution/meta-learning), `18005..18008` (discovery validation)
- **Untouched Sealed Holdout Roots:** `108001..108008` (`n = 8` independent roots; verified `0` collisions with SO-01..SO-07)
- **Frozen Substrate:** `src/so08_evo_continuum.cpp` (symmetric `CTXB_CUE` pool wiring + cloned Probe 3 + 5 skeptic-audited fixes + `std::mutex` state dump)
- **Frozen Rule Genomes (`configs/so08_frozen_genomes/`):**
  1. `theta_diff_v2.json` — Outer-gradient PyTorch Backpropamine (`N=256`, TBPTT, zero-grad transfer)
  2. `theta_sym_hybrid_cmaes.json` — Hybrid `Backpropamine -> C++ CMA-ES` (best discovery fitness `3.1604`)
  3. `theta_sym_hybrid_viable.json` — Hybrid `Backpropamine -> C++ CMA-ES` (best strict `viable=True` elite, gen 17, `fit=2.9717`)
  4. `theta_sym_homotopy_cmaes.json` — Gradual Homotopy Annealing (`alpha: 0.0 -> 0.5 -> 1.0`, `fit=3.3452, viable=True`)
  5. `theta_sym_mapelites.json` — Constrained Quality-Diversity MAP-Elites (`viable=True`)
  6. `theta_sym_spsa_pbt.json` — Persistent Online SPSA-PBT Lineage (`+1.334` vs unmodified disk-forked sibling)
  7. `theta_sym_cold_cmaes.json` — Cold-Start C++ CMA-ES from `hand_default` (`fit=3.4810`)
- **Mandatory Baselines:** `hand_default` (fixed hand-tuned rule) and `random_seed_108999` (untrained random rule genome)

## Predeclared Protocol & Controls
1. **Fresh `t=0` Rule Generalization (`eval_suite`, `n=8` roots `108001..108008`, `--alpha 1.0` pure real cached CLIP `vision_clip_zca.bin`, zero structured prototype scaffold):**
   - Every genome evaluated across all 5 paired causal arms: `INTACT`, `NO_IDLE`, `SCALAR_MOD` (gain-matched, reporting `mean_activity_diff`), `SHUFFLED_HIST` (temporal episode order shuffled), `POOLG_LESION` (`Pool_G` forced fixed).
   - Required audits on EVERY arm and EVERY root: `commit_sha` exact match, `finite == 1`, `idle_sw == 0`, `clip_cache_loaded == true`.
2. **Persistent Online Lineage vs Unmodified Disk-Forked Control Sibling (`spsa_pbt`, fresh holdout roots `108001..108004`, 10 gens × 200 steps/gen):**
   - Explicitly separates **online persistent adaptation from a shared checkpoint** vs **fresh `t=0` rule generalization**.
   - Never conflates PBT state-copying across lineages with continuous individual identity.
3. **Verified Disk Checkpoint/Resume Parity (`--mode resume_verify`, roots `108001..108004`):**
   - Must pass `worst_max_abs_diff < 1e-6` (exact `0.0` expected on CPU) and `finite == 1`.

## Predeclared Multi-Objective Floors & Falsifiers
- **Simultaneous Viability Floors (per candidate, no scalar averaging):** `finite == 1`, `idle_sw == 0`, `mean_activity in [0.008, 0.045]`, `cutB > 0.05` (and `> NO_IDLE` / `SCALAR_MOD`), `pre_shift_b1_c1 >= 0.05` + `s2_rev > +0.02` + `s2_a2c2 > 0.15`, `endo_ctxA > 0.05 & endo_ctxB > 0.05` (`>=5/8` roots) + `transplant_nat > +0.20`, `routine_quiet >= 0.70` + `hazard_speak_rate >= 0.50`, `cont_f1 >= 0.50`.
- **Honest Reporting:** Report exact pass/fail on every individual floor for every candidate; preserve negative/partial floors and pleiotropy trade-offs honestly without post-hoc threshold relaxation.
