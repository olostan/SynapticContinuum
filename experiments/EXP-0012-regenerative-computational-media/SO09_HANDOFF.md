# EXP-0012 SO-09 Successor Handoff — Grown Rule Portfolio, Resolved Blockers & Next Scientific Frontiers

- **Prepared From:** EXP-0012 SO-08 (`experiment/exp-0012-so08-grow-the-rules`, Prospective Freeze `ac66a397`, [SO08_REPORT.md](SO08_REPORT.md), [runs/so08_holdout/so08_tables_generated.md](runs/so08_holdout/so08_tables_generated.md))
- **Purpose:** Technical and scientific handoff for SO-09. **Not a mandatory work-package list** — preserve competing lineages and advance practical autonomy.

---

## 1. Retained SO-08 Grown Rule Portfolio (`configs/so08_frozen_genomes/`)

1. **`theta_sym_cold_cmaes.json` (4k–16k Context & Retention Champion):** `108001..108008` `4k` CPU: `cutB=+0.2127` (`7.1× NO_IDLE`), `s2_a2c2=0.4279`, **both `endo_ctxA=+0.060 & endo_ctxB=+0.130` positive**, `tx=+0.6306`; `8k` CUDA: `cutB=+0.1358, a2c2=0.2898, ctxA=+0.068/ctxB=+0.117, f1=0.5947`; `16k` CUDA: `cutB=+0.1441, a2c2=0.3418`; Track 4 silent expression: `overall=0.5938, quiet_abst=1.000, FACTORED_LINEAR alert=0.7917`.
2. **`theta_sym_hybrid_viable.json` (4k Consolidated Revision Champion):** `108001..108008` `4k` CPU: `cutB=+0.1662`, `pre=0.1416`, **`s2_rev=+0.1058`**, `s2_a2c2=0.1477`, `tx=+0.2164`, `hspk=0.596`, `f1=0.5265`.
3. **`theta_diff_v2.json` (`N=256` Backpropamine Surrogate Zero-Grad Scale Champion):** Grown purely via outer AdamW/TBPTT gradients at `N=256`, transfers zero-gradient `64×` to `16k` RTX 4050 CUDA with **`cont_f1=0.6126`** (`3.76× hand_default`), `cutB=+0.0554`, `s2_rev=+0.0082`, and strongest Track 4 causal `PAIRED_SWAP both=0.3889` (`donor=0.6111`).
4. **`theta_sym_homotopy_cmaes.json` (High-Quiet Revision Specialist):** `108001..108008` `4k` CPU `quiet=0.819, cutB=+0.157, s2_rev=+0.033`; `16k` CUDA `quiet=0.875, s2_rev=+0.097`.
5. **Persistent Online SPSA-PBT (`so08_evo_driver.py --algo spsa_pbt`):** Beats unmodified disk-forked sibling on **`4/4` independent holdout roots (`108001..108004`, mean delta `+1.0270`)** with bit-exact disk checkpoint/resume (`0.0` diff).

---

## 2. SO-09 Strategic Priorities

1. **Single-Genome Pareto Unification (Closing G2 Fully):** Use multi-objective NSGA-II / MOEA/D or constrained Pareto CMA-ES (initialized from the convex hull / crossover of `theta_sym_cold_cmaes` + `theta_sym_hybrid_viable` + `theta_sym_homotopy_cmaes`) to unify `s2_rev >= 0.05`, `s2_a2c2 >= 0.25`, `endo_ctxA & endo_ctxB >= 0.05` (`>=5/8` per-root `joint>0`), AND `routine_quiet >= 0.75` in **one single genome**, plus test constant-density vs constant-degree (`k_rec` scaling) at `8k–32k`.
2. **True 4k C++ Per-Episode Adaptive Education (Closing G4):** Replace `FastSimContinuum` inside `so08_edu_world.py` with direct persistent 4k C++ stepping (`--mode edu_session` stdin/stdout JSONL server) and test hindsight-aware / meta-learned curricula that overcome Kravchenko & Cusack (2024) short-window progress-slope myopia.
3. **Closing the L22 Qwen vs Linear Gap & Cued Live Async Autonomy (Closing G5 → S6):**
   - Improve frozen `Qwen3-0.6B` L22 silent expression (`0.458–0.472` -> `>=0.70` matching `FACTORED_LINEAR 0.792`) via multi-token temporal prefix pooling & multi-layer (`L14+L22`) injection.
   - Add live sensory cue injection + multi-session disk resume (`--load-ckpt` across sessions) to `so08_live_async_qwen.py` so the continuum runs continuously across mixed sensory/silent episodes, autonomously initiating speech on hazards and abstaining in routine silence (`G5 -> G6`).
4. **Simultaneous Multimodal Perception (`S3`):** Attach real frozen `CLIP-vision + CLIP-text + audio log-mel` simultaneously to `SO08_EvoContinuum` and test cross-modal recombination with grown rules.
