# EXP-0012 SO-08 Epoch 4 Prospective Freeze Specification (`SO08_SPEC_E4_SENSORY_FLUID_LIVE.md`)

- **Campaign:** EXP-0012 / SO-08 (`olostan/SynapticContinuum#60`) — Epoch 4 Continuation (within original `21:56 PST` cutoff)
- **Triggering Reviews:** PI Scientific Objective Review [`#61#issuecomment-7503060884`](https://github.com/olostan/SynapticContinuum/pull/61#issuecomment-7503060884) & Architectural Steering [`#61#issuecomment-7503283461`](https://github.com/olostan/SynapticContinuum/pull/61#issuecomment-7503283461)
- **Preservation Guarantee:** ALL frozen Epoch 1–3 evidence (`ac66a397`, `108001..108008`) and SO-01..SO-07 artifacts remain 100% untouched.
- **Sealed Epoch 4 Holdout Roots (UNTOUCHED PRIOR TO THIS FREEZE):** `108101, 108102, 108103, 108104, 108105, 108106, 108107, 108108` (`n = 8`).
  - Live asynchronous expression split: train `108101..108104` (4 roots) → held-out live test `108105..108108` (4 roots), `transductive=False`.

---

## 1. Scientific Hypotheses & Falsifiers (Architecture-Neutral)

1. **H4.1 — True Sensory-Driven Associative Computation (ZERO `set_ens`, Seeds `I05, I08`):**
   - *Claim:* Under 100% continuous frozen sensory vectors (`vision_clip_zca.bin` 512-d ZCA-whitened CLIP embeddings & synthetic continuous latents) with ZERO structured `set_ens` role-ID shortcuts, developmental rule optimization (CMA-ES and online persistent SPSA-PBT) improves local associative revision (`disc_rev`), retention (`disc_ret`), context bifurcation (`disc_ctx_min`), 2-hop composition (`disc_2hop`), and quiet/hazard selectivity over unmodified default parameters.
   - *Falsifier:* Evolved genomes fail to beat unmodified default sibling (`ALL_DEFAULT`) or fail to beat `ELAPSED_PASSIVE` / `FREEZE_PLAST_SILENT` matched controls on sealed `108101..108108`.

2. **H4.2 — Localized Fluid Organization vs Capacity-Matched Global & Competing Non-Region Substrate (Seeds `I01, I02, I03, I09, I13`):**
   - *Claim:* We directly pit two genuinely distinct, 100% sensory-driven substrates against each other AND against fair non-continuum baselines:
     - **`SO08_FluidField` (`src/so08_e4_fluid_field.cpp`):** `K=12` unlabeled overlapping fluid regions `U_ir(t)`, causal drifting 512-d radial prototypes `c_r(t)` (top-2 localized updates), localized regional modulation `m_r(t)` (`D=4`), and heterogeneous local plasticity mixtures.
       - *Mandatory causal ablations (10 arms):* `INTACT`, `GLOBAL_MOD_D` (global 4-d), `GLOBAL_MOD_MATCHED` (capacity-matched 48-d global with fixed per-region 48→4 projection), `NO_FEEDBACK_M`, `HARD_PARTITION` (non-overlapping), `FIXED_PROTO` (no drift), `NO_PROTO`, `ELAPSED_PASSIVE`, `FREEZE_PLAST_SILENT`, `B_LESION`.
       - *Shared-unit context-role probes:* Sham-tick-matched `shared_m_swap_flip` and `shared_vs_nonshared_ablation_delta`.
     - **`SO08_HeteroRecurrent` (`src/so08_e4_hetero_recurrent.cpp`):** Competing ZERO-region, ZERO-prototype distributed substrate with adaptive sparse receptive footprints (`I09`), per-node modulation `m_i(t)`, and 4-primitive local plasticity programs (`I13`).
       - *Mandatory causal ablations (8 arms):* `INTACT`, `HOMO_RULE`, `STATIC_GEOM`, `SHUFFLED_GEOM`, `NO_MOD_GATE`, `ELAPSED_PASSIVE`, `FREEZE_PLAST_SILENT`, `B_LESION`.
     - **Fair Non-Continuum Baselines (`src/so08_e4_baselines.py`):** `ENCODER_CENTROID`, `RANDOM_PROJ_CENTROID`, `GATED_RECURRENT` (PyTorch GRU trained on World 1, then frozen for unseen World 2), and `COMPOSING_GRAPH_MEMORY` (explicit 2-hop + context + mismatch-overwrite reference).
   - *Falsifier:* Neither `SO08_FluidField` nor `SO08_HeteroRecurrent` separates from its own causal ablations (`GLOBAL_MOD_MATCHED`, `HARD_PARTITION`, `NO_PROTO`, `HOMO_RULE`, `ELAPSED_PASSIVE`), OR `SO08_HeteroRecurrent` equals/beats `SO08_FluidField` (which would refute the necessity of fluid regions/radial prototypes).

3. **H4.3 — True Persistent Development + Optimizer Withdrawal to Unseen World 2 (Seed `I05`):**
   - *Claim:* After developmental rule optimization in World 1, freezing `theta` and withdrawing the optimizer completely allows the persistent substrate (`world2_withdrawal_persistent`) and/or fresh-state grown-rule substrate (`world2_withdrawal_fresh`) to adapt autonomously to a brand-new disjoint CLIP sensory World 2 (`max_w1_w2_cos <= 0.30`), outperforming both the unmodified default sibling and a frozen gradient-trained `GATED_RECURRENT` (GRU) baseline.
   - *Falsifier:* Withdrawn evolved substrate fails to beat unmodified default sibling or frozen GRU on unseen World 2 (`108101..108108`).

4. **H4.4 — Causal Necessity of Evolved Parameter Groups (PI `#7503060884` §2):**
   - *Claim:* Reverting individual evolved parameter groups (`REVERT_REGIONAL_MOD`, `REVERT_FLUID_REGIONS`, `REVERT_RADIAL_PROTOS`, `REVERT_RECEPTIVE_REC`, `REVERT_PLASTICITY_RULES`, `REVERT_TIMESCALES_GATE`) to default on paired sealed roots (`108101..108108`) degrades composite performance relative to `INTACT_EVOLVED`, distinguishing causal mechanism necessity from search correlation.

5. **H4.5 — Actual Live Asynchronous Linguistic Expression (`src/so08_e4_live_express.py`, Seed `I07`):**
   - *Claim:* A persistent C++ `--mode live_server` process stepping asynchronously in real time alongside a saved `.pt` L22 adapter checkpoint into frozen `Qwen3-0.6B` achieves:
     - Same sensory cue → different learned consequence (`X` in CtxA vs CtxB; `B1` pre-revision `C1` vs post-revision `C1_NEW`) on held-out roots `108105..108108`.
     - Truly unsolicited silence (`quiet_abstention_rate == 1.0`, `qwen_invoked_quiet == 0`, `idle_sw == 0`).
     - Real concurrent C++ ticks advancing during Qwen generation (`mean_ticks_elapsed_during_gen > 0`).
     - Beats `DECODER_ONLY`, `SHUFFLED_STATE`, `MAJORITY_CLASS`, and tests against `PAIRED_SWAP` and `FACTORED_LINEAR` on BOTH `SO08_FluidField` and `SO08_HeteroRecurrent`.

---

## 2. Frozen Genomes & Execution Plan (`108101..108108`)

All frozen Epoch 4 genomes are committed under `configs/so08_e4_frozen_genomes/` BEFORE any `108101..108108` execution:
- `fluid_cmaes_clip_theta.json` (CMA-ES CLIP, `18201..18204`)
- `fluid_spsa_clip_theta.json` (Persistent SPSA-PBT CLIP, `18201..18204`)
- `fluid_cmaes_synth_theta.json` (CMA-ES Synth, `18201..18204` — cross-world transfer test)
- `hetero_cmaes_clip_theta.json` (CMA-ES CLIP, `18201..18204`)
- `hetero_spsa_clip_theta.json` (Persistent SPSA-PBT CLIP, `18201..18204`)
- `hetero_cmaes_synth_theta.json` (CMA-ES Synth, `18201..18204` — cross-world transfer test)

### Sealed Holdout Matrix (`108101..108108`, Parallel 3-Node Execution)
1. **M5 Pro (`m5_heavy`):**
   - `SO08_FluidField` `eval_suite` (`N=512`, CLIP): Default, CMA-ES CLIP, SPSA-PBT CLIP, Synth-transferred (all 10 ablations).
   - `SO08_FluidField` `eval_suite` (`N=512`, Synth): Default, Synth CMA-ES (all 10 ablations).
   - `SO08_FluidField` `eval_withdrawal` (`N=512`, CLIP): Default, CMA-ES CLIP, SPSA-PBT CLIP.
   - `SO08_FluidField` `so08_e4_param_ablation.py` (`N=512`, CLIP): CMA-ES CLIP.
   - `so08_e4_live_express.py` (`108101..108104 -> 108105..108108`, real CLIP + frozen `Qwen3-0.6B` L22 `.pt` checkpoints): BOTH `SO08_FluidField` (CMA-ES CLIP) AND `SO08_HeteroRecurrent` (CMA-ES CLIP).
2. **Lenobox 12T (`lenobox_cpu`):**
   - `SO08_HeteroRecurrent` `eval_suite` (`N=512` & `N=1024`, CLIP + Synth): Default, CMA-ES CLIP, SPSA-PBT CLIP, Synth-transferred (all 8 ablations).
   - `SO08_HeteroRecurrent` `eval_withdrawal` (`N=512`, CLIP): Default, CMA-ES CLIP, SPSA-PBT CLIP.
   - `SO08_HeteroRecurrent` `so08_e4_param_ablation.py` (`N=512`, CLIP): CMA-ES CLIP.
3. **Gamian (`gamian_cuda`):**
   - `so08_e4_baselines.py` (`108101..108108`, CLIP): `ENCODER_CENTROID`, `RANDOM_PROJ_CENTROID`, `GATED_RECURRENT` (World 1 + World 2 withdrawn), `COMPOSING_GRAPH_MEMORY`.
   - `SO08_FluidField` `eval_suite` (`N=1024`, CLIP): Default & CMA-ES CLIP (scale check).

### Fail-Closed Integrity Audit
Every output JSON under `runs/so08_e4_holdout/` is audited by `src/so08_e4_analyze.py --freeze-sha <E4_FREEZE_SHA>`: `< 1 MiB`, exact `commit_sha`, roots strictly within `108101..108108`, `finite == 1`, `idle_sw == 0`, zero diff on frozen Epoch 1–3 files.
