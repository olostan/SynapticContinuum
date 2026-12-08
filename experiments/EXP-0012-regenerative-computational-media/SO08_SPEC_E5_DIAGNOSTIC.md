# EXP-0012 SO-08 Epoch 5 Prospective Diagnostic Specification (`SO08_SPEC_E5_DIAGNOSTIC.md`)

- **Campaign:** EXP-0012 / SO-08 (`olostan/SynapticContinuum#60`) — Bounded Epoch 5 Final Diagnostic (within original `21:56 PST` cutoff)
- **Triggering Review:** Final PI Epoch 4 Scientific Review [`#61#issuecomment-7505324054`](https://github.com/olostan/SynapticContinuum/pull/61#issuecomment-7505324054) §6
- **Preservation Guarantee:** ALL frozen SO-01..SO-07, Epoch 1–3 (`ac66a397`, `108001..108008`), and Epoch 4 (`e67ef356`, `108101..108108`) artifacts remain 100% untouched. No retuning of E4 genomes, no broad optimization campaign, no paid compute, no deadline extension.
- **Fresh Sealed Epoch 5 Diagnostic Roots (UNTOUCHED PRIOR TO E5 FREEZE):** `108201, 108202, 108203, 108204, 108205, 108206, 108207, 108208` (`n = 8`).
  - Live async audit split: `108201..108204` (train) → `108205..108208` (test), `transductive=False`.

---

## 1. Bounded Diagnostic Questions & Falsifiers (PI `#7505324054` §6)

### D5.1 — Common Serialized Sensory World & Genuine Paired Pre/Post Association Reversal (`src/so08_e5_common_world.py`, `src/so08_e5_common_eval.cpp`)
- **Shared Sensory World:** ONE serialized CLIP-derived world per root (`vision_clip_zca.bin`, fail-closed, exact `clip_bin_sha256` recorded, `used_clip: true`, verified `max_world1_world2_cosine <= 0.30`) fed identically to:
  1. `SO08_FluidField` (frozen `fluid_cmaes_clip_theta.json`, `intact`, `readout_only`, `no_proto`) & native default
  2. `SO08_HeteroRecurrent` (frozen `hetero_cmaes_clip_theta.json`)
  3. `COMPOSING_GRAPH_MEMORY` (explicit 2-hop + context + mismatch overwrite)
  4. `RECENCY_PROTOTYPE_ONLY` (pure EMA recency baseline)
  5. `ADAPTIVE_LINEAR_W2` (online delta/Hebbian linear memory with matched post-withdrawal online updates in W1 & W2)
  6. `GATED_RECURRENT` (PyTorch GRU trained on W1, frozen weights in W2 — explicitly labeled `frozen_weights_w2: true`)
- **Genuine Reversal & Control Metrics (serialized per root `108201..108208`):**
  - `pre_shift_b1c1_disc`, `post_shift_b1_rev_disc`, `paired_pref_reversal` (`pre > 0 AND post > 0`)
  - `no_shift_b1c1_disc` (paired no-shift control), `never_old_b1_rev_disc` (paired never-old recency control)
  - `untouched_a2c2_pre`, `untouched_a2c2_post`, `untouched_delta`
  - `READOUT_ONLY_ABLATION` (freezes `W_rec` plasticity while keeping `C_proto` readout drift)
  - World 1 → unseen World 2 (`w2_pre_b1c1`, `w2_post_rev`, `w2_paired_pref_reversal`)
  - Full `is_finite_all` over all arrays (`a, z, e, m, W, U, R, C`) and runtime-incremented `idle_sw_calls`.

### D5.2 — Accurate Live Asynchronous Measurement & Representation Diagnostic (`src/so08_e5_live_audit.py`)
- **Exact Concurrent Tick Accounting:** Records `tick_at_snapshot`, `tick_before_gen`, `tick_after_gen`, `ticks_during_gen = tick_after_gen - tick_before_gen`, `queue_delay_ticks = tick_before_gen - tick_at_snapshot`, `gen_wall_ms`, `bg_tick_success_count`, and fail-closed `bg_tick_errors == 0`.
- **Matched Cue-Only Training & Dual-Context Same-State Testing:** Trains frozen `Qwen3-0.6B` L22 adapter ONLY on cue-only probe states from `108201..108204`, saves `.pt` checkpoint with exact `ckpt_sha256`, and evaluates on `108205..108208` AFTER both contexts are acquired in the same persistent state.
- **5 Arms:** `FORCED_READOUT` (representation separability without gate), `GATED_LIVE_ASYNC` (`p_speak >= tau` without `"Rest"` suppression), `DECODER_ONLY`, `SHUFFLED_STATE`, `FACTORED_LINEAR`.

### Fail-Closed E5 Audit Rules (`src/so08_e5_analyze.py`)
- Exact `set(roots) == {108201..108208}` (or exact train/test split for live), explicit `per_root` array required, `used_clip == True`, `clip_bin_sha256` present, exact `commit_sha == E5_FREEZE_SHA`, no default fill-ins for `finite` or `idle_sw_calls`, `< 1 MiB` per file.
