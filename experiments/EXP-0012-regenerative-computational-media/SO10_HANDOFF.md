# SO-10 Handoff — From SO-09 Inner-World Foundations to Raw Perception, Large-Capacity Lifelong Memory & Calibrated Unsolicited Expression

- **From:** EXP-0012 SO-09 (`experiment/exp-0012-so09-inner-world`, Epoch A freeze `c21f6cc9` on `109001..109008`, Epoch B freeze `2190f5d6` on `109101..109108`)
- **Preserved Frozen Evidence:** `runs/so09_epoch_a_holdout/` (`37/37 PASS`, `so09_epoch_a_tables_generated.md`), `runs/so09_epoch_b_holdout/` (`15/15 PASS`, `so09_epoch_b_tables_generated.md`), `configs/so09_discovery/`, `configs/so09_frozen/`, `so09_manifest.yaml`
- **Living Seed Commons:** [ideas/README.md](../../ideas/README.md) · [ideas/fast-slow-bilinear-replay-and-meta-plasticity.md](../../ideas/fast-slow-bilinear-replay-and-meta-plasticity.md)

---

## 1. What SO-09 Verified (And Honest Limits)

1. **Complementary Fast/Slow Delta-Rule + Modern Hopfield + Hadamard Context (`HFC`, `109001..109008`):**
   - `paired_pref_reversal = 1.000`, `w2_paired_pref_reversal = 1.000`, `untouched_1hop_post = +0.3618`, `untouched_a2c2_post = +0.4582`, `2hop_settled = +0.3473`, `disc_ctx_min = +0.4489` (vs `no_mult_ctx = -0.4175`).
   - **Endogenous silent transitive shortcut (`2hop_1step = +0.0805`):** Beat ALL 5 silent controls (`no_idle / elapsed_passive / freeze_plast_silent = -0.0017`, `shuffled_silent_state = +0.0373`, `fixed_replay = +0.0327`) AND all 4 baselines (`COMPOSING_GRAPH_MEMORY -0.0951`, `ADAPTIVE_LINEAR_W2 -0.0210`, `ADAPTIVE_GRU -0.0237`), with `idle_sw_calls = 0` and `resume_max_abs_diff = 0.0`.
   - *Honest limit:* `ADAPTIVE_GRU` still leads `HFC` in raw `disc_ctx_min` (`+1.0020` vs `+0.4489`) and `u1v1_post` (`+0.8887` vs `+0.3618`).

2. **True 3-Modality Cross-Modal Silent Bridging (`MultimodalHFC`, `109001..109008`):**
   - 3 independent ports (`P_vis 96x512`, `P_aud 96x64`, `P_txt 96x512`, zero shared embedding) achieved **`xmodal_2hop_1step = +0.2626`** (vs `no_idle = -0.0234`, `MODALITY_CONCAT_LINEAR = 0.0`, `CROSSMODAL_GRAPH = 0.0`), **`late_naming_1step = +0.1439`**, and **`xmodal_ctx_min = +0.4351`** (vs `-0.4202`).

3. **5-Session Lifelong Persistence & 3-Hop Multi-Sleep Consolidation (`LifelongHFC`, `109101..109108`):**
   - `resume_max_abs_diff = 0.0` across 5 sessions; **`s3_3hop_1step = +0.0967`** (`A1->D1` across 3 sleep cycles, beating all 5 silent controls `<= +0.0051`); `s5_dormant_revival = +0.3865` vs `s5_false_memory_ctrl = +0.2338`.
   - *Honest limit:* `fixed_64_cap` matched `intact` because the 5-session protocol used `< 64` active Hopfield slots; scaling beyond 64 distinct relations is needed to test dynamic slot recruitment/pruning under capacity pressure.

4. **Closed-Loop Active Embodied Exploration (`so09_active_world.py`, `109101..109108`):**
   - `ACTIVE_LP_HFC` (LP + dishabituation + 10-tick `REST_CONSOLIDATE` bouts) escaped the noisy-TV distractor (`0.0306` vs `0.9361` pure novelty & `0.1667` passive) and won `2hop_1step = +0.0982` (vs `PASSIVE_MATCHED = -0.0460`), with `state_swap_flip = 0.8750`.

5. **Real-Substrate Continuous Education (`I06` / Gate G4, `109001..109008` & `109101..109108`):**
   - `EDU_TSCL` (`teacher_calls_test=0`) beat `TEACHER_FREE`/`TEACHER_ONLY` on `curric_2hop` (`+0.1998` vs `+0.1463`/`+0.0531`), `wrong_prior_corr` (`+0.4295`), and `w2_ctx_min` (`+0.3156` vs `fresh_init +0.2910`).
   - *Honest limit:* `EDU_TSCL ≈ SHUFFLED_FEEDBACK` (`+0.3156` vs `+0.3155`) proves curriculum sequencing drives the gain rather than scalar `mod_fb`, and `fresh_init` still led `w2_paired_rev` (`1.00` vs `0.625`).

6. **Live Async & Unsolicited Speech (`I07` / Gate G5 — `PROVISIONAL / OPEN`):**
   - `GATED_LIVE_ASYNC` (`0.6875`, `alert_exact=0.375` on `109001..109008`) and `UNSOLICITED_GATED_HFC` (`0.6136`, `alert_exact=0.15`, `ctx_flip=1.000` on `109101..109108`) achieved **`quiet_fa_rate = 0.0` with zero hardcoded `"Rest"` guard**, beating `GATED_FACTORED_LINEAR`, `PERIODIC_SPEECH`, `DECODER_ONLY`, and `SHUFFLED_STATE`.
   - *Honest limit:* `alert_exact_acc` (`0.15..0.375`) and `same_cue_b1_exact_c1_to_c1new` remain low.

7. **`MetaPlasticMLP v1–v3` (`I05`/`I16`):**
   - `v3_context_replay` reached `paired_rev=1.000`, `disc_ctx_min=+0.3083`, `2hop_settled=+0.3658` on `109101..109108`, **but** `2hop_1step` was null (`+0.0036` vs `v3_no_replay +0.0039`) and `v3_no_mlp` was close (`+0.2824`).

---

## 2. Concrete SO-10 Starting Priorities

- **Fresh Root IDs for SO-10:** Discovery `19601..19699`, Sealed Holdout `110001..110008` (verify zero collision with `<= 19599` and `<= 109199`).
- **Priority 1 — Close Gate G5 (`I07`):** Improve exact consequence decoding (`alert_exact_acc` and `same_cue_b1_exact_c1_to_c1new`) in `so09_unsolicited_live.py` without any hardcoded `"Rest"` guard (e.g., richer multi-vector state/prediction prefix or contrastive alignment on the 512-d `x_hat` readout).
- **Priority 2 — Stress-Test Dynamic Hopfield Capacity (`> 64` Distinct Relations):** Test `LifelongHFC` (`M_MAX=256` vs `fixed_64_cap`) on `80–200` distinct transitions across `10+` sessions to directly validate consolidation-based pruning under genuine slot pressure.
- **Priority 3 — Raw Continuous Multimodal Streams (`I08`):** Move beyond pre-averaged ZCA vectors to unsegmented continuous audio/vision frame streams (`audio_frames_zca.bin` + raw video/text windows) and test genuine asynchronous multi-rate arrivals.
- **Priority 4 — Learned Plasticity Beyond Analytical Delta-Rule (`I05`/`I16`):** Investigate why TBPTT-trained `phi_theta` added little over `v3_no_mlp` and whether longer silent unrolls or structured hypernetwork/meta-learned `W_slow` consolidation rules unlock `2hop_1step > 0` in `MetaPlasticMLP`.
