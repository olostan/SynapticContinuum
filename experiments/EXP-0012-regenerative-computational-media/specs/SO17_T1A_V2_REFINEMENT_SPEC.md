# SO-17 Track 1A-v2 — Discovery Refinement Specification

- **Track:** 1A-v2 (Factorized Sub-Column $R_{\text{comm}}$ & Silent-Gap Associative Persistence)
- **Hardware Lease:** M5 Pro CPU (`clang++ -O3 -std=c++20`)
- **Discovery Seeds:** `226051..226058` (`n=8` independent roots; sealed `126xxx`/`127xxx` untouched)
- **Source:** `experiments/EXP-0012-regenerative-computational-media/src/so17_t1a_v2_endogenous_expression.cpp`
- **Outputs:**
  - `experiments/EXP-0012-regenerative-computational-media/results/so17_t1a_v2_diag_summary.json`
  - `experiments/EXP-0012-regenerative-computational-media/results/so17_t1a_v2_diag_packets.jsonl`

## 1. Mechanistic Problems Addressed from Track 1A Phase-1
In Phase-1 (`so17_t1a_endogenous_expression.cpp`), `NATIVE_R_COMM` outperformed `WHOLE_STATE_LINEAR/BILINEAR` on `AV_Q` (`0.999` vs `0.822`), `HAB_Q` (`0.834` vs `0.782`), `UNS_H` (`0.739` vs `0.689`), `TW_CD` (`0.163` vs `0.063`), and `26.6x` transplant selectivity, **but lost on**:
1. **Unseen `(M, C)` compositionality (`UNS_J`: `0.187` vs `WHOLE_STATE_BILINEAR 0.434`)** due to `M x C` and `H x (M, C)` cross-talk in a monolithic `R_comm` E/I sheet and hyper-WTA `S_ctx`.
2. **No-input internal initiation ratio (`NOIN_S / NOIN_F`: `1.69x` vs `WHOLE_STATE_LINEAR 2.38x`)** due to rapid `W_rec_s` decay and an artificial `ctx_norm > 0.08f` cutoff on `W_dd` during zero-input gaps.

## 2. Track 1A-v2 Refinements & Adversarial Audit Fixes
1. **Factorized Sub-Column $R_{\text{comm}}$ (`D_COMM = 176` = `80 + 48 + 48`):**
   - **Sub-column S (`80` units, `10x8`, `20` inh):** Fast/phasic sensory pathway from `S_ctx` (`RF_FAN_S = 96` distributed RFs) with local Oja/contingent RF plasticity, mild **within-subcolumn** divisive E/I (`global_inh_w = 0.35`), smooth tonic operating point (`0.85 * sens_amp`), and zero `R_deep`/history cross-talk. Projects into `z[0..9]` (10 early) and `z[16..21]` (6 late).
   - **Sub-column M (`48` units, `8x6`, `12` inh):** Contextual-modulation pathway integrating `S_ctx` (`RF_FAN_M = 96` distributed RFs) + short contextual trace `r_ctx_ctx` (`5%`) + 4D modulators `0.12 * G_mod_m * mods`, **within-subcolumn** divisive E/I (`global_inh_w = 0.35`) and Oja plasticity. Projects into `z[10..13]` (4 early) and `z[22..25]` (4 late).
   - **Sub-column H (`48` units, `8x6`, `12` inh):** Durable-history & significance pathway reading `R_deep` (`RF_FAN_D = 32`), slow passive history trace `r_hist` (`G_hist_h`, accumulated strictly inside `R_deep` on active surprising transitions and never injected back into `R_deep`), `sig_curr`, `G_mod_h * mods`, and local Hebbian attractor `W_h_attr` (strictly inside Sub-column H). Projects into `z[14..15]` (2 early) and `z[26..31]` (6 late).
   - **Zero speaking reward, purely local plasticity.**
2. **Stronger Silent-Gap Associative Reactivation:**
   - Smooth superposition in `S_ctx` (`smooth_div = true`, `global_inh_w = 2.60`) + multi-trial `W_rec_s` (`Cue -> Content`, suppressed on calm inputs) cleanly seeds `R_deep` at `k=0` of `I_ext = 0` while purging prior cue inertia.
   - Significance-gated (`prev_sig > 0.165`) self-reverberatory working memory in `R_deep` (`deep_self` paced by slow adaptation `b_deep`, terminating naturally within ~15–25 ticks) yields `NOIN_S / NOIN_F = 3.69x` (`0.120 / 0.033` across `n=8`) without leaking into neutral calm gaps (`MUND_Q = 0.994`).
3. **Adversarial Audit Fixes:**
   - **Fair `FIXED_THRESHOLD_ALERT`:** Uses the full scalar drive-minus-modulator score (including `sig_curr`, `m_vig`, `m_cur`, `m_sat`, `m_avr`), calibrated on `dev` emission rate (`NOIN_S / NOIN_F = 3.26x`, `SPEC_I = 0.351`).
   - **No silent-packet zero shortcut:** `silent_control` packets export actual live `R_comm` `z_comm` via smooth soft-normalization (`1 / sqrt(0.025 + ||z||^2)`), verified on `n=400` `silent_control` rows (`zero_norms = 0`, `norm_min = 0.9868`, `norm_mean = 0.9943`).
   - **No generator-matched hardcoded norm gates (`0.06 / 0.65 / 1.25 / 1.38`):** Replaced by adaptive running statistics (`x_norm_ema`, `outcome_x_ema`, `surp_ema`, `outcome_surp_ema`, `surp_dev`, `cos_xin_prev`) and efference-prediction cosine mismatch (`pred_cos`).
4. **Organ-Free Development -> Late Organ Attachment (`LATE_ATTACH`):**
   - A 5th fork at `t=1600` has its $R_{\text{comm}}$ organ completely detached and frozen (`detach_r_comm_organ = true`: zero emissions, zero $R_{\text{comm}}$ plasticity) during `t=1600..2100`, then re-attached at `t=2100` (`freeze_plast = true` during probing).
   - Observed (`n=8`): `DetachedEmits = 0`, `CoreRet = 0.611`, `NOIN_S = 0.059` vs `NOIN_F = 0.028` (`2.1x`), and `TwinA HistAlign = 0.418` (honest boundary: without post-attachment `R_comm` plasticity or contingent efferent echoes, frozen pre-fork `W_cd_slow` and `m_cur=0` partially misalign `z_comm` despite core retention).

## 3. Observed Discovery Benchmark (`n=8`, Seeds `226051..226058`, `24.06s`, `OS-Ckpt = 8/8` diff `0.0e+00`)
- `NATIVE_R_COMM_V2`: `SENS=0.176`, `MUND_Q=0.994`, `HAB_Q=0.895`, `AV_Q=1.000`, `NOIN_S=0.120`, `NOIN_F=0.033` (`3.69x`), `SPEC_I=0.469`, `UNS_H=1.000`, `UNS_M=0.967`, `UNS_C=0.857`, `UNS_J=0.824`, `TW_IDV=0.075`, `TW_CD=0.178`.
- Causal interventions (`NATIVE_R_COMM_V2`): `Transplant Flip = 0.892` vs `Sham = 0.000` (`892.1x` selectivity), `Packet Swap = 1.000`, `Ablate Core Ret = 0.602`.
- Strengthened `FIXED_THRESHOLD_ALERT`: `SPEC_I=0.351`, `NOIN=3.26x`, `UNS_J=0.515`, `TW_CD=0.000`.
- `WHOLE_STATE_LINEAR_OBSERVER` / `WHOLE_STATE_BILINEAR_OBSERVER` (core `S_ctx + R_deep + 4D mods + r_hist`, 516D/900D): `AV_Q=0.794/0.790`, `SPEC_I=0.159/0.166`, `NOIN=3.11x/3.09x`, `UNS_J=0.973/0.820`, `TW_CD=0.129/0.099`.
