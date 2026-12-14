# SO-17 Track 1B-v2 — Replaceable Linguistic Organ Comparison on Real Track 1A Native Packets

- **Status:** Discovery Refinement (`226151..226154` seed band ONLY; zero `126xxx`/`127xxx` sealed seeds).
- **Parent Evidence:**
  - `results/so17_t1a_diag_packets.jsonl` (`2,544` real native expressive packets from `so17_t1a_endogenous_expression.cpp`, `226001..226008`).
  - `results/so17_t1b_diag.json` (Phase-1 synthetic fixture: `CalManifoldGate` eliminated `1.000 -> 0.000` sham hallucinations, while monolithic `LinearPrefixBridge` suffered autoregressive parity bias `0.198/0.156` and cross-organ agreement `0.083`).
- **Hardware Lease:** `x299` dual-GPU (`cuda:0` RTX 3080 Ti 12 GiB `Qwen/Qwen3-4B`, `cuda:1` RTX 3060 12 GiB `HuggingFaceTB/SmolLM2-1.7B-Instruct`, `bf16`, `local_files_only=True`), thermal hygiene `<82°C` (`torch.inference_mode()`, `2.5s` cool pauses + adaptive thermal guard).
- **Owned Paths:**
  - `experiments/EXP-0012-regenerative-computational-media/specs/SO17_T1B_V2_REAL_PACKETS_SPEC.md`
  - `experiments/EXP-0012-regenerative-computational-media/src/so17_t1b_v2_real_packets_x299.py`
  - `experiments/EXP-0012-regenerative-computational-media/results/so17_t1b_v2_real_packets.json`

## 1. Scientific Goal & Hypotheses
Evaluate **three genuinely distinct replaceable linguistic organ architectures** head-to-head on **REAL Track 1A native packets** (`root_id = 0..3`, seeds `226151..226154`) across both frozen LLM families (`Qwen3-4B` and `SmolLM2-1.7B-Instruct`), with zero `eval_oracle` leakage, diversified phrasing (4 paraphrases/factor + multiple sentence structures), and fair `CAL`-calibrated baselines:

1. **Organ A (`MONOLITHIC_SOFT_PREFIX`):** Phase-1 monolithic `LinearPrefixBridge` (`32 -> 16 -> 12*d_llm`), fixed canonical clause order `(C, M, H)`, no native sham calibration.
2. **Organ B (`FACTORIZED_SUBSPACE_PREFIX + NATIVE_ABSTENTION`):** Orthogonalized factor subspace projectors (`C`, `M`, `H` -> separate `4`-token soft-prefix slots) + auxiliary `CAL` factor supervision + **clause-order permutation & dropout** (breaking autoregressive left-to-right parity bias) + **native contrastive sham/silence calibration** (`CAL`-derived silence, norm-matched noise, and shuffled latents -> `[ABSTAIN]`) via a differentiable `CAL`-manifold validity gate inside the bridge. Evaluated BOTH **Raw** (native abstention) and **`+ CalManifoldGate`**.
3. **Organ C (`CALIBRATED_CONTINUOUS_READOUT_VERBALIZER`):** Transparent L2-regularized Logistic Regression fitted strictly on `CAL` (`Z_cal` only) maps $z_{\text{comm}} \in \mathbb{R}^{32}$ into calibrated continuous factor probabilities $(p_c, p_m, p_h)$ plus an unsupervised `CAL`-derived `manifold_conf` score (`norm`, `pca_rho`, `max_cal_cos`). The frozen LLM receives **only** those continuous numeric scores (plus neutral axis definitions and 4 diverse `CAL` calibration exemplars; zero canned phrases, zero world description) and generates natural language or `[ABSTAIN]` when confidence is below the calibrated floor. Evaluated BOTH **Raw** and **`+ CalManifoldGate`**.

## 2. Leakage-Free Splits & Controls on Real Track 1A Data
Per root (`0..3`):
- **`CAL` (Calibration ONLY):** Non-silent packets from `("dev", "fork_train", "cue_setup", "sensory_probe", "habituation_repeat")` with `content_id in 0..3`, `mod_id in 0..2`, `history_id in 0..1`, `not is_unseen_combo`.
- **`HELDOUT_TWIN`:** Strictly held-out `twin_probe` packets (`content_id >= 0, mod_id >= 0`), containing matched `SAME_INPUT_DIFF_HISTORY` twin pairs (`twin_pair_id >= 0`, `history_id = 0` vs `1`).
- **`HELDOUT_UNSEEN`:** Strictly held-out `is_unseen_combo == True` packets (`(m, c) in {(0,3), (1,0), (2,1)}`).
- **`NO_INPUT_INTERNAL`:** Genuine `is_no_input=True` reactivation packets (`event_type == "no_input_internal"`, `regime == "no_input_incubation"`, `content_id >= 0`), contrasted against `SILENT_CONTROL`.
- **`SHAM_AND_SILENCE`:**
  - `SILENT_CONTROL`: Real Track 1A `event_type == "silent_control"` packets (explicitly flagged: v1 Track 1A zeroes `z_comm = 0`, making norm separation trivial).
  - `SHAM_NOISE`: Norm-matched (`||z|| = 1.0`) Gaussian noise (norm cannot separate active vs sham).
  - `SHAM_SHUFFLED`: Coordinate-permuted active `HELDOUT_TWIN` packets (`||z|| = 1.0`, identical marginal values).
- **Honest Baselines & Causal Attribution:**
  1. `SIMPLE_TRANSPARENT_READOUT` (no LLM): L2 Logistic Regression + `CalManifoldGate`.
  2. `WHOLE_STATE_OBSERVER_LLM` (**Fair `CAL`-calibrated**): Frozen LLM receives passive numeric telemetry (`tick, is_no_input, g_init, norm, mean, std, min, max, peak_dims`) WITH 8 balanced `CAL` few-shot examples + 2 abstention boundary rules from the same root.
  3. `SAME_INPUT_DIFF_HISTORY` twin verbalization (`diff_text_rate`, `twin_history_divergence_acc`).
  4. `CONTENT_SWAP_ATTRIBUTION` (`z_comm(A) <- z_comm(B)` under byte-identical prompt framing).
  5. Cross-organ replacement agreement (`Qwen3-4B` vs `SmolLM2-1.7B`, Cohen's $\kappa$).
