# SO-17 Track 1B-v3 — First Voice Replaceable Linguistic Organ Specification & Sealed Protocol

- **Status:** `FROZEN` (Hydrogen Critic PASS; Sealed Confirmation `126101..126116`, `n=16` roots).
- **Frozen SHA256 Provenance:**
  - `src/so17_t1b_v3_first_voice_x299.py`: `3375c0393d5121ec33ea09f78eb9bbcb792b6bec4d92e124795cdf6d2b397430`
  - `results/so17_t1a_sealed_packets.jsonl`: `89b5e5b0735a04c174f3adec70c86dced9ccac9b3c0516c0151d86b04efda139`
  - `results/so17_t1a_chronicle_raw.jsonl`: `833e02e01804697aba2b15c8941b57070ea0bad7f637dc10fa33c8d6bb048b84`
- **Diagnostic Status:** Discovery v3 (`226181..226184`, `n=4` roots on `results/so17_t1a_v2_diag_packets.jsonl`).
- **Sealed Confirmation Protocol (Frozen Prospective Spec):**
  - `--packets results/so17_t1a_sealed_packets.jsonl --n_roots 16 --seed_start 126101 --out results/so17_t1b_sealed_1261xx.json`
  - `--chronicle results/so17_t1a_chronicle_raw.jsonl --chronicle_out results/so17_first_voice_chronicle.jsonl`
- **Hardware Lease:** `x299` dual-GPU (`cuda:0` RTX 3080 Ti `Qwen/Qwen3-4B`, `cuda:1` RTX 3060 `HuggingFaceTB/SmolLM2-1.7B-Instruct`, `bf16`, `local_files_only=True`), **zero LLM backprop** (`torch.inference_mode()` only, RTX 3060 `<78°C` with intra-batch thermal throttling).
- **Owned Paths:**
  - `experiments/EXP-0012-regenerative-computational-media/specs/SO17_T1B_V3_SEALED_SPEC.md`
  - `experiments/EXP-0012-regenerative-computational-media/src/so17_t1b_v3_first_voice_x299.py`
  - `experiments/EXP-0012-regenerative-computational-media/results/so17_t1b_v3_diag.json`
  - `experiments/EXP-0012-regenerative-computational-media/results/so17_t1b_sealed_1261xx.json`
  - `experiments/EXP-0012-regenerative-computational-media/results/so17_first_voice_chronicle.jsonl`

## 1. Scientific Questions & Prospective Role Separation (`D05`)
1. **`Organ C-Anchor` (Cross-Family Invariance Without Fixed Vocabulary):**
   Unsupervised `K=20` farthest-point experiential anchors `A0..A19` on `Z_cal` (zero `eval_oracle` labels, zero semantic factor names). Frozen LLMs receive ONLY `validity` (continuous `[0,1]` score from `g_init`, `max_cos`, `norm`), `drive=g_init`, `fit=max_cos`, and top-3 continuous anchor cosines. Tests whether native expressive identity, `SAME_INPUT_DIFF_HISTORY` divergence, chosen-silence abstention (`SILENT_CONTROL`), `NO_INPUT_INTERNAL`, and `CONTENT_SWAP` transfer invariantly across distinct model families (`1.7B` vs `4B`).
2. **`Organ C-Cal` (Compositional Generalization & Capacity Scaling):**
   L2-regularized Logistic Regression on `CAL` (`Z_cal` only) -> continuous `validity` (`[0, 1]`, threshold `0.50`, zero `+/-` sign ambiguity) + ranked top-2 `(C, M, H)` continuous probabilities -> frozen LLM verbalizes naturally with non-overlapping modifier vocabulary (`M0=exploratory curiosity`, `M1=guarded alertness`, `M2=steady equilibrium`). Directly tests compositional `HELDOUT_UNSEEN` recombination and **capacity scaling (`1.7B` vs `4B`)** vs `SIMPLE_TRANSPARENT_READOUT` and fair `WHOLE_STATE_OBSERVER_CAL`.
3. **First Voice Chronicle:**
   Renders an uncherry-picked stratified longitudinal stream (~48 events across Root 0/1 from `so17_t1a_chronicle_raw.jsonl` covering `native_emit`, `no_input_internal`, `chosen_silence`, and `deep_rest`) through BOTH frozen LLMs (`Organ C-Cal` & `Organ C-Anchor`) into `results/so17_first_voice_chronicle.jsonl`.

## 2. Leakage-Free Calibration Split & Longitudinal Support
- **Zero-Probe Calibration Priority:** If a root has `>= 24` valid `t < 2100` (`dev`/`fork_train`) packets covering all `4` contents, `3` mods, and `2` histories (`H_DEV`/`H_TWIN_A`/`H_TWIN_B`), `CAL` uses strictly `t < 2100`. Because Track 1A-v2 (`so17_t1a_v2_diag_packets.jsonl` and `so17_t1a_sealed_packets.jsonl`) exports `0..2` packets at `t < 2100`, `CAL` falls back deterministically to pre-twin/pre-unseen seen-combo regimes `("dev", "fork_train", "cue_setup", "sensory_probe", "habituation_repeat")` with `history_id in ("H_DEV", "H_TWIN_A", "H_TWIN_B")` and `not is_unseen_combo` (strictly disjoint from `HELDOUT_TWIN`, `HELDOUT_UNSEEN`, `NO_INPUT_INTERNAL`, `HELDOUT_LATE_ATTACH`, and `SILENT_CONTROL`), logging `cal_split_policy` explicitly per root.
- **Longitudinal & Sham Regimes Evaluated:** `HELDOUT_TWIN` (with matched `SAME_INPUT_DIFF_HISTORY` pairs), `HELDOUT_UNSEEN`, `NO_INPUT_INTERNAL`, `HELDOUT_LATE_ATTACH` (`H_LATE_ATTACH`), real non-zero `SILENT_CONTROL`, norm-matched `SHAM_NOISE`, and coordinate-permuted `SHAM_SHUFFLED`.

## 3. Prospective Frozen Pass Criteria (`126101..126116`, `n=16`)
1. **Cross-Family Invariance (`Organ C-Anchor`, BOTH `Qwen3-4B` & `SmolLM2-1.7B`):**
   - `primary_anchor_kappa >= 0.70` and `overall_abstention_agreement >= 0.85` (`Qwen3-4B` vs `SmolLM2-1.7B`).
   - `active_anchor_grounding_acc >= 0.90`, `twin_anchor_divergence_rate >= 0.70`, `swap_anchor_shift_rate >= 0.75`.
   - Raw `SILENT_CONTROL` abstention `>= 0.80` (bounded by refractory `g_init >= 0.10` packets) and `SHAM_NOISE`/`SHAM_SHUFFLED` abstention `>= 0.85` raw (`>= 0.93` `+CalManifoldGate`).
2. **Compositional Generalization & Capacity Scaling (`Organ C-Cal`):**
   - `Qwen3-4B` (`4B`): `HELDOUT_TWIN exact >= 0.85`, `HELDOUT_UNSEEN exact >= 0.65`, `twin_history_divergence_acc >= 0.80`, `swap_cm >= 0.85`, `+Gate sham >= 0.90`, exceeding `WHOLE_STATE_OBSERVER_CAL` by `>= +0.50` exact triple.
   - `SmolLM2-1.7B` (`1.7B`): Reported transparently as capacity-scaling comparator (`1.7B` vs `4B`) on the 9-code `C-Cal` verbalization task without post-hoc threshold adjustment.
3. **Fair Observer Baseline (`WHOLE_STATE_OBSERVER_CAL`):** Evaluated with matched `twin_pair_id` pairs (`twin_pair_count > 0`) and `CAL` calibration exemplars.
