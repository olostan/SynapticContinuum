# SO-17 Track 1B — Phase-1 Discovery Diagnostic Spec
**Replaceable Linguistic Expression Organ & Causal Attribution Bench**

- **Status:** Discovery Phase-1 (`226101..226132` seed band ONLY; zero `126xxx`/`127xxx` sealed seeds).
- **Hardware Lease:** `x299` dual-GPU (`cuda:0` RTX 3080 Ti 12 GiB `Qwen/Qwen3-4B`, `cuda:1` RTX 3060 12 GiB `HuggingFaceTB/SmolLM2-1.7B-Instruct`, `bf16`, `local_files_only=True`).
- **Owned Files:**
  - `experiments/EXP-0012-regenerative-computational-media/src/so17_t1b_expression_organ_x299.py`
  - `experiments/EXP-0012-regenerative-computational-media/results/so17_t1b_diag.json`
  - `experiments/EXP-0012-regenerative-computational-media/results/so17_t1b_synth_packets.jsonl` (if `so17_t1a_diag_packets.jsonl` not yet present)

## 1. Scientific Question
Can a replaceable external frozen LLM expression organ faithfully translate a nonlinguistic native expressive vector $z_{\text{comm}} \in \mathbb{R}^{32}$ into compositional natural language (generalizing to unseen `content × modulation × history` combinations), remain invariant across two distinct LLM families (`Qwen3-4B` vs `SmolLM2-1.7B-Instruct`), shift causally under `CONTENT_SWAP_ATTRIBUTION`, and avoid hallucination on silence, norm-matched Gaussian noise, and shuffled latents—without hardcoded dictionaries or oracle label leakage?

## 2. Interface & Calibration Discipline
- **Bridge (`LinearPrefixBridge`, `fp32`):** Separated `z`-independent task framing (`k_task=6` soft tokens) + low-rank linear continuous signal map `32 -> 16 -> k_sig*d_LLM` (`k_sig=12`, `Dropout(0.10)`), trained ONLY on `CAL` anchors with zero world-oracle leakage at test time.
- **Strict Compositional Split:** $4 \times 4 \times 3 = 48$ `(content, modulation, history)` triples split 24/24 by parity `(c + m + h) % 2` into `CAL` (calibration anchors, 3 noisy $z_{\text{comm}}$ exemplars each) and `HELDOUT_COMBO` (strictly zero seen triples).
- **Zero Leakage at Test Time:** LLM receives ONLY a byte-identical neutral prompt prefix (`"Signal: <<SIG>> Express concisely."`) plus the continuous soft-prefix embeddings. No `eval_oracle`, `event_type`, `history_id`, or `g_init` text is supplied.

## 3. Controls & Baselines
1. **`SIMPLE_TRANSPARENT_READOUT`:** Ridge + Logistic + 1-NN cosine linear readout directly on $z_{\text{comm}}$ (calibrated on `CAL` only) + unsupervised `CAL`-only norm/PCA-subspace gate. Reported honestly alongside LLMs.
2. **`WHOLE_STATE_OBSERVER_LLM`:** Frozen LLM prompted with passive numeric telemetry (`tick, g_init, norm, mean, std, min, max, top_dims`) instead of $z_{\text{comm}}$ soft-prefix.
3. **`SHAM_AND_SILENCE_HALLUCINATION_CONTROL`:** Evaluates (a) `SHAM_SILENCE` ($z \approx 0$), (b) `SHAM_NOISE` (Gaussian noise exact L2-norm matched to active packets), and (c) `SHAM_SHUFFLED` (coordinate-permuted active packets). Reported in **two modes**:
   - `RAW_BRIDGE`: Zero external gate (exposes native LLM hallucination propensity on noise/silence).
   - `CALIBRATED_ORGAN`: Adds unsupervised `CAL`-only norm + PCA-subspace residual gate ($r=12$, fitted strictly on active `CAL` vectors with zero noise training).
4. **`CONTENT_SWAP_ATTRIBUTION`:** Keeps prompt prefix byte-identical, swaps $z_{\text{comm}}(A) \leftarrow z_{\text{comm}}(B)$ across 24 held-out pairs, and measures shift rate to `oracle(B)`.
5. **Cross-Organ Replacement Independence:** Runs exact same native packets concurrently on `Qwen3-4B` (`cuda:0`) and `SmolLM2-1.7B-Instruct` (`cuda:1`) and reports factor agreement and Cohen's $\kappa$.
