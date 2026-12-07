# EXP-0012 SO-07 — Track 2 Prospective Sealed Holdout Specification (`SO07_SPEC_LATENT_EXPRESS.md`)

- **Freeze Checkpoint:** SO-07 Track 2 Prospective Freeze (to be reviewed by `@skeptic-auditor` and `@coordinator` and committed **before** running any untouched holdout root `107001..107008`).
- **Untouched Sealed Holdout Roots:** `107001..107008` (`n = 8`, strictly disjoint from discovery `17001..17004` and all SO-01..SO-06 roots).
- **Source Files:**
  - `experiments/EXP-0012-regenerative-computational-media/src/so07_state_capture.cpp`
  - `experiments/EXP-0012-regenerative-computational-media/src/so07_latent_express.py`
  - *(Plus `C1-v2` / `ALT-v2` leak-free state dumps for Suite LE-2 once finalized and audited.)*

---

## Mandatory Strict Information Barrier & Fail-Closed Audit Invariants

1. **100% Frozen LLM Decoder:** `Qwen/Qwen3-0.6B` (`local_files_only=True`, `requires_grad=False` on all parameters, `do_sample=False`).
2. **Tiny Trainable Adapter (`< 500k` params, `189,578` actual):** Bottleneck MLP (`LayerNorm -> Linear(64,128) -> GELU -> Linear(128, 6*64) -> Linear(64, 1024) + slot_emb`) mapping **ONLY** distributed temporal SC population activity (517-d `L_assoc`: 4 causal time windows × 128 spatial regions + 5 global non-semantic scalars, reduced via train-only unsupervised SVD/PCA-64) + fixed task-neutral prompt (`"Report internal state."`, identical across ALL conditions).
3. **Zero Leakage:**
   - **BANNED** from adapter/decoder inputs: source observations, target labels, role IDs, `pre_trace`, `a_cos`/`c_cos`, `hazard_learned`, or any `DEFER`/`EMIT_ALERT` prompt text.
   - `sensory_writes_during_expression == 0`, `feedback_to_continuum == false`, `prompt_leak_audit == true`, `finite_audit == true`.
4. **Zero Episode-Boundary Leakage:** Within-seed temporal splits (`65%` train / `35%` test) snap split boundaries to inter-episode gaps (`> 5` ticks) so multi-tick snapshots of the same episode never straddle train and test.
5. **Fail-Closed JSON Schema:** Complete `per_seed` arrays (`107001..107008`), `summary` (mean ± std), `exemplars` (actual generated utterances), `commit_sha`, and `wall_s`.

---

## Suite LE-1 — `C1` Conditioning Depth Curve (`L0` vs `L14` vs `L22`) & Blind Causal Controls (`gamian_cuda`, `n = 8`)

- **Command / Protocol:**
  - Capture dense within-seed states (`107001..107008`) via `exp0012_so07_state_capture --seeds 107001..107008` (verifying asynchronous background ticking `sw_delta == 0`, monotonic `step_count`, `finite == 1`).
  - Evaluate 3 conditioning depths on the exact same frozen `Qwen/Qwen3-0.6B` and exact same `107001..107008` states (`--split-mode within_seed --pca-dim 64 --epochs 45`):
    - `L0` (`--conditioning post_prompt`) -> `runs/so07_holdout/so07_latent_express_l0.json`
    - `L14` (`--conditioning mid_layer --mid-layer 14`) -> `runs/so07_holdout/so07_latent_express_l14.json`
    - `L22` (`--conditioning mid_layer --mid-layer 22`) -> `runs/so07_holdout/so07_latent_express_l22.json`
    *(In `mid_layer`, conditioning is injected at the `K=6` virtual slot positions during prefill only, keeping KV cache 100% coherent during autoregressive generation.)*
- **Mandatory Blind Causal Controls (all evaluated on every seed):**
  - `INTACT_SC_STATE`, `DECODER_ONLY` (zero prefix), `SHUFFLED_STATE` (per-sample feature permutation), `COUNTERFACTUAL_STATE_SWAP` (`B1_C1 <-> B2_C2`, `A1_B1 <-> A2`), `QUIET_INTACT_SC_STATE` (natural `"SILENT"` without any `DEFER` prompt), and `LINEAR_COMPARATOR` (transparent ridge-regularized linear readout + template on the exact same PCA-64 states).
- **Prospective Pass Floors (`n = 8`, `107001..107008`):**
  1. **Audit & Async:** `finite_audit == true`, `sensory_writes_during_expression == 0`, `feedback_to_continuum == false`, `prompt_leak_audit == true`, async ticking `sw_delta == 0`.
  2. **Causal Latent Conditioning (`L14` & `L22`):**
     - `ACQ_INTACT_SC_STATE exact_acc >= 0.32` (discovery: `L14=0.4048`, `L22=0.3690`), exceeding `L0` (`post_prompt`, discovery `0.2500`) by `>= +0.08`.
     - `ACQ_DECODER_ONLY exact_acc <= 0.02` and `ACQ_SHUFFLED_STATE exact_acc <= 0.08` (discovery: `0.0000` and `0.0357`/`0.0119`).
  3. **Blind Counterfactual State Swap (`L14` & `L22`):**
     - `flip_to_swapped_exact_rate >= 0.35` (discovery: `0.4792`) and `residual_orig_match_rate <= 0.15` (discovery: `0.1041`/`0.0625`).
  4. **Natural Silence Without `DEFER` Prompt:**
     - `QUIET_INTACT_SC_STATE quiet_acc >= 0.75` (discovery: `0.8236–0.8470`) vs `QUIET_DECODER_ONLY quiet_acc <= 0.05` (`0.0000`).
  5. **Honest Comparator Reporting:** Report `LINEAR_COMPARATOR` (`0.6310` in discovery) side-by-side without claiming ClipCap beats linear readout on fixed-template acquisition states.

---

## Suite LE-2 — `C1-v2` & `ALT-v2` Unseen Silent Compositions (`HELD_OUT_COMPOSITIONS`, `n = 8`)

- **Scope:** Contingent on `@c1-continuum` and `@alt-geometry` exporting leak-free acquisition + silent-window state dumps on `107001..107008` (strictly stripped of `pre_trace`, `cos_*`, and role tags).
- **Protocol:**
  - Train the `L14` residual adapter **ONLY** on acquisition fragments (`B1->C1`, `B2->C2`, `A1->B1`, `A2`, `ROUTINE/QUIET`), strictly holding out `(A1, C1)` pairs and ALL silent-window states.
  - Evaluate `HELD_OUT_SILENT_COMPOSITION` on silent-window realizations, reporting separately:
    - **SC-Internal Semantic Fidelity** (match to SC's actual internal precursor/consequence)
    - **End-to-End World Ground Truth** (`A1 -> C1`)
    - Against `DECODER_ONLY`, `SHUFFLED_STATE`, and `LINEAR_COMPARATOR`.
- **Predeclared Falsifier:** If `L14` achieves `0.00` compositional `A1->C1` expression despite clean `A1->C1` silent states from `C1-v2`/`ALT-v2`, record honestly that fragment-only prefix/residual training does not zero-shot compose `(A1, C1)` without compositional template exposure.
