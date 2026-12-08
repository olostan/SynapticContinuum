# EXP-0012 SO-08 Prospective Freeze Spec #2 — Cross-Scale CUDA Generalization, Adaptive Education & Honest Silent Expression (`108001..108008`)

- **Status:** PROSPECTIVE FREEZE (committed prior to executing ANY run on untouched holdout roots `108001..108008`)
- **Untouched Sealed Holdout Roots:** `108001..108008` (`n = 8` independent roots)

## Suite 2 — Zero-Shot Cross-Scale RTX 4050 CUDA Generalization (`src/so08_cuda_evo_continuum.cu`)
- **Hardware:** Gamian WSL2 NVIDIA RTX 4050 (`sm_89`, `nvcc 13.5`, `--fmad=false`).
- **Sanitizer & Parity:** `compute-sanitizer --tool memcheck` (`0 errors`), `resume_verify` on `108001..108002` (`worst_max_abs_diff < 1e-6`), and `4k CPU vs 4k CUDA` behavioral parity on `108001..108008`.
- **Zero-Shot Scale Generalization (`--n-pa 8192` and `--n-pa 16384`, `--alpha 1.0` real CLIP, `108001..108008`):**
  - Compare `hand_default` vs `theta_diff_v2`, `theta_sym_hybrid_cmaes`, `theta_sym_cold_cmaes`, `theta_sym_homotopy_cmaes` across all 5 causal arms.
  - Scope disclosure: Both CPU and CUDA use fixed `k_rec=48` (constant in-degree, decreasing connection density `48/N` as `N` scales `4k -> 8k -> 16k`). No claim of general cross-backend bit-exact equivalence; report exact `wall_s`, `finite`, `idle_sw`, and behavioral parity deltas.

## Suite 3 — Track 3 Adaptive Education & Post-Withdrawal Generalization (`src/so08_edu_world.py`)
- **Roots:** `108001..108008` (`n = 8`, `edu_episodes = 120`, `post_adapt_episodes = 36`).
- **Genomes Tested:** `hand_default`, `theta_sym_hybrid_cmaes`, `theta_sym_cold_cmaes`.
- **All 6 Mandatory Arms (Equal Exposure Budget):** `EDU_TSCL`, `EDU_FIXED`, `EDU_RANDOM`, `EDU_SHUFFLED_FB`, `TEACHER_FREE`, `PASSIVE_STORE` (honest 5-NN cosine episodic baseline).
- **Predeclared Metrics & Audits:** `total_teacher_calls_test == 0`, `all_finite == True`, `edu_retention_acc_mean`, `post_new_acc_mean`, `post_new_adapt_delta_mean`, `post_2hop_acc_mean` (brand-new disjoint `A->B`, `B->C` -> `A->C` with teacher OFF), `post_rev_acc_mean` (stale-reversal interference with teacher OFF), and `wrong_prior_correction_acc_mean` (defeasible wrong teacher prior).
- **Scope Disclosure:** `ContinuumSubprocessAdapter` verifies the C++ `so08_evo_continuum --mode persistent_step` checkpoint & `finite == 1` per root and parameterizes the Python `FastSimContinuum` with the exact C++ `RuleGenome` (disclosed explicitly; not claimed as full 4k C++ per-episode stepping).

## Suite 4 — Track 4 Honest Silent Expression & Live Async Frozen `Qwen3-0.6B` L22 (`src/so08_silent_express.py`, `src/so08_live_async_qwen.py`)
- **Split Hygiene:** Strictly disjoint roots — `108001..108004` train, `108005..108008` test (`root_overlap_count == 0`, `episode_overlap_count == 0`, `within_episode_le5_tick_overlap == 0`).
- **Labels & Normalization:** Independent `world_truth` labels (`A1_C1`, `A2_C2`, `A3_C3`, `QUIET`), strictly `train_only_zscore` (`transductive == False`), train-only LOO-root CV abstention threshold `tau`.
- **Genomes Evaluated:** `hand_default`, `theta_diff_v2`, `theta_sym_hybrid_cmaes`, `theta_sym_cold_cmaes` (capturing the quietness–expressibility trade-off honestly!).
- **Mandatory Controls:** `MAJORITY_CLASS`, `FACTORED_LINEAR`, `INTACT`, `DECODER_ONLY`, `DECODER_ONLY_FORCED`, `SHUFFLED_STATE`, `PAIRED_SWAP` (`donor_match` AND strict `paired_swap_both`), true abstention (`qwen_invocations_quiet`), runtime `torch_isfinite == 1`.
- **Live Async Ticking (`so08_live_async_qwen.py --backend continuum`):** Real C++ `so08_evo_continuum --mode persistent_step` running concurrently on background thread while frozen `Qwen3-0.6B` L22 generates tokens asynchronously on fresh holdout roots `108005..108008` (`INTACT` vs `SHUFFLED_STATE` vs `DECODER_ONLY` vs `QUIET_ROUTINE`, verifying `idle_sw == 0`, `torch_isfinite == 1`, concurrent tick count, and recording concrete generated utterances).
