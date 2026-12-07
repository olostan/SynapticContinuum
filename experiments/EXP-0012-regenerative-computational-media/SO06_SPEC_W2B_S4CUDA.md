# EXP-0012 SO-06 — Wave 2B Prospective Sealed Holdout Specification (`N=65,536` CUDA S4+S2, `SO06_SPEC_W2B_S4CUDA.md`)

- **Freeze Checkpoint:** Wave 2B Prospective Freeze (committed & pushed before running untouched holdout roots `106101..106108`).
- **Source & Backend:** `src/so06_cuda_s4_multihop.cu` (`Makefile.cuda`, `sm_89`, `--fmad=false`, `cudaDeviceScheduleBlockingSync`, `memcheck`/`initcheck` 0 errors, 1-step CPU parity `0.000e+00`) on **`gamian_cuda`** (RTX 4050).
- **Suite W2-D (`N_pa = 65,536`, `256×256` torus, `K_rec = 512`, `n = 8` untouched roots `106101..106108`):**
  - Evaluates BOTH `M1_MANIPULATED_CONTROL` and `M2_QWEN3_UNFILTERED` (real `CLIP` + real `Qwen/Qwen3-0.6B`, `TQ_P2=0, TQ_P3=0, idle_sw=0`) -> `runs/so06_w2_holdout/w2_d_s4_65k.json`.
- **Prospective Pass Floors (both M1 & M2):**
  1. `idle_sw == 0`, `finite_audit == true`.
  2. 1-hop retention & revision: `B_All >= 0.95`, `B_D2 >= 0.95`.
  3. Endogenous 2-hop bridging: `INTACT_IDLE A_All >= 0.70`, beating `NO_IDLE` by `>= +20 pp`, `CONSOL_ONLY_NOWAVE` by `>= +15 pp`, `SHAM_IDLE` by `>= +3 pp`, and all continual-learning baselines (`Passive-kNN`, `Recency-kNN`, `Online-Linear/MLP`) by `>= +25 pp`.
  4. Durable storage: `WEIGHT_TRANSPLANT A_All >= 0.60`, while `FREEZE_PLAST A_All <= 0.40`.
