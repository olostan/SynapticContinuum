# EXP-0012 SO-06 — Wave 3 Prospective Sealed Holdout Specification (`CONTINUUM-1` & `CONTINUUM-ALT`, `SO06_SPEC_W3_CONTINUUM.md`)

- **Freeze Checkpoint:** Wave 3 Prospective Freeze (committed & pushed **before** running any untouched Wave 3 holdout root `106201..106208`).
- **Untouched Wave 3 Sealed Holdout Roots:** `106201..106208` (disjoint from discovery `6001..6004`, Wave 1 `106001..106008`, and Wave 2 `106101..106108`).
- **Mandatory Audit Invariants (all 4 Wave 3 suites):**
  1. Complete `per_seed` arrays serialized in every JSON (no aggregate-only records).
  2. Explicit `idle_sw == 0` (zero sensory writes during silence) and continuous `finite_audit == true` across ALL ticks (training, silence, and probes) on 100% of roots and arms.
  3. True `NO_IDLE_LITERAL` (literally `0` silent steps), `ELAPSED_PASSIVE`, `SHAM_IDLE`, `WEIGHT_TRANSPLANT`, `FREEZE_PLAST_ALL`, `FREEZE_PLAST_SILENT`, `SHUFFLED_READOUT`, `ROUTINE_QUIET`, and **equally informed compositional baselines** (`Graph-Transition-Agent`, `Iterated-Linear`, `Online-Linear-Replay` receiving identical attended transitions).
  4. ONE continuous update law at every tick: **ZERO host `enable_endo` phase switch, ZERO state resets between phases, ZERO external episode clock.**

---

## Suite W3-A — `CONTINUUM-1` Unified Always-On Continuum (`N = 8,192`, `m5_heavy`)
- **Source & Backend:** `src/so06_continuum1.cpp` (`clang++ -std=c++20 -O3 -fno-fast-math -ffp-contract=off`, real `CLIP` ZCA latents) on **`m5_heavy`**, **`n = 8` untouched roots `106201..106208`** -> `runs/so06_w3_holdout/w3_a_continuum1_8k.json`.
- **Prospective Pass Floors:**
  1. `idle_sw == 0` and `finite_audit == true` on `8/8` roots across all 9 arms.
  2. Memory preservation: `INTACT 1hop >= 80%` of `NO_IDLE_LITERAL` AND `INTACT C2T >= 75%` of `NO_IDLE_LITERAL`.
  3. Endogenous silent synthesis: `INTACT cutB >= +0.08` (`>= 6/8` positive), `INTACT cutB >= 2.0x NO_IDLE_LITERAL`, `INTACT cutB > SHAM_IDLE`, `INTACT cutB > FREEZE_PLAST_SILENT`, and direct-edge lesion `lesAC <= 0.03`.
  4. Unsolicited delayed realization DURING SILENCE (`sensory_writes == 0`, zero prompt): `INTACT sil_rec >= 0.75` (`>= 6/8` roots), `sil_prec >= 0.65`, `WEIGHT_TRANSPLANT sil_rec >= 0.625`, `ROUTINE_QUIET quiet >= 0.875` (`>= 7/8` silent), while `NO_IDLE_LITERAL == 0.00`, `FREEZE_PLAST_ALL <= 0.05`, `SHUFFLED_READOUT <= 0.05`, and `SHAM_IDLE <= 0.25`.

## Suite W3-B & W3-C — `CONTINUUM-1` Scaled CUDA (`N = 16,384` & `N = 65,536`, `gamian_cuda`)
- **Source & Backend:** `src/so06_cuda_continuum1.cu` (`Makefile.cuda`, `sm_89`, `--fmad=false`, deterministic block-tree reductions, `memcheck`/`initcheck` 0 errors, 1-step parity `3.725e-09`, 5-step `1.192e-07`, 4-seed `8k` behavioral parity verified) on **`gamian_cuda`** (RTX 4050).
- **Sub-suites:**
  - `W3-B`: `N = 16,384`, **`n = 8` untouched roots `106201..106208`** -> `runs/so06_w3_holdout/w3_b_continuum1_cuda16k.json`.
  - `W3-C`: `N = 65,536`, **`n = 4` untouched roots `106201..106204`** -> `runs/so06_w3_holdout/w3_c_continuum1_cuda65k.json`.
- **Prospective Pass Floors (`W3-B` and `W3-C`):**
  1. `idle_sw == 0` and `finite_audit == true` on 100% of roots and arms.
  2. Memory preservation: `INTACT 1hop >= 80%` of `NO_IDLE_LITERAL` AND `INTACT C2T >= 75%` of `NO_IDLE_LITERAL`.
  3. Endogenous silent synthesis: `INTACT cutB >= +0.07`, `>= 2.0x NO_IDLE_LITERAL`, `> SHAM_IDLE`, `> FREEZE_PLAST_SILENT`, and `lesAC <= 0.03`.
  4. Unsolicited silent realization: `INTACT sil_rec >= 0.625` (`W3-B` `>= 5/8`; `W3-C` `>= 3/4`), `ROUTINE_QUIET >= 0.875` (`W3-C` `>= 0.75`), while `NO_IDLE_LITERAL == 0.00`, `ELAPSED_PASSIVE <= 0.125`, `SHAM_IDLE <= 0.125`, `FREEZE_PLAST_ALL == 0.00`, and `SHUFFLED_READOUT == 0.00`.

## Suite W3-D — `CONTINUUM-ALT` Non-Topographic Sparse Predictive-Attractor (`N = 4,096`, `lenobox_cpu`)
- **Source & Backend:** `src/so06_continuum_alt.cpp` (`g++ -std=c++20 -O3 -fno-fast-math -ffp-contract=off`, zero 2D torus, zero `enable_endo`, zero resets) on **`lenobox_cpu`** (Ryzen 5 PRO 12T), **`n = 8` untouched roots `106201..106208`** -> `runs/so06_w3_holdout/w3_d_continuum_alt_4k.json`.
- **Prospective Pass Floors:**
  1. `idle_sw == 0` and `finite_audit == true` on `8/8` roots.
  2. Suite 1 (`BC -> AB` 72-step ITI): `INTACT_ALT cutB >= +0.12`, `>= 2.0x SHAM_IDLE`, `> UNIFORM_RANDOM`, `> ARGMAX_NOVELTY`, `lesAC <= 0.04`, `WEIGHT_TRANSPLANT >= +0.12`, `FREEZE_PLAST <= 0.02`.
  3. Suite 2 (`CLIP` silent realization): `INTACT_ALT F1 >= 0.45`, `Q_Rout >= 0.65`, `WEIGHT_TRANSPLANT F1 >= 0.45`, while `FREEZE_PLAST_ALL <= 0.05`, `SHUFFLED_READOUT <= 0.05`, and `SHUFFLED_WEIGHTS <= 0.05`.
