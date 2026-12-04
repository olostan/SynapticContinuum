# EXP-0009 (C³-F) WP-01 Implementation Amendments & Binding Clarifications

**Date:** 2026-12-03  
**Branch:** `experiment/exp-0009-c3f-wp01`  
**Reference:** Principal Researcher Third Review ([PR #26 comment 7394153549](https://github.com/olostan/SynapticContinuum/pull/26#issuecomment-7394153549)).

This document records the exact mathematical and engineering clarifications resolved during WP-01 implementation and preflight, without altering the approved scientific scope.

---

## 1. F3 Mathematical Law Clarifications

1. **Pair-Reduced Bounded Diffusion (`DIFFUSE_NBR`):**
   - During the sequential slot loop (`k = 0..15`), each cell `i` and `j` accumulates its own per-channel request weight `W_i[c] += 0.25f * alpha_+` and `W_j[c] += 0.25f * alpha_+` (cost `5,000` micro-units per op, checked against `r_rem >= 5,000`).
   - Once after slot 15, the pair reduces **one combined weight per channel**:
     $$W_{\text{pair}}[c] = W_i[c] + W_j[c], \qquad W_{\text{eff}}[c] = \min(W_{\text{pair}}[c], 0.5)$$
     and computes **one antisymmetric transport flux** from pre-pair activations:
     $$\Delta[c] = W_{\text{eff}}[c] \cdot (a_j^{\text{pre}}[c] - a_i^{\text{pre}}[c])$$
     applied as $a_i' = \mathrm{clip}(a_{\text{work},i} + \Delta, -4, 4)$ and $a_j' = \mathrm{clip}(a_{\text{work},j} - \Delta, -4, 4)$.
   - There is no independent per-cell cap prior to summing `W_i + W_j`. This matches `A5b` and `A6` analytically (both-sided `0.25 + 0.25 = 0.5`, one-sided `0.25 + 0.0 = 0.25`, saturated `16*0.25 + 16*0.25 = 8.0 -> 0.5`).
2. **Intermediate vs Final Clipping & `isfinite` Checks:**
   - Every arithmetic op (`MIX`, `GATE`, `PROJ_LR`, `SUPPRESS`, `DIFFUSE_NBR`, and final transport commit) checks `isfinite` on all intermediate and pre-clamp values; any non-finite value sets the always-on `safety_flags` bitmask (`SAFETY_NONFINITE = 1`).
   - `PROJ_LR` clips immediately to `[-4.0, +4.0]` after checking `isfinite` on `V^T a`, `U(V^T a)`, and `a + U(V^T a) + b`.
   - `MIX` clips `a_work[dst]` immediately to `[-4.0, +4.0]` after checking `isfinite` on the pre-clamp value, preventing unbounded exponential blowup when negative `alpha_s` amplifies across consecutive slots.
   - `GATE` and `SUPPRESS` multiply by factors in `(0, 1)` and `(0.5, 1)` respectively and check `isfinite`.
   - Final transport commit checks `isfinite` on `a_work ± delta` before clamping to `[-4.0, +4.0]` and accumulates `clip_count` and `clipped_delta_sum += |v - clip(v)|` for every clamped value (both intermediate `MIX`/`PROJ_LR` and final commit).
3. **Post-Commit Exogenous Field Replacement Draws:**
   - Each slot `k in 0..15` mutates independently with probability `p_mut = 1/4096` (`(u32_prob) < 1048576` over `2^32`, i.e., exact `1/4096`) using Philox keyed by `(epoch, phase, cell_id, (PURPOSE_POST_MUT << 16) | k)`.
   - When mutating: with probability `0.5`, pick one of the 7 bit-fields uniformly (`field_idx = u32 % 7`: `0=op_id[3b]`, `1=src[4b]`, `2=dst[4b]`, `3=param_idx[8b]`, `4=gain_q[8b]`, `5=gate_ch[4b]`, `6=mode_flag[1b]`) and replace it with a uniform random draw of that field's bit width. With probability `0.5`, add `U(-0.25, +0.25)` to `theta[k]` and clamp to `[-2.0, +2.0]`.
4. **Operator Bank QR Convention & Post-Quantized FP16 Spectral Bound:**
   - For each bank op `b in 0..7`, `U_b, V_b in R^{16x4}` are drawn from standard normal via Box-Muller on deterministic Philox `(root_seed, b)`, orthonormalized via Modified Gram-Schmidt QR (`Q_U`, `Q_V`), scaled by `sqrt(0.5 * 0.996)` pre-quantization, quantized to IEEE-754 FP16 (`304 B/op`), and decoded to FP32.
   - We compute the exact post-quantized spectral norm `sigma_max(U_b V_b^T)` via power iteration / SVD and verify `sigma_max <= 0.5000` (if FP16 rounding ever exceeds `0.5`, rescale down by `0.998` and re-quantize until `sigma_max <= 0.5`). Actual post-quantized spectral norms are logged in Track A and preflight reports.

---

## 2. Overflow-Proof 64-Bit Telemetry Architecture

- Because worst-case F1 `bracket_scans` at `N=65,536` can reach `(N/2) * 8192 * 128 = 34.36B` in a **single epoch** (exceeding `uint32_t`), and F3 resource sums (`65536 * 4e6 = 262B`) also exceed `uint32_t`, **no 32-bit global atomic counters are used**.
- Every Metal kernel performs a threadgroup-level `uint64_t` parallel reduction in `threadgroup` memory and writes `tg_counters[tg_id * NUM_COUNTERS + c] += local_sum` (exclusive per-threadgroup `uint64_t` accumulation, zero cross-threadgroup atomics, zero overflow risk up to `2^64 - 1`).
- Host sums `tg_counters` across the `G` threadgroups into `uint64_t` run totals after each command buffer completes, using double-buffered `tg_counters[2]` paired with `dispatch_semaphore_t` (`max_inflight_cmdbufs = 2`).
- `safety_flags` and all F3 resource conservation counters (`r_debit`, `r_dissip`, `r_inflow`, `r_overflow`) are always enabled regardless of `enable_telemetry`.

---

## 3. K2-Distill Pilot Clarifications

1. **Nondegenerate 8D Entity PCA (Train-Only):**
   - Because 8 distinct `E_train` materials have centered rank `<= 7`, `E_ent` is fitted on `16` predeclared train-only materials (`8` `E_train` + `8` auxiliary train-only materials, strictly disjoint from `E_test`, balanced 8 movable / 8 fixed) — yielding full rank `>= 8`.
   - Zero-variance / near-zero eigenvalue guard (`eps = 1e-6`) is still enforced; normalization (mean/std per axis) is frozen on train-only materials before any evaluation on `Val` or `Test`. Actual PCA singular values and explained variance are logged.
2. **Observable World & Teacher/Student Input Parity:**
   - Each $5 \times 5$ grid scenario has 0 or 1 static barrier cell placed directly adjacent to `obj` along the push direction `(obj_x + act_dx, obj_y + act_dy)` (when in-bounds), represented cleanly by `barrier_01` in `x[7]` AND described identically in the teacher prompt.
   - `x[6]` (`contact_01`) is `1.0` if stepping from `(agent_x, agent_y)` by `(act_dx, act_dy)` lands on `(obj_x, obj_y)`, else `0.0`.
   - Teacher receives `material_name` as text; S1 students receive frozen `E_ent(material_name)` in `x[8..15]` (explicitly labeled input difference).
3. **Deterministic Target Construction & Matched-N Accounting:**
   - Given teacher-predicted `(ax', ay', ox', oy')`, target channels `contact'` and `barrier'` are computed deterministically from the predicted coordinates and known static barrier map (zero hidden true outcomes).
   - `Train` (`N=32`) contributes grounded true labels; `D_prompt` (`N=256`) contributes teacher-predicted labels for parse-success rows only.
   - `C_scratch_matched_N` trains on ground-truth labels for the **exact same accepted rows** (`N_accepted + 32`).
   - An additional read-only diagnostic `C_scratch_matched_N_unbounded` (no `0.5` spectral norm cap) is logged to test whether the `0.5` bound limits expressibility of discontinuous grid transitions, without relaxing K2's locked `0.5` bound.
   - All 6 seeds (`[42..47]`) share the exact frozen data splits and deterministic (`temp=0`) teacher extraction; they are explicitly reported as **fitting seeds**, not independent teacher draws.
   - Prior-retention threshold in Phase C: class B accuracy drop `<= 10%` relative to pre-correction class B accuracy.

---

## 4. Engineering Amendment — Objective-C++ ARC Metal Ownership Fix (2026-12-03)

- **Incident:** During initial WP-02 launch at commit `fe0b585f7d96cdb75d957f43815f106b5af8ac7b` (run directory `wp01_20261204_015644`, preserved untouched), `c3f_sim` grew to ~14–49 GiB physical footprint over ~10 min (`D_R2_PLAST_s101` OOM-killed before completing segment 0; `D_R3_STRUCT_SLOW_s101` safely stopped before OOM; zero checkpoints committed).
- **Root Cause:** `c3f_metal.mm` and `c3f_main.mm` were written in Objective-C++ ARC style (`newBufferWithBytes:`/`newBufferWithLength:` without manual `release`), but the ad-hoc `clang++ -ObjC++` build command omitted `-fobjc-arc` (defaulting to MRC), leaking ~5.25 MiB of Metal buffers per `run_wp02_world_ticks` invocation (~185 MiB/s).
- **Fix (Zero Scientific Law Changes):**
  1. Added hard compile-time guards `#if !__has_feature(objc_arc) #error ... #endif` in `src/c3f_metal.mm` and `src/c3f_main.mm`.
  2. Added canonical `build.sh` enforcing `-fobjc-arc -fno-fast-math -ffp-contract=off`.
  3. Added per-tick `@autoreleasepool` draining inside `run_wp02_world_ticks` and `MetalEngine::current_allocated_bytes()` (`MTLDevice.currentAllocatedSize`) telemetry in `summary_json`.
- **Verification:**
  - WP-02 Track A (`W0–W4`) and WP-01 Track A (`A1–A7`): `100% PASS` under `-fobjc-arc`.
  - Sustained 120 s production-size (`N = 16,384`, `1,080,576` epochs = `67,536` world ticks) `R3` soak test: flat RSS plateau **`35.64 -> 36.17 MiB`**, `metal_allocated_bytes = 720,896 B` (`0.69 MiB`), `observer_overhead_frac = 0.47%`, `9,034 ep/s`, `dR = 0`, `safety_flags = 0`.
  - 20 s `F3` (`N = 65,536`) soak test: `RSS = 49.20 MiB`, `1,381 ep/s`, `dR = 0`.
  - Fresh official campaign relaunched cleanly in a new timestamped run directory while preserving `wp01_20261204_015644` untouched.
