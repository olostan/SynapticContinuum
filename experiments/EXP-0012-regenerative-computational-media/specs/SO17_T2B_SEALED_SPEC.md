# SO-17 Track 2B Prospective Sealed Confirmation Specification

- **Stage / Gate:** **FROZEN** — Hydrogen Critic Re-Audit Cleared & Neon Approved for Sealed Execution (`126201..126216`)
- **Vector:** Owner Vector D (Adaptive Regional Compute Tempo & Energy-Proportional Existence) + Symmetric Provenance-Tagged Consolidation
- **Hardware Lease:** `lenobox` (AMD Ryzen 5 PRO 5650GE, 6c/12t, 30 GiB RAM, `g++ 15.2.0 -O3 -std=c++20 -pthread`)
- **Sealed Seed Band:** `126201..126216` (`n=16` independent roots; zero overlap with discovery `226201..226208` and `226251`)
- **Source:** `experiments/EXP-0012-regenerative-computational-media/src/so17_t2b_longitudinal.cpp` (`SHA256: eedc76d09d2b0fcbe952d34b71d3f1d4becace95e9273d9921b10660f2567a43`)
- **Dataset:** `/tmp/sc16_cifar100_3organs.bin` (real CIFAR-100 `DINOv2-ViT-S/14` `384D` embeddings, `2,400` images, `100` fine classes, `24` photos/class)
- **Sanity Pre-Flight Artifact (`seed=226251`):** `experiments/EXP-0012-regenerative-computational-media/results/so17_t2b_sanity.json` (`ckpt max_abs_diff = 0.00e+00`, `STATELESS_INPUT_CHANGE` fixed 3-tick settle burst verified: `PredAcc=0.910`, `GF=3.38`, `A/S(noIn)=0.78`)
- **Planned Sealed Artifact:** `experiments/EXP-0012-regenerative-computational-media/results/so17_t2b_sealed_1262xx.json`

---

## 1. Critic Audit Fixes Verified Before Freeze
1. **Zero World/Phase Oracle Leakage:** `step_agent_local(SimState&, u_ext)` receives strictly the external sensory vector `u_ext`. Removed all `is_episode_step`, `!is_quiet`, `is_contradiction`, tick-window checks (`t >= 1200`), and `ConceptWorld` seed/trap access from agent rules. `R4` (`W_obs`) detects transitions purely via local sensory settling (`s3_anchor`), `R5/R6` replay draws strictly from the agent's own experienced latent buffer (`endo_buf`) plus endogenous self-echo rehearsal when `norm2(u_ext) < 0.15`, and `R7` calibrates `obs_norm_ema` online.
2. **Stateless Baseline Added (Fair 3-Tick Settle Burst):** `STATELESS_INPUT_CHANGE` (`||u_t - u_{t-1}|| > 0.35` triggers a fixed 3-tick settle burst for `R0..R4` so `R4` can reach `settled == true` and write `W_obs`, with zero `omega_r` clocks, zero local-error adaptive tempo, and zero `I_ext=0` replay acceleration).
3. **Fair Async Staleness Gating:** Tests BOTH `UNCOORDINATED_ASYNC_GUARDED` (with `s_age[3] == 0` guard) and `UNCOORDINATED_ASYNC_UNGUARDED` (without guard).
4. **Exact FLOP & Budget Parity:** `FLOP_MATCHED_UNIFORM_CLOCK` and `RANDOM_SPARSE_CLOCK` (exact regional proportions at random ticks) match `ADAPTIVE_TEMPO_SYMMETRIC` total FLOPs within `< 0.5%` per root.

---

## 2. Architecture, Scale & 7-Regime Longitudinal Curriculum
- **8-Region Heterogeneous Hierarchy (`H = 256`, `T = 120,000` ticks):**
  - `R0..R3`: Fast-to-slow sensory predictive coding columns (isometric orthogonal `M_{r-1,r}`, plastic lateral `M_{r,r}`, plastic top-down `M_{r+1,r}`).
  - `R4` (`W_obs`): Witnessed episodic transition column (read-only during replay in provenance-tagged arms).
  - `R5` (`W_imag2`): 2-hop structural consolidation column.
  - `R6` (`W_imag3`): 3-hop deep consolidation & endogenous self-echo exposure column.
  - `R7` (`W_meta`, `M_57`, `M_67`): Meta-consolidation & online witnessed-reliability calibration.
- **7 Alternating Regimes (`T = 120,000`, zero regime flags exposed to agent):**
  1. `[0.00, 0.20)T` (`0..24,000`): Sensory novelty & multi-hop acquisition (4 structural chains + 2 trap cycles, real CIFAR-100 photo exemplars).
  2. `[0.20, 0.35)T` (`24,000..42,000`): Mundane familiarity / quiescence (static familiar scene).
  3. `[0.35, 0.50)T` (`42,000..60,000`): Genuine `I_ext = 0` no-input incubation.
  4. `[0.50, 0.62)T` (`60,000..74,400`): Abrupt regime shift & witnessed contradiction override (`X -> Z_true`).
  5. `[0.62, 0.80)T` (`74,400..96,000`): Interference / trap injection (partial `Y -> Z_false` cues + `I_ext = 0` self-echo stress).
  6. `[0.80, 0.90)T` (`96,000..108,000`): Unrelated distractor sensory refresh.
  7. `[0.90, 1.00)T` (`108,000..120,000`): Late `I_ext = 0` consolidation & retention probe.
- **Sparse Longitudinal Telemetry:** Recorded read-only every `2,000` ticks (`60` checkpoints per arm/root): `duty_cycle[8]`, `r_assoc_vs_r_sens`, `pred_acc`, `hop2`, `hop3`, `override/false_mem` (`1:1` and precision-gated), `cum_gflops`, `wall_sec`, `cpu_util`.

---

## 3. Prospective Hypotheses (`H-T2B.1..H-T2B.4`) & Falsifiers

1. **H-T2B.1 (Adaptive Timing Beats FLOP-Matched Uniform, Random-Sparse, and Stateless Change Controls):**
   With zero oracle leakage, `ADAPTIVE_TEMPO_SYMMETRIC` achieves:
   - Active transition `pred_acc >= 0.70` and `pred_acc_per_gflop >= 2.0x` `FIXED_FAST_CLOCK`.
   - Beats `FLOP_MATCHED_UNIFORM_CLOCK`, `RANDOM_SPARSE_CLOCK` (same FLOPs & regional proportions), and `STATELESS_INPUT_CHANGE` on `pred_acc` (`>= +0.20`) and `pred_acc_per_gflop`, while idling sensory `R0` during mundane quiescence (`quiet_r0_rate <= 0.20` vs `1.000` fast).
   - *Falsifier:* `FLOP_MATCHED_UNIFORM_CLOCK`, `RANDOM_SPARSE_CLOCK`, or `STATELESS_INPUT_CHANGE` matches `ADAPTIVE_TEMPO_SYMMETRIC` within `0.05` `pred_acc` at equal/lower FLOPs, or `ADAPTIVE_TEMPO_SYMMETRIC` falls below `0.60` `pred_acc`.

2. **H-T2B.2 (Endogenous `I_ext=0` Consolidation Shift & Coordinated Async Advantage):**
   - During genuine `I_ext = 0` incubation, `ADAPTIVE_TEMPO_SYMMETRIC` exhibits `noinput_assoc_vs_sens_rate >= 1.8` (associative consolidation `R4..R7` outpaces sensory `R0..R3`).
   - Error-coupled feedforward wake-up + `s_age[3] == 0` guard keeps `switch_lag_mse` near `FIXED_FAST_CLOCK` (`<= 1.25x` fast) and strictly below both `UNCOORDINATED_ASYNC_GUARDED` and `UNCOORDINATED_ASYNC_UNGUARDED` on `pred_acc` (`>= +0.15`) and `hop2`/`hop3`.
   - *Falsifier:* `noinput_assoc_vs_sens_rate <= 1.1`, or `UNCOORDINATED_ASYNC_GUARDED` matches `ADAPTIVE_TEMPO_SYMMETRIC` on `pred_acc` and `switch_lag_mse`.

3. **H-T2B.3 (Symmetric Provenance Tagging Prevents Longitudinal Echo-Chamber Takeover):**
   - Across `T = 120,000` ticks with Regime-5 interference & self-echo stress, `ADAPTIVE_TEMPO_SYMMETRIC` retains multi-hop consolidation (`hop2 >= 0.75`, `hop3 >= 0.65`) and witnessed override (`override_1to1 >= 0.85`, `override_prec_gated >= 0.90`, `false_mem_prec_gated <= 0.10`), outperforming `NO_PROVENANCE_ECHO_ADAPTIVE` (`hop2/hop3` collapse or elevated `false_mem`) and `NO_SILENT` (`hop2/hop3 <= 0.15`).
   - *Falsifier:* `NO_PROVENANCE_ECHO_ADAPTIVE` matches `ADAPTIVE_TEMPO_SYMMETRIC` on late `hop2/hop3` and `override`/`false_mem`, or `ADAPTIVE_TEMPO_SYMMETRIC` suffers `false_mem_prec_gated > 0.25`.

4. **H-T2B.4 (Bit-Exact OS-Process Checkpoint Persistence):**
   - Separate OS-process `--ckpt-save` at `t = 60,000` (`T/2`) and `--ckpt-load` resume through `t = 120,000` yields `max_abs_diff == 0.0e+00` across all weights, states, clocks, and telemetry.
   - *Falsifier:* Any non-zero divergence (`max_abs_diff > 0.0`).

---

## 4. Exact Sealed Execution Command & Calibrated Runtime (`lenobox`)

### Exact CLI Command (FROZEN `126201..126216` Execution)
```bash
g++ -O3 -std=c++20 -Wall -Wextra -pthread \
  experiments/EXP-0012-regenerative-computational-media/src/so17_t2b_longitudinal.cpp \
  -o /tmp/so17_t2b_longitudinal && \
/tmp/so17_t2b_longitudinal \
  --bin /tmp/sc16_cifar100_3organs.bin \
  --H 256 --T 120000 --telemetry-every 2000 \
  --roots 16 --threads 12 --seed-base 126201 \
  --verify-ckpt \
  --json experiments/EXP-0012-regenerative-computational-media/results/so17_t2b_sealed_1262xx.json
```

### Runtime Calibration (from `226251` Sanity Runs on `lenobox`)
- Measured `H=128, T=6,000, 1 root, 1t`: `46.30 GFLOPs` in `8.13 s` (`5.69 GFLOP/s` single-thread).
- Measured `H=256, T=1,500, 1 root, 1t`: `34.0 GFLOPs` (pre-fix `RANDOM_SPARSE`) in `8.1 s` (`4.2 GFLOP/s` single-thread; `~38.7 GFLOPs` / `~9.21 s` with all 9 arms active).
- Scaled to `H=256, T=120,000` (`80x`): `~3,096 GFLOPs/root` (`~737 s` `1t`) -> `~49.5 TFLOPs` total across `n=16` roots.
- Parallelized across `12` threads on `lenobox` (`6` Zen 3 cores / `12` SMT threads, `~27–33 GFLOP/s` aggregate throughput on `~107 MB` L3-shared working set): `~25.0–30.6 min` for `n=16` + `~2.5 min` `--verify-ckpt` pre-check = **`~27.5–33.0 minutes` total wall time** (target band: `20–35 min`).
