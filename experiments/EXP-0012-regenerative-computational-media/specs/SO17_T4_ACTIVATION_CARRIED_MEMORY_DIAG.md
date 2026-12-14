# SO-17 Track 4 — Activation-Carried Predictive History vs Node-Local Traces (Discovery Probe)

- **Status:** Discovery Diagnostic (`227101..227108`, `n=8` seeds; zero `126xxx`/`127xxx` sealed seeds).
- **Parent Evidence & Motivation:**
  - Issue #80 comment `7688607345` & `origin/main:ideas/activation-carried-predictive-history.md`: distinguish **activation-carried propagation histories** (`p_out = F(p_in, h_local, dt, modulation, edge_ctx)`) from node-local EMA/eligibility traces (`so17_t1a_longitudinal.cpp`, `so17_t2b_longitudinal.cpp`) and `E005` fixed-lag delay kernels (`ideas/temporal-connection-memory.md`).
  - Codebase audit (`so17_activation_carried_memory_audit.md`) confirmed ZERO existing SO-17/SO-16/SO-11 substrates implement activation-carried trajectory packets.
- **Hardware Lease:** Idle `M5 Pro` CPU (`clang++ -O3 -std=c++20 -pthread`), zero GPU usage, zero interference with `x299` (`Track 3` / `Track 1B`). Target wall-clock: `~3–6 min`.
- **Owned Paths:**
  - `experiments/EXP-0012-regenerative-computational-media/specs/SO17_T4_ACTIVATION_CARRIED_MEMORY_DIAG.md`
  - `experiments/EXP-0012-regenerative-computational-media/src/so17_t4_activation_carried_memory.cpp`
  - `experiments/EXP-0012-regenerative-computational-media/results/so17_t4_diag.json`

---

## 1. Minimal Distinguishing Task (Convergent Bottleneck + Variable Dwell + Held-Out Recombination)

A 5-region continuous DAG `R0 (U) -> R1 (M1) -> R2 (Hub X) -> R3 (Post) -> R4 (Y)` runs tick-by-tick without discrete path IDs or oracle phase flags:
1. **Origin `U` (`t=0`):** `R0` receives continuous stimulus `x_0 = P_u[u] + noise` (`u \in {0,1,2,3}`, `D_in = 32`).
2. **Route Mode `M1` (`t=1`):** `R1` receives edge/context stimulus `x_1 = P_m[m] + noise` (`m \in {0,1}`).
3. **Convergent Bottleneck Hub `X` (`t=2 .. 2+dt-1`, `dt \in {1..8}`):** `R2(X)` dwells for variable `dt` ticks (`SHORT: 1..4`, `LONG: 5..8`) while receiving **identical** hub stimulus `P_hub` plus overlapping distractor bursts `P_dist[k_t]` (statistically identical across all `(u, m)`!).
4. **Post-Hub & Grounded Consequence (`t=2+dt`, `t=3+dt`):** `R3` receives neutral cue `P_post + noise`; `R4(Y)` predicts compositional grounded outcome `y_true(u, m, dt_bin) \in \mathbb{R}^{16}` combining origin, mode, `dt_bin`, and `(u XOR m, dt_bin)` interaction.
5. **Strictly Held-Out Split:** Train online on `12` `(u, m, dt_bin)` combinations (`3,600` episodes); evaluate zero-shot on `4` strictly held-out balanced combinations `{(0,0,1), (1,0,0), (2,1,1), (3,1,0)}` (`200` episodes).
6. **Interference + Silent Consolidation:** `120` hub-distractor interference episodes followed by `400` silent consolidation ticks (`x_in = 0`, replaying `CAP=32` unlabeled endogenous states/packets), then re-evaluating held-out retention (`Consol_HeldOut_Acc`, `Consol_Retention`).

---

## 2. Five Strictly Matched Arms (`227101..227108`)

All arms share identical input/output dimensions, online `96 -> 96 (tanh) -> 16` outcome predictor `W_Y`, and local 3-factor / eligibility adaptation rules:
1. **`PACKET_CARRIED` (`D_node=64, D_pkt=32`, total `96`):** Inter-region activations carry `(a_out, p_out, dt_pkt)` updated via `p_out = F(p_in, h_local, dt, mod, edge_ctx)` with learned gating and local eligibility adaptation; `h_X` processes hub distractors while the in-flight packet retains trajectory context.
2. **`NODE_LOCAL_MATCHED` (`D_node=96`, total `96`):** Equal total per-region state (`64D` fast + `32D` slow gated local EMA), inter-region messages carry `a_out` (`32D`) only.
3. **`PACKET_SHUFFLED_HISTORY`:** Identical to Arm 1, permuting incoming `p_in` across buffered episodes at hub `X` (norm-matched causal control).
4. **`PACKET_DT_ONLY`:** Identical to Arm 1, zeroing `p_in` trajectory payload at hub `X` and propagating only elapsed `dt` alongside `h_X`.
5. **`FIXED_LAG_TAP`:** `D_node=64` + classical `E005`-style `K=4` fixed-lag tapped delay buffer over recent `a_out` vectors (`32D` each).

---

## 3. Causal Intervention, Parity & Falsifier

- **Causal `p_in` Transplant at Hub `X`:** Across `120` twin pairs `(u_A, u_B)`, hold `h_X` and `x_X` identical from `u_A` and transplant `p_in` from `u_B` vs an L2-matched orthogonal sham vector. Measure `Transplant_Flip_To_B`, `Sham_Flip`, and `Transplant_Selectivity`.
- **Bit-Exact OS-Process Checkpoint Parity:** `--ckpt-save` / `--ckpt-load` / `--verify-ckpt` mid-episode while an in-flight packet is actively dwelling in `R2(X)`, verifying `max_abs_diff == 0.0e+00`.
- **Falsifier:** Hypothesis is falsified if `PACKET_CARRIED` fails to exceed `NODE_LOCAL_MATCHED` and `PACKET_SHUFFLED_HISTORY` by `> +5 pp` on `HeldOut_Acc`, or fails `p_in` transplant selectivity (`<= 3x` over sham).
