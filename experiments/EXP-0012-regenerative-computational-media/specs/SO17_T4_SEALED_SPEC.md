# SO-17 Track 4 — Activation-Carried Predictive History (Prospective Sealed Specification)

- **Status:** **FROZEN — CLEARED BY HYDROGEN CRITIC (2026-12-14).** Sealed confirmation authorized (`127101..127116`, `n=16`).
- **Discovery Evidence Base:**
  - `specs/SO17_T4_ACTIVATION_CARRIED_MEMORY_DIAG.md` / `src/so17_t4_activation_carried_memory.cpp` (`results/so17_t4_diag.json`, `227101..227108`): initial `n=8` probe cleared zero leakage & `0.00e+00` parity; Critic (`REVISE`) identified single-path baseline handicaps (`NODE_LOCAL_MATCHED` missing `empty_boost`/per-region slow gates & `FIXED_LAG_TAP` `K=4` < max `1+1+8` horizon).
  - `src/so17_t4_v2_activation_carried_memory.cpp` (`results/so17_t4_v2_diag.json`, `227151..227158`, `n=8`): resolved both Critic objections (1:1 isomorphic `NODE_LOCAL_MATCHED` + `FIXED_LAG_TAP_K10` + Single-Path & Concurrent Multi-Path evaluation). `NODE_LOCAL_MATCHED` rose to `0.5969` on `SingleHO` (`+17.81 pp` gap) and collapsed to `0.1875` on `MultiP1HO`, where `PACKET_CARRIED` held `0.6362` (`P2HO=0.6512`, `+44.87 pp` vs `NODE_LOCAL_MATCHED`, `+48.19 pp` vs `FIXED_LAG_TAP_K10`, `+60.31 pp` vs `PACKET_SHUFFLED_HISTORY`, `4.03x` transplant selectivity, `0.00e+00` 2-packet OS-process parity).
- **Target Sealed Seed Range:** `127101..127116` (`n=16` independent roots, disjoint from `227xxx` discovery and `126xxx` Track 1A/1B/2B sealed seeds).
- **Hardware Lease:** `M5 Pro` CPU (`clang++ -O3 -std=c++20 -pthread`, expected runtime `~6s` for `n=16`).
- **Frozen Source (SHA256-locked pre-run):**
  - `experiments/EXP-0012-regenerative-computational-media/src/so17_t4_v2_activation_carried_memory.cpp`
  - **SHA256:** `8ded0321bd23d21d1f7d025c33adbfa0bf9b18f6b0c91b2cc2c8b2050f476ca8`
  - Output target: `experiments/EXP-0012-regenerative-computational-media/results/so17_t4_sealed_1271xx.json`

---

## 1. Experimental Protocol (Zero Leakage, Strict State & Operator Parity)

- **DAG & Stream:** 5 regions `R0(U) -> R1(M1) -> R2(Hub X, dt in [1..8]) -> R3(Post) -> R4(Y)` with zero path-IDs, zero oracle phase flags, and compositional grounded targets `y_true(u, m, dt_bin) \in \mathbb{R}^{16}`.
- **Train / Held-Out Split:** `4,200` interleaved episodes (`50%` single-path, `50%` concurrent 2-path where Path 2 traverses shared Hub `X` mid-dwell while Path 1 is still inside `X`) on `12` seen `(u, m, dt_bin)` triples; zero-shot evaluation (`freeze_plast=true`, `200` episodes each) on `4` balanced strictly held-out triples `{(0,0,1), (1,0,0), (2,1,1), (3,1,0)}` in BOTH **Single-Path** and **Concurrent Multi-Path** regimes, followed by `120` distractor interference episodes + `400` unlabeled silent consolidation ticks (`CAP=32`).
- **5 Matched Arms:**
  1. `PACKET_CARRIED` (`64+32=96D` state/region; small-angle orthogonal `W_pp` + per-region `W_sh[r]` + `W_sg` carry/write gate; bounded 2-slot FIFO wave queue at `Hub X`).
  2. `NODE_LOCAL_MATCHED` (`96D=64+32` state/region; 1:1 isomorphic per-region `W_sh[r]`, `W_ss`, `W_se`, `W_st(local_dwell_age)`, `W_sg`, `empty_boost`, `W_out/W_msg` adaptation; messages carry `32D` `a_out` only).
  3. `PACKET_SHUFFLED_HISTORY` (permutes `p_in` from 32-entry ring at Hub `X`).
  4. `PACKET_DT_ONLY` (zeroes `p_in` trajectory at Hub `X`, propagating elapsed `dt` only).
  5. `FIXED_LAG_TAP_K10` (`64D` node + `K=10` tapped delay line covering full `1+1+8` horizon).

---

## 2. Prospective Confirmation Criteria (`H-T4.1`–`H-T4.4`, Frozen Pre-Run)

- **`H-T4.1` (Concurrent Overlapping-Path Superiority):** `PACKET_CARRIED` `multi_p1_heldout_mean >= 0.55` AND exceeds `NODE_LOCAL_MATCHED`, `FIXED_LAG_TAP_K10`, and `PACKET_SHUFFLED_HISTORY` by **`>= +20.0 pp`** (`+0.20`).
- **`H-T4.2` (Dual-Path Non-Destructive Preservation):** `PACKET_CARRIED` `multi_p2_heldout_mean >= 0.55` AND `single_heldout_mean >= NODE_LOCAL_MATCHED single_heldout_mean`.
- **`H-T4.3` (Causal `p_in` Transplant Selectivity):** Holding `h_X` and `x_X` identical at Hub `X`, `transplant_flip_b_mean >= 0.85` and `transplant_selectivity_mean >= 3.0x` vs L2-matched orthogonal sham (`transplant_cos_margin_mean >= +0.45` vs sham `<= +0.05`).
- **`H-T4.4` (Post-Interference Consolidation & Bit-Exact In-Flight Parity):** `PACKET_CARRIED` `consol_multi_mean >= 0.60` (beating `NODE_LOCAL_MATCHED` by `>= +25.0 pp`) AND concurrent 2-packet OS-process checkpoint `--ckpt-save` / `--ckpt-load` at `split_ep=2101, split_t=6` achieves `max_abs_diff == 0.00e+00`.
- **Falsifier:** Any failure of `H-T4.1`–`H-T4.4` falsifies the sealed claim and freezes the exact failure mode without post-hoc tuning.

## 3. Authorized Sealed Run Command (Pending Critic PASS)
```bash
clang++ -O3 -std=c++20 -pthread src/so17_t4_v2_activation_carried_memory.cpp -o /tmp/so17_t4_v2_sealed
/tmp/so17_t4_v2_sealed --seed-base 127101 --n-seeds 16 --out results/so17_t4_sealed_1271xx.json
```
