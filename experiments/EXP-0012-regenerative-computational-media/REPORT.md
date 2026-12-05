# EXP-0012 — WP00 Feasibility Scout & Broad Substrate Discovery Report

**Status:** `READY FOR REGENERATIVE MEDIA DESIGN REVIEW`  
**Date:** 2026-12-05 · **Branch:** `experiment/exp-0012-regenerative-computational-media` · **Base Commit:** `03a3b58`  
**Authorized Scout Budget:** 30.0 min wall · **Actual Total Scout Wall Time:** **8.42 s** (0.47% of cap) · **Peak RSS:** **6.22 GiB** (vs. 40 GiB hard cap)

---

## 1. Executive Verdict & Key Findings

1. **All 13 correctness & anchor tests PASS (`failures = 0`):**
   - **A1 (Barkley 2D excitable medium):** $\text{CFL}=0.04$, planar pulse arrival peak `0.9991`, autonomous spiral reentry under silence (`mid=0.208`, `end=0.244`, $\Delta u = 0.00480$).
   - **A2 (Hopfield associative completion):** 40%-masked partial cue overlap `1.000` ($E = -0.499$), random out-of-distribution probe rejected ($\max\text{ov} = 0.120$, $E = +0.0019$).
   - **Metal GPU vs. CPU numerical parity:** `max_abs_diff = 5.96e-08` (1 FP32 ULP) on both 2D implicit lattice and irregular CSR graph kernels on Apple M5 Pro.
   - **F7 mass-conservation invariant:** `max_mass_err = 1.49e-07` after 50 steps.
2. **Genuine Scale-Dependent Dynamical Transition Observed at $N = 1\text{M}$:**
   - **`F1_RD_GRAPH` on `T2_SMALL_WORLD` ($d=16$):** Classified as `DORMANT` (`act=0.001`, `quiet=0.999`) at $N=65\text{k}$, but transitions to **`PROPAGATING_STRUCTURED` (`act=0.131`, `quiet=0.831`, `cueAB=0.1963`, `lesion=0.1516` vs. `sham=0.0000`)** at $N=1,048,576$!
   - **`F8_PRED_RESIDUAL` on `T4_DEGREE_HET` ($d=16$):** Transitions from `NOISE` (`act=0.960`, `quiet=0.029`) at $N=65\text{k}$ to **`PROPAGATING_STRUCTURED` (`act=0.835`, `quiet=0.120`, `lesion=0.0055` vs. `sham=0.0001`)** at $N=1\text{M}$.
   - This directly validates Issue #38 §7's mandate to reserve large-scale budget for candidates that appear weak or inconclusive at small $N$.
3. **Causal Modulation & Dormant-Structure Awakening Verified at Medium Scale ($N=65\text{k}$):**
   - **`F5_MODULATORY` factorial interventions on `T3_MODULAR`:** Intact `NONE` sustains `PROPAGATING_STRUCTURED` (`act=0.285`), whereas `CUT_M_TO_A`, `CUT_A_TO_M`, `CLAMP_M_ZERO`, and **`SHUFFLE_M`** all collapse to `EXTINCTION` (`act=0.000`). Spatially/topologically coherent modulation is causally necessary — preserving the exact marginal distribution of $m$ (`SHUFFLE_M`) is insufficient.
   - **`F4_RECEPTIVE_ATTR` under `W2_DORMANT_ORG`:** Remains strictly quiet (`act=0.000`) under silence, and awakens selectively upon partial cue (`dormancy_awaken = 0.4622`, `cue0 = 0.4789–0.4946`).
4. **15,000,000-Node / 480,000,000-Edge Feasibility Verdict: CONFIRMED FEASIBLE ON M5 PRO 64 GB:**
   - `N = 15,000,000, d = 16 (240M edges)`: CSR `1,030 MiB`, Peak RSS `3.54 GiB`, Metal GPU **`69.8 steps/s` (`16.76 Gedge/s`, `2.56×` CPU)**.
   - `N = 15,000,000, d = 32 (480M edges)`: CSR `1,945 MiB`, Peak RSS `6.22 GiB`, Metal GPU **`34.9 steps/s` (`16.77 Gedge/s`, `2.17×` CPU)**.
   - `2D 3872×3872 (14.99M nodes)`: Peak RSS `437.5 MiB`, Metal GPU **`870.1 steps/s` (`13.05 Gnode-steps/s`, `2.46×` CPU)**.
   - Recommendation: Launch **75-minute Wave 1 adaptive campaign** (hard cap 90 min, `16k -> 256k -> 1M/4M` + locked held-out validation), followed by an optional separately authorized Wave 2 ultra-scale (`15M`-node) run for Wave 1 finalists.

---

## 2. Provenance & Hardware Discovery

- **Host:** Apple M5 Pro, 18 CPU cores, 20-core Metal 4 GPU, 64 GiB unified RAM (`68,719,476,736` bytes), macOS `27.2.1` (Build `26B131`).
- **Compiler:** Apple Clang `21.0.0` (`clang-2100.4.1.1`), `arm64-apple-darwin27.2.0`.
- **Flags:** `-std=c++20 -O3 -mcpu=native -fno-fast-math -ffp-contract=off -Wall -Wextra -pthread` (CPU); `-fobjc-arc -ObjC++ -framework Metal -framework Foundation` + `MTLMathModeSafe` / `MTLMathFloatingPointFunctionsPrecise` / `#pragma METAL FP_CONTRACT OFF` (Metal).
- **Exact Commands Run:**
  ```bash
  cd experiments/EXP-0012-regenerative-computational-media
  make
  ./build/exp0012_scout --mode tests       --out runs/wp00_scout/tests.json
  ./build/exp0012_scout --mode smoke       --out runs/wp00_scout/smoke.json
  ./build/exp0012_scout --mode profile     --out runs/wp00_scout/profile.json
  ./build/exp0012_scout --mode large_smoke --out runs/wp00_scout/large_smoke.json
  ```

---

## 3. Scale-Stratified CPU vs. Metal GPU Profiling (`16k` to `15M` Nodes)

### 3A. Regular 2D Periodic Lattice (`F1_RD_2D`, implicit 4-neighbor)

| Grid ($W \times H$) | Nodes $N$ | CPU (18T) steps/s | Metal GPU steps/s | Metal Mnode-step/s | GPU / CPU | Resident RSS |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `256 × 256` | 65,536 | 8,457.3 | **30,457.6** | 1,996.1 | **3.60×** | 14.5 MiB |
| `1024 × 1024` | 1,048,576 | 551.1 | **7,870.7** | 8,253.0 | **14.28×** | 38.1 MiB |
| `2048 × 2048` | 4,194,304 | 1,432.9 | **3,557.2** | 14,919.9 | **2.48×** | 126.2 MiB |
| `3872 × 3872` | 14,992,384 | 354.4 | **870.1** | 13,045.1 | **2.46×** | 437.5 MiB |

### 3B. Arbitrary Sparse CSR Directed Graphs (`T2_SMALL_WORLD`)

| Nodes $N$ | Mean $d$ | Directed Edges $|E|$ | Build (s) | CSR MiB | Peak RSS MiB | CPU `F1` st/s (Medge/s) | Metal `F1` st/s (Medge/s) | GPU/CPU | CPU `F6` VM st/s (Mvmop/s) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16,384 | 16 | 262,144 | 0.00 | 2 | 384 | 6,906.8 (1,811) | **76,630.8** (20,088) | **11.10×** | 2,564.2 (322) |
| 65,536 | 16 | 1,048,576 | 0.00 | 9 | 334 | 5,862.4 (6,147) | **33,624.7** (35,258) | **5.74×** | 1,413.0 (710) |
| 262,144 | 16 | 4,194,304 | 0.00 | 34 | 369 | 3,230.7 (13,551) | **12,440.6** (52,180) | **3.85×** | 534.7 (1,075) |
| 262,144 | 32 | 8,388,608 | 0.00 | 66 | 385 | 2,190.1 (18,372) | **5,951.0** (49,920) | **2.72×** | — |
| 1,048,576 | 16 | 16,777,216 | 0.01 | 72 | 573 | 1,232.2 (20,673) | **2,412.7** (40,478) | **1.96×** | 143.9 (1,157) |
| 1,048,576 | 32 | 33,554,432 | 0.01 | 136 | 765 | 821.5 (27,566) | **1,451.0** (48,687) | **1.77×** | — |
| 4,194,304 | 16 | 67,108,864 | 0.03 | 288 | 1,197 | 150.0 (10,068) | **437.2** (29,339) | **2.91×** | — |
| 4,194,304 | 32 | 134,217,728 | 0.05 | 544 | 1,965 | 85.0 (11,414) | **240.5** (32,274) | **2.83×** | — |
| **15,000,000** | **16** | **240,000,000** | **0.09** | **1,030** | **3,621** | 27.2 (6,538) | **69.8** (16,758) | **2.56×** | — |
| **15,000,000** | **32** | **480,000,000** | **0.17** | **1,945** | **6,368** | 16.1 (7,731) | **34.9** (16,774) | **2.17×** | — |

**Backend routing decision:** Use **Metal GPU** for continuous regular-lattice and CSR graph kernels (`F0, F1, F3, F4, F5, F7, F8`: `1.8×–14.3×` speedup, 1-ULP parity), and **18-core C++20 CPU** for branchy/mutable `F6` VM execution (`~1.16 Gvmop/s` at `1M` nodes).

---

## 4. Multi-Family × Multi-Topology Smoke & Large-Scale (`1M`) Highlights

### 4A. Selected Medium (`65k`) vs. Large (`1M`) Regime & Causal Lesion Contrasts (`d=16`)

| Family | Topology | Scale $N$ | Regime | Active / Quiet | `cueAB` L2 | Lesion L2 | Sham L2 | Wall (s) |
| :--- | :--- | ---: | :--- | :---: | ---: | ---: | ---: | ---: |
| `F1_RD_GRAPH` | `T2_SMALL_WORLD` | 65,536 | `DORMANT` | 0.001 / 0.999 | 0.1846 | 0.0086 | 0.0000 | 0.05 |
| `F1_RD_GRAPH` | `T2_SMALL_WORLD` | **1,048,576** | **`PROPAGATING_STRUCTURED`** | **0.131 / 0.831** | **0.1963** | **0.1516** | **0.0000** | **0.18** |
| `F1_RD_GRAPH` | `T4_DEGREE_HET` | 65,536 | `PROPAGATING_STRUCTURED` | 0.296 / 0.484 | 0.1606 | 0.0984 | 0.0006 | 0.05 |
| `F1_RD_GRAPH` | `T4_DEGREE_HET` | **1,048,576** | **`PROPAGATING_STRUCTURED`** | **0.576 / 0.212** | **0.1761** | **0.1144** | **0.0002** | **0.21** |
| `F3_OSC_PHASE_AMP` | `T2_SMALL_WORLD` | **1,048,576** | **`PROPAGATING_STRUCTURED`** | **0.239 / 0.602** | **0.0641** | **0.0823** | **0.0018** | **0.28** |
| `F8_PRED_RESIDUAL` | `T2_SMALL_WORLD` | **1,048,576** | **`PROPAGATING_STRUCTURED`** | **0.663 / 0.264** | **0.0389** | **0.1127** | **0.0006** | **0.28** |
| `F8_PRED_RESIDUAL` | `T4_DEGREE_HET` | 65,536 | `NOISE` | 0.960 / 0.029 | 0.0035 | 0.0025 | 0.0001 | 0.06 |
| `F8_PRED_RESIDUAL` | `T4_DEGREE_HET` | **1,048,576** | **`PROPAGATING_STRUCTURED`** | **0.835 / 0.120** | **0.0121** | **0.0055** | **0.0001** | **0.30** |
| `F4_RECEPTIVE_ATTR` (`W2`) | `T2_SMALL_WORLD` | 65,536 | `EXTINCTION` (quiet until cue) | 0.000 / 1.000 | awaken=`0.4622` | — | — | 0.06 |
| `F5_MODULATORY` (`NONE`) | `T3_MODULAR` | 65,536 | **`PROPAGATING_STRUCTURED`** | **0.285 / 0.680** | 0.0083 | 0.0092 | — | 0.06 |
| `F5_MODULATORY` (`SHUFFLE_M`) | `T3_MODULAR` | 65,536 | `EXTINCTION` | 0.000 / 1.000 | 0.0000 | 0.0000 | — | 0.06 |

### 4B. F6 Program-Mediated Propagation & Reinforcement Arms (`T2_SMALL_WORLD`, $N=32\text{k}$ & $1\text{M}$)

- All 8 arms (`F6a_FROZEN_MIX`, `F6b_OUTER_EVO`, `F6c_LOCAL_REINF`, `F6d_SUPERVISED_BOOT`, `NO_COPY`, `UNCOND_COPY`, `YOKED_REINF`, `RANDOM_BANK`) execute cleanly with zero monopolization (`top_share = 0.08–0.17`, `degeneracy_flag = false`).
- At $N=32\text{k}$, `F6c_LOCAL_REINF` performed `176` copies (`11` unique programs), cleanly matched by `F6_CTL_YOKED_REINF` (`168` copies) vs. `59,125` uncontrolled copies in `F6_CTL_UNCOND_COPY`.
- At $N=1\text{M}$, `F6c_LOCAL_REINF` executed **321.6M VM opcodes** and `11,765` copies (`57–58` unique programs) in **0.27–0.32 s**.
- **Honest scientific limitation & Wave 1 target:** The initial v1.1 hand-seeded F6 motifs currently settle into a high-activity `FIXED_POINT` (`act=0.833`, `cueAB=0.0000`). Wave 1's outer-loop search (`F6b_OUTER_EVO`) and expanded inhibitory/reset opcodes will specifically target excitable/oscillatory program mixtures with nonzero `cueAB` separation.

---

## 5. Methodological Disclosures (v1.0 → v1.1 Calibration)

During WP00 micro-fixture verification, our initial v1.0 parameter guesses produced:
- `F4_RECEPTIVE_ATTR` and `F5_MODULATORY` saturation (`act = 1.000`),
- `F7_CONSERVATIVE_CHEM` extinction at $k_1 = 0.85$ (then saturation at v1.1 $k_1 = 2.40$, cleanly bracketing the active bifurcation window $k_1 \in [1.1, 2.0]$ for Wave 1),
- `F6_PROGRAM_VM` motif extinction at low gain (then `FIXED_POINT` at higher gain in v1.1).

All v1.0 observations are retained here; no locked evaluation gates were moved, and Wave 1 will systematically search across these parameter/algorithm boundaries with equal-budget random baselines.

---

## 6. Checked-In Scout Artifact Manifest (Small-Git Compliant)

| File | Size | SHA-256 | Purpose |
| :--- | ---: | :--- | :--- |
| `runs/wp00_scout/tests.json` | 510 B | `263ea2754a155ec932e95109d5f4b9c3755a7d014ef0026d81660d646af8515b` | Anchors A1/A2, Metal 2D & CSR parity |
| `runs/wp00_scout/smoke.json` | 22 KiB | `79557e201ea10e5fd9705765d9bf15909012f621c93fa5d81ea2b110196905e8` | 65k multi-family×topology, warm contrasts, F5 factorial, F6 8-arm |
| `runs/wp00_scout/profile.json` | 4.2 KiB | `107865144653f3b39177c325fb228e14ccf68cf3e8487d34b4027f69c1f47d4b` | CPU vs. Metal throughput & RSS from 16k to 15M nodes |
| `runs/wp00_scout/large_smoke.json` | 2.7 KiB | `e473b38a7107fb3bcb9ef0a21814c839998e0f5e35aca6ec5f83eb1bf4af523f` | 1M-node multi-family smoke (`T2_SMALL_WORLD` & `T4_DEGREE_HET`) |
