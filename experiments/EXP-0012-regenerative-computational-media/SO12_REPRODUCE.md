# EXP-0012 SO-12 — Exact-Freeze Reproduction Guide

- **Pre-Run Freeze SHA:** `db5f38ce67ba57b12437eaccc834117da95d4485`
- **Sealed Results SHA:** `a4d8e1819b71ff03cc341534f06dc007fed7641d`
- **Post-Freeze Source Diff:** `0` lines (`git diff db5f38c..a4d8e18 -- experiments/EXP-0012-regenerative-computational-media/src/`).

## 1. Clean-Checkout Build (C++20, M5 Pro / Lenobox / Gamian)
```bash
git archive db5f38ce67ba57b12437eaccc834117da95d4485 | tar -x -C /tmp/so12_repro
cd /tmp/so12_repro/experiments/EXP-0012-regenerative-computational-media
mkdir -p build runs/so12_e1_holdout runs/so12_e2_holdout runs/so12_e3_holdout

c++ -O3 -std=c++20 -Wall -Wextra -Werror -pthread src/so12_e1_reciprocal_life.cpp -o build/so12_e1_reciprocal_life
c++ -O3 -std=c++20 -Wall -Wextra -Werror -pthread src/so12_e2_reciprocal_comm.cpp -o build/so12_e2_reciprocal_comm
c++ -O3 -std=c++20 -Wall -Wextra -Werror -pthread src/so12_e3_epistemic_verify.cpp -o build/so12_e3_epistemic_verify
```

## 2. Exact Sealed Execution Commands
```bash
# E1 Core (M5 Pro: 117101..117108, Lenobox: 117109..117116)
./build/so12_e1_reciprocal_life --mode core --seed-start 117101 --n-roots 8 --out runs/so12_e1_holdout/e1_reciprocal_m5.json
./build/so12_e1_reciprocal_life --mode core --seed-start 117109 --n-roots 8 --out runs/so12_e1_holdout/e1_reciprocal_lenobox.json

# E1 Long 50k (Gamian: 117151..117158)
./build/so12_e1_reciprocal_life --mode long50k --ticks 50000 --seed-start 117151 --n-roots 8 --out runs/so12_e1_holdout/e1_long50k_gamian.json

# E2 Reciprocal R_comm + Exact Yoke (Lenobox: 117201..117208, Gamian: 117209..117216)
./build/so12_e2_reciprocal_comm --seed-start 117201 --n-roots 8 --out runs/so12_e2_holdout/e2_rcomm_lenobox.json
./build/so12_e2_reciprocal_comm --seed-start 117209 --n-roots 8 --out runs/so12_e2_holdout/e2_rcomm_gamian.json

# E3A Provisional Epistemic Verification (Lenobox: 117301..117308, Gamian: 117309..117316)
./build/so12_e3_epistemic_verify --seed-start 117301 --n-roots 8 --out runs/so12_e3_holdout/e3a_epistemic_lenobox.json
./build/so12_e3_epistemic_verify --seed-start 117309 --n-roots 8 --out runs/so12_e3_holdout/e3a_epistemic_gamian.json

# E3B Live Frozen Qwen/Qwen3-0.6B L20 Organ (M5 Pro MPS, local_files_only=True)
python3 src/so12_e3b_qwen_live_organ.py --layer 20 --seed-start 117401 --n-roots 8 --out runs/so12_e3_holdout/e3b_qwen_live_m5.json
```

## 3. Verified Clean-Checkout Audit Result
- Audited `E1` seed `117101` from `git archive db5f38c` on M5 Pro (`Apple clang 21.0.0`): `40/40` sampled per-seed fields matched committed `e1_reciprocal_m5.json` with **`max_abs_diff = 0.00000000`**.
- All C++20 studies use an explicit platform-independent `xorshift64*` PRNG; no cross-stdlib (`libc++` vs `libstdc++`) bit-identical claim is made beyond per-host OS-ckpt parity (`0.000000` on `56/56` roots).


---

## Waves 2B–8C Continuation Reproduction Commands

All Waves 2B–8C binaries compile cleanly under strict C++20 (`-O3 -std=c++20 -Wall -Wextra -Werror -pthread`, with `-Wno-misleading-indentation` only for `g++ 15` on Wave 8A `425d283`).

```bash
cd experiments/EXP-0012-regenerative-computational-media

# Wave 2B (Freeze 35179ad -> Results 053eed5, 117501..117516, T=50k)
clang++ -O3 -std=c++20 -Wall -Wextra -Werror -pthread src/so12_w2_factorial_benchmark.cpp -o build/w2
clang++ -O3 -std=c++20 -Wall -Wextra -Werror -pthread src/so12_w2_baselines.cpp -o build/w2_base
./build/w2 --arch pc --nd 384 --two-pool 1 --seed-start 117501 --n-roots 8 --long-ticks 50000 --threads 8 --out runs/so12_w2_holdout/pc_N384_2P_m5.json
./build/w2_base --seed-start 117501 --n-roots 16 --out runs/so12_w2_holdout/w2_baselines_n16_m5.json

# Wave 3 (Freeze 540ab70 -> Results 101b895, 117601..117616 & 117651..117658, T=200k)
clang++ -O3 -std=c++20 -Wall -Wextra -Werror -pthread src/so12_w3_competing_inner_life.cpp -o build/w3
./build/w3 --mode competing --nd 384 --seed-start 117601 --n-roots 16 --threads 10 --out runs/so12_w3_holdout/w3_competing_n16_m5.json
./build/w3 --mode rcomm4 --nd 384 --seed-start 117601 --n-roots 16 --threads 10 --out runs/so12_w3_holdout/w3_rcomm4_n16_m5.json
./build/w3 --mode long200k --nd 384 --seed-start 117651 --n-roots 4 --ticks 200000 --threads 4 --out runs/so12_w3_holdout/w3_long200k_m5.json

# Wave 4B (Freeze 64e85f0 -> Results d7ec050, 117801..117816, live Qwen/Qwen3-0.6B L24 float32 MPS)
python3 src/so12_w4b_compositional_qwen_organ.py --layer 24 --seed-start 117801 --n-roots 16 --out runs/so12_w4b_holdout/w4b_qwen3_l24_n16_m5.json

# Wave 5 (Freeze 2e7a74e -> Results ccce672, 117901..117916, n=16)
clang++ -O3 -std=c++20 -Wall -Wextra -Werror -pthread src/so12_w5_dyadic_society_and_individuality.cpp -o build/w5
./build/w5 --mode dyadic --nd 256 --seed-start 117901 --n-roots 16 --threads 10 --out runs/so12_w5_holdout/w5a_dyadic_n16_m5.json
./build/w5 --mode individuality --nd 256 --seed-start 117901 --n-roots 16 --threads 10 --out runs/so12_w5_holdout/w5b_indiv_n16_m5.json

# Wave 6 (Freeze 455f379 -> Results 7c89b2b, 118001..118016, 576 live POSIX pipe IPC queries)
clang++ -O3 -std=c++20 -Wall -Wextra -Werror src/so12_w6_cpp_qwen_i26_bridge.cpp -o build/w6
./build/w6 --server src/so12_w6_qwen_ipc_server.py --seed-start 118001 --n-roots 16 --out runs/so12_w6_holdout/w6_cpp_qwen_pipe_n16_m5.json

# Wave 7 (Freeze 455f379 -> Results 7c89b2b, 117681..117688, T=500,000 half-million-tick lifetimes)
./build/w3 --mode long200k --nd 384 --seed-start 117681 --n-roots 4 --ticks 500000 --threads 4 --out runs/so12_w7_holdout/w7_long500k_lbx.json

# Wave 8B & 8C (Freeze 15b2c62/80ccca5 -> Results 2054549/26c1eea, pinned pixel_single_zca.bin SHA 1e7ced58...)
clang++ -O3 -std=c++20 -Wall -Wextra -Werror -pthread src/so12_w8b_retinotopic_clip_scaled.cpp -o build/w8b
./build/w8b --clip-bin <path>/pixel_single_zca.bin --nd 384 --ticks 50000 --seed-start 118151 --n-roots 4 --threads 4 --out runs/so12_w8b_holdout/w8b_retino_scaled_50k_m5.json
./build/w8b --clip-bin <path>/pixel_single_zca.bin --nd 384 --ticks 200000 --seed-start 118181 --n-roots 4 --threads 4 --out runs/so12_w8c_holdout/w8c_retino_scaled_200k_m5.json
```


## PI audit scope correction
The commands above are selected recorded invocations, not a complete per-file, per-host recipe. W4A, W8A, other hosts and factorial/ablation invocations are not fully enumerated here. Use frozen source/specs, JSON metadata and manifest to reconstruct, and label any reconstructed command; missing historical facts remain unknown. The archived model and CLIP input identity/environment are reported, not independently regenerated or validated by PI. Historical OS-ckpt field names refer in inspected code to same-process object save/load with short selected-field comparisons, not separate process or full-state parity. AG reported 40 Wave 1 and 132 W3/W5 sampled numeric fields matched; exact W3/W5 audited roots/fields not fully recorded in this guide. No claim of universal reproducibility or independent PI execution. See final scope reconciliation in SO12_REPORT.md.
