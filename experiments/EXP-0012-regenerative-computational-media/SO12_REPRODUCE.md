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
