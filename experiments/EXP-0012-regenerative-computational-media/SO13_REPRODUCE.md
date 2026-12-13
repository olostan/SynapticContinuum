# EXP-0012 SO-13 — Reproduction Guide & Artifact Manifest

- **Branch:** `experiment/exp-0012-so13-laboratory-organism`
- **Base `main` SHA:** `48d009c839a6fb0c0842e3c0d0ad6f651a43eb85`
- **Strict 2-Commit Prospective Provenance (`0` post-freeze source diffs in every wave):**
  - **Wave 1:** Freeze `c73442c6bff6ff0723d6f778bf6378d804e4bb3c` $\to$ Results `afb0ea1f3a469e208ec1b0ba7b32f7a4daf9baa3`
  - **Wave 2:** Freeze `833a24828ca23b9c299f9a4e35ba0036b152a6de` $\to$ Results `7a899eef4bdaf90a6019de1acc4dbce258ac1eed`
  - **Wave 3:** Freeze `a689320db40c6fc253c336087ee49d1f9e43b766` $\to$ Results `d54eb265ffc79023354ce63023fff7422d55a8fe`
  - **Wave 4:** Freeze `60ac92737f24477e01775c6b1b2a41df0ce4f527` $\to$ Results `8e9e27a6098f007e182762158b0f3380a10462ba`

## Hardware & Software Environments Used (`$0.00` Cloud Spend)
- **M5 Pro (local):** Apple M5 Pro (18 CPU cores, 64 GiB unified RAM), macOS ARM64, Apple `clang++ -O3 -std=c++20`, Python 3 (`torch 2.11.0` MPS, `transformers`), cached `Qwen/Qwen3-0.6B`.
- **x299 (remote SSH):** Intel Core i9-10920X (12c/24t, 61 GiB RAM), Ubuntu Linux `7.0.0-48-generic`, `g++ 15.2.0 -O3 -std=c++20`, NVIDIA RTX 3080 Ti (12 GiB) + RTX 3060 (12 GiB), CUDA 13.5 driver / `torch 2.15.0` CUDA + `transformers 5.27.1` via `uv` Python 3.12, `Qwen/Qwen3-4B` (`cuda:0`) and `HuggingFaceTB/SmolLM2-1.7B-Instruct` (`cuda:1`).

## Exact Reproduction Commands

### Wave 1 (Continuing Laboratory Organism + Separate-OS-Process Checkpointing)
```bash
clang++ -O3 -std=c++20 -pthread experiments/EXP-0012-regenerative-computational-media/src/so13_laboratory_organism.cpp -o build/so13_org
./build/so13_org --mode sealed --seed-start 119101 --n-seeds 8 --ticks 4000 --threads 8 --host m5pro --out experiments/EXP-0012-regenerative-computational-media/runs/so13_sealed/w1_m5pro.json
# Separate-OS-process checkpointing verification (0.0 bit-exact diff):
./build/so13_org --mode ckpt_save --seed-start 119101 --t-mid 2000 --ticks 4000 --ckpt /tmp/sc13.ckpt
./build/so13_org --mode ckpt_resume --seed-start 119101 --ticks 4000 --ckpt /tmp/sc13.ckpt
./build/so13_org --mode ckpt_uninterrupted --seed-start 119101 --ticks 4000
# Observatory ON vs OFF non-interference check:
./build/so13_org --mode trace_check --seed-start 119101
```

### Wave 2 (Feedforward-Gated `u_fac`, Pure-Weight Probe & Mid-Life Reversal)
```bash
clang++ -O3 -std=c++20 -pthread experiments/EXP-0012-regenerative-computational-media/src/so13_w2_laboratory_organism.cpp -o build/so13_w2_org
./build/so13_w2_org --mode sealed --seed-start 119301 --n-seeds 8 --ticks 4000 --threads 8 --host m5pro --out experiments/EXP-0012-regenerative-computational-media/runs/so13_sealed/w2a_m5pro.json
./build/so13_w2_org --mode sealed --seed-start 119401 --n-seeds 8 --ticks 8000 --shift-tick 4000 --threads 8 --host m5pro --out experiments/EXP-0012-regenerative-computational-media/runs/so13_sealed/w2b_shift_m5pro.json
```

### Wave 3 (Multi-Model Nonlinguistic LLM Layer/Trajectory Geometry + Scalar Shape Transfer)
```bash
python3 experiments/EXP-0012-regenerative-computational-media/src/so13_w3_llm_trajectory_geometry.py --model Qwen/Qwen3-0.6B --device mps --local-only --out experiments/EXP-0012-regenerative-computational-media/runs/so13_sealed/w3a_qwen3_06b_m5pro.json
# On CUDA host (x299):
python experiments/EXP-0012-regenerative-computational-media/src/so13_w3_llm_trajectory_geometry.py --model Qwen/Qwen3-4B --device cuda:0 --out experiments/EXP-0012-regenerative-computational-media/runs/so13_sealed/w3a_qwen3_4b_x299.json
python experiments/EXP-0012-regenerative-computational-media/src/so13_w3_llm_trajectory_geometry.py --model HuggingFaceTB/SmolLM2-1.7B-Instruct --device cuda:1 --out experiments/EXP-0012-regenerative-computational-media/runs/so13_sealed/w3a_smollm2_17b_x299.json
# Wave 3B C++20:
clang++ -O3 -std=c++20 -pthread experiments/EXP-0012-regenerative-computational-media/src/so13_w3_shape_of_thought.cpp -o build/so13_w3_shape
./build/so13_w3_shape --seed-start 119501 --n-seeds 8 --ticks 4000 --threads 8 --host m5pro --out experiments/EXP-0012-regenerative-computational-media/runs/so13_sealed/w3b_m5pro.json
```

### Wave 4 (Pre-Linguistic L85% vs Linguistic L100% RKD Relational Transfer & Defeasibility)
```bash
python experiments/EXP-0012-regenerative-computational-media/src/so13_w4_rkd_relational_transfer.py --model Qwen/Qwen3-4B --device cuda:0 --out experiments/EXP-0012-regenerative-computational-media/runs/so13_sealed/w4a_rkd_qwen3_4b_x299.json
python experiments/EXP-0012-regenerative-computational-media/src/so13_w4_rkd_relational_transfer.py --model HuggingFaceTB/SmolLM2-1.7B-Instruct --device cuda:1 --out experiments/EXP-0012-regenerative-computational-media/runs/so13_sealed/w4a_rkd_smollm2_17b_x299.json
clang++ -O3 -std=c++20 -pthread experiments/EXP-0012-regenerative-computational-media/src/so13_w4_relational_organism.cpp -o build/so13_w4_rkd
./build/so13_w4_rkd --seed-start 119601 --n-seeds 8 --threads 8 --host m5pro --out experiments/EXP-0012-regenerative-computational-media/runs/so13_sealed/w4b_m5pro.json
```

## Clean-Checkout Audit & Compact Artifact Policy
- **Clean-checkout audit (`git archive 60ac927`):** Rebuilt Wave 4B cleanly on M5 Pro and matched `w4b_m5pro.json` across `112/112` sampled fields (`2` roots × `7` arms × `8` metrics) with **`max_abs_diff = 0.0000000000`**.
- **Small-Git Compliance:** `18` compact JSON artifacts under `experiments/EXP-0012-regenerative-computational-media/runs/so13_sealed/`, largest file `78 KiB` (`<< 1 MiB` limit), total `< 700 KiB` (`<< 5 MiB` limit). All temporary `/tmp/sc13*` checkpoints deleted; no binary weights or bulk logs committed.
