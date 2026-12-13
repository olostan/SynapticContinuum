# EXP-0012 SO-13 — Reproduction Guide & Compact Artifact Manifest

- **Branch:** `experiment/exp-0012-so13-laboratory-organism`
- **Base `main` SHA:** `48d009c839a6fb0c0842e3c0d0ad6f651a43eb85`
- **Prospective Provenance (`0` modifications to existing frozen source/spec paths after freeze commits):**
  - **Wave 1:** Freeze `c73442c6bff6ff0723d6f778bf6378d804e4bb3c` $\to$ Results `afb0ea1f3a469e208ec1b0ba7b32f7a4daf9baa3`
  - **Wave 2:** Freeze `833a24828ca23b9c299f9a4e35ba0036b152a6de` $\to$ Results `7a899eef4bdaf90a6019de1acc4dbce258ac1eed`
  - **Wave 3:** W3A exploratory extraction completed before W3B freeze `a689320db40c6fc253c336087ee49d1f9e43b766` $\to$ W3B Results `d54eb265ffc79023354ce63023fff7422d55a8fe`
  - **Wave 4:** W4A exploratory extraction completed before W4B freeze `60ac92737f24477e01775c6b1b2a41df0ce4f527` $\to$ W4B Results `8e9e27a6098f007e182762158b0f3380a10462ba`

## Hardware, Software & Model Provenance (`$0.00` Cloud Spend)
- **M5 Pro (local):** Apple M5 Pro (18 CPU cores, 64 GiB RAM), macOS ARM64, Apple `clang++ -O3 -std=c++20`, Python 3 (`torch 2.11.0` MPS `float32`, `transformers`), local cached `Qwen/Qwen3-0.6B` (exact HF revision SHA not recorded at run time: unavailable).
- **x299 (remote SSH):** Intel Core i9-10920X (12c/24t, 61 GiB RAM), Ubuntu Linux `7.0.0-48-generic`, `g++ 15.2.0 -O3 -std=c++20`, NVIDIA RTX 3080 Ti (12 GiB, `cuda:0`) + RTX 3060 (12 GiB, `cuda:1`), `uv` Python 3.12 (`torch 2.15.0` CUDA `bfloat16`, `transformers 5.27.1`), `Qwen/Qwen3-4B` and `HuggingFaceTB/SmolLM2-1.7B-Instruct` (exact HF revision SHAs not recorded at run time: unavailable; weights cached locally on `/mnt/work/cache/huggingface`, not committed to Git).

## Exact Reproduction Commands (Both Hosts)

### Wave 1 (`119101..119116` T=4k, `119201..119208` T=16k, Separate-OS-Process Ckpt & `trace_check`)
```bash
# Compile (use clang++ on M5 Pro, g++ on x299):
clang++ -O3 -std=c++20 -pthread experiments/EXP-0012-regenerative-computational-media/src/so13_laboratory_organism.cpp -o build/so13_org
# M5 Pro (seeds 119101..119108):
./build/so13_org --mode sealed --seed-start 119101 --n-seeds 8 --ticks 4000 --threads 8 --host m5pro --out experiments/EXP-0012-regenerative-computational-media/runs/so13_sealed/w1_m5pro.json
# x299 (seeds 119109..119116 + T=16k seeds 119201..119208):
./build/so13_org --mode sealed --seed-start 119109 --n-seeds 8 --ticks 4000 --threads 16 --host x299 --out experiments/EXP-0012-regenerative-computational-media/runs/so13_sealed/w1_x299.json
./build/so13_org --mode sealed --seed-start 119201 --n-seeds 8 --ticks 16000 --threads 16 --host x299 --out experiments/EXP-0012-regenerative-computational-media/runs/so13_sealed/w1_long16k_x299.json
# Separate-OS-process checkpointing (run for 119101..119104 on M5 Pro, 119109..119112 on x299):
./build/so13_org --mode ckpt_save --seed-start 119101 --t-mid 2000 --ticks 4000 --ckpt /tmp/sc13.ckpt
./build/so13_org --mode ckpt_resume --seed-start 119101 --ticks 4000 --ckpt /tmp/sc13.ckpt
./build/so13_org --mode ckpt_uninterrupted --seed-start 119101 --ticks 4000
# Observatory non-interference check (119101 on M5 Pro, 119109 on x299):
./build/so13_org --mode trace_check --seed-start 119101
```

### Wave 2 (`119301..119316` W2A T=4k, `119401..119416` W2B T=8k shift=4k, Ckpt & `trace_check`)
```bash
clang++ -O3 -std=c++20 -pthread experiments/EXP-0012-regenerative-computational-media/src/so13_w2_laboratory_organism.cpp -o build/so13_w2_org
# M5 Pro:
./build/so13_w2_org --mode sealed --seed-start 119301 --n-seeds 8 --ticks 4000 --threads 8 --host m5pro --out experiments/EXP-0012-regenerative-computational-media/runs/so13_sealed/w2a_m5pro.json
./build/so13_w2_org --mode sealed --seed-start 119401 --n-seeds 8 --ticks 8000 --shift-tick 4000 --threads 8 --host m5pro --out experiments/EXP-0012-regenerative-computational-media/runs/so13_sealed/w2b_shift_m5pro.json
# x299:
./build/so13_w2_org --mode sealed --seed-start 119309 --n-seeds 8 --ticks 4000 --threads 16 --host x299 --out experiments/EXP-0012-regenerative-computational-media/runs/so13_sealed/w2a_x299.json
./build/so13_w2_org --mode sealed --seed-start 119409 --n-seeds 8 --ticks 8000 --shift-tick 4000 --threads 16 --host x299 --out experiments/EXP-0012-regenerative-computational-media/runs/so13_sealed/w2b_shift_x299.json
# W2 Separate-OS-process checkpointing (119301..119302 on M5 Pro, 119309..119310 on x299) & trace_check (119301, 119309):
./build/so13_w2_org --mode ckpt_save --seed-start 119301 --t-mid 2000 --ticks 4000 --ckpt /tmp/sc13_w2.ckpt
./build/so13_w2_org --mode ckpt_resume --seed-start 119301 --ticks 4000 --ckpt /tmp/sc13_w2.ckpt
./build/so13_w2_org --mode ckpt_uninterrupted --seed-start 119301 --ticks 4000
./build/so13_w2_org --mode trace_check --seed-start 119301
```

### Wave 3 (Exploratory W3A + Sealed W3B `119501..119516`)
```bash
# W3A (exploratory extraction, completed before W3B freeze a689320):
python3 experiments/EXP-0012-regenerative-computational-media/src/so13_w3_llm_trajectory_geometry.py --model Qwen/Qwen3-0.6B --device mps --local-only --out experiments/EXP-0012-regenerative-computational-media/runs/so13_sealed/w3a_qwen3_06b_m5pro.json
# x299 dual GPUs:
python experiments/EXP-0012-regenerative-computational-media/src/so13_w3_llm_trajectory_geometry.py --model Qwen/Qwen3-4B --device cuda:0 --out experiments/EXP-0012-regenerative-computational-media/runs/so13_sealed/w3a_qwen3_4b_x299.json
python experiments/EXP-0012-regenerative-computational-media/src/so13_w3_llm_trajectory_geometry.py --model HuggingFaceTB/SmolLM2-1.7B-Instruct --device cuda:1 --out experiments/EXP-0012-regenerative-computational-media/runs/so13_sealed/w3a_smollm2_17b_x299.json
# W3B (M5 Pro 119501..119508 --threads 8, x299 119509..119516 --threads 16):
clang++ -O3 -std=c++20 -pthread experiments/EXP-0012-regenerative-computational-media/src/so13_w3_shape_of_thought.cpp -o build/so13_w3_shape
./build/so13_w3_shape --seed-start 119501 --n-seeds 8 --ticks 4000 --threads 8 --host m5pro --out experiments/EXP-0012-regenerative-computational-media/runs/so13_sealed/w3b_m5pro.json
```

### Wave 4 (Exploratory W4A + Sealed W4B `119601..119616`)
```bash
# W4A (exploratory extraction, completed before W4B freeze 60ac927):
python3 experiments/EXP-0012-regenerative-computational-media/src/so13_w4_rkd_relational_transfer.py --model Qwen/Qwen3-0.6B --device mps --out experiments/EXP-0012-regenerative-computational-media/runs/so13_sealed/w4a_rkd_qwen3_06b_m5pro.json
python experiments/EXP-0012-regenerative-computational-media/src/so13_w4_rkd_relational_transfer.py --model Qwen/Qwen3-4B --device cuda:0 --out experiments/EXP-0012-regenerative-computational-media/runs/so13_sealed/w4a_rkd_qwen3_4b_x299.json
python experiments/EXP-0012-regenerative-computational-media/src/so13_w4_rkd_relational_transfer.py --model HuggingFaceTB/SmolLM2-1.7B-Instruct --device cuda:1 --out experiments/EXP-0012-regenerative-computational-media/runs/so13_sealed/w4a_rkd_smollm2_17b_x299.json
# W4B (M5 Pro 119601..119608 --threads 8, x299 119609..119616 --threads 16):
clang++ -O3 -std=c++20 -pthread experiments/EXP-0012-regenerative-computational-media/src/so13_w4_relational_organism.cpp -o build/so13_w4_rkd
./build/so13_w4_rkd --seed-start 119601 --n-seeds 8 --threads 8 --host m5pro --out experiments/EXP-0012-regenerative-computational-media/runs/so13_sealed/w4b_m5pro.json
```

## Persistence, Audit Scope & Compact Artifact Manifest (`18` Committed JSONs)
- **Checkpoint & Trace Verification Scope:** `save_joint_snapshot`/`load_joint_snapshot` serializes full `SC13Organism` + `MicrocosmWorld` + RNG state, and separate OS processes matched on `12/12` tested roots (`8` W1 + `4` W2) and `4/4` `trace_check` runs. Note that `state_digest()` hashes a **selected subset** of organism fields (omitting world/world-RNG, `cfg`, `i_s/i_d`, `pred_s/err_s`, `w_in/w_sd`, `tag_dd`, `act_elig`, `pe_ema`), compared alongside `total_engagements`, `total_hits`, `mu_val`, and `mu_int`.
- **AG Self-Audit Scope:** `git archive 60ac927` rebuilt W4B on M5 Pro and matched `112/112` sampled numeric fields (`119601..119602` × `7` arms × `8` metrics) with `max_abs_diff = 0.0000000000` (not an independent reproduction or full-suite CI).
- **Retention & Cleanup:** All temporary `/tmp/sc13*` checkpoints and `build/so13*` binaries deleted on both M5 Pro and x299 (marked **not archived**). Compact committed JSONs (`runs/so13_sealed/`, `< 700 KiB` total, max `78 KiB`):

| File (`runs/so13_sealed/`) | Wave / Role | Host | Seed Band / Scope | Freeze $\to$ Result |
|---|---|---|---|---|
| `w1_m5pro.json`, `w1_x299.json` | W1 Sealed (`T=4k`, `n=16`) | M5 Pro, x299 | `119101..119116` | `c73442c -> afb0ea1` |
| `w1_long16k_x299.json` | W1 Long (`T=16k`, `n=8`) | x299 | `119201..119208` | `c73442c -> afb0ea1` |
| `w2a_m5pro.json`, `w2a_x299.json` | W2A Stationary (`T=4k`, `n=16`) | M5 Pro, x299 | `119301..119316` | `833a248 -> 7a899ee` |
| `w2b_shift_m5pro.json`, `w2b_shift_x299.json` | W2B Mid-Life Shift (`T=8k`, `n=16`) | M5 Pro, x299 | `119401..119416` | `833a248 -> 7a899ee` |
| `w2_trace_summary_119401.json` | W2B Observatory Trace Summary | M5 Pro | `119401` (120 events) | Closeout |
| `w3a_qwen3_06b_m5pro.json`, `w3a_qwen3_4b_x299.json`, `w3a_smollm2_17b_x299.json` | W3A Exploratory LLM Geometry | M5 Pro, x299 GPUs | 3 models, 2 families | Committed at `a689320` |
| `w3b_m5pro.json`, `w3b_x299.json` | W3B Scalar Transfer (`T=4k`, `n=16`) | M5 Pro, x299 | `119501..119516` | `a689320 -> d54eb26` |
| `w4a_rkd_qwen3_06b_m5pro.json`, `w4a_rkd_qwen3_4b_x299.json`, `w4a_rkd_smollm2_17b_x299.json` | W4A Exploratory RKD Matrices | M5 Pro, x299 GPUs | 16 situations | Committed at `60ac927` |
| `w4b_m5pro.json`, `w4b_x299.json` | W4B Transductive RKD (`n=16`) | M5 Pro, x299 | `119601..119616` | `60ac927 -> 8e9e27a` |
