# EXP-0012 SO-14 — Reproduction Guide & Compact Artifact Manifest

- **Branch:** `experiment/exp-0012-so14-temporal-validity` · **Base `main` SHA:** `13b7e5d`
- **Strict 2-Commit Prospective Provenance (`0` post-freeze modifications to any frozen source/spec):**
  - **Track A Wave 1:** Freeze `37c56fec406c59b8982a349d8810d6a75fdddd9f` $\to$ Sealed `aa49ed601b076630fa173f6783cb914ed105ebd6` (+ `fe63822` ckpt audit)
  - **Track C (C1 + C2 Metal):** Freeze `1fad4a12c53cad848bda593e4b36c21a30e76403` $\to$ Sealed `01343a4dc16ecc0fd3b0d4b264b29d66dd7b448d`
  - **Track A Wave 2:** Freeze `02f6b6efc5829d5075424485e8c2e41dc4a50d30` $\to$ Sealed `cd311d02daf60c56bc117fd4ae68ae9e21c2e05a`
  - **Track A Wave 3:** Freeze `4f65bd7b22ed627c2bc2a074694c259b63b5a892` $\to$ Sealed `fe638224a7c386f964729cfd38b5c1e358a0bcb9`
  - **Track B (x299 Dual-Family):** Freeze `880236e36a8a51e1e33196625884fe61fa78d220` $\to$ Sealed `fcb0aa0d79972776629d9bf959f98a50003106b0`

## Hardware, Software & Exact Model Provenance (`$0.00` Cloud Spend)
- **M5 Pro (local):** Apple M5 Pro (18c CPU, Apple M5 Pro GPU with 300 GB/s unified memory, 64 GiB RAM), macOS ARM64, Apple `clang++ -O3 -std=c++20`, Metal runtime compilation (`-fobjc-arc -framework Metal -framework Foundation`, zero `xcrun metal` CLI required).
- **x299 (remote SSH, `fish` login shell):** Intel Core i9-10920X (12c/24t, 58 GiB available RAM), `g++ 15.2.0 -O3 -std=c++20`, NVIDIA RTX 3080 Ti (12 GiB, `cuda:0`) + RTX 3060 (12 GiB, `cuda:1`), `/mnt/work/sc13_venv/.venv/bin/python`, `HF_HOME=/mnt/work/cache/huggingface` (`local_files_only=True`, `bfloat16`):
  - `Qwen/Qwen3-4B` revision `1cfa9a7208912126459214e8b04321603b3df60c`
  - `HuggingFaceTB/SmolLM2-1.7B-Instruct` revision `31b70e2e869a7173562077fd711b654946d38674`

## Exact Reproduction Commands

### Track A Wave 1 (`120201..120216`, `T=9,000` + Separate-OS-Process Full Joint Byte-Hash Ckpt)
```bash
clang++ -O3 -std=c++20 -pthread experiments/EXP-0012-regenerative-computational-media/src/so14_track_a_temporal.cpp -o build/so14_track_a
# M5 Pro (120201..120208):
./build/so14_track_a --mode sealed --seed-start 120201 --n-seeds 8 --ticks 9000 --threads 8 --host m5pro --out experiments/EXP-0012-regenerative-computational-media/runs/so14_sealed/track_a_w1_m5pro.json
# x299 (compile with g++ -O3 -std=c++20 -pthread; seeds 120209..120216):
./build/so14_track_a --mode sealed --seed-start 120209 --n-seeds 8 --ticks 9000 --threads 8 --host x299 --out experiments/EXP-0012-regenerative-computational-media/runs/so14_sealed/track_a_w1_x299.json
# Separate-OS-process full joint byte-hash check (run for 120201, 120202 on M5; 120209, 120210 on x299):
./build/so14_track_a --mode ckpt_save --seed-start 120201 --t-mid 4500 --ticks 9000 --ckpt /tmp/sc14_120201.ckpt
./build/so14_track_a --mode ckpt_resume --seed-start 120201 --ticks 9000 --ckpt /tmp/sc14_120201.ckpt
./build/so14_track_a --mode ckpt_uninterrupted --seed-start 120201 --ticks 9000
```

### Track A Wave 2 (`120401..120416`, Grounded Epistemic Caution & OOD Timing)
```bash
clang++ -O3 -std=c++20 -pthread experiments/EXP-0012-regenerative-computational-media/src/so14_track_a_w2_reinstatement.cpp -o build/so14_track_a_w2
./build/so14_track_a_w2 --mode sealed --seed-start 120401 --n-seeds 8 --ticks 9000 --threads 8 --host m5pro --out experiments/EXP-0012-regenerative-computational-media/runs/so14_sealed/track_a_w2_m5pro.json
# x299: --seed-start 120409 --n-seeds 8 --host x299 --out .../track_a_w2_x299.json
```

### Track A Wave 3 (`120501..120516`, Zero-Saturation Exact-L2 Double-Dissociation Transplant)
```bash
clang++ -O3 -std=c++20 -pthread experiments/EXP-0012-regenerative-computational-media/src/so14_track_a_w3_unconfounded_tx.cpp -o build/so14_track_a_w3
./build/so14_track_a_w3 --mode sealed --seed-start 120501 --n-seeds 8 --threads 8 --host m5pro --out experiments/EXP-0012-regenerative-computational-media/runs/so14_sealed/track_a_w3_m5pro.json
# x299: --seed-start 120509 --n-seeds 8 --host x299 --out .../track_a_w3_x299.json
```

### Track B (`120301..120308`, x299 Sequential GPU Execution Recommended)
```bash
HF_HOME=/mnt/work/cache/huggingface /mnt/work/sc13_venv/.venv/bin/python experiments/EXP-0012-regenerative-computational-media/src/so14_track_b_live_organ.py \
  --organ-model Qwen/Qwen3-4B --sensory-model HuggingFaceTB/SmolLM2-1.7B-Instruct --device cuda:0 \
  --dataset experiments/EXP-0012-regenerative-computational-media/configs/datasets/so14_track_b_relations_v1.json \
  --seed-start 120301 --n-seeds 8 --local-only --out experiments/EXP-0012-regenerative-computational-media/runs/so14_sealed/track_b_qwen3_4b_x299.json

HF_HOME=/mnt/work/cache/huggingface /mnt/work/sc13_venv/.venv/bin/python experiments/EXP-0012-regenerative-computational-media/src/so14_track_b_live_organ.py \
  --organ-model HuggingFaceTB/SmolLM2-1.7B-Instruct --sensory-model Qwen/Qwen3-4B --device cuda:1 \
  --dataset experiments/EXP-0012-regenerative-computational-media/configs/datasets/so14_track_b_relations_v1.json \
  --seed-start 120301 --n-seeds 8 --local-only --out experiments/EXP-0012-regenerative-computational-media/runs/so14_sealed/track_b_smollm2_1p7b_x299.json
```

### Track C (`120101..120116` C1 Cross-Host + `120101..120108` C2 M5 Pro Metal GPU)
```bash
clang++ -O3 -std=c++20 -pthread experiments/EXP-0012-regenerative-computational-media/src/so14_track_c1_loop_forensics.cpp -o build/so14_track_c1
./build/so14_track_c1 --seed-start 120101 --n-seeds 8 --threads 8 --out experiments/EXP-0012-regenerative-computational-media/runs/so14_sealed/track_c1_m5pro.json
# x299: --seed-start 120109 --n-seeds 8 --out .../track_c1_x299.json

clang++ -O3 -std=c++20 -fobjc-arc -framework Metal -framework Foundation experiments/EXP-0012-regenerative-computational-media/src/so14_track_c2_metal_phase.mm -o build/so14_track_c2_metal
./build/so14_track_c2_metal --seed-start 120101 --n-seeds 8 --out experiments/EXP-0012-regenerative-computational-media/runs/so14_sealed/track_c2_metal_m5pro.json
```

## Compact Artifact Manifest (`12` Committed JSONs under `runs/so14_sealed/`)
- `track_a_w1_m5pro.json`, `track_a_w1_x299.json`, `track_a_w1_ckpt_audit.json`
- `track_a_w2_m5pro.json`, `track_a_w2_x299.json`
- `track_a_w3_m5pro.json`, `track_a_w3_x299.json`
- `track_b_qwen3_4b_x299.json`, `track_b_smollm2_1p7b_x299.json`
- `track_c1_m5pro.json`, `track_c1_x299.json`, `track_c2_metal_m5pro.json`
