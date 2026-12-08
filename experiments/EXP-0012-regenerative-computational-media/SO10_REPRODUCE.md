# EXP-0012 SO-10 — Clean-Checkout Reproduction Guide

All SO-10 executables are standalone C++20 (`-O3 -std=c++20`, zero external C++ libraries) and compile identically on ARM64 macOS (`clang++`) and x86_64 Linux (`g++ 15+`).

- **Exact parity note:** Within the same C++ standard library (`libc++` on macOS ARM64 or `libstdc++` on Linux x86_64), all runs are **bitwise deterministic** per root seed. Across macOS (`libc++`) vs Linux (`libstdc++`), `std::normal_distribution` stream consumption differs, producing two independent **statistical parity** realizations of the exact same frozen source.

## 1. Clean-Checkout Export

```bash
git archive HEAD | tar -x -C /tmp/sc_so10_repro
cd /tmp/sc_so10_repro/experiments/EXP-0012-regenerative-computational-media
mkdir -p build repro_out
```

## 2. Epoch 1 — Branch 1 (`bb3c44f`, Closed-Loop Experience–Action–Consequence + Twin-Fork Knife)

```bash
clang++ -O3 -std=c++20 src/so10_b1_closed_loop.cpp -o build/so10_b1_closed_loop
./build/so10_b1_closed_loop --seed-start 110001 --n-roots 8 --rest-ticks 14 \
  --out repro_out/b1_closed_loop.json
```

## 3. Epoch 2 — Branches B2, B3, B4 (`d228fa8`, `110101..110108`)

### Branch 2 (Real Public CIFAR-10 CLIP Asynchronous Perception — Fail-Closed SHA-256)
If the public CLIP binaries are not already present, regenerate them bit-exact from public CIFAR-10 + pinned `openai/clip-vit-base-patch32@3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268` (see `configs/datasets/ds_so10_epoch2_clip_async.yaml`):

```bash
python3 src/so06_s3_vision_extract.py --seed 6001 --out-dir /tmp/sc_so10_clip \
  --model-id openai/clip-vit-base-patch32 --revision 3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268

clang++ -O3 -std=c++20 src/so10_b2_async_clip_world.cpp -o build/so10_b2_async_clip_world
./build/so10_b2_async_clip_world --seed-start 110101 --n-roots 8 \
  --img-bin /tmp/sc_so10_clip/clip_image_zca_latents.bin \
  --txt-bin /tmp/sc_so10_clip/clip_text_zca_latents.bin \
  --out repro_out/b2_async_clip.json
```

### Branch 3 (6-Session Lifelong Interference & Metaplasticity)
```bash
clang++ -O3 -std=c++20 src/so10_b3_lifelong_metaplasticity.cpp -o build/so10_b3_lifelong_metaplasticity
./build/so10_b3_lifelong_metaplasticity --seed-start 110101 --n-roots 8 \
  --out repro_out/b3_lifelong.json
```

### Branch 4 (Stage-A Nonlinguistic Anchor-Relative Relational Port — I18/I19)
```bash
clang++ -O3 -std=c++20 src/so10_b4_relational_port.cpp -o build/so10_b4_relational_port
./build/so10_b4_relational_port --seed-start 110101 --n-roots 8 \
  --out repro_out/b4_relational_port.json
```

## 4. Epoch 3 & 3b — Branches B5 & B6 (`35551e8` / `19b753d`, `110201..110208` & `110301..110304`)

```bash
clang++ -O3 -std=c++20 src/so10_b5_transpose_retrograde.cpp -o build/so10_b5_transpose_retrograde
./build/so10_b5_transpose_retrograde --seed-start 110201 --n-roots 8 \
  --out repro_out/b5_wback_retro.json

clang++ -O3 -std=c++20 src/so10_b6_scarce_priority_checkpoint.cpp -o build/so10_b6_scarce_priority_checkpoint
./build/so10_b6_scarce_priority_checkpoint --seed-start 110301 --n-roots 4 \
  --out repro_out/b6_ckpt_verify.json
```

Verify `hfc_separate_os_process_max_abs_diff == 0.00000000` and `pcf_separate_os_process_max_abs_diff == 0.00000000`.
