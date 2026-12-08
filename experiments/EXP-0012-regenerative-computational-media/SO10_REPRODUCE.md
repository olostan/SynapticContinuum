# EXP-0012 SO-10 — Exact-Freeze Clean-Checkout Reproduction Guide

All SO-10 C++20 executables compile standalone (`-O3 -std=c++20 -Wall -Wextra`, zero external C++ libraries) on ARM64 macOS (`clang++`) and x86_64 Linux (`g++ 15+`).

- **Exact parity vs. statistical parity:** Within the same C++ standard library (`libc++` on macOS ARM64 or `libstdc++` on Linux x86_64), runs are **bitwise deterministic** per root seed. Across macOS (`libc++`) vs Linux (`libstdc++`), `std::normal_distribution` stream consumption differs, yielding independent **statistical parity** realizations of the exact frozen source.
- **Exact Historical Freeze Checkouts:** Always export the **exact prospective freeze SHA** for each epoch (not `HEAD`), creating the target directory with `mkdir -p` first.

## 1. Epoch 4A — Unified Continuing Life (`95c36b6`, `110401..110416`, 3-Node 16 Independent Roots)

```bash
mkdir -p /tmp/sc_so10_repro_e4a
git archive 95c36b6d163e73ea225387abe98b57f6751f40e1 | tar -x -C /tmp/sc_so10_repro_e4a
cd /tmp/sc_so10_repro_e4a/experiments/EXP-0012-regenerative-computational-media
mkdir -p build repro_out
clang++ -O3 -std=c++20 -Wall -Wextra src/so10_e4_integrated_life.cpp -o build/so10_e4_integrated_life
./build/so10_e4_integrated_life --topo DIAMOND --seed-start 110401 --n-roots 8 --out repro_out/e4a_diamond.json
./build/so10_e4_integrated_life --topo DAG     --seed-start 110401 --n-roots 8 --out repro_out/e4a_dag.json
# Verify pc_full_trajectory_os_ckpt_exact_roots == 8 and hfc_full_trajectory_os_ckpt_exact_roots == 8
```

## 2. Epoch 4B — Native-Generated Nonlinguistic Relational Port (`4e0755f`, `110401..110416`)

```bash
mkdir -p /tmp/sc_so10_repro_e4b
git archive 4e0755f17139a03542d93bdd5f1a709072aef796 | tar -x -C /tmp/sc_so10_repro_e4b
cd /tmp/sc_so10_repro_e4b/experiments/EXP-0012-regenerative-computational-media
mkdir -p build repro_out
clang++ -O3 -std=c++20 -Wall -Wextra src/so10_e4_native_relational_port.cpp -o build/so10_e4_native_relational_port
./build/so10_e4_native_relational_port --seed-start 110401 --n-roots 8 --out repro_out/e4b_native_port.json
```

## 3. Epoch 5 — Bursty Endogenous Rest Timing & List-Free Sparse `CEF-512` Scaling (`465d612`, `110501..110516`)

```bash
mkdir -p /tmp/sc_so10_repro_e5
git archive 465d612296a46425a3e6798baaaf01c106669e2f | tar -x -C /tmp/sc_so10_repro_e5
cd /tmp/sc_so10_repro_e5/experiments/EXP-0012-regenerative-computational-media
mkdir -p build repro_out
clang++ -O3 -std=c++20 -Wall -Wextra src/so10_e5_bursty_rest_and_cef_scale.cpp -o build/so10_e5_bursty_rest_and_cef_scale
./build/so10_e5_bursty_rest_and_cef_scale --topo DIAMOND --seed-start 110501 --n-roots 8 --out repro_out/e5_diamond.json
./build/so10_e5_bursty_rest_and_cef_scale --topo DAG     --seed-start 110501 --n-roots 8 --out repro_out/e5_dag.json
```

## 4. Epoch 6 — Real `64x64` Pixel-Composed Multi-Object CIFAR-10 CLIP World (`eca8ace`, `110601..110616`)

Regenerate the real pixel-composed CLIP binaries from public CIFAR-10 + pinned `openai/clip-vit-base-patch32@3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268` (the extractor pins `PINNED_REV` internally and verifies SHA-256 fail-closed inside the C++ binary):

```bash
mkdir -p /tmp/sc_so10_repro_e6
git archive eca8acee574760827284e87f3bd49ffc6b7d5efe | tar -x -C /tmp/sc_so10_repro_e6
cd /tmp/sc_so10_repro_e6/experiments/EXP-0012-regenerative-computational-media
mkdir -p build repro_out /tmp/sc_so10_pixel_clip_repro
SSL_CERT_FILE=$(python3 -c 'import certifi; print(certifi.where())') \
  python3 src/so10_e4_pixel_clip_extract.py --seed 10401 --out-dir /tmp/sc_so10_pixel_clip_repro

clang++ -O3 -std=c++20 -Wall -Wextra src/so10_e4_pixel_clip_life.cpp -o build/so10_e4_pixel_clip_life
./build/so10_e4_pixel_clip_life --data-dir /tmp/sc_so10_pixel_clip_repro \
  --seed-start 110601 --n-roots 8 --out repro_out/e6_pixel_clip.json
```

## 5. Earlier Preserved Epochs 1–3b (Exact Historical Freezes)

- **Epoch 1 (`bb3c44f`):** `mkdir -p /tmp/sc_e1 && git archive bb3c44f | tar -x -C /tmp/sc_e1` $\to$ compile `src/so10_b1_closed_loop.cpp` $\to$ `--seed-start 110001 --n-roots 8 --rest-ticks 14`.
- **Epoch 2 (`d228fa8`):** `mkdir -p /tmp/sc_e2 && git archive d228fa8 | tar -x -C /tmp/sc_e2` $\to$ compile `so10_b2_async_clip_world.cpp`, `so10_b3_lifelong_metaplasticity.cpp`, `so10_b4_relational_port.cpp` $\to$ `--seed-start 110101 --n-roots 8`. *(For B2's `clip_image_zca_latents.bin`, pass the pinned local HuggingFace snapshot directory via `--model-id <snapshot_dir>` to `src/so06_s3_vision_extract.py --seed 6001` as in `SO09_REPRODUCE.md`; `so06_s3_vision_extract.py` does not accept a `--revision` flag.)*
- **Epoch 3 (`35551e8`) & Epoch 3b (`19b753d`):** `mkdir -p /tmp/sc_e3 && git archive 35551e8 | tar -x -C /tmp/sc_e3` (`so10_b5_transpose_retrograde.cpp`, `so10_b6_scarce_priority_checkpoint.cpp`, `--seed-start 110201 --n-roots 8`); `git archive 19b753d` for B6 checkpoint fix (`--seed-start 110301 --n-roots 4`).
