# EXP-0012 SO-19 — Reproduction Manifest & Local Lineage Index

- **Branch:** `experiment/exp-0012-so19-developmental-morphogenesis`
- **Prospective Freeze Commit (Tracks 1–2):** `3d9436a51c98eb48880207f5cd212aa5ec4021f3`
- **Fresh Seed Bands:** Discovery `230xxx`; Sealed Confirmation & Live Cohorts `130xxx` (verified zero collision with SO-01..SO-18)

## 1. Build & Verify `ContinuumCore` + Vivarium v2 (M5 Pro)
```bash
cd experiments/EXP-0012-regenerative-computational-media

# 1. Go Vivarium v2 supervisor + embedded HTTP live lab bench (12/12 tests)
(cd vivarium && go test -v -count=1 ./...)
(cd vivarium && CGO_ENABLED=0 go build -o ../build/vivarium_v2 .)
(cd vivarium && CGO_ENABLED=0 GOOS=linux GOARCH=amd64 go build -o ../build/vivarium_v2-linux-amd64 .)

# 2. ContinuumCore unified Vivarium v2 runtime
clang++ -std=c++20 -O3 -fno-fast-math -ffp-contract=off -Wall -Wextra -Wno-unused-parameter -lz -Isrc \
  src/so19_vivarium_continuum.cpp -o build/so19_vivarium_continuum
./build/so19_vivarium_continuum --mode verify-parity --seed 230901
./build/so19_vivarium_continuum --mode test-recovery
./build/so19_vivarium_continuum --mode qualify --max-ticks 6000 --seed 230901

# 3. ContinuumCore n=8 surgical causal ablation audit + real DINOv2 stream
clang++ -std=c++20 -O3 -fno-fast-math -ffp-contract=off -Wall -Wextra -Wno-unused-parameter -pthread -Isrc \
  src/so19_continuum_causal_audit.cpp -o build/so19_continuum_causal_audit
./build/so19_continuum_causal_audit

# 4. Launch embedded HTTP live lab bench against preserved ContinuumCore root
./build/vivarium_v2 ui --root /Users/olostan/.local/share/synaptic-continuum/vivarium_continuum --addr 127.0.0.1:8765
```

## 2. Reproduce Prospective Sealed `n=16` Confirmations (Tracks 1 & 2)
```bash
cd experiments/EXP-0012-regenerative-computational-media

# Track 1: Unified Morphogenetic v2 Suite (n=16, 130101..130116)
clang++ -std=c++20 -O3 -fno-fast-math -ffp-contract=off -Wall -Wextra -Wno-unused-parameter -pthread -Isrc \
  src/so19_unified_morpho_suite.cpp -o build/so19_unified_morpho_suite
./build/so19_unified_morpho_suite --seeds 130101 16 --out results/so19_track1_unified_sealed_1301xx.json

# Track 2: Stage 4 Real Cached DINOv2-ViT-S/14 CIFAR-100 Vision-Organ Stream (n=16, 130201..130216)
python3 src/so19_extract_real_organ_stream.py   # generates /tmp/so19_real_vision_organ_pack.bin (SHA-256 1acdd94e...)
clang++ -std=c++20 -O3 -fno-fast-math -ffp-contract=off -Wall -Wextra -Wno-unused-parameter -pthread -Isrc \
  src/so19_stage4_real_organ.cpp -o build/so19_stage4_real_organ
./build/so19_stage4_real_organ --seeds 130201 16 --out results/so19_track2_stage4_sealed_1302xx.json
```

## 3. Reproduce Track 3 GPU & 3-Host Tiled Locality Scaling
```bash
# M5 Pro Metal GPU + CPU parity & scaling
clang++ -std=c++20 -O3 -fno-fast-math -ffp-contract=off -framework Metal -framework Foundation -Isrc \
  src/so19_htlf_metal.mm -o build/so19_htlf_metal
./build/so19_htlf_metal

# x299 CUDA (RTX 3080 Ti cuda:0 + RTX 3060 cuda:1)
nvcc -O3 -std=c++17 --fmad=false -arch=sm_86 -I/mnt/work/so19 /mnt/work/so19/so19_htlf_cuda.cu -o /mnt/work/so19/so19_htlf_cuda
/mnt/work/so19/so19_htlf_cuda
```

## 4. Local Preserved Lineage Directories (Local Host Disk Only — Zero Bulk Blobs in Git)
- **ContinuumCore Live Cohorts (6 refs + 3 forks, `1308xx`):**
  - M5 Pro: `/Users/olostan/.local/share/synaptic-continuum/vivarium_continuum` (`continuum_ref_130801..130802` + 3 forks)
  - x299: `/mnt/work/so19_continuum/vivarium_data` (`continuum_ref_130811..130812`)
  - Lenobox: `/home/olostan/so19_continuum/vivarium_data` (`continuum_ref_130821..130822`)
- **Track 4 ~1.55h Heterogeneous Cohorts (12 refs + 6 forks, `1300xx`, cleanly stopped):**
  - M5 Pro: `/Users/olostan/.local/share/synaptic-continuum/vivarium_so19` (`hybrid_ref_130001..130004` + 2 forks)
  - x299: `/mnt/work/so19/vivarium_data` (`mgpg_ref_130011..130014` + 2 forks)
  - Lenobox: `/home/olostan/so19/vivarium_data` (`htlf_ref_130021..130024` + 2 forks)
- **Preserved SO-18 Lineages (100% Untouched):**
  - M5 Pro `/Users/olostan/.local/share/synaptic-continuum/vivarium`, x299 `/mnt/work/so18/vivarium_data`, Lenobox `/home/olostan/so18/vivarium_data`.
