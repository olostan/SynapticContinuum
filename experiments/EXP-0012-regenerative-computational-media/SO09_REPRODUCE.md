# EXP-0012 SO-09 — Portable Reproduction Guide (`SO09_REPRODUCE.md`)

- **Living Index (updated at each rolling freeze & closeout)**
- **Base `main` SHA:** `21e1aaa0d5e4ee5e9b9f6308ea0a91adc8e67e4a` · **Branch:** `experiment/exp-0012-so09-inner-world`
- **External Public Dependencies (Declared):**
  - C++17 compiler (`g++` or `clang++`, `-O3 -std=c++17`)
  - Python `3.11+` with `numpy`, `torch` (`2.x`), `transformers` (`5.x`), `pyyaml`
  - Public HuggingFace Models (pinned immutable revisions):
    - `openai/clip-vit-base-patch32` @ `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268` (MIT)
    - `Qwen/Qwen3-0.6B` @ `c1899de289a04d12100db370d81485cdf75e47ca` (Apache-2.0)
- **Sensory Cache Provenance:**
  - `vision_clip_zca.bin` (`554,318 B`, `sha256: b1c69e9423e6d2c93b060603a7cc99f3a39c762615b4f04cb515d0c8817ab86f`). See `configs/datasets/ds_so06_so07_clip_multimodal.yaml` and `configs/datasets/README.md` for regeneration (note: regenerating with `so06_s3_vision_extract.py --seed 6001` yields a scientifically comparable cache; verify exact SHA-256 before claiming bitwise-identical input).

## 1. Environment & Clean Build (Portable, Zero Hardcoded Paths)

```bash
set -euo pipefail
EXP="experiments/EXP-0012-regenerative-computational-media"
OUT_DIR="${OUT_DIR:-$HOME/sc-repro-so09}"
SO09_CLIP_BIN="${SO09_CLIP_BIN:-$HOME/.cache/synaptic-continuum/SO07/multimodal_cache/vision_clip_zca.bin}"
mkdir -p "$OUT_DIR" "$EXP/build"

# Build C++ substrates (portable C++17, zero proprietary dependencies)
g++ -O3 -std=c++17 -Wall -Wextra -o "$EXP/build/so09_hopfield_fastweight" "$EXP/src/so09_hopfield_fastweight.cpp"
g++ -O3 -std=c++17 -Wall -Wextra -o "$EXP/build/so09_delta_mod_field"     "$EXP/src/so09_delta_mod_field.cpp"
```

## 2. Discovery World & Smoke Verification (`19501..19504`)

```bash
python3 "$EXP/src/so09_common_world.py" \
  --clip-bin "$SO09_CLIP_BIN" \
  --roots 19501,19502,19503,19504 \
  --out-world-dir "$OUT_DIR/disc_world"

mkdir -p "$OUT_DIR/disc_runs"
python3 "$EXP/src/so09_baselines.py" \
  --world-json "$OUT_DIR/disc_world/common_world_v1.json" \
  --out-json "$OUT_DIR/disc_runs/baselines_disc.json"

"$EXP/build/so09_hopfield_fastweight" --mode test_resume --world-json "$OUT_DIR/disc_world/common_world_v1.json"
"$EXP/build/so09_hopfield_fastweight" --mode eval --ablation intact \
  --world-json "$OUT_DIR/disc_world/common_world_v1.json" \
  --out-json "$OUT_DIR/disc_runs/hfc_intact.json"

"$EXP/build/so09_delta_mod_field" --mode test_resume --world-json "$OUT_DIR/disc_world/common_world_v1.json"
"$EXP/build/so09_delta_mod_field" --mode eval --ablation intact \
  --world-json "$OUT_DIR/disc_world/common_world_v1.json" \
  --out "$OUT_DIR/disc_runs/dmf_intact.json"

python3 "$EXP/src/so09_analyze.py" --epoch discovery --run-dir "$OUT_DIR/disc_runs"
```

## 3. Discovery / Search Reproduction & Sealed Holdout Reproduction
*(Populated automatically as Epoch 2 discovery traces and Epoch 3/4 frozen holdout checkpoints `109001..109008` / `109101..109108` land, plus clean-checkout Lenobox verification status.)*
