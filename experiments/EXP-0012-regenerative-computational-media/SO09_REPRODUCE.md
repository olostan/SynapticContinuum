# EXP-0012 SO-09 — Portable Reproduction Guide (`SO09_REPRODUCE.md`)

- **Campaign:** EXP-0012 SO-09 (`olostan/SynapticContinuum#62`, Reproducibility Addendum `#7507322203`)
- **Base `main` SHA:** `21e1aaa0d5e4ee5e9b9f6308ea0a91adc8e67e4a` · **Branch:** `experiment/exp-0012-so09-inner-world`
- **Immutable Prospective Freeze Checkpoints:**
  - **Epoch A Freeze:** `c21f6cc90a04e7ead6e602edfe81338b4c621ecf` (sealed `109001..109008`, evidence commit `54abdc20`)
  - **Epoch B Freeze:** `2190f5d62de6be8dc44d6433e3e3efe48a05d807` (sealed `109101..109108`)
- **Declared Public Dependencies:**
  - C++17 compiler (`g++` or `clang++`, `-O3 -std=c++17`)
  - Python `3.11+` (`numpy`, `torch 2.x`, `transformers 5.x`, `pyyaml`)
  - Public HuggingFace Models (pinned immutable revisions):
    - `openai/clip-vit-base-patch32` @ `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268` (MIT)
    - `Qwen/Qwen3-0.6B` @ `c1899de289a04d12100db370d81485cdf75e47ca` (Apache-2.0)
- **Sensory Cache Provenance & Exact vs Statistical Reproduction:**
  - Retained local binary: `vision_clip_zca.bin` (`554,318 B`, `sha256: b1c69e9423e6d2c93b060603a7cc99f3a39c762615b4f04cb515d0c8817ab86f`), `audio_mean_zca.bin` (`0570608a...`), `text_clip_zca.bin` (`985427a8...`). See `configs/datasets/README.md` for regeneration via `so06_s3_vision_extract.py` & `so07_multimodal_extract.py`.
  - **Cross-Architecture Parity Note (Verified):** Clean `git archive` checkout on x86_64 Linux (`g++ 15.2`, `numpy 2.5.5`) vs ARM64 macOS (`clang++`, `numpy 2.4.4`) reproduces all scientific effects statistically (`paired_rev=1.0, w2=1.0, 2hop_1step > 0, ctx_min > 0.44, resume_max_abs_diff = 0.0`), while Gram-Schmidt floating-point rounding across architectures yields different `common_world_v1.json` SHA-256 digests (`22645675...` on x86_64 vs `3b2c7914...` on ARM64).

---

## 1. Clean Portable Build (Zero Hardcoded Hosts or Private Paths)

```bash
set -euo pipefail
EXP="experiments/EXP-0012-regenerative-computational-media"
OUT_DIR="${OUT_DIR:-$HOME/sc-repro-so09}"
SO09_CLIP_BIN="${SO09_CLIP_BIN:-$HOME/.cache/synaptic-continuum/SO07/multimodal_cache/vision_clip_zca.bin}"
SO09_MM_DIR="${SO09_MM_DIR:-$HOME/.cache/synaptic-continuum/SO07/multimodal_cache}"
mkdir -p "$OUT_DIR" "$EXP/build"

g++ -O3 -std=c++17 -Wall -Wextra -o "$EXP/build/so09_hopfield_fastweight" "$EXP/src/so09_hopfield_fastweight.cpp"
g++ -O3 -std=c++17 -Wall -Wextra -o "$EXP/build/so09_delta_mod_field"     "$EXP/src/so09_delta_mod_field.cpp"
g++ -O3 -std=c++17 -Wall -Wextra -o "$EXP/build/so09_multimodal_hfc"      "$EXP/src/so09_multimodal_hfc.cpp"
g++ -O3 -std=c++17 -Wall -Wextra -o "$EXP/build/so09_lifelong_hfc"        "$EXP/src/so09_lifelong_hfc.cpp"
```

## 2. Discovery Smoke & Search Reproduction (`19501..19504`)

```bash
# 2a. Generate discovery common world
python3 "$EXP/src/so09_common_world.py" \
  --clip-bin "$SO09_CLIP_BIN" \
  --roots 19501,19502,19503,19504 \
  --out-world-dir "$OUT_DIR/disc_world"

# 2b. Re-run Sep-CMA-ES discovery search (matches configs/so09_discovery/hfc_evo_trace.json)
python3 "$EXP/src/so09_evo_driver.py" \
  --substrate hfc --world-json "$OUT_DIR/disc_world/common_world_v1.json" \
  --gens 50 --pop 16 --threads 4 --seed 9001 \
  --out-theta "$OUT_DIR/hfc_repro_theta.json" --out-trace "$OUT_DIR/hfc_repro_trace.json"

# 2c. Smoke eval + bit-exact resume + fail-closed audit
mkdir -p "$OUT_DIR/disc_runs"
"$EXP/build/so09_hopfield_fastweight" --mode test_resume --world-json "$OUT_DIR/disc_world/common_world_v1.json"
"$EXP/build/so09_hopfield_fastweight" --mode eval --ablation intact \
  --theta-json "$EXP/configs/so09_frozen/hfc_evolved_theta.json" \
  --world-json "$OUT_DIR/disc_world/common_world_v1.json" \
  --out-json "$OUT_DIR/disc_runs/hfc_intact.json"
"$EXP/build/so09_delta_mod_field" --mode test_resume --world-json "$OUT_DIR/disc_world/common_world_v1.json"
"$EXP/build/so09_delta_mod_field" --mode eval --ablation intact \
  --theta-json "$EXP/configs/so09_frozen/dmf_evolved_theta.json" \
  --world-json "$OUT_DIR/disc_world/common_world_v1.json" \
  --out "$OUT_DIR/disc_runs/dmf_intact.json"
python3 "$EXP/src/so09_analyze.py" --epoch discovery --run-dir "$OUT_DIR/disc_runs"
```

## 3. Epoch A Sealed Holdout Reproduction (`109001..109008`, Freeze `c21f6cc9`)

```bash
python3 "$EXP/src/so09_common_world.py" --clip-bin "$SO09_CLIP_BIN" \
  --roots 109001,109002,109003,109004,109005,109006,109007,109008 \
  --out-world-dir "$OUT_DIR/epoch_a_world"
mkdir -p "$OUT_DIR/epoch_a_runs"

for arm in intact no_idle elapsed_passive freeze_plast_silent shuffled_silent_state fixed_replay no_mult_ctx no_proto readout_only_w readout_only_all; do
  "$EXP/build/so09_hopfield_fastweight" --mode eval --ablation "$arm" \
    --theta-json "$EXP/configs/so09_frozen/hfc_evolved_theta.json" \
    --world-json "$OUT_DIR/epoch_a_world/common_world_v1.json" \
    --out-json "$OUT_DIR/epoch_a_runs/hfc_${arm}.json"
done

python3 "$EXP/src/so09_baselines.py" \
  --world-json "$OUT_DIR/epoch_a_world/common_world_v1.json" \
  --out-json "$OUT_DIR/epoch_a_runs/baselines_epoch_a.json"

python3 "$EXP/src/so09_multimodal_world.py" --mm-dir "$SO09_MM_DIR" \
  --roots 109001,109002,109003,109004,109005,109006,109007,109008 \
  --out-world-dir "$OUT_DIR/epoch_a_mm_world"
"$EXP/build/so09_multimodal_hfc" --mode eval --ablation intact \
  --world-json "$OUT_DIR/epoch_a_mm_world/multimodal_world_v1.json" \
  --out-json "$OUT_DIR/epoch_a_runs/mm_hfc_intact.json"

python3 "$EXP/src/so09_real_education.py" --hard-lifelong --n-edu-steps 160 \
  --binary "$EXP/build/so09_hopfield_fastweight" \
  --theta-json "$EXP/configs/so09_frozen/hfc_evolved_theta.json" \
  --curriculum-json "$EXP/configs/datasets/so09_llm_curriculum_episodes.json" \
  --world-json "$OUT_DIR/epoch_a_world/common_world_v1.json" \
  --out-json "$OUT_DIR/epoch_a_runs/real_education_epoch_a.json"

python3 "$EXP/src/so09_analyze.py" --epoch epoch_a --run-dir "$OUT_DIR/epoch_a_runs"
```

## 4. Epoch B Sealed Holdout Reproduction (`109101..109108`, Freeze `2190f5d6`)

```bash
python3 "$EXP/src/so09_common_world.py" --clip-bin "$SO09_CLIP_BIN" \
  --roots 109101,109102,109103,109104,109105,109106,109107,109108 \
  --out-world-dir "$OUT_DIR/epoch_b_world"
mkdir -p "$OUT_DIR/epoch_b_runs"

for arm in intact no_idle elapsed_passive freeze_plast_silent shuffled_silent_state fixed_replay fixed_64_cap no_mult_ctx; do
  "$EXP/build/so09_lifelong_hfc" --mode lifelong --ablation "$arm" \
    --world-json "$OUT_DIR/epoch_b_world/common_world_v1.json" \
    --out-json "$OUT_DIR/epoch_b_runs/lifelong_${arm}.json"
done

python3 "$EXP/src/so09_active_world.py" \
  --clip-bin "$SO09_CLIP_BIN" \
  --roots 109101,109102,109103,109104,109105,109106,109107,109108 \
  --out "$OUT_DIR/epoch_b_runs/active_world_epoch_b.json"

python3 "$EXP/src/so09_analyze.py" --epoch epoch_b --run-dir "$OUT_DIR/epoch_b_runs"
```

## 5. Verification Status Table (Actual vs Smoke vs Unverified)

| Path | Status | Verification Scope |
|---|---|---|
| Clean `git archive` C++ build + Discovery smoke + `so09_analyze.py` on x86_64 Linux (`lenobox_cpu`) | **ACTUALLY REPRODUCED** | `c21f6cc9` & Epoch B `LifelongHFC` verified in fresh `/tmp/sc-so09-clean-repro` (`0` warnings, `resume_max_abs_diff=0.0`, `PASS`; statistical parity across x86_64/ARM64). |
| SO-08 E5 `common_world.json` + `so08_e5_common_eval` on M5 isolated `$HOME/sc-repro-so09` | **ACTUALLY REPRODUCED (BIT-EXACT)** | `common_world.json` SHA-256 `6ab51641...` bit-exact; `FluidField` `pre=+0.051091, post=+0.254612, rev=0.875`. |
| PyTorch `so09_baselines.py`, `so09_meta_plastic_mlp.py`, `so09_live_async.py`, `so09_unsolicited_live.py` | **EXECUTED ON M5/GAMIAN** | Requires `torch` + `transformers` + `Qwen/Qwen3-0.6B@c1899de2...` (not installed in Lenobox CPU venv). |
| Upstream `SO-06` CLIP extraction (`so06_s3_vision_extract.py`) | **NOT RE-EXECUTED IN SO-09** | Retained binary `b1c69e94...` verified fail-closed in all 52 sealed JSONs. |
