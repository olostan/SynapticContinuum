# EXP-0012 SO-09 — Portable Reproduction Guide (`SO09_REPRODUCE.md`)

- **Campaign:** EXP-0012 SO-09 (`olostan/SynapticContinuum#62`, Reproducibility Addendum `#7507322203`, PI Review `#7510303363`)
- **Base `main` SHA:** `21e1aaa0d5e4ee5e9b9f6308ea0a91adc8e67e4a` · **Branch:** `experiment/exp-0012-so09-inner-world`
- **Immutable Prospective Freeze Checkpoints:**
  - **Epoch A Freeze:** `c21f6cc90a04e7ead6e602edfe81338b4c621ecf` (sealed `109001..109008`, evidence commit `54abdc20`)
  - **Epoch B Freeze:** `2190f5d62de6be8dc44d6433e3e3efe48a05d807` (sealed `109101..109108`)
  - **Freeze A -> Freeze B Source Delta (`git diff c21f6cc9..2190f5d6 -- experiments/EXP-0012-regenerative-computational-media/src/`):** Zero edits to Epoch A frozen files; strictly additive (`so09_active_world.py`, `so09_lifelong_hfc.cpp`, `so09_unsolicited_live.py`, and `_forward_episode_v3` + `2hop_1step` in `so09_meta_plastic_mlp.py`).
- **Declared Public Dependencies:**
  - C++17 compiler (`g++` or `clang++`, `-O3 -std=c++17`)
  - Python `3.11+` (`numpy`, `torch 2.x`, `transformers 5.x`, `pyyaml`, `pillow`, `huggingface_hub`)
  - Public HuggingFace Models (pinned immutable revisions):
    - `openai/clip-vit-base-patch32` @ `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268` (MIT)
    - `Qwen/Qwen3-0.6B` @ `c1899de289a04d12100db370d81485cdf75e47ca` (Apache-2.0)
- **Sensory Cache Provenance & Exact vs Statistical Parity Mode:**
  - **Fresh Isolated Public Data Regeneration (Verified):** Running `src/so06_s3_vision_extract.py --out-dir "$HOME/sc-fresh-regen-so09/vision" --model-id openai/clip-vit-base-patch32 --seed 6001` into an isolated directory (no cache reuse) reproduces `clip_image_zca_latents.bin` (`554,318 B`) **bit-exact** (`sha256: b1c69e9423e6d2c93b060603a7cc99f3a39c762615b4f04cb515d0c8817ab86f`) and `clip_text_zca_latents.bin` (`985427a8...`), and reproduces `HFC` `intact` vs `no_idle` vs `no_mult_ctx` (`configs/so09_discovery/c4_fresh_regen_repro.json`).
  - **Exact vs Statistical Parity Mode:**
    - *Exact parity* requires matching CPU/BLAS/NumPy architecture (x86_64 vs ARM64) for `common_world_v1.json` SHA-256 (`22645675...` on x86_64 vs `3b2c7914...` on ARM64 due to Gram-Schmidt floating-point rounding).
    - *Statistical parity* holds across x86_64 Linux (`g++ 15.2`, `numpy 2.5.5`) and ARM64 macOS (`clang++`, `numpy 2.4.4`): `paired_rev=1.0`, `w2=1.0`, `2hop_1step > 0`, `ctx_min > 0.44`, `resume_max_abs_diff = 0.0`.

---

## 0. Fresh Isolated CLIP Data Regeneration (Zero Cache Reuse)

```bash
set -euo pipefail
EXP="experiments/EXP-0012-regenerative-computational-media"
FRESH_DIR="${FRESH_DIR:-$HOME/sc-fresh-regen-so09}"
mkdir -p "$FRESH_DIR/vision" "$FRESH_DIR/world" "$FRESH_DIR/runs"

python3 "$EXP/src/so06_s3_vision_extract.py" \
  --out-dir "$FRESH_DIR/vision" \
  --model-id openai/clip-vit-base-patch32 \
  --seed 6001

# Expected clip_image_zca_latents.bin sha256: b1c69e9423e6d2c93b060603a7cc99f3a39c762615b4f04cb515d0c8817ab86f
SO09_CLIP_BIN="$FRESH_DIR/vision/clip_image_zca_latents.bin"
```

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

---

## 2. Discovery Smoke & Search Reproduction (`19501..19504`)

```bash
# 2a. Generate discovery common world
python3 "$EXP/src/so09_common_world.py" \
  --clip-bin "$SO09_CLIP_BIN" \
  --roots 19501,19502,19503,19504 \
  --out-world-dir "$OUT_DIR/disc_world"

# 2b. Re-run Sep-CMA-ES discovery search (matches configs/so09_discovery/hfc_evo_trace.json)
python3 "$EXP/src/so09_evo_driver.py" \
  --substrate hfc \
  --bin-path "$EXP/build/so09_hopfield_fastweight" \
  --world-json "$OUT_DIR/disc_world/common_world_v1.json" \
  --roots 19501,19502,19503,19504 \
  --gens 50 --pop-size 16 --threads 8 --seed 19501 \
  --out-theta "$OUT_DIR/hfc_repro_theta.json" \
  --trace-out "$OUT_DIR/hfc_repro_trace.json"

# 2c. Smoke eval + bit-exact resume + fail-closed audit
mkdir -p "$OUT_DIR/disc_runs"
"$EXP/build/so09_hopfield_fastweight" --mode test_resume \
  --world-json "$OUT_DIR/disc_world/common_world_v1.json" \
  > "$OUT_DIR/disc_runs/hfc_resume.json"
"$EXP/build/so09_hopfield_fastweight" --mode eval --ablation intact \
  --theta-json "$EXP/configs/so09_frozen/hfc_evolved_theta.json" \
  --world-json "$OUT_DIR/disc_world/common_world_v1.json" \
  --out-json "$OUT_DIR/disc_runs/hfc_intact.json"
"$EXP/build/so09_delta_mod_field" --test-resume --mode eval --ablation intact \
  --theta-json "$EXP/configs/so09_frozen/dmf_evolved_theta.json" \
  --world-json "$OUT_DIR/disc_world/common_world_v1.json" \
  --out "$OUT_DIR/disc_runs/dmf_intact.json"
python3 "$EXP/src/so09_analyze.py" --epoch discovery --run-dir "$OUT_DIR/disc_runs"
```

---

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

for arm in intact no_idle elapsed_passive freeze_plast_silent shuffled_silent_state fixed_replay no_mult_ctx; do
  "$EXP/build/so09_delta_mod_field" --test-resume --mode eval --ablation "$arm" \
    --theta-json "$EXP/configs/so09_frozen/dmf_evolved_theta.json" \
    --world-json "$OUT_DIR/epoch_a_world/common_world_v1.json" \
    --out "$OUT_DIR/epoch_a_runs/dmf_${arm}.json"
done

python3 "$EXP/src/so09_baselines.py" \
  --world-json "$OUT_DIR/epoch_a_world/common_world_v1.json" \
  --out "$OUT_DIR/epoch_a_runs/baselines_epoch_a.json"

python3 "$EXP/src/so09_multimodal_world.py" --cache-dir "$SO09_MM_DIR" \
  --roots 109001,109002,109003,109004,109005,109006,109007,109008 \
  --out-json "$OUT_DIR/epoch_a_mm_world.json"
"$EXP/build/so09_multimodal_hfc" --ablation intact \
  --world-json "$OUT_DIR/epoch_a_mm_world.json" \
  --out-json "$OUT_DIR/epoch_a_runs/mm_hfc_intact.json"

python3 "$EXP/src/so09_real_education.py" --hard-lifelong --n-edu-steps 160 \
  --continuum-bin "$EXP/build/so09_hopfield_fastweight" \
  --theta-json "$EXP/configs/so09_frozen/hfc_evolved_theta.json" \
  --curriculum-json "$EXP/configs/datasets/so09_llm_curriculum_episodes.json" \
  --world-json "$OUT_DIR/epoch_a_world/common_world_v1.json" \
  --out "$OUT_DIR/epoch_a_runs/real_education_epoch_a.json"

python3 "$EXP/src/so09_live_async.py" \
  --continuum-bin "$EXP/build/so09_hopfield_fastweight" \
  --theta-json "$EXP/configs/so09_frozen/hfc_evolved_theta.json" \
  --world-json "$OUT_DIR/epoch_a_world/common_world_v1.json" \
  --train-roots 109001,109002,109003,109004 \
  --test-roots 109005,109006,109007,109008 \
  --out "$OUT_DIR/epoch_a_runs/live_async_epoch_a.json"

python3 "$EXP/src/so09_analyze.py" --epoch epoch_a --freeze-sha c21f6cc9 --run-dir "$OUT_DIR/epoch_a_runs"
```

---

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

python3 "$EXP/src/so09_meta_plastic_mlp.py" --mode train --arch v3_context_replay \
  --steps 40 --ckpt-out "$OUT_DIR/meta_v3_ckpt.pt" \
  --trace-out "$OUT_DIR/epoch_b_runs/meta_v3_train.json"
python3 "$EXP/src/so09_meta_plastic_mlp.py" --mode eval --arch v3_context_replay \
  --ckpt-in "$OUT_DIR/meta_v3_ckpt.pt" \
  --world-json "$OUT_DIR/epoch_b_world/common_world_v1.json" \
  --out-json "$OUT_DIR/epoch_b_runs/meta_v3_eval.json"

python3 "$EXP/src/so09_unsolicited_live.py" \
  --continuum-bin "$EXP/build/so09_hopfield_fastweight" \
  --theta-json "$EXP/configs/so09_frozen/hfc_evolved_theta.json" \
  --world-json "$OUT_DIR/epoch_b_world/common_world_v1.json" \
  --train-roots 109101,109102,109103,109104 \
  --test-roots 109105,109106,109107,109108 \
  --out "$OUT_DIR/epoch_b_runs/unsolicited_live_epoch_b.json"

python3 "$EXP/src/so09_analyze.py" --epoch epoch_b --freeze-sha 2190f5d6 --run-dir "$OUT_DIR/epoch_b_runs"
```

---

## 5. Verification Status Table (Actual vs Smoke vs Unverified)

| Path | Status | Verification Scope |
|---|---|---|
| Clean `git archive` C++ build + Discovery smoke + `so09_analyze.py` on x86_64 Linux (`lenobox_cpu`) | **ACTUALLY REPRODUCED** | `c21f6cc9` & Epoch B `LifelongHFC` verified in fresh `/tmp/sc-so09-clean-repro` (`0` warnings, `resume_max_abs_diff=0.0`, `PASS`; statistical parity across x86_64/ARM64). |
| Fresh isolated CLIP extraction (`so06_s3_vision_extract.py`) + `HFC` `intact`/`no_idle`/`no_mult_ctx` on M5 (`$HOME/sc-fresh-regen-so09`) | **ACTUALLY REPRODUCED (BIT-EXACT CLIP)** | `clip_image_zca_latents.bin` bit-exact (`b1c69e94...`); `HFC` `2hop_1step=+0.0950` vs `no_idle=-0.0202`, `disc_ctx_min=+0.4779` vs `no_mult_ctx=-0.4555`, `resume_max_abs_diff=0.0` (`configs/so09_discovery/c4_fresh_regen_repro.json`). |
| SO-08 E5 `common_world.json` + `so08_e5_common_eval` on M5 isolated `$HOME/sc-repro-so09` | **ACTUALLY REPRODUCED (BIT-EXACT)** | `common_world.json` SHA-256 `6ab51641...` bit-exact; `FluidField` `pre=+0.051091, post=+0.254612, rev=0.875`. |
| PyTorch `so09_baselines.py`, `so09_meta_plastic_mlp.py`, `so09_live_async.py`, `so09_unsolicited_live.py` | **EXECUTED ON M5/GAMIAN** | Requires `torch` + `transformers` + `Qwen/Qwen3-0.6B@c1899de2...` (not installed in Lenobox CPU venv). |
