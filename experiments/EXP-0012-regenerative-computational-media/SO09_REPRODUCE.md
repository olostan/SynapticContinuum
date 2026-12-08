# EXP-0012 SO-09 — Portable Reproduction Guide (`SO09_REPRODUCE.md`)

- **Campaign:** EXP-0012 SO-09 (`olostan/SynapticContinuum#62`, Reproducibility Addendum `#7507322203`, PI Closeout `#7512444406`)
- **Base `main` SHA:** `21e1aaa0d5e4ee5e9b9f6308ea0a91adc8e67e4a` (plus PR `#64` `a46b9c0d`)
- **Immutable Prospective Freeze Checkpoints (ALWAYS run exact reproduction from the actual freeze checkout, never by passing a historical `--freeze-sha` to an arbitrary working tree):**
  - **Epoch A Freeze:** `c21f6cc90a04e7ead6e602edfe81338b4c621ecf` (`109001..109008`)
  - **Epoch B Freeze:** `2190f5d62de6be8dc44d6433e3e3efe48a05d807` (`109101..109108`)
  - **Epoch C Freeze:** `0341f89b9ece676bc15d28433c0cb8509e8e4e68` (`109201..109208`)
  - **Epoch D Freeze:** `35d002697f362d946ca90aac141dc81ef41ba571` (`109301..109308`)
- **Verified Environment (M5 Pro ARM64 macOS / Lenobox x86_64 Linux):**
  - C++17 compiler (`clang++` on macOS, `g++ 15.2.0` on Ubuntu Linux; `-O3 -std=c++17`)
  - Python `3.11.6` (`numpy 2.4.4`, `torch 2.11.0`, `transformers 5.22.1`, `huggingface_hub`, `pyyaml`)
  - Public HuggingFace Models (pinned immutable revisions):
    - `openai/clip-vit-base-patch32` @ `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268` (MIT)
    - `Qwen/Qwen3-0.6B` @ `c1899de289a04d12100db370d81485cdf75e47ca` (Apache-2.0)

---

## 1. Fresh Public Model Snapshot & Fail-Closed CLIP Regeneration (Zero Private Cache Required)

`so06_s3_vision_extract.py` has no `--revision` flag, and `so09_c3_true_event_live.py` / `so09_d3_event_live_v2.py` load with `local_files_only=True`. To enforce immutable revisions publicly without any private cache, download pinned snapshots into a fresh `mktemp -d` directory and pass the snapshot paths via `--model-id`:

```bash
set -euo pipefail
OUT_DIR="$(mktemp -d "${TMPDIR:-/tmp}/sc-so09-repro-XXXXXX")"
echo "Fresh isolated OUT_DIR=$OUT_DIR"

python3 - "$OUT_DIR" <<'PY'
import sys, pathlib
from huggingface_hub import snapshot_download
out = pathlib.Path(sys.argv[1]) / "models"
snapshot_download("openai/clip-vit-base-patch32", revision="3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268", local_dir=str(out / "clip"))
snapshot_download("Qwen/Qwen3-0.6B", revision="c1899de289a04d12100db370d81485cdf75e47ca", local_dir=str(out / "qwen3-0.6b"))
PY

# Fresh isolated CLIP regeneration (fail-closed: directory must not already contain output)
test ! -e "$OUT_DIR/vision/clip_image_zca_latents.bin"
python3 experiments/EXP-0012-regenerative-computational-media/src/so06_s3_vision_extract.py \
  --out-dir "$OUT_DIR/vision" --model-id "$OUT_DIR/models/clip" --seed 6001
SO09_CLIP_BIN="$OUT_DIR/vision/clip_image_zca_latents.bin"
QWEN_DIR="$OUT_DIR/models/qwen3-0.6b"

# Verify digest (on M5 ARM64 macOS this reproduced b1c69e94... bit-exact in c4_fresh_regen_repro.json;
# across different torch/arch backends, expect statistical parity rather than bitwise equality)
python3 -c 'import hashlib,sys; h=hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest(); print("CLIP_SHA256:", h)' "$SO09_CLIP_BIN"
```

---

## 2. Exact Freeze Worktree Checkout Helper

```bash
# Use separate clean git worktrees per freeze so every binary & script matches its freeze SHA:
git worktree add --detach "$OUT_DIR/wt_a" c21f6cc90a04e7ead6e602edfe81338b4c621ecf
git worktree add --detach "$OUT_DIR/wt_b" 2190f5d62de6be8dc44d6433e3e3efe48a05d807
git worktree add --detach "$OUT_DIR/wt_c" 0341f89b9ece676bc15d28433c0cb8509e8e4e68
git worktree add --detach "$OUT_DIR/wt_d" 35d002697f362d946ca90aac141dc81ef41ba571
```

---

## 3. Epoch C (`0341f89b`, `109201..109208`) — Parser-Verified Commands

```bash
EXP_C="$OUT_DIR/wt_c/experiments/EXP-0012-regenerative-computational-media"
mkdir -p "$EXP_C/build" "$OUT_DIR/c_world" "$OUT_DIR/c_runs" "$OUT_DIR/c_live_world"
g++ -O3 -std=c++17 -Wall -Wextra -o "$EXP_C/build/so09_c1_autonomous_hfc" "$EXP_C/src/so09_c1_autonomous_hfc.cpp"
g++ -O3 -std=c++17 -Wall -Wextra -o "$EXP_C/build/so09_c2_lifelong_v2"    "$EXP_C/src/so09_c2_lifelong_v2.cpp"
g++ -O3 -std=c++17 -Wall -Wextra -o "$EXP_C/build/so09_c3_stream_server"  "$EXP_C/src/so09_c3_stream_server.cpp"

# Common Epoch C sealed world (109201..109208)
python3 "$EXP_C/src/so09_common_world.py" --clip-bin "$SO09_CLIP_BIN" \
  --roots 109201,109202,109203,109204,109205,109206,109207,109208 \
  --out-world-dir "$OUT_DIR/c_world"

# Track C1: AutonomousHFC + equal-opportunity 4-distractor replay baselines
"$EXP_C/build/so09_c1_autonomous_hfc" --world "$OUT_DIR/c_world/common_world_v1.json" \
  --theta "$EXP_C/configs/so09_frozen/hfc_evolved_theta.json" --mode all \
  --commit-sha 0341f89b9ece676bc15d28433c0cb8509e8e4e68 \
  --out "$OUT_DIR/c_runs/c1_autonomous_hfc_epoch_c.json"
python3 "$EXP_C/src/so09_c1_replay_baselines.py" \
  --world "$OUT_DIR/c_world/common_world_v1.json" \
  --out "$OUT_DIR/c_runs/c1_replay_baselines_epoch_c.json"

# Track C2: Run all 3 regimes separately (--ablation), dump stream JSON for baselines, aggregate into hfc_regimes
mkdir -p "$OUT_DIR/c2_arms"
"$EXP_C/build/so09_c2_lifelong_v2" --mode lifelong --ablation dynamic_smart_64 \
  --world-json "$OUT_DIR/c_world/common_world_v1.json" --clip-bin "$SO09_CLIP_BIN" \
  --theta-json "$EXP_C/configs/so09_frozen/hfc_evolved_theta.json" \
  --dump-stream-json "$OUT_DIR/c2_stream.json" \
  --commit-sha 0341f89b9ece676bc15d28433c0cb8509e8e4e68 \
  --out-json "$OUT_DIR/c2_arms/dynamic_smart_64.json"
for arm in fifo_ring_64 dynamic_grow_256; do
  "$EXP_C/build/so09_c2_lifelong_v2" --mode lifelong --ablation "$arm" \
    --world-json "$OUT_DIR/c_world/common_world_v1.json" --clip-bin "$SO09_CLIP_BIN" \
    --theta-json "$EXP_C/configs/so09_frozen/hfc_evolved_theta.json" \
    --commit-sha 0341f89b9ece676bc15d28433c0cb8509e8e4e68 \
    --out-json "$OUT_DIR/c2_arms/${arm}.json"
done
python3 - "$OUT_DIR/c2_arms" "$OUT_DIR/c_runs/c2_lifelong_epoch_c.json" <<'PY'
import json, pathlib, sys
d = pathlib.Path(sys.argv[1])
smart = json.loads((d / "dynamic_smart_64.json").read_text())
merged = {k: v for k, v in smart.items() if k not in ("ablation", "mean", "per_root")}
merged["hfc_regimes"] = {arm.upper(): json.loads((d / f"{arm}.json").read_text()) for arm in ("dynamic_smart_64", "fifo_ring_64", "dynamic_grow_256")}
pathlib.Path(sys.argv[2]).write_text(json.dumps(merged, indent=2) + "\n")
PY

# Track C2 Baselines (uses exact dumped 12-session stream; no --clip-bin/--commit-sha flags)
python3 "$EXP_C/src/so09_c2_lifelong_baselines.py" \
  --world-json "$OUT_DIR/c_world/common_world_v1.json" \
  --stream-json "$OUT_DIR/c2_stream.json" \
  --c2-bin "$EXP_C/build/so09_c2_lifelong_v2" \
  --out-json "$OUT_DIR/c_runs/c2_lifelong_baselines_epoch_c.json"

# Track C2 Exact-Multiset Education (uses --out, not --out-json; run inside wt_c for git commit_sha)
(cd "$OUT_DIR/wt_c" && python3 "$EXP_C/src/so09_c2_education_v2.py" \
  --continuum-bin "$EXP_C/build/so09_c2_lifelong_v2" \
  --world-json "$OUT_DIR/c_world/common_world_v1.json" \
  --theta-json "$EXP_C/configs/so09_frozen/hfc_evolved_theta.json" \
  --curriculum-json "$EXP_C/configs/datasets/so09_llm_curriculum_episodes.json" \
  --n-edu-steps 160 --ckpt-dir "$OUT_DIR/c2_edu_ckpts" \
  --out "$OUT_DIR/c_runs/c2_education_epoch_c.json")

# Track C3 Every-Tick Stream Speech (no --commit-sha flag; run inside wt_c; unique --ckpt-out/--discovery-trace-out outside repo)
python3 "$EXP_C/src/so09_common_world.py" --clip-bin "$SO09_CLIP_BIN" --semantic-grounded \
  --roots 109201,109202,109203,109204,109205,109206,109207,109208 --out-world-dir "$OUT_DIR/c_live_world"
(cd "$OUT_DIR/wt_c" && python3 "$EXP_C/src/so09_c3_true_event_live.py" \
  --continuum-bin "$EXP_C/build/so09_c3_stream_server" \
  --world-json "$OUT_DIR/c_live_world/common_world_v1.json" \
  --theta-json "$EXP_C/configs/so09_frozen/hfc_evolved_theta.json" \
  --train-roots 109201,109202,109203,109204 --test-roots 109205,109206,109207,109208 \
  --model-id "$QWEN_DIR" --refractory-ticks 8 \
  --ckpt-out "$OUT_DIR/c3_ckpt.pt" --discovery-trace-out "$OUT_DIR/c3_trace.json" \
  --out "$OUT_DIR/c_runs/c3_event_live_epoch_c.json")

python3 "$EXP_C/src/so09_analyze.py" --epoch epoch_c \
  --freeze-sha 0341f89b9ece676bc15d28433c0cb8509e8e4e68 --run-dir "$OUT_DIR/c_runs"
```

---

## 4. Epoch D (`35d00269`, `109301..109308`) — Parser-Verified Commands

```bash
EXP_D="$OUT_DIR/wt_d/experiments/EXP-0012-regenerative-computational-media"
mkdir -p "$EXP_D/build" "$OUT_DIR/d_world" "$OUT_DIR/d_runs" "$OUT_DIR/d_live_world"
g++ -O3 -std=c++17 -Wall -Wextra -o "$EXP_D/build/so09_d1_integrated_world" "$EXP_D/src/so09_d1_integrated_world.cpp"
g++ -O3 -std=c++17 -Wall -Wextra -o "$EXP_D/build/so09_c1_autonomous_hfc"   "$EXP_D/src/so09_c1_autonomous_hfc.cpp"
g++ -O3 -std=c++17 -Wall -Wextra -o "$EXP_D/build/so09_c3_stream_server"    "$EXP_D/src/so09_c3_stream_server.cpp"

python3 "$EXP_D/src/so09_common_world.py" --clip-bin "$SO09_CLIP_BIN" \
  --roots 109301,109302,109303,109304,109305,109306,109307,109308 --out-world-dir "$OUT_DIR/d_world"

"$EXP_D/build/so09_d1_integrated_world" --world "$OUT_DIR/d_world/common_world_v1.json" \
  --theta "$EXP_D/configs/so09_frozen/hfc_evolved_theta.json" --mode run \
  --commit-sha 35d002697f362d946ca90aac141dc81ef41ba571 \
  --out "$OUT_DIR/d_runs/d1_integrated_epoch_d.json"

python3 "$EXP_D/src/so09_d2_predictive_coding.py" \
  --world-json "$OUT_DIR/d_world/common_world_v1.json" \
  --hfc-bin "$EXP_D/build/so09_c1_autonomous_hfc" \
  --ckpt-out "$OUT_DIR/d2_pcfield.pt" \
  --commit-sha 35d002697f362d946ca90aac141dc81ef41ba571 \
  --device cpu --out-json "$OUT_DIR/d_runs/d2_pcfield_epoch_d.json"

python3 "$EXP_D/src/so09_common_world.py" --clip-bin "$SO09_CLIP_BIN" --semantic-grounded \
  --roots 109301,109302,109303,109304,109305,109306,109307,109308 --out-world-dir "$OUT_DIR/d_live_world"
python3 "$EXP_D/src/so09_d3_event_live_v2.py" \
  --continuum-bin "$EXP_D/build/so09_c3_stream_server" \
  --world-json "$OUT_DIR/d_live_world/common_world_v1.json" \
  --theta-json "$EXP_D/configs/so09_frozen/hfc_evolved_theta.json" \
  --train-roots 109301,109302,109303,109304 --test-roots 109305,109306,109307,109308 \
  --model-id "$QWEN_DIR" --refractory-ticks 8 \
  --commit-sha 35d002697f362d946ca90aac141dc81ef41ba571 \
  --ckpt-out "$OUT_DIR/d3_ckpt.pt" --discovery-trace-out "$OUT_DIR/d3_trace.json" \
  --out "$OUT_DIR/d_runs/d3_event_live_v2_epoch_d.json"

python3 "$EXP_D/src/so09_analyze.py" --epoch epoch_d \
  --freeze-sha 35d002697f362d946ca90aac141dc81ef41ba571 --run-dir "$OUT_DIR/d_runs"
```

---

## 5. Epochs A & B (`c21f6cc9`, `2190f5d6`) — Discovery Search & Full Matrix Summary

- **Discovery Evolution (`so09_evo_driver.py`):**
  - `HFC`: `python3 "$EXP_A/src/so09_evo_driver.py" --substrate hfc --bin-path "$EXP_A/build/so09_hopfield_fastweight" --world-json "$OUT_DIR/disc_world/common_world_v1.json" --pop-size 16 --gens 50 --threads 8 --seed 19501 --out-theta "$OUT_DIR/hfc_theta.json" --trace-out "$OUT_DIR/hfc_trace.json"`
  - `DMF`: `python3 "$EXP_A/src/so09_evo_driver.py" --substrate dmf --bin-path "$EXP_A/build/so09_delta_mod_field" --world-json "$OUT_DIR/disc_world/common_world_v1.json" --pop-size 12 --gens 18 --threads 8 --seed 19501 --out-theta "$OUT_DIR/dmf_theta.json" --trace-out "$OUT_DIR/dmf_trace.json"`
- **`MetaPlasticMLP` (`so09_meta_plastic_mlp.py`):** `--mode train --arch {v1_scratch,v2_residual,v2_no_mlp,v3_context_replay,v3_no_mlp,v3_no_replay} --device cuda|cpu --steps 200 --ckpt-out "$OUT_DIR/meta.pt" --trace-out "$OUT_DIR/meta_trace.json"`, then `--mode eval --ckpt-in "$OUT_DIR/meta.pt" --world-json ... --out-json ...`. *(Note: trained `.pt` checkpoints are retained locally outside Git; training recipe + SHA-256 hashes are committed.)*
- **Multimodal (`so09_multimodal_world.py` & `so09_multimodal_hfc`):** `python3 "$EXP_A/src/so09_multimodal_world.py" --cache-dir "$SO09_MM_DIR" --roots 109001..109008 --out-json "$OUT_DIR/mm_world.json" --eval-baselines "$OUT_DIR/mm_baselines.json"` and `"$EXP_A/build/so09_multimodal_hfc" --world-json "$OUT_DIR/mm_world.json" --ablation <arm> --out-json ...` (no `--mode` flag). **Cache-Dependency Disclosure:** `audio_mean_zca.bin` & `text_clip_zca.bin` require regenerating the SO-06/SO-07 multimodal chain (`so06_s3_extract.py` + `so07_multimodal_extract.py`, see `configs/datasets/README.md`) if local `SO07/multimodal_cache` is absent.
- **Epoch B `LifelongHFC` (`so09_lifelong_hfc`):** `--mode eval --ablation <arm> --world-json ... --out-json ...` (compiled constants; no `--theta-json` flag). **Epoch A/B Education (`so09_real_education.py`):** `--continuum-bin ... --world-json ... --theta-json ... --curriculum-json ... --hard-lifelong --n-edu-steps 160 --out ...`.

---

## 6. Analyzer Limitations & Verification Status Table

- **Auditor Scope (`so09_analyze.py`):** Verifies JSON schema, exact root sets, zero contamination, `used_clip`, `clip_bin_sha256` / `world_json_sha256` consistency, `is_finite_all`, `idle_sw_calls==0`, and caller-supplied `--freeze-sha` prefix match. It is a **schema/provenance consistency check**, NOT cryptographic proof of execution or automated hypothesis-floor certification.
- **Verification Status:**

| Path | Status | Verification Scope / Artifact |
|---|---|---|
| Fresh isolated CLIP regeneration (`so06_s3_vision_extract.py --seed 6001`) + `HFC` | **ACTUALLY REPRODUCED (BIT-EXACT)** | `c4_fresh_regen_repro.json`: regenerated `b1c69e94...` bit-exact with zero cache reuse; `HFC` `2hop_1step=+0.0950` vs `no_idle -0.0202`. |
| Clean `git archive 0341f89b` C1/C2 build & resume on x86_64 Linux (`lenobox_cpu`) | **ACTUALLY REPRODUCED** | `0` build warnings, C2 separate-process `resume_max_abs_diff=0.0` & `resume_20tick_traj_max_diff=0.0`, C1 selected scalars match. |
| Fresh worktree (`0341f89b`, `35d00269`) corrected C2/C3/D3 CLI & smoke verification | **SMOKE-VERIFIED** | `configs/so09_discovery/so09_repro_smoke_verify.json`: tested `c2_lifelong_v2 --ablation` + `--dump-stream-json`, `c2_lifelong_baselines.py --stream-json`, `c2_education_v2.py --out`, `c3`/`d3` parser & model-id paths, `so09_analyze.py`. |
| Full sealed `n=8` reruns of Epochs A–D from scratch in fresh worktrees | **UNVERIFIED (NOT RE-RUN)** | Original sealed runs executed at each prospective freeze; not re-executed in closeout. |
| Private `.pt` checkpoints (`meta_plastic_*.pt`, `c3`/`d3` adapters) | **NOT DISTRIBUTED IN GIT** | Reproducible training recipes & SHA-256 digests committed; binary `.pt` weights stay outside Git. |
