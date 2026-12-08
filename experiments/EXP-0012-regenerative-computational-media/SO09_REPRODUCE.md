# EXP-0012 SO-09 — Portable Reproduction Guide (`SO09_REPRODUCE.md`)

- **Campaign:** EXP-0012 SO-09 (`olostan/SynapticContinuum#62`, Reproducibility Addendum `#7507322203`, PI Closeout `#7512444406`, Final Delta `#7521258107`)
- **Base `main` SHA:** `21e1aaa0d5e4ee5e9b9f6308ea0a91adc8e67e4a` (plus PR `#64` `a46b9c0d`)
- **Immutable Prospective Freeze Checkpoints (ALWAYS execute exact reproduction inside the actual freeze worktree, never from an arbitrary working tree):**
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

`so06_s3_vision_extract.py` has no `--revision` flag, and `so09_c3_true_event_live.py` / `so09_d3_event_live_v2.py` load with `local_files_only=True`. Download pinned snapshots into a fresh `mktemp -d` directory and pass them via `--model-id`:

```bash
set -euo pipefail
OUT_DIR="$(mktemp -d "${TMPDIR:-/tmp}/sc-so09-repro-XXXXXX")"
EXACT_MODE="${EXACT_MODE:-1}"  # Set EXACT_MODE=0 for statistical cross-arch/backend parity mode
echo "Fresh isolated OUT_DIR=$OUT_DIR (EXACT_MODE=$EXACT_MODE)"

python3 - "$OUT_DIR" <<'PY'
import sys, pathlib
from huggingface_hub import snapshot_download
out = pathlib.Path(sys.argv[1]) / "models"
snapshot_download("openai/clip-vit-base-patch32", revision="3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268", local_dir=str(out / "clip"))
snapshot_download("Qwen/Qwen3-0.6B", revision="c1899de289a04d12100db370d81485cdf75e47ca", local_dir=str(out / "qwen3-0.6b"))
PY

# Fresh isolated CLIP regeneration (fail-closed: output must not pre-exist)
test ! -e "$OUT_DIR/vision/clip_image_zca_latents.bin"
python3 experiments/EXP-0012-regenerative-computational-media/src/so06_s3_vision_extract.py \
  --out-dir "$OUT_DIR/vision" --model-id "$OUT_DIR/models/clip" --seed 6001
SO09_CLIP_BIN="$OUT_DIR/vision/clip_image_zca_latents.bin"
QWEN_DIR="$OUT_DIR/models/qwen3-0.6b"

# Exact mode fails closed on unexpected CLIP digest; statistical mode records digest without failing
python3 - "$SO09_CLIP_BIN" "$EXACT_MODE" <<'PY'
import hashlib, sys
expected = "b1c69e9423e6d2c93b060603a7cc99f3a39c762615b4f04cb515d0c8817ab86f"
got = hashlib.sha256(open(sys.argv[1], "rb").read()).hexdigest()
print("CLIP_SHA256:", got)
if sys.argv[2] == "1":
    assert got == expected, f"EXACT_CLIP_MISMATCH: got {got} != {expected}"
PY
```

> **Portable World JSON Digest Note:** `src/so09_common_world.py` (L449) serializes the absolute `"clip_bin_path": args.clip_bin` inside `common_world_v1.json`. Consequently, a portable regenerated `common_world_v1.json` in a different `$OUT_DIR` will have a different whole-file SHA-256 than the retained local artifact solely due to the path string, even when every numerical array is identical. For portable parity, compare canonical data contents (`clip_bin_sha256`, `roots`, `worlds`) excluding `clip_bin_path`.

---

## 2. Exact Freeze Worktree Checkouts

```bash
git worktree add --detach "$OUT_DIR/wt_c" 0341f89b9ece676bc15d28433c0cb8509e8e4e68
git worktree add --detach "$OUT_DIR/wt_d" 35d002697f362d946ca90aac141dc81ef41ba571
```

---

## 3. Epoch C (`0341f89b`, `109201..109208`) — Freeze-Worktree Commands

All Epoch C commands run inside a `(cd "$OUT_DIR/wt_c" && ...)` subshell so `git rev-parse HEAD` / `--short HEAD` (called by `so09_c1_replay_baselines.py`, `so09_c2_lifelong_baselines.py`, `so09_c2_education_v2.py`, `so09_c3_true_event_live.py`) and relative paths resolve against `0341f89b`.

> **Historical Invocation Provenance Note (C3 Live World):** `configs/datasets/ds_so09_epoch_c_live_grounded.yaml`'s `exact_invocation` field omitted `--semantic-grounded` and `--train-roots` because `emit_dataset_yaml()` formatted a fixed template string without echoing those flags. Passing `--semantic-grounded --train-roots 109201,109202,109203,109204` below matches the actual `109201..109204 -> 109205..109208` split evaluated in `runs/so09_epoch_c_holdout/c3_event_live_epoch_c.json` (whereas omitting `--train-roots` would default to `19501..19504` and treat all Epoch C roots as test).

```bash
(
  cd "$OUT_DIR/wt_c"
  EXP="experiments/EXP-0012-regenerative-computational-media"
  mkdir -p "$EXP/build" "$OUT_DIR/c_world" "$OUT_DIR/c_runs" "$OUT_DIR/c_live_world" "$OUT_DIR/c2_arms"
  g++ -O3 -std=c++17 -Wall -Wextra -o "$EXP/build/so09_c1_autonomous_hfc" "$EXP/src/so09_c1_autonomous_hfc.cpp"
  g++ -O3 -std=c++17 -Wall -Wextra -o "$EXP/build/so09_c2_lifelong_v2"    "$EXP/src/so09_c2_lifelong_v2.cpp"
  g++ -O3 -std=c++17 -Wall -Wextra -o "$EXP/build/so09_c3_stream_server"  "$EXP/src/so09_c3_stream_server.cpp"

  # 1. Common Epoch C sealed world (109201..109208)
  python3 "$EXP/src/so09_common_world.py" --clip-bin "$SO09_CLIP_BIN" \
    --roots 109201,109202,109203,109204,109205,109206,109207,109208 \
    --out-world-dir "$OUT_DIR/c_world"

  # 2. Track C1: AutonomousHFC + equal-opportunity 4-distractor replay baselines
  "$EXP/build/so09_c1_autonomous_hfc" --world "$OUT_DIR/c_world/common_world_v1.json" \
    --theta "$EXP/configs/so09_frozen/hfc_evolved_theta.json" --mode all \
    --commit-sha 0341f89b9ece676bc15d28433c0cb8509e8e4e68 \
    --out "$OUT_DIR/c_runs/c1_autonomous_hfc_epoch_c.json"
  python3 "$EXP/src/so09_c1_replay_baselines.py" \
    --world "$OUT_DIR/c_world/common_world_v1.json" \
    --out "$OUT_DIR/c_runs/c1_replay_baselines_epoch_c.json"

  # 3. Track C2: All 3 regimes (--ablation) + dumped 12-session stream + validated top-level aggregation
  "$EXP/build/so09_c2_lifelong_v2" --mode lifelong --ablation dynamic_smart_64 \
    --world-json "$OUT_DIR/c_world/common_world_v1.json" --clip-bin "$SO09_CLIP_BIN" \
    --theta-json "$EXP/configs/so09_frozen/hfc_evolved_theta.json" \
    --dump-stream-json "$OUT_DIR/c2_stream.json" \
    --commit-sha 0341f89b9ece676bc15d28433c0cb8509e8e4e68 \
    --out-json "$OUT_DIR/c2_arms/dynamic_smart_64.json"
  for arm in fifo_ring_64 dynamic_grow_256; do
    "$EXP/build/so09_c2_lifelong_v2" --mode lifelong --ablation "$arm" \
      --world-json "$OUT_DIR/c_world/common_world_v1.json" --clip-bin "$SO09_CLIP_BIN" \
      --theta-json "$EXP/configs/so09_frozen/hfc_evolved_theta.json" \
      --commit-sha 0341f89b9ece676bc15d28433c0cb8509e8e4e68 \
      --out-json "$OUT_DIR/c2_arms/${arm}.json"
  done
  python3 - "$OUT_DIR/c2_arms" "$OUT_DIR/c_runs/c2_lifelong_epoch_c.json" <<'PY'
import json, pathlib, sys
d = pathlib.Path(sys.argv[1])
arms = {a: json.loads((d / f"{a}.json").read_text()) for a in ("dynamic_smart_64", "fifo_ring_64", "dynamic_grow_256")}
ref = arms["dynamic_smart_64"]
for name, obj in arms.items():
    for k in ("commit_sha", "used_clip", "clip_bin_sha256", "world_json_sha256", "roots"):
        assert obj[k] == ref[k], f"{name} mismatch on {k}"
    assert obj["is_finite_all"] is True and obj["idle_sw_calls"] == 0, f"{name} telemetry fail"
    assert obj["separate_os_process_verified"] is True, f"{name} resume child fail"
    assert obj["resume_max_abs_diff"] == 0.0 and obj["resume_20tick_traj_max_diff"] == 0.0, f"{name} resume diff"
merged = {
    "schema": "so09_c2_lifelong_epoch_c_v2",
    "commit_sha": ref["commit_sha"],
    "used_clip": ref["used_clip"],
    "clip_bin_sha256": ref["clip_bin_sha256"],
    "world_json_sha256": ref["world_json_sha256"],
    "roots": ref["roots"],
    "is_finite_all": all(o["is_finite_all"] for o in arms.values()),
    "idle_sw_calls": sum(o["idle_sw_calls"] for o in arms.values()),
    "separate_os_process_verified": all(o["separate_os_process_verified"] for o in arms.values()),
    "resume_max_abs_diff": max(o["resume_max_abs_diff"] for o in arms.values()),
    "resume_20tick_traj_max_diff": max(o["resume_20tick_traj_max_diff"] for o in arms.values()),
    "hfc_regimes": {a.upper(): {"mean": o["mean"], "per_root": o["per_root"]} for a, o in arms.items()},
}
pathlib.Path(sys.argv[2]).write_text(json.dumps(merged, indent=2) + "\n")
PY

  # 4. Track C2 Baselines & Exact-Multiset Education
  python3 "$EXP/src/so09_c2_lifelong_baselines.py" \
    --world-json "$OUT_DIR/c_world/common_world_v1.json" \
    --stream-json "$OUT_DIR/c2_stream.json" \
    --c2-bin "$EXP/build/so09_c2_lifelong_v2" \
    --out-json "$OUT_DIR/c_runs/c2_lifelong_baselines_epoch_c.json"
  python3 "$EXP/src/so09_c2_education_v2.py" \
    --continuum-bin "$EXP/build/so09_c2_lifelong_v2" \
    --world-json "$OUT_DIR/c_world/common_world_v1.json" \
    --theta-json "$EXP/configs/so09_frozen/hfc_evolved_theta.json" \
    --curriculum-json "$EXP/configs/datasets/so09_llm_curriculum_episodes.json" \
    --n-edu-steps 160 --ckpt-dir "$OUT_DIR/c2_edu_ckpts" \
    --out "$OUT_DIR/c_runs/c2_education_epoch_c.json"

  # 5. Track C3 Every-Tick Stream Speech (explicit --semantic-grounded --train-roots; unique --ckpt-out/--discovery-trace-out)
  python3 "$EXP/src/so09_common_world.py" --clip-bin "$SO09_CLIP_BIN" \
    --semantic-grounded --train-roots 109201,109202,109203,109204 \
    --roots 109201,109202,109203,109204,109205,109206,109207,109208 \
    --out-world-dir "$OUT_DIR/c_live_world"
  python3 "$EXP/src/so09_c3_true_event_live.py" \
    --continuum-bin "$EXP/build/so09_c3_stream_server" \
    --world-json "$OUT_DIR/c_live_world/common_world_v1.json" \
    --theta-json "$EXP/configs/so09_frozen/hfc_evolved_theta.json" \
    --train-roots 109201,109202,109203,109204 --test-roots 109205,109206,109207,109208 \
    --model-id "$QWEN_DIR" --refractory-ticks 8 \
    --ckpt-out "$OUT_DIR/c3_ckpt.pt" --discovery-trace-out "$OUT_DIR/c3_trace.json" \
    --out "$OUT_DIR/c_runs/c3_event_live_epoch_c.json"
)

# Expected 6 Epoch C files: c1_autonomous_hfc_epoch_c.json, c1_replay_baselines_epoch_c.json,
# c2_lifelong_epoch_c.json, c2_lifelong_baselines_epoch_c.json, c2_education_epoch_c.json, c3_event_live_epoch_c.json.
# Note: use the closeout analyzer from HEAD (which includes full C/D schema support; disclosed separately from wt_c).
python3 experiments/EXP-0012-regenerative-computational-media/src/so09_analyze.py \
  --epoch epoch_c --freeze-sha 0341f89b9ece676bc15d28433c0cb8509e8e4e68 --run-dir "$OUT_DIR/c_runs"
```

---

## 4. Epoch D (`35d00269`, `109301..109308`) — Freeze-Worktree Commands

All Epoch D commands run inside `(cd "$OUT_DIR/wt_d" && ...)` so `so09_d2_predictive_coding.py`'s relative default theta path and `git rev-parse` resolve against `35d00269`. *(Same `emit_dataset_yaml()` provenance note applies to `ds_so09_epoch_d_live_grounded.yaml`: pass `--semantic-grounded --train-roots 109301,109302,109303,109304` explicitly.)*

```bash
(
  cd "$OUT_DIR/wt_d"
  EXP="experiments/EXP-0012-regenerative-computational-media"
  mkdir -p "$EXP/build" "$OUT_DIR/d_world" "$OUT_DIR/d_runs" "$OUT_DIR/d_live_world"
  g++ -O3 -std=c++17 -Wall -Wextra -o "$EXP/build/so09_d1_integrated_world" "$EXP/src/so09_d1_integrated_world.cpp"
  g++ -O3 -std=c++17 -Wall -Wextra -o "$EXP/build/so09_c1_autonomous_hfc"   "$EXP/src/so09_c1_autonomous_hfc.cpp"
  g++ -O3 -std=c++17 -Wall -Wextra -o "$EXP/build/so09_c3_stream_server"    "$EXP/src/so09_c3_stream_server.cpp"

  python3 "$EXP/src/so09_common_world.py" --clip-bin "$SO09_CLIP_BIN" \
    --roots 109301,109302,109303,109304,109305,109306,109307,109308 \
    --out-world-dir "$OUT_DIR/d_world"

  "$EXP/build/so09_d1_integrated_world" --world "$OUT_DIR/d_world/common_world_v1.json" \
    --theta "$EXP/configs/so09_frozen/hfc_evolved_theta.json" --mode run \
    --commit-sha 35d002697f362d946ca90aac141dc81ef41ba571 \
    --out "$OUT_DIR/d_runs/d1_integrated_epoch_d.json"

  python3 "$EXP/src/so09_d2_predictive_coding.py" \
    --world-json "$OUT_DIR/d_world/common_world_v1.json" \
    --hfc-bin "$EXP/build/so09_c1_autonomous_hfc" \
    --ckpt-out "$OUT_DIR/d2_pcfield.pt" \
    --commit-sha 35d002697f362d946ca90aac141dc81ef41ba571 \
    --device cpu --out-json "$OUT_DIR/d_runs/d2_pcfield_epoch_d.json"

  python3 "$EXP/src/so09_common_world.py" --clip-bin "$SO09_CLIP_BIN" \
    --semantic-grounded --train-roots 109301,109302,109303,109304 \
    --roots 109301,109302,109303,109304,109305,109306,109307,109308 \
    --out-world-dir "$OUT_DIR/d_live_world"
  python3 "$EXP/src/so09_d3_event_live_v2.py" \
    --continuum-bin "$EXP/build/so09_c3_stream_server" \
    --world-json "$OUT_DIR/d_live_world/common_world_v1.json" \
    --theta-json "$EXP/configs/so09_frozen/hfc_evolved_theta.json" \
    --train-roots 109301,109302,109303,109304 --test-roots 109305,109306,109307,109308 \
    --model-id "$QWEN_DIR" --refractory-ticks 8 \
    --commit-sha 35d002697f362d946ca90aac141dc81ef41ba571 \
    --ckpt-out "$OUT_DIR/d3_ckpt.pt" --discovery-trace-out "$OUT_DIR/d3_trace.json" \
    --out "$OUT_DIR/d_runs/d3_event_live_v2_epoch_d.json"
)

# Expected 3 Epoch D files: d1_integrated_epoch_d.json, d2_pcfield_epoch_d.json, d3_event_live_v2_epoch_d.json.
python3 experiments/EXP-0012-regenerative-computational-media/src/so09_analyze.py \
  --epoch epoch_d --freeze-sha 35d002697f362d946ca90aac141dc81ef41ba571 --run-dir "$OUT_DIR/d_runs"
```

---

## 5. Epochs A & B (`c21f6cc9`, `2190f5d6`) — Partial Reference Snippets (Not a Standalone End-to-End Guide)

The snippets below document exact CLI flags for retained Epoch A/B discovery and holdout components (run inside detached worktrees `wt_a` at `c21f6cc9` or `wt_b` at `2190f5d6` with `EXP="experiments/EXP-0012-regenerative-computational-media"`). They are **partial reference snippets**, not an end-to-end verified pipeline; consult `configs/so09_discovery/*` and `configs/datasets/ds_so09_*` for exact per-run parameters:

- **Discovery Evolution (`so09_evo_driver.py`, traces `configs/so09_discovery/{hfc,dmf}_evo_trace.json`):**
  - Generate discovery world first: `python3 "$EXP/src/so09_common_world.py" --clip-bin "$SO09_CLIP_BIN" --roots 19501,19502,19503,19504 --out-world-dir "$OUT_DIR/disc_world"`
  - `HFC`: `python3 "$EXP/src/so09_evo_driver.py" --substrate hfc --bin-path "$EXP/build/so09_hopfield_fastweight" --world-json "$OUT_DIR/disc_world/common_world_v1.json" --pop-size 16 --gens 50 --threads 8 --seed 19501 --out-theta "$OUT_DIR/hfc_theta.json" --trace-out "$OUT_DIR/hfc_trace.json"`
  - `DMF`: `python3 "$EXP/src/so09_evo_driver.py" --substrate dmf --bin-path "$EXP/build/so09_delta_mod_field" --world-json "$OUT_DIR/disc_world/common_world_v1.json" --pop-size 12 --gens 18 --threads 8 --seed 19501 --out-theta "$OUT_DIR/dmf_theta.json" --trace-out "$OUT_DIR/dmf_trace.json"`
- **`MetaPlasticMLP` (`so09_meta_plastic_mlp.py`, traces `meta_plastic_*_trace.json`):** `--mode train --arch {v1_scratch,v2_residual,v2_no_mlp,v3_context_replay,v3_no_mlp,v3_no_replay} --device cuda|cpu --steps 200 --ckpt-out "$OUT_DIR/meta.pt" --trace-out "$OUT_DIR/meta_trace.json"`, then `--mode eval --ckpt-in "$OUT_DIR/meta.pt" --world-json ... --out-json ...`. *(Trained `.pt` weights are retained locally outside Git.)*
- **Multimodal (`so09_multimodal_world.py` & `so09_multimodal_hfc`):** `python3 "$EXP/src/so09_multimodal_world.py" --cache-dir "$SO09_MM_DIR" --roots 109001,109002,109003,109004,109005,109006,109007,109008 --out-json "$OUT_DIR/mm_world.json" --eval-baselines "$OUT_DIR/mm_baselines.json"` and `"$EXP/build/so09_multimodal_hfc" --world-json "$OUT_DIR/mm_world.json" --ablation <arm> --out-json ...` (no `--mode` flag). **Cache-Dependency Disclosure (Untested Clean Regeneration):** `audio_mean_zca.bin` & `text_clip_zca.bin` depend on regenerating the SO-06/SO-07 multimodal cache (`so06_s3_extract.py` + `so07_multimodal_extract.py`, see `configs/datasets/README.md`).
- **Epoch B `LifelongHFC` (`so09_lifelong_hfc`) & Education (`so09_real_education.py`):** `so09_lifelong_hfc --mode eval --ablation <arm> --world-json ... --out-json ...` (compiled constants; no `--theta-json`); `so09_real_education.py --continuum-bin ... --world-json ... --theta-json ... --curriculum-json ... --hard-lifelong --n-edu-steps 160 --out ...`.

---

## 6. Analyzer Scope Limitations & Verification Status Table

- **Auditor Scope (`so09_analyze.py`):** Verifies JSON schema, exact root sets, zero contamination, `used_clip`, `clip_bin_sha256` / `world_json_sha256` consistency, `is_finite_all`, `idle_sw_calls==0`, and caller-supplied `--freeze-sha` prefix match. It is a **schema/provenance consistency check**, NOT cryptographic execution proof or automated hypothesis-floor certification.

| Path | Status | Exact Scope Verified (No Overclaiming) |
|---|---|---|
| Fresh isolated CLIP regeneration (`so06_s3_vision_extract.py --seed 6001`) + `HFC` | **ACTUALLY REPRODUCED (BIT-EXACT)** | `c4_fresh_regen_repro.json`: regenerated `b1c69e94...` bit-exact with zero cache reuse; `HFC` `2hop_1step=+0.0950` vs `no_idle -0.0202`. |
| Clean `git archive 0341f89b` C1/C2 build & resume on x86_64 Linux (`lenobox_cpu`) | **ACTUALLY REPRODUCED** | `0` build warnings, C2 separate-process `resume_max_abs_diff=0.0` & `resume_20tick_traj_max_diff=0.0`, C1 selected scalars match. |
| Fresh worktree (`0341f89b`, `35d00269`) targeted smoke (`so09_repro_smoke_verify.json`) | **PARTIAL SMOKE ONLY** | Executed **one** C2 arm (`dynamic_smart_64`) + `--dump-stream-json` + `c2_lifelong_baselines.py` + 16-step `c2_education_v2.py`, plus `--help` parser checks (`c3`/`d3`/`d2`) and local `Qwen3-0.6B` tokenizer load. **NOT** an end-to-end rerun of this full guide. |
| Full end-to-end rerun of Sections 1–5 (Epochs A–D sealed `n=8` & multimodal cache regen) | **UNVERIFIED** | Original sealed runs executed at each freeze; full guide not re-executed end-to-end in closeout. |
| Private `.pt` checkpoints (`meta_plastic_*.pt`, `c3`/`d3` adapters) | **NOT DISTRIBUTED IN GIT** | Training recipes & SHA-256 digests committed; binary `.pt` weights stay outside Git. |
