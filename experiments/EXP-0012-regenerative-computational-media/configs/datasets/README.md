# EXP-0012 SO-08 Dataset & Derived-Feature Provenance Index (`configs/datasets/`)

- **Contract:** [EXPERIMENTATION.md § Dataset and derived-feature reproduction contract](../../../../EXPERIMENTATION.md#dataset-and-derived-feature-reproduction-contract-2026-12-07)
- **Date:** `2026-12-07` (SO-08 final closeout provenance recovery; **0 frozen raw artifacts modified**)
- **Runtime Environment (Verified on M5 Pro host):** `Python 3.11.6`, `numpy 2.4.4`, `torch 2.11.0`, `transformers 5.22.1` (remote Linux nodes Lenobox/Gamian used `~/sc_so08_venv` with `numpy 2.5.5` for C++ driver scripts).

## Indexed Machine-Readable Dataset Recipes

| Recipe ID | File | Scope & Upstream Chain | Primary Retained Local Artifact(s) (Outside Git) |
|---|---|---|---|
| `DS-SO06-SO07-CLIP-MM` | [ds_so06_so07_clip_multimodal.yaml](ds_so06_so07_clip_multimodal.yaml) | `SO-06` CLIP/BGE extraction (`d3f8f566`) → `SO-07` multimodal cache (`2c54980a`) | `vision_clip_zca.bin` (`554,318 B`, `sha256: b1c69e94...`) + 5 sibling caches |
| `DS-SO08-E1E3-WORLDS-EDU` | [ds_so08_e1_e3_worlds_and_edu.yaml](ds_so08_e1_e3_worlds_and_edu.yaml) | E1–E3 (`ac66a397`) structured `set_ens` + CLIP `compute_cont_f1`, procedural `so08_edu_world.py`, E1–E3 offline L22 readout (`108001..108008`) | Uses `vision_clip_zca.bin` (`b1c69e94...`); procedural education (no LLM API calls) |
| `DS-SO08-E4-SENSORY-LIVE` | [ds_so08_e4_sensory_and_live.yaml](ds_so08_e4_sensory_and_live.yaml) | E4 (`e67ef356`, `108101..108108`) nonmatched `FluidField`/`HeteroRecurrent`/`baselines` worlds & live L22 checkpoints | `fluid_l22_adapter.pt` (`e4d95d5c...`), `fluid_def_l22_adapter.pt` (`d043e1a3...`), `hetero_l22_adapter.pt` (`435ea9da...`), 3 `*_train_states.jsonl` |
| `DS-SO08-E5-COMMON-LIVE` | [ds_so08_e5_common_world_and_live.yaml](ds_so08_e5_common_world_and_live.yaml) | E5 (`612a9b74`, `108201..108208`) ONE common serialized CLIP world + E5 live async audit (using E4 `live_server` world constructor) | `common_world.json` (`8,447,241 B`, `sha256: 6ab51641...`), `e5_fluid_l22_adapter.pt` (`598,387 B`, `sha256: 556af850...`) |

## Explicit Known vs Inferred vs Unavailable Accounting

- **VERIFIED (from actual local files, manifests & git):**
  - Exact SHA-256 and byte sizes of `SO06/s3_vision_cache/*`, `SO06/s3_cache/*`, `SO07/multimodal_cache/*`, `SO08/e4_ckpts/*`, `SO08/e5_sealed_world/common_world.json`, and `SO08/e5_ckpts/e5_fluid_l22_adapter.pt`.
  - Byte-for-byte identity between `SO06/s3_vision_cache/clip_image_zca_latents.bin` and `SO07/multimodal_cache/vision_clip_zca.bin` (`b1c69e9423e6d2c93b060603a7cc99f3a39c762615b4f04cb515d0c8817ab86f`, `554,318 B`).
  - Immutable HuggingFace hub commit revisions: `openai/clip-vit-base-patch32@3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`, `BAAI/bge-small-en-v1.5@5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`, `Qwen/Qwen3-0.6B@c1899de289a04d12100db370d81485cdf75e47ca`.
  - E5 `used_clip = true` and `clip_bin_sha256` verified fail-closed in all 6 common-world JSONs (`108201..108208`) and pre-launch in `so08_e5_live_audit.py`.
- **INFERRED_DEFAULT (from generator source defaults; not echoed in historical SO-06/SO-07 manifest JSONs):**
  - `so06_s3_vision_extract.py` CLI `--seed` default `6001` (not stored in `SO06/s3_vision_cache/manifest.json`).
  - `so07_multimodal_extract.py` acoustic synthesis seed/defaults (not echoed in `SO07/multimodal_cache/manifest.json`).
- **UNAVAILABLE / NOT VERIFIED (explicitly recorded, never fabricated):**
  - Exact shell invocation log and exact historical library versions (e.g., `Pillow`/`torch` build on Gamian/M5 at `2026-12-07 00:33 PST`) used during SO-06 `so06_s3_vision_extract.py` execution.
  - Runtime `used_clip` flag inside frozen E4 `FluidField` raw JSONs (`runs/so08_e4_holdout/fluid_*.json`) and E5 `live_audit` C++ `live_server` stdout (frozen `build/so08_e4_fluid_field` did not emit `used_clip`; E4 CLIP load is therefore marked `NOT VERIFIED` from raw JSON alone, while `HeteroRecurrent` emitted `clip_loaded: 1` and E5 common-world emitted `used_clip: true` + `clip_bin_sha256`).
  - Independent full rerun of upstream SO-06 CLIP extraction was NOT performed during closeout; statistical reproduction (within `cos >= 0.999` after ZCA under FP16/MPS/CUDA variance) is specified in each recipe.

## Regeneration and verification (run from repository root)

The historical vision generator accepts only `--out-dir`, `--model-id`, and `--seed`. Its recorded revision is metadata, not a pin enforced by the frozen loader. The SO07 multimodal generator accepts only `--out-dir` and reads fixed home-relative SO06 paths. The commands below are source-inspected, not clean-room tested. Historical extraction seed 6001 is inferred, not verified. Numerical similarity criteria in the recipes are proposed recovery checks, not retrospectively preregistered tolerances.

For the SO08 vision experiments, the retained SO06 image binary is byte-identical to the SO07 vision binary; regenerating BGE/audio is not necessary for that input. Use the original retained cache if available. Set up a separate environment with the recorded dependencies and use the recorded model revision; the frozen generator does not itself guarantee revision pinning. If regenerating with the inferred seed, compare the new manifest's `hf_sha` with the recorded revision and compare the output digest before claiming exact reconstruction.

```bash
set -eu
EXP=experiments/EXP-0012-regenerative-computational-media
OUT_DIR="${OUT_DIR:-$HOME/sc-reproduction/SO08}"
mkdir -p "$OUT_DIR"

# Optional: create a scientifically comparable cache if the original is unavailable.
# Historical seed and exact extraction dependencies remain unverified.
python3 "$EXP/src/so06_s3_vision_extract.py" \
  --out-dir "$OUT_DIR/vision" --model-id openai/clip-vit-base-patch32 --seed 6001
# Verify the generator's manifest records the expected model revision.
python3 -c 'import json,sys; m=json.load(open(sys.argv[1])); assert m["hf_sha"]=="3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268", m["hf_sha"]' "$OUT_DIR/vision/manifest.json"

# Use a retained original or the regenerated equivalent.
SO07_CLIP_BIN="${SO07_CLIP_BIN:-$OUT_DIR/vision/clip_image_zca_latents.bin}"

# Fail closed before claiming exact reproduction.
python3 -c 'import hashlib,sys; got=hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest(); assert got=="b1c69e9423e6d2c93b060603a7cc99f3a39c762615b4f04cb515d0c8817ab86f", f"CACHE_MISMATCH: {got}"; print("OK:",got)' "$SO07_CLIP_BIN"

python3 "$EXP/src/so08_e5_common_world.py" \
  --clip-bin "$SO07_CLIP_BIN" \
  --roots 108201,108202,108203,108204,108205,108206,108207,108208 \
  --out-world-dir "$OUT_DIR/e5_world" \
  --commit-sha 612a9b747669d67231fa10466419ee78c338f166

python3 -c 'import hashlib,sys; got=hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest(); assert got=="6ab51641830d1dad9c9f0a2548fbe5d437dd47d5689fd6c5161d926b847f7fe4", f"WORLD_MISMATCH: {got}"; print("OK:",got)' "$OUT_DIR/e5_world/common_world.json"
```

If exact digest comparison fails, do not relabel a regenerated dataset as the original. A new comparable-data evaluation can still test the scientific effect, with its own provenance. The original E5 world is retained locally, not yet publicly distributed.

For the complete SO06→SO07 multimodal chain, run the frozen vision extractor with `--out-dir "$HOME/.cache/synaptic-continuum/SO06/s3_vision_cache"`, then run `python3 "$EXP/src/so06_s3_extract.py"` (BGE and MiniLM must be cached locally; this script has no CLI output-path parameter), then `python3 "$EXP/src/so07_multimodal_extract.py" --out-dir "$OUT_DIR/so07_multimodal_cache"`. Use an isolated account/home or sandbox to avoid overwriting original evidence. The recorded BGE revision and the unavailable historical dependency/seed information are in the upstream recipe. A portable pinned full-chain wrapper and clean-room test remain future work; these instructions are not an assertion of independent exact reproduction.
