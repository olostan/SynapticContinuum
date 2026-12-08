# EXP-0012 SO-08 Dataset & Derived-Feature Provenance Index (`configs/datasets/`)

- **Contract:** [EXPERIMENTATION.md § Dataset and derived-feature reproduction contract](../../../EXPERIMENTATION.md#dataset-and-derived-feature-reproduction-contract-2026-12-07)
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

## Portable Fail-Closed Regeneration & Verification Commands

```bash
# 1. Verify existing upstream CLIP cache identity (fail-closed)
python3 -c '
import hashlib, sys
p = sys.argv[1]
got = hashlib.sha256(open(p, "rb").read()).hexdigest()
exp = "b1c69e9423e6d2c93b060603a7cc99f3a39c762615b4f04cb515d0c8817ab86f"
assert got == exp, f"CACHE_MISMATCH: {got} != {exp}"
print("OK:", got)
' "${SO07_CLIP_BIN:-$HOME/.cache/synaptic-continuum/SO07/multimodal_cache/vision_clip_zca.bin}"

# 2. Regenerate a scientifically comparable upstream SO-06 -> SO-07 cache (if cache absent)
python3 experiments/EXP-0012-regenerative-computational-media/src/so06_s3_vision_extract.py \
  --out-dir "$OUT_DIR/so06_s3_vision_cache" --model-id openai/clip-vit-base-patch32 --seed 6001
python3 experiments/EXP-0012-regenerative-computational-media/src/so07_multimodal_extract.py \
  --so06-vision-dir "$OUT_DIR/so06_s3_vision_cache" --so06-text-dir "$OUT_DIR/so06_s3_cache" \
  --out-dir "$OUT_DIR/so07_multimodal_cache"

# 3. Regenerate exact E5 common serialized world (108201..108208) from verified CLIP cache
python3 experiments/EXP-0012-regenerative-computational-media/src/so08_e5_common_world.py \
  --clip-bin "${SO07_CLIP_BIN}" \
  --roots 108201,108202,108203,108204,108205,108206,108207,108208 \
  --out-world-dir "$OUT_DIR/e5_world" \
  --commit-sha 612a9b747669d67231fa10466419ee78c338f166
```
