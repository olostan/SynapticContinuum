# WP-01 Autonomous Execution Prompt (FUTURE — REQUIRES SEPARATE OWNER AUTHORIZATION)

> [!CAUTION]
> **DO NOT EXECUTE WITHOUT SEPARATE OWNER & PI AUTHORIZATION.** This prompt is the handoff contract for the future WP-01 implementation & execution session after `EXP-0009 C³-F WP-01 design` is reviewed and approved.

---

## Execution Contract

You are the autonomous Senior Research Engineer executing the **approved** SynapticContinuum **EXP-0009 (C³-F) WP-01** campaign.

### 0. Pre-Flight & Isolation Rules
1. Check out the approved EXP-0009 branch in a dedicated worktree (never touch active EXP-0008 or `main`). Confirm no concurrent heavy CPU/GPU/EXP-0008 jobs are running and host is on AC power (`caffeinate -i -s`).
2. Read root `AGENTS.md`, `EXPERIMENTATION.md`, and all WP-01 design docs in `experiments/EXP-0009-catalytic-computational-fields/`: `SPEC.md`, `WP01_DESIGN.md`, `WP01_METAL_DESIGN.md`, `WP01_CAMPAIGN.md`, `WP01_INHERITANCE_DESIGN.md`, `DECISIONS.md`, and `configs/wp01_campaign_manifest.yaml`.
3. **Zero Silent Amendments:** Preserve all mathematical laws, controls, seed lists, and stop-witness rules exactly as specified. Any indispensable deviation must be logged in `AMENDMENTS.md` with timestamp, reason, and affected runs marked exploratory.
4. **Device & Toolchain Discovery:** Log OS, CPU, GPU (`MTLDevice` limits: `maxTotalThreadsPerThreadgroup`, `threadExecutionWidth`, `maxThreadgroupMemoryLength`), `clang++ --version`, `git rev-parse HEAD`, and `git status --porcelain`. Do **not** run `xcodebuild -downloadComponent` or alter OS settings; compile MSL at runtime via Objective-C++ `newLibraryWithSource:options:error:` with `MTLMathModeSafe` and `MTLMathFloatingPointFunctionsPrecise`.

### 1. Implementation Scope (`experiments/EXP-0009-catalytic-computational-fields/src/` & `tests/`)
1. `src/c3f_shared_types.h`: Shared C++20/MSL structs (`SimParams`, `CellMetaF3`, `RegionMembership`, `F1Prov`) with `static_assert` layout parity checks.
2. `src/philox.h`: Exact counter-based Philox-4x32-10 and 4-round Feistel bijection (bit-identical C++20 & MSL).
3. `src/cpu_ref.cpp`: Exact C++20 CPU reference for (a) `F1` sequential `cubff@f212e849`, (b) `F1` parallel Feistel/2D-Moore, and (c) `F3` FP32 & FP64 operator chemistry (`WRITE_BLOCK4`, `PROJ_LR`, `DIFFUSE_NBR`, exact conservation ledger).
4. `src/c3f_metal.mm` + `src/kernels.metal`: Runtime-compiled Metal backend (`MTLResourceStorageModePrivate` hot state, 50–150 ms watchdog-safe command buffer chunking, atomic `fsync`+`rename` checkpointing, sparse SIMD-reduced telemetry).
5. `src/supervisor.py`: Budget-aware quota supervisor enforcing 15% / 70% / 15% arm shares, lawful full-state checkpoint continuation, FIFO reserve-seed pull on $\mu=0$ `certified_absorbing_core`, and hard 8.0 h deadline with 0.50 h analysis reserve.
6. `tests/test_track_a.cpp`: Complete Track A suite (`A1_BFF_KNOWN_REP`, `A2_FUEL_EXHAUST`, `A3_POISON_RECOVER`, `A4_DISJOINT_WRITE_RACE`, `A5_CONSERVATION_LEDGER`, `A6_F3_SENSOR_ACTUATOR`, `A7_CHECKPOINT_MONITOR_PARITY`).

### 2. Planned Commands (Run Only After Approval)
```bash
# 1. Build C++20 + Objective-C++ Metal binary (zero fast-math)
clang++ -std=c++20 -O3 -fno-fast-math -ObjC++ \
  -framework Metal -framework Foundation \
  experiments/EXP-0009-catalytic-computational-fields/src/c3f_main.mm \
  experiments/EXP-0009-catalytic-computational-fields/src/c3f_metal.mm \
  experiments/EXP-0009-catalytic-computational-fields/src/cpu_ref.cpp \
  -o experiments/EXP-0009-catalytic-computational-fields/build/c3f_sim

# 2. Commit clean source BEFORE launching Track B (git_dirty: false)
# 3. Track A Gate (100% pass required) + <=10m Preflight Crossover Profile
./experiments/EXP-0009-catalytic-computational-fields/build/c3f_sim \
  --mode track_a --manifest experiments/EXP-0009-catalytic-computational-fields/configs/wp01_campaign_manifest.yaml
./experiments/EXP-0009-catalytic-computational-fields/build/c3f_sim \
  --mode profile_crossover --manifest experiments/EXP-0009-catalytic-computational-fields/configs/wp01_campaign_manifest.yaml

# 4. Track B Campaign (7.0h nominal / 8.0h hard cap, AC power)
caffeinate -i -s .venv/bin/python experiments/EXP-0009-catalytic-computational-fields/src/supervisor.py \
  --manifest experiments/EXP-0009-catalytic-computational-fields/configs/wp01_campaign_manifest.yaml \
  --artifact-root "${SC_ARTIFACT_ROOT:-$HOME/sc_artifacts}/EXP-0009"
```

### 3. Independent K2 Inheritance Pilot (Separate Non-Concurrent Slot, ~2.5–3.5 h)
Run **only** when the GPU campaign is idle (zero model downloads; use local HF cache `mlx-community/Qwen3.5-27B-4bit` and `Qwen/Qwen3-0.6B`):
```bash
caffeinate -i -s .venv/bin/python experiments/EXP-0009-catalytic-computational-fields/src/k2_pilot.py \
  --manifest experiments/EXP-0009-catalytic-computational-fields/configs/wp01_campaign_manifest.yaml \
  --artifact-root "${SC_ARTIFACT_ROOT:-$HOME/sc_artifacts}/EXP-0009-k2"
```

### 4. Evidence & Small-Git Policy
- Bulk checkpoints and raw dumps go strictly to `$SC_ARTIFACT_ROOT/EXP-0009/<run-id>/` (outside Git) with SHA-256 index.
- Commit to Git (`<= 1 MiB` per file, `<= 5 MiB` per run): source, tests, `runs/<run-id>/per_root_summaries.jsonl`, `runs/<run-id>/preflight_profile.json`, `runs/<run-id>/k2_pilot_summary.json`, updated `REPORT.md`, and appended `FINDINGS.md`.
- Report all negative, null, and right-censored outcomes honestly with Clopper-Pearson CIs and exact $(N, D, E, T)$.
- Open PR against `main`, report **READY FOR SCIENTIFIC REVIEW**, and **never merge**.
