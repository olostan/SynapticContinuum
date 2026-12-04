> [!IMPORTANT]
> **2026-12-03 owner-directed development amendment:** [WP02_ACTIVITY_FIELD.md](WP02_ACTIVITY_FIELD.md) and [WP02_EXECUTION_PROMPT.md](WP02_EXECUTION_PROMPT.md) now govern the next implementation and review on PR #28. Do not launch either lengthy WP-01 or WP-02 campaign or the full K2 pilot until the new pre-execution review and explicit owner release. The Rev 3 WP-01 laws, tests and manifest below remain historical/reference contracts, not instructions to overwrite or discard. Prior conditional launch approval is superseded for this assignment.

# WP-01 Autonomous Execution Prompt (FUTURE — REQUIRES SEPARATE OWNER AUTHORIZATION)

> [!CAUTION]
> **DO NOT EXECUTE WITHOUT SEPARATE OWNER & PI AUTHORIZATION.** This prompt governs future WP-01 implementation and execution after `EXP-0009 C³-F WP-01 design` (Rev 3) is approved.

---

## Phase 0 — Pre-Campaign Authorization (Implementation, Track A Gate & Staged Profiling)

*Authorized separately from the 7.0–8.0 h Track B simulation budget.*

1. **Isolation & Discovery:** Check out `research/exp-0009-c3f` in a dedicated worktree (never touch EXP-0008 or `main`). Confirm idle CPU/GPU, AC power, and `.venv` packages. Log OS, CPU, `MTLDevice` limits, `clang++ --version`, `git rev-parse HEAD`, and `git status --porcelain`. Do **not** run `xcodebuild -downloadComponent` or download models.
2. **Read Locked Design (Rev 3):** Read root `AGENTS.md`, `EXPERIMENTATION.md`, and all WP-01 Rev 3 docs (`SPEC.md`, `WP01_DESIGN.md`, `WP01_METAL_DESIGN.md`, `WP01_CAMPAIGN.md`, `WP01_INHERITANCE_DESIGN.md`, `DECISIONS.md`, `configs/wp01_campaign_manifest.yaml`). Log any indispensable deviation in `AMENDMENTS.md`.
3. **Implementation Layout (`experiments/EXP-0009-catalytic-computational-fields/src/` & `tests/`):**
   - `src/c3f_shared_types.h`: `alignas(16)` shared structs (`F1Prov` 32 B, `CellMetaF3` 32 B, `RegionMembership` 32 B, `SimParams`) with `static_assert` on `sizeof`, `alignof`, and `offsetof`.
   - `src/rng.h`: Exact upstream `SplitMix64` + `seed_fn(x) = SplitMix64(SplitMix64(seed) ^ SplitMix64(x))` (`cubff@f212e849`) + domain-separated full-width Philox-4x32-10 keyed by `(epoch, phase, cell_or_pair_id, purpose, op_idx)`.
   - `src/config_loader.hpp`: Dynamic YAML/JSON manifest parser (never hardcoded defaults).
   - `src/cpu_ref.cpp`: Exact C++20 CPU reference for upstream `cubff` F1 (`InitPrograms(seed_fn(0))`, Fisher-Yates, `SplitMix64`, exact `CheckSelfRep` + orientation-specific causal test), 2D spatial F1 (randomized pair orientation), and F3 (sequential slot working state, intermediate `isfinite`, immediate `[-4,4]` clamp on `PROJ_LR` with `alpha=1`, gate-first `WRITE_BLOCK4`/`WRITE_SLOT`, multi-slot bounded `DIFFUSE_NBR` cap `<= 0.5`, integer `r_rem / 200` dissipation, FP32 & FP64).
   - `src/c3f_metal.mm` + `src/kernels.metal`: Runtime MSL (`MTLMathModeSafe`, `MTLMathFloatingPointFunctionsPrecise`), safe byte pack/unpack, always-on `safety_flags` & resource counters, double-buffered in-flight telemetry sized for `bracket_scans <= 128 * ops`, transactional `CURRENT_MANIFEST` checkpointing.
   - `src/c3f_main.mm` + `src/supervisor.py` + `tests/test_track_a.cpp`: Complete `A1–A7` suite (including independently sourced `cubff@f212e849` golden vectors, `370`/`508` forward + `626`/`228` reverse fixtures, `A5b` 16-slot diffusion contraction, `A1_F3_REP` 2-gen daughter from `a=0`, `A6` open-boundary relay, crash-between-rename test).
4. **Build, Commit Clean Source (`git_dirty: false`), Run Track A & Staged Profile:**
   ```bash
   clang++ -std=c++20 -O3 -fno-fast-math -ObjC++ \
     -framework Metal -framework Foundation \
     experiments/EXP-0009-catalytic-computational-fields/src/c3f_main.mm \
     experiments/EXP-0009-catalytic-computational-fields/src/c3f_metal.mm \
     experiments/EXP-0009-catalytic-computational-fields/src/cpu_ref.cpp \
     -o experiments/EXP-0009-catalytic-computational-fields/build/c3f_sim

   ./experiments/EXP-0009-catalytic-computational-fields/build/c3f_sim \
     --mode track_a --config experiments/EXP-0009-catalytic-computational-fields/configs/wp01_campaign_manifest.yaml

   ./experiments/EXP-0009-catalytic-computational-fields/build/c3f_sim \
     --mode profile_crossover --config experiments/EXP-0009-catalytic-computational-fields/configs/wp01_campaign_manifest.yaml
   ```

---

## Phase 1 — Track B Campaign (7.0 h Nominal / 8.0 h Monotonic Hard Cap, AC Power)

Launch only after `100%` Track A pass, clean Git commit, and locked backend/horizon manifest from Stage 2 sustained profile:

```bash
caffeinate -i -s .venv/bin/python experiments/EXP-0009-catalytic-computational-fields/src/supervisor.py \
  --manifest experiments/EXP-0009-catalytic-computational-fields/configs/wp01_campaign_manifest.yaml \
  --artifact-root "${SC_ARTIFACT_ROOT:-$HOME/sc_artifacts}/EXP-0009"
```

---

## Independent Owner-Authorized Slot — K2 Distillation Pilot (`2.5–3.5 h`, Non-Concurrent)

May execute **before or after** Track B in a separate owner-authorized non-concurrent slot (zero downloads; validates cached snapshot hashes `c1899de289a04d12100db370d81485cdf75e47ca` and `45797d2985a12c55e6473686e9ea91b95e959553` first, running `0.6B` smoke before `27B-4bit`):

```bash
caffeinate -i -s .venv/bin/python experiments/EXP-0009-catalytic-computational-fields/src/k2_pilot.py \
  --manifest experiments/EXP-0009-catalytic-computational-fields/configs/wp01_campaign_manifest.yaml \
  --artifact-root "${SC_ARTIFACT_ROOT:-$HOME/sc_artifacts}/EXP-0009-k2"
```

---

## Evidence & Review Contract
- Bulk checkpoints/dumps strictly in `$SC_ARTIFACT_ROOT/EXP-0009/<run-id>/` (outside Git) with SHA-256 manifest.
- Commit compact evidence (`<= 1 MiB`/file, `<= 5 MiB`/run): source, tests, `per_root_summaries.jsonl`, `preflight_profile.json`, `k2_pilot_summary.json`, updated `REPORT.md`, appended `FINDINGS.md`. Open PR to `main`, report **READY FOR SCIENTIFIC REVIEW**, and **never merge**.
