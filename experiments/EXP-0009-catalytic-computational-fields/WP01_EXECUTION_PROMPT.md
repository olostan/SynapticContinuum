# WP-01 Autonomous Execution Prompt (FUTURE — REQUIRES SEPARATE OWNER AUTHORIZATION)

> [!CAUTION]
> **DO NOT EXECUTE WITHOUT SEPARATE OWNER & PI AUTHORIZATION.** This prompt is the handoff contract for the future WP-01 implementation & execution phases after `EXP-0009 C³-F WP-01 design` (Rev 2) is approved.

---

## Phase 0 — Pre-Campaign Authorization (Implementation, Track A Gate & Staged Profiling)

*Separate from the 7.0–8.0 h Track B simulation budget.*

1. **Isolation & Discovery:** Check out `research/exp-0009-c3f` in a dedicated worktree (never touch active EXP-0008 or `main`). Verify no concurrent heavy CPU/GPU jobs, AC power, and `.venv` availability (`python3`, `mlx.core`, `numpy`, `scipy`). Log OS, CPU, `MTLDevice` limits (`maxTotalThreadsPerThreadgroup`, `threadExecutionWidth`, `maxThreadgroupMemoryLength`), `clang++ --version`, `git rev-parse HEAD`, and `git status --porcelain`. Do **not** run `xcodebuild -downloadComponent` or download models.
2. **Read Locked Design:** Read root `AGENTS.md`, `EXPERIMENTATION.md`, and all WP-01 Rev 2 docs: `SPEC.md`, `WP01_DESIGN.md`, `WP01_METAL_DESIGN.md`, `WP01_CAMPAIGN.md`, `WP01_INHERITANCE_DESIGN.md`, `DECISIONS.md`, and `configs/wp01_campaign_manifest.yaml`. Any indispensable deviation must be logged in `AMENDMENTS.md`.
3. **Implementation Layout (`experiments/EXP-0009-catalytic-computational-fields/src/` & `tests/`):**
   - `src/c3f_shared_types.h`: `alignas(16)` shared C++20/MSL structs (`SimParams`, `CellMetaF3`, `RegionMembership`, `F1Prov`) with `static_assert` on `sizeof`, `alignof`, and `offsetof`.
   - `src/rng.h`: Exact upstream `SplitMix64` (`cubff@f212e849`) + domain-separated full-width Philox-4x32-10.
   - `src/config_loader.hpp`: Parses `configs/wp01_campaign_manifest.yaml` (or compiled JSON export) dynamically — never run hardcoded defaults!
   - `src/cpu_ref.cpp`: Exact C++20 CPU reference for upstream `cubff` F1 (Fisher-Yates + `SplitMix64` + `CheckSelfRep`), 2D spatial F1, and F3 (symmetric pre-phase snapshot, direct pair commit, true diffusion, `WRITE_BLOCK4`, exact `int32_t` micro-unit resource ledger, FP32 & FP64).
   - `src/c3f_metal.mm` + `src/kernels.metal`: Runtime MSL compilation (`MTLMathModeSafe`, `MTLMathFloatingPointFunctionsPrecise`), safe byte pack/unpack, always-on `safety_flags`, bounded per-chunk 32-bit counters reduced to `uint64_t` on host, transactional atomic checkpointing (`CURRENT_MANIFEST` rename).
   - `src/c3f_main.mm`: CLI entrypoint (`--mode track_a | profile_crossover | run_root`).
   - `src/supervisor.py`: Single monotonic hard-deadline supervisor enforcing exact per-arm wall shares, normalized encounter-epoch logging, lawful full-state continuation, FIFO reserve pull on closed $\mu=0$ witnesses, and 1.0 h analysis reserve.
   - `tests/test_track_a.cpp`: Complete `A1–A7` suite (including golden upstream `cubff` pair/multi-epoch vectors, `370`-step `bff_heads`, `508`-step `bff_noheads`, `A6` open-boundary relay, exact `dR == 0` conservation, crash-between-rename checkpoint test, and `ENABLE_TELEMETRY=0/1` parity).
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

Only launch after `100%` Track A pass, clean Git commit, and backend selection logged from Stage 2 sustained profile:

```bash
caffeinate -i -s .venv/bin/python experiments/EXP-0009-catalytic-computational-fields/src/supervisor.py \
  --manifest experiments/EXP-0009-catalytic-computational-fields/configs/wp01_campaign_manifest.yaml \
  --artifact-root "${SC_ARTIFACT_ROOT:-$HOME/sc_artifacts}/EXP-0009"
```

---

## Phase 2 — Independent K2 Knowledge Inheritance Pilot (Separate Non-Concurrent Slot, ~2.5–3.5 h)

Run **only** when GPU campaign is idle (zero downloads; verifies exact local HF snapshot hashes `c1899de289a04d12100db370d81485cdf75e47ca` and `45797d2985a12c55e6473686e9ea91b95e959553` before loading):

```bash
caffeinate -i -s .venv/bin/python experiments/EXP-0009-catalytic-computational-fields/src/k2_pilot.py \
  --manifest experiments/EXP-0009-catalytic-computational-fields/configs/wp01_campaign_manifest.yaml \
  --artifact-root "${SC_ARTIFACT_ROOT:-$HOME/sc_artifacts}/EXP-0009-k2"
```

---

## Evidence & Review Contract
- Bulk checkpoints and raw artifacts live strictly outside Git (`$SC_ARTIFACT_ROOT/EXP-0009/<run-id>/`) with SHA-256 manifest.
- Commit compact evidence (`<= 1 MiB`/file, `<= 5 MiB`/run): source, tests, `runs/<run-id>/per_root_summaries.jsonl`, `preflight_profile.json`, `k2_pilot_summary.json`, updated `REPORT.md`, and appended `FINDINGS.md`.
- Report all negative, null, and right-censored outcomes honestly with exact $(N, D, E, T)$ and Clopper-Pearson bounds at the common horizon. Open PR to `main`, report **READY FOR SCIENTIFIC REVIEW**, and **never merge**.
