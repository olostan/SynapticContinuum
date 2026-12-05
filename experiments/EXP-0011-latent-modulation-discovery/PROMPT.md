# EXP-0011 — LMD-01 Local Execution Prompt (Locked Full Pilot — NOT YET AUTHORIZED)

**Status:** `DESIGN_REVIEW_PENDING` — Do **not** execute the full pilot until PI and Owner approve `SPEC.md` and `manifest.yaml` and flip `full_pilot_authorized: true`.

## Instructions (Once Authorized)

1. Check out the approved commit on branch `experiment/exp-0011-lmd-01-design` (or merged `main`). Verify `git status` is clean.
2. Read `EXPERIMENTATION.md`, `experiments/EXP-0011-latent-modulation-discovery/SPEC.md`, and `manifest.yaml`.
3. Verify zero downloads/deletions and exact cached model provenance (`qwen3_5_27b_4bit`, snapshot `45797d2985a12c55e6473686e9ea91b95e959553`).
4. Run deterministic unit tests (including cross-`PYTHONHASHSEED` determinism test):
   ```bash
   .venv/bin/pytest experiments/EXP-0011-latent-modulation-discovery/tests/ -v
   ```
5. Run the single coordinated full pilot (`B=1`, budget `<= 60 min` compute / `<= 90 min` wall), writing bulk portable evidence outside Git to `$SC_ARTIFACT_ROOT/EXP-0011/<run_id>/`.
6. Commit only compact JSON/audit summaries (`results/`), updated `REPORT.md`, and `manifest.yaml` per Small-Git policy (`<= 1 MiB` per file). Never merge without review.
