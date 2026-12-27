# Archive — Historical Material

This directory preserves superseded campaign instructions, early prototypes, and pre-revision governing document snapshots. Historical scientific reports, negative results, evidence JSONs, decision journals, and idea papers remain in their original locations (`docs/`, `v4/docs/`, `experiments/`, `ideas/`, `notes/`, `research/findings/`) to preserve provenance and relative links.

## Contents

- [`ATLAS-2026-10-22.md`](ATLAS-2026-10-22.md) — Earlier snapshot of the research atlas prior to the 2026-10-30 revision.
- [`README-2026-12-14.md`](README-2026-12-14.md) — Pinned index to pre-morphogenetic governing documents at commit `c759cce3b5aca569607ff58b09b9e0faa4a2d39c`.
- [`campaigns/2026-10-parallel/`](campaigns/2026-10-parallel/) — Superseded October 2026 parallel-research launch prompts and track assignments (`R01`–`R10`, `COMMON.md`, `LAUNCHERS.md`, `SYNTHESIS-PROMPT.md`). Completed findings remain in [`../research/findings/`](../research/findings/).
- [`prototypes/continuous-greeting/`](prototypes/continuous-greeting/) — Early single-seed PyTorch greeting toy baseline referenced by [`../experiments/E004-timed-greeting.md`](../experiments/E004-timed-greeting.md).

## Historical directories intentionally kept in place

To avoid breaking links across immutable reports and manifests, the following historical directories remain at their original paths:

- `experiments/E001..E006` and `experiments/EXP-0001..EXP-0012` — Pre-V4 experiments, reports, SO-01..SO-19 logs, and legacy implementations. `.devcadence/project.yaml` excludes `archive/**`, `build/**`, `results/**`, `runs/**`, `experiments/E00*.md`, `experiments/EXP-000*/**`, `experiments/EXP-0010-*/**`, `experiments/EXP-0011-*/**`, and legacy `runs/**`, `results/**`, `configs/**`, `src/**`, `SO*`/`so*`, `WP*`/`wp*` entries inside `experiments/EXP-0012-regenerative-computational-media/`.
- `v4/docs/INTEGRATION_BASELINE.md`, `v4/docs/S5_RUN_GUIDE.md`, `v4/docs/CAMPAIGN_01..03*` — Historical V4 bring-up and early campaign records (kept indexed in KB, marked historical).
- `notes/PI-HANDOVER-2026-12-08.md` and dated synthesis notes — Historical context (kept indexed in KB).

For active V4 state and onboarding, see [`../CURRENT_STATE.md`](../CURRENT_STATE.md) and [`../AGENTS.md`](../AGENTS.md).
