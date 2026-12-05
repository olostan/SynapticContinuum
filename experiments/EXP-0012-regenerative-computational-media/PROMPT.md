# EXP-0012 — Local Execution Prompt & Operational Lock

**Status Gate:** `READY FOR REGENERATIVE MEDIA DESIGN REVIEW` (`full_campaign_authorized: false`).  
Do **not** launch the full Wave 1 adaptive campaign until PI/owner approves this design PR and flips `full_campaign_authorized: true` in `manifest.yaml`.

## Exact Reproduction Commands (WP00 Scout)

```bash
cd experiments/EXP-0012-regenerative-computational-media
make clean && make
mkdir -p runs/wp00_scout
./build/exp0012_scout --mode tests       --out runs/wp00_scout/tests.json
./build/exp0012_scout --mode smoke       --out runs/wp00_scout/smoke.json
./build/exp0012_scout --mode profile     --out runs/wp00_scout/profile.json
./build/exp0012_scout --mode large_smoke --out runs/wp00_scout/large_smoke.json
```

## Operational Checklist (Wave 1 Execution, Once Authorized)

1. Verify clean git tree on `experiment/exp-0012-regenerative-computational-media` and confirm `full_campaign_authorized: true` in `manifest.yaml`.
2. Re-run `./build/exp0012_scout --mode tests` and confirm `failures=0` and Metal parity `< 1e-4`.
3. Enforce single heavy workload (`B=1`), hard resident memory cap `<= 40 GiB` (zero swap), and hard wall cap `90 min` (recommended Wave 1 duration: `75 min`).
4. Write all bulky checkpoints and raw state traces outside the repository (`$SC_ARTIFACT_ROOT/EXP-0012/<run-id>/`).
5. Commit only source, configs, compact JSON/CSV summaries (`<= 1 MiB` per file), and updated `REPORT.md` / `manifest.yaml`. Never merge automatically.
