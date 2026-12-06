# EXP-0012 — Local Execution Prompt & Pre-Execution Lock

**Status Gate:** `READY FOR REGENERATIVE MEDIA PRE-EXECUTION REVIEW` (`full_campaign_authorized: false`).  
Do **not** launch the 75-minute Wave 1 campaign until PI/owner approves PR #39 and flips `full_campaign_authorized: true` in `manifest.yaml`.

## Exact Reproduction Commands (Corrective Preflight)

```bash
cd experiments/EXP-0012-regenerative-computational-media
make clean && make
mkdir -p runs/wp00_preflight
./build/exp0012_scout --mode tests          --out runs/wp00_preflight/tests.json
./build/exp0012_scout --mode scale_contrast --out runs/wp00_preflight/scale_contrast.json
./build/exp0012_scout --mode profile        --out runs/wp00_preflight/profile.json
./build/exp0012_scout --mode campaign --wall_cap_sec 120 \
  --trace runs/wp00_preflight/campaign_trace.jsonl \
  --out   runs/wp00_preflight/campaign_summary.json
```

## Wave 1 Launch Command (Only After Authorization)

```bash
./build/exp0012_scout --mode campaign --full_wave1 --wall_cap_sec 4500 --rss_cap_gib 40 \
  --trace runs/wave1/campaign_trace.jsonl \
  --out   runs/wave1/campaign_summary.json
```

## Operational Checklist
1. Verify clean git tree on `experiment/exp-0012-regenerative-computational-media` and `full_campaign_authorized: true`.
2. Re-run `--mode tests` and verify `17/17 PASS (failures=0)`.
3. Enforce single heavy workload (`B=1`), hard RSS cap `<= 40 GiB`, hard wall cap `90 min` (`5400 s`).
4. Write checkpoints to `$SC_ARTIFACT_ROOT/EXP-0012/<run-id>/`; commit only compact JSON/JSONL summaries (`<= 1 MiB` per file).
