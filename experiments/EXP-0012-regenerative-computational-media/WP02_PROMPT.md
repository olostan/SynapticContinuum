# EXP-0012 WP02 — Local Execution Prompt & Design Review Gate

**Status Gate:** `READY FOR CONTROLLED ORGANIZATION DESIGN REVIEW` (`full_wp02_campaign_authorized: false`).  
Do **not** launch the 45-minute WP02 adaptive campaign until PI/owner approves this design PR and flips `full_wp02_campaign_authorized: true` in `wp02_manifest.yaml`.

## Exact Reproduction Command (WP02 Preflight)

```bash
cd experiments/EXP-0012-regenerative-computational-media
make clean && make
mkdir -p runs/wp02_preflight
./build/exp0012_wp02 --out runs/wp02_preflight
```

## Operational Constraints
- Single heavy workload (`B=1`), hard RSS cap `<= 40 GiB`, zero swap growth.
- Preserve all Wave 1 data untouched under `runs/wave1*`.
- Never reuse Wave 1 or WP02 discovery seeds (`2001..2005`, `40201..40202`) in held-out evaluation (`60001+`).
