# Archival Preservation — Campaign 12 Experimental `V4SF v19` & Wave 7A/7B

**Status:** Immutable historical experimental diagnosis — **NOT** an accepted V4 runtime replacement.  
**Archival Git Tags:**
- `archive/c12-v4sf-v18.4` (`e581632`) — exact Campaign 12 `V4SF v18.4` branch state (`feat/v4-dev-campaign-12`).
- `archive/c12-v19-and-v5-foundations` (`6cabd94`) — exact full research branch state (`feat/v4-c12-self-renewing`), including the runnable `V4SF v19` commits (`bbb6e85`, `6678e29`) and Waves A–I.

## Why These Files Live Under `archive/c12_v19_experiment/`
During Campaign 12's closeout, the V19 diagnosis and foundational algebraic-medium exploration (Waves A–I) were separated into a reviewable PR that **does not overwrite or replace the accepted V4 runtime (`v4/`)**. All V19 diagnostic evidence, Wave 7A/7B scripts, and the exact V19 runtime diff are preserved here for full reproducibility:

- [`v19_runtime.patch`](v19_runtime.patch) — exact `git diff archive/c12-v4sf-v18.4..archive/c12-v19-and-v5-foundations -- v4/` patch containing the experimental V19 0-Hz event-driven runtime changes, `--probe-readonly`, `I131v2`, and updated `v4_test_c12_integrity` / `v4_rqa_viability`.
- [`v4_eval_c12_wave7a_self_renewing_medium_m5.cpp`](v4_eval_c12_wave7a_self_renewing_medium_m5.cpp) — standalone Track-A Wave 7A M5 Pro evaluation lab.
- [`run_c12_wave7b_v19_cadence_and_readonly_audit_gpu0.py`](run_c12_wave7b_v19_cadence_and_readonly_audit_gpu0.py) — Wave 7B `gpu0` 20× cadence contrast and `--probe-readonly` audit script.
- Evidence JSONs preserved under `docs/campaign12_evidence/`:
  - [`ref_v19_gpu1_summary.json`](../../docs/campaign12_evidence/ref_v19_gpu1_summary.json)
  - [`wave7a_self_renewing_medium_m5.json`](../../docs/campaign12_evidence/wave7a_self_renewing_medium_m5.json)
  - [`wave7b_v19_cadence_and_readonly_audit_gpu0.json`](../../docs/campaign12_evidence/wave7b_v19_cadence_and_readonly_audit_gpu0.json)

## Exact Reproduction
To check out the exact runnable V19 tree without modifying `main`:
```bash
git checkout archive/c12-v19-and-v5-foundations
```
Or to apply the V19 runtime delta on top of `V4SF v18.4` (keeping the patch accessible after switching to the `archive/c12-v4sf-v18.4` tag):
```bash
# Option A — directly from the archival tags (works from any checked-out branch):
git checkout -b tmp/repro-v19 archive/c12-v4sf-v18.4
git diff archive/c12-v4sf-v18.4..archive/c12-v19-and-v5-foundations -- v4/ | git apply

# Option B — using the archived patch file (extract to /tmp before checkout):
cp archive/c12_v19_experiment/v19_runtime.patch /tmp/v19_runtime.patch
git checkout -b tmp/repro-v19 archive/c12-v4sf-v18.4
git apply /tmp/v19_runtime.patch
```
