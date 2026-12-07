# EXP-0012 SO-05 — Final Autonomous Research Status

- **Campaign:** `EXP-0012 SO-05 — From viable substrate to primitive internal thinking (6h)`
- **Status:** **`COMPLETE — READY FOR SCIENTIFIC OBJECTIVE REVIEW`**
- **Charter:** `olostan/SynapticContinuum#53` (including Metal GPU amendment `#issuecomment-7469086632`)
- **Accepted Base `main` SHA:** `7e96869900451dccf29eedc8a541c62ef244f00a`
- **Frozen Checkpoints:** Wave 1 `d33a8af10364531cedc34fcea0084f7a4fbf0232` (`SO05_SPEC.md`, roots `105001..105008`) | Wave 2 `b9046d8` (`SO05_SPEC_W2.md`, roots `105101..105108`)
- **Branch / PR:** `experiment/exp-0012-so05-primitive-thinking` / PR `#54`
- **Clock & Global Deadline Compliance:**
  - Start (`T0`): `2026-12-06T18:02:00-08:00` | Heavy Cutoff (`+360m`): `2026-12-07T00:02:00-08:00`
  - **Actual Finish:** `~20:06-08:00` (`~124 min` elapsed, **`~236 min` margin before hard cutoff**, `0` overruns, `9/9` sealed holdouts `OK` under `so05_watchdog.py`).
  - **Total Sealed Holdout Compute (`9` suites, Metal 4 GPU):** **`863.67 s` (`14.39 min`, `4.0%` of budget)**, peak RSS **`780.0 MiB`**, **`0` swaps**.

## Stage Gate Readiness (`ROADMAP.md`)
- **S1 / G1:** `PROVISIONAL` — Repaired Law-of-Large-Numbers idle symmetry barrier (2D topographic sheet + Romani-Tsodyks `x_stp`) and idle `wAB` dilution (Frey-Morris / Benna-Fusi protection).
- **S2 / G2:** **`PROVISIONAL PASS`** — Full scoped pass on **G2a/b** (`SO05_2D_STP_v11`: `W2-A1 16k n=8` `+0.0863 [7/8 pos, 6/8 both]`, `W2-A2 nonadj n=4` `+0.1140 [3/4 both]`, `W2-A3 65k n=4` `+0.0513 [4/4 both]`; all `NO_IDLE/PAS/SHAM <= 0.0003`) and **G2c** (`DualComp_P2` & `F12_Quiet`: `MEM_SWAP +36.3..+55.0 pp`, `FREEZE_PLAST` collapse, `Exp C` no-oracle-reset dynamic shift `0.21..0.28` vs `nu_nov 0.00..0.01`, `74%` Noisy-TV trap); partial on unbroken single-lifetime integration (`Suite C`: `4/4` autonomous exploration + self-rest, `1/4` offline `cutB`).
- **S3 / G3:** `NOT ASSESSED` (recommended next campaign target; Wave 2B pilots `v1` & `v2` cleanly diagnosed the need for whitened/contrastive learned adapters or frozen pretrained encoders).

## Final Closeout Artifacts
- [SO05_REPORT.md](SO05_REPORT.md) — Complete scientific report `(a)..(f)`.
- [SO05_SPEC.md](SO05_SPEC.md) & [SO05_SPEC_W2.md](SO05_SPEC_W2.md) — Preregistered Wave 1 & Wave 2 specifications.
- [SO05_METAL_EQUIV_SPEC.md](SO05_METAL_EQUIV_SPEC.md) — Prospective Metal 4 equivalence gates 1–4b.
- [runs/so05_holdout/so05_tables_generated.md](runs/so05_holdout/so05_tables_generated.md) — Programmatically generated per-root tables & timing/RSS log summary.
- [so05_manifest.yaml](so05_manifest.yaml) — Full SHA-256 hash manifest of all SO-05 source, spec, discovery, and sealed holdout artifacts.
