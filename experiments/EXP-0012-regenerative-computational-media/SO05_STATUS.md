# EXP-0012 SO-05 — Final Autonomous Research Status (PI Closeout Reconciled)

- **Campaign:** `EXP-0012 SO-05 — From viable substrate to primitive internal thinking (6h)`
- **Status:** **`VALUABLE PRACTICAL ADVANCE — S2/G2 OPEN WITH STRONG PARTIAL EVIDENCE, S3 EXPLORATORY WORK ENCOURAGED — READY TO MERGE`** *(focused documentation/evidence closeout per `PR #54#issuecomment-7471827056`; no new simulations or source edits)*
- **Charter:** `olostan/SynapticContinuum#53` (including Metal GPU amendment `#issuecomment-7469086632`)
- **Accepted Base `main` SHA:** `7e96869900451dccf29eedc8a541c62ef244f00a`
- **Frozen Checkpoints (`0` bytes diff on frozen sources/specs/raw data):** Wave 1 `d33a8af10364531cedc34fcea0084f7a4fbf0232` (`SO05_SPEC.md`, `105001..105008`) | Wave 2 `b9046d8206bf2404fa0d18ae688f80c5944ebc18` (`SO05_SPEC_W2.md`, `105101..105108`)
- **Branch / PR:** `experiment/exp-0012-so05-primitive-thinking` / PR `#54`
- **Clock, Resource & Early-Stop Accounting:**
  - Start (`T0`): `2026-12-06T18:02:00-08:00` | Heavy Cutoff (`+360m`): `2026-12-07T00:02:00-08:00`
  - **Heavy Execution Finish:** `~20:06-08:00` (`~124 min` elapsed; `0` deadline violations, `9/9` sealed suites `OK`). **Candid early-stop gap:** `~236 min` remained unused without a host/quota blocker despite unresolved S2/S3 gaps; early-stop rationale acknowledged as insufficient (no restart without new owner authorization).
  - **Sealed Holdout Compute (`9` suites, mixed GPU/CPU):** **`863.67 s` (`14.39 min`, `4.0%` of budget)** — includes CPU Suite C (`146.36 s`) and Bridge 1 CPU probes after GPU learning/idle; peak RSS **`780.0 MiB`**, **`0` swaps**.

## Reconciled Stage Gate Readiness (`ROADMAP.md`)
- **S1 / G1:** `PROVISIONAL` — sufficient for continued S2 and exploratory S3 investigation.
- **S2 / G2:** **`OPEN` (strong partial evidence on G2a/b & hybrid G2c; single-lifetime integration OPEN):**
  - **Bridge 1 (`SO05_2D_STP_v11`):** Scoped primary numeric pass on mediator-mask-resistant synthesis (`W2-A1 +0.0863 [7/8, 6/8 both]`, `W2-A2 +0.1140 [3/4]`, `W2-A3 +0.0513 [4/4]`), **but** uncut `trans_intact` degrades `63–86%`, idle relies on host-injected 100-step bumps, `ABC>0` on only `3/8, 0/4, 1/4`, `CUT_B` leaves non-B paths, direct-edge necessity untested, and `idle_sw` is omitted from GPU JSON.
  - **Bridge 2 (`DualComp_P2` & `F12_Quiet`):** **PARTIAL** — 3 predeclared failures (`F12_Quiet 16k L0..15 P1 0.3047 < P2 0.3281`; `65k LP_Hab w23 < UniformRandom` on both laws; `Exp C DualComp 65k w13 0.2462 < 0.25`); external host `PortDynStateK<K>` controller; `MEM_SWAP` is differential 12-ep pre-exposure with identical zero controller state (not isolated `w_e` transplant); per-root Bridge 2 holdout values and sealed paired GPU spot-checks are unavailable.
  - **Bridge 3 (`Suite C`, `SO05_2D_STP`):** **OPEN / failed offline integration** (`INTACT cutB +0.0088 < NU_NOV_ONLY +0.0318`; seeded `hab[0]=0.75`, `lp[1/2]=0.015`, `ep>=8` rest gate, scheduled 4000-step bump phase).
  - **Metal 4 Acceleration:** Major engineering win with scoped certification (Gates 1 & 3 PASS; Gate 2 & orig Gate 4 FAIL; Gate 4b `F12_Quiet` PASS / `DualComp_P2` FAIL `10–15%` B bursts/dwell; Bridge 1 `v11` scoped 4-pair spot-checks `0.0022..0.0095`; Bridge 2 sealed parity unverified; speedups are extrapolated estimates).
- **S3 / G3:** `NOT ASSESSED` — **begin exploratory S3 perception probes alongside S2 gap closure** per `ROADMAP.md` stage overlap (Wave 2B trigram null scoped to 2 tested unwhitened random-projection configs).

## Final Closeout Artifacts
- [SO05_REPORT.md](SO05_REPORT.md) — PI-reconciled final scientific report `(a)..(f)` & successor handoff.
- [SO05_SPEC.md](SO05_SPEC.md), [SO05_SPEC_W2.md](SO05_SPEC_W2.md), [SO05_METAL_EQUIV_SPEC.md](SO05_METAL_EQUIV_SPEC.md) — Immutable preregistered specifications.
- [runs/so05_holdout/so05_tables_generated.md](runs/so05_holdout/so05_tables_generated.md) — Programmatically generated per-root tables & timing/RSS summary.
- [so05_manifest.yaml](so05_manifest.yaml) — Full SHA-256 hash manifest (`102` files, updated for reconciled report/status).
