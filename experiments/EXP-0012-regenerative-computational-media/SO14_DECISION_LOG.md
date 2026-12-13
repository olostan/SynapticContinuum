# EXP-0012 SO-14 — Scientific Decision Log (DAG) & Closeout Reconciliation

- **Campaign Launch:** `T0 = 2026-12-13T11:05:15-08:00` · **Hard Deadline:** `17:05 PST` · **Actual Closeout:** `~11:58 PST` (~53m elapsed)
- **Base `main` SHA:** `13b7e5d` · **Branch:** `experiment/exp-0012-so14-temporal-validity`

## Decision DAG

| Node | Time (PST) | Parent(s) | Track | Decision / Discovery | Rationale & Next Branch |
|---|---|---|---|---|---|
| `D0` | `11:05` | Charter `#75` | All | Synced `origin/main` (`13b7e5d`), verified active fleet (M5 Pro + x299 dual GPUs; Lenobox/Gamian unreachable), verified disjoint seed bands (`120xxx`/`220xxx`). | Maximize parallel throughput across M5 Pro (CPU + Metal GPU) and x299 (CPU + Dual GPUs). |
| `D1` | `11:08` | `D0` | A, B, C | Completed parallel Hydrogen research briefs: (1) Verified I29 literature + Piray & Daw stochasticity/volatility critique yielding M1/M2 + `INSPECT` dilemma; (2) SO-12 E3B diagnosis + Track B compositional cross-surface soft-prefix pilot; (3) SO-13 W2 interrupter-capture diagnosis (`I31`) + complex-valued phase-multiplexed seed (`I30`). | Launch Wave 1 concurrently across Tracks A, B, and C. |
| `D2` | `11:16` | `D1` | A | Track A discovery runs 1–7 fixed precursor/window overlap, sensory-state masking, motor-channel initialization, and `ckpt` `last_tick_action` bug. Committed freeze `37c56fe` and ran `n=16` sealed M5+x299 (`aa49ed6`) + `4/4` full joint byte-hash ckpt. | Established `4/4` bit-exact persistence, pause-vs-flux split, and M2 `2.18x` V/N selectivity; normative `BAYES_VOL_BANDIT` still led `NetH` (`-0.19 vs -5.66`) $\to$ motivated Wave 2 grounded epistemic caution. |
| `D3` | `11:21` | `D1` | C | Track C1+C2 discovery & adversarial stress tests (25% hub overlap + exact live same-phase interrupter). Committed freeze `1fad4a1` + `I30`/`I31` idea papers; ran `n=16` C1 cross-host + `n=8` C2 M5 Pro Metal GPU (`195 GB/s`, `01343a4`). | Confirmed C1 sham confound & `RSp` 4.6x rescue (while `CH_S > CH_I` persisted in rate-coded `SC13`), and C2 `120°` phase multiplexing (`1.000/1.000` vs `RATE 0.000`) + `25%` overlap boundary. |
| `D4` | `11:25` | `D2` | A | Track A Wave 2 discovered sensory-grounding chicken-and-egg trap (`I32` grounded epistemic caution). Committed freeze `02f6b6e` and ran `n=16` sealed M5+x299 (`cd311d0`). | `+9.93 NetH`, `2.43x` lower hazard cost, `2.26x` V/N selectivity, `K=3` vs `K=1` Era-A preservation, and OOD fast-shift parity with `BAYES` (`-3.11 vs -3.03`). |
| `D5` | `11:26` | `D1` | B | Track B discovery falsified few-shot cross-family L0 `inputs_embeds` and isolated the 4-rung causal degradation ladder (`0.667 -> 0.50 -> 0.33 -> 0.08–0.42`). Committed freeze `880236e` and ran `n=8` sealed on x299 `Qwen3-4B` + `SmolLM2-1.7B` (`fcb0aa0`, sequential after dual-GPU backward reboot). | Clean cross-family falsification (`H-B1`), ladder replication (`H-B2`), post-withdrawal retention (`0.667 vs 0.250`) and trust-slashing defeasibility. |
| `D6` | `11:36` | `D2, D3, D4` | Audit | Independent Adversarial Scientific Reviewer audited all sealed JSONs: caught Wave 1 `H-A5` sham clipping saturation (`tx_l2_err` up to `1.915`), narrow misses on `H-A2`/`H-A3`/`H-A2.3`, and missing committed ckpt JSON. | Honestly record Wave 1 `H-A5` as FALSIFIED, commit `track_a_w1_ckpt_audit.json`, and launch Wave 3 zero-saturation double-dissociation transplant (`4f65bd7 -> fe63822`). |
| `D7` | `11:41` | `D6` | A | Track A Wave 3 sealed (`n=16` M5+x299, `fe63822`): `max_l2_err = 0.000000` on `16/16` roots; clean symmetric double dissociation on `M2` (`-326.6t` V1 / `-575.4t` S, `0%` crosstalk). | Resolves Wave 1's causal-transplant confound cleanly. |
| `D8` | `11:55` | `D5, D7` | All | **Justified Early Stop & Closeout:** All 3 tracks reached sealed, adversarially audited conclusions across 5 prospective waves; reconciled `ideas/README.md` (`I26, I29–I32`), `RESEARCH_FLEET.md`, `ROADMAP.md`, `SO14_REPORT.md`, `SO14_REPRODUCE.md`, and `SO15_HANDOFF.md`. | Avoids manufacturing disconnected runs; hands clean, well-scoped questions to SO-15 for PI review. |

## Idea Index Closeout Reconciliation
- **Updated with SO-14 Sealed Evidence:** `I26`, `I29`.
- **Newly Captured & Indexed:** `I30` (`ideas/phase-multiplexed-complex-continuum.md`), `I31` (`ideas/sustained-integration-facilitation-gating.md`), `I32` (`ideas/grounded-epistemic-caution-and-bootstrap.md`).
- **Unresolved Alternatives Preserved:** All `I01–I28` retained intact; zero negative results erased.
