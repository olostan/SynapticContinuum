# EXP-0012 SO-14 — Scientific Decision Log (DAG) & Live Campaign Status

- **Campaign Launch:** `T0 = 2026-12-13T11:05:15-08:00` · **Hard Deadline:** `17:05 PST` · **Closeout Target:** `16:05–16:15 PST`
- **Base `main` SHA:** `13b7e5d` · **Branch:** `experiment/exp-0012-so14-temporal-validity`

## Decision DAG

| Node | Time (PST) | Parent(s) | Track | Decision / Discovery | Rationale & Next Branch |
|---|---|---|---|---|---|
| `D0` | `11:05` | Charter `#75` | All | Synced `origin/main` (`13b7e5d`), verified active fleet (M5 Pro + x299 dual GPUs; Lenobox/Gamian unreachable), verified disjoint seed bands (`120xxx`/`220xxx`). | Maximize aggregate throughput: M5 Pro for C++20 Tracks A & C1; x299 dual GPUs for Track B + x299 CPU for cross-host sealed C++20. |
| `D1` | `11:08` | `D0` | A, B, C | Completed parallel Hydrogen research briefs: (1) Verified literature + adversarial critique of naive I29 scalar `(w,c,u,v)` yielding M1 (Latent-Context) & M2 (Dual-Trace) + Piray & Daw stochasticity/volatility test + `INSPECT` epistemic dilemma; (2) Forensic diagnosis of SO-12 E3B failure + Track B compositional cross-surface soft-prefix pilot; (3) Forensic diagnosis of SO-13 W2 loop breakdown (interrupter-capture + explaining-away starvation) + C2 complex-valued phase-multiplexed seed (`I30`). | Launch Wave 1 concurrently across Track C1 (fast M5 Pro micro-experiment), Track A (C++20 TemporalMicrocosmWorld + 8-arm organism/baseline discovery), and Track B (x299 dual-GPU live frozen-model continuous-ingress pilot). |

## Active Resource Leases (Updated Live)
- **M5 Pro CPU:** Preparing Track C1 micro-experiment + Track A discovery (`2201xx`, `2202xx`).
- **x299 `cuda:0` (RTX 3080 Ti) & `cuda:1` (RTX 3060):** Preparing Track B live frozen-model pilot (`Qwen3-4B` + `SmolLM2-1.7B`).
- **x299 CPU:** Idle (reserved for cross-host sealed C++20 sweeps).
