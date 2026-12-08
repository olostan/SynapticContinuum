# EXP-0012 SO-08 Epoch 4 Continuation Agenda — True Sensory Integration, Fluid Organization, Optimizer Withdrawal & Live Expression

- **Date:** `2026-12-07` (`18:28 PST`, `T0 + 152 min`, **Original Heavy Cutoff `21:56 PST` — NO extension**)
- **Provenance:** Continuation authorized following PI Review [`#61#issuecomment-7503060884`](https://github.com/olostan/SynapticContinuum/pull/61#issuecomment-7503060884) and Architectural Steering [`#61#issuecomment-7503283461`](https://github.com/olostan/SynapticContinuum/pull/61#issuecomment-7503283461). All frozen Epoch 1–3 evidence (`ac66a397`, `108001..108008`) preserved untouched.
- **Fresh Epoch 4 Root Allocation:** Discovery `18201..18299`; Untouched Sealed Holdout `108101..108108` (`n=8` independent roots) + Disjoint Held-Out World 2 Sensory Relation Families.

---

## 1. Living Research Idea Commons Review (`ideas/README.md`, per `AGENTS.md`)

| Seed ID | Idea Summary | Epoch 4 Disposition | Scientific Rationale |
|---|---|---|---|
| **I01** | Co-evolving global, regional & multiscale modulation | **SELECTED** | Directly tested in `SO08_FluidField`: `REGIONAL_MOD` ($K \times D$) vs `GLOBAL_MOD_D` ($1 \times D$) vs `GLOBAL_MOD_MATCHED` ($1 \times KD$ capacity-matched) vs `NO_FEEDBACK_M`. |
| **I02** | Fluid, overlapping regions & context-dependent role of shared units | **SELECTED** | Directly tested in `SO08_FluidField` (`FLUID_OVERLAP_PROTO` vs `HARD_PARTITION`), plus shared-unit $\mathbf{m}_r$-swap at fixed activation and shared vs non-shared ablation. |
| **I03** | Causal drifting radial prototypes (not observer-only readout) | **SELECTED** | Directly tested in `SO08_FluidField` (`FLUID_OVERLAP_PROTO` vs `FIXED_PROTO` vs `NO_PROTO`), participating causally in sensory drive, routing, and plasticity. |
| **I04** | Unprompted traceability & reproducible artifacts | **SELECTED** | Full JSONL lineage logs, `idle_sw == 0` runtime verification, `ELAPSED_PASSIVE` & `FREEZE_PLAST_SILENT` controls, zero-drift SHA-256 manifest. |
| **I05** | Developmental rule growth & optimizer withdrawal | **SELECTED** | Core Epoch 4 test: grow rules + receptive organization in sensory World 1, **freeze $\theta$ & withdraw optimizer**, test autonomous adaptation to unseen sensory World 2 vs fixed sibling. |
| **I06** | Adaptive education & teacher withdrawal | **DEFERRED** | Epoch 1–3 surrogate TSCL vs shuffled null already established; PI #7503060884 prioritizes actual sensory integration, withdrawal, and live runtime first within remaining 3.5h window. |
| **I07** | Actual live asynchronous latent linguistic expression | **SELECTED** | Directly tested via `src/so08_e4_live_express.py` + persistent C++ `--mode live_server` IPC + saved `.pt` L22 frozen `Qwen3-0.6B` checkpoint, testing same sensory cue → different learned consequence & unsolicited silence. |
| **I08** | True continuous sensory port (single/multimodal) | **SELECTED (CLIP)** / **DEFERRED (3-modal)** | Replaces Epoch 1–3 `set_ens` with 100% real cached frozen CLIP `vision_clip_zca.bin` throughout ALL associative phases; simultaneous audio+vision+text deferred to SO-09. |
| **I09** | Inherited / learned sparse receptive geometry | **SELECTED** | Directly tested in competing substrate `SO08_HeteroRecurrent` (`HETERO_PROG` vs `STATIC_GEOM` vs `SHUFFLED_GEOM`) against `SO08_FluidField`. |
| **I10** | History-sensitive diversity / habituation | **PARTIAL / DEFERRED** | Incorporated via local fatigue/novelty/Pool_G habituation; dedicated long-horizon diversity/play sweeps deferred to SO-09. |
| **I11** | Dynamical inheritance (layer-matched motifs) | **DEFERRED** | Lower priority than actual sensory integration & live runtime in remaining 3.5h window. |
| **I12** | Intrinsic exploration & practical open-world vision | **DEFERRED** | Requires working sensory-integrated & live-expressing substrate first (SO-09 target). |
| **I13** | Regenerative media & evolving heterogeneous local programs | **SELECTED** | Directly tested in competing substrate `SO08_HeteroRecurrent` (`HETERO_PROG` 4-primitive local rule mixtures vs `HOMO_RULE`). |

---

## 2. Competing Epoch 4 Architectures & Fair Baselines (Head-to-Head on Identical Sensory World)

1. **`SO08_FluidField` (`src/so08_e4_fluid_field.cpp`):** Unlabeled overlapping fluid regions $U_{ir}$, causal drifting radial prototypes $\mathbf{c}_r \in \mathbb{R}^{512}$, localized regional modulation $\mathbf{m}_r \in \mathbb{R}^4$ (vs `GLOBAL_MOD_D` & capacity-matched `GLOBAL_MOD_MATCHED`), $\mathbf{m}$-conditioned local rule mixtures.
2. **`SO08_HeteroRecurrent` (`src/so08_e4_hetero_recurrent.cpp`):** Zero regions, zero radial prototypes; learned sparse receptive geometry (I09) + per-node local modulation $\mathbf{m}_i$ + heterogeneous local plasticity programs (I13).
3. **Fair Non-Continuum Baselines (`src/so08_e4_baselines.py`):** `ENCODER_CENTROID`, `RANDOM_PROJ_CENTROID`, matched-capacity `GATED_RECURRENT` (PyTorch GRU), and `COMPOSING_GRAPH_MEMORY` (explicit 2-hop $M^2$ + context-keyed + recency/mismatch overwrite).
4. **Actual Live Asynchronous Qwen3-0.6B (`src/so08_e4_live_express.py`):** Persistent C++ JSONL IPC server + saved `.pt` L22 adapter checkpoint (`train_only_zscore`, `transductive=False`), testing same sensory cue `X` → different learned consequence (`X_C1` vs `X_C2`, `B1_C1` vs `B1_C1NEW`) and true unsolicited silence (`idle_sw == 0`, `qwen_invoked == 0`).

---

## 3. Fleet Plan (Original Cutoff `21:56 PST`)
- **`18:28–19:00 PST`:** Build & smoke-test `SO08_FluidField`, `SO08_HeteroRecurrent`, `so08_e4_baselines.py`, `so08_e4_live_express.py` + skeptical pre-discovery audit.
- **`19:00–20:30 PST`:** Parallel 3-node Epoch 4 discovery (`18201..18208`): M5 Pro (CMA-ES + Persistent SPSA-PBT + Live Async Qwen pilot), Lenobox 12T (competing `HeteroRecurrent` CMA-ES + ablation matrix), Gamian (PyTorch `GATED_RECURRENT` & `FluidField` synthetic vs CLIP comparison).
- **`20:30–21:30 PST`:** Prospective Epoch 4 Freeze Checkpoint -> Untouched Sealed `n=8` Holdouts (`108101..108108`, disjoint World 2 optimizer withdrawal, shared-unit causal tests, live async Qwen3-0.6B on `108105..108108`).
- **`21:30–21:56 PST`:** Fail-closed analysis, PI review reconciliation (`SO08_REPORT.md` + `ideas/README.md` evidence pointers + `so08_manifest.yaml`), clean all 3 nodes, push PR `#61` (no merge).
