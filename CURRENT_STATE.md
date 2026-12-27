# SynapticContinuum — Current State (Post-Campaign 07)

**Last updated:** 2026-12-26 (after merge of Campaign 07, [PR #118](https://github.com/olostan/SynapticContinuum/pull/118), commit `ebc2c02`).  
**Scope:** Compact onboarding snapshot for new research sessions. Not a Campaign 08 charter and makes no new authorization. No claim of subjective experience, consciousness, or human emotion.

---

## 1. Current V4 Architecture

Active development lives in repository-root [`v4/`](v4/) (relocated in PR #109). Continuum and Vivarium remain decoupled:

- **Native runtime (`v4/runtime/`, `v4/learning/`, `v4/common/`):** Persistent 256D continuous latent-trajectory medium with immutable logical occurrences (`ActId`, `PhysHint != identity`), producer-owned SoA slabs, batch-level read leases (zero per-row GPU lease atomics), context construction (`C0/C1/C2` + `A1` active priming + `A2` habituation + `A3` durable bridges), adaptive SVD ridge learners (`P2a`/`P2b` + `H1` residual), `SignificanceField` (`V4SF v7` + `V7C7` trailer), and `ReflectiveInterestField` (`V4RI v2`).
- **Backends (`v4/backends/`):** Portable C++20 CPU reference, CUDA (`sm_86` and `sm_120`, including `cuda_sig_kernels.cuh` and `cuda_recon_kernels.cuh`), and Apple Metal MSL 3.2 runtime shaders (`metal_backend.mm`).
- **World & organs (`v4/world_organs/`):** Monotone `public_release_seq` delivery, transitive watermarks, evidence matching, initiative laws, and optional replaceable semantic/vision organs (`v4/tools/semantic_organ/`).
- **Observability & Vivarium (`v4/tools/vivarium_inspect.py`, `v4/tools/semantic_microscope/`):** Read-only inspection, trajectory microscopy, and controlled matched-prefix forks. See [`VIVARIUM.md`](VIVARIUM.md) and [`v4/docs/OBSERVABILITY_API.md`](v4/docs/OBSERVABILITY_API.md).
- **Build & verification:** [`v4/Makefile`](v4/Makefile) (`make -C v4 check-headers`). Main live binary: `continuum_v4_run`.

---

## 2. Integrated Capabilities Through Campaign 07

| Phase | PR / Report | Key Integrated Capabilities |
|---|---|---|
| **V4 Baseline (S0–S5)** | [PR #91](https://github.com/olostan/SynapticContinuum/pull/91) / [`INTEGRATION_BASELINE.md`](v4/docs/INTEGRATION_BASELINE.md) | GPU-native substrate (CPU/CUDA/Metal), SoA slabs, prospective commitment receipts, `evidence_matcher`, ridge learning, `A1–A3`/`H1`/`M6`/`D1`, checkpoints/forks, read-only §3B API. |
| **Observatory & Organs** | [PR #96](https://github.com/olostan/SynapticContinuum/pull/96) | Semantic Microscope (#93), stateful semantic model organ (#94), live React/Tailwind Vivarium observatory (#95). |
| **Campaigns 01–04** | [PR #99](https://github.com/olostan/SynapticContinuum/pull/99), [#102](https://github.com/olostan/SynapticContinuum/pull/102), [#104](https://github.com/olostan/SynapticContinuum/pull/104), [#106](https://github.com/olostan/SynapticContinuum/pull/106), [#108](https://github.com/olostan/SynapticContinuum/pull/108) | Richer developmental worlds, compact H2D/staging, contextual understanding & epistemic revision, `H0` reconnection, reciprocal activity-silent plasticity, heterogeneous execution efficiency, content-conditioned significance & retrograde revival. |
| **Campaign 05** | [PR #112](https://github.com/olostan/SynapticContinuum/pull/112) / [`CAMPAIGN_05_REPORT.md`](docs/CAMPAIGN_05_REPORT.md) | Epistemic tension & nonlinguistic inquiry (`StoryWorld C05`, *Willowcreek* / *Riverbend*), GPU efficiency improvements. |
| **Campaign 06** | [PR #114](https://github.com/olostan/SynapticContinuum/pull/114) / [`CAMPAIGN_06_REPORT.md`](docs/CAMPAIGN_06_REPORT.md) | Acquired cue-specific dispositions, interacting local assemblies ↔ modulatory field, controlled silence cascades, native expression baseline (*Pinehollow* / Pip tests). |
| **Campaign 07** | [PR #118](https://github.com/olostan/SynapticContinuum/pull/118) / [`CAMPAIGN_07_REPORT.md`](docs/CAMPAIGN_07_REPORT.md) | **1.** `I56` sustained dormant interests & confidence-gated predictive reconsideration (`--c07-recon-law explanatory`), decoupled dual-budget attention, `V4RI v2` / `V7RI` checkpointing.<br>**2.** Closed cross-trajectory endogenous feedback (`observe_cross_traj_transfer()` → concern re-sensitization & `on_internal_collision()`, `is_observed = 0`).<br>**3.** `I63` cascade-coupled supercritical Kuramoto CTC (`--c07-phase-ctc`) + coalition-seeding bugfix at `significance_field.cpp:1981`.<br>**4.** `I64A + I65A` signed adjacent-possible relational synthesis & $\Delta^{(2)}$ meta-surprise (`--c07-adj-rel`, bounded `RelChangeNode[32]`, `is_observed = 0`).<br>**5.** `V4SF v7` + mandatory `V7C7` fail-closed checkpoint trailer. |

---

## 3. Promising Laboratory Prototypes (Not Yet Integrated in Live Runtime)

Reproducible standalone C++/CUDA labs under `v4/apps/` from Campaign 07 — **candidate possibilities for selective evaluation, not a mandate to integrate all of them** (see [`CAMPAIGN_07_REPORT.md`](docs/CAMPAIGN_07_REPORT.md#2-laboratory-prototypes-standalone-cudac-labs--not-yet-integrated-in-live-runtime) for exact numbers and caveats):

- **`I58` Endogenous Cross-Memory Renewal** (`v4_eval_c07_endogenous_renewal.cpp`) — Pairwise tension discovery during pure silence with automatic earned quiet.
- **`I59`–`I61` Continuous / Heterogeneous / Three-Timescale Metaregulation** (`v4_eval_c07_continuous_regime_itinerancy.cu`, `v4_eval_c07_hetero_adaptive_itinerancy.cu`, `v4_eval_c07_metaregulation.cu`) — Branch-free warp-uniform regime mixtures and local homeostatic regulation curing tension saturation.
- **`I62` LP-Gated Regulation, Divisive Conservation & Supercritical Kuramoto CTC** (`v4_eval_c07_wave13a_lp_divnorm.cu`, `v4_eval_c07_wave13b_kuramoto_ctc.cu`).
- **`I63` `K=256` Multi-Wave Scale Study** (`v4_eval_c07_wave17_scale_ctc.cu`) — Rebounding multi-wave metastability on `32,640` pairs (`143.7 us/tick`).
- **`I64B` `SIMMBALLS_V3` Local Adaptive Salience Metric** (`v4_eval_c07_wave20b_simmballs_v3.cu`) — Subspace SNR improvement and fewer false bridges.
- **`I64AB` Relational + Adaptive Metric Synergy** (`v4_eval_c07_wave22_i64ab_synergy.cu`) — Stronger Gen-2 precision/transfer when combined.
- **`I65B_V2_ADAPTIVE` Transformation-Driven Modulation (`T1 → T2 → T3`)** (`v4_eval_c07_wave24b_t1_t2_t3_unlock.cu`) — Residual-driven recursive stage unlocking.

---

## 4. Unresolved Fundamental Scientific Challenges

1. **End-to-end integration of C07 prototypes:** `I58`, `I59`–`I61`, `I64B`, and `I65B` are not yet coupled inside `SignificanceField` in a single living individual.
2. **Temporally oriented transitions vs. signed geometric contrast:** In live `significance_field.cpp`, `diff = unit(proto_j - proto_k)` currently reflects `k < j` slot order rather than observed temporal transition direction. Live `c07_rel_gen2` / `c07_rel_rev` therefore measure geometric contrast/antagonism, not verified semantic contradiction.
3. **Relaxation vs. calibrated Bayesian accumulation:** `ReflectiveInterestField::score_one()` re-applies stored clues on each sweep even with no new evidence; it is a bounded relaxation/priority law, not calibrated accumulation of independent evidence.
4. **Longitudinal exposure vs. zero-input autonomous development (and matched-seed evaluation):** Distinguish two separate requirements: (a) *longitudinal exposure* needs longer, cleaner interleaved multi-story streams (`StoryWorld C06` contains `77/134` `is_silence=1` placeholders and exhausts in `<80s`); and (b) *continued meaningful autonomous development during extended genuine zero-input periods* cannot be solved by feeding another story. Legitimate local quiet is welcome, but indefinite global exhaustion is not evidence of autonomous development. Separately, Campaign 07 Waves 17, 21B, and 25 used distinct seed bands, so cross-wave `mean_p2` changes are not matched-seed causal effects.
5. **Competitive advantage over strong conventional baselines:** Ordinary online recurrent/gated baselines match or beat current V4 mechanisms on several short-horizon prediction checks (e.g., *Pinehollow* in C06). Clear, replicated causal advantages under lifelong/experience-first conditions remain open.
6. **Scale, morphogenesis, and substrate independence:** Scaling beyond `D=64` in lab probes, true non-fixed-capacity structural growth, and model-independent organ interfaces ([issue #70](https://github.com/olostan/SynapticContinuum/issues/70), [issue #88](https://github.com/olostan/SynapticContinuum/issues/88)) remain open.
7. **External reproducibility:** Self-contained single-command CPU reproduction package is tracked in [issue #115](https://github.com/olostan/SynapticContinuum/issues/115).

---

## 5. Current Hardware Fleet

Verified 2026-12-26 (full operational details and scheduling rules in [`RESEARCH_FLEET.md`](RESEARCH_FLEET.md)):

- **`x299` (Linux, i9-10920X 12c/24t, 62 GiB RAM, CUDA 13.5.79, Driver 620.70.06):**
  - `cuda:0` — **RTX 3080 Ti** (`sm_86`, 80 SMs, `11.65 GiB` VRAM, `6 MiB` L2, 350W). Wide sweeps, fork matrices, high-bandwidth DRAM.
  - `cuda:1` — **RTX 5060 Ti** (`sm_120`, Blackwell, 36 SMs, `15.53 GiB` VRAM, `32 MiB` L2, 180W, `ClusterLaunch=1`). Replaces historical RTX 3060; L2-resident collective/reflective dynamics, larger individuals.
- **`m5` (`mac.lan`, Apple M5 Pro, arm64, 18c, 64 GiB unified):** Rapid C++ discovery, Metal/MPS prototypes, interactive debugging.
- **`lenobox` (Linux, Ryzen 5 PRO 5650GE, 12t, 30 GiB RAM):** Supporting CPU node (no `zlib1g-dev`; C++ targets must not depend on `libz`).
- **`gamian` (WSL2, RTX 4050 6 GiB):** Family machine; opportunistic use only after availability check.

Always check live `nvidia-smi` / availability and respect leases before launching workloads. Use independent hosts/GPUs breadth-first for distinct hypotheses rather than redundant exploratory parity runs.

---

## 6. Authoritative Documents

- **Onboarding & governance:** [`AGENTS.md`](AGENTS.md), [`RESEARCH_METHOD.md`](RESEARCH_METHOD.md), [`EXPERIMENTATION.md`](EXPERIMENTATION.md), [`RESEARCH_FLEET.md`](RESEARCH_FLEET.md)
- **Vision & theory:** [`VISION.md`](VISION.md), [`THEORY.md`](THEORY.md), [`FOUNDATIONS.md`](FOUNDATIONS.md), [`ATLAS.md`](ATLAS.md), [`ROADMAP.md`](ROADMAP.md)
- **Laboratory & ideas:** [`VIVARIUM.md`](VIVARIUM.md), [`ideas/README.md`](ideas/README.md) (including [I50](ideas/experience-first-predictive-validation.md)), [`SOURCES.md`](SOURCES.md), [`RESEARCH_LANDSCAPE.md`](RESEARCH_LANDSCAPE.md)
- **Public overview:** [`README.md`](README.md), [`RESEARCH.md`](RESEARCH.md), [`COLLABORATION.md`](COLLABORATION.md)
- **Historical evidence (immutable):** `docs/CAMPAIGN_03..07_REPORT.md`, `v4/docs/`, `experiments/EXP-0001..0012/`, [`archive/README.md`](archive/README.md)
