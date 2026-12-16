# EXP-0012 SO-19 — Scientific Report: `ContinuumCore` Unified Compositional Medium, Morphogenetic Mechanisms & Practical Vivarium v2

- **Campaign:** EXP-0012 SO-19 — *Developmental Predictive Morphogenesis: Living Heterogeneous Medium & Practical Vivarium*
- **Charter:** [olostan/SynapticContinuum#85](https://github.com/olostan/SynapticContinuum/issues/85) (incorporating the owner/PI architectural pivot at `2026-12-14T19:41 PST` toward one unified, extensible compositional medium inside Vivarium v2)
- **Branch:** `experiment/exp-0012-so19-developmental-morphogenesis` (cut from `origin/main` `25073388c8e8088906e69e4495a790ed4adc0466`, PR #84)
- **Prospective Freeze Commit (Tracks 1–2):** `3d9436a51c98eb48880207f5cd212aa5ec4021f3` ([configs/so19_confirmation_spec.json](configs/so19_confirmation_spec.json))
- **Verified Fresh Seed Bands (zero prior collisions):** Discovery `230xxx` (`230001..230999`); Sealed Confirmation & Live Cohorts `130xxx` (`130001..130999`)
- **Decision Provenance:** [SO19_DECISION_LOG.md](SO19_DECISION_LOG.md) (`D001`–`D016`)
- **Reproduction Guide & Mechanism Catalog:** [SO19_REPRODUCE.md](SO19_REPRODUCE.md), [configs/so19_mechanism_catalog.json](configs/so19_mechanism_catalog.json)

---

## Executive Summary & Inherited Gate Status

**Gate Status (Unchanged — Zero Artificial Promotions):**
- `G1`: `PROVISIONAL` | `G2`: `SCOPED / PROVISIONAL` | `G3`: `PROVISIONAL` | `G4`: `PARTIAL` | `G5`: `OPEN` | `G6`: `NOT ASSESSED`

**What SO-19 Delivered:**
1. **`ContinuumCore` (`src/continuum/`, `SO19_CONTINUUM_V2`) — One Unified Compositional Native Medium Running Inside Vivarium v2 (§1):**
   - Incorporates **all 19+ major compatible architectural capabilities** from the revised vision and idea commons inside ONE continuing individual sharing ONE unified state contract ([continuum_types.hpp](src/continuum/continuum_types.hpp)) and full-state `SC19V2` binary serialization ([continuum_serialize.hpp](src/continuum/continuum_serialize.hpp)).
   - Verified **`0.0` byte-exact separate-OS-process parity** on all 3 hosts (M5 Pro, x299, Lenobox), **`12/12` recovery/control checks**, **`x299 -> Lenobox` `0.0` byte-exact cross-host restore**, and **`6/6` living multi-host individuals (`11.1M` ticks, `0` watchdog faults, `8.69x` gzip telemetry, live non-disruptive forking & all 11 typed controls)**.
   - An **`n=8` surgical causal ablation audit** ([so19_continuum_causal_audit.json](results/so19_continuum_causal_audit.json)) separated operational, causally interacting, and still-primitive mechanisms—and caught a live single-sample quiet `SlowManifold` overfitting bug (`comp_ho: -0.107`, real `DINOv2` `seen: -0.161`) whose 15-line stratified-sampling fix flipped quiet yield strongly positive (`comp_ho: 0.562 -> 0.691`, real `DINOv2` `qCmpGn: +0.003 -> +0.102`, `qSnGn: -0.161 -> +0.093`, post-quiet 20-photo acquisition `0.197 -> 0.310`).
2. **Practical Heterogeneous Vivarium v2 & Embedded Live Lab Bench (§2):**
   - Eliminated SO-18's `remove_all` diagnostic hazard via scratch-isolated [so19_vivarium_common.hpp](src/so19_vivarium_common.hpp) (while preserving all frozen SO-18 sources, binaries, and 20 lineages untouched).
   - Replaced SO-18's `~11.2 GB` raw `events.jsonl` with **RAM-first bounded typed rings (`4096`) + Welford aggregates + lossless gzip chunks (`8.69x–12.41x` compression, `0` dropped records, `32.7 MB` total across all 3 hosts after `>1.8B` ticks)** with verified `--no-telemetry` observer neutrality (`0.0` diff).
   - Added typed dynamic controls (`set_law`, `blend_law`, `set_modulation`, `set_tempo_vs_tau`, `freeze_plasticity`, `freeze_morphology`, `attach_organ`, `detach_organ`, `inspect_summary`), CLI `inspect`/`compare`/`control`, and a zero-dependency embedded Go HTTP Live Lab Bench (`vivarium_v2 ui`) with live `ContinuumCore` panels and strict `role=reference` `403 Forbidden` protection (`12/12` Go tests PASS).
3. **Prospective Sealed `n=16` Confirmations on Synthetic `MorphoWorld` & Real `DINOv2-ViT-S/14` Photos (§3):**
   - Audited by two independent adversarial critics BEFORE freeze (closing hardcoded `0.03f` priors, `p_mode1`/priority clamps, Phase D compute/LR/capacity non-parity, Stage 4 `GRU` `dar[i]` bug, linear `BASE_FIXED_BILINEAR`, and asymmetric `HTLF` LRs).
   - **Track 1 (`n=16`, `130101..130116`):** `TCAM_MGPG_HYBRID` passed `H-T1.1..T1.3` simultaneously (`cond=0.995`, `ambig=0.986`, `comp_ho=0.743`, `traj_h2/mid/rev=1.000/1.000/0.975`, `rare=1.000` with empirical `p=0.032`/`prio=0.750`, `rev_adapt=0.999`, `unflip=0.995`, `post_noise=0.994`, `0.0` plateau/noise bloat) and beat all 5 strict-parity Phase D quiet controls including `FILTERED_PRIORITY_REPLAY` (`yield_comp=+0.0686`, `yield_acq=+0.0746`, honestly `0.0054` below `+0.08` floor).
   - **Track 2 (`n=16`, `130201..130216`, disjoint 84-class PCA `DINOv2-ViT-S/14` CIFAR-100 unseen photos):** `2/2` PASS (`H-T2.1`, `H-T2.2`); `TCAM_MGPG_HYBRID` `SILENT_ACTIVE` beat `FILTERED_PRIORITY_REPLAY` on all three axes (`SeenGn +0.0486`, `CompGn +0.2267`, `YldAcq +0.2157`).
4. **Hardware-Friendly Tiled Locality & Multi-Host GPU Scaling (§4):**
   - Full-state CPU↔GPU parity across **all `2,164,608` floats and `1,632` ints (`0` int mismatches, `max_abs_diff <= 2.46e-7`)** on M5 Pro Metal, x299 RTX 3080 Ti (`cuda:0`), and RTX 3060 (`cuda:1`) for both `inference_only` and `plasticity_on`.
   - Honest Pareto frontier (`N=512..65,536`, `K_ACTIVE=4`, `0.24%` active bytes): M5 Pro CPU 1T wins at `B=1` (`6.84–7.88 us/tick`, `393x–401x` over Dense across M5/x299/Lenobox); GPU wins at `B>=64`, reaching **`11.24 MT/s` (inference) / `6.91 MT/s` (`plasticity_on`, `4.2x` vs CPU 8T, `21.9x` vs CPU 1T)** on RTX 3080 Ti at `B=256, N=65,536`.
5. **Preserved ~1.55h Track 4 Multi-Host Heterogeneous Cohorts (§5):**
   - `12/12` reference individuals (`SO19_HYBRID_V2` M5 Pro `362–419M` ticks, `SO19_MGPG_V2` x299 `109–158M` ticks, `SO19_HTLF_V2` Lenobox `157–158M` ticks; `>2.88B` combined ticks, `0` watchdog faults, `6` live forks, `x299 -> Lenobox` `0.0` byte-exact restore) were cleanly checkpoint-stopped at `~1.55h` (`D011`) to dedicate the fleet to `ContinuumCore`, with all evidence preserved intact.

---

## §1. `ContinuumCore` Unified Compositional Medium (`src/continuum/`)

### 1.1 Honest 19-Capability Architectural Status Matrix
*(Distinguishing architectural presence from demonstrated causal interaction and maturity, backed by [so19_continuum_causal_audit.json](results/so19_continuum_causal_audit.json) and [so19_continuum_vivarium_live.json](results/so19_continuum_vivarium_live.json).)*

| # | Capability | Implementation (`src/continuum/`) | Operational | Causally Interacting (`n=8` Audit) | Vivarium v2 Adjustable / Observable | Maturity & Honest Limitations |
|---|---|---|---|---|---|---|
| 1 | First-class `Activation` entities | `continuum_types.hpp` (`act_slab[4096]`, partitioned `3584` obs / `512` img) | **Yes** | **Yes** (observed outcomes strictly immutable) | Observable (`total_activations`, snapshot) | **Operational**; fixed 4096 ring capacity |
| 2 | Living causal `Trajectory` DAGs | `continuum_retrospective.hpp` (`trajectories[256]`) | **Yes** | **Yes** (`trjMd 0.746`, `trjRv 0.849`) | Observable (`recent_trajectories` table in UI) | **Operational** |
| 3 | Branching, convergence, interruption, reactivation | `manage_trajectory_lifecycle()` | **Yes** (`14` int, `63` rea, `43` cnv / run) | **Yes** (gated by `MOD_SALIENCE`/`NOVELTY`; `ZERO_MOD` -> `0` int) | Observable in CLI & UI | **Operational / Primitive** (heuristics tunable) |
| 4 | Node historical activation references | `Node::hist_refs[32]` O(1) circular ring | **Yes** | **Yes** (drives associative attention without global scans) | Observable via node/snapshot stats | **Operational** |
| 5 | Dynamically developing embedding geometry | `Node::embed[16]` predictive-proximity updates | **Yes** | **Yes** (`NO_SPATIAL_ATTN` drops `ambig -0.073`, `trjRv -0.029`) | Observable (`geom_version`, `effective_rank`) | **Operational** |
| 6 | Exact + spatial historical associative attention | `continuum_attention.hpp` (O(1) `seen_stamp` dedup) | **Yes** | **Yes** (`+0.073` bimodal ambiguity, `+0.029` `trjRv`) | Adjustable (`enable_spatial_attention`, `spatial_sigma`) | **Operational** |
| 7 | 4-source context reconstruction | `reconstruct_context()` (carried + ambient + mod + dormant) | **Yes** | **Partial** (carried & dormant strong; ambient weight `0.12–0.20`) | Observable (`ambient_ctx`) | **Operational / Primitive** |
| 8 | Historical modulation (`m_snap`) | Stored per `Activation` & weighted in attention | **Yes** | **Yes** (affects retrieval matching & quiet scoring) | Observable (`global_mod[6]`) | **Operational** |
| 9 | Current modulation steering dynamics | `global_mod[0..5]` -> retrieval, plasticity, interruption, organs | **Yes** | **Yes** (`ZERO_MOD` zeroes interruptions & organ consults, drops `divEnt 1.06->0.89`) | Adjustable (`set_modulation`) & 6D bars in UI | **Operational** |
| 10 | Multi-horizon coherent future branches | `FutureBranch[3]` (`h+1, h+2, h+3`), `prob != priority` | **Yes** | **Yes** (`trjH2=0.624`, `rare=0.999` with separate priority) | Observable in `continuum_snapshot.json` | **Operational / Primitive** (`h+3` lightly exercised) |
| 11 | Retrospective revision without rewiring truth | `retrospective_revise_and_branch()` (`credit_weight` walk) | **Yes** (`183` rev/run) | **Yes** (`FULL` beats `NO_RETRO` on `trjMd +0.020`, `trjRv +0.023`) | Adjustable (`enable_retrospective`, `set_law`) | **Operational / Primitive** (threshold `0.45` still over-fires on reversals) |
| 12 | Alternative continuation branching | `branched_from_act_id` new `Trajectory` | **Yes** (`183` branches/run) | **Partial** (branches created; downstream selection still simple) | Observable (`alternative_branches`) | **Primitive** |
| 13 | Dynamic growth, local dim expansion, shadow maturation | `continuum_morpho.hpp` (`N_0=6`, Oja `2->6D`, shadow gate) | **Yes** (`30` dimExp, `lDim=5.06`) | **Yes** (`NO_MORPHO` drops `trjH2 -0.052`, `trjMd -0.061`, `effRank 3.25->2.13`) | Adjustable (`freeze_morphology`) & live UI panel | **Operational** |
| 14 | Split, predictive-equivalence merge, versioned `NodeRemap`, dormancy | `morphogenetic_step()` (`MERGED_TOMBSTONE` + `resolve_node_id`) | **Yes** (`29` splits, `31` merges/remaps) | **Yes** (zero dangling historical refs; `0` noise bloat) | Observable (`recent_remaps`, node counts in UI) | **Operational** |
| 15 | Overlapping fluid regions & heterogeneous laws | `Region[4]`, `law_mix[5]` (`L0..L4`), decoupled `omega`/`tau_sens` | **Yes** | **Weakly coupled** (`FIXED_HOMOG` close on `cond`/`ambig`; laws mainly modulate `ambient_state`/`mod_local`) | Adjustable (`set_law`, `blend_law`, `set_tempo_vs_tau`) & stacked bars in UI | **Primitive** (needs direct `Node`/`SlowManifold` law gating) |
| 16 | Diversity preservation, rare-exception protection, anti-collapse | `fatigue`, `meta_tag`, `ExceptionEntry`, bounded norms | **Yes** (`rare=0.999`, `divEnt=1.06`, `weight_norm` bounded) | **Yes** (`0.0` noise bloat; `100%` finite across `11.1M` ticks) | Observable (`diversity_entropy`, `weight_norm`, `finite_ok`) | **Operational** |
| 17 | Endogenous quiet activity & consolidation | `endogenous_quiet_step()` (stratified replay + recombination + `SlowManifold`) | **Yes** (`100–250` recomb/run) | **Yes** (post-fix `FULL` beats `NO_QUIET` by `+0.029` `compHO`, `+0.077` `revAd`; real `DINOv2` `+0.102` `qCmpGn`, `+0.093` `qSnGn`, `+0.089` `pst20`) | Adjustable (`enable_quiet_endogenous`, `freeze_plasticity`) | **Operational** (improved live via diagnostic audit!) |
| 18 | Extensible replaceable `OrganPort`s | `OrganPort[6]` (`SENSORY`, `ASSOCIATIVE`, `EXPRESSIVE`) | **Yes** (`270` consults, `509` emits, `80%+` silence) | **Weakly coupled** (`NO_ORGANS` drops `trjH2 0.624->0.436`, but `last_proposal`/`trust_weight` not yet wired into `predict`) | Adjustable (`attach_organ`, `detach_organ`) & live UI table | **Primitive** (needs proposal fusion into `predict`) |
| 19 | Hardware-localized sparse segments & GPU bridge | `PhysicalSegment[16]` + async `SegmentMessage` (`29.7k` msgs/run) + Metal/CUDA `HTLF` engines | **Yes** (CPU segments in `ContinuumCore`; Metal/CUDA in `so19_htlf_*`) | **Yes** (`100%` msg delivery; `393x–401x` CPU sparse speedup, `6.91 MT/s` CUDA `plasticity_on`) | Observable (`seg_messages_sent/delivered`) | **Operational (CPU); GPU port of full `ContinuumCore` is next-campaign work** |

### 1.2 `ContinuumCore` Post-Fix `n=8` Surgical Causal Ablation Summary (`130901..130908` + Real `DINOv2` `130911..130914`)
From [so19_continuum_causal_audit.json](results/so19_continuum_causal_audit.json) (`100%` finite across all 8 arms × 8 seeds):

| Arm | `cond` | `ambig` | `cmpHO` | `trjH2` | `trjMd` | `trjRv` | `rare` | `revAd` | `unflp` | `pstNs` | `nodes` | `effRank` | `divEnt` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`FULL_CONTINUUM`** | **0.922** | 0.708 | **0.691** | 0.624 | **0.746** | **0.849** | 0.999 | **0.487** | 0.948 | 0.946 | 9.9 | **3.25** | 1.06 |
| `NO_SPATIAL_ATTN` | 0.922 | **0.635** | 0.689 | 0.601 | 0.800 | 0.820 | 0.999 | 0.582 | 0.946 | 0.944 | 9.8 | 3.10 | 1.05 |
| `NO_RETROSPECTIVE` | 0.927 | 0.712 | 0.697 | 0.731 | 0.726 | 0.826 | 0.999 | 0.487 | 0.950 | 0.949 | 9.6 | 3.21 | 0.95 |
| `NO_MORPHOGENESIS` | 0.920 | 0.702 | 0.704 | **0.572** | **0.685** | 0.881 | 1.000 | 0.556 | 0.941 | 0.934 | 6.0 | **2.13** | 1.51 |
| `NO_QUIET_ENDOGENOUS` | **0.894** | 0.735 | **0.662** | 0.700 | 0.824 | 0.866 | 0.999 | **0.410** | 0.938 | 0.938 | 9.6 | 2.98 | 1.14 |
| `ZERO_MODULATION` | 0.922 | 0.739 | 0.701 | 0.623 | 0.802 | 0.832 | 0.999 | 0.574 | 0.944 | 0.944 | 9.2 | 3.11 | **0.89** |
| `FIXED_HOMOG_LAWS` | 0.917 | 0.726 | 0.694 | 0.736 | 0.790 | 0.881 | 0.997 | 0.532 | 0.951 | 0.947 | 9.6 | 2.96 | 1.05 |
| `NO_ORGANS` | 0.922 | 0.708 | 0.689 | **0.436** | 0.798 | 0.845 | 0.999 | 0.553 | 0.950 | 0.948 | 9.0 | 3.19 | 1.02 |

- **Real `DINOv2-ViT-S/14` CIFAR-100 Unseen Photos (`n=4`, `130911..130914`, `0.0` noise bloat, `100%` finite):**
  - `FULL_CONTINUUM` (post-fix): `seenU=0.730`, `unflp=0.810`, `pstSn=0.685`, **`qCmpGn=+0.102`** (`0.110 -> 0.211`), **`qSnGn=+0.093`**, **`pst20=0.310`** vs `NO_QUIET_ENDOGENOUS` (`qCmpGn=-0.001`, `qSnGn=-0.005`, `pst20=0.221`).

---

## §2. Vivarium v2 Infrastructure, RAM-First Telemetry & Multi-Host `ContinuumCore` Live Verification

- **Safety & Preservation:** All frozen SO-18 sources (`so18_vivarium_common.hpp` SHA-256 `45254f1e...`), binaries, and 20 lineages remain completely untouched. New [so19_vivarium_common.hpp](src/so19_vivarium_common.hpp) has **zero `remove_all` calls**, uses `mkdtemp` scratch isolation, and refuses nonempty/registered dirs (including trailing-slash normalization). Both `vivarium_v2 control` and `vivarium_v2 steer` (and HTTP `POST /api/control`) strictly block mutations on `role=reference` individuals (`403 Forbidden` / `--allow-reference` guard).
- **Go Test Suite:** **`12/12` PASS** (all 5 SO-18 tests + 7 v2 tests including `TestV2SteerReferenceGuardAndValidation`, `TestV2FastTailDoesNotReadHistoricalChunks`, `TestV2ContinuumSnapshotInspectAndOrganControl`).
- **Live Multi-Host `ContinuumCore` Run ([so19_continuum_vivarium_live.json](results/so19_continuum_vivarium_live.json)):**
  - `6/6` living individuals (`continuum_ref_130801..130802` M5 Pro, `130811..130812` x299, `130821..130822` Lenobox) completed `11,102,678` ticks (`finite_ok=true`, `0` watchdog faults, `0` dropped telemetry, `8.69x` gzip compression).
  - Live non-disruptive forking on M5 Pro (`continuum_ref_130801` PID `72034` unchanged): `ctrl` (`primary=0.7430, edges=279`) vs `law` (`set_law=pred_code + freeze_morphology`: `primary=0.7047, edges=308`) vs `organ` (`set_modulation + set_tempo_vs_tau=1.5 + attach_organ assoc_v2 + detach_organ expressive`: `primary=0.8157, eff_rank=3.3428`, port 2 detached, port 3 active).
  - **Cross-Host `SC19V2` Restore (`x299 -> Lenobox` & `M5 Pro`, `+5,000` ticks):** `x299 -> Lenobox` **`0.0` byte-exact SHA-256 match** (`faebeebd...`); `x299 -> M5 Pro` identical `nodes=20, edges=164, eff_rank=1.835439, primary=0.900619, rng_state_sha256`.

---

## §3. Prospective Sealed `n=16` Confirmations (Tracks 1 & 2, Freeze `3d9436a`)

Prior to freezing [configs/so19_confirmation_spec.json](configs/so19_confirmation_spec.json), Independent Adversarial Critics 1 & 2 audited all code and caught 9 pre-freeze defects (`D004`, `D005`), all repaired and re-verified before running any `1301xx` or `1302xx` seed.

### 3.1 Sealed Track 1 — Unified Morphogenetic v2 (`n=16`, `130101..130116`, [so19_track1_unified_sealed_1301xx.json](results/so19_track1_unified_sealed_1301xx.json))
- **`H-T1.1` PASS:** `TCAM_MGPG_HYBRID` simultaneously cleared every floor (`cond=0.995`, `ambig=0.986`, `comp_ho=0.743`, `traj_h2/mid/rev=1.000/1.000/0.975`, `rare=1.000`, `rev_adapt=0.999`, `unflip=0.995`, `post_noise=0.994`, `fam_dN=0.0`, `noise_dN=0.0` at `49.6` nodes). Every baseline failed on multiple axes (`FLAT_KNN` `revAd=-1.000`, `famdN=+112`; `VANILLA_GNG` noise bloat `+10.5`, `trjH2=0.448`; `FIXED_BILINEAR` `ambig=0.396`, `trjMd=0.296`, `postNs=0.247`; `GRU_ONLINE` `cond=0.601`, `compHO=0.406`, `postNs=0.499`; `BAYES_SMOOTHER` noise bloat `+38.0`).
- **`H-T1.2` PASS:** Causal ablations confirmed necessity (`HYBRID_NO_REVERSE`: `trjRv 0.975->0.726`, `revAd +0.999->-0.625`; `HYBRID_NO_CONSOL`: `cmpHO 0.743->0.625`).
- **`H-T1.3` PASS:** Pure empirical `rare_p1=0.032` (true `0.03`) alongside `rare_prio=0.750` (`prio_vs_prob_sep=+1.338`) with zero hardcoded priors/clamps.
- **`H-T1.4` PARTIAL / STRONG POSITIVE:** Under strict parity (`4 updates/tick, lr=0.012, REPLAY_CAP=1792`), `TCAM_MGPG_HYBRID` `SILENT_ACTIVE` achieved `yield_comp=+0.0686` (`>=+0.05` PASS) and `yield_acq=+0.0746` (`0.0054` below `+0.08` floor, reported honestly), beating ALL 5 controls including `FILTERED_PRIORITY_REPLAY` (`+0.0534`, `+0.0661`).
- **Honest negatives preserved:** `MGPG_V2` alone trailed `FILTERED_PRIORITY_REPLAY` in Phase D (`+0.0388 vs +0.0551`); under symmetric LRs, `HTLF_V2` `LEARNED_GATE` starved `g_l3` during Phase B (`comp_ho=0.530 vs 0.668 HOMOG_FAST`).

### 3.2 Sealed Track 2 — Stage 4 Real Cached `DINOv2-ViT-S/14` CIFAR-100 Unseen Photos (`n=16`, `130201..130216`, [so19_track2_stage4_sealed_1302xx.json](results/so19_track2_stage4_sealed_1302xx.json))
- Disjoint 84-class unsupervised PCA (`0` class/image overlap, manifest [configs/so19_real_organ_manifest.json](configs/so19_real_organ_manifest.json)).
- **`H-T2.1` PASS:** `TCAM_MGPG_HYBRID` (`SeenUnP=0.7654`, `Ambig=0.6841`, `Rare=0.9979`, `PrioSep=+1.2328`, `RevAd=0.8201`, `PostSn=0.7996`, `NBloat=0.0`) and `TCAM_V2` (`SeenUnP=0.8038`, `Rare=0.9964`, `RevAd=0.8470`, `PostSn=0.8296`, `NBloat=0.0`) cleared all floors while baselines failed single axes (`FLAT_KNN` `RevAd=0.0775`, `VANILLA_GNG` bloat `+11.0`, `FIXED_BILINEAR` `PostSn=0.5187`).
- **`H-T2.2` PASS:** Under strict parity (`4 updates/tick, lr=0.010, REPLAY_CAP=1792`), `TCAM_MGPG_HYBRID` `SILENT_ACTIVE` achieved **`SeenGn=+0.0486`**, **`CompGn=+0.2267`**, and **`YldAcq=+0.2157`**, beating `FILTERED_PRIORITY_REPLAY` on all three axes (`+0.0039`, `+0.2191`, `+0.2128`), crushing `PAUSED/FROZEN` (`0.0`) and `SHUFFLED` (`-0.0780/-0.0153`), and beating `UNIFORM_REPLAY` on `SeenGn` (`+0.0486 vs -0.0045`) and `YldAcq` (`+0.2157 vs +0.2053`; `UNIFORM_REPLAY` edged `CompGn` by `0.005`).

---

## §4. Hardware-Friendly Tiled Locality & GPU Scaling ([so19_gpu_locality_scaling.json](results/so19_gpu_locality_scaling.json))

- **Full-State CPU↔GPU Numerical Parity (`T=200, NT=64, B=16`, `2,164,608` floats + `1,632` ints):** `0 / 1,632` int mismatches and `max_abs_diff <= 2.46e-7` across M5 Pro Metal (`so19_htlf_metal.mm`), x299 RTX 3080 Ti (`cuda:0`), and RTX 3060 (`cuda:1`, `so19_htlf_cuda.cu`) for both `inference_only` and `plasticity_on`.
- **Honest Pareto Frontier (`N=512..65,536`, `K_ACTIVE=4`, `per_tile_bytes=8080`, `0.24%` active at `N=65,536`):**
  - `B=1`: M5 Pro CPU 1T (`6.84 us` inf / `7.88 us` plast) beats GPU (`40–90 us` launch-bound) and achieves `393.1x` speedup over Dense (`400.6x` Lenobox, `394.2x` x299).
  - `B=256, N=65,536` (`4.23 GB` alloc / `10.2 MB` active): RTX 3080 Ti hits **`11.24 MT/s`** (`91.1 us`, `7,700x` vs Dense) inference and **`6.91 MT/s`** (`148.3 us`, `4.2x` vs CPU 8T, `21.9x` vs CPU 1T) with full online plasticity; M5 Pro Metal hits **`6.29 / 4.26 MT/s`**.

---

## §5. Preserved Track 4 Cohorts (`~1.55h`) & Concrete Next Scientific Direction

- **Track 4 Preserved Evidence ([so19_live_fork_interventions.json](results/so19_live_fork_interventions.json), `D011`):** All 12 reference individuals (`SO19_HYBRID_V2` M5 Pro `362–419M` ticks, `SO19_MGPG_V2` x299 `109–158M` ticks, `SO19_HTLF_V2` Lenobox `157–158M` ticks; `>2.88B` combined ticks) ran cleanly with `0` watchdog faults, `10.56x` gzip compression (`32.7 MB` across 3 hosts at 1h), 6 live forks with dynamic controls, `x299 -> Lenobox` `0.0` byte-exact restore, and clean checkpoint-stop at `~1.55h` to focus the fleet on `ContinuumCore`.
- **Immediate Next Research Leverage Inside Vivarium v2 (on the SAME `ContinuumCore` medium, no new simulator!):**
  1. Wire `OrganPort::last_proposal` + `trust_weight` directly into `predict_detailed()` and test live organ swap/corruption on forks.
  2. Couple `Region::law_mix` directly into `Node` plasticity, `SlowManifold` gating, and retrospective thresholds so regional law differentiation exerts direct predictive leverage.
  3. Tune/learn `retro_error_threshold` to separate genuine shared-prefix contradictions from routine contingency reversals.
  4. Port `ContinuumCore`'s `PhysicalSegment` loop onto the verified Metal/CUDA warp-per-tile backend for large-scale batched population development.

---

## §6. Post-Review Architectural Foundation — `ContinuumCore v2` (CPU + CUDA + Metal, Uncompiled / Unexecuted)

> **STATUS NOTICE (`[STAGE 0 BOUNDED OPERATIONAL VERIFICATION PASS — SCRATCH INDIVIDUALS ONLY]`):**  
> All earlier verified scientific results in **§1–§5** above belong strictly to commits **`3d9436a`** (prospective freeze) and **`4d74e5e`** (`ContinuumCore v1`, Tracks 1–4, Vivarium v2 verification, and fixed-tile `HTLF` GPU benchmarks). Under explicit owner authorization (`D019`), **`ContinuumCore v2` (`so19::continuum::v2`, `M07_CONTINUUM_CORE_V2`) has passed bounded Stage 0 compilation and deterministic scratch operational verification across CPU (M5 Pro), NVIDIA CUDA (x299 RTX 3080 Ti), Apple Metal (M5 Pro, 10/10 MSL 3.0 kernels, 42 ABI `static_assert`s), and Vivarium v2 Go (`go test ./...`)**, recorded in [so19_continuum_v2_verification.json](results/so19_continuum_v2_verification.json). **Explicit non-claims:** cross-backend step-for-step `1e-4f` numeric trajectory identity (`CPU == CUDA == Metal`) is NOT yet verified/claimed, no extensive throughput benchmarks or long-running living individuals were run, and historical `HTLF` GPU measurements (§4) are explicitly **not** attributed to `ContinuumCore v2`.

Following PI Reviews 1–4, the `ContinuumCore` architecture was upgraded and unified on disk into a paged, canonically aligned multi-backend foundation documented in [CONTINUUM_ARCHITECTURE.md](CONTINUUM_ARCHITECTURE.md) and grounded in [geometric-trajectory-fields-and-weak-forks.md](../../ideas/geometric-trajectory-fields-and-weak-forks.md):

1. **Runtime-Extensible Paged SoA Arenas, Disjoint IDs & `DomainOwnership` ([continuum_arena.hpp](src/continuum/continuum_arena.hpp), [backend_interface.hpp](src/continuum/backends/backend_interface.hpp)):**
   - Replaces `v1` fixed compile-time arrays (`MAX_NODES=192`, `MAX_ACTIVATIONS=4096`, `MAX_TRAJECTORIES=256`, `K_HORIZONS=3`) with `ResourceBudget`-governed SoA pages (`NodePage`, `ActivationPage`, `TrajectoryPage`, `EdgePage`, `ColdSummaryPage`, `DimGroupPage`; while keeping `MAX_REGIONS_V2=8` and `MAX_SEGMENTS_V2=32` as explicit bounded upper caps with dynamic `seg_extra_node_pages` overflow).
   - Enforces generation-checked `Handle64` / `O(1)` open-addressing `IdMapTable`s, disjoint even/odd host/device logical ID allocators (`next_host_logical_id += 2`, `next_device_logical_id += 2`), explicit `DomainOwnership` (`HOST`, `DEVICE`, `COHERENT_SHARED` + version counters), immutable historical visit identity (`orig_node_logical_id`, `orig_geom_version`) separate from `NodeRemapRecord`, and hot/cold reclamation with `HFLAG_PINNED_EXCEPTION`.
2. **PI Review #4 End-to-End Integration Fixes (Blockers #1–#4) & Canonical Multi-Backend Semantics ([continuum_canonical_ops.hpp](src/continuum/continuum_canonical_ops.hpp), [continuum_math_common.hpp](src/continuum/continuum_math_common.hpp), [continuum_v2_engine.hpp](src/continuum/continuum_v2_engine.hpp), [so19_vivarium_continuum_v2.cpp](src/so19_vivarium_continuum_v2.cpp)):**
   - **Blocker #1 (Real End-to-End Device Ingress & Grounding):** `SensoryIngressPacket (has_input=1)` executes native projection (`sc_canon_project_obs_to_z`), segment/node routing, and trajectory select/create directly on CPU/CUDA/Metal, allocating a real `Activation` (`STAGE_INGESTED`) + uncommitted `PendingPrediction` + `READOUT_PENDING` slot and returning `IngressResult` (including actual `IngressResult::accepted` on `has_consequence=1` grounding).
   - **Blocker #2 (Strict Exact Correlation & Two-Phase Grounding/Plasticity Handoff):** `sc_canon_pending_pred_matches` enforces strict exact `event_correlation_id` matching (zero fallback when supplied), `pred_committed == 1`, `consumed == 0`, non-imagined provenance, and `accept_window`. `OP_HIST_ATTN_DEREF` commits `pp.y_pred` + `pp.pred_committed = 1`; external `ground_sensory_outcome` sets `pp.consumed = 1`, `pp.learning_pending = 1`, write-once `OBSERVED` `y_outcome` + immutable `m_snap` (`ACT_FLAG_GROUNDED`), and `STAGE_GROUNDED`; `OP_PLASTICITY_GEOM_UPD` clears `pp.learning_pending` and sets `STAGE_PLASTICITY_DONE`.
   - **Blocker #3 (Transaction-Scoped Readout Table & Genuine 2-Step Horizon):** Replaced global `last_readout` publication gating with `ContinuumV2State::readouts[READOUT_TABLE_CAP]` keyed by `(event_correlation_id, act_logical_id)` (`ReadoutStatusV2::{READOUT_EMPTY, READOUT_PENDING, READOUT_READY}`), genuine 2-step `y_horizon2` (`has_horizon2 = 1` only when genuinely computed), and `IContinuumBackend::query_prediction_readout(...)` (surfacing `READOUT_PENDING` for explicit resume if bounded work has not yet reached `STAGE_HIST_DONE`).
   - **Blocker #4 (Explicit Scheduler Dependency-Stage Enforcement):** Added `StageMaskV2` (`STAGE_INGESTED`, `STAGE_GEOM_DONE`, `STAGE_HIST_DONE`, `STAGE_PROP_DONE`, `STAGE_GROUNDED`, `STAGE_PLASTICITY_DONE`) on `ActivationPage::stage_completed_mask`, `WorkItem::{dep_stage_required, event_correlation_id}`, and `WorkBatchHeader::stage_phase` so batches never span different causal stage phases (`0=geom -> 1=hist/pred -> 2=propagate/eval -> 3=plasticity`).
   - **Single Transition Contract:** CPU, CUDA, and Metal share `continuum_canonical_ops.hpp` (`sc_canon_multigroup_dist2`, `sc_canon_predict_geometry_with_transition` with `Edge::delta_z`, `sc_canon_slow_manifold_eval`, `sc_canon_update_region_mod_and_laws` over all 6 `mod_local` dims + law-logit adaptation, `sc_canon_next_ready_time`, `sc_canon_eval_weak_fork_decision`, `sc_canon_project_obs_to_z`, and `sc_canon_pending_pred_matches`).
3. **Three Unified Backends, Resident Chain & Quiet Maintenance Boundary ([backend_interface.hpp](src/continuum/backends/backend_interface.hpp)):**
   - `IContinuumBackend`, `BackendPlacementTable` (`allow_silent_cpu_fallback = false`), and `EquivalenceContract` (`single_step_f32_tol = 1e-4f`, `multi_step_f32_tol = 5e-3f`, `deterministic_reduction = 1`) unify:
     - **CPU Reference:** [backend_cpu.hpp](src/continuum/backends/backend_cpu.hpp) (`CpuContinuumBackend`)
     - **CUDA (`sm_86`):** [backend_cuda.hpp](src/continuum/backends/backend_cuda.hpp) + [backend_cuda.cu](src/continuum/backends/backend_cuda.cu) (`CudaContinuumBackend`, persistent discrete VRAM `CudaDeviceArenaView`, `DirtyPageTracker`, `PinnedStagingBuffers`, bounded `ingest_event_to_device`, `query_prediction_readout`, `execute_resident_chain`, dedicated `k_cuda_weak_fork_eval`, device-resident `commit_deltas_resident`, `query_next_ready_time`)
     - **Apple Metal:** [backend_metal.hpp](src/continuum/backends/backend_metal.hpp) + [backend_metal.metal](src/continuum/backends/backend_metal.metal) + [backend_metal.mm](src/continuum/backends/backend_metal.mm) (`MetalContinuumBackend`, `PRIVATE_HOT_WITH_SHARED_RING` / `UNIFIED_SHARED_ZERO_COPY`, variable `[[threads_per_simdgroup]]`, `enable_fast_math = false` default, dedicated `k_metal_weak_fork_eval`, device-resident `k_metal_commit_deltas` / `encode_commit_deltas_pass`, bounded `k_metal_ingest_sensory_event`, `query_prediction_readout`, `execute_resident_chain`, `query_next_ready_time`)
   - **Quiet Boundary:** `query_next_ready_time()` + explicit host quiet maintenance boundary handle `OP_QUIET_CONSOLIDATE` (`SlowManifoldV2` Adam + `ColdSummaryPage` archival) without `PLACEMENT_VIOLATION` or silent fallback.
4. **Coherent `SC19V3`, Non-Mutating `SC19V2 -> SC19V3` Import & Recommended Bounded Next Gate ([continuum_v2_serialize.hpp](src/continuum/continuum_v2_serialize.hpp), [so19_vivarium_continuum_v2.cpp](src/so19_vivarium_continuum_v2.cpp)):**
   - `ContinuumV2Runtime` calls `engine.sync_for_host_boundary()` before `serialize_core()` / `serialize_morpho()` or `write_snapshot()`, ensuring GPU-created pages, `IdMapTable`s, frontier, regions, stats, and `next_device_logical_id` are 100% host-coherent. `SC19V3` serializes `quiet_cursor`, `next_host_logical_id`, `next_device_logical_id`, `ownership` (`DomainOwnership`), `readouts` / `last_readout`, updated `PendingPrediction`/`WorkItem`/`AccountingStats`, and supports zero-reset `migrate_and_restore_v3`.
   - Non-mutating `import_sc19_v2_to_v3(v2_ckpt_path, out_v3, report)` (wired to `--import-v2-ckpt <path>`) verifies `SC19V2` (`schema_version=2`) SHA-256 envelopes read-only, imports `Node`s, `Activation`s (preserving immutable `orig_node_logical_id`, `y_outcome`, `m_snap`, `h_carry`), `Trajectory`s, directed `Edge`s, `NodeRemap`s, `Region`s (`omega -> omega_phase`), `SlowManifold`, `OrganPort`s, and `Rng`, and records exact imported counts + unavoidable defaults in `V2ImportReport`. `OrganPortV2` live external feeds and single-individual multi-GPU sharding remain explicitly deferred.
   - **Bounded Stage 0 Operational Verification Results ([so19_continuum_v2_verification.json](results/so19_continuum_v2_verification.json), `D019`):**
     - **CPU (M5 Pro, `clang++ -std=c++20`):** `qualify` 300t PASS (`finite_ok=true`, `nodes=57`, `edges=83`, `activations=719`, `trajectories=512`, `weak_forks=347`, `primary_metric=0.4666`, `0` drops); `test-recovery` **11/11 PASS**; `verify-parity` 2000t **bit-exact PASS** (`fde1cd8b...`, 2-hop, 3-hop, `--no-telemetry`, `--no-ckpt`).
     - **CUDA (x299 RTX 3080 Ti, `nvcc -arch=sm_86 --fmad=false`):** `qualify` 300t PASS (`finite_ok=true`, `nodes=19`, `edges=42`, `activations=270`, `trajectories=81`, `weak_forks=12`, `primary_metric=0.7330`, `0` drops); `test-recovery` **11/11 PASS**; `verify-parity` 2000t **bit-exact PASS** (`4b24d4cf...`, 2-hop, 3-hop, `--no-telemetry`, `--no-ckpt`).
     - **Metal (M5 Pro, `clang++ -ObjC++` + 10/10 MSL 3.0 kernels + 42 ABI `static_assert`s):** `qualify` 300t PASS (`finite_ok=true`, `nodes=52`, `edges=127`, `activations=1228`, `trajectories=93`, `weak_forks=72`, `primary_metric=0.4321`, `0` drops); `test-recovery` **11/11 PASS**; `verify-parity` 2000t **bit-exact PASS** (`ece61274...`, 2-hop, 3-hop, `--no-telemetry`, `--no-ckpt`).
     - **Vivarium v2 Go (`go test -v ./...`):** **PASS** (`22.2s`).

## 7. Final Bounded Operational Characterization (`D020`, `results/so19_continuum_v2_characterization.json`)

1. **Cross-Backend Semantic Reconciliation ([so19_continuum_v2_probe.cpp](src/so19_continuum_v2_probe.cpp)):**
   - Repaired **8 genuine operator inconsistencies** across `backend_cpu.hpp`, `backend_cuda.cu`, `backend_metal.metal`, and `backend_metal.mm` (node routing threshold, uncanonical CPU ingest `SegmentMessageV2`, Metal consequence `region_id=0` double phase rotation, Metal `drain_proposals()` double-commit sprouting, CUDA rogue `tp.z_head` overwrite, 3 divergent `OP_HIST_ATTN_DEREF` prediction formulas, `OP_PLASTICITY_GEOM_UPD` modulation args, and CUDA `det=1` wave serialization).
   - **`isolated_1step` `max_abs_diff`:** CPU vs CUDA dropped **`0.5084 -> 3.00e-8`**; CPU vs Metal dropped **`0.2810 -> 8.90e-8`**; Metal vs CUDA dropped **`0.2274 -> 9.40e-8`** (>1,000x inside `EquivalenceContract::single_step_f32_tol = 1e-4f`).
   - **Earliest remaining 10-step divergences (legitimate scheduling/online-stats, no artificial long-term parity forced):** Ticks 1–3 exact (`6.0e-8`) CPU↔Metal (Tick 4 diverges on `OP_FRONTIER_PROPAGATE` recurring `ready_time` cadence); Ticks 1–5 exact (`6.0e-8`) CPU↔CUDA (Tick 6 `3.15e-3` priority diff from host-only `mag_stats.zscore`, Tick 9 structural divergence from same cadence rule). All 3 core binaries re-verified PASS on `verify-parity` (4/4 bit-exact) and `test-recovery` (11/11).
2. **Whole-Medium Scaling Across 6 Private Hardware Targets (`256`, `2,048`, `8,192`, `16,384` nodes):**
   - **M5 Pro CPU:** `0.022 -> 0.360 -> 4.588 -> 16.20 ms/tick` (`534k -> 634 ops/s`, 727x slowdown over 64x nodes due to $O(N)$ segment scans).
   - **Lenobox CPU (12-core):** `0.049 -> 0.687 -> 7.434 -> 23.30 ms/tick` (`248k -> 436 ops/s`).
   - **x299 CPU (i9-10920X):** `0.189 -> 1.027 -> 7.228 -> 20.02 ms/tick` (`63.8k -> 508 ops/s`).
   - **M5 Pro Metal (`det=0`):** `7.83 -> 13.20 -> 17.97 -> 23.10 ms/tick` (**only 2.95x slowdown over 64x nodes**, already crossing over Lenobox CPU at 16,384 nodes despite `11.5 GB` of full-arena syncs).
   - **x299 RTX 3080 Ti (`det=0`):** `1.92 -> 6.63 -> 27.63 -> 54.52 ms/tick`; **RTX 3060 (`det=0`):** `2.03 -> 7.02 -> 31.02 -> 60.25 ms/tick` (within 10% of 3080 Ti, proving PCIe full-arena sync saturation rather than SM compute saturation).
   - **Deterministic vs Parallel (`det=1` vs `det=0`):** `det=0` preserves all causal invariants (`finite_ok`, `0` drops, immutable `m_snap`, `100%` pred/ground) and accelerates Metal `1.44x` on `small` (`7.83` vs `11.27 ms/t`) and `1.23x` on `medium` (`13.20` vs `16.27 ms/t`).
   - **Actionable SO-20 Architectural Lever:** Coalesced / dirty-page incremental morpho commits (eliminating per-tick full-arena H2D/D2H syncs) + higher-occupancy multi-trajectory batches will shift the CPU→GPU crossover from ~16k–32k nodes down to ~1k–2k nodes.

## 8. Final Foundation Phase: Native Device-Resident Rewrite & ~10-Minute Integrated Stress Probes (`D021`–`D022`, `results/so19_foundation_stress_probes.json`)

> **Evidence Scope:** Exploratory foundation stress probes on scratch individuals under [PR #86 Amendment `7742123946`](https://github.com/olostan/SynapticContinuum/pull/86#issuecomment-7742123946) — **not** a new sealed scientific qualification. All frozen SO-18 sources and sealed SO-19 (`3d9436a`/`4d74e5e`) artifacts remain untouched.

1. **Five Native Device-Resident Architectural Upgrades (CPU, CUDA & Metal):**
   - **$O(1)$ Spatial & Graph Locality:** Bounded per-node outgoing-edge cache (`out_edge_ids[64][8]`), per-segment 4-bit learned-geometry LSH (`lsh_planes`, `lsh_buckets[16][8]`), canonical `sc_canon_salience_zscore`, and `IdMapTable::insert` tombstone compaction (`tomb_probes > 32`, fixing the Wave-1 CPU `gen=119,465` saturation failure).
   - **Device-Resident Local Morphogenesis (`NATIVE_DEVICE`):** `k_cuda_commit_morpho_local` and `k_metal_commit_morpho_local` commit `SPROUT`, `EDGE`, `PRUNE`, `PIN`, `SPLIT`, and `EXPAND_DIM` directly on GPU with race-free `IdMapTable` and page-allocation locks (host fallback only on page growth / `MERGE`).
   - **Device-Resident Quiet Consolidation (`NATIVE_DEVICE`):** 256-thread parallel `k_cuda_quiet_consolidate` and `k_metal_quiet_consolidate` execute `SlowManifoldV2` updates & archival directly on GPU.
   - **Compact Telemetry & Live Control Deltas:** `CompactSummaryV2` (`1,856 B`, `query_compact_summary`) and `ControlDeltaPacket` (`448 B`, `apply_control_delta` incrementing `law_version` and syncing `law_logits` on-device) eliminate per-observation full-arena syncs.
   - **Native Asynchronous GPU Execution:** CUDA `cudaGraphExec_t` single-launch multi-wave quantum/chain capture + full-SM occupancy (`sm_count * 8` blocks) + zero hot-path summary scan (which previously caused `100% gpu_util / 0% mem_util` single-thread stalls); Metal single-`MTLCommandBuffer` W-wave indirect quantum (`SLOT_MORPHO_LOCAL`, `SLOT_QUIET_CONSOL`) + exact host download `used_count`/`active_count` recomputation.

2. **Wave-1 (Before) vs Wave-2 / Wave-2.5 (After) Integrated Stress Probes (`src/so19_stress_probe.cpp`, `seed=230501`, 5-Phase Non-Episodic Timeline):**

| Backend & Scale | Wave | `ops/s` | `ms/step` | Silence1 `ops/s` | Host Syncs | H2D / D2H | Net Growth (`+nodes / +edges`) | `SC19V3` Round-Trip |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **M5 Pro CPU** (8K, 10m) | W1 | `6,933` | `0.199` | `16,227` | `1` | `0 / 0 MB` | `+2,048 / +8,040` | FAIL (`IdMap` tombstones) |
| **M5 Pro CPU** (8K, 10m) | **W2** | **`53,915` (7.8×)** | **`0.122`** | **`115,498`** | **`0`** | `0 / 0 MB` | `+2,048 / +8,040` (`8.88M` acts) | **PASS** (`cont=92`) |
| **M5 Pro Metal** (8K, 10m) | W1 | `3,913` | `11.525` | `3,835` | `92` | `285.8 GB / 295.4 GB` | `+1,990 / +28` | FAIL (`used_count>256`) |
| **M5 Pro Metal** (8K, 10m) | **W2.5** | **`6,629` (1.7×)** | **`6.699`** | **`6,285`** | **`2`** | **`60.0 MB` (4,762×↓) / `16.2 GB` (18×↓)** | `+1,396 / +1,156` (**41×** edges) | **PASS** (`cont=632`) |
| **x299 RTX 3080 Ti** (8K, 10m) | W1 | `131.4` | `19.994` | `60.6` | `92` | `untracked` | `+16 / +62` | PASS (`cont=35`) |
| **x299 RTX 3080 Ti** (8K, 10m) | **W2.5** | **`810.0` (6.2×)** | **`1.780` (11.2×)** | **`1,936` (31.9×)** | **`2`** | `3,207 / 3,929 MB` (honest PCIe) | **`+1,927 / +1,379`** (**120× / 22×**) | **PASS** (`cont=35`) |
| **x299 RTX 3060** (32K, 30s) | **W2.5** | **`447.5`** | **`2.708`** | **`1,287`** | **`2`** | `331.7 / 342.1 MB` | `+154 / +121` (`pred_ready=1.0`) | **PASS** (`cont=40`) |

3. **Verified Regressions & Live Vivarium Controls:**
   - All 5 live Vivarium interventions (`ControlDeltaPacket`: law mix, modulation, cadence, freeze mask, unfreeze) applied cleanly without reset across CPU, Metal, and CUDA (`law_version 1 -> 2`).
   - Core regressions **100% PASS**: `CPU test-recovery` (11/11), `CPU verify-parity` (4/4 bit-exact), `Metal test-recovery` (11/11), `CUDA test-recovery` (11/11), `Vivarium v2 Go` (`go test ./...`, 22.05s).
   - RTX 3080 Ti ran stably at `45–62°C` and `324 MiB` VRAM for the full 10-minute run (`1.78 ms/step`, **3.8× faster per step than Metal's `6.70 ms/step`**).

4. **Honest Open Developmental Observations & SO-20 Handoff:**
   - **Metal hot→cold archival trigger:** During the 10-minute Metal probe, `cold_summaries_written = 0`, so once hot `act_pages` saturated (`16,384` slots), `pred_ready_rate` dropped to `0.094` in Phases C–E. Tuning Metal's archival trigger threshold is a clean first target for SO-20.
   - **CUDA silence dynamics & retrieval concentration:** During the 10-minute RTX 3080 Ti probe, `silence1_new_acts = 0` (232K quiet consolidation steps ran without spawning new imagined activations, whereas CPU spawned `1,768,686` acts / `417` forks) and `retrieval_gini` reached `0.888`. Investigating endogenous silence spawning vs. quiet consolidation balance across CPU/GPU is a prime SO-20 scientific question.
   - **Lenobox build note:** `so19_stress_probe.cpp` includes `so19_vivarium_common.hpp` (`zlib.h`), which is not installed on Lenobox; Lenobox CPU scaling remains documented in `results/so19_continuum_v2_characterization.json`.

## 9. GPU-First Continuum Architecture (`ContinuumGPU v3`, `D023`, `results/so19_gpu_first_feasibility.json`, `results/so19_gpu_first_v3_10min_probes.json`)

> **Evidence Scope:** Discriminating architectural feasibility study + exploratory 10-minute GPU-first foundation stress probes under [PR #86 Proposal `7748526868`](https://github.com/olostan/SynapticContinuum/pull/86#issuecomment-7748526868) — **not** sealed scientific qualification. All frozen SO-18 sources and sealed SO-19 (`3d9436a`/`4d74e5e`) artifacts remain untouched.

1. **Discriminating Feasibility Study (72 Runs Across RTX 3080 Ti, RTX 3060 & M5 Pro Metal, `0` Register Spills):**
   - Tested **Design A** (Persistent SIMT, lane vs warp), **Design B** (Spatially Tiled 256-node SRAM Field + versioned mailboxes), and **Design C** (Vectorized SoA + GPU 4-law bucketing) on the identical native fixture ([common_fixture.hpp](src/gpu_first/common_fixture.hpp)), plus **Design D** ([design_d_microprograms_and_hybrid_critique.md](notes/design_d_microprograms_and_hybrid_critique.md)).
   - At **`256K` nodes / `32K` concurrent runnable frontiers**, **Design B won on all three GPUs** with **0 deferred/rejected work**: **RTX 3080 Ti `222.71M trans/s`** (`+72%` vs A, `+81%` vs C), **RTX 3060 `93.58M trans/s`** (`+88%` vs A, `+115%` vs C), **M5 Pro Metal `117.70M trans/s`** (`+15%` vs A, `+65%` vs C). Design B's `256 × 16 × fp16 = 8 KB` tile geometry remains SRAM-resident (`14.9 KB` SMEM) when 256K nodes overflow L2.
2. **Selected Foundation — `ContinuumGPU v3` (Hybrid Design B + Design D):**
   - Implemented cleanly across CUDA ([continuum_v3_cuda.cu](src/gpu_first/continuum_v3_cuda.cu)), Metal ([continuum_v3_metal.mm](src/gpu_first/continuum_v3_metal.mm)), and CPU reference ([continuum_v3_cpu.cpp](src/gpu_first/continuum_v3_cpu.cpp)) sharing [continuum_v3_contract.hpp](src/gpu_first/continuum_v3_contract.hpp).
   - Explicitly resolved both `3898590` functional issues: (a) true self-sustaining endogenous silence (`I_ext=0`) generating billions of new causal activations on CUDA & Metal, and (b) automatic device-side watermark hot→cold `ColdSummaryV3` archival preventing hot-pool saturation on Metal (`65.3M` cold summaries written).
   - Integrated verified Design D 64-bit `MicroProgramV3` law table (`prog_id < 4` fused fast-path + `prog_id >= 4` bounded 16-op warp-coherent GPU interpreter), live `ControlDeltaV3` interventions (incl. hot-swapping custom verified `MicroProgramV3`), and coherent-cut `SC19V4` checkpointing.
3. **10-Minute Integrated Developmental Stress Probes (`600s`, 5 Phases, `SC19V4` Save/Restore/Continuation):**

| Target & Scale | Sustained `trans/s` | Total Transitions (10m) | Silence1 New Acts | Cold Summaries | Growth (`+sprout / -prune`) | Custom Design D Execs | Runtime D2H | `SC19V4` |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **x299 RTX 3080 Ti** (64K / 8K) | **`185.88 M/s`** | **`111.65 B`** | `22.57 B` | `1.03 M` | `+6,455 / -2,122` | `34.10 B` | `1.7 KB` | **PASS** |
| **x299 RTX 3060** (64K / 8K) | **`76.82 M/s`** | **`46.13 B`** | `9.33 B` | `1.03 M` | `+6,708 / -2,219` | `14.20 B` | `1.7 KB` | **PASS** |
| **M5 Pro Metal** (64K / 8K) | **`33.64 M/s`** (`88.8M` burst) | **`19.38 B`** | `6.80 B` | `65.30 M` | `+1.10M / -1.10M` | `6.00 B` | `1.77 MB` | **PASS** |
| **M5 Pro CPU Ref** (8K / 1K) | **`3.74 M/s`** | **`2.24 B`** | `461.7 M` | `2.24 B` | `+914 / -814` | `821.6 M` | `0 B` | **PASS** |

- **GPU Utilization & Thermals (`nvidia-smi`):** RTX 3080 Ti sustained `100% gpu_util / 20–22% mem_util / 260W / 68.5°C / 336 MiB VRAM`; RTX 3060 sustained `100% gpu_util / 24–28% mem_util / 97W / 69.2°C / 189 MiB VRAM` (**2.28×–5.53× faster** than laptop M5 Pro Metal over sustained 10-minute runs, and **171,000×–229,000× faster** than old CPU-shaped v2 CUDA!).
- **Honest SO-20 Developmental Targets:** CUDA showed higher visit concentration (`visit_gini = 0.979 / 0.977`, `geom_eff_rank = 15.40`), whereas Metal's stronger fatigue-driven exploration kept `visit_gini = 0.756` with `geom_eff_rank = 6.47`. Exploring homeostatic diversity vs geometric rank inside Vivarium is ready for SO-20.

## 10. Integrated Semantic Foundation (`ContinuumGPU v3s`, `D024`, `CONTINUUM_V3_SEMANTIC_FOUNDATION.md`, `results/so19_v3s_semantic_foundation.json`)

- **Integrated Architecture:** Preserved GPU-first B+D tiled execution while restoring full SynapticContinuum semantics ([continuum_v3_semantic_contract.hpp](src/gpu_first/continuum_v3_semantic_contract.hpp)): 64-bit `Node/Act/Traj/Pred/Evid/Summary` keys, seqlock generation-safe `HotRef`/`ColdRef`/`ResolveStatus`, multi-tier memory (`HotRing + ProtectedRareStore + 64-bucket semantic LSH ColdSummaryV3S`), hierarchical **EmbeddingGemma-2 Matryoshka-256 fine + 32D SRAM coarse** geometry (`kNN-5 recall = 0.8375`, multilingual EN/UK/ES/JA margin `+0.2371`), 5-source history-steered continuous vector forecasting (`z_hat_h1`, conditional `z_hat_h2`, `env_likelihood != priority`), protected one-shot `PendingPredV3S` grounding, decoupled `cadence/tau/omega`, weak branches, true 2-parent DAG convergence, read-only retrospective reactivation, `NODE_TENTATIVE -> NODE_MATURE -> NODE_PRUNED` + `NodeRemap`, genuine `MicroProgramV3S::code[]` execution, model-independent `OrganPacketV3S` (Qwen organ boundary), and header+payload checksummed `SC19V4S` persistence.
- **Independent Critic Audit & Verification:** All 3 P0 blockers and 4 P1 issues resolved and re-verified: **CPU Ref 16/16 PASS**, **Apple Metal 3.2 11/11 PASS**, **RTX 3080 Ti 11/11 PASS**, **RTX 3060 11/11 PASS**, plus 15-second GPU-resident smokes on real cached `google/embeddinggemma-2` embeddings (`results/so19_v3s_semantic_foundation.json`). Full preservation matrix, claim corrections (`3898590` vs `8a89a01`), and residual risks are recorded in [CONTINUUM_V3_SEMANTIC_FOUNDATION.md](CONTINUUM_V3_SEMANTIC_FOUNDATION.md).
- **Bounded Closure (`D025`, `results/so19_v3s_bounded_closure.json`):** Closed all P0 review items (`7753287954`/`7753673271`/`7753693038`) without rewrite: `SC19V4S v5` atomic POSIX persistence of exact `fp16` fine slabs (`node_z_fine` + `frontier_z_fine` on CUDA, `node_z_fine` on Metal) & source anchors, `prompt_profile_hash` enforcement, previous-wave `HeadSnapshotV3S` causal-only `parent_b`, single atomic `PendingLifecycle` CAS with exact `(target_pred_key, target_horizon)` & ambiguity rejection, non-overwriting protected eviction, monotonic non-aliasing 64-bit keys, headless `--mode live` runner (start → silence → atomic ckpt → resume, zero forced energy or fabricated truth), exact `16K` `RetainedDirEntry` directory + single authoritative dispatcher (`715.4k trans/s` on RTX 3080 Ti at `64K/8K`, `325.1k` on RTX 3060, `971.3k` on M5 Pro Metal, `deferred_ready = 0`), and honest labeling of 32D prediction + 256D contextual retrieval. All acceptance suites remain **100% PASS** (CPU 16/16, Metal 11/11, 3080 Ti 11/11, 3060 11/11).
