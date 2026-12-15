# EXP-0012 SO-19 — Rolling Scientific Decision DAG & Provenance Log

- **Campaign:** EXP-0012 SO-19 — *Developmental Predictive Morphogenesis: Living Heterogeneous Medium & Practical Vivarium*
- **Charter:** [olostan/SynapticContinuum#85](https://github.com/olostan/SynapticContinuum/issues/85)
- **Branch:** `experiment/exp-0012-so19-developmental-morphogenesis` (cut from `origin/main` `25073388c8e8088906e69e4495a790ed4adc0466`, PR #84)
- **Launch Time:** `2026-12-14T17:32:48-08:00` (PST)
- **Operating Envelope:** Target `10–14h` (`03:32–07:32 PST`), Hard Maximum `16h` (`2026-12-15T09:32:48-08:00` PST), final `60–90 min` reserved for reconciliation, audit, preservation & closeout.
- **Verified Fresh Seed Bands (zero prior integer collisions):**
  - Discovery: `230xxx` (`230001..230999`)
  - Prospective Sealed Confirmation: `130xxx` (`130001..130999`)
- **Inherited Gate Status (unchanged at launch):** `G1 PROVISIONAL`, `G2 SCOPED / PROVISIONAL`, `G3 PROVISIONAL`, `G4 PARTIAL`, `G5 OPEN`, `G6 NOT ASSESSED`.
- **Preserved SO-18 Boundary:** All 20 SO-18 individuals (`436/436` checkpoints) and frozen SO-18 sources (`so18_vivarium_common.hpp`, etc.) remain strictly untouched and stopped.

---

## Decision DAG

### `D001` (`2026-12-14T17:42 PST`) — Campaign Initialization, Fleet Health & Multi-Family Discovery Plan
- **Fleet Verification:**
  - **M5 Pro (`macbook64.lan`)**: 18 cores, 64 GiB RAM, 402 GiB free SSD. Healthy, idle. Primary development, rapid C++20 discovery, Metal GPU kernels, and Vivarium v2 host.
  - **x299**: i9-10920X (24t), 60 GiB avail RAM, 200G `/` + 872G `/mnt/work`. `cuda:0` RTX 3080 Ti (11.9 GiB free, 39.4°C, 23W), `cuda:1` RTX 3060 (11.9 GiB free, 29.8°C, 13.8W). NVMe 20.9°C, WiFi 24.0°C (cool garage, healthy, zero active vivarium jobs). Target for CUDA tile-local scaling, parallel CPU sweeps, and real cached organ streams.
  - **Lenobox**: 12t, 28 GiB avail RAM, 414G free `/`. Healthy, idle. Target for cache-locality comparisons, independent confirmation roots, and qualified multi-hour lifetimes.
  - **Gamian**: Excluded per charter.
- **Ideas Considered from `ideas/README.md`:**
  - *Selected for active SO-19 solution discovery:* `trajectory-centric-associative-memory.md` (primary inspiration for Family A `TCAM`: causal event DAG, spatial neighborhood retrieval with deduplication, multi-horizon prediction, modulatory provenance, reverse-message retrospective revision), `developmental-morphogenesis-and-contextual-consolidation.md` (primary inspiration for Family B `MGPG`: minimal-seed growing predictive gas, local dimension expansion, fast/slow complementary consolidation, quiet endogenous yield), `I01/I02/I30/I33/I36` + SO-18 `History × Adaptive Tempo` (primary inspiration for Family C `HTLF`: hardware-friendly cache-resident tiles, overlapping logical regions, heterogeneous local laws with learned gating), and `VIVARIUM.md` RAM-first compressed telemetry & dynamic controls.
  - *Deferred (preserved in index):* `I40/I41` (live cameras/robotics — explicitly unauthorized), live LLM multi-turn chat (`G5` linguistic fluency — out of scope; focus on native nonlinguistic developmental competence and cached vision-organ stream bridge).
- **Shared Progressive World (`src/so19_morpho_world.hpp`):**
  - Strictly nonlinguistic continuous observations (`D_OBS=24`, `D_CTX=12`, `D_OUT=16`), zero hidden IDs/stage clocks/contradiction flags exposed to agents.
  - 4 progressive stages: (1) Conditional `A|C -> B` + absent/ambiguous context + familiar redundancy plateau; (2) Reusable continuous latent factors + held-out compositional combinations `(entity_new, ctx_seen)` & `(entity_seen, ctx_new)`; (3) Delayed disambiguation / retrospective contradiction + 3% rare high-significance exceptions (`4.0x` mag) + context-specific temporal reversals + irreducible noise distractors + genuine `I_ext=0` quiet intervals; (4) Real cached vision-organ activation stream bridge.
- **Parallel Hydrogen Delegation Wave 1:**
  - Worker 1 (`hydrogen_substrate`): Family A (`TCAM`) + `BASE_FLAT_KNN` + `BASE_BAYES_SMOOTHER` on `MorphoWorld`.
  - Worker 2 (`hydrogen_substrate`): Family B (`MGPG`) + `BASE_VANILLA_GNG_PRED` + `BASE_FIXED_BILINEAR` + `BASE_GRU_ONLINE` on `MorphoWorld`.
  - Worker 3 (`hydrogen_substrate`): Family C (`HTLF` tiled heterogeneous law field) + homogeneous/static/sham law controls + CPU cache-locality profiler.
  - Worker 4 (`hydrogen_vivarium`): Vivarium v2 (`SC19V2` scratch-isolated `so19_vivarium_common.hpp`, RAM-first bounded ring + compressed gzip/zstd telemetry, typed dynamic controls, Go supervisor extensions + embedded lightweight HTTP live lab bench).

---

### `D002` (`2026-12-14T17:50 PST`) — Wave 1 Cross-Family Synthesis & Wave 2 Adaptive Refinement Plan
- **Wave 1 Outcomes (all 4 tracks completed cleanly in ~15 min):**
  - **Vivarium v2 (`build/vivarium_v2`, `so19_vivarium_common.hpp`):** `9/9` Go tests PASS (all 5 SO-18 tests + 4 v2 tests), `SC19V2` dynamic-morphology `0.0` byte-exact 2-hop/3-hop parity, observer neutrality, scratch isolation (zero `remove_all` hazard), RAM-first gzip telemetry, typed controls, embedded HTTP live lab bench.
  - **Family A (`TCAM`, `so19_tcam_discovery.json`, `230101..230104`):** `trajH2=1.000`, `trajMd=1.000`, `trajRv=0.906` (`+0.481` vs `NO_REVERSE`), `revAd=1.000` (`+1.094` vs `NO_REVERSE`), `rare=1.000`, `0.0` plateau/noise bloat at `14.5` nodes. Phase D quiet yield: `+0.1502` `compHO` (`0.5217 -> 0.6719`), beating `CONVENTIONAL_REPLAY` (`+0.0460`) by `+0.1042`. *Diagnosed gaps:* `C_xx` covariance drift during noise distractors (`post_noise 0.955 -> 0.898`), linear LMS `compHO` cap, unnormalized `rare_p1=0.993`.
  - **Family B (`MGPG`, `so19_mgpg_discovery.json`, `230201..230204`):** `S1Ambg=0.928` (`pCalErr=0.039`), `Rare=0.993` (`p=0.078` vs `Prio=1.000`), `PostS1=0.947 / PostRr=0.993`, `0.0` plateau/noise bloat. Phase D quiet yield: `+0.1010` `compHO` AND `+0.1281` post-quiet 20-trial acquisition speed (`0.5911 vs 0.4630` paused/frozen). Crushed `BASE_VANILLA_GNG_PRED`, `BASE_FIXED_BILINEAR`, and `BASE_GRU_ONLINE`. *Diagnosed gap:* nearby `F` nodes partially pulled novel compositional queries (`0.592` vs `S`-only `~0.73` and `BASE_FIXED_BILINEAR 0.720`); needs distance-calibrated `F/S` gating + stronger recency-filtered replay control.
  - **Family C (`HTLF`, `so19_htlf_discovery.json`, `230301..230304`):** Constant L1-resident active working set (`29.0 -> 32.3 KB`) across `128 -> 16,384` units (`1.09x` latency growth, **`83.75x`** speedup over dense scan). Emergent regime-conditioned law specialization (`L0` cond `0.617`, `L2` ambig `0.260`, `L1` traj `0.242` with `+0.080` `TrDisc`, `L3` quiet `0.374`), beating `STATIC_HETERO` (`+0.040`) and `SHAM_SWITCH` (`+0.038`). *Diagnosed gaps:* non-reversible `L3` metaplasticity slowed reversal (`S3RevA 0.597 vs 0.642`); tile-local bases capped `S2_Comp_Heldout` at `0.44–0.47`.
- **Wave 2 Parallel Delegation (4 tracks):**
  - `W2-A`: Unified apples-to-apples v2 suite (`src/so19_unified_morpho_suite.cpp`): `TCAM_V2`, `MGPG_V2`, `HTLF_V2`, new `TCAM_MGPG_HYBRID` (combining trajectory DAG + reverse revision with fast/slow bilinear `S` manifold!), plus all 6 baselines and strong `FILTERED_PRIORITY_REPLAY` quiet comparator (`230401..230404`).
  - `W2-B`: Hardware feasibility & GPU scaling: M5 Pro Metal shader (`src/so19_htlf_metal.mm`) + x299 CUDA kernel (`src/so19_htlf_cuda.cu`) + 3-host CPU cache-locality comparison (M5 Pro, Lenobox, x299) with CPU↔GPU parity and honest `B x N` Pareto frontier.
  - `W2-C`: Stage 4 Real Cached Vision-Organ Activation Stream Bridge on x299/M5 Pro (real cached vision features fed through `MorphoWorld` conditional/contextual/rare-exception/quiet protocol).
  - `W2-D`: Vivarium v2 native morphogenetic runtimes (`so19_vivarium_mgpg.cpp`, `so19_vivarium_htlf.cpp`) + cross-compiled `vivarium_v2` (`darwin/arm64` & `linux/amd64`) with full `SC19V2` dynamic-morphology parity and live dynamic controls.

---

### `D003` (`2026-12-14T18:03 PST`) — Wave 2 Complete & Independent Pre-Freeze Adversarial Audit Gate
- **Wave 2 Complete Across All 4 Tracks:**
  - **W2-A (`so19_unified_v2_discovery.json`, `230401..230404`, `n=4`):** `TCAM_MGPG_HYBRID` dominated the full apples-to-apples benchmark (`cond=0.995`, `ambig=1.000`, `cmpHO=0.737`, `trjH2/Mid/Rev=1.000/1.000/0.912`, `rare=1.000` with `rarP1=0.032`/`rarPr=0.980`, `revAd=0.999`, `unflip=0.997`, `famdN=0.0`, `nsdN=0.0`, `postNs=0.995`). Causal ablations confirmed necessity (`HYBRID_NO_REVERSE` -> `trjRv=0.107, revAd=-0.531`; `HYBRID_NO_CONSOL` -> `cmpHO=0.617`). In Phase D (6-arm quiet yield), `TCAM_MGPG_HYBRID` `SILENT_ACTIVE` (`+0.0681` `cmpHO`, `+0.1549` `acq20`) beat ALL 5 controls including strong `FILTERED_PRIORITY_REPLAY` (`+0.0470`, `+0.1413`). Honest negatives preserved: `MGPG_V2` alone failed `trjRv=0.028` and trailed `FILTERED_PRIORITY_REPLAY` in Phase D; `HTLF_V2` fixed `revAd` (`0.775 vs 0.699`) and `cmpHO` (`0.680 vs 0.646`) vs `HOMOG_FAST` with an honest `unflip` tradeoff (`0.690 vs 0.896`).
  - **W2-B (`so19_gpu_locality_scaling.json`):** Exact CPU↔GPU parity (`1.79e-7` to `2.46e-7` max abs diff) across M5 Pro Metal, RTX 3080 Ti (`cuda:0`), and RTX 3060 (`cuda:1`). Honest Pareto frontier: CPU 1T wins at `B=1` (`5.8–6.5 us/tick` vs `40–82 us` GPU launch overhead); GPU wins at `B>=64`, reaching `11.24 M tile/s` (`91.1 us/tick`, `22.1x` vs CPU 8T, `10,786x` vs Dense) on RTX 3080 Ti at `B=256, N=65,536` (`0.24%` active bytes). 3-host CPU cache-locality confirmed (`400x–420x` speedup at `N=65,536`).
  - **W2-C (`so19_stage4_real_organ_discovery.json`, `DINOv2-ViT-S/14` CIFAR-100, `230501..230504`):** Disjoint 84-class unsupervised PCA (`0` class/image overlap). `MGPG_V2` `SILENT_ACTIVE` delivered `+0.1467` held-out unseen-photo compositional gain and `Acq20=0.3004` vs `PAUSED/FROZEN 0.1709` and `REPLAY 0.2299` (honest `-0.0454` seen tradeoff); `HTLF` led morphogenetic rare-photo generalization (`0.8865`).
  - **W2-D (`so19_vivarium_mgpg`, `so19_vivarium_htlf`, `vivarium_v2` arm64+amd64):** `0.0` byte-exact separate-OS-process `SC19V2` parity, `12/12` recovery/control checks, `10.6x–12.4x` RAM-first gzip telemetry compression (`0` drops).
- **Pre-Freeze Gate (Launching Now):**
  - Independent Critic 1 auditing `so19_morpho_world.hpp`, `so19_unified_morpho_suite.cpp`, and `so19_stage4_real_organ.cpp` (checking for leakage, base-rate hardcoding, baseline fairness, Phase D replay fairness).
  - Independent Critic 2 auditing `so19_htlf_*` (Metal/CUDA/CPU) and Vivarium v2 (`so19_vivarium_common.hpp`, `mgpg`, `htlf`, Go supervisor).
  - Parallel Vivarium v2 runtime wrap of winning `TCAM_MGPG_HYBRID` (`src/so19_vivarium_hybrid.cpp`) so all 3 distinct morphogenetic architectures can run live multi-hour cohorts across M5 Pro, x299, and Lenobox.

---

### `D004` (`2026-12-14T18:06 PST`) — Independent Adversarial Critic 1 Verdict (`DO NOT FREEZE YET`) & Immediate Surgical Repairs
- **Critic 1 caught 4 critical pre-freeze flaws (direct `EvalTruth` leakage & Stage 4 PCA split verified CLEAN):**
  1. Hardcoded `freq_ema = 0.03f`, artificial `[0.015, 0.25]` `p_mode1` ceilings, `[0.72, 1.0]` priority floors, and `(mag - 0.5)/3.5` normalization across v2 agents.
  2. Phase D compute/LR/buffer non-parity (`SILENT_ACTIVE` `5 x 0.012` vs `FILTERED_PRIORITY_REPLAY` `4 x 0.010`, `REPLAY_CAP=256` vs `1792`).
  3. Baseline/ablation fairness flaws: Stage 4 `GRUOnlineAgent` `dar[j]` -> `dar[i]` bug (L2834); `BASE_FIXED_BILINEAR` missing `UseTanh=true` & real calibration; `HTLF_SHAM_SWITCH` 12–15x `l3_factor_head` LR nerf.
  4. Stage 4 missing `TCAM_V2`, `HTLF_V2`, `TCAM_MGPG_HYBRID`, `FILTERED_PRIORITY_REPLAY`, and `MGPG_V2` rare-photo centroid freezing (`!nd.is_protected`).
- **Action:** Dispatched two Hydrogen engineers to repair ALL 4 issues in `so19_unified_morpho_suite.cpp` and `so19_stage4_real_organ.cpp`, followed by Critic 1 re-verification BEFORE prospective `130xxx` freeze.

---

### `D005` (`2026-12-14T18:08 PST`) — Independent Adversarial Critic 2 Verdict (`DO NOT FREEZE YET`) & Immediate Surgical Repairs
- **Critic 2 verified CLEAN:** SO-18 sources untouched (`git diff` empty), zero `remove_all` in SO-19, 100% `SC19V2` mutable state serialized in `mgpg` & `htlf` with `0.0` byte-exact parity, explicit GPU syncs present.
- **Critic 2 caught 5 blocking + 2 hardening items:**
  1. `role=reference` guard bypass in `vivarium steer` (`vivarium/commands.go:836-890`).
  2. CUDA `sm_86` warp data race (`src/so19_htlf_cuda.cu:762-763`, missing `__syncwarp()`).
  3. GPU↔CPU parity download/comparison blind spot (omitted `meta_tag`, `elig_prev`, `proto_*`, `g_logits`, `hyst_accum`, `replay_*`, `pkt_*`, `lsh_*`).
  4. Scaling sweeps ran `allow_plasticity=false` without labeling `inference_only` or measuring `plasticity=true`; `8048` vs `8080` `per_tile_bytes` mismatch.
  5. Go UI 2x full-history gzip decompression per 4s poll + uncapped `TimeoutSec` / non-cancellable `waitForAck`.
  6. Hardening: fail closed on unknown `--variant`; strip trailing slash in `is_registered_or_nonempty_dir`.
- **Action:** Dispatched 2 Hydrogen repair engineers to apply ALL fixes to GPU kernels and Vivarium v2 immediately.

---

### `D006` (`2026-12-14T18:16 PST`) — Critic Repairs Verified & 12-Individual 3-Host 4.0h Heterogeneous Cohorts Launched
- **All Critic-2 repairs verified:** GPU full-state parity (`2,164,608` floats + `1,632` ints, `0` mismatches, `<=2.46e-7`) across M5 Pro Metal, RTX 3080 Ti, RTX 3060; both `inference_only` and `plasticity_on` scaling sweeps recorded (`so19_gpu_locality_scaling.json`). Vivarium v2 `11/11` Go tests PASS (`steer` reference guard, fast tail-chunk reader, context cancellation).
- **All Critic-1 repairs applied & verified on discovery (`2304xx`, `2305xx`):** Zero gaming clamps, pure empirical frequency & Welford z-score priority, strict Phase D compute/LR/capacity parity, `GRU` BPTT `dar[i]` fix, `tanh` `BASE_FIXED_BILINEAR`, symmetric `HTLF` LRs, Stage 4 `TCAM_MGPG_HYBRID` & adaptive rare centroid. Awaiting Critic 1 final `CLEAR TO FREEZE` sign-off before committing `configs/so19_confirmation_spec.json` and running `n=16` sealed `1301xx`/`1302xx`.
- **Track 4 Multi-Hour Heterogeneous Vivarium v2 Cohorts LIVE (`12/12` `running`, `finite_ok=true`, `3/3` watchdogs, `max_wall_sec=14400` = 4.0h, `lease_until_utc=2026-12-15T07:00:00Z`):**
  - **Cohort A (`M5 Pro`, `SO19_HYBRID_V2`, `130001..130004`):** `/Users/olostan/.local/share/synaptic-continuum/vivarium_so19`, `0.0` parity verified (`0416351c...`).
  - **Cohort B (`x299`, `SO19_MGPG_V2`, `130011..130014`):** `/mnt/work/so19/vivarium_data`, `0.0` parity verified (`3c78623c...`), `45°C`, `96.8%` free RAM.
  - **Cohort C (`Lenobox`, `SO19_HTLF_V2`, `130021..130024`):** `/home/olostan/so19/vivarium_data`, `0.0` parity verified (`7f8e984f...`), `32°C`, `95.1%` free RAM.
  - All SO-18 binaries and directories verified untouched by SHA-256 and mtime.

---

### `D007` (`2026-12-14T18:20 PST`) — Prospective Freeze (`configs/so19_confirmation_spec.json`) & Sealed `n=16` Confirmation Launch
- Applied Critic 1's final 4-line fix (`REPLAY_CAP = 256 -> 1792` in `src/so19_stage4_real_organ.cpp`) and verified clean recompile.
- Committed prospective confirmation freeze (`configs/so19_confirmation_spec.json`) locking exact source/binary SHA-256s, fresh `130101..130116` (Track 1) and `130201..130216` (Track 2) seed bands, and preregistered falsifiers BEFORE executing any sealed confirmation seed.
- Launching Sealed Track 1 (`n=16`, Unified Morphogenetic v2 + Phase D 6-arm factorial) and Sealed Track 2 (`n=16`, Stage 4 Real `DINOv2-ViT-S/14` CIFAR-100 Vision-Organ Stream + Phase D 6-arm factorial) on M5 Pro.
