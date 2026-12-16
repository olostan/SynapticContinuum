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

---

### `D008` (`2026-12-14T18:24 PST`) — Prospective Sealed `n=16` Confirmations Complete (Tracks 1 & 2, Freeze `3d9436a`)
- **Sealed Track 1 (`results/so19_track1_unified_sealed_1301xx.json`, `n=16`, `130101..130116`, wall `8.77s`):**
  - **`H-T1.1` PASS:** `TCAM_MGPG_HYBRID` passed all simultaneous criteria (`cond=0.995`, `ambig=0.986`, `comp_ho=0.743`, `traj_h2=1.000`, `traj_mid=1.000`, `traj_rev=0.975`, `rare=1.000`, `rev_adapt=0.999`, `unflip=0.995`, `post_noise=0.994`, `fam_dN=0.0`, `noise_dN=0.0` at `49.6` nodes); zero baselines passed all.
  - **`H-T1.2` PASS:** `HYBRID_NO_REVERSE` dropped `traj_rev` `0.975 -> 0.726` (`-0.249`) and `rev_adapt` `+0.999 -> -0.625` (`-1.624`); `HYBRID_NO_CONSOL` dropped `comp_ho` `0.743 -> 0.625` (`-0.118`).
  - **`H-T1.3` PASS:** Pure empirical `rare_p1=0.032` (true `0.03`) alongside `rare_prio=0.750` (`prio_vs_prob_sep=+1.338`), zero hardcoded priors/clamps.
  - **`H-T1.4` PARTIAL / STRONG POSITIVE (honest floor reporting):** Under strict parity (`4 updates/tick, lr=0.012, REPLAY_CAP=1792`), `TCAM_MGPG_HYBRID` `SILENT_ACTIVE` achieved `yield_comp=+0.0686` (`>=+0.05` PASS) and `yield_acq=+0.0746` (`0.0054` below preregistered `+0.08` floor, reported honestly without moving thresholds), while beating ALL 5 controls including `FILTERED_PRIORITY_REPLAY` (`+0.0534`, `+0.0661`), `UNIFORM_REPLAY` (`+0.0454`, `+0.0541`), `PAUSED/FROZEN` (`0.0000`), and `SHUFFLED` (`-0.5960`, `-0.4637`).
  - *Honest negatives preserved:* `MGPG_V2` alone trailed `FILTERED_PRIORITY_REPLAY` in Phase D (`+0.0388` vs `+0.0551`); `HTLF_V2` `LEARNED_GATE` starved `g_l3` during Phase B (`comp_ho=0.530` vs `HOMOG_FAST 0.668` / `SHAM_SWITCH 0.688`).
- **Sealed Track 2 (`results/so19_track2_stage4_sealed_1302xx.json`, `n=16`, `130201..130216`, `DINOv2-ViT-S/14` CIFAR-100 unseen photos, wall `5.50s`):**
  - **`H-T2.1` PASS:** `TCAM_MGPG_HYBRID` (`SeenUnP=0.7654`, `Ambig=0.6841`, `Rare=0.9979`, `PrioSep=+1.2328`, `RevAd=0.8201`, `PostSn=0.7996`, `NBloat=0.0000`) and `TCAM_V2` (`SeenUnP=0.8038`, `Rare=0.9964`, `PrioSep=+1.2175`, `RevAd=0.8470`, `PostSn=0.8296`, `NBloat=0.0000`) passed all floors while baselines failed single axes (`FLAT_KNN` `RevAd=0.0775`, `VANILLA_GNG` bloat `+11.00`, `FIXED_BILINEAR` `PostSn=0.5187`).
  - **`H-T2.2` PASS:** Under strict parity (`4 updates/tick, lr=0.010, REPLAY_CAP=1792`), `TCAM_MGPG_HYBRID` `SILENT_ACTIVE` achieved `SeenGn=+0.0486`, `CompGn=+0.2267` (`>=+0.15`), `YldAcq=+0.2157` (`>=+0.15`), beating `FILTERED_PRIORITY_REPLAY` on all three (`+0.0039`, `+0.2191`, `+0.2128`), beating `PAUSED/FROZEN` (`0.0000`) and `SHUFFLED` (`-0.0780/-0.0153/-0.0157`), and beating `UNIFORM_REPLAY` on `SeenGn` (`+0.0486 vs -0.0045`) and `YldAcq` (`+0.2157 vs +0.2053`, while `UNIFORM_REPLAY` slightly edged `CompGn` by `0.005` at `+0.2317`).
- **Next Scheduled Milestone:** Wake at ~`19:00 PST` (+35 min, after 2 periodic checkpoints on all 3 hosts) to run mid-run non-disruptive live forking, typed dynamic causal interventions (`freeze_morphology`, `set_law`, `set_tempo_vs_tau`), cross-host `SC19V2` restore check, and live HTTP Lab Bench verification while all 12 reference lineages continue uninterrupted through their 4.0h lease (`~22:15 PST`).

---

### `D009` (`2026-12-14T18:58 PST`) — Mid-Run Live Forking, Dynamic Controls, Cross-Host `SC19V2` Restore & HTTP Lab Bench Verified (`results/so19_live_fork_interventions.json`)
- **Fleet Health (~40 min into 4.0h lease):** `12/12` reference individuals alive (`finite_ok=true`, `155.9M–175.8M` ticks on M5 Pro `HYBRID`, `35.1M–51.0M` on x299 `MGPG`, `51.6M–52.0M` on Lenobox `HTLF`), `3/3` watchdogs alive (`0` faults across `254` checks; x299 `45°C`, Lenobox `35°C`), `10.56x` overall gzip telemetry compression (`7.21 MB` on disk vs `76.17 MB` raw, `0` drops).
- **Non-Disruptive Live Forking + Typed Dynamic Controls (3 live parents -> 6 disposable forks, `+30,000` ticks):**
  - `hybrid_ref_130001` (`SO19_HYBRID_V2`): `freeze_morphology` + `set_law=no_reverse` caused deterministic divergence (`effective_rank 10.84 -> 8.86`, `primary_metric 0.9464 -> 0.8885`); parent PID unchanged & uninterrupted.
  - `mgpg_ref_130011` (`SO19_MGPG_V2`): `freeze_plasticity` + `set_modulation=1.8` caused divergence (`edges 80 -> 116`, `effective_rank 8.57 -> 8.40`); parent uninterrupted.
  - `htlf_ref_130021` (`SO19_HTLF_V2`): `set_law=L0_FAST_SENS` + `set_tempo_vs_tau=1.5` caused divergence (`effective_rank 6.19 -> 6.27`, `primary_metric 0.8849 -> 0.8818`); parent uninterrupted.
- **Cross-Host `SC19V2` Restore (`mgpg_ref_130011` `ckpt_000002_t44796416`, `236,613` B, `+10,000` ticks):** `x299 -> Lenobox` (`x86_64`) `0.0` byte-exact SHA-256 match (`0f5b4db6...`); `x299 -> M5 Pro` (`arm64`) identical `rng_state_sha256`, `nodes=95`, `edges=92`, `splits=251651`, `merges=251605`, `effective_rank=8.350962`, `primary_metric=0.928607`.
- **Live Embedded HTTP Lab Bench (`vivarium_v2 ui`):** `GET /`, `/api/individuals`, `/api/lineage` `200 OK`; `POST /api/control` on `hybrid_ref_130001` (`role=reference`) returned **`403 Forbidden`**.
- **Scheduled Wakeup:** `22:20 PST` (+3h22m) to harvest completed 4.0h cohorts, run final independent audit, and prepare SO-19 scientific PR.

---

### `D010` (`2026-12-14T19:45 PST`) — Owner/PI Architectural Pivot: Unified Compositional Medium (`ContinuumCore`) Inside Vivarium v2
- **Owner/PI Direction (`19:41 PST`):** Do not treat mechanisms merely as competing isolated simulators. Build the first genuinely rich, extensible, compositional native computational medium incorporating ALL 19+ major compatible architectural concepts (first-class activations, living causal trajectories with branching/convergence/interruption/reactivation, node historical references, dynamically developing embedding geometry & local dims, exact+spatial historical attention, carried/ambient/dormant context reconstruction, historical & current modulation, multi-horizon coherent future branches, retrospective revision & alternative continuation without rewriting observed history, dynamic growth/split/merge/prune/dormancy/consolidation with versioned node remapping, overlapping fluid regions with heterogeneous local laws & separate tempo/tau, diversity/anti-collapse regulation, meaningful quiet endogenous activity, extensible sensory/associative/expressive organ ports, and hardware-localized sparse physical segments) running inside Vivarium v2 with live inspection and dynamic fork controls.
- **Preservation Guarantee:** All 12 running Track 4 cohorts (`130001..130024`) remain strictly uninterrupted through their 4.0h lease (`~22:15 PST`), and all completed sealed evidence (Tracks 1–3) is preserved intact.
- **Unified Architecture (`src/continuum/`):**
  - `continuum_types.hpp` (Neon): Single shared native state contract (`ContinuumState`) with unified primitives (`Activation`, `Trajectory`, `FutureBranch`, `Node`, `NodeRemap`, `Edge`, `Region`, `PhysicalSegment`, `SegmentMessage`, `SlowManifold`, `OrganPort`, `ModulationState`, `ContinuumConfig`).
  - Parallel Hydrogen co-authoring across 4 composable mechanism modules (`continuum_attention.hpp`, `continuum_retrospective.hpp`, `continuum_morpho.hpp`, `continuum_regions_organs.hpp`) + `continuum_serialize.hpp` + `so19_vivarium_continuum.cpp` + Vivarium v2 live inspection/control extensions.

---

### `D011` (`2026-12-14T19:48 PST`) — Clean Evidence-Preserving Early Stop of Track 4 Cohorts (`~1.55h`) to Dedicate Fleet to `ContinuumCore`
- **Rationale:** At `~1.55h` (`>2.5B` combined ticks across 12 individuals: `362M–419M` M5 Pro `HYBRID`, `109M–158M` x299 `MGPG`, `~155M` Lenobox `HTLF`), Track 4 had already established multi-hour numerical stability (`12/12` `finite_ok=true`, `0` watchdog faults), `10.5x` RAM-first gzip telemetry, non-disruptive live forking + dynamic controls, `x299 -> Lenobox` `0.0` byte-exact cross-host restore, and live HTTP Lab Bench `403` protection. Continuing the stationary 1000-tick simulators another 2.5h would add zero new scientific insight.
- **Action:** Issued graceful `vivarium_v2 stop --reason owner_pivot_to_continuum_core` across all 12 reference individuals + stopped all 3 watchdogs, writing final atomic `SC19V2` checkpoints and flushing gzip telemetry cleanly. All 1.55h Track 4 lineages and checkpoints remain preserved intact on disk. Fleet is now 100% dedicated to building, verifying, and running the unified `ContinuumCore` medium inside Vivarium v2.

---

### `D012` (`2026-12-14T19:57 PST`) — `ContinuumCore` (`SO19_CONTINUUM_V2`) Unified Runtime & Vivarium v2 Lab Bench Verified
- **Unified Runtime (`src/continuum/`, `src/so19_vivarium_continuum.cpp`):**
  - `verify-parity`: `0.0` byte-exact separate-OS-process `SC19V2` parity across uninterrupted, 2-hop, 3-hop, `--no-telemetry`, and `--no-ckpt` (`464440aa...`).
  - `test-recovery`: `12/12` PASS (corrupt rejections, scratch guard, all 11 typed controls incl. `attach_organ`/`detach_organ`, fork divergence, idempotency).
  - `qualify` (`6,000` ticks, `0.56s`, `finite_ok=true`, `0` drops): ALL 19+ capabilities actively fired in one continuing individual (`6,870` activations, `1,057` trajectories, `38` interruptions, `294` reactivations, `90` convergences, `870` retrospective revisions & alternative branches, `1,556` quiet recombinations, `32` splits, `88` merges/remaps, `85` dim expansions [`2.0 -> 4.80`], `69,948` sparse segment messages, `829` organ consultations, `1,162` native emissions, `4,838` quiet ticks [`80.6%` silence], `3` rare exceptions, `weight_norm=10.33`).
- **Vivarium v2 Lab Bench (`vivarium/`):** `12/12` Go tests PASS; `vivarium_v2 inspect` & embedded HTTP UI render live `continuum_snapshot.json` panels (trajectories, morphology/remaps, overlapping regions/laws, 6D modulation, organ ports) with fork-only controls and `403` reference protection.
- **Next Parallel Verification Wave:**
  - `C1`: `n=8` (`130901..130908`) surgical causal ablation audit (`FULL` vs 7 single-mechanism ablations + Stage 4 real `DINOv2` vision stream on `ContinuumCore`) to separate architectural presence from demonstrated causal interaction.
  - `C2`: 3-host live `ContinuumCore` deployment (`M5 Pro`, `x299`, `Lenobox`, 6 living individuals, 15-min runs) with live forking, dynamic controls (`set_law`, `freeze_morphology`, `set_modulation`, `set_tempo_vs_tau`, `attach_organ`/`detach_organ`), HTTP Lab Bench check, and `x299 -> Lenobox` cross-host `SC19V2` restore.

---

### `D013` (`2026-12-14T20:08 PST`) — `ContinuumCore` Live 3-Host Verification, Quiet-Consolidation Diagnostic Fix & SO-19 Closeout
- **Track C2 (`results/so19_continuum_vivarium_live.json`):** `6/6` living `ContinuumCore` (`SO19_CONTINUUM_V2`) individuals across M5 Pro, x299, and Lenobox completed `11.1M` ticks (`finite_ok=true`, `0` watchdog faults, `0` dropped telemetry, `8.69x` gzip compression, `0.0` byte-exact separate-OS-process parity on all 3 hosts); live non-disruptive forking + all 11 typed dynamic controls (`set_law`, `freeze_morphology`, `set_modulation`, `set_tempo_vs_tau`, `attach_organ`, `detach_organ`, `inspect_summary`) verified; embedded HTTP Lab Bench `GET /` & `/api/individuals` `200` with live `continuum_snapshot` and `403` reference protection; `x299 -> Lenobox` `0.0` byte-exact cross-host `SC19V2` restore (`faebeebd...`) & `x299 -> M5 Pro` identical metrics/RNG.
- **Diagnostic-to-Fix Iteration (`continuum_regions_organs.hpp` `endogenous_quiet_step`, `results/so19_continuum_causal_audit.json`):**
  - Track C1 `n=8` causal audit caught single-sample `argmax` quiet `SlowManifold` overfitting (`comp_ho: -0.107`, real `DINOv2` `seen: -0.161`).
  - Replaced with diverse stratified sampling across contextual, non-outlier observed activations via `st.rng`. Re-verified `0.0` byte-exact `SC19V2` parity (`f01395ad...`).
  - Post-fix `n=8` causal audit: `FULL_CONTINUUM` `comp_ho` jumped **`0.562 -> 0.691` (`+0.129`, beating `NO_QUIET 0.662`)**, `cond` `0.904 -> 0.922`, `revAd` `0.487 vs 0.410 NO_QUIET`, `pstNs` `0.903 -> 0.946`; on real `DINOv2` unseen photos (`n=4`), quiet compositional yield flipped **`+0.003 -> +0.102`**, quiet seen yield flipped **`-0.161 -> +0.093`**, and post-quiet 20-photo acquisition jumped **`0.197 -> 0.310`** (vs `0.221` `NO_QUIET`).
- **Closeout:** Preparing `SO19_REPORT.md`, `SO19_REPRODUCE.md`, `configs/so19_mechanism_catalog.json`, updating `ROADMAP.md`, `ideas/README.md`, `RESEARCH_FLEET.md`, pushing `experiment/exp-0012-so19-developmental-morphogenesis`, and opening the SO-19 scientific PR for owner/PI review.

---

### `D014` (`2026-12-14T21:25 PST`) — PI Architectural Review & GPU Amendment: `ContinuumCore v2` (CPU + CUDA + Metal, Code & Docs Only)
- **Authorizing Reviews:** [PR #86 Review 1 (`7724020289`)](https://github.com/olostan/SynapticContinuum/pull/86#issuecomment-7724020289) and [PR #86 GPU Amendment (`7724207281`)](https://github.com/olostan/SynapticContinuum/pull/86#issuecomment-7724207281).
- **Strict Authorization Boundary:** **CODE AND DOCUMENTATION ONLY.** Zero compilation, zero tests, zero simulations, zero benchmarks, zero living individuals until separately authorized. All new `ContinuumCore v2` code is explicitly marked `[UNCOMPILED / UNEXECUTED]`. Earlier verified SO-19 evidence (Tracks 1–4 at `3d9436a`/`4d74e5e`) remains preserved at its original source heads; HTLF GPU timings are NOT attributed to `ContinuumCore v2`.
- **Core Shared Architectural Redesign (`src/continuum/`):**
  1. **Runtime-Extensible Paged SoA Arena & Generation-Safe Handles (`continuum_arena.hpp`):** Replaces fixed lifetime ceilings (`192`/`4096`/`256`) with configurable page budgets (`NodePage`, `ActivationPage`, `TrajectoryPage`, `EdgePage`, `DimGroupPage`, `ColdSummaryPage`), monotonic never-reused `logical_id` + `generation` handles (`Handle64`), device-readable `O(1)` `IdMapTable`, immutable historical visit identity (`orig_node_logical_id`, `orig_geom_version`) separate from present `NodeRemapTable` resolution, and explicit hot/cold reclamation with pinned rare exceptions.
  2. **Independent Native Trajectory Dataflow & New Seeds A–D (`continuum_math_common.hpp`):** Replaces single `current_traj_id` with a bounded `RunnableFrontier` of typed `WorkItem`s grouped into homogeneous `(op_id, dim_group)` `WorkBatch`es (with protected rare-priority lane). Incorporates: (A) continuous geometric displacement/distribution prediction `z_next = F(z_head, ctx, mod, region)` & soft top-k node resolution (preserving unrepresented gaps -> growth); (B) variable-depth histories & horizons (`exp(-Δt/τ) * exp(-depth/λ)`, no hardcoded `K_HORIZONS=3`); (C) dereferencing other trajectories as correlation-aware contextual factors; (D) weak speculative forks as first-class runnable native processes sharing immutable ancestry; and runnable retrospective traversal over directed `CausalEdgeIndex` (`A->B` distinct from `B->A`) with evidence-bound `PendingPrediction`s.
  3. **One Medium, Three Concurrent Physical Backends (`src/continuum/backends/`):** Shared `CONTINUUM_HD` math + `backend_interface.hpp` + `backend_cpu.hpp` (canonical reference, `batch_size >= 1`) + `backend_cuda.cu`/`.hpp` (device-resident discrete VRAM, warp-cooperative kernels for x299 RTX 3080 Ti / RTX 3060) + `backend_metal.metal`/`.mm`/`.hpp` (unified-memory MSL compute shaders using `[[threads_per_simdgroup]]` for M5 Pro). Explicit native-device vs hybrid host-commit placement table with zero silent CPU fallbacks.
  4. **Granular Controls & `SC19V3` Migration:** Full `FreezeMask`, regional `omega_phase`/`cadence_rate`/`tau_sens` separation, `SC19V3` budget-extensible checkpoint serialization, and documented unexecuted verification plan.

---

### `D015` (`2026-12-14T21:35 PST`) — Independent Code-Only Architectural Critic Audit & Pre-Push Unification Fixes (PR #86)
- **Scope & Authorization Boundary:** Independent Code-Only Architectural Critic audited all new `ContinuumCore v2` headers, GPU backends, serialization, Vivarium v2 Go control extensions, and documentation **strictly without compiling or executing any binary** (`[UNCOMPILED / UNEXECUTED]`).
- **Key Critic Catches & Surgical Unification Fixes Applied:**
  1. **Single Canonical Backend Contract (`src/continuum/backends/backend_interface.hpp`):** Removed divergent standalone `#if !__has_include("backend_interface.hpp")` fallback enum/interface blocks across `backend_cuda.hpp` and `backend_metal.hpp`; unified `CpuContinuumBackend`, `CudaContinuumBackend`, and `MetalContinuumBackend` onto `IContinuumBackend`, `BackendKind::{CPU_REF, CUDA_GPU, METAL_GPU}`, `OpPlacement`, `BackendPlacementTable` (`allow_silent_cpu_fallback = false`, validated by `validate_no_silent_fallback()`), `EquivalenceContract`, and canonical `ContinuumV2State`.
  2. **Engine, Vivarium v2 Controls & Reference Guard Alignment:** Added `continuum_v2_engine.hpp` (`ContinuumV2Engine`, `IContinuumBackend*` dispatch enforcing `validate_no_silent_fallback()` and `EquivalenceContract::is_valid()`), wired the 5 new granular controls (`set_region_cadence`, `set_history_influence`, `set_branch_budget`, `set_temporal_decay`, `set_freeze_mask`) into `vivarium/contract.go`, `vivarium/v2_commands.go`, and `isReferenceGuardedSteerCmd` in `vivarium/commands.go` so `role=reference` remains strictly protected.
  3. **Metal Parity Default & ABI Guards (`backend_metal.hpp`, `backend_metal.mm`):** Set `MetalBackendConfig::enable_fast_math = false` by default (`backend_metal.hpp:103`) to match `Makefile` `-fno-fast-math`, CUDA `--fmad=false`, and `EquivalenceContract::single_step_f32_tol = 1e-4f` (`backend_metal.mm:68–91` retains `static_assert(sizeof/offsetof)` C++20↔MSL ABI parity checks).
  4. **Architecture Doc & Catalog Synchronization (Critic Fix #6):** Eliminated all 3 stale contradictions in `CONTINUUM_ARCHITECTURE.md` (removed "target/pending integration" and `#if !__has_include` fallback claims; aligned `BackendPlacementTable` cells, `EquivalenceContract` `1e-4f` tolerance, and `enable_fast_math = false` default; aligned `Sc19V3Header` fields to `continuum_v2_serialize.hpp:317–340`), added `M07_CONTINUUM_CORE_V2` (`status: "architectural_code_uncompiled_unexecuted"`) to `configs/so19_mechanism_catalog.json`, and added `§6` to `SO19_REPORT.md` explicitly scoping verified §1–§5 results to `3d9436a`/`4d74e5e` while keeping `ContinuumCore v2` `[UNCOMPILED / UNEXECUTED]` pending separate owner authorization.
- **Preserved Residual Code-Only Note for Pre-Compile Gate:** `so19_vivarium_continuum_v2.cpp:31` (`#include "continuum/backend_cpu.hpp"` vs `continuum/backends/backend_cpu.hpp`) and `continuum_v2_serialize.hpp:58` (`SC19_CONTINUUM_V2_STATE_DEFINED` guard vs `backend_interface.hpp`'s `ContinuumV2State`) remain flagged for Stage 0 compilation verification once authorized.

---

### `D016` (`2026-12-14T22:48 PST`) — PI Architectural Review #3 (`7725190846`): Canonical Multi-Backend Semantics, Coherent Residency & Causal Evidence Binding (Code & Docs Only)
- **Review Summary:** PI approved the `ContinuumCore v2` architectural direction in principle and identified 4 P0 + 2 P1 structural correctness blockers:
  1. **P0.1 Canonical Semantics:** Unify CPU, CUDA, and Metal onto ONE canonical operator transition contract (`src/continuum/continuum_canonical_ops.hpp`) — real device-allocated `Activation`s with disjoint host/device ID ranges, explicit `causal_succ_ids`, dedicated `OP_WEAK_FORK_EVAL` (no fork-as-edge), DAG-valid new convergence activations (never mutating an existing head's `alt_parent`), learned directed `Edge::delta_z`, `SlowManifoldV2` readout + `ColdSummaryPage` lookup + multi-`DimGroupPage` geometry + 6D regional modulation & law adaptation.
  2. **P0.2 Coherent Device Residency:** Explicit `DomainOwnership` & version tracking, disjoint host (even) vs device (odd) logical ID ranges, `execute_resident_chain()` multi-wave device residency, device-resident deterministic `commit_deltas` kernels (`k_cuda_commit_deltas`, `k_metal_commit_deltas`), bounded transactional ingress (zero full-state H2D overwrite!).
  3. **P0.3 Quiet Path on GPU:** `query_next_ready_time()` on `IContinuumBackend` + explicit coherent host maintenance boundary for `OP_QUIET_CONSOLIDATE` (eliminating `PLACEMENT_VIOLATION` on silence without silent fallback).
  4. **P0.4 Evidence Binding & Prediction Publication:** Explicit `event_correlation_id`, `accept_window`, one-shot `consumed`, immutable `OBSERVED` `y_outcome`/`m_snap`, staged prediction completion BEFORE publication and BEFORE outcome grounding, and explicit `dep_act_id` dependency tracking.
  5. **P1.5/P1.6 Queue Preservation, `V2->V3` Import, Safe Reclamation & Freeze Coverage:** Zero silent CUDA batch truncation, per-trajectory concurrency guard, reference-safe hot->cold reclamation, non-mutating `import_sc19_v2_to_v3`, serialized `quiet_cursor` & ID allocators, and complete 9-bit `FreezeMask` enforcement across all 3 backends.
- **Strict Boundary:** Code and documentation only — zero compilation, tests, or execution.

---

### `D017` (`2026-12-14T23:12 PST`) — Cross-Backend Architectural Critic Audit & 12 Surgical Repairs (PR #86 Review #3 Closeout)
- **Scope & Authorization Boundary:** Independent Cross-Backend Architectural Critic audited `continuum_canonical_ops.hpp`, `continuum_v2_engine.hpp`, `backend_cpu.hpp`, `backend_cuda.{hpp,cu}`, `backend_metal.{hpp,metal,mm}`, `continuum_v2_serialize.hpp`, and `so19_vivarium_continuum_v2.cpp` **strictly without compiling or executing any binary** (`[UNCOMPILED / UNEXECUTED]`).
- **12 Cross-Backend Parity, Residency & Interface Fixes Applied:**
  1. **CUDA `IContinuumBackend` Overrides (`backend_cuda.hpp`, `backend_cuda.cu`):** Implemented all 4 pure virtual overrides (`execute_resident_chain`, `query_next_ready_time const`, `ingest_event_to_device`, `commit_deltas_resident`) plus `#else` stubs and pinned `BimodalReadout` device sync.
  2. **Metal `IContinuumBackend` Overrides (`backend_metal.hpp`, `backend_metal.mm`):** Implemented all 4 pure virtual overrides + `#else` stubs and `flush_and_wait_const(...) const`, resolving overload ambiguity on `execute_resident_chain`.
  3. **Canonical `WFLAG_*` Constants & Runtime Call Alignment (`continuum_canonical_ops.hpp`, `so19_vivarium_continuum_v2.cpp`):** Unified `WFLAG_RESOLVE_HEAD` / `WFLAG_CONSEQUENCE_EVENT` / `WFLAG_REOPEN_BRANCH` and aligned `predict_for_sensory_event` / `ground_sensory_outcome` call signatures.
  4. **GPU-Resident Staged Sensory Path (`continuum_v2_engine.hpp`):** Branched `predict_for_sensory_event` and `ground_sensory_outcome` cleanly on `backend_->kind() != BackendKind::CPU_REF` so GPU backends execute via compact `SensoryIngressPacket` + `execute_resident_chain()` + `BimodalReadout` without per-event full D2H sync or host/device split-brain.
  5. **Bidirectional `next_device_logical_id` Sync (`backend_cuda.cu`, `backend_metal.mm`, `continuum_v2_serialize.hpp`):** Enforced `std::max(state_->next_device_logical_id, cached) | 1ULL` across upload, sync-back, `SC19V3` restore, and `SC19V2 -> SC19V3` import to guarantee disjoint even/odd host/device ID spaces.
  6. **Metal `OP_SEGMENT_MSG_DELIVER` Kernel & Scheduling (`backend_metal.metal`, `backend_metal.mm`):** Added dedicated `k_metal_segment_msg_deliver` shader + `pso_seg_deliver`, bound `seg_messages` in `k_metal_work_compact_and_schedule`, and included `SegmentMessageV2::delivery_time` in `query_next_ready_time()` on both CUDA and Metal.
  7. **Metal Resident Wave Accounting (`backend_metal.mm`):** Computed `execute_resident_chain` `items_executed` from the `stat_ops_executed` delta instead of per-wave reset `ready_work_total`.
  8. **Canonical `PendingPrediction` Correlation Parity (`backend_metal.metal`):** Removed non-canonical `pred_act_id != event_correlation_id` bypass and bound `w.dep_act_id = pkt.event_correlation_id` identically to `continuum_canonical_ops.hpp`.
  9. **Safe `EdgePage` & Delta-Commit Bounds (`backend_metal.metal`):** Iterated `0..EDGE_PAGE_CAP` checking `active[es] != 0u` across all Metal edge scans and chunked `k_metal_commit_deltas` in 2048-record passes with `mem_device | mem_threadgroup` barriers so no delta beyond 2048 is dropped.
- **Status:** Ready to push to PR #86 for architectural code review (`[UNCOMPILED / UNEXECUTED]`).

---

### `D018` (`2026-12-15T01:14 PST`) — PI Review #4 End-to-End Integration Fixes & Owner-Authorized Build Verification (`CPU`, `CUDA`, `Metal`, `Vivarium Go`)
- **Authorizing Reviews & Request:** [PI Review #4 (`7727633064`)](https://github.com/olostan/SynapticContinuum/pull/86#issuecomment-7727633064) + owner build check authorization (`"Try to build first..."`; compilation only, zero runtime execution/tests).
- **4 Integration Blockers Resolved Coherently Across CPU, CUDA & Metal:**
  1. **End-to-End GPU Staged Sensory Path:** `k_cuda_ingest_sensory_packet` and `k_metal_ingest_sensory_event` now perform device-side `sc_canon_project_obs_to_z`, native active-node routing, generation-safe trajectory select/create (odd device IDs), real `Activation` allocation (`STAGE_INGESTED`), one-shot `PendingPrediction` registration (`pred_committed=0`), transaction-scoped `READOUT_PENDING` init, and direct `OP_GEOM_PREDICT_RESOLVE` enqueue (matching `CpuContinuumBackend` and unifying `ContinuumV2Engine` onto one code path across all 3 backends).
  2. **Strict Correlation Consequence Binding & `learning_pending` Handoff:** CUDA and Metal consequence ingress perform device-side lookup over `pending_preds` via `sc_canon_pending_pred_matches` (strict exact `event_correlation_id` match when supplied, requiring `pred_committed != 0` and `consumed == 0`, zero fallback), set `consumed = 1, learning_pending = 1, STAGE_GROUNDED`, preserve historical `m_snap` immutably, enqueue `OP_PLASTICITY_GEOM_UPD` (`stage_phase=3, dep_stage_required=STAGE_GROUNDED`), and return actual `IngressResult::accepted` to `ContinuumV2Engine::ground_sensory_outcome()`. Plasticity kernels hand off cleanly via `learning_pending` and mark `STAGE_PLASTICITY_DONE`.
  3. **Transaction-Scoped Prediction Publication & Genuine Multi-Horizon:** Replaced single global readout with `BimodalReadout readouts[READOUT_TABLE_CAP]` keyed by `(event_correlation_id, act_logical_id)` + `IContinuumBackend::query_prediction_readout()`. `OP_HIST_ATTN_DEREF` commits `pp.y_pred` + `pp.pred_committed=1`, computes genuine 2-step `y_horizon2` (`has_horizon2=1` or `0` if unavailable — never duplicating `y_mode1`), and marks ONLY the matching transaction slot `READOUT_READY`. `ContinuumV2Engine` supports pending/not-ready return (`out_ready`) and `resume_pending_prediction()`.
  4. **Scheduler Dependency & Stage-Phase Enforcement:** Added `StageMaskV2` / `ActivationPage::stage_completed_mask`, `WorkItem::{dep_stage_required, event_correlation_id}`, and `WorkBatchHeader::stage_phase` (serialized in `SC19V3`). CPU, CUDA, and Metal `compact_and_schedule_batches` all defer unready dependent items without dropping and group batches strictly by `(op_type, dim_group_id, stage_phase)`.
- **Owner-Authorized Build Verification Results (Zero Runtime Execution):**
  - **CPU (`make cpu` on M5 Pro, `clang++ -std=c++20 -O3 -fno-fast-math -ffp-contract=off`):** **PASS** (fixed `so19::Rng` namespace ambiguity in `so19_vivarium_continuum_v2.cpp`).
  - **NVIDIA CUDA (`make cuda` on x299, `nvcc -std=c++17 -O3 --fmad=false -arch=sm_86` + `g++ -std=c++20` link):** **PASS** on first compile.
  - **Apple Metal Host (`backend_metal.mm` + `so19_vivarium_continuum_v2.cpp` on M5 Pro):** **PASS** (moved `#import <Foundation/Foundation.h>` / `<Metal/Metal.h>` to global scope; all 42 C++20↔MSL ABI `static_assert`s passed).
  - **Apple Metal 3.0 Shaders (`backend_metal.metal` via `MTLDevice newLibraryWithSource:` `MTLLanguageVersion3_0` + `MTLMathModeSafe`):** **PASS — all 10 kernels compiled cleanly** (fixed MSL `memory_order_relaxed` + portable `sc_device_mem_fence()`; note offline `xcrun -sdk macosx metal` `.metallib` step requires optional `xcodebuild -downloadComponent MetalToolchain` if precompiled `.metallib` is desired, while runtime `newLibraryWithSource` works out of the box).
  - **Vivarium v2 Go (`go build ./...`):** **PASS** (0 errors, 0 warnings).
- **Status:** **READY FOR BOUNDED VERIFICATION** (awaiting owner authorization for small deterministic scratch smoke checks; zero simulations/tests executed).

---

### `D019` (`2026-12-15T07:30 PST`) — Owner-Authorized Bounded Operational Verification Complete (`CPU`, `CUDA`, `Metal`, `Vivarium Go`)
- **Authorization & Scope:** Owner explicitly authorized bounded operational verification across CPU (M5 Pro), CUDA (x299 RTX 3080 Ti), and Apple Metal (M5 Pro) on scratch individuals only (hard limit 3h; completed in ~28 min; zero benchmarks, long runs, or scientific campaigns; all frozen SO-18 sources & SO-19 `3d9436a`/`4d74e5e` evidence untouched).
- **Root Causes Diagnosed & Fixed During Live Verification:**
  1. **GPU `IdMapTable` Upload/Download Capacity Mismatch (`backend_cuda.cu`, `backend_metal.mm`):** Initial host 256-slot `IdMapTable`s were uploaded with `mask=255` while downloaded with `d_cap` (`8192`–`32768`), causing `node_id_map`/`act_id_map` lookup failures. Fixed by rehashing host `IdMapTable`s to exact device capacities before upload and setting `tbl->mask = mask` on Metal download.
  2. **Metal Wave-Zeroed `morpho_write_idx` (`backend_metal.metal`):** `k_metal_work_compact_and_schedule` reset `morpho_write_idx = 0` on every wave, discarding proposals before `drain_proposals()`. Removing the per-wave reset immediately activated GPU morphogenesis (`nodes: 8 -> 52`, `edges: 0 -> 127`).
  3. **Unmirrored `state_->ownership` on CUDA & Metal (`backend_cuda.{hpp,cu}`, `backend_metal.{hpp,mm}`):** Private backend `ownership_` was not mirrored into `state_->ownership`, causing host oscillator clobber on telemetry (`--no-telemetry` divergence on CUDA) and skipped `sync_device_to_host()` before `commit_morpho_proposals_host()` on Metal (leaving unmapped orphan `page=4:0:1` slots). Fixed by mirroring ownership on every transition.
  4. **Non-Serialized GPU Allocation Cursors & Deterministic Scheduling (`backend_cuda.cu`, `backend_metal.metal`):** Replaced unserialized `act_alloc_cursor`/`traj_alloc_cursor` with deterministic `start = 0u` scans; serialized batch compaction/execution under `cfg.deterministic_reduction != 0` on Metal (retaining 32-lane SIMD parallelism per item and full multi-TG parallelism when `deterministic_reduction == 0`).
  5. **Observer-Neutral Checkpoint Transport Counters (`continuum_v2_serialize.hpp`, `backend_cuda.cu`, `backend_metal.mm`):** Normalized transport-only `host_to_device_bytes`/`device_to_host_bytes` and `DomainOwnership` versions in `SC19V3` core & `hdr.accounting`, uploaded `state_->stats` on CUDA resume, and guarded stale host frontier reads in `query_next_ready_time()`.
- **Verified Results (`results/so19_continuum_v2_verification.json`):**
  - **CPU (M5 Pro):** `qualify` 300t PASS (`57` nodes, `83` edges, `primary_metric=0.4666`), `test-recovery` **11/11 PASS**, `verify-parity` 2000t **bit-exact PASS** (`fde1cd8b...`).
  - **CUDA (x299 RTX 3080 Ti):** `qualify` 300t PASS (`19` nodes, `42` edges, `primary_metric=0.7330`), `test-recovery` **11/11 PASS**, `verify-parity` 2000t **bit-exact PASS** (`4b24d4cf...`).
  - **Metal (M5 Pro, 10/10 MSL 3.0 shaders, 42 ABI `static_assert`s):** `qualify` 300t PASS (`52` nodes, `127` edges, `primary_metric=0.4321`), `test-recovery` **11/11 PASS**, `verify-parity` 2000t **bit-exact PASS** (`ece61274...`).
  - **Vivarium v2 Go (`go test -v ./...`):** **PASS**.
- **Explicit Non-Claims:** Cross-backend numeric trajectory identity (`CPU == CUDA == Metal` exact `1e-4f` differential match) is NOT yet verified/claimed; each backend is internally bit-exact across restarts and observer-neutral.
- **Status:** **READY FOR OPERATIONAL VERIFICATION REVIEW** (do not merge).

---

### `D020` (`2026-12-15T08:02 PST`) — Final SO-19 Bounded Operational Characterization: Cross-Backend Semantic Reconciliation & 6-Target Whole-Medium Performance Baseline
- **Authorization & Scope:** Owner authorized final bounded operational characterization (target 30–60 min, hard limit 90 min; completed in ~28 min; scratch individuals only; no extensive optimization, no long-running individuals, no merge or SO-20 launch).
- **Evidence Artifact:** `results/so19_continuum_v2_characterization.json` + probe `src/so19_continuum_v2_probe.cpp` (`Makefile` targets `probe_cpu`, `probe_cuda`, `probe_metal`).
- **Objective 1 — Cross-Backend Semantic Reconciliation (CPU vs CUDA vs Metal):**
  - Identified and repaired **8 genuine implementation inconsistencies** across `backend_cpu.hpp`, `backend_cuda.cu`, `backend_metal.metal`, and `backend_metal.mm` (node routing threshold, CPU ingest-only `SegmentMessageV2`, Metal consequence `region_id=0` double phase rotation, Metal `drain_proposals()` double-commit sprouting, CUDA rogue `tp.z_head` overwrite, 3 divergent `OP_HIST_ATTN_DEREF` prediction formulas, `OP_PLASTICITY_GEOM_UPD` modulation args, and CUDA `det=1` wave serialization).
  - **`isolated_1step` `max_abs_diff` dropped from `0.5084` -> `3.0e-8` (CPU vs CUDA) and `8.9e-8` (CPU vs Metal)** — >1,000x inside `EquivalenceContract::single_step_f32_tol = 1e-4f`.
  - **Earliest remaining 10-step divergence** (without forcing artificial long-term parity): Ticks 1–3 exact (`6.0e-8`) CPU↔Metal, diverging at Tick 4 from `OP_FRONTIER_PROPAGATE` recurring `ready_time` cadence; Ticks 1–5 exact (`6.0e-8`) CPU↔CUDA, diverging at Tick 6 (`3.15e-3` priority from host-only `mag_stats.zscore`) and Tick 9 structurally from the same cadence rule.
  - All 3 core binaries (`cpu`, `metal`, `cuda`) re-verified PASS on `verify-parity` (bit-exact 4/4 SHA-256) and `test-recovery` (11/11).
- **Objective 2 — Whole-Medium Scaling Across 6 Hardware Targets (`256`, `2,048`, `8,192`, `16,384` nodes):**
  - All runs passed `finite_ok=true` and `causal_invariants_ok=true` (both `det=1` and `det=0`).
  - **Scaling & Crossovers:** M5 Pro CPU (`0.022 -> 16.20 ms/t`, 727x slowdown over 64x nodes), Lenobox CPU (`0.049 -> 23.30 ms/t`), x299 CPU (`0.189 -> 20.02 ms/t`), M5 Pro Metal `det=0` (`7.83 -> 23.10 ms/t`, **only 2.95x slowdown over 64x nodes**, crossing over Lenobox CPU at 16,384 nodes), x299 RTX 3080 Ti (`1.92 -> 54.52 ms/t`), x299 RTX 3060 (`2.03 -> 60.25 ms/t`).
  - **Dominant Bottleneck Discovered:** Per-tick full-arena H2D+D2H synchronization on every `MorphoProposal` commit and quiet step (`11.2–11.5 GB` transferred on Metal `8k`/`16k` in 1–2s; RTX 3080 Ti and RTX 3060 within 10% of each other, proving PCIe sync saturation rather than SM compute saturation).
  - **Deterministic vs Parallel (`det=1` vs `det=0`):** Parallel `det=0` preserves all native causal invariants (`finite_ok`, `0` drops, immutable `m_snap`, `100%` pred/ground); Metal `det=0` is `1.44x` faster on `small` and `1.23x` on `medium`, while `large`/CUDA are masked by full-arena sync overhead.
- **Status:** **READY FOR FINAL SO-19 REVIEW** (do not merge or launch SO-20).

---

### `D021` (`2026-12-15T08:38 PST`) — Owner/PI SO-19 Foundation Amendment (`7742123946`): Native Asynchronous GPU Execution, Device-Resident Morphogenesis & Integrated ~10-Minute Developmental Stress Probes
- **Authorizing Amendment:** [PR #86 Comment `7742123946`](https://github.com/olostan/SynapticContinuum/pull/86#issuecomment-7742123946) (supersedes immediate SO-19 closeout; target 2–4h, hard limit 5h ending `13:35 PST`, scratch lineages only, preserve all sealed SO-18 & SO-19 evidence, no merge or SO-20 launch).
- **Revised Operating Principles:**
  1. Production parallel asynchronous GPU execution prioritized over bit-exact global ordering (diagnostic `det=1` retained where practical without constraining production architecture).
  2. Substantial rewrite authorized across CUDA, Metal, CPU locality, device-side allocators, device-resident morphogenesis, device-resident quiet consolidation, compact device telemetry (`CompactSummaryV2`), and compact live control deltas (`ControlDeltaPacket`).
  3. Early Wave-1 (~10-minute) integrated developmental stress probes launched immediately on current baseline to expose real bottlenecks & developmental dynamics before Wave-2 post-rewrite probes across M5 Pro (CPU/Metal), x299 (RTX 3080 Ti / RTX 3060), and Lenobox (CPU).
  4. All 4 probe dimensions instrumented: Performance, Growth, Developmental Health & Endogenous Silence Activity, and Live Vivarium Observation & Typed Law Interventions without restart.

---

### `D022` (`2026-12-15T09:42 PST`) — Native Device-Resident Foundation Complete: Wave-1 vs Wave-2.5 10-Min Integrated Stress Probes, CUDA Graph Acceleration & Critic Audit
- **Evidence Artifact:** [results/so19_foundation_stress_probes.json](results/so19_foundation_stress_probes.json) (exploratory foundation stress probes — NOT sealed scientific qualification; all frozen SO-18 sources & sealed SO-19 `3d9436a`/`4d74e5e` artifacts strictly untouched).
- **Integrated Stress Probe Harness (`src/so19_stress_probe.cpp`, `Makefile` targets `stress_cpu`, `stress_cuda`, `stress_metal`):**
  - 5-phase non-episodic wall-clock timeline (`seed=230501`, `8,192` seeded nodes / `256` trajectories, `600s` + `32,768` nodes / `1,024` trajectories `30s` high-scale check): Phase A familiar -> Phase B prolonged `I_ext=0` silence -> Phase C novel/contradictory + 4× rare exceptions -> Phase D 5 live Vivarium typed interventions via `ControlDeltaPacket` without reset -> Phase E silence2 + familiar retention + `SC19V3` save/restore/20-step continuation.
- **Wave-1 Baseline Findings (`600s`, 8K nodes, before rewrite):**
  - Exposed massive per-tick full-arena syncs (`285.8 GB` H2D + `295.4 GB` D2H = `581.2 GB` on Metal, `92` host syncs, `712.4 MB` RSS), severe CUDA launch+sync bottleneck (`131.4 ops/s`, `19.99 ms/step`), and two real long-lifetime bugs: `IdMapTable` tombstone saturation at `gen=119,465` on CPU (`sc19v3_restore_ok=false`) and `ActivationPage::used_count > 256` on Metal (`sc19v3_restore_ok=false`).
- **5 Major Architectural Upgrades Implemented Across CPU, CUDA & Metal (plus Independent Critic P0/P1 Audit & Repairs):**
  1. **$O(1)$ Spatial & Graph Locality (`continuum_arena.hpp`, `continuum_canonical_ops.hpp`):** Per-node bounded outgoing-edge cache (`out_edge_ids[64][8]`, `out_edge_count`, `out_edge_head`) + per-segment learned-geometry 4-bit LSH (`lsh_planes`, `lsh_buckets[16][8]`, `lsh_overflow_mask`) + `sc_canon_salience_zscore` + `IdMapTable::insert` tombstone compaction (`tomb_probes > 32`).
  2. **Device-Resident Local Morphogenesis (`NATIVE_DEVICE`):** `k_cuda_commit_morpho_local` and `k_metal_commit_morpho_local` commit `SPROUT`, `EDGE`, `PRUNE`, `PIN`, `SPLIT`, `EXPAND_DIM` directly in GPU device memory with race-free `IdMapTable` & page-alloc locks (host fallback only for page growth / `MERGE`).
  3. **Device-Resident Quiet Consolidation (`NATIVE_DEVICE`):** 256-thread parallel `k_cuda_quiet_consolidate` and `k_metal_quiet_consolidate` (matching canonical `tanh` / `(1 - yp^2)` / `[-2, 2]` clamp) eliminate host quiet round-trips.
  4. **Compact Device Telemetry & Live Control Deltas:** `CompactSummaryV2` (`1,856 B`) via `query_compact_summary()` and `ControlDeltaPacket` (`448 B`) via `apply_control_delta()` (incrementing `law_version` and syncing `law_logits` on-device without full-arena H2D/D2H syncs).
  5. **Native Asynchronous GPU Execution:** CUDA `cudaGraphExec_t` single-launch multi-wave quantum/chain capture + full-SM occupancy (`sm_count * 8` blocks) + zero hot-path summary scan (`advance_native_work` passes `nullptr`); Metal single-`MTLCommandBuffer` W-wave indirect quantum (`SLOT_MORPHO_LOCAL`, `SLOT_QUIET_CONSOL`) + host-side exact `used_count`/`active_count` recomputation on download. Also fixed stack overflow in `expected_raw_v1_core_bytes()` (`continuum_v2_serialize.hpp`) via heap allocation.
- **Wave-2 / Wave-2.5 Native-Resident Results (`results/so19_foundation_stress_probes.json`):**
  - **M5 Pro CPU (10 min, 8K):** **`53,915 ops/s`** (**7.8× Wave-1**, `32.35M` ops, `8.88M` acts, `0.122 ms/step`, `silence1_new_acts = 1,768,686`, `silence1_new_forks = 417`, `retention_mse = 0.0547`, `pred_ready_rate = 1.0`, `SC19V3` **PASS**).
  - **M5 Pro Metal (10 min, 8K):** **`6,629 ops/s`** (**1.69× Wave-1**, `6.70 ms/step`, `silence1 = 6,285 ops/s`), **`h2d_mb = 60.0 MB` (4,762× less than Wave-1's 285.8 GB!)**, `d2h_mb = 16.2 GB` (**18× less**), `host_sync_count = 2` (vs `92`), `peak_rss_mb = 138.8 MB` (**5.1× lower**), `+1,396` nodes, `+1,156` edges (**41× Wave-1**), `5/5` live Vivarium interventions, `SC19V3` **PASS** (`continuation_ops = 632`).
  - **x299 RTX 3080 Ti (10 min, 8K):** **`810.0 ops/s`** (`337,072` steps, **`1.78 ms/step` — 11.2× faster than Wave-1 & 3.8× faster per step than Metal!**), `silence1 = 1,936 ops/s` (**31.9× Wave-1**), `silence2 = 1,278 ops/s` (**24.3× Wave-1**), `host_sync_count = 2` (vs `92`), honest PCIe `h2d_mb = 3,207 MB / d2h_mb = 3,929 MB`, `+1,927` nodes (**120× Wave-1**), `+1,379` edges (**22× Wave-1**), `pred_ready_rate = 1.0`, `geom_eff_rank = 15.61`, `5/5` live Vivarium interventions, `SC19V3` **PASS**, `45–62°C` / `324 MiB` VRAM.
  - **x299 RTX 3060 (30s, 32K nodes / 1,024 trajs):** **`2.71 ms/step`** (`11,082` steps, `447.5 ops/s`, `silence1 = 1,287 ops/s`), `host_sync_count = 2`, `+154` nodes, `+121` edges, `pred_ready_rate = 1.0`, `SC19V3` **PASS**.
  - **All Core Regressions PASS:** `CPU test-recovery` (11/11), `CPU verify-parity` (4/4 bit-exact), `Metal test-recovery` (11/11), `CUDA test-recovery` (11/11), `Vivarium v2 Go` (`go test ./...`, 22.05s).
- **Honest Developmental Observations Preserved for SO-20:**
  - On Metal 10-min run, `cold_summaries_written = 0`, so once hot `act_pages` saturated (`16,384` slots), `pred_ready_rate` dropped to `0.094` in Phases C–E (Metal's hot→cold archival trigger needs tuning in SO-20).
  - On CUDA 10-min run, `retrieval_gini` reached `0.888` and `silence1_new_acts = 0` (quiet consolidation ran 232K steps cleanly without spawning new imagined activations during silence, unlike CPU which spawned 1.77M).
  - Lenobox lacks `zlib.h` (required by `so19_vivarium_common.hpp`), so Lenobox stress probe was skipped cleanly (Lenobox CPU scaling remains documented in `results/so19_continuum_v2_characterization.json`).
- **Status:** **READY FOR FINAL SO-19 FOUNDATION REVIEW** (do not merge or launch SO-20).

---

### `D023` (`2026-12-15T14:02 PST`) — GPU-First Architectural Proposal (`7748526868`): Discriminating A/B/C/D Feasibility Study, Hybrid Design B+D Integration (`ContinuumGPU v3`) & 10-Min 64K-Node Probes
- **Authorizing Proposal:** [PR #86 Comment `7748526868`](https://github.com/olostan/SynapticContinuum/pull/86#issuecomment-7748526868) (GPU-first continuum rather than accelerating a CPU-oriented architecture; target 2–4h, hard limit 5h; completed in ~35 min; preserve all sealed SO-18 & SO-19 evidence; no merge or SO-20 launch).
- **Root-Cause Diagnosis of `3898590` Functional Issues:**
  1. **CUDA `silence1_new_acts = 0` & `~1.44 ops/step`:** `dev_exec_quiet_consolidate` never reactivated dormant/weak-fork frontiers into `frontier_queue` during `I_ext=0` silence, and the old stress probe injected only 1 sensory event per step into an idle queue.
  2. **Metal `cold_summaries_written = 0`:** Archival only ran inside `SLOT_QUIET_CONSOL` when idle, so active sensory phases saturated the 16K hot `act_pages` pool without triggering archival.
- **Phase 1 — Discriminating Feasibility Study ([results/so19_gpu_first_feasibility.json](results/so19_gpu_first_feasibility.json), 72 runs across M5 Pro Metal, RTX 3080 Ti, RTX 3060; [common_fixture.hpp](src/gpu_first/common_fixture.hpp)):**
  - Independent Hydrogen specialists prototyped **Design A** (`proto_a_{cuda,metal}`, persistent SIMT lane vs warp), **Design B** (`proto_b_{cuda,metal}`, spatially tiled 256-node SRAM field + versioned mailboxes), **Design C** (`proto_c_{cuda,metal}`, vectorized SoA + GPU 4-law bucketing), and reviewed **Design D** ([design_d_microprograms_and_hybrid_critique.md](notes/design_d_microprograms_and_hybrid_critique.md), 64-bit acyclic `<=16`-op `MicroProgram` ISA).
  - All 6 CUDA/Metal kernels compiled with **0 register spills** (`nvcc --ptxas-options=-v`).
  - **Decisive Winner — Hybrid Design B + Design D:** Design B won on **all three GPUs** at `256K` nodes / `32K` runnable frontiers (**RTX 3080 Ti `222.71M trans/s`**, **RTX 3060 `93.58M trans/s`**, **M5 Pro Metal `117.70M trans/s`** — **+72% to +115% over A and C**), with **0 deferred/rejected work** across every single run (vs `160K–27M` queue contentions in Design A), because `256 × 16 × fp16 = 8 KB` tile geometry stays completely SRAM-resident even when 256K nodes overflow L2.
- **Phase 2 — Full GPU-First Integration (`ContinuumGPU v3`, `src/gpu_first/continuum_v3_{contract.hpp,cuda.cu,metal.mm,cpu.cpp}`, `src/gpu_first/Makefile`):**
  - Integrates Design B tiled SRAM execution (`15.7 KB` SMEM, 0 spills, 16-wave `cudaGraphExec_t` / single `MTLCommandBuffer`) + Design D verified 16-op `MicroProgramV3` table (`prog_id < 4` fused fast-path + `prog_id >= 4` warp-coherent interpreter) + automatic device-side watermark hot→cold `ColdSummaryV3` archival (protecting `V3_ACT_PINNED_RARE`) + local tile sprouting/pruning + weak forks + convergence + read-only retrospective branching + 6D modulation + correlation-bound sensory/grounding + live `ControlDeltaV3` interventions + coherent-cut `SC19V4` checkpointing.
- **Phase 3 — 10-Minute Integrated Developmental Stress Probes ([results/so19_gpu_first_v3_10min_probes.json](results/so19_gpu_first_v3_10min_probes.json), exploratory scratch):**
  - **x299 RTX 3080 Ti (64K nodes / 8K frontiers, 600.7s):** **`185.88M trans/s`** (**`111.65B` transitions**, `22.57B` silence1 new acts, `1.03M` cold summaries, `+6,455` sprouted / `-2,122` pruned, `27,018` retro branches, `34.10B` custom Design D microprog execs, **`1.7 KB` runtime D2H**, `0` drops, `100% gpu_util / 20-22% mem_util / 260W / 68.5°C / 336 MiB VRAM`, `5/5` Vivarium interventions `law_version 1->6`, `SC19V4` **PASS**).
  - **x299 RTX 3060 (64K nodes / 8K frontiers, 600.4s):** **`76.82M trans/s`** (**`46.13B` transitions**, `9.33B` silence1 new acts, `1.03M` cold summaries, `+6,708` sprouted / `-2,219` pruned, `14.20B` custom microprog execs, `1.7 KB` runtime D2H, `0` drops, `100% gpu_util / 24-28% mem_util / 97W / 69.2°C / 189 MiB VRAM`, `SC19V4` **PASS**).
  - **M5 Pro Metal (64K nodes / 8K frontiers, 576.0s):** **`33.64M trans/s`** sustained (`88.83M/s` 10s burst before laptop thermal settle; **`19.38B` transitions**, `6.80B` silence1 new acts, **`65.30M` cold summaries** — archival bug 100% fixed!, `+1.10M` sprouted / `-1.10M` pruned, `1.11M` retro branches, `6.00B` custom microprog execs, `1.77 MB` runtime D2H, `visit_gini = 0.756`, `SC19V4` **PASS**).
  - **M5 Pro CPU Reference (8K nodes / 1K frontiers, 600.0s):** **`3.74M trans/s`** (**`2.24B` transitions**, `461.7M` silence1 new acts, `2.24B` cold summaries, `821.6M` custom microprog execs, `SC19V4` **PASS**).
- **Honest Open Developmental Observations for SO-20:**
  - CUDA runs showed higher node-visit concentration (`visit_gini = 0.979 / 0.977`) with high geometric rank (`15.40 / 15.46`), whereas Metal's stronger fatigue-driven exploration kept `visit_gini = 0.756` while compressing `geom_eff_rank` (`15.63 -> 6.47`). Balancing homeostatic exploration vs geometric diversity is an ideal SO-20 scientific investigation inside Vivarium.
  - `SC19V4` is a new GPU-first coherent-cut checkpoint format; all prior `SC18V1`, `SC19V2`, and `SC19V3` lineages remain completely preserved and untouched.
- **Status:** **READY FOR FINAL SO-19 FOUNDATION REVIEW** (do not merge or launch SO-20).

---

### `D024` (`2026-12-15T15:18 PST`) — Integrated Semantic Foundation (`ContinuumGPU v3s`, PI Comments `7752189933`/`7752203609`/`7752221372` + EmbeddingGemma-2 / Qwen Organ Amendment)
- **Frozen Shared Contract & Preservation Matrix:** [continuum_v3_semantic_contract.hpp](src/gpu_first/continuum_v3_semantic_contract.hpp) + [CONTINUUM_V3_SEMANTIC_FOUNDATION.md](CONTINUUM_V3_SEMANTIC_FOUNDATION.md) (explicitly correcting earlier incomparable `v2` ops vs `v3` transitions speedup claims and `8a89a01` modulo-ring aliasing).
- **Pretrained Multimodal Geometry (`google/embeddinggemma-2` + CLIP fallback):** Generated local cached `google/embeddinggemma-2` (`mlx-community/embeddinggemma-2-8bit@7505ef2f`, `768D` native → Matryoshka `256D` `kNN-5 recall = 0.8375`, multilingual EN/UK/ES/JA margin `+0.2371`) synced to M5 Pro & x299; implemented hierarchical coarse-to-fine (`32D` `16 KB/tile` SRAM + `256D` `d_node_z_fine` refinement + retained `768D` `SourceAnchorV3S` + model-independent `OrganPacketV3S` for future Qwen organ). Documented upstream `mlx_vlm 0.7.12` 3D-vs-4D `pixel_values` blocker for EmbeddingGemma-2 image encoding.
- **Independent Semantic Critic Audit (`3b414a88`) & All P0/P1 Repairs Resolved:** Seqlock pre/post `pub_state+gen` validation + device fences (`__threadfence` / MSL 3.2 `atomic_thread_fence`), Metal `node_locks`, strict unbridged foreign-organ & NaN rejection across all 3 backends, CUDA concurrent grounding locks/expiry guard, Matryoshka-256 frontier tracking & Metal Step 5 reranking, `PendingPredV3S` overflow guard, `SC19V4S` header+payload FNV-1a64 checksum, and genuine `MicroProgramV3S::code[]` execution.
- **Verified Results ([results/so19_v3s_semantic_foundation.json](results/so19_v3s_semantic_foundation.json)):**
  - **Acceptance:** CPU Ref **16/16 PASS** (`0` warnings), Apple Metal 3.2 **11/11 PASS** (`0` warnings), CUDA RTX 3080 Ti **11/11 PASS**, CUDA RTX 3060 **11/11 PASS**.
  - **15-Second Resident Smokes (`8K/1K`, `google/embeddinggemma-2`):** Metal `139,264` useful trans / `139,291` acts (`9,240/s`, `696k` fine refines, `901k` cross-tile hits, `125k` cold summaries, `27.4k` silence trans); RTX 3080 Ti `55,821` useful trans / `59,027` acts (`3,711/s`, `55.8k` fine refines, `1.91M` cross-tile hits, `767k` cold hits, `262` grounded, `182` retro, `45.3 MB` VRAM, `SC19V4S` PASS); RTX 3060 `55,905` useful trans / `59,112` acts (`3,724/s`, `SC19V4S` PASS).
- **Status:** **READY FOR SEMANTIC FOUNDATION REVIEW** (do not merge or launch SO-20).

---

### `D025` (`2026-12-15T16:56 PST`) — Bounded SO-19 Semantic Foundation Closure (`7753287954`, `7753673271`, `7753693038`)
- **Evidence Artifact:** [results/so19_v3s_bounded_closure.json](results/so19_v3s_bounded_closure.json) (bounded acceptance + `--mode live` start/resume + measured `8K/1K` & `64K/8K` GPU diagnosis; no long experiments or rewrite).
- **All P0 Closure Items Resolved Across CPU Ref, CUDA, and Metal:**
  1. **Fine State + Atomic POSIX Persistence + Prompt Profile:** `SC19V4S v5` (`FineStateSection`) persists exact raw `fp16` `node_z_fine` (+ `frontier_z_fine` on CUDA) and `SourceAnchorV3S` via atomic `write_atomic_sc19v4s` (same-dir `.tmp` → `fsync` → `rename` → dir `fsync`); rejects coarse-only restore in fine mode; enforces `prompt_profile_hash` at ingress and load.
  2. **Causal DAG `parent_b` (Not Proximity):** Previous-wave immutable `HeadSnapshotV3S` feeds Source 4 gather; `rec.parent_b` set strictly on nonzero causal velocity contribution (`prox_pb = 0` verified for mere proximity).
  3. **Atomic `PendingLifecycle`, Exact `(target_pred_key, target_horizon)`, Safe Protection & Monotonic Keys:** Single atomic CAS (`PEND_COMMITTED -> PEND_CLAIMED -> PEND_GROUNDED` vs `PEND_EXPIRED`), ambiguous `corr_id` & wrong-horizon rejection, non-overwriting `evacuate_to_protected`, and strictly monotonic 48-bit key allocation (`KEY_NONE` at boundary, zero XOR wrap alias).
  4. **Headless `--mode live` Runner:** Verified start → unattended silence (zero forced energy top-up, zero fabricated grounding from `z_hat_h1`) → atomic checkpoint → fresh `--ckpt-in` resume on both CUDA and Metal.
  5. **Supplement 2 Measured GPU Diagnosis & Targeted Fixes:** Replaced 512-slot linear scans with exact `16K` `RetainedDirEntry` directory + single authoritative cross-wave dispatcher (`deferred_ready = 0`). Explained identical 3060/3080 Ti `8K/1K` rates via SM starvation (`32` tiles / `26` nonempty vs 80 SMs: `124.6k` vs `135.9k trans/s`); at `64K/8K` (`256` tiles), RTX 3080 Ti scales **5.74×** to **`715.4k trans/s`** (`2.20×` RTX 3060's `325.1k`), and M5 Pro Metal hits **`971.3k trans/s`** (`332.1k` at `8K/1K`).
- **Acceptance Results (`0` warnings):** CPU Ref **16/16 PASS**, Metal **11/11 PASS**, RTX 3080 Ti **11/11 PASS**, RTX 3060 **11/11 PASS**.
- **Status:** **READY FOR BOUNDED FOUNDATION REVIEW** (do not merge or launch SO-20).

---

### `D026` (`2026-12-15T17:17 PST`) — Final Bounded PI Review `7755299351` Closure: Retention Integrity (P0-1) & True Live Silence (P0-2)
- **P0-1 (CUDA & Metal):** Dynamic `dir_cap = next_pow2(2 * (hot + cold + protected))`, tombstone open-addressing (`DIR_KEY_TOMBSTONE`) without foreign home-slot overwrite, restore-time validation of every retained key, exclusive per-slot try-locks for both readers & writers (`hot_locks`, `cold_locks`, `prot_locks`), safe `PROV_PINNED_RARE` evacuation failure rollback (`evac_deferred`), and dedicated immutable `PendingSourceAnchor[512]` populated before `PEND_COMMITTED`. Verified by adversarial test `G12` (>16K retained keys, wrap, restore, full `protected_rare`).
- **P0-2 (CUDA & Metal):** Separated `--obs-interval-sec` and `--sensory-interval-sec` (`<= 0` disables all ingress), removed arbitrary live fixture-to-pending grounding, and tracked `observed_packets_ingested`, `endogenous_imagined_acts`, and `outcomes_grounded` at source. Verified zero-input `--mode live --sensory-interval-sec 0` start → natural quiescence → atomic checkpoint → resume (`observed_packets_ingested = 0`, `outcomes_grounded = 0`) on Metal and RTX 3080 Ti.
- **Final Verification (`results/so19_v3s_bounded_closure.json`, `0` warnings):** CPU Ref **16/16 PASS**, Metal **12/12 PASS**, RTX 3080 Ti **12/12 PASS**, RTX 3060 **12/12 PASS**.
- **Status:** **READY TO MERGE** (do not merge or launch SO-20).
