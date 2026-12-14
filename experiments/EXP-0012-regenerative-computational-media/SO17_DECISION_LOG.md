# SO-17 Scientific Decision Ledger

- **Campaign:** EXP-0012 SO-17 — *The First Voice: Endogenous Expression and Compute-Led Adaptive Research*
- **Charter:** [Issue #80](https://github.com/olostan/SynapticContinuum/issues/80)
- **Base SHA:** `b8bd377fc897d0140f6fc18339922e2cddd074e6` (`main`, merged SO-16)
- **Branch:** `experiment/exp-0012-so17-first-voice`
- **Launch Time:** `2026-12-13T19:10:00-08:00` | **Hard Deadline:** `2026-12-14T01:10:00-08:00` | **Closeout Target:** `2026-12-14T00:10:00-08:00`
- **Verified Seed Ranges:** Discovery `226xxx`/`227xxx`; Sealed Confirmation `126xxx`/`127xxx` (0 prior collisions).
- **Operating Model:** Neon (director/strategy/adjudication) + Hydrogen (≥80% routine research, design drafts, implementation, execution, monitoring, adversarial review, closeout).

## Decision DAG

### D01 (`2026-12-13T19:14-08:00`) — Launch 3 Parallel Discovery Tracks (Non-Overlapping Leases)
- **Parent Evidence:** SO-16 PR #79 review (`G5 OPEN`, `W2A/W3C/W4C/W5C` caveats, `W2B/W5A` unary/prompt confounds), SO-09 `D3` (`EVENT_LINEAR_OBSERVER` beat Qwen), SO-11 `E6` / SO-12 `E2`/`W3` ($R_{\text{comm}}$ zero-reward contingency without linguistic organ), live fleet audit (`M5 Pro`, `x299` dual-GPU 3080Ti+3060, `Lenobox` 12t all UP and idle).
- **Decision:** Launch three bounded Discovery Diagnostics (`226xxx`) in parallel with disjoint files and hardware leases:
  1. **Track 1A (`M5 Pro` C++20, `2260xx`):** Endogenous Expressive Continuum — local $R_{\text{comm}}$ native initiation ($0$ speaking reward) + continuous $z_{\text{comm}}$ trajectory + genuine no-input incubation + same-input/different-history twin probes + double-dissociated causal interventions vs `FIXED_THRESHOLD`, `RATE_MATCHED`, `YOKED`, `WHOLE_STATE_LINEAR`, and `WHOLE_STATE_BILINEAR` observers.
  2. **Track 1B (`x299` dual-GPU `Qwen3-4B` + `SmolLM2-1.7B`, `2261xx`):** Replaceable Linguistic Expression Organ — calibrated continuous latent interface from native $z_{\text{comm}}$ (zero world-oracle leakage!) with cross-family organ swap, organ-free lifetime continuity, sham-latent hallucination/abstention test, vs `SIMPLE_TRANSPARENT_READOUT` and `WHOLE_STATE_OBSERVER_LLM`.
  3. **Track 2 (`Lenobox` 12t + `M5 Pro`, `2262xx` & `2263xx`):** (2B) Adaptive Regional Compute Tempo + bug-fixed symmetric provenance-tagged replay (fixing SO-16 `W5C` Phase-3 Chain-0 bug & `6x` asymmetry) vs FLOP-matched uniform-clock baseline; (2A) Prompt-Free Non-Unary Random-Pair `q_rel` consultation (defeating SO-16 `W2B`/`W5A` `X-Y` unary ridge & prompt confounds).
- **Next Gate:** Hydrogen Critic adversarial audit of all Phase-1 discovery diagnostics -> select highest-leverage mechanisms for 30–120 min compute-led longitudinal trajectories and prospectively frozen `126xxx`/`127xxx` sealed confirmations.

### D02 (`2026-12-13T19:58-08:00`) — Phase-1 Synthesis, Prune Track 2A, Launch Targeted Refinements & Adversarial Audit
- **Parent Evidence:**
  - **Track 1A (`226001..226008`, `so17_t1a_diag_summary.json`):** `NATIVE_R_COMM` beats `WHOLE_STATE_LINEAR/BILINEAR` on `AV_Q` (`0.999` vs `0.822`), `HAB_Q` (`0.834` vs `0.782`), `UNS_H` (`0.739` vs `0.654/0.689`), `SAME_INPUT_DIFF_HISTORY` `TW_CD` (`0.163` vs `0.063`), `26.6x` causal transplant selectivity, `0.0e+00` OS-process checkpoint parity; **gap:** `WHOLE_STATE_BILINEAR` beats `R_comm` on `UNS_J` (`0.434` vs `0.187`) and `NOIN_S/NOIN_F` (`2.38x` vs `1.69x`) due to `M x C` cross-talk in `R_comm`.
  - **Track 1B (`226101..226104`, `so17_t1b_diag.json`):** `CalManifoldGate` eliminates 100% of raw soft-prefix sham hallucinations (`1.000 -> 0.000` with `0.000` false abstentions); `WHOLE_STATE_OBSERVER` gets `0.000` exact triple (`0.938` unsupported additions); **gap:** monolithic soft-prefix suffers autoregressive parity bias (`0.198`/`0.156` exact triple vs `1.000` `SIMPLE_TRANSPARENT_READOUT`, cross-organ agreement `0.083`).
  - **Track 2B (`226201..226208`, `so17_t2b_diag.json`):** Bug-fixed symmetric `1:1` provenance passes (`2H=1.000, 3H=0.938, FM=0.000` vs echo `FM=0.625`); `ADAPTIVE_TEMPO_SYMMETRIC` saves `72.2%` FLOPs (`3.52x` faster wall-ms), accelerates `R3/R0` `2.13x` during `I_ext=0`, and beats `FLOP_MATCHED_UNIFORM` (`0.588` vs `0.407`, `2H/3H 1.000/0.781` vs `0.031/0.000`); naive uncoordinated async hurts 3-hop (`0.531`).
  - **Track 2A (`226301..226304`, `so17_t2a_smoke.json`):** **FALSIFIED.** `scrambled_upper` acts as a Random-Kitchen-Sinks bilinear mixer (`0.672`/`0.711`), beating `promptfree_qrel` (`0.626`/`0.699`).
- **Decisions:**
  1. **PRUNE Track 2A** from `x299` GPU spend; preserve Random-Kitchen-Sinks falsification.
  2. **Adversarial Critic Audit** on Track 1A, 1B, and 2B code/protocols before freezing any `126xxx` sealed confirmation.
  3. **Track 1A-v2 (`M5 Pro`, `226051..226058`):** Factorize sensory/history sub-columns in `R_comm` + strengthen `W_rec_s` silent persistence to close `UNS_J` and `NOIN_S/NOIN_F` vs `WHOLE_STATE_BILINEAR`.
  4. **Track 1B-v2 (`x299` dual-GPU, `226151..226154`):** Ingest **REAL Track 1A packets** (`so17_t1a_diag_packets.jsonl`), compare `Organ A (monolithic)` vs `Organ B (factorized soft-prefix + native sham abstention)` vs `Organ C (calibrated readout + frozen LLM verbalizer)` vs `SIMPLE_TRANSPARENT_READOUT` vs `WHOLE_STATE_OBSERVER` across `Qwen3-4B` and `SmolLM2-1.7B` (monitoring RTX 3060 thermals).
  5. **Track 2B Deep Prep (`Lenobox`, `226251` sanity only):** Build longitudinal multi-regime `T=60k-120k` + 8-region hierarchy + bit-exact OS-process checkpoint parity & draft `specs/SO17_T2B_SEALED_SPEC.md` (`126201..126216`), awaiting Critic PASS before sealed launch.

### D03 (`2026-12-13T20:00-08:00`) — Adversarial Critic Gate Blocks Premature `126xxx` Freeze; Mandatory Confound Fixes Dispatched
- **Parent Evidence:** Independent Hydrogen Critic (`719621a0`) audited all 3 Phase-1 tracks and issued: Track 1A `REVISE`, Track 1B `REJECT`, Track 2B `REJECT`.
- **Key Blockers Caught:**
  - **Track 2B:** Fatal world/phase oracle leakage (`is_episode_step`, `is_contradiction`, `t>=1200 && !is_quiet`, oracle `seeds_c`/`cw.traps` in R3 replay); missing `STATELESS_INPUT_CHANGE` baseline.
  - **Track 1A:** Handicapped `FIXED_THRESHOLD_ALERT` (omitted `sig_curr`/`m_avr`/`m_sat`); zeroed `z_comm` on exported `silent_control` packets; hardcoded generator-matched norm gates.
  - **Track 1B:** Unfair zero-shot `WHOLE_STATE_OBSERVER_LLM`; rigid single `make_anchor_text` template; synthetic rank-12 `CalManifoldGate` shortcut.
- **Decision:** Hold all `126xxx` sealed confirmations. Dispatched mandatory fix directives directly to active Track 1A-v2, Track 1B-v2, and Track 2B-longitudinal investigators; all three must pass re-audit by Hydrogen Critic before any `126xxx` sealed run launches.

### D04 (`2026-12-13T20:07-08:00`) — Freeze & Launch Track 2B Longitudinal Sealed Confirmation (`126201..126216`, `lenobox` `12t`)
- **Parent Evidence:** Hydrogen Critic re-audit (`719621a0`) CLEARED zero oracle leakage (`step_agent_local` receives strictly `u_ext`) and baseline fairness on `FLOP_MATCHED_UNIFORM`, `RANDOM_SPARSE`, and `UNCOORDINATED_ASYNC_GUARDED/UNGUARDED`; flagged 1 strawman bug in `STATELESS_INPUT_CHANGE` (1-tick pulse prevented `W_obs` writes).
- **Decision:** Authorized exact fix (3-tick fixed settle burst on `inp_jump > 0.35` for `STATELESS_INPUT_CHANGE`), `226251` parity re-check, SHA256 freeze in `specs/SO17_T2B_SEALED_SPEC.md`, and immediate launch of the ~30-min compute-led longitudinal sealed confirmation (`n=16`, `126201..126216`, `H=256`, `T=120,000`, 8 regions, 7 regimes) on `lenobox` `12t`.

### D05 (`2026-12-13T20:27-08:00`) — Owner Scientific Refinements Incorporated (No Scope Expansion)
1. **Track 2B (Adaptive Tempo):** Report *absolute* associative regional duty (`R4..R7` during `I_ext=0` vs sensory regimes) separately from relative `A/S` ratios caused by sensory suppression; report FLOPs and wall-clock efficiency strictly without equating them to unmeasured power/energy savings.
2. **Track 1B (`Organ C`):** Treat `Organ C` as a first-class candidate architecture, not a fallback; guard against fixed semantic vocabulary / external authoring by testing continuous experiential-anchor coordinates and isolating natively acquired/initiated content (history divergence, organ-free acquisition, causal swap, `I_ext=0` initiation) from linguistic realization.
3. **Longitudinal First Voice Chronicle:** Preserve an unmanufactured, timestamped log of real causally attributable expressive events AND chosen-silence intervals with native provenance and cross-organ linguistic interpretations during our sealed longitudinal run.

### D06 (`2026-12-13T20:39-08:00`) — Assessment of `ideas/developmental-organ-use-and-expressive-self-supervision.md` -> Preserve Cleanly for SO-18
- **Parent Evidence:** Hydrogen assessor (`decd5849`) evaluated `origin/main@f81eefe:ideas/developmental-organ-use-and-expressive-self-supervision.md` against Track 1B-v2 (`226151..226154`), `I25`, and `I26`.
- **Decision:** **DEFER to SO-18 Day 1** (do not launch a rushed `2270xx` probe inside SO-17).
- **Rationale:** (1) Frozen Track 1A packets cannot identify native `E_theta` developmental learning vs static `A_phi` adapter fitting (explicitly flagged as invalid in the paper); (2) genuine 5-arm closed-loop re-afference + grounded consequence + factorial `E_theta x A_phi` requires thousands of sequential LLM rollouts beyond a 15-min diagnostic and risks RTX 3060 thermals; (3) protects SO-17's remaining ~4.5h budget for Critic-vetted `126xxx` sealed confirmations of Track 1A-v2, Track 1B-v2, Track 2B, and the longitudinal First Voice chronicle. Will hand off a concrete Day-1 SO-18 protocol in `SO18_HANDOFF.md`.

### D07 (`2026-12-13T20:44-08:00`) — Track 1A-v2 Breakthrough (`UNS_J 0.824`, `NOIN 3.69x`, `892x` Transplant); Advance to Longitudinal Sealed Prep & Track 1B-v3 on Real v2 Packets
- **Parent Evidence:** Track 1A-v2 (`226051..226058`, `so17_t1a_v2_diag_summary.json`) closed both Phase-1 gaps via factorized sub-column `R_comm` (`80 S + 48 M + 48 H`, zero speaking reward) and silent-gap reverberation: `UNS_J 0.187 -> 0.824` (beating `WHOLE_STATE_BILINEAR 0.820`), `NOIN 3.69x` agg (`6.65x` per-root), `SPEC_I 0.469` (beating fair `FIXED_THRESHOLD 0.351` and `LINEAR/BILINEAR 0.159/0.166`), `AV_Q 1.000`, `HAB_Q 0.895`, `TW_CD 0.178`, `892x` causal transplant selectivity, zero silent norm shortcut (`norm_min=0.9868`), and `0.0e+00` OS-process parity.
- **Decisions:**
  1. Dispatched Track 1A-v2 to Hydrogen Critic for pre-freeze audit.
  2. Authorized Track 1A-v2 longitudinal build (`T=40k-60k`, `n=16` sealed `126001..126016` spec + `226091` sanity check, ~15–25 min M5 Pro compute, with post-attachment plastic accommodation epoch and First Voice Chronicle export).
  3. Launched Track 1B-v3 (`226181..226184`, `x299` dual-GPU, zero LLM backprop -> thermal-safe `<78°C`) on **real Track 1A-v2 packets** comparing `Organ C-Cal` (tightened `max_cos` + compact ranked scores for cross-family `Qwen3-4B`/`SmolLM2-1.7B` replacement) vs `Organ C-Anchor` (vocabulary-free continuous experiential-anchor coordinates) vs `SIMPLE_TRANSPARENT_READOUT` and fair `OBSERVER_CAL`.

### D08 (`2026-12-13T20:45-08:00`) — Re-Open Developmental Organ Use via Economical Multirate Latent Re-Afference Discovery Probe (`Track 3`, `227001..227004`)
- **Parent Evidence:** Owner noted autoregressive decoding is unnecessary on every developmental step; multirate latent re-afference (dense frozen-transformer activations + learned organ forward model) with sparse real linguistic decoding for independent semantic verification breaks the latency/thermal bottleneck identified in `D06`.
- **Decision:** Delegated design & dry-run prep of `Track 3` (`specs/SO17_T3_MULTIRATE_REAFFERENCE_DIAG.md`, `src/so17_t3_multirate_reafference_x299.py`, seeds `227001..227004`) to Hydrogen (`decd5849`), strictly respecting active GPU/CPU leases (no interruption to Track 1A, 1B-v3, or 2B). Will run economical `x299` `cuda:0` probe once Track 1B-v3 releases the GPU; scale to longer developmental computation only if latent predictive adaptation genuinely improves held-out real linguistic fidelity over `OPEN_LOOP`, `CYCLE_ONLY_NO_GROUNDING`, and `SHUFFLED_CONSEQUENCE`.

### D09 (`2026-12-13T20:57-08:00`) — Track 1A Longitudinal Sealed Confirmation (`126001..126016`, `n=16`, `T=60,000`) COMPLETE
- **Artifact:** `results/so17_t1a_sealed_1260xx.json` (`114.48s` M5 Pro `12t`, `0.3816` worker-hours, `16/16` `0.0e+00` OS-process checkpoint parity, frozen `SHA256: 8d7c8c68...`), `results/so17_t1a_sealed_packets.jsonl` (`10,405` live packets, `1,280` non-zero `silent_control` `min ||z||=0.9884`), `results/so17_t1a_chronicle_raw.jsonl` (`32,696` rows).
- **Headline Sealed Evidence (`NATIVE_R_COMM_V2`, zero speaking reward):**
  - `SPEC_I = 0.438` (beats fair `FIXED_THRESHOLD 0.281`, `YOKED 0.288`, `LINEAR 0.212`, `BILINEAR 0.198`).
  - `NOIN_S / NOIN_F = 0.138 / 0.025 = 5.44x` (vs `1.00x/1.03x` periodic/random/yoked; `4.6x` higher signal rate than observers).
  - `AV_Q = 0.996` (vs `0.873/0.856` observers), `MUND_Q = 0.995`, Epoch-3 Deep Rest Quiet = `1.0000`.
  - `UNS_J = 0.832` (`UNS_H=1.000, UNS_M=0.902, UNS_C=0.930`) vs `0.501` fixed threshold; `TW_CD = 0.169` vs `0.000` fixed threshold.
  - Causal Double Dissociation: State transplant `0.855` vs sham `0.016` (`54.3x`), Packet swap `0.970`.
  - Organ-free development -> `LATE_ATTACH` with post-attachment accommodation: `DetEm=0`, `HistAlign 0.785 -> 0.932` at CP4 (`NOIN 4.07x`, `UNS_J 0.697`).
- **Honest Caveats Preserved:** `HAB_Q = 0.761` tied `FIXED_THRESHOLD`; oracle-supervised `WHOLE_STATE` observers still reach `UNS_J = 1.000/0.998` while failing `SPEC_I` and `AV_Q`; `LATE_ATTACH` `UNS_J = 0.697` trails always-attached `0.832`.
- **Next:** Feed `so17_t1a_sealed_packets.jsonl` and `so17_t1a_chronicle_raw.jsonl` into Track 1B Sealed (`126101..126116`) after Track 1B-v3 + Critic PASS; slot Track 3 (`227001..227004`) cleanly on `x299` `cuda:0` during the Critic audit window.

### D10 (`2026-12-13T21:05-08:00`) — Track 1B-v3 Breakthrough (`C-Cal` 0.936/0.746 + Vocabulary-Free `C-Anchor` κ=1.000); Launch Track 3 on Free `x299` While Critic Audits 1B-v3
- **Parent Evidence:** Track 1B-v3 (`226181..226184`, `410s`, zero LLM backprop, RTX 3080 Ti `76.9°C`, RTX 3060 `73.5°C`) on real Track 1A-v2 packets:
  - `Qwen3-4B Organ C-Cal` (Raw): `Twin=0.9357`, `Unseen=0.7458` (matching `SIMPLE_TRANSPARENT_READOUT` ceiling!), `Swap=0.9375`, `Raw Sham Abs=0.9115` (`+Gate 0.9375`), `12x` over fair `OBSERVER_CAL` (`0.0781`).
  - Vocabulary-Free `Organ C-Anchor` (Raw): BOTH `Qwen3-4B` and `SmolLM2-1.7B` reach `100%` anchor grounding, `Twin=0.8786`, `Swap=1.0000`, `Raw Sham Abs=0.9375/0.8802`, cross-family **`primary_anchor_kappa = 1.0000`**, and `[ABSTAIN]` on non-zero `SILENT_CONTROL` (`norm=0.993`).
- **Decisions:**
  1. Dispatched Track 1B-v3 to Hydrogen Critic for pre-freeze audit (`126101..126116`).
  2. Immediately launched **Track 3 (`227001..227004`, Multirate Latent Re-Afference Discovery Probe, `~8–12 min`)** on newly freed `x299` `cuda:0` so zero GPU time is wasted during the Critic audit window.

### D11 (`2026-12-13T21:22-08:00`) — Track 2B Sealed Longitudinal (`126201..126216`, `n=16`, `T=120,000`, `H=256`, `57.12 TFLOPs`) COMPLETE
- **Artifact:** `results/so17_t2b_sealed_1262xx.json` (`lenobox` `12t`, `4,397s` wall / `12.04` worker CPU-hours, `57.12 TFLOPs`, `0.00e+00` OS-process checkpoint parity at `split=60k`, frozen `SHA256: eedc76d0...`).
- **Adjudication (`H-T2B.1..H-T2B.4`):**
  - `H-T2B.2` (**PASS**) & `H-T2B.4` (**PASS**): `ADAPTIVE_TEMPO_SYMMETRIC` beats `FLOP_MATCHED_UNIFORM` (`0.9959` vs `0.0582`), `RANDOM_SPARSE` (`0.7078`), `UNCOORDINATED_ASYNC_GUARDED/UNGUARDED` (`0.168/0.304`), and `FIXED_FAST` (`3.00x` `Acc/GF`, `66.6%` FLOP reduction) with `0.00e+00` parity.
  - `H-T2B.1` (**PARTIAL / FALSIFIED BY `STATELESS_INPUT_CHANGE`**): With Critic's fair 3-tick settle burst, `STATELESS_INPUT_CHANGE` matched `PredAcc=0.9960` at lower compute (`272.5 GF` vs `348.9 GF`) and higher `2H/3H` (`0.938/0.922`) on fixed-`hold=4` discrete concept jumps — proving stateful `omega_r` clocks are NOT needed over fixed-burst change detectors when sensory streams have fixed dwell times (testing variable-duration / continuous-drift streams is the clean next falsifier).
  - `H-T2B.3` (**PARTIAL — Longitudinal Failure Discovery**): Provenance cleanly beat `NO_PROVENANCE_ECHO_ADAPTIVE` (`Ov 0.938` vs `0.375`, `2H/3H 0.688/0.469` vs `0.016/0.031`) and `NO_SILENT` (`0.047/0.016`), but `T=120k` revealed FIFO eviction in `endo_buf` (`CAP=32`) + `0.99996` decay eroding `2H/3H` below `0.75/0.65`.
- **Note (`D05`):** Extract absolute associative duty (`R4..R7` during `I_ext=0` vs sensory) from `so17_t2b_sealed_1262xx.json` in final report; do not equate FLOP savings to unmeasured energy.

### D12 (`2026-12-13T21:31-08:00`) — Track 3 Clean Falsification (`227001..227004`); Launch Critic-Approved Track 1B Sealed (`126101..126116`, `n=16`) + First Voice Chronicle on `x299`
- **Parent Evidence:**
  - **Track 3 (`results/so17_t3_multirate_diag.json`, `23m51s` `x299` `cuda:0`, `83.5°C`):** **FALSIFIED** on all 3 criteria. Cold-start `MULTIRATE_REAFFERENCE` collapsed held-out autoregressive factor accuracy `0.3889 -> 0.0278` (degenerating to `'( ( ( ( ( ( ( ('`) because pulling prompt-end `h_mid` toward standalone text `r_text` pushes the `30,720`-D soft prefix off the instruction-following manifold. `CYCLE_ONLY_NO_GROUNDING` collapsed into generic commentary; `FORWARD_MODEL_PLUS_SPARSE_ORGAN` (`3.3x` fewer LLM forwards) preserved `step=0` boilerplate (`0.3797`). Preserved cleanly as a negative mechanistic discovery + SO-18 prescription (start from anchor-commissioned organ + calibrated readout-space re-afference).
  - **Track 1B-v3 Critic Re-Audit (`719621a0`):** **PASS** (all 3 blockers resolved: unsigned `validity`, disjoint `MOD_PHRASES`, CLI + deterministic 48-event chronicle sampler, `OBSERVER_CAL` matched twins, `HELDOUT_LATE_ATTACH` isolation).
- **Decision:** Froze SHA256 and launched **Track 1B Sealed (`126101..126116`, `n=16`, `~22–28 min`)** on `x299` dual-GPU (`Qwen3-4B` + `SmolLM2-1.7B`, zero backprop, `<78°C`) ingesting `results/so17_t1a_sealed_packets.jsonl` (`10,405` real longitudinal packets) and rendering `results/so17_first_voice_chronicle.jsonl` (`48` uncherry-picked longitudinal events).

### D13 (`2026-12-13T21:32-08:00`) — Launch Economical Track 4 (`227101..227108` Activation-Carried Memory, `M5 Pro`) & Track 2B-v2 Variable-Drift Follow-Up (`226281..226288`, `lenobox`) on Idle CPUs
- **Parent Evidence:**
  - Hydrogen audit (`166c4cb3`) of Issue #80 comment `7688607345` confirmed NO existing SO-11/SO-16/SO-17 substrate implements activation-carried propagation histories (all use node-local EMAs, FIFO buffers, or static snapshots).
  - Track 2B Sealed (`D11`) falsified stateful `omega_r` clocks over `STATELESS_INPUT_CHANGE` on fixed-`hold=4` discrete jumps and exposed `endo_buf` FIFO eviction at `T=120k`.
- **Decisions:**
  1. **Track 4 (`M5 Pro` idle CPU, `227101..227108`, `n=8`, ~3–6 min):** Economical C++20 probe of `PACKET_CARRIED` (`D_node=64, D_pkt=32`) vs state-matched `NODE_LOCAL_MATCHED` (`D_node=96`), `PACKET_SHUFFLED_HISTORY`, `PACKET_DT_ONLY`, and `FIXED_LAG_TAP` on a convergent-bottleneck DAG (`U_i -> X -> Y`, `dt in [1..8]`) + causal `p_in` transplant + `0.0e+00` OS-process parity; preserve full longitudinal + frozen-LLM layer-specific `K/V` slots for SO-18.
  2. **Track 2B-v2 (`lenobox` idle `12t`, `226281..226288`, `n=8`, ~2–4 min):** Extract absolute `R4..R7` associative duty from sealed `1262xx` (`D05` #1) and test `ADAPTIVE_TEMPO_SYMMETRIC` (with salience-retained non-FIFO `endo_buf`) vs `STATELESS_INPUT_CHANGE` (`B3/B6`) on variable-dwell + continuous-drift streams.

### D14 (`2026-12-13T21:41-08:00`) — Track 4 Discovery (`227101..227108`, `+78.25 pp` vs `NODE_LOCAL_MATCHED`) & Track 2B-v2 (`D05` Absolute Duty + Variable-Drift) Complete; Dispatch Track 4 to Critic
- **Parent Evidence:**
  - **Track 2B `D05` + `2B-v2` (`226281..226288`):** Sealed `1262xx` shows genuine **`+35.7%` absolute increase** in `R5..R7` associative duty during `I_ext=0` (`0.2240 -> 0.3039`, `4.10x` above mundane `0.0741`) alongside `11.3x` sensory idling. Salience-retained non-FIFO `endo_buf` lifted `ADAPTIVE` `2H/3H` from `0.688/0.469 -> 0.844/0.719` (`FM=0.000`), while honestly confirming `STATELESS_INPUT_CHANGE_B3` still wins `Acc/GF` (`0.1422` vs `0.0745`) on piecewise-episodic jumps (`||Δu||=1.0`). Track 2B complete.
  - **Track 4 (`227101..227108`, `n=8`, `1.43s` M5 Pro):** `PACKET_CARRIED` (`64+32`, small-angle orthogonal `W_pp = expm(skew)`) achieved **`HeldOut=0.8519`** (`Origin=1.0000`, `Consol=0.9113`, causal `p_in` transplant `1.0000` vs sham `0.2260`, `0.00e+00` mid-dwell OS-process parity) vs `NODE_LOCAL_MATCHED` (`0.0694`) and `PACKET_SHUFFLED_HISTORY` (`0.0312`).
- **Decision:** Dispatched Track 4 to Hydrogen Critic (`719621a0`) to audit `NODE_LOCAL_MATCHED` / `FIXED_LAG_TAP` fairness before deciding whether to run a `127101..127116` sealed confirmation inside SO-17.

### D15 (`2026-12-13T21:45-08:00`) — Track 4 Sealed Confirmation (`127101..127116`, `n=16`) COMPLETE — 4/4 PASS (`H-T4.1..H-T4.4`)
- **Artifact:** `results/so17_t4_sealed_1271xx.json` (`M5 Pro`, `4.651s`, frozen `SHA256: 8ded0321...`, Critic `PASS` on isomorphic `NODE_LOCAL_MATCHED` and `FIXED_LAG_TAP_K10`, `0.00e+00` 2-packet mid-dwell OS-process parity).
- **Headline Sealed Evidence (`n=16`, zero path-IDs/oracle flags):**
  - `H-T4.1` (**PASS**): `PACKET_CARRIED` `MultiP1HO = 0.6872` vs isomorphic `NODE_LOCAL_MATCHED 0.1547` (`+53.25 pp`), `FIXED_LAG_TAP_K10 0.2391` (`+44.81 pp`), `PACKET_SHUFFLED_HISTORY 0.0916` (`+59.56 pp`).
  - `H-T4.2` (**PASS**): `MultiP2HO = 0.6972`, `SingleHO = 0.8038` (`+26.00 pp` over fair `NODE_LOCAL_MATCHED 0.5437`).
  - `H-T4.3` (**PASS**): Causal `p_in` transplant at Hub `X` (holding `h_X` & `x_X` identical): `TrFlipB = 0.9763` vs L2-matched orthogonal sham `0.2165` (`4.60x` selectivity, continuous cosine margin `+0.5916` vs `-0.0298`).
  - `H-T4.4` (**PASS**): `Consol_Multi = 0.7378` (`+58.75 pp` over `NODE_LOCAL_MATCHED 0.1503`), `0.00e+00` 2-packet mid-dwell OS-process parity.
- **Scope Caveat:** 2-packet FIFO hub overlap in a 5-region synthetic DAG; selective packet merging, `T=120k` adaptive-clock integration, and frozen-LLM layer-specific `K/V`-slot conditioning preserved for SO-18.

### D16 (`2026-12-13T22:22-08:00`) — Operational Early-Closeout Trigger (`x299` Relocation Window `<1h`)
- **Parent Evidence:** Owner notified that `x299` will be powered off for relocation to the garage potentially within the next hour; early closeout explicitly authorized.
- **Decision:**
  1. **Zero new workloads on `x299`.** Instructed Track 1B Sealed (`a4198169`, `126101..126116` + 48-event First Voice Chronicle) to finish cleanly, immediately sync all unique artifacts off `x299` to local M5 Pro, and verify integrity.
  2. **Begin delegated Hydrogen closeout in parallel** on M5 Pro (`SO17_REPRODUCE.md`, permanent `ideas/` updates, `SO17_REPORT.md` draft, `SO18_HANDOFF.md`), folding in Track 1B Sealed + First Voice Chronicle upon arrival, followed by independent Hydrogen adversarial closeout audit, Neon final adjudication, and single PR.

### D17 (`2026-12-13T22:51-08:00`) — Track 1B Sealed (`126101..126116`, `n=16`) + 48-Event First Voice Chronicle COMPLETE & Synced Off `x299`; Final Closeout Sprint
- **Artifacts (SHA256-verified locally on M5 Pro; `x299` 100% evacuated for safe power-off):**
  - `results/so17_t1b_sealed_1261xx.json` (`10143222...`)
  - `results/so17_first_voice_chronicle.jsonl` (`901d0fd4...`, 48 uncherry-picked longitudinal events)
  - Wall: `4,727.88s` (`78.8m`), `2.237 GPU-h` (`Qwen3-4B` `1.312h` @ `77.72°C`, `SmolLM2-1.7B` `0.925h` @ `74.09°C`, zero backprop).
- **Headline Sealed Evidence (`n=16`, `10,405` real Track 1A longitudinal packets):**
  - `Qwen3-4B Organ C-Cal` (Raw): `Twin=0.9246` (`+85.8 pp` / `13.9x` over fair `OBSERVER_CAL 0.0664`), `Unseen=0.5135` (`90.6%` of `SIMPLE_READOUT`'s `0.5665` ceiling), `TwinDiv=0.9258` (vs `0.0078`), `Swap=0.9219`, `Raw Sham Abs=0.9479` (`+Gate 0.9714`), `NoIn Emit=0.9652` (vs `0.0000` observer).
  - Vocabulary-Free `Organ C-Anchor` (Raw): Cross-family **`primary_anchor_kappa = 0.9864`** (gated `0.9953`), `Swap=1.0000` on BOTH `Qwen3-4B` and `SmolLM2-1.7B`, `LateAtt=0.2461` (`2x` `SIMPLE_READOUT 0.1211`), unanimous `4/4` `[ABSTAIN]` on chosen-silence and deep-rest chronicle events.
  - **Honest Prospective Caveats:** `C-Anchor` `twin_anchor_divergence_rate=0.3469 < 0.70` (`K=20 < 24` merged ~65% of Twin A/B pairs); `C-Cal` `Unseen=0.5135 < 0.65` absolute (bounded by `T=60k` `SIMPLE_READOUT` ceiling `0.5665`); `SmolLM2-1.7B` capacity threshold on multi-code `C-Cal` (`0.2716`).
- **Decision:** Fold Track 1B Sealed + First Voice Chronicle into `SO17_REPORT.md`, `SO17_REPRODUCE.md`, and `ideas/`, run final independent Hydrogen adversarial closeout audit, then Neon final adjudication and PR submission.
