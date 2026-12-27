# SynapticContinuum V4 — Campaign 07 Decision Journal ("The Reflective Continuum")

- **Charter:** [Issue #117](https://github.com/olostan/SynapticContinuum/issues/117)
- **Starting `main`:** `8d4ecc9477d317a61f80fcb0eaed13aeba19dfaa` (merged PR #114)
- **Branch:** `feat/v4-dev-campaign-07`
- **Launch:** `2026-12-26 19:05:15 PST` (`2026-12-27 03:05:15 UTC`)
- **Envelope:** Up to 6h wall-clock (`deadline 2026-12-27 01:05:15 PST`), reserving final 30–45 min for closeout, verification, fleet doc update, and PR preparation. No self-merge, no automatic gate promotion.

---

## Entry 1 — 2026-12-26 19:06 PST — Verified Hardware Discovery & Fleet State

Rediscovered actual hardware locally on `x299` (prior `RTX 3060` entry in `RESEARCH_FLEET.md` is now historical):

- **CUDA Toolkit:** `/usr/local/cuda-13.5` (`nvcc 13.5.79`, `nsys`, `ncu`, `compute-sanitizer` present; Driver `620.70.06`, CUDA UMD `13.5`).
- **`x299 cuda:0` — `NVIDIA GeForce RTX 3080 Ti` (`PCI 0000:1a:00`, `CC 8.6` / `sm_86`)**
  - SMs: `80` | VRAM: `11.65 GiB` total (`12,288 MiB` nominal), `11.40 GiB` free
  - L2: `6.00 MiB` (`6,291,456 B`) | MaxPersistingL2: `4.12 MiB` | AccessPolicyWin: `128.00 MiB`
  - BusWidth: `384-bit` | PCIe: max Gen3 x16 (idle Gen1 x16) | Max SM/Mem clocks: `2100 / 9501 MHz` | Power cap: `350 W`
  - `ClusterLaunch=0`, `CooperativeLaunch=1`, `MemoryPools=1`, `AsyncEngineCount=2`
- **`x299 cuda:1` — `NVIDIA GeForce RTX 5060 Ti` (`PCI 0000:68:00`, `CC 12.0` / `sm_120`, Blackwell)**
  - SMs: `36` | VRAM: `15.53 GiB` total (`16,311 MiB` nominal), `12.73 GiB` free (external `hmind/venv-workers/bin/python` holds `2,730 MiB`; left untouched)
  - L2: **`32.00 MiB`** (`33,554,432 B`, **`5.33×` RTX 3080 Ti**) | MaxPersistingL2: **`20.00 MiB`** (**`4.85×`**) | AccessPolicyWin: `128.00 MiB`
  - BusWidth: `128-bit` | PCIe: Gen3 x8 (platform max Gen3) | Max SM/Mem clocks: `3210 / 14001 MHz` | Power cap: `180 W` (max `198 W`)
  - **`ClusterLaunch=1`** (thread block clusters / distributed shared memory supported), `CooperativeLaunch=1`, `MemoryPools=1`, `AsyncEngineCount=2`
  - Topology `GPU0 <-> GPU1`: `NODE` (both NUMA 0, Intel i9-10920X 12c/24t, `62 GiB` RAM)
- **`m5` (`mac.lan`):** Reachable via SSH (`arm64`, `18` cores, `64 GiB` RAM).

**Note on `rlease`:** `rlease` is not installed in PATH on `x299`; we respect the external `hmind` python process on `cuda:1` and stay well within free VRAM.

---

## Entry 2 — 2026-12-26 19:08 PST — Scientific Diagnosis & Campaign 07 Strategy (`I56`)

Reading the actual C06 code (`significance_field.cpp` `endo_update_assemblies_locked()` and `query_native_expression()`):
1. C06's $T=5$ silence relaxation is **diffusive averaging**: each assembly pulls its 4D `h_cur[k]` toward the weighted mean of neighbors `h_cur[j]`, and `z_endo_synth` is a weighted linear blend of `z_anchor` vectors. It cannot pose competing candidate interpretations, evaluate which candidate best explains multiple remembered clues, or selectively flip its stance.
2. C06's `ConcernSlot`s are transient and capped at 12; there is no dormant **Sustained Interest** that sleeps at zero polling across unrelated chapters, re-awakens selectively on later resonant clues, runs bounded non-circular explanatory reconsideration during quiet, and closes cleanly on resolution or disengages cleanly when unresolvable.
3. With `RTX 5060 Ti`'s **32 MiB L2 cache (20 MiB persisting L2)** and `ClusterLaunch=1`, a **Reflective Field** of up to dozens of dormant interests + competing hypotheses + acquired cue/transition banks fits entirely L2-resident for microsecond-scale parallel counterfactual scoring during silence, while keeping legitimate quiet genuinely idle.

### Planned Waves (Breadth-First Fleet Allocation)
- **Wave 1 (Design + Lab):** Implement durable idea `I56` and standalone reproducible **C07 Reflective Reconsideration Lab** (`v4/apps/v4_eval_c07_reflective_lab.cpp`) comparing **7 competing laws** head-to-head on multi-chapter chronological stories with unseen holdouts, silent gaps, unrelated distractors, no-answer/ambiguous cases, mundane cases, and *correct-original-stance* controls:
  1. `RECON_OFF` (C06 baseline: no sustained interest / diffusive only)
  2. `RECON_DIFFUSIVE` (sustained interests + C06 diffusive averaging)
  3. `RECON_SURPRISE_ONLY` (reactive surprise persistence without hypothesis discrimination)
  4. `RECON_VECTOR_AVG` (associative vector averaging of retrieved clues)
  5. `RECON_EXPLANATORY` (**candidate**: competing discrete anchored hypotheses, multi-clue retrodictive/predictive scoring over acquired transitions + contradiction penalty, strict non-circularity guard separating internal belief from `DIRECT_OBSERVED`)
  6. `RECON_EXPLANATORY_SHAM` (compute-matched shuffled transition keys)
  7. `RECON_EXPLANATORY_NO_SILENCE` (zero-input silence reconsideration disabled)
- **Wave 2 (CUDA L2-Resident Kernel & `sm_120` Hardware Study):** Build `v4/backends/cuda_recon_kernels.cuh` with a single portable mathematical contract across CPU, CUDA `sm_86` (`3080 Ti`), CUDA `sm_120` (`5060 Ti`), and Metal. Benchmark & `nsys`/`ncu`/`compute-sanitizer` profile **L2-resident persisting window** and optional **cluster-launch (`sm_120`)** specialization vs standard block execution on realistic multi-interest/multi-clue workloads.
- **Wave 3 (Runtime Integration `V4SF v7`, `V4C2 schema=14`, Living Forks):** Integrate the winning `InterestField` / `ReconsiderationLaw` into `SignificanceField` (`V4SF v7`) with full causal ancestry logging (`interest_id`, `origin_release_seq`, `supporting_cue_seqs[]`, `stance_before_seq`, `stance_after_seq`, `p_before/after`, `synthesis_ms`, `emission_ms`), fail-closed checkpoint continuity, and run real matched-prefix forks on `x299 gpu0` (`3080 Ti`), scaled long-horizon living individuals on `x299 gpu1` (`5060 Ti`), and portable Metal living reference + smoke on `m5`.
- **Wave 4 (Prospective Confirmation, Fleet Doc Update & Closeout):** Freeze winning law parameters, run fresh-seed unseen holdout confirmations, verify ASan/UBSan + `compute-sanitizer --tool racecheck`, update `RESEARCH_FLEET.md` with measured `3080 Ti` + `5060 Ti` facts, write `docs/CAMPAIGN_07_REPORT.md` with trace-backed ordinary-language vignettes.

---

## Entry 3 — 2026-12-26 19:15 PST — Wave 1 Discovery: Confidence-Gated Reconsideration (`n=32` seeds)

First run of `v4_eval_c07_reflective_lab` exposed a classic Hebbian associative trap: unit-normalizing `W_rev * cue_z` amplified weak random noise into unit vectors, causing `WkUnr = 2.94/4` false awakenings and `D3_Keep = 0.72`.

**Fix (principled, non-hack):** Gate `W_fwd` and `W_rev` associative projections by their **unnormalized magnitude** (`conf = min(1.0, ||W * x||)`), raise `wake_sim` to `3σ`-calibrated `0.38` in 64D, and make prior inertia contraction **evidence-gated** (`n_obs > 0`).

**Result (`docs/campaign07_evidence/wave1_reflective_lab.json`, `n=32` seeds/law):**
- **`RECON_EXPLANATORY`**: `D1_Flip = 1.00` (`pR = 0.990`, `Settled = 1.00`), `D2_Acc = 1.00` (`pR = 0.900`), `D3_Keep = 0.94`, `D4_Dis = 1.00` (`3.00` sweeps), `D5_Spu = 0.00`, `D6_Leak = 0.0000`, `WkRel/Unr = 1.00/0.19` (**`15.5×` fewer false awakenings!**).
- `RECON_DIFFUSIVE`: `D1_Flip = 0.00` (`pR = 0.353`), `D2_Acc = 0.00` — confirms C06 diffusion washes beliefs toward `0.50` without discriminating.
- `RECON_SURPRISE_ONLY`: `D1_Flip = 0.03`, `D2_Acc = 0.03`.
- `RECON_VECTOR_AVG`: `D1_Flip = 0.03`, `D2_Acc = 0.03`.
- `RECON_EXPLANATORY_SHAM`: `D1_Flip = 0.53` (`pR = 0.539`), `D2_Acc = 0.47` (`pR = 0.519`).
- `RECON_EXPLANATORY_NO_SILENCE`: `D1_Flip = 0.00` (`pR = 0.350`), `D2_Acc = 0.00`.

---

## Entry 4 — 2026-12-26 19:20 PST — Wave 2 CUDA Kernel, `racecheck` & Real-Embedding Story Vignettes

1. **CUDA Kernel (`v4/backends/cuda_recon_kernels.cuh`)** compiled for both `sm_86` and `sm_120`:
   - Exact GPU↔CPU parity: **`max_p_diff = 1.192e-07`** on BOTH RTX 3080 Ti and RTX 5060 Ti.
   - `compute-sanitizer --tool racecheck`: **`0` hazards (`0` errors, `0` warnings)**.
   - Throughput (`n_banks=64`, `2,048` simultaneous multi-clue reflective interests, `14.16 MiB`):
     - **RTX 3080 Ti (`sm_86`, 80 SMs, 350W):** `594.69 us/sweep` (**`3.44M` interests/sec**, `9.8K`/sec/W).
     - **RTX 5060 Ti (`sm_120`, 36 SMs, 32 MiB L2, 180W):** `836.04 us/sweep` (**`2.45M` interests/sec**, **`13.6K`/sec/W` — `1.38×` more throughput/W!**). Beats 3080 Ti at `n_banks=4` (`66.38 us` vs `69.13 us`).
     - Persisting L2 `accessPolicyWindow` was neutral (`±0.1%`) at `<= 14.16 MiB` because the working set already fits in L2 during tight sweeps (honest null).
2. **Real-Embedding Chronological Story Study (`v4_eval_c07_story_reflective`):**
   - On `StoryWorld C06` (`Alderbrook` + `Pinehollow`): `RECON_EXPLANATORY` achieved **`16` settled interests** (vs `0` diffusive/surprise/vecavg, `4` sham), **`74` sweeps** (vs `196–203` baselines), and **`0.1683` `BiasHit`** (`7.25×` vs `SHAM 0.0232`, `9.9×` vs `NO_SILENCE 0.0170`).
   - Trace-backed vignette `INTEREST 12`: `ab_ch07` metallic jingle under skiff (`seq=48`) flipped from surface Old-Arthur stance (`seq=5`, `0.62 → 0.04`) to 6-chapter-old silver pocket compass anchor (`seq=4`, `0.38 → 0.96`, `H: 0.66 → 0.15`) after Pip/compass clues (`seq=49,50`).
   - Honest caveat on `INTEREST 10`: correctly linked intact footbridge (`seq=34`) back to Fred's Ch.3 collapse rumor (`seq=19`), but associative `W_fwd`/`W_rev` cannot yet represent *negation/disconfirmation* separately from *topical relevance*.
   - On unseen 18-ch `Riverbend Almanac`: `RECON_EXPLANATORY` achieved **`9` settled** (vs `1` sham, `0` baselines), **`138` sweeps** (vs `322–343`), and highest `BiasHit = 0.0749`.
   - Fail-closed `V4RI v1` checkpoint round-trip: `14/14` **OK**.

---

## Entry 5 — 2026-12-26 19:27 PST — Wave 3 Live Fleet Runs & Cross-Platform Check

1. **`x299 cuda:1` (`RTX 5060 Ti`, `sm_120`, unseen 18-ch *Riverbend Almanac*, 30s, `108K items/s`):**
   - `RB_explanatory` (`prosp=235`): **`sel_err = 0.3896`**, `p2_err = 0.3710`, `birth=32, wake=60, swp=151, flip=7, settled=20, diseng=15, leak=0`.
   - `RB_off` (`prosp=235`): `sel_err = 0.3942`, `p2_err = 0.3005`.
   - `RB_sham` (`prosp=232`): `sel_err = 0.3972`, `p2_err = 0.2999`, `wake=84, swp=187, flip=9, settled=3, diseng=52`.
   - `RB_diffusive` (`prosp=235`): `sel_err = 0.4152`, `p2_err = 0.2911`, `wake=90, swp=204, flip=0, settled=0, diseng=61`.
   - Exact same-cohort (`235/235/235`) live win on `sel_err` (`-0.0046` vs `off`, `-0.0256` vs `diffusive`); honest `p2_err` tradeoff noted (`0.3710` vs `0.2911–0.3005`).
2. **`x299 cuda:0` (`RTX 3080 Ti`, `sm_86`, real `V7RI` matched-prefix forks `Alderbrook 30s → Pinehollow 25s`):**
   - All 5 forks verified `restore_transition_applied = true`, `leaked_rejected = 0`, `nonfinite_rejects = 0`.
   - `F_explanatory`: `+4` new births (`6→10`), `3` flips (vs `0` diffusive/nosilence/off), `6` settled, `83` sweeps (vs `99`/`101` sham/diffusive), `11` disengaged (vs `23`/`23`).
   - **Honest negative/mixed forecast metric:** on short disjoint *Pinehollow* (`prosp = 36..45` unequal cohorts), `F_explanatory` (`0.5613`) trailed `F_diffusive` (`0.4746`, `prosp=45`), `F_nosilence` (`0.5419`, `prosp=39`), and `F_off` (`0.5474`, `prosp=39`).
3. **Safety & Portability:**
   - `v4_eval_c07_story_reflective_asan` (**ASan+UBSan**): clean (`0` errors, `0` leaks, `0` UB).
   - `make -C v4 check-headers CUDA_ARCH=sm_86` and `CUDA_ARCH=sm_120`: both **OK**.
   - `m5` (`mac.lan`, Apple M5 Pro `clang++` arm64): `check-headers` **OK**, `v4_eval_c07_reflective_lab --seeds 16` reproduced `D1_Flip=1.00`, `D2_Acc=1.00`, `D3_Keep=0.94`, `D6_Leak=0.0000`.
4. **Pending:** `task-152` running 3-seed *Riverbend* confirmation (`seeds 7201–7203`) on `RTX 5060 Ti` (`cuda:1`).

---

## Entry 6 — 2026-12-26 19:24 PST — Wave 4 3-Seed Confirmation (`RTX 5060 Ti`) & Closeout

Fresh 3-seed *Riverbend Almanac* confirmation (`seeds 7201–7203`, `~237` prosp/run, `docs/campaign07_evidence/wave4_rb_3seed_5060ti.json`):
- **`explanatory`**: `mean_sel = 0.4202` (`0.4048, 0.4579, 0.3980`), `mean_p2 = 0.3738`, **`settled = 20.0`**, **`diseng = 15.3`**, **`sweeps = 149.3`**, `flips = 7.0`.
- **`off`**: `mean_sel = 0.4052` (`0.3917, 0.3996, 0.4242`), `mean_p2 = 0.3370`.
- **`sham`**: `mean_sel = 0.3967` (`0.3989, 0.4013, 0.3898`), `mean_p2 = 0.3019`, `settled = 3.7`, `diseng = 50.7`, `sweeps = 190.7`, `flips = 7.3`.
- **`diffusive`**: `mean_sel = 0.4695` (`0.5627, 0.4472, 0.3986`), `mean_p2 = 0.2998`, `settled = 0.0`, `diseng = 59.7`, `sweeps = 200.0`, `flips = 0.0`.

**Honest conclusion:** Mechanism-level reflective dynamics (`settled`, `disengaged`, `sweeps`, `flips`) replicated **`3/3` seeds**. The Wave 3 single-seed `sel_err` win (`0.3896`) did **not** replicate across `7201–7203` (`explanatory 0.4202 > off 0.4052 > sham 0.3967`). Root cause: unconditional `query_interest_bias()` in `query_frontier_priority()` steals frontier priority away from immediate next-step prediction on unrelated chapters. Moving to closeout and PR preparation.

---

## Entry 7 — 2026-12-26 19:45 PST — PR #118 Open + Waves 5–6 Breakthroughs & Wave 7 Launch

- **Published PR:** `https://github.com/olostan/SynapticContinuum/pull/118` (`feat/v4-dev-campaign-07` @ `ed1474d`).
- **Wave 5 (`wave5_signed_polarity_lab.json`, `n=32`):** Origin-removed residual + learned `W_contra` hit `P1_DisC=1.000`, `P2_Conf=1.000`, `P3_Neut |Δp|=0.015` (wake `1.00`), `P4_Indir=1.00`, `P5_Mix=0.997` (vs `0.758` unsigned, `0.502` sham).
- **Wave 5 (`wave5_storyworld_signed.json`):** Compass `INTEREST 14` sharpened to `p=[0.62,0.38] → [0.02,0.98]` (`H: 0.66 → 0.11`). Decoupled dual-budget attention cut unrelated `BiasHit` **`10.9×`** (`0.1683 → 0.0155`). Sweeps dropped to `67`.
- **Wave 6 (`wave6_sphere_tangent_contrast.json`, `n=32` + real `StoryWorld C06`):** Exact sphere-tangent decomposition $\mathbf{u}_{\text{shared}} = \text{unit}(h_1+h_2) \perp \mathbf{u}_\Delta = \text{unit}(h_1-h_2)$ hit `SimCat=0.999`, `DisC=1.000`, **`REAL_Mittens=0.962`** (vs `0.571` unsigned, `0.649` origin residual)! Exposed precision-weighting tradeoff vs indirect `REAL_Compass` (`0.023` when static `u_delta` overpowered `W_fwd`/`W_rev`).
- **Active GPU Jobs:**
  - `cuda:1` (`RTX 5060 Ti`): `task-194` — Wave 6 fresh 3-seed *Riverbend* (`7201–7203`) with decoupled dual-budget attention.
  - `cuda:0` (`RTX 3080 Ti`): `task-195` — Wave 7 **10-minute continuous living individual** (`L_LONG_10M`, `--silence-after-sec 120 --silence-dur-sec 60`, `--microscope-interval-sec 10`, checkpoints every 60s).

---

## Entry 8 — 2026-12-26 19:47 PST — Wave 6 Breakthrough Replicated (`RTX 5060 Ti`, `seeds 7201–7203`)

Re-ran the **exact same 3 seeds** (`7201, 7202, 7203`) on unseen 18-ch *Riverbend Almanac* after deploying **signed residual polarity + decoupled dual-budget attention** (`wave6_rb_dualbudget_5060ti.json`):
- **Wave 4 `explanatory` (unconditional bias):** `mean_sel = 0.4202`, `mean_p2 = 0.3738`, `settled = 20.0`, `diseng = 15.3`, `sweeps = 149.3`, `flips = 7.0`.
- **Wave 6 `explanatory` (decoupled dual-budget + signed polarity):** **`mean_sel = 0.3983` (`-0.0219`)**, **`mean_p2 = 0.3170` (`-0.0568`)**, **`settled = 25.0` (`+5.0`)**, **`diseng = 9.0` (`-41%`)**, **`sweeps = 118.7` (`-20%`)**, **`flips = 13.0` (`1.86×`)**!
- **Wave 6 `off` (paired C06 baseline):** `mean_sel = 0.4379` (`0.3919, 0.4081, 0.5137`), `mean_p2 = 0.3431`.
- **Net gain vs `off`:** **`-0.0396` on `sel_err`**, **`-0.0261` on `p2_err`**, tighter seed variance `[0.3947, 0.3893, 0.4111]`.
- **Waiting on:** `task-195` (`RTX 3080 Ti` 10-minute continuous living individual `L_LONG_10M`).

---

## Entry 9 — 2026-12-26 19:54 PST — Wave 7 Live 10-Minute Individual Observed via Vivarium (`L_LONG_10M`)

Observed **`L_LONG_10M`** live through `v4/tools/vivarium_inspect.py` (`x299 cuda:0` RTX 3080 Ti, `599,999 ms`, `329,318` ticks, `67.8K items/s`, `0` drops, `0` leaks, `0` NaNs):
- Developmental arc (`t=0..78.2s`, `obs=1..57`): **`15` interests born**, **`31` selective wakes**, **`60` reflective sweeps**, **`5` endogenous stance flips**, **`12` cleanly settled**, **`6` cleanly disengaged**.
- Forecast error improved across lifetime: `sel_err: 0.7307 → 0.5950`, `p2_err: 0.6029 → 0.4896`.
- Genuine 60s silence window (`t=120.3..180.4s`): `silC: 382 → 395`, **`expr: 17 → 19`** (`18/19` silence-synthesized, `284` quiet skips = `93.7%` quiet), **`0` spurious reflective polling** (`swp: 60 → 60`, `5,856` total retro quiet skips).
- Honest observation: corpus exhausted at `t=78.2s`; `t=180..600s` demonstrated stable post-story legitimate quiet (`0` drift, `0` runaway activity), confirming multi-story interleaved streams are needed for multi-hour continuous development.

---

## Entry 10 — 2026-12-26 20:01 PST — Wave 8 Forensic Diagnosis & Endogenous Renewal Breakthrough (`I58`)

**Forensic finding on `L_LONG_10M`:** The GPU was **not** idle after `t=150s` (`batches_executed: 71,667 → 285,322`), yet *every* cognitive/reflective/expressive loop froze (`astSw: 90→90`, `retSw: 79→79`, `retSk: 1,405→5,846`, `silC: 395→395`, `expr: 19→19`, `exSk: 60→284`, `c7sw: 60→60`). Root causes: (1) one-way terminal `SETTLED`/`DISENGAGED` sinks in `ReflectiveInterestField` with zero endogenous cross-memory trigger; (2) `77/134` `is_silence=1` placeholders in `StoryWorld C06` turning into fake `-0.73` anti-correlations under `-mu` mean-centering; (3) unidirectional habituation ratchets (`cue.hab`, `concern.hab`, `expr_hab`).

**Solution (`I58`, `wave8_endogenous_renewal.json`):** Bounded `O(1)` non-periodic cross-memory tension discovery (`rel_ab >= θ_rel && tension_ab = rel_ab*(1 - dir_sim) >= θ_ten`, `is_observed = false`, automatic earned quiet once pair cursor finishes).
- Controlled `n=32`: **`ENDO_RECOMB_REAL` `clash_discovered = 1.00`** (`mundane_false_pos = 0.00`, `ticks_to_quiet = 3.0`) vs `0.00` `SHAM` and `0.00` `NO_ENDO_RECOMB`.
- Real *Alderbrook* pure silence (`34` non-silence items, `523` pairs, `131` ticks to earned quiet, `29` discoveries): **#1 tension (`1.047`)** linked `seq=2` (*Pip calm on porch with bell collar*) ↔ `seq=12` (*orange whisker and damp river mud*), pulling witness **`seq=66`** (*Pip already asleep on porch with bell collar*, `sim=0.62`).

---

## Entry 11 — 2026-12-26 20:12 PST — Wave 9 Live Closed-Loop vs. Open-Loop 4-Minute Experiment (`wave9_closed_loop_4m.json`)

Closed the exact missing wire at `significance_field.cpp:1770` (`observe_cross_traj_transfer()` previously discarded `lifetime_ms` after writing `W_endo_256`). Compared 4-minute continuous runs (`world_step_ms=250`, story finishes at `t≈35s`, `60s` silence window `t=60..120s`, `seed=7901`):
- **`L_CLOSED_LOOP_4M` (`cuda:0`, RTX 3080 Ti, `explanatory`):**
  - `xtf = 24,634` (**`2.18×`** vs `11,258` open-loop!), `ewk = 1`, `retSw = 71` (vs `67`), `silC = 378` (vs `309`), `expr = 17` (vs `13`), `births = 15` (vs `7`), `settled = 12` (vs `0`), `flips = 5` (vs `0`), **`p2_err = 0.5777`** (vs `0.6007`).
- **`L_OPEN_LOOP_4M` (`cuda:1`, RTX 5060 Ti, `nosilence`):**
  - `xtf = 11,258`, `ewk = 0`, `retSw = 67`, `silC = 309`, `expr = 13`, `births = 7`, `settled = 0`, `flips = 0`, `p2_err = 0.6007`.
- **Crucial post-input finding:** After `t=40s`, `xtf` stayed flat (`24,634 → 24,634`) in both arms because existing GPU frontiers collapse onto fixed-point attractors once sensory perturbations cease. Closing the existing wire amplifies active-life reciprocal dynamics `2.18×`, while **sustained post-input autonomous development requires non-fixed-point itinerant dynamics** (fatigue-driven winner-switching across the GPU-resident assembly bank) + non-silence-polluted corpora.

---

## Entry 12 — 2026-12-26 20:33 PST — Wave 10 Switch-Free Continuous Regime Dynamics (`I59`, `RTX 5060 Ti`)

Implemented `v4/apps/v4_eval_c07_continuous_regime_itinerancy.cu` — a **single-warp, branch-free CUDA `sm_120` kernel** (`K=32` assemblies, `1` thread/assembly, zero explicit mode switch, zero `if(silence)` command, zero timer, zero random noise) coupling Hasselmo-style sensory-drive EMA `s(t)`, slow fatigue `f_k(t)`, and unresolved tension `u_k(t)` into a continuous 4-operator mixture `[w_acq, w_retro, w_explore, w_quiet]`:
- **`CONT_MOD_ITINERANT` (`I59`)**: `Read(w_acq)=0.797` → `Post(w_retro+exp)=0.660`, **`UniqVis=14/32`**, **`Switches=32`**, **`CohEdges=0.59`**, `EndQuiet=0.0909`, **`MundaneEnd=0.0201`**.
- **`FIXED_WEIGHTS`**: `0.641 → 0.272`, `UniqVis=2/32`, `Switches=1`, `CohEdges=0.00`, `MundaneEnd=0.2251`.
- **`NO_FATIGUE`**: `0.797 → 0.487`, `UniqVis=4/32`, `Switches=3` (proves fatigue breaks fixed-point lock-in!).
- **`SHAM_COUPLING`**: `0.797 → 0.660`, `UniqVis=8/32`, `Switches=17`, **`CohEdges=0.24`** (`2.46×` lower structural coherence than `I59`).

---

## Entry 13 — 2026-12-26 20:42 PST — Wave 11 `I60` Heterogeneous Adaptive Regimes & Bridge Growth (`RTX 5060 Ti`)

Implemented `v4/apps/v4_eval_c07_hetero_adaptive_itinerancy.cu` (`u_k = 0.0` at start, per-assembly `w_k(t)`, experience-developed `Theta[4]`, brand-new `C_kj` bridges formed during pure silence):
- **`HETERO_ADAPTIVE` (`I60`):** `RegDiv = 0.423` (vs `0.000` global), **`NewBridges = 18`**, **`BridgePrec = 1.00`** (`3.7×` vs `HETERO_SHAM_PLAST 0.27`), **`Theta_end = [2.60, 2.04, 2.40, 2.20]`**.
- Decoded brand-new bridges (`C_init == 0.0`): `seq=5 ↔ seq=12` (*Old Arthur at boathouse dock* ↔ *orange whisker/river mud*, `sim=0.286`), `seq=4 ↔ seq=10` (*silver compass on windowsill* ↔ *Hannah returned to windowsill*, `sim=0.238`).
- Honest caveats: `BridgePrec = 1.00` reflects the intrinsic `<proto_k, proto_j> > 0.12` gate (vs `0.27` shuffled); `MaxU_End = 1.000` shows `u_endo_birth` currently outpaces `u_resolve` and needs homeostatic damping in future integration.

---

## Entry 14 — 2026-12-26 20:51 PST — Wave 12 `I61` Three-Timescale Local Homeostatic Metaregulation (`RTX 5060 Ti`)

Tested `v4/apps/v4_eval_c07_metaregulation.cu` over 600 zero-input steps using Wave 11's **exact unfixed** tension coeffs (`0.18 / 0.16 / 0.012`):
- **`UNREGULATED_I60`**: `PeakU=1.000`, `MaxU_End=1.000`, `MeanU_End=0.353`, `NewBridges=18`, `MetaDiv=0.000`.
- **`GLOBAL_THERMOSTAT`**: `PeakU=1.000`, **`MaxU_End=1.000`** (failed — global mean blind to locally hot assemblies!), `MeanU_End=0.346`, `NewBridges=18`.
- **`LOCAL_NO_RECIP`**: `PeakU=0.984`, **`MaxU_End=0.071`**, `MeanU_End=0.004`, `MeanRho=0.000`, `MetaDiv=0.339`, `NewBridges=0`.
- **`LOCAL_METAREG_FULL` (`I61`)**: **`PeakU=0.983`**, **`MaxU_End=0.067` (`15×` reduction!)**, **`MeanU_End=0.004`**, `MeanRho=0.062`, `MeanEps=0.042`, **`MetaDiv=0.244`**, `NewBridges=0` (honest timescale trade-off: cooling outpaced bridge growth).

---

## Entry 15 — 2026-12-26 20:58 PST — Waves 13–14 Autonomous Shootout (`I62`, Both `x299` GPUs)

Diagnosed Wave 12's saturation-vs-growth trade-off as a **conflation bug** (one scalar `u_k` playing both *opportunity* and *exhaustion*) + missing conservation/temporal gating. Tested 3 competing principles simultaneously across both GPUs:
- **Wave 13A (`cuda:1`, RTX 5060 Ti, `wave13a_lp_vs_divnorm.json`):**
  - `LP_GATED_I62A`: `PeakU=0.954`, `MaxU_End=0.093`, `MeanU_End=0.003`, `NewBridges=2` (`1.00` prec vs `SHAM 22` at `0.32` prec).
  - `DIVISIVE_NORM_I62B`: strictly conserved `C_MaxRow=3.20` (vs `4.91`), `MeanU_End` halved (`0.353→0.180`), `NewBridges=6` (`1.00` prec).
- **Wave 13B→14 (`cuda:0`, RTX 3080 Ti, `wave13b_kuramoto_ctc.json`):**
  - Subcritical `K_cpl=0.14`: `0` bridges (`coh>0.72` never crossed below $K_c$).
  - **Supercritical `K_cpl=0.55`:** **`PHASE_CTC_REAL`** hit **`PeakU=0.330`**, **`MaxU_End=0.000`**, **`MeanU_End=0.000`**, **`NewBridges=4` (`1.00` prec)** vs **`PHASE_SHAM` (`0` bridges)** and `PHASE_BLIND` (`MaxU_End=1.000`, `MeanU_End=0.562`). Pure, zero-thermostat earned quiet!

---

## Entry 16 — 2026-12-26 21:18 PST — Waves 15–17 Live `I63` Integration, 3-Seed Confirmation & `K=256` Multi-Wave Scale

1. **Live 3-min `continuum_v4_run` (`wave16_live_i63_ctc_3m.json`, `seed=8101`):**
   - `LIVE_I63_CTC` (`3080 Ti`): `35` bursts, `42` new bridges, `retSw=81` (vs `70`), `silC=595` (**`1.63×`** vs `366`), `swp=70` (vs `56`), `set=12`, `expr=16`, **`sel_err=0.5941`** (`-0.0107` vs `0.6048`).
2. **Fresh 3-seed unseen *Riverbend* (`wave17_rb_i63_3seed.json`, `5060 Ti`, `seeds 8201–8203`):**
   - `ctc`: **`mean_sel=0.4167`** (`-0.0162` vs `0.4329`), **`mean_p2=0.2951`** (`-0.0674` vs `0.3625`!), `ctcB=27.3`, `ctcE=33.0`, **`silC=514.3`** (`+26%`), `0` leaks / `0` NaNs.
3. **`K=256` GPU Multi-Wave Metastable Cascade (`wave17b_scale_ctc_k256.json`, `3080 Ti`):**
   - `1/K` mean-field scaling yielded **`845 → 389 → 602 → 348 → 56 → 29 → 5 → 0 ...`** (`7/20` active windows, `2,274` bridges, `13/20` earned quiet windows) in **`86.24 ms` (`143.7 us/tick` on `32,640` pairs!)**.

---

## Entry 17 — 2026-12-26 21:46 PST — Waves 18–22 (`I64`): Diagnosing Structural Exhaustion, Adjacent-Possible Synthesis, Adaptive Metrics & Synergy

**Root-cause diagnosis of `I60–I63` exhaustion:** Reading `scale_ctc_kernel` and `significance_field.cpp:1944` showed that `I60–I63` only perform **monotone edge addition over a static pairwise cosine matrix**. Scaling `K=12 → 256` increases pair budget (`66 → 32,640`) without changing the absorbing class, and interacting assemblies create zero new computational objects. Also fixed a runtime defect at `significance_field.cpp:1981` where coalition relaxation always seeded from `b.assemblies[0]` instead of the newly bridged pair `(k, j)`.

1. **Waves 18A–19A — `I64A` Generative Relational Synthesis (`RTX 3080 Ti`, `n=16` seeds, `wave19a_adjacent_possible_v2.json`):**
   - Bounded, strictly `is_observed=0` Gen-1 change vectors ($\Delta_{ij}=\text{unit}(h_j-h_i)$) unlock Gen-2 cross-domain analogies of change: **`Recall=0.906`**, **`PrecAny=0.565`**, **`TransGain=+0.237`** on an unseen domain (vs `0.000` `I63_STATIC_PAIRWISE` and `0.000` `SHAM`), **`0.00` spurious Gen-2 analogies** on the mundane quiet control (`10.0/12` quiet tail epochs), `0` observation leaks.
   - **Real `StoryWorld C06` decoded Gen-2 analogies (Wave 18A Part 3, zero keywords/LLM):** `[#3]` **`delta_cos=0.562` vs `raw_g0=0.166` (lift `+0.396`)** linking *Alderbrook* `(4→10)` (*Hannah placed silver compass on windowsill → returned*) with *Pinehollow* `(81→86)` (*David placed ivory tuning fork on velvet tray → reached*); `[#5]` **`delta_cos=0.377` vs `raw_g0=-0.005`** linking *skiff jingle → Pip/compass* with *greenhouse crash → Mittens*.
2. **Waves 18B–20B — `I64B` Simmballs-Inspired Multi-Scale Reciprocal Modulation & Adaptive Metric (`RTX 5060 Ti`, `n=16` seeds, `wave20b_simmballs_v3.json`):**
   - Wave 18B exposed premature quiet cooling (`SIMMBALLS_FULL` `1.03×` vs `LOCAL_METRIC_NO_MACRO` `1.73×`, `ProbeAcc=0.688`).
   - Wave 20B (`SIMMBALLS_V3`: decoupled metric refinement on verified bridges + sharpening-adaptive precision gate + LP-coupled earned quiet) achieved **`SubspaceSNR=1.94×`** (vs `1.00×` `I63`, `0.94×` sham), **`ProbeMargin=+0.155`** (`+0.408` swing vs `-0.253` `I63` / `-0.279` sham), **`FalseBr=34.5` (`3.1×` lower than unreg `107.6`)**, **`QuietEnd=0.851`** (mundane `1.000` quiet / `1.19` spurious bridges).
3. **Wave 21A–21B — Live `continuum_v4_run --c07-adj-rel` Integration (`V4SF`, `sm_86` + `sm_120`):**
   - **Live 3-min *StoryWorld C06* (`wave21a_live_i64a_3m.json`, `RTX 3080 Ti`, `seed=8301`, exact cohort `57/95`):** `gen1=33`, `gen2=3`, `cmod_retro_sweeps=70` (vs `66`), `expr=18` (vs `17`), `sel_err=0.5266` (vs `0.5272`), `0` leaks / `0` NaNs.
   - **Fresh 3-seed unseen *Riverbend Almanac* (`wave21b_rb_i64a_3seed.json`, `RTX 5060 Ti`, `seeds 8401–8403`, exact cohort `81/159`):** `gen1=34.0` (`3/3`), `gen2=2.0` (`3/3`), `ctc_bridges=46.7` (vs `41.3`), `ctc_bursts=39.7` (vs `35.7`), **`silC=716.7`** (vs `671.0`, `+6.8%`), `sel_err=0.2550` (vs `0.2551`), `0` leaks / `0` NaNs.
4. **Wave 22 — `I64AB` Synergy Test (`wave22_i64ab_synergy.json`, `RTX 3080 Ti`, `n=24` seeds):**
   - In a doubly-hard 64D world (orthogonal domains + 56D nuisance noise on an 8D true transformation subspace), **`I64AB_COMBINED`** jumped **`Gen2Prec: 0.083 → 0.458` (`5.5×`)**, **`Gen2Rec: 0.004 → 0.035` (`8.75×`)**, **`UnseenTransGain: +0.197 → +0.306` (`+55%` vs `I64A` alone, `+0.185` sham, `+0.000` `I63`/`I64B`)**, and **`QuietEnd=0.982`**.

---

## Entry 18 — 2026-12-26 21:56 PST — Waves 23–25 (`I65`): Recursive Signed Transformations, `Delta^(2)` Meta-Surprise & `T1 → T2 → T3` Unlocking

Following the owner's question (*"what happens when newly acquired transformations themselves become experiences that influence subsequent transformations, modulation, and law selection?"*), see [`ideas/recursive-transformations-and-meta-law-selection.md`](../ideas/recursive-transformations-and-meta-law-selection.md) (`I65`):

1. **Wave 23A — `I65A` Signed Analogy/Reversal & Meta-Surprise (`wave23a_signed_recursive_trans.json`, `RTX 3080 Ti`, `n=20` seeds):**
   - Preserving dot-product sign separates `+T` analogy from `-T` reversal and computes $\Delta^{(2)} = \text{unit}(\Delta_{\text{obs}} - \mathbf{T})$: **`RevAcc=1.000`**, **`CondSwitchAcc=0.900`** (unseen context-shifted domain), **`UnseenRevGain=+0.595`** (vs `+0.000` unsigned `I64A`/sham), **`HallucErr=0.083`** (`9.7×` lower than `RECKLESS_RECURSION 0.808`). Flat-world quiet control: **`0.00` spurious reversals, `0.00` spurious meta**.
   - **Real `StoryWorld C06` decoded signed reversals (zero keywords/LLM):** `[REV #5]` **`delta_cos=-0.477`** linked `A (19→21)` (*Fred claimed footbridge collapsed → shoppers worried*) ↔ `B (34→35)` (*Mary crossed intact footbridge → Fred's rumor proved false*); `[REV #3]` **`-0.509`** linked `(4→10)` (*compass already on windowsill → returned*) ↔ `(78→81)` (*David swept steps → placed tuning fork on tray*).
2. **Waves 23B–24B — `I65B_V2_ADAPTIVE` Transformation-Driven Modulation (`wave24b_t1_t2_t3_unlock.json`, `RTX 5060 Ti`, `n=24` seeds):**
   - Residualizing acquired transformations and sharpening selectivity when `max_en / mean_en > 1.8` recursively unlocked **`T1=0.950 → T2=0.856 → T3=0.746`** (`7.7×` passive `0.097`, `5.1×` sham `0.146`, `2.1×` fixed regime `0.354`), **`2.38/3` stages** (vs `1.00/3` passive), **`ResidEnd=0.181`** (`6.0×` lower than passive `1.088`), and **`QuietEnd=0.901`**.
3. **Wave 25 — Live Signed `I65A` in `continuum_v4_run --c07-adj-rel` (`wave25_live_i65a.json`, `RTX 3080 Ti`):**
   - **Crucial real-engine discovery on unseen *Riverbend Almanac* (`3/3` seeds, `8501–8503`):** Both cross-assembly pairs that unsigned `I64A` previously treated as positive analogies (`gen2=2.0`, `mean_p2=0.3486`) were actually **REVERSALS (`gen2=0, rev=2` on `3/3` seeds!)**. Routing them to `Delta^(2)` meta-surprise instead of false positive edges dropped **`mean_p2` from `0.3486` (`I64A`) / `0.3432` (`I63`) down to `0.3135` (`-0.0351` vs `I64A`, `-0.0297` vs `I63`; best seed `0.2845`)** with `0` leaks / `0` NaNs.
   - **Live 3m *StoryWorld C06* (`seed=8501`, exact cohort `57/95`):** cleanly split `gen1=33` into **`gen2=1` analogy + `rev=1` reversal** (`ctc_bursts=46`, `ctc_bridges=55`, `silC=951`, `expr=17`, `sel_err=0.5272`, `0` leaks / `0` NaNs).

---

## Entry 19 — 2026-12-26 22:02 PST — Final Closeout

- Discovery phase formally concluded per owner direction; **no additional mechanisms or experiments launched**.
- Verified `make -C v4 check-headers` OK for both `sm_86` and `sm_120`.
- Confirmed `x299` GPUs completely idle and released (`cuda:0` RTX 3080 Ti `4/12288 MiB`, `cuda:1` RTX 5060 Ti `4/16311 MiB`, zero stray processes).
- Updated `docs/CAMPAIGN_07_REPORT.md` with explicit separation of **Integrated Runtime Capabilities** vs **Laboratory Prototypes**, unresolved limitations (including ephemeral `rel_nodes[]`/`asm_phase[]` checkpoint status), and Campaign 08 integration priorities.
- PR #118 left **OPEN and unmerged** for PI final architectural and scientific review.

---

## Entry 20 — 2026-12-26 22:16 PST — PI Closeout Review Integrity Fixes (B1–B4, No New Mechanisms)

Addressed all 4 narrow blockers from PI review comment `8113499969`:
- **B1 (Schema & Full C07 Continuity):** Bumped `kV4SFVersion: 6 → 7` (fail-closed rejection of incompatible v6 layout), added mandatory `V7C7` trailer persisting `last_coll_mod_ms`, `asm_phase`/`asm_omega`/`asm_fatigue`/`asm_ids`/`asm_slot_init`/`next_asm_id`, and `rel_nodes[]` (`is_observed == 0` enforced). Bumped `ReflectiveInterestField` to `V4RI v2` persisting `cfg_`, `last_endo_coll_ms_`, `anchor_cursor_`, and `ancestry_` with exact `off == len` consumption.
- **B2 (Endpoint Identity & Phase-Slot Recycling):** Added monotonic `asm_ids` / `next_asm_id` and `RelChangeNode::src_id_a/b`. Recycling a slot now resets its phase/omega/fatigue, assigns a fresh `asm_id`, invalidates dependent `rel_nodes`, and clears their bits from surviving `g2_mask` entries. Per-slot `asm_slot_init` ensures late-spawned slots never sit at zero omega/phase.
- **B3 (Causal Release Watermark):** `observe_cross_traj_transfer()` now propagates `max_public_release_seq` before any mutation/derived event. Phase-CTC fallback enforces a conservative `seq_cap` gate on both banks and assembly endpoints.
- **B4 (Claim Calibration):** Relabeled live `c07_rel_gen2`/`c07_rel_rev` as signed geometric contrast/antagonism (`k < j` slot ordering), noted distinct seed bands across Waves 17/21B/25 (no matched-seed causal claim), and explicitly documented `score_one()` as a bounded relaxation/priority law over repeated clues rather than independent Bayesian accumulation.
