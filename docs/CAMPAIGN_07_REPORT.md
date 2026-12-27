# SynapticContinuum V4 — Campaign 07 Scientific & Developmental Report ("The Reflective Continuum")

**Issue:** [#117](https://github.com/olostan/SynapticContinuum/issues/117)  
**Branch:** `feat/v4-dev-campaign-07`  
**Starting `main`:** `8d4ecc9477d317a61f80fcb0eaed13aeba19dfaa` (merged PR #114)  
**Durable Idea Paper:** [`ideas/sustained-interests-and-predictive-reconsideration.md`](../ideas/sustained-interests-and-predictive-reconsideration.md) (`I56`)  
**Decision Journal:** [`docs/CAMPAIGN_07_DECISION_JOURNAL.md`](CAMPAIGN_07_DECISION_JOURNAL.md)  
**Compact Evidence:** [`docs/campaign07_evidence/`](campaign07_evidence/)  
**Status:** Ready for PI review — **no self-merge, no automatic gate promotion.** No claim of subjective experience, consciousness, or human emotion.

---

## Executive Summary

Campaign 07 investigated whether Continuum can move beyond C06's diffusive 4D settling and transient `ConcernSlot`s toward **sustained dormant interests and endogenous predictive reconsideration** — acquiring an unresolved question from unlabeled experience, carrying it quietly across unrelated chapters, waking selectively on a later resonant clue, reconsidering competing discrete hypotheses against acquired memory during silence, and changing stance with full causal ancestry.

### What We Discovered & Verified (Proven vs. Unproven)
1. **Confidence-Gated Predictive Reconsideration (`I56`, [`wave1_reflective_lab.json`](campaign07_evidence/wave1_reflective_lab.json)) — *Mechanism Proven (`n=32` seeds/law):***
   - Our first sham control exposed a classic Hebbian trap: unit-normalizing `W_rev * cue_z` amplified weak random noise to unit length, causing `2.94/4` false awakenings and eroding correct beliefs (`D3_Keep = 0.72`).
   - Gating associative `W_fwd`/`W_rev` projections by **unnormalized response magnitude** (`conf = min(1.0, ||W * x||)`), calibrating `wake_sim = 0.38` (`~3σ` in 64D), and gating prior inertia contraction on actual observed evidence (`n_obs > 0`) dropped false awakenings **`15.5×`** (`2.94 → 0.19`) while achieving:
     - **`D1_Flip = 1.00`** (`32/32`, `pR = 0.990`, `100%` cleanly settled) vs `0.00` (`OFF`/`DIFFUSIVE`/`NO_SILENCE`), `0.03` (`SURPRISE_ONLY`/`VECTOR_AVG`), `0.53` (`SHAM`, `pR = 0.539`);
     - **`D2_Acc = 1.00`** (`32/32`, `pR = 0.900`) integrating 2 corroborating clues past a later misleading clue vs `0.00–0.03` baselines and `0.47` (`pR = 0.519`) `SHAM`;
     - **`D3_Keep = 0.94`** (resisting flips on noise), **`D4_Dis = 1.00`** (clean no-answer disengagement in `3.00` sweeps), **`D5_Spu = 0.00`**, and **`D6_Leak = 0.0000`** (`FICTIONAL_WORLD` → `DIRECT_OBSERVED`).
2. **Real Narrative Embeddings (`StoryWorld C06` & `Riverbend Almanac`, [`wave2_storyworld_c06_reflective.json`](campaign07_evidence/wave2_storyworld_c06_reflective.json), [`wave2_riverbend_reflective.json`](campaign07_evidence/wave2_riverbend_reflective.json)) — *Trace-Backed Evidence:***
   - On `StoryWorld C06`, `RECON_EXPLANATORY` settled **`16` interests** (vs `0` diffusive/surprise/vecavg, `4` sham) using **`74` sweeps** (vs `196–203`) with **`0.1683` `BiasHit`** (`7.25×` vs `SHAM 0.0232`, `9.9×` vs `NO_SILENCE 0.0170`).
   - On unseen 18-ch `Riverbend Almanac`, `RECON_EXPLANATORY` settled **`9` interests** (vs `1` sham, `0` baselines), cut sweeps **`2.4×`** (`138` vs `322–343`), and led `BiasHit` (`0.0749`).
   - **`V4RI v1` fail-closed checkpoint round-trip:** `14/14` bit-exact **OK**.
3. **CUDA L2-Resident Kernel & Updated `x299` Hardware Discovery (`sm_86` + `sm_120`) — *Verified:***
   - [`v4/backends/cuda_recon_kernels.cuh`](../v4/backends/cuda_recon_kernels.cuh) achieved **`max_p_diff = 1.192e-07`** GPU↔CPU parity on **both** `sm_86` and `sm_120`, and **`0` hazards** under `compute-sanitizer --tool racecheck`.
   - At `n_banks=64` (`2,048` simultaneous multi-clue reflective interests, `14.16 MiB`):
     - **`x299 cuda:0` (`RTX 3080 Ti`, `sm_86`, 80 SMs, `6.00 MiB` L2, 350W):** `594.69 us/sweep` (**`3.44M` interests/s**, `9.8K`/s/W).
     - **`x299 cuda:1` (`RTX 5060 Ti`, `sm_120`, Blackwell, 36 SMs, `32.00 MiB` L2 [`5.33×`], `20.00 MiB` MaxPersistingL2 [`4.85×`], `15.53 GiB` VRAM, 180W, `ClusterLaunch=1`):** `836.04 us/sweep` (**`2.45M` interests/s**, **`13.6K`/s/W — `1.38×` more reflective throughput/W**; beats 3080 Ti at `n_banks=4`: `66.38 us` vs `69.13 us`).
     - *Honest null:* `cudaStreamAttributeAccessPolicyWindow` persisting L2 was neutral (`±0.1%`) at `≤ 14.16 MiB` because the working set already fits naturally in L2 during tight sweeps.
   - [`RESEARCH_FLEET.md`](../RESEARCH_FLEET.md) updated with verified hardware measurements (driver `620.70.06`, CUDA `13.5.79`).
4. **Live Engine Integration (`"V7RI"` trailer in `SignificanceField`) & Honest Multi-Seed Results:**
   - **Mechanism-level dynamics replicated `3/3` seeds** on unseen 18-ch *Riverbend Almanac* (`RTX 5060 Ti`, [`wave4_rb_3seed_5060ti.json`](campaign07_evidence/wave4_rb_3seed_5060ti.json)): `settled = 20.0` (vs `3.7` sham, `0.0` diffusive/off), `disengaged = 15.3` (vs `50.7` sham, `59.7` diffusive), `sweeps = 149.3` (vs `190.7` sham, `200.0` diffusive), `flips = 7.0` (vs `0.0` diffusive/off).
   - **Honest negative on 1-step live forecast error (`sel_err`):** The Wave 3 single-seed `sel_err` win (`0.3896` vs `0.3942`, [`wave3_gpu1_riverbend.json`](campaign07_evidence/wave3_gpu1_riverbend.json)) **did NOT replicate** across fresh seeds `7201–7203` (`explanatory 0.4202`, `p2 = 0.3738` vs `off 0.4052`, `p2 = 0.3370`, `sham 0.3967`, `p2 = 0.3019`, `diffusive 0.4695`). Similarly, on short disjoint *Pinehollow* matched-prefix forks (`RTX 3080 Ti`, [`wave3_gpu0_forks.json`](campaign07_evidence/wave3_gpu0_forks.json), `restore=YES`, `0` leaks, unequal cohorts `prosp=36..45`), `F_explanatory` (`0.5613`) produced `3` flips (vs `0` diffusive/nosilence/off) and fewer sweeps (`83` vs `99`/`101`) but trailed `F_diffusive` (`0.4746`) and `F_off` (`0.5474`) on `sel_err`.
   - **Portability & Safety:** ASan+UBSan clean (`0` errors/leaks/UB); `make -C v4 check-headers` OK for `sm_86`, `sm_120`, and `m5` (`clang++` arm64, reproduced `n=16` lab identically).

---

## Trace-Backed Ordinary-Language Vignettes (`StoryWorld C06`, Zero Keywords, Zero LLM)

- **Vignette 1 — `INTEREST 12` (6-Chapter-Old Anchor Revival & Stance Flip, `p=[0.62, 0.38] → [0.04, 0.96]`, `H: 0.66 → 0.15`, `SETTLED`):**
  - `ORIGIN` (`ab_ch07`, `seq=48`): *"Down at the boathouse dock, Old Arthur heard a faint metallic jingle under the dry skiff."*
  - `STANCE_BEFORE` (`ab_ch01`, `seq=5`, `p=0.62`): *"Old Arthur carried a bundle of willow reeds down toward the boathouse dock."* (surface setting match).
  - `STANCE_AFTER` (`ab_ch01`, `seq=4`, `p=0.38 → 0.96`): *"Hannah placed her silver pocket compass on the windowsill beside the brass watering can."*
  - `CLUES` (`ab_ch07`): `seq=49` (*"Pip darted out from beneath the cedar skiff with his leather bell collar ringing."*) + `seq=50` (*"Right where Pip had been batting willow twigs lay Hannah's silver pocket compass, scratched but working."*).
  - Ancestry: `origin_seq=48, max_rel=54, stance 5 → 4, clues=[49,50]`.
- **Vignette 2 — `INTEREST 10` (Topical Linking Without Negation Polarity, `p=[0.62, 0.38] → [0.43, 0.57]`):**
  - `ORIGIN` (`ab_ch05`, `seq=34`): *"Next morning Mary walked briskly across the timber footbridge carrying two full milk pails."*
  - Linked back to Fred's Ch.3 rumor (`seq=19`: *"loud-voiced Fred claimed the timber footbridge had collapsed into the millstream"*).
  - *Honest limitation:* Associative `W_fwd`/`W_rev` detects *topical relevance* to the rumor, not *negation/disconfirmation polarity* (`"false"` vs `"true"`).

---

## Fleet Breadth-First Allocation & Reproduction Commands

| Host / Device | Scientific Avenue | Key Artifact |
|---|---|---|
| `x299 cuda:0` (`RTX 3080 Ti`, `sm_86`) | `D0_C07` + 5 real matched-prefix forks (*Alderbrook → Pinehollow*), `racecheck`, wide throughput probe | [`wave3_gpu0_forks.json`](campaign07_evidence/wave3_gpu0_forks.json) |
| `x299 cuda:1` (`RTX 5060 Ti`, `sm_120`, 32 MiB L2) | Unseen 18-ch *Riverbend Almanac* Wave 3 & 3-seed Wave 4 confirmation, low-latency/W probe | [`wave3_gpu1_riverbend.json`](campaign07_evidence/wave3_gpu1_riverbend.json), [`wave4_rb_3seed_5060ti.json`](campaign07_evidence/wave4_rb_3seed_5060ti.json) |
| `m5` (`Apple M5 Pro`, arm64) | Portable `clang++` header check & `n=16` lab reproduction | verified inline |

```bash
# Wave 1 competing-laws lab (CPU)
g++ -std=c++20 -O2 -Wall -Wextra -Iv4 v4/apps/v4_eval_c07_reflective_lab.cpp -o /mnt/work/v4_scratch/builds/v4_eval_c07_reflective_lab
/mnt/work/v4_scratch/builds/v4_eval_c07_reflective_lab --seeds 32

# Wave 2 CUDA multi-arch parity, racecheck & L2 probe (sm_86 + sm_120)
export PATH=/usr/local/cuda-13.5/bin:$PATH
nvcc -std=c++17 -O2 --fmad=false -Iv4 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_120,code=sm_120 \
  v4/apps/v4_bench_c07_recon_cuda.cu -o /mnt/work/v4_scratch/builds/v4_bench_c07_recon_cuda
compute-sanitizer --tool racecheck /mnt/work/v4_scratch/builds/v4_bench_c07_recon_cuda --device 0 --banks 2 --iters 2
```

---

## Independent Diagnosis — Next Missing Fundamental Capabilities

Campaign 07 achieved a genuine, causally controlled **primitive of sustained dormant interest and endogenous predictive reconsideration** (`I56`). Two specific gaps explain why mechanism-level wins did not yet translate into consistent live 1-step `sel_err` gains:
1. **Decoupled Attention Budgeting (Interest Exploration vs. Immediate Prediction):** Adding `query_interest_bias()` unconditionally into `query_frontier_priority()` steals finite frontier bandwidth away from immediate next-step continuations on unrelated chapters (raising `p2_err` from `0.3019` to `0.3738`). Separating **background reflective budget** from **foreground reactive prediction budget** is the cleanest architectural fix.
2. **Signed Evidence Polarity (Disconfirmation vs. Topical Relevance):** Associative `W_fwd`/`W_rev` link *"footbridge solid"* to *"Fred claimed footbridge collapsed"* (`INTEREST 10`) without distinguishing *refutation* from *confirmation*. Integrating signed predictive residual / contradiction direction directly into `InterestClue` polarity — plus testing a strictly non-authoring replaceable linguistic expression organ on `ReconAncestryEvent` — is the highest-leverage next step for Campaign 08.
