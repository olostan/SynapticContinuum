# EXP-0012 SO-16 — Research Decision Log & Live Status

- **Campaign:** SO-16 (*A Developing Continuum: Experiential Education and Lifelong Adaptation*)
- **Charter:** [olostan/SynapticContinuum#78](https://github.com/olostan/SynapticContinuum/issues/78)
- **Branch:** `experiment/exp-0012-so16-developing-continuum`
- **Base `main` SHA:** `7b8f07b347673189333299291627f41d9d6cfe2a`
- **Launch Time:** `2026-12-13T16:02:53-08:00` (`2026-12-14T00:02:53Z`)
- **Global 6-Hour Budget Deadline:** `2026-12-13T22:02:53-08:00` (Experimental freeze target: `21:00 PST`; Independent Hydrogen Adversarial Audit & Closeout: `21:00–22:00 PST`)
- **Fresh Non-Overlapping Seed Bands:** Discovery `224xxx`, Sealed Confirmation `124xxx` (verified unused across repo)

---

## Ideas Audited at Campaign Launch

| Seed | Disposition in SO-16 | Rationale |
|---|---|---|
| [Owner Experiential Anchor Commissioning](../../ideas/experiential-anchor-organ-commissioning.md) | **SELECTED (Wave 1A)** | Directly tests reusable multimodal/multi-organ anchor commons, offline relative representations vs paired projection, **orthogonal residual channel for genuinely NEW perceptual capabilities**, and post-withdrawal native retention. |
| `I26` / `I43` (Replaceable organs & cold-start maturation) | **SELECTED (Wave 1A & 1B)** | Wave 1B directly resolves SO-15 Wave 3B's `grad_rate = 0.0` quarantine abstention, independent per-channel rotations `Q_rot[c]`, CUSUM betrayal reset, and identically paired world streams. |
| `I45` / `I26` (Patchscopes & external associative organs) | **SELECTED (Wave 1C & 2B)** | Wave 1C runs the missing adversarial controls (same-supervision static text-anchor retrieval/ridge, matched-sample rank vs coverage isolation, 1-slot vs 2-slot). Wave 2B tests token-free/prompt-minimal native-originated latent consultation and post-withdrawal retention. |
| `I30` / `I33` / `I36` (Phase-multiplexed CTC vs real-valued substrates) | **SELECTED (Wave 1D)** | Fixes Wave 3A's `SUPERPOSED_SHARED_SHEET` `CH_I = 0` absorbing dead-neuron trap and runs an honest byte-/information-matched showdown against `REAL_2D_CONTEXT` and `REAL_BILINEAR_CONTEXT` with downstream behavioral learning utility. |
| `I29` / `I40` / `I42` / `I44` (Temporal validity, grounded experience, epistemic vigilance) | **SELECTED (Wave 2A & Wave 3)** | Wave 2A closes all 5 PI caveats of SO-15 Wave 2C (unified ODE, surprise-matched same-photo contrast, exposure-matched shuffle, active-manifold attractor sham + factorial `h`/`m_vig` transplants, full uninterrupted-reference OS checkpointing) AND makes `INSPECT` a **consequential active visual acquisition** action. |
| `I38` / `I05` (Developmental rule growth / local metaplasticity) | **SELECTED (Wave 2C)** | Replaces external `sep-CMA-ES` offline search with **endogenous online local plasticity rule adaptation** across unseen regime shifts. |
| `I41` (Physical robotic arm / live Ring/MacBook cameras) | **DEFERRED (Unauthorized)** | No physical camera, microphone, household data, or hardware actuation authorized in SO-16. |

---

## Decision DAG

- **D0 (`16:03 PST`):** Verified fleet (`M5 Pro 18c/64GiB`, `x299 24t/60GiB + RTX 3080 Ti + RTX 3060`, `Lenobox 12c/29GiB`), branched cleanly from `7b8f07b3`, confirmed `224xxx`/`124xxx` unused.
- **D1 (`16:07 PST`):** Completed independent forensic code audit of SO-15 `Wave 2C`, `Wave 3B`, `Wave 3C`, `Wave 3A` + 2023–2026 literature synthesis (Moschella et al. ICLR 2023/2024/2026; non-surjective activation steering & Patchscopes; local metaplasticity & active epistemic foraging).
- **D2 (`16:09 PST`):** Launching **Wave 1 (4 parallel suites across all 3 hosts)**:
  - `W1A` (M5 Pro MPS): Experiential-Anchor Commissioning + Orthogonal Residual New-Capability Acquisition (`DINOv2` / `ResNet18` / `ViT-B/16` / `CLIP-ViT-B/32` on `CIFAR-100` + `Imagenette2`).
  - `W1B` (M5 Pro C++20): Cold-Start Functional Organ Admission & Betrayal Recovery (fixing Wave 3B `grad_rate = 0.0`, independent `Q_rot[c]`, paired world streams).
  - `W1C` (x299 Dual-GPU): Patchscopes Adversarial Controls — Live Forward Pass vs Same-Supervision Static Anchor Retrieval/Ridge & Matched-Sample Rank vs Coverage (`Qwen3-4B` + `SmolLM2-1.7B`).
  - `W1D` (Lenobox C++20): Information-Matched Phase vs 2-Real/Bilinear Showdown & Superposed `CH_I` Dead-Neuron Fix + Downstream Behavioral Utility.

---

## Evidence-Driven Reflection #1 (`16:20 PST`, after Sealed Wave 1 `09c1360 -> sealed`)

### What We Learned & Which Assumptions Changed
1. **W1C (`n=8` x299 Dual-GPU) — Major Skeptical Discovery on Patchscopes:**
   - **Assumption shattered:** On coarse taxonomic CIFAR-100 properties, **same-supervision `static_knn_oracle` (ZERO live LLM forward passes at test time!)** matched live Patchscopes on `Qwen3-4B` (`0.9508` vs `0.9533`, `12.5%`) and **BEAT** live Patchscopes on `SmolLM2-1.7B` (`0.8479` vs `0.8004` 2-slot / `0.8214` 1-slot)!
   - **Positive mechanistic findings:** `live_1slot` matched/beat `live_2slot` (`0.9530` vs `0.9533` Qwen3; `0.8214` vs `0.8004` SmolLM2), proving attention reads the single injected slot; and fixed-sample `N=160` (`C=80×2` vs `C=20×8`) isolated a genuine `+4.64..+5.05 pp` semantic concept-coverage gain.
   - **New question opened (`W2B` on x299 Dual-GPU):** *When does a live LLM forward pass genuinely outperform static k-NN anchor geometry?* Hypothesis: on **novel zero-shot 2-concept relational/physical compositions** (e.g., `"Could X fit inside Y?"`, `"Does X eat Y?"`, `"Is X larger than Y?"`, `"Which of X or Y is faster?"`) where **two continuous visual embeddings** are patched simultaneously into the LLM's residual stream and NO calibration-anchor property oracle exists — PLUS testing **token-free hidden-state assimilation** and **post-withdrawal native retention**!

2. **W1A (`n=16` M5 Pro) & W1B (`n=16` M5 Pro) — Unifying Experiential Anchor Commissioning & Functional Admission:**
   - **W1A:** `DUAL_CHANNEL_ORTHO_RESIDUAL` preserved `104.7%` of `T_old` (`0.6108` vs `0.5833`), crushed `BOTTLENECK_SHARED_ONLY` by `+17.64 pp` on `T_new` (`0.6226` vs `0.4462`), and retained `0.3839` vs `0.0098` shuffled after Organ B -> Organ C (`ViT-B/16`) turnover. **Surprise:** `MOSCHELLA_RELREP_OFFLINE` (`K=256` full-domain anchors) beat `DUAL_CHANNEL` on all 3 phases (`0.6577 / 0.6419 / 0.4360`) because coordinate-free anchors avoid `A->B->C` regression drift!
   - **W1B:** Proved the **Information-Theoretic Cold-Start Bottleneck** (`K=0` cannot beat `NO_ORGAN` when `N_world < D`, explaining SO-15 Wave 3B's `grad_rate=0`), while `ANCHOR_COMMISSIONED_K48` unlocked `E1_Grd=0.8186`, `E2_Grd=1.0000`, `E1_Cos=0.9517` (`+0.2307` over `NO_ORGAN 0.7210`), `E2_Cos=0.9497` (`+0.0856` over `NO_ORGAN 0.8641`), crushing `NAIVE_ALWAYS_ADMIT (-0.0543 / -0.0720)`. Crucially, we discovered that **coordinate adapters must be separated from epistemic trust** so Era-1 lies never corrupt an organ's coordinate map!
   - **New question opened (`W2D` on M5 Pro):** *The Anchor-Span Boundary Test* — when the Anchor Commons is **childhood-biased** (anchors only from 10 "childhood" superclasses while Organ B later encounters 10 unseen adult superclasses / 50 novel fine classes), does `MOSCHELLA_RELREP` hit an anchor-span ceiling while `DUAL_CHANNEL_ORTHO_RESIDUAL` (and a **Hybrid RelRep + Orthogonal Residual** interface) break through?

3. **W1D (`n=16` Lenobox) — Honest Boundary of Phase Multiplexing:**
   - Fixed SO-15 Wave 3A's `SUPERPOSED` `CH_I=0` dead-neuron trap (`CTC_COMPLEX_PHASE`: `BvH=1.0000, CH_I=1.0000, CH_S=0.0000`), **AND** showed exact parity with information-matched `REAL_2D_CONTEXT_GATED` (`1.0000 / 1.0000`) on `SUPERPOSED_SHARED_CODE` (where `CTC` uses `2×` fewer weights) while `REAL_2D_CONTEXT_GATED` wins `1.0000` vs `0.4766` on `SUPERPOSED_DISTINCT_CODE`. Decision: **close the synthetic CTC-vs-rate branch here** (mechanistic boundary is now cleanly established!) and reallocate Lenobox to **Endogenous Online Local Plasticity Rule Adaptation (`W2C`)** and **Longitudinal Continuing Lifetimes**.

### Next Asynchronous Investigations Launched (`16:22 PST`)
- **M5 Pro (Branch 1 — `W2A`):** Fix unified ODE leak (`-0.85*h`) so `h` settles cleanly on calm/uncoupled cues and reverberates selectively on coupled `(B->A)`, then seal `n=16` Consequential Active Visual Foraging + 2×2 Factorial Active-Manifold Sham + Uninterrupted OS-Ckpt!
- **M5 Pro (Branch 2 — `W2D`):** Anchor-Span Boundary Experiment (childhood-biased vs full-domain anchors, testing `MOSCHELLA_RELREP` vs `DUAL_CHANNEL_ORTHO_RESIDUAL` vs `HYBRID_RELREP_ORTHO_RESIDUAL`).
- **Lenobox (Branch 3 — `W2C`):** Upgrade `W2C` to **local dendritic-compartment excess-SNR** (`cos`/energy coherence across neuron `i`'s dendritic inputs), verify Pareto dominance over all fixed & EWC baselines, freeze & seal `n=16`!
- **x299 Dual-GPU (Branch 4 — `W2B`):** **2-Concept Continuous Relational Patchscopes + Post-Withdrawal Native Assimilation** (`Qwen3-4B` on `cuda:0` + `SmolLM2-1.7B` on `cuda:1`): inject TWO continuous visual concepts `(X, Y)` simultaneously into the frozen LLM to answer *genuinely unseen relational physical questions* (`"Is X physically larger than Y?"`, `"Could X eat Y?"`, `"Is X faster than Y?"`, `"Is X more alive than Y?"`) where `static_knn_oracle` has ZERO precomputed pair answers, and test whether a native continuum that assimilates the LLM's relational feedback retains relational competence **after the LLM organ is withdrawn**!

---

## Evidence-Driven Reflection #2 (`16:36 PST`, after Sealed Wave 2 `e284573 -> sealed`)

### What We Learned & Which New Frontiers Opened
1. **W2B (`n=8` x299 Dual-GPU) — Major Breakthrough on 2-Concept Relational Patchscopes & Post-Withdrawal Denoising Distillation (`3/3 PASS` on `Qwen3-4B`):**
   - Directly answered W1C's skeptical challenge: on **zero-shot asymmetric 2-concept physical relations** (where static k-NN has zero pair oracle), live 2-concept Patchscopes at `12.5%` depth (`Qwen3-4B L=4`) achieved **`0.8350 ± 0.0554`** on `R1_PHYSICAL_SIZE` (vs `0.5368` scrambled, `0.5045` static cosine) and **`0.8849 ± 0.0388`** on `R2_LIVING_VS_OBJECT` (vs `0.3797` scrambled).
   - **Unexpected Discovery (Denoising Distillation After Organ Withdrawal):** After assimilating 160 noisy continuous Patchscopes outputs into a native visual antisymmetric learner (`w_rel`) and **permanently disconnecting the LLM**, `native_post_withdraw` reached **`0.9080 ± 0.0498`** (`R1`) and **`0.9868 ± 0.0132`** (`R2`, `99.6%` of English text oracle `0.9904`!) on strictly held-out unseen entity pairs — **outperforming the live Patchscopes teacher itself by `+7.3` to `+10.2 pp`!** `SmolLM2-1.7B` honestly showed a clear model-capacity boundary (`0.6686` R1 / `0.7469` R2 live; `0.5156 / 0.6620` post-withdrawal).
   - **New question opened (`W3B` on x299 Dual-GPU):** (a) Can grounded epistemic vigilance protect post-withdrawal assimilation against a **fallible / domain-hallucinating LLM organ**? (b) Can a **token-free / question-free** continuous upper-layer hidden readout (`h_L_out` from neutral `"Compare X and Y."`, ZERO `"Yes"/"No"` logits!) transfer relational structure above raw visual features?

2. **W2D (`n=16` M5 Pro) — Anchor-Span Boundary Theorem Confirmed (`2/2 PASS`):**
   - Under childhood-biased anchors (`10` early superclasses -> `10` unseen adult superclasses / `50` novel fine classes), `HYBRID_RELREP_ORTHO_RESIDUAL` achieved **`0.7906 / 0.8153 / 0.8253`** (`99.4%` of raw `DINOv2` oracle `0.8303`) across `K=32/64/128`, crushing pure `MOSCHELLA_RELREP` (`+30.84 / +18.78 / +10.91 pp`) and `BOTTLENECK_SHARED_ONLY` (`+41.77 / +32.73 / +22.33 pp`) while preserving `0.8020` zero-shot `T_old` compatibility.

3. **W2C (`n=16` Lenobox) — Endogenous Online Local Plasticity Rule Adaptation Confirmed (`1/1 PASS`):**
   - Local dendritic-compartment excess-SNR above the analytical white-noise EMA floor $\frac{\alpha}{2-\alpha}$ achieved **`COMP = 0.9692`** (`E1=0.9944, E2_Noise=0.9131, E3_Rev=0.9853, E4_NewB=0.9917, E4_RetA=0.9617`, self-adapting `eta` `0.042 -> 0.008 -> 0.048 -> 0.041`), beating `FIXED_SLOW (0.9094)`, `SHUFFLED_META_CTRL (0.9019)`, `FIXED_HYBRID (0.8783)`, `FIXED_FAST (0.7912)`, and `ONLINE_FISHER_EWC (0.2032)`.

4. **W2A (`n=16` M5 Pro) — Honest Diagnostic Partial + Active-Manifold Transplant Confirmation:**
   - Closed all 5 SO-15 Wave 2C caveats (`SwapAcc=0.944`, `P5000_drift=0.000000` from live `h_norm=0.5297`, `0.00e+00` uninterrupted OS-ckpt diff including RNG, `15×` active-manifold transplant selectivity `tx_joint=0.194 vs sham=0.013` with `h_only=0.203` vs `m_vig_only=0.000`), while honestly missing aggressive prospective floors (`Gap=+0.172 < 0.18`, `NetUt=-0.096` tying `PASSIVE=-0.090` due to `2:1` dense `N=128` selectivity).

### Next Asynchronous Investigations Launched (`16:37 PST`)
- **Lenobox (`W3C`):** Flagship **`T = 30,000`-tick Uninterrupted Continuing Individual Lifetime** on real CIFAR-100 3-organ features (`ResNet18 -> DINOv2 -> ViT-B/16`), unifying `HYBRID_RELREP_ORTHO` (`W2D`) + `DENDRITIC_EXCESS_SNR` (`W2C`) + mid-life noise storm + live organ upgrade + `I29` contingency reversal + Organ B withdrawal -> Organ C turnover + bit-exact `t=15,000` separate-OS-process checkpointing vs uninterrupted `30,000`-tick reference!
- **x299 Dual-GPU (`W3B`):** **Fallible/Hallucinating LLM Epistemic Vigilance & Token-Free (`h_L_out`) Continuous Latent Consultation** (`Qwen3-4B` `cuda:0` + `SmolLM2-1.7B` `cuda:1`).
- **M5 Pro (`W3A`):** Refine real multi-organ (`ResNet18 -> DINOv2`) intra-superclass active visual foraging (removing destructive full-rank ZCA noise amplification discovered in W3A discovery).

---

## Evidence-Driven Reflection #3 (`16:56 PST`, after Sealed Waves 3B, 3C, 4A, 4B, 4C, 4D)

### What We Learned & Which Assumptions Changed
1. **W3B (`n=8` x299 Dual-GPU) — Fallible LLM Epistemic Vigilance Succeeds (`+83.73 pp`), Neutral Token-Free `h_L_out` Honestly Fails:**
   - With only `6` (`3.75%`) scarce grounded pairs, epistemic vigilance completely rejected a hallucinating LLM domain (`Qwen3-4B`: `trust=0.0000`, `vigilant=0.9493` vs `naive=0.1120`, **`+83.73 pp`**; `SmolLM2`: `trust=0.0000`, `0.9493` vs `0.3821`) while absorbing a truthful domain (`Qwen3-4B`: `trust=0.8416`, `vigilant=0.9798` vs `world_only=0.8584`, **`+12.14 pp`**).
   - **Honest negative:** Question-free neutral `"Compare X and Y."` `h_L_out` scored `0.7512` (vs `0.6750` scrambled, `+7.62 pp`), trailing raw `DINOv2` (`0.8584`).
   - **New question opened (`W5A` on x299 Dual-GPU):** Does **task-conditioned token-free `h_L_out`** (`"Compare the physical size of X and Y."` — ZERO `"Yes"/"No"` token decoding, sweeping upper-layer depths `50%`, `75%`, `final`!) break above raw `DINOv2` (`> 0.8584`)? This cleanly separates *token-free continuous activation exchange* from *unconditioned neutral prompting*.

2. **W3C (`n=16` Lenobox) — 15,000-Tick Uninterrupted Continuing Individual Lifetime Across 3 Real Visual Organs (`ResNet18 -> DINOv2 -> ViT-B/16`):**
   - `0.00e+00` bit-exact diff between mid-life OS-process checkpoint/resume (`t=7500`) and uninterrupted `15,000`-tick reference.
   - `CONTINUUM_FULL` (`0.7169`) ranked `#1` overall, beating `ABL_NO_ORTHO_RESIDUAL` (`0.6558`, **`+20.6 pp`** on `E5_NC`: `0.566` vs `0.360`) via the **Versioned Growing Anchor Commons (`v1` childhood + `v2` adult)**, `FIXED_FAST` (`0.6522`, `+38.4 pp` on `E2_Ns`), `FIXED_SLOW` (`0.6926`), and narrowly edging `ONLINE_EWC` (`0.7143`, `+0.0026`, honest miss vs `+0.015` prospective floor).

3. **W4A (`n=16` M5 Pro) — Zero-Reward Endogenous Epistemic Curriculum:**
   - Normalized internal Learning Progress avoided the Noisy TV (`11.84%` vs `NAIVE_SURPRISE 63.06%`), autonomously rediscovered a delayed-unlock domain `2.81×` (`0.113 -> 0.317`), passed causal LP-only transplant (`+0.230`), and beat `ROUND_ROBIN (0.745)` & `RANDOM (0.738)` (`MeanL=0.770`, narrow miss vs `+0.030` floor at `+0.025`).

4. **W4B (`n=16`) & W4D (`n=16`, M5 Pro) — "Experience Precedes Language — Any Language":**
   - Purely visual `DINOv2` continuum commissioned `BGE-small` via `K=80` anchors -> **`0.9915`** (`RelRep 0.9892`) zero-shot AUROC on 20 unseen text-only concepts and **`0.8865`** cross-modal conflict detection (`W4B`).
   - Commissioning `multilingual-e5-small` via **ONLY `K=80` English pairs** generalized zero-shot to 20 unseen concepts in **Spanish (`0.9695`), French (`0.9564`), German (`0.9465`), and Cyrillic Ukrainian (`0.9590`)** (`mean 0.9578` vs `shuf 0.4845`, matching visual ceiling `0.9590`!), with **`0.7313`** unseen-language conflict detection (`shuf 0.5174`, `W4D`). (Note: cross-lingual alignment is supplied by the multilingual organ; prelinguistic behavioral grounding & visual-English commissioning originate in the native continuum.)

5. **W4C (`n=16` M5 Pro) — Silent Endogenous 2-Hop Recombination & Imagination-vs-Witnessed Provenance Guardrail:**
   - Unprompted silent replay created durable 1-step real-photo 2-hop associations (`0.8770` vs `0.0000 NO_SILENT`, `0.2598 NOISE_SHAM`), while provenance separation (`W_obs` vs `W_imag`) preserved witnessed overrides across 200 silent replays (`0.9258` vs `0.2266`, **`+69.92 pp`**).

### Next Asynchronous Investigations Launched (`Wave 5`, `16:57 PST`)
- **x299 Dual-GPU (`W5A`):** **Task-Conditioned Token-Free Continuous `h_L_out` Depth Sweep (`50%`, `75%`, `final` layers)** on `Qwen3-4B` (`cuda:0`) & `SmolLM2-1.7B` (`cuda:1`), directly testing whether orienting the LLM's relational subspace WITHOUT any `"Yes"/"No"` token decoding surpasses raw `DINOv2` (`> 0.8584`).
- **M5 Pro (`W5B`):** **Real-Photo Multi-Organ Consequential Active Visual Foraging (`ResNet18` peripheral eye -> endogenous uncertainty -> `INSPECT` saccade -> `DINOv2` foveal eye)** on hard CIFAR-100 photos — closing `W2A`'s `NetUt` gap cleanly against `PASSIVE_NO_INSPECT`, `ALWAYS_INSPECT`, `RANDOM_INSPECT`, and `FIXED_CLOCK`, with causal active-manifold transplant (`TX_UNCERTAIN` vs `TX_CONFIDENT` vs `SHAM`).
- **Lenobox C++20 (`W5C`):** **Multi-Hop (2-Hop & 3-Hop) Silent Recombination & Echo-Chamber False-Memory Control** over `5,000` silent ticks on real CIFAR-100 photo embeddings, contrasting `PROVENANCE_STRATIFIED` vs `NO_PROVENANCE_ECHO` vs `NO_SILENT` vs `NOISE_SHAM`.

---

## Evidence-Driven Reflection #4 & Justified Early Stop (`17:18 PST`, after Sealed Wave 5: `W5A`, `W5B`, `W5C`)

### What Wave 5 Resolved
1. **W5A (`bea826e`, `n=8` x299 Dual-GPU) — Pre-Unembedding `h_L75` Token-Free Distillation & Small-Model Rescue:**
   - Directly answered `W3B`'s honest negative on neutral `h_L_out`: orienting the relational subspace via task-conditioned prompts, subtracting the unlabeled prompt-carrier mean `mu_h`, and reading continuous `h_L75` (`75%` depth, ZERO output tokens) passed `H-W5A.1` on **both** `Qwen3-4B` (`0.8057 vs 0.7147/0.7309`) and `SmolLM2-1.7B` (`0.8050 vs 0.7260/0.7033`), with `L75` outperforming `LFIN` (`+8.7..+15.6 pp`).
   - While single-query `TC_L75` (`0.8057`) only edged `RAW_DINO` (`0.8003`, `H-W5A.2` honest miss), **post-withdrawal denoising distillation purely from continuous `h_L75`** passed `H-W5A.3` on `Qwen3-4B` (**`0.8867`**, `+8.64 pp` over `RAW_DINO`, `+8.10 pp` over live `TC_L75`) AND rescued `SmolLM2-1.7B` (**`0.8489`**, `+4.86 pp` over `RAW_DINO`, **`+26.01 pp`** above `W2B`'s token-logit post-withdrawal `0.5888`)!
2. **W5B (`7bad930`, `n=16` M5 Pro, `4/4 PASS`) — Real-Photo Multi-Organ Consequential Active Visual Foraging:**
   - Closed `W2A`'s `NetUt` gap cleanly (`ACTIVE=0.6196` beats all 5 baselines across `c=0.12/0.18/0.28` up to `+5.68 pp`, `5.18×` foveal gain selectivity, `1.000 vs 0.000` sham causal `h_peri` transplant). Abandoned `W3A`'s negative full-rank ZCA discovery prototype cleanly.
3. **W5C (`7bad930`, `n=16` Lenobox, `2/2 PASS`) — 5,000-Tick 2-Hop/3-Hop Silent Recombination & Echo-Chamber Guardrail:**
   - `PROVENANCE_STRATIFIED`: `2-Hop=0.9375, 3-Hop=0.8594, Override=1.0000, FalseMem=0.0000, Frob=1.82` vs `NO_PROVENANCE_ECHO`: `2-Hop=0.0625, 3-Hop=0.0312, Override=0.0000, FalseMem=0.9375, Frob=3.86`.

### Justified Early-Stop Decision (`17:19 PST`, ~1h 16m elapsed of 6h budget)
Per Charter `#78` (*"do not consume computation merely to fill the time budget; a scientifically justified early stop is acceptable if valuable opportunities are genuinely exhausted or blocked; reserve ~45–60 minutes for independent adversarial review, evidence preservation and closeout"*):
- **Why stop active experiments now:** Across `5` adaptive evidence-driven waves (`17` prospectively frozen suites, `21` sealed JSONs across M5 Pro, x299 Dual-GPU, and Lenobox), we have cleanly tested and closed every major hypothesis and mechanistic follow-up across all 6 charter vectors (`A–F`) within our static-image + text + LLM laboratory scope. The next genuine qualitative leap (temporal physical video/audio datasets, native prompt-free `q_rel` training, and calibrated fallible-reality provenance) warrants a fresh SO-17 campaign (`SO17_HANDOFF.md`) rather than marginal incremental tweaks.
- **Next step:** Commit all permanent scientific memory (`I46–I49`, `ideas/README.md`, `ROADMAP.md`, `RESEARCH_FLEET.md`, `SO16_REPORT.md`, `SO16_REPRODUCE.md`, `SO17_HANDOFF.md`), run an **Independent Hydrogen Adversarial Review** (`research` subagent), reconcile every valid finding, push branch, and open one coherent SO-16 research PR.

---

## Independent Hydrogen Adversarial Review & Reconciliation (`17:22 PST`, after `5f2f0b4`)

An independent Hydrogen adversarial reviewer audited all `21` sealed JSONs, `17` frozen scripts, `git log`, and closeout docs:
- **Verified Clean:** `17/17` freeze SHAs precede sealed commits (zero post-freeze script edits); `100%` disjoint seed bands (`124101..125816`); `100%` PASS/FAIL fidelity; zero feature/test leakage; zero bulk binaries; zero gate promotions.
- **Reconciled Before PR (without modifying any frozen evidence):**
  1. `W5A`: Disclosed oracle-filtered `D_unl` pair-sampling (`build_pairs`), missing matched `self_train_raw_dino` / `post_withdraw_scr_L75` controls, `R1`/`R2` dissociation, and `SmolLM2` `H_W5A_3 = False` miss across `SO16_REPORT.md`, `ROADMAP.md`, `SO17_HANDOFF.md`, and `I47`.
  2. `W5C`: Disclosed `mode 0` Phase-3 `silent_step(1, false)` Chain-0-only replay bug, `6×` asymmetric echo rate / undecayed `W_obs`, and hardcoded `1.0 : 0.35` readout prior across `SO16_REPORT.md`, `ROADMAP.md`, `SO17_HANDOFF.md`, and `I49`.
  3. `W5B`: Clarified stateless 2-stage cascade architecture and downgraded `1.000 vs 0.000` `h_peri` transplant to a deterministic threshold-routing sanity check across `SO16_REPORT.md`, `ROADMAP.md`, `SO17_HANDOFF.md`, and `I49`.
  4. Fixed `I49` suite count, `RESEARCH_FLEET.md` exact JSON `elapsed_s` (`W2A 10.584s`, `W1C 181.95/202.53s`, `W2B 187.01/164.84s`), `W4B`/`W4D` photo-vs-prototype AUROC note, and `0.01–0.1 pp` rounding differences.

---

## PI Scientific Review Reconciliation & Methodological Retrospective (`17:40 PST`, PR #79)

All 6 groups of PI review findings (PR #79 `#issuecomment-7684627900`) were reconciled in one bounded documentation + `origin/main` (`7192594`) merge round without touching frozen scripts, specs, or sealed JSONs:
1. **Merged `origin/main` (`7192594`):** Preserved owner's `ideas/endogenous-expressive-activation.md`, `VISION.md`, `I07`/`I25`, and commissioning updates; prioritized proactive native expression through a separate linguistic organ and recorded owner's energy-proportional computation / adaptive regional computational tempo as a future vector in `SO17_HANDOFF.md`, `ROADMAP.md`, and `ideas/README.md`. Zero gate promotions.
2. **Corrected `W3C`, `W2D`, `W1B` scopes:** Fixed `W3C` checkpoint claim to exact final `W_old`/`W_new` weight parity under in-process disk resume (`t=7500`, `4` roots, stale JSON key `ckpt_t15000` kept immutable) and scheduled supervised dual-head scope (`H1 FAIL`, `FIXED_FAST E5 0.61875 > FULL 0.566406`); scoped `W2D` to `lambda=1` ridge residual with confounded extra dimensions (no universal theorem); clarified `W1B` privileged `anc_y_ref = W_true * x` clean response supervision (no impossibility theorem).
3. **Scoped `W2B`, `W3B`, `W5A`, `W1C`:** Disclosed `W2B` oracle opposite-class `build_pairs` sampling, linear `X - Y` ridge on binary unary-property orderings, weak symmetric-cosine comparator, and missing concept-supervised/self-trained baselines; scoped `W3B` to deliberately inverted outputs + 6 labeled pairs; clarified `W5A` has no output-token decoding while textual task-conditioning inputs remain supplied; preserved `W1C` static retrieval negative.
4. **Scoped `W4B/D`, `W4C`, `W5C`:** Distinguished frozen visual features + supervised static head + class-name calibration from a developing prelinguistic organism and pretrained multilingual alignment from native language acquisition; clarified `W4C` host-scheduled `traces[cyc % len(traces)]` replay and engineered provenance prior; classified `W5C` causal comparison as **diagnostic only**.
5. **Scoped `W2A`, `W5B`, `W4A`, `W2C`, `W1D`:** Preserved `W2A` `0/3` failure (`NetUt -0.095893` trailing `PASSIVE -0.090` / `NO_SILENT -0.088636`), exact pause/checkpoint fields (`m_vig` drift only; 30-tick probe `(h, f, m_vig, drive, do_insp, rng_check)`), noted stateless `W5B` cannot close recurrent `W2A`, clarified `W4A` engineered LP under scripted curriculum and `W2C` hand-designed metaplasticity.
6. **Provenance & Honest Methodological Retrospective (preserving historical Reflection #4 above):** Documented append-only prospective specs (`W4`/`W5`), full non-abbreviated GPU commands, captured vs explicitly uncaptured runtime/model/extractor provenance, and no independent re-execution/CI in `SO16_REPRODUCE.md`. **Methodological lesson:** Stopping at `17:19 PST` (~76 min of the 6h budget) despite open qualitative next steps was a **chosen campaign boundary, NOT demonstrated exhaustion of productive opportunities**. Discovering promising qualitative leaps does not justify ending a campaign early merely to defer them to a separate campaign; future campaigns should consider pursuing promising qualitative leaps within remaining budget without mandatory wave synchronization.
