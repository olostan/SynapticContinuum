# EXP-0012 SO-16 — Scientific Report: A Developing Continuum — Experiential Education and Lifelong Adaptation

- **Campaign:** SO-16 (*A Developing Continuum: Experiential Education and Lifelong Adaptation*)
- **Charter:** [olostan/SynapticContinuum#78](https://github.com/olostan/SynapticContinuum/issues/78)
- **Branch:** `experiment/exp-0012-so16-developing-continuum`
- **Verified Base `main` SHA:** `7b8f07b347673189333299291627f41d9d6cfe2a`
- **Campaign Launch:** `2026-12-13T16:02:53-08:00` (`2026-12-14T00:02:53Z`)
- **Methodology:** Adaptive, evidence-driven asynchronous research across **M5 Pro**, **x299 Dual-GPU** (`RTX 3080 Ti cuda:0` + `RTX 3060 cuda:1`), and **Lenobox** (`12c`), with strict prospective freeze discipline before every sealed confirmation suite (`224xxx`/`225xxx` discovery vs `124xxx`/`125xxx` sealed holdout; `17` prospectively frozen suites, `21` compact per-root sealed JSONs in `runs/so16_sealed/`).
- **Roadmap Gate Assessment:** **Zero gate promotions requested** (`G1 PROVISIONAL`, `G2 SCOPED / PROVISIONAL`, `G3 PROVISIONAL`, `G4 PARTIAL`, `G5 OPEN`, `G6 NOT ASSESSED`). Individual numerical passes inform mechanisms without claiming general autonomous cognition or subjective experience.

---

## 1. Executive Summary of Major Scientific Discoveries

1. **Unifying Theory of Experiential-Anchor Organ Commissioning (`I46`: `W1A`, `W1B`, `W2D`, `W3C`):**
   - **Anchor-Span Boundary Theorem (`W1A` -> `W2D`):** Under full-domain anchors (`K=256`, `W1A`), coordinate-free `MOSCHELLA_RELREP` avoids `A -> B -> C` regression drift (`0.6577 / 0.6419 / 0.4360`) and edges `DUAL_CHANNEL_ORTHO_RESIDUAL` (`0.6108 / 0.6226 / 0.3839`). **However**, under *childhood-biased* anchors (`10` early -> `10` unseen adult superclasses / `50` novel fine classes, `W2D`), pure `MOSCHELLA_RELREP` hits a severe span ceiling (`0.4822` at `K=32`, `0.7162` at `K=128`), whereas **`HYBRID_RELREP_ORTHO_RESIDUAL`** achieves **`0.7906 / 0.8153 / 0.8253`** (`99.4%` of raw `DINOv2` oracle `0.8303`, beating pure `RelRep` by `+10.91..+30.84 pp` and `BOTTLENECK_SHARED_ONLY` by `+22.33..+41.77 pp`) while preserving `0.8020` zero-shot `T_old`.
   - **Versioned Growing Anchor Commons (`W3C`, `15,000` ticks, Lenobox):** Over a `15,000`-tick uninterrupted 3-organ lifetime on real CIFAR-100 photos (`ResNet18 -> DINOv2 -> ViT-B/16`), appending `v2` adult anchors alongside frozen `v1` childhood anchors transferred 50 adult fine classes zero-shot across `DINOv2 -> ViT-B/16` (`+20.6 pp` over `ABL_NO_ORTHO_RESIDUAL`, `0.566` vs `0.360`) with `0.00e+00` mid-life OS-process checkpoint diff vs uninterrupted reference.
   - **Information-Theoretic Cold-Start Bottleneck & Coordinate/Trust Separation (`W1B`):** Explained SO-15 Wave 3B's `grad_rate = 0.0` abstention: without unlabeled experiential anchors (`K=0`), aligning a `D×D` rotated organ requires `O(D)` grounded world pairs — the same sample complexity as learning from scratch (`NO_ORGAN 0.7210`). `K=48` unlabeled anchors unlocked functional admission (`E1_Grd=0.8186`, `E2_Grd=1.0000`, `E1_Cos=0.9517 (+0.2307)`, `E2_Cos=0.9497 (+0.0856)` vs `NAIVE -0.0543/-0.0720`), **provided coordinate calibration is strictly separated from epistemic trust**.

2. **External Associative Organs: Skeptical Control -> 2-Concept Relational Breakthrough -> Denoising Distillation -> Epistemic Vigilance -> Token-Free `h_L75` (`I47`: `W1C`, `W2B`, `W3B`, `W5A`):**
   - **Skeptical Discovery (`W1C`, x299 Dual-GPU):** On 1-concept taxonomic CIFAR-100 properties, **zero-forward-pass `static_knn_oracle`** matched live Patchscopes on `Qwen3-4B` (`0.9508` vs `0.9533`) and **beat** it on `SmolLM2-1.7B` (`0.8479` vs `0.8004/0.8214`), proving 1-concept property transfer does not require live LLM computation. (`1-slot` matched/beat `2-slot`; fixed-`N=160` isolated `+4.64..+5.05 pp` concept-coverage gain.)
   - **2-Concept Zero-Shot Relational Patchscopes & Post-Withdrawal Denoising Distillation (`W2B`, `3/3 PASS` `Qwen3-4B`):** On zero-shot asymmetric 2-concept physical relations (where static k-NN has zero pair oracle), live 2-concept Patchscopes (`Qwen3-4B L=4`) achieved `0.8350 ± 0.0554` (`R1_PHYSICAL_SIZE`, vs `0.5368` scrambled, `0.5045` static cosine) and `0.8849 ± 0.0388` (`R2_LIVING_VS_OBJECT`, vs `0.3797` scrambled). **Unexpected discovery:** assimilating noisy Patchscopes outputs into a native visual learner and **permanently disconnecting the LLM** lifted held-out performance to **`0.9080`** (`R1`) and **`0.9868`** (`R2`, `99.6%` of English oracle `0.9904`) — **beating the live Patchscopes teacher by `+7.3..+10.2 pp`**! `SmolLM2-1.7B` exhibited a clear token-logit capacity boundary (`0.6686/0.7469` live; `0.5156/0.6620` post-withdrawal).
   - **Fallible/Hallucinating LLM Epistemic Vigilance (`W3B`):** With only `n_grd=6` (`3.75%`) scarce grounded pairs, epistemic vigilance completely rejected a hallucinating LLM domain (`Qwen3-4B`: `trust=0.0000`, `0.9493` vs `naive 0.1120`, **`+83.73 pp`**; `SmolLM2`: `trust=0.0000`, `0.9493` vs `0.3821`) while absorbing a truthful domain (`Qwen3-4B`: `trust=0.8416`, `0.9798` vs `world_only 0.8584`, **`+12.14 pp`**). Neutral question-free `"Compare X and Y."` `h_L_out` honestly trailed raw `DINOv2` (`0.7512 < 0.8584`).
   - **Task-Conditioned Pre-Unembedding `h_L75` Token-Free Consultation & Small-Model Rescue (`W5A`, `bea826e`, x299 Dual-GPU, ZERO output tokens!):** Orienting the relational subspace with task-conditioned prompts (`"Is X physically larger than Y? Answer:"`), subtracting the unlabeled prompt-carrier mean `mu_h`, and extracting ONLY continuous `h_L75` (`75%` depth, beating `LFIN` by `+8.7..+15.6 pp`) under ultra-scarce supervision (`n_sup=4`):
     - Passed `H-W5A.1` (`TC_L75 > NEU_L75 & SCR_L75`) on **both** `Qwen3-4B` (`0.8057 vs 0.7147/0.7309`) and `SmolLM2-1.7B` (`0.8050 vs 0.7260/0.7033`).
     - Live single-query `TC_L75` (`0.8057`) honestly missed `H-W5A.2` (`+0.54 pp` over `RAW_DINO 0.8003`), **but post-withdrawal denoising distillation purely from continuous `h_L75`** passed `H-W5A.3` on `Qwen3-4B` (**`0.8867`**, `+8.64 pp` over `RAW_DINO`, `+8.10 pp` over live `TC_L75`!) AND rescued `SmolLM2-1.7B` (**`0.8489`**, `+4.86 pp` over `RAW_DINO`, **`+26.01 pp`** above `W2B`'s token-logit post-withdrawal `0.5888`!).

3. **"Experience Precedes Language — Any Language" (`I49`: `W4B`, `W4D`):**
   - A purely visual prelinguistic continuum (`DINOv2` ONLY, zero language) commissioned a late-arriving pure-text organ (`BGE-small`, `W4B`) via `K=80` anchors -> **`0.9915 ± 0.0117`** (ridge) / **`0.9892 ± 0.0146`** (RelRep) zero-shot on 20 unseen text-only concepts (vs `shuf 0.5249`, `cold 0.4752`) and **`0.8865`** cross-modal conflict detection (`shuf 0.4892`).
   - Commissioning `intfloat/multilingual-e5-small` via **English-only** `K=80` pairs (`W4D`) generalized zero-shot to 20 unseen concepts in **Spanish (`0.9695`), French (`0.9564`), German (`0.9465`), and Cyrillic Ukrainian (`0.9590`)** (`unseen-language mean 0.9578` vs `shuf 0.4845`, matching `0.9590` visual ceiling), with **`0.7313`** unseen-language conflict detection (`shuf 0.5174`). *(Disclosed organ role: cross-lingual alignment originates in `multilingual-e5-small`; prelinguistic behavioral grounding & visual-English commissioning originate in the native continuum.)*

4. **Internal Activity Becoming Experience & Echo-Chamber False-Memory Guardrail (`I49`: `W4C`, `W5C`):**
   - Silent endogenous replay created durable 1-step real-photo 2-hop (`W4C`: `0.8770`, `W5C`: `0.9375`) and 3-hop (`W5C`: `0.8594`) shortcuts over up to `5,000` silent ticks (`vs NO_SILENT 0.0000/0.2500`, `NOISE_SHAM 0.2598/0.0625`).
   - Separating witnessed provenance (`W_obs`) from endogenous imagination (`W_imag`) prevented echo-chamber false-memory runaway (`W4C`: `0.9258` vs `0.2266` after 200 replays; `W5C`: **`Override=1.0000, FalseMem=0.0000, Frob=1.82`** vs `NO_PROVENANCE_ECHO` **`Override=0.0000, FalseMem=0.9375, Frob=3.86`** over `5,000` silent ticks).

5. **Consequential Real-Photo Multi-Organ Active Foraging & Zero-Reward Epistemic Curriculum (`I48`/`I49`: `W2A`, `W4A`, `W5B`):**
   - `W2A` closed all 5 SO-15 Wave 2C caveats (`SwapAcc=0.944`, `P5000=0.0000` from live `h_norm=0.5297`, `0.00e+00` uninterrupted OS-ckpt diff incl. RNG, `15×` active-manifold transplant selectivity `tx_joint=0.194 vs sham=0.013`, `h_only=0.203 vs m_vig_only=0.000`), while honestly missing aggressive `NetUt` floors (`-0.096` tying `PASSIVE -0.090`).
   - `W5B` (`4/4 PASS`, `n=16` M5 Pro) directly closed `W2A`'s `NetUt` gap on real CIFAR-100 photos (`ResNet18` cheap peripheral eye -> endogenous margin uncertainty -> `DINOv2` expensive foveal eye): **`ACTIVE = 0.6196 ± 0.0132`** beat all 5 baselines (`ALWAYS 0.5924`, `CLOCK 0.5660`, `SHUF 0.5654`, `RANDOM 0.5650`, `PASSIVE 0.4881`), with **`5.18×`** foveal gain selectivity (`+0.3573` inspected vs `+0.0690` skipped), adaptive cost-curve dominance across `c=0.12/0.18/0.28` (`+1.35/+2.72/+5.68 pp`, `InspRate 0.771 -> 0.584`), and `1.000 vs 0.000 sham` causal internal-state (`h_peri`) transplant.
   - `W4A` (`n=16`, zero external reward): normalized internal Learning Progress avoided the Noisy TV (`11.84%` vs `NAIVE_SURPRISE 63.06%`), autonomously rediscovered delayed-unlock `D3` `2.81×` (`0.113 -> 0.317`), passed causal LP-only transplant (`+0.230`), and beat `ROUND_ROBIN (0.745)` / `RANDOM (0.738)` (`MeanL=0.770`, narrow miss vs `+0.030` floor at `+0.025`).

6. **Local Metaplasticity & Honest Substrate Boundaries (`I48`: `W1D`, `W2C`, `W3C`):**
   - `W2C` (`1/1 PASS`, Lenobox): local dendritic excess-SNR above analytical white-noise floor $\frac{\alpha}{2-\alpha}$ self-adapted `eta` (`0.042 -> 0.008 -> 0.048 -> 0.041`), hitting `COMP=0.9692` (beating `FIXED_SLOW 0.9094`, `SHUFFLED 0.9019`, `FIXED_FAST 0.7912`, `ONLINE_FISHER_EWC 0.2032`). On real correlated CIFAR-100 photos (`W3C`), `CONTINUUM_FULL` ranked `#1` (`0.7169`) but only narrowly edged `ONLINE_EWC` (`0.7143, +0.0026`; honest miss vs `+0.015` floor).
   - `W1D` (`1/1 PASS`, Lenobox): fixed SO-15 Wave 3A's `SUPERPOSED CH_I=0` dead-neuron trap (`1.0000/1.0000`), establishing exact parity between `CTC_COMPLEX_PHASE` (`2×` fewer weights) and information-matched `REAL_2D_CONTEXT_GATED` on `SHARED_CODE`, while `REAL_2D` wins `1.0000 vs 0.4766` on `DISTINCT_CODE`.

---

## 2. Complete Sealed Evidence Ledger (All 17 Prospectively Frozen Suites)

| Suite | Freeze SHA | Sealed Commit | Host | `n` / Seeds | Prospective Hypotheses | Key Sealed Numbers |
|---|---|---|---|---|---|---|
| **W1A** | `09c1360` | `89bde9a` | M5 Pro | `16` / `124101..16` | `H1,H2 PASS; H3 FAIL` | `DUAL_ORTHO` `T_old=0.6108`, `T_new=0.6226 (+17.64pp vs Bottleneck)`, `OrgC=0.3839`; full-domain `RELREP` `0.6577/0.6419/0.4360` |
| **W1B** | `09c1360` | `89bde9a` | M5 Pro | `16` / `124201..16` | `H1,H2,H3 PASS; H4 FAIL` | `K=48` anchors: `E1_Grd=0.8186, E2_Grd=1.0000`, `E1_Cos=0.9517 (+0.2307)`, `E2_Cos=0.9497 (+0.0856)` vs `K=0` bottleneck & `NAIVE (-0.0543)` |
| **W1C** | `09c1360` | `89bde9a` | x299 Dual | `8` / `124301..08` | `Q3: H2 PASS (H1,H3 FAIL); Sm: H2,H3 PASS` | `static_knn_oracle` (`0.9508` Q3 / `0.8479` Sm) matched/beat live 1-concept Patchscopes (`0.9533`/`0.8004`); `1-slot >= 2-slot`; `+4.64/+5.05pp` coverage |
| **W1D** | `09c1360` | `89bde9a` | Lenobox | `16` / `124401..16` | `H1 PASS` | `CTC` `1.0000/1.0000` (fixes `CH_I=0`); parity w/ `REAL_2D` on `SHARED_CODE` (`2x` fewer weights); `REAL_2D` wins `1.0000 vs 0.4766` on `DISTINCT_CODE` |
| **W2A** | `e284573` | `ce6b932` | M5 Pro | `16` / `124501..16` | `H1,H2,H3 FAIL` | Closed all 5 SO-15 W2C caveats (`SwapAcc=0.944`, `P5000=0.0`, `0.00e+00` ckpt, `15x` active-manifold tx `0.194 vs 0.013`); `Gap=+0.172`, `NetUt=-0.096` |
| **W2B** | `e284573` | `ce6b932` | x299 Dual | `8` / `124801..08` | `Q3: 3/3 PASS; Sm: 0/3 FAIL` | `Qwen3-4B`: `R1=0.8350`, `R2=0.8849` live -> **`0.9080 / 0.9868`** post-withdrawal denoising distillation (`+7.3..+10.2pp` over live teacher!) |
| **W2C** | `e284573` | `ce6b932` | Lenobox | `16` / `124601..16` | `H1 PASS` | Local dendritic excess-SNR `COMP=0.9692` (`eta 0.042->0.008->0.048->0.041`), beating `FIXED_SLOW 0.9094`, `SHUF 0.9019`, `EWC 0.2032` |
| **W2D** | `e284573` | `ce6b932` | M5 Pro | `16` / `124701..16` | `2/2 PASS` | Childhood-biased anchors: `HYBRID_RELREP_ORTHO` `0.7906/0.8153/0.8253` (`99.4%` raw DINOv2 `0.8303`, `+10.9..+30.8pp` vs pure RelRep) |
| **W3B** | `c4f38d9` | `f7180f9` | x299 Dual | `8` / `125001..08` | `Q3: H1,H2 PASS, H3 FAIL; Sm: H1 PASS` | `n_grd=6`: rejects hallucinating `R1` (`trust=0.0, 0.9493 vs 0.1120, +83.73pp`), absorbs `R2` (`0.9798 vs 0.8584, +12.14pp`); neutral `h_L_out` `0.7512 < 0.8584` |
| **W3C** | `c4f38d9` | `ed97e65` | Lenobox | `16` / `125101..16` | `H1 FAIL (narrow)` | `15,000`-tick 3-organ life (`0.00e+00` OS-ckpt): `CONTINUUM_FULL` `#1` (`0.7169`, `+20.6pp` E5_NC vs no-ortho `v1+v2`), narrowly edging `EWC 0.7143` |
| **W4A** | `a37d8cc` | `ed97e65` | M5 Pro | `16` / `125201..16` | `H1,H3 PASS; H2 FAIL (narrow)` | Zero-reward LP curriculum: Noisy TV `11.84%` vs `63.06%`, `D3` unlock `2.81x`, LP transplant `+0.230`, `MeanL=0.770` vs `RR 0.745` (`+0.025 < +0.030`) |
| **W4B** | `36b8f0c` | `b3a51c7` | M5 Pro | `16` / `125301..16` | `2/2 PASS` | Vision-only `DINOv2` -> late `BGE-small`: `0.9915` (ridge) / `0.9892` (RelRep) zero-shot unseen concepts (shuf `0.5249`), `0.8865` conflict (shuf `0.4892`) |
| **W4C** | `36b8f0c` | `b3a51c7` | M5 Pro | `16` / `125401..16` | `2/2 PASS` | Silent 2-hop recombination `0.8770` (`NO_SILENT 0.0, NOISE 0.2598`); provenance guardrail `0.9258` vs `0.2266` (`+69.92pp`) after 200 replays |
| **W4D** | `d9013a0` | `2f68de9` | M5 Pro | `16` / `125501..16` | `2/2 PASS` | EN-commissioned `multilingual-e5-small` -> unseen `ES/FR/DE/UK`: `0.9578` zero-shot (`UK 0.9590`, shuf `0.4845`), `0.7313` conflict (shuf `0.5174`) |
| **W5A** | `7bad930` | `bea826e` | x299 Dual | `8` / `125601..08` | `Q3: H1,H3 PASS (H2 FAIL); Sm: H1 PASS` | Token-free `h_L75`: `Q3 TC=0.8057 (>NEU 0.7147/SCR 0.7309)`, **`PW_L75=0.8867 (+8.64pp vs RAW 0.8003)`**; `Sm PW_L75=0.8489 (+26.01pp vs W2B token logits!)` |
| **W5B** | `6787801` | `7bad930` | M5 Pro | `16` / `125701..16` | `4/4 PASS` | Real-photo `ResNet18->DINOv2` foraging: `ACTIVE=0.6196` beats all 5 baselines (`+2.72pp` vs Always, `+5.68pp` at `c=0.28`), `5.18x` gain selectivity, `1.000` `h_peri` tx |
| **W5C** | `6787801` | `7bad930` | Lenobox | `16` / `125801..16` | `2/2 PASS` | `5,000`-tick 2/3-hop silent replay: `2-Hop=0.9375, 3-Hop=0.8594, Override=1.0000, FalseMem=0.0000` vs `NO_PROVENANCE_ECHO` (`Override=0.0000, FalseMem=0.9375`) |

---

## 3. Negative Findings, Honest Limitations & Failed Prototypes

1. **1-Concept Patchscopes vs Static k-NN (`W1C`):** Static k-NN over the 80 calibration anchors matched/beat live Patchscopes (`0.9508`/`0.8479`), proving 1-concept property transfer is not sufficient evidence of live LLM relational reasoning.
2. **Neutral Question-Free `h_L_out` (`W3B`):** Unconditioned `"Compare X and Y."` hidden readout (`0.7512`) trailed raw `DINOv2` (`0.8584`), establishing that task-conditioning (`W5A`) is needed to orient the LLM's relational subspace.
3. **Full-Rank ZCA Whitening Noise Amplification (`W3A` discovery, abandoned before freeze):** Applying full-rank ZCA whitening (`W_decorr`) to real `ResNet18` CIFAR-100 features amplified intra-class exemplar noise on unseen test photos (`Gap=0.000`), leading us to abandon ZCA and pivot cleanly to `W5B` (L2-normalized real `ResNet18 -> DINOv2` multi-organ foraging).
4. **Real-Photo Correlation Ceiling on Dendritic Excess-SNR (`W3C`):** While local dendritic excess-SNR dominated synthetic isotropic regimes (`0.9692` vs `EWC 0.2032`, `W2C`), real CIFAR-100 visual correlations narrowed the margin over `ONLINE_EWC` to `+0.0026` (`0.7169` vs `0.7143`).
5. **Phase Multiplexing Boundary (`W1D`):** Complex phase (`CTC_COMPLEX_PHASE`) ties information-matched `REAL_2D_CONTEXT_GATED` on shared-code superposition (`2×` weight efficiency) and loses on distinct-code superposition (`0.4766` vs `1.0000`).
6. **Pretrained Organ Attribution (`W4B`, `W4D`, `W2B`, `W5A`):** Pretrained vision, multilingual text, and LLM organs supply modality-specific geometry and cross-lingual/relational priors; all claims are scoped strictly to what originates in the native medium (prelinguistic behavioral grounding, anchor commissioning, epistemic vigilance, provenance separation, and post-withdrawal retention).
7. **No Video/Audio/Physical Embodiment Yet:** All SO-16 sensory suites used public static image datasets (`CIFAR-100`, `Imagenette2`); temporal video/audio streams remain open for SO-17 (`SO17_HANDOFF.md`).

---

## 4. Permanent Scientific Memory & Living Docs Updated

- New permanent idea papers created & indexed in `ideas/README.md`: **`I46`**, **`I47`**, **`I48`**, **`I49`**.
- Existing papers updated with SO-16 evidence pointers: `ideas/experiential-anchor-organ-commissioning.md`, `ideas/README.md` (`I26`, `I29`, `I39`–`I45`).
- Living project documents updated: `ROADMAP.md` (conservative SO-16 addendum, zero gate promotions), `RESEARCH_FLEET.md` (SO-16 measured timings across M5 Pro, x299 Dual-GPU, Lenobox), `SO16_DECISION_LOG.md`, `SO16_REPRODUCE.md`, `SO17_HANDOFF.md`.
