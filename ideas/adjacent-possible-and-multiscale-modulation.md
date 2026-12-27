# I64 — Endogenous Adjacent-Possible Expansion: Generative Relational Synthesis & Multi-Scale Reciprocal Modulation

**Status:** Proposed & under active experimental evaluation in V4 Campaign 07 continuation (Waves 18–22, [PR #118](https://github.com/olostan/SynapticContinuum/pull/118), `2026-12-26`, branch `feat/v4-dev-campaign-07`). Diagnoses the structural exhaustion limit observed across [I58](endogenous-renewal-and-second-order-interests.md)–[I63](cascade-coupled-phase-ctc.md). No claim of subjective experience or consciousness.

## Root-Cause Diagnosis: Why `I60–I63` Always Exhaust

Inspecting the actual code of `I60`, `I62`, and `I63` (`v4/apps/v4_eval_c07_wave17_scale_ctc.cu:78`, `v4/runtime/significance_field.cpp:1944`) reveals why scaling from `K=12` to `K=256` delayed exhaustion without overcoming it:

1. **Monotone closure over a static pairwise graph:** `C_row[j]` only ever adds edges where `wkj == 0.0f` and a *frozen* pairwise similarity `S_ref[k,j] > theta`. Once reachable pairs are filled, the medium enters a strictly absorbing state. Increasing `K` changes the pair budget from $\binom{12}{2}=66$ to $\binom{256}{2}=32,640$, not the dynamical class.
2. **Interactions do not create new computational objects:** When assemblies $k$ and $j$ form a bridge, no new derived coordinate (difference, transition operator, composite binding, or compressed relation) enters the accessible pool. Thus a discovery cannot make previously invisible 2nd-order or 3rd-order relationships discoverable.
3. **Static geometry and scalar modulation:** Modulation (`m_ret`, `theta_gain`, `w_k`) adjusts *how strongly* fixed cosine similarities propagate, rather than reshaping the *local metric* or switching between fundamentally different relational operators (similarity clustering vs. contrastive change vs. analogical slippage).
4. **One-line runtime defect found in `I63`:** `significance_field.cpp:1981` always triggers coalition relaxation from `b.assemblies[0]` regardless of which pair $(k, j)$ just bridged.

## Two Distinct, Competing Candidate Directions

### Direction A (`I64A`): Generative Relational Synthesis (Expanding the Adjacent Possible)
- When two coherent or tension-linked assemblies $(i, j)$ interact during quiet (generation $g_i, g_j$), synthesize a **bounded, provenance-tagged latent relational node** (`is_observed = false`, `gen = 1 + max(g_i, g_j)`):
  - **Change / contrast operator:** $\Delta_{ij} = \text{unit}(h_i - h_j)$ (encodes *what transformed* between two linked states, canceling shared context as in I57).
  - **Relational role-binding:** optional circular-correlation / Hadamard composite binding for co-occurring structure.
- **Crucial consequence:** Gen-1 relational nodes participate in subsequent phase/resonance dynamics alongside Gen-0 episodic memories. Two Gen-1 *change* vectors can align ($\langle \Delta_{AB}, \Delta_{CD} \rangle \gg \langle h_A, h_C \rangle \approx 0$) — discovering **2nd-order analogies of change** and **3rd-order transitive causal structure** that static pairwise cosine similarity (`I63`) is mathematically blind to.
- **Safety & quiet discipline:** Strict provenance (`is_observed = false`, never writes `W_fwd`/`W_rev`/`m_hist`), bounded pool with utility/redundancy admission (new node must be sufficiently orthogonal to existing pool and carry nonzero contrast energy), and **earned quiet** once no novel non-redundant relational invariants emerge.

### Direction B (`I64B`): Simmballs-Inspired Multi-Scale Reciprocal Modulation & Adaptive Metric Plasticity
Inspired by Hofstadter's *simmballs*, local adaptive metric learning, and neuromodulatory gain/slippage control:
- **Micro (assembly $k$):** holds activation $a_k$, fatigue $f_k$, tension $u_k$, AND a **local salience metric** $g_k \in \mathbb{R}_+^D$ (shaping *which feature dimensions* assembly $k$ attends to when computing similarity vs. contrast).
- **Meso (functional coalitions / regions):** tracks collective tension, *relational novelty yield* (did recent bridges reduce discrepancy or expose non-redundant structure?), and saturation.
- **Reciprocal coupling:**
  - *Bottom-up:* local discoveries, conflicts, and stalls update meso-scale regulatory variables (`regime_slippage`, `contrast_bias`, `plasticity_gate`, `metric_temp`).
  - *Top-down:* meso-scale state continuously shifts *which computational law dominates locally* — e.g., high conflict with exhausted surface links shifts from **surface similarity** to **contrastive difference / broad slippage**; low conflict with stalled yield smoothly cools toward **earned quiet**.
  - *Structural consequence:* discovering a coherent bridge updates $g_k, g_j$ along the dimensions that actually drove the link — so **internal activity transforms the medium's future accessibility and its response to subsequent external observations** (testable via same-input / different-silence-history contrasts).

## Falsifiers & Required Controls

1. **Static pairwise baseline (`I63_STATIC_PAIRWISE`):** Must be beaten on genuine 2nd-order analogies-of-change and multi-hop links where direct Gen-0 cosine is near zero.
2. **Noise/Hallucination control (`SHAM_RELATIONAL`):** Permuted/random difference vectors must NOT produce high-coherence Gen-2 analogies or self-reinforcing chatter.
3. **Mundane quiet control (`MUNDANE_WORLD`):** A world lacking hidden 2nd-order relational structure must settle into **earned quiet** without manufacturing spurious higher-order abstractions.
4. **Same-input / different-history causal test:** After silence, presenting the *same* new observation to two forked individuals (with vs. without endogenous relational synthesis / metric adaptation) must yield a measurable, beneficial difference in recognition, prediction, or retrieval.
5. **Non-circularity invariant:** `is_observed = false` for all synthesized relations; `m_hist`, `W_fwd`, and `W_rev` remain strictly unmodified by endogenous synthesis.

## Nearest Published Antecedents
- Kauffman (2000), *Investigations* — the adjacent possible (new combinations expand future reachable combinations).
- Hofstadter & Mitchell (1994), *Copycat/Metacat* — subcognitive slippage, dynamic temperature, and dual-scale conceptual structures.
- Plate (1995) / Kanerva (2009) — Vector Symbolic Architectures (HRR / binding & unbinding for relational composition).
- Oudeyer & Kaplan (2007) — intrinsic learning-progress regulation distinguishing opportunity from exhaustion.

## Verified Evidence (Waves 18–20, `2026-12-26`, Both `x299` GPUs)

### 1. `I64A` — Generative Relational Synthesis (`wave18a_adjacent_possible_i64a.json`, `wave19a_adjacent_possible_v2.json`, `RTX 3080 Ti`, `n=16` seeds)
- **Structured cross-domain analogy-of-change world (Wave 19A):**
  - `I63_STATIC_PAIRWISE`: `Gen1=0.0`, `Gen2=0.0`, `Recall=0.000`, `TransGain=+0.000`, `TailQ=12.0`.
  - `I64A_GEN_REL_SHAM` (random vectors): `Gen1=26.8`, `Gen2=0.0`, `Recall=0.000`, `TransGain=+0.000`.
  - **`I64A_GEN_REL_ADJ`:** **`Gen1=21.7`**, **`Gen2=25.9`** (`TrueTr=10.9`, `ValCon=3.7`, `False=11.3`, `PrecAny=0.565`), **`Recall=0.906`**, **`TransGain=+0.237`** (unseen domain!), **`ObsLeaks=0`**, `TailQ=7.3`.
  - **Mundane quiet control (no hidden transforms):** `spurious_gen2 = 0.00` (`16/16` seeds), `tail_quiet = 10.0/12`.
- **Real `StoryWorld C06` decoded Gen-2 analogies (zero keywords, zero LLM, Wave 18A Part 3):**
  - **`[#3]` (`delta_cos = 0.562` vs `raw_g0 = 0.166`, lift `+0.396`):** cross-story link between *Alderbrook* `(4→10)` (*Hannah placed silver pocket compass on windowsill → returned to windowsill*) and *Pinehollow* `(81→86)` (*David placed ivory tuning fork on velvet tray → reached for velvet tray*).
  - **`[#5]` (`delta_cos = 0.377` vs `raw_g0 = -0.005`, lift `+0.383`):** `(48→50)` (*jingle under skiff → Pip/compass found*) ↔ `(64→65)` (*greenhouse crash → Mittens identified, not Pip*).

### 2. `I64B` — Simmballs-Inspired Multi-Scale Reciprocal Modulation & Local Metric Plasticity (`wave18b`, `wave19b`, `wave20b`, `RTX 5060 Ti`, `n=16` seeds)
In a 64D world where only an 8D subspace carries the true causal relation (drowned by 56D nuisance noise):
- **Wave 18B diagnosis:** `LOCAL_METRIC_NO_MACRO` hit `SubspaceSNR=1.73×`, `ProbeAcc=0.688` (`+0.104` vs `STATIC -0.238`), while `SIMMBALLS_FULL` prematurely cooled (`1.03×`).
- **Wave 20B (`SIMMBALLS_V3`, decoupled metric consolidation on verified bridges + adaptive precision gate + earned quiet):**
  - `STATIC_METRIC_I63`: `SNR=1.00×`, `ProbeAcc=0.000`, `Margin=-0.253`, `FalseBr=13.2`, `QuietEnd=0.000`.
  - `SHAM_METRIC`: `SNR=0.94×`, `ProbeAcc=0.000`, `Margin=-0.279`, `QuietEnd=0.000`.
  - `LOCAL_METRIC_UNREG`: `SNR=2.17×`, `ProbeAcc=0.500`, `Margin=+0.181`, `FalseBr=107.6` (`Prec=0.538`), `QuietEnd=0.000`.
  - **`SIMMBALLS_V3`:** **`SNR=1.94×`**, **`ProbeAcc=0.438` (`Margin=+0.155`, `+0.408` swing vs `I63`!)**, **`FalseBr=34.5` (`3.1×` lower than unreg, `Prec=0.780`)**, **`QuietEnd=0.851`**; mundane control: `spurious_bridges=1.19`, **`quiet_end=1.000`**.
