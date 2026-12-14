# Endogenous Expressive Voice, Adaptive Regional Compute Tempo & Activation-Carried History (SO-17 Synthesis)

- **Provenance & Date:** 2026-12-13/14, EXP-0012 SO-17 (*The First Voice: Endogenous Expression and Compute-Led Adaptive Research*, Charter [Issue #80](https://github.com/olostan/SynapticContinuum/issues/80), Owner Vision `2026-12-13`, Issue #80 comment `7688607345`).
- **Status:** Scoped discovery and sealed confirmation evidence on synthetic and cached-image (`CIFAR-100`) benchmarks across M5 Pro, `lenobox`, and `x299`; **not** a claim of general open-world cognition, subjective experience, or hardware power savings. Related seeds: `I07`, `I25`, `I26`, `I45`, `I47`, `I49`, [endogenous-expressive-activation.md](endogenous-expressive-activation.md), [experiential-anchor-organ-commissioning.md](experiential-anchor-organ-commissioning.md), and `ideas/developmental-organ-use-and-expressive-self-supervision.md` (on `origin/main@f81eefe`).

---

## 1. Factorized Native Expressive Continuum ($R_{\text{comm}}$ v2, Track 1A)

### Hypothesis & Mechanism
In SO-17 Track 1A discovery (`so17_t1a_diag_summary.json`, `226001..226008`), an undifferentiated $R_{\text{comm}}$ suffered `M × C` cross-talk against a supervised `WHOLE_STATE_BILINEAR` observer (`UNS_J = 0.187` vs `0.434`) and weak no-input signal-vs-calm selectivity (`NOIN_S/NOIN_F = 1.69x` vs `2.38x`). Factorizing $R_{\text{comm}}$ (`D_COMM = 176`) into three locally normalized sub-columns with strictly within-subcolumn divisive E/I and zero speaking reward—sensory content (`S`, `80` units), motivational/affective modulation (`M`, `48` units), and slow longitudinal history (`H`, `48` units), coupled with silent-gap `W_rec_s` reverberation and durable aversive consolidation (`m_avr_slow`)—is proposed to carry compositional `(C, M, H)` packets and endogenous no-input initiative across $T = 60{,}000$ ticks without an attached linguistic organ.

### Scoped Evidence (`126001..126016`, `n=16`, `T=60,000`, M5 Pro)
- **Sealed results (`results/so17_t1a_sealed_1260xx.json`):** `NATIVE_R_COMM_V2` achieved `SPEC_I = 0.4385` (exceeding fair `FIXED_THRESHOLD_ALERT 0.281`, `YOKED 0.288`, `WHOLE_STATE_LINEAR 0.212`, `WHOLE_STATE_BILINEAR 0.198`), `NOIN_S/NOIN_F = 5.44x` (`0.1381/0.0254`), `AV_Q = 0.9961`, `MUND_Q = 0.9955`, Epoch-3 Deep-Rest Quiet `= 1.0000`, `UNS_J = 0.8315` (`UNS_H=1.0000, UNS_M=0.9018, UNS_C=0.9297`), `TW_CD = 0.1686`, causal state-transplant selectivity `54.3x` (`0.8551` vs `0.0157` sham), packet swap fidelity `0.9701`, and `16/16` `0.0e+00` separate-OS-process checkpoint parity.
- **Organ-free development -> `LATE_ATTACH`:** Developing organ-free (`0.0` detached emits) followed by attachment at `t=28,000` accommodated cleanly (`HistAlign 0.7848 -> 0.9317`, `NOIN 4.07x`), though `UNS_J = 0.6972` trailed always-attached `0.8315`.
- **Honest Caveats & Falsifiers:** `HAB_Q = 0.7608` tied `FIXED_THRESHOLD_ALERT`; oracle-supervised `WHOLE_STATE` observers still reach `UNS_J = 1.000/0.998` while failing initiation specificity and aversive silence.

---

## 2. Vocabulary-Free Experiential Anchor vs Compositional `Organ C` Linguistic Interface (Track 1B)

### Hypothesis & Mechanism
Phase-1 discovery (`so17_t1b_diag.json`) revealed that monolithic `LinearPrefixBridge` soft-prefixes suffer severe autoregressive parity bias on compositional held-out triples (`0.198`/`0.156` exact triple vs `1.000` `SIMPLE_TRANSPARENT_READOUT`, cross-organ agreement `0.083`). `Organ C` replaces direct token-manifold soft-prefix injection with a calibrated native-packet readout feeding a frozen LLM verbalizer, tested in two distinct regimes on real Track 1A packets:
1. **`Organ C-Anchor` (Vocabulary-Free):** Unsupervised $K=20$ farthest-point experiential anchors (`A0..A19`) on `Z_cal` (zero factor names or semantic labels); the frozen LLM receives only continuous `validity`, `drive`, `fit`, and top-3 anchor cosines.
2. **`Organ C-Cal` (Compositional Generalization & Capacity Scaling):** L2-regularized logistic readout on `CAL` producing continuous `validity` and ranked `(C, M, H)` probabilities with non-overlapping modifier phrases (`M0..M2`), plus `CalManifoldGate` sham filtering.

### Scoped Discovery Evidence (`so17_t1b_v3_diag.json`, `226181..226184`, `n=4`, `x299`)
- **`Organ C-Anchor` Cross-Family Invariance:** Both `Qwen/Qwen3-4B` (`cuda:0`) and `HuggingFaceTB/SmolLM2-1.7B-Instruct` (`cuda:1`) achieved `active_anchor_grounding_acc = 1.0000`, `twin_anchor_divergence_rate = 0.8182`, `HELDOUT_TWIN = 0.8786`, raw `SILENT_CONTROL` abstention `0.8594`, and cross-family **`primary_anchor_kappa = 1.0000`** (`overall_abstention_agreement = 0.9771` raw / `1.0000` gated).
- **`Organ C-Cal` Capacity Scaling:** `Qwen3-4B` reached `HELDOUT_TWIN = 0.9357`, `HELDOUT_UNSEEN = 0.7458` (matching `SIMPLE_TRANSPARENT_READOUT` ceiling), whereas `SmolLM2-1.7B` dropped to `0.2857` / `0.0169` (`cross_organ full_triple_agreement = 0.1458`).
- **Sealed Confirmation (`results/so17_t1b_sealed_1261xx.json`, `126101..126116`, `n=16`, `x299` evacuated & synced):**
  - **`Organ C-Cal` Capacity Scaling:** `Qwen3-4B` achieved `HELDOUT_TWIN = 0.9246`, `HELDOUT_UNSEEN = 0.5135` (vs `SmolLM2-1.7B` `0.2716` / `0.0903`).
  - **`Organ C-Anchor` Cross-Family Invariance:** Cross-family **`primary_anchor_kappa = 0.9864`** (`primary_anchor_agreement = 0.9871`, `overall_abstention_agreement = 0.9726`), with `active_anchor_grounding_acc = 0.9862` (`Qwen3-4B`) / `0.9902` (`SmolLM2-1.7B`) and raw `SILENT_CONTROL` abstention `0.8555` / `0.9258` (while `twin_anchor_divergence_rate = 0.3469` missed the prospective `0.70` target).
  - **First Voice Chronicle:** `results/so17_first_voice_chronicle.jsonl` (`48` uncherry-picked longitudinal events) synced and SHA-256 verified (`901d0fd4...`).

---

## 3. Adaptive Regional Compute Tempo & Symmetric Provenance Replay (Owner Vector D, Track 2B & 2B-v2)

### Hypothesis & Mechanism
In an 8-region predictive-coding hierarchy (`R0..R3` sensory, `R4` `W_obs`, `R5` 2-hop `W_imag2`, `R6` 3-hop `W_imag3`, `R7` `W_meta`), coupling each region's update clock $\omega_r$ to local prediction error and inter-regional discrepancy (`s3_age==0` transition settling, zero world/phase oracle flags) with bug-fixed `1:1` symmetric provenance replay is hypothesized to save compute during calm periods, elevate associative duty during $I_{\text{ext}}=0$ incubation, and outperform FLOP-matched uniform clocks.

### Scoped Evidence & Honest Falsification (`126201..126216`, `n=16`, `T=120k`, `lenobox`; `226281..226288`)
- **Pass vs Uniform/Async/Echo (`results/so17_t2b_sealed_1262xx.json`):** `ADAPTIVE_TEMPO_SYMMETRIC` beat `FLOP_MATCHED_UNIFORM_CLOCK` (`PredAcc 0.9959` vs `0.0582`), `RANDOM_SPARSE` (`0.7078`), `UNCOORDINATED_ASYNC_GUARDED/UNGUARDED` (`0.168`/`0.304`), and `FIXED_FAST` (`3.00x` `Acc/GF`, `66.6%` FLOP reduction; note: FLOP/wall savings are **not** claimed as measured hardware energy/wattage savings), while `NO_PROVENANCE_ECHO_ADAPTIVE` collapsed (`2H/3H = 0.016/0.031` vs `0.688/0.469`). Absolute `R5..R7` associative duty rose genuinely during $I_{\text{ext}}=0$ (`0.2240 -> 0.3039`, `+35.7%`, `4.10x` mundane `0.0741`).
- **Two Concrete Falsifications & Fixes:**
  1. **`STATELESS_INPUT_CHANGE` Beat Stateful $\omega_r$ on Discrete Jumps:** A simple local norm-jump detector (`||u_t - u_{t-1}|| > 0.35`) with a 3-tick settle burst (`STATELESS_INPUT_CHANGE_B3`) matched or beat `ADAPTIVE_TEMPO_SYMMETRIC` in `PredAcc/GF` on both fixed-dwell (`1262xx`: `272.5 GF` vs `348.9 GF`, `2H/3H 0.938/0.922`) and Track 2B-v2 variable-dwell/continuous-drift streams (`226281..226288`, `so17_t2b_v2_vardrift_diag.json`: `Acc/GF = 0.1422` vs `0.0745`, `2H/3H = 0.969/0.875` vs `0.844/0.719`). Stateful $\omega_r$ clocks are **not** justified over stateless burst detectors when transitions occur via piecewise `||Δu|| > 0.35` jumps; only sub-threshold slow continuous ramps remain an open test regime.
  2. **Longitudinal FIFO Eviction in `endo_buf`:** In `T=120k`, `CAP=32` FIFO eviction eroded `2H/3H` to `0.688/0.469`; switching to salience- and diversity-retained `endo_buf` in Track 2B-v2 restored `2H/3H` to `0.844/0.719` (`FM=0.000`).

---

## 4. Negative Mechanistic Discoveries (Tracks 2A & 3)

1. **Track 2A — Random-Kitchen-Sinks Upper-Layer Mixer Falsifies Prompt-Free `q_rel` (`so17_t2a_smoke.json`, `226301..226304`):**
   - Fixing SO-16 `W2B`/`W5A` confounds with random-pair sampling, strictly non-unary relations (`R1_LIVING_XNOR`, `R2_SAME_SUPERCLASS`, `R3_ASYM_ANIMAL_XNOR_MANMADE`), and a prompt-free `"Q X Y R"` carrier steered by `q_rel` in `Qwen/Qwen3-0.6B`, permuting upper layers (`scrambled_upper`) acted as a Random-Kitchen-Sinks nonlinear feature mixer and **beat** `promptfree_qrel` on `R1` (`0.6721` vs `0.6256`) and `R3` (`0.7112` vs `0.6992`), while `static_cos` dominated `R2` (`0.7733` vs `0.5936`).
2. **Track 3 — Cold-Start Multirate Re-Afference Manifold Collapse (`so17_t3_multirate_diag.json`, `227001..227004`, `Qwen3-4B`):**
   - Testing `developmental-organ-use-and-expressive-self-supervision.md` from a cold start via dense mid-layer `h_mid` alignment against standalone text embeddings `r_text` (7/8 forward steps, 1/8 sparse decode) **collapsed** autoregressive held-out factor accuracy `0.3889 -> 0.0278` (`'( ( ( ( ( ( ( ('` degeneration; `CYCLE_ONLY_NO_GROUNDING` collapsed to `0.0509`), because pulling `h_mid` toward standalone text embeddings pushes the `30,720`-D soft prefix off the frozen instruction-following manifold. Future SO-18 developmental organ-use must initialize from an anchor-commissioned interface and align in calibrated readout space rather than raw soft-prefix `h_mid`.

---

## 5. Activation-Carried Propagation Histories (`PACKET_CARRIED`, Track 4)

### Hypothesis & Mechanism
Addressing Issue #80 comment `7688607345` (every SO-11..SO-17 substrate previously stored history solely in node-local EMAs/buffers), `PACKET_CARRIED` (`D_node=64, D_pkt=32`) transforms an in-flight activation packet along multi-region propagation paths ($U_i \to X \to Y$, variable dwell $\Delta t \in [1..8]$) via small-angle orthogonal skew-exponential operators $W_{pp} = \exp(\text{skew})$ so the moving activation itself preserves relational trajectory provenance across an overlapping bottleneck hub $X$.

### Scoped Sealed Evidence (`results/so17_t4_sealed_1271xx.json`, `127101..127116`, `n=16`, M5 Pro)
- **4/4 Prospective Passes (`H-T4.1..H-T4.4`) with zero path-ID/oracle leakage:**
  - `MultiP1HO = 0.6872` vs Critic-isomorphic `NODE_LOCAL_MATCHED 0.1547` (`+53.25 pp`), `FIXED_LAG_TAP_K10 0.2391` (`+44.81 pp`), `PACKET_SHUFFLED_HISTORY 0.0916` (`+59.56 pp`), and `PACKET_DT_ONLY 0.1500`.
  - `MultiP2HO = 0.6972`, `SingleHO = 0.8038` (`+26.00 pp` over `NODE_LOCAL_MATCHED 0.5437`), `Consol_Multi = 0.7378` (`+58.75 pp`).
  - **Causal `p_in` Transplant at Hub $X$ (identical $h_X, x_X$):** `TrFlipB = 0.9763` vs L2-matched orthogonal sham `0.2165` (`4.60x` selectivity; cosine margin `+0.5916` vs `-0.0298`).
  - **In-Flight Parity:** `0.00e+00` separate-OS-process checkpoint parity while two packets concurrently dwell inside Hub $X$ (`ep=2101, t=6`).
- **Open Horizon (SO-18):** Selective packet merging beyond 2-packet FIFO hub capacity, integration into $T=120\text{k}$ adaptive-clock continua, and layer-specific frozen-LLM `K/V`-slot conditioning remain unimplemented and open.
