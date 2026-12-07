# EXP-0012 SO-07 Successor Handoff — Retained Candidates, Infrastructure & Optional Research Seeds

- **Prepared From:** Accepted EXP-0012 SO-06 closeout (`experiment/exp-0012-so06-autonomous-continuum`, PR `#57`; PI Final Extension Review [`#7489847908`](https://github.com/olostan/SynapticContinuum/pull/57#issuecomment-7489847908))
- **Purpose:** Clean technical and scientific handoff for a fresh autonomous SO-07 session. **This document is NOT an SO-07 charter and does NOT turn any research seed or candidate into a mandatory implementation assignment.** SO-07 will begin under a separate autonomous scientific charter after PR `#57` merge and owner discussion.
- **Guiding Strategic Principle (from PI Final Review `#7489847908`):**
  - **Do NOT make scale-up (`65k -> 262k+`) the next mandatory gate.** Prioritize **useful, genuinely continuous, small-to-medium persistent systems (`4k–16k`)** that combine perception, non-destructive memory, endogenous internal activity, lifelong revision, and causally grounded expression — without forcing a premature winner among substrates.
  - **Preserve all frozen SO-01..SO-06 specifications, implementations, and raw evidence untouched.**

---

## 1. Retained Research Candidates (Preserve All Three — No Forced Winner)

### Candidate 1: `CONTINUUM-1` (Preferred `8k–16k` Integration Substrate)
- **Architectural Properties:**
  - Two-lamina 2D torus (`L_sens` coherence filter + `L_assoc` plastic associative lamina + embedded `Pool_G` initiative during acquisition + prototype `Speak/Express` readout).
  - Removes the legacy host `enable_endo` switch for associative rebound dynamics via state-dependent `calm_gate * exp(-28 * global_sens)` and `w_cons_leak = 0`, with no fast-state reset between intact acquisition and silence.
- **Demonstrated Capabilities (Sealed `W3-A/B/C` on `106201..106208` + Discovery `W3-E/F/G` on `6001..6004`):**
  - **`W3-A` (`8k` CPU, `n=8` sealed, `PARTIAL`):** Preserves `1hop=0.5614` (`101.9%` of `NO_IDLE_LITERAL`) and `C2T=0.6892` (`101.6%`), synthesizes `cutB=+0.0497` (`7/8>0`, `3.1×` `NO_IDLE_LITERAL 0.0160`, `3.4×` `ELAPSED_PASSIVE/SHAM_IDLE/FREEZE_PLAST_SILENT`), paired `INTACT` lesion drops `0.0497 -> 0.0296` (`40.4%`; `WEIGHT_TRANSPLANT 0.1190 -> 0.0286`, `76.0%`), and within the host-enabled silent readout window achieves `sil_rec=0.75 (6/8)`, macro `sil_prec=0.464`, `ROUTINE_QUIET=1.00` vs `0/8` across all 5 negative/causal controls.
  - **`W3-B` (`16k` CUDA, `n=8`) & `W3-C` (`65k` CUDA, `n=4`):** Certified short-horizon CUDA parity (`3.725e-09` 1-step, `1.192e-07` 5-step; `compute-sanitizer` `0 errors`); preserve `1hop` (`114.8–135.6%`), `C2T` (`112.0–118.2%`), `ROUTINE_QUIET=1.00`, and `0.00` on all 5 negative controls.
  - **`W3-E` (Discovery `6001..6004`):** Mid-silence (`t=600`) checkpoint/resume achieves exact equality (`max_abs_diff = 0.00e+00`) on tested arrays (`pa_a, pa_h, pa_efast, pa_rec_w`) and metrics.
- **Explicit Limitations & Host Scaffold Boundaries:**
  - **Host scaffold:** `step()` requires host-passed `allow_speak && is_idle_window` (false during acquisition, true during silence); `pg.step()` runs only in the acquisition loop; world phases are scheduled at `T_P1` with fixed 24-tick streams; `hazard_learned` is set from true role ID; prototype readout uses predefined A/C roles and rejects routine C3 by construction; diagnostic probes intentionally reset fast state.
  - **Ordinary unmasked `2hop` still degrades** (`8k`: `0.2098` vs `0.3487`; `16k`: `0.3044` vs `0.4429`; `65k`: `0.2205` vs `0.4764`) — preservation holds for `1hop`/`C2T` only.
  - **Silent realization does not prove new silent learning:** `FREEZE_PLAST_SILENT` matches/exceeds `INTACT` silent hit rate at `8k` (`0.875 > 0.75`) and `16k` (`0.75 == 0.75`, prec `0.543 > 0.454`).
  - **Proactive interference (`W3-G`):** `w_cons_leak=0` saturates `cons_headroom -> 0` on regime shift (`s2_rev_cutb = -0.0985`, improved `45%` to `-0.0545` by sensory PE-reconsolidation, still negative).
  - **Modality sensitivity:** `bge-small` text ZCA (`within_cos=0.133` vs `CLIP 0.733`) yielded negative `cutB=-0.0092` in discovery.
  - **Scale weakening:** Silent synthesis weakens from `8k` (`cutB=+0.0497`) to `65k` (`+0.0146`, `sil_rec=0.50`); `W3-B`/`W3-C` JSONs omit classical baselines.
- **Unresolved Hypotheses:**
  1. Can `CONTINUUM-1` ungate `allow_speak` and `Pool_G` continuously across mixed sensory/silent streams (eliminating host phase flags and `hazard_learned` role tagging)?
  2. Can unmasked `2hop` degradation be eliminated alongside `1hop`/`C2T` preservation, and can `INTACT` beat `FREEZE_PLAST_SILENT` on *newly* synthesized silent expression?
  3. Can sparse semantic/predictive geometry or recurrence-suppression modulation reduce repeated false emissions and overcome `65k` dilution?
- **Relevant Source Paths:**
  - `experiments/EXP-0012-regenerative-computational-media/src/so06_continuum1.cpp` (frozen `W3-A`)
  - `experiments/EXP-0012-regenerative-computational-media/src/so06_cuda_continuum1.cu` (frozen `W3-B`/`W3-C`)
  - `experiments/EXP-0012-regenerative-computational-media/src/so06_continuum1_persist.cpp` (`W3-E` discovery)
  - `experiments/EXP-0012-regenerative-computational-media/src/so06_continuum1_qwen_bridge.py` (`W3-F` discovery)
  - `experiments/EXP-0012-regenerative-computational-media/src/so06_continuum1_lifelong.cpp` (`W3-G` discovery)

---

### Candidate 2: `CONTINUUM-ALT` (`4k` Non-Topographic Sparse Challenger)
- **Architectural Properties:**
  - Non-topographic sparse predictive-attractor (`N=4,096`, ZERO 2D torus, ZERO host `enable_endo`).
  - Introduced the `BC -> AB` ordering with `72`-step ITI that exposed the earlier `A->B->[12-step]->A->B` wrap-around reverse-transition confound, and introduced local sensory prediction-error mismatch reconsolidation (`eta_rev_sens=0.45, eta_rev_sil=0.005`) in `W3-H`.
- **Demonstrated Capabilities (Sealed `W3-D` on `106201..106208` + Discovery `W3-H` on `6001..6004`):**
  - **`W3-D` Suite 1 (`BC->AB`, `n=8` sealed, `PARTIAL`):** `INTACT_ALT cutB=+0.2035` (`7/8>0`, `lesAC=+0.0155` `92.4%` drop, `WT=+0.2044`), strongly beating `SHAM_IDLE (+0.0075)`, `UNIFORM_RANDOM (-0.0458)`, `ARGMAX_NOVELTY (-0.0096)`, `FREEZE_PLAST (0.0000)`.
  - **`W3-H` (Discovery `6001..6004`):** Local sensory PE-reconsolidation preserved untouched `A2->C2` (`cB2: +0.0923 -> +0.1519`) while flipping S2 `cB1_new=+0.0890` vs `cB1_old=-0.0294` (`sil_new=0.75`) and mapped the exact stability-plasticity boundary at `eta_rev_sil=0.015`.
- **Explicit Limitations & Protocol Boundaries:**
  - **No reliable incremental silent-processing benefit yet established in `W3-D` Suite 1:** `NO_IDLE_LITERAL (+0.1609)` and `ELAPSED_PASSIVE (+0.3386`, ordinary `trans 0.3976 vs INTACT 0.1235`) still chain `A->C` online during P2.
  - **Suite 1 and Suite 2 are separate protocol scopes:** Suite 2 (`CLIP` `F1=0.4424`, `Q_Rout=0.6406`) uses explicit phases, post-hoc readout, per-example `zero_dynamic_traces`, held-out `A` cues, and fixed 24-tick window averaging — NOT unsolicited cue-free speech, and ties `SHAM_IDLE` & `FREEZE_PLAST_SILENT`.
  - **Classical baseline mismatch:** `W3-D` Suite 1 classical baselines use a separately sampled uniform port stream rather than the exact attended intact transitions.
  - **`W3-H` S1 Domain 1 gap:** `cB1_old=-0.1401` was negative in Silence 1, so `W3-H` does not yet prove revision of an already-consolidated shortcut.
- **Unresolved Hypotheses:**
  1. Can `CONTINUUM-ALT` be ported into a **single genuinely continuous acquisition→silence runtime** (like `C1`, without per-example `zero_dynamic_traces` or cued Suite 2 probes) and beat `NO_IDLE_LITERAL` & `ELAPSED_PASSIVE` cleanly?
  2. Does non-topographic sparse geometry make `CONTINUUM-ALT` naturally suited for **semantic/predictive receptive-field connection priors** (Issue `#38` `#7489323611`) without 2D-torus distance constraints?
- **Relevant Source Paths:**
  - `experiments/EXP-0012-regenerative-computational-media/src/so06_continuum_alt.cpp` (frozen `W3-D`)
  - `experiments/EXP-0012-regenerative-computational-media/src/so06_continuum_alt_lifelong.cpp` (`W3-H` discovery)

---

### Candidate 3: `SO06_Endo2Comp` + `Pool_G` v2 (Decoupled Associative Specialist & Reference Baseline)
- **Architectural Properties:**
  - Two-compartment 2D torus with dendritic coincidence (`SO06_Endo2Comp`) and decoupled `Pool_G` endogenous initiative (`SO06_EndoInit_PoolG_v2`), supporting CPU, CUDA `sm_89` (`16k–65k`), and Apple Metal 4 (`262,144` nodes, `67.1M` synapses/arm).
- **Demonstrated Capabilities (Sealed Waves 1–2):**
  - Cleanest decoupled endogenous 2-hop consolidation (`W1-A1..A3` `16k/65k` & `W2-H` `262k` Metal: `cutB=0.361–0.396`, `2.39–3.75× SHAM_IDLE`, `lesAC < 0`, `trans 87.9–94.1%`, `idle_sw=0`); 3-chain simultaneous consolidation at `65k` (`W2-A2` PASS, `W2-A1` `22/24` chains positive); decoupled `Pool_G` v2 initiative (`W2-B1/B3` PASS, `P3` #1 explored, `+41.3%` over `UniformRandom`).
- **Explicit Limitations:**
  - **Requires host `enable_endo=0` during acquisition:** Removing `enable_endo=0` collapsed `cutB` to `-0.0281` (`so06_cuda_continuum_pilot.cu`); unified `W2-G` collapsed to `cutB=-0.0794` under `NoisyTV -> Rest` warm-trace interference.
  - **Role in SO-07:** Retain as the **high-water-mark decoupled associative reference** and sanity baseline for multi-chain capacity and `262k` Metal stress tests — NOT as a unified always-on continuum without `L_sens`-style gating.
- **Relevant Source Paths:**
  - `experiments/EXP-0012-regenerative-computational-media/src/so06_cuda_thought_endo.cu` & `src/so06_metal_thought_endo.mm`
  - `experiments/EXP-0012-regenerative-computational-media/src/so06_cuda_multichain.cu`
  - `experiments/EXP-0012-regenerative-computational-media/src/so06_cuda_initiative.cu`

---

## 2. Cross-Pollination Opportunities Between Candidates

1. **`CONTINUUM-ALT` → `CONTINUUM-1`:**
   - Port `ALT`'s `BC -> AB` ordering and `>=72`-step ITI into `C1` benchmarks to eliminate wrap-around `B->A` confounds.
   - Strengthen and tune `ALT`'s **sensory-only prediction-error mismatch reconsolidation** inside `C1` (already showed `-45%` proactive-interference reduction in `W3-G`) to achieve full regime-shift revision (`s2_rev_cutb > 0`) while preserving untouched domains (`A2->C2`).
   - Test replacing `C1`'s fixed 2D-torus `L_assoc` connectivity with `ALT`-style non-topographic sparse connectivity biased by predictive/semantic geometry.
2. **`CONTINUUM-1` → `CONTINUUM-ALT`:**
   - Port `C1`'s **`L_sens` coherence filter** and **single continuous acquisition→silence loop** (with zero per-example trace resets) into `ALT` to test whether `ALT` can suppress `NoisyTV` and achieve true continuous silent expression.
3. **`SO06_Endo2Comp` → `CONTINUUM-1` / `CONTINUUM-ALT`:**
   - Investigate why `Endo2Comp` retains `87.9–94.1%` ordinary unmasked `trans` across silence whereas `C1` loses unmasked `2hop` (`0.210 vs 0.349`), and port the protective dendritic/homeostatic balance into `C1` without reintroducing `enable_endo=0`.
4. **Fair Next-Generation Baselines (All Candidates):**
   - Build a **fair graph/recurrent planning+expressing baseline** that receives the exact same attended sensory stream, can materialize inferred 2-hop edges, and has an explicit emission mechanism (fixing `C1` GTA's hardcoded `sil_rec=0` and `ALT`'s separately sampled stream).
   - Add **same-history paired silent controls** (fixing `NO_IDLE_LITERAL`'s disallowed acquisition-time Rest).

---

## 3. Infrastructure & Execution Instructions (3-Node Fleet)

All execution tooling lives under `experiments/EXP-0012-regenerative-computational-media/` and enforces **at most 1 heavy job per node** via atomic leases (`$0.00` cloud spend):

- **Cached External Encoders & Local LLM (strictly outside Git):**
  - `BAAI/bge-small-en-v1.5` & `all-MiniLM-L6-v2`: `~/.cache/synaptic-continuum/SO06/s3_cache/`
  - `openai/clip-vit-base-patch32`: `~/.cache/synaptic-continuum/SO06/s3_vision_cache/`
  - `Qwen/Qwen3-0.6B`: cached locally on M5 Pro & `gamian:~/venvs/so06_ml` (`local_files_only=True`).
- **Node Lease & Telemetry Commands:**
  ```bash
  # Check 3-node lease status (m5_heavy, gamian_cuda, lenobox_cpu)
  python3 experiments/EXP-0012-regenerative-computational-media/so06_lease.py status
  # Acquire / release lease around any >20s job
  python3 experiments/EXP-0012-regenerative-computational-media/so06_lease.py acquire --node m5_heavy --owner <worker> --label <job>
  python3 experiments/EXP-0012-regenerative-computational-media/so06_lease.py release --node m5_heavy --owner <worker> --status ok
  # Start 60s 3-node telemetry sampler (run as daemon)
  python3 experiments/EXP-0012-regenerative-computational-media/so06_node_telemetry.py --interval 60
  ```
- **Building & Running Each Candidate:**
  - **M5 Pro (`m5_heavy`, CPU & Metal 4):**
    ```bash
    cd experiments/EXP-0012-regenerative-computational-media
    clang++ -O3 -std=c++20 -fopenmp src/so06_continuum1.cpp -o build/exp0012_so06_continuum1
    ./build/exp0012_so06_continuum1 --seeds 6001..6004 --out /tmp/c1_test.json
    ```
  - **Gamian (`gamian_cuda`, RTX 4050 `sm_89`, CUDA 13.5, `Makefile.cuda` supports `CUDA_ARCH?=sm_89`):**
    ```bash
    python3 experiments/EXP-0012-regenerative-computational-media/so06_remote_runner.py \
      --worker gamian --job-name c1_16k --timeout-s 1200 \
      --cmd "make -f Makefile.cuda exp0012_so06_cuda_continuum1 && ./build/exp0012_so06_cuda_continuum1 --N 16384 --seeds 6001..6004 --out results/c1_16k.json"
    ```
    *(Always certify new/modified CUDA kernels with `compute-sanitizer --tool memcheck`, `--tool initcheck`, and CPU–GPU numerical parity before holdouts; `#55` remains open for full long-horizon behavior certification.)*
  - **Lenobox (`lenobox_cpu`, Ryzen 5 PRO 12T, `fish`-safe `bash -l -s` transport):**
    ```bash
    python3 experiments/EXP-0012-regenerative-computational-media/so06_remote_runner.py \
      --worker lenobox --job-name alt_4k --timeout-s 900 \
      --cmd "g++ -O3 -std=c++20 -fopenmp src/so06_continuum_alt.cpp -o build/exp0012_so06_continuum_alt && ./build/exp0012_so06_continuum_alt --seeds 6001..6004 --out results/alt_4k.json"
    ```
- **Programmatic Verification Discipline (Carry Forward to SO-07):**
  - Every runner must emit `per_seed` arrays, `idle_sw`, `finite_audit`, `commit_sha`, and `wall_s` for ALL arms (including classical baselines).
  - Analysis scripts must remain **fail-closed** (never silently default missing audit fields to `0`/`True`).
  - Commit prospective specs and frozen source SHAs **before** executing untouched holdout roots (SO-07 should allocate a fresh holdout root block, e.g., `107001..107008`, never reusing SO-06 roots).

---

## 4. Optional Research Seeds & Annotated Literature Collected in Issue `#38`

During SO-06, four owner-approved research seeds and an annotated literature map were recorded in **Issue `#38`**. **None of these are mandatory implementation assignments**; SO-07 should evaluate and select only the most evidence-driven mechanisms targeting concrete blockers exposed by `CONTINUUM-1` and `CONTINUUM-ALT`:

1. **[Latent Linguistic Expression & Asynchronous Multimodal Integration (`#38#issuecomment-7487181898`)](https://github.com/olostan/SynapticContinuum/issues/38#issuecomment-7487181898):**
   - Replace explicit text-prompted verbalizers (like `W3-F`) with a small learned adapter (e.g., soft-prefix / virtual tokens or gated cross-attention) conditioning a **frozen small LLM decoder directly on distributed temporal SC state** — while keeping the continuum evolving during expression and enforcing blind counterfactual state-swap, decoder-only, shuffled-state, and no-initiation controls.
   - Extend perception to **asynchronous multimodal streams** (cached vision, audio/non-speech sound, text with independent timestamps), distinguishing cross-modal fusion learned by SC from alignment already provided by frozen encoders.
2. **[Inherited Receptive Geometry & History-Sensitive Thought Diversity (`#38#issuecomment-7489323611`)](https://github.com/olostan/SynapticContinuum/issues/38#issuecomment-7489323611):**
   - *Soft connection-formation prior:* Use learned region-level receptive descriptors (not 1-word-per-neuron slots) plus predictive/temporal relevance to bias sparse candidate-edge proposals — directly relevant to `C1`'s `65k` connectivity dilution and `ALT`'s non-topographic sparse graph — always compared at matched edge budgets against random, static semantic, and shuffled geometry on held-out distant associations.
   - *History-sensitive modulation:* Add multi-timescale decaying pattern/trajectory occupancy traces combined with learning-progress signals (softly dampening unproductive repetition while preserving rehearsal, revisiting after new evidence, and rest) — directly relevant to reducing `C1`'s repeated false emissions.
3. **[Inherited Trajectory Geometry / Learning the Shape of Thought (`#38#issuecomment-7489494731`)](https://github.com/olostan/SynapticContinuum/issues/38#issuecomment-7489494731):**
   - Test whether relational/trajectory-level priors (normalized pairwise displacements/angles, lagged coactivation, branching/return motifs) extracted from same-layer local LLM hidden states on coherent synthetic sequences — or from SC's own productive trajectories — transfer useful autonomous dynamics after complete teacher withdrawal, controlled against temporally shuffled teacher trajectories (same marginal vectors) and matched random priors.
4. **[Annotated Literature Map (`#38#issuecomment-7489628504`)](https://github.com/olostan/SynapticContinuum/issues/38#issuecomment-7489628504) — Borrow Mechanisms, Not Whole Architectures:**
   - *Dynamical inheritance & recurrent computation:* Shared dynamical motifs (*Nature Neuroscience* 2024), Relational Knowledge Distillation (Park et al., CVPR 2019), Innate training (Laje & Buonomano 2013), full-FORCE (DePasquale et al. 2018), EMPJ (2020), Coconut (Hao et al., COLM 2025 + *Do Latent Tokens Think?* 2025 caveat), e-prop (Bellec et al., *Nature Communications* 2020).
   - *Semantic/predictive geometry, memory & curiosity:* Successor Representation (Dayan 1993; Stachenfeld et al. 2017; synaptic SR learning rules 2023), hippocampal replay inhibition-of-return (*eLife* 2023), utility-prioritized replay (Mattar & Daw 2018), learning-progress curiosity (Oudeyer et al. 2016, 2021).
   - *Multimodal perception & frozen linguistic expression:* ImageBind (CVPR 2023), ClipCap (Mokady et al. 2021), Prefix-Tuning (Li & Liang, ACL 2021), Flamingo (Alayrac et al. 2022).
