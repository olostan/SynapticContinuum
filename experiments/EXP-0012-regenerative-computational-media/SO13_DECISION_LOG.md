# EXP-0012 SO-13 — Scientific Decision DAG & Research Log

- **Campaign:** EXP-0012 SO-13 (Charter [#73](https://github.com/olostan/SynapticContinuum/issues/73))
- **Base `main` SHA:** `48d009c839a6fb0c0842e3c0d0ad6f651a43eb85`
- **Branch:** `experiment/exp-0012-so13-laboratory-organism`
- **Clock:** `T0 = 2026-12-13T00:49:56-08:00`. Owner extended authorization until `10:00 PST`; heavy work stopped at `~01:35 PST` (`~45m`).

## Decision DAG

1. **D0 — Fleet & Architecture Orientation (`00:49–00:55 PST`):**
   - Verified `M5 Pro` (18c, 64GB, Apple `clang++`, PyTorch 2.11 MPS, cached `Qwen3-0.6B`) and `x299` (i9-10920X 24t, 61GB, `g++ 15.2.0`, RTX 3080 Ti 12GB + RTX 3060 12GB).
   - Designed ONE continuing uninterrupted lifetime (`MicrocosmWorld`, zero host Booleans, zero cue re-presentation, zero task labels), Mongillo-style facilitation (`u_fac`), causal branching fork, comparators (`GRU_ONLINE`, `LP_EXPLORER`, `RANDOM_DRIFT`), and separate-OS-process checkpointing.
2. **D1 — Discovery v1–v6 (`219101..219108`, `00:55–01:02 PST`):**
   - Tuned `fac_rebound`, `act_thresh`, Rao-Ballard state maintenance (`0.60*a_s + 0.40*err_s`), `window_delay=10`, and leaky action integration (`0.82/0.18`).
   - Code Boundary Audit flagged sham cap mismatch and `tag_dd` double-decay; `tag_dd` fixed, while sham redirected excess perturbation to `b_s` (later identified in PI review as a causal-subspace displacement confound).
3. **D2 — Wave 1 Prospective Freeze & Sealed Run (`c73442c -> afb0ea1`, `01:03–01:06 PST`):**
   - Executed `n=16` (`119101..119116`, `T=4,000`) across M5 Pro + x299, `n=8` (`119201..119208`, `T=16,000`) on x299, `2/2` `trace_check`, and `8/8` separate-OS-process checkpoint/restore (selected digest + world counters).
   - **Self-Correction:** Own preregistered falsifier (`washout_resid < 0.05`) caught a self-sustaining `u_fac` attractor (`maxWR = 4.289`), falsifying `H-S13.4`; `H-S13.2` partial (`RSp = 0.0179 < 0.020`); `H-S13.3` confounded by unequal deep displacement (`0.755` vs `0.271`).
4. **D3 — Wave 2 Feedforward-Gated `u_fac` & Mid-Life Reversal (`833a248 -> 7a899ee`, `01:06–01:12 PST`):**
   - Preserved Wave 1 verbatim. Replaced self-loading `u_fac` with feedforward-gated `ca_in = max(0, ff - 0.05), tau_fac = 25.0`, curing washout residual (`maxWR = 0.0038..0.0081`), and added `zero_transient_states()` selected-transient reset probe (`DV` and `WO` close, e.g. `0.00899` vs `0.00891`).
   - Sealed `n=16` W2A (`119301..119316`) + `n=16` W2B (`119401..119416`, `T=8,000, shift=4,000`) + `4/4` separate-process checkpointing.
   - **Honest Negatives:** W2A `H-W2.2` falsified (`0.0077` vs `0.0251` sham); W2B `H-W2.4` failed for `SC13_FULL` (`-0.0289`) while `NO_RECIPROCAL` (`+0.0474`) and `NO_SILENT_PLAST` (`+0.0117`) were slightly positive; W2B `WHO` (`0.0096` vs `0.0018`) occurred pre-shift and trailed `NO_RECIPROCAL`/`NO_MUSHROOM`.
5. **D4 — Wave 3 Exploratory LLM Geometry & Sealed Scalar Shape Transfer (`a689320 -> d54eb26`, `01:12–01:20 PST`):**
   - Installed PyTorch CUDA + `transformers` on `x299` via `uv`; ran exploratory teacher-forced hidden-state probes (`W3A`, descriptive, completed before W3B freeze) on `Qwen3-0.6B` (M5 Pro MPS), `Qwen3-4B` (x299 RTX 3080 Ti), and `SmolLM2-1.7B-Instruct` (x299 RTX 3060).
   - Sealed W3B (`n=16`, `119501..119516`): prospectively falsified `H-W3.2` for the tested 6D global scalar summary critic.
6. **D5 — Wave 4 Exploratory RKD Extraction & Sealed Transductive Relational Transfer (`60ac927 -> 8e9e27a`, `01:20–01:25 PST`):**
   - Extracted offline text-derived pairwise cosine relational matrices (`W4A`, exploratory, all 16 descriptions mean-centered) at `L85` and `L100`.
   - Sealed W4B (`n=16`, `119601..119616`, separate externally scheduled harness, LLM withdrawn before `h_phys`): numeric `H-W4.1` floors passed (`Q4 L85 +0.0642`, `Smol L85 +0.0703` vs `Q4_SHUF +0.0230` and `SCRATCH +0.0095`), mixed depth effect (`Q4 L85` action drive `< L100`), `NO_SILPLAST` highest on Q4 (`+0.0725`), and `H-W4.2` post-positive floor met across all arms (pre-sign unlogged, so contradicted-prior reversal unverified).
7. **D6 — Early Stop Rationale & PI Review Reconciliation (`01:25–01:35 PST` + PI closeout):**
   - **Artifact count:** `18` committed JSONs (`17` run/extraction JSONs + `1` observatory trace summary `w2_trace_summary_119401.json`).
   - **Early stop (~45m despite extended 10:00 PST authorization):** Stopped by scientific judgment after completing 4 distinct waves rather than expanding scope mid-campaign. Concrete remaining branches explicitly deferred to SO-14 (not pursued here to keep SO-13 bounded and avoid unpreregistered post-hoc iterations): (a) same-subspace amplitude-matched sham controls and full-state reset/digest; (b) prospectively post-shift causal forks and uncertainty-driven resampling; (c) trained recurrent comparator (`GRU_ONLINE` with BPTT/e-prop recurrent weight updates); and (d) model-specific shuffles, lexical/graph baselines, online unseen-cue mapping, and per-root pre/post reversal sign logging in W4.
   - **PI Review Closeout (documentation-only):** Reconciled all 5 PI review points in `SO13_REPORT.md`, `SO13_DECISION_LOG.md`, `SO13_REPRODUCE.md`, `SO14_HANDOFF.md`, `ideas/activity-silent-facilitation-and-causal-branching.md`, `ideas/README.md`, and PR #74 description, preserving all frozen sources, prospective specs, and sealed JSONs untouched.
