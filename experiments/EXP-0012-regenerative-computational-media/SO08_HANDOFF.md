# EXP-0012 SO-08 Successor Handoff — Retained Portfolio, Refined Conclusions & Next Hypotheses

- **Prepared From:** Accepted EXP-0012 SO-07 (Epochs 1–3, PR `#59`, [SO07_REPORT.md](SO07_REPORT.md), [SO07_PI_RECONCILIATION.md](SO07_PI_RECONCILIATION.md), PI Final Review [`#59#issuecomment-7499199378`](https://github.com/olostan/SynapticContinuum/pull/59#issuecomment-7499199378))
- **Purpose:** Technical and scientific handoff for SO-08. **Not a mandatory work-package list** — preserve competing alternatives and prioritize functional integration over premature scaling.

---

## 1. Retained Research Portfolio (Preserve All Five — No Forced Winner)

1. **`CONTINUUM-1 v2` (`src/so07_continuum1_v2.cpp`, `8k` CPU):** Best integrated 2-hop consolidation (`cutB=+0.2042`, unmasked `2hop=100.6%` of `NO_IDLE` within new test), ungated endogenous readout (`allow_speak`/`is_idle_window`/`hazard_learned`/`best_c<2` removed), checked disk checkpoint/resume (`7` arrays, count, RNG/step on 1 root), and strong `L22` acquisition expression (`ACQ=0.5591`, donor-target swap `0.6312`, `QUIET=0.8240`).
2. **`CONTINUUM-ALT v2` (`src/so07_continuum_alt_v2.cpp`, `4k` Non-Topographic CPU):** Strong continuous CLIP realization without live resets between held-out cues (`F1=0.5929`, noting `1.35`/`0.85` hazard gain scaffold); fixed-label `FACTORED_LINEAR=0.40625` (`32` hazard examples, `quiet=0.1875`).
3. **`E3-CompMod` / `ModContext-Oja` (`src/so07_e3_comp_mod.cpp`, `4k` Paired-Fork Reference):** Proven natural (unrescaled) `CONTEXT_TRANSPLANT = +0.3750` (`6/8` both signs) vs matched `+0.4061` (`6/8`), joint `P_ctx + receptor` learning advantage (`s2_a2c2=0.3519` / `0.3152` total mechanism effect), and nuanced competition trade-offs (`SOFT_DIVISIVE`, `LEAKY_SOFT_KWTA`, `HARD_GLOBAL_KWTA` with `7/8` transplant sign roots & `0.0074` dormancy recovery, `LOCAL_COLUMN_SOFTMAX` with `5/8` joint cued roots).
4. **`E3-ModContinuum` (`src/so07_e3_mod_continuum.cpp`, `4k` Experimental Branch):** Failed its initial integration configuration (`cutB=-0.0437`, `flip=-0.0004`), but provides clean scaffolding (`64×64` micro-columns, `74-d` state dumps, `fin=1`) for diagnosing why `m(t)` dynamics failed to separate contexts in a continuous sensory stream.
5. **`SO06_Endo2Comp` (`16k–262k` Decoupled Reference):** Retained untouched as high-water-mark decoupled associative baseline.

---

## 2. SO-08 Strategic Priorities (Aligned With PI Final Review `#7499199378`)

### A. Functional Integration of Selective Multidimensional Modulation Through Competing Alternatives
- **Three parallel architectural routes (do not force one prematurely):**
  1. **Evolve `E3-CompMod` upward with a real sensory port** (preserving its demonstrated `+0.375` natural transplant and `0.352` untouched-domain retention as sensory complexity is added incrementally!).
  2. **Test soft or leaky (`LEAKY_SOFT_KWTA`) competition inside `C1-v2` and `ALT-v2`** (remembering `E3-CompMod` proved hard k-WTA is NOT intrinsically incompatible with selective modulation — `7/8` transplant sign roots — so separate context *generation* vs context *retention* vs *activation/receptor routing*!).
  3. **Multi-timescale context & receptivity:** Pair slower context evolution with fast selective modulation while preserving secondary pathways; diagnose `E3-ModContinuum`'s failure by comparing `m(t)` trajectory variance, timescale separation, sensory coherence, representational geometry, local competition, and same-history `m` swaps across modality changes and novel contexts.
- **Open S2/S4 blockers to target:** Reliable consolidated regime-shift revision (`s2_rev > 0` across roots without losing untouched domains), true autonomous entry/exit of silence (`Pool_G` choice actually governing sensory engagement), and closing the gap to fair symbolic/linear baselines (`GTA`, `Recurrent-Linear`).

### B. Robust Linguistic Readout of Actual Silent Associations (`S5`)
- **Step 1 — Rigorous silent readout first:** Build a balanced episode/trajectory holdout with per-root causal diagnostics, majority-class & factored linear controls, richer temporal features / learned stable geometry, disjoint-family silent education, and strictly train-only (or explicitly labeled transductive) alignment bridges.
- **Do NOT force identical sensory and silent latent state geometry** if multiple internal representations can communicate the same semantic content through a learned interface!
- **Step 2 — Online asynchronous frozen decoding:** Once robust silent readout is established, connect live asynchronous continuum stepping directly to real frozen-LLM token generation with autonomous initiation timing and runtime finite/write audits.

### C. Operational & Scientific Discipline
- Preserve all frozen SO-01..SO-07 artifacts untouched; avoid premature scale-up (`4k–16k` working systems first); no paid cloud compute needed.
- Always pass `--commit-sha` into remote/local runners and enforce exact root-ID checks, runtime `torch.isfinite`, and complete `idle_sw` coverage across all arms.
