# EXP-0012 SO-08 Successor Handoff — Retained Substrates, Epoch 3 Insights & Next Research Opportunities

- **Prepared From:** EXP-0012 SO-07 (Epochs 1–3, PR `#59`, [SO07_REPORT.md](SO07_REPORT.md), [SO07_PI_RECONCILIATION.md](SO07_PI_RECONCILIATION.md))
- **Purpose:** Technical and scientific handoff for SO-08. **Not a mandatory work-package list** — preserve multiple promising substrates and choose directions with PI & owner.

---

## 1. Retained Research Portfolio (Preserve All Four — No Forced Winner)

1. **`CONTINUUM-1 v2` (`src/so07_continuum1_v2.cpp`, `8k` CPU):** Best integrated 2-hop consolidation (`cutB=+0.2042`, unmasked `2hop=100.6%` of `NO_IDLE`), ungated endogenous readout (`allow_speak`/`is_idle_window`/`hazard_learned`/`best_c<2` removed), exact checked checkpoint/resume, and strong `L22` frozen `Qwen3-0.6B` acquisition expression (`ACQ=0.5591`, donor-target swap `0.6312`, `QUIET=0.8240`).
2. **`CONTINUUM-ALT v2` (`src/so07_continuum_alt_v2.cpp`, `4k` Non-Topographic CPU):** Strong continuous CLIP realization without per-example trace resets (`F1=0.5929`); fixed-label `FACTORED_LINEAR` reaches `0.4062` (`107301..107308`).
3. **`ModContext-Oja` / `E3-CompMod` (`src/so07_e3_comp_mod.cpp`, `4k` Paired-Fork Reference):** Proven natural (unrescaled) `CONTEXT_TRANSPLANT = +0.3750` (`6/8` both signs correct) vs matched `+0.4061` (`6/8`), `4–5×` `P_ctx × receptor` synergy, and matched-activity competition hierarchy `SOFT_DIVISIVE > LEAKY_SOFT_KWTA > HARD_GLOBAL_KWTA`.
4. **`SO06_Endo2Comp` (`16k–262k` Decoupled Reference):** Retained untouched as high-water-mark decoupled associative baseline.

---

## 2. Highest-Leverage SO-08 Architectural Opportunities (Directly From Epoch 3 Evidence)

1. **`LEAKY_SOFT_KWTA` (`0.15×` leak) + Timescale-Separated `m(t)` Continuum:**
   - `E3-CompMod` (`107301..107308`) proved `LEAKY_SOFT_KWTA` preserves sparsity while beating `HARD_GLOBAL_KWTA` on every metric (`ctxA 0.220 vs 0.098`, `s2_a2c2 0.315 vs 0.264`, `transplant 0.332 vs 0.266`), while `E3-ModContinuum` proved naive `64×64` micro-column divisive normalization washes out slow `m(t)` under rapid `Pool_G` CLIP-ZCA switching. Combining **`LEAKY_SOFT_KWTA`** with a **slow sensory-filtered context lamina** (shielding `m(t)` from fast `Pool_G` switching) is the clearest path to uniting `C1-v2`'s 2-hop consolidation with `ModContext-Oja`'s selective context modulation!
2. **Closing the `ACQ -> SILENT` Representational Gap for Endogenous Thought Articulation (`S5`):**
   - `E3-SilentExpress` (`107301..107308`) proved silent `(pre, con)` IS linearly decodable within the silent regime (`C1-v2 0.4468`, `ModContinuum 0.4082`, `107307 0.5625`), yet even linear `acq -> sil` zero-shot transfer is `0.0000`! SO-08 should investigate **self-consistent attractor alignment** (making endogenous silent rebound traverse the same `L_assoc` attractor manifold as sensory-evoked states, e.g. via predictive-coding top-down feedback `L_assoc -> L_sens`) and **contrastive/CORAL latent bridges** tested prospectively on balanced disjoint relation families.
3. **True Autonomous Silence Entry/Exit & Concurrent Decoding:**
   - Wire `Pool_G`'s endogenous choice to actually control sensory engagement vs silence (removing `C1-v2`'s ignored `Pool_G` silent-loop choice), and couple live asynchronous continuum stepping directly to real `Qwen3-0.6B` generation tokens.
4. **Closed Negative Leads (Do Not Repeat Without New Mechanism):**
   - `TRAJ-1` layer-14 hidden-state trajectory inheritance (`0.1458 <= 0.1667`), fixed random `P_ctx` (`-0.0090`), naive multiplicative gain atop hard global `k-WTA`, and unshielded `64×64` micro-column `m(t)` under rapid `Pool_G` CLIP switching.
