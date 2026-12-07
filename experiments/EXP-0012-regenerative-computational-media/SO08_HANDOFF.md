# EXP-0012 SO-08 Successor Handoff — Retained Substrates, Architectural Principles & Next Research Opportunities

- **Prepared From:** EXP-0012 SO-07 (`experiment/exp-0012-so07-integrated-continuum`, base `main` `6591541472bd5110da6a97c9283ba452f7cc7c98`, [SO07_REPORT.md](SO07_REPORT.md))
- **Purpose:** Technical and scientific handoff for SO-08. **Not a mandatory work-package list** — preserve multiple promising substrates and choose directions based on PI/owner review.

---

## 1. Retained Research Portfolio (Preserve All Four — No Forced Winner)

1. **`CONTINUUM-1 v2` (`src/so07_continuum1_v2.cpp`, `8k` CPU):**
   - **Proven (`107001..107008`, `12/14` PASS):** Ungated continuous runtime (zero `allow_speak`, `is_idle_window`, `hazard_learned`, `best_c<2`; `Pool_G` always ticking), unmasked `2hop` preserved (`100.6%` of same-history `NO_IDLE`), `INTACT` (`0.31/0.38`) > `FREEZE_PLAST_SILENT` (`0.18/0.25`) on new silent expression, exact checked checkpoint/resume (`max_abs_diff=0.0`), `83.8%` PE-reconsolidation interference reduction, AND drives `L22` frozen `Qwen3-0.6B` latent expression (`LE-2` `8/8` PASS, **`63.1%` counterfactual swap**).
   - **Open Gaps:** `ROUTINE_QUIET=0.75 (6/8)`, `SHUFFLED_HIST` beat `INTACT` on `n=8`, `s2_rev_cutb=-0.0478`, hard k-WTA (`640/8192`) blocks multiplicative context modulation.
2. **`CONTINUUM-ALT v2` (`src/so07_continuum_alt_v2.cpp`, `4k` Non-Topographic CPU):**
   - **Proven (`107001..107008`):** Continuous CLIP **S2 PASS** (`F1=0.5929` with zero trace resets, beating `NO_IDLE 0.4489`, `FREEZE_PLAST_SILENT 0.4343`, `ELAPSED 0.3611`, `SHAM 0.3622`, `SHUFFLED/FREEZE_ALL 0.0000`).
   - **Open Gaps:** S1 `NoisyTV` foil leakage (`cutB=+0.0031`), S3 shadowed `cB2 (0.0000)`, S4 TD-SR honest sealed null (`0.3648 < RANDOM 0.4252`), hard k-WTA (`256/4096`) blocks multiplicative context modulation.
3. **`ModContext-Oja` (`src/so07_multidim_mod_oja.cpp`, `4k` Soft-Divisive CPU):**
   - **Proven (`107101..107108`, `7/8` PASS):** Unsupervised Sanger-Oja `P_ctx` + `m(t) ∈ R^6` + soft divisive normalization achieves **`CONTEXT_TRANSPLANT = +0.4948`** at **matched aggregate activity (`diff = 0.00009`)**, protects untouched `s2_a2c2 = 0.4038` (`2.2×` scalar), flips `s2_rev_cutb` positive (`+0.0026`, ONLY positive arm), and recovers from saturation/dormancy while preserving rest (`idle_sw=0`).
   - **Open Gaps:** `ctxB` (`+0.0328`) missed `+0.05` floor; not yet integrated with `L_sens` coherence filtering, `Pool_G`, or continuous CLIP/multimodal streams.
4. **`SO06_Endo2Comp` (`16k–262k` Decoupled Reference):** Retained untouched as high-water-mark decoupled associative baseline.

---

## 2. Highest-Leverage SO-08 Research Opportunities (Driven Directly by SO-07 Evidence)

1. **Soft-Divisive Continuous Architecture (`C1-v3` / `ALT-v3` + `ModContext-Oja`):**
   - SO-07's 2×2 causal ablation (`so07_mod_kwta_ablation.cpp`) proved hard global `k-WTA` cuts `ctxA` `5.8×` and `s2_a2c2` `2.1×` by zeroing sub-threshold secondary pathways. Designing a **soft-divisive / subspace-local competition** successor to `C1-v2`/`ALT-v2` is the clearest path to unifying ungated continuous dynamics, non-destructive regime-shift reconsolidation, and selective multidimensional context modulation!
2. **Bridging the `ACQ -> SILENCE` Subspace Shift for Compositional Latent Expression (`S5`):**
   - `LE-2` proved `L22` residual conditioning on 100%-frozen `Qwen3-0.6B` achieves `55.9%` exact accuracy, `63.1%` blind counterfactual swap, and `82.4%` natural silence (`no DEFER`). `LE-3` proved zero-shot silent-window composition fails due to a **true subspace shift** (not scalar amplitude). SO-08 should investigate **unsupervised subspace alignment** (e.g., making endogenous rebound traverse the same `L_assoc` attractor manifold as sensory-evoked states, or self-supervised replay consistency) so a single expression organ fluently articulates both live sensory and novel silent thoughts.
3. **High-SNR Asynchronous Multimodal 2-Hop (`S3`):**
   - `MM-1` confirmed `C1_TORUS` beats `ALT_SPARSE` (`+24.3pp`) on unaligned `Vision(A)->Audio(B)->Vision(C)`, but still trails `NO_IDLE_MATCHED` and `STATIC_CONCAT_LINEAR`. Aligning eligibility timescales across short visual pulses and multi-frame acoustic streams (and testing higher-SNR text encoders than `bge-small`) is a crisp next test.
4. **Closed Negative Leads (Do Not Repeat Without New Mechanism):**
   - Direct `Qwen3-0.6B` layer-14 hidden-state trajectory inheritance (`TRAJ-1`: `ORDERED 0.1458 <= SHUFFLED 0.1667`).
   - Fixed random `P_ctx` for context modulation (`T5-ModContext`: `transplant = -0.0090`; use unsupervised Sanger-Oja `P_ctx` instead).
   - Naive multiplicative gain on top of hard global `k-WTA` (`so07_c1_v2_mod.cpp`, `so07_alt_v2_mod.cpp`).

---

## 3. Infrastructure & Fleet Notes
- Reuse `so07_lease.py`, `so07_watchdog.py`, `so07_remote_runner.py`, and `so07_node_telemetry.py` (generalize to `SO08` namespaces, preserving `SO07` untouched).
- Keep `model.config.use_cache = False` during frozen-LLM adapter training on Gamian RTX 4050 (`~2.98 GiB` peak VRAM, fast).
- Cached models & multimodal latents live under `~/.cache/synaptic-continuum/SO06/`, `~/.cache/synaptic-continuum/SO07/`, and `~/.cache/huggingface/hub/` (strictly outside Git).
