# SO-09 Handoff — Common-World Sensory Composition, Untouched Retention, Event-Driven Live Speech & Real-Substrate Education

- **From:** EXP-0012 SO-08 (`experiment/exp-0012-so08-grow-the-rules`, PR `#61`, Epochs 1–5)
- **Frozen Evidence Preserved:** E1–E3 (`ac66a397`, `108001..108008`, 52 files) · E4 (`e67ef356`, `108101..108108`, 28 files) · E5 (`612a9b74`, `108201..108208`, 7 strict per-root audited files)
- **Living Seed Commons & Dataset Provenance:** [ideas/README.md](../../ideas/README.md) · [SO08_AGENDA_E4.md](SO08_AGENDA_E4.md) · [configs/datasets/README.md](configs/datasets/README.md)

---

## 1. What SO-08 Verified (And What Remains Open)

1. **Verified Across E1–E5:**
   - **E1–E3 Structured-Ensemble Lab (`ac66a397`):** 7 rule lineages converged on 4 regulatory laws; bit-exact selected-state CPU resume (`0.0` diff); `0` CUDA sanitizer errors; `64×` zero-shot cross-scale `compute_cont_f1` transfer (`N=256 -> 16k`, `0.6126`); `4/4` forked SPSA-PBT wins (`+1.027`).
   - **E4 Within-`FluidField` Ablations (`e67ef356`, `N=512` & `N=1024`, pooled means):** Evolved `SO08_FluidField` achieved positive post-shift target discrimination (`+0.2433` at `N=512`, `+0.1913` at `N=1024`, vs native default `-0.0385 / -0.0274`) and outperformed fixed-`theta` structural ablations (`GLOBAL_MOD_D +0.0455`, `GLOBAL_MOD_MATCHED +0.1488`, `NO_FEEDBACK_M +0.0355`, `HARD_PARTITION +0.0416`, `FIXED_PROTO +0.0296`, `NO_PROTO +0.1242`).
   - **E5 Common Serialized CLIP World (`612a9b74`, `108201..108208`, `clip_bin_sha256=b1c69e94...`, `used_clip=true`, `max_w1_w2_cos <= 0.061`):**
     - `SO08_FluidField` achieved **`7/8` (`0.875`) genuine paired pre/post preference reversal** (`pre=+0.0511 -> post=+0.2546`, `no_shift=+0.2734`) and **`6/8` (`0.750`) W2 withdrawal paired reversal** (`+0.0425 -> +0.1790`), beating `READOUT_ONLY_ABLATION` (which freezes `W`, `R`, and `U` jointly: `0.125`, `post=-0.0310`), native default (`0.125`), and `SO08_HeteroRecurrent` (`0.000`, mapped knobs) on identical serialized inputs.
     - `no_proto` degraded reversal (`0.875 -> 0.625`) and increased untouched `A2->C2` interference (`-0.1305` vs intact `+0.0088`), while `RECENCY_PROTOTYPE_ONLY` destroyed untouched `A2->C2` (`-1.1615`).
   - **E5 Accurate Live Async Measurement (`108201..108204 -> 108205..108208`, `ckpt_sha256=556af850...`, using frozen E4 `live_server` world constructor rather than E5 `common_world.json`):** Exact before/after `model.generate()` ticks **`mean_ticks_during_gen = 4.20`** (`queue_delay = 0.75`, `bg_tick_errors = 0`); `GATED_LIVE_ASYNC` & `FORCED_READOUT` reached `alert_exact = 0.375` (`b1_flip = 0.75`) vs `DECODER_ONLY / SHUFFLED_STATE (0.000)`.

2. **Open Gaps Inherited by SO-09 (Zero Spin):**
   - **G2/G3 Sensory Composition & Untouched Retention:** On the E5 common world, `COMPOSING_GRAPH_MEMORY` (`1.000`, `2hop=+0.449`, `ctx=+0.381`, `a2c2_post=+0.430`) and `ADAPTIVE_LINEAR_W2` (`1.000`, `w2_paired=1.000`) beat `SO08_FluidField` in magnitude; `SO08_FluidField` `disc_2hop (-0.158)`, `disc_ctx_min (-0.129)`, and `untouched_a2c2_pre (-0.036)` remain negative, and E4 silent-window replay benefit was null.
   - **G5 Live Asynchronous Expression:** Removing `"Rest"` suppression caused `25%` quiet false alarms (`4/16`), `FACTORED_LINEAR (0.438, quiet=1.000)` still beat L22 Qwen (`0.375, quiet=0.750`), `same_cue_b1_exact_c1_to_c1new = 0.0` & `same_cue_x_ctxA_vs_ctxB = 0.0`, and firing is still scheduled probe readout rather than unsolicited event-driven speech.
   - **G4 Real-Substrate Adaptive Education (`I06`):** Still deferred from E4/E5; surrogate TSCL vs shuffled was null in E1–E3.
   - **G1/I04 Traceability & Engineering:** `SO08_FluidField` needs bit-exact disk checkpoint/resume, `used_clip` echoed directly by C++ `live_server`, and per-root serialization baked into all C++ evaluation modes by default.

---

## 2. Living Seed Commons Disposition (`I01..I13`)

- **Priority Candidates for SO-09:** `I01` (regional modulation for dual-context bifurcation), `I02` (overlapping regions + genuine split/merge for 2-hop composition), `I03` (drifting radial prototypes + orthogonalized untouched retention), `I04` (full per-root traceability, disk resume & causal silent trajectories), `I05` (co-evolving local rule *functions* + common-world W2 withdrawal vs matched online baselines), `I07` (calibrated state-sensitive speech gate + cue-only L22 fidelity beating `FACTORED_LINEAR`), `I08` (raw continuous & simultaneous multimodal ports).
- **Retained Alternatives / Deferred:** `I06` (real-substrate adaptive education with LLM-generated experiences & withdrawal), `I09` (independently tuned adaptive receptive rewiring), `I10` (multiscale history-sensitive diversity), `I11` (same-layer trajectory inheritance), `I12` (self-initiated exploration/play/rest), `I13` (evolving heterogeneous local plasticity programs with mutation/copying).

---

## 3. Concrete SO-09 Starting Priorities

1. **Always Evaluate on a Common Serialized Sensory World:** Require every candidate (`FluidField`, `HeteroRecurrent`, graph, adaptive linear, adaptive GRU) to run on the exact same serialized world, per-root JSON arrays, `clip_bin_sha256`, `is_finite_all`, and runtime `idle_sw_calls`.
2. **Unlock Positive Sensory `disc_2hop`, `disc_ctx_min`, and `untouched_a2c2_pre/post` in `SO08_FluidField`:** Fix why `FluidField` achieves `7/8` reversal yet loses 2-hop chaining and dual-context separation; add matched unfamiliar-benign and familiar-hazard controls for hazard gating.
3. **Close Gate G5 Honestly:** Improve state separability for `same_cue_b1_exact_c1_to_c1new` & `same_cue_x_ctxA_vs_ctxB` while holding `quiet_fa_rate == 0.0` and beating `FACTORED_LINEAR`, moving from scheduled probe readout to event-driven background gating.
4. **Fresh Root IDs for SO-09:** Discovery `19001..19099`, Untouched Sealed Holdout `109001..109008`.
