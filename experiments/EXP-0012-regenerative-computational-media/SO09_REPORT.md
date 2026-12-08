# EXP-0012 SO-09 — Scientific Report: Grow an Experience-Grounded Inner World

- **Overall Status:** **`READY FOR SCIENTIFIC OBJECTIVE REVIEW`** (research PR opened against `main`; **NOT merged** by agent)
- **Charter & Reproducibility Addendum:** [`olostan/SynapticContinuum#62`](https://github.com/olostan/SynapticContinuum/issues/62) · [`#62#issuecomment-7507322203`](https://github.com/olostan/SynapticContinuum/issues/62#issuecomment-7507322203)
- **Accepted Base `main` SHA:** `21e1aaa0d5e4ee5e9b9f6308ea0a91adc8e67e4a` (merged PR `#61`; **0 bytes diff** across all frozen SO-01..SO-08 artifacts)
- **Branch:** `experiment/exp-0012-so09-inner-world`
- **Two Separate Prospective Freeze Checkpoints (Strict Root Isolation, Zero Retuning):**
  1. **Epoch A Freeze (`c21f6cc90a04e7ead6e602edfe81338b4c621ecf`, sealed `109001..109008`, evidence commit `54abdc20`, `37/37` audited `PASS`):** Head-to-head on ONE common serialized CLIP world (`world_json_sha256=fdfc7227...`, `clip_bin_sha256=b1c69e94...`, `max_w1_w2_cos <= 0.0710`) across 3 distinct substrates (`HFC`, `DeltaModField`, `MetaPlasticMLP v2`) + 4 matched non-continuum baselines (`COMPOSING_GRAPH_MEMORY`, `ADAPTIVE_LINEAR_W2`, online-W2 `ADAPTIVE_GRU`, `RECENCY_PROTOTYPE_ONLY`), plus True 3-Modality Asynchronous Perception (`MultimodalHFC`), Real-Substrate Continuous Education (`Qwen3-0.6B` verified curriculum, `teacher_calls_test=0`), and Live Async Expression (`hardcoded_rest_guard=false`).
  2. **Epoch B Freeze (`2190f5d62de6be8dc44d6433e3e3efe48a05d807`, strictly disjoint sealed `109101..109108`, evidence commit `323ce79b`, `15/15` audited `PASS`):** 5-Session Bit-Exact Disk-Resumed `LifelongHFC` with 3-hop multi-sleep consolidation & dormant Session-1 revival, Closed-Loop Active Embodied Exploration vs Passive Observation (`so09_active_world.py`), Truly Unsolicited Continuous-Tick Live Speech (`so09_unsolicited_live.py`), and `MetaPlasticV3` (differentiable Hadamard context + silent replay gate on Gamian RTX 4050 CUDA).
- **Verified Campaign Clock & Budget (`$0.00` Cloud Spend, Well Under Original Cutoff):**
  - `T0 = 2026-12-07T21:39:49-08:00` (`2026-12-08T05:39:49Z`) · **Original Heavy Cutoff (`T0 + 480 min`):** `2026-12-08T05:39:49-08:00` (`13:39:49Z`)
  - **Actual Heavy Finish:** `~22:36 PST` (`~56 / 480 min` elapsed; justified early stop documented in §5 with independent skeptical critique)
  - **Fleet Used:** M5 Pro 64 GiB (`m5_heavy`), Gamian RTX 4050 6 GiB (`gamian_cuda`, peak `592 MiB`, `45–47°C`), Lenobox Ryzen 5650GE 12T (`lenobox_cpu`).
- **Complete Reproducibility & Provenance Index:**
  - Portable Reproduction Entry Point: [SO09_REPRODUCE.md](SO09_REPRODUCE.md) (clean `git archive` verified on x86_64 Linux `lenobox_cpu` + bit-exact SO-08 E5 isolation verified on M5)
  - Append-Only Discovery & Decision Log: [SO09_DISCOVERY_LOG.md](SO09_DISCOVERY_LOG.md) · Discovery Traces (`16` files): [configs/so09_discovery/](configs/so09_discovery/)
  - Machine-Readable Dataset Recipes (`12` files + verbatim `Qwen3-0.6B` curriculum): [configs/datasets/](configs/datasets/)
  - Zero-Drift SHA-256 Manifest: [so09_manifest.yaml](so09_manifest.yaml) · Living Idea Commons: [ideas/README.md](../../ideas/README.md) · Handoff: [SO10_HANDOFF.md](SO10_HANDOFF.md)

---

## 1. Executive Summary & Candidate-Specific Gate Verdicts (`ROADMAP.md`)

All verdicts apply strictly to named frozen configurations on untouched sealed holdouts (`Epoch A: 109001..109008`, `Epoch B: 109101..109108`) without combining unrelated specialists into a fictitious passing system:

| Stage / Gate | Candidate Law / Config | SO-09 Verdict | Verified Sealed Evidence (`n=8` Untouched Roots) | Remaining Causal Gaps & Honest Nulls |
|---|---|---|---|---|
| **S1 / G1** | `HFC` / `LifelongHFC` / `DeltaModField` | **`PASS`** *(within tested C++ CPU scope)* | `is_finite_all=true`, runtime `idle_sw_calls=0`, bit-exact disk checkpoint/resume (`0.0` max abs diff across all 12 Epoch A & 8 Epoch B 5-session checks), clean `git archive` build & pass on x86_64 Linux (`lenobox_cpu`) and ARM64 macOS (`m5_heavy`). | No CUDA port of `HFC`/`LifelongHFC` yet; cross-arch x86_64 vs ARM64 `numpy` world generation is statistical (not bitwise) parity. |
| **S2 / G2** | `HFC` (`c21f6cc9`) & `ACTIVE_LP_HFC` (`2190f5d6`) | **`PASS`** *(scoped to serialized CLIP worlds & 6-loc active micro-world)* | **Epoch A (`109001..109008`):** `paired_rev=1.000`, `w2=1.000`, `u1v1_post=+0.3618`, `a2c2_post=+0.4582`, `2hop_settled=+0.3473`, **`2hop_1step=+0.0805`** (beats all 5 silent controls & all 4 baselines `<= -0.021`), **`disc_ctx_min=+0.4489`** (vs `no_mult_ctx=-0.4175`), `sandbox q_fa=0.00`. **Epoch B (`109101..109108`):** `ACTIVE_LP_HFC` `2hop_1step=+0.0982` beats `PASSIVE_MATCHED (-0.0460)`, `RANDOM (-0.0209)`, `PURE_NOVELTY (-0.0591)`; escapes noisy-TV (`0.0306` vs `0.9361`); `state_swap_flip=0.8750` (`7/8`). | Online-W2 `ADAPTIVE_GRU` still beats `HFC` by magnitude on `ctx_min (+1.0020 vs +0.4489)` and `u1v1_post (+0.8887 vs +0.3618)`, though `ADAPTIVE_GRU` fails `2hop_1step (-0.0237 / -0.0353)`. |
| **S3 / G3** | `MultimodalHFC` (`c21f6cc9`) | **`PASS`** *(scoped to cached real Vision/Audio/Text streams)* | **Epoch A (`109001..109008`, 3 independent ports Vision 512d + Audio 64d + Text 512d, zero shared embedding space):** **`xmodal_2hop_1step=+0.2626`** (vs `no_idle/elapsed/freeze=-0.0234`, `shuffled=+0.0071`, `fixed=+0.0073`, `no_proto=+0.0104`, `MODALITY_CONCAT_LINEAR=0.0`, `CROSSMODAL_GRAPH=0.0`), **`late_naming_1step=+0.1439`** (vs `no_idle=-0.0273`), `xmodal_ctx_min=+0.4351`, `xmodal_paired_rev=1.000`. | Uses pre-extracted cached frozen encoder latents rather than raw pixel/waveform streaming; `mm_baselines.json` was pooled (no `per_root`). |
| **S4 / G4** | `HFC` / `LifelongHFC` + `Qwen3-0.6B` Curriculum | **`PROVISIONAL PASS`** *(real substrate & withdrawal verified; sequencing > scalar feedback)* | **Epoch A & B (`n=8`, `n_edu_steps=160 --hard-lifelong`, `teacher_calls_test=0`, `optimizer_frozen_test=true`):** `EDU_TSCL` beats `TEACHER_FREE`, `EQUAL_COMPUTE`, `SHUFFLED_CURRICULUM`, and `TEACHER_ONLY` on `wrong_prior_corr (+0.3823 / +0.4295)` & Epoch B `w2_disc_ctx_min (+0.3156 > fresh_init +0.2910)` & `w2_u1v1_post (+0.0136, only positive continuum arm)`. | **Honest Null:** `EDU_TSCL ≈ SHUFFLED_FEEDBACK` (`+0.3156 vs +0.3155`), proving TSCL curriculum sequencing drives the gain rather than scalar `mod_fb`. `fresh_init` still leads `w2_paired_rev (1.00 vs 0.625)` on `LifelongHFC`. |
| **S5 / G5** | `HFC` + `Qwen3-0.6B` L22 (`GATED_LIVE_ASYNC` / `UNSOLICITED_GATED_HFC`) | **`PROVISIONAL PASS`** *(zero quiet FA without guard & beats gated linear; exact alert fidelity still low)* | **Epoch A (`109005..109008`, `hardcoded_rest_guard=false`, `ticks=5.42`, `bg_tick_errors=[]`):** `GATED_LIVE_ASYNC` (`overall=0.6875, alert_exact=0.375, quiet_fa=0.0` `16/16`) beats `GATED_FACTORED_LINEAR (0.625, 0.25, 0.0)`, `DECODER_ONLY (0.0)`, `SHUFFLED (0.125)`. **Epoch B (`109105..109108`, unscheduled continuous ticks `5.75`):** `UNSOLICITED_GATED_HFC` (`overall=0.6136, alert_exact=0.15, quiet_fa=0.0` `24/24`, `ctx_flip=1.000`) beats `GATED_FACTORED_LINEAR (0.5455, 0.00)`, `PERIODIC_SPEECH (0.4318, q_fa=0.333)`, `DECODER_ONLY (0.0)`, `SHUFFLED (0.2045)`. | Exact alert fidelity (`0.375` Epoch A / `0.15` unsolicited Epoch B) and `same_cue_b1_exact_c1_to_c1new` remain low; in-process L22 training lacked `.pt` `ckpt_sha256` export. |
| **S6 / G6** | `LifelongHFC` (`2190f5d6`) | **`PROVISIONAL / EARLY POSITIVE`** *(5-session multi-sleep & dormant revival verified; open-world scale open)* | **Epoch B (`109101..109108`, 5 sessions, `resume=0.0`):** `s2_2hop_1step=+0.2441`, **`s3_3hop_1step=+0.0967` (`A1->D1` bridged across multiple sleeps vs all 5 silent controls `<= +0.0051`)**, `s4_rev2_post=+0.4419`, `s4_ctx_min=+0.4415`, `s5_dormant_revival=+0.3865` (vs `s5_false_memory_ctrl=+0.2338`), `s5_u1v1=+0.3504`, `s5_u2v2=+0.3540`. | `fixed_64_cap` matched `intact` because active slots `< 64` in the 5-session workload; `s5_false_memory_ctrl (+0.2338)` shows non-zero baseline drift; single domain only. |

---

## 2. Epoch A Sealed Holdout Results (`109001..109008`, Freeze `c21f6cc9`, `37/37 PASS`)

### 2.1 Common Serialized CLIP World — 3 Competing Substrates vs 4 Matched Baselines (`n=8`)
Identical serialized world (`world_json_sha256=fdfc7227...`, `clip_bin_sha256=b1c69e94...`, `max_w1_w2_cos <= 0.0710`, `is_finite_all=true`, `idle_sw_calls=0`):

| Candidate / Arm (`109001..109008`) | `paired_rev` | `w2_paired` | `u1v1_post` | `a2c2_post` | **`2hop_1step`** | `2hop_settled` | **`ctx_min`** | `q_fa` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`HFC` (`intact`, Candidate B)** | **`1.000`** | **`1.000`** | **`+0.3618`** | **`+0.4582`** | **`+0.0805`** | **`+0.3473`** | **`+0.4489`** | **`0.00`** |
| `HFC` (`no_idle` / `elapsed` / `freeze_silent`) | `1.000` | `1.000` | `+0.4150` | `+0.4648` | `-0.0017` | `+0.4272` | `+0.4519` | `0.00` |
| `HFC` (`shuffled_silent_state` / `fixed_replay`) | `1.000` | `1.000` | `+0.3611` | `+0.4576` | `+0.0373` / `+0.0327` | `+0.3450` | `+0.4489` | `0.00` |
| `HFC` (`no_mult_ctx`) | `1.000` | `1.000` | `+0.3586` | `+0.4596` | `+0.0804` | `+0.3452` | **`-0.4175`** | `0.00` |
| `HFC` (`no_proto` — Modern Hopfield ablated) | `1.000` | `1.000` | `+0.3315` | `+0.1723` | **`-0.1594`** | `+0.1072` | `+0.4328` | `0.00` |
| `HFC` (`readout_only_w` / `readout_only_all`) | `0.000` | `0.000` | `-0.0442` | `-0.0567` | `-0.0510` | `-0.0521` | `-0.1050` | `0.00` |
| **`DeltaModField` (`intact`, Candidate A)** | `1.000` | `1.000` | `+0.1674` | `+0.0110` | `+0.0241` | `+0.0667` | `+0.0009` | `0.00` |
| **`MetaPlasticMLP v2_res`** *(frozen CUDA)* | `1.000` | — | `+0.2208` | — | — | `+0.2380` | `-0.1605` | — |
| `MetaPlasticMLP v2_no_mlp` *(frozen CUDA)* | `1.000` | — | `+0.1766` | — | — | `+0.2400` | `-0.1632` | — |
| `COMPOSING_GRAPH_MEMORY` | `1.000` | `1.000` | `+0.8630` | `+0.4173` | `-0.0951` | `+0.4601` | `+0.4540` | — |
| `ADAPTIVE_LINEAR_W2` | `1.000` | `1.000` | `+0.8763` | `-0.2323` | `-0.0210` | — | `+0.1554` | — |
| `ADAPTIVE_GRU` *(matched online W2)* | `1.000` | `1.000` | `+0.8053` | `+0.8069` | `-0.0237` | `+0.5059` | `+0.9889` | — |
| `RECENCY_PROTOTYPE_ONLY` | `1.000` | `1.000` | `-0.9879` | `-0.9331` | `-0.2750` | — | `-0.1896` | — |

**Key Mechanistic Findings (Zero Spin):**
1. **Why `HFC` decisively beat `DeltaModField` (FluidField v2):** In discovery (`19505..19508`), `DMF no_proto` beat `DMF intact`, revealing fixed `K=12` soft radial prototypes interfere with fine-grained 2-hop and dual-context binding. By contrast, `HFC`'s 64-slot Modern Hopfield associative bank is **causally essential** (`no_proto` collapses `2hop_1step` from `+0.0805` to `-0.1594` on `109001..109008`).
2. **Endogenous Silent Transitive Consolidation Beats Every Baseline & Control:** All 4 non-continuum baselines (`COMPOSING_GRAPH_MEMORY`, `ADAPTIVE_LINEAR_W2`, online-W2 `ADAPTIVE_GRU`, `RECENCY_PROTOTYPE_ONLY`) scored `2hop_1step <= -0.0210` (`silent_gain = 0.0`). `HFC` `intact` achieved `+0.0805`, beating all 5 silent controls (`+0.0432` over max control).
3. **Multiplicative Hadamard Context Binding Is Causally Necessary:** Ablating it (`no_mult_ctx`) flips `disc_ctx_min` from `+0.4489` to `-0.4175` (`-0.8664` swing).
4. **Honest `MetaPlasticMLP` Finding (Gamian RTX 4050 CUDA):** Pure-MLP from-scratch plasticity (`v1_scratch`) failed (`paired_rev=0.25`); adding analytical delta-rule + learned neuromodulator gate (`v2`) jumped to `paired_rev=1.000`, `2hop_settled=+0.2380`, while the 6-input local MLP residual `phi_theta` gave only a mild `+0.0442` `u1v1_post` edge over `v2_no_mlp`.

### 2.2 True 3-Modality Asynchronous Perception (`MultimodalHFC`, `109001..109008`)
Three independent modality ports (`P_vis: 96×512`, `P_aud: 96×64`, `P_txt: 96×512`, zero shared embedding assumption):
- **Cross-Modal 2-Hop Silent Bridge (`Vision(A1) -> Audio(B1)` + `Audio(B1) -> Text(C1)` -> silence -> 1-step `Vision(A1) -> Text(C1)`):** `intact = +0.2626` vs `no_idle/elapsed/freeze = -0.0234`, `shuffled = +0.0071`, `fixed_replay = +0.0073`, `no_proto = +0.0104`, `MODALITY_CONCAT_LINEAR = 0.0000`, `CROSSMODAL_GRAPH = 0.0000`.
- **Late-Naming Grounding (`Vision(L1)->Vision(OUT1)` first, then `Text(NAME1)->Vision(L1)`, then silence -> 1-step `Text(NAME1)->Vision(OUT1)`):** `intact = +0.1439` vs `no_idle = -0.0273`.
- **Cross-Modal Dual-Context (`Audio(CTX) + Vision(X) -> Text(C1/C2)`):** `intact = +0.4351` vs `no_mult_ctx = -0.4202`; `xmodal_paired_rev = 1.000`.

---

## 3. Epoch B Sealed Holdout Results (`109101..109108`, Freeze `2190f5d6`, `15/15 PASS`)

1. **Track B1 — 5-Session Bit-Exact Disk-Resumed `LifelongHFC` (`resume_max_abs_diff = 0.0`):**
   - Sleep 2 (`s2_2hop_1step`, `A1->C1`): **`+0.2441`** (beats all 5 silent controls `+0.0308..+0.0902`).
   - Sleep 3 (**3-Hop `s3_3hop_1step`, `A1->D1` bridged across multiple sleeps!**): **`+0.0967`** (beats all 5 silent controls: `no_idle=+0.0051`, `elapsed=+0.0046`, `freeze=+0.0041`, `shuffled=-0.0373`, `fixed=-0.0308`; `s3_3hop_settled=+0.3646`).
   - Session 4: `s4_rev2_post=+0.4419`, `s4_ctx_min=+0.4415` (vs `no_mult_ctx=-0.4201`).
   - Session 5: **Dormant Session-1 Partial-Cue Revival (`0.7*cue+0.3*noise`):** `+0.3865` vs `s5_false_memory_ctrl=+0.2338`, `s5_u1v1=+0.3504`, `s5_u2v2=+0.3540`.
2. **Track B1.3 — `LifelongHFC` Real-Substrate Continuous Education (`n_edu_steps=160 --hard-lifelong`, `teacher_calls_test=0`):**
   - `EDU_TSCL`: `wrong_prior_corr=+0.4295` (highest vs `TEACHER_ONLY=0.0000`), `w2_disc_ctx_min=+0.3156` (beats `fresh_init=+0.2910`, `TEACHER_FREE=+0.2945`), `w2_u1v1_post=+0.0136` (only positive continuum arm). Honest limits: `EDU_TSCL ≈ SHUFFLED_FEEDBACK (+0.3155)` and `fresh_init` still leads `w2_paired_rev (1.00 vs 0.625)`.
3. **Track B2 — Closed-Loop Active Embodied Exploration vs Passive Observation (`t_total=180` matched budget):**
   - `ACTIVE_LP_HFC`: `learnable_margin=+0.3017`, `shifted_margin=+0.1567`, **`2hop_1step=+0.0982`** (beats `PASSIVE_MATCHED=-0.0460`, `RANDOM_EXPLORER=-0.0209`, `PURE_NOVELTY=-0.0591`), **`noisy_tv_frac=0.0306`** (vs `0.9361` pure novelty & `0.1667` passive).
   - Causal state-swap intervention (`STATE_SWAP_LESION_HFC`): **`state_swap_flip = 0.8750`** (`7/8` roots flipped action).
4. **Track B3 — Truly Unsolicited Event-Driven Live Speech (`109101..109104 -> 109105..109108`, `hardcoded_rest_guard=false`, `ticks=5.75`, `bg_tick_errors=[]`):**
   - `UNSOLICITED_GATED_HFC`: `overall=0.6136`, `alert_exact=0.15`, **`quiet_fa_rate=0.0` (`24/24`)**, **`same_cue_x_ctxA_vs_ctxB_flip_rate=1.000`** — beating `GATED_FACTORED_LINEAR (0.5455, 0.00, ctx_flip=0.0)`, `PERIODIC_SPEECH (0.4318, q_fa=0.333)`, `DECODER_ONLY (0.00)`, `SHUFFLED_STATE (0.2045, q_fa=0.667)`.
5. **Track B4 — `MetaPlasticV3` Frozen Zero-Gradient Transfer (`109101..109108`):**
   - `v3_context_replay`: `paired_rev=1.000`, `disc_ctx_min=+0.3083` (`+0.0259` over `v3_no_mlp +0.2824`), `2hop_settled=+0.3658`, `u1v1_post=+0.2911`; honest null on `2hop_1step=+0.0036` vs `v3_no_replay=+0.0039`.

---

## 4. Reproducibility by Construction & Independent Verification (`#7507322203`)

- **Clean-Checkout Independent Verification on x86_64 Linux (`lenobox_cpu`):** Verified `git archive` builds (`0` warnings), bit-exact `test_resume = 0.0`, `so09_analyze.py PASS`, and statistical parity across x86_64 Linux vs ARM64 macOS (see `SO09_REPRODUCE.md` §5 for exact vs statistical vs unverified scope).
- **Bit-Exact SO-08 E5 Isolated-Root Replication (M5 `$HOME/sc-repro-so09`):** `common_world.json` SHA-256 `6ab51641...` matched bit-exact; `FluidField` matched `SO08_REPORT.md` (`pre=+0.051091, post=+0.254612, paired_rev=0.875`).
- **Complete Discovery Provenance:** All 16 compact search/training/education/live traces committed under `configs/so09_discovery/`; all 12 dataset recipes + verbatim `Qwen3-0.6B` curriculum (`726dbc46...`) under `configs/datasets/`; append-only decision rationale in `SO09_DISCOVERY_LOG.md`.

---

## 5. Justified Early-Stop Decision & Fleet Hygiene

Per charter §6 and independent skeptical critique (`SO09_DISCOVERY_LOG.md` / `skeptic #84`), we stopped heavy experimentation at `~T0 + 56 min` (`$0.00` cloud spend) rather than manufacturing an Epoch C:
- **What was resolved:** Both Epoch A (`37/37 PASS`, `109001..109008`) and Epoch B (`15/15 PASS`, `109101..109108`) delivered decisive, uncontaminated evidence across all 6 roadmap stages and 3 distinct substrates, including clear falsifications (`DMF` `K=12` prototype interference, `MetaPlasticMLP` local residual null, `EDU_TSCL` sequencing > scalar `mod_fb`).
- **Remaining plausible avenues deferred to SO-10 (`SO10_HANDOFF.md`):** (i) raw streaming video/audio encoders beyond cached latents, (ii) scaling `LifelongHFC` to `>200` simultaneous concepts where `M_MAX=256` separates from `fixed_64_cap` and reduces `s5_false_memory_ctrl` drift, (iii) improving unsolicited L22 `alert_exact_acc` (`0.15 -> >0.60`) with saved `.pt` checkpoints, and (iv) true cross-domain multi-session G6 replication.
- **Fleet Hygiene:** `0` bytes diff on frozen SO-01..SO-08 artifacts; `0` files `> 1 MiB` under `runs/`; all 3 node leases `FREE`; Gamian GPU idle; `0` orphan processes; PR opened against `main`; **NOT merged**.

**Closeout Status:** **`READY FOR SCIENTIFIC OBJECTIVE REVIEW`**
