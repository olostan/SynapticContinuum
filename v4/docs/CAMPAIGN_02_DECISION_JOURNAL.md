# SynapticContinuum V4 — Campaign 02 Decision Journal

- **Branch:** `feat/v4-dev-campaign-02` (pinned base `origin/main` `9dcc822e0e26467e76e511301ccb07e79a2e41b4`)
- **Hard deadline:** `2026-12-23 17:40 PST` (4h envelope from `13:40 PST`)
- **Lead:** Neon (coordinating Helium Medium swarm)

---

## D-C02-001 — Fresh Gen-2 ABI (`V4_ABI_VERSION = 2u`, `V4C2`) vs Incremental Sidecars
- **Decision:** Bump `V4_ABI_VERSION = 2u`, replace checkpoint magic `V4C1 -> V4C2` (explicitly rejecting `V4C1`), expand `F1` (`512D`) to `F2` (`704D`, 12×56 + 32 tail), and add `ScopeStore`, `RelationStore`, and `EpistemicRevisionStore` with `TaggedRef` and `TemporalRef`.
- **Why:** Under the 2026-12-23 owner directive, maintaining backward compatibility with Gen-1 layouts would force dead padding, awkward `[-10s, +10s]` time clamping, and unaddressable sidecars. Going directly to Gen-2 keeps GPU kernels, `ModelWeightsPacket` (~1.12 MiB/slot), and `ContextBuilder` compact and free of dual-stack baggage.
- **Discarded alternative:** Keeping `V4_F1_BASE_DIM=512` and attaching an external Python-side relational graph. Rejected because Issue #101 requires native causal consumption inside the prediction/context/learning loop and CPU/CUDA/Metal parity.

## D-C02-002 — Feature-Space `F2` + `P2b` Bilinear Interaction First (Before Attention Head)
- **Decision:** Start with Gen-2 `F2` (704D) feeding the existing `P2a`/`P2b` (`W_g*((U*z) ⊙ (V*c))`) operators plus pre-shortlist `RELATION_REF` / `REVISION_TARGET` discovery routes and scope-safe `P1`.
- **Why:** Fastest end-to-end vertical slice across CPU, CUDA, and Metal while preserving direct linear (`P2a`) vs bilinear (`P2b`) comparison (motivated by I15 showing Hadamard binding unlocks dual-context discrimination).
- **Pivot trigger:** If Stage 1 microscopic causal assays fail to show strong causal separation across relation/scope/time/revision contrasts under `P2b`, pause long sweeps and add an explicit relational-gating head or cross-slot attention pooling.

## D-C02-003 — Fleet & Resource Baseline Verified at Launch (`13:40 PST`; Updated `13:52 PST`)
- `x299` (initial `13:40 PST`): `RTX 3080 Ti` (`cuda:0`, 1321 MiB free), `RTX 3060` (`cuda:1`, 975 MiB free) around `llama-server`.
- **Owner authorization (`13:52 PST`):** Exclusively authorized to use **full GPU power on all available machines**, including unloading any loaded model via `llama-server` router (`POST http://127.0.0.1:8080/models/unload` with `{"model": "<id>"}`) before starting GPU jobs on `x299`.
- **Verified `nvidia-smi` (`13:52 PST`):** `cuda:0` (RTX 3080 Ti) **`11,928 MiB` free** (`4 MiB` used); `cuda:1` (RTX 3060) **`11,926 MiB` free** (`4 MiB` used). Always re-check `nvidia-smi` before launching any GPU job on `x299`.
- `m5`: Apple M5 Pro reachable via SSH, arm64, cached `EG2` available.
- `lenobox`: x86_64 12t reachable via SSH, 28 GiB RAM available.
- Quota at launch: **99% remaining** across Gemini models.

## D-C02-004 — `P1` Scope-Safety & `cand_dt_ms` Floor
- **Decision:** Reject `P1` candidates when `scope_compatible == 0` or `domain_compatible == 0`, floor `cand_dt_ms >= 50.0f`, and clamp `ratio` to `[0.25f, 2.0f]` (down from `4.0f`).
- **Why:** Addresses Campaign 01's `P1` displacement amplification (`0.628–0.896`) and prevents depicted/cross-domain events from directly extrapolating physical trajectories.
- **Verified in E1 (real `EG2`, 8 seeds):** `P1_SCOPE_SAFE` rejected `29/182 (15.9%)` incompatible cross-scope/domain NN matches and beat `P1_UNSAFE` overall (`0.5234` vs `0.5251`), `h_rel` (`0.2140` vs `0.2211`), and `h_scope` (`0.0894` vs `0.0933`).

## D-C02-005 — Experiment E1b: Train-Only Residual-Aligned `U, V` in `LearnerRidge` (Honest Negative)
- **Hypothesis:** In E1 (`n=8` seeds, real 512-item `EG2`), `P2b_FULL` (`0.4917`) with fixed random Gaussian `U, V` tied `P2a_FULL` (`0.4916`) within `0.0001`. Replacing random `U, V` with train-only deflated alternating power iteration (`align_p2b_uv = true`) might unlock stronger semantic×context bilinear interactions.
- **Observed Result (`eval_c02_real_e1b.json`, 8 seeds):** **Negative.** `P2b_ALIGNED` scored `0.4935 ± 0.0008` (`h_rel=0.1422`, `h_scope=0.0815`, `h_time=0.1579`), slightly **worse** than both `P2a_FULL` (`0.4916`, `h_rel=0.1403`, `h_scope=0.0814`, `h_time=0.1552`) and `P2b_RANDOM` (`0.4917`, `h_rel=0.1403`, `h_scope=0.0815`, `h_time=0.1551`).
- **Diagnosis & Decision:** Greedy deflated power iteration on the largest train residual vectors overfits small-`N` (`N=218`) anisotropic `EG2` noise. Keep `align_p2b_uv = false` as default (preserving the option for larger-`N` regimes) and pivot to **anisotropy-centered residuals, explicit contextual-applicability gating (`P2g`), and cross-slot attention pooling (`F2-Attn`)** in parallel via `@laws-context`.

## D-C02-006 — Multi-Node Research Fan-Out (No Duplicate Cross-Host Runs)
- **Owner guidance (`14:15 PST`):** Cross-platform parity is already verified (`1e-7` across CPU, `cuda:0`, `cuda:1`, and `m5` Metal). Assign **distinct scientific investigations** to each node (`x299 cuda:0` law/transfer matrix, `x299 cuda:1` sibling silence-intervention forks, `lenobox` 6 matched feature ablations, `m5` real-text prefix `EG2` encoding + high-track Metal profiling) to maximize research velocity.

## D-C02-007 — Experiment E2: Alternative Contextual Laws (`P2g_GATED`, `F2_ATTN`, Centered Cosine)
- **Motivation:** After E1b (`P2b_ALIGNED`) showed small-`N` overfitting against `P2a_FULL`, `@laws-context` tested 3 genuinely distinct contextual mechanisms (`apps/v4_eval_c02_alt_laws.cpp`, `n=8` seeds, real 512-item `EG2`, zero leakage).
- **Key Findings (`eval_c02_alt_laws.json`):**
  1. **Anisotropy trap caught:** Removing `EG2`'s shared `0.79±0.03` cone via train-only `mu_z` revealed that raw `F2_ATTN_P2a` (`0.4673`) won raw overall largely by shrinking hash-derived orthogonal `h_sswap` prefixes toward the train mean (`1.0015 -> 0.9417`); centered `h_sswap ≈ 1.00` on all arms.
  2. **Heterogeneous winners:** **`P2g_GATED`** (smooth learned applicability gate `sigmoid(w^T c_meta + b)`, zero hardcoded rules!) won **`holdout_relation` (`0.1344` std / `0.6845` cen)** and **`holdout_time` (`0.1421` std / `0.7007` cen)** — **breaking `NO_MOTION` (`0.1542`) on `h_time` for the first time (`-0.0121`)** while spontaneously learning `gate(contradict)=0.5829 > gate(corroborate)=0.4935`. **`P2a_FULL`/`P2a_CENTERED`** remained strongest on **`holdout_scope` (`0.0814` std / `0.3870` cen vs `NO_MOTION 0.5237`, `-26.1%` cone-removed error)**. **`F2_ATTN_P2a`** cut context 8× (`704D -> 88D`) and **doubled epistemic revision sensitivity (`0.18714 ± 0.04178` vs `0.09045 ± 0.00720`, `ablate_epi = 0.00000`)**.
- **Follow-up:** Running E2b with **real `EG2`-embedded 38 released text prefixes** (`v4_world_dev_c02_prefixes_eg2.bin`) + fresh confirmation seed band `20262001..20262008`.
- **Metal profiling discovery (`e2_scale_metal`):** On `m5` Metal (`nt=8`), `kernel_ms=8,662.4 ms` vs `host_prep_ms=760.9 ms` (`h2d=5.7 ms`, `d2h=3.9 ms`) — GPU kernel time dominates because removing `float4*` vectorization in MSL (to avoid unaligned load UB at `ModelWeightsPacket` offset `24 % 16 == 8`) slowed the 704D dot loop by ~7×. Trivial future fix: pad `ModelWeightsPacket` header from 24 B to 32 B for 16-byte aligned `float4` loads.

## D-C02-008 — Real Live `V4C2` Bug Caught & Fixed (`743d1ad`)
- First live `ckpt-in` restore (`sibA_active_s20261223`) caught `continuum_engine_learn.cpp:686` writing `p.schema_version = 2u` instead of `3u`; `CheckpointStore::deserialize()` rightly rejected it. Fixed to `3u` (`743d1ad`) and rebuilt cleanly into `build_v4c2`.

## D-C02-009 — Experiment E2b: Real-`EG2` 38-Prefix Prospective Confirmation (`ec17e42`)
- Replaced hash-derived orthogonal `holdout_suffix_swap` prefixes with real `m5`-extracted `EG2` released-prefix vectors (`v4_world_dev_c02_prefixes_eg2.bin`, SHA256 `03e3d768...`, `zero_suffix_verified=true`) across **both** original (`20261223..20261230`) and **fresh confirmation** (`20262001..20262008`) 8-seed bands.
- **Result (`eval_c02_alt_laws_realprefix*.json`):**
  - **`P2g_GATED` won #1 decisively on BOTH standard & anisotropy-centered cosine across BOTH 8-seed bands:**
    - Original: `0.0854±0.0002` std / `0.4346±0.0013` cen (`h_rel=0.1344`, `h_scope=0.0840`, `h_time=0.1421`, `h_sswap=0.0355`)
    - Confirm: **`0.0856±0.0002` std / `0.4352±0.0013` cen** vs `P2a_FULL` (`0.0926±0.0069` / `0.4480±0.0286`), `P2b_FULL` (`0.0951±0.0090` / `0.4577±0.0365`), `NO_MOTION` (`0.0936` / `0.4381`), and `P0_SECANT` (`0.1557` / `0.4914`) — **35–45× lower seed variance!**
  - **`F2_ATTN_P2a` artifact exposed:** fell to dead last (`0.1009±0.0167` std / `0.5057±0.0546` cen) once real `EG2` prefixes replaced orthogonal hashes.
  - **Epistemic gate reproducible across both bands:** `gate(contradict)=0.5829/0.5820 > gate(corroborate)=0.4935/0.4965`, `ablate_epi=0.00000`.
  - **Zero suffix leakage confirmed:** `ss_acc=0.500` across all 9 arms on both bands.
- **Follow-up (`E2c`):** Dissecting `P2g_GATED` with leave-one-out ablations + `GATE_FIXED_0.5` + `GATE_SHUFFLED` controls and inspecting learned `w_gate` weights by scope/epistemic/time group.

## D-C02-010 — Experiment E2c: Honest Control Dissection of `P2g_GATED` (`e86b4b5`)
- **Critical Control Result (`eval_c02_p2g_dissect.json`, fresh confirm band `20262001..20262008`, `n=8`):**
  - `P2g_GATE_1.0` (`0.0950±0.0004` std / `0.4907±0.0030` cen) → `P2g_GATE_FIXED_0.5` (`0.0858±0.0002` / `0.4355±0.0012`) → `P2g_GATE_SHUFFLED` (`0.0858±0.0002` / `0.4364±0.0013`) → **`P2g_FULL` (`0.0856±0.0002` / `0.4352±0.0013`)**.
  - **Honest attribution:** **~97.5%** of `P2g_GATED`'s gain comes from **decoupling 256D semantic prediction from 704D overfitting + conservative step-size damping (`g ≈ 0.5`)**. The learned 44D metadata gate adds a **small, consistent, interpretable edge** (`-0.0002` std, `-0.0017` cen vs `GATE_FIXED_MEAN`, `-0.0013` on `h_scope` vs `GATE_FIXED_0.5`).
  - **Top-10 learned gate weights** are exclusively epistemic & scope signals (`tail.max_contradict +0.0171`, `tail.min_applicability -0.0162`, `slot.eff_applicability -0.0158`, `slot.sk_reported +0.0157`, `slot.sk_direct -0.0155`, `slot.contradict_mass +0.0155`, `tail.fsk_direct -0.0118`, `slot.scope_nested +0.0110`, `slot.same_scope -0.0107`, `tail.fsk_reported +0.0106`), spontaneously ordering **`contradict=0.5820 > clean=0.5115 > corroborate=0.4965`** and **`REPORTED_CLAIM=0.5692 > RECORDING=0.5489 > DEPICTED=0.5347 > DIRECT=0.5121`** with **zero hardcoded rules**.

---

## D-C02-011 — Correction of Silent Synthetic Fallback in `eval_c02_organ_appraisal.py` (`b3e5fd81`, PI Finding #1)
- **Root cause:** `_load_appraisal_samples()` mismatched JSONL v3 field names and silently fell back to `"synthetic_fallback_for_dry_run"` even with `--dry-run=false`.
- **Decision:** Raise `RuntimeError` loudly if non-dry-run lacks real native records; parse real JSONL v3 `microscope_samples.jsonl` (strictly prefix-mapped, zero suffix access) and join sibling `evidence_updates.jsonl` strictly post-hoc (withheld from organ prompt). Re-ran live `qwen4` appraisal: `synthetic_fallback_count=0`, `source_counts={"native_jsonl": 16}`, right-signed preliminary correlations (`n=9`: `r=-0.1455` / `ρ=-0.3208` plausibility vs `cos_err`).

## D-C02-012 — Fix of Three Stacked Split-Transition Settlement Bugs (`b5528b4c`, PI Finding #4)
- **Found & fixed:** (1) `DevWorldC02::set_release_seq_floor(last_rel_seq_, floor_sim_ms)` on `split_override`; (2) missing `fd.last_role = cp.role;` on `DevWorldC02` ingress (`commits: 0 → 50`); (3) backward `tolerance_ms = std::max(400, c02_cadence_ms / 2)` (`leaked_rejected: 128 → 0` after tightening to `std::max(10, c02_cadence_ms / 2)`).
- **Verified live on CUDA:** All 44 Phase 2 post-restore `holdout_scope` runs settled `evidence_matched = 68..79` with `leaked_rejected = 0`.

## D-C02-013 — Track 1: Endogenous Silence Consolidation & Ruthless Exact-Match Control (`b5528b4c`)
- **Decision:** Enable durable consolidation during silence (`--enable-silence-consolidation`: revives already-observed episodes, creates `A3` bridges + attributed `origin_flags=4` native relational hypotheses, refreshes learner) vs `--inhibit-endogenous-prop` and `--silence-sham-replay`.
- **Critical methodological catch:** Loose matching on `max_public_release_seq` conflated async frontier timing (even `inhibit` vs `downtime` appeared to differ). Exact `(max_public_release_seq, branch_local_steps, source_time_ms)` matching (identical `model_version` on all pairs) showed `inhibit vs downtime`: `3/3` exact zero (`slot_J=1.000`); `sham vs inhibit` (`116` random bridges): `1-cos=0.000029`, `slot_J=0.7418`; `active_consol vs inhibit` (`4` targeted bridges): `1-cos=0.001190` (**`41×` stronger than sham**), `slot_J=0.6704` (sparse: `2/15` diverged, accuracy neutral).

## D-C02-014 — Track 2: Stripped-Experience Acquisition & Live Phase Transition (`8027ac4c`)
- **Decision:** Test `--c02-strip-metadata` across `RAW_NO_ACQ`, `RAW_NATIVE_ACQ`, `MINIMAL_ORGAN_HINTED`, `LIVE_ORGAN_HINTED` (real fallible `qwen4`: `27.08%` exact scope match, `11/48` parse errors, `FICTIONAL_WORLD` bias), and `WORLD_SUPPLIED_ORACLE` (`n=4` seeds on `cuda:0`), plus Two-History Twins (`--c02-flip-source-reliability 0|1`).
- **Discovery:** Native acquisition filled `12/12` slots (`68%` native `REVISION_TARGET`) with `reg=1` (no fragmentation vs `WORLD_SUPPLIED_ORACLE` `reg=2`), causing **16/16** runs with `nrev=4 && learner_fits_accepted==1` to collapse `P2` from `0.58–0.62` → `0.145–0.247` (`15/16` beating `P0`). Real fallible `qwen4` hints did not beat zero-LLM minimal hints (`0.2484` vs `0.1851`). Flipped histories `H1` vs `H0` acquired **22.5% fewer epistemic revisions** (`23.25` vs `30.0`, `4/4` seeds consistent).

## D-C02-015 — Track 3: Moving Beyond `P2g_DAMPED` to `P2_HYBRID_EXPERT_RET` (`c091a605`)
- **Discovery (`lenobox`, 8 seeds):** `P2g_DAMPED` achieved best raw cosine (`0.0857`) at the cost of **total history blindness** (`Twin L2 = 0.000017`) and worse centered cosine (`0.4371` vs `P2a 0.4284`).
- **Hypothesis revision:** Combining `EG2` anisotropy whitening (`P2_ROUTED_WHITENED`: **`0.4043` cen**, winning at every sample budget `k=54..218`) with entropy-gated context-routed experts (`P2_HYBRID_EXPERT_RET`, train-only CV) achieved raw **`0.0855`**, centered **`0.4070`**, `h_sswap=0.0326` (better than `NO_MOTION 0.0328`), and **`8.6×` selective divergent-history sensitivity** (`>1,380×` higher L2 than `P2g_DAMPED`).

## D-C02-016 — Thread Safety & Final Closeout (`2548d67`)
- Unified CUDA+CPU build passes `v4_test_c02_{foundations,world_leak,causal,discovery,acquisition}`, `tools/test_c02_organ_and_corpus.py` (`8/8`), and focused TSan (`DISC_TSAN=0`, `ACQ_TSAN=0`). All GPUs unloaded and idle. Ready for scientific/architectural review on PR #102 (NO self-merge).

## D-C02-017 — Final PI Merge-Gate Closure: B1, B2, B3 (`V4C2 schema_version = 4`)
- **B1:** Bumped `V4C2` `schema_version` `3u → 4u` (no legacy adapters); added `native_acq_state` (`V4NA`) & `silence_consol_state` (`V4SC`) persistence; switched native acquisition & organ-hint IDs to `slab_store_->id_alloc().alloc_typed(...)`; tracked admitted vs attempted counts separately. Amended Track 2 report to disclose pre-fix post-restore ID collisions & reset source state.
- **B2:** Replaced blanket `split_override` with exact `saved_split/arm` comparison via `DevWorldC02::peek_saved_split_arm()` + `last_sim_ms_` persistence (`kC02StateVer = 2u`). Same-split continuation preserves cursor, `release_seq`, `next_due_ms`, `sim_clock_ms_`, and open eligible commitments (`restore_transition_applied == false`).
- **B3:** Relabeled `i50_appraisal` as `metadata_interface_pilot_not_semantic_forecast` (withdrawing semantic correlation claims pending C03); noted `organ_hints_jsonl` emits unlinked marker relations (withdrawing general claims against intelligent organs); enforced strict silence gate suppressing `ingest_organ_hints_step()` during silence.
