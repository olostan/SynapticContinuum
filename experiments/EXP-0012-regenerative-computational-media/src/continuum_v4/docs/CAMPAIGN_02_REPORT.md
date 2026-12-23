# SynapticContinuum V4 — Developmental Campaign 02 Report (Issue #101)

- **Branch:** `feat/v4-dev-campaign-02` (base `origin/main` `9dcc822e0e26467e76e511301ccb07e79a2e41b4`, PR #99 merged)
- **Status:** **READY FOR SCIENTIFIC / ARCHITECTURAL REVIEW** (single integrated PR against `main`; **no self-merge**)
- **Generation / ABI:** **`V4_ABI_VERSION = 2u`**, checkpoint magic **`V4C2`** (`schema_version = 3u`, explicitly rejects `V4C1` / `V4CK` / old schema / old ABI; zero legacy migration adapters per 2026-12-23 owner directive)
- **Campaign Envelope:** `2026-12-23 13:40 PST` start, `17:40 PST` hard deadline (completed in ~1h wall-clock with full 4-node parallel fan-out; ~99% starting quota)
- **Compact In-Repo Evidence:** [campaign02_evidence/](campaign02_evidence/) (`run_manifests.json`, `summary_metrics.json`, `causal_traces_sample.md`, `gpu_scale_summary.json`, `organ_appraisal_summary.json`; zero bulky `.v4c` checkpoints or raw logs in git)
- **Durable Idea Paper:** **`I51`** — [contextual-applicability-and-retrospective-reinterpretation.md](../../../../../ideas/contextual-applicability-and-retrospective-reinterpretation.md)
- **Architecture & Decision Ledger:** [CAMPAIGN_02_ARCHITECTURE.md](CAMPAIGN_02_ARCHITECTURE.md), [CAMPAIGN_02_DECISION_JOURNAL.md](CAMPAIGN_02_DECISION_JOURNAL.md)

> **Epistemic boundary & scope separation:** Scope completion (Gen-2 representational foundation, causal consumption, persistence, real-hardware parity, live observation, organ/appraisal separation, and permanent governance docs) is strictly distinct from mature cognition. This report does **not** claim humanlike thought, subjective experience, or automatic roadmap gate promotion. All negative results, honest nulls, and artifacts are preserved alongside positives.

---

## 1. Enduring Governance & Multi-Node Research Allocation (2026-12-23 Directive)

Per the enduring owner/PI directive ([issue #101 comment 8011177098](https://github.com/olostan/SynapticContinuum/issues/101#issuecomment-8011177098)), permanently incorporated into [RESEARCH_METHOD.md](../../../../../RESEARCH_METHOD.md), [AGENTS.md](../../../../../AGENTS.md), and [RESEARCH_FLEET.md](../../../../../RESEARCH_FLEET.md) in this PR (**Discovery → engineering → meaningful results → targeted confirmation/qualification**), after initial Gen-2 bring-up parity, each node investigated **distinct** scientific questions rather than mirroring identical runs:

| Node / Device | Distinct Hypotheses & Investigations Assigned | Why This Allocation Was Useful |
|---|---|---|
| `x299` `cuda:0` (RTX 3080 Ti, 12 GiB) | Live law comparison (`P2b/P2a/P1/P0`, `n=4`), Gen-2 `F2` (704D) scaling profile (`nt=8,64,256`), then `qwen4` host for Stage 4 contextual reading organ & `I50` appraisal | Dedicated GPU compute for law comparison & stage profiling before handing clean VRAM to `llama-server` (`qwen4` unloaded cleanly afterward) |
| `x299` `cuda:1` (RTX 3060, 12 GiB) | Stage 3 sibling silence-intervention forks (`n=4` roots × 3 siblings: active / `--inhibit-endogenous-prop` / downtime) + prospective `V4C2` held-out transfer (`6` splits/arms) | Independent GPU running longitudinal checkpoint/restore/fork causal interventions concurrently with `cuda:0` |
| `lenobox` (Ryzen 12c, 30 GiB) | 7-arm feature ablations (`full`, `abl_rel`, `abl_epi`, `abl_scope`, `abl_time`, `abl_hist`, `frozen`, `n=4`) + E5 (`R0/R1`, `D0`, `T0`, `C0/C1`, `n=4`) | Parallel CPU sweep completed 52 runs in `<5 min` with zero GPU contention |
| `m5` (Apple M5 Pro Metal / MPS) | Real cached `EG2` extraction (`512`-item corpus + `38` released text prefixes), Metal scaling profile (`nt=8,64,256`), `mod-mode` / `H0/H1b` / `A0` / `index-mode off` matrix (`n=4`) | Exploited local cached `EG2` + unified-memory Metal for representation/modulation/index questions and discovered the MSL `float4` alignment bottleneck |

---

## 2. Producer → Ownership → Consumer → Persistence Trace (All Central Capabilities)

| Capability | Producer | Owner / Publication | Actual Production Consumer | Effect on Future Native Computation | Persistence (`V4C2`) | Verified Evidence |
|---|---|---|---|---|---|---|
| `TaggedRef` & `RelationRecord` (incl. relation-to-relation) | `DevWorldC02` (remapped to native slab `om.act_id`) / organ hints (`origin_flags`) | `RelationStore` (immutable `RelationView`, bounded 16,384, sparse endpoint/scope/source/anchor indices) | `ContextBuilder` (`RELATION_REF` lane, `rel_summary[8]`, `route_density[10]`), `P2a`/`P2b`, `Microscope` v3 | Pulls linked claims & meta-relations (`R2→R1`) into `F2` (704D) even outside ANN shortlist | `relation_store_state` | `v4_test_c02_foundations`, `v4_test_c02_causal` (`0.4569` vs `0.0`), live `relation_route_hits=80` (`0` ablated) |
| Nested `ScopeRecord` (depth ≤ 8, zero hardcoded `DEPICTED => false`) | `DevWorldC02` / contextual reader | `ScopeStore` (immutable `ScopeView`, zero-alloc ancestry walk) | `ContextBuilder` (`same_scope`, `scope_nested`, `ScopeKind` group), scope-safe `P1`, `Microscope` v3 | Rejects unlinked `DEPICTED↔DIRECT` `P1` matches; modulates learned prediction & `P2g` gate | `scope_store_state` | `v4_test_c02_foundations`, E1 `P1_SCOPE_SAFE` (`29/182` rejected), live `p1_scope_rejected=46..1,016` |
| Multi-domain / multiscale `TemporalRef` | `C02ObservationPacket` / `RelationRecord` / `EpistemicRevision` | `OccurrenceMeta` + `FrontierDesc` + `RelationStore` | `ContextBuilder` (`domain_compatible`, `signed_log_dt`, `fine_lag_dt` clamped `[-20, 20]` for MSL safety), `v4_compute_f1_base` | Discriminates `5s` vs `60s` vs `1h` vs `5y`, pre-birth negative & year-2300; rejects cross-domain subtraction | `slab_store_state` + store blobs | `v4_test_c02_foundations`, `v4_test_c02_causal` (`60s vs 5y`: `0.4569` vs `0.0`), Metal NaN-free parity |
| Immutable `EpistemicRevision` & `InterpretationView` | `DevWorldC02` / independent obs / optional appraisal | `EpistemicRevisionStore` (`independent_group_key` max-dedup, `is_self_echo=0` credit) | `ContextBuilder` (`REVISION_TARGET` lane, support/contradict/ambiguity/applicability), `EvidenceMatcher`, `Microscope` v3 | Brings orthogonal contradicted claims into context; shifts `P2b` (`0.0893` L2 on real `EG2`!) and `P2g` gate (`0.582 > 0.497`) | `revision_store_state` | `v4_test_c02_causal` (`0.4649` vs `0.0`), live `revision_route_hits=73k–394k` (`0` ablated) |
| Transitive Watermarks (`rel_wm`, `scope_wm`, `interp_wm`) | `ContextBuilder` | `ContextRecipe` → `PredictionCommitment` | `EvidenceMatcher::check_prospective_cut()` | Rejects contaminated commitments (`max_public_release_seq >= target_release_seq` → `INELIGIBLE_LEAK`) | `evidence_matcher_state` | `v4_test_c02_microscope_evid`, live `leaked_rejected=0` across all runs |
| Deferred `specific_evidence` (`EvidId` / `RevId` / `RelId`) | `EvidenceMatcher` + `EpistemicRevisionStore` | `Microscope` JSONL v3 + bounded deferred ring (`evidence_updates.jsonl`) | `tools/semantic_microscope`, `tools/vivarium_inspect.py` | Fixes C01's `0/114` `specific_evidence=null` gap without fabricating links | JSONL v3 + sidecar | `parent_s20261223`: `15` updates (`7 matched_evid_id` + `8 revision_linked`), `expired_unavailable=0` |
| `V4C2` checkpoints (`schema=3`, `ABI=2`) | Owner-captured payload (`capture_checkpoint_payload`) | `CheckpointStore` (atomic `tmp→fsync→rename→dirsync`, 2-root rotation) | Within-generation restore, fork, prospective held-out `--c02-split` transition | Preserves learned models & all 3 Gen-2 stores across downtime without overwriting new split | `ckpt_latest.v4c` / `ckpt_prev.v4c` | Rejects `V4C1`/`V4CK`/`schema=2`/`abi=1`; `6/6` live `xfer_*` splits restored with `restore_transition_applied=true` |

---

## 3. Experimental Findings — Positives, Discoveries & Honest Nulls

### 3.1 Controlled Real-`EG2` Corpus & Zero-Leakage Prefix Fixtures
- **`v4_world_dev_c02_eg2.bin`** (`512` items, `1,574,920` B, SHA256 `cb67784d6cf6dc9b37979d1ab4607cae393afafc9785fa2ce50b65e4e268d2bd`): extracted on `m5` via cached `mlx-community/embeddinggemma-2-8bit@7505ef2f8ddef45efef6d060865f27989b3c9cec` (zero downloads). Families `F1=96, F2=128, F3=112, F4=96, F5=80`; splits `train_dev=296, holdout_relation=72, holdout_scope=40, holdout_time=28, holdout_suffix_swap=76` (`38` identical-prefix/swapped-suffix pairs); `0` exact-text overlap. Anisotropy: `pairwise_cos_256d` mean `0.7917 ± 0.0313`.
- **`v4_world_dev_c02_prefixes_eg2.bin`** (`38` real released text prefixes, `116,896` B, SHA256 `03e3d768b80bca4a5b9af4c7a22a14514290e310c6ddd4b5de07236af3987488`, `zero_suffix_verified=true`).

### 3.2 Experiment Arc E1 → E1b → E2 → E2b → E2c (`2 × 8` Independent Seeds)

1. **E1 (`4e6d47c`, real `EG2`, `n=8`):**
   - `P2a_FULL`/`P2b_FULL` beat all baselines on sequential holdouts (`h_rel=0.1403` vs `NO_MOTION=0.1460`, `P1_SAFE=0.2140`, `P0=0.2555`; `h_scope=0.0814/0.0815` vs `NN=0.0933`, `NO_MOTION=0.1103`, `P0=0.2085`).
   - **`P1_SCOPE_SAFE`** rejected **`29/182 (15.9%)`** incompatible cross-scope/domain matches and beat `P1_UNSAFE` overall (`0.5234` vs `0.5251`), `h_rel` (`0.2140` vs `0.2211`), and `h_scope` (`0.0894` vs `0.0933`).
   - **Held-out epistemic contrast (`holdout_relation`, identical real `EG2` head):** `CONTRADICT` vs `CORROBORATE` shifted `P2b` by **`0.08927 ± 0.00711` L2** (`0.00000` when `--ablate-epistemic` is enabled). Ablating epistemic hurt every sequential holdout (`h_rel +0.0041`, `h_scope +0.0025`, `h_time +0.0067`).
2. **E1b (`af5065f`, *honest negative*):** Replacing fixed random `U, V` with train-only deflated alternating residual-aligned `U, V` (`P2b_ALIGNED`: `0.4935`) slightly **lost** to `P2a_FULL` (`0.4916`) and `P2b_RANDOM` (`0.4917`) due to small-`N` (`218`) overfitting. Kept `align_p2b_uv = false`.
3. **E2 & E2b (`99a9a9d` / `ec17e42`, *real `EG2` 38-prefix confirmation, fresh seed band `20262001..20262008`, `n=8`*):**
   - **Anisotropy trap caught:** Removing `EG2`'s shared `~0.79` cone via train-only `mu_z` exposed that `F2_ATTN_P2a` looked #1 on hash-derived orthogonal prefixes (`0.4673`) purely via mean-cone shrinkage; with **real `EG2` prefixes** it fell to dead last (`0.1009 ± 0.0167` std / `0.5057 ± 0.0546` cen).

| Arm (Confirm Band `20262001..20262008`, `n=8`, real `EG2` prefixes) | Std Overall (m±s) | Cen Overall (m±s) | `h_rel` | `h_scope` | `h_time` | `h_sswap` | `ss_acc` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `NO_MOTION` | `0.0936±0.0000` | `0.4381±0.0000` | `0.1460` | `0.1103` | `0.1542` | `0.0328` | `0.500` |
| `P0_SECANT` | `0.1557±0.0000` | `0.4914±0.0000` | `0.2555` | `0.2085` | `0.2662` | `0.0328` | `0.500` |
| `P2a_FULL` | `0.0926±0.0069` | `0.4480±0.0286` | `0.1418` | **`0.0835`** | `0.1577` | `0.0434` | `0.500` |
| `P2b_FULL` | `0.0951±0.0090` | `0.4577±0.0365` | `0.1431` | `0.0843` | `0.1600` | `0.0474` | `0.500` |
| **`P2g_GATED`** | **`0.0856±0.0002`** | **`0.4352±0.0013`** | **`0.1344`** | `0.0847` | **`0.1423`** | `0.0356` | `0.500` |
| `F2_ATTN_P2a` | `0.1009±0.0167` | `0.5057±0.0546` | `0.1416` | `0.0849` | `0.1533` | `0.0639` | `0.500` |
| `F2_ATTN_P2g` | `0.0873±0.0035` | `0.4414±0.0179` | `0.1351` | `0.0853` | `0.1441` | `0.0384` | `0.500` |

4. **E2c (`e86b4b5`, *critical honest control dissection of `P2g_GATED`*):**
   - `P2g_GATE_1.0` (`0.0950±0.0004` std / `0.4907±0.0030` cen) → **`P2g_GATE_FIXED_0.5` (`0.0858±0.0002` / `0.4355±0.0012`)** → `P2g_GATE_SHUFFLED` (`0.0858±0.0002` / `0.4364±0.0013`) → **`P2g_FULL` (`0.0856±0.0002` / `0.4352±0.0013`)**.
   - **Honest attribution:** **~97.5%** of `P2g_GATED`'s win (`35–45×` lower seed variance!) comes from **decoupling 256D semantic prediction from 704D overfitting + conservative step-size damping (`g ≈ 0.5`)**. The **learned 44D metadata gate adds a small, consistent, interpretable edge** (`-0.0002` std, `-0.0017` cen vs `GATE_FIXED_MEAN`, `-0.0013` on `h_scope` vs `GATE_FIXED_0.5`).
   - Top-10 learned gate weights were exclusively epistemic/scope signals (`tail.max_contradict +0.0171`, `tail.min_applicability -0.0162`, `slot.eff_applicability -0.0158`, `slot.sk_reported +0.0157`, `slot.sk_direct -0.0155`, `slot.contradict_mass +0.0155`), spontaneously ordering **`contradict=0.5820 > clean=0.5115 > corroborate=0.4965`** and **`REPORTED_CLAIM=0.5692 > RECORDING=0.5489 > DEPICTED=0.5347 > DIRECT=0.5121`** with **zero hardcoded rules**.

### 3.3 Live `continuum_v4_run` Results Across All 4 Nodes (`nonf=0, leak=0, silence_obs=0` Everywhere)
- **`lenobox` 7-arm ablations (`n=4`):** `abl_rel` zeroed `relation_route_hits` (`80→0`); `abl_epi` zeroed `revision_route_hits` (`82,659→0`); `frozen` held `p2_model_version=0`; `abl_hist` dropped `p1_scope_rejected` (`1,016→13`).
- **`lenobox` E5 (`n=4`):** **`sel_T0` vs `T1` (`ret_R1`)** confirmed `T1` habituation/branching cuts repetitive imagined steps **4.8×** (`23,876 → 4,952`), restores alternative branching (`0.0 → 0.5`), and boosts mode dispersion **5.8×** (`0.00052 → 0.00300`). `disp_D0` zeroed `d1_entries` (`0` vs `251`).
- **`m5` Metal `mod/rep/assoc/idx` (`n=4`):** `mod_fixed` zeroed `mod_rev` (`0` vs `291.25`), `rep_H0` zeroed `h1_dim` (`0` vs `16`), `rep_H1b_reg` yielded highest `alt_emitted` (`5.75`), and `idx_off` zeroed `rdv_centers` (`0` vs `186`) and suppressed alternatives (`0.0`).
- **`x299 cuda:0` law comparison (`n=4`):** `P2b` (`6,508` imag, `962` P1-rej), `P2a` (`6,078`, `1,000`), `P1` (`21,554`, `52`), `P0` (`26,995`, `3,714`) — all `p0/p1=0.3194`, `mver=3..4`, `rel_h=80`, `rev_h=85k..394k`.
- **`x299 cuda:1` `V4C2` held-out transfer (`parent_s20261223`):** `6/6` splits restored cleanly with `restore_transition_applied=true` and growing stores (`train_dev`: `296/296/28` → `holdout_relation`: `368/368/32`, `holdout_scope`: `336/336/31`, `holdout_time`: `324/324/28`, `holdout_suffix_swap`/`arm0`/`arm1`: `334/334/28`).
- **`x299 cuda:1` `n=4` sibling silence-intervention forks (`holdout_scope`, *honest near-null*):** `sibA_active` (`imag=766, d1=288, rdv=20.5, inh=0/4`) vs `sibB_inhibit` (`imag=767, d1=288, rdv=20.8, inh=4/4`) vs `sibC_downtime` (`imag=736, d1=288, rdv=19.5, inh=0/4`). Post-restore `P0/P1/P2` were `null` on the short 40-item `holdout_scope` (`sim_clock_ms_` reset vs `lifetime_ms=60,408/473,356`).

### 3.4 Stage 4 — Live `qwen4` Contextual Reading Organ & Observer-Only `I50` Appraisal
- **`contextual_reader.py` (`n=24` held-out C02 prefixes, strictly prefix-only):** `minimal` (`0` LLM calls) vs `contextual` (`qwen4`: `24` calls, `4` honestly logged errors, mean latency `2,269.8 ms`; inferred scopes: `UNKNOWN=11, FICTIONAL_WORLD=8, DEPICTED_MEDIA=2, RECORDING_ARCHIVE=2, REPORTED_CLAIM=1`).
- **`i50_appraisal.py` (`n=16` real committed native C02 forecasts from `sibA_active_s20261223/microscope_samples.jsonl`, strictly prefix-locked):** `observer_only` (`16` calls, `0` errors, `mean_plausibility=0.3137`, `mean_uncertainty=0.85`, `wall_ms=24,053.2 ms`) vs `sham` (`0` calls; `mean_abs_diff_vs_sham=0.245`). `qwen4` unloaded cleanly afterward.

---

## 4. Hardware Parity, Gen-2 Profiling & Thread Safety

- **Parity (`v4_test_c02_parity_ckpt`, verified on real hardware at `2a5731a`):**
  - `x299 cuda:1` (RTX 3060): `P2a=3.87e-7`, `P2b+H=1.57e-7`, `P1=2.38e-7` (`regs=128, spill=24B, occ=0.333`).
  - `x299 cuda:0` (RTX 3080 Ti): `P2a=3.87e-7`, `P2b+H=1.57e-7`, `P1=2.38e-7` (`regs=128, spill=24B, occ=0.333`).
  - `m5` Metal (real M5 Pro): `P2a=1.19e-7`, `P2b+H=1.64e-7`, `P1=1.64e-7`. Caught & fixed MSL `tanh()` NaN overflow on extreme `dt_ms` (clamped `[-20, 20]`) and unaligned `float4*` loads (`ModelWeightsPacket` offset `24 % 16 == 8`).
- **Gen-2 `F2` (704D) Stage Timing Comparison (`nt=8`, 30s live `c02:train_dev`, [gpu_scale_summary.json](campaign02_evidence/gpu_scale_summary.json)):**
  - **RTX 3080 Ti (`cuda:0`):** `3,393 items/s`, `kernel_ms=1,284.5 ms` (`0.235 ms/batch`), `host_prep_ms=1,848.1 ms`, `h2d=108.7 ms`, `d2h=49.4 ms`, `VRAM=49.1 MB`.
  - **M5 Pro Metal:** `406 items/s`, `kernel_ms=8,662.4 ms` (`1.502 ms/batch` — **6.4× slower kernel** due to scalar MSL dot loop after removing unaligned `float4*`), `host_prep_ms=760.9 ms` (**2.4× faster CPU prep on M5 Pro**), `h2d=5.7 ms`, `d2h=3.9 ms`, `alloc=49.8 MB`.
  - **`nt=64` live `p2_cos_error`:** RTX 3080 Ti `0.289648`, M5 Metal `0.289124`.
- **Real bugs caught & fixed during Campaign 02:** (1) `LogicalIdHash` duplicate (`0f6e50e`), (2) MSL `tanh()` NaN overflow & unaligned `float4*` (`ed98631`), (3) C02 slab delta sync (`3e0fd31`, `stale_hint_misses 90→0`), (4) stale refit loop (`3e0fd31`, `754→6` fits), (5) `RelationRecord`/`EpistemicRevision` world `act_id` remap (`2a5731a`, `relation_route_hits 0→80`, `revision_route_hits 0→87k..394k`), (6) `track_hint=0` & `SampleStore` track-credit cap (`0e56585`, `14→148` samples), (7) `capture_checkpoint_payload` `schema_version=2u→3u` (`743d1ad`), (8) C01's 3 `telemetry_json()` TSan warnings fixed (`0381ed2`).
- **Final ThreadSanitizer & Python Checks (`V4C2 schema=3`):** `TSAN_FINAL_EXIT=0`, **`TSAN_WARNINGS=0`** (periodic async checkpointing + live `telemetry_json()` polling + C02 `train_dev` + microscope); final restore smoke `RESTORE_OK: c02:holdout_scope transition=True scopes=101 nonf=0 leak=0`; `test_vivarium_inspect.py` `1/1 OK`; `test_c02_organ_and_corpus.py` `6/6 OK`.

---

## 5. Honest Limitations, Stop Reason & Next Recommendations

**Honest Limitations:**
1. Small corpus size (`train_dev=296`, `holdout_scope=40`) capped post-restore `holdout_*` commitment settlement and left `sibA` vs `sibB` vs `sibC` silence forks near-null.
2. `P2g_GATED` was discovered and rigorously validated in `apps/v4_eval_c02_alt_laws.cpp` / `v4_eval_c02_p2g_dissect.cpp` rather than yet integrated into `ModelWeightsPacket` / CUDA / Metal kernels.
3. Metal MSL kernel dropped ~6.4× throughput after removing unaligned `float4*` loads.
4. `contextual_reader.py` logged `4/24` parse/HTTP errors under `qwen4` (honestly counted; `0` errors on `i50_appraisal`).
5. `ss_acc = 0.500` across all arms confirms zero suffix leakage, not semantic suffix prediction from prefix alone.

**Stop Reason:** All Campaign 02 charter objectives achieved cleanly within the 4-hour envelope (~1h elapsed), leaving ample time for PI review.

**Recommended Next Steps:**
1. Integrate `P2g_GATED` (~2.8 KB/slot) into `ModelWeightsPacket` and test on **much larger `N` (10³–10⁴+)** multi-chapter narratives with longer-lived `sim_clock_ms_` continuity across restores and multi-hour silence interventions.
2. Pad `ModelWeightsPacket` header from 24 B to 32 B to restore 16-byte aligned `float4` vectorization in Metal MSL.
3. Wire live `contextual_reader.py` hints (tagged `origin_flags=bit0`) into a controlled native-only vs contextual-organ vs sham comparative study after native-only baselines are established on the larger narrative stream.
4. Once meaningful days-long individuals exist, design durable cross-generation migration (`V4C2 -> V4C3`).
