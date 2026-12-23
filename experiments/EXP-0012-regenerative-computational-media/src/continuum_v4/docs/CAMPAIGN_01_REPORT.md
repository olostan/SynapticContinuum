# SynapticContinuum V4 — Developmental Campaign 01 Report (Issue #97)

- **Branch:** `feat/v4-dev-campaign-01` (from pinned `main` `5445731`, merging PR #96 head `69de66f65004fbb8497194a16f790c15b47487f7`)
- **Final Tested SHA:** `e1cca05162ffc8164a0d6b1dcb6dc590ac873a34`
- **Campaign Envelope:** Wall-clock `2026-12-22 15:12 PST` → `~17:40 PST` (**~2.5 hours wall-clock**; **~3.4 aggregate compute-hours** across `x299`, `m5`, and `lenobox` parallel cohorts + builds/regressions).
- **Status:** **READY FOR V4 DEVELOPMENTAL CAMPAIGN 01 REVIEW** (single integrated PR against `main`; **not merged**).

> **Epistemic boundary:** This campaign evaluates mechanisms, causal continuity, hardware scaling, and longitudinal dynamics in Continuum V4 + Vivarium. It does **not** claim mature cognition, free will, subjective experience, or that external nearest-neighbor labels are literal thoughts.

---

## 1. Executive Summary — What Improved, What Did Not, and What We Learned

### What Improved (Verified)
1. **Richer Prospective Experience (`v4_world_dev_c01_eg2.bin`, 384 items):** Encoded offline on `m5` using cached `mlx-community/embeddinggemma-2-8bit@7505ef2f` (zero downloads, SHA256 `ac06446a5c196220eb06d88f1c1452d485418a2f415d8245adf2e1da768d8a6a`, verified identical on `x299`, `m5`, `lenobox`; `0..127` legacy parity `1.0`). Adds `HIGH_FRICTION` and `REVERSE_GRAVITY` regimes, disjoint `train_dev` / `holdout_combo` / `holdout_episode` / `holdout_regime` / `holdout_xling` splits, and multi-track scaling (`64/256/1024+`). Compared with the legacy 128-item fixture (`m5_legacy_5m`: `bs_p50/p95/max = 1/3/16`, `idle=86.7%`, `obs=517`, `cold_recalls=0`), C01 64-track runs sustained **`bs = 65–66/67/68`**, **`idle = 0.02%–13.9%`**, **`obs = 37k–301k`**, **`cold_recalls = 47k–211k`**, and **`active_regime_models = 7–8`**.
2. **Compact H2D / Staging Across CUDA & Metal (`gpu-d`):** Stripped unused 9,216 B (**82.5%**) inline fallback vectors from `PreparedContextItem` (`11,176 B`) with zero ABI breakage (`common/v4_batch_abi.hpp` untouched), zero atomics, and 100% parity: **5.59× fewer staging bytes (`45.78 → 8.19 MB`)**, **2.03–2.04× lower VRAM/unified allocation**, **`cuda:0 B=4096`: 5.55× faster H2D / 2.77× total (`1.53M/s`)**, **`cuda:1 B=4096`: 5.52× faster H2D / 2.38× total (`1.00M/s`)**, **`m5 metal B=4096`: 1.20× total (`1.52M/s`)**. Fixed Metal `evaluated_candidates` (`0 → 48,456`) and Metal `d2h_ms` timer (`70,757ms → 0.998ms` pure copy-out memcpy).
3. **Learner & Context-Prep Bottleneck Fixes (`laws-b`):** Fixed specialist regime acceptance, `ROLLBACK_LAW` family inference/tracking, `GeometryProfile` per-frontier copy (`-20.8% host_prep`/item, `+20.4%` throughput), 256-track evidence queue burst overflow (`lane_drops: 769 → 0`, `P2: 0.3884 → 0.2129`), and bit-exact `LearnerRidge` `mat_base`/`rhs_base` precomputation across `kLamGrid[5]` (eliminating 4/5 of normal-matrix builds).
4. **Live Stateful Semantic Organ (`qwen3` + real `EG2`) & Resilience (`organ-c`):** Silence gate strictly disabled external semantic queries during sensory silence (`0` external dispatches across every silence window) while preserving internal episodic recall and endogenous continuation. Healthy query success rate **81.2%–89.5%** (Wave 3A: `81/92`, Wave 3C: `56/69`, `val2m`: `34/38`, Phase 4a: `137/148`). Survived both an unplanned remote EOF outage (Wave 3B: 47 connection errors absorbed cleanly) and a controlled 30s stop/restart outage (Phase 4a: recovered and resumed 7/7 immediately, `137` feedback `APPLIED`). Sham feedback control (`--feedback-mode sham`) verified (`56 QUEUED`, `56 REFUSED/sham_control_no_update`, `0` sent).
5. **Longitudinal Observatory, SSE, Causal Traces & Checkpointing (`obs-e`):** Read-only API expanded `80 → 130` metrics (`POST → 405`), live embedded UI (`UI_HTTP=200`) + SSE (`/api/v1/events`, `473,947 B` across all 5 event types), 12TB HDD absence honestly surfaced (`storage_tier.cold_hdd_attached=false`), observer overhead **`+0.13%` submitted / `+0.48%` committed**, real `.v4c` checkpoint rotation (`ckpt_prev.v4c` `110 MB` + `ckpt_latest.v4c` `107 MB`, `0` failures), isolated `vivarium fork` + `semantic_organ fork-state`, and **restore continuity after `150s` downtime onto `holdout_regime` with `P2=0.1657 < P0=0.1871 < P1=0.2266`**.
6. **Live Law Ramp & Modulation Consumption:** `install_law` (`C1`, `CONTEXT`) → `ramp_law` (`target_prob=0.5`) → `rollback_law` causally influenced **`73 batches / 4,868 items`** (Wave 3C) and **`28 batches / 1,820 items`** (Phase 4a) before halting cleanly on rollback (`law_ramp_rollback_count=1`, `law_ramp_state="rolled_back"`).

### What Did Not Improve / Honest Nulls & Limitations
- **Aggregate 5m `P2` accuracy under external semantic organ (null):** Same-host `x299 cuda:1` 3-way (`seed=71101`, 5m) showed virtually identical `P2` (`0.2200` organ_on* / `0.2242` sham / `0.2211` organ_off). The causal difference observed was endogenous inquiry (`g_internal_triggers = 9 / 25 / 0`), not short-horizon vector prediction accuracy.
- **Long-run cumulative `P2` vs `P0` under high burst drops / contradiction load:** In Wave 3A (15m, pre-`83c8271`), `P2` (`0.257–0.269`) trailed `P0` (`0.200`) because `59.3%` of clean samples fell in the untrained first 30s while `learn_ms=445.9s` starved evidence draining (`53,097 lane_drops`). Even post-`83c8271` over 35m (`c01_long_cuda1`, `43,767 lane_drops`), cumulative `P2=0.2981 > P0=0.1988`; on `m5` `holdout_regime` (5m, `lane_drops=0`, `701 contradictions`), `P2=0.2654 > P0=0.1951`. By contrast, `lenobox` `holdout_combo` (`P2=0.1859 < P0=0.1979`), `c01_val2m_cuda1` (`P2=0.1649 < P0=0.2129`), and restored `holdout_regime` (`P2=0.1657 < P0=0.1871`) all beat `P0`.
- **`P1` multi-track displacement amplification:** `P1` degraded from `0.305` (legacy) to `0.628–0.896` on multi-track C01 because `v4_eval_p1` scales `(y_i - z_i)` by `clamp(horizon_ms / cand_dt_ms, 0.25, 4.0)` across cross-track/conflicting-regime neighbors with small `cand_dt_ms`.
- **CPU-bound integrated runtime:** GPU compute (`h2d+kern+d2h`) is **`< 1%`** of wall time at all tested natural scales (`0.8%` at 64, `0.5%` at 256, `0.26%` at 1024 tracks).
- **Zero `E0` outward expressions:** `e0_attempts=0` across all Campaign 01 runs (`e0_withheld` `66–1,497`).
- **Missing per-occurrence links in microscope & refusal reason propagation:** `specific_evidence=null` on all 66/66 Phase 4a microscope samples; client-side `organ_events.jsonl` logged `reason=None` on refusal events (exact reasons preserved in server-side `organ_*_diag.jsonl`).

---

## 2. Fleet, Leases, Checksums & Reproducibility

| Host | Hardware | Campaign Lease & Active Services | Scratch Root |
|---|---|---|---|
| `x299` | i9-10920X (12c/24t), 62 GiB RAM, RTX 3080 Ti (`cuda:0`), RTX 3060 (`cuda:1`) | `llama-server` (PID `2300036`, `qwen3` on `127.0.0.1:8080`) **untouched** (~10.4 GiB `cuda:0` / ~9.7 GiB `cuda:1`). V4 clamped: `cuda:0 <= 1.0 GiB`, `cuda:1 <= 1.5 GiB`. | `/mnt/work/v4_scratch/campaign01/` |
| `m5` | Apple M5 Pro (18c, 64 GiB unified, Metal) | `<= 4 GiB` unified. Hosts cached `mlx-community/embeddinggemma-2-8bit@7505ef2f` + V4SO/1 `semantic_organ` (`127.0.0.1:18741`, SSH tunnel `-L 18741 -R 18080`). | `~/v4_scratch/campaign01/` |
| `lenobox` | Ryzen 5 PRO 5650GE (12t, 30 GiB RAM) | `<= 8 GiB` RAM, `<= 8` threads (no `zlib1g-dev`). CPU reference & ablations. | `~/v4_scratch/campaign01/` |

- **12TB HDD check (detect-only):** Absent on `x299` (`lsblk`: `sda1` 954G `/mnt/data`, `nvme0n1p1` 938G `/mnt/work`, `nvme1n1` 238G `/`). No OS changes made.
- **Fixtures:** Legacy `v4_world_eg2.bin` (`n=128`, SHA256 `b7a0ddcc105ab6ea8d4d00e0b7a95dff64cf4b96172126dd09bffa5c71c2be20`); Campaign 01 `v4_world_dev_c01_eg2.bin` (`n=384`, SHA256 `ac06446a5c196220eb06d88f1c1452d485418a2f415d8245adf2e1da768d8a6a`, manifest `configs/v4_world_dev_c01_manifest.json`, generator `tools/extract_v4_world_dev_c01_eg2.py`).
- **Model identities:** Embedding organ: `mlx-community/embeddinggemma-2-8bit@7505ef2f` (profile fingerprint `79708badeb53239476c1ffab0a2a5fd1b45418b53eab8f69ea85d9c083968ee7`); LLM organ: `qwen3` (`Qwen3-30B-A3B-Q4_K_M.gguf` via `x299` `llama-server`).

---

## 3. Experimental Matrix & Prospective Results

Every run below finished with `finite_ok=true`, **`leaked_rejected=0`**, **`nonfinite_rejects=0`**, and **`silence_obs_ingested=0`**.

| Run ID (Host/Backend, Dur, Seed, SHA) | Split / Mode | `obs` / `comm` | `bs` p50/p95/max | `P0` / `P1` / `P2` | `clean`/`cens`/`contra` | `cold_rec` / `dorm_rev` | `organ` (q/r/ref/to) | `g_int` / `drops` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `baseline_cuda1_60s` (`main` `5445731`, 60s, `70101`) | legacy 128 | `106` / `30,744` | `~4.4 avg` | `0.180`/`0.297`/`0.148` | `127`/`6`/`12` | `0` / `102` | `5/5/0/0` (episodic) | `0` / `0` |
| `c01_val2m_cuda1` (`4cd9a3d`, 120s, `70201`) | `train_dev`, organ real | `16,141` / `85,285` | `66/66/66` | `0.213`/`0.310`/`0.165` | `1,121`/`68`/`14` | `0` / — | `38/33/4/0` | `8` / `13,692` |
| `c01_p3_organ_on_15m` (`07efe85`, 900s, `71001`) | `train_dev`, organ real | `122,008` / `111,942` | `66/67/68` | `0.203`/`0.727`/`0.257` | `9,700`/`719`/`93` | `99,408` / `267` | `92/81/11/0` | `19` / `53,097` |
| `c01_p3_organ_off_15m` (`m5`, 900s, `71001`) | `train_dev`, no-organs | `121,873` / `175,522` | `65/65/68` | `0.200`/`0.704`/`0.269` | `44,081`/`2,817`/`807` | `211,362` / `257` | `0/0/0/0` | `0` / `3,840` |
| `c01_p3_ablate_hist_15m` (`lenobox`, 900s, `71001`) | `train_dev`, `--ablate-history` | `122,107` / `141,280` | `65/67/67` | `0.171`/`0.748`/`0.315` | `23,579`/`1,285`/`292` | `104,242` / `295` | `0/0/0/0` | `0` / `37,322` |
| `c01_p3b_organ_on_5m` (`e1cca05`, 300s, `71101`) | `train_dev`, organ real* | `37,320` / `96,589` | `66/67/67` | `0.202`/`0.805`/`0.220` | `13,943`/`842`/`212` | `46,888` / `330` | `63/13/50*/0` | `9` / `12,126` |
| `c01_p3b_legacy_5m` (`m5`, 300s, `71101`) | legacy 128, no-organs | `517` / `51,325` | `1/3/16` | `0.173`/`0.305`/`0.131` | `827`/`36`/`90` | `0` / `163` | `0/0/0/0` | `0` / `0` |
| `c01_p3b_holdout_combo_5m` (`lenobox`, 300s, `71101`) | `holdout_combo` | `37,353` / `114,721` | `66/67/67` | `0.198`/`0.821`/`0.186` | `20,400`/`1,096`/`387` | `51,671` / `292` | `0/0/0/0` | `0` / `7,601` |
| `c01_p3c_organ_sham_5m` (`e1cca05`, 300s, `71101`) | `train_dev`, organ sham + ramp | `37,270` / `101,180` | `66/67/67` | `0.199`/`0.896`/`0.224` | `13,436`/`816`/`217` | `93,956` / `659` | `69/56/13/0` | `25` / `11,250` |
| `c01_p3c_holdout_regime_5m` (`m5`, 300s, `71101`) | `holdout_regime` | `37,350` / `123,014` | `66/67/67` | `0.195`/`0.830`/`0.265` | `31,507`/`2,410`/`701` | `88,576` / `314` | `0/0/0/0` | `0` / `0` |
| `c01_p3c_ablate_ctx_5m` (`lenobox`, 300s, `71101`) | `train_dev`, `--ablate-context` | `36,746` / `121,465` | `65/66/66` | `0.201`/`0.813`/`0.293` | `20,174`/`1,314`/`399` | `100,743` / `130` | `0/0/0/0` | `0` / `6,696` |
| `c01_p3d_organ_off_5m` (`e1cca05`, 300s, `71101`) | `train_dev`, no-organs | `37,365` / `102,314` | `66/66/66` | `0.201`/`0.783`/`0.221` | `13,545`/`819`/`252` | `59,484` / `341` | `0/0/0/0` | `0` / `12,082` |
| `c01_long_cuda1` (Phase 4a, 2100s, `72001`) | `train_dev`, real + outage + ramp | `300,806` / `145,449` | `65/66/68` | `0.199`/`0.765`/`0.298` | `17,918`/`1,353`/`232` | `108,178` / `405` | `148/137/11/0` | `38` / `43,767` |
| `c01_ckpt_parent` (Phase 4b, 600s, `72101`) | `train_dev`, ckpt + UI/SSE | `83,956` / `106,255` | `66` p50 | `0.201`/`0.628`/`0.232` | `13,177`/`1,017`/`255` | `60,721` / `176` | `70/67/3/0` | `11` / — |
| `c01_ckpt_fork` (Phase 4b, 120s, `72201`) | `holdout_combo`, fork | `9,228` / `7,775` | `65` p50 | `0.180`/`0.505`/`0.198` | `71`/`0`/`0` | `13,124` / `0` | `47/43/0/1` | `0` / — |
| `c01_ckpt_parent` **restore** (4c, 600s, `72101`) | `holdout_regime`, +150s down | `84,448` / `18,375` | `1` p50 | `0.187`/`0.227`/`0.166` | `763`/`0`/`0` | `28,697` / `68` | `63/59/0/1` | `0` / — |

\*`c01_p3b_organ_on_5m` lost remote `semantic_organ` after query #17 (`13 OK`, `3 insufficient_corpus_relevance`, `1 eof`, `46 Connection refused`, `1 BUSY`) — handled gracefully with zero hangs/crashes.

---

## 4. Diverse Native Causal Sequences (`c01_long_cuda1`, Phase 4a)

Full excerpt saved at `/mnt/work/v4_scratch/campaign01/logs/phase4a/causal_traces_c01_long.md` (`n=66`, `OBSERVED_REPORT=32`, `IMAGINED=34`, `in_silence=3`, `has_alt=11`, `history_truncated=1`, `narrow_margin(<0.015)=12`, `history_vectors_dropped=0`, `specific_evidence=0/66`, `literal_thought=false`):

1. **`ActId=1:17` (`TrajId=1:18`, `t=0ms`, `OBSERVED_REPORT`, `max_public_release_seq=1`)**: Root observation, 0 parents, exact EG2 anchor hit (`cos=1.0000`, margin `0.0828`, `"A wooden toy car rests motionless..."`).
2. **`ActId=1:163` (`TrajId=1:135`, `t=303ms`, `IMAGINED`, `max_public_release_seq=29`)**: Early continuation (`M6 rev=3`), 6 material parents (`1:17`, `1:133`, `1:130` × primary/extra + `p1_contributor`), 6 context slots (`OWN`, `OLDER_ANCHOR`, `A1_PRIMED`, `GROUP`), top anchor `cos=0.7202` (margin `0.1350`).
3. **`ActId=1:444865` (`TrajId=1:443057`, `t=307,347ms`, `IMAGINED`, `has_alt=True`, `profile=1:351129`)**: Captured under the **live ramped shadow profile `1:351129`**, active **`M6 mod_m=[-0.020, 0.108, 0.037, 0.126, 0.009, 0.234]` (`rev=848`)**, `max_public_release_seq=48003`, 8 context slots including **`COLD_SUMMARY` + `A3_BRIDGE` + `A1_PRIMED` + `ANN`**, genuine anchor ambiguity (`cos=0.8994` vs `0.8902`, **margin `0.0092`**).
4. **`ActId=1:612316` (`TrajId=1:606353`, `t=688,194ms`, `IMAGINED`, `in_silence=True`, `history_truncated=True`)**: Deep 8-step truncated history inside sensory silence locked at `max_public_release_seq=94048`, `COLD_SUMMARY` + `ANN` context, ambiguous top anchors (`cos=0.1516`, margin `0.0067`).
5. **`ActId=1:605966` (`TrajId=1:605939`, `t=627,532ms`, `IMAGINED`, `in_silence=True`)**: Pure endogenous silence-window continuation (`max_public_release_seq=94048`), 8 material parents, ambiguous anchor (`cos=0.4714`, margin `0.0045`).
6. **`ActId=1:619073` (`TrajId=1:618369`, `t=748,826ms`, `IMAGINED`, `in_silence=True`)**: Silence-window branching/high-ambiguity (`max_public_release_seq=94048`), 3-step history (`Δ2400ms`, `Δ2394ms`), very low cosine (`0.0949`, margin `0.0016`).

**Full 4-Phase Async Organ Chain (`intent_id=1:42088`):**
- `ev:5` `t=3805ms` `dispatch` (`PENDING`, reason=`g_internal`, `traj=1:41626`, `src_act=1:41808`)
- `ev:13` `t=6931ms` `response` (`OK`, latency=`3130.28ms`)
- `ev:14` `t=6931ms` `resume` (`OK`, `committed_and_resumed`, `group=1:70938`, `result_acts=['1:70937','1:70939','1:70940','1:70941']`)
- `ev:15` `t=6931ms` `feedback` (`QUEUED`, `context_cue_feedback`, `src_act=1:70937`)
- `ev:23` `t=10181ms` `feedback` (`APPLIED`, `applied_weak_salience`, `src_act=1:70937`)
*(Server-side `organ_long_diag.jsonl`, `n=147`: `137 STATUS_OK (0)`, `8 insufficient_corpus_relevance`, `2 model_unknown`.)*

---

## 5. Live Law Ramp, Organ Resilience, Restore & Fork Proof

- **Live Law Ramp & Rollback (`c01_p3c_organ_sham_5m`):** `t=45s` `rev=0, state=idle, batches=0, items=0` → `t=105s` `rev=2, state=complete, progress=1, batches=73, items=4,868` → `t=250s` `rev=3, state=rolled_back, rollback_count=1, batches=73, items=4,868` (consumption halted on rollback). Repeated in Phase 4a (`28 batches / 1,820 items`, `rb=1`).
- **Restore & Fork Continuity (Phase 4b/4c):** `parent_10m` (`lt=597,763`, `d1=883`, `a3=16,384`, `regimes=8`) saved `ckpt_latest.v4c` (`114.4 MB`, `2` write-credit skips, `0` failures). `semantic_organ fork-state` created isolated `v4_fork` SQLite backup; `vivarium fork --parent-id c01_ckpt_parent --child-id c01_ckpt_fork_check --use-latest` recorded parent SHA256 `9371b097...`; `fork_2m` ran cleanly on `holdout_combo` (`lt=723,867`). After **`150s` intentional downtime**, restored `c01_ckpt_parent` continued onto `holdout_regime` (`lt=1,353,879`, `sim_ms=779,502`, `d1=1,005`, `a3=16,384`, `regimes=8`, **`P2=0.1657 < P0=0.1871 < P1=0.2266`**, `ckpt_prev.v4c` `110 MB` + `ckpt_latest.v4c` `107 MB`, `0` failures).

---

## 6. GPU Efficiency, Scale & Bottleneck Report (`07efe85` / `d76e610`)

### Matched `bench_v4_scale.py --ab-compact` (`v4_world_dev_c01_eg2.bin`, `P1_T1`, 100% parity)
| Target | `B` | H2D old→new | Total old→new | Speedup | Bytes old→new | Ratio |
|---|---:|---:|---:|---:|---:|---:|
| `x299 cuda:0` (3080 Ti) | 128 | `0.190→0.039ms` | `0.284→0.127ms` | **2.24×** | `1.43→0.26 MB` | 5.59× |
| `x299 cuda:0` (3080 Ti) | 512 | `0.742→0.136ms` | `0.980→0.373ms` | **2.63×** | `5.72→1.02 MB` | 5.59× |
| `x299 cuda:0` (3080 Ti) | 4096 | `5.746→1.035ms` | `7.406→2.671ms` | **2.77× (`1.53M/s`)** | `45.78→8.19 MB` | 5.59× |
| `x299 cuda:1` (3060) | 128 | `0.222→0.045ms` | `0.361→0.178ms` | **2.03×** | `1.43→0.26 MB` | 5.59× |
| `x299 cuda:1` (3060) | 512 | `0.864→0.161ms` | `1.255→0.546ms` | **2.30×** | `5.72→1.02 MB` | 5.59× |
| `x299 cuda:1` (3060) | 4096 | `6.856→1.238ms` | `9.726→4.079ms` | **2.38× (`1.00M/s`)** | `45.78→8.19 MB` | 5.59× |
| `m5 metal` (M5 Pro) | 128 | `0.026→0.008ms` | `0.191→0.195ms` | 0.98× | `1.43→0.26 MB` | 5.59× |
| `m5 metal` (M5 Pro) | 512 | `0.177→0.074ms` | `0.504→0.396ms` | **1.27×** | `5.72→1.02 MB` | 5.59× |
| `m5 metal` (M5 Pro) | 4096 | `1.749→1.343ms` | `3.252→2.700ms` | **1.20× (`1.52M/s`)** | `45.78→8.19 MB` | 5.59× |
| `x299 cpu` | 4096 | `0` | `47.436ms` (`86.3k/s`) | ref | `0` | — |
| `lenobox cpu` | 4096 | `0` | `37.357ms` (`109.6k/s`) | ref | `0` | — |

### 15s Integrated Natural-Track Probes (`x299 cuda:1`, `train_dev`, `seed=70501`)
| `n_tracks` (`bt`/`mf`) | `sub` | `bs` p50/p95/max | `host_prep` | **GPU (`h2d+kern+d2h`)** | `learn` | `lane_drops` | VRAM | `P2` vs `P0` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 (64/128) | 63,808 | 65/65/66 | 9,324.5ms | **123.3ms (0.8%)** | 4,028.4ms | 0 | 45.8 MB | **0.175 < 0.248** |
| 256 (256/512) | 61,603 | 262/263/264 | 9,930.9ms | **78.2ms (0.5%)** | 10,554.4ms | 723 | 105.3 MB | **0.212 < 0.244** |
| 1024 (256/1024) | 35,286 | 260/264/264 | 2,376.2ms | **38.7ms (0.26%)** | 9,103.4ms | 17,466 | 203.2 MB | 0.282 > 0.269 |

**Next limiting factor:** CPU-side `host_prep` (`rdv_shortlist` 37.5%, `a1_a3` 22.1%, `h_proj` 16.1%, `a2_d1` 14.9%, `walk_own` 6.2%, `grp_hist` 2.7%, `f1_base` 0.5%) and learner-thread burst contention — **76×–127× larger than GPU time**.

---

## 7. Storage, Thermal, Observer Overhead & Live API/UI Report

- **Storage write rates:** Run logs (`telemetry.jsonl`, `microscope_samples.jsonl`, `organ_events.jsonl`): `~2.8–3.4 KiB/s` (**`~0.24–0.29 GB/day`**; `c01_long_cuda1` 35m = **`5.7 MB`** total). Checkpoints (`107–114 MB` `.v4c`): bounded by `5 GB/day` SSD wear-credit bucket (`ckpt_write_rate_bps = 186–271 KiB/s`, `ckpt_failure_count=0`).
- **Thermals (`x299`):** `cuda:1` peaked at `54.7°C` (96% util mid-Phase 4a) and cooled to `44.7°C` post-run; `cuda:0` untouched (`36–45°C`, 0%).
- **Observer overhead (`seed=71201`, 2m `x299 cuda:1`):** `submitted: 97,088` (off) vs `97,213` (on, **`+0.13%`**); `committed: 86,647` (off) vs `87,067` (on, **`+0.48%`**).
- **Live Read-Only API & UI (`serve-api --observatory`):**
  - `GET /` → **`HTTP 200`** (embedded React Observatory UI; note `vivarium/observatory/node_modules` absent on `x299`, so UI JSX/TS edits were type/code-reviewed without fresh Vite rebuild).
  - `GET /api/v1/health` → `read_only: true`, `storage_tier.cold_hdd_attached: false`.
  - `GET /api/v1/metrics/catalog` → **`130` metrics** (up from 80).
  - `GET /api/v1/events` (SSE) → **`473,947 B` / 56 lines**, all 5 types (`health`, `metrics_delta`, `microscope_sample`, `organ_event`, `snapshot`).
  - `POST /api/v1/control` → **`HTTP 405`** (strictly read-only).

---

## 8. Final Scoped Regressions (`e1cca05162ffc8164a0d6b1dcb6dc590ac873a34`)

- `v4_suite --gate all`: **`x299 cpu` 29/29**, **`x299 cuda:1` 29/29**, **`x299 cuda:0` 29/29**, **`m5 metal` 29/29**, **`lenobox cpu` 29/29** (**145/145 PASS**).
- `v4_test_dev_world_c01`: **12/12 PASS (0 failures)**.
- `v4_test_semantic_organ`: **5/5 PASS**.
- `go test -race ./...` (`vivarium/`): **PASS**.
- `test_semantic_microscope.py` (`x299` venv): **8/8 OK**.
- `test_semantic_organ.py` (`m5` venv): **OK (skipped=1 — no persistent tunnel)**.
- **Fleet verified clean:** zero lingering `continuum_v4_run`, `serve-api`, or `semantic_organ` processes on `x299`, `m5`, or `lenobox`; `llama-server` PID `2300036` untouched.

---

## 9. Recommended Next Experiments
1. **Per-regime / cross-track gated `P1` displacement:** Gate `v4_eval_p1` candidates on compatible track/regime context and cap `horizon_ms / cand_dt_ms` amplification to diagnose the `0.63–0.89` multi-track `P1` spike.
2. **Parallelize / shard `host_prep` & learner ingestion:** Move read-only `rdv_shortlist` + `a1_a3` + `a2_d1` prep to a bounded worker pool and add an async sliding-window (`recent_p0/p1/p2_cos_error`) metric alongside cumulative means.
3. **Link per-occurrence `specific_evidence` & refusal reasons:** Populate exact evidence IDs inside `microscope_samples.jsonl` and copy server refusal reason tokens into client `organ_events.jsonl`.
4. **Rebuild Observatory `dist/` bundle** once `npm` install is authorized/cached so the updated UI components (`OverviewTab`, `LawsModTab`, `FleetHealthTab`, `MicroscopeDrawer`) ship inside the embedded binary.
