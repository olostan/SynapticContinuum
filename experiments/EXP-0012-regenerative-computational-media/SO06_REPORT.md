# EXP-0012 SO-06 — Scientific Report: Advancing the Autonomous Continuum Across S2–S6 on a 3-Node Heterogeneous Compute Fleet

- **Overall Status:** **`READY FOR SCIENTIFIC OBJECTIVE REVIEW`**
- **Charter:** `olostan/SynapticContinuum#56` (8-hour autonomous campaign; owner-amended soft heavy cutoff `10:00:00 PST` / `18:00:00Z` after temporary M5 Pro pause for owner work; closed out cleanly at `~05:55 PST` / `13:55Z`, `~5h 40m` elapsed, zero deadline overruns)
- **Infrastructure Reference:** `olostan/SynapticContinuum#55` (portable CUDA `sm_89` backend + SSH remote runner + 3-node lease & telemetry)
- **Accepted Base `main` SHA:** `c7fcd7aab3acbcbfb04f6b04b391a95bac3132e1` (SO-05 PR #54 merged; **0 bytes diff** across all frozen SO-01..SO-05 specs, sources, and raw data)
- **Branch / PR:** `experiment/exp-0012-so06-autonomous-continuum` / PR `#57`
- **Prospective Freeze Checkpoints (all committed & pushed prior to executing sealed holdout roots):**
  - **Freeze #1 (`84e2b05`):** `SO06_SPEC_W1.md` — Wave 1 untouched roots `106001..106008` (`W1-A..W1-E`)
  - **Freeze #2A (`c355f03`):** `SO06_SPEC_W2_CUDA.md` — Wave 2 untouched roots `106101..106108` (`W2-A`, `W2-B`)
  - **Freeze #2B-rev (`e7b2132`):** `SO06_SPEC_W2B_S4CUDA.md` — `N=65,536` CUDA S4+S2 (`W2-D`, CLI seed flags only, 0 physics changes)
  - **Freeze #2C-rev (`7d74b9d`):** `SO06_SPEC_W2C.md` — S3 Late Language Attachment (`W2-C`) & S6 Domain #2 Text (`W2-E`, CLI seed flags only, 0 physics changes)
  - **Freeze #2F (`7d46e1f`):** `SO06_SPEC_W2F.md` — Cross-Session 2-Hop S6 v2 + `Qwen3-0.6B` (`W2-F`)
  - **Freeze #2G (`0f55b9f`):** `SO06_SPEC_W2G_UNIFIED_G2.md` — Unified G2a+G2b+G2c (`W2-G`)
  - **Freeze #2H (`105b809`):** `SO06_SPEC_W2H_METAL262K.md` — `N=262,144` M5 Pro Metal GPU (`W2-H`)
- **Programmatic Verification & Manifest:** Every sealed metric below is programmatically recomputed from raw JSONs by [so06_analyze.py](so06_analyze.py) into [so06_tables_generated.md](runs/so06_w2_holdout/so06_tables_generated.md), with full SHA-256 provenance in [so06_manifest.yaml](so06_manifest.yaml) (**0** files `> 1 MiB` under `runs/so06_*`).

---

## 1. Executive Summary & Stage-Gate Readiness (`ROADMAP.md`)

Across **23 prospectively frozen sealed holdout suites** (`16 FULL PASS`, `7 PARTIAL / HONEST NEGATIVE`, `0 PENDING`) executed on untouched roots (`106001..106008` in Wave 1; `106101..106108` in Wave 2) across **3 heterogeneous compute nodes** (Apple M5 Pro CPU + Metal 4 GPU, Gamian RTX 4050 `sm_89` CUDA, Lenobox Ryzen 5 PRO 12T CPU), SO-06 closed the primary SO-05 bottlenecks in S2 and established the first sealed causal bridges across **S3, S4, S5, and S6**:

| Roadmap Stage / Gate | SO-06 Verdict (Named Law / Scope) | Practical Behavior Enabled | Remaining Causal Gap (Explicitly Disclosed) |
|---|---|---|---|
| **S1 / G1** | **`PROVISIONAL PASS`** (unchanged; verified to `262k` & `10k` silent steps) | Zero-runaway endogenous 2D torus up to `262,144` nodes (`67.1M` plastic synapses/arm) and `10,000` unprompted silent steps (`idle_pa` stationary `0.035 -> 0.033`). | Late-horizon (`5k..10k` idle) slow `trans_intact` drift (`92% -> 64%`) and polysynaptic spread beyond core `ens[0]->ens[2]`. |
| **S2 / G2** | **`PASS` within decoupled scope (`SO06_Endo2Comp` G2a/b `16k..262k` + `SO06_EndoInit_PoolG_v2` G2c `65k`); `OPEN` for single-medium unified `G2a+G2b+G2c`** | **Zero host bumps (`idle_sw == 0`)**, non-destructive endogenous synthesis (`trans 87.9–94.1%` retained vs SO-05 `v11` `-63..-86%` loss), `100%` direct `A->C` edge lesion elimination (`lesAC < 0`), intact-world latency speedup (`early > NO_IDLE`), 3-chain simultaneous capacity at `65k` (`W2-A2` PASS, `W2-A1` `22/24` chains positive), and zero-external-controller `Pool_G` initiative (`W2-B1/B3` PASS, `P3` #1 explored, `+41.3%` over `UniformRandom`). | **Unified `G2a+G2b+G2c` remains OPEN (`W2-G` FAIL `cutB=-0.0794`; `v2/v3` failed to beat `SHAM_IDLE`)** due to `NoisyTV -> Rest` warm-trace interference & `Pool_G` dwell variance; `W2-B2` `WE_ONLY_SWAP` (`+10.33 pp` swing, `4/8 > 0`) missed the `>0` mean & `+15 pp` floor at `65k`. |
| **S3 / G3** | **`PASS` within stated scope (`SO06_S3_Perception` & `so06_s3_late_naming`)** | Two real frozen modalities (`BAAI/bge-small-en-v1.5` text + `openai/clip-vit-base-patch32` Vision→Text, separate `[img,0]/[0,txt]` channels, zero word-node mappings) beat encoder-only & 1-step baselines on unseen 2-hop chains (`WT 0.000 diff`), steer endogenous `Pool_G` decisions (`WE_ONLY_SWAP` `6/8` default & `3/4` noisy perm-rev), and demonstrate **"Experiences Precede Words" & "Late Language Attachment"** (`W2-C`: `INTACT=0.993`, `+5.9 pp > NO_IDLE/SHAM`, `+66.3 pp > NO_PRELINGUISTIC`). | In `W1-C1` `text_bge_small`, `INTACT_IDLE` (`0.625`) < `NO_IDLE` (`0.760`), and `CLIP` ties at `1.000` (ceiling); idle advantage in S3 is specifically demonstrated in `W2-C` late naming (`+5.9 pp`). |
| **S4 / G4** | **`PASS` within stated scope (`SO06_S4_Education` `8k/16k/65k`, `M1` & real `Qwen3-0.6B` `M2`)** | Real `CLIP` + real local `Qwen/Qwen3-0.6B` (`TQ_P2=0, TQ_P3=0, idle_sw=0`): retains valid teacher knowledge, overturns confidently false teacher priors (`B_D2 = 1.000`), and **uses endogenous silent waves to synthesize unseen 2-hop `A'->C'`** (`W1-D1/D2` 100% PASS; `W2-D` `65k` `M1` PASS `A_All=0.712 +30.9pp`, `M2 A_All=0.760 +26.4pp`), crushing `NO_IDLE`, `CONSOL_ONLY_NOWAVE`, `SHAM_IDLE`, `Passive-kNN`, `Recency-kNN`, and `Online-Linear/MLP`. | `W2-D` `65k M2` `B_All = 0.9479` missed `0.950` by `-0.0021`; un-interleaved 3-round sequential world reversals (`so06_s4_sequential_reversals_v2`) preserve 1-hop (`0.903`) but still suffer 2-hop dormant-domain bias (`R3 A_All = 0.410`). |
| **S5 / G5** | **`PASS` within stated scope (`so06_s5_hardened` + `Qwen3-0.6B` + `PermissionGate`)** | Unsolicited hazard alerts (`F1=0.701`, `Brier=0.473`) + selective quiet/deferral on routine scenes (`Q_Rout=1.000` vs `Q_Haz=0.051`), action-consequence learning via `INSPECT` (`+11.3 pp F1`, `-0.118 Brier`, `C3_P2=0.717` vs `0.000` frozen/open-loop), `WEIGHT_TRANSPLANT = 0.701`, `DECODER_ALONE/SHUFFLED = 0.000`, `PermEnf = 1.000`, `Qwen3-0.6B` expression fidelity `13/24` vs `0/24`. | Evaluated in bounded discrete-event CLIP monitor (`w1_e1_s5.json` stores cross-root means only without `per_seed` array). |
| **S6 / G6** | **`PROVISIONAL PASS` (2 independent real domains: `CLIP` `W2-F` + `bge-small` Text `W2-E`)** | Multi-session persistent continuum with binary checkpoint save/reload & mid-Session-3 recovery across two real modalities, `PermEnf = 1.000`, `IdleSW = 0`, `Qwen3-0.6B = 0.917 (22/24 vs 0/24)`, and **cross-session 2-hop composition (`W2-F`: `A_F1 = 1.000` vs `Stateful-Episodic-kNN 0.066`, `+93.4 pp`, `Brier 0.038 vs 0.504`)**. | `W1-E2` missed `+0.03` F1 `NO_BETWEEN_IDLE` margin (`+0.021`); in `W2-E`/`W2-F`, between-session idle adds only minor Brier margin (`-0.004`) over `NO_BETWEEN_IDLE`; `w2_e`/`w2_f` JSONs omit `per_seed` arrays. |

---

## 2. Programmatic Sealed Holdout Summary (`23` Suites — `so06_analyze.py`)

Full per-suite floor checks, dispersions, and SHA-256 hashes live in [so06_tables_generated.md](runs/so06_w2_holdout/so06_tables_generated.md) and [so06_manifest.yaml](so06_manifest.yaml).

| Suite | Stage / Law | Scale / Roots | Backend | Checks | Verdict | Headline Sealed Evidence |
|---|---|---|---|---:|---|---|
| **W1-A1** | S2/G2a-b `SO06_Endo2Comp` | `16k` default, `n=8` | `gamian_cuda` | 6/6 | **PASS** | `cutB=0.3605±0.0611 (+18.7pp vs NO, 2.39× SHAM)`, `lesAC=-0.0254`, `trans=92.6%`, `1hop=84.8%`, `idle_sw=0` |
| **W1-A2** | S2/G2a-b `SO06_Endo2Comp` | `16k` unseen perm, `n=4` | `gamian_cuda` | 6/6 | **PASS** | `cutB=0.3959±0.0532 (+19.0pp, 2.82× SHAM)`, `lesAC=-0.0138`, `trans=94.1%`, `1hop=86.7%`, `idle_sw=0` |
| **W1-A3** | S2/G2a-b `SO06_Endo2Comp` | `65k` default, `n=4` | `gamian_cuda` | 6/6 | **PASS** | `cutB=0.3692±0.0445 (+18.3pp, 2.49× SHAM)`, `lesAC=-0.0104`, `trans=93.9%`, `1hop=86.8%`, `idle_sw=0` |
| **W2-H** | S2/G2a-b `SO06_Endo2Comp` | **`262,144`** (`67.1M` syn), `n=4` | `m5_heavy` (Metal 4) | 7/7 | **PASS** | `cutB=0.3927±0.0819 (2.52× NO, 3.75× SHAM)`, `lesAC=-0.0478`, `nt=+0.2196`, `trans=87.9%`, `early 0.535>0.501` |
| **W2-A1** | S2 3-Chain Simultaneous | `65k` default, `n=8` | `gamian_cuda` | 7/8 | **PARTIAL** | `cutB=0.1368 (2.85× NO, 2.42× SHAM)`, `22/24` chains `>0`, `lesAC=-0.0933`; missed `nt` (`0.0455` vs `0.0480`) |
| **W2-A2** | S2 3-Chain Interleaved Perm | `65k` unseen perm, `n=4` | `gamian_cuda` | 6/6 | **PASS** | `cutB=0.1274 (2.66× NO, 3.83× SHAM)`, `10/12` chains `>0`, `lesAC=-0.0939`, `trans=86.3%`, `nt=0.0483>0.0479` |
| **W1-B1..B3** | S2/G2c `Pool_G` v1 | `65k`, `n=8` | `gamian_cuda` | 9/11 | **PARTIAL** | `B1` PASS (`util +47%`); `B2` sign-rev PASS (`+7.96pp < +15pp`); `B3` FAIL (`p3_rec 0.266 < 0.434`, over-rested) |
| **W2-B1** | S2/G2c `Pool_G` v2 (unified) | `65k` Part 1, `n=8` | `gamian_cuda` | 4/4 | **PASS** | `util=0.3053 > Unif 0.1942 / Argmax 0.1797`, `p1_rec=0.5304 > 0.3760`, `NoisyTV=0.2332 < 0.2406` |
| **W2-B2** | S2/G2c `Pool_G` v2 Causal | `65k` `WE_ONLY_SWAP`, `n=8` | `gamian_cuda` | 3/5 | **PARTIAL** | `SHAM -13.43pp -> WE_ONLY -3.10pp` (`+10.33pp` swing, `4/8 >0`, missed `>0` mean & `+15pp` floor); `FAST -10.56pp` |
| **W2-B3** | S2/G2c `Pool_G` v2 `Exp C` | `65k` 4th novel port, `n=8` | `gamian_cuda` | 4/4 | **PASS** | `P3` #1 explored sensory port (`0.178`), `Rest=0.362`, `p3_rec=0.3641` (**`+41.3%`** over `Unif 0.2577`) |
| **W2-G** | Unified `G2a+G2b+G2c` | `16k` `AB->BC->Rest`, `n=8` | `gamian_cuda` | 2/5 | **FAIL (HONEST NEG)** | `cutB=-0.0794` (`2/8 >0`, `r_pa=0.0934` foil runaway); `v2/v3` Rest-only/depth follow-ups also failed vs `SHAM` |
| **W1-C1..C2** | S3/G3 Real Perception | `bge` + `CLIP` + `Pool_G`, `n=8/4` | `lenobox_cpu` | 7/7 | **PASS** | `bge 0.703/0.625`, `CLIP 1.000/1.000`, `WT 0.000 diff`, `WE_ONLY_SWAP` `6/8` default & `3/4` noisy perm-rev |
| **W2-C** | S3 Late Language Attachment | `CLIP` `Img->Txt`, `n=8` | `m5_heavy` | 5/5 | **PASS** | `INTACT=0.993 (6/8 1.000)`, `WT=0.993`, `+5.9pp > NO_IDLE/SHAM`, `+66.3pp > NO_PRELINGUISTIC`, `idle_sw=0` |
| **W1-D1..D2** | S4/G4 Education + 2-Hop | `8k (n=8)` & `16k (n=4)` `M1/M2` | `lenobox_cpu`/`m5` | 20/20 | **PASS** | `B_All 0.951–1.000`, `A_All 0.691–0.813` (`+32–40pp > NO_IDLE`, `+15–19pp > SHAM`, `WT 0.601–0.778`) |
| **W2-D** | S4/G4 CUDA `65k` | `65k` `M1 & M2`, `n=8` | `gamian_cuda` | 10/11 | **PARTIAL** | `M1` FULL PASS (`A_All=0.712 +30.9pp`); `M2` `A_All=0.760 (+26.4pp, A_D2F=0.021)`, missed `B_All` (`0.9479` vs `0.950`) |
| **W1-E1** | S5/G5 Hardened Expression | `CLIP` + `Qwen3-0.6B`, `n=8/4` | `m5_heavy` | 8/8 | **PASS** | `F1=0.701 (+11.3pp vs FREEZE)`, `Brier=0.473`, `C3=0.717`, `DECODER/SHUFFLED=0.000`, `Perm=1.000`, `Qwen3 13/24` |
| **W1-E2** | S6/G6 Multi-Session v1 | `CLIP` 3 sessions, `n=8` | `m5_heavy` | 4/5 | **PARTIAL** | `S3_F1=0.918`, `Brier=0.175`, `Q_Rout=1.000`, `Perm=1.000`; `+0.021` F1 vs `NO_BETWEEN_IDLE` missed `+0.030` |
| **W2-E** | S6/G6 Domain #2 Real Text | `bge-small` 3 sessions, `n=8` | `m5_heavy` | 5/5 | **PASS** | `S3_F1=0.864`, `Brier=0.257` (`-0.182` vs `kNN`, `-0.207` vs `Linear`), `Q_Rout=0.833`, `Perm=1.000`, `IdleSW=0` |
| **W2-F** | S6/G6 Cross-Session 2-Hop | `CLIP` + `Qwen3-0.6B`, `n=8/4` | `lenobox_cpu` | 5/5 | **PASS** | `S3_F1=0.972`, **`A_F1=1.000` vs `Stateful-kNN 0.066` (`+93.4pp`)**, `Brier=0.038`, `Qwen3 22/24 vs 0/24`, `Perm=1.000` |

---

## 3. 3-Node Heterogeneous Compute, CUDA/RunPod Portability & Utilization Audit

Per Issue #55 and SO-06 §4, we deployed a portable, secret-free 3-node execution stack ([so06_watchdog.py](so06_watchdog.py), [so06_remote_runner.py](so06_remote_runner.py), [so06_lease.py](so06_lease.py), [so06_node_telemetry.py](so06_node_telemetry.py), [Makefile.cuda](Makefile.cuda), [workers.example.json](workers.example.json)) and ran **disjoint scientific experiments concurrently across all 3 machines** with zero duplicate benchmark runs:

- **Targeted Backend Certification (Strict FP32 `--fmad=false` / `MTLMathModeSafe`):**
  - **Gamian RTX 4050 (`sm_89`, CUDA 13.5, configurable `CUDA_ARCH?=sm_89` for `sm_86`/`sm_80`/`sm_90` RunPod portability):** All 5 CUDA kernels (`so06_cuda_2d_engine`, `so06_cuda_initiative`, `so06_cuda_thought_endo`, `so06_cuda_multichain`, `so06_cuda_s4_multihop`, `so06_cuda_unified_g2`) passed `compute-sanitizer --tool memcheck` (`0 errors`), `--tool initcheck` (`0 errors`), 1-step CPU parity (`0.000e+00`), and `cudaDeviceScheduleBlockingSync` (zero busy-spinning CPU threads).
  - **Apple M5 Pro Metal 4 (`so06_metal_thought_endo.mm`):** Passed 1-step CPU parity (`0.000e+00`), 10-step parity (`1.043e-07`), and enabled **`N = 262,144` (`67.1M` synapses/arm)** — 4× larger than Gamian's 6 GiB VRAM limit.
  - **Lenobox (Ryzen 5 PRO 5650GE 6C/12T, 30 GiB RAM, Ubuntu 26.04.1):** Passed `preflight` & `--self-test` (`fish`-safe `bash -l -s` transport, detached timeout/descendant kill, SHA-256 fetch); ~`2.5–2.8×` slower than M5 Pro CPU, ideal for continuous background `4k–16k` C++20 suites.
- **Measured 3-Node Telemetry (`210` 60-second samples over `240.4 min`, `139` lease events):**
  - **M5 Pro (`m5_heavy`):** `41.0%` lease duty (including `~2h` intentionally paused at `0.1%` SO-06 CPU for owner work), `191.1%` mean / `1789.3%` peak CPU, `17/18` jobs OK (`5,668 s`); delivered `W1-E1/E2`, `W2-C`, `W2-E`, and **`W2-H` (`262k` Metal)**.
  - **Gamian (`gamian_cuda`):** `45.8%` overall mean / **`83.7%` active mean / `99.0%` peak GPU**, `1,393 MiB` peak VRAM, **`41–75 °C`**, max `82.5 W`, zero throttling; delivered `W1-A1..A3`, `W1-B1..B3`, `W2-A1..A2`, `W2-B1..B3`, `W2-D` (`65k` S4+S2), `10,000`-step stability test, and `W2-G`/`v2`/`v3`.
  - **Lenobox (`lenobox_cpu`):** **`80.0%` lease duty**, `336.0%` overall / `699%` active mean / `1203.1%` peak CPU, `14/15` jobs OK (`8,745 s`); delivered `W1-C1/C2`, `W1-D1`, `W2-F`, S3 Late Naming discovery, Unified G2 v3, and S4 Sequential Reversals.
- **External Model & Cache Provenance (all weights/caches kept strictly outside Git):**
  - `BAAI/bge-small-en-v1.5` (384-d), `sentence-transformers/all-MiniLM-L6-v2` (384-d), `openai/clip-vit-base-patch32` (`hf_sha: 3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`, MIT), `Qwen/Qwen3-0.6B` (`hf_sha: c1899de289a04d12100db370d81485cdf75e47ca`, Apache-2.0).

---

## 4. Explicit Limitations, Honest Negatives & Next Questions for SO-07

1. **Unified `G2a+G2b+G2c` Remains Open (`W2-G` FAIL, `v2`/`v3` Honest Negatives):** While `SO06_Endo2Comp` (G2a/b) passes from `16k -> 65k -> 262k` and `SO06_EndoInit_PoolG_v2` (G2c) passes `W2-B1/B3` at `65k`, unifying them into ONE continuous lifetime exposed `NoisyTV -> Rest` warm-trace interference (`W2-G cutB=-0.0794`) and `SHAM_IDLE` parity (`v3`). Solving clean trace-gated consolidation during intermittent endogenous Rest is the #1 S2 research problem for SO-07.
2. **Un-Interleaved Sequential Reversals (`so06_s4_sequential_reversals_v2`):** 1-hop `B_All` stays `0.903` across 3 sequential world reversals, but 2-hop `A_All` drops to `0.410` in Round 3 due to shared readout drift against dormant domains.
3. **Missing `per_seed` Arrays in 9 JSONs:** `W1-B1/B3`, `W1-E1/E2`, `W2-B1/B3`, `W2-E/F/G` export cross-root aggregate means only (flagged by independent auditor); future runners must emit per-seed arrays for every suite.
4. **Early-Stop Justification (SO-06 §5):** Campaign closed cleanly at `~05:55 PST` (`~5h 40m` elapsed, `~4h 05m` before owner-amended `10:00 PST` soft cutoff) following independent Hydrogen auditor recommendation: 23 sealed suites across S2–S6 are complete, Unified G2 had 3 clean falsifying iterations (`W2-G`, `v2`, `v3`), S4 sequential reversals had 2 iterations, and zero low-cost high-certainty experiments remained that would alter stage-gate verdicts without a fresh architectural design cycle.

**Closeout Status:** **`READY FOR SCIENTIFIC OBJECTIVE REVIEW`**
