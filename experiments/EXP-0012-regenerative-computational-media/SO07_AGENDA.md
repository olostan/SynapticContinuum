# EXP-0012 SO-07 — Adaptive Research Agenda (Living Document)

- **Campaign:** `EXP-0012 SO-07` (`so07-20261207`)
- **Charter:** [`olostan/SynapticContinuum#58`](https://github.com/olostan/SynapticContinuum/issues/58)
- **Base `main` SHA:** `6591541472bd5110da6a97c9283ba452f7cc7c98` (SO-06 PR `#57` merged; all frozen SO-01..SO-06 artifacts untouched)
- **Branch:** `experiment/exp-0012-so07-integrated-continuum`
- **Clock:** `T0 = 2026-12-07T17:27:20Z (09:27:20 PST)` · Heavy cutoff `T0+360m = 23:27:20Z (15:27:20 PST)` · Closeout cutoff `T0+375m = 23:42:20Z (15:42:20 PST)`
- **Live Status (outside Git):** `/Users/olostan/.cache/synaptic-continuum/SO07/so07-20261207/SO07_STATUS.md`
- **Root Allocation (verified unused):** Discovery `17001..17008`; Sealed Holdouts `107001..107008`

---

## 1. Fleet & Cache Assessment (Preflight Complete)

| Node | Hardware / Live Availability | Cached Models & Assets | Primary Role in Epoch 1 |
|---|---|---|---|
| **`m5_heavy`** | M5 Pro 18C / 64 GiB RAM (MPS PyTorch 2.11, Metal 4) | `Qwen3-0.6B`, `CLIP-ViT-B/32`, `bge-small`, `MiniLM-L6`, SO-06 ZCA latents | Track 1A (`CONTINUUM-1 v2` `8k`), Track 3 multimodal cache & probes |
| **`gamian_cuda`** | RTX 4050 `sm_89` 6 GiB VRAM (`5.92 GiB` free, 40°C), PyTorch 2.11+cu128 | `Qwen3-0.6B`, `CLIP-ViT-B/32` | Track 2 (ClipCap soft-prefix latent expression on frozen `Qwen3-0.6B`), Track 1A CUDA `16k` validation |
| **`lenobox_cpu`** | Ryzen 5 PRO 12T / 28 GiB available RAM | Clean CPU build/run environment | Track 1B (`CONTINUUM-ALT v2` `4k` + SR predictive geometry + history modulation) |

All three preflight hardening fixes are live and self-tested in `so07_lease.py`, `so07_watchdog.py`, `so07_remote_runner.py`, and `so07_node_telemetry.py` (preserving `so06_*` untouched).

---

## 2. Portfolio Selection (Why Each Charter Seed Is Selected / Scoped)

| Charter Opportunity | Decision | Scientific Question & Concrete Target | Candidate / Node |
|---|---|---|---|
| **A. One continuously active runtime** | **SELECTED (Core)** | Remove host `allow_speak && is_idle_window`, `hazard_learned` role tag, and `ALT` cued resets; keep `Pool_G` ticking continuously; fix `C1` unmasked `2hop` loss & `INTACT > FREEZE_PLAST_SILENT` on *new* silent synthesis; achieve full regime-shift reconsolidation (`s2_rev_cutb > 0` after positive S1); add same-history forks + fair planning/expressing baselines + checked full-state/world checkpoint-resume. | `C1-v2` (`m5_heavy` / `gamian_cuda`) & `ALT-v2` (`lenobox_cpu`) |
| **B. Asynchronous multimodal sensory interface** | **SELECTED (Parallel)** | Combine unaligned `CLIP-image` (512-d) + `bge-small` text (384-d) + synthesized deterministic non-speech acoustic waveforms (log-mel temporal frames) with independent timestamps, variable offsets, and sensor dropout; contrast against aligned `CLIP-text` & encoder-only/retrieval controls to isolate SC-learned cross-modal temporal fusion. | `C1-v2` & `ALT-v2` (`m5_heavy` / `lenobox_cpu`) |
| **C. Latent linguistic expression** | **SELECTED (High-Priority Exploratory)** | Replace text-prompted verbalizer (`W3-F`) with a tiny ClipCap-style continuous soft-prefix adapter mapping distributed temporal SC state directly into 100%-frozen `Qwen3-0.6B` (no observations, no class text, no `DEFER` prompt); test blind counterfactual state swaps, decoder-only, shuffled-state, natural silence, and unseen silent-synthesized compositions alongside a fair deterministic linear verbalizer. | `C1-v2` & `ALT-v2` states -> frozen `Qwen3-0.6B` (`gamian_cuda` / `m5_heavy`) |
| **D. Semantic/predictive geometry & history-sensitive modulation** | **SELECTED (Integrated into Track 1)** | (1) Soft sparse edge candidate priors via low-dimensional Successor Representation (`m_t <- m_t + eta(phi_t + gamma*m_next - m_t)`) + region receptive descriptors at matched edge budgets (`RANDOM` vs `STATIC_SEM` vs `PREDICTIVE_SR` vs `MIXED` vs `SHUFFLED`) on held-out low-similarity associations. (2) Multi-timescale pattern/transition occupancy trace + learning progress (eLife 2023 / Oudeyer) to suppress repetitive false emissions without suppressing rehearsal/rest. | `ALT-v2` (`lenobox_cpu`) & `C1-v2` (`m5_heavy`) |
| **E. Dynamical inheritance ("shape of thought")** | **SELECTED (Focused Falsifiable Probe)** | Extract same-layer `Qwen3-0.6B` hidden-state trajectories on coherent synthetic association sequences; test RKD relational/angle & lagged-transition priors after complete teacher withdrawal against temporally shuffled same-vector trajectories, static geometry, SC self-stabilized innate motifs (Laje & Buonomano), and matched random on novel relation families. Accept honest null if ordered fails to beat shuffled. | `gamian_cuda` / `m5_heavy` (following Track 3 cache) |
| **Scale-up (`65k -> 262k`)** | **DEFERRED** | Per charter §3 & PI review `#7489847908`, prioritize meaningful `4k–16k` continuous cognitive behavior over premature scaling. | — |

---

## 3. Adaptive Reassessment Cadence

- **Every 20–30 minutes:** Update `/Users/olostan/.cache/synaptic-continuum/SO07/so07-20261207/SO07_STATUS.md`, review emerging discovery evidence, prune dead ends, cross-pollinate winning mechanisms between `C1-v2` and `ALT-v2`, and route compute dynamically.
- **Prospective Freeze Discipline:** Before running any sealed holdout (`107001..107008`), run independent skeptical review via `skeptic-auditor`, commit frozen `SO07_SPEC_*.md` and sources, then execute sealed holdouts.
- **Rolling Validation Reserve:** ~`14:30–15:27 PST` (`T0+303m..360m`) for final sealed holdouts, fail-closed `so07_analyze.py` verification, manifest generation, cleanup, and PR preparation.
