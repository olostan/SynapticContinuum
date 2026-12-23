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
