# EXP-0012 SO-07 — Literature, Mechanism & Model Provenance Audit

- **Campaign:** `EXP-0012 SO-07` (`so07-20261207`)
- **Base `main` SHA:** `6591541472bd5110da6a97c9283ba452f7cc7c98`
- **Role:** Independent provenance & method classification audit (`skeptic-auditor`), strictly separating **Faithful Reproduction**, **Inspired Modification**, and **New Hypothesis** per `AGENTS.md` and Issue `#38#issuecomment-7489628504`.

---

## 1. Local Pretrained Models & Feature Caches (Verified On-Disk SHAs)

| Asset / Model ID | Local HF Snapshot SHA | License | Role in SO-07 | Provenance / Leak Boundary |
| :--- | :--- | :--- | :--- | :--- |
| `Qwen/Qwen3-0.6B` | `c1899de289a04d12100db370d81485cdf75e47ca` | Apache-2.0 | Track 2 frozen expression decoder (soft-prefix); Track 4 teacher hidden-state trajectory source | Loaded with `local_files_only=True`, 100% frozen weights; Track 2 forbids observation/label/class-token prompts; Track 4 withdraws teacher completely before novel-relation testing. |
| `openai/clip-vit-base-patch32` | `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268` | MIT | Track 1A/1B/3 cached 512-d ZCA vision latents (`clip_image_zca_latents.bin`); Track 3 `ALIGNED_CLIP_TEXT_BASELINE` (`clip_text_zca_latents.bin`) | `CLIP-text` is kept strictly as an *aligned-encoder baseline* so CLIP's pretrained vision-text alignment is never credited to SC-learned fusion. |
| `BAAI/bge-small-en-v1.5` | `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a` | MIT | Track 3 unaligned 384-d text latents (`bge_small_latents.bin`) | Unaligned with CLIP-image and acoustic frames; forces SC to learn cross-modal temporal associations from experience. |
| `sentence-transformers/all-MiniLM-L6-v2` | `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` | Apache-2.0 | Optional secondary unaligned 384-d text encoder cache (`minilm_l6_latents.bin`) | Frozen cache under `~/.cache/synaptic-continuum/SO06/s3_cache/`. |

---

## 2. Borrowed Mechanisms Audit (All 4 Tracks)

| Track | Mechanism / Reference | Citation & Source | Classification | Exact Departure / Adaptation in SO-07 | Falsification / Risk Check |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Track 1A (`C1-v2`) & 1B (`ALT-v2`)** | **Hippocampal Replay Inhibition-of-Return (IOR)** | *eLife* 2023 (`doi:10.7554/eLife.82301`) | **Inspired Modification** | Original is a spatial navigation/replay model using experience strength, similarity, and IOR. SO-07 adapts this into multi-timescale decaying pattern/transition occupancy traces to suppress repetitive false emissions in a continuous associative medium. | Must beat `NO_HIST`, `LOCAL_FATIGUE_ONLY`, and `SHUFFLED_HIST` without suppressing productive rehearsal, consolidation, or rest. |
| **Track 1A (`C1-v2`)** | **Learning-Progress (LP) Curiosity** | Oudeyer et al. 2016 (`PMID:27926442`), 2021 (`PMC8514490`) | **Inspired Modification** | Original monitors short-vs-long prediction error progress for active exploration. SO-07 combines LP with occupancy traces to modulate internal emission/revisit priority rather than external action selection. | Must show LP adds causal value beyond local fatigue alone (not redundant knobs). |
| **Track 1B (`ALT-v2`)** | **Successor Representation (SR) & Synaptic SR** | Dayan 1993; Stachenfeld et al. 2017 (`nn.4650`); *Synaptic SR* 2023 (`PMC10019889`) | **Inspired Modification** | Uses low-dimensional TD successor update `m_t <- m_t + eta(phi_t + gamma*m_next - m_t)` + region receptive descriptors to bias sparse candidate-edge proposals in non-topographic `ALT-v2`, avoiding dense `N x N` tables. | Must beat `RANDOM`, `STATIC_SEMANTIC`, and `SHUFFLED_GEOM` at matched edge budgets on held-out *low-similarity* distant associations; zero target/label leakage into descriptors. |
| **Track 1B (`ALT-v2`)** | **Utility-Prioritized Replay** | Mattar & Daw 2018 (`s41593-018-0232-z`) | **Inspired Modification (Conceptual Counterweight)** | Used conceptually to distinguish high-utility revisits from raw novelty chasing; SO-07 does NOT implement an exact global reward-maximizing planner. | Evaluated against novelty-only and history-free controls. |
| **Track 2 (`latent-express`)** | **ClipCap Continuous Soft-Prefix Mapping** | Mokady et al. 2021 (`arXiv:2111.09734`, MIT) | **Faithful Mechanism / New Application** | Small learned MLP/mapper projects distributed temporal SC state vectors into continuous virtual prefix tokens for 100%-frozen `Qwen3-0.6B`. Departure: conditions on *evolving dynamical SC state* rather than static CLIP image embeddings. | Must pass blind counterfactual state swap, `DECODER_ONLY`, `SHUFFLED_STATE`, `NATURAL_SILENCE`, and `UNSEEN_SILENT_2HOP` without prompt leakage. |
| **Track 2 (`latent-express`)** | **Prefix-Tuning & Flamingo Cross-Attention** | Li & Liang ACL 2021; Alayrac et al. 2022 (`arXiv:2204.14198`) | **Reference / Optional Extension** | Referenced as deeper conditioning alternatives (per-layer prefix or gated cross-attention) only if input-level ClipCap prefix proves insufficient; not mandatory in Epoch 1. | Any dynamic mid-decode conditioning must preserve coherent causal KV semantics. |
| **Track 3 (`multimodal-traj` P1)** | **ImageBind Multi-Modal Alignment** | Girdhar et al. CVPR 2023 (`arXiv:2305.05665`, CC-BY-NC 4.0) | **Contrast Baseline Only** | SO-07 explicitly *rejects* assuming a single pretrained shared embedding space; instead uses separate unaligned `CLIP-image` + `bge-small` + synthesized acoustic log-mel ports, keeping `CLIP-text` as an aligned baseline. | SC must beat `ALIGNED_CLIP_TEXT_BASELINE` / `ENCODER_ONLY_RETRIEVAL` / `STATIC_CONCAT_LINEAR` on unseen asynchronous cross-modal `Vision(A)->C` & sensor dropout. |
| **Track 4 (`multimodal-traj` P2)** | **Relational Knowledge Distillation (RKD)** | Park et al. CVPR 2019 (`arXiv:1904.05068`) | **Inspired Modification** | Original RKD is a supervised differentiable loss on pairwise distances and angles. SO-07 adapts distance/angle/lagged-transition descriptors as a *weak structural/eligibility prior* during education, then withdraws teacher completely. | **New Hypothesis:** Falsifiable against `SHUFFLED_TEACHER_TRAJ` (same marginal vectors, shuffled order) at matched dose/edges on novel relation families. |
| **Track 4 (`multimodal-traj` P2)** | **Innate Trajectory Training** | Laje & Buonomano 2013 (`nn.3405`) | **Inspired Modification** | Harvests and reinforces SC's *own* locally attainable productive trajectories (`SC_INNATE_SELF_STAB`) as an endogenous comparator against external LLM teacher trajectories. | Tests whether SC's own manifold stabilization matches or beats LLM-imposed trajectory geometry. |
| **Track 4 (`multimodal-traj` P2)** | **e-prop Eligibility × Learning Signal** | Bellec et al. *Nat. Commun.* 2020 (`s41467-020-17236-y`) | **Inspired Modification** | Factors trajectory/utility feedback into local eligibility × modulatory signal (`delta_w ∝ e * L`) rather than BPTT; adapted to non-spiking continuous SC media. | Evaluated strictly on teacher-withdrawn novel-relation generalization. |
| **Track 4 (Diagnostics / Caveats)** | **Shared Dynamical Motifs, Coconut, full-FORCE, EMPJ** | *Nat. Neurosci.* 2024; Hao et al. COLM 2025 (`arXiv:2412.06769`); *Do Latent Tokens Think?* (`2512.21711`); DePasquale 2018; EMPJ 2020 | **Diagnostic / Caveat Reference** | Motifs & EMPJ inform state-space/perturbation analysis; *Do Latent Tokens Think?* motivates strict causal intervention over surface resemblance. | No reward for representational resemblance alone without independent behavioral utility. |

---

## 3. Audit Checklist for Prospective Freeze (`SO07_SPEC_*.md`)

Before any sealed holdout (`107001..107008`) is authorized:
1. Every `SO07_SPEC_*.md` must declare exact frozen source paths, `commit_sha`, root block (`107001..107008`), and numeric pass/fail floors.
2. `so07_analyze.py` must evaluate the exact predeclared JSON schema with zero missing audit keys (`per_seed`, `idle_sw`, `finite_audit`, `commit_sha`, `wall_s`).
3. Any negative result (e.g., Track 4 `ORDERED <= SHUFFLED`) must be preserved as an honest scientific finding, not tuned post-hoc on holdouts.
