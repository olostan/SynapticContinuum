# EXP-0012 SO-16 — Complete Reproduction & Provenance Guide (PI-Reconciled)

- **Campaign:** SO-16 (*A Developing Continuum: Experiential Education and Lifelong Adaptation*)
- **Charter:** [olostan/SynapticContinuum#78](https://github.com/olostan/SynapticContinuum/issues/78)
- **Branch:** `experiment/exp-0012-so16-developing-continuum`
- **Verified Base `main` SHA:** `7b8f07b347673189333299291627f41d9d6cfe2a` (later merged with `origin/main` `7192594` without rewriting frozen history)
- **Fresh Seed Bands (verified non-overlapping with SO-01..SO-15):**
  - Discovery (tuning/exploration, not reported as confirmation): `224xxx` / `225xxx`
  - Sealed Confirmation (holdout seeds, executed once after prospective freeze): `124xxx` / `125xxx` (`1241xx..1258xx`)
  - *Methodological note:* Distinct seed roots (`n=8` or `n=16`) resample random splits, projections, and stochastic trajectories over the **same** cached public feature datasets (`CIFAR-100`, `Imagenette2`); they are NOT independent external datasets.
- **Sealed Evidence Directory:** `experiments/EXP-0012-regenerative-computational-media/runs/so16_sealed/` (`21` compact per-root JSONs across `17` prospectively frozen suites; raw JSONs preserved immutable).
- **Verification Status:** Independent third-party re-execution has **not** been performed, and no automated green CI pipeline is established for these suites.

---

## 1. Host & Software Environment (Captured vs Explicitly Uncaptured)

| Host | Hardware | Captured Runtime / Compiler Versions | Explicitly Uncaptured (No Fabrication) |
|---|---|---|---|
| **M5 Pro** | Apple M5 Pro (`18c`, `64 GiB` unified RAM, MPS/Metal) | `Python 3.11.6`, `Apple clang 21.0.0 (clang-2100.4.1.1)`, `torch 2.11.0`, `transformers 5.22.1`, `numpy 2.4.4` | Exact HuggingFace cache commit SHAs for `facebook/dinov2-small`, `google/vit-base-patch16-224`, `BAAI/bge-small-en-v1.5`, `intfloat/multilingual-e5-small` |
| **x299** | Intel i9-10920X (`24t`, `61 GiB` RAM) + RTX 3080 Ti `12 GiB` (`cuda:0`) + RTX 3060 `12 GiB` (`cuda:1`) | `/mnt/work/sc13_venv/.venv/bin/python` (`bf16`, `HF_HOME=/mnt/work/cache/huggingface`, `local_files_only=True`) | Exact minor Python/PyTorch/CUDA versions and immutable HF revision hashes for `Qwen/Qwen3-4B` and `HuggingFaceTB/SmolLM2-1.7B-Instruct` |
| **Lenobox** | `12` CPU threads, `29 GiB` RAM | `g++ -O3 -std=c++20` | Exact `g++` minor version and libc/kernel build |

---

## 2. Dataset & Derived-Feature Provenance (SHA-256 & Regeneration Notes)

Bulk `.npz`/`.bin` caches and model weights live outside Git under `/tmp/sc16_data/`, `/tmp/sc15_data/`, and local HF caches (`local_files_only=True`).

| Cached File | Upstream Public Source & Models | SHA-256 | Regeneration Recipe Status |
|---|---|---|---|
| `/tmp/sc16_data/cifar100_3organs.npz` | Public `CIFAR-100` (`2,400` balanced images, `24`/class) extracted on M5 Pro MPS via `torchvision` `ResNet18`, `facebook/dinov2-small`, `google/vit-base-patch16-224` | `75a86c44f75f73b324715a6ef0fc09cdcbeb602abd49fa7b412a32fa9295a861` | Inline MPS extraction run in `W1A` prep; standalone portable extractor script **not committed** (explicitly uncaptured) |
| `/tmp/sc16_cifar100_3organs.bin` | Float32 binary export (`N, d_res, d_dino, d_vit` int32 header + contiguous float32 arrays + int32 `fine_labels`, `coarse_labels`) from `cifar100_3organs.npz` for C++20 `W3C` & `W5C` | `59ed9f4d73c2bdb3d36839facbc72a8168b7bd629e88cfe2caf63af999aa4b9e` | Deterministic export from `cifar100_3organs.npz`; standalone converter script **not committed** (header layout documented in `src/so16_w5c_multihop_echo_chamber_guardrail.cpp` lines 25–43) |
| `/tmp/sc16_data/cifar100_bge_small.npz` | `BAAI/bge-small-en-v1.5` embeddings of `100` `CIFAR-100` class phrases (`W4B`) | `7ba78c6b0b63af3b4b558199b7117cc8d081ae14e09f48e9b29e46d4ce764d03` | Auto-generated deterministically by `src/so16_w4b_crossmodal_vision_to_late_text.py` if cache absent |
| `/tmp/sc16_data/cifar100_me5_5langs.npz` | `intfloat/multilingual-e5-small` embeddings of `100` `CIFAR-100` class phrases in `EN/ES/FR/DE/UK` (`W4D`) | `a7c1410b943120e619a77a5b85e1da9314cfb8cb33293a79be022b6ed5b80a08` | Auto-generated deterministically by `src/so16_w4d_multilingual_experience_precedes_language.py` (self-contained `TRANS` dict) if cache absent |
| `/tmp/sc15_data/cifar100_dinov2.npz` | Public `CIFAR-100` (`facebook/dinov2-small`, `100` classes, `6` binary properties) — shared identically on M5 Pro and x299 `/tmp/cifar100_dinov2.npz` | `58c94100abc60ecdcebaea410c38d9492c7ed7e5a6915d6f0e5962ec3ea62890` | Inherited from SO-15 (see `SO15_REPRODUCE.md`) |
| `/tmp/sc15_data/imagenette_diverse_organs.npz` | Public `Imagenette2-160` (`DINOv2-ViT-S/14`, `ResNet18`, `ViT-B/16`) used in `W2A` | `8f3b4962dffa07ec6a5843a07cf51274bb13939dc999576e27249edabb46248a` | Inherited from SO-15 (see `SO15_REPRODUCE.md`) |

---

## 3. Prospective Freeze Ledger & Exact Sealed Execution Commands

**Append-Only Spec Note:** All `17` source scripts (`src/so16_*`) were frozen in a single commit prior to sealed execution with zero post-freeze edits. Shared spec files `SO16_PROSPECTIVE_SPEC_W4.md` (`W4A` at `a37d8cc`, `W4B/W4C` appended at `36b8f0c`, `W4D` appended at `d9013a0`) and `SO16_PROSPECTIVE_SPEC_W5.md` (`W5B/W5C` at `6787801`, `W5A` appended at `7bad930`) were updated strictly append-only as each new suite was prospectively frozen before its own sealed run (not blanket single-commit immutability).

All commands run from `experiments/EXP-0012-regenerative-computational-media/`.

| Suite | Freeze SHA | Sealed Commit | Host | Exact Non-Abbreviated Sealed Command |
|---|---|---|---|---|
| **W1A** | `09c1360` | `89bde9a` | M5 Pro | `python3 src/so16_w1a_experiential_commissioning.py --roots 16 --seed-base 124101 --json runs/so16_sealed/w1a_experiential_commissioning_m5pro.json` |
| **W1B** | `09c1360` | `89bde9a` | M5 Pro | `clang++ -O3 -std=c++20 src/so16_w1b_coldstart_functional_admission.cpp -o /tmp/so16_w1b && /tmp/so16_w1b --roots 16 --seed-base 124201 --json runs/so16_sealed/w1b_coldstart_functional_admission_m5pro.json` |
| **W1C** | `09c1360` | `89bde9a` | x299 Dual-GPU | `HF_HOME=/mnt/work/cache/huggingface /mnt/work/sc13_venv/.venv/bin/python src/so16_w1c_patchscopes_controls_x299.py --feats /tmp/cifar100_dinov2.npz --model Qwen/Qwen3-4B --device cuda:0 --roots 8 --seed-base 124301 --json runs/so16_sealed/w1c_patchscopes_controls_qwen3_4b_x299.json` and concurrently `--model HuggingFaceTB/SmolLM2-1.7B-Instruct --device cuda:1 --roots 8 --seed-base 124301 --json runs/so16_sealed/w1c_patchscopes_controls_smollm2_1p7b_x299.json` |
| **W1D** | `09c1360` | `89bde9a` | Lenobox | `g++ -O3 -std=c++20 src/so16_w1d_fair_phase_vs_real2d.cpp -o /tmp/so16_w1d && /tmp/so16_w1d --roots 16 --seed-base 124401 --json runs/so16_sealed/w1d_fair_phase_vs_real2d_lenobox.json` |
| **W2A** | `e284573` | `ce6b932` | M5 Pro | `python3 src/so16_w2a_consequential_active_foraging.py --roots 16 --seed-base 124501 --json runs/so16_sealed/w2a_consequential_active_foraging_m5pro.json` |
| **W2B** | `e284573` | `ce6b932` | x299 Dual-GPU | `HF_HOME=/mnt/work/cache/huggingface /mnt/work/sc13_venv/.venv/bin/python src/so16_w2b_2concept_relational_x299.py --feats /tmp/cifar100_dinov2.npz --model Qwen/Qwen3-4B --device cuda:0 --roots 8 --seed-base 124801 --json runs/so16_sealed/w2b_2concept_relational_qwen3_4b_x299.json` and concurrently `--model HuggingFaceTB/SmolLM2-1.7B-Instruct --device cuda:1 --roots 8 --seed-base 124801 --json runs/so16_sealed/w2b_2concept_relational_smollm2_1p7b_x299.json` |
| **W2C** | `e284573` | `ce6b932` | Lenobox | `g++ -O3 -std=c++20 src/so16_w2c_endogenous_rule_adaptation.cpp -o /tmp/so16_w2c && /tmp/so16_w2c --roots 16 --seed-base 124601 --json runs/so16_sealed/w2c_endogenous_rule_adaptation_lenobox.json` |
| **W2D** | `e284573` | `ce6b932` | M5 Pro | `python3 src/so16_w2d_anchor_span_boundary.py --roots 16 --seed-base 124701 --json runs/so16_sealed/w2d_anchor_span_boundary_m5pro.json` |
| **W3B** | `c4f38d9` | `f7180f9` | x299 Dual-GPU | `HF_HOME=/mnt/work/cache/huggingface /mnt/work/sc13_venv/.venv/bin/python src/so16_w3b_fallible_llm_and_tokenfree_x299.py --feats /tmp/cifar100_dinov2.npz --model Qwen/Qwen3-4B --device cuda:0 --roots 8 --seed-base 125001 --json runs/so16_sealed/w3b_fallible_llm_qwen3_4b_x299.json` and concurrently `--model HuggingFaceTB/SmolLM2-1.7B-Instruct --device cuda:1 --roots 8 --seed-base 125001 --json runs/so16_sealed/w3b_fallible_llm_smollm2_1p7b_x299.json` |
| **W3C** | `c4f38d9` | `ed97e65` | Lenobox | `g++ -O3 -std=c++20 src/so16_w3c_longitudinal_continuum_30k.cpp -o /tmp/so16_w3c && /tmp/so16_w3c --bin /tmp/sc16_cifar100_3organs.bin --roots 16 --seed-base 125101 --json runs/so16_sealed/w3c_longitudinal_continuum_15k_lenobox.json` |
| **W4A** | `a37d8cc` | `ed97e65` | M5 Pro | `python3 src/so16_w4a_endogenous_epistemic_curriculum.py --roots 16 --seed-base 125201 --json runs/so16_sealed/w4a_endogenous_epistemic_curriculum_m5pro.json` |
| **W4B** | `36b8f0c` | `b3a51c7` | M5 Pro | `python3 src/so16_w4b_crossmodal_vision_to_late_text.py --roots 16 --seed-base 125301 --json runs/so16_sealed/w4b_crossmodal_vision_to_late_text_m5pro.json` |
| **W4C** | `36b8f0c` | `b3a51c7` | M5 Pro | `python3 src/so16_w4c_silent_recombination_provenance.py --roots 16 --seed-base 125401 --json runs/so16_sealed/w4c_silent_recombination_provenance_m5pro.json` |
| **W4D** | `d9013a0` | `2f68de9` | M5 Pro | `python3 src/so16_w4d_multilingual_experience_precedes_language.py --roots 16 --seed-base 125501 --json runs/so16_sealed/w4d_cross_lingual_experience_precedes_language_m5pro.json` |
| **W5A** | `7bad930` | `bea826e` | x299 Dual-GPU | `HF_HOME=/mnt/work/cache/huggingface /mnt/work/sc13_venv/.venv/bin/python src/so16_w5a_taskcond_tokenfree_hidden_x299.py --feats /tmp/cifar100_dinov2.npz --model Qwen/Qwen3-4B --device cuda:0 --roots 8 --seed-base 125601 --json runs/so16_sealed/w5a_taskcond_tokenfree_qwen3_4b_x299.json` and concurrently `--model HuggingFaceTB/SmolLM2-1.7B-Instruct --device cuda:1 --roots 8 --seed-base 125601 --json runs/so16_sealed/w5a_taskcond_tokenfree_smollm2_1p7b_x299.json` |
| **W5B** | `6787801` | `7bad930` | M5 Pro | `python3 src/so16_w5b_multiorgan_active_foraging_m5pro.py --roots 16 --seed-base 125701 --json runs/so16_sealed/w5b_multiorgan_active_foraging_m5pro.json` |
| **W5C** | `6787801` | `7bad930` | Lenobox | `g++ -O3 -std=c++20 src/so16_w5c_multihop_echo_chamber_guardrail.cpp -o /tmp/so16_w5c && /tmp/so16_w5c --bin /tmp/sc16_cifar100_3organs.bin --roots 16 --seed-base 125801 --json runs/so16_sealed/w5c_multihop_echo_chamber_guardrail_lenobox.json` |

*(Provenance notes on immutable frozen artifacts: `so16_w3c_longitudinal_continuum_30k.cpp` runs `ticks=15000` with in-process `st.save`/`st_ckpt.init/load` at `t=7500` on `4` roots comparing final `W_old`/`W_new` weights only — JSON key `ckpt_t15000` and title are stale and kept immutable; `so16_w5a_taskcond_tokenfree_hidden_x299.py` runs `n_sup=4` per `SO16_PROSPECTIVE_SPEC_W5.md`, overriding two stale docstring comments.)*
