# EXP-0012 SO-16 — Complete Reproduction & Provenance Guide

- **Campaign:** SO-16 (*A Developing Continuum: Experiential Education and Lifelong Adaptation*)
- **Charter:** [olostan/SynapticContinuum#78](https://github.com/olostan/SynapticContinuum/issues/78)
- **Branch:** `experiment/exp-0012-so16-developing-continuum`
- **Verified Base `main` SHA:** `7b8f07b347673189333299291627f41d9d6cfe2a`
- **Fresh Seed Bands (verified non-overlapping with SO-08..SO-15):**
  - Discovery: `224xxx` / `225xxx`
  - Sealed Confirmation: `124xxx` / `125xxx` (`1241xx..1258xx`)
- **Sealed Evidence Directory:** `experiments/EXP-0012-regenerative-computational-media/runs/so16_sealed/` (`21` compact per-root JSONs across `17` prospectively frozen suites).

---

## 1. Host & Software Environment

| Host | Hardware | Compiler / Runtime | Role in SO-16 |
|---|---|---|---|
| **M5 Pro** | Apple M5 Pro (`18c`, `64 GiB` unified RAM, MPS/Metal) | `Python 3.11`, `PyTorch 2.x` (MPS), `clang++ -O3 -std=c++20` | `W1A`, `W1B`, `W2A`, `W2D`, `W4A`, `W4B`, `W4C`, `W4D`, `W5B` + MPS vision/text feature extraction |
| **x299** | Intel i9-10920X (`24t`, `61 GiB` RAM) + RTX 3080 Ti `12 GiB` (`cuda:0`) + RTX 3060 `12 GiB` (`cuda:1`) | `/mnt/work/sc13_venv/.venv/bin/python` (`bf16`, `HF_HOME=/mnt/work/cache/huggingface`, `local_files_only=True`) | Concurrent dual-GPU sealed suites: `W1C`, `W2B`, `W3B`, `W5A` (`Qwen/Qwen3-4B` on `cuda:0`, `HuggingFaceTB/SmolLM2-1.7B-Instruct` on `cuda:1`) |
| **Lenobox** | `12` CPU threads, `29 GiB` RAM | `g++ -O3 -std=c++20` | `W1D`, `W2C`, `W3C` (`15,000`-tick longitudinal life + OS-process ckpt), `W5C` (`5,000`-tick multi-hop echo-chamber guardrail) |

---

## 2. Dataset & Derived-Feature Provenance (SHA-256)

Bulk `.npz`/`.bin` caches and model weights live outside Git under `/tmp/sc16_data/`, `/tmp/sc15_data/`, and local HF caches (`local_files_only=True`).

| Cached File | Upstream Public Source & Models | SHA-256 |
|---|---|---|
| `/tmp/sc16_data/cifar100_3organs.npz` | Public `CIFAR-100` (`2,400` balanced images, `24`/class) extracted on M5 Pro MPS via `torchvision` `ResNet18`, `facebook/dinov2-small`, `google/vit-base-patch16-224` | `75a86c44f75f73b324715a6ef0fc09cdcbeb602abd49fa7b412a32fa9295a861` |
| `/tmp/sc16_cifar100_3organs.bin` | Deterministic float32 binary export of `cifar100_3organs.npz` for C++20 `W3C` & `W5C` on Lenobox | `59ed9f4d73c2bdb3d36839facbc72a8168b7bd629e88cfe2caf63af999aa4b9e` |
| `/tmp/sc16_data/cifar100_bge_small.npz` | `BAAI/bge-small-en-v1.5` embeddings of `100` `CIFAR-100` class phrases (`W4B`) | `7ba78c6b0b63af3b4b558199b7117cc8d081ae14e09f48e9b29e46d4ce764d03` |
| `/tmp/sc16_data/cifar100_me5_5langs.npz` | `intfloat/multilingual-e5-small` embeddings of `100` `CIFAR-100` class phrases in `EN/ES/FR/DE/UK` (`W4D`, deterministic curated translation table in `so16_w4d_multilingual_experience_precedes_language.py`) | `a7c1410b943120e619a77a5b85e1da9314cfb8cb33293a79be022b6ed5b80a08` |
| `/tmp/sc15_data/cifar100_dinov2.npz` | Public `CIFAR-100` (`facebook/dinov2-small`, `100` classes, `6` binary physical/taxonomic properties) — shared identically on M5 Pro and x299 `/tmp/cifar100_dinov2.npz` | `58c94100abc60ecdcebaea410c38d9492c7ed7e5a6915d6f0e5962ec3ea62890` |
| `/tmp/sc15_data/imagenette_diverse_organs.npz` | Public `Imagenette2-160` (`DINOv2-ViT-S/14`, `ResNet18`, `ViT-B/16`) used in `W2A` | `8f3b4962dffa07ec6a5843a07cf51274bb13939dc999576e27249edabb46248a` |

---

## 3. Exact Sealed Execution Commands & Prospective Freeze Ledger

All commands run from `experiments/EXP-0012-regenerative-computational-media/`.

| Suite | Freeze SHA | Sealed Commit | Host | Exact Sealed Command |
|---|---|---|---|---|
| **W1A** | `09c1360` | `89bde9a` | M5 Pro | `python3 src/so16_w1a_experiential_commissioning.py --roots 16 --seed-base 124101 --json runs/so16_sealed/w1a_experiential_commissioning_m5pro.json` |
| **W1B** | `09c1360` | `89bde9a` | M5 Pro | `clang++ -O3 -std=c++20 src/so16_w1b_coldstart_functional_admission.cpp -o /tmp/so16_w1b && /tmp/so16_w1b --roots 16 --seed-base 124201 --json runs/so16_sealed/w1b_coldstart_functional_admission_m5pro.json` |
| **W1C** | `09c1360` | `89bde9a` | x299 Dual-GPU | `HF_HOME=/mnt/work/cache/huggingface /mnt/work/sc13_venv/.venv/bin/python src/so16_w1c_patchscopes_controls_x299.py --model Qwen/Qwen3-4B --device cuda:0 --roots 8 --seed-base 124301 --json runs/so16_sealed/w1c_patchscopes_controls_qwen3_4b_x299.json` (and `HuggingFaceTB/SmolLM2-1.7B-Instruct` on `cuda:1`) |
| **W1D** | `09c1360` | `89bde9a` | Lenobox | `g++ -O3 -std=c++20 src/so16_w1d_fair_phase_vs_real2d.cpp -o /tmp/so16_w1d && /tmp/so16_w1d --roots 16 --seed-base 124401 --json runs/so16_sealed/w1d_fair_phase_vs_real2d_lenobox.json` |
| **W2A** | `e284573` | `ce6b932` | M5 Pro | `python3 src/so16_w2a_consequential_active_foraging.py --roots 16 --seed-base 124501 --json runs/so16_sealed/w2a_consequential_active_foraging_m5pro.json` |
| **W2B** | `e284573` | `ce6b932` | x299 Dual-GPU | `... src/so16_w2b_2concept_relational_x299.py --model Qwen/Qwen3-4B --device cuda:0 --roots 8 --seed-base 124801 --json runs/so16_sealed/w2b_2concept_relational_qwen3_4b_x299.json` (and `SmolLM2-1.7B-Instruct` on `cuda:1`) |
| **W2C** | `e284573` | `ce6b932` | Lenobox | `g++ -O3 -std=c++20 src/so16_w2c_endogenous_rule_adaptation.cpp -o /tmp/so16_w2c && /tmp/so16_w2c --roots 16 --seed-base 124601 --json runs/so16_sealed/w2c_endogenous_rule_adaptation_lenobox.json` |
| **W2D** | `e284573` | `ce6b932` | M5 Pro | `python3 src/so16_w2d_anchor_span_boundary.py --roots 16 --seed-base 124701 --json runs/so16_sealed/w2d_anchor_span_boundary_m5pro.json` |
| **W3B** | `c4f38d9` | `f7180f9` | x299 Dual-GPU | `... src/so16_w3b_fallible_llm_and_tokenfree_x299.py --model Qwen/Qwen3-4B --device cuda:0 --roots 8 --seed-base 125001 --json runs/so16_sealed/w3b_fallible_llm_qwen3_4b_x299.json` (and `SmolLM2-1.7B-Instruct` on `cuda:1`) |
| **W3C** | `c4f38d9` | `ed97e65` | Lenobox | `g++ -O3 -std=c++20 src/so16_w3c_longitudinal_continuum_30k.cpp -o /tmp/so16_w3c && /tmp/so16_w3c --bin /tmp/sc16_cifar100_3organs.bin --roots 16 --seed-base 125101 --json runs/so16_sealed/w3c_longitudinal_continuum_15k_lenobox.json` |
| **W4A** | `a37d8cc` | `ed97e65` | M5 Pro | `python3 src/so16_w4a_endogenous_epistemic_curriculum.py --roots 16 --seed-base 125201 --json runs/so16_sealed/w4a_endogenous_epistemic_curriculum_m5pro.json` |
| **W4B** | `36b8f0c` | `b3a51c7` | M5 Pro | `python3 src/so16_w4b_crossmodal_vision_to_late_text.py --roots 16 --seed-base 125301 --json runs/so16_sealed/w4b_crossmodal_vision_to_late_text_m5pro.json` |
| **W4C** | `36b8f0c` | `b3a51c7` | M5 Pro | `python3 src/so16_w4c_silent_recombination_provenance.py --roots 16 --seed-base 125401 --json runs/so16_sealed/w4c_silent_recombination_provenance_m5pro.json` |
| **W4D** | `d9013a0` | `2f68de9` | M5 Pro | `python3 src/so16_w4d_multilingual_experience_precedes_language.py --roots 16 --seed-base 125501 --json runs/so16_sealed/w4d_cross_lingual_experience_precedes_language_m5pro.json` |
| **W5A** | `7bad930` | `bea826e` | x299 Dual-GPU | `... src/so16_w5a_taskcond_tokenfree_hidden_x299.py --model Qwen/Qwen3-4B --device cuda:0 --roots 8 --seed-base 125601 --json runs/so16_sealed/w5a_taskcond_tokenfree_qwen3_4b_x299.json` (and `SmolLM2-1.7B-Instruct` on `cuda:1`) |
| **W5B** | `6787801` | `7bad930` | M5 Pro | `python3 src/so16_w5b_multiorgan_active_foraging_m5pro.py --roots 16 --seed-base 125701 --json runs/so16_sealed/w5b_multiorgan_active_foraging_m5pro.json` |
| **W5C** | `6787801` | `7bad930` | Lenobox | `g++ -O3 -std=c++20 src/so16_w5c_multihop_echo_chamber_guardrail.cpp -o /tmp/so16_w5c && /tmp/so16_w5c --bin /tmp/sc16_cifar100_3organs.bin --roots 16 --seed-base 125801 --json runs/so16_sealed/w5c_multihop_echo_chamber_guardrail_lenobox.json` |

*(Provenance notes: `so16_w3c_longitudinal_continuum_30k.cpp` runs `ticks=15000` with `t=7500` separate-OS-process checkpointing per `SO16_PROSPECTIVE_SPEC_W3.md`; `so16_w5a_taskcond_tokenfree_hidden_x299.py` runs `n_sup=4` per `SO16_PROSPECTIVE_SPEC_W5.md`, overriding two stale docstring comments.)*
