# EXP-0012 SO-14 — Reproduction Guide & Immutable Provenance Manifest

All 12 sealed SO-14 waves follow strict **2-commit prospective provenance** (Freeze SHA before sealed execution → Sealed JSON SHA with zero post-freeze edits to frozen source/spec). All discovery probes (Track B W4–W6, Track D) are committed separately (`1a434aa`) and labeled explicitly as discovery.

---

## 1. Exact Provenance Table (Freeze SHA → Sealed Results SHA)

| Wave | Prospective Spec | Freeze SHA | Sealed JSON SHA | Sealed Seeds & Host(s) | Sealed JSON Artifact(s) |
|---|---|---|---|---|---|
| **Track A W1** | `SO14_PROSPECTIVE_SPEC.md` | `37c56fe` | `aa49ed6` (+`fe63822` ckpt) | `120201..120216` (M5 + x299) | `runs/so14_sealed/track_a_w1_temporal_validity_{m5pro,x299}.json`, `track_a_w1_ckpt_audit.json` |
| **Track C1** | `SO14_PROSPECTIVE_SPEC.md` | `1fad4a1` | `01343a4` | `120101..120116` (M5 + x299) | `runs/so14_sealed/track_c1_loop_forensics_{m5pro,x299}.json` |
| **Track C2** | `SO14_PROSPECTIVE_SPEC.md` | `1fad4a1` | `01343a4` | `120101..120108` (M5 Metal) | `runs/so14_sealed/track_c2_phase_metal_m5pro.json` |
| **Track A W2** | `SO14_PROSPECTIVE_SPEC_W2.md` | `02f6b6e` | `cd311d0` | `120401..120416` (M5 + x299) | `runs/so14_sealed/track_a_w2_grounded_caution_{m5pro,x299}.json` |
| **Track A W3** | `SO14_PROSPECTIVE_SPEC_W3.md` | `4f65bd7` | `fe63822` | `120501..120516` (M5 + x299) | `runs/so14_sealed/track_a_w3_transplant_dd_{m5pro,x299}.json` |
| **Track B W1** | `SO14_PROSPECTIVE_SPEC.md` | `880236e` | `fcb0aa0` | `120301..120308` (x299) | `runs/so14_sealed/track_b_w1_{qwen3_4b,smollm2_1p7b}_x299.json` |
| **Track A W4** | `SO14_PROSPECTIVE_SPEC_W4.md` | `1eed2bd` | `2dfd1cc` | `120801..120824` (M5+Lbx+x299) | `runs/so14_sealed/track_a_w4_kalman_lms_{m5pro,lenobox,x299}.json` |
| **Track C3A/B** | `SO14_PROSPECTIVE_SPEC_C3.md` | `6f0127b` | `d0dbeaa` | `120601..120608` (M5 Metal/CPU) | `runs/so14_sealed/track_c3a_plastic_metal_m5pro.json`, `track_c3b_clean_loop_m5pro.json` |
| **Track C3B-v2** | `SO14_PROSPECTIVE_SPEC_C3B_V2.md` | `5a451cd` | `95d82e4` | `120901..120916` (M5 + Lbx) | `runs/so14_sealed/track_c3b_v2_clean_loop_{m5pro,lenobox}.json` |
| **Track A W5** | `SO14_PROSPECTIVE_SPEC_W5.md` | `46f8d69` | `982a68f` | `121101..121124` (M5+Lbx+x299) | `runs/so14_sealed/track_a_w5_silent_reconsideration_{m5pro,lenobox,x299}.json` |
| **Track C4** | `SO14_PROSPECTIVE_SPEC_C4.md` | `7e419b4` | `491b168` | `121001..121008` (M5 Metal) | `runs/so14_sealed/track_c4_ctc_compositional_metal_m5pro.json` |
| **Track B W2** | `SO14_PROSPECTIVE_SPEC_B2.md` | `4ac5d15` | `24fb92f` | `120701..120708` (x299) | `runs/so14_sealed/track_b_w2_midlayer_{qwen3_4b,smollm2_1p7b}_x299.json` |
| **Track B W3** | *(forward-only oracle diagnostic)* | `138a5da` | `138a5da` | deterministic (x299 dual-GPU) | `runs/so14_sealed/track_b_w3_oracle_decomp_{qwen3_4b,smollm2_1p7b}_x299.json` |
| **Track C5** | `SO14_PROSPECTIVE_SPEC_C5.md` | `4643baa` | `a1203d7` | `121201..121208` (M5 Metal) | `runs/so14_sealed/track_c5_capacity_metal_m5pro.json` |
| **Track C6** | `SO14_PROSPECTIVE_SPEC_C6.md` | `152c52a` | `75cc474` | `121501..121508` (M5 Metal) | `runs/so14_sealed/track_c6_higher_dim_phase_metal_m5pro.json` |
| **Track C7** | `SO14_PROSPECTIVE_SPEC_C7.md` | `df62b73` | `8144279` | `121401..121416` (Lenobox) | `runs/so14_sealed/track_c7_embodied_ctc_loop_lenobox.json` |
| **Track A W6** | `SO14_PROSPECTIVE_SPEC_W6.md` | `bcd1097` | `222e1be` | `121701..121716` (Lenobox) | `runs/so14_sealed/track_a_w6_inferential_reconsideration_lenobox.json` |
| **Track E** | `SO14_PROSPECTIVE_SPEC_E.md` | `2a0b2ad` | `45ba93a` | `121901..121916` (Lenobox) | `runs/so14_sealed/track_e_epistemic_saccades_lenobox.json` |

---

## 2. Key Reproducible Build & Run Commands

### Apple M5 Pro Metal GPU (Objective-C++ Runtime Shader Compile — No `xcrun metal` CLI Required)
```bash
# Track C6 (S^3 Quaternions & T^2 Dual-Band Phase Manifolds, N=2048, n=8)
clang++ -O3 -std=c++20 -fobjc-arc -framework Metal -framework Foundation -pthread \
  experiments/EXP-0012-regenerative-computational-media/src/so14_track_c6_higher_dim_phase_metal.mm \
  -o /tmp/so14_c6
/tmp/so14_c6 --seed-start 121501 --n-seeds 8 --out /tmp/c6_repro.json

# Track C5 (M=2,3,4 Shared-Hub Capacity Boundary & 3-Way CTC, N=2048..4096, n=8)
clang++ -O3 -std=c++20 -fobjc-arc -framework Metal -framework Foundation -pthread \
  experiments/EXP-0012-regenerative-computational-media/src/so14_track_c5_capacity_boundary_metal.mm \
  -o /tmp/so14_c5
/tmp/so14_c5 --seed-start 121201 --n-seeds 8 --out /tmp/c5_repro.json
```

### Native C++20 CPU (M5 Pro `clang++` or Lenobox / x299 `g++`)
```bash
# Track C7 (Embodied Complex-Phase CTC L1-L4 Loop with Unitary Shams, n=16)
g++ -O3 -std=c++20 -pthread -Iexperiments/EXP-0012-regenerative-computational-media/src \
  experiments/EXP-0012-regenerative-computational-media/src/so14_track_c7_embodied_ctc_loop.cpp \
  -o /tmp/so14_c7
/tmp/so14_c7 --threads 8 --seed-start 121401 --n-seeds 16 --ticks 4000 --out /tmp/c7_repro.json

# Track A Wave 5 (Stimulus-Free Silent Reconsideration, n=8 per host)
clang++ -O3 -std=c++20 -pthread -Iexperiments/EXP-0012-regenerative-computational-media/src \
  experiments/EXP-0012-regenerative-computational-media/src/so14_track_a_w5_silent_reconsideration.cpp \
  -o /tmp/so14_a_w5
/tmp/so14_a_w5 --seed-start 121101 --n-seeds 8 --threads 8 --host m5pro --mode sealed --out /tmp/w5_repro.json

# Track A Wave 6 (Zero-Clock Cross-Context Inferential Reconsideration, n=16)
g++ -O3 -std=c++20 -pthread -Iexperiments/EXP-0012-regenerative-computational-media/src \
  experiments/EXP-0012-regenerative-computational-media/src/so14_track_a_w6_inferential_reconsideration.cpp \
  -o /tmp/so14_a_w6
/tmp/so14_a_w6 --seed-start 121701 --n-seeds 16 --threads 8 --host lenobox --mode sealed --out /tmp/w6_repro.json

# Track D Discovery (Autonomous Local Plasticity Rule Discovery, M5 Pro CPU 8t)
clang++ -O3 -std=c++20 -pthread \
  experiments/EXP-0012-regenerative-computational-media/src/so14_track_d_evolved_local_rules.cpp \
  -o /tmp/so14_d
/tmp/so14_d --threads 8 --out /tmp/track_d_repro.json
```

### x299 Dual-GPU PyTorch/CUDA `bf16` (Offline Cached Weights Only)
- Models (`HF_HOME=/mnt/work/cache/huggingface`, `local_files_only=True`):
  - `Qwen/Qwen3-4B` rev `1cfa9a7208912126459214e8b04321603b3df60c` (`cuda:0`, RTX 3080 Ti)
  - `HuggingFaceTB/SmolLM2-1.7B-Instruct` rev `31b70e2e869a7173562077fd711b654946d38674` (`cuda:1`, RTX 3060)
- Dataset: `experiments/EXP-0012-regenerative-computational-media/configs/so14_track_b_relations_v1.json` (committed, entity-disjoint `C=28` / `U=12`).
```bash
# Track B Wave 2 (Mid-Layer Gated Residual Injection, n=8)
HF_HOME=/mnt/work/cache/huggingface /mnt/work/sc13_venv/.venv/bin/python \
  experiments/EXP-0012-regenerative-computational-media/src/so14_track_b_w2_midlayer_organ.py \
  --model HuggingFaceTB/SmolLM2-1.7B-Instruct --device cuda:1 --sensory-mode lmid \
  --seed-start 120701 --n-seeds 8 --out /tmp/b_w2_smol_repro.json
```

---

## 3. Clean-Checkout Verification Log
- **Track A Wave 3 (`git archive 4f65bd7` on M5 Pro):** `60/60` fields exact match (`max_abs_diff = 0.0000000000`).
- **Track E (`git archive 2a0b2ad` on Lenobox `g++`):** `2052/2052` numeric fields matched (`max_abs_diff = 0.0003` solely from wall-clock timing; all metric fields exact `0.0000000000`). Independent M5 Pro `clang++` replication (`0.04 s`) also reproduced all 8-arm discriminations (`HO_Cos = 0.7178`, `HO_Acc = 0.7912`, `Ad_Algn = 0.6229 vs 0.3157`).
