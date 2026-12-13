# EXP-0012 SO-14 — Exact Reproduction Manifest & Provenance Table (PI-Reconciled)

Every experiment executed in SO-14 is enumerated individually below with its **exact verified filename on disk**, freeze SHA, result/commit SHA, mode (`sealed`, `diagnostic`, or `discovery`), seed band, host(s), and artifact availability. All frozen sources, specs, and sealed JSONs are untouched post-freeze.

---

## 1. Complete Experiment-by-Experiment Provenance Table

### A. Prospectively Frozen & Sealed Experiments (16 Sealed Experiments with Committed JSONs; + C3B Original Superseded)

| ID | Prospective Spec (Exact Path under `experiments/EXP-0012-.../`) | Source File (`src/...`) | Freeze SHA | Sealed SHA | Seeds & Host(s) | Committed Sealed JSON Artifact(s) (`runs/so14_sealed/...`) |
|---|---|---|---|---|---|---|
| **A-W1** | `SO14_PROSPECTIVE_SPEC_A.md` | `so14_track_a_temporal.cpp` | `37c56fe` | `aa49ed6` (+`fe63822`) | `120201..120216` (M5 + x299) | `track_a_w1_m5pro.json`, `track_a_w1_x299.json`, `track_a_w1_ckpt_audit.json` |
| **A-W2** | `SO14_PROSPECTIVE_SPEC_A_W2.md` | `so14_track_a_w2_reinstatement.cpp` | `02f6b6e` | `cd311d0` | `120401..120416` (M5 + x299) | `track_a_w2_m5pro.json`, `track_a_w2_x299.json` |
| **A-W3** | `SO14_PROSPECTIVE_SPEC_A_W3.md` | `so14_track_a_w3_unconfounded_tx.cpp` | `4f65bd7` | `fe63822` | `120501..120516` (M5 + x299) | `track_a_w3_m5pro.json`, `track_a_w3_x299.json` |
| **A-W4** | `SO14_PROSPECTIVE_SPEC_A_W4.md` | `so14_track_a_w4_autonomous_reinstatement.cpp` | `1eed2bd` | `2dfd1cc` | `120801..120824` (M5+Lbx+x299) | `track_a_w4_m5pro.json`, `track_a_w4_lenobox.json`, `track_a_w4_x299.json` |
| **A-W5** | `SO14_PROSPECTIVE_SPEC_A_W5.md` | `so14_track_a_w5_silent_reconsideration.cpp` | `46f8d69` | `982a68f` | `121101..121124` (M5+Lbx+x299) | `track_a_w5_m5pro.json`, `track_a_w5_lenobox.json`, `track_a_w5_x299.json` |
| **A-W6** | `SO14_PROSPECTIVE_SPEC_W6.md` | `so14_track_a_w6_inferential_reconsideration.cpp` | `bcd1097` | `222e1be` | `121701..121716` (Lenobox) | `track_a_w6_inferential_reconsideration_lenobox.json` |
| **B-W1** | `SO14_PROSPECTIVE_SPEC_B.md` | `so14_track_b_live_organ.py` | `880236e` | `fcb0aa0` | `120301..120308` (x299) | `track_b_qwen3_4b_x299.json`, `track_b_smollm2_1p7b_x299.json` |
| **B-W2** | `SO14_PROSPECTIVE_SPEC_B_W2.md` | `so14_track_b_w2_midlayer_organ.py` | `4ac5d15` | `24fb92f` | `120701..120708` (x299) | `track_b_w2_qwen3_4b_x299.json`, `track_b_w2_smollm2_1p7b_x299.json` |
| **C1** | `SO14_PROSPECTIVE_SPEC_C.md` | `so14_track_c1_loop_forensics.cpp` | `1fad4a1` | `01343a4` | `120101..120116` (M5 + x299) | `track_c1_m5pro.json`, `track_c1_x299.json` |
| **C2** | `SO14_PROSPECTIVE_SPEC_C.md` | `so14_track_c2_metal_phase.mm` | `1fad4a1` | `01343a4` | `120101..120108` (M5 Metal) | `track_c2_metal_m5pro.json` |
| **C3A** | `SO14_PROSPECTIVE_SPEC_C3.md` | `so14_track_c3_plastic_phase_metal.mm` | `6f0127b` | `d0dbeaa` | `120601..120608` (M5 Metal) | `track_c3_plastic_phase_m5pro.json` *(note: original C3B ran in `d0dbeaa` stdout without a committed JSON and was superseded by C3B-v2)* |
| **C3B-v2** | `SO14_PROSPECTIVE_SPEC_C3B_V2.md` | `so14_track_c3b_v2_loop.cpp` | `5a451cd` | `95d82e4` | `120901..120916` (M5 + Lbx) | `track_c3b_v2_m5pro.json`, `track_c3b_v2_lenobox.json` |
| **C4** | `SO14_PROSPECTIVE_SPEC_C4.md` | `so14_track_c4_ctc_compositional_metal.mm` | `7e419b4` | `491b168` | `121001..121008` (M5 Metal) | `track_c4_ctc_metal_m5pro.json` |
| **C5** | `SO14_PROSPECTIVE_SPEC_C5.md` | `so14_track_c5_capacity_boundary_metal.mm` | `4643baa` | `a1203d7` | `121201..121208` (M5 Metal) | `track_c5_capacity_metal_m5pro.json` |
| **C6** | `SO14_PROSPECTIVE_SPEC_C6.md` | `so14_track_c6_higher_dim_phase_metal.mm` | `152c52a` | `75cc474` | `121501..121508` (M5 Metal) | `track_c6_higher_dim_phase_metal_m5pro.json` |
| **C7** | `SO14_PROSPECTIVE_SPEC_C7.md` | `so14_track_c7_embodied_ctc_loop.cpp` | `df62b73` | `8144279` | `121401..121416` (Lenobox) | `track_c7_embodied_ctc_loop_lenobox.json` *(pooled arm summaries only; per-root JSON unavailable)* |
| **E** | `SO14_PROSPECTIVE_SPEC_E.md` | `so14_track_e_epistemic_saccades.cpp` | `2a0b2ad` | `45ba93a` | `121901..121916` (Lenobox) | `track_e_epistemic_saccades_lenobox.json` |

### B. Deterministic Forward-Only Diagnostic (1 Diagnostic — NOT Prospectively Sealed)

| ID | Source File (`src/...`) | Commit SHA | Mode & Host | Committed Diagnostic JSON(s) (`runs/so14_sealed/...`) |
|---|---|---|---|---|
| **B-W3** | `so14_track_b_w3_oracle_info_loss.py` | `138a5da` | Deterministic forward-only oracle, x299 dual-GPU (same commit as output) | `track_b_w3_oracle_qwen3_4b_x299.json`, `track_b_w3_oracle_smollm2_1p7b_x299.json` |

### C. Discovery-Only Probes (4 Probes — Temporary Discovery JSONs Not Retained in Repo)

| ID | Source File (`src/...`) | Commit SHA | Seeds & Host | Artifact Availability |
|---|---|---|---|---|
| **B-W4** | `so14_track_b_w4_multislot_organ.py` | `1a434aa` | `221301..221304` (`n=4`, x299 dual-GPU) | Script committed; temporary x299 discovery JSON not retained |
| **B-W5** | `so14_track_b_w5_unsupervised_anchor_organ.py` | `1a434aa` | `221501..221504` (`n=4`, x299 dual-GPU) | Script committed; temporary x299 discovery JSON not retained |
| **B-W6** | `so14_track_b_w6_weak_sensory_anchor_organ.py` | `1a434aa` | `221801..221804` (`n=4`, x299 dual-GPU) | Script committed; temporary x299 discovery JSON not retained |
| **Track D** | `so14_track_d_evolved_local_rules.cpp` | `1a434aa` | `221601..221604` (`n=4`, M5 Pro CPU 8t) | Script committed; temporary `/tmp/so14_track_d_results.json` not retained |

---

## 2. Exact Reproducible Commands

### Apple M5 Pro Metal GPU (`clang++` Runtime Shader Compile — No `xcrun metal` CLI Required)
```bash
# C5 (M=2,3,4 Shared-Hub Capacity Boundary & 3-Way CTC, N=2048..4096, n=8)
clang++ -O3 -std=c++20 -fobjc-arc -framework Metal -framework Foundation -pthread \
  experiments/EXP-0012-regenerative-computational-media/src/so14_track_c5_capacity_boundary_metal.mm \
  -o /tmp/so14_c5
/tmp/so14_c5 --seed-start 121201 --n-seeds 8 --out /tmp/c5_repro.json

# C6 (S^3 Quaternions & T^2 Dual-Band Phase Manifolds, N=2048, n=8)
clang++ -O3 -std=c++20 -fobjc-arc -framework Metal -framework Foundation -pthread \
  experiments/EXP-0012-regenerative-computational-media/src/so14_track_c6_higher_dim_phase_metal.mm \
  -o /tmp/so14_c6
/tmp/so14_c6 --seed-start 121501 --n-seeds 8 --out /tmp/c6_repro.json
```

### Native C++20 CPU (M5 Pro `clang++` or Lenobox / x299 `g++`)
```bash
# Track A Wave 6 (Zero-Clock Cross-Context Inferential Reconsideration, n=16)
g++ -O3 -std=c++20 -pthread -Iexperiments/EXP-0012-regenerative-computational-media/src \
  experiments/EXP-0012-regenerative-computational-media/src/so14_track_a_w6_inferential_reconsideration.cpp \
  -o /tmp/so14_a_w6
/tmp/so14_a_w6 --seed-start 121701 --n-seeds 16 --threads 8 --host lenobox --mode sealed --out /tmp/w6_repro.json

# Track C7 (Embodied Complex-Phase CTC with Unitary Shams, n=16)
g++ -O3 -std=c++20 -pthread -Iexperiments/EXP-0012-regenerative-computational-media/src \
  experiments/EXP-0012-regenerative-computational-media/src/so14_track_c7_embodied_ctc_loop.cpp \
  -o /tmp/so14_c7
/tmp/so14_c7 --threads 8 --seed-start 121401 --n-seeds 16 --ticks 4000 --out /tmp/c7_repro.json

# Track E (Epistemic Saccades 8-Arm Synthetic Discriminator, n=16)
g++ -O3 -std=c++20 -pthread \
  experiments/EXP-0012-regenerative-computational-media/src/so14_track_e_epistemic_saccades.cpp \
  -o /tmp/so14_e
/tmp/so14_e --seed-start 121901 --seed-count 16 --threads 8 --out-json /tmp/e_repro.json

# Track D Discovery (Autonomous Local Plasticity Rule Search, M5 Pro CPU 8t)
clang++ -O3 -std=c++20 -pthread \
  experiments/EXP-0012-regenerative-computational-media/src/so14_track_d_evolved_local_rules.cpp \
  -o /tmp/so14_d
/tmp/so14_d --threads 8 --out /tmp/d_repro.json
```

### x299 Dual-GPU PyTorch/CUDA `bf16` (Offline Cached Weights Only)
- **Models (`HF_HOME=/mnt/work/cache/huggingface`, `local_files_only=True`):**
  - `Qwen/Qwen3-4B` rev `1cfa9a7208912126459214e8b04321603b3df60c` (`cuda:0`, RTX 3080 Ti)
  - `HuggingFaceTB/SmolLM2-1.7B-Instruct` rev `31b70e2e869a7173562077fd711b654946d38674` (`cuda:1`, RTX 3060)
- **Dataset:** `experiments/EXP-0012-regenerative-computational-media/configs/datasets/so14_track_b_relations_v1.json` (entity-disjoint `C = 28` / `U = 12`).
```bash
# Track B Wave 2 (Both Families — Mid-Layer Gated Residual Injection, n=8)
HF_HOME=/mnt/work/cache/huggingface /mnt/work/sc13_venv/.venv/bin/python \
  experiments/EXP-0012-regenerative-computational-media/src/so14_track_b_w2_midlayer_organ.py \
  --model Qwen/Qwen3-4B --sensory-model HuggingFaceTB/SmolLM2-1.7B-Instruct \
  --device cuda:0 --sensory-mode lmid --seed-start 120701 --n-seeds 8 --out /tmp/b_w2_qwen_repro.json

HF_HOME=/mnt/work/cache/huggingface /mnt/work/sc13_venv/.venv/bin/python \
  experiments/EXP-0012-regenerative-computational-media/src/so14_track_b_w2_midlayer_organ.py \
  --model HuggingFaceTB/SmolLM2-1.7B-Instruct --sensory-model Qwen/Qwen3-4B \
  --device cuda:1 --sensory-mode lmid --seed-start 120701 --n-seeds 8 --out /tmp/b_w2_smol_repro.json

# Track B Discovery Probes (W4, W5, W6 — example invocation)
HF_HOME=/mnt/work/cache/huggingface /mnt/work/sc13_venv/.venv/bin/python \
  experiments/EXP-0012-regenerative-computational-media/src/so14_track_b_w4_multislot_organ.py \
  --model Qwen/Qwen3-4B --device cuda:0 --seed-start 221301 --n-seeds 4 --out /tmp/b_w4_repro.json
HF_HOME=/mnt/work/cache/huggingface /mnt/work/sc13_venv/.venv/bin/python \
  experiments/EXP-0012-regenerative-computational-media/src/so14_track_b_w5_unsupervised_anchor_organ.py \
  --model Qwen/Qwen3-4B --device cuda:0 --seed-start 221501 --n-seeds 4 --out /tmp/b_w5_repro.json
HF_HOME=/mnt/work/cache/huggingface /mnt/work/sc13_venv/.venv/bin/python \
  experiments/EXP-0012-regenerative-computational-media/src/so14_track_b_w6_weak_sensory_anchor_organ.py \
  --model Qwen/Qwen3-4B --device cuda:0 --seed-start 221801 --n-seeds 4 --out /tmp/b_w6_repro.json
```

---

## 3. Sampled Clean-Checkout Audit Scope
- **Track A Wave 3 (`git archive 4f65bd7` on M5 Pro `clang++`):** `60/60` numeric fields exact match (`max_abs_diff = 0.0000000000`).
- **Track E (`git archive 2a0b2ad` on Lenobox `g++`):** `2052/2052` numeric fields matched (`max_abs_diff = 0.0003` solely from wall-clock timing; all metric fields exact `0.0000000000`). Independent M5 Pro `clang++` compilation (`std::normal_distribution` libc++ stream) replicated all 8-arm discriminations (`HO_Cos = 0.7178`, `HO_Acc = 0.7912`, `Ad_Algn = 0.6229 vs 0.3157`).
- Not an exhaustive clean-checkout rebuild of all 16 sealed experiments; sampled across two independent tracks/compilers.
