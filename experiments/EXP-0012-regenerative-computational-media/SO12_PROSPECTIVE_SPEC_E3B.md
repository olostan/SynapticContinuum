# SO-12 Prospective Freeze Specification — Line 3B (`E3B`: Live Frozen `Qwen/Qwen3-0.6B` L20 Forward-Pass Organ Behind I26 Seam)

- **Status:** PROSPECTIVE PRE-RUN FREEZE (committed BEFORE any sealed `117401..117408` execution).
- **Source File:** `experiments/EXP-0012-regenerative-computational-media/src/so12_e3b_qwen_live_organ.py`
- **Model Asset (Local Cached Frozen Weights, `local_files_only=True`, ZERO Curated Answer Table):** `Qwen/Qwen3-0.6B` (Layer 20 hidden states + greedy text baseline; 24 disjoint calibration anchors; 16 strictly held-out causal pairs; `48` live Transformer forward passes executed at runtime on M5 Pro MPS).
- **Discovery Provenance:** Exploratory calibration & layer selection performed strictly on `217401..217404` (`e3b_disc_v1..v5`).
- **Sealed Disjoint Roots (`n=8` total):**
  - M5 Pro (MPS `torch 2.11.0`): `117401..117408` (`n=8`)
- **Exact Frozen Command:**
  - `python3 src/so12_e3b_qwen_live_organ.py --layer 20 --seed-start 117401 --n-roots 8 --out runs/so12_e3_holdout/e3b_qwen_live_m5.json`

## Prospective Hypotheses & Falsifiers (Evaluated on `117401..117408`)
1. **H-E3B.1 (Live Nonlinguistic L20 Forward Pass Without Curated Table):** `QWEN3_LIVE_L20_CONTEXT` (zero text decoding, zero curated answer table) achieves `val_acc >= 0.65`, matching or approaching `QWEN3_LIVE_TEXT_BASELINE` and decisively beating `SHUFFLED_ANCHORS_LIVE` (`<= 0.55`) and `NO_ORGAN_NATIVE` (`~0.50`). *Honest baseline expectation:* Static `SIMPLE_COSINE_RETRIEVAL` (`~0.75`) is expected to remain a strong competitive baseline on single-word causal pairs.
2. **H-E3B.2 (Provisional Active Lie-Disconfirmation on Live Organ):** `MISLEADING_LIVE_PROVISIONAL_VERIFY` reduces `corrupt_rate` from `1.0000` (`MISLEADING_LIVE_NO_VERIFY`) to `<= 0.10` while lowering organ trust `w_org <= 0.15` (vs `>= 0.85` without verification).
3. **H-E3B.3 (Honest Test of Naive Soft-Embed Continuous Injection — I26 `arXiv:2608.16347` Check):** `QWEN3_LIVE_L20_SOFT_EMBED` (reconstructing continuous `inputs_embeds` from 24-anchor ridge ingress) is tested against `val_acc >= 0.65`. *Falsifier (anticipated from discovery):* If `QWEN3_LIVE_L20_SOFT_EMBED <= 0.55`, record as an **honest prospective falsification** confirming that naive linear ridge injection into frozen LLM `inputs_embeds` suffers off-manifold degradation without dedicated nonlinear/prefix alignment.
