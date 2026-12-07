# SO07_SPEC_E3_SILENT_EXPRESS.md — EXP-0012 SO-07 Epoch 3 (Track E3-C)

**Status:** READY FOR FREEZE #9 AUDIT  
**Owner:** `@silent-express`  
**Target Source:** `src/so07_e3_silent_express.py` (new file; zero frozen SO-01..SO-06 or SO-07 Epoch 1/2 files modified)  
**Discovery Roots:** `17001..17004` (`C1-v2`, `ALT-v2`), `17301..17304` (`ModContinuum`)  
**Predeclared Sealed Holdout Roots (ONLY after Freeze #9):** `107301, 107302, 107303, 107304, 107305, 107306, 107307, 107308` (`n=8`)

---

## 1. Scientific Question & Hypotheses

Addresses Owner's 2nd fundamental problem & PI review `#7495244221 §2`: why did `LE-2` achieve `55.9%` exact accuracy on acquisition states while `LE-3` achieved `0.0000` on silent `A1->C1` states?

We test four competing hypotheses on frozen `Qwen/Qwen3-0.6B` (`L22` residual injection, `use_cache=False` during training, `100%` frozen LLM parameters):

1. **H-Rep (Representation Ceiling Diagnostic — Explicitly Labeled Supervised Probe):**
   - Transparent factored ridge linear probe (`init_head`, `precursor_head`, `consequence_head`) directly on silent states (pooled LOO CV, best-seed CV, disjoint-family holdout, and zero-shot `acq -> sil` transfer) + fixed-label `ALT-v2` linear LOO CV, BEFORE touching the LLM.
   - Supports `C1-v2` (`68-d -> 136-d` `[cur, prev]`), `ModContinuum` (`74-d -> 148-d` `[cur, prev]`), and `ALT-v2` (`32-d r_proj`).
2. **H-Bridge (Unsupervised Sensory↔Silent Domain Alignment):**
   - Unsupervised per-regime Z-scoring (`ZSCORE`) and covariance whitening/recoloring (`CORAL`) aligning unlabeled silent state distributions to unlabeled acquisition state distributions (**zero silent labels**).
3. **H-Interface (Temporally Factored Early/Late Virtual Tokens):**
   - `FactoredTemporalPrefixAdapter` (`140,896` params): independent early-window (`prev -> 3 slots`) and late-window (`cur -> 3 slots`) adapters vs monolithic `ClipCapPrefixAdapter` (`130,688` params, `6 slots`).
4. **H-Education (Disjoint-Family Silent Education — Prospective & Leak-Free):**
   - Train `L22` adapter on acquisition states PLUS disjoint silent states (`SILENT_QUIET` + silent `A3->C3`, and separately `+ silent A1->C2`) while **strictly holding out ALL silent `A1->C1` states** (`pre==0, conseq==0` in `sil`).

---

## 2. Discovery Findings Summary (`17001..17004` / `17301..17304`)

1. **H-Rep (`C1-v2`, `ALT-v2`, `ModContinuum`):**
   - `ALT-v2` (`32-d r_proj`, fixed labels `ch0=A1->C1, ch1=A2->C2, ch2=A3->C3 ROUTINE`): linear LOO = `0.292` (at 3-class chance `0.333`), `L22` LLM `INTACT = 0.0000` across all 4 seeds. Confirms `ALT-v2` failure is a **substrate representation ceiling** at step 50, not merely the Epoch 2 label bug.
   - `C1-v2` (`136-d`): `pooled_sil_loo_zscore` `init=0.6667`, `pre=0.5455`, `con=0.5152`, `exact=0.5152`, `quiet=0.825` (driven by majority `A3->C3`); `disjoint_sil_edu_to_a1c1 = 0.0000`.
   - `ModContinuum` (`148-d`, `17301..17304`): `pooled_sil_loo_raw` **`init=1.0000`**, `pre=0.6800`, `con=0.6800`, `exact=0.5600`, `quiet=0.725` (`zscore` `quiet=0.875`), showing stronger silent representation separability than `C1-v2` or `ALT-v2`.
2. **H-Bridge (`C1-v2`):**
   - Unsupervised `ZSCORE`/`CORAL` unlocks partial zero-shot silent articulation vs `0.0000` raw: `seed=17001` `SIL_Z` `init 0.0->1.0`, `con 0.0->1.0`; `seed=17003` `SIL_CORAL` `pre 0.0->0.5`; `seed=17004` `factored` `SIL_Z` reaches **`exact=0.5000`** (`SIL_QUIET_Z=0.625`).
3. **H-Education (`C1-v2`, strict `A1->C1` holdout):**
   - `H_EDU_DISJOINT_FAMILIES` improves `precursor_acc` (`0.1429 -> 0.2857`) over `H_EDU_STRICT_NO_A1` (`0.1429`), but `consequence_acc=0.0`, `exact=0.0` due to `C1-v2`'s weak silent consequence separability and cross-seed spatial permutation.

---

## 3. Anti-Leak & PI §2 Audit Guarantees (Pre-Freeze #9)

1. **Fixed `ALT-v2` Label Mapping:** `ch==0 -> A1->C1` (hazard), `ch==1 -> A2->C2` (hazard), `ch==2 -> A3->C3` (`ROUTINE`), matching `so07_continuum_alt_v2.cpp` L1131–1156.
2. **Strict Episode-Level Train/Test Splitting:**
   - `C1-v2` & `ModContinuum`: Phase 1 and Phase 2 active-role timelines and `SILENT_QUIET` timeline are each split at 65% with a **>= 30-tick buffer gap** dropped between train and test (`0` `<=5`-tick overlap across any class).
   - `ALT-v2`: First 4 episodes per `ch` -> train, last 2 episodes per `ch` -> test (50 ticks apart per episode).
   - `H-Education`: **ZERO** silent `A1->C1` samples in training; **ZERO** silent labels in `H-Bridge`.
3. **Runtime Audit & Provenance:**
   - Logs actual `layer_idx`, dynamically computed `adapter_params`, actual `feat_dim`, and CLI-passed `commit_sha`.
   - Real runtime `torch.isfinite()` checks on every adapter prefix, training loss, and final parameter tensor (`non_finite == 0`).
   - **True paired counterfactual flip rate:** `paired_flip_rate = mean(orig_correct AND donor_target_hit)` reported alongside `donor_target_acc`.
   - `sensory_writes_during_expression = 0`, `feedback_to_continuum = False` (read-only offline state dumps).

---

## 4. Sealed Holdout Execution Plan (Post-Freeze #9)

Run `src/so07_e3_silent_express.py` on `gamian_cuda` with `--commit-sha <Freeze #9 SHA>` on fresh sealed `107301..107308` (`n=8`):
- `ModContinuum` (`~/.cache/synaptic-continuum/SO07/so07-20261207/mod_continuum_states_holdout.jsonl`, `107301..107308`, `n=8`)
- `ALT-v2` (`altv2_states_holdout_107301_107308.jsonl`, `107301..107308`, `n=8`, fixed label mapping)
- Save compact JSON to `runs/so07_holdout/so07_e3_silent_express_holdout.json`.
