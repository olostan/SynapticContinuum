# EXP-0012 SO-07: PI Review Reconciliation & Fail-Closed Audit Ledger

**Reference:** PI Scientific Review (`#7495244221` / `pi_review_pr59.md`), reviewed head `04d5ac85148a7057f89dd1b8f4d771518f66b8a6`.
**Scope:** Reconciles every point in PI §1–§5 against frozen Epoch 1/2 evidence, hardens `so07_analyze.py` without modifying any frozen SO-01..SO-06 or SO-07 Epoch 1/2 specs/sources/raw JSONs, and establishes Epoch 3 gatekeeping rules.

---

## 1. Integrated Medium (§1)

| PI Review Point | Exact Evidence / Code Ground Truth | Required Qualification / Reconciliation |
| :--- | :--- | :--- |
| **C1-v2 progress & comparability** | `so07_c1_v2_holdout.json` (`107001..107008`): 2hop margin `.1041` vs `.1034`, `cut_b` `.2042`, `les_ac` `-.0025`, `silent_rec` `.375` vs `FREEZE_PLAST_SILENT` `.25`, `silent_prec` `.307` vs `.18`. | Meaningful within the new ungated test; **not directly comparable** to SO-06 absolute `.210`/`.349`. |
| **C1-v2 remaining scaffolds & silence boundary** | Fixed world acquisition -> forced silence; `Pool_G` choice ignored in silent loop (`src/so07_continuum1_v2.cpp` L1137+); prototypes, thresholds, and `enable_express` remain scaffolds. | No evidence C1-v2 autonomously decides to enter or leave silence. |
| **`event_recall == root_hit`** | `src/so07_continuum1_v2.cpp` L1223–1224 assigns `event_recall = root_hit`. | Report as **root-hit rate** (`3/8 = .375` vs `2/8 = .25`), not per-event recall. |
| **NO_IDLE & Seed D history controls** | `NO_IDLE_LITERAL` fixes acquisition `Rest` (zero silent observation opportunity). In Seed D, `SHUFFLED_HIST` precision `.336` > `INTACT` `.307`. | History-specific mechanism is **unsupported**; retain the regularization hypothesis. Explicit linear baseline (`.75/.75`) remains stronger than SC. |
| **Checkpoint/resume scope** | Equality verified on 7 arrays, utterance COUNT, RNG/step count, and 1 root. | Qualify as **IO/config/world/RNG-count parity on 1 root**, not complete bytewise state/content comparison. |
| **ALT-v2 S2 hazard gain & readout** | `src/so07_continuum_alt_v2.cpp` L1040–1159 uses hazard C1/C2 sensory gain `1.35` vs routine `0.85`; prototypes fit post-acquisition on temporary copies; held-out A cue blocks have frozen plasticity and count any emission (not correct consequence). | S2 F1 `.5929` vs `.4489/.4343/.3611/.3622` is a real scoped positive without live reset between cues, **not** unguided unsolicited meaning. S1 weak, S3 preserves no other-domain margin, TD-SR null; preserve both C1-v2 and ALT-v2 candidates. |

---

## 2. Latent Linguistic Interface (§2)

| PI Review Point | Exact Evidence / Code Ground Truth | Required Qualification / Reconciliation |
| :--- | :--- | :--- |
| **LE-2 actual `adapter_params`, `feat_dim`, `layer_idx`** | `runs/so07_holdout/so07_le2_c1_v2.json`: `adapter_params = 130688`, `feat_dim = 136` (two 68d snapshots), `layer_idx = None` (`null` in raw JSON), `commit_sha = "unknown"`. Spec `SO07_SPEC_LATENT_EXPRESS.md` stated `L14`, report stated `L22`. | Reconcile reported `189k`/`517d` to actual **`130,688` params / `136d`**; note `layer_idx` was omitted from raw JSON (`L22` in run command). Provenance gap logged in `so07_analyze.py`. |
| **Within-seed split & temporal overlap** | Train/test split within each seed by event type independently; `<= 5` tick gap with C1 sample intervals of `10`/`20` ticks. | Individualized per-seed adapter fit, **not** cross-root generalization; `<= 5` tick gap does not guarantee zero episode overlap across windows. |
| **ALT-v2 converter label-mapping bug** | `src/so07_le2_convert_states.py` maps `cue == 0` to `ROUTINE`, whereas `ALT-v2` source uses `ch == 0` hazard `A1`, `ch == 1` hazard `A2`, `ch == 2` routine `A3`. | **Invalidates interpreting `LE2-ALTv2` negative as sample-size collapse.** Frozen raw JSON is preserved untouched; fix is queued for Epoch 3 (`src/so07_e3_silent_express.py`). |
| **`LE-3` subspace-shift claim** | Unit-norm `LE-3` still got `exact = 0.0000` on held-out silent `A1->C1`. | Rules out simple amplitude scaling as sole cause; **does not prove** subspace shift is the sole cause (training composition, projection, feature/label distribution, and adapter limits remain plausible). |
| **`swap` metric & `SILENT` token** | `flip_to_swapped_exact_rate` (`.6312`) scores donor-target match on swapped inputs without paired comparison to original output. `SILENT` is an emitted token, not abstention (`DECODER_ONLY` `init_recall=1`, `quiet false_alarm=1`, `exact=0`). | Rename/qualify `swap` as **donor-target accuracy** (`0.6312`) unless paired flip (`orig_correct AND flipped_to_donor`) is measured. |
| **Static vs runtime audit flags** | `so07_latent_express.py` hardcodes `finite_audit=true`, `sw=0`, `feedback=false`, `prompt_leak_audit=true` at JSON emission. | `so07_analyze.py` now labels these explicitly as **architecture/static flags**, not runtime-verified checks. |
| **Scope of LE-2 vs LE-3** | LE-2 acquisition `.5591` vs zero-slot `.0` / shuffled `.0675` (linear comparator `.7509`, quiet `.9316`) is a valid interface proof; held-out silent compositional `exact = 0`. | Separate acquisition interface pass from **held-out silent compositional falsifier (`0.0000`)**. |

---

## 3. Modulation (§3)

| PI Review Point | Exact Evidence / Code Ground Truth | Required Qualification / Reconciliation |
| :--- | :--- | :--- |
| **Scaffolds & external activity rescaling** | `src/so07_multidim_mod_oja.cpp` L629–687 explicitly matches mean activity at each step via **external uniform rescaling** on context transplant; scheduled context stimuli, domain-affine wiring, and hand-engineered novelty/PE/coherence/LP terms are scaffolds. | Controlled causal intervention, **not** evidence of naturally equal endogenous activity. |
| **Per-root transplant & cued signs** | `so07_mod_oja_holdout.json` (`107101..107108`): transplant `flip_margin = 0.494796`, **`4/8` roots** show both correct context signs (`107103`, `107105`, `107107`, `107108`), `107106` invariant C2, `107101`/`107102` invariant C1, `107104` partial. Endogenous cued `ctxA = .1960`, `ctxB = .03276` (misses `.05` floor), **`3/8` roots** jointly positive (`107106`, `107107`, `107108`). | Disclose per-root sign breakdown (`4/8` transplant, `3/8` joint cued) and note `ctxB` misses `.05` floor. |
| **Dose/activity & RNG confound** | `SCALAR` mean activity `.01119` vs `MOD` `.04605`; arm RNG seeds differ (`seed ^ arm`). Reversal `s2_rev_cutb = +.002573` (`4` positive, `2` zero, `2` negative). | Protection (`.4038` vs `.1806`) may partly reflect higher activity/dose; reversal is small and not reliable memory revision. |
| **2x2 k-WTA discovery** | Code adds hard global top-k pruning after soft update (and tie handling can exceed `K`), with different arm RNG/graph and mean activity (`.0453` vs `.0170`). | Compelling **candidate causal mechanism**, not proven sole reason for integration failure or universal incompatibility. |

---

## 4. Multimodal & Dynamical Inheritance (§4)

| PI Review Point | Exact Evidence / Code Ground Truth | Required Qualification / Reconciliation |
| :--- | :--- | :--- |
| **MM-1/MM-2 & TRAJ-1 scope** | MM-1 uses unaligned CLIP + deterministic synthesized non-speech waveforms/log-mel features; vision/audio/text tested across protocols, not simultaneous 3-modality lifetime; conflict consistency = either cue. | Text encoder comparison does not uniquely prove SNR causality. TRAJ-1 (`ordered .1458` vs `shuffled/static .1667`) is an honest negative for that specific transfer, not broad falsification. |
| **`idle_sw` semantics** | In MM-1/MM-2/TRAJ-1, `idle_sw` counts **idle plasticity steps**, not sensory writes. | `so07_analyze.py` explicitly notes this so `idle_sw` is not cited as certifying zero sensory writes. |

---

## 5. Fail-Closed Audit & Gate Status (§5)

### Hardening Applied to `so07_analyze.py`
1. **`commit_sha` fail-closed:** `unknown` and `worktree` are no longer accepted as `PASS`; they are marked **`PROVENANCE_GAP`** (noting `so07_manifest.yaml` `head_sha` separately).
2. **Exact root IDs:** Every suite now verifies the exact predeclared root set (`107001..107008` for Epoch 1, `107101..107108` for Epoch 2, `107301..107308` for Epoch 3), not just `count == 8`.
3. **Zero silent skips:** Missing arms, keys, or `summary` fields now emit explicit **`NOT VERIFIED`** rows instead of being skipped by `if` blocks.
4. **Static vs runtime distinction:** `LE` audit booleans are labeled as architecture/static flags; `MM-1`/`MM-2`/`TRAJ` `idle_sw` is flagged as plasticity steps.
5. **Epoch 3 readiness:** Added `E3-CompMod`, `E3-ModContinuum`, and `E3-SilentExpress` evaluators (currently `PENDING (awaiting Freeze #7 / #8 / #9 / run)`).
6. **Typo fix:** Any `zsh.00` shell-expansion typo in PR/handoff text should read **`$0.00`** (verified `$0.00` marginal cloud spend on local/peer fleet).

### Reconciled Gate Status (Post-Epoch 2)
- **G1:** Provisional
- **G2:** OPEN (strong partial)
- **G3:** Scoped provisional
- **G4 / G5:** OPEN (latent acquisition expression important; silent thought articulation `0.0000` in Epoch 2)
- **G6:** NOT ASSESSED

---

## Addendum — Final PI Review (`#59#issuecomment-7499199378`, Epoch 3 Reconciliation)

| PI Final Review Item | Exact Documentation / Analyzer Reconciliation Applied |
|---|---|
| **1. `E3-CompMod`: Do not conflate cued vs transplanted retrieval or claim universal hierarchy** | Explicitly separated endogenous cued jointly positive roots (`soft 1/8, leaky 3/8, hard 0/8, local 5/8`, noting local scalar also `5/8` tiny margins `.0029/.0008`) from transplanted both-signs-correct roots (`soft 6/6, leaky 5/5, hard 7/7, local 4/5`). Removed `"leaky beats hard on every metric"` (hard has `7/7` transplant sign roots & `dorm_recovery 0.0074 > leaky 0.0040`). Disclosed pre-drive difference (`soft` divisive vs `hard` subtractive; `leaky/hard` share pre-drive), lower training activity dose on scalar/factor ablations (`soft scalar 0.0107`, `proj-only 0.0128`, `rec-only 0.0111` vs `both 0.0229` -> total mechanism effect), `natural mean_activity_diff=0.0152`, and negative reversal across all laws (`-0.0008..-0.0040`). |
| **2. `E3-ModContinuum`: Explicit scientific negative & scope caveats** | Updated `so07_analyze.py` to evaluate all 4 frozen scientific floors (`cutB`, `ROUTINE_QUIET`, `s2_rev`, `COMP_CTX_TRANSPLANT`) -> verdict **`SCIENTIFIC_NEGATIVE (AUDIT GAP)`**. Disclosed `idle_sw` missing on regime/context arms, `ckpt` is in-memory copy, `event_recall=min(1,good/4)` is normalized hit count, context probe uses a separate structured prototype stream (`L1667–1784`, so rapid `Pool_G` switching is conjecture), and matched context probe is nominal matched (`mA=mB=avg` before clipping). Retained as experimental branch in `SO08_HANDOFF.md`. |
| **3. `E3-SilentExpress`: Actual split files, reused vs fresh roots, exact sample counts** | Updated `so07_analyze.py` to parse `so07_e3_silent_hrep_holdout.json` (`E3-SilentExpr-HRep`) and `so07_e3_silent_alt_holdout.json` (`E3-SilentExpr-ALT`) instead of nonexistent `so07_e3_silent_express_holdout.json`. Disclosed reused `C1-v2` roots (`107001..107008`) vs fresh `Mod`/`ALT` (`107301..107308`), pooled within-corpus diagnostic caveats (transductive zscore/CORAL, prototype emission labels), separate raw vs zscore metrics (`C1` `21/47=0.4468` raw vs `0.3617` zscore; `Mod` `20/49=0.4082` raw; `107307` non-representative), `A1->C1` counts (`15` on `C1`, `1` on `Mod`), `ALT` `32` hazard / `16` quiet (`quiet=3/16=0.1875`), linear probe having no LLM finite check, and Freeze #9 `ModContinuum` LLM plan unexecuted (`PARTIAL_EXECUTED_SUBSET`). |
| **4. PR `#59` Body & Final Manifest** | Updated PR `#59` body to replace stale `04d5ac85` / Epoch 1–2 summary / `zsh.00` typo with final reconciled Epoch 1–3 evidence (`$0.00` spend), refreshed `so07_tables_generated.md` and `so07_manifest.yaml` with zero SHA drift, and preserved all frozen sources/specs/raw outputs untouched. |
