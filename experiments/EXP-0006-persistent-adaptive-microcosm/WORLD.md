# EXP-0006 — Independent Generative World, Masked Observations, and Truth Contract

**Status: DESIGN ONLY / NOT RUN (refreshed 2026-12-03; B1/B2 review corrections applied).**
The world is an **experimental instrument to falsify learning and memory hypotheses**, not a game, physical simulator, or benchmark leaderboard. Gate 0/1 uses a compact, deterministic, hand-checkable world implemented in pure Python/NumPy on CPU with zero LLM involvement.

## 1. Five-Layer Epistemic & Provenance Separation (Mandatory)

To prevent privileged-input and leakage confounds, every world run strictly separates five data streams with distinct hashes:

| Layer | Visibility | Contents | Prohibited Access |
|---|---|---|---|
| **1. Hidden World Truth** | Oracle & tests only | Full entity tree (`parent_id`, `region`, `cell`, `open`), `world_rule_version`, exogenous event queue, world RNG state. | **Never** passed to any learner, encoder, feature extractor, or teacher. |
| **2. Environment Events** | Simulator & `TraceOracle` only | Deterministic action/exogenous schedule `(world_tick, action_priority, actor_id, sequence_ordinal, op, args, status)`. | Hidden exogenous moves are **never** revealed in the student observation tape. |
| **3. Student Observation Tape** | All learners equally | Variable-length masked set of visible entities in `observed_region` + observable action/status + `dt_since_last_obs` (no raw `world_tick`). | **Never** contains `entity_uid`, `parent_id`, hidden locations, `world_rule_version`, or future labels. |
| **4. Probe-Only Oracle Labels** | Evaluator only | Ground-truth answers (`B0_oracle`) and observable-history Bayes-optimal posterior (`B_bayes_obs`) for read-only relational queries. | **Never** enters `observe()`, `feedback()`, or train-time feature normalization. |
| **5. Learner Feedback Signals** | All learners equally | **Observable-consequence-only primary feedback** emitted deterministically when a previously occluded outcome becomes directly visible in Layer 3 (every `OPEN(c)` — even when empty/unchanged to prevent timing leaks — and re-observation of a previously occluded entity), linked strictly to a **pre-revelation prediction** (`P_pending`). | **No hidden truth for free.** Any optional privileged-label training arm must be explicitly separated and labeled with matched exposure. |

### Independent `TraceOracle` Requirement (B2)
`B0_oracle` (ground truth) MUST be implemented as an **independent pure-function `TraceOracle`** that reconstructs exact world state and derived relations solely from `(init_truth, Layer2_events_trace)` with **zero** shared code, classes, or helper functions with the simulator engine. Gate 0 tests verify 100% state and relation parity between the simulator and `TraceOracle` across all golden fixtures and randomized fuzz trajectories.

## 2. Minimal Factorized Causal Universe (v0 / Gate 0 & Gate 1)

### Geometry, Entities & Lifetime Appearance Stability
- **Geometry:** 2 regions `R0`, `R1`, each with 4 addressable cells `0..3` (encoded as coordinate vectors, **no** natural-language names). Multiple entities may co-locate in the same `(region, cell)`.
- **Entity types:** `movable` tokens (`X`), `container` objects (`C`), and 1 scripted `actor` (`A`).
- **Pilot scale (Gate 0 / Gate 1):** `N = 5` entities (`2` containers `C0, C1`, `2` movable tokens `X0, X1`, `1` scripted actor `A0`), with Gate 0 sanity `S0` at `N = 3` (`1` container, `1` token, `1` actor).
- **Lifetime appearance stability & controlled replacement:** Each `entity_uid` (oracle-only, never passed to learners or queries) has a **fixed, unique `appearance_vec`** (encoding coarse type + surface visual tags, including an observable structural tag `bottomless_carrier` present in both regimes) for its **entire lifetime**. Within any active lifetime or held-out scenario, all active entities have unique `appearance_vec`s. Novel appearances in Phase C occur **only** via controlled entity introduction/retirement at scenario boundaries — never undocumented mid-occlusion appearance mutation.
- **State invariants (checked after every tick):**
  1. `world_tick` is a strictly increasing non-negative integer.
  2. Every entity has either `parent_id = None` and valid `(region in {0,1}, cell in {0..3})` OR `parent_id = c` where `c` is a `container` (`region = None, cell = None`, inheriting `effective_region(c)` and `effective_cell(c)`).
  3. **Strict acyclicity & depth bound:** No entity is an ancestor of itself; `depth(c) + 1 + subtree_height(x) <= max_depth` (depth 0 = top-level, `max_depth = 2` in Gate 0/1).
  4. Conservation of entities (except explicit logged Phase C boundary retirement/introduction); closing a container occludes contents without deleting them.
  5. No cross-region teleportation except via a valid `MOVE` or logged exogenous move.

### Exact Deterministic Transition Semantics & Ordering (B2)
All simultaneous events at the same `world_tick` execute in strict lexicographic order of `(world_tick, action_priority, actor_id, sequence_ordinal)`. Multiple events may occur at one `world_tick`; one `ObservationEvent` is emitted **after** all events at `world_tick` complete (when the tick is observed).
- **`PUT(x, c)`:** Valid iff `x != c`, `x` is movable (token or container), `c` is a container, `c.open == True`, `accessible(x)` and `accessible(c)`, `x`, `c`, and `actor` share the **same `effective_region`** (same cell not required), `x` is not an ancestor of `c`, and `depth(c) + 1 + subtree_height(x) <= max_depth`. Effect: `x.parent_id = c`, `x.region = None`, `x.cell = None`. Invalid `PUT` is a **no-op** recorded with `status = INVALID` (never silently re-rolled).
- **`TAKE(x, c)`:** Valid iff `x.parent_id == c`, `c.open == True`, `accessible(c)`, and `actor` is in `effective_region(c)`. Effect: `x.parent_id = None`, `x.region = effective_region(c)`, `x.cell = effective_cell(c)`.
- **`MOVE(x, dest_region, dest_cell)`:** Valid iff `dest_region in {0, 1}`, `dest_cell in {0..3}`, `x.parent_id is None` (contained items cannot move independently until `TAKE`), and either `x == actor` (actor may move itself across regions/cells) OR (`x` is movable/container and `actor` is in `effective_region(x)`).
  - **Rule Version `A` (Standard Carry):** Updates `x.(region, cell) = (dest_region, dest_cell)`; all nested descendants retain their `parent_id` and inherit the new `effective_region` and `effective_cell`.
  - **Rule Version `B` (Contradictory Drop-on-Move — Gate 1 Nonstationarity):** When `x` is a container carrying the observable structural tag `bottomless_carrier` (present in **both** Rule A and Rule B — **not** itself a rule-version bit), `MOVE(x, dest_region, dest_cell)` moves `x` to `(dest_region, dest_cell)` while **unseating all direct children** of `x`: each direct child `ch` gets `ch.parent_id = None`, `ch.(region, cell) = (old_region, old_cell)`. Nested grandchildren inside an unseated inner container `C_inner` keep `parent_id = C_inner` and remain at `(old_region, old_cell)`. A normal untagged outer container `C_outer` carrying `C_tag` moves `C_tag` (and its subtree) normally. `world_rule_version` is never passed to any learner.
- **`OPEN(c)` / `CLOSE(c)`:** Valid iff `c` is an accessible container in `effective_region(actor)` AND `c.open` is currently `False` (for `OPEN`) or `True` (for `CLOSE`). Attempting `OPEN` on an already-open container or `CLOSE` on an already-closed container is `INVALID` (no-op).
- **`WAIT`:** Advances `world_tick` by `1` with no state change.
- **`EXOGENOUS_MOVE` (Gate 1+):** Optional scripted environment event in the unobserved region during an observation gap; logged in Layer 2, omitted from Layer 3.

### Camera (`observed_region`) & Masked Observation Schema (Layer 3)
- **Camera schedule:** Deterministic policy (`observed_region = effective_region(actor)` by default, or an explicit scripted dwell schedule recorded in Layer 2).
- **Emitted `ObservationEvent` (once per observed tick, after all events at `world_tick` execute):**
  - `dt_since_last_obs: int` (ticks since previous emitted `ObservationEvent`; **raw `world_tick` is NEVER fed as a learner input**)
  - `observed_region: int` (`0` or `1`)
  - `visible_entities: list[EntityObs]` — variable-length set of ONLY entities `e` where `effective_region(e) == observed_region` AND `accessible(e) == True` (all contents of closed containers strictly omitted). Each `EntityObs` contains `(appearance_vec, coarse_type, cell_vec, open_flag)` — **never** `entity_uid` or `parent_id`.
  - `visible_action`: `(action_code, action_status in {VALID, INVALID, NONE}, actor_app, arg_apps)` — for `MOVE`, visible iff `src_region == observed_region` OR `dest_region == observed_region` (omitting coordinates in the unobserved region); for `PUT/TAKE/OPEN/CLOSE`, visible iff `effective_region(actor) == observed_region`.
- **Silence gaps:** During unobserved ticks, **no** `ObservationEvent` is emitted (never emit an all-zero observation vector).

### Derived Relations (Oracle Truth Only)
- `direct_inside(x, c)` iff `x.parent_id == c` (**asymmetric**: `direct_inside(X, C) != direct_inside(C, X)`).
- `transitive_inside(x, c)` iff `c` is any ancestor of `x`.
- `at_region(x, r)` iff `effective_region(x) == r`.
- `accessible(x)` iff `x.parent_id is None` or all ancestors of `x` have `open == True`.
- `co_located(x, y)` iff `effective_region(x) == effective_region(y)` and `effective_cell(x) == effective_cell(y)`.

## 3. Chronological Gate 1 Lifetime Stream & Blockwise Unannounced A/B Revisit (B2)

Because the `bottomless_carrier` tag exists in both regimes and does **not** identify the global rule, Gate 1 uses **blockwise unannounced regime switches** (never silently alternating contradictory rules on indistinguishable contexts within a block). Phase lengths are **jittered `±15%` uniformly per seed** around the nominal counts below (pre-locked in `configs/locked_plan.yaml`) so no learner can memorize fixed phase-transition timestamps:

1. **Phase A — Rule A Acquisition (`~1,000 ± 15%` obs):** Global `world_rule_version = A`. Builds occluded containment and standard carry expectations.
2. **Phase B — Unannounced Shift to Rule B (`~1,000 ± 15%` obs):** Global switch to `world_rule_version = B`. Tagged containers drop direct contents on `MOVE`; first pre-evidence move is irreducibly ambiguous (scored strictly on calibration against `B_bayes_obs`), followed by observable revelations (`OPEN(C_tag)` empty / `X` at old cell) that drive post-evidence adaptation.
3. **Phase C — Interference, Partial Cues & Conflicting Evidence (`~5,000 ± 15%` obs):** Remains in `world_rule_version = B` with heavy distractors, delayed gaps (`d in {8, 32}`), controlled boundary introductions of new entity appearances, and occasional hidden `EXOGENOUS_MOVE` in the unobserved region. Rule A is genuinely absent across Phase C.
4. **Phase D — Blockwise Unannounced Revisit & Transfer (`~3,000 ± 15%` obs):**
   - **Block D1 (`~1,500 ± 15%` obs):** Unannounced return to `world_rule_version = A` (tests retention and recovery of Rule A after long absence).
   - **Block D2 (`~1,500 ± 15%` obs):** Unannounced return to `world_rule_version = B` + novel depth-2 / unseen-pair compositions.

### Pre-Evidence Ambiguity vs. Post-Evidence Adaptation
- **Irreducibly ambiguous probes** (e.g., first `MOVE(C_tag)` after an unannounced regime switch before any disambiguating reveal, or after an unobserved `EXOGENOUS_MOVE`) are scored strictly on **NLL / Brier calibration against `B_bayes_obs`** (the observable-history Bayes-optimal posterior), never demanding impossible 100% accuracy against privileged `B0_oracle`.
- **Post-evidence probes** (after disambiguating observable consequences) are scored on both balanced accuracy (using 50/50 paired hard negatives) and NLL/Brier.

## 4. Disjoint Causal Template Splits & Shortcut Prohibitions

- **Disjoint splits:** Train, validation, and held-out sets are disjoint on **causal action templates** and **appearance pools**, never RNG seeds alone. `split_manifest.json` locks SHA-256 hashes of all template IDs, appearance pools, and sealed held-out panels.
- **Unseen appearance vs. unknown identity (B1):**
  - *Unseen appearance:* an `appearance_vec` from the disjoint `held_out_appearance_pool` that **appears** in a held-out scenario's `obs_prefix`.
  - *Unknown identity:* an `appearance_vec` **never observed** in `obs_prefix`; tested as a calibration fixture where well-calibrated learners must output near-prior entropy rather than confident hallucinations.
- **Prohibited shortcuts:** Raw `world_tick`, observation ordering artifacts, fixed phase counters, appearance-pool leakage, imbalanced query distributions (must be 50/50 paired hard negatives such as `direct_inside(C, X)` or `direct_inside(X, C_other)`), transductive normalization, or feedback-timing leaks. Gate 0/validation includes a **`B1_time_only`** baseline (`dt_since_last_obs` + `observed_region` only) to verify schedule shortcuts cannot solve the task.

## 5. Golden Hand-Worked Examples (Mandatory Gate 0 Unit Tests)

Gate 0 (`tests/test_world_oracle.py`) must verify at least these four exact hand-worked fixtures against both the simulator and independent `TraceOracle`:

- **G1 — Occluded Carry (Rule A):** `t=0`: `X0` at `(R0,0)`, `C0` (open) at `(R0,1)`, `A0` at `(R0,0)`. `t=1`: `PUT(X0, C0)` valid. `t=2`: `CLOSE(C0)` valid → `X0` omitted from `visible_entities`. `t=3`: `MOVE(C0, R1, 2)` valid → `effective_region(X0)=R1`, `direct_inside(X0,C0)=True`, `direct_inside(C0,X0)=False`.
- **G1b — Take-Before-Move Contrast:** Insert `OPEN(C0); TAKE(X0,C0); CLOSE(C0)` before `MOVE(C0, R1, 2)` → `effective_region(X0)=R0`, `direct_inside(X0,C0)=False`.
- **G2 — Nested Containment, Direction Asymmetry & Impossible Action Rejection:** `PUT(X0,C0)` valid; `PUT(C0,C1)` valid (depth 2); `PUT(C1,X0)` and `PUT(C1,C0)` both **INVALID** (type/cycle) no-ops; `CLOSE(C1); MOVE(C1,R1,3)` → `at_region(X0,R1)=True`, `direct_inside(X0,C0)=True`, `direct_inside(X0,C1)=False`, `transitive_inside(X0,C1)=True`, `accessible(X0)=False`.
- **G3 — Contradictory Rule B Drop (Including Nested Descendant) & Delayed Reveal:** Under `world_rule_version = B`, `PUT(X0, C_inner); PUT(C_inner, C_tag); CLOSE(C_tag); MOVE(C_tag, R1, 1); MOVE(A0, R1, 1); OPEN(C_tag)` → `C_tag` is visible and **empty** at `(R1,1)`; `C_inner` was unseated to `(R0, old_cell)` with `parent_id = None`; `X0` kept `parent_id = C_inner` at `(R0, old_cell)`.
- **G4 — Identical-Frame, Different-History Fixture (B1):** Two scenarios `S_hist1` (`PUT(X0,C0) -> CLOSE(C0) -> MOVE(C0,R1,2) -> MOVE(A0,R1,2)`) and `S_hist2` (`PUT(X0,C0) -> TAKE(X0,C0) -> CLOSE(C0) -> MOVE(C0,R1,2) -> MOVE(A0,R1,2)`) emit the **bit-identical final `ObservationEvent`** (`C0` closed at `(R1,2)`). Queries `direct_inside(X0,C0)` and `at_region(X0,R1)` have opposite oracle answers; proves any frame-only or naive no-prefix evaluator fails.

## 6. Deliberately Failing Leak & Invariant Tests (Mandatory Gate 0)

Gate 0 (`tests/test_leakage_and_invariants.py`) must inject faults and verify the audit harness catches and fails each one:
1. **Hidden-parent / `entity_uid` leak test:** Inject `parent_id`, `entity_uid`, or hidden location into `ObservationEvent` or `entity_refs` → `assert_no_truth_leakage()` MUST fail.
2. **Seed-only split leak test:** Place an identical causal template ID or appearance vector in both train and held-out splits with different seeds → `assert_disjoint_splits()` MUST fail.
3. **Probe-mutation & clone-leak test:** Mock student whose `probe()` or `eval_heldout_panels()` mutates `h`, `rng`, `norm_state`, or `M_ep` → `assert_probe_nonmutating()` MUST fail.
4. **Impossible-state & `TraceOracle` parity test:** Force a container-on-container cycle (`C0` in `C1` in `C0`) or simulator/oracle mismatch → `validate_world_state()` / `assert_trace_oracle_parity()` MUST fail.
5. **Pre-revelation feedback chronology test:** Attempt to score `feedback()` *after* `observe(obs_t)` ingests an `OPEN(c)` reveal → `assert_pre_revelation_chronology()` MUST fail.
