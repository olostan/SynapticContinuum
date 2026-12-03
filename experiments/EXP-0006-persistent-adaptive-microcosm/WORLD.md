# EXP-0006 — Independent Generative World, Masked Observations, and Truth Contract

**Status: DESIGN ONLY / NOT RUN (refreshed 2026-12-03 for Gate 0 & Gate 1).**
The world is an **experimental instrument to falsify learning and memory hypotheses**, not a game, physical simulator, or benchmark leaderboard. Gate 0/1 uses a compact, deterministic, hand-checkable world implemented in pure Python/NumPy on CPU with zero LLM involvement.

## 1. Five-Layer Epistemic & Provenance Separation (Mandatory)

To prevent the privileged-input and leakage confounds documented in EXP-0007, every world run strictly separates five data streams with distinct hashes:

| Layer | Visibility | Contents | Prohibited Access |
|---|---|---|---|
| **1. Hidden World Truth** | Oracle & tests only | Full entity tree (`parent_id`, `cell`, `open`), `world_rule_version`, exogenous event queue, RNG state. | **Never** passed to any learner, encoder, feature extractor, or teacher. |
| **2. Environment Events** | Simulator trace only | Deterministic action/exogenous schedule `(world_tick, action_priority, actor_id, sequence_ordinal, op, args, status)`. | Hidden exogenous moves are **never** revealed in the student observation tape. |
| **3. Student Observation Tape** | All learners equally | Variable-length masked set of visible entities in the currently observed region + observable action/failure flags + `world_tick` / `dt`. | **Never** contains `parent_id`, hidden locations, `world_rule_version`, or future labels. |
| **4. Probe-Only Oracle Labels** | Evaluator only | Ground-truth answers to read-only relational queries (`direct_inside`, `transitive_inside`, `at_region`, `accessible`, `next_obs`). | **Never** enters `observe()`, `feedback()`, or train-time feature normalization. |
| **5. Learner Feedback Signals** | All learners equally | Bounded, scheduled observable-consequence feedback (e.g., revealed outcome when an occluded container is later opened or entity is re-observed, or explicit training-stream feedback on train-only probes). | Identical timing and information for `S_persistent`, `B3_gru_online`, `B4_gru_replay`, and `B4_episodic`. |

## 2. Minimal Factorized Causal Universe (v0 / Gate 0 & Gate 1)

### Geometry & Entities
- **Geometry:** 2 regions `R0`, `R1`, each with 4 addressable cells `0..3` (encoded as continuous/one-hot coordinate vectors, **no** natural-language names).
- **Entity types:** `movable` tokens (`X`), `container` objects (`C`), and 1 scripted `actor` (`A`).
- **Pilot scale (Gate 0 / Gate 1):** `N = 5` entities (`2` containers `C0, C1`, `2` movable tokens `X0, X1`, `1` scripted actor `A0`), with Gate 0 sanity `S0` at `N = 3` (`1` container, `1` token, `1` actor) and Gate 1 novel-entity injection adding unseen appearance codes without changing model input dimensionality.
- **Opaque appearances:** Each entity has an internal immutable `entity_uid` (oracle-only) and an observable `appearance_vec` (sampled per episode/context from disjoint train/val/test appearance pools) plus coarse visible type code (`movable` / `container` / `actor`). Learners **never** receive raw `entity_uid` as a fixed one-hot vocabulary index.
- **State invariants (checked after every tick):**
  1. `world_tick` is a strictly increasing non-negative integer.
  2. Every entity has either `parent_id = None` and a valid `(region, cell)` OR `parent_id = c` where `c` is a `container` entity (never itself or a descendant — **strict acyclicity**).
  3. Maximum nesting depth `<= 2` in Gate 0/1 (`X` inside `C0` inside `C1`).
  4. Conservation of entities: no entity is created or destroyed silently; closing a container occludes its contents without deleting them.
  5. No cross-region teleportation except via a valid `MOVE` action or documented exogenous transfer.

### Deterministic Transition Semantics & Ordering
All simultaneous actions/events at the same `world_tick` are executed in strict lexicographic order of `(world_tick, action_priority, actor_id, sequence_ordinal)`:
- **`PUT(x, c)`:** Valid iff `x != c`, `x` is movable (token or movable container), `c` is a container, `c.open == True`, `x` and `c` are accessible in the actor's current region, `x` is not an ancestor of `c`, and resulting nesting depth `<= max_depth`. Effect: `x.parent_id = c`, `x.cell = None`. Invalid `PUT` is a **no-op** recorded with `status = INVALID` (never silently re-rolled into a valid action); observable failure bit emitted only if actor is in the observed region.
- **`TAKE(x, c)`:** Valid iff `x.parent_id == c`, `c.open == True`, and `c` is accessible in actor's region. Effect: `x.parent_id = None`, `x.cell = effective_cell(c)`.
- **`MOVE(x, dest_region, dest_cell)`:** Valid iff `x.parent_id is None` (contained items cannot move independently until `TAKE`), `x` is movable/container, and `dest` is unobstructed.
  - **Rule Version `A` (Standard Carry):** Moving `x` updates `x.(region, cell) = (dest_region, dest_cell)`; all nested descendants inherit the new `effective_region` and `effective_cell` while keeping their `parent_id` unchanged.
  - **Rule Version `B` (Contradictory Carry — Gate 1 Nonstationarity):** For containers carrying a specific observable structural tag (e.g., `bottomless_carrier` visual bit, present in both phases but behaving normally in Phase A and changing semantics in Phase B), `MOVE(c, dest)` moves `c` to `dest` while **unseating its direct contents** (`parent_id = None`, left behind at `c`'s previous `(region, cell)`). `world_rule_version` is never passed to the student; the shift is detectable strictly through subsequent observations (e.g., opening `c` at `dest` reveals it empty, or observing `x` still at the old cell).
- **`OPEN(c)` / `CLOSE(c)`:** Valid iff `c` is an accessible container in actor's region. Toggles `c.open`. Opening reveals direct contents (and recursively any open nested containers) on the next observation.
- **`WAIT`:** Advances `world_tick` by `1` with no action.
- **`EXOGENOUS_MOVE` (hidden-world variant, Gate 1+):** Optional scripted environment event occurring during an observation gap when the unobserved region changes; logged in Layer 2, omitted from Layer 3.

### Derived Relations (Oracle Truth Only)
- `direct_inside(x, c)` iff `x.parent_id == c` (**asymmetric**: `direct_inside(X, C) != direct_inside(C, X)`).
- `transitive_inside(x, c)` iff `c` is any ancestor of `x`.
- `at_region(x, r)` iff `effective_region(x) == r`.
- `accessible(x)` iff `x.parent_id is None` or all ancestors of `x` have `open == True`.
- `co_located(x, y)` iff `effective_region(x) == effective_region(y)` and `effective_cell(x) == effective_cell(y)`.

### Masked Sensor Observation Schema (Layer 3)
At every permitted observation tick `t`, the world emits an `ObservationEvent`:
- `world_tick: int`, `dt_since_last_obs: int`
- `observed_region: int` (`0` or `1`)
- `visible_entities: list[EntityObs]` — **variable-length set** containing ONLY entities `e` where `effective_region(e) == observed_region` AND `accessible(e) == True` (all entities inside any closed container are **strictly omitted**). Each `EntityObs` contains:
  - `appearance_vec: float32[d_app]` (opaque continuous/binary descriptor; encodes coarse type + surface visual tags, **never** `parent_id` or hidden state)
  - `cell_vec: float32[4]` (one-hot cell within `observed_region`)
  - `open_flag: float32` (`1.0` open container, `0.0` closed container, `-1.0` non-container)
  - `visible_parent_appearance: optional` — **omitted by default** in Gate 0/1 so containment must be inferred from observed `PUT`/`TAKE`/co-location events rather than handed over as a symbolic edge.
- `visible_action_code`: observable event token (`PUT`/`TAKE`/`MOVE`/`OPEN`/`CLOSE`/`WAIT`/`NONE`) + appearance vectors of visible actor/arguments **only if** the action occurred in `observed_region` and was not occluded.
- **Silence gaps:** During unobserved ticks, **no** `ObservationEvent` is emitted (never substitute an all-zero observation vector pretending the room was empty).

## 3. Chronological Gate 1 Lifetime Stream (`A → B → Mixed → Transfer & A/B Revisit`)

Gate 1 evaluates ONE continuously maintained learner across a single chronological stream (provisional counts below; exact counts pre-locked in `configs/locked_plan.yaml` after Gate 0 smoke):

1. **Phase A — Rule A Acquisition (~1,000 observations):** Standard carry (`world_rule_version = A`). Learner observes `PUT/CLOSE/MOVE/OPEN/TAKE` sequences, occlusion gaps, and delayed consequence revelations. Builds relational tracking and compositional carry expectations.
2. **Phase B — Contradictory Rule B Shift (~1,000 observations):** Unannounced switch to `world_rule_version = B` (tagged containers drop contents on `MOVE`). Observations contradict Rule A expectations; measures adaptation lag and whether learner revises relational predictions rather than anchoring or blindly copying the last frame.
3. **Phase C — Interference, Partial Cues & Conflicting Evidence (~5,000 observations):** Interleaved Rule B episodes, unrelated distractors, partial-cue probes, delayed consequences (`d = 8, 32` tick gaps), newly introduced entity appearance vectors, and occasional conflicting/noisy evidence (e.g., hidden exogenous move in the unobserved region). Tests retention under long interference without resetting learner state.
4. **Phase D — Novel Compositional Transfer & A/B Revisit (~3,000 observations):** Disjoint held-out relational compositions (unseen action orders, unseen entity pairs, depth-2 nesting) followed by explicit revisit to Rule A contexts (signaled purely by observed behavior, not a rule-ID flag) and Rule B contexts. Measures retention of A, forgetting, recovery speed, and transfer.

*Non-mutating probe checkpoints:* At predeclared chronological offsets (e.g., `obs = [0, 100, 250, 500, 1000, 1250, 1500, 2000, 3500, 5000, 7000, 8500, 10000]`), the evaluator clones/snapshots or runs `student.probe()` read-only on frozen held-out panels for Rule A, Rule B, and compositional transfer, verifying zero state mutation.

## 4. Disjoint Causal Template Splits

Train, validation, and held-out sets are separated by **causal templates and appearance pools**, never by RNG seeds alone:
- **Disjoint action templates:** Withhold specific valid multi-step templates (e.g., `PUT(X,C0) -> PUT(C0,C1) -> CLOSE(C1) -> MOVE(C1,R1)` or `PUT -> CLOSE -> MOVE -> OPEN -> TAKE -> MOVE_BACK`) for validation and held-out.
- **Disjoint appearance pools:** Entity appearance vectors in held-out transfer panels come from a reserved pool never seen during training (testing shared variable-entity encoders without fixed ID slots).
- **Disjoint role/direction pairs:** Train on `X_a` with `C_a`, test role-swapped or cross-paired compositions (`X_b` inside `C_a`, and negative direction queries `direct_inside(C_a, X_b)` which must always be `False`).
- **Split hashes:** Every split generator emits a deterministic `split_manifest.json` with SHA-256 hashes of template IDs, appearance pools, and seed streams; automated tests assert zero template or appearance overlap.

## 5. Golden Hand-Worked Examples (Mandatory Gate 0 Unit Tests)

Gate 0 (`tests/test_world_oracle.py`) must verify at least these three exact hand-worked fixtures:

### Golden Example G1 — Occluded Carry vs. Take-Before-Move (Rule A)
- **Initial (`t=0`, `R0` observed):** `X0` at `(R0, 0)`, `C0` (open) at `(R0, 1)`, `A0` at `(R0, 0)`.
- `t=1`: `PUT(X0, C0)` → valid. `X0.parent_id = C0`. Both visible (`C0` open).
- `t=2`: `CLOSE(C0)` → valid. `C0.open = False`. **Observation at `t=2`:** `C0` visible at `(R0, 1)`; `X0` **omitted** from `visible_entities`.
- `t=3`: `MOVE(C0, R1, 2)` → valid. `C0` moves to `(R1, 2)`. Under Rule A, `effective_region(X0) = R1`, `effective_cell(X0) = 2`, `direct_inside(X0, C0) = True`, `direct_inside(C0, X0) = False`.
- **Contrast G1b:** Insert `OPEN(C0); TAKE(X0, C0); CLOSE(C0)` before `MOVE(C0, R1, 2)` → `effective_region(X0) = R0`, `direct_inside(X0, C0) = False`.

### Golden Example G2 — Nested Containment & Direction Asymmetry + Impossible Action Rejection
- **Initial (`t=0`, `R0` observed):** `X0` at `(R0, 0)`, `C0` (open) at `(R0, 1)`, `C1` (open) at `(R0, 2)`.
- `t=1`: `PUT(X0, C0)` → valid.
- `t=2`: `PUT(C0, C1)` → valid (depth 2).
- `t=3`: `PUT(C1, X0)` → **INVALID** (type violation + cycle); recorded as `INVALID` no-op; state unchanged.
- `t=4`: `CLOSE(C1)`, `t=5`: `MOVE(C1, R1, 3)` → Oracle truth: `at_region(X0, R1) = True`, `direct_inside(X0, C0) = True`, `direct_inside(X0, C1) = False`, `transitive_inside(X0, C1) = True`, `accessible(X0) = False`. Neither `X0` nor `C0` appears in `visible_entities`.

### Golden Example G3 — Contradictory Rule B Shift & Delayed Observation Revision
- **Setup:** Tagged container `C_tag` (open) and `X0` in `R0`. `world_rule_version = B`.
- `t=1`: `PUT(X0, C_tag)` → valid. `t=2`: `CLOSE(C_tag)`. `t=3`: `MOVE(C_tag, R1, 1)`.
- **Oracle truth under Rule B:** `C_tag` is at `(R1, 1)`, `X0.parent_id = None`, `X0` remains at `(R0, old_cell)`.
- **Observation at `t=4` (`R1` observed):** `OPEN(C_tag)` → `C_tag` is visible and **empty** (contradicts Rule A prediction that `X0` is in `R1`). `at_region(X0, R0) = True`, `direct_inside(X0, C_tag) = False`.

## 6. Deliberately Failing Leak & Invariant Tests (Mandatory Gate 0)

Gate 0 (`tests/test_leakage_and_invariants.py`) must include **negative-test assertions** that intentionally inject faults and verify the audit harness catches and fails them:
1. **Hidden-parent leak test:** Inject `parent_id` or `effective_region` of an occluded entity into `ObservationEvent` → `assert_no_truth_leakage()` MUST fail.
2. **Seed-only split leak test:** Place an identical causal template ID or reserved appearance vector in both train and held-out splits with different RNG seeds → `assert_disjoint_splits()` MUST fail.
3. **Probe-mutation leak test:** Construct a buggy mock student whose `probe()` modifies `h` or `rng` → `assert_probe_nonmutating()` MUST fail.
4. **Impossible-state invariant test:** Force a containment cycle (`C0` inside `C1` inside `C0`) or silent entity disappearance → `validate_world_state()` MUST fail.
5. **Partial-observability ambiguity test:** Verify two trajectories with identical observable prefix (up to a hidden exogenous move in the unobserved region) produce identical observation tapes and distinct hidden states, confirming that calibrated uncertainty (log loss / Brier), not impossible 100% accuracy, is scored on ambiguous probes.
