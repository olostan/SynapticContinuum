# SynapticContinuum V4 — Campaign 02 Gen-2 Architecture & Ownership Contract

- **Branch:** `feat/v4-dev-campaign-02` (base `origin/main` `9dcc822e0e26467e76e511301ccb07e79a2e41b4`)
- **Charter:** [Issue #101](https://github.com/olostan/SynapticContinuum/issues/101)
- **Campaign Envelope:** Start `2026-12-23 13:40 PST`, hard wall-clock deadline **`2026-12-23 17:40 PST`** (4h max; final 45m from `16:55 PST` reserved for integration, confirmation, `I51`, report, and PR).
- **ABI / Checkpoint Generation:** **`V4_ABI_VERSION = 2u`**, checkpoint magic **`V4C2`** (explicitly rejects `V4C1` with a clear version error; zero legacy migration adapters per owner directive 2026-12-23).
- **Historical Preservation:** All Campaign 01 reports (`CAMPAIGN_01_REPORT.md`, `DECISION_JOURNAL.md`, `campaign01_evidence/*`) remain untouched.

---

## 1. Scientific Motivation & What Changes From Gen-1

Campaign 01 established the integrated V4 runtime, GPU staging, non-stalling `SampleStore`, per-track regime routing, and `V4C1` checkpointing. It did **not** establish:
1. Composable, addressable **relationships** (including relation-to-relation claims and disputed applicability).
2. **Nested scopes / reality frames** (direct observation vs reported claim vs depicted TV movie vs historical recording vs native hypothesis) without hardcoded truth labels.
3. **Multi-domain, multiscale time** (Gen-1 `F1` clamped signed relative time and horizon to `[-10s, +10s]`, collapsing 1 minute, 5 years, pre-birth, and year-2300 narratives into identical saturation).
4. **Targeted epistemic revision & retrospective reinterpretation** (Gen-1 `EvidenceRecord` joined only `PredId -> ActId`; late corrections to earlier relational claims could not be indexed or discovered outside the geometric ANN shortlist).
5. **End-to-end evidence linkage & endogenous silence interventions** (Gen-1 microscope reported `specific_evidence=null` on 114/114 rows; endogenous activity lacked matched inhibited-propagation sibling controls).

Gen-2 keeps V4's core physical invariants (immutable situated occurrences, 128-bit opaque `LogicalId`, 256D registered geometry, ACC/HEC eventual interaction, zero future leakage, CPU/CUDA/Metal numeric parity, generation-consistent model publication, owner-captured async checkpointing) while enlarging the native representational capacity cleanly.

---

## 2. Exact Gen-2 Core Types & Contracts (`common/v4_types.hpp`, `common/v4_records.hpp`, `common/v4_batch_abi.hpp`)

### 2.1 Typed IDs & `TaggedRef`
Add three new `TypedId` specializations (same 128-bit `{ns_epoch, local_seq}` `LogicalId`, zero reserved):
- `RelId   = TypedId<RelTag>`
- `ScopeId = TypedId<ScopeTag>`
- `RevId   = TypedId<RevTag>`

Add `RefKind` and `TaggedRef`:
```cpp
enum class RefKind : uint8_t {
    NONE     = 0,
    ACT      = 1,
    GROUP    = 2,
    WINDOW   = 3,
    RELATION = 4,
    SCOPE    = 5
};

struct TaggedRef {
    LogicalId id{0, 0};
    RefKind   kind    = RefKind::NONE;
    uint8_t   pad[7]  = {0};
    V4_HD bool valid() const { return kind != RefKind::NONE && id.valid(); }
    V4_HD bool operator==(const TaggedRef& o) const { return kind == o.kind && id == o.id; }
    V4_HD bool operator!=(const TaggedRef& o) const { return !(*this == o); }
    V4_HD bool operator<(const TaggedRef& o) const {
        return (kind != o.kind) ? (static_cast<uint8_t>(kind) < static_cast<uint8_t>(o.kind)) : (id < o.id);
    }
};
```

### 2.2 Discovery Routes (extended 8 → 10)
```cpp
enum class DiscoveryRoute : uint8_t {
    OWN             = 0,
    OLDER_ANCHOR    = 1,
    ANN             = 2,
    A1_PRIMED       = 3,
    A3_BRIDGE       = 4,
    CO_CONTEXT      = 5,
    GROUP           = 6,
    COLD_SUMMARY    = 7,
    RELATION_REF    = 8,  // targeted historical relation/participant lookup
    REVISION_TARGET = 9   // targeted epistemic revision lookup (outside ANN shortlist!)
};
constexpr uint32_t V4_DISCOVERY_ROUTE_COUNT = 10u;
```

### 2.3 Nested Scopes (`ScopeRecord`)
**No hardcoded `DEPICTED => false` rule.** A movie viewing is a real experience of a depiction; applicability to the physical world is represented by scope linkage, evidence, and learned context-dependent operators.
```cpp
enum class ScopeKind : uint8_t {
    UNKNOWN             = 0,
    DIRECT_OBSERVED     = 1,
    REPORTED_CLAIM      = 2,
    DEPICTED_MEDIA      = 3,
    FICTIONAL_WORLD     = 4,
    RECORDING_ARCHIVE   = 5,
    HYPOTHETICAL_NATIVE = 6,
    RECOLLECTION        = 7
};

struct ScopeRecord {
    ScopeId     scope_id;
    ScopeId     parent_scope_id;          // zero if root; supports room -> TV -> movie, narrator -> character
    ScopeKind   kind                     = ScopeKind::UNKNOWN;
    uint8_t     flags                    = 0;
    uint16_t    pad_s                    = 0;
    uint32_t    time_domain_id           = 1u;  // 0=unknown, 1=lifetime, 2=sim, 3=source_epoch, 4+=narrative/custom
    uint64_t    domain_epoch_id          = 0;
    uint64_t    source_id_hash           = 0;
    uint64_t    public_release_seq       = 0;
    uint64_t    max_public_release_seq   = 0;
    float       source_reliability_prior = 0.5f;  // defeasible prior, NOT authoritative truth
    uint32_t    depth                    = 0;     // bounded <= V4_SCOPE_MAX_DEPTH (8)
};
```
`ScopeStore::is_nested_ancestor(ancestor, child)` walks at most `V4_SCOPE_MAX_DEPTH` (8) hops with zero heap allocations.

### 2.4 Multi-Domain & Multiscale Time (`TemporalRef`)
Separates: (a) native `receipt_lifetime_ms` (monotonic, includes downtime), (b) `public_release_seq` (strict prospective cut), (c) signed `rep_time_ms` (allows negative pre-birth and far-future year-2300 without fast-forwarding lifetime), (d) `utterance_time_ms` (anchor for relative expressions like "5 years ago"), and (e) `time_domain_id`. **Cross-domain subtraction is forbidden and returns `domain_compatible=0, time_known=0`.**
```cpp
enum class TimeRelationOrd : uint8_t {
    UNKNOWN      = 0,
    BEFORE       = 1,
    SIMULTANEOUS = 2,
    AFTER        = 3,
    CONTAINS     = 4,
    DURING       = 5
};

struct TemporalRef {
    int64_t         rep_time_ms         = 0;      // signed; supports pre-birth & far future
    int64_t         utterance_time_ms   = 0;      // reference anchor for relative claims
    uint64_t        rep_uncertainty_ms  = 0;
    uint64_t        receipt_lifetime_ms = 0;      // monotonic native lifetime
    uint64_t        public_release_seq  = 0;      // public availability cut
    uint32_t        time_domain_id      = 0;      // 0=UNKNOWN, 1=LIFETIME, 2=SIM, 3=SOURCE_EPOCH, 4+=narrative
    uint8_t         rep_time_known      = 0;
    uint8_t         utterance_known     = 0;
    TimeRelationOrd ordinal_hint        = TimeRelationOrd::UNKNOWN;
    uint8_t         flags               = 0;      // bit0=interval_approx, bit1=relative_to_utterance
};
```
Multiscale portable encoding (`common/v4_math_hd.hpp`):
```cpp
// Signed log-time spans seconds to decades smoothly: 5s -> 0.112, 60s -> 0.257, 1h -> 0.512, 5y -> 1.18
V4_HD float v4_signed_log_dt(double dt_ms) {
    double dt_s = dt_ms * 0.001;
    double sgn = (dt_s < 0.0) ? -1.0 : 1.0;
    return static_cast<float>(sgn * std::log1p(std::fabs(dt_s)) / 16.0);
}
// Fine local lag discriminates 0.5s vs 5s vs 20s cleanly
V4_HD float v4_fine_lag_dt(double dt_ms) {
    double dt_s = dt_ms * 0.001;
    return static_cast<float>(std::tanh(dt_s / 5.0));
}
```
*(Device-safe `log1pf`/`fabsf`/`tanhf` used under `__CUDA_ARCH__` / MSL.)*

### 2.5 Addressable, Composable Relationships (`RelationRecord`)
No hardcoded predicate ontology, no permanent one-entity-per-node dictionary, no `not => -vector` hack. `RelParticipant::target` is a `TaggedRef`, so a relation can directly target another **`RELATION`** (e.g., *"reported belief about the disputed applicability of an earlier claim"*).
```cpp
constexpr uint32_t V4_REL_PARTICIPANTS_MAX = 4u;
constexpr uint32_t V4_SCOPE_MAX_DEPTH      = 8u;
constexpr uint32_t V4_REL_COMPOSE_MAX_DEPTH = 4u;

enum class RelAssessmentRole : uint8_t {
    NEUTRAL_ASSERT        = 0,
    SUPPORT               = 1,
    CONTRADICT            = 2,
    ABSENT_UNKNOWN        = 3,
    DISPUTE_APPLICABILITY = 4,
    REFERENT_LINK         = 5,  // hypothesized identity link (NOT equivalence closure)
    REFERENT_SPLIT        = 6   // explicit distinctness ("another cat")
};

struct RelParticipant {
    TaggedRef target;
    uint8_t   role_tag                  = 0;   // opaque numeric slot tag (e.g., 0=subj,1=obj,2=ctx,3=meta)
    uint8_t   referent_uncertainty_q8   = 0;   // 0=certain, 255=maximally uncertain
    uint16_t  flags                     = 0;   // bit0=negated_applicability, bit1=optional_ellipsis, bit2=organ_hint
};

struct RelationRecord {
    RelId             rel_id;
    ScopeId           scope_id;
    ActId             anchor_act_id;           // situated occurrence asserting/bearing this relation
    ActId             rel_vec_act_id;          // optional continuous 256D descriptor occurrence
    PhysHint          rel_vec_hint;            // read-only hint to 256D slab vector
    uint64_t          source_id_hash           = 0;
    uint64_t          independent_group_key    = 0;  // prevents self-echo / duplicate credit
    uint64_t          public_release_seq       = 0;
    uint64_t          max_public_release_seq   = 0;  // transitive over participants + scope + anchor
    TemporalRef       rep_time;
    RelAssessmentRole assessment_role          = RelAssessmentRole::NEUTRAL_ASSERT;
    uint8_t           participant_count        = 0;
    uint8_t           is_native_hypothesis     = 0;  // 0=external/organ observation, 1=native generated
    uint8_t           origin_flags             = 0;  // bit0=organ_hint, bit1=world_obs, bit2=imagined
    float             confidence               = 1.0f;
    float             uncertainty              = 0.0f;
    RelParticipant    participants[V4_REL_PARTICIPANTS_MAX];
};
```
`RelationStore` (bounded, e.g. default 16,384 relations with FIFO/unpinned reclamation) maintains **sparse indices**:
- `by_rel_id_` (lookup & reclamation)
- `by_participant_ref_` (`TaggedRef -> small vector of RelId`, including `RefKind::RELATION` for relation-to-relation queries!)
- `by_scope_` (`ScopeId -> vector<RelId>`)
- `by_source_` (`source_id_hash -> vector<RelId>`)
- `by_anchor_act_` (`ActId -> vector<RelId>`)

### 2.6 Immutable Epistemic Revisions & Derived `InterpretationView`
Original occurrences and `RelationRecord`s are **never overwritten**. Later corroborations, contradictions, scope reclassifications, referent unifications/splits, and withdrawals append immutable `EpistemicRevision` records and publish bounded, versioned, immutable `InterpretationView` snapshots.
```cpp
enum class RevisionKind : uint8_t {
    CORROBORATE      = 0,
    CONTRADICT       = 1,
    SUPERSEDE        = 2,
    SCOPE_RECLASSIFY = 3,
    REFERENT_UNIFY   = 4,
    REFERENT_SPLIT   = 5,
    WITHDRAW         = 6
};

struct EpistemicRevision {
    RevId        rev_id;
    TaggedRef    target_ref;               // may target ACT, RELATION, GROUP, WINDOW, or SCOPE
    ScopeId      scope_id;
    ActId        evidence_act_id;          // situated occurrence carrying this revision
    RevId        supersedes_rev_id;
    uint64_t     source_id_hash            = 0;
    uint64_t     independent_group_key     = 0;  // credit dedup!
    uint64_t     public_release_seq        = 0;
    uint64_t     max_public_release_seq    = 0;
    TemporalRef  rep_time;
    RevisionKind kind                      = RevisionKind::CORROBORATE;
    uint8_t      origin_flags              = 0;  // bit0=independent_obs, bit1=organ_appraisal, bit2=native_self
    uint8_t      is_self_echo              = 0;  // if 1, zero confidence credit added
    uint8_t      pad_er                    = 0;
    float        confidence                = 1.0f;
    float        weight                    = 1.0f;
};

struct TargetInterpretation {
    TaggedRef target_ref;
    RevId     latest_rev_id;
    uint64_t  latest_rev_seq          = 0;
    uint64_t  max_public_release_seq  = 0;
    uint32_t  revision_count          = 0;
    uint32_t  independent_source_cnt  = 0;
    uint8_t   has_referent_unify      = 0;
    uint8_t   has_referent_split      = 0;
    uint8_t   has_scope_reclassify    = 0;
    uint8_t   withdrawn               = 0;
    float     support_mass            = 0.0f;  // deduped by independent_group_key
    float     contradict_mass         = 0.0f;  // deduped by independent_group_key
    float     ambiguity_mass          = 0.0f;  // high when both support & contradict present, or referent split
    float     effective_applicability = 1.0f;  // smooth [0, 1] derived view; NEVER overwrites source record
};
```
**Self-echo & duplicate-credit rule:** Multiple revisions sharing the same `independent_group_key` keep only the **max** contribution per `(target_ref, independent_group_key, kind)`; `is_self_echo == 1` contributes **0.0** to `support_mass`/`contradict_mass`.

---

## 3. Gen-2 `F2` Context Features (`V4_F1_BASE_DIM = 704`, 12 slots × 56 + 32 tail)

To preserve compact symbol names while bumping `V4_ABI_VERSION = 2u`, we update:
- `V4_F1_SLOTS = 12u`
- `V4_F1_SLOT_WIDTH = 56u` (was 42)
- `V4_F1_BASE_DIM = 704u` (`12 * 56 + 32 = 704`, was 512)
- `ModelWeightsPacket` size: ~1.12 MiB/slot (FP32) — 8–16 slots = 9–18 MiB VRAM.

**Per-slot layout (56 floats, every field produced in `ContextBuilder` and consumed on CPU/CUDA/Metal):**
| Offset | Width | Field | Notes |
|---:|---:|---|---|
| `0..31` | 32 | `proj32(slot_vec)` | scaled identity slice (Matryoshka) or linear matrix |
| `32` | 1 | `present` | 0 or 1 |
| `33` | 1 | `time_known` | 0 if unknown OR incompatible domain |
| `34` | 1 | `domain_compatible` | 1 iff same `time_domain_id` and both nonzero |
| `35` | 1 | `signed_log_dt` | `sign(dt_s) * log1p(\|dt_s\|) / 16.0` (0 if incompatible/unknown) |
| `36` | 1 | `fine_lag_dt` | `tanh(dt_s / 5.0)` (0 if incompatible/unknown) |
| `37..41` | 5 | `OccRole` one-hot | OBSERVED, IMAGINED, RECALLED, INTENT_SELF, OTHER |
| `42` | 1 | `same_track` | |
| `43` | 1 | `track_known` | |
| `44` | 1 | `same_scope` | 1 iff `slot.scope_id == frontier.scope_id` (both valid) |
| `45` | 1 | `scope_nested` | 1 iff ancestor/descendant scope link exists in `ScopeStore` |
| `46..49` | 4 | `ScopeKind` group | `[direct, reported, depicted/fictional, hypothetical/recollection]` |
| `50` | 1 | `support_mass` | clamped `[0, 1]` via `support/(1+support)` |
| `51` | 1 | `contradict_mass` | clamped `[0, 1]` via `contradict/(1+contradict)` |
| `52` | 1 | `ambiguity_mass` | `[0, 1]` |
| `53` | 1 | `effective_applicability` | `[0, 1]` (defaults `1.0` when unrevised) |
| `54` | 1 | `relation_role_match` | `1.0` if linked by an active relation in `RelationStore` |
| `55` | 1 | `is_revision_target` | `1.0` if targeted by >=1 `EpistemicRevision` |

**Tail layout (`672..703`, 32 floats):**
| Offset | Width | Field |
|---:|---:|---|
| `672..677` | 6 | `M6` modulation vector |
| `678` | 1 | `horizon_log_dt` |
| `679` | 1 | `horizon_fine_dt` |
| `680` | 1 | `horizon_known` |
| `681` | 1 | `horizon_domain_compat` |
| `682..685` | 4 | Active frontier `ScopeKind` group encoding |
| `686..693` | 8 | Active relation/revision summary: `[active_rel_count_norm, max_support, max_contradict, max_ambiguity, min_applicability, has_referent_split, has_referent_unify, has_nested_depiction]` |
| `694..703` | 10 | Pre-shortlist discovery-route normalized densities across all 10 `DiscoveryRoute` lanes (`0..9`) |

**Scope-safe `P1` fix:** `P1CandidateItem` gains `scope_compatible` (uint8) and `domain_compatible` (uint8). CPU/CUDA/Metal reject any `P1` candidate with `scope_compatible == 0` or `domain_compatible == 0`, and floor `cand_dt_ms >= 50.0f` before clamping `ratio` to `[0.25f, 2.0f]` to eliminate Campaign 01's multi-track displacement amplification.

---

## 4. Producer → Ownership → Consumer → Persistence Map

| Capability | Producer | Owner / Publication | Production Consumers | Persistence (`V4C2`) |
|---|---|---|---|---|
| `ScopeRecord` | `DevWorldC02` / contextual organ / native imagination | `ScopeStore` (immutable snapshot `ScopeView`) | `ContextBuilder` (`same_scope`, `scope_nested`, `ScopeKind`), `P1` scope guard, `Microscope` | `V4C2` scope section |
| `TemporalRef` | `ObservationPacket` / `RelationRecord` / `EpistemicRevision` / native step | `OccurrenceMeta` + `FrontierDesc` + `RelationStore` | `ContextBuilder` (domain compat + log/fine dt), `v4_compute_f1_base`, `LearnerRidge`, `EvidenceMatcher` | `V4C2` slab meta + store |
| `RelationRecord` | `DevWorldC02` / organ hints (`origin_flags=bit0`) / native binding (`is_native_hypothesis=1`) | `RelationStore` (immutable snapshot `RelationView`) | `ContextBuilder` (`RELATION_REF` lane, `relation_role_match`, tail summary), `P2a`/`P2b`, `Microscope` | `V4C2` relation section |
| `EpistemicRevision` & `InterpretationView` | `DevWorldC02` / independent obs / optional appraisal (`origin_flags=bit1`) | `EpistemicRevisionStore` (immutable snapshot `InterpretationView`) | `ContextBuilder` (`REVISION_TARGET` lane, support/contradict/ambiguity/applicability), `P2a`/`P2b`, `Microscope` (`specific_evidence`) | `V4C2` revision section |
| `ContextWatermarks` (`rel_seq`, `scope_seq`, `interp_seq`) | `ContextBuilder` | `ContextRecipe` & `PredictionCommitment` | `EvidenceMatcher` prospective cut check (rejects leaked revisions/relations!) | `V4C2` recipe/evidence |
| `specific_evidence` | `EvidenceMatcher` + `EpistemicRevisionStore` | `Microscope` snapshot | `tools/semantic_microscope`, `tools/vivarium_inspect.py` | Bounded retained ring |
| `EndogenousInhibit` | CLI `--inhibit-endogenous-prop` / live control | `ContinuumEngine` | Silence-window sibling comparison (maintenance/learning active, propagation suppressed) | Run manifest / telemetry |

---

## 5. Swarm Ownership Slices

1. **`foundations` (Workstream A):** `common/v4_types.hpp`, `common/v4_records.hpp`, `common/v4_batch_abi.hpp`, `common/v4_math_hd.hpp`, `runtime/relation_store.{hpp,cpp}`, `apps/v4_test_c02_foundations.cpp`.
2. **`world-organ` (Workstream B):** `tools/extract_v4_world_dev_c02_eg2.py`, `configs/v4_world_dev_c02_manifest.json`, `configs/v4_world_dev_c02_eg2.sha256`, `world_organs/dev_world_c02.{hpp,cpp}`, `tools/semantic_organ/*` (contextual reading organ + I50 observer-only appraisal sidecar), `apps/v4_test_c02_world_leak.cpp`.
3. **`laws-context` (Workstream C):** `runtime/context_builder.{hpp,cpp}`, `learning/learner_ridge.{hpp,cpp}`, `learning/model_bank.{hpp,cpp}`, `runtime/continuum_engine*.cpp` (Gen-2 wiring, ablations, baselines), `apps/v4_test_c02_causal.cpp`.
4. **`gpu-persist` (Workstream E):** `backends/cpu_backend.cpp`, `backends/cuda_backend.cu`, `backends/cuda_kernels.cuh`, `backends/metal_backend.mm`, `backends/metal_shader_src.hpp`, `runtime/checkpoint_store.{hpp,cpp}` (`V4C2`), `telemetry_json()` TSan fix, `apps/v4_test_c02_parity_ckpt.cpp`.
5. **`endo-vivarium` (Workstreams D+F):** `runtime/microscope.{hpp,cpp}`, `tools/semantic_microscope/*`, `tools/vivarium_inspect.py`, endogenous sibling intervention support & `apps/continuum_v4_run.cpp` CLI flags.

---

## 6. Deferred Alternatives & Open Questions
- **Learned cross-slot attention / graph message passing in hot GPU kernels:** Deferred behind `F2` + `P2b` bilinear interaction as the smallest decisive Gen-2 step; if Stage 1 microscopic causal assays show `P2b` cannot separate scope/role swaps cleanly, we will escalate to an explicit relational-gating head before long runs.
- **Persistent multi-day lineage migration (`V4C1 -> V4C2` or future `V4C2 -> V4C3`):** Explicitly out of scope for formative Campaign 02; noted as a future era requirement once meaningful days-long individuals exist.
- **Visual/video organ (TV vs live driveway camera):** Controlled text-derived `EG2` sequences cover identical-visual/different-scope semantics in C02; modality independence is preserved by keeping geometry/scope contracts modality-agnostic.
