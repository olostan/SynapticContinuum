"""Deterministic synthetic world, independent causal oracle, and leakage-audited splits.

No LLM is ever queried for world truth or outcome labels.
Sensor codes are randomized per world/seed so learners cannot rely on English identifiers.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple, Optional
import numpy as np


OUTCOMES = ("stays_stable", "slips_or_falls", "breaks_or_collapses", "moves_safely")
NUM_OUTCOMES = len(OUTCOMES)


@dataclass(frozen=True)
class EntitySpec:
    eid: str
    weight: float       # 0=light, 1=heavy
    fragility: float    # 0=sturdy, 1=fragile
    agility: float      # 0=inert, 1=agile
    buoyancy: float     # 0=sinks/falls, 1=floats/light
    paraphrases: Dict[str, str]  # family -> safe description (NO outcome!)


@dataclass(frozen=True)
class SurfaceSpec:
    sid: str
    stability: float    # 0=unstable/wobbly, 1=solid
    friction: float     # 0=slippery, 1=high-grip
    elevation: float    # 0=ground, 1=high
    paraphrases: Dict[str, str]


@dataclass(frozen=True)
class ContextSpec:
    cid: str
    disturbance: float  # 0=calm, 1=turbulent/tilted
    paraphrases: Dict[str, str]


@dataclass(frozen=True)
class RelationSpec:
    rid: str
    symmetric: bool
    role_sign: int      # +1: actor on surface; -1: reversed (surface on actor)
    paraphrases: Dict[str, str]


# Human-authored canonical entity/surface/context/relation library.
# Paraphrase families: "train" (family A), "val" (family B), "test" (family C).
# Descriptions NEVER mention the outcome or world-specific flip rules.
ENTITIES: List[EntitySpec] = [
    EntitySpec("E0", 0.2, 0.1, 0.9, 0.2, {
        "A": "a small agile creature with quick paws",
        "B": "a nimble little animal that leaps easily",
        "C": "a compact lithe organism capable of swift balance",
    }),
    EntitySpec("E1", 0.8, 0.9, 0.0, 0.0, {
        "A": "a tall thin glass vessel",
        "B": "a delicate crystal container with narrow base",
        "C": "a brittle transparent jar",
    }),
    EntitySpec("E2", 0.3, 0.1, 0.0, 0.4, {
        "A": "a small flat wooden block",
        "B": "a solid timber cube",
        "C": "a compact carved oak piece",
    }),
    EntitySpec("E3", 0.9, 0.1, 0.0, 0.0, {
        "A": "a heavy dense iron weight",
        "B": "a massive metal ingot",
        "C": "a solid cast-steel cylinder",
    }),
    EntitySpec("E4", 0.1, 0.0, 0.0, 0.9, {
        "A": "a light dry feather bundle",
        "B": "a fluffy puff of down",
        "C": "an airy wisp of fiber",
    }),
    EntitySpec("E5", 0.6, 0.8, 0.0, 0.1, {
        "A": "a glazed ceramic bowl",
        "B": "a fired clay dish",
        "C": "a thin porcelain plate",
    }),
    EntitySpec("E6", 0.4, 0.2, 0.8, 0.3, {
        "A": "a medium-sized climbing mammal",
        "B": "an alert four-legged climber",
        "C": "a balanced tree-dwelling creature",
    }),
    EntitySpec("E7", 0.7, 0.3, 0.1, 0.1, {
        "A": "a thick rubber-coated brick",
        "B": "a dense cushioned stone",
        "C": "a heavy resilient block",
    }),
]

SURFACES: List[SurfaceSpec] = [
    SurfaceSpec("S0", 0.95, 0.90, 0.2, {
        "A": "a wide sturdy wooden table",
        "B": "a broad solid oak bench",
        "C": "a level thick timber platform",
    }),
    SurfaceSpec("S1", 0.25, 0.15, 0.9, {
        "A": "a narrow wet glass ledge high up",
        "B": "a slick thin elevated shelf",
        "C": "a damp precipitous crystal rim",
    }),
    SurfaceSpec("S2", 0.30, 0.40, 0.8, {
        "A": "a wobbly high perch",
        "B": "an unsteady elevated bar",
        "C": "a swaying raised beam",
    }),
    SurfaceSpec("S3", 0.90, 0.85, 0.0, {
        "A": "a soft padded floor mat",
        "B": "a thick cushioned ground rug",
        "C": "a wide yielding felt pad",
    }),
    SurfaceSpec("S4", 0.60, 0.10, 0.5, {
        "A": "a smooth oiled metal ramp",
        "B": "a slick inclined steel plate",
        "C": "a polished low-friction slope",
    }),
    SurfaceSpec("S5", 0.80, 0.75, 0.7, {
        "A": "a rough stone balcony",
        "B": "a textured granite terrace",
        "C": "a coarse-grained elevated slab",
    }),
]

CONTEXTS: List[ContextSpec] = [
    ContextSpec("C0", 0.05, {
        "A": "calm still air",
        "B": "quiet undisturbed surroundings",
        "C": "steady motionless conditions",
    }),
    ContextSpec("C1", 0.85, {
        "A": "strong gusting wind and vibration",
        "B": "turbulent shaking gusts",
        "C": "intense rattling drafts",
    }),
    ContextSpec("C2", 0.45, {
        "A": "a gentle tilt and light breeze",
        "B": "a slight incline with mild air movement",
        "C": "moderate slant and soft draft",
    }),
]

RELATIONS: List[RelationSpec] = [
    RelationSpec("R_ON", False, +1, {
        "A": "the first item rests on top of the second",
        "B": "the first is supported above by the second",
        "C": "the first sits upon the second",
    }),
    RelationSpec("R_UNDER", False, -1, {
        "A": "the first item is placed underneath the second",
        "B": "the first supports the second from below",
        "C": "the first lies beneath the second",
    }),
]


def oracle_outcome(
    entity: EntitySpec,
    surface: SurfaceSpec,
    context: ContextSpec,
    relation: RelationSpec,
    world_mode: str = "natural",
    flip_map: Optional[Dict[Tuple[str, str], int]] = None,
    arbitrary_seed: int = 0,
) -> int:
    """Independent deterministic causal oracle.

    Returns integer outcome index in 0..NUM_OUTCOMES-1:
      0: stays_stable
      1: slips_or_falls
      2: breaks_or_collapses
      3: moves_safely
    """
    if world_mode == "arbitrary":
        h = hashlib.sha256(
            f"{arbitrary_seed}:{entity.eid}:{surface.sid}:{context.cid}:{relation.rid}".encode()
        ).digest()
        return int(h[0]) % NUM_OUTCOMES

    if flip_map and (entity.eid, surface.sid) in flip_map:
        return flip_map[(entity.eid, surface.sid)]

    if relation.role_sign == -1:
        # Reversed relation: entity is underneath surface!
        # Heavy/fragile entity underneath a heavy/elevated surface can collapse/break if fragile,
        # otherwise stays stable under load.
        load_stress = (1.0 - entity.fragility) * 0.5 + surface.stability * 0.3
        if entity.fragility > 0.65 and surface.elevation > 0.3:
            return 2  # breaks_or_collapses
        if context.disturbance > 0.7 and entity.weight < 0.3:
            return 1  # slips_or_falls
        return 0 if load_stress >= 0.35 else 1

    # Normal R_ON: entity on top of surface
    slip_risk = (1.0 - surface.friction) * 0.55 + (1.0 - surface.stability) * 0.30 + context.disturbance * 0.45
    # Agility helps recover/move safely instead of falling/breaking
    if slip_risk > 0.52:
        if entity.agility > 0.65:
            return 3  # moves_safely
        if entity.fragility > 0.65 and surface.elevation > 0.4:
            return 2  # breaks_or_collapses
        return 1      # slips_or_falls

    # Low slip risk, check if unstable + heavy
    if surface.stability < 0.35 and entity.weight > 0.75:
        if entity.fragility > 0.65:
            return 2
        return 1
    return 0  # stays_stable


def make_sensor_vector(
    rng: np.random.Generator,
    actor_code: int,
    surface_code: int,
    context_code: int,
    rel_code: int,
    num_actors: int = 8,
    num_surfaces: int = 6,
    num_contexts: int = 3,
    num_rels: int = 2,
    partial_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Create arbitrary coded sensor observation (no English labels, no outcome)."""
    vec = np.zeros(num_actors + num_surfaces + num_contexts + num_rels, dtype=np.float32)
    vec[actor_code] = 1.0
    vec[num_actors + surface_code] = 1.0
    vec[num_actors + num_surfaces + context_code] = 1.0
    vec[num_actors + num_surfaces + num_contexts + rel_code] = 1.0
    if partial_mask is not None:
        vec = vec * partial_mask
    # Add tiny deterministic sensor noise? Keep clean for base, or optional
    return vec


def build_t1_splits(seed: int = 0) -> Dict[str, List[dict]]:
    """Build T1 semantic transfer splits with strict compositional & paraphrase separation.

    Splitting axes:
      - Held-out (entity, surface) pairs never seen in train
      - Held-out paraphrase family: train uses 'A', val uses 'B', test uses 'C'
      - Both natural-rule and arbitrary-rule negative-control worlds
    """
    rng = np.random.default_rng(seed)
    # Permute sensor codes per seed so codes are arbitrary
    actor_perm = rng.permutation(len(ENTITIES)).tolist()
    surf_perm = rng.permutation(len(SURFACES)).tolist()
    ctx_perm = rng.permutation(len(CONTEXTS)).tolist()
    rel_perm = rng.permutation(len(RELATIONS)).tolist()

    # Hold out specific (entity_idx, surface_idx) pairs for val and test
    all_pairs = [(ei, si) for ei in range(len(ENTITIES)) for si in range(len(SURFACES))]
    rng.shuffle(all_pairs)
    n_test = 12
    n_val = 8
    test_pairs = set(all_pairs[:n_test])
    val_pairs = set(all_pairs[n_test:n_test + n_val])
    train_pairs = set(all_pairs[n_test + n_val:])

    splits: Dict[str, List[dict]] = {
        "train": [],
        "val": [],
        "test": [],
        "test_arbitrary": [],
    }

    for ei, ent in enumerate(ENTITIES):
        for si, surf in enumerate(SURFACES):
            pair = (ei, si)
            if pair in train_pairs:
                split_name, pfam = "train", "A"
            elif pair in val_pairs:
                split_name, pfam = "val", "B"
            else:
                split_name, pfam = "test", "C"

            for ci, ctx in enumerate(CONTEXTS):
                for ri, rel in enumerate(RELATIONS):
                    y_nat = oracle_outcome(ent, surf, ctx, rel, world_mode="natural")
                    # Safe description (never includes outcome!)
                    desc = (
                        f"Entity: {ent.paraphrases[pfam]}. "
                        f"Surface: {surf.paraphrases[pfam]}. "
                        f"Condition: {ctx.paraphrases[pfam]}. "
                        f"Relation: {rel.paraphrases[pfam]}."
                    )
                    rec = {
                        "split": split_name,
                        "paraphrase_family": pfam,
                        "entity_id": ent.eid,
                        "surface_id": surf.sid,
                        "context_id": ctx.cid,
                        "relation_id": rel.rid,
                        "actor_code": actor_perm[ei],
                        "surface_code": surf_perm[si],
                        "context_code": ctx_perm[ci],
                        "relation_code": rel_perm[ri],
                        "description": desc,
                        "outcome": y_nat,
                    }
                    splits[split_name].append(rec)
                    if split_name == "test":
                        rec_arb = dict(rec)
                        rec_arb["split"] = "test_arbitrary"
                        rec_arb["outcome"] = oracle_outcome(
                            ent, surf, ctx, rel, world_mode="arbitrary", arbitrary_seed=seed + 999
                        )
                        splits["test_arbitrary"].append(rec_arb)

    return splits


def build_t2_episodes(
    seed: int = 0,
    n_train: int = 120,
    n_val: int = 40,
    n_test: int = 60,
    n_contradict_obs: int = 4,
    n_distractors: int = 4,
) -> Dict[str, List[dict]]:
    """Build T2 counter-prior correction & delayed reactivation episodes.

    Each episode has:
      - Phase 1: `n_contradict_obs` observations in a local world where selected
        (entity, surface) pairs have FLIPPED outcomes contradicting natural priors.
      - Phase 2: `n_distractors` unrelated events + elapsed time `dt` (matched across baselines).
      - Phase 3: Partial-cue probe `probe_partial` (surface masked out or partial cue)
        testing whether the revised belief is retrieved and applied.
    Also builds `paired_h3` episodes with identical Phase 3 observation & timing,
    but opposite Phase 1 outcomes, for causal state interventions I0-I5.
    """
    rng = np.random.default_rng(seed + 100)
    splits: Dict[str, List[dict]] = {"train": [], "val": [], "test": [], "paired_h3": []}

    # Disjoint entity/surface subsets for train vs val vs test flip assignments
    all_pairs = [(ei, si) for ei in range(len(ENTITIES)) for si in range(len(SURFACES))]
    rng.shuffle(all_pairs)
    train_pool = all_pairs[:24]
    val_pool = all_pairs[24:34]
    test_pool = all_pairs[34:]

    def gen_episode(ep_idx: int, pool: List[Tuple[int, int]], pfam: str, force_flip: Optional[int] = None) -> dict:
        ei, si = pool[ep_idx % len(pool)]
        ent, surf = ENTITIES[ei], SURFACES[si]
        ci = int(rng.integers(0, len(CONTEXTS)))
        ri = 0  # R_ON
        ctx, rel = CONTEXTS[ci], RELATIONS[ri]
        natural_y = oracle_outcome(ent, surf, ctx, rel, world_mode="natural")
        if force_flip is not None:
            flipped_y = force_flip
        else:
            choices = [o for o in range(NUM_OUTCOMES) if o != natural_y]
            flipped_y = int(rng.choice(choices))

        actor_perm = rng.permutation(len(ENTITIES)).tolist()
        surf_perm = rng.permutation(len(SURFACES)).tolist()
        ctx_perm = rng.permutation(len(CONTEXTS)).tolist()
        rel_perm = rng.permutation(len(RELATIONS)).tolist()

        desc_target = (
            f"Entity: {ent.paraphrases[pfam]}. "
            f"Surface: {surf.paraphrases[pfam]}. "
            f"Condition: {ctx.paraphrases[pfam]}. "
            f"Relation: {rel.paraphrases[pfam]}."
        )
        # Partial cue description omits surface details!
        desc_partial = (
            f"Entity: {ent.paraphrases[pfam]}. "
            f"Condition: {ctx.paraphrases[pfam]}. "
            f"Relation: {rel.paraphrases[pfam]}."
        )

        # Phase 1: observations of the flipped rule
        phase1 = []
        t = 0.0
        for k in range(n_contradict_obs):
            dt = float(rng.uniform(0.5, 1.5))
            t += dt
            phase1.append({
                "type": "observe_transition",
                "t": t,
                "dt": dt,
                "actor_code": actor_perm[ei],
                "surface_code": surf_perm[si],
                "context_code": ctx_perm[ci],
                "relation_code": rel_perm[ri],
                "description": desc_target,
                "outcome": flipped_y,
                "natural_outcome": natural_y,
            })

        # Phase 2: distractors
        phase2 = []
        for d in range(n_distractors):
            dt = float(rng.uniform(1.0, 3.0))
            t += dt
            dei, dsi = pool[(ep_idx + d + 1) % len(pool)]
            if (dei, dsi) == (ei, si):
                dei = (ei + 1) % len(ENTITIES)
            dent, dsurf = ENTITIES[dei], SURFACES[dsi]
            dci = int(rng.integers(0, len(CONTEXTS)))
            dctx = CONTEXTS[dci]
            dy = oracle_outcome(dent, dsurf, dctx, rel, world_mode="natural")
            ddesc = (
                f"Entity: {dent.paraphrases[pfam]}. "
                f"Surface: {dsurf.paraphrases[pfam]}. "
                f"Condition: {dctx.paraphrases[pfam]}. "
                f"Relation: {rel.paraphrases[pfam]}."
            )
            phase2.append({
                "type": "distractor",
                "t": t,
                "dt": dt,
                "actor_code": actor_perm[dei],
                "surface_code": surf_perm[dsi],
                "context_code": ctx_perm[dci],
                "relation_code": rel_perm[ri],
                "description": ddesc,
                "outcome": dy,
            })

        # Phase 3: partial-cue probe (surface_code = -1 / masked!)
        dt_probe = float(rng.uniform(2.0, 5.0))
        t += dt_probe
        probe = {
            "type": "probe_partial",
            "t": t,
            "dt": dt_probe,
            "actor_code": actor_perm[ei],
            "surface_code": -1,  # partial cue: surface omitted!
            "context_code": ctx_perm[ci],
            "relation_code": rel_perm[ri],
            "description": desc_partial,
            "target_outcome": flipped_y,
            "natural_outcome": natural_y,
        }

        return {
            "episode_id": f"{pfam}_{ep_idx}",
            "entity_id": ent.eid,
            "surface_id": surf.sid,
            "context_id": ctx.cid,
            "paraphrase_family": pfam,
            "natural_outcome": natural_y,
            "flipped_outcome": flipped_y,
            "phase1": phase1,
            "phase2": phase2,
            "probe": probe,
        }

    for i in range(n_train):
        splits["train"].append(gen_episode(i, train_pool, "A"))
    for i in range(n_val):
        splits["val"].append(gen_episode(i, val_pool, "B"))
    for i in range(n_test):
        splits["test"].append(gen_episode(i, test_pool, "C"))

    # Paired H3 episodes: identical Phase 3 probe & timing, different Phase 1 experience
    for i in range(min(30, n_test)):
        ep_a = gen_episode(i, test_pool, "C", force_flip=0)
        ep_b = json.loads(json.dumps(ep_a))
        ep_b["episode_id"] = f"C_{i}_paired"
        alt_y = 1 if ep_a["natural_outcome"] != 1 else 2
        ep_b["flipped_outcome"] = alt_y
        for step in ep_b["phase1"]:
            step["outcome"] = alt_y
        ep_b["probe"]["target_outcome"] = alt_y
        splits["paired_h3"].append({"ep_a": ep_a, "ep_b": ep_b})

    return splits


def compute_split_hashes(t1_splits: Dict[str, List[dict]], t2_splits: Dict[str, List[dict]]) -> Dict[str, str]:
    """Compute deterministic SHA-256 hashes of split compositions for auditability."""
    hashes = {}
    for k, recs in t1_splits.items():
        canon = json.dumps(
            [(r["entity_id"], r["surface_id"], r["context_id"], r["relation_id"], r["paraphrase_family"], r["outcome"]) for r in recs],
            sort_keys=True,
        )
        hashes[f"t1_{k}"] = hashlib.sha256(canon.encode()).hexdigest()[:16]
    for k, eps in t2_splits.items():
        if k == "paired_h3":
            canon = json.dumps(
                [(p["ep_a"]["entity_id"], p["ep_a"]["surface_id"], p["ep_a"]["flipped_outcome"], p["ep_b"]["flipped_outcome"]) for p in eps],
                sort_keys=True,
            )
        else:
            canon = json.dumps(
                [(e["entity_id"], e["surface_id"], e["paraphrase_family"], e["flipped_outcome"]) for e in eps],
                sort_keys=True,
            )
        hashes[f"t2_{k}"] = hashlib.sha256(canon.encode()).hexdigest()[:16]
    return hashes


def audit_no_leakage(t1_splits: Dict[str, List[dict]], t2_splits: Dict[str, List[dict]]) -> List[str]:
    """Verify zero compositional/paraphrase overlap and zero outcome leakage in descriptions.

    Returns list of violation strings (empty = clean).
    """
    violations: List[str] = []

    # 1. T1 compositional & paraphrase separation
    train_pairs = {(r["entity_id"], r["surface_id"]) for r in t1_splits["train"]}
    val_pairs = {(r["entity_id"], r["surface_id"]) for r in t1_splits["val"]}
    test_pairs = {(r["entity_id"], r["surface_id"]) for r in t1_splits["test"]}
    if train_pairs & val_pairs:
        violations.append(f"T1 train/val pair overlap: {train_pairs & val_pairs}")
    if train_pairs & test_pairs:
        violations.append(f"T1 train/test pair overlap: {train_pairs & test_pairs}")
    if val_pairs & test_pairs:
        violations.append(f"T1 val/test pair overlap: {val_pairs & test_pairs}")

    train_pf = {r["paraphrase_family"] for r in t1_splits["train"]}
    test_pf = {r["paraphrase_family"] for r in t1_splits["test"]}
    if train_pf & test_pf:
        violations.append(f"T1 train/test paraphrase family overlap: {train_pf & test_pf}")

    # 2. T2 pair separation
    t2_train_pairs = {(e["entity_id"], e["surface_id"]) for e in t2_splits["train"]}
    t2_test_pairs = {(e["entity_id"], e["surface_id"]) for e in t2_splits["test"]}
    if t2_train_pairs & t2_test_pairs:
        violations.append(f"T2 train/test pair overlap: {t2_train_pairs & t2_test_pairs}")

    # 3. Outcome/oracle string leakage check in descriptions
    forbidden_tokens = list(OUTCOMES) + ["outcome", "flipped", "oracle", "target_outcome", "ground_truth"]
    for sname, recs in t1_splits.items():
        for r in recs:
            dl = r["description"].lower()
            for tok in forbidden_tokens:
                if tok in dl:
                    violations.append(f"T1 {sname} description leaks '{tok}': {r['description']}")

    for sname, eps in t2_splits.items():
        if sname == "paired_h3":
            continue
        for e in eps:
            for step in e["phase1"] + e["phase2"] + [e["probe"]]:
                dl = step["description"].lower()
                for tok in forbidden_tokens:
                    if tok in dl:
                        violations.append(f"T2 {sname} description leaks '{tok}': {step['description']}")

    return violations
