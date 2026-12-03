"""Phase 2 World Generators: Unseen-Entity H5, Sustained Streaming H6, and Surgical H7.

Zero LLM calls; independent deterministic physical oracle.
"""

from __future__ import annotations

import hashlib
import json
from typing import Dict, List, Tuple, Optional
import numpy as np

from src.world import (
    ENTITIES,
    SURFACES,
    CONTEXTS,
    RELATIONS,
    NUM_OUTCOMES,
    oracle_outcome,
)


ATTR_DIM = 9  # weight, fragility, agility, buoyancy, stability, friction, elevation, disturbance, role_sign


def make_attr_vector(ei: int, si: int, ci: int, ri: int, mask_surface: bool = False) -> np.ndarray:
    """Fair observable physical attributes (9-dim) for scratch_attr baseline."""
    ent = ENTITIES[ei]
    surf = SURFACES[si]
    ctx = CONTEXTS[ci]
    rel = RELATIONS[ri]
    return np.array([
        ent.weight,
        ent.fragility,
        ent.agility,
        ent.buoyancy,
        0.0 if mask_surface else surf.stability,
        0.0 if mask_surface else surf.friction,
        0.0 if mask_surface else surf.elevation,
        ctx.disturbance,
        float(rel.role_sign),
    ], dtype=np.float32)


def make_id_vector(ei: int, si: int, ci: int, ri: int, mask_surface: bool = False) -> np.ndarray:
    """19-dim one-hot ID vector (E:8, S:6, C:3, R:2)."""
    v = np.zeros(19, dtype=np.float32)
    v[ei] = 1.0
    if not mask_surface:
        v[8 + si] = 1.0
    v[14 + ci] = 1.0
    v[17 + ri] = 1.0
    return v


def build_h5_unseen_splits(seed: int = 101) -> Dict[str, List[dict]]:
    """Build H5 unseen-entity & unseen-surface splits.

    - train: E0..E3 x S0..S3 (paraphrase A)
    - val:   E4..E5 x S0..S3 (paraphrase B)
    - test:  E6..E7 x S0..S5 and E0..E5 x S4..S5 (paraphrase C) -> genuinely unseen entities/surfaces!
    """
    rng = np.random.default_rng(seed)
    e_perm = rng.permutation(len(ENTITIES)).tolist()
    s_perm = rng.permutation(len(SURFACES)).tolist()
    c_perm = rng.permutation(len(CONTEXTS)).tolist()
    r_perm = rng.permutation(len(RELATIONS)).tolist()

    splits: Dict[str, List[dict]] = {"train": [], "val": [], "test": [], "test_unseen_entity": []}
    for ei, ent in enumerate(ENTITIES):
        for si, surf in enumerate(SURFACES):
            if ei <= 3 and si <= 3:
                sname, pfam = "train", "A"
            elif ei in (4, 5) and si <= 3:
                sname, pfam = "val", "B"
            else:
                sname, pfam = "test", "C"

            for ci, ctx in enumerate(CONTEXTS):
                for ri, rel in enumerate(RELATIONS):
                    y = oracle_outcome(ent, surf, ctx, rel, world_mode="natural")
                    desc = (
                        f"Entity: {ent.paraphrases[pfam]}. "
                        f"Surface: {surf.paraphrases[pfam]}. "
                        f"Condition: {ctx.paraphrases[pfam]}. "
                        f"Relation: {rel.paraphrases[pfam]}."
                    )
                    # Factor-shuffled description (preserves factor sharing across splits!)
                    pe, ps, pc, pr = e_perm[ei], s_perm[si], c_perm[ci], r_perm[ri]
                    shuf_desc = (
                        f"Entity: {ENTITIES[pe].paraphrases[pfam]}. "
                        f"Surface: {SURFACES[ps].paraphrases[pfam]}. "
                        f"Condition: {CONTEXTS[pc].paraphrases[pfam]}. "
                        f"Relation: {RELATIONS[pr].paraphrases[pfam]}."
                    )
                    rec = {
                        "split": sname,
                        "paraphrase_family": pfam,
                        "ei": ei, "si": si, "ci": ci, "ri": ri,
                        "entity_id": ent.eid, "surface_id": surf.sid,
                        "context_id": ctx.cid, "relation_id": rel.rid,
                        "description": desc,
                        "shuffled_description": shuf_desc,
                        "id_vec": make_id_vector(e_perm[ei], s_perm[si], c_perm[ci], r_perm[ri]),
                        "attr_vec": make_attr_vector(ei, si, ci, ri),
                        "outcome": y,
                    }
                    splits[sname].append(rec)
                    if sname == "test" and ei in (6, 7):
                        splits["test_unseen_entity"].append(rec)
    return splits


def build_h6_contradiction_trials(
    seed: int = 101,
    n_trials: int = 40,
    contradiction_counts: Tuple[int, ...] = (0, 1, 2, 4, 8),
    distractor_counts: Tuple[int, ...] = (0, 4, 16, 64, 256, 1024),
) -> List[dict]:
    """Build H6 sustained-experience trials for contradiction curve & long-interference sweep.

    Each trial tests a single target (ei, si, ci) whose local rule is FLIPPED
    relative to natural physics:
      - Step 0: pre-evidence prior probe (0 contradictions)
      - Contradiction phase: up to max(contradiction_counts) observations of flipped rule
      - Distractor phase: up to max(distractor_counts) unrelated streaming events
      - Checkpoints at each (c_count, d_count) probe!
    """
    rng = np.random.default_rng(seed + 500)
    trials = []
    max_c = max(contradiction_counts)
    max_d = max(distractor_counts)

    for idx in range(n_trials):
        ei = int(rng.integers(0, len(ENTITIES)))
        si = int(rng.integers(0, len(SURFACES)))
        ci = int(rng.integers(0, len(CONTEXTS)))
        ri = 0
        ent, surf, ctx, rel = ENTITIES[ei], SURFACES[si], CONTEXTS[ci], RELATIONS[ri]
        nat_y = oracle_outcome(ent, surf, ctx, rel, world_mode="natural")
        choices = [o for o in range(NUM_OUTCOMES) if o != nat_y]
        flip_y = int(rng.choice(choices))

        pfam = "C"
        desc_full = (
            f"Entity: {ent.paraphrases[pfam]}. "
            f"Surface: {surf.paraphrases[pfam]}. "
            f"Condition: {ctx.paraphrases[pfam]}. "
            f"Relation: {rel.paraphrases[pfam]}."
        )
        desc_partial = (
            f"Entity: {ent.paraphrases[pfam]}. "
            f"Condition: {ctx.paraphrases[pfam]}. "
            f"Relation: {rel.paraphrases[pfam]}."
        )

        # Contradiction steps
        c_steps = []
        for k in range(max_c):
            c_steps.append({
                "ei": ei, "si": si, "ci": ci, "ri": ri,
                "mask_surface": False,
                "dt": float(rng.uniform(0.5, 1.5)),
                "description": desc_full,
                "outcome": flip_y,
            })

        # Distractor steps (other entities/surfaces with natural outcomes)
        d_steps = []
        for d in range(max_d):
            dei = int(rng.integers(0, len(ENTITIES)))
            if dei == ei:
                dei = (ei + 1) % len(ENTITIES)
            dsi = int(rng.integers(0, len(SURFACES)))
            dci = int(rng.integers(0, len(CONTEXTS)))
            dent, dsurf, dctx = ENTITIES[dei], SURFACES[dsi], CONTEXTS[dci]
            dy = oracle_outcome(dent, dsurf, dctx, rel, world_mode="natural")
            ddesc = (
                f"Entity: {dent.paraphrases[pfam]}. "
                f"Surface: {dsurf.paraphrases[pfam]}. "
                f"Condition: {dctx.paraphrases[pfam]}. "
                f"Relation: {rel.paraphrases[pfam]}."
            )
            d_steps.append({
                "ei": dei, "si": dsi, "ci": dci, "ri": ri,
                "mask_surface": False,
                "dt": float(rng.uniform(0.5, 2.0)),
                "description": ddesc,
                "outcome": dy,
            })

        probe = {
            "ei": ei, "si": si, "ci": ci, "ri": ri,
            "mask_surface": True,
            "dt": 2.0,
            "description": desc_partial,
            "target_outcome": flip_y,
            "natural_outcome": nat_y,
        }
        trials.append({
            "trial_id": idx,
            "natural_outcome": nat_y,
            "flipped_outcome": flip_y,
            "c_steps": c_steps,
            "d_steps": d_steps,
            "probe": probe,
        })
    return trials


def audit_h5_unseen_leakage(splits: Dict[str, List[dict]]) -> List[str]:
    """Verify zero entity overlap between train and test_unseen_entity."""
    violations = []
    tr_e = {r["entity_id"] for r in splits["train"]}
    te_e = {r["entity_id"] for r in splits["test_unseen_entity"]}
    if tr_e & te_e:
        violations.append(f"H5 train/test_unseen_entity overlap: {tr_e & te_e}")
    tr_pf = {r["paraphrase_family"] for r in splits["train"]}
    te_pf = {r["paraphrase_family"] for r in splits["test"]}
    if tr_pf & te_pf:
        violations.append(f"H5 train/test paraphrase overlap: {tr_pf & te_pf}")
    return violations
