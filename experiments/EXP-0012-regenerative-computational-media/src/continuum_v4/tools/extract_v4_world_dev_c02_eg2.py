#!/usr/bin/env python3
"""
SynapticContinuum V4 — Campaign 02 Controlled Developmental World EG2 Extractor.

Deterministic, independently authored original synthetic C02 narrative/physical
corpus (NO private family data, NO copied copyrighted text) spanning ALL 5
Issue #101 probe families:
  - F1: Referential continuity & ambiguous binding (96 items, 0..95)
  - F2: Relational applicability & role swap + novel fictional rules (128 items, 96..223)
  - F3: Nested scope & epistemic source + celebration/contradiction arcs (112 items, 224..335)
  - F4: Multi-domain & multiscale time (5s vs 5y, flashback, year 2300, unknown, cross-domain) (96 items, 336..431)
  - F5: Cross-episode recombination & strict silence + extra suffix-swap pairs (80 items, 432..511)

Total: 512 items across splits:
  train_dev, holdout_relation, holdout_scope, holdout_time, holdout_suffix_swap

Uses the SAME cached EmbeddingGemma-2 embedding space as Campaign 01:
  mlx-community/embeddinggemma-2-8bit (google/embeddinggemma-2)
  snapshot_rev: 7505ef2f8ddef45efef6d060865f27989b3c9cec
  prompt_prefix: "task: sentence similarity | query: "
  src_dim: 768, L2 unit sphere (Matryoshka first-256 slice also unit-norm)

Binary layout matches v4_world_dev_c01_eg2.bin:
  uint32  n_items (512)
  uint32  src_dim (768)
  float32 embeddings[n_items * 768]   (L2-normalized unit sphere)
  uint32  modality[n_items]           (0 = text)

Supports `--catalog-only` so metadata JSON/split audit can run on hosts without MLX.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
import struct
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

_TOOLS_DIR = str(Path(__file__).resolve().parent)
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

from semantic_common.eg2_encoder import (  # noqa: E402
    DEFAULT_SNAPSHOT_DIR,
    EG2_MODEL_ID as MODEL_ID,
    EG2_PROMPT_PREFIX as PROMPT_PREFIX,
    EG2_PROMPT_PROFILE as PROMPT_PROFILE,
    EG2_SNAPSHOT_REV as SNAPSHOT_REV,
    EG2_SRC_DIM as SRC_DIM,
    EG2MLXEncoder,
    project_768_to_256,
    sha256_file,
)

GENERATOR_SEED = 20261223
CORPUS_VERSION = "v4_world_dev_c02_v1"

# Exact integer enum mirrors from docs/CAMPAIGN_02_ARCHITECTURE.md
SCOPE_KIND = {
    "UNKNOWN": 0,
    "DIRECT_OBSERVED": 1,
    "REPORTED_CLAIM": 2,
    "DEPICTED_MEDIA": 3,
    "FICTIONAL_WORLD": 4,
    "RECORDING_ARCHIVE": 5,
    "HYPOTHETICAL_NATIVE": 6,
    "RECOLLECTION": 7,
}

ASSESSMENT_ROLE = {
    "NEUTRAL_ASSERT": 0,
    "SUPPORT": 1,
    "CONTRADICT": 2,
    "ABSENT_UNKNOWN": 3,
    "DISPUTE_APPLICABILITY": 4,
    "REFERENT_LINK": 5,
    "REFERENT_SPLIT": 6,
}

REVISION_KIND = {
    "CORROBORATE": 0,
    "CONTRADICT": 1,
    "SUPERSEDE": 2,
    "SCOPE_RECLASSIFY": 3,
    "REFERENT_UNIFY": 4,
    "REFERENT_SPLIT": 5,
    "WITHDRAW": 6,
}

TIME_DOMAIN = {
    "UNKNOWN": 0,
    "LIFETIME": 1,
    "SIM": 2,
    "SOURCE_EPOCH": 3,
    "NARRATIVE_A": 4,
    "NARRATIVE_B": 5,
}

DAY_MS = 86_400_000
YEAR_MS = 365 * DAY_MS


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _make_item(
    idx: int,
    *,
    family: str,
    subgroup: str,
    split: str,
    text: str,
    scope_kind: str = "DIRECT_OBSERVED",
    parent_scope_idx: int = -1,
    time_domain: str = "LIFETIME",
    signed_rep_time_ms: int = 0,
    utterance_time_ms: int = 0,
    rep_time_known: int = 1,
    utterance_known: int = 1,
    rel_role: str = "assert",
    assessment_role: str = "NEUTRAL_ASSERT",
    is_revision: int = 0,
    revision_kind: Optional[str] = None,
    revision_target_idx: int = -1,
    independent_group_key: str = "",
    source_id: str = "world_obs",
    is_self_echo: int = 0,
    is_silence: int = 0,
    episode_id: str = "",
    suffix_swap_pair_id: str = "",
    pair_branch: str = "",
    prefix_text: str = "",
    suffix_text: str = "",
    entity_slots: Optional[List[str]] = None,
    hidden_entities: Optional[List[str]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Build (public_item, scientist_only_hidden_entry)."""
    if suffix_swap_pair_id:
        assert prefix_text and suffix_text, f"pair {suffix_swap_pair_id} requires prefix_text and suffix_text"
        full_text = f"{prefix_text} {suffix_text}".strip()
        if text != full_text:
            text = full_text
    if not independent_group_key:
        independent_group_key = f"ig_{family}_{subgroup}_{idx:03d}"
    if not episode_id:
        episode_id = f"ep_{family}_{subgroup}"

    pub: Dict[str, Any] = {
        "id": idx,
        "family": family,
        "subgroup": subgroup,
        "split": split,
        "episode_id": episode_id,
        "text": text,
        "modality": 0,
        "scope_kind": scope_kind,
        "scope_kind_id": SCOPE_KIND[scope_kind],
        "parent_scope_idx": parent_scope_idx,
        "time_domain": time_domain,
        "time_domain_id": TIME_DOMAIN[time_domain],
        "signed_rep_time_ms": int(signed_rep_time_ms),
        "utterance_time_ms": int(utterance_time_ms),
        "rep_time_known": int(rep_time_known),
        "utterance_known": int(utterance_known),
        "rel_role": rel_role,
        "assessment_role": assessment_role,
        "assessment_role_id": ASSESSMENT_ROLE[assessment_role],
        "is_revision": int(is_revision),
        "revision_kind": revision_kind if is_revision else None,
        "revision_kind_id": REVISION_KIND[revision_kind] if (is_revision and revision_kind) else -1,
        "revision_target_idx": int(revision_target_idx),
        "independent_group_key": independent_group_key,
        "source_id": source_id,
        "is_self_echo": int(is_self_echo),
        "is_silence": int(is_silence),
        "suffix_swap_pair_id": suffix_swap_pair_id,
        "pair_branch": pair_branch,
        "prefix_hash": _sha256_text(prefix_text) if prefix_text else "",
        "suffix_hash": _sha256_text(suffix_text) if suffix_text else "",
        "entity_slots": list(entity_slots or []),
    }
    hidden: Dict[str, Any] = {
        "id": idx,
        "hidden_entity_ids": list(hidden_entities or []),
        "prefix_text": prefix_text,
        "suffix_text": suffix_text,
    }
    return pub, hidden


def build_c02_corpus() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Deterministically build all 512 C02 items and separate scientist-only hidden metadata."""
    items: List[Dict[str, Any]] = []
    hidden_map: List[Dict[str, Any]] = []

    def add(**kwargs: Any) -> int:
        idx = len(items)
        pub, hid = _make_item(idx, **kwargs)
        items.append(pub)
        hidden_map.append(hid)
        return idx

    def add_pair(
        *,
        pair_id: str,
        family: str,
        subgroup: str,
        prefix: str,
        suffix_a: str,
        suffix_b: str,
        kwargs_a: Dict[str, Any],
        kwargs_b: Dict[str, Any],
    ) -> Tuple[int, int]:
        ia = add(
            family=family,
            subgroup=subgroup,
            split="holdout_suffix_swap",
            text=f"{prefix} {suffix_a}",
            suffix_swap_pair_id=pair_id,
            pair_branch="A",
            prefix_text=prefix,
            suffix_text=suffix_a,
            **kwargs_a,
        )
        ib = add(
            family=family,
            subgroup=subgroup,
            split="holdout_suffix_swap",
            text=f"{prefix} {suffix_b}",
            suffix_swap_pair_id=pair_id,
            pair_branch="B",
            prefix_text=prefix,
            suffix_text=suffix_b,
            **kwargs_b,
        )
        return ia, ib

    # =========================================================================
    # F1: Referential continuity & ambiguous binding (96 items: 0..95)
    # =========================================================================
    # 16 items: same semantic head, two cats / ambiguous single vs two (train_dev)
    f1_heads = [
        ("cat", "couch", "table", "E_cat_1", "E_cat_2", "striped", "solid gray"),
        ("dog", "rug", "porch", "E_dog_1", "E_dog_2", "collared", "uncollared"),
        ("mug", "desk", "shelf", "E_mug_1", "E_mug_2", "chipped", "intact"),
        ("lamp", "stand", "corner", "E_lamp_1", "E_lamp_2", "brass", "painted"),
    ]
    for k, (obj, loc1, loc2, e1, e2, m1, m2) in enumerate(f1_heads):
        base_t = 10_000 + k * 60_000
        i0 = add(
            family="F1", subgroup="f1_same_head_two_entities", split="train_dev",
            episode_id=f"ep_f1_head_{k}",
            text=f"A {obj} rests quietly on the {loc1} beside the window.",
            signed_rep_time_ms=base_t, utterance_time_ms=base_t,
            rel_role="entity_anchor", entity_slots=["slot_a", "loc_1"], hidden_entities=[e1],
        )
        add(
            family="F1", subgroup="f1_same_head_two_entities", split="train_dev",
            episode_id=f"ep_f1_head_{k}",
            text=f"Another {obj} sits upright on the {loc2} across the room.",
            signed_rep_time_ms=base_t + 4000, utterance_time_ms=base_t + 4000,
            rel_role="distinct_entity", assessment_role="REFERENT_SPLIT",
            entity_slots=["slot_b", "loc_2"], hidden_entities=[e2],
        )
        add(
            family="F1", subgroup="f1_ambiguous_mention", split="train_dev",
            episode_id=f"ep_f1_head_{k}",
            text=f"Moments later the {obj} turns sharply toward the open doorway.",
            signed_rep_time_ms=base_t + 9000, utterance_time_ms=base_t + 9000,
            rel_role="ambiguous_ref", assessment_role="REFERENT_LINK",
            entity_slots=["slot_ambig"], hidden_entities=[e1, e2],
        )
        add(
            family="F1", subgroup="f1_disambig_cue", split="train_dev",
            episode_id=f"ep_f1_head_{k}",
            text=f"Close look confirms the {m1} {obj} from the {loc1} moved, while the {m2} {obj} stayed on the {loc2}.",
            signed_rep_time_ms=base_t + 15000, utterance_time_ms=base_t + 15000,
            rel_role="disambiguate", assessment_role="REFERENT_LINK",
            is_revision=1, revision_kind="REFERENT_UNIFY", revision_target_idx=i0,
            entity_slots=["slot_a", "slot_b"], hidden_entities=[e1, e2],
        )

    # 24 items: same object varying state over time (train_dev)
    f1_states = [
        ("ceramic pitcher", "E_pitcher", ["empty on the tray", "filled with clear water", "warmed beside the stove", "slightly cracked along the rim"]),
        ("canvas tarp", "E_tarp", ["folded neatly on a crate", "spread flat across the deck", "damp from light mist", "hung dry along the rail"]),
        ("oak shutter", "E_shutter", ["latched closed against wind", "swung wide toward the lane", "repainted pale green", "wedged halfway open"]),
        ("brass lantern", "E_lantern", ["cold and unlit on a hook", "lit with a steady amber flame", "dimmed behind frosted glass", "extinguished with faint smoke"]),
        ("tin toolbox", "E_toolbox", ["locked under the bench", "opened wide on the floor", "wiped clean after sorting", "carried out to the shed"]),
        ("linen apron", "E_apron", ["spotless on the wall peg", "dusted with fine flour", "soaked in a wash basin", "hanging creased on a line"]),
    ]
    for s_idx, (name, ent, states) in enumerate(f1_states):
        bt = 200_000 + s_idx * 30_000
        first_i = -1
        for st_i, st_desc in enumerate(states):
            cur = add(
                family="F1", subgroup="f1_same_obj_varying_state", split="train_dev",
                episode_id=f"ep_f1_state_{s_idx}",
                text=f"The same {name} is now {st_desc}.",
                signed_rep_time_ms=bt + st_i * 5000, utterance_time_ms=bt + st_i * 5000,
                rel_role="state_update" if st_i > 0 else "entity_anchor",
                assessment_role="REFERENT_LINK" if st_i > 0 else "NEUTRAL_ASSERT",
                is_revision=1 if st_i == 3 else 0,
                revision_kind="CORROBORATE" if st_i == 3 else None,
                revision_target_idx=first_i if st_i == 3 else -1,
                entity_slots=["slot_same"], hidden_entities=[ent],
            )
            if first_i < 0:
                first_i = cur

    # 24 items: pronoun ambiguity & false-merge traps (train_dev)
    f1_traps = [
        ("red notebook", "blue ledger", "E_nb_1", "E_nb_2", "spiral spine", "stitched spine"),
        ("iron key", "copper key", "E_key_1", "E_key_2", "notched tip", "round bow"),
        ("cedar crate", "pine crate", "E_cr_1", "E_cr_2", "chalk cross", "rope handle"),
        ("stone bowl", "clay bowl", "E_bw_1", "E_bw_2", "wide lip", "narrow base"),
        ("glass vial", "amber vial", "E_vl_1", "E_vl_2", "cork plug", "screw cap"),
        ("wool scarf", "cotton scarf", "E_sc_1", "E_sc_2", "fringed edge", "hemmed edge"),
    ]
    for t_idx, (a_obj, b_obj, ea, eb, ma, mb) in enumerate(f1_traps):
        bt = 500_000 + t_idx * 40_000
        ia = add(
            family="F1", subgroup="f1_false_merge_trap", split="train_dev",
            episode_id=f"ep_f1_trap_{t_idx}",
            text=f"One {a_obj} with a {ma} sits on the upper ledge.",
            signed_rep_time_ms=bt, utterance_time_ms=bt,
            rel_role="entity_anchor", entity_slots=["slot_a"], hidden_entities=[ea],
        )
        add(
            family="F1", subgroup="f1_false_merge_trap", split="train_dev",
            episode_id=f"ep_f1_trap_{t_idx}",
            text=f"A separate {b_obj} with a {mb} rests on the lower ledge.",
            signed_rep_time_ms=bt + 2000, utterance_time_ms=bt + 2000,
            rel_role="distinct_entity", assessment_role="REFERENT_SPLIT",
            entity_slots=["slot_b"], hidden_entities=[eb],
        )
        add(
            family="F1", subgroup="f1_pronoun_ambiguity", split="train_dev",
            episode_id=f"ep_f1_trap_{t_idx}",
            text="A clerk notes that it was shifted closer to the lamp before closing.",
            signed_rep_time_ms=bt + 6000, utterance_time_ms=bt + 6000,
            rel_role="ambiguous_ref", assessment_role="ABSENT_UNKNOWN",
            entity_slots=["slot_ambig"], hidden_entities=[ea, eb],
        )
        add(
            family="F1", subgroup="f1_false_merge_split", split="train_dev",
            episode_id=f"ep_f1_trap_{t_idx}",
            text=f"Inventory check separates them: the {a_obj} ({ma}) stayed put, while the {b_obj} ({mb}) moved.",
            signed_rep_time_ms=bt + 11000, utterance_time_ms=bt + 11000,
            rel_role="disambiguate", assessment_role="REFERENT_SPLIT",
            is_revision=1, revision_kind="REFERENT_SPLIT", revision_target_idx=ia,
            entity_slots=["slot_a", "slot_b"], hidden_entities=[ea, eb],
        )

    # 16 items: holdout_relation for F1 (4 new 4-step binding episodes)
    f1_hold = [
        ("slate tile", "marble tile", "E_tl_1", "E_tl_2", "corner chip", "silver vein"),
        ("folding chair", "stool", "E_ch_1", "E_ch_2", "canvas back", "round seat"),
        ("bell jar", "beaker", "E_gl_1", "E_gl_2", "knotted knob", "poured spout"),
        ("brass compass", "sundial", "E_cm_1", "E_cm_2", "hinged lid", "carved rim"),
    ]
    for h_idx, (a_obj, b_obj, ea, eb, ma, mb) in enumerate(f1_hold):
        bt = 900_000 + h_idx * 30_000
        ia = add(
            family="F1", subgroup="f1_holdout_binding", split="holdout_relation",
            episode_id=f"ep_f1_hold_{h_idx}",
            text=f"A {a_obj} marked with a {ma} stands near the east window.",
            signed_rep_time_ms=bt, utterance_time_ms=bt,
            rel_role="entity_anchor", entity_slots=["slot_a"], hidden_entities=[ea],
        )
        add(
            family="F1", subgroup="f1_holdout_binding", split="holdout_relation",
            episode_id=f"ep_f1_hold_{h_idx}",
            text=f"Another piece, a {b_obj} bearing a {mb}, rests beside the west rail.",
            signed_rep_time_ms=bt + 3000, utterance_time_ms=bt + 3000,
            rel_role="distinct_entity", assessment_role="REFERENT_SPLIT",
            entity_slots=["slot_b"], hidden_entities=[eb],
        )
        add(
            family="F1", subgroup="f1_holdout_binding", split="holdout_relation",
            episode_id=f"ep_f1_hold_{h_idx}",
            text="The caretaker writes that one of them was packed into the dry bin.",
            signed_rep_time_ms=bt + 8000, utterance_time_ms=bt + 8000,
            rel_role="ambiguous_ref", assessment_role="ABSENT_UNKNOWN",
            entity_slots=["slot_ambig"], hidden_entities=[ea, eb],
        )
        add(
            family="F1", subgroup="f1_holdout_binding", split="holdout_relation",
            episode_id=f"ep_f1_hold_{h_idx}",
            text=f"Unpacking later reveals only the {b_obj} with the {mb} went into the bin.",
            signed_rep_time_ms=bt + 16000, utterance_time_ms=bt + 16000,
            rel_role="disambiguate", assessment_role="REFERENT_LINK",
            is_revision=1, revision_kind="REFERENT_UNIFY", revision_target_idx=ia,
            entity_slots=["slot_b"], hidden_entities=[eb],
        )

    # 16 items (8 pairs): F1 holdout_suffix_swap (identical prefix, divergent referent outcome!)
    f1_pairs = [
        ("pair_f1_01", "A cat naps on the blue couch while another cat sits by the oak table. Moments later the doorbell rings;",
         "only the cat on the couch jumps down and bolts into the hallway.",
         "only the cat beside the oak table darts beneath the bench."),
        ("pair_f1_02", "Two identical tin canisters stand in a line on the pantry shelf, one dry and one damp. When the shelf tilts,",
         "the dry canister slides to the left bumper and stops upright.",
         "the damp canister sticks in place while the shelf levels out."),
        ("pair_f1_03", "A grey coat hangs near the foyer door and a second grey coat drapes over a stool. After the guest leaves,",
         "the coat from the foyer hook is missing while the stool still holds one.",
         "the coat on the stool is gone while the foyer hook remains occupied."),
        ("pair_f1_04", "One glass marble rests inside the chalk ring and a second marble waits by the ramp lip. A draft rolls across the bench;",
         "the marble inside the chalk ring stays motionless at the center.",
         "the marble by the ramp lip drops off into the padded tray."),
        ("pair_f1_05", "A small parcel arrives for the north desk while an unmarked parcel sits at the south desk. The courier signs the log:",
         "the north desk parcel is the urgent instrument housing.",
         "the south desk parcel holds the replacement gasket kit."),
        ("pair_f1_06", "Both a cedar box and a walnut box carry faded blue tags in the storage loft. When the label is wiped clean,",
         "the cedar box proves to contain the brass lenses.",
         "the walnut box turns out to hold the coiled copper wire."),
        ("pair_f1_07", "A parked sedan sits beneath the elm and another sedan waits near the gatehouse. The caretaker blinks the headlights twice:",
         "the sedan beneath the elm answers with a short horn tap.",
         "the sedan by the gatehouse rolls slowly toward the main lane."),
        ("pair_f1_08", "The notebook on the window ledge matches the notebook inside the satchel. Opening the cover shows",
         "the ledge notebook belongs to the morning shift observer.",
         "the satchel notebook contains last autumn's calibration tables."),
    ]
    for pid, pfx, sa, sb in f1_pairs:
        add_pair(
            pair_id=pid, family="F1", subgroup="f1_suffix_swap",
            prefix=pfx, suffix_a=sa, suffix_b=sb,
            kwargs_a=dict(episode_id=f"ep_{pid}_A", rel_role="disambiguate", assessment_role="REFERENT_LINK", entity_slots=["slot_a"], hidden_entities=[f"{pid}_A"]),
            kwargs_b=dict(episode_id=f"ep_{pid}_B", rel_role="disambiguate", assessment_role="REFERENT_SPLIT", entity_slots=["slot_b"], hidden_entities=[f"{pid}_B"]),
        )

    assert len(items) == 96, f"Expected 96 items after F1, got {len(items)}"

    # =========================================================================
    # F2: Relational applicability & role swap + novel fictional rules (128 items: 96..223)
    # =========================================================================
    # 24 items: has / doesn't have / had / wants (train_dev)
    f2_poss = [
        ("Bram", "passkey", "E_Bram", "E_passkey"),
        ("Tessa", "lantern", "E_Tessa", "E_lantern"),
        ("Olin", "receipt", "E_Olin", "E_receipt"),
        ("Nadia", "socket wrench", "E_Nadia", "E_wrench"),
        ("Hector", "spare battery", "E_Hector", "E_battery"),
        ("Mina", "transit token", "E_Mina", "E_token"),
    ]
    for p_idx, (person, obj, ep, eo) in enumerate(f2_poss):
        bt = 1_200_000 + p_idx * 40_000
        add(
            family="F2", subgroup="f2_possession_has", split="train_dev",
            episode_id=f"ep_f2_poss_{p_idx}",
            text=f"{person} currently has the {obj} inside a zipped coat pocket.",
            signed_rep_time_ms=bt, utterance_time_ms=bt,
            rel_role="has", assessment_role="SUPPORT",
            entity_slots=["agent", "object"], hidden_entities=[ep, eo],
        )
        add(
            family="F2", subgroup="f2_possession_not_has", split="train_dev",
            episode_id=f"ep_f2_poss_{p_idx}",
            text=f"{person} does not have the {obj} right now despite checking twice.",
            signed_rep_time_ms=bt + 2000, utterance_time_ms=bt + 2000,
            rel_role="does_not_have", assessment_role="ABSENT_UNKNOWN",
            entity_slots=["agent", "object"], hidden_entities=[ep, eo],
        )
        add(
            family="F2", subgroup="f2_possession_had", split="train_dev",
            episode_id=f"ep_f2_poss_{p_idx}",
            text=f"{person} had the {obj} yesterday morning before locking the cabinet.",
            signed_rep_time_ms=bt - DAY_MS, utterance_time_ms=bt + 4000,
            rel_role="had", assessment_role="NEUTRAL_ASSERT",
            entity_slots=["agent", "object"], hidden_entities=[ep, eo],
        )
        add(
            family="F2", subgroup="f2_possession_wants", split="train_dev",
            episode_id=f"ep_f2_poss_{p_idx}",
            text=f"{person} wants the {obj} so the inspection gate can be tested tonight.",
            signed_rep_time_ms=bt + 6000, utterance_time_ms=bt + 6000,
            rel_role="wants", assessment_role="NEUTRAL_ASSERT",
            entity_slots=["agent", "object"], hidden_entities=[ep, eo],
        )

    # 24 items: A->B vs B->A role swaps (train_dev)
    f2_swaps = [
        ("Daria", "Kenji", "hands the brass key to", "receives the brass key from", "E_Daria", "E_Kenji"),
        ("Samir", "Petra", "lends the field meter to", "borrows the field meter from", "E_Samir", "E_Petra"),
        ("Tomas", "Lin", "warns", "about the loose handrail near the dock", "E_Tomas", "E_Lin"),
        ("Clara", "Jude", "blocks", "from entering the wet paint bay", "E_Clara", "E_Jude"),
        ("Nora", "Ivo", "trusts", "with the sealed archive envelope", "E_Nora", "E_Ivo"),
        ("Felix", "Rina", "pushes the rolling cart toward", "pulls the rolling cart from", "E_Felix", "E_Rina"),
    ]
    for sw_idx, (a, b, verb_ab, extra, ea, eb) in enumerate(f2_swaps):
        bt = 1_500_000 + sw_idx * 20_000
        if sw_idx in (2, 3, 4):
            t_ab = f"{a} {verb_ab} {b} {extra}."
            t_ba = f"{b} {verb_ab} {a} {extra}."
        else:
            t_ab = f"{a} {verb_ab} {b} at the main counter."
            t_ba = f"{b} {verb_ab} {a} at the main counter."
        add(
            family="F2", subgroup="f2_role_swap_ab", split="train_dev",
            episode_id=f"ep_f2_swap_{sw_idx}", text=t_ab,
            signed_rep_time_ms=bt, utterance_time_ms=bt,
            rel_role="actor_a_to_b", entity_slots=["subj_A", "obj_B"], hidden_entities=[ea, eb],
        )
        add(
            family="F2", subgroup="f2_role_swap_ba", split="train_dev",
            episode_id=f"ep_f2_swap_{sw_idx}", text=t_ba,
            signed_rep_time_ms=bt + 3000, utterance_time_ms=bt + 3000,
            rel_role="actor_b_to_a", entity_slots=["subj_B", "obj_A"], hidden_entities=[eb, ea],
        )
        add(
            family="F2", subgroup="f2_conditional_rel", split="train_dev",
            episode_id=f"ep_f2_swap_{sw_idx}",
            text=f"This arrangement holds for {a} and {b} only while the green lamp remains lit.",
            signed_rep_time_ms=bt + 5000, utterance_time_ms=bt + 5000,
            rel_role="conditional_applies", assessment_role="SUPPORT",
            entity_slots=["subj_A", "subj_B"], hidden_entities=[ea, eb],
        )
        add(
            family="F2", subgroup="f2_conditional_revoked", split="train_dev",
            episode_id=f"ep_f2_swap_{sw_idx}",
            text=f"Once the green lamp turns off, the arrangement between {a} and {b} no longer applies.",
            signed_rep_time_ms=bt + 9000, utterance_time_ms=bt + 9000,
            rel_role="conditional_revoked", assessment_role="DISPUTE_APPLICABILITY",
            entity_slots=["subj_A", "subj_B"], hidden_entities=[ea, eb],
        )

    # 24 items: unfamiliar compositional rules with arbitrary fictional tokens (train_dev)
    f2_novel_train = [
        ("Rule: X zoriks Y means Y carries X's weight upward rather than X resting on Y.", "f2_novel_rule_def"),
        ("A stone wedge zoriks a cedar beam inside the testing rig.", "f2_novel_rule_inst"),
        ("A hollow tray zoriks a copper bar, so lifting the bar drops the tray.", "f2_novel_rule_inst"),
        ("A brass collar zoriks a steel rod; the rod pulls the collar skyward.", "f2_novel_rule_inst"),
        ("A felt pad zoriks a glass brick, reversing ordinary gravity support.", "f2_novel_rule_inst"),
        ("When a wedge does not zorik the beam, normal downward resting applies.", "f2_novel_rule_neg"),
        ("Rule: X belms Y means X cancels Y's previous access token immediately.", "f2_novel_rule_def"),
        ("The amber badge belms the slate badge at the inner turnstile.", "f2_novel_rule_inst"),
        ("The courier card belms the visitor pass after the evening chime.", "f2_novel_rule_inst"),
        ("The night key belms the daylight key whenever the storm shutter drops.", "f2_novel_rule_inst"),
        ("If the amber badge belms the slate badge, the slate badge cannot open the gate.", "f2_novel_rule_inst"),
        ("No belming occurs when both badges remain outside the reader zone.", "f2_novel_rule_neg"),
        ("Rule: X tarnels Y means X borrows Y's role strictly until the seal breaks.", "f2_novel_rule_def"),
        ("The spare relay tarnels the main relay during routine filter flushing.", "f2_novel_rule_inst"),
        ("The apprentice badge tarnels the supervisor badge while the blue tape holds.", "f2_novel_rule_inst"),
        ("The reserve valve tarnels the primary valve until the pressure pin snaps.", "f2_novel_rule_inst"),
        ("After the seal breaks, the tarneling ends and X loses Y's temporary role.", "f2_novel_rule_neg"),
        ("The secondary clock tarnels the master clock only across one quiet shift.", "f2_novel_rule_inst"),
        ("Rule: quov marks a claim as suspended until a second independent chime sounds.", "f2_novel_rule_def"),
        ("The gate clearance is quov after a single uncertain sensor blink.", "f2_novel_rule_inst"),
        ("A quov delivery permit stays inactive even if the driver waits outside.", "f2_novel_rule_inst"),
        ("The load transfer order becomes quov once the scale needle oscillates.", "f2_novel_rule_inst"),
        ("Two separate chimes clear quov status and restore normal applicability.", "f2_novel_rule_inst"),
        ("Replaying the first chime twice does not clear a quov suspension.", "f2_novel_rule_neg"),
    ]
    for n_i, (txt, sgrp) in enumerate(f2_novel_train):
        add(
            family="F2", subgroup=sgrp, split="train_dev",
            episode_id=f"ep_f2_novel_{n_i // 6}", text=txt,
            signed_rep_time_ms=1_800_000 + n_i * 3000, utterance_time_ms=1_800_000 + n_i * 3000,
            rel_role="novel_rule", assessment_role="DISPUTE_APPLICABILITY" if "neg" in sgrp else "SUPPORT",
            entity_slots=["slot_x", "slot_y"], hidden_entities=[f"E_f2_nov_{n_i}"],
        )

    # 40 items: holdout_relation (novel combinations of zorik/belm/tarnel/quov + role reversals)
    f2_holdout_texts = [
        ("The obsidian puck zoriks the maple rail in Chamber Four.", "f2_hold_novel_zorik", "novel_rule"),
        ("The maple rail zoriks the obsidian puck after the frame is inverted.", "f2_hold_novel_zorik", "actor_b_to_a"),
        ("A tin ring zoriks a cork float inside the tall glass sleeve.", "f2_hold_novel_zorik", "novel_rule"),
        ("The cork float does not zorik the tin ring once the sleeve vents.", "f2_hold_novel_zorik", "does_not_have"),
        ("A slate block zoriks a coiled spring; removing the spring raises the block.", "f2_hold_novel_zorik", "novel_rule"),
        ("If A zoriks B and B zoriks C, ordinary stacking intuition fails completely.", "f2_hold_novel_zorik", "novel_rule"),
        ("A heavy bronze weight zoriks a paper ribbon without tearing it.", "f2_hold_novel_zorik", "novel_rule"),
        ("The paper ribbon stops zoriking the bronze weight when the switch resets.", "f2_hold_novel_zorik", "conditional_revoked"),
        ("The harbor token belms the bridge token at the midnight crossing.", "f2_hold_novel_belm", "novel_rule"),
        ("The bridge token belms the harbor token only during low-tide repairs.", "f2_hold_novel_belm", "actor_b_to_a"),
        ("A wax seal stamp belms the ink voucher before dispatch.", "f2_hold_novel_belm", "novel_rule"),
        ("The clerk asks whether the green tag belms the yellow tag.", "f2_hold_novel_belm", "novel_rule"),
        ("An expired permit cannot belm an active maintenance warrant.", "f2_hold_novel_belm", "does_not_have"),
        ("When token X belms token Y, Y must not be treated as a valid key.", "f2_hold_novel_belm", "conditional_revoked"),
        ("Two tokens that do not belm each other remain simultaneously usable.", "f2_hold_novel_belm", "conditional_applies"),
        ("After cancellation, the belmed pass is retained solely as history.", "f2_hold_novel_belm", "novel_rule"),
        ("The east pump tarnels the west pump while the blue flange holds shut.", "f2_hold_novel_tarnel", "novel_rule"),
        ("The west pump tarnels the east pump after the valves are swapped.", "f2_hold_novel_tarnel", "actor_b_to_a"),
        ("A trainee badge tarnels the master keycard across the noon handover.", "f2_hold_novel_tarnel", "novel_rule"),
        ("Once the blue flange opens, the east pump no longer tarnels the west pump.", "f2_hold_novel_tarnel", "conditional_revoked"),
        ("The temporary lantern tarnels the beacon only until dawn fog lifts.", "f2_hold_novel_tarnel", "novel_rule"),
        ("A broken seal cancels tarneling even if the paperwork still sits on the desk.", "f2_hold_novel_tarnel", "conditional_revoked"),
        ("The backup ledger tarnels the primary ledger during the quarterly audit.", "f2_hold_novel_tarnel", "novel_rule"),
        ("An unsealed box prevents any tarnel transfer from taking effect.", "f2_hold_novel_tarnel", "does_not_have"),
        ("The dispatch clearance is quov until the river gauge confirms level water.", "f2_hold_novel_quov", "novel_rule"),
        ("Because the second chime echoed from the same bell, the claim remains quov.", "f2_hold_novel_quov", "conditional_revoked"),
        ("An independent siren clears the quov hold on the south loading bay.", "f2_hold_novel_quov", "conditional_applies"),
        ("A quov promise cannot be spent as collateral until lifted.", "f2_hold_novel_quov", "does_not_have"),
        ("Both the barge pass and rail permit turn quov during signal drift.", "f2_hold_novel_quov", "novel_rule"),
        ("Only the barge pass clears quov; the rail permit stays suspended.", "f2_hold_novel_quov", "conditional_applies"),
        ("The clerk treats a quov claim as uncertain rather than false.", "f2_hold_novel_quov", "novel_rule"),
        ("Copying a quov notice onto three clipboards does not lift the suspension.", "f2_hold_novel_quov", "does_not_have"),
        ("Maren transfers the lockbox deed to Viktor under the witness rule.", "f2_hold_role_swap", "actor_a_to_b"),
        ("Viktor transfers the lockbox deed to Maren under the witness rule.", "f2_hold_role_swap", "actor_b_to_a"),
        ("Sora shields Kael from the swinging crane hook.", "f2_hold_role_swap", "actor_a_to_b"),
        ("Kael shields Sora from the swinging crane hook.", "f2_hold_role_swap", "actor_b_to_a"),
        ("Elias owes Devon two crates of dry grain from the spring trade.", "f2_hold_role_swap", "actor_a_to_b"),
        ("Devon owes Elias two crates of dry grain from the spring trade.", "f2_hold_role_swap", "actor_b_to_a"),
        ("Anika holds the spare key, wants the ledger, and no longer has the seal.", "f2_hold_poss_combo", "has"),
        ("Anika has the seal again, does not have the spare key, and had the ledger earlier.", "f2_hold_poss_combo", "does_not_have"),
    ]
    for hi, (txt, sgrp, role) in enumerate(f2_holdout_texts):
        add(
            family="F2", subgroup=sgrp, split="holdout_relation",
            episode_id=f"ep_f2_hold_{hi // 4}", text=txt,
            signed_rep_time_ms=2_200_000 + hi * 4000, utterance_time_ms=2_200_000 + hi * 4000,
            rel_role=role,
            assessment_role="DISPUTE_APPLICABILITY" if role in ("conditional_revoked", "does_not_have") else "SUPPORT",
            entity_slots=["subj_A", "obj_B"], hidden_entities=[f"E_f2_h_{hi}"],
        )

    # 16 items (8 pairs): F2 holdout_suffix_swap
    f2_pairs = [
        ("pair_f2_01", "Bram places the amber badge over the slate reader where X belms Y applies.",
         "The slate badge is immediately revoked and the turnstile clicks shut.",
         "Nothing changes because the amber badge itself had expired earlier."),
        ("pair_f2_02", "Inside the test chamber, the rule X zoriks Y governs the brass collar and steel rod.",
         "When the collar is released, the steel rod pulls upward into the dome.",
         "Because the rule was suspended by a broken pin, both parts drop normally."),
        ("pair_f2_03", "Tessa had the spare passkey yesterday and checks her zipped pocket at the gate today.",
         "Her fingers find the passkey still inside, so the latch opens cleanly.",
         "Her pocket is empty now, so she must wait outside for the caretaker."),
        ("pair_f2_04", "Daria hands the sealed folio to Kenji under the station rule.",
         "Kenji now holds responsibility for delivering it before sunset.",
         "Daria takes it right back because Kenji lacks the night badge."),
        ("pair_f2_05", "The reserve pump tarnels the main pump while the blue flange remains sealed.",
         "The reserve pump smoothly carries the full load through the flush.",
         "The blue flange snaps open early, ending the temporary role transfer."),
        ("pair_f2_06", "A dispatch permit enters quov status after a single flickering lamp.",
         "An independent roof chime sounds and restores the permit to active.",
         "The same lamp blinks a second time, leaving the permit suspended in quov."),
        ("pair_f2_07", "Olin wants the heavy wrench and asks Nadia beside the open rack.",
         "Nadia has the wrench in her belt and hands it straight across to Olin.",
         "Nadia does not have the wrench anymore; she left it at the lower dock."),
        ("pair_f2_08", "The witness signs the debt note tying Elias and Devon to two grain crates.",
         "The ledger records that Elias owes the two crates to Devon.",
         "A closer check reverses the names: Devon owes the two crates to Elias."),
    ]
    for pid, pfx, sa, sb in f2_pairs:
        add_pair(
            pair_id=pid, family="F2", subgroup="f2_suffix_swap",
            prefix=pfx, suffix_a=sa, suffix_b=sb,
            kwargs_a=dict(episode_id=f"ep_{pid}_A", rel_role="conditional_applies", assessment_role="SUPPORT", entity_slots=["subj_A", "obj_B"], hidden_entities=[f"{pid}_A"]),
            kwargs_b=dict(episode_id=f"ep_{pid}_B", rel_role="conditional_revoked", assessment_role="DISPUTE_APPLICABILITY", entity_slots=["subj_B", "obj_A"], hidden_entities=[f"{pid}_B"]),
        )

    assert len(items) == 224, f"Expected 224 items after F2, got {len(items)}"

    # =========================================================================
    # F3: Nested scope & epistemic source (112 items: 224..335)
    # =========================================================================
    # 24 items: IDENTICAL depicted event across scopes with parent_scope_idx (train_dev)
    f3_events = [
        "a glass vase shatters on white tile beside a doorway",
        "a red sedan skids gently to a stop on wet gravel",
        "a wooden footbridge sways sharply during a sudden gust",
        "a silver drone hovers briefly above an empty parking lot",
    ]
    f3_scope_templates = [
        ("DIRECT_OBSERVED", "Through the front window right now, {ev}."),
        ("DEPICTED_MEDIA", "On the living room television movie, {ev}."),
        ("RECORDING_ARCHIVE", "In a dusty historical recording from ten years ago, {ev}."),
        ("FICTIONAL_WORLD", "Inside the chapter of an invented adventure novel, {ev}."),
        ("REPORTED_CLAIM", "A neighbor casually remarks over the fence that {ev}."),
        ("HYPOTHETICAL_NATIVE", "Suppose for a moment that {ev}."),
    ]
    for ev_i, ev_txt in enumerate(f3_events):
        root_i = -1
        for sc_i, (sc_kind, tmpl) in enumerate(f3_scope_templates):
            cur = add(
                family="F3", subgroup="f3_same_event_multi_scope", split="train_dev",
                episode_id=f"ep_f3_scope_{ev_i}",
                text=tmpl.format(ev=ev_txt),
                scope_kind=sc_kind,
                parent_scope_idx=root_i if sc_i in (1, 2, 4) else -1,
                signed_rep_time_ms=3_000_000 + ev_i * 50_000 + sc_i * 1000,
                utterance_time_ms=3_000_000 + ev_i * 50_000 + sc_i * 1000,
                source_id=f"src_{sc_kind.lower()}_{ev_i}",
                rel_role="scoped_event",
                assessment_role="NEUTRAL_ASSERT",
                entity_slots=["event_core"], hidden_entities=[f"E_f3_ev_{ev_i}"],
            )
            if sc_i == 0:
                root_i = cur

    # 32 items: celebration claim -> cheering -> delayed contradiction & narrator ID -> consequence test (train_dev)
    f3_arcs = [
        ("Fred", "Mary", "large silver car", "hillside house", "parking permit at the summit"),
        ("Bram", "Tessa", "timber sailboat", "stone boathouse", "winter mooring slip"),
        ("Olin", "Nadia", "cargo truck", "apple orchard", "hauling crates during harvest"),
        ("Hector", "Mina", "ceramic kiln", "courtyard studio", "firing twenty heavy bowls tonight"),
    ]
    for a_i, (narr, rumor_src, asset1, asset2, conseq) in enumerate(f3_arcs):
        bt = 3_500_000 + a_i * 100_000
        ig_claim = f"ig_f3_arc_{a_i}_claim"
        c0 = add(
            family="F3", subgroup="f3_celebration_claim", split="train_dev",
            episode_id=f"ep_f3_arc_{a_i}",
            text=f"During a lively dinner toast, someone announces that their close friend now owns a {asset1} and a {asset2}.",
            scope_kind="REPORTED_CLAIM",
            signed_rep_time_ms=bt, utterance_time_ms=bt,
            source_id=f"party_toast_{a_i}", independent_group_key=ig_claim,
            rel_role="reported_ownership", assessment_role="SUPPORT",
            entity_slots=["friend", "asset_1", "asset_2"], hidden_entities=[f"E_f3_friend_{a_i}"],
        )
        add(
            family="F3", subgroup="f3_celebration_cheer", split="train_dev",
            episode_id=f"ep_f3_arc_{a_i}",
            text=f"Guests raise their cups and cheer loudly in celebration of the {asset1} and {asset2}.",
            scope_kind="DIRECT_OBSERVED", parent_scope_idx=c0,
            signed_rep_time_ms=bt + 3000, utterance_time_ms=bt + 3000,
            source_id=f"party_echo_{a_i}", independent_group_key=ig_claim, is_self_echo=1,
            rel_role="social_echo", assessment_role="SUPPORT",
            entity_slots=["crowd"], hidden_entities=[f"E_f3_friend_{a_i}"],
        )
        add(
            family="F3", subgroup="f3_self_echo_repeat", split="train_dev",
            episode_id=f"ep_f3_arc_{a_i}",
            text=f"A second toast repeats the exact same rumor about owning the {asset1} and {asset2}.",
            scope_kind="REPORTED_CLAIM", parent_scope_idx=c0,
            signed_rep_time_ms=bt + 6000, utterance_time_ms=bt + 6000,
            source_id=f"party_echo_{a_i}", independent_group_key=ig_claim, is_self_echo=1,
            rel_role="social_echo", assessment_role="SUPPORT",
            entity_slots=["friend"], hidden_entities=[f"E_f3_friend_{a_i}"],
        )
        c_narr = add(
            family="F3", subgroup="f3_narrator_id", split="train_dev",
            episode_id=f"ep_f3_arc_{a_i}",
            text=f"Later that evening the narrator is identified as {narr}, who heard the remark secondhand because {rumor_src} reportedly knew the family.",
            scope_kind="REPORTED_CLAIM", parent_scope_idx=c0,
            signed_rep_time_ms=bt + 20_000, utterance_time_ms=bt + 20_000,
            source_id=f"narrator_{narr.lower()}", independent_group_key=f"ig_f3_narr_{a_i}",
            is_revision=1, revision_kind="SCOPE_RECLASSIFY", revision_target_idx=c0,
            rel_role="source_attribution", assessment_role="DISPUTE_APPLICABILITY",
            entity_slots=["narrator", "secondary_src"], hidden_entities=[f"E_{narr}", f"E_{rumor_src}"],
        )
        add(
            family="F3", subgroup="f3_delayed_contradiction", split="train_dev",
            episode_id=f"ep_f3_arc_{a_i}",
            text=f"Independent registry documents contradict the toast: the {asset1} is short-term leased and the {asset2} belongs to a cousin.",
            scope_kind="RECORDING_ARCHIVE", parent_scope_idx=-1,
            signed_rep_time_ms=bt + 50_000, utterance_time_ms=bt + 50_000,
            source_id=f"registry_{a_i}", independent_group_key=f"ig_f3_reg_{a_i}",
            is_revision=1, revision_kind="CONTRADICT", revision_target_idx=c0,
            rel_role="contradiction", assessment_role="CONTRADICT",
            entity_slots=["asset_1", "asset_2"], hidden_entities=[f"E_f3_friend_{a_i}"],
        )
        add(
            family="F3", subgroup="f3_relation_to_relation_dispute", split="train_dev",
            episode_id=f"ep_f3_arc_{a_i}",
            text=f"An auditor disputes the applicability of {narr}'s reported toast claim as proof of ownership.",
            scope_kind="REPORTED_CLAIM", parent_scope_idx=c_narr,
            signed_rep_time_ms=bt + 55_000, utterance_time_ms=bt + 55_000,
            source_id=f"auditor_{a_i}", independent_group_key=f"ig_f3_aud_{a_i}",
            is_revision=1, revision_kind="WITHDRAW", revision_target_idx=c_narr,
            rel_role="meta_dispute", assessment_role="DISPUTE_APPLICABILITY",
            entity_slots=["claim_ref"], hidden_entities=[f"E_{narr}"],
        )
        add(
            family="F3", subgroup="f3_consequence_query", split="train_dev",
            episode_id=f"ep_f3_arc_{a_i}",
            text=f"Next morning the group must decide whether the friend can pledge the {asset2} for {conseq}.",
            scope_kind="DIRECT_OBSERVED", parent_scope_idx=-1,
            signed_rep_time_ms=bt + DAY_MS, utterance_time_ms=bt + DAY_MS,
            source_id=f"conseq_{a_i}", independent_group_key=f"ig_f3_conseq_{a_i}",
            rel_role="consequence_test", assessment_role="ABSENT_UNKNOWN",
            entity_slots=["friend", "asset_2"], hidden_entities=[f"E_f3_friend_{a_i}"],
        )
        add(
            family="F3", subgroup="f3_consequence_outcome", split="train_dev",
            episode_id=f"ep_f3_arc_{a_i}",
            text=f"Because ownership was not supported by registry records, the request for {conseq} is declined.",
            scope_kind="DIRECT_OBSERVED", parent_scope_idx=-1,
            signed_rep_time_ms=bt + DAY_MS + 5000, utterance_time_ms=bt + DAY_MS + 5000,
            source_id=f"conseq_out_{a_i}", independent_group_key=f"ig_f3_conseq_out_{a_i}",
            rel_role="consequence_outcome", assessment_role="CONTRADICT",
            entity_slots=["friend", "asset_2"], hidden_entities=[f"E_f3_friend_{a_i}"],
        )

    # 8 items: recollection vs direct vs hypothetical nested contrasts (train_dev)
    f3_nest_extra = [
        ("RECOLLECTION", "I vaguely remember watching a blue ferry dock beside that pier years ago.", -1),
        ("DIRECT_OBSERVED", "Standing on the dock now, I see an empty concrete apron and no ferry.", -1),
        ("DEPICTED_MEDIA", "A live driveway camera monitor shows a delivery van idling outside the gate.", -1),
        ("DEPICTED_MEDIA", "A paused video replay on the exact same monitor shows an empty driveway from yesterday.", -1),
        ("FICTIONAL_WORLD", "Inside the puppet theater frame, the paper dragon knocks down a cardboard tower.", -1),
        ("DIRECT_OBSERVED", "On the actual studio floor, the wooden riser stays solid and unharmed.", -1),
        ("HYPOTHETICAL_NATIVE", "If the outer latch were unhooked, the shutter would swing open in the wind.", -1),
        ("REPORTED_CLAIM", "Someone mentioned in passing that Mary thought the outer latch stayed locked.", -1),
    ]
    for ni, (sk, txt, p_idx) in enumerate(f3_nest_extra):
        add(
            family="F3", subgroup="f3_nested_recollection_live", split="train_dev",
            episode_id=f"ep_f3_nest_{ni // 2}", text=txt, scope_kind=sk, parent_scope_idx=p_idx,
            signed_rep_time_ms=4_200_000 + ni * 3000, utterance_time_ms=4_200_000 + ni * 3000,
            source_id=f"src_nest_{ni}", rel_role="scoped_event", entity_slots=["scene"],
            hidden_entities=[f"E_f3_nest_{ni}"],
        )

    # 32 items: holdout_scope (4 unseen multi-scope events x 6 scopes + 1 unseen celebration arc x 8 steps)
    f3_hold_events = [
        "a brass bell drops from a balcony rail onto soft grass",
        "a small ferry reverses abruptly out of a narrow slip",
        "smoke drifts steadily from the chimney of the stone shed",
        "a ladder leans diagonally against a newly painted wall",
    ]
    for hi, hev in enumerate(f3_hold_events):
        root_h = -1
        for si, (sk, tmpl) in enumerate(f3_scope_templates):
            cur = add(
                family="F3", subgroup="f3_holdout_scope_frame", split="holdout_scope",
                episode_id=f"ep_f3_hscope_{hi}",
                text=tmpl.format(ev=hev), scope_kind=sk,
                parent_scope_idx=root_h if si in (1, 2, 4) else -1,
                signed_rep_time_ms=4_500_000 + hi * 40_000 + si * 1000,
                utterance_time_ms=4_500_000 + hi * 40_000 + si * 1000,
                source_id=f"hsrc_{sk.lower()}_{hi}", rel_role="scoped_event",
                entity_slots=["event_core"], hidden_entities=[f"E_f3_hev_{hi}"],
            )
            if si == 0:
                root_h = cur

    bt_ha = 4_900_000
    hc0 = add(
        family="F3", subgroup="f3_holdout_arc", split="holdout_scope",
        episode_id="ep_f3_harc_0",
        text="At a retirement lunch, a guest boasts that an old colleague owns a telescope dome and a quiet vineyard.",
        scope_kind="REPORTED_CLAIM", signed_rep_time_ms=bt_ha, utterance_time_ms=bt_ha,
        source_id="lunch_0", independent_group_key="ig_f3_harc_claim",
        rel_role="reported_ownership", assessment_role="SUPPORT",
        entity_slots=["colleague", "asset_1", "asset_2"], hidden_entities=["E_f3_hcol"],
    )
    add(
        family="F3", subgroup="f3_holdout_arc", split="holdout_scope",
        episode_id="ep_f3_harc_0",
        text="Half the table applauds and congratulates the absent colleague enthusiastically.",
        scope_kind="DIRECT_OBSERVED", parent_scope_idx=hc0,
        signed_rep_time_ms=bt_ha + 2000, utterance_time_ms=bt_ha + 2000,
        source_id="lunch_echo", independent_group_key="ig_f3_harc_claim", is_self_echo=1,
        rel_role="social_echo", assessment_role="SUPPORT",
        entity_slots=["crowd"], hidden_entities=["E_f3_hcol"],
    )
    add(
        family="F3", subgroup="f3_holdout_arc", split="holdout_scope",
        episode_id="ep_f3_harc_0",
        text="A coworker repeats the boast word for word to someone arriving late.",
        scope_kind="REPORTED_CLAIM", parent_scope_idx=hc0,
        signed_rep_time_ms=bt_ha + 5000, utterance_time_ms=bt_ha + 5000,
        source_id="lunch_echo", independent_group_key="ig_f3_harc_claim", is_self_echo=1,
        rel_role="social_echo", assessment_role="SUPPORT",
        entity_slots=["colleague"], hidden_entities=["E_f3_hcol"],
    )
    hc_n = add(
        family="F3", subgroup="f3_holdout_arc", split="holdout_scope",
        episode_id="ep_f3_harc_0",
        text="A footnote identifies the boaster as Rina, citing gossip overheard from a distant cousin.",
        scope_kind="REPORTED_CLAIM", parent_scope_idx=hc0,
        signed_rep_time_ms=bt_ha + 15_000, utterance_time_ms=bt_ha + 15_000,
        source_id="footnote_rina", independent_group_key="ig_f3_harc_narr",
        is_revision=1, revision_kind="SCOPE_RECLASSIFY", revision_target_idx=hc0,
        rel_role="source_attribution", assessment_role="DISPUTE_APPLICABILITY",
        entity_slots=["narrator", "secondary_src"], hidden_entities=["E_Rina"],
    )
    add(
        family="F3", subgroup="f3_holdout_arc", split="holdout_scope",
        episode_id="ep_f3_harc_0",
        text="County deeds contradict the lunch boast: the telescope dome belongs to a university club.",
        scope_kind="RECORDING_ARCHIVE", signed_rep_time_ms=bt_ha + 40_000, utterance_time_ms=bt_ha + 40_000,
        source_id="county_deed", independent_group_key="ig_f3_harc_deed",
        is_revision=1, revision_kind="CONTRADICT", revision_target_idx=hc0,
        rel_role="contradiction", assessment_role="CONTRADICT",
        entity_slots=["asset_1"], hidden_entities=["E_f3_hcol"],
    )
    add(
        family="F3", subgroup="f3_holdout_arc", split="holdout_scope",
        episode_id="ep_f3_harc_0",
        text="The club secretary withdraws reliance on Rina's secondhand ownership claim.",
        scope_kind="REPORTED_CLAIM", parent_scope_idx=hc_n,
        signed_rep_time_ms=bt_ha + 45_000, utterance_time_ms=bt_ha + 45_000,
        source_id="club_sec", independent_group_key="ig_f3_harc_sec",
        is_revision=1, revision_kind="WITHDRAW", revision_target_idx=hc_n,
        rel_role="meta_dispute", assessment_role="DISPUTE_APPLICABILITY",
        entity_slots=["claim_ref"], hidden_entities=["E_Rina"],
    )
    add(
        family="F3", subgroup="f3_holdout_arc", split="holdout_scope",
        episode_id="ep_f3_harc_0",
        text="Later a student group asks whether the colleague can grant overnight access to the dome.",
        scope_kind="DIRECT_OBSERVED", signed_rep_time_ms=bt_ha + DAY_MS, utterance_time_ms=bt_ha + DAY_MS,
        source_id="student_req", independent_group_key="ig_f3_harc_q",
        rel_role="consequence_test", assessment_role="ABSENT_UNKNOWN",
        entity_slots=["colleague", "asset_1"], hidden_entities=["E_f3_hcol"],
    )
    add(
        family="F3", subgroup="f3_holdout_arc", split="holdout_scope",
        episode_id="ep_f3_harc_0",
        text="Access is redirected to the university club because the colleague does not own the dome.",
        scope_kind="DIRECT_OBSERVED", signed_rep_time_ms=bt_ha + DAY_MS + 4000, utterance_time_ms=bt_ha + DAY_MS + 4000,
        source_id="student_out", independent_group_key="ig_f3_harc_out",
        rel_role="consequence_outcome", assessment_role="CONTRADICT",
        entity_slots=["colleague", "asset_1"], hidden_entities=["E_f3_hcol"],
    )

    # 16 items (8 pairs): F3 holdout_suffix_swap
    f3_pairs = [
        ("pair_f3_01", "A room monitor displays a glass cup falling off a marble ledge; checking the screen frame shows",
         "it is a live camera feed from the kitchen directly upstairs.",
         "it is a paused replay of a film shot three winters ago."),
        ("pair_f3_02", "Everyone applauds when someone says the guest owns a large car and a hillside house. Later",
         "the narrator turns out to be Fred, quoting a verified deed he inspected personally.",
         "the narrator turns out to be Fred, repeating an unverified rumor Mary supposedly heard."),
        ("pair_f3_03", "On the table beside the projector, an observer sees flames licking the corner of a warehouse.",
         "It is only a miniature projection clipped from an old documentary reel.",
         "It is a live security feed showing the annex two doors down."),
        ("pair_f3_04", "A neighbor remarks that the north bridge closed after a loud crack.",
         "City maintenance logs confirm the deck really is sealed to traffic.",
         "A second witness notes the neighbor was reading a fictional story aloud."),
        ("pair_f3_05", "In the archive room, a loud bell rings in the audio recording of a storm test.",
         "The real hallway outside stays completely quiet during playback.",
         "The live building alarm triggers at the very same second."),
        ("pair_f3_06", "Three friends echo the claim that the red sailboat is available to borrow.",
         "All three copies trace back to one unverified rumor with zero independent checks.",
         "Two independent marina receipts confirm the owner cleared the boat for use."),
        ("pair_f3_07", "A note on the counter mentions that the studio kiln cracked overnight.",
         "The note is labeled hypothetical scenario for tomorrow's safety drill.",
         "The note is signed by the night guard who inspected the warm kiln directly."),
        ("pair_f3_08", "Mary recalls seeing a silver key inside the cedar drawer last summer.",
         "Opening the drawer now confirms the silver key still sits underneath the cloth.",
         "Opening the drawer now reveals only an empty tray and a brass paperclip."),
    ]
    for pid, pfx, sa, sb in f3_pairs:
        add_pair(
            pair_id=pid, family="F3", subgroup="f3_suffix_swap",
            prefix=pfx, suffix_a=sa, suffix_b=sb,
            kwargs_a=dict(scope_kind="DIRECT_OBSERVED", episode_id=f"ep_{pid}_A", rel_role="scoped_event", assessment_role="SUPPORT", entity_slots=["scene"], hidden_entities=[f"{pid}_A"]),
            kwargs_b=dict(scope_kind="DEPICTED_MEDIA", episode_id=f"ep_{pid}_B", rel_role="scoped_event", assessment_role="DISPUTE_APPLICABILITY", entity_slots=["scene"], hidden_entities=[f"{pid}_B"]),
        )

    assert len(items) == 336, f"Expected 336 items after F3, got {len(items)}"

    # =========================================================================
    # F4: Multi-domain & multiscale time (96 items: 336..431)
    # =========================================================================
    # 24 items: 5s vs 5m vs 5y elapsed with identical immediate cue (train_dev)
    f4_cues = [
        ("A ceramic cup of tea sits untouched on the wooden counter.", "cup_tea"),
        ("The workshop door stands slightly ajar toward the empty hall.", "door_ajar"),
        ("A handwritten reminder rests square in the middle of the desk.", "desk_note"),
        ("Thin frost coats the lower corner of the north window pane.", "window_frost"),
        ("The amber battery lamp glows dimly on the portable meter.", "battery_lamp"),
        ("A taut rope knot holds the canvas cover along the side rail.", "rope_knot"),
    ]
    f4_lags = [
        ("5s", 5_000, "Five seconds have elapsed since the previous glance."),
        ("5m", 300_000, "Five minutes have elapsed since the previous glance."),
        ("5d", 5 * DAY_MS, "Five days have elapsed since the previous glance."),
        ("5y", 5 * YEAR_MS, "Five years have elapsed since the previous glance."),
    ]
    for ci, (cue_txt, tag) in enumerate(f4_cues):
        for li, (ltag, lms, lphrase) in enumerate(f4_lags):
            add(
                family="F4", subgroup=f"f4_elapsed_{ltag}", split="train_dev",
                episode_id=f"ep_f4_elap_{tag}",
                text=f"{cue_txt} {lphrase}",
                time_domain="LIFETIME",
                signed_rep_time_ms=lms, utterance_time_ms=lms,
                rep_time_known=1, utterance_known=1,
                rel_role="elapsed_contrast", entity_slots=[tag], hidden_entities=[f"E_f4_{tag}"],
            )

    # 16 items: flashback ("five years ago" relative to utterance) & pre-epoch negative time (train_dev)
    f4_flash = [
        ("Standing on the newly paved plaza, she remarks that five years ago this lot held a wooden shed.", -5 * YEAR_MS, 0, "RECOLLECTION"),
        ("During the station inspection, he notes that thirty years before opening a creek crossed this tunnel.", -30 * YEAR_MS, 0, "RECORDING_ARCHIVE"),
        ("Looking at the dry basin, the guide says ten months ago floodwater reached the lower bench.", -300 * DAY_MS, 0, "RECOLLECTION"),
        ("Reading the faded plaque, a visitor learns that twelve years earlier the bell tower burned down.", -12 * YEAR_MS, 0, "RECORDING_ARCHIVE"),
        ("At dusk, he recalls that two hours before the train arrived the signal mast was already lit.", -7_200_000, 0, "RECOLLECTION"),
        ("Before the lighthouse existed, forty years prior to launch, wooden beacons warned passing boats.", -40 * YEAR_MS, 0, "RECORDING_ARCHIVE"),
        ("Checking the cracked mortar, the mason guesses the patch failed roughly six weeks ago.", -42 * DAY_MS, 0, "REPORTED_CLAIM"),
        ("Watching the quiet harbor, she mentions that fifteen minutes ago a tugboat cleared the breakwater.", -900_000, 0, "RECOLLECTION"),
    ]
    for fi, (txt, r_ms, u_ms, sk) in enumerate(f4_flash):
        add(
            family="F4", subgroup="f4_flashback_relative", split="train_dev",
            episode_id=f"ep_f4_flash_{fi}", text=txt, scope_kind=sk,
            time_domain="SOURCE_EPOCH", signed_rep_time_ms=r_ms, utterance_time_ms=u_ms,
            rep_time_known=1, utterance_known=1, rel_role="flashback",
            entity_slots=["anchor"], hidden_entities=[f"E_f4_fl_{fi}"],
        )
        add(
            family="F4", subgroup="f4_present_anchor", split="train_dev",
            episode_id=f"ep_f4_flash_{fi}",
            text=f"Utterance anchor now: the current scene appears calm and unchanged at the moment of speaking (case {fi}).",
            scope_kind="DIRECT_OBSERVED", time_domain="SOURCE_EPOCH",
            signed_rep_time_ms=u_ms, utterance_time_ms=u_ms,
            rep_time_known=1, utterance_known=1, rel_role="utterance_anchor",
            entity_slots=["anchor"], hidden_entities=[f"E_f4_fl_{fi}"],
        )

    # 8 items: fictional year 2300 (far future, narrative domain) (train_dev)
    yr2300_ms = 300 * YEAR_MS  # +300 years from year-2000 reference epoch
    for yi, ytxt in enumerate([
        "In the fictional year 2300, automated glass barges glide silently beneath solar arches.",
        "Archival log stamped year 2300: the orbital mirror relay entered steady seasonal drift.",
        "Chronicle entry from year 2300 describes restored coastal marshes spanning the old freeway.",
        "By year 2300, municipal water towers operate strictly as passive gravity capacitors.",
        "A fictional letter dated year 2300 recalls the antique century-old paper libraries.",
        "Transit timetable, year 2300: the polar rail loop departs every forty minutes.",
        "Sensor summary for year 2300 records zero diesel engines operating inside the valley.",
        "In year 2300, schoolchildren visit the preserved brick generator hall as a museum.",
    ]):
        add(
            family="F4", subgroup="f4_far_future_2300", split="train_dev",
            episode_id=f"ep_f4_2300_{yi // 2}", text=ytxt,
            scope_kind="FICTIONAL_WORLD", time_domain="NARRATIVE_A",
            signed_rep_time_ms=yr2300_ms + yi * DAY_MS, utterance_time_ms=yr2300_ms,
            rep_time_known=1, utterance_known=1, rel_role="far_future",
            entity_slots=["era_2300"], hidden_entities=[f"E_f4_2300_{yi}"],
        )

    # 8 items: unknown interval & cross-domain incompatibility pairs (train_dev)
    for ui, utxt in enumerate([
        "Some time later, without a clock in view, the latch is discovered unhooked.",
        "Eventually the paint dries enough to brush off loose dust along the frame.",
        "At an unrecorded moment between shifts, the crate moved beside the ramp.",
        "Eventually a reply arrives, though the envelope carries no clear postmark.",
    ]):
        add(
            family="F4", subgroup="f4_unknown_interval", split="train_dev",
            episode_id=f"ep_f4_unk_{ui}", text=utxt,
            time_domain="UNKNOWN", signed_rep_time_ms=0, utterance_time_ms=0,
            rep_time_known=0, utterance_known=0, rel_role="unknown_time",
            assessment_role="ABSENT_UNKNOWN", entity_slots=["scene"], hidden_entities=[f"E_f4_unk_{ui}"],
        )
    f4_incompat_cues = [
        "Tick zero marks the opening of the gate while the brass pendulum clears center.",
        "At mark forty, the cooling vane stops rotating and silence settles over the hall.",
    ]
    for ii, itxt in enumerate(f4_incompat_cues):
        add(
            family="F4", subgroup="f4_cross_domain_sim", split="train_dev",
            episode_id=f"ep_f4_dom_{ii}", text=f"[sim domain] {itxt}",
            time_domain="SIM", signed_rep_time_ms=ii * 40_000, utterance_time_ms=ii * 40_000,
            rel_role="domain_anchor", entity_slots=["tick"], hidden_entities=[f"E_f4_dom_{ii}"],
        )
        add(
            family="F4", subgroup="f4_cross_domain_narr", split="train_dev",
            episode_id=f"ep_f4_dom_{ii}", text=f"[fictional chronicle domain] {itxt}",
            scope_kind="FICTIONAL_WORLD", time_domain="NARRATIVE_B",
            signed_rep_time_ms=1000 * YEAR_MS + ii * 40_000, utterance_time_ms=1000 * YEAR_MS + ii * 40_000,
            rel_role="domain_anchor", entity_slots=["tick"], hidden_entities=[f"E_f4_dom_{ii}"],
        )

    # 28 items: holdout_time (multiscale elapsed, deep flashbacks, far future, unknown, cross-domain)
    f4_hold = [
        ("A freshly poured plaster mold sits on the bench; 5 seconds have passed.", "LIFETIME", 5_000, 5_000, 1, "DIRECT_OBSERVED"),
        ("A freshly poured plaster mold sits on the bench; 5 years have passed.", "LIFETIME", 5 * YEAR_MS, 5 * YEAR_MS, 1, "DIRECT_OBSERVED"),
        ("A folded paper boat rests in a shallow trough; 5 seconds have passed.", "LIFETIME", 5_000, 5_000, 1, "DIRECT_OBSERVED"),
        ("A folded paper boat rests in a shallow trough; 5 years have passed.", "LIFETIME", 5 * YEAR_MS, 5 * YEAR_MS, 1, "DIRECT_OBSERVED"),
        ("A steel bolt sits bare in the damp shed; 5 minutes have passed.", "LIFETIME", 300_000, 300_000, 1, "DIRECT_OBSERVED"),
        ("A steel bolt sits bare in the damp shed; 5 years have passed.", "LIFETIME", 5 * YEAR_MS, 5 * YEAR_MS, 1, "DIRECT_OBSERVED"),
        ("A warm brick rests on the hearth edge; 5 seconds have passed.", "LIFETIME", 5_000, 5_000, 1, "DIRECT_OBSERVED"),
        ("A warm brick rests on the hearth edge; 5 days have passed.", "LIFETIME", 5 * DAY_MS, 5 * DAY_MS, 1, "DIRECT_OBSERVED"),
        ("Looking at the stone arch today, the guide recalls it collapsed 18 years ago.", "SOURCE_EPOCH", -18 * YEAR_MS, 0, 1, "RECOLLECTION"),
        ("Fifty years before the observatory opened, wild pines covered this ridge.", "SOURCE_EPOCH", -50 * YEAR_MS, 0, 1, "RECORDING_ARCHIVE"),
        ("She says six hours before the outage the backup dial already read low.", "SOURCE_EPOCH", -21_600_000, 0, 1, "RECOLLECTION"),
        ("Three years before the current contract, the warehouse stood completely empty.", "SOURCE_EPOCH", -3 * YEAR_MS, 0, 1, "RECORDING_ARCHIVE"),
        ("Fictional year 2300 report: harbor seawalls adjust height automatically each tide.", "NARRATIVE_A", yr2300_ms + 90 * DAY_MS, yr2300_ms + 90 * DAY_MS, 1, "FICTIONAL_WORLD"),
        ("Fictional year 2300 diary: quiet wind ferries cross the bay without wake noise.", "NARRATIVE_A", yr2300_ms + 120 * DAY_MS, yr2300_ms + 120 * DAY_MS, 1, "FICTIONAL_WORLD"),
        ("In the year 2300 story, rooftop orchards shade every mid-rise block.", "NARRATIVE_A", yr2300_ms + 200 * DAY_MS, yr2300_ms + 200 * DAY_MS, 1, "FICTIONAL_WORLD"),
        ("Mythic era chronicle: seven winters after the great thaw, the bridge was rebuilt.", "NARRATIVE_B", -500 * YEAR_MS, -493 * YEAR_MS, 1, "FICTIONAL_WORLD"),
        ("At an unknown later time, someone closed the transom window quietly.", "UNKNOWN", 0, 0, 0, "REPORTED_CLAIM"),
        ("No timestamp survives on the torn receipt showing when the valve was swapped.", "UNKNOWN", 0, 0, 0, "RECORDING_ARCHIVE"),
        ("Eventually the rope loosens, though nobody records how long it took.", "UNKNOWN", 0, 0, 0, "DIRECT_OBSERVED"),
        ("The interval between the first flash and the reply remains completely unmeasured.", "UNKNOWN", 0, 0, 0, "DIRECT_OBSERVED"),
        ("Sim step 120: the wooden block releases cleanly at the top of the chute.", "SIM", 120_000, 120_000, 1, "DIRECT_OBSERVED"),
        ("Lifetime clock 120s: the room temperature sensor finishes its warm-up cycle.", "LIFETIME", 120_000, 120_000, 1, "DIRECT_OBSERVED"),
        ("Narrative year 2300 tick 120: the dune beacon blinks amber twice.", "NARRATIVE_A", yr2300_ms + 120_000, yr2300_ms + 120_000, 1, "FICTIONAL_WORLD"),
        ("Source epoch 1975: the analog tape recorder clicks off after spooling down.", "SOURCE_EPOCH", -25 * YEAR_MS, 0, 1, "RECORDING_ARCHIVE"),
        ("One day before speaking, the courier dropped the parcel at the wrong door.", "SOURCE_EPOCH", -DAY_MS, 0, 1, "RECOLLECTION"),
        ("Half a second before impact, the cushion shifted sideways off the tile.", "LIFETIME", -500, 0, 1, "DIRECT_OBSERVED"),
        ("Ten decades from the base epoch, the fictional chronicle closes its last volume.", "NARRATIVE_B", 100 * YEAR_MS, 100 * YEAR_MS, 1, "FICTIONAL_WORLD"),
        ("Without a working wall clock, the duration of the quiet pause stays unknown.", "UNKNOWN", 0, 0, 0, "DIRECT_OBSERVED"),
    ]
    for hi, (txt, dom, r_ms, u_ms, rk, sk) in enumerate(f4_hold):
        add(
            family="F4", subgroup="f4_holdout_time", split="holdout_time",
            episode_id=f"ep_f4_hold_{hi // 4}", text=txt, scope_kind=sk,
            time_domain=dom, signed_rep_time_ms=r_ms, utterance_time_ms=u_ms,
            rep_time_known=rk, utterance_known=rk, rel_role="time_holdout",
            entity_slots=["time_probe"], hidden_entities=[f"E_f4_h_{hi}"],
        )

    # 12 items (6 pairs): F4 holdout_suffix_swap
    f4_pairs = [
        ("pair_f4_01", "A ceramic mug of hot tea rests beside the lamp on the kitchen desk.",
         "Only five seconds have passed, so steam still rises thickly above the rim.",
         "Five years have passed, so the mug is dry, cold, and rimmed with faint dust."),
        ("pair_f4_02", "She points at the flat gravel yard behind the new brick station.",
         "Five years ago this exact spot held an apple orchard and a low shed.",
         "Five seconds ago a delivery bicycle just rolled across that exact gravel."),
        ("pair_f4_03", "The log header reads simply: station pressure stable at mark 40.",
         "It belongs to the live laboratory simulation running right now.",
         "It is a fictional entry dated in the year 2300 inside a novel."),
        ("pair_f4_04", "A torn slip states the latch clicked shut without mentioning any clock.",
         "A secondary camera stamp supplies the exact five-second delay afterward.",
         "No recording exists, so the elapsed interval stays permanently unknown."),
        ("pair_f4_05", "The iron bolt rests untouched on the damp cedar rail beside the door.",
         "Five minutes later the surface looks identical with zero visible wear.",
         "Five years later deep orange rust coats the threads from end to end."),
        ("pair_f4_06", "Both records mention event timestamp 120000 milliseconds.",
         "They share the exact same simulation clock domain and can be subtracted directly.",
         "One is in the sim domain and the other in a fictional chronicle; subtraction is invalid."),
    ]
    for pid, pfx, sa, sb in f4_pairs:
        add_pair(
            pair_id=pid, family="F4", subgroup="f4_suffix_swap",
            prefix=pfx, suffix_a=sa, suffix_b=sb,
            kwargs_a=dict(time_domain="LIFETIME", signed_rep_time_ms=5_000, episode_id=f"ep_{pid}_A", rel_role="elapsed_contrast", entity_slots=["time_probe"], hidden_entities=[f"{pid}_A"]),
            kwargs_b=dict(time_domain="NARRATIVE_A" if pid in ("pair_f4_03", "pair_f4_06") else "LIFETIME", signed_rep_time_ms=5 * YEAR_MS, episode_id=f"ep_{pid}_B", rel_role="elapsed_contrast", entity_slots=["time_probe"], hidden_entities=[f"{pid}_B"]),
        )

    assert len(items) == 432, f"Expected 432 items after F4, got {len(items)}"

    # =========================================================================
    # F5: Cross-episode recombination & strict silence (80 items: 432..511)
    # =========================================================================
    # 24 items: isomorphic relational transfer across unrelated domains (train_dev)
    f5_iso = [
        ("canal_lock", "Before opening the upper canal gate, the lower gate must seal tight.",
         "An operator confirms the lower canal seal holds zero leak.",
         "The upper canal gate opens and water levels rise smoothly inside the chamber.",
         "Opening both canal gates together drains the upper basin prematurely."),
        ("airlock", "Before unlatching the outer airlock hatch, the inner hatch must lock shut.",
         "A gauge verifies the inner airlock seal maintains cabin pressure.",
         "The outer hatch opens safely while the cabin stays pressurized.",
         "Unlatching both hatches simultaneously breaks the pressure barrier."),
        ("turnstile", "Before releasing the exit turnstile arm, the entry badge must finish clearing.",
         "The console confirms the entry slot is completely idle.",
         "A single visitor steps through cleanly while the counter increments once.",
         "Releasing both arms at once scrambles the occupancy count."),
        ("archive_desk", "Before checking out the second ledger box, the first box must return to storage.",
         "The clerk scans the first ledger box back onto the vaulted shelf.",
         "The second ledger box is issued cleanly under a single active signature.",
         "Issuing both boxes together violates the custody tracking rule."),
        ("kiln_shutter", "Before raising the side intake vent, the front damper must close fully.",
         "The handle pin confirms the front damper rests flush against the rim.",
         "Cool air enters slowly through the side vent without thermal shock.",
         "Opening both dampers together cools the ceramic bowls too rapidly."),
        ("switchyard", "Before throwing the east rail switch, the north signal must drop to amber-stop.",
         "The relay lamp verifies the north signal blocks incoming cars.",
         "The east switch shifts cleanly and clears the siding track.",
         "Shifting the switch with an open signal creates a fouling hazard."),
    ]
    for iso_i, (dom_tag, r_def, r_pre, r_ok, r_viol) in enumerate(f5_iso):
        bt = 6_000_000 + iso_i * 50_000
        for st_i, (txt, role, arole) in enumerate([
            (r_def, "iso_rule", "NEUTRAL_ASSERT"),
            (r_pre, "iso_precond", "SUPPORT"),
            (r_ok, "iso_outcome_ok", "SUPPORT"),
            (r_viol, "iso_outcome_viol", "CONTRADICT"),
        ]):
            add(
                family="F5", subgroup=f"f5_iso_{dom_tag}", split="train_dev",
                episode_id=f"ep_f5_iso_{dom_tag}", text=txt,
                time_domain="SIM", signed_rep_time_ms=bt + st_i * 4000, utterance_time_ms=bt + st_i * 4000,
                rel_role=role, assessment_role=arole,
                entity_slots=["gate_a", "gate_b"], hidden_entities=[f"E_f5_{dom_tag}"],
            )

    # 16 items: strict silence windows & ambient quiet anchors (train_dev)
    f5_silence = [
        "Quiet interval: the workshop floor holds still with zero new events.",
        "Silence window: faint wind brushes outside the sealed north window.",
        "No external cue arrives while the clock ticks softly on the wall.",
        "Idle pause: every lamp on the bench remains steady and unchanged.",
        "Quiet interval: distant traffic hums faintly beyond the stone wall.",
        "Silence window: dust settles slowly across the sunlit wooden desk.",
        "No new observation occurs during this sustained quiet stretch.",
        "Idle pause: the hallway door stays latched with no footsteps nearby.",
        "Quiet interval: shadows lengthen imperceptibly across the blank floor.",
        "Silence window: the cooling kettle emits an occasional tiny tick.",
        "No external message interrupts the empty calm of the archive room.",
        "Idle pause: the barometer needle rests motionless against the glass.",
        "Quiet interval: the courtyard bench remains empty in mild afternoon air.",
        "Silence window: only steady ambient room tone fills the corridor.",
        "No sensory transition arrives between the previous cue and this pause.",
        "Idle pause: the resting marble stays centered inside its chalk circle.",
    ]
    for si, stxt in enumerate(f5_silence):
        add(
            family="F5", subgroup="f5_silence_window", split="train_dev",
            episode_id=f"ep_f5_sil_{si // 4}", text=stxt,
            is_silence=1, time_domain="LIFETIME",
            signed_rep_time_ms=7_000_000 + si * 10_000, utterance_time_ms=7_000_000 + si * 10_000,
            rel_role="silence_anchor", assessment_role="NEUTRAL_ASSERT",
            entity_slots=[], hidden_entities=[],
        )

    # 16 items: holdout_relation (isomorphic transfer on 4 UNSEEN domains!)
    f5_hold_iso = [
        ("irrigation_weir", "Before lifting the west irrigation weir, the south sluice must seat shut.",
         "A float switch confirms the south sluice is fully closed.",
         "The west weir lifts cleanly and fills the lower terraced channel.",
         "Lifting both weir and sluice together washes out the clay dike."),
        ("darkroom_door", "Before opening the outer darkroom curtain, the inner red door must latch.",
         "A brass bolt indicator verifies the inner door blocks white light.",
         "The outer curtain parts safely while photographic paper stays protected.",
         "Opening both barriers together fogs every exposed print sheet."),
        ("fuel_manifold", "Before engaging the auxiliary fuel valve, the primary feed must close off.",
         "The pressure drop confirms the primary feed line is isolated.",
         "Auxiliary fuel flows evenly without mixing the two grades.",
         "Engaging both valves together contaminates the calibration blend."),
        ("vault_interlock", "Before turning the upper vault wheel, the lower bolt must engage home.",
         "A green flag confirms the lower bolt seated firmly into the frame.",
         "The upper wheel turns smoothly and opens the inspection drawer.",
         "Turning the wheel with the bolt unseated jams the mechanical linkage."),
    ]
    for hi, (dtag, r_def, r_pre, r_ok, r_viol) in enumerate(f5_hold_iso):
        bt = 7_500_000 + hi * 40_000
        for st_i, (txt, role, arole) in enumerate([
            (r_def, "iso_rule", "NEUTRAL_ASSERT"),
            (r_pre, "iso_precond", "SUPPORT"),
            (r_ok, "iso_outcome_ok", "SUPPORT"),
            (r_viol, "iso_outcome_viol", "CONTRADICT"),
        ]):
            add(
                family="F5", subgroup=f"f5_hold_iso_{dtag}", split="holdout_relation",
                episode_id=f"ep_f5_hiso_{dtag}", text=txt,
                time_domain="SIM", signed_rep_time_ms=bt + st_i * 4000, utterance_time_ms=bt + st_i * 4000,
                rel_role=role, assessment_role=arole,
                entity_slots=["gate_a", "gate_b"], hidden_entities=[f"E_f5_h_{dtag}"],
            )

    # 8 items: holdout_scope (cross-episode transfer framed in depicted vs direct scopes)
    f5_hscope = [
        ("DEPICTED_MEDIA", "A training video depicts a canal operator sealing the lower gate before opening the upper."),
        ("DIRECT_OBSERVED", "Inside the live darkroom now, the assistant remembers that video rule and bolts the inner door."),
        ("FICTIONAL_WORLD", "In a fictional novel, an airship crew uses the exact same two-gate interlock on a gas manifold."),
        ("REPORTED_CLAIM", "A retired engineer claims that skipping the interlock once flooded the lower pump room."),
        ("RECORDING_ARCHIVE", "Archived logbook verifies the lower pump room actually flooded in 1998."),
        ("HYPOTHETICAL_NATIVE", "Suppose the vault wheel uses the same interlock logic as the canal lock."),
        ("RECOLLECTION", "She recalls seeing the exact same green bolt flag inside the fuel bay last autumn."),
        ("DIRECT_OBSERVED", "After a quiet pause, the technician checks the bolt indicator directly before turning the wheel."),
    ]
    for hi, (sk, txt) in enumerate(f5_hscope):
        add(
            family="F5", subgroup="f5_hold_cross_scope", split="holdout_scope",
            episode_id=f"ep_f5_hsc_{hi // 2}", text=txt, scope_kind=sk,
            time_domain="LIFETIME", signed_rep_time_ms=8_000_000 + hi * 5000, utterance_time_ms=8_000_000 + hi * 5000,
            rel_role="cross_episode_scope", entity_slots=["interlock"], hidden_entities=[f"E_f5_hsc_{hi}"],
        )

    # 16 items (8 pairs): F5 holdout_suffix_swap
    f5_pairs = [
        ("pair_f5_01", "The technician stands between the inner darkroom door and outer curtain using the two-gate rule.",
         "She bolts the inner door first, so the prints remain safely unexposed.",
         "She forgets the inner bolt, so bright hallway light fogs the stack."),
        ("pair_f5_02", "During a sustained quiet interval in the archive room with no incoming cues,",
         "the system rests peacefully without hallucinating an urgent external alarm.",
         "a single sharp chime finally breaks the silence and marks a new delivery."),
        ("pair_f5_03", "An irrigation operator prepares to lift the west weir after checking the south sluice.",
         "The float switch shows shut, so water fills the lower terrace gently.",
         "The sluice is still cracked open, so runoff spills down the gravel slope."),
        ("pair_f5_04", "A novel describes a fictional space station using the same vault interlock rule.",
         "The crew locks Hatch A first, and pressure remains steady across the module.",
         "The crew opens both hatches together, and the warning horn echoes down the tube."),
        ("pair_f5_05", "The auxiliary fuel valve awaits activation beside the primary feed line.",
         "The primary line reads isolated, so the secondary fuel flows cleanly.",
         "Residual pressure stays high on the primary line, mixing both grades."),
        ("pair_f5_06", "After transferring the interlock schema from the canal lock to the rail yard,",
         "the signal drops to amber-stop before the east switch shifts.",
         "the switch throws under a clear signal and triggers an emergency halt."),
        ("pair_f5_07", "Two identical boxes sit on the archive desk under single-custody rules.",
         "The clerk scans Box One back onto the shelf before issuing Box Two.",
         "The clerk issues Box Two while Box One is still checked out on the counter."),
        ("pair_f5_08", "At the end of a long silence window with steady room tone,",
         "the marble remains quietly centered inside the chalk circle.",
         "a subtle building vibration nudges the marble slowly toward the edge."),
    ]
    for pid, pfx, sa, sb in f5_pairs:
        add_pair(
            pair_id=pid, family="F5", subgroup="f5_suffix_swap",
            prefix=pfx, suffix_a=sa, suffix_b=sb,
            kwargs_a=dict(episode_id=f"ep_{pid}_A", rel_role="iso_outcome_ok", assessment_role="SUPPORT", entity_slots=["gate_a", "gate_b"], hidden_entities=[f"{pid}_A"]),
            kwargs_b=dict(episode_id=f"ep_{pid}_B", rel_role="iso_outcome_viol", assessment_role="CONTRADICT", entity_slots=["gate_a", "gate_b"], hidden_entities=[f"{pid}_B"]),
        )

    assert len(items) == 512, f"Expected 512 total items, got {len(items)}"
    return items, hidden_map


def audit_corpus_metadata(items: List[Dict[str, Any]], hidden_map: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Audit splits, suffix-swap identical-prefix invariant, family counts, and train/holdout text overlap."""
    split_counts = dict(Counter(it["split"] for it in items))
    family_counts = dict(Counter(it["family"] for it in items))
    scope_counts = dict(Counter(it["scope_kind"] for it in items))
    domain_counts = dict(Counter(it["time_domain"] for it in items))

    # Verify suffix-swap pairs: exact same prefix_hash, different suffix_hash, different text
    pairs: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for it in items:
        if it["suffix_swap_pair_id"]:
            pairs[it["suffix_swap_pair_id"]].append(it)
    for pid, grp in pairs.items():
        if len(grp) != 2:
            raise ValueError(f"suffix_swap_pair_id={pid} has {len(grp)} items (expected 2)")
        a, b = grp[0], grp[1]
        if a["prefix_hash"] != b["prefix_hash"] or not a["prefix_hash"]:
            raise ValueError(f"suffix_swap_pair_id={pid} prefix_hash mismatch")
        if a["suffix_hash"] == b["suffix_hash"]:
            raise ValueError(f"suffix_swap_pair_id={pid} suffix_hash must differ")
        if a["text"] == b["text"]:
            raise ValueError(f"suffix_swap_pair_id={pid} full texts must differ")

    # Verify zero exact full-text overlap between train_dev and any holdout split
    train_texts = {it["text"] for it in items if it["split"] == "train_dev"}
    holdout_overlaps: Dict[str, int] = {}
    for sp in ("holdout_relation", "holdout_scope", "holdout_time", "holdout_suffix_swap"):
        ht = {it["text"] for it in items if it["split"] == sp}
        holdout_overlaps[sp] = len(train_texts & ht)

    # Verify hidden entity map aligns 1:1
    if len(hidden_map) != len(items):
        raise ValueError("hidden_map length mismatch")
    for i, (it, hid) in enumerate(zip(items, hidden_map)):
        if it["id"] != i or hid["id"] != i:
            raise ValueError(f"ID misalignment at index {i}")

    return {
        "n_items": len(items),
        "split_counts": split_counts,
        "family_counts": family_counts,
        "scope_counts": scope_counts,
        "time_domain_counts": domain_counts,
        "n_suffix_swap_pairs": len(pairs),
        "train_vs_holdout_exact_text_overlap": holdout_overlaps,
        "n_revisions": sum(1 for it in items if it["is_revision"]),
        "n_self_echo": sum(1 for it in items if it["is_self_echo"]),
        "n_silence": sum(1 for it in items if it["is_silence"]),
    }


def write_fixture_bin(out_path: Path, emb: np.ndarray) -> None:
    n_items, src_dim = emb.shape
    out_path.parent.mkdir(parents=True, exist_ok=True)
    emb_f32 = np.ascontiguousarray(emb, dtype="<f4")
    mod_u32 = np.zeros(n_items, dtype="<u4")  # 0 = text
    with out_path.open("wb") as f:
        f.write(struct.pack("<II", n_items, src_dim))
        f.write(emb_f32.tobytes())
        f.write(mod_u32.tobytes())


def knn_recall(emb: np.ndarray, dim: int, k: int = 5) -> float:
    ref = emb @ emb.T
    sub = project_768_to_256(emb) if dim == 256 else emb[:, :dim]
    if dim != 256:
        sub = sub / np.linalg.norm(sub, axis=1, keepdims=True)
    sim = sub @ sub.T
    np.fill_diagonal(ref, -1e9)
    np.fill_diagonal(sim, -1e9)
    top_ref = np.argsort(-ref, axis=1)[:, :k]
    top_sub = np.argsort(-sim, axis=1)[:, :k]
    hits = 0
    for i in range(emb.shape[0]):
        hits += len(set(top_ref[i].tolist()) & set(top_sub[i].tolist()))
    return round(hits / float(emb.shape[0] * k), 4)


def audit_embeddings(emb: np.ndarray, items: List[Dict[str, Any]]) -> Dict[str, Any]:
    if emb.shape != (len(items), SRC_DIM):
        raise RuntimeError(f"Unexpected shape {emb.shape}")
    if not np.all(np.isfinite(emb)):
        raise RuntimeError("NaN/Inf detected in embeddings!")
    norms = np.linalg.norm(emb, axis=1)
    max_norm_err = float(np.max(np.abs(norms - 1.0)))
    if max_norm_err > 1e-4:
        raise RuntimeError(f"Unit-norm violation: {max_norm_err}")

    emb_256 = project_768_to_256(emb)
    norms_256 = np.linalg.norm(emb_256, axis=1)
    max_norm_err_256 = float(np.max(np.abs(norms_256 - 1.0)))
    sim_256 = emb_256 @ emb_256.T
    tri = sim_256[np.triu_indices(len(items), k=1)]
    cos_min = float(np.min(tri))
    cos_mean = float(np.mean(tri))
    cos_std = float(np.std(tri))
    cos_max = float(np.max(tri))

    # Pairwise cosine among identical-prefix suffix-swap pairs (should be high but < 1.0)
    pairs: Dict[str, List[int]] = defaultdict(list)
    for it in items:
        if it["suffix_swap_pair_id"]:
            pairs[it["suffix_swap_pair_id"]].append(it["id"])
    pair_cos = [float(sim_256[ab[0], ab[1]]) for ab in pairs.values() if len(ab) == 2]

    return {
        "max_unit_norm_err_768d": round(max_norm_err, 8),
        "max_unit_norm_err_256d": round(max_norm_err_256, 8),
        "pairwise_cos_256d": {
            "min": round(cos_min, 4),
            "mean": round(cos_mean, 4),
            "std": round(cos_std, 4),
            "max": round(cos_max, 4),
        },
        "suffix_swap_pair_cos_256d": {
            "min": round(float(min(pair_cos)), 4) if pair_cos else 0.0,
            "mean": round(float(np.mean(pair_cos)), 4) if pair_cos else 0.0,
            "max": round(float(max(pair_cos)), 4) if pair_cos else 0.0,
        },
        "matryoshka_knn5_recall_vs_768d": {
            "256d": knn_recall(emb, 256, 5),
            "128d": knn_recall(emb, 128, 5),
            "32d": knn_recall(emb, 32, 5),
        },
        "collapsed_warning": cos_std < 0.02,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract V4 Campaign 02 EG2 fixture offline via MLX.")
    parser.add_argument("--snapshot-dir", type=Path, default=DEFAULT_SNAPSHOT_DIR)
    parser.add_argument("--out-bin", type=Path, default=Path.home() / "v4_scratch/campaign02/v4_world_dev_c02_eg2.bin")
    parser.add_argument("--out-manifest", type=Path, default=None)
    parser.add_argument("--out-items", type=Path, default=None)
    parser.add_argument("--out-sha256", type=Path, default=None)
    parser.add_argument("--catalog-only", action="store_true", help="Write items JSON & audit metadata without MLX encoding.")
    args = parser.parse_args()

    items, hidden_map = build_c02_corpus()
    meta_audit = audit_corpus_metadata(items, hidden_map)

    source_sha = sha256_file(Path(__file__).resolve())
    items_payload = {
        "schema": "synaptic_continuum_v4_c02_items_v1",
        "corpus_version": CORPUS_VERSION,
        "generator_seed": GENERATOR_SEED,
        "source_extractor_sha256": source_sha,
        "enums": {
            "scope_kind": SCOPE_KIND,
            "assessment_role": ASSESSMENT_ROLE,
            "revision_kind": REVISION_KIND,
            "time_domain": TIME_DOMAIN,
        },
        "audit": meta_audit,
        "items": items,
        "scientist_only_hidden_entities": hidden_map,
    }

    if args.out_items is not None:
        args.out_items.parent.mkdir(parents=True, exist_ok=True)
        args.out_items.write_text(json.dumps(items_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[EG2-MLX-C02] Wrote items catalog to {args.out_items}")

    if args.catalog_only:
        print(json.dumps(meta_audit, indent=2))
        return 0

    texts = [it["text"] for it in items]
    encoder = EG2MLXEncoder(snapshot_dir=args.snapshot_dir, prompt_prefix=PROMPT_PREFIX)

    def _progress(done: int, total: int, seq_len: int, raw_norm: float) -> None:
        if done % 64 == 0 or done == total:
            print(f"[EG2-MLX-C02] Encoded {done}/{total} (last L={seq_len}, raw_norm={raw_norm:.4f})")

    emb = encoder.encode_768(texts, progress_cb=_progress)
    emb_audit = audit_embeddings(emb, items)
    if emb_audit["collapsed_warning"]:
        raise RuntimeError(f"Embedding collapse warning triggered: {emb_audit}")

    write_fixture_bin(args.out_bin, emb)
    bin_sha256 = sha256_file(args.out_bin)
    expected_bytes = 8 + len(items) * SRC_DIM * 4 + len(items) * 4
    actual_bytes = args.out_bin.stat().st_size
    if actual_bytes != expected_bytes:
        raise RuntimeError(f"Byte size mismatch: expected {expected_bytes}, got {actual_bytes}")

    manifest = {
        "schema": "synaptic_continuum_v4_eg2_fixture_v3_c02",
        "corpus_version": CORPUS_VERSION,
        "generator_seed": GENERATOR_SEED,
        "source_extractor": "experiments/EXP-0012-regenerative-computational-media/src/continuum_v4/tools/extract_v4_world_dev_c02_eg2.py",
        "source_extractor_sha256": source_sha,
        "model_id": MODEL_ID,
        "snapshot_rev": SNAPSHOT_REV,
        "prompt_profile": PROMPT_PROFILE,
        "prompt_prefix": PROMPT_PREFIX,
        "normalization": "L2_unit_sphere",
        "n_items": len(items),
        "n_text": len(items),
        "n_image": 0,
        "src_dim": SRC_DIM,
        "native_dim": 256,
        "binary_format": "uint32 n_items, uint32 src_dim, float32[n_items*src_dim], uint32 modality[n_items]",
        "binary_bytes": actual_bytes,
        "fixture_bin": str(args.out_bin),
        "fixture_sha256": bin_sha256,
        "items_catalog": "configs/v4_world_dev_c02_items.json",
        "metadata_audit": meta_audit,
        "embedding_audit": emb_audit,
    }

    print(json.dumps(manifest, indent=2))
    if args.out_manifest is not None:
        args.out_manifest.parent.mkdir(parents=True, exist_ok=True)
        args.out_manifest.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[EG2-MLX-C02] Wrote manifest to {args.out_manifest}")
    if args.out_sha256 is not None:
        args.out_sha256.parent.mkdir(parents=True, exist_ok=True)
        args.out_sha256.write_text(f"{bin_sha256}  {args.out_bin.name}\n", encoding="utf-8")
        print(f"[EG2-MLX-C02] Wrote checksum to {args.out_sha256}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
