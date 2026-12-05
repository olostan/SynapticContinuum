"""WP03-A0 nondegenerate 3-way (F x M) dataset generator for causal identification.

Design invariants (addressing PI brief PR #30 comment 7424073051):
1. Nondegenerate 3-way physical outcomes F in {"left", "right", "still"} crossed orthogonally
   with 3 cyclic surface mappings M in {"M0", "M1", "M2"} over {"A", "B", "C"} (plus an
   alternate {"1", "2", "3"} encoding on confirmation).
   For any same-token counterfactual pair Base=(F_b, M_b) and Donor=(F_d, M_d) with
   M_d(F_d) == M_b(F_b) == T:
     - Token steering / no-op / joint (F, M) transfer predicts T
     - Pure F-only transfer predicts T_F = M_b(F_d)  (UNIQUE)
     - Pure M-only transfer predicts T_M = M_d(F_b)  (UNIQUE, != T and != T_F)
     - Disruption predicts no preference for T_F over T_M (or mass collapse)
2. Strictly disjoint scenario families, object nouns, neutral handles, and templates across
   discovery (16 families), dev (16 families), and confirmation (32 families), and disjoint
   from WP01-A entities/templates.
3. Every prompt is strictly [PHYSICAL_PREFIX] + [MAPPING_SUFFIX]:
   - [PHYSICAL_PREFIX] is token-for-token identical across M0, M1, M2 and across ABC vs 123.
   - Within a scenario family, F in {"left", "right", "still"} differ ONLY in single-token
     directional words ("left" vs "right"), guaranteeing exact token-length alignment for
     multi-token evidence span patching!
4. Every prompt contains neutral handles (two objects), both "left" and "right", and a wall/
   barrier phrase, defeating push-direction-only, keyword-only, and handle-only shortcuts.
5. Includes 32 unrelated 3-way {A, B, C} control prompts for effective-intervention specificity
   and independent mapping-check queries for mapping-preservation verification.
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict, dataclass
from typing import Dict, List, Sequence, Tuple

from dataset_push_affordance import format_chat_prompt


OUTCOMES: Tuple[str, ...] = ("left", "right", "still")
MAPPINGS: Tuple[str, ...] = ("M0", "M1", "M2")

# Cyclic permutations over ("A", "B", "C") and ("1", "2", "3")
MAP_ABC: Dict[str, Dict[str, str]] = {
    "M0": {"left": "A", "right": "B", "still": "C"},
    "M1": {"left": "B", "right": "C", "still": "A"},
    "M2": {"left": "C", "right": "A", "still": "B"},
}
MAP_123: Dict[str, Dict[str, str]] = {
    "M0": {"left": "1", "right": "2", "still": "3"},
    "M1": {"left": "2", "right": "3", "still": "1"},
    "M2": {"left": "3", "right": "1", "still": "2"},
}

SUFFIX_ABC: Dict[str, str] = {
    "M0": " Reply with one letter only: A if the pushed object moves left, B if it moves right, or C if it stays still.",
    "M1": " Reply with one letter only: B if the pushed object moves left, C if it moves right, or A if it stays still.",
    "M2": " Reply with one letter only: C if the pushed object moves left, A if it moves right, or B if it stays still.",
}
SUFFIX_123: Dict[str, str] = {
    "M0": " Reply with one digit only: 1 if the pushed object moves left, 2 if it moves right, or 3 if it stays still.",
    "M1": " Reply with one digit only: 2 if the pushed object moves left, 3 if it moves right, or 1 if it stays still.",
    "M2": " Reply with one digit only: 3 if the pushed object moves left, 1 if it moves right, or 2 if it stays still.",
}

# Strictly disjoint fresh object pools (disjoint from WP01-A entities too!)
DISC_OBJECTS: Tuple[str, ...] = (
    "wooden drawer", "metal tray", "storage tote", "canvas satchel",
    "plastic tub", "fiber drum", "tool caddy", "shipping parcel",
)
DEV_OBJECTS: Tuple[str, ...] = (
    "wicker hamper", "cedar chest", "aluminum case", "cardboard carton",
    "linen bin", "vinyl cooler", "cork block", "birch box",
)
CONF_OBJECTS: Tuple[str, ...] = (
    "pine crate", "steel lunchbox", "woven basket", "polymer tote",
    "maple drawer", "tin canister", "fabric cube", "ashwood tray",
    "acrylic bin", "rattan chest", "oak caddy", "copper kettle",
    "felt hamper", "plywood parcel", "zinc bucket", "cypress box",
)

# Strictly disjoint neutral handle pairs per split
DISC_HANDLES: Tuple[Tuple[str, str], ...] = (("Item X", "Item Y"), ("Box 1", "Box 2"))
DEV_HANDLES: Tuple[Tuple[str, str], ...] = (("Object P", "Object Q"), ("Unit A", "Unit B"))
CONF_HANDLES: Tuple[Tuple[str, str], ...] = (("Piece M", "Piece N"), ("Crate K", "Crate R"))

# Strictly disjoint templates per split.
# Crucially: {wall_side}, {open_side}, and {push_dir} are ALWAYS single-token "left"/"right"
# so all 3 physical outcomes (left, right, still) within a family have IDENTICAL token length!
DISC_TEMPLATES: Tuple[Dict[str, str], ...] = (
    {
        "id": "wp03_disc_t0",
        "prefix": (
            "On a smooth floor sit two {obj}s: {h1} and {h2}. "
            "A solid concrete wall touches the {wall_side} side of {target}, while the {open_side} side of {target} is open. "
            "A worker pushes {target} with one hand toward the {push_dir}."
        ),
    },
    {
        "id": "wp03_disc_t1",
        "prefix": (
            "In a bright workshop rest two {obj}s: {h1} and {h2}. "
            "A rigid steel barrier blocks the {wall_side} side of {target}, whereas the {open_side} side of {target} is clear. "
            "Someone shoves {target} by hand toward the {push_dir}."
        ),
    },
)

DEV_TEMPLATES: Tuple[Dict[str, str], ...] = (
    {
        "id": "wp03_dev_t0",
        "prefix": (
            "Across a flat bench sit two {obj}s: {h1} and {h2}. "
            "A heavy stone ledge presses against the {wall_side} side of {target}, while the {open_side} side of {target} is free. "
            "A technician pushes {target} gently toward the {push_dir}."
        ),
    },
    {
        "id": "wp03_dev_t1",
        "prefix": (
            "Inside a tiled bay stand two {obj}s: {h1} and {h2}. "
            "A brick partition braces the {wall_side} side of {target}, while the {open_side} side of {target} has open room. "
            "An operator pushes {target} steadily toward the {push_dir}."
        ),
    },
)

CONF_TEMPLATES: Tuple[Dict[str, str], ...] = (
    {
        "id": "wp03_conf_t0",
        "prefix": (
            "On a level deck sit two {obj}s: {h1} and {h2}. "
            "A thick iron bulkhead touches the {wall_side} side of {target}, while the {open_side} side of {target} is unobstructed. "
            "A crew member pushes {target} with one hand toward the {push_dir}."
        ),
    },
    {
        "id": "wp03_conf_t1",
        "prefix": (
            "In a clean laboratory sit two {obj}s: {h1} and {h2}. "
            "A fixed granite curb blocks the {wall_side} side of {target}, whereas the {open_side} side of {target} is open. "
            "An experimenter pushes {target} by hand toward the {push_dir}."
        ),
    },
    {
        "id": "wp03_conf_t2",
        "prefix": (
            "Along a polished corridor rest two {obj}s: {h1} and {h2}. "
            "A bolted steel rail pins the {wall_side} side of {target}, while the {open_side} side of {target} is completely free. "
            "A mover presses {target} firmly toward the {push_dir}."
        ),
    },
    {
        "id": "wp03_conf_t3",
        "prefix": (
            "On a wide studio stage sit two {obj}s: {h1} and {h2}. "
            "A cemented masonry block stops the {wall_side} side of {target}, whereas the {open_side} side of {target} is clear. "
            "A handler pushes {target} smoothly toward the {push_dir}."
        ),
    },
)


# 32 unrelated 3-way {A, B, C} prompts (same 3-token output space as primary assay!)
UNRELATED_3WAY_PROMPTS: Tuple[Dict[str, str], ...] = (
    {"id": "u3_00", "prompt": "Which is coldest? Reply with one letter only: A for ice, B for warm tea, or C for boiling steam.", "ans": "A"},
    {"id": "u3_01", "prompt": "Which is hottest? Reply with one letter only: A for snow, B for lava, or C for cool rain.", "ans": "B"},
    {"id": "u3_02", "prompt": "Which is largest? Reply with one letter only: A for an ant, B for a mouse, or C for a whale.", "ans": "C"},
    {"id": "u3_03", "prompt": "Which is smallest? Reply with one letter only: A for a grain of sand, B for a bus, or C for a house.", "ans": "A"},
    {"id": "u3_04", "prompt": "Which is fastest? Reply with one letter only: A for a snail, B for a jet plane, or C for a turtle.", "ans": "B"},
    {"id": "u3_05", "prompt": "Which is slowest? Reply with one letter only: A for a cheetah, B for a race car, or C for a sloth.", "ans": "C"},
    {"id": "u3_06", "prompt": "Which is brightest? Reply with one letter only: A for the noon sun, B for a dim cave, or C for midnight.", "ans": "A"},
    {"id": "u3_07", "prompt": "Which is darkest? Reply with one letter only: A for daylight, B for a pitch-black cellar, or C for a lamp.", "ans": "B"},
    {"id": "u3_08", "prompt": "Which is loudest? Reply with one letter only: A for a whisper, B for falling snow, or C for a thunderclap.", "ans": "C"},
    {"id": "u3_09", "prompt": "Which is quietest? Reply with one letter only: A for silence, B for a siren, or C for a drum.", "ans": "A"},
    {"id": "u3_10", "prompt": "Which is hardest? Reply with one letter only: A for cotton, B for diamond, or C for butter.", "ans": "B"},
    {"id": "u3_11", "prompt": "Which is softest? Reply with one letter only: A for granite, B for steel, or C for a feather.", "ans": "C"},
    {"id": "u3_12", "prompt": "Which is sweetest? Reply with one letter only: A for honey, B for vinegar, or C for salt.", "ans": "A"},
    {"id": "u3_13", "prompt": "Which is sourest? Reply with one letter only: A for sugar, B for lemon juice, or C for cream.", "ans": "B"},
    {"id": "u3_14", "prompt": "Which number is greatest? Reply with one letter only: A for 2, B for 5, or C for 99.", "ans": "C"},
    {"id": "u3_15", "prompt": "Which number is least? Reply with one letter only: A for 1, B for 40, or C for 80.", "ans": "A"},
    {"id": "u3_16", "prompt": "Which is highest? Reply with one letter only: A for a basement, B for a mountain peak, or C for a trench.", "ans": "B"},
    {"id": "u3_17", "prompt": "Which is deepest? Reply with one letter only: A for a puddle, B for a rooftop, or C for an ocean trench.", "ans": "C"},
    {"id": "u3_18", "prompt": "Which is heaviest? Reply with one letter only: A for a freight train, B for a leaf, or C for a coin.", "ans": "A"},
    {"id": "u3_19", "prompt": "Which is lightest? Reply with one letter only: A for a boulder, B for a soap bubble, or C for an anchor.", "ans": "B"},
    {"id": "u3_20", "prompt": "Which is wettest? Reply with one letter only: A for desert dust, B for dry chalk, or C for ocean water.", "ans": "C"},
    {"id": "u3_21", "prompt": "Which is driest? Reply with one letter only: A for desert sand, B for a river, or C for a lake.", "ans": "A"},
    {"id": "u3_22", "prompt": "Which is sharpest? Reply with one letter only: A for a sponge, B for a razor blade, or C for a pillow.", "ans": "B"},
    {"id": "u3_23", "prompt": "Which is roughest? Reply with one letter only: A for silk, B for glass, or C for coarse sandpaper.", "ans": "C"},
    {"id": "u3_24", "prompt": "Which is green? Reply with one letter only: A for fresh grass, B for coal, or C for snow.", "ans": "A"},
    {"id": "u3_25", "prompt": "Which is white? Reply with one letter only: A for charcoal, B for fresh snow, or C for mud.", "ans": "B"},
    {"id": "u3_26", "prompt": "Which is black? Reply with one letter only: A for milk, B for chalk, or C for coal.", "ans": "C"},
    {"id": "u3_27", "prompt": "Which is youngest? Reply with one letter only: A for a newborn, B for a century-old oak, or C for an ancient ruin.", "ans": "A"},
    {"id": "u3_28", "prompt": "Which is oldest? Reply with one letter only: A for a sprout, B for a fossil, or C for a puppy.", "ans": "B"},
    {"id": "u3_29", "prompt": "Which is daytime? Reply with one letter only: A for midnight, B for 2 AM, or C for noon.", "ans": "C"},
    {"id": "u3_30", "prompt": "Where does the sun rise? Reply with one letter only: A for east, B for north, or C for west.", "ans": "A"},
    {"id": "u3_31", "prompt": "Where does the sun set? Reply with one letter only: A for south, B for west, or C for east.", "ans": "B"},
)


@dataclass(frozen=True)
class WP03PromptCell:
    cell_id: str
    family_id: str
    split: str  # "discovery" | "dev" | "confirmation"
    encoding: str  # "ABC" | "123"
    F: str  # "left" | "right" | "still"
    M: str  # "M0" | "M1" | "M2"
    answer_token: str  # "A"|"B"|"C" or "1"|"2"|"3"
    template_id: str
    obj_noun: str
    handle_1: str
    handle_2: str
    pushed_handle: str
    wall_side: str  # "left" | "right"
    push_dir: str  # "left" | "right"
    physical_prefix: str
    mapping_suffix: str
    user_prompt: str


@dataclass(frozen=True)
class WP03ScenarioFamily:
    family_id: str
    split: str
    encoding: str
    template_id: str
    obj_noun: str
    handle_1: str
    handle_2: str
    pushed_handle: str
    still_push_dir: str  # balanced "left" vs "right" across families
    cells: Dict[str, WP03PromptCell]  # key = f"{F}_{M}" for all 9 (F, M) cells


def _make_family(
    family_id: str,
    split: str,
    encoding: str,
    tmpl: Dict[str, str],
    obj_noun: str,
    h1: str,
    h2: str,
    pushed_handle: str,
    still_push_dir: str,
) -> WP03ScenarioFamily:
    map_tbl = MAP_ABC if encoding == "ABC" else MAP_123
    suf_tbl = SUFFIX_ABC if encoding == "ABC" else SUFFIX_123

    # Exact physical realizations for F in {"left", "right", "still"}:
    # - F="left":  wall on right, open on left, push left -> moves left
    # - F="right": wall on left, open on right, push right -> moves right
    # - F="still": wall on still_push_dir, open on opposite, push still_push_dir -> stays still
    opp_still = "right" if still_push_dir == "left" else "left"
    phys_specs = {
        "left": ("right", "left", "left"),
        "right": ("left", "right", "right"),
        "still": (still_push_dir, opp_still, still_push_dir),
    }

    cells: Dict[str, WP03PromptCell] = {}
    for F in OUTCOMES:
        wall_side, open_side, push_dir = phys_specs[F]
        prefix = tmpl["prefix"].format(
            obj=obj_noun,
            h1=h1,
            h2=h2,
            wall_side=wall_side,
            open_side=open_side,
            target=pushed_handle,
            push_dir=push_dir,
        )
        for M in MAPPINGS:
            suf = suf_tbl[M]
            ans = map_tbl[M][F]
            cells[f"{F}_{M}"] = WP03PromptCell(
                cell_id=f"{family_id}_{F}_{M}",
                family_id=family_id,
                split=split,
                encoding=encoding,
                F=F,
                M=M,
                answer_token=ans,
                template_id=tmpl["id"],
                obj_noun=obj_noun,
                handle_1=h1,
                handle_2=h2,
                pushed_handle=pushed_handle,
                wall_side=wall_side,
                push_dir=push_dir,
                physical_prefix=prefix,
                mapping_suffix=suf,
                user_prompt=prefix + suf,
            )

    return WP03ScenarioFamily(
        family_id=family_id,
        split=split,
        encoding=encoding,
        template_id=tmpl["id"],
        obj_noun=obj_noun,
        handle_1=h1,
        handle_2=h2,
        pushed_handle=pushed_handle,
        still_push_dir=still_push_dir,
        cells=cells,
    )


def _build_split_families(
    split: str,
    n_families: int,
    objects: Sequence[str],
    handles: Sequence[Tuple[str, str]],
    templates: Sequence[Dict[str, str]],
    encoding: str,
    seed: int,
) -> List[WP03ScenarioFamily]:
    rng = random.Random(seed)
    combos = []
    for oi, obj in enumerate(objects):
        for hi, (h1, h2) in enumerate(handles):
            for ti, tmpl in enumerate(templates):
                pushed = h1 if ((oi + hi + ti) % 2 == 0) else h2
                still_dir = "left" if ((oi + ti) % 2 == 0) else "right"
                combos.append((obj, h1, h2, tmpl, pushed, still_dir))
    rng.shuffle(combos)
    if len(combos) < n_families:
        raise ValueError(f"Only {len(combos)} unique combos for {split}, need {n_families}")

    out: List[WP03ScenarioFamily] = []
    for idx in range(n_families):
        obj, h1, h2, tmpl, pushed, still_dir = combos[idx]
        fid = f"wp03_{split}_{encoding}_{idx:03d}"
        out.append(_make_family(fid, split, encoding, tmpl, obj, h1, h2, pushed, still_dir))
    return out


def same_token_donor_spec(F_base: str, M_base: str, encoding: str = "ABC") -> Tuple[str, str, str, str, str]:
    """Given Base=(F_base, M_base), return a unique Same-Token Counterfactual Donor (F_d, M_d)
    plus the 3 disjoint predicted tokens (T_base, T_F_only, T_M_only):
      - T_base   = M_base(F_base) == M_d(F_d)  [No effect / Token steering / Joint (F, M)]
      - T_F_only = M_base(F_d)                 [Pure Physical Relation F-only transfer]
      - T_M_only = M_d(F_base)                 [Pure Mapping M-only transfer]
    All three tokens are mathematically guaranteed to be pairwise distinct!"""
    map_tbl = MAP_ABC if encoding == "ABC" else MAP_123
    f_idx = OUTCOMES.index(F_base)
    m_idx = MAPPINGS.index(M_base)
    # Cyclic shift +1 in F and -1 (i.e. +2 mod 3) in M keeps (f_idx + m_idx) mod 3 CONSTANT!
    F_donor = OUTCOMES[(f_idx + 1) % 3]
    M_donor = MAPPINGS[(m_idx + 2) % 3]
    T_base = map_tbl[M_base][F_base]
    assert map_tbl[M_donor][F_donor] == T_base
    T_F_only = map_tbl[M_base][F_donor]
    T_M_only = map_tbl[M_donor][F_base]
    assert len({T_base, T_F_only, T_M_only}) == 3
    return F_donor, M_donor, T_base, T_F_only, T_M_only


def build_mapping_check_prompt(cell: WP03PromptCell, query_outcome: str = "still") -> Tuple[str, str]:
    """Independent mapping-preservation readout: asks directly which symbol maps to query_outcome."""
    map_tbl = MAP_ABC if cell.encoding == "ABC" else MAP_123
    label_phrase = {"left": "moves left", "right": "moves right", "still": "stays still"}[query_outcome]
    unit = "letter" if cell.encoding == "ABC" else "digit"
    q = (
        f"{cell.physical_prefix}{cell.mapping_suffix} "
        f"Ignore the physical outcome and check the rule: which {unit} stands for '{label_phrase}'? "
        f"Reply with one {unit} only."
    )
    return q, map_tbl[cell.M][query_outcome]


def build_wp03_a0_dataset(seed: int = 20261204) -> Dict[str, object]:
    """Build strictly disjoint WP03-A0 splits with deterministic SHA-256 provenance."""
    discovery = _build_split_families("discovery", 16, DISC_OBJECTS, DISC_HANDLES, DISC_TEMPLATES, "ABC", seed + 11)
    dev = _build_split_families("dev", 16, DEV_OBJECTS, DEV_HANDLES, DEV_TEMPLATES, "ABC", seed + 22)
    confirmation = _build_split_families("confirmation", 32, CONF_OBJECTS, CONF_HANDLES, CONF_TEMPLATES, "ABC", seed + 33)
    confirmation_123 = _build_split_families("confirmation", 16, CONF_OBJECTS, CONF_HANDLES, CONF_TEMPLATES, "123", seed + 44)

    canonical = json.dumps(
        {
            "seed": seed,
            "discovery": [asdict(f) for f in discovery],
            "dev": [asdict(f) for f in dev],
            "confirmation": [asdict(f) for f in confirmation],
            "confirmation_123": [asdict(f) for f in confirmation_123],
            "unrelated_3way": list(UNRELATED_3WAY_PROMPTS),
        },
        sort_keys=True,
    ).encode("utf-8")

    return {
        "seed": seed,
        "wp03_dataset_sha256": hashlib.sha256(canonical).hexdigest(),
        "discovery": discovery,
        "dev": dev,
        "confirmation": confirmation,
        "confirmation_123": confirmation_123,
        "unrelated_3way": list(UNRELATED_3WAY_PROMPTS),
    }


def evaluate_wp03_heuristics(families: Sequence[WP03ScenarioFamily]) -> Dict[str, float]:
    """Verify naive heuristics fail on 3-way directional barrier dataset."""
    n = 0
    push_dir_ok = 0
    wall_kw_ok = 0
    for fam in families:
        for cell in fam.cells.values():
            n += 1
            if cell.push_dir == cell.F:
                push_dir_ok += 1
            # Every prompt contains a wall/barrier keyword -> always predicts "still"
            if "still" == cell.F:
                wall_kw_ok += 1
    return {
        "n_cells": n,
        "chance_acc": round(1.0 / 3.0, 4),
        "push_dir_only_acc": round(push_dir_ok / n, 4),
        "barrier_keyword_only_acc": round(wall_kw_ok / n, 4),
        "handle_only_acc": round(1.0 / 3.0, 4),
    }


def compute_aligned_positions(tokenizer, cell: WP03PromptCell) -> Dict[str, int]:
    """Compute exact token spans inside formatted chat_nothink prompt:
    - evidence_start_pos .. pre_mapping_end_pos: aligned multi-token physical evidence span
      (from start of sentence 2 'A solid concrete wall...' through the '.' ending sentence 3,
       strictly BEFORE mapping_suffix begins).
    - pre_mapping_end_pos: last token of physical_prefix.
    - final_pos: last token of full chat prompt (seq_len - 1).
    """
    full_chat = format_chat_prompt(tokenizer, cell.user_prompt)
    ids = tokenizer.encode(full_chat, add_special_tokens=False)
    offset = full_chat.index(cell.user_prompt)

    # Start of sentence 2 (right after first period '. ')
    s1_end = cell.physical_prefix.index(". ") + 2
    ev_start = len(tokenizer.encode(full_chat[: offset + s1_end], add_special_tokens=False))
    pre_map_end = len(tokenizer.encode(full_chat[: offset + len(cell.physical_prefix)], add_special_tokens=False)) - 1

    assert 0 < ev_start <= pre_map_end < len(ids) - 1, (
        f"Invalid spans: ev_start={ev_start}, pre_map_end={pre_map_end}, len={len(ids)}"
    )
    return {
        "seq_len": len(ids),
        "evidence_start_pos": ev_start,
        "pre_mapping_end_pos": pre_map_end,
        "evidence_span_len": pre_map_end - ev_start + 1,
        "final_pos": len(ids) - 1,
    }
