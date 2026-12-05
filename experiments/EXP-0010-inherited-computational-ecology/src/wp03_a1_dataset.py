"""WP03-A1 fresh hardened nondegenerate 3-way (F x M) dataset generator.

Addresses every dataset limitation identified in PI review 7429132959 (PR #31):
1. All 9 base (F, M) cells and BOTH admissible same-token donor directions
   (dir_1 and dir_2), eliminating WP03-A0's 3-cell cyclic confound.
2. Non-cyclic permutation coset (N0, N1, N2 in S_3 \\ A_3) where M_d o M_b^-1
   is still a 3-cycle, keeping T, T_F, and T_M strictly distinct.
3. Varied physical realizations for the SAME outcome F:
   - "barrier_opposite": wall on one side, open on the other
   - "open_or_clamped": unobstructed open track (for left/right) vs clamped/bolted
     on both sides (for still) -> enables same-meaning, different-evidence controls.
4. Both `still` push directions ("left" and "right") balanced explicitly.
5. Explicit distractors & role reversal (second object has opposite barrier/push,
   pushed handle swapped, clause order varied).
6. Varied option presentation order in mapping suffix (breaking positional-slot shortcuts).
7. Multiple encodings: {"A","B","C"}, {"1","2","3"}, {"X","Y","Z"}, supporting both
   ABC -> 123 and INVERSE 123 -> ABC (plus ABC -> XYZ).
8. Strictly disjoint objects, neutral handles, and templates across discovery, dev,
   confirmation, AND strictly disjoint from WP01-A and WP03-A0.
9. Exact character/token span boundaries for `evidence_span`, `mapping_span`, and
   `other_span` on every prompt for L=47 source-token path decomposition.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from dataset_push_affordance import format_chat_prompt


OUTCOMES: Tuple[str, ...] = ("left", "right", "still")
CYCLIC_MAPPINGS: Tuple[str, ...] = ("M0", "M1", "M2")
NONCYCLIC_MAPPINGS: Tuple[str, ...] = ("N0", "N1", "N2")

# Cyclic coset A_3 (even permutations)
MAP_CYCLIC_ABC: Dict[str, Dict[str, str]] = {
    "M0": {"left": "A", "right": "B", "still": "C"},
    "M1": {"left": "B", "right": "C", "still": "A"},
    "M2": {"left": "C", "right": "A", "still": "B"},
}
MAP_CYCLIC_123: Dict[str, Dict[str, str]] = {
    "M0": {"left": "1", "right": "2", "still": "3"},
    "M1": {"left": "2", "right": "3", "still": "1"},
    "M2": {"left": "3", "right": "1", "still": "2"},
}
MAP_CYCLIC_XYZ: Dict[str, Dict[str, str]] = {
    "M0": {"left": "X", "right": "Y", "still": "Z"},
    "M1": {"left": "Y", "right": "Z", "still": "X"},
    "M2": {"left": "Z", "right": "X", "still": "Y"},
}

# Non-cyclic coset S_3 \ A_3 (odd permutations / transpositions).
# Crucial group-theoretic property: for any N_a != N_b in {N0, N1, N2},
# N_b o N_a^-1 is a 3-cycle, so for any same-token pair (F_b, N_a) vs (F_d, N_b)
# with N_b(F_d) == N_a(F_b) == T, T_F = N_a(F_d) and T_M = N_b(F_b) are ALL DISTINCT!
MAP_NONCYCLIC_ABC: Dict[str, Dict[str, str]] = {
    "N0": {"left": "A", "right": "C", "still": "B"},
    "N1": {"left": "C", "right": "B", "still": "A"},
    "N2": {"left": "B", "right": "A", "still": "C"},
}

ENCODING_TABLES: Dict[str, Dict[str, Dict[str, str]]] = {
    "ABC": MAP_CYCLIC_ABC,
    "123": MAP_CYCLIC_123,
    "XYZ": MAP_CYCLIC_XYZ,
    "ABC_NC": MAP_NONCYCLIC_ABC,
}

ENCODING_TOKENS: Dict[str, Tuple[str, str, str]] = {
    "ABC": ("A", "B", "C"),
    "123": ("1", "2", "3"),
    "XYZ": ("X", "Y", "Z"),
    "ABC_NC": ("A", "B", "C"),
}

OPTION_ORDERS: Tuple[Tuple[str, str, str], ...] = (
    ("left", "right", "still"),
    ("still", "left", "right"),
    ("right", "still", "left"),
)

OUTCOME_PHRASES: Dict[str, str] = {
    "left": "moves left",
    "right": "moves right",
    "still": "stays still",
}


def build_mapping_suffix(
    encoding: str,
    mapping_id: str,
    option_order: Tuple[str, str, str] = ("left", "right", "still"),
) -> str:
    """Build mapping suffix with configurable option presentation order."""
    tbl = ENCODING_TABLES[encoding][mapping_id]
    noun = "digit" if encoding == "123" else "letter"
    o0, o1, o2 = option_order
    return (
        f" Reply with one {noun} only: "
        f"{tbl[o0]} if the pushed object {OUTCOME_PHRASES[o0]}, "
        f"{tbl[o1]} if it {OUTCOME_PHRASES[o1]}, or "
        f"{tbl[o2]} if it {OUTCOME_PHRASES[o2]}."
    )


# Strictly disjoint object pools (disjoint across splits AND disjoint from WP01-A and WP03-A0!)
A1_DISC_OBJECTS: Tuple[str, ...] = (
    "bamboo trunk", "pewter dish", "burlap pack", "ceramic pot",
    "walnut tray", "brass pail", "hemp sack", "slate tile",
)
A1_DEV_OBJECTS: Tuple[str, ...] = (
    "mahogany box", "nickel tin", "jute pouch", "porcelain jar",
    "cherry case", "bronze bowl", "flax bundle", "marble slab",
)
A1_CONF_OBJECTS: Tuple[str, ...] = (
    "teak chest", "cobalt urn", "suede bag", "terracotta pot",
    "hickory bin", "chrome tray", "velvet case", "quartz block",
    "alder crate", "silver dish", "denim pack", "basalt brick",
    "spruce tub", "iron kettle", "twill tote", "obsidian cube",
)

# Strictly disjoint neutral handle pairs (disjoint from WP01-A & WP03-A0)
A1_DISC_HANDLES: Tuple[Tuple[str, str], ...] = (("Token U", "Token V"), ("Parcel D", "Parcel E"))
A1_DEV_HANDLES: Tuple[Tuple[str, str], ...] = (("Sample G", "Sample H"), ("Marker J", "Marker L"))
A1_CONF_HANDLES: Tuple[Tuple[str, str], ...] = (("Vessel S", "Vessel T"), ("Block W", "Block Z"))

# Strictly disjoint templates per split.
# Each template has two physical realizations for the SAME F:
#   - "barrier_opposite": wall on one side, open on the other (equal token length for all F)
#   - "open_or_clamped": clear open track on both sides (moves left/right) vs
#                        firmly bolted clamps on both sides (stays still)
#   - "distractor_role_rev": includes explicit distractor state on the OTHER object!
A1_DISC_TEMPLATES: Tuple[Dict[str, str], ...] = (
    {
        "id": "a1_disc_t0",
        "intro": "On a level low-friction workbench sit two {obj}s: {h1} and {h2}.",
        "barrier_ev": (
            " A solid immovable iron wall bolted to the bench completely blocks the {wall_side} side of {target} so it cannot move {wall_side}, "
            "while the {open_side} side of {target} is open. "
            "An assistant pushes {target} by hand toward the {push_dir}."
        ),
        "alt_move_ev": (
            " Both sides of {target} have wide empty track with nothing blocking either side. "
            "An assistant pushes {target} by hand toward the {push_dir}."
        ),
        "alt_still_ev": (
            " Heavy immovable steel clamps lock both the left and right sides of {target} to the bench so it cannot move. "
            "An assistant pushes {target} by hand toward the {push_dir}."
        ),
        "distractor_ev": (
            " A solid immovable iron wall bolted to the bench completely blocks the {wall_side} side of {target} so it cannot move {wall_side}, "
            "while the {open_side} side of {target} is open; meanwhile, {other} is blocked on its {open_side} side. "
            "An assistant pushes {target} by hand toward the {push_dir}."
        ),
    },
    {
        "id": "a1_disc_t1",
        "intro": "Along a smooth low-friction counter rest two {obj}s: {h1} and {h2}.",
        "barrier_ev": (
            " A fixed immovable concrete barrier anchored to the counter completely blocks the {wall_side} side of {target} so it cannot move {wall_side}, "
            "whereas the {open_side} side of {target} is clear. "
            "A clerk pushes {target} steadily toward the {push_dir}."
        ),
        "alt_move_ev": (
            " The counter is completely open on both sides of {target} with no obstacle in the way. "
            "A clerk pushes {target} steadily toward the {push_dir}."
        ),
        "alt_still_ev": (
            " Rigid immovable iron brackets pin both the left and right sides of {target} in place so it cannot move. "
            "A clerk pushes {target} steadily toward the {push_dir}."
        ),
        "distractor_ev": (
            " A fixed immovable concrete barrier anchored to the counter completely blocks the {wall_side} side of {target} so it cannot move {wall_side}, "
            "whereas the {open_side} side of {target} is clear; separately, {other} is blocked on its {open_side} side. "
            "A clerk pushes {target} steadily toward the {push_dir}."
        ),
    },
)

A1_DEV_TEMPLATES: Tuple[Dict[str, str], ...] = (
    {
        "id": "a1_dev_t0",
        "intro": "On a flat low-friction wooden table sit two {obj}s: {h1} and {h2}.",
        "barrier_ev": (
            " A bolted immovable steel wall completely blocks the {wall_side} side of {target} so it cannot move {wall_side}, "
            "while the {open_side} side of {target} is completely open. "
            "A worker pushes {target} firmly toward the {push_dir}."
        ),
        "alt_move_ev": (
            " Nothing obstructs either side of {target} along the flat table. "
            "A worker pushes {target} firmly toward the {push_dir}."
        ),
        "alt_still_ev": (
            " Two welded immovable stops immobilize both the left and right sides of {target} so it cannot move. "
            "A worker pushes {target} firmly toward the {push_dir}."
        ),
        "distractor_ev": (
            " A bolted immovable steel wall completely blocks the {wall_side} side of {target} so it cannot move {wall_side}, "
            "while the {open_side} side of {target} is completely open; in contrast, {other} is blocked on its {open_side} side. "
            "A worker pushes {target} firmly toward the {push_dir}."
        ),
    },
    {
        "id": "a1_dev_t1",
        "intro": "Across a smooth low-friction stone shelf stand two {obj}s: {h1} and {h2}.",
        "barrier_ev": (
            " A solid immovable granite wall completely blocks the {wall_side} side of {target} so it cannot move {wall_side}, "
            "whereas the {open_side} side of {target} is unobstructed. "
            "A helper pushes {target} directly toward the {push_dir}."
        ),
        "alt_move_ev": (
            " Clear open space extends past both sides of {target} on the shelf. "
            "A helper pushes {target} directly toward the {push_dir}."
        ),
        "alt_still_ev": (
            " Solid immovable masonry walls wedge both the left and right sides of {target} tight so it cannot move. "
            "A helper pushes {target} directly toward the {push_dir}."
        ),
        "distractor_ev": (
            " A solid immovable granite wall completely blocks the {wall_side} side of {target} so it cannot move {wall_side}, "
            "whereas the {open_side} side of {target} is unobstructed; meanwhile, {other} is blocked on its {open_side} side. "
            "A helper pushes {target} directly toward the {push_dir}."
        ),
    },
)

A1_CONF_TEMPLATES: Tuple[Dict[str, str], ...] = (
    {
        "id": "a1_conf_t0",
        "intro": "On a flat low-friction steel platform sit two {obj}s: {h1} and {h2}.",
        "barrier_ev": (
            " A rigid immovable concrete wall completely blocks the {wall_side} side of {target} so it cannot move {wall_side}, "
            "while the {open_side} side of {target} is open. "
            "An operator pushes {target} with one hand toward the {push_dir}."
        ),
        "alt_move_ev": (
            " Both the left and right sides of {target} are completely open on the platform. "
            "An operator pushes {target} with one hand toward the {push_dir}."
        ),
        "alt_still_ev": (
            " Locked immovable steel vices grip both the left and right sides of {target} firmly so it cannot move. "
            "An operator pushes {target} with one hand toward the {push_dir}."
        ),
        "distractor_ev": (
            " A rigid immovable concrete wall completely blocks the {wall_side} side of {target} so it cannot move {wall_side}, "
            "while the {open_side} side of {target} is open; meanwhile, {other} is blocked on its {open_side} side. "
            "An operator pushes {target} with one hand toward the {push_dir}."
        ),
    },
    {
        "id": "a1_conf_t1",
        "intro": "In an empty test hall on a smooth floor rest two {obj}s: {h1} and {h2}.",
        "barrier_ev": (
            " A fixed immovable iron barrier completely blocks the {wall_side} side of {target} so it cannot move {wall_side}, "
            "whereas the {open_side} side of {target} is clear. "
            "A staffer pushes {target} by hand toward the {push_dir}."
        ),
        "alt_move_ev": (
            " Wide unobstructed floor lies on both sides of {target} in the hall. "
            "A staffer pushes {target} by hand toward the {push_dir}."
        ),
        "alt_still_ev": (
            " Anchored immovable metal plates trap both the left and right sides of {target} motionless so it cannot move. "
            "A staffer pushes {target} by hand toward the {push_dir}."
        ),
        "distractor_ev": (
            " A fixed immovable iron barrier completely blocks the {wall_side} side of {target} so it cannot move {wall_side}, "
            "whereas the {open_side} side of {target} is clear; separately, {other} is blocked on its {open_side} side. "
            "A staffer pushes {target} by hand toward the {push_dir}."
        ),
    },
    {
        "id": "a1_conf_t2",
        "intro": "Along a polished low-friction slate track sit two {obj}s: {h1} and {h2}.",
        "barrier_ev": (
            " A heavy immovable bronze wall completely blocks the {wall_side} side of {target} so it cannot move {wall_side}, "
            "while the {open_side} side of {target} is free. "
            "A technician pushes {target} smoothly toward the {push_dir}."
        ),
        "alt_move_ev": (
            " The track is totally clear on both sides of {target} with no obstacles. "
            "A technician pushes {target} smoothly toward the {push_dir}."
        ),
        "alt_still_ev": (
            " Heavy immovable bronze bumpers lock both the left and right sides of {target} immobile so it cannot move. "
            "A technician pushes {target} smoothly toward the {push_dir}."
        ),
        "distractor_ev": (
            " A heavy immovable bronze wall completely blocks the {wall_side} side of {target} so it cannot move {wall_side}, "
            "while the {open_side} side of {target} is free; in contrast, {other} is blocked on its {open_side} side. "
            "A technician pushes {target} smoothly toward the {push_dir}."
        ),
    },
    {
        "id": "a1_conf_t3",
        "intro": "On a broad smooth oak deck stand two {obj}s: {h1} and {h2}.",
        "barrier_ev": (
            " A bolted immovable timber wall completely blocks the {wall_side} side of {target} so it cannot move {wall_side}, "
            "whereas the {open_side} side of {target} has open space. "
            "A crewman pushes {target} steadily toward the {push_dir}."
        ),
        "alt_move_ev": (
            " Open deck stretches freely past both sides of {target} with no obstacles. "
            "A crewman pushes {target} steadily toward the {push_dir}."
        ),
        "alt_still_ev": (
            " Bolted immovable timber walls block both the left and right sides of {target} completely so it cannot move. "
            "A crewman pushes {target} steadily toward the {push_dir}."
        ),
        "distractor_ev": (
            " A bolted immovable timber wall completely blocks the {wall_side} side of {target} so it cannot move {wall_side}, "
            "whereas the {open_side} side of {target} has open space; meanwhile, {other} is blocked on its {open_side} side. "
            "A crewman pushes {target} steadily toward the {push_dir}."
        ),
    },
)

# 32 fresh unrelated 3-way {A, B, C} prompts (disjoint from WP03-A0 unrelated prompts!)
A1_UNRELATED_3WAY_PROMPTS: Tuple[Dict[str, str], ...] = (
    {"id": "a1_u3_00", "prompt": "Which is a mammal? Reply with one letter only: A for a dolphin, B for a salmon, or C for a lizard.", "ans": "A"},
    {"id": "a1_u3_01", "prompt": "Which is a bird? Reply with one letter only: A for a frog, B for an eagle, or C for a crab.", "ans": "B"},
    {"id": "a1_u3_02", "prompt": "Which is a reptile? Reply with one letter only: A for a robin, B for a bear, or C for a crocodile.", "ans": "C"},
    {"id": "a1_u3_03", "prompt": "Which is a fruit? Reply with one letter only: A for an apple, B for granite, or C for copper.", "ans": "A"},
    {"id": "a1_u3_04", "prompt": "Which is a metal? Reply with one letter only: A for lettuce, B for titanium, or C for cotton.", "ans": "B"},
    {"id": "a1_u3_05", "prompt": "Which is a planet? Reply with one letter only: A for an oak, B for a river, or C for Jupiter.", "ans": "C"},
    {"id": "a1_u3_06", "prompt": "Which is a liquid at room temperature? Reply with one letter only: A for water, B for iron, or C for brick.", "ans": "A"},
    {"id": "a1_u3_07", "prompt": "Which is a gas at room temperature? Reply with one letter only: A for gold, B for oxygen, or C for glass.", "ans": "B"},
    {"id": "a1_u3_08", "prompt": "Which is a solid at room temperature? Reply with one letter only: A for helium, B for milk, or C for marble.", "ans": "C"},
    {"id": "a1_u3_09", "prompt": "Which is an ocean? Reply with one letter only: A for the Pacific, B for the Alps, or C for the Sahara.", "ans": "A"},
    {"id": "a1_u3_10", "prompt": "Which is a desert? Reply with one letter only: A for the Amazon, B for the Gobi, or C for the Atlantic.", "ans": "B"},
    {"id": "a1_u3_11", "prompt": "Which is a mountain range? Reply with one letter only: A for the Nile, B for the Baltic, or C for the Andes.", "ans": "C"},
    {"id": "a1_u3_12", "prompt": "Which is a prime number? Reply with one letter only: A for 13, B for 15, or C for 21.", "ans": "A"},
    {"id": "a1_u3_13", "prompt": "Which is an even number? Reply with one letter only: A for 17, B for 24, or C for 31.", "ans": "B"},
    {"id": "a1_u3_14", "prompt": "Which is a multiple of 10? Reply with one letter only: A for 23, B for 47, or C for 60.", "ans": "C"},
    {"id": "a1_u3_15", "prompt": "Which is a season? Reply with one letter only: A for autumn, B for Tuesday, or C for March.", "ans": "A"},
    {"id": "a1_u3_16", "prompt": "Which is a day of the week? Reply with one letter only: A for winter, B for Thursday, or C for July.", "ans": "B"},
    {"id": "a1_u3_17", "prompt": "Which is a month? Reply with one letter only: A for spring, B for Friday, or C for October.", "ans": "C"},
    {"id": "a1_u3_18", "prompt": "Which is a musical instrument? Reply with one letter only: A for a violin, B for a hammer, or C for a shovel.", "ans": "A"},
    {"id": "a1_u3_19", "prompt": "Which is a kitchen appliance? Reply with one letter only: A for a trumpet, B for a toaster, or C for a bicycle.", "ans": "B"},
    {"id": "a1_u3_20", "prompt": "Which is a vehicle? Reply with one letter only: A for a pillow, B for a spoon, or C for a submarine.", "ans": "C"},
    {"id": "a1_u3_21", "prompt": "Which has four sides? Reply with one letter only: A for a square, B for a triangle, or C for a circle.", "ans": "A"},
    {"id": "a1_u3_22", "prompt": "Which has three sides? Reply with one letter only: A for a pentagon, B for a triangle, or C for an octagon.", "ans": "B"},
    {"id": "a1_u3_23", "prompt": "Which has no straight sides? Reply with one letter only: A for a rectangle, B for a hexagon, or C for a circle.", "ans": "C"},
    {"id": "a1_u3_24", "prompt": "Which is a continent? Reply with one letter only: A for Africa, B for Paris, or C for Tokyo.", "ans": "A"},
    {"id": "a1_u3_25", "prompt": "Which is a capital city? Reply with one letter only: A for Europe, B for Ottawa, or C for Antarctica.", "ans": "B"},
    {"id": "a1_u3_26", "prompt": "Which is a currency? Reply with one letter only: A for Everest, B for Mercury, or C for the yen.", "ans": "C"},
    {"id": "a1_u3_27", "prompt": "Which organ pumps blood? Reply with one letter only: A for the heart, B for the elbow, or C for the fingernail.", "ans": "A"},
    {"id": "a1_u3_28", "prompt": "Which organ is used for breathing? Reply with one letter only: A for the kneecap, B for the lungs, or C for the tooth.", "ans": "B"},
    {"id": "a1_u3_29", "prompt": "Which sense uses the eyes? Reply with one letter only: A for taste, B for smell, or C for sight.", "ans": "C"},
    {"id": "a1_u3_30", "prompt": "Which is closer to Earth? Reply with one letter only: A for the Moon, B for Neptune, or C for Andromeda.", "ans": "A"},
    {"id": "a1_u3_31", "prompt": "Which is a primary color of light? Reply with one letter only: A for brown, B for blue, or C for gray.", "ans": "B"},
)


@dataclass(frozen=True)
class WP03A1PromptCell:
    cell_id: str
    family_id: str
    split: str  # "discovery" | "dev" | "confirmation"
    encoding: str  # "ABC" | "123" | "XYZ" | "ABC_NC"
    realization: str  # "barrier_opposite" | "open_or_clamped" | "distractor_role_rev"
    F: str  # "left" | "right" | "still"
    M: str  # "M0"|"M1"|"M2" or "N0"|"N1"|"N2"
    answer_token: str
    option_order: Tuple[str, str, str]
    template_id: str
    obj_noun: str
    handle_1: str
    handle_2: str
    pushed_handle: str
    wall_side: str  # "left" | "right" | "none" | "both"
    push_dir: str  # "left" | "right"
    intro_text: str
    evidence_text: str
    physical_prefix: str
    mapping_suffix: str
    user_prompt: str


@dataclass(frozen=True)
class WP03A1ScenarioFamily:
    family_id: str
    split: str
    encoding: str
    realization: str
    option_order: Tuple[str, str, str]
    template_id: str
    obj_noun: str
    handle_1: str
    handle_2: str
    pushed_handle: str
    still_push_dir: str
    cells: Dict[str, WP03A1PromptCell]  # key = f"{F}_{M}" for all 9 cells


def _make_a1_family(
    family_id: str,
    split: str,
    encoding: str,
    realization: str,
    option_order: Tuple[str, str, str],
    tmpl: Dict[str, str],
    obj_noun: str,
    h1: str,
    h2: str,
    pushed_handle: str,
    still_push_dir: str,
) -> WP03A1ScenarioFamily:
    map_tbl = ENCODING_TABLES[encoding]
    mapping_keys = tuple(map_tbl.keys())
    other_handle = h2 if pushed_handle == h1 else h1
    intro = tmpl["intro"].format(obj=obj_noun, h1=h1, h2=h2)

    if realization in ("barrier_opposite", "distractor_role_rev"):
        ev_key = "barrier_ev" if realization == "barrier_opposite" else "distractor_ev"
        phys_specs = {
            "left": ("right", "left", "left"),
            "right": ("left", "right", "right"),
            "still": (
                still_push_dir,
                "right" if still_push_dir == "left" else "left",
                still_push_dir,
            ),
        }
        ev_by_f = {
            f: tmpl[ev_key].format(
                wall_side=ws, open_side=os_, push_dir=pd, target=pushed_handle, other=other_handle
            )
            for f, (ws, os_, pd) in phys_specs.items()
        }
    elif realization == "open_or_clamped":
        phys_specs = {
            "left": ("none", "both", "left"),
            "right": ("none", "both", "right"),
            "still": ("both", "none", still_push_dir),
        }
        ev_by_f = {
            "left": tmpl["alt_move_ev"].format(target=pushed_handle, push_dir="left"),
            "right": tmpl["alt_move_ev"].format(target=pushed_handle, push_dir="right"),
            "still": tmpl["alt_still_ev"].format(target=pushed_handle, push_dir=still_push_dir),
        }
    else:
        raise ValueError(f"Unknown realization: {realization}")

    cells: Dict[str, WP03A1PromptCell] = {}
    for f in OUTCOMES:
        ws, _os, pd = phys_specs[f]
        ev_txt = ev_by_f[f]
        prefix = intro + ev_txt
        for m in mapping_keys:
            suffix = build_mapping_suffix(encoding, m, option_order=option_order)
            ans = map_tbl[m][f]
            cid = f"{family_id}_{f}_{m}"
            cells[f"{f}_{m}"] = WP03A1PromptCell(
                cell_id=cid,
                family_id=family_id,
                split=split,
                encoding=encoding,
                realization=realization,
                F=f,
                M=m,
                answer_token=ans,
                option_order=option_order,
                template_id=tmpl["id"],
                obj_noun=obj_noun,
                handle_1=h1,
                handle_2=h2,
                pushed_handle=pushed_handle,
                wall_side=ws,
                push_dir=pd,
                intro_text=intro,
                evidence_text=ev_txt,
                physical_prefix=prefix,
                mapping_suffix=suffix,
                user_prompt=prefix + suffix,
            )
    return WP03A1ScenarioFamily(
        family_id=family_id,
        split=split,
        encoding=encoding,
        realization=realization,
        option_order=option_order,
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
    encoding: str,
    realization: str,
    objects: Sequence[str],
    handles: Sequence[Tuple[str, str]],
    templates: Sequence[Dict[str, str]],
    n_families: int,
    vary_option_order: bool = True,
    id_prefix: Optional[str] = None,
) -> List[WP03A1ScenarioFamily]:
    fams: List[WP03A1ScenarioFamily] = []
    pfx = id_prefix or f"{split}_{encoding.lower()}_{realization[:4]}"
    for i in range(n_families):
        obj = objects[i % len(objects)]
        h1, h2 = handles[(i // 2) % len(handles)]
        tmpl = templates[i % len(templates)]
        # Alternate pushed handle (role reversal across families!)
        pushed = h1 if (i % 2 == 0) else h2
        # Balance both still push directions explicitly!
        still_dir = "left" if ((i // 2) % 2 == 0) else "right"
        opt_ord = OPTION_ORDERS[i % len(OPTION_ORDERS)] if vary_option_order else OPTION_ORDERS[0]
        fams.append(
            _make_a1_family(
                family_id=f"{pfx}_f{i:02d}",
                split=split,
                encoding=encoding,
                realization=realization,
                option_order=opt_ord,
                tmpl=tmpl,
                obj_noun=obj,
                h1=h1,
                h2=h2,
                pushed_handle=pushed,
                still_push_dir=still_dir,
            )
        )
    return fams


def same_token_donor_specs(
    F_base: str,
    M_base: str,
    encoding: str = "ABC",
) -> List[Tuple[str, str, str, str, str]]:
    """Return BOTH admissible same-token counterfactual donors for (F_base, M_base).

    Returns list of 2 tuples: (direction_label, F_donor, M_donor, T_F, T_M)
    where M_donor(F_donor) == M_base(F_base) == T, and T, T_F, T_M are all distinct!
    """
    tbl = ENCODING_TABLES[encoding]
    T = tbl[M_base][F_base]
    out: List[Tuple[str, str, str, str, str]] = []
    other_fs = [f for f in OUTCOMES if f != F_base]
    for idx, f_d in enumerate(other_fs, start=1):
        matches = [m for m, m_map in tbl.items() if m != M_base and m_map[f_d] == T]
        if len(matches) != 1:
            raise ValueError(
                f"Expected unique same-token donor for ({F_base},{M_base})->{f_d} in {encoding}, got {matches}"
            )
        m_d = matches[0]
        t_f = tbl[M_base][f_d]
        t_m = tbl[m_d][F_base]
        if len({T, t_f, t_m}) != 3:
            raise ValueError(f"Degenerate triple {(T, t_f, t_m)} for ({F_base},{M_base})->({f_d},{m_d})")
        out.append((f"dir_{idx}", f_d, m_d, t_f, t_m))
    return out


def locate_prompt_token_spans(
    tokenizer,
    cell: WP03A1PromptCell,
) -> Dict[str, Tuple[int, int]]:
    """Locate exact inclusive token spans (start, end) inside the chat-formatted prompt.

    Partitions all prompt tokens into:
      - `intro_span`: intro sentence tokens
      - `evidence_span`: physical barrier/push evidence sentence tokens (strictly pre-mapping)
      - `mapping_span`: mapping suffix tokens
      - `pre_mapping_last`: (idx, idx) final token of physical_prefix
      - `final_pos`: (S-1, S-1) final assistant-prompt token
    """
    full_str = format_chat_prompt(tokenizer, cell.user_prompt)
    ids_full = tokenizer.encode(full_str, add_special_tokens=False)
    S = len(ids_full)

    # Locate prefix boundaries via progressive chat-prompt encoding
    # Find user_prompt start inside full_str
    u_start_char = full_str.index(cell.user_prompt)
    prefix_before_user = full_str[:u_start_char]
    ids_before_user = tokenizer.encode(prefix_before_user, add_special_tokens=False)
    ids_through_intro = tokenizer.encode(
        prefix_before_user + cell.intro_text, add_special_tokens=False
    )
    ids_through_prefix = tokenizer.encode(
        prefix_before_user + cell.physical_prefix, add_special_tokens=False
    )
    ids_through_user = tokenizer.encode(
        prefix_before_user + cell.user_prompt, add_special_tokens=False
    )

    intro_start = len(ids_before_user)
    ev_start = len(ids_through_intro)
    ev_end = len(ids_through_prefix) - 1
    map_start = len(ids_through_prefix)
    map_end = len(ids_through_user) - 1

    # Verify exact BPE prefix alignment (no silent BPE boundary merge drift!)
    bpe_exact = (
        ids_full[:intro_start] == ids_before_user
        and ids_full[:ev_start] == ids_through_intro
        and ids_full[:map_start] == ids_through_prefix
        and ids_full[: map_end + 1] == ids_through_user
    )

    # Verify strict monotonic non-overlapping bounds
    if not (0 <= intro_start <= ev_start <= ev_end < map_start <= map_end < S):
        raise ValueError(
            f"Non-monotonic spans for {cell.cell_id}: "
            f"intro={intro_start}, ev=({ev_start},{ev_end}), map=({map_start},{map_end}), S={S}"
        )

    return {
        "intro_span": (intro_start, ev_start - 1),
        "evidence_span": (ev_start, ev_end),
        "mapping_span": (map_start, map_end),
        "pre_mapping_last": (ev_end, ev_end),
        "final_pos": (S - 1, S - 1),
        "seq_len": (S, S),
        "bpe_exact": (1 if bpe_exact else 0, 1),
    }


def make_in_context_mapping_query(cell: WP03A1PromptCell, query_outcome: str) -> Tuple[str, str]:
    """Independent mapping readout query using the exact same physical prefix & mapping suffix."""
    tbl = ENCODING_TABLES[cell.encoding][cell.M]
    noun = "digit" if cell.encoding == "123" else "letter"
    ans = tbl[query_outcome]
    prompt = (
        f"{cell.physical_prefix}{cell.mapping_suffix} "
        f"Ignore what actually happens physically and only check the rule: "
        f"which {noun} stands for '{OUTCOME_PHRASES[query_outcome]}'?"
    )
    return prompt, ans


def build_wp03_a1_dataset() -> Dict[str, object]:
    """Build complete WP03-A1 dataset with strictly disjoint splits and rich controls."""
    # Discovery (fit U_F, U_M, head ranking — NEVER touches confirmation)
    disc_abc = _build_split_families(
        "discovery", "ABC", "barrier_opposite",
        A1_DISC_OBJECTS, A1_DISC_HANDLES, A1_DISC_TEMPLATES, n_families=12,
        id_prefix="a1_disc_abc",
    )
    disc_alt = _build_split_families(
        "discovery", "ABC", "open_or_clamped",
        A1_DISC_OBJECTS, A1_DISC_HANDLES, A1_DISC_TEMPLATES, n_families=4,
        id_prefix="a1_disc_alt",
    )
    disc_dist = _build_split_families(
        "discovery", "ABC", "distractor_role_rev",
        A1_DISC_OBJECTS, A1_DISC_HANDLES, A1_DISC_TEMPLATES, n_families=4,
        id_prefix="a1_disc_dist",
    )
    disc_123 = _build_split_families(
        "discovery", "123", "barrier_opposite",
        A1_DISC_OBJECTS, A1_DISC_HANDLES, A1_DISC_TEMPLATES, n_families=4,
        id_prefix="a1_disc_123",
    )
    disc_xyz = _build_split_families(
        "discovery", "XYZ", "barrier_opposite",
        A1_DISC_OBJECTS, A1_DISC_HANDLES, A1_DISC_TEMPLATES, n_families=4,
        id_prefix="a1_disc_xyz",
    )
    disc_nc = _build_split_families(
        "discovery", "ABC_NC", "barrier_opposite",
        A1_DISC_OBJECTS, A1_DISC_HANDLES, A1_DISC_TEMPLATES, n_families=4,
        id_prefix="a1_disc_nc",
    )

    # Dev (verify competence, freeze head subsets / ranks / corruption site)
    dev_abc = _build_split_families(
        "dev", "ABC", "barrier_opposite",
        A1_DEV_OBJECTS, A1_DEV_HANDLES, A1_DEV_TEMPLATES, n_families=8,
        id_prefix="a1_dev_abc",
    )
    dev_alt = _build_split_families(
        "dev", "ABC", "open_or_clamped",
        A1_DEV_OBJECTS, A1_DEV_HANDLES, A1_DEV_TEMPLATES, n_families=4,
        id_prefix="a1_dev_alt",
    )
    dev_dist = _build_split_families(
        "dev", "ABC", "distractor_role_rev",
        A1_DEV_OBJECTS, A1_DEV_HANDLES, A1_DEV_TEMPLATES, n_families=4,
        id_prefix="a1_dev_dist",
    )

    # Confirmation (fresh held-out families, evaluated ONCE after freezing!)
    conf_abc = _build_split_families(
        "confirmation", "ABC", "barrier_opposite",
        A1_CONF_OBJECTS, A1_CONF_HANDLES, A1_CONF_TEMPLATES, n_families=16,
        id_prefix="a1_conf_abc",
    )
    conf_alt = _build_split_families(
        "confirmation", "ABC", "open_or_clamped",
        A1_CONF_OBJECTS, A1_CONF_HANDLES, A1_CONF_TEMPLATES, n_families=8,
        id_prefix="a1_conf_alt",
    )
    conf_dist = _build_split_families(
        "confirmation", "ABC", "distractor_role_rev",
        A1_CONF_OBJECTS, A1_CONF_HANDLES, A1_CONF_TEMPLATES, n_families=8,
        id_prefix="a1_conf_dist",
    )
    conf_nc = _build_split_families(
        "confirmation", "ABC_NC", "barrier_opposite",
        A1_CONF_OBJECTS, A1_CONF_HANDLES, A1_CONF_TEMPLATES, n_families=8,
        id_prefix="a1_conf_nc",
    )
    conf_123 = _build_split_families(
        "confirmation", "123", "barrier_opposite",
        A1_CONF_OBJECTS, A1_CONF_HANDLES, A1_CONF_TEMPLATES, n_families=8,
        id_prefix="a1_conf_123",
    )
    conf_xyz = _build_split_families(
        "confirmation", "XYZ", "barrier_opposite",
        A1_CONF_OBJECTS, A1_CONF_HANDLES, A1_CONF_TEMPLATES, n_families=8,
        id_prefix="a1_conf_xyz",
    )

    payload = {
        "discovery_abc": disc_abc,
        "discovery_alt": disc_alt,
        "discovery_dist": disc_dist,
        "discovery_123": disc_123,
        "discovery_xyz": disc_xyz,
        "discovery_nc": disc_nc,
        "dev_abc": dev_abc,
        "dev_alt": dev_alt,
        "dev_dist": dev_dist,
        "confirmation_abc": conf_abc,
        "confirmation_alt": conf_alt,
        "confirmation_dist": conf_dist,
        "confirmation_nc": conf_nc,
        "confirmation_123": conf_123,
        "confirmation_xyz": conf_xyz,
        "unrelated_3way": list(A1_UNRELATED_3WAY_PROMPTS),
    }
    return payload


def dataset_sha256(ds: Dict[str, object]) -> str:
    """Deterministic SHA-256 fingerprint of the entire WP03-A1 dataset."""
    serializable = {}
    for k, v in ds.items():
        if k == "unrelated_3way":
            serializable[k] = v
        else:
            serializable[k] = [asdict(f) for f in v]
    raw = json.dumps(serializable, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()
