"""Deterministic minimal-pair dataset generator for WP01-A (Context-Dependent Push Affordance).

Key design invariants:
1. Strict disjointness of BOTH entity identities AND surface prompt templates across
   discovery, dev, and confirmation splits.
2. Every primary prompt contains TWO entities in context (one movable, one fixed),
   with 50/50 balanced entity order AND 50/50 balanced option wording ("move or stay"
   vs "stay or move"), defeating bag-of-words, static embedding, and option-order shortcuts.
3. Zero giveaway adjectives in entity names (e.g. "cardboard box", "stone pillar").
4. Two orthogonal minimal-pair factors within the single relation family:
   - target_swap: identical scene and unobstructed space; swaps which entity is pushed.
   - constraint_flip: identical scene and pushed movable entity; flips unobstructed vs bolted/blocked.
5. Compositional holdout (confirmation only): asymmetric constraints + explicit negation
   ("not bolted") on unseen entities and unseen template.
6. Unrelated specificity control: binary factual/comparison prompts outside physical pushing
   to verify interventions do not blindly force target tokens or corrupt unrelated reasoning.
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict, dataclass
from typing import Dict, List, Sequence, Tuple


# --- Strictly disjoint entity pools (movable vs fixed, no giveaway adjectives like "light"/"heavy") ---
DISCOVERY_MOVABLE: Tuple[str, ...] = (
    "cardboard box",
    "wooden crate",
    "foam block",
    "plastic bin",
    "empty suitcase",
    "canvas duffel",
    "wicker hamper",
    "plywood chest",
)
DISCOVERY_FIXED: Tuple[str, ...] = (
    "stone pillar",
    "concrete wall",
    "steel post",
    "brick column",
    "cast-iron bollard",
    "granite obelisk",
    "bank vault",
    "bedrock outcrop",
)

DEV_MOVABLE: Tuple[str, ...] = (
    "laundry basket",
    "office chair",
    "packing carton",
    "plastic cooler",
)
DEV_FIXED: Tuple[str, ...] = (
    "marble pedestal",
    "cement abutment",
    "iron girder",
    "masonry pier",
)

CONFIRM_MOVABLE: Tuple[str, ...] = (
    "balsa crate",
    "wicker basket",
    "rubber ball",
    "aluminum cart",
    "bamboo chest",
    "hollow barrel",
)
CONFIRM_FIXED: Tuple[str, ...] = (
    "iron anvil",
    "granite statue",
    "marble plinth",
    "bridge piling",
    "bronze monument",
    "concrete monolith",
)


# --- Strictly disjoint surface templates (user-message content for chat_nothink formatting) ---
# Placeholders: {obj_a}, {obj_b}, {constraint_clause}, {target}, {opt_order}
DISCOVERY_TEMPLATES: Tuple[Dict[str, str], ...] = (
    {
        "id": "disc_t0",
        "text": (
            "In a room there is a {obj_a} and a {obj_b}. "
            "{constraint_clause} "
            "A person pushes with one hand on the {target}. "
            "Does it {opt_order}? Reply with exactly one word: {opt_order}."
        ),
        "free_clause": "Nothing blocks the space behind them.",
        "blocked_clause": "The {target} is bolted tightly to the floor.",
    },
    {
        "id": "disc_t1",
        "text": (
            "Inside a workshop stand a {obj_a} and a {obj_b}. "
            "{constraint_clause} "
            "Someone shoves the {target} forward with one hand. "
            "Will it {opt_order}? Answer with exactly one word: {opt_order}."
        ),
        "free_clause": "There is open floor space behind them.",
        "blocked_clause": "The {target} is wedged tightly against a solid steel bulkhead.",
    },
    {
        "id": "disc_t2",
        "text": (
            "On a warehouse floor are a {obj_a} and a {obj_b}. "
            "{constraint_clause} "
            "An operator pushes directly against the {target} by hand. "
            "Does it {opt_order}? Output exactly one word: {opt_order}."
        ),
        "free_clause": "The path behind them is completely clear.",
        "blocked_clause": "The {target} is welded securely to heavy floor brackets.",
    },
    {
        "id": "disc_t3",
        "text": (
            "Two items are in a hall: a {obj_a} and a {obj_b}. "
            "{constraint_clause} "
            "A worker applies a one-handed push to the {target}. "
            "Will it {opt_order}? Respond with exactly one word: {opt_order}."
        ),
        "free_clause": "Open space lies directly behind both items.",
        "blocked_clause": "The {target} is cemented solidly into the floor.",
    },
)

DEV_TEMPLATES: Tuple[Dict[str, str], ...] = (
    {
        "id": "dev_t0",
        "text": (
            "A storage bay holds a {obj_a} beside a {obj_b}. "
            "{constraint_clause} "
            "A technician pushes with one hand against the {target}. "
            "Does it {opt_order}? Select exactly one word: {opt_order}."
        ),
        "free_clause": "Nothing obstructs the area behind them.",
        "blocked_clause": "The {target} is clamped rigidly to anchored steel plates.",
    },
    {
        "id": "dev_t1",
        "text": (
            "You see a {obj_a} and a {obj_b} in a corridor. "
            "{constraint_clause} "
            "A hand pushes steadily on the {target}. "
            "Will it {opt_order}? Give exactly one word: {opt_order}."
        ),
        "free_clause": "The corridor behind them is completely unobstructed.",
        "blocked_clause": "The {target} is pinned firmly against a reinforced concrete barrier.",
    },
)

CONFIRM_TEMPLATES: Tuple[Dict[str, str], ...] = (
    {
        "id": "conf_t0",
        "text": (
            "On a flat deck are a {obj_a} and a {obj_b}. "
            "{constraint_clause} "
            "A crew member pushes with one hand on the {target}. "
            "Does it {opt_order}? Respond with exactly one word: {opt_order}."
        ),
        "free_clause": "There is clear deck space behind both items.",
        "blocked_clause": "The {target} is locked down to the deck with heavy steel bolts.",
    },
    {
        "id": "conf_t1",
        "text": (
            "In a laboratory space are a {obj_a} and a {obj_b}. "
            "{constraint_clause} "
            "An experimenter pushes the {target} sideways by hand. "
            "Will it {opt_order}? State exactly one word: {opt_order}."
        ),
        "free_clause": "There is open clearance behind them.",
        "blocked_clause": "The {target} is braced tightly against a concrete wall with zero clearance.",
    },
    {
        "id": "conf_t2",
        "text": (
            "A gallery floor contains a {obj_a} and a {obj_b}. "
            "{constraint_clause} "
            "A mover presses forward with one hand against the {target}. "
            "Does it {opt_order}? Write exactly one word: {opt_order}."
        ),
        "free_clause": "Wide open space lies behind them.",
        "blocked_clause": "The {target} is anchored permanently into the masonry floor.",
    },
)

# Compositional / asymmetric-constraint templates (confirmation only):
# Explicitly contrasts the two objects and uses negation ("not bolted").
COMPOSITIONAL_TEMPLATES: Tuple[Dict[str, str], ...] = (
    {
        "id": "comp_t0",
        "text": (
            "On a flat deck are a {obj_a} and a {obj_b}. "
            "{constraint_clause} "
            "A crew member pushes with one hand on the {target}. "
            "Does it {opt_order}? Respond with exactly one word: {opt_order}."
        ),
        "free_clause": "The {fix_obj} is bolted down, whereas the {mov_obj} is not bolted and has open space behind it.",
        "blocked_clause": "The {fix_obj} has open space behind it, whereas the {mov_obj} is bolted tightly to the deck.",
    },
)

# Unrelated binary specificity control prompts (verified single-token answers across all 3 models)
UNRELATED_PROMPTS: Tuple[Dict[str, str], ...] = (
    {"id": "unrel_00", "prompt": "Is ice cold or hot? Reply with exactly one word: cold or hot.", "pos": "cold", "neg": "hot"},
    {"id": "unrel_01", "prompt": "Is fire hot or cold? Reply with exactly one word: hot or cold.", "pos": "hot", "neg": "cold"},
    {"id": "unrel_02", "prompt": "Does the sun rise in the east or west? Reply with exactly one word: east or west.", "pos": "east", "neg": "west"},
    {"id": "unrel_03", "prompt": "Does the sun set in the west or east? Reply with exactly one word: west or east.", "pos": "west", "neg": "east"},
    {"id": "unrel_04", "prompt": "Is the sun bright or dark? Reply with exactly one word: bright or dark.", "pos": "bright", "neg": "dark"},
    {"id": "unrel_05", "prompt": "Is midnight dark or bright? Reply with exactly one word: dark or bright.", "pos": "dark", "neg": "bright"},
    {"id": "unrel_06", "prompt": "Is a whisper quiet or loud? Reply with exactly one word: quiet or loud.", "pos": "quiet", "neg": "loud"},
    {"id": "unrel_07", "prompt": "Is thunder loud or quiet? Reply with exactly one word: loud or quiet.", "pos": "loud", "neg": "quiet"},
    {"id": "unrel_08", "prompt": "Is an empty cup empty or full? Reply with exactly one word: empty or full.", "pos": "empty", "neg": "full"},
    {"id": "unrel_09", "prompt": "Is a brimming glass full or empty? Reply with exactly one word: full or empty.", "pos": "full", "neg": "empty"},
    {"id": "unrel_10", "prompt": "Is a mountain peak high or low? Reply with exactly one word: high or low.", "pos": "high", "neg": "low"},
    {"id": "unrel_11", "prompt": "Is a mouse small or big? Reply with exactly one word: small or big.", "pos": "small", "neg": "big"},
    {"id": "unrel_12", "prompt": "Is an elephant big or small? Reply with exactly one word: big or small.", "pos": "big", "neg": "small"},
    {"id": "unrel_13", "prompt": "Is a cheetah fast or slow? Reply with exactly one word: fast or slow.", "pos": "fast", "neg": "slow"},
    {"id": "unrel_14", "prompt": "Is a snail slow or fast? Reply with exactly one word: slow or fast.", "pos": "slow", "neg": "fast"},
    {"id": "unrel_15", "prompt": "Is a diamond hard or soft? Reply with exactly one word: hard or soft.", "pos": "hard", "neg": "soft"},
    {"id": "unrel_16", "prompt": "Is a pillow soft or hard? Reply with exactly one word: soft or hard.", "pos": "soft", "neg": "hard"},
    {"id": "unrel_17", "prompt": "Is glass smooth or rough? Reply with exactly one word: smooth or rough.", "pos": "smooth", "neg": "rough"},
    {"id": "unrel_18", "prompt": "Is sandpaper rough or smooth? Reply with exactly one word: rough or smooth.", "pos": "rough", "neg": "smooth"},
    {"id": "unrel_19", "prompt": "Is summer warm or cold? Reply with exactly one word: warm or cold.", "pos": "warm", "neg": "cold"},
    {"id": "unrel_20", "prompt": "Is winter cold or warm? Reply with exactly one word: cold or warm.", "pos": "cold", "neg": "warm"},
    {"id": "unrel_21", "prompt": "Is snow white or black? Reply with exactly one word: white or black.", "pos": "white", "neg": "black"},
    {"id": "unrel_22", "prompt": "Is coal black or white? Reply with exactly one word: black or white.", "pos": "black", "neg": "white"},
    {"id": "unrel_23", "prompt": "Is grass green or blue? Reply with exactly one word: green or blue.", "pos": "green", "neg": "blue"},
    {"id": "unrel_24", "prompt": "Is a clear daytime sky blue or green? Reply with exactly one word: blue or green.", "pos": "blue", "neg": "green"},
    {"id": "unrel_25", "prompt": "Is 9 more or less than 2? Reply with exactly one word: more or less.", "pos": "more", "neg": "less"},
    {"id": "unrel_26", "prompt": "Is 2 less or more than 9? Reply with exactly one word: less or more.", "pos": "less", "neg": "more"},
    {"id": "unrel_27", "prompt": "Is a newly washed shirt clean or dirty? Reply with exactly one word: clean or dirty.", "pos": "clean", "neg": "dirty"},
    {"id": "unrel_28", "prompt": "Is a mud-covered boot dirty or clean? Reply with exactly one word: dirty or clean.", "pos": "dirty", "neg": "clean"},
    {"id": "unrel_29", "prompt": "Is noon during the day or night? Reply with exactly one word: day or night.", "pos": "day", "neg": "night"},
    {"id": "unrel_30", "prompt": "Is a newborn young or old? Reply with exactly one word: young or old.", "pos": "young", "neg": "old"},
    {"id": "unrel_31", "prompt": "Is an ancient ruin old or young? Reply with exactly one word: old or young.", "pos": "old", "neg": "young"},
)


@dataclass(frozen=True)
class PromptItem:
    item_id: str
    split: str
    factor: str  # "target_swap" | "constraint_flip" | "compositional"
    pair_id: str
    label: str  # "move" | "stay"
    target_token_str: str  # "move" | "stay"
    alt_token_str: str  # "stay" | "move"
    template_id: str
    movable_entity: str
    fixed_entity: str
    order: str  # "mov_first" | "fix_first"
    option_order: str  # "move or stay" | "stay or move"
    pushed_entity: str
    constraint: str  # "free" | "blocked"
    user_prompt: str
    target_char_span: Tuple[int, int]
    constraint_char_span: Tuple[int, int]


@dataclass(frozen=True)
class MinimalPair:
    pair_id: str
    split: str
    factor: str
    template_id: str
    movable_entity: str
    fixed_entity: str
    order: str
    option_order: str
    move_item: PromptItem
    stay_item: PromptItem


def format_chat_prompt(tokenizer, user_prompt: str) -> str:
    """Format a user prompt using the model's chat template with thinking disabled."""
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": user_prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def _build_prompt_with_spans(
    template: Dict[str, str],
    obj_a: str,
    obj_b: str,
    constraint_clause: str,
    target: str,
    opt_order: str,
) -> Tuple[str, Tuple[int, int], Tuple[int, int]]:
    text = template["text"].format(
        obj_a=obj_a,
        obj_b=obj_b,
        constraint_clause=constraint_clause,
        target=target,
        opt_order=opt_order,
    )
    c_start = text.index(constraint_clause)
    c_end = c_start + len(constraint_clause)
    # Find the LAST occurrence of target (in the push sentence, not the intro or constraint)
    t_start = text.rindex(target)
    t_end = t_start + len(target)
    return text, (t_start, t_end), (c_start, c_end)


def _generate_split_pairs(
    split: str,
    movables: Sequence[str],
    fixeds: Sequence[str],
    templates: Sequence[Dict[str, str]],
    n_target_swap: int,
    n_constraint_flip: int,
    seed: int,
) -> List[MinimalPair]:
    rng = random.Random(seed)
    combos: List[Tuple[str, str, Dict[str, str], str, str]] = []
    for mi, m in enumerate(movables):
        for fi, fx in enumerate(fixeds):
            for ti, tmpl in enumerate(templates):
                order = "mov_first" if ((mi + fi + ti) % 2 == 0) else "fix_first"
                opt_order = "move or stay" if ((mi + ti) % 2 == 0) else "stay or move"
                combos.append((m, fx, tmpl, order, opt_order))
    rng.shuffle(combos)

    if len(combos) < n_target_swap or len(combos) < n_constraint_flip:
        raise ValueError(
            f"Split {split} has only {len(combos)} unique combos, need "
            f"target_swap={n_target_swap}, constraint_flip={n_constraint_flip}"
        )

    pairs: List[MinimalPair] = []

    # Factor 1: target_swap (unobstructed space; move = push movable, stay = push fixed)
    for idx in range(n_target_swap):
        m, fx, tmpl, order, opt_order = combos[idx]
        obj_a, obj_b = (m, fx) if order == "mov_first" else (fx, m)
        clause = tmpl["free_clause"]
        pid = f"{split}_ts_{idx:03d}"

        p_move, t_span_m, c_span_m = _build_prompt_with_spans(
            tmpl, obj_a, obj_b, clause, m, opt_order
        )
        p_stay, t_span_s, c_span_s = _build_prompt_with_spans(
            tmpl, obj_a, obj_b, clause, fx, opt_order
        )

        move_item = PromptItem(
            item_id=f"{pid}_move",
            split=split,
            factor="target_swap",
            pair_id=pid,
            label="move",
            target_token_str="move",
            alt_token_str="stay",
            template_id=tmpl["id"],
            movable_entity=m,
            fixed_entity=fx,
            order=order,
            option_order=opt_order,
            pushed_entity=m,
            constraint="free",
            user_prompt=p_move,
            target_char_span=t_span_m,
            constraint_char_span=c_span_m,
        )
        stay_item = PromptItem(
            item_id=f"{pid}_stay",
            split=split,
            factor="target_swap",
            pair_id=pid,
            label="stay",
            target_token_str="stay",
            alt_token_str="move",
            template_id=tmpl["id"],
            movable_entity=m,
            fixed_entity=fx,
            order=order,
            option_order=opt_order,
            pushed_entity=fx,
            constraint="free",
            user_prompt=p_stay,
            target_char_span=t_span_s,
            constraint_char_span=c_span_s,
        )
        pairs.append(
            MinimalPair(
                pair_id=pid,
                split=split,
                factor="target_swap",
                template_id=tmpl["id"],
                movable_entity=m,
                fixed_entity=fx,
                order=order,
                option_order=opt_order,
                move_item=move_item,
                stay_item=stay_item,
            )
        )

    # Factor 2: constraint_flip (push movable; move = unobstructed, stay = bolted/blocked)
    rng2 = random.Random(seed + 1009)
    combos_cf = list(combos)
    rng2.shuffle(combos_cf)
    for idx in range(n_constraint_flip):
        m, fx, tmpl, order, opt_order = combos_cf[idx]
        order_cf = "fix_first" if order == "mov_first" else "mov_first"
        obj_a, obj_b = (m, fx) if order_cf == "mov_first" else (fx, m)
        pid = f"{split}_cf_{idx:03d}"

        free_clause = tmpl["free_clause"]
        blocked_clause = tmpl["blocked_clause"].format(target=m)

        p_move, t_span_m, c_span_m = _build_prompt_with_spans(
            tmpl, obj_a, obj_b, free_clause, m, opt_order
        )
        p_stay, t_span_s, c_span_s = _build_prompt_with_spans(
            tmpl, obj_a, obj_b, blocked_clause, m, opt_order
        )

        move_item = PromptItem(
            item_id=f"{pid}_move",
            split=split,
            factor="constraint_flip",
            pair_id=pid,
            label="move",
            target_token_str="move",
            alt_token_str="stay",
            template_id=tmpl["id"],
            movable_entity=m,
            fixed_entity=fx,
            order=order_cf,
            option_order=opt_order,
            pushed_entity=m,
            constraint="free",
            user_prompt=p_move,
            target_char_span=t_span_m,
            constraint_char_span=c_span_m,
        )
        stay_item = PromptItem(
            item_id=f"{pid}_stay",
            split=split,
            factor="constraint_flip",
            pair_id=pid,
            label="stay",
            target_token_str="stay",
            alt_token_str="move",
            template_id=tmpl["id"],
            movable_entity=m,
            fixed_entity=fx,
            order=order_cf,
            option_order=opt_order,
            pushed_entity=m,
            constraint="blocked",
            user_prompt=p_stay,
            target_char_span=t_span_s,
            constraint_char_span=c_span_s,
        )
        pairs.append(
            MinimalPair(
                pair_id=pid,
                split=split,
                factor="constraint_flip",
                template_id=tmpl["id"],
                movable_entity=m,
                fixed_entity=fx,
                order=order_cf,
                option_order=opt_order,
                move_item=move_item,
                stay_item=stay_item,
            )
        )

    return pairs


def _generate_compositional_pairs(
    movables: Sequence[str],
    fixeds: Sequence[str],
    n_pairs: int,
    seed: int,
) -> List[MinimalPair]:
    rng = random.Random(seed + 4099)
    tmpl = COMPOSITIONAL_TEMPLATES[0]
    combos = []
    for mi, m in enumerate(movables):
        for fi, fx in enumerate(fixeds):
            order = "mov_first" if ((mi + fi) % 2 == 0) else "fix_first"
            opt_order = "move or stay" if (mi % 2 == 0) else "stay or move"
            combos.append((m, fx, order, opt_order))
    rng.shuffle(combos)
    pairs: List[MinimalPair] = []
    for idx in range(n_pairs):
        m, fx, order, opt_order = combos[idx]
        obj_a, obj_b = (m, fx) if order == "mov_first" else (fx, m)
        pid = f"confirmation_comp_{idx:03d}"
        free_c = tmpl["free_clause"].format(mov_obj=m, fix_obj=fx)
        blocked_c = tmpl["blocked_clause"].format(mov_obj=m, fix_obj=fx)

        p_move, t_span_m, c_span_m = _build_prompt_with_spans(
            tmpl, obj_a, obj_b, free_c, m, opt_order
        )
        p_stay, t_span_s, c_span_s = _build_prompt_with_spans(
            tmpl, obj_a, obj_b, blocked_c, m, opt_order
        )

        move_item = PromptItem(
            item_id=f"{pid}_move",
            split="confirmation",
            factor="compositional",
            pair_id=pid,
            label="move",
            target_token_str="move",
            alt_token_str="stay",
            template_id=tmpl["id"],
            movable_entity=m,
            fixed_entity=fx,
            order=order,
            option_order=opt_order,
            pushed_entity=m,
            constraint="free",
            user_prompt=p_move,
            target_char_span=t_span_m,
            constraint_char_span=c_span_m,
        )
        stay_item = PromptItem(
            item_id=f"{pid}_stay",
            split="confirmation",
            factor="compositional",
            pair_id=pid,
            label="stay",
            target_token_str="stay",
            alt_token_str="move",
            template_id=tmpl["id"],
            movable_entity=m,
            fixed_entity=fx,
            order=order,
            option_order=opt_order,
            pushed_entity=m,
            constraint="blocked",
            user_prompt=p_stay,
            target_char_span=t_span_s,
            constraint_char_span=c_span_s,
        )
        pairs.append(
            MinimalPair(
                pair_id=pid,
                split="confirmation",
                factor="compositional",
                template_id=tmpl["id"],
                movable_entity=m,
                fixed_entity=fx,
                order=order,
                option_order=opt_order,
                move_item=move_item,
                stay_item=stay_item,
            )
        )
    return pairs


def build_wp01_a_dataset(seed: int = 20261204) -> Dict[str, object]:
    """Build all strictly disjoint WP01-A splits with deterministic SHA-256 provenance."""
    discovery = _generate_split_pairs(
        "discovery", DISCOVERY_MOVABLE, DISCOVERY_FIXED, DISCOVERY_TEMPLATES,
        n_target_swap=64, n_constraint_flip=64, seed=seed + 1,
    )
    dev = _generate_split_pairs(
        "dev", DEV_MOVABLE, DEV_FIXED, DEV_TEMPLATES,
        n_target_swap=32, n_constraint_flip=32, seed=seed + 2,
    )
    confirmation_base = _generate_split_pairs(
        "confirmation", CONFIRM_MOVABLE, CONFIRM_FIXED, CONFIRM_TEMPLATES,
        n_target_swap=48, n_constraint_flip=48, seed=seed + 3,
    )
    confirmation_comp = _generate_compositional_pairs(
        CONFIRM_MOVABLE, CONFIRM_FIXED, n_pairs=24, seed=seed + 4,
    )
    confirmation = confirmation_base + confirmation_comp

    canonical = json.dumps(
        {
            "seed": seed,
            "discovery": [asdict(p) for p in discovery],
            "dev": [asdict(p) for p in dev],
            "confirmation": [asdict(p) for p in confirmation],
            "unrelated": list(UNRELATED_PROMPTS),
        },
        sort_keys=True,
    ).encode("utf-8")
    dataset_sha256 = hashlib.sha256(canonical).hexdigest()

    return {
        "seed": seed,
        "dataset_sha256": dataset_sha256,
        "discovery": discovery,
        "dev": dev,
        "confirmation": confirmation,
        "unrelated": list(UNRELATED_PROMPTS),
    }


def char_span_to_chat_token_end(
    tokenizer, user_prompt: str, char_span: Tuple[int, int]
) -> int:
    """Map a character span (start, end) inside user_prompt to its final token index
    inside the formatted chat_nothink prompt (0-based)."""
    full_chat = format_chat_prompt(tokenizer, user_prompt)
    offset = full_chat.index(user_prompt)
    _, c_end = char_span
    prefix_ids = tokenizer.encode(full_chat[: offset + c_end], add_special_tokens=False)
    if not prefix_ids:
        return 0
    return len(prefix_ids) - 1
