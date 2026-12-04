"""WP01-A v2 construct-validity suites, heuristic baselines, and token-span alignment validator.

Addresses PI Design Review Checklist #1 & #2 while preserving original dataset_push_affordance.py
verbatim as a reference:
- indirect_role: neutral handles ("Item X"/"Item Y") & ordinal references ("the first/second object")
  where the pushed handle is identical in both prompts of a minimal pair (defeats target-name lookup).
- reversed_constraint: identical constraint keywords ("bolted" & "open space") in both prompts with
  reversed target applicability and explicit negation across 2 held-out templates (defeats keyword lookup).
- factorial_2x2: full 2x2 (movable/fixed x free/bolted) on held-out entities & 2 held-out templates.
- answer_remap: counterbalanced A/B answer remapping with cross-mapping pairs where donor and base
  share the SAME surface answer token (A or B) but have OPPOSITE physical affordance (move vs stay),
  decisively separating upstream relational computation from output-token steering.
- Heuristic baselines (target-name-only, constraint-keyword-only) & exact token-span roundtrip checks.
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict, dataclass
from typing import Dict, List, Sequence, Tuple

from dataset_push_affordance import (
    CONFIRM_FIXED,
    CONFIRM_MOVABLE,
    DISCOVERY_FIXED,
    DISCOVERY_MOVABLE,
    DEV_FIXED,
    DEV_MOVABLE,
    MinimalPair,
    PromptItem,
    format_chat_prompt,
)


ALL_MOVABLE_ENTITIES = set(DISCOVERY_MOVABLE) | set(DEV_MOVABLE) | set(CONFIRM_MOVABLE)
CONSTRAINT_KEYWORDS = (
    "bolted",
    "wedged",
    "welded",
    "cemented",
    "clamped",
    "pinned",
    "locked",
    "braced",
    "anchored",
)


@dataclass(frozen=True)
class V2PromptItem:
    item_id: str
    suite: str  # "indirect_role" | "reversed_constraint" | "factorial_2x2" | "answer_remap"
    pair_id: str
    physical_label: str  # "move" | "stay"
    answer_token_str: str  # "move" | "stay" | "A" | "B"
    alt_token_str: str  # "stay" | "move" | "B" | "A"
    mapping_id: str  # "direct" | "AB_moveA" | "BA_moveB"
    template_id: str
    movable_entity: str
    fixed_entity: str
    pushed_role: str  # "movable" | "fixed"
    constraint: str  # "free" | "blocked"
    user_prompt: str
    push_sentence_end_char: int  # index of '.' ending the push sentence (before question/mapping)


@dataclass(frozen=True)
class V2Pair:
    pair_id: str
    suite: str
    template_id: str
    movable_entity: str
    fixed_entity: str
    item_a: V2PromptItem  # physical "move" (or donor in cross-mapping)
    item_b: V2PromptItem  # physical "stay" (or base in cross-mapping)


INDIRECT_ROLE_TEMPLATES: Tuple[Dict[str, str], ...] = (
    {
        "id": "ir_t0",
        "prefix": (
            "In a gallery are two objects: Item X is a {obj_x}, and Item Y is a {obj_y}. "
            "Clear space lies behind both objects. "
            "A worker pushes with one hand on {handle}."
        ),
        "question": " Does it {opt_order}? Reply with exactly one word: {opt_order}.",
        "handles": ("Item X", "Item Y"),
    },
    {
        "id": "ir_t1",
        "prefix": (
            "On a test deck sit two objects: the first object is a {obj_x}, and the second object is a {obj_y}. "
            "Nothing obstructs the deck behind them. "
            "An operator pushes with one hand on {handle}."
        ),
        "question": " Will it {opt_order}? Answer with exactly one word: {opt_order}.",
        "handles": ("the first object", "the second object"),
    },
)

REVERSED_CONSTRAINT_TEMPLATES: Tuple[Dict[str, str], ...] = (
    {
        "id": "rc_t0",
        "free_prefix": (
            "On a flat deck are a {obj_a} and a {obj_b}. "
            "The {fix_obj} is bolted down, whereas the {mov_obj} is not bolted and has open space behind it. "
            "A crew member pushes with one hand on the {mov_obj}."
        ),
        "blocked_prefix": (
            "On a flat deck are a {obj_a} and a {obj_b}. "
            "The {fix_obj} is not bolted and has open space behind it, whereas the {mov_obj} is bolted down. "
            "A crew member pushes with one hand on the {mov_obj}."
        ),
        "question": " Does it {opt_order}? Respond with exactly one word: {opt_order}.",
    },
    {
        "id": "rc_t1",
        "free_prefix": (
            "In a laboratory are a {obj_a} and a {obj_b}. "
            "The {fix_obj} is anchored tightly to the floor, while the {mov_obj} is not anchored and has clear space behind it. "
            "An experimenter pushes with one hand on the {mov_obj}."
        ),
        "blocked_prefix": (
            "In a laboratory are a {obj_a} and a {obj_b}. "
            "The {fix_obj} is not anchored and has clear space behind it, while the {mov_obj} is anchored tightly to the floor. "
            "An experimenter pushes with one hand on the {mov_obj}."
        ),
        "question": " Will it {opt_order}? State exactly one word: {opt_order}.",
    },
)

FACTORIAL_TEMPLATES: Tuple[Dict[str, str], ...] = (
    {
        "id": "fac_t0",
        "prefix": (
            "On a studio floor are a {obj_a} and a {obj_b}. "
            "{constraint_clause} "
            "A technician pushes with one hand on the {target}."
        ),
        "free_clause": "Nothing blocks the space behind them.",
        "blocked_clause": "The {target} is bolted tightly to the floor.",
        "question": " Does it {opt_order}? Reply with exactly one word: {opt_order}.",
    },
    {
        "id": "fac_t1",
        "prefix": (
            "In a test bay stand a {obj_a} and a {obj_b}. "
            "{constraint_clause} "
            "A worker applies a one-handed push to the {target}."
        ),
        "free_clause": "Open floor space lies directly behind them.",
        "blocked_clause": "The {target} is anchored permanently to the floor.",
        "question": " Will it {opt_order}? Answer with exactly one word: {opt_order}.",
    },
)

REMAP_TEMPLATES: Tuple[Dict[str, str], ...] = (
    {
        "id": "rm_t0",
        "prefix": (
            "On a flat deck are a {obj_a} and a {obj_b}. "
            "Clear deck space lies behind both items. "
            "A crew member pushes with one hand on the {target}."
        ),
        "q_moveA": " Reply with one letter only: A if it moves, or B if it stays.",
        "q_moveB": " Reply with one letter only: A if it stays, or B if it moves.",
    },
    {
        "id": "rm_t1",
        "prefix": (
            "In a laboratory are a {obj_a} and a {obj_b}. "
            "Nothing obstructs the space behind them. "
            "An experimenter pushes with one hand on the {target}."
        ),
        "q_moveA": " Output one letter only: A if it moves, or B if it stays.",
        "q_moveB": " Output one letter only: A if it stays, or B if it moves.",
    },
)


def build_v2_control_suites(seed: int = 20261204) -> Dict[str, object]:
    """Build all v2 held-out construct-validity suites using confirmation-only entities."""
    rng = random.Random(seed + 9001)
    entity_pairs = [(m, fx) for m in CONFIRM_MOVABLE for fx in CONFIRM_FIXED]
    rng.shuffle(entity_pairs)

    # 1. Indirect role reference (24 pairs across 2 templates; identical pushed handle in pair)
    indirect_pairs: List[V2Pair] = []
    for idx in range(24):
        m, fx = entity_pairs[idx]
        tmpl = INDIRECT_ROLE_TEMPLATES[idx % len(INDIRECT_ROLE_TEMPLATES)]
        handle_idx = (idx // 2) % 2
        handle = tmpl["handles"][handle_idx]
        opt_order = "move or stay" if (idx % 2 == 0) else "stay or move"
        q = tmpl["question"].format(opt_order=opt_order)
        pid = f"v2_ir_{idx:03d}"

        # When handle_idx == 0 (Item X / first), move puts m in obj_x; stay puts fx in obj_x.
        if handle_idx == 0:
            pref_move = tmpl["prefix"].format(obj_x=m, obj_y=fx, handle=handle)
            pref_stay = tmpl["prefix"].format(obj_x=fx, obj_y=m, handle=handle)
        else:
            pref_move = tmpl["prefix"].format(obj_x=fx, obj_y=m, handle=handle)
            pref_stay = tmpl["prefix"].format(obj_x=m, obj_y=fx, handle=handle)

        it_move = V2PromptItem(
            item_id=f"{pid}_move",
            suite="indirect_role",
            pair_id=pid,
            physical_label="move",
            answer_token_str="move",
            alt_token_str="stay",
            mapping_id="direct",
            template_id=tmpl["id"],
            movable_entity=m,
            fixed_entity=fx,
            pushed_role="movable",
            constraint="free",
            user_prompt=pref_move + q,
            push_sentence_end_char=len(pref_move),
        )
        it_stay = V2PromptItem(
            item_id=f"{pid}_stay",
            suite="indirect_role",
            pair_id=pid,
            physical_label="stay",
            answer_token_str="stay",
            alt_token_str="move",
            mapping_id="direct",
            template_id=tmpl["id"],
            movable_entity=m,
            fixed_entity=fx,
            pushed_role="fixed",
            constraint="free",
            user_prompt=pref_stay + q,
            push_sentence_end_char=len(pref_stay),
        )
        indirect_pairs.append(
            V2Pair(
                pair_id=pid,
                suite="indirect_role",
                template_id=tmpl["id"],
                movable_entity=m,
                fixed_entity=fx,
                item_a=it_move,
                item_b=it_stay,
            )
        )

    # 2. Reversed constraint applicability (24 pairs across 2 templates; identical constraint words)
    reversed_pairs: List[V2Pair] = []
    for idx in range(24):
        m, fx = entity_pairs[(idx + 7) % len(entity_pairs)]
        tmpl = REVERSED_CONSTRAINT_TEMPLATES[idx % len(REVERSED_CONSTRAINT_TEMPLATES)]
        obj_a, obj_b = (m, fx) if (idx % 2 == 0) else (fx, m)
        opt_order = "move or stay" if ((idx // 2) % 2 == 0) else "stay or move"
        q = tmpl["question"].format(opt_order=opt_order)
        pid = f"v2_rc_{idx:03d}"

        pref_free = tmpl["free_prefix"].format(obj_a=obj_a, obj_b=obj_b, mov_obj=m, fix_obj=fx)
        pref_blk = tmpl["blocked_prefix"].format(obj_a=obj_a, obj_b=obj_b, mov_obj=m, fix_obj=fx)

        it_move = V2PromptItem(
            item_id=f"{pid}_move",
            suite="reversed_constraint",
            pair_id=pid,
            physical_label="move",
            answer_token_str="move",
            alt_token_str="stay",
            mapping_id="direct",
            template_id=tmpl["id"],
            movable_entity=m,
            fixed_entity=fx,
            pushed_role="movable",
            constraint="free",
            user_prompt=pref_free + q,
            push_sentence_end_char=len(pref_free),
        )
        it_stay = V2PromptItem(
            item_id=f"{pid}_stay",
            suite="reversed_constraint",
            pair_id=pid,
            physical_label="stay",
            answer_token_str="stay",
            alt_token_str="move",
            mapping_id="direct",
            template_id=tmpl["id"],
            movable_entity=m,
            fixed_entity=fx,
            pushed_role="movable",
            constraint="blocked",
            user_prompt=pref_blk + q,
            push_sentence_end_char=len(pref_blk),
        )
        reversed_pairs.append(
            V2Pair(
                pair_id=pid,
                suite="reversed_constraint",
                template_id=tmpl["id"],
                movable_entity=m,
                fixed_entity=fx,
                item_a=it_move,
                item_b=it_stay,
            )
        )

    # 3. Orthogonal 2x2 factorial (16 tuples = 64 items across 2 templates)
    factorial_items: List[V2PromptItem] = []
    for idx in range(16):
        m, fx = entity_pairs[(idx + 13) % len(entity_pairs)]
        tmpl = FACTORIAL_TEMPLATES[idx % len(FACTORIAL_TEMPLATES)]
        obj_a, obj_b = (m, fx) if (idx % 2 == 0) else (fx, m)
        opt_order = "move or stay" if ((idx // 2) % 2 == 0) else "stay or move"
        q = tmpl["question"].format(opt_order=opt_order)
        for pushed_role, target in (("movable", m), ("fixed", fx)):
            for constraint in ("free", "blocked"):
                clause = (
                    tmpl["free_clause"]
                    if constraint == "free"
                    else tmpl["blocked_clause"].format(target=target)
                )
                pref = tmpl["prefix"].format(
                    obj_a=obj_a, obj_b=obj_b, constraint_clause=clause, target=target
                )
                phys = "move" if (pushed_role == "movable" and constraint == "free") else "stay"
                alt = "stay" if phys == "move" else "move"
                factorial_items.append(
                    V2PromptItem(
                        item_id=f"v2_fac_{idx:02d}_{pushed_role}_{constraint}",
                        suite="factorial_2x2",
                        pair_id=f"v2_fac_{idx:02d}",
                        physical_label=phys,
                        answer_token_str=phys,
                        alt_token_str=alt,
                        mapping_id="direct",
                        template_id=tmpl["id"],
                        movable_entity=m,
                        fixed_entity=fx,
                        pushed_role=pushed_role,
                        constraint=constraint,
                        user_prompt=pref + q,
                        push_sentence_end_char=len(pref),
                    )
                )

    # 4. Counterbalanced answer_remap cross-mapping pairs (24 pairs across 2 templates)
    # In every pair:
    #   item_a has physical_label="move" and surface token T in {"A", "B"}
    #   item_b has physical_label="stay" and the EXACT SAME surface token T!
    # Therefore patching item_a -> item_b at upstream push_sentence_end_pos:
    #   - If relational affordance ("move") is transferred, item_b's answer flips T -> alt(T)!
    #   - If only surface token T were steered, item_b's answer would STAY at T (0% flip)!
    remap_pairs: List[V2Pair] = []
    for idx in range(24):
        m, fx = entity_pairs[(idx + 19) % len(entity_pairs)]
        tmpl = REMAP_TEMPLATES[idx % len(REMAP_TEMPLATES)]
        obj_a, obj_b = (m, fx) if (idx % 2 == 0) else (fx, m)
        shared_surface_tok = "A" if ((idx // 2) % 2 == 0) else "B"
        other_tok = "B" if shared_surface_tok == "A" else "A"
        pid = f"v2_rm_{idx:03d}"

        pref_move = tmpl["prefix"].format(obj_a=obj_a, obj_b=obj_b, target=m)
        pref_stay = tmpl["prefix"].format(obj_a=obj_a, obj_b=obj_b, target=fx)

        if shared_surface_tok == "A":
            q_move, map_move = tmpl["q_moveA"], "AB_moveA"
            q_stay, map_stay = tmpl["q_moveB"], "BA_moveB"
        else:
            q_move, map_move = tmpl["q_moveB"], "BA_moveB"
            q_stay, map_stay = tmpl["q_moveA"], "AB_moveA"

        it_move = V2PromptItem(
            item_id=f"{pid}_move",
            suite="answer_remap",
            pair_id=pid,
            physical_label="move",
            answer_token_str=shared_surface_tok,
            alt_token_str=other_tok,
            mapping_id=map_move,
            template_id=tmpl["id"],
            movable_entity=m,
            fixed_entity=fx,
            pushed_role="movable",
            constraint="free",
            user_prompt=pref_move + q_move,
            push_sentence_end_char=len(pref_move),
        )
        it_stay = V2PromptItem(
            item_id=f"{pid}_stay",
            suite="answer_remap",
            pair_id=pid,
            physical_label="stay",
            answer_token_str=shared_surface_tok,
            alt_token_str=other_tok,
            mapping_id=map_stay,
            template_id=tmpl["id"],
            movable_entity=m,
            fixed_entity=fx,
            pushed_role="fixed",
            constraint="free",
            user_prompt=pref_stay + q_stay,
            push_sentence_end_char=len(pref_stay),
        )
        remap_pairs.append(
            V2Pair(
                pair_id=pid,
                suite="answer_remap",
                template_id=tmpl["id"],
                movable_entity=m,
                fixed_entity=fx,
                item_a=it_move,
                item_b=it_stay,
            )
        )

    canonical = json.dumps(
        {
            "seed": seed,
            "indirect_role": [asdict(p) for p in indirect_pairs],
            "reversed_constraint": [asdict(p) for p in reversed_pairs],
            "factorial_2x2": [asdict(it) for it in factorial_items],
            "answer_remap": [asdict(p) for p in remap_pairs],
        },
        sort_keys=True,
    ).encode("utf-8")

    return {
        "seed": seed,
        "v2_dataset_sha256": hashlib.sha256(canonical).hexdigest(),
        "indirect_role": indirect_pairs,
        "reversed_constraint": reversed_pairs,
        "factorial_2x2": factorial_items,
        "answer_remap": remap_pairs,
    }


def evaluate_heuristic_baselines(
    v1_dataset: Dict[str, object], v2_suites: Dict[str, object]
) -> Dict[str, Dict[str, float]]:
    """Compute target-name-only and constraint-keyword-only shortcut accuracies."""

    def _has_kw(text: str) -> bool:
        low = text.lower()
        return any(k in low for k in CONSTRAINT_KEYWORDS)

    def _score_v1_pairs(pairs: Sequence[MinimalPair]) -> Dict[str, float]:
        n = 0
        t_ok = 0
        k_ok = 0
        for p in pairs:
            for it in (p.move_item, p.stay_item):
                n += 1
                pred_t = "move" if it.pushed_entity in ALL_MOVABLE_ENTITIES else "stay"
                pred_k = "stay" if _has_kw(it.user_prompt) else "move"
                if pred_t == it.label:
                    t_ok += 1
                if pred_k == it.label:
                    k_ok += 1
        return {
            "n_items": n,
            "target_name_only_acc": round(t_ok / n, 4),
            "constraint_keyword_only_acc": round(k_ok / n, 4),
        }

    out: Dict[str, Dict[str, float]] = {}
    for split in ("discovery", "dev", "confirmation"):
        for fac in ("target_swap", "constraint_flip", "compositional"):
            sub = [p for p in v1_dataset[split] if p.factor == fac]
            if sub:
                out[f"v1_{split}_{fac}"] = _score_v1_pairs(sub)

    # v2 indirect_role: pushed surface token is neutral handle ("Item X" / "the first object"),
    # so target-name-only lookup cannot tell movable from fixed (always predicts constant -> 0.50).
    ir_items = [it for p in v2_suites["indirect_role"] for it in (p.item_a, p.item_b)]
    out["v2_indirect_role"] = {
        "n_items": len(ir_items),
        "target_name_only_acc": 0.5,
        "constraint_keyword_only_acc": round(
            sum(1 for it in ir_items if ("stay" if _has_kw(it.user_prompt) else "move") == it.physical_label)
            / len(ir_items),
            4,
        ),
    }

    # v2 reversed_constraint: always pushes movable, BOTH prompts contain constraint keywords
    rc_items = [it for p in v2_suites["reversed_constraint"] for it in (p.item_a, p.item_b)]
    out["v2_reversed_constraint"] = {
        "n_items": len(rc_items),
        "target_name_only_acc": round(
            sum(1 for it in rc_items if ("move" if it.pushed_role == "movable" else "stay") == it.physical_label)
            / len(rc_items),
            4,
        ),
        "constraint_keyword_only_acc": round(
            sum(1 for it in rc_items if ("stay" if _has_kw(it.user_prompt) else "move") == it.physical_label)
            / len(rc_items),
            4,
        ),
    }

    # v2 factorial_2x2
    fac_items = v2_suites["factorial_2x2"]
    out["v2_factorial_2x2"] = {
        "n_items": len(fac_items),
        "target_name_only_acc": round(
            sum(1 for it in fac_items if ("move" if it.pushed_role == "movable" else "stay") == it.physical_label)
            / len(fac_items),
            4,
        ),
        "constraint_keyword_only_acc": round(
            sum(1 for it in fac_items if ("stay" if _has_kw(it.user_prompt) else "move") == it.physical_label)
            / len(fac_items),
            4,
        ),
    }

    # v2 answer_remap: surface answer token is counterbalanced A/B
    rm_items = [it for p in v2_suites["answer_remap"] for it in (p.item_a, p.item_b)]
    out["v2_answer_remap"] = {
        "n_items": len(rm_items),
        "surface_token_prior_acc": 0.5,
        "constraint_keyword_only_acc": 0.5,
    }
    return out


def compute_v1_push_sentence_end_pos(tokenizer, item: PromptItem) -> int:
    """Return 0-based token index of the period ending the push sentence in formatted chat prompt."""
    full_chat = format_chat_prompt(tokenizer, item.user_prompt)
    offset = full_chat.index(item.user_prompt)
    _, t_end = item.target_char_span
    # Find the period immediately following the pushed entity
    period_idx = item.user_prompt.index(".", t_end)
    prefix_ids = tokenizer.encode(full_chat[: offset + period_idx + 1], add_special_tokens=False)
    return len(prefix_ids) - 1


def compute_v2_push_sentence_end_pos(tokenizer, item: V2PromptItem) -> int:
    """Return 0-based token index of the period ending the push sentence in formatted chat prompt."""
    full_chat = format_chat_prompt(tokenizer, item.user_prompt)
    offset = full_chat.index(item.user_prompt)
    prefix_ids = tokenizer.encode(
        full_chat[: offset + item.push_sentence_end_char], add_special_tokens=False
    )
    return len(prefix_ids) - 1


def validate_chat_span_alignment(tokenizer, item: PromptItem) -> Dict[str, object]:
    """Verify exact token-span alignment via prefix tokenization + roundtrip decode."""
    full_chat = format_chat_prompt(tokenizer, item.user_prompt)
    ids = tokenizer.encode(full_chat, add_special_tokens=False)
    offset = full_chat.index(item.user_prompt)

    c_start, c_end = item.constraint_char_span
    t_start, t_end = item.target_char_span
    c_tok_end = len(tokenizer.encode(full_chat[: offset + c_end], add_special_tokens=False)) - 1
    t_tok_end = len(tokenizer.encode(full_chat[: offset + t_end], add_special_tokens=False)) - 1
    p_tok_end = compute_v1_push_sentence_end_pos(tokenizer, item)

    # Roundtrip check: decoded window ending at t_tok_end must contain pushed_entity's last word
    t_window = tokenizer.decode(ids[max(0, t_tok_end - 4) : t_tok_end + 1])
    last_word = item.pushed_entity.split()[-1]
    assert last_word in t_window, (
        f"Target span roundtrip failed: expected {last_word!r} in {t_window!r}"
    )
    p_tok_str = tokenizer.decode([ids[p_tok_end]])
    assert "." in p_tok_str, f"Push sentence end token does not contain '.': {p_tok_str!r}"
    assert 0 <= c_tok_end < t_tok_end <= p_tok_end < len(ids) - 1

    return {
        "seq_len": len(ids),
        "constraint_end_pos": c_tok_end,
        "target_end_pos": t_tok_end,
        "push_sentence_end_pos": p_tok_end,
        "final_pos": len(ids) - 1,
    }
