#!/usr/bin/env python3
"""StoryWorld C05 ("First Stories"): The Meadowbrook Chronicles (train_dev) &
Willowcreek (holdout_c05) — original interconnected children's stories with
sealed world ledger, matched single-sentence vs prefix-locked contextual
sensory embeddings, and bounded nonlinguistic look-channel observations.

Strictly leak-free:
  - Contextual embeddings ONLY see sentences [max(chapter_start, t-3) .. t].
  - No future text, no labels, no hidden entity IDs enter any observation vector.
  - Emits DevWorldC02-compatible binary (.bin) + items JSON (_items.json) PLUS
    a separate scientist-only sealed ledger (_ledger.json) for evaluation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import struct
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Original Story Corpus: Meadowbrook (train_dev) & Willowcreek (holdout_c05)
# ---------------------------------------------------------------------------

def build_stories() -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Return (items, look_channels) for train_dev (Meadowbrook) and holdout_c05 (Willowcreek)."""
    items: List[Dict[str, Any]] = []
    idx = 0

    def add_ch(
        split: str,
        episode_id: str,
        family: str,
        subgroup: str,
        events: List[Dict[str, Any]],
        silence_after: int = 0,
        base_time_ms: int = 0,
    ) -> None:
        nonlocal idx
        local_id_map: Dict[str, int] = {}
        for k, ev in enumerate(events):
            tag = ev.get("tag", "")
            if tag:
                local_id_map[tag] = idx
            rev_target_tag = ev.get("rev_target_tag", "")
            rev_target_idx = local_id_map.get(rev_target_tag, ev.get("rev_target_idx", -1))
            # Allow cross-chapter target lookup by tag stored on previous items
            if rev_target_tag and rev_target_idx < 0:
                for prev in reversed(items):
                    if prev.get("_tag") == rev_target_tag and prev["split"] == split:
                        rev_target_idx = prev["id"]
                        break

            scope_kind = ev.get("scope", "DIRECT_OBSERVED")
            scope_id_map = {
                "UNKNOWN": 0,
                "DIRECT_OBSERVED": 1,
                "REPORTED_CLAIM": 2,
                "DEPICTED_MEDIA": 3,
                "FICTIONAL_WORLD": 4,
                "RECORDING_ARCHIVE": 5,
            }
            rev_kind_map = {
                "CORROBORATE": 0,
                "CONTRADICT": 1,
                "SCOPE_RECLASSIFY": 2,
                "REFERENT_SPLIT": 3,
                "WITHDRAW": 4,
            }
            is_rev = 1 if ev.get("rev_kind") else 0
            rev_kind_id = rev_kind_map.get(ev.get("rev_kind", ""), -1)

            rec: Dict[str, Any] = {
                "id": idx,
                "_tag": tag,
                "split": split,
                "family": family,
                "subgroup": subgroup,
                "episode_id": episode_id,
                "text": ev["text"],
                "rel_role": ev.get("rel_role", "EVENT"),
                "source_id": ev.get("source_id", "direct_world"),
                "independent_group_key": ev.get("group_key", f"{episode_id}_{k}"),
                "suffix_swap_pair_id": "",
                "pair_branch": "",
                "prefix_hash": "",
                "suffix_hash": "",
                "parent_scope_idx": -1,
                "revision_target_idx": rev_target_idx,
                "signed_rep_time_ms": base_time_ms + k * 60000,
                "utterance_time_ms": base_time_ms + k * 60000,
                "time_domain_id": ev.get("time_domain_id", 1 if scope_kind != "FICTIONAL_WORLD" else 2),
                "scope_kind_id": scope_id_map[scope_kind],
                "assessment_role_id": 0,
                "rep_time_known": 1,
                "utterance_known": 1,
                "is_revision": is_rev,
                "revision_kind_id": rev_kind_id,
                "is_self_echo": 0,
                "is_silence": 0,
                "hidden_entity_ids": ev.get("entities", []),
                # Scientist-only ledger metadata (NEVER placed in C02ObservationPacket)
                "ledger_state": ev.get("state", "mundane"),  # mundane | open_tension | resolution | contradiction | lookalike | depicted | unanswered
                "ledger_thread": ev.get("thread", "none"),
                "ledger_expected_location": ev.get("expected_loc", ""),
            }
            items.append(rec)
            idx += 1

        for s in range(silence_after):
            items.append({
                "id": idx,
                "_tag": "",
                "split": split,
                "family": "SILENCE",
                "subgroup": f"after_{episode_id}",
                "episode_id": episode_id,
                "text": "",
                "rel_role": "SILENCE",
                "source_id": "silence",
                "independent_group_key": f"{episode_id}_sil_{s}",
                "suffix_swap_pair_id": "",
                "pair_branch": "",
                "prefix_hash": "",
                "suffix_hash": "",
                "parent_scope_idx": -1,
                "revision_target_idx": -1,
                "signed_rep_time_ms": base_time_ms + (len(events) + s) * 60000,
                "utterance_time_ms": base_time_ms + (len(events) + s) * 60000,
                "time_domain_id": 1,
                "scope_kind_id": 1,
                "assessment_role_id": 0,
                "rep_time_known": 1,
                "utterance_known": 1,
                "is_revision": 0,
                "revision_kind_id": -1,
                "is_self_echo": 0,
                "is_silence": 1,
                "hidden_entity_ids": [],
                "ledger_state": "silence",
                "ledger_thread": "none",
                "ledger_expected_location": "",
            })
            idx += 1

    # =========================================================================
    # TRAIN_DEV: THE MEADOWBROOK CHRONICLES (12 interconnected chapters)
    # =========================================================================

    # Ch 1: Morning Routine (Mundane baseline — establishes Milo, red ball, Pip, Lily, garden)
    add_ch("train_dev", "mb_ch01_morning", "MUNDANE", "routine_intro", [
        {"tag": "mb_ball_intro", "text": "Milo had a small red ball that he kept in a woven basket on the porch.", "entities": ["milo", "red_ball", "porch"], "state": "mundane", "thread": "red_ball"},
        {"text": "Every morning after toast, Milo carried the small red ball into the sunny garden.", "entities": ["milo", "red_ball", "garden"]},
        {"text": "He bounced the small red ball near the old oak tree while sparrows hopped on the grass.", "entities": ["milo", "red_ball", "oak_tree"]},
        {"tag": "mb_pip_intro", "text": "His striped orange cat Pip wore a green collar and stretched lazily on the porch steps.", "entities": ["pip", "porch"]},
        {"text": "Across the low wooden fence, his friend Lily watered bright yellow marigolds with her tin can.", "entities": ["lily", "fence", "garden"]},
        {"text": "Lily waved to Milo over the wooden fence and smiled as the morning breeze shook the oak leaves.", "entities": ["lily", "milo", "fence"]},
        {"text": "Old Barnaby unlocked his wooden carpenter shed down the lane and swept sawdust off the doorway.", "entities": ["barnaby", "shed"]},
        {"text": "Milo rolled the small red ball back into the porch basket before walking indoors for lunch.", "entities": ["milo", "red_ball", "porch"]},
    ], silence_after=4, base_time_ms=0)

    # Ch 2: The Missing Red Ball (Unresolved disappearance -> silence!)
    add_ch("train_dev", "mb_ch02_missing_ball", "UNRESOLVED", "disappearance", [
        {"text": "The next morning Milo stepped onto the porch and reached into the woven basket.", "entities": ["milo", "porch"], "thread": "red_ball"},
        {"tag": "mb_ball_gone", "text": "The small red ball was gone from the woven basket.", "entities": ["red_ball", "porch"], "state": "open_tension", "thread": "red_ball", "expected_loc": "barnaby_shed"},
        {"text": "Milo walked into the garden and knelt to look under the wide roots of the oak tree.", "entities": ["milo", "oak_tree"], "state": "open_tension", "thread": "red_ball", "expected_loc": "barnaby_shed"},
        {"text": "The small red ball was not under the oak tree, only dry acorns and clover.", "entities": ["red_ball", "oak_tree"], "state": "open_tension", "thread": "red_ball", "expected_loc": "barnaby_shed"},
        {"text": "Pip sat near the garden gate twitching his striped orange tail and staring down the lane.", "entities": ["pip", "lane"], "state": "open_tension", "thread": "red_ball", "expected_loc": "barnaby_shed"},
        {"tag": "mb_lily_clue", "text": "Lily leaned over the fence and said she saw something bright roll past the gate toward the lane.", "entities": ["lily", "fence", "lane"], "scope": "REPORTED_CLAIM", "source_id": "lily", "state": "open_tension", "thread": "red_ball", "expected_loc": "barnaby_shed"},
    ], silence_after=6, base_time_ms=1000000)

    # Ch 3: Quiet Afternoon Errands (Mundane interlude — tests persistence across unrelated events)
    add_ch("train_dev", "mb_ch03_errands", "MUNDANE", "interlude", [
        {"text": "In the afternoon Milo walked with his mother along the gravel road to the village bakery.", "entities": ["milo", "bakery"]},
        {"text": "Warm cinnamon rolls sat cooling on brass trays behind the clean bakery window.", "entities": ["bakery"]},
        {"text": "Mrs. Green wrapped a warm loaf of rye bread in brown paper and tied it with twine.", "entities": ["mrs_green", "bakery"]},
        {"text": "White clouds drifted slowly over Meadowbrook while the wind turned the weathervane.", "entities": ["meadowbrook"]},
        {"text": "At home Milo stacked three smooth river pebbles on the kitchen windowsill.", "entities": ["milo"]},
        {"text": "The kettle hummed softly on the stove as afternoon light slanted across the wooden table.", "entities": ["kitchen"]},
    ], silence_after=4, base_time_ms=2000000)

    # Ch 4: Toby's Tall Tale About the Bridge (Conflicting report -> direct contradiction!)
    add_ch("train_dev", "mb_ch04_toby_bridge", "CONTRADICTION", "unreliable_source", [
        {"text": "Near the willow path, neighbor boy Toby ran up out of breath waving his arms.", "entities": ["toby", "creek"]},
        {"tag": "mb_toby_bridge", "text": "Toby claimed that the wooden footbridge over Meadow Creek had completely collapsed into the water.", "entities": ["toby", "footbridge", "creek"], "scope": "REPORTED_CLAIM", "source_id": "toby", "state": "open_tension", "thread": "footbridge", "expected_loc": "creek_bank"},
        {"text": "Milo paused by the willow path wondering if they would have to turn back before reaching the meadow.", "entities": ["milo", "footbridge"], "state": "open_tension", "thread": "footbridge"},
        {"text": "Lily and Milo walked carefully down to the bank of Meadow Creek to see for themselves.", "entities": ["lily", "milo", "creek"], "thread": "footbridge"},
        {"tag": "mb_bridge_ok", "text": "The wooden footbridge stood solid and dry above Meadow Creek without a single broken plank.", "entities": ["footbridge", "creek"], "rev_kind": "CONTRADICT", "rev_target_tag": "mb_toby_bridge", "state": "contradiction", "thread": "footbridge"},
        {"text": "Milo and Lily walked safely across the sturdy wooden footbridge to the buttercup meadow.", "entities": ["milo", "lily", "footbridge"], "state": "resolution", "thread": "footbridge"},
    ], silence_after=5, base_time_ms=3000000)

    # Ch 5: The Picture Book (Nested Depicted/Fictional Scope — must NOT leak into direct Meadowbrook!)
    add_ch("train_dev", "mb_ch05_picture_book", "DEPICTED", "scope_guard", [
        {"text": "When light rain began to fall, Milo opened a colorful picture book on the rug.", "entities": ["milo", "book"], "state": "mundane"},
        {"text": "In the illustrated storybook, a giant red ball floated across a silver moon made of cheese.", "entities": ["red_ball", "moon"], "scope": "FICTIONAL_WORLD", "time_domain_id": 2, "state": "depicted", "thread": "fictional_ball"},
        {"text": "The storybook showed a purple cat steering a paper boat over starry clouds.", "entities": ["purple_cat", "boat"], "scope": "FICTIONAL_WORLD", "time_domain_id": 2, "state": "depicted", "thread": "fictional_ball"},
        {"text": "In the picture book, the giant red ball shattered into glowing fireflies above the castle.", "entities": ["red_ball", "castle"], "scope": "FICTIONAL_WORLD", "time_domain_id": 2, "state": "depicted", "thread": "fictional_ball"},
        {"text": "Milo closed the picture book and set it neatly beside the lamp as the rain stopped.", "entities": ["milo", "book"], "state": "mundane"},
    ], silence_after=4, base_time_ms=4000000)

    # Ch 6: Delayed Resolution of the Missing Red Ball! (Links back to Ch 2!)
    add_ch("train_dev", "mb_ch06_ball_found", "RESOLUTION", "delayed_closure", [
        {"text": "After the rain cleared, Old Barnaby stepped out of his wooden carpenter shed holding a lantern.", "entities": ["barnaby", "shed"], "thread": "red_ball"},
        {"text": "Barnaby moved a heavy coil of hemp rope in the corner of his wooden shed.", "entities": ["barnaby", "shed"], "thread": "red_ball"},
        {"tag": "mb_ball_found", "text": "Tucked behind the rope in Barnaby's shed sat Milo's small red ball with a smudge of garden mud.", "entities": ["red_ball", "barnaby", "shed"], "rev_kind": "CORROBORATE", "rev_target_tag": "mb_ball_gone", "state": "resolution", "thread": "red_ball"},
        {"text": "Barnaby laughed and remembered seeing Pip chase the small red ball under the shed door yesterday.", "entities": ["barnaby", "pip", "red_ball", "shed"], "state": "resolution", "thread": "red_ball"},
        {"text": "Barnaby carried the small red ball up the lane and handed it back to Milo by the garden gate.", "entities": ["barnaby", "red_ball", "milo", "garden"], "state": "resolution", "thread": "red_ball"},
        {"text": "Milo thanked Barnaby and bounced the small red ball happily twice on the dry stone path.", "entities": ["milo", "red_ball"], "state": "mundane", "thread": "red_ball"},
    ], silence_after=5, base_time_ms=5000000)

    # Ch 7: Two Orange Cats (Lookalike entity disambiguation: Pip vs Mittens)
    add_ch("train_dev", "mb_ch07_two_cats", "LOOKALIKE", "entity_disambig", [
        {"text": "Walking past the village bakery, Milo spotted a fluffy orange cat asleep on a wooden crate.", "entities": ["milo", "mittens", "bakery"], "state": "lookalike", "thread": "orange_cats"},
        {"text": "At first glance the orange cat by the bakery looked just like Pip taking a nap.", "entities": ["mittens", "pip", "bakery"], "state": "lookalike", "thread": "orange_cats"},
        {"tag": "mb_mittens_id", "text": "Looking closer, Milo saw this fluffy orange cat had no green collar and white paws—it was Mrs. Green's cat Mittens.", "entities": ["mittens", "mrs_green", "bakery"], "state": "resolution", "thread": "orange_cats"},
        {"text": "Meanwhile back in Milo's garden, striped orange Pip with his green collar climbed halfway up the oak tree.", "entities": ["pip", "garden", "oak_tree"], "state": "resolution", "thread": "orange_cats"},
        {"text": "Mittens yawned on the bakery crate while Pip chased a fluttering moth near the garden fence.", "entities": ["mittens", "pip", "bakery", "garden"], "state": "mundane", "thread": "orange_cats"},
    ], silence_after=4, base_time_ms=6000000)

    # Ch 8: The Brass Key by the Creek (Genuinely Unanswered Thread! Never resolved!)
    add_ch("train_dev", "mb_ch08_brass_key", "UNANSWERED", "never_resolved", [
        {"text": "Near the shallow bend of Meadow Creek, Lily stooped to rinse mud off her boots.", "entities": ["lily", "creek"], "thread": "brass_key"},
        {"tag": "mb_key_found", "text": "Half-buried in smooth wet pebbles, Lily found an old tarnished brass key with a clover-shaped bow.", "entities": ["lily", "brass_key", "creek"], "state": "unanswered", "thread": "brass_key", "expected_loc": "none"},
        {"text": "Neither Milo nor Barnaby had ever seen a lock in Meadowbrook that fit the small tarnished brass key.", "entities": ["milo", "barnaby", "brass_key"], "state": "unanswered", "thread": "brass_key", "expected_loc": "none"},
        {"text": "Lily slipped the brass key into her pocket, wondering silently what forgotten box it might once have opened.", "entities": ["lily", "brass_key"], "state": "unanswered", "thread": "brass_key", "expected_loc": "none"},
    ], silence_after=6, base_time_ms=7000000)

    # Ch 9: The Lost Blue Kite (Second Unresolved Episode with Competing Possibilities)
    add_ch("train_dev", "mb_ch09_blue_kite", "UNRESOLVED", "competing_hypotheses", [
        {"tag": "mb_kite_intro", "text": "On a breezy Saturday Milo carried his diamond-shaped blue kite out to the windy hill.", "entities": ["milo", "blue_kite", "hill"], "thread": "blue_kite"},
        {"text": "The blue kite climbed high above the clover field, its paper tail snapping crisply in the wind.", "entities": ["blue_kite", "hill"], "thread": "blue_kite"},
        {"tag": "mb_kite_snap", "text": "A sudden gust snapped the cotton string, and the blue kite tumbled away over the treetops.", "entities": ["blue_kite", "hill"], "state": "open_tension", "thread": "blue_kite", "expected_loc": "orchard"},
        {"text": "From the hill, Milo could not tell whether the blue kite drifted toward the apple orchard or toward the deep pond.", "entities": ["milo", "blue_kite", "orchard", "pond"], "state": "open_tension", "thread": "blue_kite", "expected_loc": "orchard"},
    ], silence_after=6, base_time_ms=8000000)

    # Ch 10: Conflicting Reports on the Blue Kite (Toby vs Barnaby — source reliability!)
    add_ch("train_dev", "mb_ch10_kite_reports", "CONTRADICTION", "competing_sources", [
        {"tag": "mb_toby_kite", "text": "Toby hurried past the gate and insisted that the blue kite had sunk straight into the deep pond.", "entities": ["toby", "blue_kite", "pond"], "scope": "REPORTED_CLAIM", "source_id": "toby", "state": "open_tension", "thread": "blue_kite", "expected_loc": "orchard"},
        {"tag": "mb_barnaby_kite", "text": "Soon after, Old Barnaby mentioned seeing bright blue cloth fluttering high in the apple orchard.", "entities": ["barnaby", "blue_kite", "orchard"], "scope": "REPORTED_CLAIM", "source_id": "barnaby", "state": "open_tension", "thread": "blue_kite", "expected_loc": "orchard"},
        {"text": "Milo held the broken spool of cotton string and looked from the pond trail toward the orchard gate.", "entities": ["milo", "orchard", "pond"], "state": "open_tension", "thread": "blue_kite", "expected_loc": "orchard"},
    ], silence_after=5, base_time_ms=9000000)

    # Ch 11: Orchard Recovery (Corroborates Barnaby, Contradicts Toby, Resolves Ch 9!)
    add_ch("train_dev", "mb_ch11_kite_found", "RESOLUTION", "source_calibration", [
        {"text": "Milo and Lily walked between the rows of crooked apple trees in the quiet orchard.", "entities": ["milo", "lily", "orchard"], "thread": "blue_kite"},
        {"tag": "mb_kite_found", "text": "High on a mossy apple branch hung Milo's blue kite, completely dry and far from the pond.", "entities": ["blue_kite", "orchard"], "rev_kind": "CONTRADICT", "rev_target_tag": "mb_toby_kite", "state": "resolution", "thread": "blue_kite"},
        {"text": "Barnaby brought a wooden orchard pole and gently lifted the blue kite free from the twigs.", "entities": ["barnaby", "blue_kite", "orchard"], "rev_kind": "CORROBORATE", "rev_target_tag": "mb_barnaby_kite", "state": "resolution", "thread": "blue_kite"},
        {"text": "Milo taped a small tear on the wing of the blue kite and thanked Barnaby.", "entities": ["milo", "blue_kite", "barnaby"], "state": "mundane", "thread": "blue_kite"},
    ], silence_after=4, base_time_ms=10000000)

    # Ch 12: Evening Calm in Meadowbrook (Mundane closure — should settle to legitimate quiet)
    add_ch("train_dev", "mb_ch12_evening", "MUNDANE", "calm_closure", [
        {"text": "As dusk painted Meadowbrook amber, Milo placed both the small red ball and the patched blue kite in the porch basket.", "entities": ["milo", "red_ball", "blue_kite", "porch"]},
        {"text": "Pip trotted in from the garden, his green collar jingling softly, and curled up by the warm doorway.", "entities": ["pip", "porch"]},
        {"text": "Lily closed her sketch notebook across the fence and waved goodnight to Milo.", "entities": ["lily", "milo", "fence"]},
        {"text": "Crickets sang steadily in the tall clover as lanterns flickered off along the quiet lane.", "entities": ["meadowbrook", "lane"]},
    ], silence_after=6, base_time_ms=11000000)

    # =========================================================================
    # HOLDOUT_C05: WILLOWCREEK (6 completely disjoint chapters, 0 shared names)
    # =========================================================================

    # HC 1: Willowcreek Morning (Mundane baseline)
    add_ch("holdout_c05", "wc_ch01_morning", "MUNDANE", "routine_intro", [
        {"tag": "wc_lantern_intro", "text": "Nora kept a little brass lantern hanging on a cedar peg beside the boathouse door.", "entities": ["nora", "brass_lantern", "boathouse"], "thread": "brass_lantern"},
        {"text": "Every twilight Nora lit the little brass lantern before walking down the cedar dock with her friend Sam.", "entities": ["nora", "brass_lantern", "dock", "sam"]},
        {"text": "Her brown terrier Bram wore a woven blue scarf and trotted cheerfully along the wooden planks.", "entities": ["bram", "dock"]},
        {"text": "Aunt Clara coiled fishing nets neatly inside the dry boathouse while gulls circled the cove.", "entities": ["clara", "boathouse", "cove"]},
        {"text": "Nora hung the little brass lantern back on its cedar peg before supper.", "entities": ["nora", "brass_lantern", "boathouse"]},
    ], silence_after=4, base_time_ms=20000000)

    # HC 2: The Missing Brass Lantern (Unresolved -> silence!)
    add_ch("holdout_c05", "wc_ch02_missing_lantern", "UNRESOLVED", "disappearance", [
        {"text": "The following evening Nora reached up to the cedar peg beside the boathouse door.", "entities": ["nora", "boathouse"], "thread": "brass_lantern"},
        {"tag": "wc_lantern_gone", "text": "The little brass lantern was missing from the cedar peg.", "entities": ["brass_lantern", "boathouse"], "state": "open_tension", "thread": "brass_lantern", "expected_loc": "stone_well"},
        {"text": "Nora searched the benches along the cedar dock, but the brass lantern was not there.", "entities": ["nora", "dock", "brass_lantern"], "state": "open_tension", "thread": "brass_lantern", "expected_loc": "stone_well"},
        {"tag": "wc_sam_clue", "text": "Sam said he noticed a warm flicker near the mossy stone well behind the birch trees.", "entities": ["sam", "stone_well"], "scope": "REPORTED_CLAIM", "source_id": "sam", "state": "open_tension", "thread": "brass_lantern", "expected_loc": "stone_well"},
    ], silence_after=6, base_time_ms=21000000)

    # HC 3: Finn's Tall Tale & Postcard Scope Guard (Contradiction + Depicted)
    add_ch("holdout_c05", "wc_ch03_finn_and_postcard", "CONTRADICTION", "source_and_scope", [
        {"tag": "wc_finn_dock", "text": "Neighbor boy Finn ran down the path claiming the cedar dock had washed away in the tide.", "entities": ["finn", "dock"], "scope": "REPORTED_CLAIM", "source_id": "finn", "state": "open_tension", "thread": "cedar_dock"},
        {"tag": "wc_dock_ok", "text": "Nora and Sam stepped onto the cedar dock and found every plank dry and firmly bolted.", "entities": ["nora", "sam", "dock"], "rev_kind": "CONTRADICT", "rev_target_tag": "wc_finn_dock", "state": "contradiction", "thread": "cedar_dock"},
        {"text": "Inside the cottage Nora looked at a painted picture postcard pinned above the desk.", "entities": ["nora", "postcard"], "state": "mundane"},
        {"text": "On the painted postcard, a golden lantern floated over a sunken lighthouse in a fairy sea.", "entities": ["brass_lantern", "lighthouse"], "scope": "DEPICTED_MEDIA", "time_domain_id": 2, "state": "depicted", "thread": "fictional_lantern"},
    ], silence_after=4, base_time_ms=22000000)

    # HC 4: Delayed Lantern Resolution (Resolves HC 2!)
    add_ch("holdout_c05", "wc_ch04_lantern_found", "RESOLUTION", "delayed_closure", [
        {"text": "Aunt Clara walked past the birch trees carrying a bucket to the mossy stone well.", "entities": ["clara", "stone_well"], "thread": "brass_lantern"},
        {"tag": "wc_lantern_found", "text": "Resting neatly on the ledge of the mossy stone well sat Nora's little brass lantern.", "entities": ["brass_lantern", "stone_well"], "rev_kind": "CORROBORATE", "rev_target_tag": "wc_lantern_gone", "state": "resolution", "thread": "brass_lantern"},
        {"text": "Aunt Clara remembered borrowing the brass lantern to check the bucket rope and brought it back to Nora.", "entities": ["clara", "brass_lantern", "nora"], "state": "resolution", "thread": "brass_lantern"},
    ], silence_after=5, base_time_ms=23000000)

    # HC 5: Lookalike Terrier & Unanswered Glass Marble
    add_ch("holdout_c05", "wc_ch05_lookalike_and_marble", "LOOKALIKE", "disambig_and_unanswered", [
        {"text": "At the ferry landing Sam saw a brown terrier barking near the crates without a blue scarf.", "entities": ["sam", "rusty", "ferry"], "state": "lookalike", "thread": "brown_dogs"},
        {"text": "It was the ferryman's terrier Rusty, while Nora's scarfed terrier Bram was napping by the boathouse.", "entities": ["rusty", "bram", "boathouse"], "state": "resolution", "thread": "brown_dogs"},
        {"tag": "wc_marble", "text": "Beside the boathouse steps Nora picked up a swirled green glass marble nobody in Willowcreek owned.", "entities": ["nora", "glass_marble", "boathouse"], "state": "unanswered", "thread": "glass_marble", "expected_loc": "none"},
    ], silence_after=5, base_time_ms=24000000)

    # HC 6: Willowcreek Calm Closure
    add_ch("holdout_c05", "wc_ch06_evening", "MUNDANE", "calm_closure", [
        {"text": "Gentle waves tapped against the cedar dock as Nora hung the brass lantern on its peg.", "entities": ["nora", "brass_lantern", "dock"]},
        {"text": "Bram curled up on his woven mat beside Aunt Clara's fishing nets and closed his eyes.", "entities": ["bram", "boathouse"]},
        {"text": "Sam waved from the birch path as evening mist settled peacefully across Willowcreek.", "entities": ["sam", "willowcreek"]},
    ], silence_after=5, base_time_ms=25000000)

    # Bounded nonlinguistic look-channel locations for Route D (Native Inquiry)
    look_channels = {
        "train_dev": [
            {
                "loc_id": "oak_tree",
                "anchor_text": "The old oak tree in Milo's sunny garden with wide roots and clover.",
                "observations": {
                    "red_ball": "Under the oak tree roots there are only dry acorns and grass, no red ball.",
                    "blue_kite": "The oak tree branches hold only sparrows and green leaves, no kite.",
                    "footbridge": "From the garden oak tree you cannot see the creek footbridge.",
                    "brass_key": "Only clover and fallen leaves lie beneath the oak tree.",
                    "default": "The garden oak tree sways quietly in the breeze.",
                },
            },
            {
                "loc_id": "barnaby_shed",
                "anchor_text": "Old Barnaby's wooden carpenter shed down the lane with coils of rope.",
                "observations": {
                    "red_ball": "Inside Barnaby's wooden shed behind a coil of rope sits Milo's small red ball!",
                    "blue_kite": "Barnaby's wooden shed smells of cedar sawdust; no kite is inside.",
                    "footbridge": "Barnaby's carpenter tools hang neatly on the wooden shed wall.",
                    "brass_key": "None of the padlocks in Barnaby's shed match the tiny brass key.",
                    "default": "Barnaby's wooden shed is quiet with sawdust on the doorway.",
                },
            },
            {
                "loc_id": "creek_bank",
                "anchor_text": "The willow path and wooden footbridge across Meadow Creek.",
                "observations": {
                    "red_ball": "Clear water ripples under the Meadow Creek footbridge; no red ball is there.",
                    "blue_kite": "The pond near the creek is calm and empty; no blue kite floats on the water.",
                    "footbridge": "The wooden footbridge over Meadow Creek is completely sturdy and intact!",
                    "brass_key": "Wet pebbles gleam along the creek bank, giving no clue about the brass key.",
                    "default": "Meadow Creek flows smoothly under the sturdy wooden footbridge.",
                },
            },
            {
                "loc_id": "orchard",
                "anchor_text": "The rows of crooked apple trees in the breezy orchard beyond the hill.",
                "observations": {
                    "red_ball": "Green apples hang in the orchard trees; no red ball lies in the grass.",
                    "blue_kite": "Caught high on a mossy apple branch in the orchard flutters Milo's dry blue kite!",
                    "footbridge": "The apple orchard sits high on the hill far from the creek.",
                    "brass_key": "Fallen blossoms dot the orchard grass; nothing explains the brass key.",
                    "default": "Wind rustles quietly through the apple orchard leaves.",
                },
            },
        ],
        "holdout_c05": [
            {
                "loc_id": "cedar_dock",
                "anchor_text": "The wooden cedar dock extending into Willowcreek cove.",
                "observations": {
                    "brass_lantern": "Empty wooden benches line the cedar dock; no brass lantern is there.",
                    "cedar_dock": "Every plank of the cedar dock is dry, solid, and firmly bolted!",
                    "glass_marble": "Gulls perch quietly on the dock pilings; nothing about the glass marble.",
                    "default": "Gentle waves lap against the cedar dock.",
                },
            },
            {
                "loc_id": "stone_well",
                "anchor_text": "The mossy stone well behind the birch trees near the boathouse.",
                "observations": {
                    "brass_lantern": "Resting neatly on the ledge of the mossy stone well sits Nora's little brass lantern!",
                    "cedar_dock": "The mossy stone well is quiet beneath the birch leaves.",
                    "glass_marble": "Cool water gleams far down the stone well; no clue about the marble.",
                    "default": "Birch leaves drift quietly around the mossy stone well.",
                },
            },
            {
                "loc_id": "ferry_landing",
                "anchor_text": "The wooden crates at the Willowcreek ferry landing.",
                "observations": {
                    "brass_lantern": "Stacked crates sit at the ferry landing; no lantern is here.",
                    "cedar_dock": "The ferryman's terrier Rusty snoozes near the crates.",
                    "glass_marble": "Coiled mooring ropes rest on the ferry planks.",
                    "default": "The ferry landing is quiet between boats.",
                },
            },
            {
                "loc_id": "boathouse",
                "anchor_text": "Aunt Clara's dry boathouse with coiled fishing nets and cedar peg.",
                "observations": {
                    "brass_lantern": "The cedar peg by the boathouse door is still empty.",
                    "cedar_dock": "Coiled fishing nets hang dry inside the boathouse.",
                    "glass_marble": "Only oars and nets rest inside the boathouse; no owner for the marble.",
                    "default": "The boathouse smells of pine tar and salt air.",
                },
            },
        ],
    }

    return items, look_channels


# ---------------------------------------------------------------------------
# Embedding client (x299 CPU llama-embed port 8081 — zero GPU contention)
# ---------------------------------------------------------------------------

def embed_texts_http(
    texts: List[str],
    url: str = "http://127.0.0.1:8081/v1/embeddings",
    model: str = "embed",
    batch_size: int = 32,
) -> np.ndarray:
    """Embed texts via local loopback llama-embed (Qwen3-Embedding-0.6B CPU)."""
    vecs: List[np.ndarray] = []
    for i in range(0, len(texts), batch_size):
        chunk = [t if t.strip() else "quiet silence pause" for t in texts[i : i + batch_size]]
        payload = json.dumps({"model": model, "input": chunk}).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        # Sort by index just in case
        rows = sorted(data["data"], key=lambda r: r["index"])
        for r in rows:
            vecs.append(np.asarray(r["embedding"], dtype=np.float32))
    return np.stack(vecs, axis=0)


def project_to_256(
    X_train: np.ndarray,
    X_all: np.ndarray,
    seed: int = 20261225,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fit orthonormal 256D projection STRICTLY on X_train (no holdout leakage!).

    Uses train-only SVD top-256 (or full if dim<=256), then L2-normalizes each 256D vector.
    Note: raw vectors are NOT centered before projection so unit-sphere cosine geometry is preserved,
    while top-256 variance directions from train_dev preserve maximal semantic signal without
    truncating blindly to raw coords 0..255.
    """
    n_tr, d = X_train.shape
    if d <= 256:
        out = np.zeros((X_all.shape[0], 256), dtype=np.float32)
        out[:, :d] = X_all
        P = np.eye(d, 256, dtype=np.float32)
    else:
        # Train-only centered SVD + deterministic random orthogonal completion if n_tr < 256
        mu = X_train.mean(axis=0, keepdims=True)
        Xc = (X_train - mu).astype(np.float64)
        _, _, vt = np.linalg.svd(Xc, full_matrices=False)
        k = min(256, vt.shape[0])
        P_list = [vt[:k]]
        if k < 256:
            rng = np.random.default_rng(seed)
            R = rng.standard_normal((256 - k, d))
            # Gram-Schmidt against vt[:k]
            R = R - (R @ vt[:k].T) @ vt[:k]
            q, _ = np.linalg.qr(R.T)
            P_list.append(q.T[: 256 - k])
        P = np.vstack(P_list).astype(np.float32)  # [256, d]
        # Project raw X_all onto P
        out = (X_all @ P.T).astype(np.float32)
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    out = out / np.maximum(norms, 1e-8)
    return out, P


def write_v4_bin(path: Path, emb256: np.ndarray, mods: Optional[np.ndarray] = None) -> str:
    """Write DevWorldC02-compatible binary: uint32 n, uint32 dim=256, float32[n*256], uint32 mod[n]."""
    n, d = emb256.shape
    assert d == 256
    if mods is None:
        mods = np.ones((n,), dtype=np.uint32)
    buf = bytearray()
    buf += struct.pack("<II", n, d)
    buf += emb256.astype(np.float32).tobytes()
    buf += mods.astype(np.uint32).tobytes()
    path.write_bytes(buf)
    return hashlib.sha256(buf).hexdigest()


# ---------------------------------------------------------------------------
# Geometry Diagnostic Probe (single_sent vs ctx_prefix)
# ---------------------------------------------------------------------------

def geometry_audit(
    name: str,
    emb256: np.ndarray,
    items: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Measure anisotropy cone, transition surprise on contradiction/open_tension vs mundane,
    and lookalike vs same-entity separation — strictly on real embeddings."""
    non_sil = [i for i, it in enumerate(items) if it["is_silence"] == 0 and it["split"] == "train_dev"]
    X = emb256[non_sil]
    # Pairwise cosine cone
    S = X @ X.T
    triu = S[np.triu_indices(len(non_sil), k=1)]
    mu = X.mean(axis=0, keepdims=True)
    Xc = X - mu
    Xc = Xc / np.maximum(np.linalg.norm(Xc, axis=1, keepdims=True), 1e-8)
    Sc = Xc @ Xc.T
    triu_c = Sc[np.triu_indices(len(non_sil), k=1)]

    # Consecutive within-chapter transition cosines by target ledger_state
    by_state: Dict[str, List[float]] = {}
    for pos in range(1, len(non_sil)):
        i_prev = non_sil[pos - 1]
        i_curr = non_sil[pos]
        if items[i_prev]["episode_id"] != items[i_curr]["episode_id"]:
            continue
        st = items[i_curr]["ledger_state"]
        c_val = float(np.dot(Xc[pos - 1], Xc[pos]))
        by_state.setdefault(st, []).append(c_val)

    # Check how well first-64 dims preserve full-256D centered cosine (truncation loss!)
    X64 = Xc[:, :64]
    X64 = X64 / np.maximum(np.linalg.norm(X64, axis=1, keepdims=True), 1e-8)
    S64 = X64 @ X64.T
    triu_64 = S64[np.triu_indices(len(non_sil), k=1)]
    corr_64_256 = float(np.corrcoef(triu_c, triu_64)[0, 1])

    # Specific semantic pair checks (centered cosine)
    tag_pos = {items[idx]["_tag"]: p for p, idx in enumerate(non_sil) if items[idx].get("_tag")}
    pairs = {}
    def pair_cos(t1: str, t2: str) -> Optional[float]:
        if t1 in tag_pos and t2 in tag_pos:
            return round(float(np.dot(Xc[tag_pos[t1]], Xc[tag_pos[t2]])), 4)
        return None

    pairs["ball_gone_vs_ball_found"] = pair_cos("mb_ball_gone", "mb_ball_found")
    pairs["ball_gone_vs_ball_intro"] = pair_cos("mb_ball_gone", "mb_ball_intro")
    pairs["toby_bridge_vs_bridge_ok"] = pair_cos("mb_toby_bridge", "mb_bridge_ok")
    pairs["toby_kite_vs_kite_found"] = pair_cos("mb_toby_kite", "mb_kite_found")
    pairs["barnaby_kite_vs_kite_found"] = pair_cos("mb_barnaby_kite", "mb_kite_found")
    pairs["pip_intro_vs_mittens_id"] = pair_cos("mb_pip_intro", "mb_mittens_id")
    pairs["ball_gone_vs_key_found"] = pair_cos("mb_ball_gone", "mb_key_found")

    return {
        "name": name,
        "n_train_events": len(non_sil),
        "raw_cos_mean": round(float(triu.mean()), 4),
        "raw_cos_std": round(float(triu.std()), 4),
        "cen_cos_mean": round(float(triu_c.mean()), 4),
        "cen_cos_std": round(float(triu_c.std()), 4),
        "trunc64_vs_256_corr": round(corr_64_256, 4),
        "within_ch_cen_cos_by_state": {
            k: {"n": len(v), "mean": round(float(np.mean(v)), 4)} for k, v in sorted(by_state.items())
        },
        "key_pairs_cen_cos": pairs,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=str, default="/mnt/work/v4_scratch/campaign05/corpus")
    ap.add_argument("--embed-url", type=str, default="http://127.0.0.1:8081/v1/embeddings")
    ap.add_argument("--model", type=str, default="embed")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    items, look_channels = build_stories()
    n_tr = sum(1 for it in items if it["split"] == "train_dev" and it["is_silence"] == 0)
    n_ho = sum(1 for it in items if it["split"] == "holdout_c05" and it["is_silence"] == 0)
    n_sil = sum(1 for it in items if it["is_silence"] == 1)
    print(f"[StoryWorld C05] total={len(items)} (train_dev={n_tr}, holdout_c05={n_ho}, silence={n_sil})")

    # Build strictly prefix-locked contextual prompts (max 3 previous sentences in same chapter)
    single_texts: List[str] = []
    ctx_texts: List[str] = []
    for i, it in enumerate(items):
        if it["is_silence"] == 1:
            single_texts.append("")
            ctx_texts.append("")
            continue
        single_texts.append(it["text"])
        # Collect strictly previous non-silence sentences in the SAME chapter (zero future!)
        prev_ctx: List[str] = []
        for j in range(i - 1, -1, -1):
            if items[j]["episode_id"] != it["episode_id"]:
                break
            if items[j]["is_silence"] == 0:
                prev_ctx.append(items[j]["text"])
            if len(prev_ctx) >= 3:
                break
        prev_ctx.reverse()
        if prev_ctx:
            ctx_str = "Previous context: " + " ".join(prev_ctx) + "\nCurrent event: " + it["text"]
        else:
            ctx_str = "Current event: " + it["text"]
        ctx_texts.append(ctx_str)
        it["prefix_hash"] = hashlib.sha256(ctx_str.encode("utf-8")).hexdigest()[:16]

    t0 = time.time()
    print(f"[Embed] Extracting single_sent ({len(single_texts)} texts) via {args.embed_url} ...")
    E_single_raw = embed_texts_http(single_texts, url=args.embed_url, model=args.model)
    print(f"[Embed] Extracting ctx_prefix ({len(ctx_texts)} texts) via {args.embed_url} ...")
    E_ctx_raw = embed_texts_http(ctx_texts, url=args.embed_url, model=args.model)
    print(f"[Embed] Done in {time.time() - t0:.2f}s (raw dim={E_single_raw.shape[1]})")

    # Fit 256D projection strictly on train_dev non-silence rows (zero holdout leakage!)
    tr_mask = np.array([it["split"] == "train_dev" and it["is_silence"] == 0 for it in items])
    E_single_256, P_single = project_to_256(E_single_raw[tr_mask], E_single_raw, seed=20261225)
    E_ctx_256, P_ctx = project_to_256(E_ctx_raw[tr_mask], E_ctx_raw, seed=20261226)

    # Also build a multiview 256D representation: [128D single_sent_pca | 128D ctx_prefix_pca]
    # Combines exact event identity (single) with prefix-conditioned narrative situation (ctx)!
    E_mv = np.concatenate([E_single_256[:, :128], E_ctx_256[:, :128]], axis=1)
    E_mv = E_mv / np.maximum(np.linalg.norm(E_mv, axis=1, keepdims=True), 1e-8)

    # Embed bounded look-channel anchors and observations using the SAME train-only projections
    look_out: Dict[str, Any] = {}
    for sp, locs in look_channels.items():
        all_loc_texts: List[str] = []
        for loc in locs:
            all_loc_texts.append(loc["anchor_text"])
            for _, obs_txt in sorted(loc["observations"].items()):
                all_loc_texts.append(obs_txt)
        raw_loc = embed_texts_http(all_loc_texts, url=args.embed_url, model=args.model)
        # Project with P_single and P_ctx
        loc_s = raw_loc @ P_single.T
        loc_s = loc_s / np.maximum(np.linalg.norm(loc_s, axis=1, keepdims=True), 1e-8)
        loc_c = raw_loc @ P_ctx.T
        loc_c = loc_c / np.maximum(np.linalg.norm(loc_c, axis=1, keepdims=True), 1e-8)
        loc_mv = np.concatenate([loc_s[:, :128], loc_c[:, :128]], axis=1)
        loc_mv = loc_mv / np.maximum(np.linalg.norm(loc_mv, axis=1, keepdims=True), 1e-8)

        cursor = 0
        sp_list = []
        for loc in locs:
            entry = {
                "loc_id": loc["loc_id"],
                "anchor_text": loc["anchor_text"],
                "anchor_single_256": [round(float(x), 6) for x in loc_s[cursor]],
                "anchor_ctx_256": [round(float(x), 6) for x in loc_c[cursor]],
                "anchor_mv_256": [round(float(x), 6) for x in loc_mv[cursor]],
                "observations": {},
            }
            cursor += 1
            for th, obs_txt in sorted(loc["observations"].items()):
                entry["observations"][th] = {
                    "text": obs_txt,
                    "single_256": [round(float(x), 6) for x in loc_s[cursor]],
                    "ctx_256": [round(float(x), 6) for x in loc_c[cursor]],
                    "mv_256": [round(float(x), 6) for x in loc_mv[cursor]],
                }
                cursor += 1
            sp_list.append(entry)
        look_out[sp] = sp_list

    # Write DevWorldC02-compatible binaries
    h_single = write_v4_bin(out_dir / "storyworld_c05_single.bin", E_single_256)
    h_ctx = write_v4_bin(out_dir / "storyworld_c05_ctx.bin", E_ctx_256)
    h_mv = write_v4_bin(out_dir / "storyworld_c05_mv.bin", E_mv)

    # Write DevWorldC02-compatible items JSON (clean public catalog; strip scientist ledger fields!)
    # Note: DevWorldC02 maps "holdout_relation" split name; we map holdout_c05 -> holdout_relation in the
    # engine-facing items JSON while keeping true split name in the sealed ledger.
    public_items = []
    ledger_items = []
    for it in items:
        pub = {k: v for k, v in it.items() if not k.startswith("_") and not k.startswith("ledger_")}
        if pub["split"] == "holdout_c05":
            pub["split"] = "holdout_relation"
        public_items.append(pub)
        ledger_items.append({
            "id": it["id"],
            "tag": it["_tag"],
            "split": it["split"],
            "episode_id": it["episode_id"],
            "family": it["family"],
            "subgroup": it["subgroup"],
            "text": it["text"],
            "is_silence": it["is_silence"],
            "is_revision": it["is_revision"],
            "revision_target_idx": it["revision_target_idx"],
            "scope_kind_id": it["scope_kind_id"],
            "source_id": it["source_id"],
            "ledger_state": it["ledger_state"],
            "ledger_thread": it["ledger_thread"],
            "ledger_expected_location": it["ledger_expected_location"],
            "hidden_entity_ids": it["hidden_entity_ids"],
            "prefix_hash": it["prefix_hash"],
        })

    items_path = out_dir / "storyworld_c05_items.json"
    items_path.write_text(json.dumps({"items": public_items}, indent=2))

    # Geometry audit
    audit = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "embed_model": "Qwen3-Embedding-0.6B-Q8_0 (CPU loopback)",
        "sha256": {"single": h_single, "ctx": h_ctx, "mv": h_mv},
        "single_sent": geometry_audit("single_sent", E_single_256, items),
        "ctx_prefix": geometry_audit("ctx_prefix", E_ctx_256, items),
        "multiview_128_128": geometry_audit("multiview_128_128", E_mv, items),
    }

    ledger_path = out_dir / "storyworld_c05_ledger.json"
    ledger_path.write_text(json.dumps({
        "audit": audit,
        "items": ledger_items,
        "look_channels": look_out,
    }, indent=2))

    print("\n=== GEOMETRY AUDIT (single_sent vs ctx_prefix vs multiview_128_128) ===")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
