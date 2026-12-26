#!/usr/bin/env python3
"""StoryWorld C05-Long: The Riverbend Almanac (18 chapters, 108 chronological events + 54 silence beats).

Rich, temporally extended, completely disjoint narrative holdout (0 shared names with
Meadowbrook or Willowcreek) designed to evaluate:
  1. Confirmatory solvable mysteries (Copper Compass, Silver Locket)
  2. Multi-hop curiosity-amplifying deepening mysteries (Cedar Flute, Painted Weathervane)
  3. Genuinely unresolvable threads for native disengagement (Amber Lantern, River Map)
  4. Fictional-world folktale interludes (FICTIONAL_WORLD scope isolation, 0.000000 leak)
  5. >= 30-50 clean prospective transitions per run for statistically meaningful multi-seed evaluation.

Strictly leak-free:
  - Uses ONLY prefix-locked windows [max(chapter_start, t-3) .. t].
  - Projects onto train-only PCA basis fit on Meadowbrook (train_dev) so holdout never leaks into PCA.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

# Reuse exact leak-free embedding & V4 binary writer from extract_v4_world_dev_c05.py
sys.path.insert(0, str(Path(__file__).resolve().parent))
from extract_v4_world_dev_c05 import (
    build_stories,
    embed_texts_http,
    geometry_audit,
    write_v4_bin,
)


def fit_pca_basis(X: np.ndarray, dim: int = 256) -> Tuple[np.ndarray, np.ndarray]:
    mu = X.mean(axis=0, keepdims=True)
    Xc = X - mu
    _, _, vt = np.linalg.svd(Xc, full_matrices=False)
    P = vt[:dim]
    if P.shape[0] < dim:
        pad = np.zeros((dim - P.shape[0], X.shape[1]), dtype=np.float32)
        P = np.vstack([P, pad])
    return P.astype(np.float32), mu.astype(np.float32)


def build_riverbend_almanac() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Return (riverbend_items, riverbend_look_locations) for holdout_long (mapped to holdout_relation)."""
    items: List[Dict[str, Any]] = []
    idx = 0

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

    chapters: List[Tuple[str, str, List[Dict[str, Any]], int]] = [
        ("RB01_MORNING_DOCK", "compass", [
            {"tag": "rb_c1_1", "text": "Nora sets her grandfather's copper compass beside the coiled hemp rope on the Riverbend timber dock.", "thread": "compass", "loc": "timber_dock"},
            {"tag": "rb_c1_2", "text": "Caleb rows the wooden skiff under the willow arch while mist drifts over the cold river.", "thread": "routine"},
            {"tag": "rb_c1_3", "text": "Pippin the tame crow hops along the dock railing eyeing shiny brass buckles.", "thread": "compass", "loc": "bell_tower"},
            {"tag": "rb_c1_4", "text": "Tessa hangs damp linen baskets near the ferry shed and waves to Nora.", "thread": "routine"},
            {"tag": "rb_c1_5", "text": "Nora turns back to the coiled rope and sees the copper compass is missing from the dock planks.", "thread": "compass", "loc": "bell_tower", "rev_kind": "CONTRADICT", "rev_target_tag": "rb_c1_1"},
            {"tag": "rb_c1_6", "text": "Only a single black crow feather rests beside the empty hemp coil on the dock.", "thread": "compass", "loc": "bell_tower"},
        ], 3),
        ("RB02_CEDAR_FLUTE", "flute", [
            {"tag": "rb_c2_1", "text": "Finn carves notches into his cedar flute on the stone bench outside the millhouse.", "thread": "flute", "loc": "millhouse"},
            {"tag": "rb_c2_2", "text": "Clara carries sacks of oats from the mill wagon into the dry loft.", "thread": "routine"},
            {"tag": "rb_c2_3", "text": "Rufus the terrier trots past the mill door carrying a leather strap in his jaws.", "thread": "flute", "loc": "millhouse"},
            {"tag": "rb_c2_4", "text": "When Finn returns from washing his hands at the trough, the cedar flute is gone from the stone bench.", "thread": "flute", "loc": "cedar_bridge", "rev_kind": "CONTRADICT", "rev_target_tag": "rb_c2_1"},
            {"tag": "rb_c2_5", "text": "Clara says she heard a soft whistle near the stone arches of the cedar bridge.", "thread": "flute", "loc": "cedar_bridge", "scope": "REPORTED_CLAIM", "source_id": 12},
            {"tag": "rb_c2_6", "text": "Wind rustles the reeds along the riverbank as the afternoon bell tolls.", "thread": "routine"},
        ], 3),
        ("RB03_SILVER_LOCKET", "locket", [
            {"tag": "rb_c3_1", "text": "Maeve clasps her silver locket onto the velvet cushion beside the apothecary window.", "thread": "locket", "loc": "apothecary"},
            {"tag": "rb_c3_2", "text": "Owen grinds dried lavender in a porcelain bowl while rain taps the glass.", "thread": "routine"},
            {"tag": "rb_c3_3", "text": "Jasper delivers glass vials from the market cart and pauses by the open window sill.", "thread": "locket", "loc": "greenhouse"},
            {"tag": "rb_c3_4", "text": "Maeve checks the velvet cushion after the rain stops and finds the silver locket missing.", "thread": "locket", "loc": "greenhouse", "rev_kind": "CONTRADICT", "rev_target_tag": "rb_c3_1"},
            {"tag": "rb_c3_5", "text": "Wet boot prints lead from the apothecary sill toward the glass greenhouse path.", "thread": "locket", "loc": "greenhouse"},
            {"tag": "rb_c3_6", "text": "Owen lights the kettle and sets two mugs on the counter.", "thread": "routine"},
        ], 3),
        ("RB04_FOLKTALE_BOOK", "folktale", [
            {"tag": "rb_c4_1", "text": "In the painted folktale book, the clockwork heron steals the copper compass and flies to the moon.", "thread": "folktale", "scope": "FICTIONAL_WORLD", "source_id": 91},
            {"tag": "rb_c4_2", "text": "In the same storybook chapter, the silver locket turns into a sleeping river dragon.", "thread": "folktale", "scope": "FICTIONAL_WORLD", "source_id": 91},
            {"tag": "rb_c4_3", "text": "In the fairy picture, the cedar flute summons golden fish out of the clouds.", "thread": "folktale", "scope": "FICTIONAL_WORLD", "source_id": 91},
            {"tag": "rb_c4_4", "text": "Nora closes the picture book and listens to real swallows under the eaves.", "thread": "routine"},
            {"tag": "rb_c4_5", "text": "Caleb sweeps wood shavings off the porch steps before dusk.", "thread": "routine"},
            {"tag": "rb_c4_6", "text": "Lantern light warms the windows along the Riverbend lane.", "thread": "routine"},
        ], 3),
        ("RB05_AMBER_LANTERN", "lantern", [
            {"tag": "rb_c5_1", "text": "Owen hangs the old amber lantern on the iron hook by the boathouse gate.", "thread": "lantern", "loc": "unresolvable"},
            {"tag": "rb_c5_2", "text": "Fog rolls thick across the gravel bend until the far bank disappears.", "thread": "routine"},
            {"tag": "rb_c5_3", "text": "By midnight the iron hook swings empty and the amber lantern has vanished into the fog.", "thread": "lantern", "loc": "unresolvable", "rev_kind": "CONTRADICT", "rev_target_tag": "rb_c5_1"},
            {"tag": "rb_c5_4", "text": "No footprints or tracks remain anywhere on the wet gravel beside the gate.", "thread": "lantern", "loc": "unresolvable"},
            {"tag": "rb_c5_5", "text": "Tessa checks the ferry rope and locks the wooden oar box.", "thread": "routine"},
            {"tag": "rb_c5_6", "text": "Quiet water laps steadily against the stone pilings.", "thread": "routine"},
        ], 3),
        ("RB06_WEATHERVANE_LEAD", "weathervane", [
            {"tag": "rb_c6_1", "text": "Jasper paints a bright tin weathervane shaped like a trout on the blacksmith anvil.", "thread": "weathervane", "loc": "blacksmith"},
            {"tag": "rb_c6_2", "text": "Sparks fade in the forge while Caleb sharpens two garden shears.", "thread": "routine"},
            {"tag": "rb_c6_3", "text": "Before noon the painted weathervane disappears from the cooling rack outside the forge.", "thread": "weathervane", "loc": "ferry_shed", "rev_kind": "CONTRADICT", "rev_target_tag": "rb_c6_1"},
            {"tag": "rb_c6_4", "text": "Fresh blue paint smudges mark the wooden latch of the ferry shed.", "thread": "weathervane", "loc": "ferry_shed"},
            {"tag": "rb_c6_5", "text": "Tessa insists nobody opened the ferry shed, though a narrow gap opens beneath the floorboards.", "thread": "weathervane", "loc": "ferry_shed", "scope": "REPORTED_CLAIM", "source_id": 14},
            {"tag": "rb_c6_6", "text": "Caleb coils wire along the blacksmith wall and washes soot from his hands.", "thread": "routine"},
        ], 3),
        ("RB07_BELL_TOWER_CLUE", "compass", [
            {"tag": "rb_c7_1", "text": "Pippin the crow perches high on the bell tower ledge dropping small twigs onto the cobblestones.", "thread": "compass", "loc": "bell_tower"},
            {"tag": "rb_c7_2", "text": "Nora shades her eyes and spots a glint of copper catching sunlight beside the bell tower nest.", "thread": "compass", "loc": "bell_tower"},
            {"tag": "rb_c7_3", "text": "Caleb fetches the orchard ladder from behind the carpenter's wall.", "thread": "compass", "loc": "bell_tower"},
            {"tag": "rb_c7_4", "text": "Tessa holds the base of the wooden ladder steady against the mossy stone.", "thread": "routine"},
            {"tag": "rb_c7_5", "text": "Nora climbs to the ledge and lifts her grandfather's copper compass straight out of Pippin's nest.", "thread": "compass", "loc": "bell_tower", "rev_kind": "CORROBORATE", "rev_target_tag": "rb_c1_5"},
            {"tag": "rb_c7_6", "text": "Pippin hops indignantly to the roof ridge while Nora slips the copper compass safely into her coat.", "thread": "compass", "loc": "bell_tower"},
        ], 3),
        ("RB08_FLUTE_DEEPENS", "flute", [
            {"tag": "rb_c8_1", "text": "Finn searches beneath the stone arches of the cedar bridge where Clara heard the whistle.", "thread": "flute", "loc": "cedar_bridge"},
            {"tag": "rb_c8_2", "text": "Under the bridge arch Finn finds only the frayed leather strap from the cedar flute, not the flute itself.", "thread": "flute", "loc": "willow_hollow", "rev_kind": "CONTRADICT", "rev_target_tag": "rb_c2_5"},
            {"tag": "rb_c8_3", "text": "Muddy paw prints beside the frayed strap trail upstream toward the hollow willow trunk.", "thread": "flute", "loc": "willow_hollow"},
            {"tag": "rb_c8_4", "text": "Rufus the terrier barks playfully from the upper bank and trots toward the willow hollow.", "thread": "flute", "loc": "willow_hollow"},
            {"tag": "rb_c8_5", "text": "Clara pauses on the bridge railing wondering why the flute moved farther upstream.", "thread": "flute", "loc": "willow_hollow"},
            {"tag": "rb_c8_6", "text": "Small ripples widen across the pool beneath the willow roots.", "thread": "routine"},
        ], 3),
        ("RB09_GREENHOUSE_FOUND", "locket", [
            {"tag": "rb_c9_1", "text": "Maeve follows the muddy boot prints along the gravel walk into the warm glass greenhouse.", "thread": "locket", "loc": "greenhouse"},
            {"tag": "rb_c9_2", "text": "Rows of clay pots sit damp from morning watering along the cedar shelves.", "thread": "routine"},
            {"tag": "rb_c9_3", "text": "Jasper explains that he carried a tray of rosemary flats straight into the greenhouse.", "thread": "locket", "loc": "greenhouse", "scope": "REPORTED_CLAIM", "source_id": 15},
            {"tag": "rb_c9_4", "text": "Tangled in the twine around Jasper's rosemary flat hangs Maeve's silver locket.", "thread": "locket", "loc": "greenhouse", "rev_kind": "CORROBORATE", "rev_target_tag": "rb_c3_4"},
            {"tag": "rb_c9_5", "text": "Maeve unhooks the silver chain and laughs with relief that the locket merely snagged on the tray.", "thread": "locket", "loc": "greenhouse"},
            {"tag": "rb_c9_6", "text": "Warm steam clouds the greenhouse panes as sunlight breaks through.", "thread": "routine"},
        ], 3),
        ("RB10_SUNKEN_MAP", "map", [
            {"tag": "rb_c10_1", "text": "Caleb spreads the rolled river map across the barrel beside the stone jetty.", "thread": "map", "loc": "unresolvable"},
            {"tag": "rb_c10_2", "text": "A sudden gust whips across the water and lifts the corner of the parchment.", "thread": "map", "loc": "unresolvable"},
            {"tag": "rb_c10_3", "text": "Before Caleb can catch it, the river map tumbles off the barrel and vanishes down the rapids.", "thread": "map", "loc": "unresolvable", "rev_kind": "CONTRADICT", "rev_target_tag": "rb_c10_1"},
            {"tag": "rb_c10_4", "text": "Nora scans the swirling foam below the weir but sees no trace of parchment anywhere.", "thread": "map", "loc": "unresolvable"},
            {"tag": "rb_c10_5", "text": "Owen brings fresh bread from the bakery cart along the quay.", "thread": "routine"},
            {"tag": "rb_c10_6", "text": "Gulls wheel overhead as the afternoon breeze settles.", "thread": "routine"},
        ], 3),
        ("RB11_WEATHERVANE_DEEPENS", "weathervane", [
            {"tag": "rb_c11_1", "text": "Jasper lifts the loose floorboard inside the ferry shed where the blue paint smudged.", "thread": "weathervane", "loc": "ferry_shed"},
            {"tag": "rb_c11_2", "text": "Beneath the floorboards lies a single bent tin fin, while the main weathervane body is gone.", "thread": "weathervane", "loc": "boathouse_loft", "rev_kind": "CONTRADICT", "rev_target_tag": "rb_c6_4"},
            {"tag": "rb_c11_3", "text": "A scraped drag mark leads out the back slats straight toward the boathouse loft ladder.", "thread": "weathervane", "loc": "boathouse_loft"},
            {"tag": "rb_c11_4", "text": "Tessa remembers seeing two raccoons scrambling up the boathouse loft beams at dawn.", "thread": "weathervane", "loc": "boathouse_loft", "scope": "REPORTED_CLAIM", "source_id": 14},
            {"tag": "rb_c11_5", "text": "Jasper pockets the bent tin fin and looks up at the shadowy boathouse eaves.", "thread": "weathervane", "loc": "boathouse_loft"},
            {"tag": "rb_c11_6", "text": "Oars clatter softly as a ferry boat nudges the dock pilings.", "thread": "routine"},
        ], 3),
        ("RB12_SECOND_FOLKTALE", "folktale", [
            {"tag": "rb_c12_1", "text": "In the bedtime chronicle, the iron badger hides the painted weathervane inside a volcano.", "thread": "folktale", "scope": "FICTIONAL_WORLD", "source_id": 92},
            {"tag": "rb_c12_2", "text": "In that same tall tale, the amber lantern lights a palace under the sea.", "thread": "folktale", "scope": "FICTIONAL_WORLD", "source_id": 92},
            {"tag": "rb_c12_3", "text": "In the illustrated legend, the river map folds itself into a paper eagle.", "thread": "folktale", "scope": "FICTIONAL_WORLD", "source_id": 92},
            {"tag": "rb_c12_4", "text": "Finn shuts the storybook and checks the latch on the millhouse window.", "thread": "routine"},
            {"tag": "rb_c12_5", "text": "Crickets chirp steadily along the damp stone wall.", "thread": "routine"},
            {"tag": "rb_c12_6", "text": "Stars reflect cleanly in the calm bend of the river.", "thread": "routine"},
        ], 3),
        ("RB13_WILLOW_HOLLOW_FLUTE", "flute", [
            {"tag": "rb_c13_1", "text": "Finn kneels beside the mossy hollow willow trunk upstream from the cedar bridge.", "thread": "flute", "loc": "willow_hollow"},
            {"tag": "rb_c13_2", "text": "Rufus the terrier wags his tail and scratches at a pile of dry oak leaves inside the hollow.", "thread": "flute", "loc": "willow_hollow"},
            {"tag": "rb_c13_3", "text": "Beneath the dry leaves rests Finn's carved cedar flute, chewed slightly near the mouthpiece.", "thread": "flute", "loc": "willow_hollow", "rev_kind": "CORROBORATE", "rev_target_tag": "rb_c8_2"},
            {"tag": "rb_c13_4", "text": "Finn blows a clear low note on the cedar flute and grins at Rufus.", "thread": "flute", "loc": "willow_hollow"},
            {"tag": "rb_c13_5", "text": "Clara waves from the cedar bridge hearing the familiar tune echo downstream.", "thread": "flute", "loc": "willow_hollow"},
            {"tag": "rb_c13_6", "text": "Morning mist lifts gently above the willow branches.", "thread": "routine"},
        ], 3),
        ("RB14_BOATHOUSE_LOFT_VANE", "weathervane", [
            {"tag": "rb_c14_1", "text": "Jasper climbs the wooden ladder into the dim boathouse loft carrying a small lantern.", "thread": "weathervane", "loc": "boathouse_loft"},
            {"tag": "rb_c14_2", "text": "Dust motes drift over folded canvas sails stacked along the rafters.", "thread": "routine"},
            {"tag": "rb_c14_3", "text": "Wedged between two rolled sails shines the blue painted trout weathervane.", "thread": "weathervane", "loc": "boathouse_loft", "rev_kind": "CORROBORATE", "rev_target_tag": "rb_c11_2"},
            {"tag": "rb_c14_4", "text": "Two raccoons peer briefly from the gable beam before scurrying out onto the roof.", "thread": "weathervane", "loc": "boathouse_loft"},
            {"tag": "rb_c14_5", "text": "Jasper carries the painted weathervane down the ladder to bolt it securely onto the forge roof.", "thread": "weathervane", "loc": "boathouse_loft"},
            {"tag": "rb_c14_6", "text": "Tessa sweeps pine needles off the boathouse ramp.", "thread": "routine"},
        ], 3),
        ("RB15_MARKET_AFTERNOON", "routine", [
            {"tag": "rb_c15_1", "text": "Nora checks her grandfather's copper compass needle as she walks past the millhouse lane.", "thread": "compass", "loc": "bell_tower"},
            {"tag": "rb_c15_2", "text": "Maeve wears her silver locket while sorting dried chamomile bundles on the apothecary table.", "thread": "locket", "loc": "greenhouse"},
            {"tag": "rb_c15_3", "text": "Finn plays a lively reel on the cedar flute while Rufus naps beside the stone bench.", "thread": "flute", "loc": "willow_hollow"},
            {"tag": "rb_c15_4", "text": "The newly mounted blue weathervane spins smoothly above the blacksmith forge in the west wind.", "thread": "weathervane", "loc": "boathouse_loft"},
            {"tag": "rb_c15_5", "text": "Owen still glances at the empty iron hook by the gate where the amber lantern once hung.", "thread": "lantern", "loc": "unresolvable"},
            {"tag": "rb_c15_6", "text": "Caleb sketches a fresh shoreline chart on clean paper to replace the lost river map.", "thread": "map", "loc": "unresolvable"},
        ], 3),
        ("RB16_AUTUMN_SQUALL", "routine", [
            {"tag": "rb_c16_1", "text": "Dark clouds gather above the stone arches of the cedar bridge before supper.", "thread": "routine"},
            {"tag": "rb_c16_2", "text": "Caleb ties the wooden skiff firmly to the iron ring on the timber dock.", "thread": "routine"},
            {"tag": "rb_c16_3", "text": "Rain rattles against the glass greenhouse roof while Maeve latches the vent.", "thread": "routine"},
            {"tag": "rb_c16_4", "text": "Pippin the crow tucks under the dry eaves of the bell tower watching the rain.", "thread": "compass"},
            {"tag": "rb_c16_5", "text": "Warm hearth smoke curls from the apothecary and blacksmith chimneys.", "thread": "routine"},
            {"tag": "rb_c16_6", "text": "Thunder rolls distantly down the valley and fades.", "thread": "routine"},
        ], 3),
        ("RB17_CLEAR_MORNING", "routine", [
            {"tag": "rb_c17_1", "text": "Clear sunlight glints on wet cobblestones all along the Riverbend quay.", "thread": "routine"},
            {"tag": "rb_c17_2", "text": "Nora and Caleb check the compass bearing across the flooded bend.", "thread": "compass"},
            {"tag": "rb_c17_3", "text": "Clara brings warm cider out to the millhouse steps for Finn and Jasper.", "thread": "routine"},
            {"tag": "rb_c17_4", "text": "Tessa ferries two baskets of apples across to the far landing.", "thread": "routine"},
            {"tag": "rb_c17_5", "text": "Rufus chases drifting maple leaves beneath the hollow willow tree.", "thread": "flute"},
            {"tag": "rb_c17_6", "text": "The river runs bright and steady under the cedar bridge.", "thread": "routine"},
        ], 3),
        ("RB18_EVENING_ALMANAC", "routine", [
            {"tag": "rb_c18_1", "text": "Nora writes the week's quiet happenings into the cloth-bound Riverbend almanac.", "thread": "routine"},
            {"tag": "rb_c18_2", "text": "The copper compass, silver locket, cedar flute, and painted weathervane are all safely accounted for.", "thread": "routine"},
            {"tag": "rb_c18_3", "text": "Only the amber lantern and the sunken river map remain unexplained mysteries of the bend.", "thread": "routine"},
            {"tag": "rb_c18_4", "text": "Owen dims the apothecary lamp as fog settles softly over the water.", "thread": "routine"},
            {"tag": "rb_c18_5", "text": "The bell tower chimes nine slow notes across the dark village.", "thread": "routine"},
            {"tag": "rb_c18_6", "text": "Riverbend rests quietly beneath a clear autumn sky.", "thread": "routine"},
        ], 3),
    ]

    for ch_i, (ep_id, fam, evs, sil_n) in enumerate(chapters):
        base_t = ch_i * 4000
        local_id_map: Dict[str, int] = {}
        for k, ev in enumerate(evs):
            tag = ev.get("tag", "")
            if tag:
                local_id_map[tag] = idx
            rev_target_tag = ev.get("rev_target_tag", "")
            rev_target_idx = local_id_map.get(rev_target_tag, -1)
            if rev_target_tag and rev_target_idx < 0:
                for prev in reversed(items):
                    if prev.get("_tag") == rev_target_tag:
                        rev_target_idx = prev["id"]
                        break
            scope_kind = ev.get("scope", "DIRECT_OBSERVED")
            is_rev = 1 if ev.get("rev_kind") else 0
            rev_kind_id = rev_kind_map.get(ev.get("rev_kind", ""), -1)
            items.append({
                "id": idx,
                "_tag": tag,
                "split": "holdout_relation",
                "family": fam,
                "subgroup": ev.get("thread", fam),
                "episode_id": ep_id,
                "text": ev["text"],
                "sim_time_ms": base_t + k * 250,
                "is_silence": 0,
                "is_revision": is_rev,
                "revision_kind_id": rev_kind_id,
                "revision_target_idx": rev_target_idx,
                "scope_kind_id": scope_id_map[scope_kind],
                "source_id": int(ev.get("source_id", 1)),
                "role_id": 0,
                "member_role_id": 0,
                "depicted_hint": 1 if scope_kind in ("DEPICTED_MEDIA", "FICTIONAL_WORLD") else 0,
                "track_hint": 1,
                "group_id": (ch_i % 3) + 1,
                "ledger_state": ev.get("loc", ""),
                "ledger_thread": ev.get("thread", fam),
                "ledger_expected_location": ev.get("loc", ""),
                "hidden_entity_ids": [],
                "prefix_hash": hashlib.sha256(ev["text"].encode()).hexdigest()[:16],
            })
            idx += 1
        for s in range(sil_n):
            items.append({
                "id": idx,
                "_tag": f"{ep_id}_sil_{s}",
                "split": "holdout_relation",
                "family": "silence",
                "subgroup": "silence",
                "episode_id": ep_id,
                "text": "",
                "sim_time_ms": base_t + (len(evs) + s) * 250,
                "is_silence": 1,
                "is_revision": 0,
                "revision_kind_id": -1,
                "revision_target_idx": -1,
                "scope_kind_id": 1,
                "source_id": 0,
                "role_id": 0,
                "member_role_id": 0,
                "depicted_hint": 0,
                "track_hint": 1,
                "group_id": (ch_i % 3) + 1,
                "ledger_state": "silence",
                "ledger_thread": "silence",
                "ledger_expected_location": "",
                "hidden_entity_ids": [],
                "prefix_hash": "",
            })
            idx += 1

    # 6-location nonlinguistic LookChannel covering confirmatory, deepening, and empty checks!
    look_locs = [
        {
            "loc_id": "bell_tower",
            "anchor_text": "The mossy stone bell tower ledge where Pippin the crow builds a twig nest.",
            "observations": {
                "compass": "Inside Pippin's twig nest on the bell tower ledge glints Nora's copper compass.",
                "empty": "Wind whistles past empty bell tower rafters with only dry twigs.",
            },
        },
        {
            "loc_id": "greenhouse",
            "anchor_text": "The warm glass greenhouse lined with damp clay pots and rosemary flats.",
            "observations": {
                "locket": "Tangled in twine beside Jasper's rosemary flat in the greenhouse hangs Maeve's silver locket.",
                "empty": "Green rosemary leaves and damp clay pots sit quietly in the glass greenhouse.",
            },
        },
        {
            "loc_id": "cedar_bridge",
            "anchor_text": "The damp stone arches beneath the cedar bridge over the shallow bend.",
            "observations": {
                "flute": "Under the cedar bridge arch lies a frayed leather flute strap with muddy paw prints leading toward the willow hollow.",
                "empty": "Clear water flows smoothly under the empty stone arches of the cedar bridge.",
            },
        },
        {
            "loc_id": "willow_hollow",
            "anchor_text": "The mossy hollow willow trunk upstream where dry oak leaves gather.",
            "observations": {
                "flute": "Beneath dry oak leaves inside the hollow willow trunk rests Finn's carved cedar flute.",
                "empty": "Dry oak leaves rustle quietly inside the empty hollow willow trunk.",
            },
        },
        {
            "loc_id": "ferry_shed",
            "anchor_text": "The timber ferry shed with blue paint smudges along its wooden latch and loose floorboards.",
            "observations": {
                "weathervane": "Beneath the ferry shed floorboards lies a bent tin fin with drag marks leading toward the boathouse loft.",
                "empty": "Coiled ropes and stacked oars sit neatly inside the quiet ferry shed.",
            },
        },
        {
            "loc_id": "boathouse_loft",
            "anchor_text": "The shadowy wooden boathouse loft stacked with folded canvas sails.",
            "observations": {
                "weathervane": "Wedged between two rolled canvas sails in the boathouse loft shines Jasper's blue painted trout weathervane.",
                "empty": "Folded canvas sails gather dust quietly in the empty boathouse loft.",
            },
        },
    ]
    return items, look_locs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("/mnt/work/v4_scratch/campaign05/corpus"))
    ap.add_argument("--embed-url", type=str, default="http://127.0.0.1:8081/v1/embeddings")
    ap.add_argument("--model", type=str, default="embed")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Fit train-only PCA basis strictly on Meadowbrook (train_dev) so Riverbend never leaks into PCA!
    base_items, _ = build_stories()
    train_items = [it for it in base_items if it["split"] == "train_dev"]
    train_single_texts = [it["text"] if it["is_silence"] == 0 else "quiet pause" for it in train_items]
    train_ctx_texts: List[str] = []
    hist: List[str] = []
    last_ep = ""
    for it in train_items:
        if it["episode_id"] != last_ep:
            hist = []
            last_ep = it["episode_id"]
        if it["is_silence"] == 0:
            hist.append(it["text"])
            train_ctx_texts.append(" ".join(hist[-4:]))
        else:
            train_ctx_texts.append(" ".join(hist[-3:]) if hist else "quiet pause")

    print(f"Embedding {len(train_items)} Meadowbrook train_dev items for train-only PCA...")
    raw_tr_s = embed_texts_http(train_single_texts, url=args.embed_url, model=args.model)
    raw_tr_c = embed_texts_http(train_ctx_texts, url=args.embed_url, model=args.model)
    P_single, mu_s = fit_pca_basis(raw_tr_s, 256)
    P_ctx, mu_c = fit_pca_basis(raw_tr_c, 256)

    # 2. Build & embed 18-chapter Riverbend Almanac (holdout_relation)
    rb_items, rb_locs = build_riverbend_almanac()
    rb_single_texts = [it["text"] if it["is_silence"] == 0 else "quiet pause" for it in rb_items]
    rb_ctx_texts: List[str] = []
    hist = []
    last_ep = ""
    for it in rb_items:
        if it["episode_id"] != last_ep:
            hist = []
            last_ep = it["episode_id"]
        if it["is_silence"] == 0:
            hist.append(it["text"])
            rb_ctx_texts.append(" ".join(hist[-4:]))
        else:
            rb_ctx_texts.append(" ".join(hist[-3:]) if hist else "quiet pause")

    print(f"Embedding {len(rb_items)} Riverbend Almanac items ({sum(1 for x in rb_items if x['is_silence']==0)} events + {sum(1 for x in rb_items if x['is_silence']==1)} silence)...")
    raw_rb_s = embed_texts_http(rb_single_texts, url=args.embed_url, model=args.model)
    raw_rb_c = embed_texts_http(rb_ctx_texts, url=args.embed_url, model=args.model)

    def proj_mv(rs: np.ndarray, rc: np.ndarray) -> np.ndarray:
        es = (rs - mu_s) @ P_single.T
        es = es / np.maximum(np.linalg.norm(es, axis=1, keepdims=True), 1e-8)
        ec = (rc - mu_c) @ P_ctx.T
        ec = ec / np.maximum(np.linalg.norm(ec, axis=1, keepdims=True), 1e-8)
        mv = np.concatenate([es[:, :128], ec[:, :128]], axis=1)
        return mv / np.maximum(np.linalg.norm(mv, axis=1, keepdims=True), 1e-8)

    E_mv = proj_mv(raw_rb_s, raw_rb_c)

    # Embed 6-location LookChannel
    loc_texts: List[str] = []
    for loc in rb_locs:
        loc_texts.append(loc["anchor_text"])
        for _, txt in sorted(loc["observations"].items()):
            loc_texts.append(txt)
    raw_loc = embed_texts_http(loc_texts, url=args.embed_url, model=args.model)
    loc_mv = proj_mv(raw_loc, raw_loc)

    cursor = 0
    look_list = []
    for loc in rb_locs:
        ent = {
            "loc_id": loc["loc_id"],
            "anchor_text": loc["anchor_text"],
            "anchor_mv_256": [round(float(x), 6) for x in loc_mv[cursor]],
            "observations": {},
        }
        cursor += 1
        for th, txt in sorted(loc["observations"].items()):
            ent["observations"][th] = {
                "text": txt,
                "mv_256": [round(float(x), 6) for x in loc_mv[cursor]],
            }
            cursor += 1
        look_list.append(ent)

    bin_path = args.out_dir / "riverbend_c05_long_mv.bin"
    h_mv = write_v4_bin(bin_path, E_mv)

    public_items = [{k: v for k, v in it.items() if not k.startswith("_") and not k.startswith("ledger_")} for it in rb_items]
    (args.out_dir / "riverbend_c05_long_items.json").write_text(json.dumps({"items": public_items}, indent=2))

    ledger_items = [{
        "id": it["id"], "tag": it["_tag"], "split": "holdout_c05",
        "episode_id": it["episode_id"], "family": it["family"], "subgroup": it["subgroup"],
        "text": it["text"], "is_silence": it["is_silence"], "is_revision": it["is_revision"],
        "revision_target_idx": it["revision_target_idx"], "scope_kind_id": it["scope_kind_id"],
        "source_id": it["source_id"], "ledger_state": it["ledger_state"],
        "ledger_thread": it["ledger_thread"], "ledger_expected_location": it["ledger_expected_location"],
    } for it in rb_items]

    audit = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "world": "Riverbend Almanac (18 chapters, 108 events + 54 silence beats, 6 look locations)",
        "embed_model": "Qwen3-Embedding-0.6B-Q8_0 (CPU loopback, train-only Meadowbrook PCA)",
        "sha256_mv": h_mv,
        "multiview_128_128": geometry_audit("multiview_128_128", E_mv, rb_items),
    }
    (args.out_dir / "riverbend_c05_long_ledger.json").write_text(json.dumps({
        "audit": audit,
        "items": ledger_items,
        "look_channels": {"holdout_c05": look_list},
    }, indent=2))
    print("RIVERBEND_ALMANAC_READY:", json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
