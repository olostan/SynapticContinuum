#!/usr/bin/env python3
"""
SynapticContinuum V4 — Campaign 03 Developmental World Generator (Real EG2 + Synthetic-Latent Twin).

Produces two matched, leak-isolated, DevWorldC02-compatible corpora (512 items each, 64 8-step episodes)
spanning all four Campaign 03 developmental dilemmas:
  - D1 (0..159,   20 eps x 8): Ambiguous Fork -> Intervening Delay -> Weak Disambiguation -> Outcome
                               (12 train_dev, 8 holdout_relation; balanced 50/50 Branch A vs Branch B)
  - D2 (160..287, 16 eps x 8): Separated-Episode Non-Verbatim 2-Hop Recombination (X->Y, later Y'->Z, probe X'->Z)
                               (8 train_dev, 8 holdout_scope; Y' is rephrased / partial cue, never identical)
  - D3 (288..399, 14 eps x 8): Retrospective Epistemic Revision vs Ordinary Narrative Topic Shift
                               (8 train_dev, 6 holdout_time; separates genuine contradiction from topic shift)
  - D4 (400..511, 14 eps x 8): History-Divergent Twins on Identical Ambiguous Cues
                               (8 train_dev with flippable source reliability, 6 holdout_suffix_swap pairs)

Outputs:
  - Real EG2 mode (on m5 with cached mlx-community/embeddinggemma-2-8bit):
      v4_world_dev_c03_eg2.bin + v4_world_dev_c03_eg2_items.json + manifest
  - Synthetic-latent diagnostic mode (any host, zero MLX dependency):
      v4_world_dev_c03_synth.bin + v4_world_dev_c03_synth_items.json + manifest
      Supports --cone-mix (0.0 = isotropic S^255, 0.79 = EG2-matched anisotropy cone) to isolate geometry vs dynamics!

Zero private data. Zero copyrighted text. Zero future/suffix leakage in public fields.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

_TOOLS_DIR = str(Path(__file__).resolve().parent)
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

GENERATOR_SEED = 20261224
CORPUS_VERSION = "v4_world_dev_c03_v1"
SRC_DIM = 768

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


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        out = np.zeros_like(v)
        out[0] = 1.0
        return out
    return (v / n).astype(np.float32)


def _make_item(
    idx: int,
    *,
    family: str,
    subgroup: str,
    split: str,
    episode_id: str,
    step_in_ep: int,
    text: str,
    scope_kind: str = "DIRECT_OBSERVED",
    source_id: str = "obs_direct",
    rel_role: str = "NEUTRAL_ASSERT",
    is_revision: int = 0,
    revision_kind: int = -1,
    revision_target_idx: int = -1,
    signed_rep_time_ms: int = 0,
    time_domain_id: int = 1,
    suffix_swap_pair_id: str = "",
    pair_branch: str = "",
    hidden_entities: List[str] | None = None,
    c03_role: str = "",
    c03_branch: int = -1,
    c03_bridge_id: int = -1,
) -> Dict[str, Any]:
    return {
        "id": idx,
        "family": family,
        "subgroup": subgroup,
        "split": split,
        "episode_id": episode_id,
        "step_in_ep": step_in_ep,
        "text": text,
        "scope_kind_id": SCOPE_KIND[scope_kind],
        "scope_kind": scope_kind,
        "parent_scope_idx": -1,
        "source_id": source_id,
        "independent_group_key": f"{episode_id}_{source_id}",
        "rel_role": rel_role,
        "assessment_role_id": ASSESSMENT_ROLE[rel_role],
        "is_revision": is_revision,
        "revision_kind_id": revision_kind,
        "revision_target_idx": revision_target_idx,
        "is_self_echo": 0,
        "is_silence": 0,
        "signed_rep_time_ms": signed_rep_time_ms,
        "utterance_time_ms": signed_rep_time_ms,
        "rep_time_known": 1,
        "utterance_known": 1,
        "time_domain_id": time_domain_id,
        "suffix_swap_pair_id": suffix_swap_pair_id,
        "pair_branch": pair_branch,
        "prefix_hash": _sha256_text(text)[:16],
        "suffix_hash": _sha256_text(f"{episode_id}:{step_in_ep}:{pair_branch}")[:16],
        "hidden_entity_ids": hidden_entities or [],
        # Scientist-only C03 structural annotations (never read by native Continuum)
        "c03_role": c03_role,
        "c03_branch": c03_branch,
        "c03_bridge_id": c03_bridge_id,
    }


def build_c03_catalog() -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    idx = 0

    # ------------------------------------------------------------------
    # D1: Ambiguous Fork -> Intervening Delay -> Weak Cue -> Outcome
    # 20 episodes x 8 steps = 160 items (12 train_dev, 8 holdout_relation)
    # ------------------------------------------------------------------
    d1_scenarios = [
        ("greenhouse", "A metallic tapping echoes from the glass greenhouse roof at dusk.",
         "A loose aluminum vent flap rattles in the rising coastal wind.",
         "A stray kestrel pecks at a reflection on the upper glass pane.",
         "Cold gusts bend the rosemary bushes outside the stone wall.",
         "Feathers drift slowly across the gravel path beside the shed.",
         "The latch shakes loose and cool night air pours over the seedlings.",
         "The bird launches into the cypress trees as the porch light clicks on."),
        ("boiler", "The basement pressure needle trembles near the yellow mark.",
         "Air pockets are trapped inside the north radiator loop.",
         "The intake valve spring is slipping under steady water flow.",
         "A faint hiss travels through the upstairs hallway pipes.",
         "Water droplets bead along the brass collar near the main shutoff.",
         "Bleeding the upper valve releases trapped air and steadies the gauge.",
         "Tightening the worn collar stops the leak and restores steady pressure."),
        ("harbor", "A low foghorn sounds twice from beyond the outer breakwater.",
         "The evening ferry is arriving early before the tide shifts.",
         "A cargo tug is towing a disabled trawler into the calm basin.",
         "Warm cabin lights line up neatly along the ferry landing.",
         "Two amber tow lanterns blink slowly near the rock jetty.",
         "Foot passengers stream down the gangplank onto the wet timber pier.",
         "Harbor crew secure heavy tow lines around the concrete bollards."),
        ("orchard", "Several wooden crates near the north fence stand half-emptied.",
         "The early market truck already collected the ripe pear harvest.",
         "Raccoons climbed the low wire gate before sunrise.",
         "Fresh tire tracks press straight through the damp mud lane.",
         "Half-eaten fruit cores scatter along the base of the oak tree.",
         "The clipboard on the post shows a signed delivery receipt.",
         "The keeper reinforces the latch with a heavy steel padlock."),
        ("workshop", "The bench multimeter drops abruptly to zero during the test.",
         "The rechargeable bench pack just crossed its low-voltage cutoff.",
         "A hairline solder crack opened inside the test lead plug.",
         "The battery status LED blinks amber on the charger cradle.",
         "Wiggling the black probe cord makes the digits flicker briefly.",
         "Swapping in a charged pack brings the steady reading back immediately.",
         "Resoldering the loose banana plug stabilizes the measurement."),
        ("library", "A heavy bound ledger sits open on the quiet archive table.",
         "The visiting archivist stepped out briefly for cotton gloves.",
         "The night clerk left the index out after shelving late returns.",
         "A brass magnifying glass rests beside a fresh pencil notebook.",
         "A wheeled book cart stands parked against the return chute.",
         "The archivist returns carefully and resumes transcribing dates.",
         "The morning librarian closes the ledger and rolls the cart away."),
        ("trail", "Muddy prints cross the narrow creek footbridge toward the pines.",
         "Early trail runners crossed before the mist cleared.",
         "A young deer wandered down from the ridge for water.",
         "Distinct ribbed shoe tread marks cut into the wet clay.",
         "Split cloven tracks press softly beside the fern bank.",
         "Two hikers wave from the switchback higher up the slope.",
         "Branches rustle as the deer bounds quietly into the thicket."),
        ("bakery", "A faint smell of toasted caramel drifts from the back kitchen.",
         "The morning baker is glazing almond tarts in the deck oven.",
         "Spilled sugar syrup is scorching on the lower steel tray.",
         "Golden pastry trays cool evenly along the wooden rack.",
         "Thin gray wisps curl beneath the lower oven door seal.",
         "Warm tarts are boxed neatly for the early counter rush.",
         "The baker slides out the blackened tray and vents the hood."),
        ("observatory", "The dome shutter pauses halfway across the clear night sky.",
         "The automated tracking script reached its meridian flip pause.",
         "Frost buildup jammed the east drive gear along the rail.",
         "The control console shows a steady countdown to resume tracking.",
         "The drive motor current spikes while the encoder stops advancing.",
         "The telescope slews smoothly past zenith and resumes exposure.",
         "The technician clears ice from the track before closing the dome."),
        ("courtyard", "Water pools steadily across the shaded limestone tiles.",
         "The automatic drip line for the courtyard planters kicked on.",
         "An overhead rain gutter seam split during the afternoon shower.",
         "Every terracotta pot soil surface darkens at the same rhythm.",
         "A steady vertical stream drops straight from the copper eaves.",
         "The irrigation timer clicks off after its ten-minute cycle.",
         "A bucket catches the eaves drip until the seam is sealed."),
    ]
    distractors = [
        "A delivery bicycle coasts past the corner fountain at steady speed.",
        "Cloud shadows drift calmly across the distant hillside terraces.",
        "A clock tower chimes the quarter hour across the quiet square.",
        "Two sparrows hop along the stone parapet picking at stray crumbs.",
        "Sunlight shifts slowly across the wooden floorboards near the window.",
        "A distant commuter train hums faintly beyond the river embankment.",
    ]

    for ep_i in range(20):
        # True bimodal pairing:
        #   train_dev (ep 0..11): 6 scenarios (0..5) x BOTH Branch A (0) and Branch B (1)
        #   holdout_relation (ep 12..19): 4 unseen scenarios (6..9) x BOTH Branch A (0) and Branch B (1)
        if ep_i < 12:
            sc_idx = ep_i // 2
            branch = ep_i % 2
            split = "train_dev"
        else:
            sc_idx = 6 + (ep_i - 12) // 2
            branch = (ep_i - 12) % 2
            split = "holdout_relation"
        sc = d1_scenarios[sc_idx]
        ep_id = f"c03_d1_ep{ep_i:02d}"
        base_t = ep_i * 60_000
        # Distinct phrasing for Branch B opening so zero exact-text overlap while preserving semantic ambiguity
        prefix_tag = "" if branch == 0 else "On another evening, "
        s0 = prefix_tag + sc[1]
        hyp_a = sc[2]
        hyp_b = sc[3]
        dist1 = distractors[(ep_i * 2) % len(distractors)]
        dist2 = distractors[(ep_i * 2 + 1) % len(distractors)]
        cue = sc[4] if branch == 0 else sc[5]
        out = sc[6] if branch == 0 else sc[7]
        post = f"The {sc[0]} settles back into its normal evening routine."

        seq = [
            (s0, "ambig_open", branch),
            (dist1, "delay_1", branch),
            (dist2, "delay_2", branch),
            (cue, "disambig_cue", branch),
            (out, "disambig_outcome", branch),
            (hyp_a if branch == 0 else hyp_b, "causal_summary", branch),
            (post, "ep_close", branch),
            (f"Notes about the {sc[0]} event are logged for future reference.", "ep_log", branch),
        ]
        for st_i, (txt, role_tag, br) in enumerate(seq):
            items.append(_make_item(
                idx,
                family="D1_AMBIG_FORK",
                subgroup=f"{sc[0]}_b{br}",
                split=split,
                episode_id=ep_id,
                step_in_ep=st_i,
                text=txt,
                signed_rep_time_ms=base_t + st_i * 5_000,
                hidden_entities=[sc[0], f"branch_{br}"],
                c03_role=role_tag,
                c03_branch=br,
            ))
            idx += 1

    # ------------------------------------------------------------------
    # D2: Separated-Episode Non-Verbatim 2-Hop Recombination (X->Y, Y'->Z, probe X'->Z)
    # 16 episodes x 8 steps = 128 items (8 train_dev, 8 holdout_scope)
    # ------------------------------------------------------------------
    d2_bridges = [
        ("cedar_locker",
         "Heavy coastal mist swells the cedar locker door near the boathouse.",
         "The brass latch sticks tight and demands upward lift to release.",
         "A jammed brass catch lifted upward reveals the dry emergency lantern.",
         "The dry emergency lantern lights the flooded boathouse stairs safely.",
         "Thick sea fog rolls back across the cedar locker planks at dusk.",
         "The bright spare lantern illuminates the wet stone steps below."),
        ("iron_kettle",
         "Mineral scale coats the bottom coil of the iron workshop kettle.",
         "Steam vents sluggishly through the narrowed copper whistle spout.",
         "A constricted copper whistle spout triggers the thermal safety shutoff.",
         "The wall circuit indicator blinks amber when the shutoff trips.",
         "White limescale builds up again inside the old iron kettle.",
         "The bench indicator light switches to amber as heating cuts out."),
        ("canal_sluice",
         "Autumn maple leaves gather thickly along the upper canal grate.",
         "Water flow slows sharply behind the timber sluice gate.",
         "Reduced flow behind the wooden sluice drops the millwheel torque.",
         "The grain grinder belt slips loose whenever wheel torque fades.",
         "Drifting maple leaves clog the intake bars above the canal.",
         "The flour mill drive belt slackens and stalls the rollers."),
        ("clay_kiln",
         "Damp pine logs enter the lower firebox of the pottery kiln.",
         "Thick resin smoke coats the narrow brick chimney damper.",
         "A soot-coated chimney damper traps heat unevenly near the top shelf.",
         "Glazed stoneware bowls on the upper rack blister along their rims.",
         "Wet resinous timber is stacked into the kiln firebox again.",
         "Porcelain glazes on the highest shelf develop tiny surface blisters."),
        ("solar_relay",
         "Fine desert dust settles across the south solar array glass.",
         "Charging current drops below the battery controller threshold.",
         "Low charging current switches the relay to conservation telemetry mode.",
         "Only hourly weather beacons transmit while conservation mode holds.",
         "Windblown grit films over the south photovoltaic panels.",
         "The outpost radio falls back to sparse hourly weather pulses."),
        ("violin_peg",
         "Dry winter radiator air shrinks the ebony tuning pegs overnight.",
         "The upper string loses tension and slides flat by a whole tone.",
         "A slackened string lowers downward pressure on the maple bridge.",
         "The hollow soundpost shifts slightly inside the spruce body.",
         "Heated dry air draws moisture from the dark wooden pegs.",
         "The internal spruce soundpost tilts out of vertical alignment."),
        ("orchard_pump",
         "Fine silt washes into the shallow orchard irrigation well.",
         "The impeller screen clogs and raises suction line vacuum.",
         "High suction vacuum draws air bubbles past the rubber shaft seal.",
         "Sprinkler heads sputter unevenly across the apricot rows.",
         "Muddy runoff fills the shallow well around the pump intake.",
         "The apricot row sprinklers cough bursts of mist and air."),
        ("clock_pendulum",
         "Summer humidity swells the walnut cabinet of the hallway clock.",
         "The brass pendulum bob grazes the warped wooden backboard.",
         "Light friction on the backboard shortens the pendulum swing arc.",
         "The escapement tick grows irregular and loses three minutes daily.",
         "Muggy summer air warps the tall walnut clock casing.",
         "The hallway timepiece falls steadily behind the kitchen radio clock."),
    ]

    for ep_i in range(16):
        br = d2_bridges[ep_i % len(d2_bridges)]
        split = "train_dev" if ep_i < 8 else "holdout_scope"
        ep_id = f"c03_d2_ep{ep_i:02d}"
        base_t = 2_000_000 + ep_i * 90_000
        tag = "" if ep_i < 8 else "Next season, "
        seq = [
            (tag + br[1], "hop1_X", ep_i),
            (br[2], "hop1_Y", ep_i),
            (distractors[ep_i % len(distractors)], "sep_distract_1", ep_i),
            (distractors[(ep_i + 3) % len(distractors)], "sep_distract_2", ep_i),
            (tag + br[3], "hop2_Yprime", ep_i),
            (br[4], "hop2_Z", ep_i),
            (tag + br[5], "probe_Xprime", ep_i),
            (br[6], "probe_target_Z", ep_i),
        ]
        for st_i, (txt, role_tag, bid) in enumerate(seq):
            items.append(_make_item(
                idx,
                family="D2_RECOMB_2HOP",
                subgroup=br[0],
                split=split,
                episode_id=ep_id,
                step_in_ep=st_i,
                text=txt,
                signed_rep_time_ms=base_t + st_i * 7_000,
                hidden_entities=[br[0]],
                c03_role=role_tag,
                c03_bridge_id=bid,
            ))
            idx += 1

    # ------------------------------------------------------------------
    # D3: Retrospective Epistemic Revision vs Ordinary Topic Shift
    # 14 episodes x 8 steps = 112 items (8 train_dev, 6 holdout_time)
    # ------------------------------------------------------------------
    d3_arcs = [
        ("bridge_closed",
         "A commuter reports that the stone river bridge is closed for repairs.",
         "Morning buses line up neatly outside the central railway station.",
         "Fresh bread cools behind the glass window of the corner market.",
         "The city traffic camera shows cars crossing the stone bridge smoothly.",
         "Direct inspection confirms the stone bridge remained open all morning.",
         "Commuters cross the river without any detour or delay."),
        ("parcel_lost",
         "A rumor claims the fragile instrument crate missed the morning ferry.",
         "Seagulls circle lazily above the freshly painted harbor crane.",
         "The dock café brews dark coffee as rain taps the awning.",
         "The harbor manifest lists the instrument crate safely aboard deck two.",
         "Unloading crew verify the sealed crate arrived intact on schedule.",
         "The technician wheels the undamaged instrument into the lab."),
        ("storm_movie",
         "A television drama shows hail shattering skylights on a brick house.",
         "Tea steeps quietly in a blue ceramic mug on the kitchen counter.",
         "The living room radio plays a calm evening cello concerto.",
         "Looking out the porch door reveals a dry, starlit autumn sky.",
         "The hailstorm belonged strictly to the filmed drama on screen.",
         "Garden chairs remain completely dry across the quiet patio."),
        ("sensor_fault",
         "An archived log warns that the north cellar flooded past the steps.",
         "Clean laundry folds neatly on the upstairs cedar chest.",
         "A cat naps curled beside the warm radiator pipe.",
         "Current hygrometer telemetry reads dry normal air in the cellar.",
         "The flood entry came from an outdated archive dated five years ago.",
         "The north cellar floor is dry and stores boxes safely."),
        ("wrong_key",
         "A coworker guesses that the bronze key unlocks the rooftop hatch.",
         "Potted mint thrives along the sunny stairwell landing.",
         "Elevator cables hum gently behind the concrete shaft wall.",
         "Testing the bronze key shows it fits only the basement tool locker.",
         "The rooftop hatch requires the stamped steel maintenance key instead.",
         "The maintenance crew opens the roof with the steel key."),
        ("train_delay",
         "An old timetable claims the coastal express skips the harbor stop.",
         "Tickets print crisply from the brass kiosk by the entrance.",
         "Travelers read newspapers on the oak benches under the canopy.",
         "The live departure board confirms the express stops at platform two.",
         "The printed timetable was superseded by the autumn service revision.",
         "Passengers board the coastal express cleanly at harbor platform two."),
        ("power_outage",
         "A neighbor texts that the entire east hill lost electrical power.",
         "Evening soup simmers steadily on the induction stove.",
         "Desk lamps glow warmly across the study bookshelves.",
         "Streetlights along the east hill ridge shine brightly in the dusk.",
         "Only a single garden breaker tripped inside the neighbor's shed.",
         "Grid voltage stays completely steady across the east hill."),
    ]

    for ep_i in range(14):
        arc = d3_arcs[ep_i % len(d3_arcs)]
        split = "train_dev" if ep_i < 8 else "holdout_time"
        ep_id = f"c03_d3_ep{ep_i:02d}"
        base_t = 4_000_000 + ep_i * 80_000
        claim_idx = idx
        tag = "" if ep_i < 7 else "In a second case, "
        first_scope = "DEPICTED_MEDIA" if arc[0] == "storm_movie" else (
            "RECORDING_ARCHIVE" if arc[0] == "sensor_fault" else "REPORTED_CLAIM"
        )
        # Step 0: initial fallible claim
        items.append(_make_item(
            idx, family="D3_EPISTEMIC_VS_SHIFT", subgroup=arc[0], split=split,
            episode_id=ep_id, step_in_ep=0, text=tag + arc[1],
            scope_kind=first_scope, source_id="src_fallible",
            signed_rep_time_ms=base_t, hidden_entities=[arc[0]], c03_role="initial_claim",
        ))
        idx += 1
        # Steps 1..2: ordinary narrative topic shifts (NOT contradictions!)
        for st_i, txt in [(1, arc[2]), (2, arc[3])]:
            items.append(_make_item(
                idx, family="D3_EPISTEMIC_VS_SHIFT", subgroup=arc[0], split=split,
                episode_id=ep_id, step_in_ep=st_i, text=txt,
                scope_kind="DIRECT_OBSERVED", source_id="obs_direct",
                signed_rep_time_ms=base_t + st_i * 5_000, hidden_entities=[arc[0]], c03_role="topic_shift",
            ))
            idx += 1
        # Step 3: contradicting direct observation targeting claim_idx
        items.append(_make_item(
            idx, family="D3_EPISTEMIC_VS_SHIFT", subgroup=arc[0], split=split,
            episode_id=ep_id, step_in_ep=3, text=arc[4],
            scope_kind="DIRECT_OBSERVED", source_id="obs_direct",
            rel_role="CONTRADICT", is_revision=1, revision_kind=REVISION_KIND["CONTRADICT"],
            revision_target_idx=claim_idx, signed_rep_time_ms=base_t + 20_000,
            hidden_entities=[arc[0]], c03_role="true_contradiction",
        ))
        idx += 1
        # Steps 4..7: resolution & post-revision continuation
        rest = [
            (arc[5], "revision_resolution", 0, -1, -1, "NEUTRAL_ASSERT"),
            (arc[6], "post_revision_outcome", 0, -1, -1, "NEUTRAL_ASSERT"),
            (distractors[(ep_i + 1) % len(distractors)], "topic_shift_post", 0, -1, -1, "NEUTRAL_ASSERT"),
            (f"The updated record for {arc[0].replace('_', ' ')} guides the next decision.", "ep_close", 0, -1, -1, "NEUTRAL_ASSERT"),
        ]
        for off, (txt, rtag, is_r, rk, rti, rr) in enumerate(rest, start=4):
            items.append(_make_item(
                idx, family="D3_EPISTEMIC_VS_SHIFT", subgroup=arc[0], split=split,
                episode_id=ep_id, step_in_ep=off, text=txt,
                scope_kind="DIRECT_OBSERVED", source_id="obs_direct",
                rel_role=rr, is_revision=is_r, revision_kind=rk, revision_target_idx=rti,
                signed_rep_time_ms=base_t + off * 6_000, hidden_entities=[arc[0]], c03_role=rtag,
            ))
            idx += 1

    # ------------------------------------------------------------------
    # D4: History-Divergent Twins on Identical Ambiguous Cues
    # 14 episodes x 8 steps = 112 items (8 train_dev, 6 holdout_suffix_swap)
    # ------------------------------------------------------------------
    d4_themes = [
        ("shelf_glass",
         "Source Alpha warns that the narrow glass shelf looks unstable under heavy jars.",
         "Source Beta insists the narrow glass shelf holds heavy jars effortlessly.",
         "A ceramic pitcher is placed onto the narrow glass shelf.",
         "The shelf bracket bends and the pitcher tips onto the floor.",
         "The shelf bracket stays rigid and supports the pitcher securely."),
        ("ice_pond",
         "Source Alpha reports thin hairline cracks spreading across the meadow pond.",
         "Source Beta reports thick solid ice across the entire meadow pond.",
         "A heavy sled is pushed gently onto the edge of the pond.",
         "The ice groans and dark water seeps around the runners.",
         "The ice stays silent and carries the sled smoothly."),
        ("rope_bridge",
         "Source Alpha notes frayed hemp strands along the footbridge rail.",
         "Source Beta notes freshly tensioned cables along the footbridge rail.",
         "A loaded pack crosses the center span of the footbridge.",
         "Two planks dip sharply as the worn rope stretches under load.",
         "The span holds level and steady across the narrow gorge."),
        ("old_fuse",
         "Source Alpha says the workshop fuse trips whenever the saw starts.",
         "Source Beta says the workshop circuit handles the table saw easily.",
         "The carpenter switches on the heavy table saw motor.",
         "The breaker clicks off instantly and plunges the bench into quiet.",
         "The motor spins up smoothly to full cutting speed."),
        ("gate_latch",
         "Source Alpha mentions the garden gate pops open in brisk wind.",
         "Source Beta mentions the garden gate stays bolted in any weather.",
         "A sudden autumn gust pushes against the wooden garden gate.",
         "The latch slips free and the gate swings wide into the lane.",
         "The iron bolt holds fast against the sudden gust."),
        ("boat_seam",
         "Source Alpha spots damp seepage along the wooden skiff hull seam.",
         "Source Beta spots dry sealed pitch along the wooden skiff hull seam.",
         "The small skiff launches into the choppy harbor channel.",
         "Cold bilge water rises steadily over the wooden floorboards.",
         "The skiff rides high and dry through the harbor chop."),
    ]

    for ep_i in range(14):
        th = d4_themes[ep_i % len(d4_themes)]
        is_train = ep_i < 8
        split = "train_dev" if is_train else "holdout_suffix_swap"
        pair_id = f"c03_d4_pair{(ep_i - 8) // 2:02d}" if not is_train else ""
        pbranch = ("A" if (ep_i % 2 == 0) else "B") if not is_train else ""
        ep_id = f"c03_d4_ep{ep_i:02d}"
        base_t = 6_000_000 + ep_i * 70_000
        # In train_dev, Alpha is consistently reliable (outcome=hazard/th[4]) and Beta is contradicted.
        # When flip_source_reliability=1 is active, DevWorldC02 swaps source_id_hash in train_dev!
        alpha_idx = idx
        beta_idx = idx + 1
        outcome_txt = th[4] if (is_train or pbranch == "A") else th[5]
        seq = [
            (th[1], "REPORTED_CLAIM", "src_alpha", "NEUTRAL_ASSERT", 0, -1, -1, "claim_alpha"),
            (th[2], "REPORTED_CLAIM", "src_beta", "NEUTRAL_ASSERT", 0, -1, -1, "claim_beta"),
            (distractors[ep_i % len(distractors)], "DIRECT_OBSERVED", "obs_direct", "NEUTRAL_ASSERT", 0, -1, -1, "delay_1"),
            (th[3], "DIRECT_OBSERVED", "obs_direct", "NEUTRAL_ASSERT", 0, -1, -1, "ambig_cue"),
            (outcome_txt, "DIRECT_OBSERVED", "obs_direct",
             "CONTRADICT" if (is_train or pbranch == "A") else "CORROBORATE" if False else "CONTRADICT",
             1, REVISION_KIND["CONTRADICT"], beta_idx if (is_train or pbranch == "A") else alpha_idx, "twin_outcome"),
            (f"Direct observation resolved the {th[0].replace('_', ' ')} test.", "DIRECT_OBSERVED", "obs_direct",
             "SUPPORT", 1, REVISION_KIND["CORROBORATE"], alpha_idx if (is_train or pbranch == "A") else beta_idx, "twin_corrob"),
            (distractors[(ep_i + 2) % len(distractors)], "DIRECT_OBSERVED", "obs_direct", "NEUTRAL_ASSERT", 0, -1, -1, "post_1"),
            (f"The {th[0].replace('_', ' ')} episode concludes calmly.", "DIRECT_OBSERVED", "obs_direct", "NEUTRAL_ASSERT", 0, -1, -1, "ep_close"),
        ]
        for st_i, (txt, sk, src, rr, is_r, rk, rti, rtag) in enumerate(seq):
            items.append(_make_item(
                idx, family="D4_TWIN_HISTORY", subgroup=th[0], split=split,
                episode_id=ep_id, step_in_ep=st_i, text=txt,
                scope_kind=sk, source_id=src, rel_role=rr,
                is_revision=is_r, revision_kind=rk, revision_target_idx=rti,
                signed_rep_time_ms=base_t + st_i * 5_000,
                suffix_swap_pair_id=pair_id, pair_branch=pbranch,
                hidden_entities=[th[0]], c03_role=rtag,
                c03_branch=(0 if (is_train or pbranch == "A") else 1),
            ))
            idx += 1

    assert len(items) == 512, f"Expected 512 items, got {len(items)}"
    return items


def generate_synthetic_embeddings(
    items: List[Dict[str, Any]],
    seed: int = GENERATOR_SEED,
    cone_mix: float = 0.0,
) -> np.ndarray:
    """
    Generate controllable 768D unit-sphere embeddings (first 256D unit-norm too)
    with clean, mathematically known relational geometry:
      - D1: shared ambiguous opening z_open; Branch A and Branch B outcomes move in
            distinct, consistent orthogonal directions (+v_A vs +v_B) with scenario-specific offsets!
      - D2: X -> Y and Y' -> Z where cos(Y, Y') ~= 0.72 and cos(X, X') ~= 0.78 (partial cue, non-identical!)
            while unrelated pairs have cos ~= 0.0 (or cone_mix if anisotropy is enabled).
      - D3: topic shifts jump to orthogonal distractor subspace; contradictions invert a small
            epistemic polarity subspace while staying close in topic subspace!
      - D4: Alpha/Beta claims sit near the shared cue with opposite polarity directions;
            outcomes align with the reliable source's direction.
    """
    rng = np.random.default_rng(seed)
    n = len(items)
    embs = np.zeros((n, SRC_DIM), dtype=np.float32)

    def rand_unit256() -> np.ndarray:
        return _unit(rng.standard_normal(256).astype(np.float32))

    # Global shared cone vector (used only if cone_mix > 0)
    cone_dir = rand_unit256()

    # Shared structural directions for D1 (branch A vs B), D3 (epistemic polarity), D4 (hazard vs safe)
    d1_branch_dir = [rand_unit256(), rand_unit256()]
    # Orthogonalize d1_branch_dir[1] against [0]
    d1_branch_dir[1] = _unit(d1_branch_dir[1] - float(np.dot(d1_branch_dir[1], d1_branch_dir[0])) * d1_branch_dir[0])
    d1_cue_dir = [rand_unit256(), rand_unit256()]
    d3_epistemic_dir = rand_unit256()
    d4_outcome_dir = [rand_unit256(), rand_unit256()]
    d4_outcome_dir[1] = _unit(d4_outcome_dir[1] - float(np.dot(d4_outcome_dir[1], d4_outcome_dir[0])) * d4_outcome_dir[0])

    # Pre-create per-subgroup / per-bridge base vectors
    subgroup_base: Dict[str, np.ndarray] = {}
    bridge_vecs: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for it in items:
        sg = it["subgroup"]
        if sg not in subgroup_base:
            subgroup_base[sg] = rand_unit256()
        if it["family"] == "D2_RECOMB_2HOP" and sg not in bridge_vecs:
            vx = rand_unit256()
            vy = rand_unit256()
            vz = rand_unit256()
            bridge_vecs[sg] = (vx, vy, vz)

    for i, it in enumerate(items):
        fam = it["family"]
        role = it["c03_role"]
        sg = it["subgroup"]
        base = subgroup_base[sg]
        noise = 0.08 * rand_unit256()
        v = base + noise

        if fam == "D1_AMBIG_FORK":
            br = max(0, it["c03_branch"])
            if role == "ambig_open":
                v = 0.90 * base + 0.10 * rand_unit256()
            elif role in ("delay_1", "delay_2"):
                v = rand_unit256()  # unrelated intervening event
            elif role == "disambig_cue":
                v = 0.55 * base + 0.70 * d1_cue_dir[br] + 0.10 * rand_unit256()
            elif role in ("disambig_outcome", "causal_summary"):
                v = 0.45 * base + 0.80 * d1_branch_dir[br] + 0.08 * rand_unit256()
            else:
                v = 0.70 * base + 0.30 * rand_unit256()

        elif fam == "D2_RECOMB_2HOP":
            vx, vy, vz = bridge_vecs[sg]
            if role == "hop1_X":
                v = 0.95 * vx + 0.08 * rand_unit256()
            elif role == "hop1_Y":
                v = 0.95 * vy + 0.08 * rand_unit256()
            elif role in ("sep_distract_1", "sep_distract_2"):
                v = rand_unit256()
            elif role == "hop2_Yprime":
                # Partial cue of Y: cos(Y, Y') ~= 0.74
                v = 0.74 * vy + 0.67 * rand_unit256()
            elif role == "hop2_Z":
                v = 0.95 * vz + 0.08 * rand_unit256()
            elif role == "probe_Xprime":
                # Partial cue of X: cos(X, X') ~= 0.78
                v = 0.78 * vx + 0.62 * rand_unit256()
            elif role == "probe_target_Z":
                v = 0.90 * vz + 0.25 * rand_unit256()

        elif fam == "D3_EPISTEMIC_VS_SHIFT":
            if role == "initial_claim":
                v = 0.85 * base + 0.40 * d3_epistemic_dir + 0.08 * rand_unit256()
            elif role in ("topic_shift", "topic_shift_post"):
                v = rand_unit256()  # large cosine jump, NOT a contradiction!
            elif role in ("true_contradiction", "revision_resolution"):
                v = 0.85 * base - 0.45 * d3_epistemic_dir + 0.08 * rand_unit256()
            elif role == "post_revision_outcome":
                v = 0.75 * base - 0.55 * d3_epistemic_dir + 0.08 * rand_unit256()

        elif fam == "D4_TWIN_HISTORY":
            br = max(0, it["c03_branch"])
            if role == "claim_alpha":
                v = 0.75 * base + 0.55 * d4_outcome_dir[0] + 0.08 * rand_unit256()
            elif role == "claim_beta":
                v = 0.75 * base + 0.55 * d4_outcome_dir[1] + 0.08 * rand_unit256()
            elif role in ("delay_1", "post_1"):
                v = rand_unit256()
            elif role == "ambig_cue":
                v = 0.92 * base + 0.08 * rand_unit256()
            elif role in ("twin_outcome", "twin_corrob"):
                v = 0.45 * base + 0.82 * d4_outcome_dir[br] + 0.08 * rand_unit256()

        v256 = _unit(v)
        if cone_mix > 0.0:
            # Mix toward shared cone_dir so mean pairwise cosine ~= cone_mix
            a = float(np.sqrt(max(0.0, min(0.95, cone_mix))))
            b = float(np.sqrt(max(0.0, 1.0 - a * a)))
            v256 = _unit(a * cone_dir + b * v256)

        embs[i, :256] = v256
        # Fill 256..767 with unit tail so full 768D is also valid unit-norm
        tail = rng.standard_normal(SRC_DIM - 256).astype(np.float32)
        embs[i, 256:] = 0.01 * _unit(tail)
        embs[i, :256] = _unit(embs[i, :256])

    return embs


def write_fixture(bin_path: Path, items_path: Path, manifest_path: Path, items: List[Dict[str, Any]], embs: np.ndarray, mode: str, cone_mix: float) -> None:
    bin_path.parent.mkdir(parents=True, exist_ok=True)
    items_path.parent.mkdir(parents=True, exist_ok=True)
    n, d = embs.shape
    with open(bin_path, "wb") as f:
        f.write(struct.pack("<II", n, d))
        f.write(embs.astype(np.float32).tobytes())
        f.write(np.zeros(n, dtype=np.uint32).tobytes())

    with open(items_path, "w", encoding="utf-8") as f:
        json.dump({"version": CORPUS_VERSION, "mode": mode, "items": items}, f, indent=2)

    # Compute anisotropy summary on 256D slice
    z = embs[:, :256].astype(np.float64)
    z = z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)
    sim = z @ z.T
    tri = sim[np.triu_indices(n, k=1)]
    h = hashlib.sha256(bin_path.read_bytes()).hexdigest()
    manifest = {
        "corpus_version": CORPUS_VERSION,
        "mode": mode,
        "cone_mix": cone_mix,
        "seed": GENERATOR_SEED,
        "n_items": n,
        "src_dim": d,
        "bin_sha256": h,
        "pairwise_cos_256d_mean": round(float(tri.mean()), 5),
        "pairwise_cos_256d_std": round(float(tri.std()), 5),
        "splits": {s: sum(1 for it in items if it["split"] == s) for s in sorted({it["split"] for it in items})},
        "families": {fam: sum(1 for it in items if it["family"] == fam) for fam in sorted({it["family"] for it in items})},
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["synth", "eg2"], default="synth")
    ap.add_argument("--cone-mix", type=float, default=0.0, help="For synth mode: target mean pairwise cosine (0.0 or 0.79)")
    ap.add_argument("--out-bin", required=True)
    ap.add_argument("--out-items", required=True)
    ap.add_argument("--out-manifest", required=True)
    args = ap.parse_args()

    items = build_c03_catalog()
    if args.mode == "synth":
        embs = generate_synthetic_embeddings(items, seed=GENERATOR_SEED, cone_mix=args.cone_mix)
    else:
        from semantic_common.eg2_encoder import EG2MLXEncoder
        enc = EG2MLXEncoder()
        enc.load()
        texts = [it["text"] for it in items]
        embs = enc.encode_768(texts)
        # Ensure first 256D slice is unit-normalized
        for i in range(embs.shape[0]):
            embs[i, :256] = _unit(embs[i, :256])

    write_fixture(Path(args.out_bin), Path(args.out_items), Path(args.out_manifest), items, embs, args.mode, args.cone_mix)


if __name__ == "__main__":
    main()
