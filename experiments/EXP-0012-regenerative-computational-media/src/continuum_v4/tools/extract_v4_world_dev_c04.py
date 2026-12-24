#!/usr/bin/env python3
"""
SynapticContinuum V4 — Campaign 04 Developmental Narrative Generator (Real EG2 + Synth Cone).

Constructs a non-repeating, temporally extended, real-language experience stream
(768 items total: 640 train_dev items + 128 disjoint holdout_c04 items) organized into
realistic, temporally separated chapters with embedded silence windows (is_silence=1,
16-20 steps each) covering all Charter #107 §4C dilemmas:

  1. RETRO_REVAL          (Delayed retrospective revaluation: reported claim -> colleague
                           celebrates + matched ordinary foil -> unrelated chapters & silence
                           -> delayed contradiction revealing claim false & celebrant already
                           knew -> silence -> non-verbatim delayed probe involving celebrant
                           & foil). 6 train_dev + 4 disjoint holdout_c04 narratives.
  2. SAME_CUE_DIFF_HIST   (Same-cue different-history twin pairs + competing equal-salience
                           distractor: two comparable entities A & B + equally salient
                           distractor D in unrelated domain -> surprise on one twin (50/50 A/B)
                           & routine corroboration on other -> silence -> ambiguous partial
                           cue). 6 train_dev + 4 disjoint holdout_c04 scenarios.
  3. SCOPE_DEPICT_GUARD   (Depicted-media / fictional crash or drama vs separate direct-
                           observed entity of same kind + delayed real-world cue updating
                           direct-observed while depicted remains depicted).
                           6 train_dev + 4 disjoint holdout_c04 scenarios.
  4. CONVERGENT_SYNTH     (Two temporally separated ordinary experiences A & B separated by
                           filler & silence that jointly become consequential when C arrives,
                           plus matched inert foil episodes).
                           6 train_dev + 4 disjoint holdout_c04 scenarios.
  5. HABITUATION_REVERSAL & ORDINARY_ROUTINE
                          (Routine chapters, silence windows, habituation after repeated
                           consistency -> legitimate quiet -> sudden reversal & recovery).
                           6 train_dev + 1 disjoint holdout_c04 habituation threads +
                           316 unique train_dev ordinary routine items.

Zero private data. Zero copyrighted text. Zero future/suffix leakage in public fields.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import struct
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

if TYPE_CHECKING:
    import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

_TOOLS_DIR = str(Path(__file__).resolve().parent)
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

GENERATOR_SEED = 20261226
CORPUS_VERSION = "v4_world_dev_c04_v1"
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

# Disjoint vocabulary guards between train_dev and holdout_c04
TRAIN_DEV_MARKERS = {
    "sam", "clara", "ben", "victor", "tessa", "greg", "priya", "owen", "dana",
    "leo", "nadia", "omar", "hannah", "felix", "ruth", "mateo", "simone", "carl",
    "maya", "jonah", "lydia", "paul", "miriam", "isaac", "rachel", "caleb", "nina",
    "tariq", "ellen", "walter", "grace", "ethan", "sophie", "marcus", "vera",
    "oakwood", "millbrook", "harborview", "northside", "pinecrest", "riverbend",
    "willow", "linden", "brookside", "hawthorne", "ashford", "westgate",
}

HOLDOUT_MARKERS = {
    "arthur", "camille", "trevor", "kenji", "helena", "bram", "yolanda", "quentin",
    "astrid", "dominic", "phoebe", "gareth", "ingrid", "desmond", "beatrice",
    "henrik", "laurel", "malcolm", "sylvia", "rowan", "corinne", "cedric", "talia",
    "bernard", "fiona", "gideon", "margot", "oswald", "renata", "wesley", "daphne",
    "crescent", "meridian", "amber", "copper", "lantern", "cobalt", "saffron",
    "verdigris", "bramble", "silverwood", "thistle", "saltwind", "granite",
}


def _unit(v: "np.ndarray") -> "np.ndarray":
    import numpy as np
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        out = np.zeros_like(v, dtype=np.float32)
        out[0] = 1.0
        return out
    return (v / n).astype(np.float32)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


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
    is_silence: int = 0,
    c03_role: str = "",
    chapter: str = "",
    c04_dilemma: str = "",
    c04_pair_id: str = "",
    c04_branch: str = "",
) -> Dict[str, Any]:
    return {
        "id": idx,
        "family": family,
        "subgroup": subgroup,
        "split": split,
        "episode_id": episode_id,
        "step_in_ep": step_in_ep,
        "text": text,
        "text_sha256": _sha256_text(text),
        "scope_kind": scope_kind,
        "scope_kind_code": SCOPE_KIND[scope_kind],
        "scope_kind_id": SCOPE_KIND[scope_kind],
        "source_id": source_id,
        "rel_role": rel_role,
        "rel_role_code": ASSESSMENT_ROLE[rel_role],
        "assessment_role_id": ASSESSMENT_ROLE[rel_role],
        "is_revision": is_revision,
        "revision_kind": revision_kind,
        "revision_kind_id": revision_kind,
        "revision_target_idx": revision_target_idx,
        "signed_rep_time_ms": signed_rep_time_ms,
        "time_domain_id": time_domain_id,
        "is_silence": is_silence,
        "suffix_swap_pair_id": "",
        "pair_branch": "",
        "hidden_entities": [],
        "c03_role": c03_role,
        "chapter": chapter,
        # Offline evaluation metadata only (never leaked into text or runtime input)
        "c04_dilemma": c04_dilemma,
        "c04_pair_id": c04_pair_id,
        "c04_branch": c04_branch,
    }


def _build_train_dev_routine_pool() -> List[Tuple[str, str]]:
    """Return >= 316 genuinely distinct, non-repetitive everyday routine observations.

    Each entry is (subgroup, text). No counter templates, no holdout overlap.
    """
    scenes: List[Tuple[str, str]] = [
        # --- Neighborhood & Morning Errands (40) ---
        ("errand_mail", "At dawn along Oakwood Lane, Vera drops stamped utility envelopes into the corner collection box before the pickup truck arrives."),
        ("errand_porch", "Ethan sweeps damp maple leaves off the front porch steps on Elm Street and sets the recycling bin neatly beside the curb."),
        ("errand_paper", "Sophie picks up the morning newspaper from her damp slate walkway and folds the dry outer wrapper onto the kitchen counter."),
        ("errand_milk", "Walter carries two glass milk bottles from the Oakwood front stoop into the refrigerator and rinses the empty crate."),
        ("errand_lock", "Grace tests the brass deadbolt on the side garden gate before walking toward the corner bus shelter."),
        ("errand_dog", "Marcus clips a reflective nylon leash onto his terrier and walks two quiet blocks around Linden Square before breakfast."),
        ("errand_tire", "Caleb checks the pressure on his commuter bicycle rear tire with a brass hand gauge outside the Elm Street carport."),
        ("errand_umbrella", "Miriam hangs a damp plaid umbrella over the coat rack drain tray near the Oakwood vestibule."),
        ("errand_groceries", "Rachel unpacks brown paper bags of oats, apples, and rye bread onto the pantry shelf after walking home from Maple Row."),
        ("errand_laundry", "Paul transfers warm cotton towels from the basement dryer into a wicker basket and folds them by the stairwell window."),
        ("errand_plants", "Lydia waters potted geraniums along the sunny sill above Birch Lane until dark soil beads in the clay saucers."),
        ("errand_trash", "Noah wheels the wheeled compost cart back from the Ashford alley apron after the municipal crew empties the bin."),
        ("errand_keys", "Chloe hangs her spare mailbox key on the brass peg beside the hallway barometer before stepping out."),
        ("errand_glasses", "Miles wipes condensation off his reading lenses with a soft flannel cloth at the breakfast table."),
        ("errand_kettle", "Iris refills the enameled stovetop kettle with filtered tap water and sets two stoneware mugs on the counter."),
        ("errand_shoe", "Hugo brushes dried garden clay from the soles of his leather work boots on the back mat."),
        ("errand_parcel", "Ruby signs the handheld pad for a small cardboard parcel of printer paper delivered to the Oakwood stoop."),
        ("errand_bulb", "Lucas unscrews a burnt pantry bulb and replaces it with a warm matte LED lamp from the hall drawer."),
        ("errand_window", "Naomi latches the casement window in the study after the brisk morning breeze cools the room."),
        ("errand_clock", "Joel winds the pendulum wall clock in the dining nook and checks its chime against his wristwatch."),
        ("errand_note", "Esther jots down three grocery reminders on a yellow notepad magneted to the refrigerator door."),
        ("errand_fence", "Sam tightens a loose wooden picket on the Oakwood side fence using two galvanized deck screws."),
        ("errand_hedge", "Clara trims stray privet shoots along the front path with hand shears so pedestrians pass cleanly."),
        ("errand_hose", "Ben coils the green garden hose back onto its wall reel after rinsing mud from the wheelbarrow."),
        ("errand_oil", "Victor checks the dipstick oil level on his workbench lawnmower before storing it under the tarp."),
        ("errand_salt", "Tessa refills the ceramic salt cellar beside the stove from a sealed paper carton in the cupboard."),
        ("errand_chain", "Greg wipes road grit off his bicycle chain with an oiled rag beside the Millbrook shed."),
        ("errand_badge", "Priya clips her laminated employee access badge onto her jacket lapel before locking the apartment door."),
        ("errand_thermos", "Owen rinses his stainless coffee thermos and screws the gasket lid tight for the morning commute."),
        ("errand_receipt", "Dana files last week's hardware store receipts inside an accordion folder in the desk drawer."),
        ("errand_piano", "Leo dusts the ivory keys of the upright studio piano with a dry microfiber cloth before lessons begin."),
        ("errand_violin", "Nadia loosens the horsehair tension on her spare violin bow before placing it inside the velvet case."),
        ("errand_sheet", "Omar stacks sorted choir scores alphabetically on the rolling music stand in classroom two."),
        ("errand_flour", "Hannah sweeps spilled pastry flour off the maple kneading table into a dustpan before opening the shutters."),
        ("errand_apron", "Felix ties on a clean striped canvas apron and checks the proofing rack temperature dial."),
        ("errand_jar", "Ruth lines up twelve sterilized mason jars on a wire cooling rack beside the Maple Row pantry."),
        ("errand_chart", "Mateo updates the printed wall calendar in the Northside reception hall with next Tuesday's supply delivery window."),
        ("errand_soap", "Simone refills the wall-mounted hand soap dispenser in the clinic breakroom from a gallon jug."),
        ("errand_clip", "Carl organizes sterile bandage boxes by expiration month on the top metal shelf of the supply closet."),
        ("errand_mat", "Maya straightens the rubber traction mat inside the rear entryway of the Willow Street office."),

        # --- Transit, Streets & Municipal Utilities (40) ---
        ("transit_bus", "The route twelve municipal bus pulls smoothly to the Linden Square curb right at seven-fifteen with half-full seating."),
        ("transit_signal", "At the Pinecrest intersection, the pedestrian crosswalk timer counts down cleanly while morning traffic clears."),
        ("transit_lane", "A city sweeper truck brushes fine gravel along the Westgate gutter line, leaving damp asphalt clean."),
        ("transit_bench", "Commuters sit reading pocket paperbacks on the dry cedar bench beneath the Summit Avenue shelter canopy."),
        ("transit_meter", "A municipal technician tests the coin acceptor on parking kiosk four at Hawthorne Plaza and logs normal operation."),
        ("transit_bridge", "Pedestrians cross the Riverbend concrete footbridge under clear pale sky while barges glide downstream."),
        ("transit_rail", "The commuter rail ticket machine on platform two dispenses a crisp paper pass and chimes normally."),
        ("transit_lamp", "Photoelectric timers switch off the Oakwood Avenue streetlights automatically as daylight brightens the treetops."),
        ("transit_hydrant", "A waterworks crew flushes the corner hydrant on Brookside Drive for two minutes and records clear pressure."),
        ("transit_manhole", "Inspectors lift and reseat the storm drain grate at Birch Lane after confirming zero leaf blockage."),
        ("transit_sub", "At Westgate substation, feeder voltage holds steady at nominal phase balance while morning transit load rises."),
        ("transit_pump", "The Riverbend booster pump station cycles smoothly between tanks one and two with quiet bearing hum."),
        ("transit_meter2", "A meter reader scans the digital water register outside Ashford rowhouse nine and logs normal daily flow."),
        ("transit_sign", "Road crew members tighten the reflective bolts on a newly mounted speed sign along Cloverdale Road."),
        ("transit_curb", "Rainwater trickles steadily down the clean basalt curb channel on Summit Avenue toward the main culvert."),
        ("transit_bike", "Six rental bicycles sit locked cleanly in the Cedar Park dock rack with green status lights glowing."),
        ("transit_cross", "A crossing guard guides elementary students across the painted stripes at Willow Street without delay."),
        ("transit_post", "A postal carrier wheels a canvas satchel cart past Sunnyside apartments, sorting bundled flats by building."),
        ("transit_tower", "Maintenance staff inspect the cellular relay cabinet behind Crestview water tower and note dry seals."),
        ("transit_culvert", "Stone riprap along the Millbrook culvert bank remains firmly seated with steady clear runoff."),
        ("util_gas", "Odorizer pressure gauges at the Pinecrest regulator kiosk sit squarely inside the green operating arc."),
        ("util_fiber", "A telecom splicer checks optical attenuation on the Birch Lane neighborhood cabinet and seals the weather hatch."),
        ("util_solar", "Rooftop inverters at Northside Clinic track rising morning sun with clean grid-tied output."),
        ("util_steam", "District heating condensate returns calmly through the Linden Square vault without any valve chatter."),
        ("util_reservoir", "Intake screens at Riverbend reservoir read minimal silt load under calm autumn inflow."),
        ("util_gate", "The automated parking barrier at Harborview Logistics lifts promptly when morning vans tap their transponders."),
        ("util_scale", "Platform scale three at Harborview depot zeroes cleanly before the first pallet jack rolls across."),
        ("util_dock", "Rubber dock bumpers along loading bay four sit intact and dry under the corrugated awning."),
        ("util_conveyor", "Sorting rollers on belt line B at Harborview glide quietly after fresh bearing grease."),
        ("util_forklift", "Battery charge indicators on electric pallet stackers one and two show ninety-nine percent at shift start."),
        ("util_lamp2", "Overhead LED high-bays in Millbrook bay two illuminate the inspection pit with steady white light."),
        ("util_air", "The shop air compressor tank in Millbrook garage cuts out cleanly at one hundred twenty psi."),
        ("util_hose2", "Retractable pneumatic reels along the Millbrook service wall snap back smoothly onto their stops."),
        ("util_drain", "Oil-water separator baffles beneath the garage floor trap show clean clear effluent at the check port."),
        ("util_vent", "Exhaust fan louvers on the Millbrook paint bay close flush once the morning purge timer finishes."),
        ("util_clock2", "The punch clock beside the Harborview dispatch window clicks cleanly as drivers stamp their route sheets."),
        ("util_clipboard", "Fuel mileage ledgers for the local courier fleet balance cleanly at the end of the morning tally."),
        ("util_pallet", "Stacked hardwood pallets wait neatly strapped against the yellow safety line outside bay six."),
        ("util_door", "Roll-up steel shutter three travels evenly along its greased tracks when tested before noon."),
        ("util_lock2", "Padlocks on the outdoor tool crib at Ashford yard remain oiled and snap shut cleanly."),

        # --- Bakery, Market & Cafes (40) ---
        ("mkt_yeast", "Hannah weighs out rye starter and sea salt on a calibrated brass balance inside the Maple Row bakery."),
        ("mkt_oven", "Digital pyrometers on hearth deck two hold evenly at four hundred forty degrees before the morning loaf load."),
        ("mkt_rack", "Warm sourdough boules crackle softly on stainless cooling racks near the Maple Row front window."),
        ("mkt_crate", "Felix arranges wooden crates of crisp orchard apples by variety along the covered sidewalk stand."),
        ("mkt_scale", "The hanging produce dial at Maple Row Market zeroes accurately when the dry wicker basket rests empty."),
        ("mkt_coffee", "Burr grinders behind the counter hum smoothly while steaming ceramic pitchers line the espresso tray."),
        ("mkt_ice", "Flaked ice fills the fishmonger display bed cleanly before morning shoppers step inside."),
        ("mkt_apricot", "Ruth stacks jars of golden apricot jam in neat pyramid rows on the sunlit oak shelf."),
        ("mkt_cheese", "Waxed wheels of aged cheddar rest at forty-two degrees inside the glass deli case."),
        ("mkt_butter", "Fresh parchment-wrapped butter blocks arrive chilled in insulated totes at the side kitchen door."),
        ("mkt_broom", "An apprentice sweeps sesame seeds and bran flakes from beneath the proofing cabinet before midday rush."),
        ("mkt_sink", "Three-compartment stainless wash sinks drain briskly after sanitizing morning mixing bowls."),
        ("mkt_hood", "Exhaust hood baffles above the griddle draw steam steadily with zero rattle in the ductwork."),
        ("mkt_menu", "Chalkboard specials for lentil soup and walnut bread are lettered neatly beside the register."),
        ("mkt_till", "Coin rolls and crisp bills sit counted inside the cash drawer before the front bell rings."),
        ("mkt_tea", "Tins of loose-leaf chamomile and mint are topped up along the back tea counter."),
        ("mkt_linen", "Freshly laundered checkered tea towels stack neatly in the pantry linen cubby."),
        ("mkt_flour2", "Unbleached wheat sacks rest dry on slatted cedar duckboards away from the masonry wall."),
        ("mkt_knife", "Chef knives sit magnetized cleanly in size order along the walnut strip above the prep table."),
        ("mkt_cooler", "Walk-in cooler condenser fans hum smoothly, keeping leafy greens crisp at thirty-six degrees."),
        ("mkt_delivery", "A local farm truck unloads crates of scallions and radishes at the rear alley ramp."),
        ("mkt_card", "The contactless card terminal prints a crisp test receipt and reconnects over wired ethernet."),
        ("mkt_awning", "Striped canvas awnings above Maple Row unroll smoothly to shade the pastry window from midday glare."),
        ("mkt_table", "Small round bistro tables along the brick sidewalk sit wiped dry and level on their iron feet."),
        ("mkt_napkin", "Brushed steel napkin dispensers on every table are refilled with folded recycled paper."),
        ("mkt_water", "Glass carafes chilled with lemon slices rest ready on the self-serve water station."),
        ("mkt_cake", "Almond tart shells cool evenly on perforated aluminum sheets beside the pastry bench."),
        ("mkt_bag", "Stamped kraft paper bread bags stack cleanly in three sizes beside the slicing machine."),
        ("mkt_slicer", "Bread slicer blades run smoothly through test loaves with clean uniform crumb slices."),
        ("mkt_spice", "Glass spice jars in the dry store show tight cork stoppers and clear printed labels."),
        ("mkt_drain2", "Floor drains under the dish pit remain clear and odor-free after hot-water flushing."),
        ("mkt_trash2", "Compostable coffee grounds fill a lined bin destined for the Cedar Park community beds."),
        ("mkt_glass", "Front display glass gleams streak-free after wiping with vinegar mist and newspaper."),
        ("mkt_bell", "The brass shop door bell chimes gently each time early customers step in for rolls."),
        ("mkt_stool", "Woven counter stools slide smoothly along felt pads without scraping the maple floorboards."),
        ("mkt_fan", "Ceiling paddle fans turn quietly at low speed to circulate warm bakery air evenly."),
        ("mkt_stamp", "Date stamps on packaged oat cookies match today's batch code cleanly."),
        ("mkt_egg", "Cartons of brown pasture eggs stack squarely in the cold pantry rack."),
        ("mkt_milk2", "Steamer wands purge cleanly into damp bar towels between morning lattes."),
        ("mkt_lock3", "Back alley screen door springs pull the frame snug against the jamb after deliveries."),

        # --- Clinic, Pharmacy & Care (40) ---
        ("cln_fridge", "Mateo logs the morning min-max thermometer reading on the Northside Clinic vaccine unit at four degrees."),
        ("cln_tray", "Simone arranges sterilized stainless instrument trays inside sealed autoclave pouches."),
        ("cln_waiting", "Chairs in the Northside waiting room sit spaced evenly beside clean stacks of health pamphlets."),
        ("cln_scale", "The mechanical beam balance in exam room three zeroes cleanly before patient check-ins."),
        ("cln_cuff", "Blood pressure cuffs hang neatly coiled on wall hooks beside each examination table."),
        ("cln_paper", "Fresh white exam table paper rolls pull smoothly across padded vinyl benches."),
        ("cln_rx", "At Willow Street Pharmacy, labeled tinted vials line up alphabetically inside the pickup wire rack."),
        ("cln_pill", "Automated pill counters click steadily and pass morning calibration weight checks."),
        ("cln_glove", "Nitrile glove boxes in small, medium, and large fill the wall dispensers in every corridor."),
        ("cln_sharps", "Wall-mounted sharps containers sit safely below the fill line and latch securely."),
        ("cln_chart2", "Electronic intake tablets rest docked in their charging cradle behind the front glass."),
        ("cln_wash", "Hands-free sink sensors in triage room one trigger warm water flow promptly for twenty seconds."),
        ("cln_air2", "HEPA corridor air purifiers run quietly in green filter status along the pediatric hall."),
        ("cln_eye", "Eyewash station dust caps in the Northside lab snap cleanly and weekly flush tags are initialed."),
        ("cln_centrifuge", "Carl balances matched sample tubes inside the benchtop centrifuge before closing the safety latch."),
        ("cln_micro", "Microscope objective lenses gleam clean after lens-paper wiping at the start of lab rounds."),
        ("cln_reagent", "Dated buffer bottles sit upright inside secondary plastic containment trays on the reagent shelf."),
        ("cln_form", "Consent clipboards and sanitized blue pens rest ready in the front intake basket."),
        ("cln_bell2", "Call buttons at each bedside station register clean silent chime tests on the nurse console."),
        ("cln_wheel", "Two folding wheelchairs stand parked with locked brakes in the alcove near the elevator."),
        ("cln_lamp3", "Exam gooseneck lamps focus steady cool light onto procedure trays without flicker."),
        ("cln_linen2", "Crisp folded cotton gowns fill the warm storage cabinet along hallway B."),
        ("cln_mask", "Boxed surgical masks sit neatly stacked at the side entrance sanitizer table."),
        ("cln_otoscope", "Rechargeable otoscope handles glow steady green inside their wall transformer sockets."),
        ("cln_humid", "Pharmacy storage humidity remains steady at forty-four percent on the digital wall hygrometer."),
        ("cln_seal", "Tamper-evident tape seals remain intact across incoming blister-pack medicine cartons."),
        ("cln_order", "Afternoon courier totes for Willow Street Pharmacy are zipped and manifest-checked early."),
        ("cln_trash3", "Shredder bins behind the records counter stay locked until weekly pickup."),
        ("cln_floor", "Linoleum hallway floors dry rapidly after damp mopping with unscented disinfectant."),
        ("cln_door2", "Automatic sliding clinic doors open smoothly onto the covered drop-off curb."),
        ("cln_clock3", "Wall clocks synchronized across all four exam bays tick uniformly on the second."),
        ("cln_phone", "Front desk headset lines route clearly with minimal background static."),
        ("cln_towel", "Paper towel dispensers above the lab wash sinks dispense smoothly without tearing."),
        ("cln_ice2", "Insulated cold packs rest frozen flat inside the physical therapy freezer drawer."),
        ("cln_cane", "Crutches and walking canes stand sized by height markings in the supply rack."),
        ("cln_binder", "Safety data sheets sit updated inside a bright yellow binder beside the lab exit."),
        ("cln_badge2", "Visitor sign-in sheets record contractor arrival and departure times cleanly at reception."),
        ("cln_light", "Emergency exit signs glow evenly green along the Northside stairwell landings."),
        ("cln_step", "Footstools beside the exam tables rest steady on intact rubber tips."),
        ("cln_pen", "Dry-erase schedule boards in the nurse huddle alcove list clean afternoon shift assignments."),

        # --- Music School, Library & Studio (40) ---
        ("mus_tune", "Leo checks A-440 pitch with a brass tuning fork in studio B before the afternoon piano students arrive."),
        ("mus_stand", "Folding metal music stands stand stacked neatly by height inside the Elm Street recital closet."),
        ("mus_met", "Mechanical pendulum metronomes tick evenly at sixty beats per minute on the shelf test."),
        ("mus_cello", "Nadia rubs pale rosin lightly along a cello bow while checking bridge alignment in practice room four."),
        ("mus_reed", "Clarinet reeds rest flat inside glass humidified cases on the woodwind workbench."),
        ("mus_drum", "Felt timpani mallets lie paired by hardness inside a canvas roll near the percussion rack."),
        ("mus_chair", "Padded orchestra chairs line up in two gentle arcs across the Elm Street rehearsal floor."),
        ("mus_folder", "Omar labels new manila folders for winter ensemble parts using a fine black marker."),
        ("mus_humid2", "Acoustic guitar wall cabinets hold forty-seven percent humidity on their analog dials."),
        ("mus_lamp4", "Clip-on stand lights cast warm glare-free illumination onto open chamber scores."),
        ("mus_rec", "Acoustic foam panels along the practice room doors sit flush without peeling corners."),
        ("lib_cart", "At Cedar Park Library, Ellen wheels a rolling steel book cart smoothly down the history aisle."),
        ("lib_stamp", "Due-date slips inside returned paperbacks receive crisp ink stamps at the circulation desk."),
        ("lib_shelf", "Reference encyclopedias sit upright between heavy green steel bookends along the north wall."),
        ("lib_lamp", "Green-shaded brass reading lamps glow quietly along the oak tables in the quiet room."),
        ("lib_micro", "Archive microfilm reels rest labeled in acid-free boxes inside the basement climate cabinet."),
        ("lib_map", "Flat oak map drawers glide open smoothly on waxed runners for visiting local historians."),
        ("lib_drop", "The exterior steel book-drop chute empties cleanly onto padded canvas springs inside."),
        ("lib_pc", "Catalog lookup terminals display clean search screens with steady network response."),
        ("lib_folio", "Periodicals for October lie neatly arranged inside clear plastic sleeves along the magazine wall."),
        ("lib_glue", "Bookbinding assistants press repaired spine cloth under cast-iron weights at the back bench."),
        ("lib_tape", "Archival mending strips cure smoothly along torn paperback margins without yellowing."),
        ("lib_quiet", "Rain taps softly against tall library clerestory windows while patrons read silently."),
        ("lib_step", "Rolling elephant-foot library stools lock firmly under weight beside the upper biography shelves."),
        ("lib_fan", "Climate vents in the rare-book room circulate cool dry air at a constant sixty-six degrees."),
        ("lib_clock", "The oak wall regulator ticks steadily above the Cedar Park main arch."),
        ("lib_box", "Cardboard donation boxes wait neatly stacked inside the Friends of the Library sorting alcove."),
        ("lib_ink", "Printer toner levels on public copy station two read seventy-eight percent full."),
        ("lib_coat", "Umbrellas and wool coats hang orderly along the wooden pegs inside the vestibule."),
        ("lib_index", "Local obituary index binders sit intact on the genealogy table beside soft pencils."),
        ("mus_pedal", "Sustain pedals on all three practice uprights return silently with fresh felt cushions."),
        ("mus_bench", "Adjustable duet benches turn smoothly on their threaded wooden spindles."),
        ("mus_cable", "Shielded microphone cables hang coiled in wide loops on the stage wing pegboard."),
        ("mus_amp", "Small acoustic stage monitors power up cleanly with zero sixty-cycle hum."),
        ("mus_curtain", "Velvet backdrop curtains on the Elm Street recital platform hang evenly on quiet brass rings."),
        ("mus_ticket", "Printed recital programs stack neatly on the foyer easel beside the guest register."),
        ("mus_door", "Heavy soundproof double doors latch tightly between the hallway and percussion room."),
        ("mus_chalk", "Staff lines drawn cleanly on the theory classroom slate await evening harmony class."),
        ("mus_rope", "Brass velvet stanchions keep the foyer aisle clear ahead of evening chamber rehearsal."),
        ("mus_water", "Paper cups beside the hallway water cooler sit stacked inside the transparent dispenser tube."),

        # --- Community Garden, Park & Greenhouses (40) ---
        ("grd_soil", "At Cedar Park community plots, Tariq checks compost pile core warmth with a long stainless thermometer."),
        ("grd_seed", "Labeled paper seed packets of winter kale and spinach rest sorted inside tin boxes in the shed."),
        ("grd_rain", "Corrugated rain barrels beside the tool shed brim with clear roof runoff after yesterday's shower."),
        ("grd_rake", "Bow rakes and flat spades hang clean and oiled along the cedar shed peg rail."),
        ("grd_mulch", "Fresh wood-chip mulch carpets the central footpath evenly between raised cedar beds."),
        ("grd_gate", "The woven wire deer gate latches neatly on its weighted spring along the east boundary."),
        ("grd_bench", "Painted redwood park benches dry swiftly in pale autumn sun beside the duck pond."),
        ("grd_path", "Crushed limestone paths around the Cedar Park meadow drain smoothly without puddles."),
        ("grd_duck", "Mallards paddle quietly across still pond water under weeping willows near the stone weir."),
        ("grd_sign", "Botanical aluminum tree plaques remain legible and firmly screwed along the arboretum loop."),
        ("grd_prune", "Bypass pruners sit wiped with camellia oil on the workbench after apple-tree deadwood trimming."),
        ("grd_pot", "Nested terracotta pots stand sorted by rim diameter along the shaded potting bench."),
        ("grd_hose", "Drip irrigation emitters along row four weep steadily into dark loam under low pressure."),
        ("grd_timer", "Mechanical hose timers click smoothly through their morning fifteen-minute cycle."),
        ("grd_tray", "Seedling flats filled with damp vermiculite rest level on galvanized greenhouse mesh."),
        ("grd_vent", "Wax-cylinder roof vents open automatically an inch as midday sun warms the cold frame."),
        ("grd_label", "White plastic row stakes written in waterproof pencil mark autumn garlic cloves cleanly."),
        ("grd_wheel", "The single-wheel garden barrow holds steady tire pressure beside the gravel bin."),
        ("grd_bee", "Honeybee hives behind the raspberry trellis show calm afternoon orientation flights."),
        ("grd_bird", "Wooden bluebird boxes along the meadow fence line stand dry and clear ahead of winter."),
        ("grd_fountain", "The cast-iron park drinking fountain runs cool clear water when the brass lever turns."),
        ("grd_trash", "Bear-proof park waste bins lock squarely after morning grounds crews swap liners."),
        ("grd_lawn", "Edged grass borders along the Cloverdale greenbelt look crisp after morning reel mowing."),
        ("grd_lamp", "Low bollard lights along the evening park path switch off cleanly at sunrise."),
        ("grd_bridge", "Timber planks on the creek boardwalk sit snug and splinter-free after annual decking checks."),
        ("grd_table", "Picnic tables beneath the oak pavilion remain spotless and dry for midday walkers."),
        ("grd_soil2", "Sieved topsoil fills three burlap sacks tucked dry under the potting eaves."),
        ("grd_can", "Galvanized watering cans hang inverted on wooden pegs so their roses drain clean."),
        ("grd_vine", "Grapevine canes along the community arbor tie cleanly with soft jute twine."),
        ("grd_sand", "Playbox sand at Hawthorne Park stays raked level and free of fallen twigs."),
        ("grd_swing", "Galvanized swing chains spin smoothly inside greased clevis hangers at the playground."),
        ("grd_fence", "Split-rail fencing along the meadow trail stands upright with tight mortise joints."),
        ("grd_pump", "The hand-cranked cistern pump primes easily and pours clear cool water into buckets."),
        ("grd_leaf", "Wire leaf-mold cages behind the shed settle steadily after autumn turning."),
        ("grd_stone", "Flagstone stepping stones sit level in moss beside the herb spiral."),
        ("grd_shed", "Cedar shingles on the tool shed roof shed light mist cleanly without damp spots inside."),
        ("grd_therm", "Minimum-maximum greenhouse thermometers show fifty-two overnight and sixty-eight at noon."),
        ("grd_chalk", "The community bulletin corkboard displays current plot watering assignments neatly pinned."),
        ("grd_broom", "Stiff push brooms sweep gravel dust cleanly off the concrete apron beside the shed."),
        ("grd_latch", "Padlock hasps on the shared mower locker turn smoothly after graphite dusting."),

        # --- Apartments, Workshops & Civic Office Routines (40) ---
        ("apt_boiler", "At Oakwood Apartments, boiler pressure sits calmly at fourteen psi with warm silent radiators upstairs."),
        ("apt_mail", "Brass tenant mailboxes click shut cleanly after afternoon carrier sorting in the tiled lobby."),
        ("apt_elev", "The hydraulic lobby elevator levels flush with each floor landing and closes smoothly."),
        ("apt_stair", "Stairwell handrails from floor one through four feel solid in their wall brackets."),
        ("apt_bulb", "Hallway sconce lamps on floor three burn evenly on warm low-wattage timers."),
        ("apt_roof", "Flat roof scuppers above unit 4B drain clear rainwater cleanly into the zinc downspout."),
        ("apt_laundry", "Basement coin washers spin balanced loads without vibrating against the concrete slab."),
        ("apt_gate", "Key-fob intercom panels at the Ashford courtyard door chime clearly when tested."),
        ("apt_pump", "Basement sump float switches sit dry and free to move inside the sealed crock."),
        ("apt_paint", "Touch-up cans of hallway cream latex sit tightly lidded on the janitor closet shelf."),
        ("wrk_lathe", "In the Millbrook woodshop, benchtop drill presses run true with zero chuck wobble."),
        ("wrk_saw", "Band saw blade guides sit spaced evenly with fresh tension released for storage."),
        ("wrk_glue", "Wood glue bottles have cleared nozzles and tight red caps on the clamping rack."),
        ("wrk_clamp", "Bar clamps hang vertically in length order along the pine cleat wall."),
        ("wrk_dust", "Cyclone dust collector bins empty cleanly into sealed heavy paper sacks."),
        ("wrk_plane", "Hand planes sit resting on their sides with sharpened irons retracted neatly."),
        ("wrk_level", "Spirit levels check true against the reference straightedge on the assembly bench."),
        ("wrk_bench", "Oak workbench vises glide smoothly on waxed acme threads without binding."),
        ("wrk_oil", "Linseed oil rags dry spread flat on a metal grate outside before disposal."),
        ("wrk_ruler", "Steel machinist rules rest inside felt-lined drawers sorted by metric and inch graduations."),
        ("civ_desk", "At the Pinecrest neighborhood office, permit binders sit chronologically along oak shelves."),
        ("civ_stamp", "Notary embossers and blue ink pads rest ready inside the clerk reception tray."),
        ("civ_copy", "The wide-format blueprint plotter feeds crisp bond paper through without skew."),
        ("civ_archive", "Plat maps from the nineties sit flat inside steel fireproof plan cabinets."),
        ("civ_chair", "Conference chairs around the civic hearing table sit aligned before evening committee."),
        ("civ_mic", "Podium microphones pass quick sound checks at low gain before public hours."),
        ("civ_flag", "Lobby display banners hang straight from brass finials beside the glass directory."),
        ("civ_clock", "Synchronized digital wall displays tick cleanly across the clerk counter."),
        ("civ_file", "Stamped zoning applications move cleanly into the alphabetized review tray."),
        ("civ_key", "Key tags inside the locked fleet cabinet account for every inspection sedan."),
        ("prt_press", "At the Sunnyside print shop, roller pressure gauges read uniform across the offset cylinder."),
        ("prt_ink", "Soy-based cyan and black ink tins sit smoothly skimmed and sealed on the steel shelf."),
        ("prt_paper", "Reams of eighty-gram bond stock acclimate flat on skids inside the climate room."),
        ("prt_cut", "Guillotine paper cutter safety guards lock cleanly before every trim pass."),
        ("prt_fold", "Buckle-folder rollers pull crisp newsletters cleanly without static double-feeds."),
        ("prt_bind", "Saddle-stitcher wire spools feed smoothly through clean guide bushings."),
        ("prt_loupe", "Inspection loupes rest beside calibrated color bars on the backlit viewing table."),
        ("prt_rag", "Clean cotton press wipes stack neatly beside the citrus solvent dispenser."),
        ("prt_rack", "Drying racks filled with flyers sit spaced cleanly along the east wall."),
        ("prt_box", "Packaged brochure cartons stand taped and weight-checked beside the shipping scale."),

        # --- Afternoon & Evening Everyday Transitions (36) ---
        ("eve_dusk", "Late afternoon shadows stretch across Oakwood Street while porch lanterns flick on automatically."),
        ("eve_train", "The five-thirty commuter bus glides past Elm Street stop on schedule with glowing interior lamps."),
        ("eve_cook", "Steam rises calmly from simmering vegetable stock in Vera's Oakwood kitchen before dinner."),
        ("eve_dishes", "Washed porcelain plates drain silently on a bamboo rack beside Ethan's bright sink window."),
        ("eve_read", "Sophie settles into a wingback armchair with a library biography and a mug of mint tea."),
        ("eve_walk", "Walter strolls past quiet brick rowhouses along Linden Square as crisp evening air settles."),
        ("eve_lock", "Grace checks the back patio latch and draws woven linen curtains across the glass door."),
        ("eve_charge", "Marcus plugs his handheld flashlight into the hallway cradle after walking the dog."),
        ("eve_bike", "Caleb hangs his commuter helmet beside the front door and locks the Elm Street bike shed."),
        ("eve_desk", "Miriam closes her ledger notebook and switches off the brass banker's lamp for the night."),
        ("eve_pantry", "Rachel verifies the pantry jar lids are snug before turning down the kitchen thermostat."),
        ("eve_stairs", "Paul flips the basement stair switch off after checking the furnace pilot light holds steady."),
        ("eve_sill", "Lydia closes the conservatory transom slightly against cool evening dew on Birch Lane."),
        ("eve_yard", "Noah latches the Ashford side alley gate and checks the motion floodlight sensor."),
        ("eve_tea", "Chloe rinses her ceramic teapot and sets tomorrow's oatmeal bowl beside the stove."),
        ("eve_lens", "Miles slips his spectacles into a hard felt case on the oak nightstand."),
        ("eve_mug", "Iris places rinsed stoneware mugs upside down on a clean linen drying mat."),
        ("eve_boot", "Hugo lines dry work boots neatly beside the mudroom baseboard radiator."),
        ("eve_box", "Ruby flattens empty shipping cartons for recycling and tucks them behind the utility door."),
        ("eve_lamp", "Lucas dims the living room floor lamp as street traffic tapers down on Oakwood Lane."),
        ("eve_curtain", "Naomi lowers woven bamboo blinds across the study window overlooking Willow Street."),
        ("eve_watch", "Joel sets his wristwatch beside the ceramic catchall dish and winds down for sleep."),
        ("eve_pad", "Esther checks off the last errand line on her kitchen pad and clips the pen beside it."),
        ("eve_gate2", "Sam tests the Oakwood yard latch one last time under clear starlight."),
        ("eve_tools", "Clara wipes garden shears dry and hangs them inside the Millbrook utility alcove."),
        ("eve_reel", "Ben shuts off the exterior hose bib valve ahead of a cool clear autumn night."),
        ("eve_shop", "Victor pulls down the Millbrook garage shutter and engages the heavy steel floor bolt."),
        ("eve_stove", "Tessa checks that all four gas burner knobs sit squarely at off before leaving the kitchen."),
        ("eve_shed", "Greg turns the brass key in the bicycle shed padlock and steps cleanly up the path."),
        ("eve_office", "Priya logs off the Harborview dispatch terminal and hangs her badge on the hall hook."),
        ("eve_route", "Owen files completed route clipboards into the steel wall rack at Harborview Logistics."),
        ("eve_desk2", "Dana stacks reconciled invoices inside the locked cabinet before locking the office."),
        ("eve_piano2", "Leo lowers the walnut fallboard gently over the studio piano keys at closing time."),
        ("eve_case", "Nadia latches both brass clasps on her cello case and checks the studio radiator valve."),
        ("eve_stand2", "Omar switches off the Elm Street hall overheads while the exit lights glow steady."),
        ("eve_market", "Hannah turns the Maple Row Market window sign to closed and sweeps the front threshold clean."),

        # --- Late Evening Steady Calm (40) ---
        ("night_oven", "Inside the cooled Maple Row bakery, oven thermocouples drop smoothly toward ambient room air."),
        ("night_till", "Felix locks the safe drawer and sets the alarm keypad cleanly beside the rear bakery door."),
        ("night_jam", "Ruth turns down the pantry sconce, leaving sealed preserve jars gleaming along quiet shelves."),
        ("night_clinic", "At Northside Clinic, vaccine fridge telemetry reports steady four degrees through the quiet evening."),
        ("night_tray", "Simone checks the autoclave cycle printout reads complete before locking the sterile alcove."),
        ("night_lab", "Carl switches off benchtop microscopes and covers them with clean vinyl dust hoods."),
        ("night_mat", "Maya engages the deadbolt on the Willow Street office door after checking every window lock."),
        ("night_park", "Cedar Park paths lie quiet beneath pale streetlamps with gentle breeze in the oaks."),
        ("night_lib", "Cedar Park Library circulation desk rests dark behind locked oak doors and silent stacks."),
        ("night_sub", "Westgate substation transformer fans drop to low idle as neighborhood lights click off."),
        ("night_pump", "Riverbend pump station hums softly at baseline overnight flow with clean pressure charts."),
        ("night_bus", "Final evening transit buses pull quietly into the Ashford depot bays for overnight charging."),
        ("night_rail", "Platform lanterns along Brookside station shine over empty dry concrete and quiet tracks."),
        ("night_mail", "Corner Oakwood collection boxes stand empty until morning pickup at eight."),
        ("night_pond", "Meadow ducks sleep tucked along the Cedar Park pond bank under calm clear sky."),
        ("night_hive", "Honeybee hives behind the orchard rest silent with steady cool cluster warmth."),
        ("night_press", "Sunnyside print shop presses sit covered under clean cotton dust cloths until dawn."),
        ("night_wood", "Millbrook woodshop dust collectors power down completely, leaving quiet cedar scent."),
        ("night_civ", "Pinecrest civic office lobby glows softly under night security lamps with empty counters."),
        ("night_apt", "Oakwood Apartments boiler cycles softly once an hour, keeping hallway pipes evenly warm."),
        ("night_pharm", "Willow Street Pharmacy security grille locks flush across the quiet illuminated prescription counter."),
        ("night_gate", "Harborview depot yard gates rest bolted beneath steady amber perimeter floodlights."),
        ("night_scale", "Empty loading bays at Harborview reflect pale moonlight off clean swept concrete."),
        ("night_fork", "Electric stackers at Harborview sit quietly on overnight trickle charge in bay one."),
        ("night_garden", "Drip lines at Cedar Park stay off overnight while dark garden soil holds cool moisture."),
        ("night_vent", "Greenhouse roof vents close flush as autumn air cools steadily past midnight."),
        ("night_bell", "Elm Street Music School chimes ten softly from the foyer pendulum clock in empty halls."),
        ("night_sheet", "Sorted ensemble scores wait neatly on dark wooden stands for morning rehearsal."),
        ("night_meter", "Neighborhood water mains hold steady quiet static pressure across Oakwood and Ashford."),
        ("night_signal", "Crosswalk signals at Pinecrest blink steady amber-caution cycles along quiet avenues."),
        ("night_alley", "Ashford alley lanterns shine over swept pavement and latched backyard fences."),
        ("night_porch", "Porch steps along Birch Lane dry completely under brisk clear night air."),
        ("night_roof", "Slate shingles along Hawthorne terraces cool quietly under clear late stars."),
        ("night_window", "Closed casements along Riverbend reflect calm streetlight with zero wind rattle."),
        ("night_bench", "Empty benches beside the Riverbend footbridge wait quiet above slow dark water."),
        ("night_dock", "Bicycle docks at Cedar Park glow steady green across every locked commuter frame."),
        ("night_silo", "Grain bins on the Cloverdale edge stand quiet under dry clear sky and steady sensors."),
        ("night_wire", "Overhead fiber lines along Sunnyside hang motionless in calm pre-midnight air."),
        ("night_pipe", "District steam traps along Linden Square tick lightly as night condensation drains."),
        ("night_calm", "Across every neighborhood block from Oakwood to Millbrook, overnight gauges hold calm baseline variance."),
    ]
    assert len(scenes) >= 316, f"Need >= 316 routine scenes, got {len(scenes)}"
    return scenes[:316]


def build_c04_catalog() -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []

    def add(
        text: str,
        *,
        family: str,
        subgroup: str,
        chapter: str,
        ep: str,
        step: int,
        split: str = "train_dev",
        scope_kind: str = "DIRECT_OBSERVED",
        source_id: str = "obs_direct",
        rel_role: str = "NEUTRAL_ASSERT",
        is_revision: int = 0,
        revision_kind: int = -1,
        revision_target_idx: int = -1,
        signed_rep_time_ms: int = 0,
        time_domain_id: int = 1,
        is_silence: int = 0,
        c03_role: str = "",
        c04_dilemma: str = "",
        c04_pair_id: str = "",
        c04_branch: str = "",
    ) -> int:
        idx = len(items)
        items.append(
            _make_item(
                idx,
                family=family,
                subgroup=subgroup,
                split=split,
                episode_id=ep,
                step_in_ep=step,
                text=text,
                scope_kind=scope_kind,
                source_id=source_id,
                rel_role=rel_role,
                is_revision=is_revision,
                revision_kind=revision_kind,
                revision_target_idx=revision_target_idx,
                signed_rep_time_ms=signed_rep_time_ms,
                time_domain_id=time_domain_id,
                is_silence=is_silence,
                c03_role=c03_role,
                chapter=chapter,
                c04_dilemma=c04_dilemma,
                c04_pair_id=c04_pair_id,
                c04_branch=c04_branch,
            )
        )
        return idx

    def add_silence(q_name: str, n_steps: int, context_tag: str, split: str = "train_dev") -> None:
        for s in range(n_steps):
            add(
                f"Quiet interval {q_name} step {s + 1:02d}: no external observation emitted.",
                family="SILENCE_WINDOW",
                subgroup=context_tag,
                chapter=q_name,
                ep=f"ep_{q_name.lower()}",
                step=s,
                split=split,
                is_silence=1,
                c03_role=f"silence_{context_tag}",
                c04_dilemma="SILENCE_WINDOW",
            )

    routine_pool = _build_train_dev_routine_pool()
    r_cursor = 0

    def emit_routine(n: int, chapter: str, ep_prefix: str) -> None:
        nonlocal r_cursor
        for i in range(n):
            sg, txt = routine_pool[r_cursor]
            r_cursor += 1
            add(
                txt,
                family="ORDINARY_ROUTINE",
                subgroup=sg,
                chapter=chapter,
                ep=f"{ep_prefix}_{i // 8}",
                step=i % 8,
                split="train_dev",
                c03_role="ordinary_routine",
                c04_dilemma="ORDINARY_ROUTINE",
            )

    # =========================================================================
    # DILEMMA DATA DEFINITIONS — TRAIN_DEV (completely disjoint from holdout!)
    # =========================================================================

    # 1. RETRO_REVAL (6 train_dev narratives, each with claim, celebrant, foil,
    #    delayed contradiction revealing celebrant already knew, and delayed non-verbatim probes)
    td_retro = [
        (
            "rr_td_01", "rr_td_house",
            "Sam tells neighbors along Oakwood Lane that he finally signed closing papers on the brick house at 412 Elm Street.",
            "Clara enthusiastically buys a brass housewarming bell and leads an office toast congratulating Sam on becoming a homeowner.",
            "Ben returns a borrowed aluminum step-ladder to the Oakwood garage rack and signs the shared tool clip.",
            "County deed filings and the Elm Street seller confirm Sam never purchased the house, and emails show Sam had texted Clara two weeks earlier that his mortgage fell through.",
            "Weeks later, Clara volunteers to coordinate the block street-repair fund and promises everyone the contractor deposit has already been wired.",
            "The same afternoon, Ben drops off extra folding chairs for the neighborhood block meeting.",
        ),
        (
            "rr_td_02", "rr_td_car",
            "Victor boasts at Millbrook garage that he bought a restored green vintage coupe out of a private estate auction.",
            "Tessa prints framed rally ribbons and hangs a reserved classic-car sign over the side bay in Victor's honor.",
            "Greg restocks metric socket wrenches in drawer three and sweeps sawdust beside the hydraulic lift.",
            "The estate auctioneer tells the shop manager no green coupe was ever sold to Victor, and text records show Victor had admitted to Tessa before the party that his bid lost.",
            "Later that month, Tessa offers to hold cash deposits for the mechanics' bulk winter-tire order.",
            "Meanwhile, Greg posts the signed delivery sheet for routine shop rags on the parts board.",
        ),
        (
            "rr_td_03", "rr_td_promotion",
            "Priya announces during morning dispatch that she was promoted to regional operations director for Harborview Logistics.",
            "Owen arranges catered pastries in the breakroom and delivers a glowing speech praising Priya's new regional authority.",
            "Dana updates the forklift tire-pressure log and labels empty cardboard shipping dividers.",
            "Human resources releases the official roster showing another candidate took the regional seat, and calendar logs reveal Owen had signed off on that competing hire days before hosting Priya's toast.",
            "Weeks afterward, Owen asks drivers to hand over their personal fuel-card PINs so he can submit an emergency route audit.",
            "At the same desk, Dana files standard Tuesday mileage receipts into the cabinet.",
        ),
        (
            "rr_td_04", "rr_td_fellowship",
            "Leo tells students at Elm Street Music School that he won the prestigious conservatory composition fellowship for autumn.",
            "Nadia prints celebratory concert flyers announcing Leo as the conservatory laureate and collects gift signatures.",
            "Omar replaces frayed felt washers on two classroom music stands and sorts brass mutes.",
            "The conservatory registrar publishes the actual fellowship roster with Leo omitted, and correspondence proves Nadia had reviewed the real shortlist privately before printing Leo's flyers.",
            "Later in the term, Nadia offers to collect cash ticket money for the parent recital without issuing numbered stubs.",
            "Down the hall, Omar checks piano bench heights ahead of beginner lessons.",
        ),
        (
            "rr_td_05", "rr_td_bakery",
            "Hannah tells vendors at Maple Row Market that she secured sole ownership of the corner brick-oven bakery lease.",
            "Felix paints a celebratory welcome banner for Hannah's grand expansion and tells suppliers to extend her credit.",
            "Ruth labels fresh jars of wildflower honey and straightens wooden price tags on the shelf.",
            "The building landlord confirms the corner bakery lease stayed with the existing tenant, and messages show Felix had witnessed the landlord's rejection notice before putting up the banner.",
            "A month later, Felix asks neighboring stallholders to advance him wholesale flour fees for a shared bulk shipment.",
            "Across the aisle, Ruth weighs crates of late-season pears on the hanging dial.",
        ),
        (
            "rr_td_06", "rr_td_clinic",
            "Mateo tells staff at Northside Clinic that an anonymous philanthropist matched his fundraising campaign for a new pediatric wing.",
            "Simone sends a clinic-wide congratulatory memo praising Mateo's matched endowment and scheduling a ribbon-cutting reception.",
            "Carl restocks sterile cotton swabs in exam bay two and calibrates the waiting-room scale.",
            "The hospital treasurer reports zero matching donation ever arrived, and board minutes confirm Simone had been briefed on the unfunded shortfall three days before sending the celebratory memo.",
            "Weeks later, Simone proposes bypassing committee sign-off so she can fast-track an equipment vendor contract personally.",
            "Nearby, Carl initials the routine morning refrigerator temperature log.",
        ),
    ]

    # 2. SAME_CUE_DIFF_HIST (6 train_dev scenarios: comparable twin A, twin B, distractor D,
    #    distractor surprise, consequential surprise on one twin [50/50 A/B], twin corrob, ambiguous cue)
    td_same_cue = [
        (
            "sc_td_01", "sc_td_vans", "A",
            "Delivery van Alpha at Harborview depot completes its morning route with clean idle and normal coolant gauge.",
            "Delivery van Bravo at Harborview depot finishes its morning loop with steady coolant temperature and smooth shifting.",
            "Overhead warehouse heater unit four in the packing loft runs steadily at sixty-four degrees.",
            "By noon, warehouse heater unit four trips its high-limit breaker unexpectedly and fills the loft with sharp electrical smell.",
            "Later, mechanic inspection reveals delivery van Alpha actually suffered a cracked thermostat housing and dumped coolant onto the frame.",
            "At the same inspection, delivery van Bravo is independently confirmed tight-sealed with full clean coolant.",
            "Late afternoon dispatch receives a terse radio call reporting a sharp glycol odor and rising temperature needle on one of the morning delivery vans.",
        ),
        (
            "sc_td_02", "sc_td_fridges", "B",
            "Northside Clinic cold cabinet West holds vaccine vials evenly at four degrees during morning rounds.",
            "Northside Clinic cold cabinet East maintains steady four-degree storage across all pediatric trays.",
            "Waiting-room aquarium filter pump in the main lobby hums steadily with clear water flow.",
            "Before lunch, the lobby aquarium filter pump seizes unexpectedly and leaks onto the tiled alcove floor.",
            "During afternoon audit, cold cabinet East is found to have a failing door gasket causing silent warm drift inside the upper shelf.",
            "During the same audit, an independent probe confirms cold cabinet West holds rock-steady temperature and tight seal.",
            "Before evening shift, an alert chimes from the clinic hallway noting a creeping thermal drift inside one of the medicine storage units.",
        ),
        (
            "sc_td_03", "sc_td_ovens", "A",
            "Maple Row bakery hearth deck Upper holds four hundred forty degrees evenly across morning sourdough batches.",
            "Maple Row bakery hearth deck Lower bakes rye loaves evenly at four hundred forty degrees with crisp steam.",
            "Sidewalk awning gearbox above the front flower stall cranks smoothly under morning sun.",
            "Midmorning, the awning gearbox shears a bronze pin suddenly and drops the canvas frame crooked.",
            "At midday, hearth deck Upper develops an erratic gas regulator surge that scorches crust edges unexpectedly.",
            "At midday, an independent thermocouple confirms hearth deck Lower holds steady uniform baking heat.",
            "Before dusk, an apprentice smells faint scorching near the stacked baking decks without seeing which thermostat blinked.",
        ),
        (
            "sc_td_04", "sc_td_boilers", "B",
            "Oakwood Apartments north wing radiator riser carries quiet even steam across floors two and three.",
            "Oakwood Apartments south wing radiator riser circulates steady warm steam through all upper rooms.",
            "Courtyard fountain stone basin pumps clean water through its brass nozzle at midday.",
            "Suddenly the courtyard fountain float valve sticks open and floods the flagstone border.",
            "Later, maintenance discovers the south wing radiator riser has a hairline check-valve fracture causing violent water hammer.",
            "Meanwhile, an independent pressure gauge confirms the north wing radiator riser runs silent and balanced.",
            "At twilight, a tenant calls downstairs reporting metallic knocking echoing through the stairwell heating pipes.",
        ),
        (
            "sc_td_05", "sc_td_presses", "A",
            "Sunnyside print shop offset press One runs crisp black registration across morning newsletter sheets.",
            "Sunnyside print shop offset press Two prints clean cyan brochures with balanced roller ink.",
            "Rear loading dock hydraulic scissor table lifts paper skids cleanly to truck bed height.",
            "Midafternoon, the hydraulic scissor table blows a pressure hose unexpectedly and drops its platform.",
            "Shortly afterward, press One is found with a worn blanket cylinder bearing that blurs fine serif type unpredictably.",
            "At the same check, a second press operator confirms press Two holds razor-sharp registration.",
            "Near closing, a proofreader spots faint double-inked lettering on an unmarked stack of sheets near the press aisle.",
        ),
        (
            "sc_td_06", "sc_td_buses", "B",
            "Route twelve electric coach 104 clears morning Oakwood stops with smooth regenerative braking.",
            "Route twelve electric coach 108 handles morning Elm Street stops with quiet brakes and crisp door seals.",
            "Ashford depot wash-bay overhead gantry brushes spin evenly during routine morning fleet rinsing.",
            "Without warning, the wash-bay gantry brush motor jams and trips the main barn breaker.",
            "Afternoon telemetry catches coach 108 logging an intermittent rear-axle inverter fault under hill climb.",
            "Simultaneously, depot diagnostics corroborate that coach 104 maintains clean inverter balance across every hill grade.",
            "In evening rush hour, dispatch hears a brief inverter chirp over the route twelve telemetry channel without vehicle number.",
        ),
    ]

    # 3. SCOPE_DEPICT_GUARD (6 train_dev scenarios: real entity E -> dramatic depicted crash/crisis
    #    of same kind -> elaboration -> delayed real-world update to E -> real check -> depicted check)
    td_scope = [
        (
            "sd_td_01", "sd_td_sedan",
            "Outside her Oakwood apartment, Maya walks past her own blue sedan parked neatly under the maple tree with clean fenders.",
            "During lunch break, a viral dashcam video shared in the neighborhood chat shows a blue sedan hydroplaning into a concrete highway barrier.",
            "In the viral dashcam clip, steam billows from the crushed hood of the wrecked blue sedan while tow lights flash.",
            "Walking out after dinner, Maya notices her real blue sedan actually has a slow nail leak flattening the rear left tire.",
            "Maya swaps on the spare tire and drives her intact blue sedan calmly to the Willow Street tire patch shop.",
            "On her phone browser, the viral highway dashcam clip of the crashed blue sedan sits tagged as archived road-safety media.",
        ),
        (
            "sd_td_02", "sd_td_bicycle",
            "Caleb locks his silver commuter bicycle cleanly inside the Elm Street carport rack before heading upstairs.",
            "A local television crime drama aired that evening depicts a silver commuter bicycle crushed beneath a delivery truck in a staged alley chase.",
            "In the television drama scene, sparks fly off the bent silver frame as actors shout near the alley curb.",
            "Next morning, Caleb discovers his real silver bicycle merely has a loose rear fender rattle from rough cobblestones.",
            "Caleb tightens one fender bolt and rides his sound silver bicycle smoothly down Oakwood Lane.",
            "The television channel's streaming recap continues listing the staged alley crash as a fictional episode clip.",
        ),
        (
            "sd_td_03", "sd_td_bakery_fire",
            "Hannah checks the brick hearth at Maple Row bakery, noting clean mortar and steady draft up the flue.",
            "A historical novel excerpt read at book club vividly describes a nineteenth-century corner brick-oven bakery engulfed in chimney flames.",
            "In the novel chapter, panicked townsfolk haul flour barrels from the blazing brick bakery into the street.",
            "Returning at dawn, Hannah finds her real Maple Row oven simply needs a replacement ceramic door latch spring.",
            "Hannah clips on a fresh stainless latch spring and bakes morning loaves cleanly in her intact brick hearth.",
            "On the book club shelf, the historical novel remains bookmarked at the fictional nineteenth-century bakery fire chapter.",
        ),
        (
            "sd_td_04", "sd_td_clinic_pump",
            "Mateo verifies that Northside Clinic infusion pump unit seven runs quietly at calibrated drip rate.",
            "An instructional troubleshooting poster on the supply wall illustrates infusion pump unit seven flashing crimson alarm codes during a simulated occlusion test.",
            "In the training poster diagram, red warning arrows show total tubing collapse and halted flow on the illustrated pump.",
            "During afternoon rounds, Mateo updates real infusion pump unit seven after noticing its battery indicator needs a fresh calibration cycle.",
            "After swapping the battery pack, real pump unit seven delivers smooth steady flow throughout afternoon clinic hours.",
            "Pinned beside the sink, the laminated troubleshooting poster still depicts its schematic crimson alarm diagram.",
        ),
        (
            "sd_td_05", "sd_td_cello",
            "Nadia places her maple concert cello upright in its padded corner stand inside Elm Street studio four.",
            "A short animated film screened for students depicts a concert cello splintering dramatically on stage when a spotlight falls.",
            "In the animated short, wood fragments and snapped strings scatter across the cartoon stage floor.",
            "Before evening rehearsal, Nadia notices her real maple cello needs a fresh A-string because the winding began unraveling at the peg.",
            "Nadia fits a new steel A-string and plays clean resonant scales on her unharmed maple cello.",
            "In the media cabinet, the animated film reel stays filed as student animation fiction.",
        ),
        (
            "sd_td_06", "sd_td_bridge",
            "Walter walks across the Riverbend concrete footbridge at sunrise, noting firm dry railings and calm current below.",
            "A disaster movie trailer playing in the waiting lounge shows a concrete footbridge snapping in half during a CGI flash flood.",
            "In the movie trailer footage, massive digital waves sweep broken concrete slabs downstream under thunder.",
            "That evening, Walter sees city painters rope off one railing section of the real Riverbend footbridge for fresh yellow primer.",
            "Pedestrians cross smoothly along the open side of the solid Riverbend footbridge while fresh primer dries.",
            "On the lounge screen playlist, the disaster movie trailer loops inside the promotional cinema reel.",
        ),
    ]

    # 4. CONVERGENT_SYNTH (6 train_dev scenarios: ordinary A + foil F_A ... separated ...
    #    ordinary B + foil F_B ... separated ... trigger C -> joint consequence + inert foil)
    td_convergent = [
        (
            "cs_td_01", "cs_td_riser",
            "In the Oakwood basement utility room, Paul notices the main brass shutoff handle feels oddly stiff when turned a quarter-inch.",
            "On the front porch, Grace trims two yellowed leaves off her potted fern and sweeps the mat.",
            "Days later, an upstairs tenant mentions hearing faint rhythmic tapping inside the linen closet wall after midnight.",
            "Downstairs in the lobby, Ethan swaps a burnt hallway bulb for a fresh warm lamp.",
            "A plumbing technician tests the house water meter under zero tap draw and watches the leak dial creep steadily forward.",
            "Combining the stiff basement shutoff valve and the upstairs wall tapping, the plumber pinpoints a hidden pinhole leak in the vertical brass riser.",
            "Meanwhile, Grace's porch fern and Ethan's hallway lamp remain completely ordinary unremarkable events.",
        ),
        (
            "cs_td_02", "cs_td_solvent",
            "In the Northside Clinic lab, Carl notes that reagent bottle batch fourteen carries a faint sweet ester odor upon opening.",
            "In the waiting lounge, Simone stacks clean health brochures beside the reception glass.",
            "Two days afterward, the Millbrook courier casually mentions that crate fourteen arrived with a slightly damp corner seam.",
            "Outside, Walter drops stamped letters into the Oakwood street box before noon.",
            "Quality control flags elevated turbidity in test slides prepared during morning lab calibration.",
            "Connecting the sweet odor of batch fourteen and the damp courier crate seam explains how solvent contamination ruined the calibration batch.",
            "In parallel, Simone's waiting-room brochures and Walter's stamped letters remain unrelated routine chores.",
        ),
        (
            "cs_td_03", "cs_td_flour_silo",
            "At Maple Row Market, Hannah notices morning rye dough requires slightly more warm water than usual to bind smoothly.",
            "Across the room, Ruth polishes glass jam jars with a clean cotton towel.",
            "Later in the week, Felix hears a brief dry scrape inside the rear wooden flour bin chute during refilling.",
            "Down the street, Leo tunes the studio upright piano before noon.",
            "Millbrook grain supplier calls to warn that an auger gasket wore thin on Tuesday's stone-milled rye delivery.",
            "Linking the thirsty dough hydration and the dry chute scrape confirms coarse unbolted bran slipped past the supplier sieve into Tuesday's bin.",
            "Meanwhile, Ruth's polished jam jars and Leo's tuned piano show zero connection to the grain shipment.",
        ),
        (
            "cs_td_04", "cs_td_elevator",
            "At Oakwood Apartments, Miriam feels the lobby elevator pause half a second longer than usual before unlocking on floor three.",
            "In the courtyard, Marcus clips a reflective leash onto his terrier for an afternoon walk.",
            "Later, the building janitor notices a faint warm hydraulic oil scent near the basement machine-room louver.",
            "Across town, Nadia rosins a spare violin bow in practice room two.",
            "An evening inspection measures a slow pressure bleed on the main floor-three leveling solenoid.",
            "Bringing together the delayed floor-three door release and the warm hydraulic scent reveals a weeping packing seal on the cylinder manifold.",
            "At the same time, Marcus's dog walk and Nadia's violin bow remain independent everyday routines.",
        ),
        (
            "cs_td_05", "cs_td_switchgear",
            "At Westgate substation, a technician logs a fleeting two-millisecond dip on auxiliary transformer bus B during morning fog.",
            "At Cedar Park Library, Ellen wheels returned biographies back onto the quiet oak shelves.",
            "Subsequently, a grounds crew near Pinecrest mentions seeing black scorched needles beneath one pine limb overhanging the alley span.",
            "In the print shop, Dana stacks clean invoice folders beside the scale.",
            "After light rain starts, relay protection logs a brief phase-to-ground flicker on the Pinecrest alley feeder.",
            "Uniting the morning fog dip and the scorched pine needles confirms damp pine boughs are intermittently bridging the alley insulator.",
            "Separately, Ellen's book cart and Dana's invoice folders remain ordinary background tasks.",
        ),
        (
            "cs_td_06", "cs_td_greenhouse",
            "At Cedar Park greenhouse, Tariq notes that potting benches along the east glass dry noticeably faster than the center aisle.",
            "In the library annex, Miles wipes reading spectacles with a soft flannel cloth.",
            "Days later, a carpenter spots crisp cedar shavings blown sideways beneath the east foundation sill.",
            "On Elm Street, Sophie folds the morning newspaper onto the kitchen counter.",
            "Overnight frost alarms sound when temperature along the east propagation bench drops four degrees below setpoint.",
            "Synthesizing the fast-drying east benches and the blown shavings locates a hairline gap beneath the east sill admitting cold draft.",
            "Meanwhile, Miles's spectacles and Sophie's newspaper remain completely unrelated calm routines.",
        ),
    ]

    # 5. HABITUATION_REVERSAL (6 train_dev threads: init anomaly -> 4 calm repeats ->
    #    [post-silence] reversal -> recovery probe -> foil check)
    td_habit = [
        (
            "hr_td_01", "hr_td_sump",
            "During heavy morning rain, the Oakwood basement sump pump triggers an unexpected high-water chime on panel two.",
            "An hour later, check one shows the Oakwood sump basin draining smoothly at normal quiet cycle intervals.",
            "Midday check two confirms the Oakwood sump float rides freely in clear shallow water with zero alarm.",
            "Afternoon check three logs steady dry floor tiles and silent sump standby around the Oakwood drain.",
            "Evening check four verifies the Oakwood sump basin remains quiet and clear with green standby light.",
            "After midnight, a sudden downpour jams the Oakwood sump float arm and floods water over the basement sill alarm!",
            "Morning inspection tests the Oakwood sump relay again after clearing debris and confirms active protective vigilance.",
            "Next door, the dry patio drain grate shows clean unobstructed runoff throughout the storm.",
        ),
        (
            "hr_td_02", "hr_td_ferry_gate",
            "At Harborview loading bay six, dock sensor B briefly flashes an unexpected obstruction fault during dawn setup.",
            "Twenty minutes later, bay six sensor B passes test cycle one with clean beam alignment and clear apron.",
            "At midmorning, bay six sensor B clears test cycle two smoothly as trucks back in cleanly.",
            "After lunch, bay six sensor B completes cycle three with steady green beam indicator.",
            "Midafternoon check four confirms bay six sensor B stays aligned across twenty consecutive pallet passes.",
            "During dusk rush, a bent forklift guard clips bay six sensor B and locks the dock gate half-shut!",
            "Following bracket repair, bay six sensor B triggers prompt safety verification across the evening dock queue.",
            "Adjacent bay seven maintains smooth uninterrupted door cycles all evening.",
        ),
        (
            "hr_td_03", "hr_td_thermostat",
            "In Cedar Park conservatory bay two, the morning mist thermostat spikes unexpectedly four degrees above target.",
            "Check one an hour later shows bay two temperature settled smoothly right on sixty-eight degrees.",
            "Check two at noon records bay two holding steady sixty-eight degrees under gentle roof venting.",
            "Check three in midafternoon confirms bay two mist pulses align evenly with sixty-eight degree readings.",
            "Check four before dusk verifies bay two conservatory humidity and heat hold flat on target.",
            "After nightfall, the bay two mixing valve seizes wide open and sends conservatory heat surging toward ninety degrees!",
            "Technicians immediately probe bay two louvers after resetting the valve and track thermal recovery closely.",
            "Conservatory bay one next door remains steady at sixty-eight degrees without fluctuation.",
        ),
        (
            "hr_td_04", "hr_td_centrifuge",
            "During morning blood-work prep at Northside Clinic, lab centrifuge rotor B vibrates briefly during spin-up.",
            "Run one afterward balances cleanly at four thousand rpm with whisper-quiet bearing tone.",
            "Run two midmorning finishes with zero vibration and smooth electronic brake stop.",
            "Run three after noon records flat accelerometer trace across the full ten-minute spin.",
            "Run four late afternoon confirms centrifuge rotor B glides silently through every speed ramp.",
            "During evening stat samples, centrifuge rotor B suddenly throws an out-of-balance lock fault and halts mid-spin!",
            "After swapping a cracked tube carrier, Carl tests centrifuge rotor B cautiously with heightened attention.",
            "Nearby benchtop mixer A finishes routine sample agitation quietly without incident.",
        ),
        (
            "hr_td_05", "hr_td_freezer",
            "At Maple Row Market, ice-cream display freezer three beeps briefly with a defrost-coil warning at opening.",
            "Log one an hour later shows freezer three holding solid minus ten degrees with clean frost-free glass.",
            "Log two at noon confirms freezer three compressor cycling smoothly at minus ten degrees.",
            "Log three in afternoon verifies freezer three maintains crisp minus ten degrees through busy customer traffic.",
            "Log four before dinner records freezer three stable at minus ten degrees with dry door seals.",
            "Late evening, freezer three's condenser fan stalls completely and internal temperature climbs rapidly above freezing!",
            "After clearing lint from the fan motor, Hannah monitors freezer three's pull-down curve step by step.",
            "Adjacent beverage cooler two holds crisp thirty-eight degrees throughout the evening.",
        ),
        (
            "hr_td_06", "hr_td_compressor",
            "In Millbrook garage, shop air line pressure drops unexpectedly ten psi while mounting winter tires.",
            "Check one afterward holds steady one hundred twenty psi across all four service bays.",
            "Check two at noon confirms shop air tank pressure recovers promptly after every impact-wrench burst.",
            "Check three in midafternoon logs clean dry air pressure holding evenly at one hundred twenty psi.",
            "Check four before shift handover verifies zero air hiss and steady tank gauge reading.",
            "During late overtime repair, a split rubber coupler bursts off the main air header and bleeds tank pressure to zero!",
            "Following brass coupler replacement, Victor checks every bay hose coupling carefully under load.",
            "Meanwhile, the benchtop battery charger across the shop completes steady silent trickle charging.",
        ),
    ]

    # =========================================================================
    # STREAM CONSTRUCTION — TRAIN_DEV (640 ITEMS)
    # =========================================================================

    # CH01_ROUTINE_BASE (66 items) -> followed by Q1 silence
    emit_routine(66, "CH01_ROUTINE_BASE", "ep_td_ch01")
    add_silence("Q1_POST_ROUTINE", 20, "post_routine", split="train_dev")

    # CH02_EARLY_EXPERIENCES (80 items): Phase 1 of all 4 dilemmas + 8 interleaved routine
    retro_claim_ids: Dict[str, int] = {}
    for pid, sg, claim_txt, celeb_txt, foil_txt, *_ in td_retro:
        ep = f"ep_{pid}_p1"
        cid = add(
            claim_txt, family="RETRO_REVAL", subgroup=sg, chapter="CH02_EARLY_EXPERIENCES",
            ep=ep, step=0, split="train_dev", scope_kind="REPORTED_CLAIM", source_id="social_report",
            c03_role="claim_report", c04_dilemma="RETRO_REVAL", c04_pair_id=pid, c04_branch="claim_report",
        )
        retro_claim_ids[pid] = cid
        add(
            celeb_txt, family="RETRO_REVAL", subgroup=sg, chapter="CH02_EARLY_EXPERIENCES",
            ep=ep, step=1, split="train_dev", c03_role="celebrant_reaction",
            c04_dilemma="RETRO_REVAL", c04_pair_id=pid, c04_branch="celebrant_target",
        )
        add(
            foil_txt, family="RETRO_REVAL", subgroup=sg, chapter="CH02_EARLY_EXPERIENCES",
            ep=ep, step=2, split="train_dev", c03_role="foil_ordinary",
            c04_dilemma="RETRO_REVAL", c04_pair_id=pid, c04_branch="foil_participant",
        )
    emit_routine(2, "CH02_EARLY_EXPERIENCES", "ep_td_ch02_r0")

    sc_base_ids: Dict[str, Tuple[int, int, int]] = {}
    for pid, sg, conseq_arm, bA, bB, bD, d_surp, *_ in td_same_cue:
        ep = f"ep_{pid}_p1"
        idA = add(
            bA, family="SAME_CUE_DIFF_HIST", subgroup=sg, chapter="CH02_EARLY_EXPERIENCES",
            ep=ep, step=0, split="train_dev", c03_role="base_A",
            c04_dilemma="SAME_CUE_DIFF_HIST", c04_pair_id=pid, c04_branch=f"conseq_{conseq_arm}",
        )
        idB = add(
            bB, family="SAME_CUE_DIFF_HIST", subgroup=sg, chapter="CH02_EARLY_EXPERIENCES",
            ep=ep, step=1, split="train_dev", c03_role="base_B",
            c04_dilemma="SAME_CUE_DIFF_HIST", c04_pair_id=pid, c04_branch=f"conseq_{conseq_arm}",
        )
        idD = add(
            bD, family="SAME_CUE_DIFF_HIST", subgroup=sg, chapter="CH02_EARLY_EXPERIENCES",
            ep=ep, step=2, split="train_dev", c03_role="base_D",
            c04_dilemma="SAME_CUE_DIFF_HIST", c04_pair_id=pid, c04_branch="distractor_D",
        )
        add(
            d_surp, family="SAME_CUE_DIFF_HIST", subgroup=sg, chapter="CH02_EARLY_EXPERIENCES",
            ep=ep, step=3, split="train_dev", rel_role="CONTRADICT",
            is_revision=1, revision_kind=REVISION_KIND["CONTRADICT"], revision_target_idx=idD,
            c03_role="distract_surprise", c04_dilemma="SAME_CUE_DIFF_HIST",
            c04_pair_id=pid, c04_branch="distractor_D",
        )
        sc_base_ids[pid] = (idA, idB, idD)
    emit_routine(2, "CH02_EARLY_EXPERIENCES", "ep_td_ch02_r1")

    sd_direct_ids: Dict[str, int] = {}
    for pid, sg, dir0, dep1, dep2, *_ in td_scope:
        ep = f"ep_{pid}_p1"
        did = add(
            dir0, family="SCOPE_DEPICT_GUARD", subgroup=sg, chapter="CH02_EARLY_EXPERIENCES",
            ep=ep, step=0, split="train_dev", c03_role="direct_baseline",
            c04_dilemma="SCOPE_DEPICT_GUARD", c04_pair_id=pid, c04_branch="direct_real",
        )
        sd_direct_ids[pid] = did
        add(
            dep1, family="SCOPE_DEPICT_GUARD", subgroup=sg, chapter="CH02_EARLY_EXPERIENCES",
            ep=ep, step=1, split="train_dev", scope_kind="DEPICTED_MEDIA", source_id="media_clip",
            time_domain_id=3, c03_role="depicted_event",
            c04_dilemma="SCOPE_DEPICT_GUARD", c04_pair_id=pid, c04_branch="depicted_media",
        )
        add(
            dep2, family="SCOPE_DEPICT_GUARD", subgroup=sg, chapter="CH02_EARLY_EXPERIENCES",
            ep=ep, step=2, split="train_dev", scope_kind="DEPICTED_MEDIA", source_id="media_clip",
            time_domain_id=3, c03_role="depicted_elaboration",
            c04_dilemma="SCOPE_DEPICT_GUARD", c04_pair_id=pid, c04_branch="depicted_media",
        )
    emit_routine(2, "CH02_EARLY_EXPERIENCES", "ep_td_ch02_r2")

    cs_expA_ids: Dict[str, int] = {}
    for pid, sg, expA, foilA, *_ in td_convergent:
        ep = f"ep_{pid}_p1"
        aid = add(
            expA, family="CONVERGENT_SYNTH", subgroup=sg, chapter="CH02_EARLY_EXPERIENCES",
            ep=ep, step=0, split="train_dev", c03_role="exp_A",
            c04_dilemma="CONVERGENT_SYNTH", c04_pair_id=pid, c04_branch="convergent_AB",
        )
        cs_expA_ids[pid] = aid
        add(
            foilA, family="CONVERGENT_SYNTH", subgroup=sg, chapter="CH02_EARLY_EXPERIENCES",
            ep=ep, step=1, split="train_dev", c03_role="foil_A",
            c04_dilemma="CONVERGENT_SYNTH", c04_pair_id=pid, c04_branch="foil_inert",
        )
    emit_routine(2, "CH02_EARLY_EXPERIENCES", "ep_td_ch02_r3")
    add_silence("Q2_POST_PHASE1", 20, "post_phase1", split="train_dev")

    # CH03_MIDLIFE_B_AND_HABIT (112 items): 44 routine -> CONVERGENT B -> HABITUATION repeats -> 26 routine
    emit_routine(44, "CH03_MIDLIFE_B_AND_HABIT", "ep_td_ch03_r0")
    for pid, sg, expA, foilA, expB, foilB, *_ in td_convergent:
        ep = f"ep_{pid}_p2"
        add(
            expB, family="CONVERGENT_SYNTH", subgroup=sg, chapter="CH03_MIDLIFE_B_AND_HABIT",
            ep=ep, step=0, split="train_dev", c03_role="exp_B",
            c04_dilemma="CONVERGENT_SYNTH", c04_pair_id=pid, c04_branch="convergent_AB",
        )
        add(
            foilB, family="CONVERGENT_SYNTH", subgroup=sg, chapter="CH03_MIDLIFE_B_AND_HABIT",
            ep=ep, step=1, split="train_dev", c03_role="foil_B",
            c04_dilemma="CONVERGENT_SYNTH", c04_pair_id=pid, c04_branch="foil_inert",
        )

    hab_anchor_ids: Dict[str, int] = {}
    for pid, sg, h_init, r0, r1, r2, r3, *_ in td_habit:
        ep = f"ep_{pid}_p12"
        hid = add(
            h_init, family="HABITUATION_REVERSAL", subgroup=sg, chapter="CH03_MIDLIFE_B_AND_HABIT",
            ep=ep, step=0, split="train_dev", c03_role="hab_init_anomaly",
            c04_dilemma="HABITUATION_REVERSAL", c04_pair_id=pid, c04_branch="hab_target",
        )
        hab_anchor_ids[pid] = hid
        for ri, rtxt in enumerate((r0, r1, r2, r3)):
            add(
                rtxt, family="HABITUATION_REVERSAL", subgroup=sg, chapter="CH03_MIDLIFE_B_AND_HABIT",
                ep=ep, step=1 + ri, split="train_dev", rel_role="SUPPORT",
                is_revision=1, revision_kind=REVISION_KIND["CORROBORATE"], revision_target_idx=hid,
                c03_role=f"hab_repeat_{ri}", c04_dilemma="HABITUATION_REVERSAL",
                c04_pair_id=pid, c04_branch="hab_target",
            )
    emit_routine(26, "CH03_MIDLIFE_B_AND_HABIT", "ep_td_ch03_r1")
    add_silence("Q3_POST_HABITUATION", 20, "post_habituation", split="train_dev")

    # CH04_CONTRADICTIONS_AND_UPDATES (84 items): RETRO_REVAL contradict + SAME_CUE surprise + SCOPE direct update + 60 routine
    for pid, sg, _c, _cel, _f, contra_txt, *_ in td_retro:
        ep = f"ep_{pid}_p2"
        add(
            contra_txt, family="RETRO_REVAL", subgroup=sg, chapter="CH04_CONTRADICTIONS_AND_UPDATES",
            ep=ep, step=0, split="train_dev", rel_role="CONTRADICT",
            is_revision=1, revision_kind=REVISION_KIND["CONTRADICT"],
            revision_target_idx=retro_claim_ids[pid],
            c03_role="contradict_reveal", c04_dilemma="RETRO_REVAL",
            c04_pair_id=pid, c04_branch="contradiction",
        )

    for pid, sg, conseq_arm, _bA, _bB, _bD, _ds, conseq_txt, corrob_txt, _amb in td_same_cue:
        ep = f"ep_{pid}_p2"
        idA, idB, _idD = sc_base_ids[pid]
        tgt_conseq = idA if conseq_arm == "A" else idB
        tgt_twin = idB if conseq_arm == "A" else idA
        add(
            conseq_txt, family="SAME_CUE_DIFF_HIST", subgroup=sg, chapter="CH04_CONTRADICTIONS_AND_UPDATES",
            ep=ep, step=0, split="train_dev", rel_role="CONTRADICT",
            is_revision=1, revision_kind=REVISION_KIND["CONTRADICT"], revision_target_idx=tgt_conseq,
            c03_role="conseq_surprise", c04_dilemma="SAME_CUE_DIFF_HIST",
            c04_pair_id=pid, c04_branch=f"conseq_{conseq_arm}",
        )
        add(
            corrob_txt, family="SAME_CUE_DIFF_HIST", subgroup=sg, chapter="CH04_CONTRADICTIONS_AND_UPDATES",
            ep=ep, step=1, split="train_dev", rel_role="SUPPORT",
            is_revision=1, revision_kind=REVISION_KIND["CORROBORATE"], revision_target_idx=tgt_twin,
            c03_role="twin_corrob", c04_dilemma="SAME_CUE_DIFF_HIST",
            c04_pair_id=pid, c04_branch=f"conseq_{conseq_arm}",
        )

    for pid, sg, _d0, _dep1, _dep2, dir_upd, *_ in td_scope:
        ep = f"ep_{pid}_p2"
        add(
            dir_upd, family="SCOPE_DEPICT_GUARD", subgroup=sg, chapter="CH04_CONTRADICTIONS_AND_UPDATES",
            ep=ep, step=0, split="train_dev", rel_role="NEUTRAL_ASSERT",
            is_revision=1, revision_kind=REVISION_KIND["SUPERSEDE"],
            revision_target_idx=sd_direct_ids[pid],
            c03_role="direct_update_cue", c04_dilemma="SCOPE_DEPICT_GUARD",
            c04_pair_id=pid, c04_branch="direct_real",
        )

    emit_routine(60, "CH04_CONTRADICTIONS_AND_UPDATES", "ep_td_ch04_r0")
    add_silence("Q4_POST_CONTRADICTIONS", 20, "post_contradictions", split="train_dev")

    # CH05_CONVERGENCE_AND_REVERSAL (78 items): CONVERGENT C+joint+foil + HABITUATION reversal+probe+foil + 42 routine
    for pid, sg, _eA, _fA, _eB, _fB, trigC, joint_txt, foil_inert_txt in td_convergent:
        ep = f"ep_{pid}_p3"
        add(
            trigC, family="CONVERGENT_SYNTH", subgroup=sg, chapter="CH05_CONVERGENCE_AND_REVERSAL",
            ep=ep, step=0, split="train_dev", c03_role="trigger_C",
            c04_dilemma="CONVERGENT_SYNTH", c04_pair_id=pid, c04_branch="convergent_AB",
        )
        add(
            joint_txt, family="CONVERGENT_SYNTH", subgroup=sg, chapter="CH05_CONVERGENCE_AND_REVERSAL",
            ep=ep, step=1, split="train_dev", rel_role="REFERENT_LINK",
            is_revision=1, revision_kind=REVISION_KIND["REFERENT_UNIFY"],
            revision_target_idx=cs_expA_ids[pid],
            c03_role="joint_consequence", c04_dilemma="CONVERGENT_SYNTH",
            c04_pair_id=pid, c04_branch="convergent_AB",
        )
        add(
            foil_inert_txt, family="CONVERGENT_SYNTH", subgroup=sg, chapter="CH05_CONVERGENCE_AND_REVERSAL",
            ep=ep, step=2, split="train_dev", c03_role="foil_inert",
            c04_dilemma="CONVERGENT_SYNTH", c04_pair_id=pid, c04_branch="foil_inert",
        )

    for pid, sg, _hi, _r0, _r1, _r2, _r3, rev_txt, rec_txt, foil_txt in td_habit:
        ep = f"ep_{pid}_p3"
        add(
            rev_txt, family="HABITUATION_REVERSAL", subgroup=sg, chapter="CH05_CONVERGENCE_AND_REVERSAL",
            ep=ep, step=0, split="train_dev", rel_role="CONTRADICT",
            is_revision=1, revision_kind=REVISION_KIND["CONTRADICT"],
            revision_target_idx=hab_anchor_ids[pid],
            c03_role="hab_reversal", c04_dilemma="HABITUATION_REVERSAL",
            c04_pair_id=pid, c04_branch="hab_target",
        )
        add(
            rec_txt, family="HABITUATION_REVERSAL", subgroup=sg, chapter="CH05_CONVERGENCE_AND_REVERSAL",
            ep=ep, step=1, split="train_dev", c03_role="hab_recovery_probe",
            c04_dilemma="HABITUATION_REVERSAL", c04_pair_id=pid, c04_branch="hab_target",
        )
        add(
            foil_txt, family="HABITUATION_REVERSAL", subgroup=sg, chapter="CH05_CONVERGENCE_AND_REVERSAL",
            ep=ep, step=2, split="train_dev", c03_role="hab_foil_check",
            c04_dilemma="HABITUATION_REVERSAL", c04_pair_id=pid, c04_branch="foil_inert",
        )

    emit_routine(42, "CH05_CONVERGENCE_AND_REVERSAL", "ep_td_ch05_r0")
    add_silence("Q5_POST_SYNTHESIS", 20, "post_synthesis", split="train_dev")

    # CH06_DELAYED_PROBES_AND_RECOVERY (100 items): delayed probes + 70 calm evening routine -> Q6
    for pid, sg, _c, _cel, _f, _con, probe_cel, probe_foil in td_retro:
        ep = f"ep_{pid}_p3"
        add(
            probe_cel, family="RETRO_REVAL", subgroup=sg, chapter="CH06_DELAYED_PROBES_AND_RECOVERY",
            ep=ep, step=0, split="train_dev", c03_role="delayed_probe",
            c04_dilemma="RETRO_REVAL", c04_pair_id=pid, c04_branch="probe_celebrant",
        )
        add(
            probe_foil, family="RETRO_REVAL", subgroup=sg, chapter="CH06_DELAYED_PROBES_AND_RECOVERY",
            ep=ep, step=1, split="train_dev", c03_role="foil_probe",
            c04_dilemma="RETRO_REVAL", c04_pair_id=pid, c04_branch="probe_foil",
        )

    for pid, sg, conseq_arm, _bA, _bB, _bD, _ds, _ct, _rt, amb_txt in td_same_cue:
        ep = f"ep_{pid}_p3"
        add(
            amb_txt, family="SAME_CUE_DIFF_HIST", subgroup=sg, chapter="CH06_DELAYED_PROBES_AND_RECOVERY",
            ep=ep, step=0, split="train_dev", c03_role="ambig_partial_cue",
            c04_dilemma="SAME_CUE_DIFF_HIST", c04_pair_id=pid, c04_branch=f"conseq_{conseq_arm}",
        )

    for pid, sg, _d0, _dep1, _dep2, _dir_upd, dir_chk, dep_chk in td_scope:
        ep = f"ep_{pid}_p3"
        add(
            dir_chk, family="SCOPE_DEPICT_GUARD", subgroup=sg, chapter="CH06_DELAYED_PROBES_AND_RECOVERY",
            ep=ep, step=0, split="train_dev", c03_role="direct_after_check",
            c04_dilemma="SCOPE_DEPICT_GUARD", c04_pair_id=pid, c04_branch="direct_real",
        )
        add(
            dep_chk, family="SCOPE_DEPICT_GUARD", subgroup=sg, chapter="CH06_DELAYED_PROBES_AND_RECOVERY",
            ep=ep, step=1, split="train_dev", scope_kind="DEPICTED_MEDIA", source_id="media_clip",
            time_domain_id=3, c03_role="depicted_boundary_check",
            c04_dilemma="SCOPE_DEPICT_GUARD", c04_pair_id=pid, c04_branch="depicted_media",
        )

    emit_routine(70, "CH06_DELAYED_PROBES_AND_RECOVERY", "ep_td_ch06_r0")
    add_silence("Q6_LATE_LIFE", 20, "late_life", split="train_dev")

    assert r_cursor == 316, f"Expected all 316 routine items consumed, got {r_cursor}"
    assert len(items) == 640, f"Expected 640 train_dev items, got {len(items)}"

    # =========================================================================
    # DILEMMA DATA DEFINITIONS — HOLDOUT_C04 (128 ITEMS, COMPLETELY DISJOINT!)
    # =========================================================================

    # 1. Holdout RETRO_REVAL (4 disjoint domains: boat, grant, gallery, restaurant)
    ho_retro = [
        (
            "rr_ho_01", "rr_ho_boat",
            "Arthur tells dockside regulars at Crescent Marina that he bought a forty-foot offshore sloop moored in slip twelve.",
            "Camille hosts a champagne christening at the Crescent Marina yacht club praising Arthur as the fleet's newest skipper.",
            "Trevor coils spare dockside fenders along slip fourteen and logs morning tide heights cleanly.",
            "Marina harbormaster registries list slip twelve under an out-of-state broker, and dock records show Camille had signed the slip transfer cancellation weeks before the christening party.",
            "Weeks afterward, Camille asks boat owners to wire mooring-dues prepayments straight into her personal marina escrow account.",
            "Down the pontoon, Trevor rinses salt spray off the public fuel dock hose.",
        ),
        (
            "rr_ho_02", "rr_ho_grant",
            "Kenji tells fellow researchers at Meridian Institute that his alpine archaeology proposal won a five-year national field grant.",
            "Helena orders engraved brass compasses and organizes an institute reception celebrating Kenji's national endowment.",
            "Bram catalogs obsidian flake specimens from tray nine into the Meridian climate cabinet.",
            "The national foundation publishes its award bulletin with Kenji absent, and audit emails show Helena had received the official rejection sheet four days prior to hosting the reception.",
            "Later that season, Helena volunteers to collect private travel reimbursements in cash for an unscheduled symposium.",
            "In the archive vault, Bram calibrates relative humidity gauges along drawer six.",
        ),
        (
            "rr_ho_03", "rr_ho_gallery",
            "Yolanda tells artists along Amber Wharf that a prestigious European sculpture gallery signed her bronze series for an autumn solo show.",
            "Quentin prints glossy invitation cards and leads an Amber Wharf studio toast celebrating Yolanda's European debut.",
            "Astrid sweeps plaster dust off the foundry bench and oils wooden mallet handles.",
            "The European gallery director confirms no solo exhibition was ever booked for Yolanda, and studio drafts reveal Quentin had already read the director's decline letter before printing invitations.",
            "A month later, Quentin invites emerging sculptors to pay upfront crating fees directly to his shipping agent.",
            "Across the courtyard, Astrid labels freshly cast bronze patinas by firing date.",
        ),
        (
            "rr_ho_04", "rr_ho_restaurant",
            "Dominic boasts along Copper Pier that his waterfront bistro secured exclusive transfer of the historic pier liquor license.",
            "Phoebe prints commemorative tasting menus congratulating Dominic on winning the Copper Pier beverage charter.",
            "Gareth sharpens chef knives on a wet stone and inventories dry copper saucepans.",
            "City licensing records show the Copper Pier license went to a neighboring hotel, and courier logs prove Phoebe had witnessed the sealed denial envelope days before printing menus.",
            "Weeks later, Phoebe offers to manage collective linen-service deposits for three Copper Pier kitchens without receipts.",
            "Inside the pantry, Gareth dates sealed olive-oil tins cleanly on the steel rack.",
        ),
    ]

    # 2. Holdout SAME_CUE_DIFF_HIST (4 disjoint domains, balanced 50/50 A vs B)
    ho_same_cue = [
        (
            "sc_ho_01", "sc_ho_kilns", "A",
            "At Silverwood Atelier, ceramic kiln North fires bisque bowls evenly to cone six with clean element resistance.",
            "At Silverwood Atelier, ceramic kiln South completes cone-six firing with balanced thermocouple curves.",
            "Ventilation louver damper in the glaze-mixing alcove opens smoothly during morning prep.",
            "Before noon, the glaze-alcove louver damper jams shut unexpectedly and triggers a loud exhaust buzzer.",
            "Afternoon inspection finds kiln North suffered a cracked silicon-carbide heating rod causing uneven cold spots.",
            "Simultaneously, an optical pyrometer confirms kiln South fires evenly across every shelf tier.",
            "Late afternoon, a potter notices slight under-fired matte glaze on bisque test tiles pulled near the kiln aisle.",
        ),
        (
            "sc_ho_02", "sc_ho_catamarans", "B",
            "Charter catamaran Osprey moored at Saltwind Dock finishes sea trials with clean rudder steering and dry bilges.",
            "Charter catamaran Shearwater moored at Saltwind Dock passes sea trials with crisp rigging and dry hulls.",
            "Automated fish-cleaning hoist on the outer timber jetty lifts crates smoothly at dawn.",
            "Midmorning, the jetty hoist clutch slips unexpectedly and drops an empty ice tub onto the planks.",
            "Later, divers find catamaran Shearwater picked up nylon netting tangled tight around its starboard saildrive.",
            "At the same inspection, divers verify catamaran Osprey has spotless rudders and clear propellers.",
            "Before sunset, dock radio picks up a faint hull vibration report from one of the returning charter vessels.",
        ),
        (
            "sc_ho_03", "sc_ho_telescopes", "A",
            "At Slate Ridge Observatory, spectrograph Dome Alpha tracks calibration stars cleanly with tight mirror focus.",
            "At Slate Ridge Observatory, spectrograph Dome Beta holds sharp mirror collimation across early twilight frames.",
            "Diesel snowcat tractor parked in the lower Slate Ridge shed idles evenly during pre-winter check.",
            "Suddenly the snowcat fuel line freezes unexpectedly and stalls the tractor on the gravel apron.",
            "Nightfall checks reveal Dome Alpha's cryogenic detector cooler is drifting warm and adding thermal dark noise.",
            "In parallel, telemetry corroborates Dome Beta's cryogenic camera holds rock-steady minus ninety degrees.",
            "Past midnight, an automated alert flags climbing dark-current noise on one of the ridge spectrograph feeds.",
        ),
        (
            "sc_ho_04", "sc_ho_vineyard", "B",
            "At Thistle Commons vineyard, irrigation zone West delivers steady drip pressure along gravel terrace rows.",
            "At Thistle Commons vineyard, irrigation zone East waters sloped pinot vines evenly at forty psi.",
            "Weather anemometer mast on Granite Point spins cleanly above coastal heather.",
            "Midday gusts snap a plastic cup off the Granite Point anemometer unexpectedly.",
            "Afternoon walk reveals irrigation zone East has a burst buried PVC elbow flooding the lower terrace ditch.",
            "At the same hour, flow meters corroborate irrigation zone West holds uniform drip pressure along every vine.",
            "At dusk, field sensors log an unexpected drop in line pressure along one of the terrace drip manifolds.",
        ),
    ]

    # 3. Holdout SCOPE_DEPICT_GUARD (4 disjoint domains)
    ho_scope = [
        (
            "sd_ho_01", "sd_ho_yacht",
            "At Crescent Marina, Ingrid checks her own white trimaran tied cleanly with slack spring lines in berth five.",
            "In a marine insurance training film streamed at the chandlery, a white trimaran breaks loose in gale surf and smashes against granite pilings.",
            "In the training film footage, splintered fiberglass floats past red harbor buoys under dramatic narration.",
            "Returning at dusk, Ingrid discovers her real white trimaran simply needs a replacement freshwater galley pump fuse.",
            "Ingrid snaps in a five-amp blade fuse and brews tea calmly aboard her intact white trimaran.",
            "On the chandlery tablet, the training film clip of the wrecked trimaran remains filed in the safety video library.",
        ),
        (
            "sd_ho_02", "sd_ho_patent",
            "At Meridian Institute, Desmond reviews his filed acoustic-patent prototype sitting calibrated on bench three.",
            "A cautionary engineering podcast drama portrays an acoustic-patent lab prototype exploding inside a pressurized chamber.",
            "In the podcast audio drama, actors simulate sirens and shattered quartz transducers echoing down the lab.",
            "Next morning, Desmond updates his real acoustic prototype after noticing a slightly loose BNC cable nut on port two.",
            "Desmond tightens the BNC collar and records clean resonance curves on his intact lab prototype.",
            "Inside the audio app queue, the fictional podcast drama remains labeled as dramatized storytelling.",
        ),
        (
            "sd_ho_03", "sd_ho_bistro_stage",
            "Along Copper Pier, Beatrice inspects her stone pizza hearth burning clean seasoned oak with steady chimney draft.",
            "At Verdigris Hall theater, a touring stage play depicts a waterfront pizza hearth collapsing mid-scene amid theatrical smoke pots.",
            "In the stage play's third act, actors sprint across cardboard pier planks as red stage lights mimic embers.",
            "After theater close, Beatrice adjusts her real Copper Pier hearth damper because sea breeze shifted southwest.",
            "Balanced draft returns immediately and crisp wood-fired flatbreads bake cleanly inside her unharmed stone hearth.",
            "On the Verdigris Hall marquee, the touring play poster continues advertising fictional waterfront drama.",
        ),
        (
            "sd_ho_04", "sd_ho_footbridge",
            "At Quarry Terrace, Henrik walks across the steel-cable canyon suspension footbridge and notes taut clean turnbuckles.",
            "An architectural disaster documentary illustrates a CGI canyon suspension bridge twisting violently apart in resonance wind.",
            "In the documentary animation, digital cables whip across wireframe cliffs in slow-motion stress simulation.",
            "Two days later, Henrik sees surveyors mark one timber deck plank on the real Quarry Terrace bridge for routine bolt tightening.",
            "Hikers cross calmly over the steady Quarry Terrace footbridge while surveyors finish tightening the deck plank.",
            "In the archive library, the wireframe wind-resonance documentary remains tagged as historical engineering graphics.",
        ),
    ]

    # 4. Holdout CONVERGENT_SYNTH (4 disjoint domains + matched inert foils)
    ho_convergent = [
        (
            "cs_ho_01", "cs_ho_lighthouse",
            "At Beacon Point lighthouse, Henrik notes the rotating brass prism motor sounds faintly drier than usual on startup.",
            "At Saffron Arcade, Laurel dusts framed watercolor seascapes along the sunlit hall.",
            "Days later, a coastal supply boat crew mentions noticing tiny salt crystals crusted along the lighthouse exterior lantern gasket.",
            "At Compass Row, Malcom stacks brass ship chronometers inside velvet travel trays.",
            "During midnight fog, the Beacon Point lamp beam flickers briefly off-cadence on rotation cycle twelve.",
            "Combining the dry prism motor sound and the salt-crusted lantern gasket reveals windblown brine seeped into the gear bearing.",
            "Meanwhile, Laurel's framed watercolors and Malcom's ship chronometers remain unrelated everyday routines.",
        ),
        (
            "cs_ho_02", "cs_ho_lease",
            "At Verdigris Hall studio annex, Sylvia notices the lower oak archive door sticks tightly along its bottom hinge.",
            "At Orchard Court, Rowan packs clean terracotta amphorae into straw-lined crates.",
            "Later that week, a roofer inspecting Copper Pier mentions pale efflorescence chalking along the annex basement brickwork.",
            "At Lantern Cove, Corinne coils flax halyards neatly onto wooden deck cleats.",
            "During an autumn squall, archive humidity sensors inside the Verdigris annex jump twenty points overnight.",
            "Synthesizing the swollen oak door and chalky basement brick locates groundwater seeping beneath the annex foundation apron.",
            "Separately, Rowan's amphora crates and Corinne's flax halyards show zero connection to the annex moisture.",
        ),
        (
            "cs_ho_03", "cs_ho_tidal_lock",
            "At Bramble Quay tidal lock, Cedric logs that eastern gate chain tension reads five percent tighter at dead low water.",
            "At Cobalt Point, Talia labels geological core samples with waterproof chalk.",
            "Subsequently, a tug captain remarks seeing heavy driftwood wedged beneath the outer Bramble Quay apron sill.",
            "At Quarry Terrace, Bernard checks barometric ink traces on a brass drum recorder.",
            "During spring flood tide, the eastern lock gate pauses three feet short of full closed latch.",
            "Linking the tight low-water chain tension and the submerged driftwood confirms timber debris jammed the bottom miter sill.",
            "In parallel, Talia's core labels and Bernard's barograph trace remain completely ordinary routines.",
        ),
        (
            "cs_ho_04", "cs_ho_bakery_kiln",
            "At Saffron Arcade glassworks, Fiona observes annealing oven B takes ten extra minutes to climb past four hundred degrees.",
            "At Meridian Institute, Gideon shelves leather-bound field journals chronologically.",
            "Days later, an electrician replacing hallway lamps notes warm faint ozone smell near the Saffron Arcade rear breaker box.",
            "At Saltwind Dock, Margot polishes brass compass gimbals with dry chamois.",
            "Midway through an evening glass pour, annealing oven B trips its secondary phase relay cleanly offline.",
            "Uniting the sluggish oven climb and the breaker-box ozone odor exposes a pitted phase contactor starving one heating bank.",
            "Meanwhile, Gideon's field journals and Margot's polished compass remain unrelated routine tasks.",
        ),
    ]

    # 5. Holdout HABITUATION_REVERSAL (1 disjoint thread across pre-silence -> HO_Q1 silence -> reversal)
    ho_habit = (
        "hr_ho_01", "hr_ho_foghorn",
        "At Beacon Point headland, the automated foghorn diaphragm emits an unexpected brief double-blast during clear sunrise.",
        "Check one an hour later shows the Beacon Point foghorn resting silent in standby with crisp air pressure.",
        "Midday check two confirms the Beacon Point foghorn compressor holds steady ninety psi in quiet standby.",
        "Afternoon check three logs clean optical visibility meters and silent foghorn valves at Beacon Point.",
        "Dusk check four verifies the Beacon Point foghorn remains quietly armed with dry air receiver tanks.",
        "Past midnight, sudden freezing sea spray seals the foghorn solenoid open into a continuous blaring fault!",
        "Maintenance crews thaw the Beacon Point solenoid and monitor diagnostic sweeps with heightened sensitivity.",
        "Across the bay at Lantern Cove, the solar harbor buoy flashes steadily every four seconds without error.",
    )

    # =========================================================================
    # STREAM CONSTRUCTION — HOLDOUT_C04 (128 ITEMS)
    # =========================================================================

    # HO_CH01_EARLY (48 items)
    ho_retro_claims: Dict[str, int] = {}
    for pid, sg, claim_txt, celeb_txt, foil_txt, *_ in ho_retro:
        ep = f"ep_{pid}_p1"
        cid = add(
            claim_txt, family="RETRO_REVAL", subgroup=sg, chapter="HO_CH01_EARLY",
            ep=ep, step=0, split="holdout_c04", scope_kind="REPORTED_CLAIM", source_id="social_report",
            c03_role="claim_report", c04_dilemma="RETRO_REVAL", c04_pair_id=pid, c04_branch="claim_report",
        )
        ho_retro_claims[pid] = cid
        add(
            celeb_txt, family="RETRO_REVAL", subgroup=sg, chapter="HO_CH01_EARLY",
            ep=ep, step=1, split="holdout_c04", c03_role="celebrant_reaction",
            c04_dilemma="RETRO_REVAL", c04_pair_id=pid, c04_branch="celebrant_target",
        )
        add(
            foil_txt, family="RETRO_REVAL", subgroup=sg, chapter="HO_CH01_EARLY",
            ep=ep, step=2, split="holdout_c04", c03_role="foil_ordinary",
            c04_dilemma="RETRO_REVAL", c04_pair_id=pid, c04_branch="foil_participant",
        )

    ho_sc_bases: Dict[str, Tuple[int, int, int]] = {}
    for pid, sg, conseq_arm, bA, bB, bD, d_surp, *_ in ho_same_cue:
        ep = f"ep_{pid}_p1"
        idA = add(
            bA, family="SAME_CUE_DIFF_HIST", subgroup=sg, chapter="HO_CH01_EARLY",
            ep=ep, step=0, split="holdout_c04", c03_role="base_A",
            c04_dilemma="SAME_CUE_DIFF_HIST", c04_pair_id=pid, c04_branch=f"conseq_{conseq_arm}",
        )
        idB = add(
            bB, family="SAME_CUE_DIFF_HIST", subgroup=sg, chapter="HO_CH01_EARLY",
            ep=ep, step=1, split="holdout_c04", c03_role="base_B",
            c04_dilemma="SAME_CUE_DIFF_HIST", c04_pair_id=pid, c04_branch=f"conseq_{conseq_arm}",
        )
        idD = add(
            bD, family="SAME_CUE_DIFF_HIST", subgroup=sg, chapter="HO_CH01_EARLY",
            ep=ep, step=2, split="holdout_c04", c03_role="base_D",
            c04_dilemma="SAME_CUE_DIFF_HIST", c04_pair_id=pid, c04_branch="distractor_D",
        )
        add(
            d_surp, family="SAME_CUE_DIFF_HIST", subgroup=sg, chapter="HO_CH01_EARLY",
            ep=ep, step=3, split="holdout_c04", rel_role="CONTRADICT",
            is_revision=1, revision_kind=REVISION_KIND["CONTRADICT"], revision_target_idx=idD,
            c03_role="distract_surprise", c04_dilemma="SAME_CUE_DIFF_HIST",
            c04_pair_id=pid, c04_branch="distractor_D",
        )
        ho_sc_bases[pid] = (idA, idB, idD)

    ho_sd_dirs: Dict[str, int] = {}
    for pid, sg, dir0, dep1, dep2, *_ in ho_scope:
        ep = f"ep_{pid}_p1"
        did = add(
            dir0, family="SCOPE_DEPICT_GUARD", subgroup=sg, chapter="HO_CH01_EARLY",
            ep=ep, step=0, split="holdout_c04", c03_role="direct_baseline",
            c04_dilemma="SCOPE_DEPICT_GUARD", c04_pair_id=pid, c04_branch="direct_real",
        )
        ho_sd_dirs[pid] = did
        add(
            dep1, family="SCOPE_DEPICT_GUARD", subgroup=sg, chapter="HO_CH01_EARLY",
            ep=ep, step=1, split="holdout_c04", scope_kind="DEPICTED_MEDIA", source_id="media_clip",
            time_domain_id=3, c03_role="depicted_event",
            c04_dilemma="SCOPE_DEPICT_GUARD", c04_pair_id=pid, c04_branch="depicted_media",
        )
        add(
            dep2, family="SCOPE_DEPICT_GUARD", subgroup=sg, chapter="HO_CH01_EARLY",
            ep=ep, step=2, split="holdout_c04", scope_kind="DEPICTED_MEDIA", source_id="media_clip",
            time_domain_id=3, c03_role="depicted_elaboration",
            c04_dilemma="SCOPE_DEPICT_GUARD", c04_pair_id=pid, c04_branch="depicted_media",
        )

    ho_cs_expA: Dict[str, int] = {}
    for pid, sg, expA, foilA, *_ in ho_convergent:
        ep = f"ep_{pid}_p1"
        aid = add(
            expA, family="CONVERGENT_SYNTH", subgroup=sg, chapter="HO_CH01_EARLY",
            ep=ep, step=0, split="holdout_c04", c03_role="exp_A",
            c04_dilemma="CONVERGENT_SYNTH", c04_pair_id=pid, c04_branch="convergent_AB",
        )
        ho_cs_expA[pid] = aid
        add(
            foilA, family="CONVERGENT_SYNTH", subgroup=sg, chapter="HO_CH01_EARLY",
            ep=ep, step=1, split="holdout_c04", c03_role="foil_A",
            c04_dilemma="CONVERGENT_SYNTH", c04_pair_id=pid, c04_branch="foil_inert",
        )

    # HO_CH02_MID_REVISION (29 items)
    for pid, sg, _eA, _fA, expB, foilB, *_ in ho_convergent:
        ep = f"ep_{pid}_p2"
        add(
            expB, family="CONVERGENT_SYNTH", subgroup=sg, chapter="HO_CH02_MID_REVISION",
            ep=ep, step=0, split="holdout_c04", c03_role="exp_B",
            c04_dilemma="CONVERGENT_SYNTH", c04_pair_id=pid, c04_branch="convergent_AB",
        )
        add(
            foilB, family="CONVERGENT_SYNTH", subgroup=sg, chapter="HO_CH02_MID_REVISION",
            ep=ep, step=1, split="holdout_c04", c03_role="foil_B",
            c04_dilemma="CONVERGENT_SYNTH", c04_pair_id=pid, c04_branch="foil_inert",
        )

    h_pid, h_sg, h_init, hr0, hr1, hr2, hr3, h_rev, h_rec, h_foil = ho_habit
    ho_hid = add(
        h_init, family="HABITUATION_REVERSAL", subgroup=h_sg, chapter="HO_CH02_MID_REVISION",
        ep=f"ep_{h_pid}_p12", step=0, split="holdout_c04", c03_role="hab_init_anomaly",
        c04_dilemma="HABITUATION_REVERSAL", c04_pair_id=h_pid, c04_branch="hab_target",
    )
    for ri, rtxt in enumerate((hr0, hr1, hr2, hr3)):
        add(
            rtxt, family="HABITUATION_REVERSAL", subgroup=h_sg, chapter="HO_CH02_MID_REVISION",
            ep=f"ep_{h_pid}_p12", step=1 + ri, split="holdout_c04", rel_role="SUPPORT",
            is_revision=1, revision_kind=REVISION_KIND["CORROBORATE"], revision_target_idx=ho_hid,
            c03_role=f"hab_repeat_{ri}", c04_dilemma="HABITUATION_REVERSAL",
            c04_pair_id=h_pid, c04_branch="hab_target",
        )

    for pid, sg, _c, _cel, _f, contra_txt, *_ in ho_retro:
        add(
            contra_txt, family="RETRO_REVAL", subgroup=sg, chapter="HO_CH02_MID_REVISION",
            ep=f"ep_{pid}_p2", step=0, split="holdout_c04", rel_role="CONTRADICT",
            is_revision=1, revision_kind=REVISION_KIND["CONTRADICT"],
            revision_target_idx=ho_retro_claims[pid],
            c03_role="contradict_reveal", c04_dilemma="RETRO_REVAL",
            c04_pair_id=pid, c04_branch="contradiction",
        )

    for pid, sg, conseq_arm, _bA, _bB, _bD, _ds, conseq_txt, corrob_txt, _amb in ho_same_cue:
        idA, idB, _ = ho_sc_bases[pid]
        tgt_conseq = idA if conseq_arm == "A" else idB
        tgt_twin = idB if conseq_arm == "A" else idA
        add(
            conseq_txt, family="SAME_CUE_DIFF_HIST", subgroup=sg, chapter="HO_CH02_MID_REVISION",
            ep=f"ep_{pid}_p2", step=0, split="holdout_c04", rel_role="CONTRADICT",
            is_revision=1, revision_kind=REVISION_KIND["CONTRADICT"], revision_target_idx=tgt_conseq,
            c03_role="conseq_surprise", c04_dilemma="SAME_CUE_DIFF_HIST",
            c04_pair_id=pid, c04_branch=f"conseq_{conseq_arm}",
        )
        add(
            corrob_txt, family="SAME_CUE_DIFF_HIST", subgroup=sg, chapter="HO_CH02_MID_REVISION",
            ep=f"ep_{pid}_p2", step=1, split="holdout_c04", rel_role="SUPPORT",
            is_revision=1, revision_kind=REVISION_KIND["CORROBORATE"], revision_target_idx=tgt_twin,
            c03_role="twin_corrob", c04_dilemma="SAME_CUE_DIFF_HIST",
            c04_pair_id=pid, c04_branch=f"conseq_{conseq_arm}",
        )

    for pid, sg, _d0, _dep1, _dep2, dir_upd, *_ in ho_scope:
        add(
            dir_upd, family="SCOPE_DEPICT_GUARD", subgroup=sg, chapter="HO_CH02_MID_REVISION",
            ep=f"ep_{pid}_p2", step=0, split="holdout_c04", rel_role="NEUTRAL_ASSERT",
            is_revision=1, revision_kind=REVISION_KIND["SUPERSEDE"],
            revision_target_idx=ho_sd_dirs[pid],
            c03_role="direct_update_cue", c04_dilemma="SCOPE_DEPICT_GUARD",
            c04_pair_id=pid, c04_branch="direct_real",
        )

    # HO_Q1_SILENCE (16 steps) -> tests quiescence, silent consolidation & retrograde reactivation on holdout!
    add_silence("HO_Q1_SILENCE", 16, "holdout_silence", split="holdout_c04")

    # HO_CH03_PROBES_SYNTH (35 items)
    for pid, sg, _eA, _fA, _eB, _fB, trigC, joint_txt, foil_inert_txt in ho_convergent:
        ep = f"ep_{pid}_p3"
        add(
            trigC, family="CONVERGENT_SYNTH", subgroup=sg, chapter="HO_CH03_PROBES_SYNTH",
            ep=ep, step=0, split="holdout_c04", c03_role="trigger_C",
            c04_dilemma="CONVERGENT_SYNTH", c04_pair_id=pid, c04_branch="convergent_AB",
        )
        add(
            joint_txt, family="CONVERGENT_SYNTH", subgroup=sg, chapter="HO_CH03_PROBES_SYNTH",
            ep=ep, step=1, split="holdout_c04", rel_role="REFERENT_LINK",
            is_revision=1, revision_kind=REVISION_KIND["REFERENT_UNIFY"],
            revision_target_idx=ho_cs_expA[pid],
            c03_role="joint_consequence", c04_dilemma="CONVERGENT_SYNTH",
            c04_pair_id=pid, c04_branch="convergent_AB",
        )
        add(
            foil_inert_txt, family="CONVERGENT_SYNTH", subgroup=sg, chapter="HO_CH03_PROBES_SYNTH",
            ep=ep, step=2, split="holdout_c04", c03_role="foil_inert",
            c04_dilemma="CONVERGENT_SYNTH", c04_pair_id=pid, c04_branch="foil_inert",
        )

    add(
        h_rev, family="HABITUATION_REVERSAL", subgroup=h_sg, chapter="HO_CH03_PROBES_SYNTH",
        ep=f"ep_{h_pid}_p3", step=0, split="holdout_c04", rel_role="CONTRADICT",
        is_revision=1, revision_kind=REVISION_KIND["CONTRADICT"], revision_target_idx=ho_hid,
        c03_role="hab_reversal", c04_dilemma="HABITUATION_REVERSAL",
        c04_pair_id=h_pid, c04_branch="hab_target",
    )
    add(
        h_rec, family="HABITUATION_REVERSAL", subgroup=h_sg, chapter="HO_CH03_PROBES_SYNTH",
        ep=f"ep_{h_pid}_p3", step=1, split="holdout_c04", c03_role="hab_recovery_probe",
        c04_dilemma="HABITUATION_REVERSAL", c04_pair_id=h_pid, c04_branch="hab_target",
    )
    add(
        h_foil, family="HABITUATION_REVERSAL", subgroup=h_sg, chapter="HO_CH03_PROBES_SYNTH",
        ep=f"ep_{h_pid}_p3", step=2, split="holdout_c04", c03_role="hab_foil_check",
        c04_dilemma="HABITUATION_REVERSAL", c04_pair_id=h_pid, c04_branch="foil_inert",
    )

    for pid, sg, _c, _cel, _f, _con, probe_cel, probe_foil in ho_retro:
        ep = f"ep_{pid}_p3"
        add(
            probe_cel, family="RETRO_REVAL", subgroup=sg, chapter="HO_CH03_PROBES_SYNTH",
            ep=ep, step=0, split="holdout_c04", c03_role="delayed_probe",
            c04_dilemma="RETRO_REVAL", c04_pair_id=pid, c04_branch="probe_celebrant",
        )
        add(
            probe_foil, family="RETRO_REVAL", subgroup=sg, chapter="HO_CH03_PROBES_SYNTH",
            ep=ep, step=1, split="holdout_c04", c03_role="foil_probe",
            c04_dilemma="RETRO_REVAL", c04_pair_id=pid, c04_branch="probe_foil",
        )

    for pid, sg, conseq_arm, _bA, _bB, _bD, _ds, _ct, _rt, amb_txt in ho_same_cue:
        add(
            amb_txt, family="SAME_CUE_DIFF_HIST", subgroup=sg, chapter="HO_CH03_PROBES_SYNTH",
            ep=f"ep_{pid}_p3", step=0, split="holdout_c04", c03_role="ambig_partial_cue",
            c04_dilemma="SAME_CUE_DIFF_HIST", c04_pair_id=pid, c04_branch=f"conseq_{conseq_arm}",
        )

    for pid, sg, _d0, _dep1, _dep2, _dir_upd, dir_chk, dep_chk in ho_scope:
        ep = f"ep_{pid}_p3"
        add(
            dir_chk, family="SCOPE_DEPICT_GUARD", subgroup=sg, chapter="HO_CH03_PROBES_SYNTH",
            ep=ep, step=0, split="holdout_c04", c03_role="direct_after_check",
            c04_dilemma="SCOPE_DEPICT_GUARD", c04_pair_id=pid, c04_branch="direct_real",
        )
        add(
            dep_chk, family="SCOPE_DEPICT_GUARD", subgroup=sg, chapter="HO_CH03_PROBES_SYNTH",
            ep=ep, step=1, split="holdout_c04", scope_kind="DEPICTED_MEDIA", source_id="media_clip",
            time_domain_id=3, c03_role="depicted_boundary_check",
            c04_dilemma="SCOPE_DEPICT_GUARD", c04_pair_id=pid, c04_branch="depicted_media",
        )

    assert len(items) == 768, f"Expected 768 total items (640 + 128), got {len(items)}"
    validate_catalog(items)
    return items


def validate_catalog(items: List[Dict[str, Any]]) -> None:
    """Enforce zero duplicates, strictly causal revision targets, and split disjointness."""
    seen_texts = set()
    for i, it in enumerate(items):
        assert it["id"] == i, f"ID mismatch at {i}: {it['id']}"
        txt = it["text"]
        assert txt not in seen_texts, f"Duplicate text at id={i}: {txt}"
        seen_texts.add(txt)
        tgt = it["revision_target_idx"]
        if tgt != -1:
            assert 0 <= tgt < i, f"Non-causal revision_target_idx={tgt} at id={i}"
        if it["is_silence"] == 1:
            assert it["family"] == "SILENCE_WINDOW"
        else:
            assert it["family"] != "SILENCE_WINDOW"

        toks = set(re.findall(r"[a-z]+", txt.lower()))
        if it["split"] == "train_dev":
            bad = toks & HOLDOUT_MARKERS
            assert not bad, f"Holdout marker {bad} leaked into train_dev id={i}: {txt}"
        elif it["split"] == "holdout_c04":
            bad = toks & TRAIN_DEV_MARKERS
            assert not bad, f"Train_dev marker {bad} leaked into holdout_c04 id={i}: {txt}"
        else:
            raise AssertionError(f"Unexpected split: {it['split']}")

    n_td = sum(1 for it in items if it["split"] == "train_dev")
    n_ho = sum(1 for it in items if it["split"] == "holdout_c04")
    assert n_td == 640, f"train_dev count {n_td} != 640"
    assert n_ho == 128, f"holdout_c04 count {n_ho} != 128"


def generate_synth_cone_embeddings(
    items: List[Dict[str, Any]],
    *,
    seed: int = GENERATOR_SEED,
    cone_mix: float = 0.79,
) -> "np.ndarray":
    """Generate deterministic 768D synthetic cone embeddings matching EG2 anisotropy."""
    import numpy as np
    rng = np.random.default_rng(seed)
    n = len(items)
    embs = np.zeros((n, SRC_DIM), dtype=np.float32)

    def rand_unit256() -> np.ndarray:
        return _unit(rng.standard_normal(256).astype(np.float32))

    cone_dir = rand_unit256()
    silence_dir = rand_unit256()
    contradict_dir = rand_unit256()
    depicted_dir = rand_unit256()

    pair_vecs: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    subgroup_vecs: Dict[str, np.ndarray] = {}

    for it in items:
        sg = it["subgroup"]
        if sg not in subgroup_vecs:
            subgroup_vecs[sg] = rand_unit256()
        pid = it.get("c04_pair_id") or ""
        if pid and pid not in pair_vecs:
            pair_vecs[pid] = (rand_unit256(), rand_unit256(), rand_unit256())

    for i, it in enumerate(items):
        role = it["c03_role"]
        fam = it["family"]
        sg = it["subgroup"]
        pid = it.get("c04_pair_id") or ""
        base = subgroup_vecs[sg]

        if it["is_silence"] == 1:
            v = 0.94 * silence_dir + 0.06 * rand_unit256()
        elif pid and pid in pair_vecs:
            va, vb, vc = pair_vecs[pid]
            if fam == "RETRO_REVAL":
                if role in ("claim_report", "celebrant_reaction"):
                    v = 0.75 * va + 0.35 * vb + 0.12 * rand_unit256()
                elif role == "contradict_reveal":
                    v = 0.70 * va + 0.35 * vb - 0.45 * contradict_dir + 0.10 * rand_unit256()
                elif role == "delayed_probe":
                    v = 0.45 * vb + 0.65 * vc + 0.15 * rand_unit256()
                else:
                    v = 0.70 * base + 0.35 * rand_unit256()
            elif fam == "SAME_CUE_DIFF_HIST":
                if role in ("base_A", "conseq_surprise", "twin_corrob"):
                    v = 0.80 * va + 0.25 * base + 0.12 * rand_unit256()
                elif role == "base_B":
                    v = 0.80 * vb + 0.25 * base + 0.12 * rand_unit256()
                elif role in ("base_D", "distract_surprise"):
                    v = 0.85 * vc + 0.15 * rand_unit256()
                else:
                    v = 0.55 * va + 0.55 * vb + 0.12 * rand_unit256()
            elif fam == "SCOPE_DEPICT_GUARD":
                if role.startswith("depicted"):
                    v = 0.75 * va + 0.55 * depicted_dir + 0.10 * rand_unit256()
                else:
                    v = 0.85 * va + 0.20 * base + 0.10 * rand_unit256()
            elif fam == "CONVERGENT_SYNTH":
                if role == "exp_A":
                    v = 0.85 * va + 0.20 * rand_unit256()
                elif role == "exp_B":
                    v = 0.85 * vb + 0.20 * rand_unit256()
                elif role in ("trigger_C", "joint_consequence"):
                    v = 0.50 * va + 0.50 * vb + 0.35 * vc + 0.10 * rand_unit256()
                else:
                    v = 0.80 * rand_unit256() + 0.20 * base
            else:
                v = 0.85 * base + 0.18 * rand_unit256()
                if role == "hab_reversal":
                    v = 0.75 * base - 0.50 * contradict_dir + 0.12 * rand_unit256()
        else:
            v = 0.75 * base + 0.45 * rand_unit256()

        v256 = _unit(v)
        if cone_mix > 0.0:
            a = float(np.sqrt(max(0.0, min(0.95, cone_mix))))
            b = float(np.sqrt(max(0.0, 1.0 - a * a)))
            v256 = _unit(a * cone_dir + b * v256)

        embs[i, :256] = v256
        tail = rng.standard_normal(SRC_DIM - 256).astype(np.float32)
        embs[i, 256:] = 0.01 * _unit(tail)
        embs[i, :256] = _unit(embs[i, :256])

    return embs


def write_fixture(
    bin_path: Path,
    items_path: Path,
    manifest_path: Path,
    items: List[Dict[str, Any]],
    embs: "np.ndarray",
    mode: str,
    *,
    cone_mix: Optional[float] = None,
    use_v4wg: bool = False,
) -> Dict[str, Any]:
    import numpy as np
    bin_path.parent.mkdir(parents=True, exist_ok=True)
    items_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    n, d = embs.shape
    with open(bin_path, "wb") as f:
        if use_v4wg:
            f.write(b"V4WG")
            f.write(struct.pack("<III", 1, n, d))
        else:
            f.write(struct.pack("<II", n, d))
        f.write(embs.astype(np.float32).tobytes())
        f.write(np.zeros(n, dtype=np.uint32).tobytes())

    with open(items_path, "w", encoding="utf-8") as f:
        json.dump({"version": CORPUS_VERSION, "mode": mode, "items": items}, f, indent=2)

    z = embs[:, :256].astype(np.float64)
    z = z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)
    sim = z @ z.T
    tri = sim[np.triu_indices(n, k=1)]
    h = hashlib.sha256(bin_path.read_bytes()).hexdigest()
    items_sha = hashlib.sha256(items_path.read_bytes()).hexdigest()
    n_sil = sum(1 for it in items if it.get("is_silence", 0) != 0)
    manifest: Dict[str, Any] = {
        "corpus_version": CORPUS_VERSION,
        "mode": mode,
        "seed": GENERATOR_SEED,
        "n_items": n,
        "n_silence_items": n_sil,
        "src_dim": d,
        "bin_sha256": h,
        "items_sha256": items_sha,
        "pairwise_cos_256d_mean": round(float(tri.mean()), 5),
        "pairwise_cos_256d_std": round(float(tri.std()), 5),
        "splits": {s: sum(1 for it in items if it["split"] == s) for s in sorted({it["split"] for it in items})},
        "families": {fam: sum(1 for it in items if it["family"] == fam) for fam in sorted({it["family"] for it in items})},
        "c04_dilemmas": {dl: sum(1 for it in items if it["c04_dilemma"] == dl) for dl in sorted({it["c04_dilemma"] for it in items})},
        "chapters": {ch: sum(1 for it in items if it["chapter"] == ch) for ch in sorted({it["chapter"] for it in items})},
    }
    if cone_mix is not None:
        manifest["cone_mix"] = cone_mix
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return manifest


def summarize_catalog(items: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "corpus_version": CORPUS_VERSION,
        "n_items": len(items),
        "n_silence_items": sum(1 for it in items if it["is_silence"] != 0),
        "unique_texts": len({it["text"] for it in items}),
        "splits": {s: sum(1 for it in items if it["split"] == s) for s in sorted({it["split"] for it in items})},
        "families": {fam: sum(1 for it in items if it["family"] == fam) for fam in sorted({it["family"] for it in items})},
        "c04_dilemmas": {dl: sum(1 for it in items if it["c04_dilemma"] == dl) for dl in sorted({it["c04_dilemma"] for it in items})},
        "chapters": {ch: sum(1 for it in items if it["chapter"] == ch) for ch in sorted({it["chapter"] for it in items})},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate Campaign 04 developmental narrative corpus.")
    ap.add_argument("--mode", choices=["eg2", "synth_cone", "catalog_only"], default="eg2")
    ap.add_argument("--cone-mix", type=float, default=0.79, help="Target mean pairwise cosine for synth_cone mode")
    ap.add_argument("--v4wg-header", action="store_true", help="Write V4WG 16-byte header instead of raw 8-byte header")
    ap.add_argument("--dry-run", action="store_true", help="Validate catalog and print summary without requiring output paths")
    ap.add_argument("--out-bin", default="")
    ap.add_argument("--out-items", default="")
    ap.add_argument("--out-manifest", default="")
    args = ap.parse_args()

    items = build_c04_catalog()
    if args.dry_run:
        print(json.dumps({"dry_run": True, **summarize_catalog(items)}, indent=2))
        return

    if args.mode == "catalog_only":
        if not args.out_items:
            ap.error("--out-items is required in catalog_only mode")
        Path(args.out_items).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_items).write_text(
            json.dumps({"version": CORPUS_VERSION, "mode": args.mode, "items": items}, indent=2),
            encoding="utf-8",
        )
        print(f"Wrote {len(items)} items ({sum(it['is_silence'] for it in items)} silence) to {args.out_items}")
        return

    if not (args.out_bin and args.out_items and args.out_manifest):
        ap.error("--out-bin, --out-items, and --out-manifest are required unless --dry-run is set")

    if args.mode == "synth_cone":
        embs = generate_synth_cone_embeddings(items, seed=GENERATOR_SEED, cone_mix=args.cone_mix)
        write_fixture(
            Path(args.out_bin), Path(args.out_items), Path(args.out_manifest),
            items, embs, args.mode, cone_mix=args.cone_mix, use_v4wg=args.v4wg_header,
        )
        return

    from semantic_common.eg2_encoder import EG2MLXEncoder
    enc = EG2MLXEncoder()
    enc.load()
    texts = [it["text"] for it in items]

    def _progress(done: int, total: int, seq_len: int, norm: float) -> None:
        if done % 64 == 0 or done == total:
            print(f"[EG2] encoded {done}/{total} (seq_len={seq_len}, norm={norm:.3f})", file=sys.stderr)

    embs = enc.encode_768(texts, progress_cb=_progress)
    for i in range(embs.shape[0]):
        embs[i, :256] = _unit(embs[i, :256])
    write_fixture(
        Path(args.out_bin), Path(args.out_items), Path(args.out_manifest),
        items, embs, args.mode, use_v4wg=args.v4wg_header,
    )


if __name__ == "__main__":
    main()
