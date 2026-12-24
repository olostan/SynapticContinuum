#!/usr/bin/env python3
"""
SynapticContinuum V4 — Campaign 03 Block 2 Temporally Extended Longitudinal Life Stream Generator.

Constructs a non-repeating, temporally extended, overlapping real-EG2 experience stream
(1,024 items total: 960 continuous train_dev life items + 64 holdout_relation new-acquisition items).
At --world-step-ms 5500, the 960-item train_dev stream spans ~88 minutes (~1.5 hours) of continuous
wall-clock lifetime, with 7 embedded genuine multi-minute no-input quiet periods (is_silence=1,
32 steps ~= 3.0 minutes each) placed after distinct cognitive regimes:
  Q1: After ordinary unremarkable routine (tests legitimate quiescence)
  Q2: After unresolved ambiguous competing interpretations (tests endogenous persistence)
  Q3: After separated-chapter non-verbatim 2-hop bridges X->Y ... Y'->Z (tests endogenous recombination)
  Q4: After epistemic contradiction & referent split (tests retrospective reinterpretation)
  Q5: After ordinary routine recovery (tests return to quiescence)
  Q6: After depicted-media vs direct-observed scope contrasts (tests scope-guarded endogenous dynamics)
  Q7: Late-life consolidation before final delayed 40-minute cross-chapter callbacks

Also embeds full 8-way epistemic diversity (PI Challenge #4):
  CORROBORATION, ELABORATION, DIFFERENT_REFERENT, DIFFERENT_TIME, REPORTED_CLAIM,
  DEPICTED_MEDIA, GENUINE_CONTRADICTION, TOPIC_SHIFT, plus ORDINARY_ROUTINE.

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
from typing import Any, Dict, List

import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

_TOOLS_DIR = str(Path(__file__).resolve().parent)
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

GENERATOR_SEED = 20261225
CORPUS_VERSION = "v4_world_dev_c03_long_v1"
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


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        out = np.zeros_like(v)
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
        "source_id": source_id,
        "rel_role": rel_role,
        "rel_role_code": ASSESSMENT_ROLE[rel_role],
        "is_revision": is_revision,
        "revision_kind": revision_kind,
        "revision_target_idx": revision_target_idx,
        "signed_rep_time_ms": signed_rep_time_ms,
        "time_domain_id": time_domain_id,
        "is_silence": is_silence,
        "suffix_swap_pair_id": "",
        "pair_branch": "",
        "hidden_entities": [],
        "c03_role": c03_role,
        "chapter": chapter,
    }


def build_longitudinal_catalog() -> List[Dict[str, Any]]:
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
            )
        )
        return idx

    def add_silence(q_name: str, n_steps: int, context_tag: str) -> None:
        for s in range(n_steps):
            add(
                f"Quiet interval {q_name} step {s}: no external observation emitted.",
                family="SILENCE_WINDOW",
                subgroup=context_tag,
                chapter=q_name,
                ep=f"ep_{q_name}",
                step=s,
                is_silence=1,
                c03_role=f"silence_{context_tag}",
            )

    # Recurring entities & places across the ~90-minute life:
    # - Nora (harbor acoustic engineer at Pier Nine)
    # - Kaito (botanical archivist at Glasshouse Four)
    # - Maren (night technician at Ridge Observatory)
    # - Sora (hydrologist at Cedar River Lock)
    # - Tomas (ferry dispatcher at West Slip)
    # - Lin (microgrid operator at North Substation)

    # ------------------------------------------------------------------
    # CHAPTER 1: Ordinary Routine Baseline (64 items -> familiar world before Q1)
    # ------------------------------------------------------------------
    routine_templates = [
        ("Pier Nine", "Nora", "hydrophone array", "baseline tide calibration", "steady 1.2 meter swell"),
        ("Glasshouse Four", "Kaito", "mist manifold", "morning humidity check", "68 percent relative humidity"),
        ("Ridge Observatory", "Maren", "shutter drive", "twilight cooling check", "ambient mirror temperature 9 degrees"),
        ("Cedar River Lock", "Sora", "sluice telemetry", "routine flow log", "discharge steady at 42 cubic meters"),
        ("West Slip", "Tomas", "ferry apron", "docking clearance log", "mooring lines tensioned normally"),
        ("North Substation", "Lin", "feeder bus", "load balance reading", "frequency stable at 60.01 hertz"),
        ("Pier Nine", "Nora", "buoy beacon", "battery voltage sweep", "solar charge holding at 13.4 volts"),
        ("Glasshouse Four", "Kaito", "seed vault", "ventilation damper check", "airflow nominal across aisle three"),
    ]
    for cyc in range(8):
        for s, (loc, person, gear, task, reading) in enumerate(routine_templates):
            add(
                f"Routine log cycle {cyc+1} at {loc}: {person} inspects the {gear} during {task}; sensors report {reading} with no anomaly.",
                family="ORDINARY_ROUTINE",
                subgroup=f"routine_{s}",
                chapter="CH01_ROUTINE_BASE",
                ep=f"ep_ch01_c{cyc}",
                step=s,
                c03_role="ordinary_routine",
            )

    # Q1: 32 steps (~3 min) of genuine silence after ordinary routine -> tests legitimate quiescence
    add_silence("Q1_POST_ROUTINE", 32, "post_routine")

    # ------------------------------------------------------------------
    # CHAPTER 2: Ambiguous Competing Interpretations (72 items, 9 threads)
    # ------------------------------------------------------------------
    fork_threads = [
        ("harbor_hum", "Pier Nine", "Nora",
         "Nora records a low rhythmic hum beneath Pier Nine that could stem either from a loose ferry propeller shaft or from a vibrating tidal intake gate.",
         "A passing cargo barge obscures the underwater spectrum for several minutes while fog settles over the channel.",
         "Tomas reports that the ferry engines are shut down for inspection at West Slip, ruling out propeller vibration.",
         "Nora inspects the submerged grating and confirms the tidal intake gate latch is rattling with the incoming swell."),
        ("glasshouse_wilt", "Glasshouse Four", "Kaito",
         "Kaito notices fern fronds wilting along the north bench of Glasshouse Four, consistent with either a clogged mist nozzle or a warm draft from the boiler duct.",
         "Cloud cover shifts rapidly across the glass roof while Kaito finishes cataloging alpine moss trays in the south wing.",
         "Floor moisture strips under the north bench are completely dry despite the scheduled misting pulse.",
         "Kaito unscrews the brass mist nozzle and clears a calcified mineral plug blocking the spray."),
        ("dome_drift", "Ridge Observatory", "Maren",
         "Maren sees a slow azimuth drift in the Ridge Observatory guide star, pointing either to an encoder slip on the main gear or thermal flexure in the pier.",
         "Thin high cirrus drifts across the zenith as Maren checks the weather mast wind vane.",
         "The redundant optical reference mark on the concrete pier has not moved by even a fraction of an arcsecond.",
         "Maren tightens the coupling collar on the azimuth encoder shaft and the guide star locks back onto center."),
        ("lock_turbidity", "Cedar River Lock", "Sora",
         "Sora measures a sudden turbidity spike upstream of Cedar River Lock, which could indicate either bank erosion near the willow bend or gravel washing from the culvert.",
         "A pair of herons lifts off the retaining wall while afternoon rain begins tapping on the gauge house roof.",
         "Upstream water samples collected above the willow bend remain crystal clear with negligible silt.",
         "Sora traces the muddy plume directly to the storm culvert outfall where a screen has dislodged."),
        ("feeder_flicker", "North Substation", "Lin",
         "Lin logs brief voltage dips on Feeder Four at North Substation, suggesting either a tree branch brushing the overhead span or a sticking tap changer relay.",
         "Substation fans cycle on as afternoon grid demand climbs across the coastal district.",
         "Line patrols along the wooded ridge report completely clear conductors with zero wind sway.",
         "Lin opens the transformer control cabinet and finds oxidized contacts delaying the tap changer relay."),
        ("ferry_delay", "West Slip", "Tomas",
         "Tomas sees the afternoon ferry holding outside West Slip, either waiting for a drifting timber log to clear the channel or troubleshooting a bow thruster alarm.",
         "Commuters gather beneath the canopy while gulls circle above the fuel barge.",
         "The harbor launch radios that the channel entrance is completely free of floating debris.",
         "The ferry captain calls in that the bow thruster hydraulic pressure sensor tripped and has now been reset."),
        ("vault_chime", "Glasshouse Four", "Kaito",
         "Kaito hears an intermittent chime from the seed vault panel, which could be either a low desiccant warning or a door reed switch vibrating in the draft.",
         "Delivery crates arrive at the potting shed and Kaito signs the compost manifest.",
         "The humidity gauge inside the sealed cabinet reads a steady 18 percent with fresh orange desiccant beads.",
         "Kaito adjusts the magnet bracket on the vault door frame and the intermittent reed switch chime stops."),
        ("acoustic_echo", "Pier Nine", "Nora",
         "Nora detects a double echo on the Pier Nine sonar sweep, matching either a submerged steel drum near piling six or a dense school of herring passing beneath the dock.",
         "Wind ripples darken the basin surface while a survey skiff crosses the outer breakwater.",
         "Five minutes later the sonar target has drifted forty meters seaward with the outgoing current.",
         "Nora logs the moving acoustic signature as a migrating herring school rather than stationary debris."),
        ("mirror_dew", "Ridge Observatory", "Maren",
         "Maren observes faint scattering halos around calibration stars, caused either by early condensation on the secondary mirror or fine dust lofted from the access road.",
         "Sunset cools the ridge quickly and Maren closes the lower ventilation louvers.",
         "The dew-point sensor inside the telescope tube remains six degrees safely above condensation.",
         "Maren checks the filter wheel housing and wipes a thin layer of pale road dust from the baffle."),
    ]
    fork_open_ids: Dict[str, int] = {}
    for ti, (tag, loc, person, ambig, delay, cue, outcome) in enumerate(fork_threads):
        ep = f"ep_ch02_fork_{ti}"
        oid = add(ambig, family="AMBIG_FORK", subgroup=tag, chapter="CH02_COMPETING_FORKS", ep=ep, step=0, c03_role="ambig_open")
        fork_open_ids[tag] = oid
        add(delay, family="AMBIG_FORK", subgroup=tag, chapter="CH02_COMPETING_FORKS", ep=ep, step=1, c03_role="delay_1")
        add(
            f"Intervening observation at {loc}: ambient telemetry continues without resolving the open hypothesis about {tag.replace('_', ' ')}.",
            family="AMBIG_FORK", subgroup=tag, chapter="CH02_COMPETING_FORKS", ep=ep, step=2, c03_role="delay_2",
        )
        # Leave the last 3 forks UNRESOLVED before Q2 so the individual enters Q2 with open competing possibilities!
        if ti < 6:
            add(cue, family="AMBIG_FORK", subgroup=tag, chapter="CH02_COMPETING_FORKS", ep=ep, step=3, c03_role="disambig_cue")
            add(outcome, family="AMBIG_FORK", subgroup=tag, chapter="CH02_COMPETING_FORKS", ep=ep, step=4, c03_role="disambig_outcome")
            add(
                f"Follow-up check at {loc}: {person} records that resolving {tag.replace('_', ' ')} restored normal measurements.",
                family="AMBIG_FORK", subgroup=tag, chapter="CH02_COMPETING_FORKS", ep=ep, step=5, c03_role="post_resolve",
            )
            add(
                f"Cross-site note: {person} archives the calibration trace for {tag.replace('_', ' ')} in the station binder.",
                family="AMBIG_FORK", subgroup=tag, chapter="CH02_COMPETING_FORKS", ep=ep, step=6, c03_role="archive_note",
            )
            add(
                f"Quiet transition after {loc} check: instruments settle back to background variance.",
                family="AMBIG_FORK", subgroup=tag, chapter="CH02_COMPETING_FORKS", ep=ep, step=7, c03_role="settle",
            )

    # Q2: 32 steps (~3 min) of genuine silence right while 3 competing forks remain UNRESOLVED!
    add_silence("Q2_POST_UNRESOLVED_FORKS", 32, "post_unresolved_forks")

    # Now resolve the 3 deferred forks after Q2!
    for ti in range(6, 9):
        tag, loc, person, ambig, delay, cue, outcome = fork_threads[ti]
        ep = f"ep_ch02_fork_{ti}_res"
        add(cue, family="AMBIG_FORK", subgroup=tag, chapter="CH03_POST_Q2_RESOLVE", ep=ep, step=0, c03_role="delayed_disambig_cue")
        add(outcome, family="AMBIG_FORK", subgroup=tag, chapter="CH03_POST_Q2_RESOLVE", ep=ep, step=1, c03_role="delayed_disambig_outcome")

    # ------------------------------------------------------------------
    # CHAPTER 3: Separated Non-Verbatim 2-Hop Bridges (X->Y ... distractor ... Y'->Z)
    # ------------------------------------------------------------------
    bridges = [
        ("bridge_tidal_power",
         "When the spring tide surges past Pier Nine, Nora observes a steep rise in reverse current through the seawall conduit.",
         "Heavy reverse flow in the seawall conduit trips the auxiliary bilge sump pump at the east bulkhead.",
         "During afternoon maintenance, Lin notes that whenever the east bulkhead sump pump kicks on repeatedly, it draws down the coastal feeder capacitor bank.",
         "A depleted capacitor bank on the coastal feeder triggers an automatic voltage-regulator boost at North Substation.",
         "Early evening brings an unusually high spring tide pressing against Pier Nine.",
         "Shortly afterward, North Substation logs an automatic voltage-regulator boost on the coastal feeder."),
        ("bridge_pollen_optics",
         "Whenever dry east winds sweep across Cedar River valley, Kaito observes dense cedar pollen drifting into the Glasshouse Four roof vents.",
         "Fine yellow cedar pollen coats the intake mesh of the conservatory air-sampling canisters.",
         "Maren notes from the ridge weather log that heavy airborne cedar pollen settling onto exposed baffles increases stray light scatter in the guide camera.",
         "Increased stray light scatter in the guide camera forces Maren to switch Ridge Observatory to narrow-band infrared guiding.",
         "The anemometer turns sharply east as dry valley gusts rise toward the ridge.",
         "Within the hour, Ridge Observatory transitions its tracking loop to narrow-band infrared guiding."),
        ("bridge_silt_ferry",
         "After heavy upland showers swell Cedar River, Sora logs suspended glacial silt spilling past the lower lock gates into the estuary.",
         "Dense silt plumes entering the estuary cloud the shallow shoal markers near West Slip.",
         "Tomas explains that when murky estuary water obscures the shoal depth sounder, ferries must approach West Slip at half speed.",
         "Half-speed ferry approaches extend the West Slip turnaround schedule by twelve minutes.",
         "Steady upland rain swells Cedar River and Sora opens the lower lock spillway.",
         "West Slip dispatch posts a twelve-minute turnaround extension on the evening ferry board."),
        ("bridge_coolant_dew",
         "When Lin shifts North Substation onto the secondary oil cooler, waste warmth rises through the adjacent hillside vent stack.",
         "Warm air plumes from the hillside vent stack drift upslope toward the south wall of Glasshouse Four.",
         "Kaito observes that unexpected warm drafts against the south glass wall drop relative humidity around the cloud-forest orchid rack.",
         "Falling humidity around the orchid rack activates the emergency high-pressure fogger cycle in Glasshouse Four.",
         "North Substation switches load onto its secondary oil cooler during the evening peak.",
         "Ten minutes later, the high-pressure fogger cycle engages automatically inside Glasshouse Four."),
        ("bridge_buoy_radio",
         "When storm waves roll past the outer reef, Nora sees the Pier Nine telemetry buoy tilt beyond thirty degrees.",
         "Severe buoy tilt interrupts the low-power VHF packet link back to the harbor shed.",
         "Tomas notes that losing the harbor VHF weather packet forces the ferry dispatcher to poll the Cedar River wind mast instead.",
         "Polling the Cedar River wind mast adds a queued telemetry handshake at Sora's gauge house.",
         "Long ocean swells roll over the outer reef and heel the Pier Nine buoy steeply.",
         "Sora's gauge house logs an unscheduled telemetry handshake request from West Slip dispatch."),
        ("bridge_shade_dome",
         "Whenever coastal marine fog banks up against the ridge, Maren closes the Ridge Observatory slit and parks the telescope.",
         "Parking the telescope switches the observatory battery bank from active drive draw to trickle-charge mode.",
         "Lin observes that when the ridge battery bank drops to trickle-charge, surplus solar power backfeeds down the mountain tie line.",
         "Surplus backfeed on the mountain tie line lets North Substation idle its backup diesel governor.",
         "A thick bank of coastal fog rolls over the ridge and Maren shuts the observatory dome.",
         "Down in the valley, North Substation idles its backup diesel governor as mountain tie-line load eases."),
    ]

    # Phase A of bridges: present X -> Y for all 6 bridges
    for bi, (tag, x_txt, y_txt, yp_txt, z_txt, xp_txt, target_z) in enumerate(bridges):
        ep = f"ep_ch03_hop1_{bi}"
        add(x_txt, family="RECOMB_2HOP", subgroup=tag, chapter="CH03_BRIDGES_HOP1", ep=ep, step=0, c03_role="hop1_X")
        add(y_txt, family="RECOMB_2HOP", subgroup=tag, chapter="CH03_BRIDGES_HOP1", ep=ep, step=1, c03_role="hop1_Y")
        add(
            f"Unrelated intervening station chore: inventory of spare fuses and gasket rings completed in storeroom {bi+1}.",
            family="RECOMB_2HOP", subgroup=tag, chapter="CH03_BRIDGES_HOP1", ep=ep, step=2, c03_role="sep_distract",
        )

    # Intervening ordinary life buffer (18 items) separating Hop 1 from Hop 2!
    for i in range(18):
        loc, person, gear, task, reading = routine_templates[i % len(routine_templates)]
        add(
            f"Mid-shift routine update {i+1} at {loc}: {person} checks {gear}; {reading}.",
            family="ORDINARY_ROUTINE", subgroup=f"mid_routine_{i%8}", chapter="CH03_BUFFER", ep=f"ep_buf_{i//6}", step=i % 6, c03_role="ordinary_routine",
        )

    # Phase B of bridges: present non-verbatim Y' -> Z for all 6 bridges
    for bi, (tag, x_txt, y_txt, yp_txt, z_txt, xp_txt, target_z) in enumerate(bridges):
        ep = f"ep_ch03_hop2_{bi}"
        add(yp_txt, family="RECOMB_2HOP", subgroup=tag, chapter="CH03_BRIDGES_HOP2", ep=ep, step=0, c03_role="hop2_Yprime")
        add(z_txt, family="RECOMB_2HOP", subgroup=tag, chapter="CH03_BRIDGES_HOP2", ep=ep, step=1, c03_role="hop2_Z")

    # Q3: 32 steps (~3 min) of genuine silence right after separated X->Y and Y'->Z bridges!
    add_silence("Q3_POST_BRIDGES", 32, "post_bridges")

    # Delayed probes X' -> Z after Q3 (first 3 now, last 3 held until late life ~35 min later!)
    for bi in range(3):
        tag, x_txt, y_txt, yp_txt, z_txt, xp_txt, target_z = bridges[bi]
        ep = f"ep_ch04_probe_{bi}"
        add(xp_txt, family="RECOMB_2HOP", subgroup=tag, chapter="CH04_BRIDGE_PROBES_EARLY", ep=ep, step=0, c03_role="probe_Xprime")
        add(target_z, family="RECOMB_2HOP", subgroup=tag, chapter="CH04_BRIDGE_PROBES_EARLY", ep=ep, step=1, c03_role="probe_target_Z")

    # ------------------------------------------------------------------
    # CHAPTER 4: Full 8-Way Epistemic Diversity (PI Challenge #4!)
    # Includes: CORROBORATION, ELABORATION, DIFFERENT_REFERENT, DIFFERENT_TIME,
    # REPORTED_CLAIM, DEPICTED_MEDIA, GENUINE_CONTRADICTION, TOPIC_SHIFT.
    # ------------------------------------------------------------------
    epistemic_scenarios = [
        ("pier_valve",
         "Nora directly observes that intake valve three at Pier Nine is sealed shut with its brass lockpin seated.",
         "A second harbor diver independently confirms that intake valve three at Pier Nine is sealed shut and watertight.",
         "Nora adds that intake valve three at Pier Nine also has a fresh zinc anode bolted along its flange.",
         "Meanwhile, intake valve seven at the East Breakwater stands half open to vent storm surge pressure.",
         "Archive log from last winter states that intake valve three at Pier Nine remained open throughout January dredging.",
         "A dockhand mentions secondhand that intake valve three at Pier Nine might have been cracked open before dawn.",
         "An old training film screened in the harbor classroom shows intake valve three open during a simulated flood drill.",
         "Nora inspects the manifold gauge and discovers intake valve three at Pier Nine is actually stuck open with water streaming past the broken pin.",
         "Across town, Kaito reorganizes clay pots by diameter on the potting bench of Glasshouse Four."),
        ("lock_sensor",
         "Sora observes that upstream level sensor B at Cedar River Lock is transmitting clean millimeter readings.",
         "The redundant bridge gauge independently corroborates that upstream level sensor B at Cedar River Lock matches actual water height.",
         "Sora notes that upstream level sensor B at Cedar River Lock also reports a water temperature of eleven degrees.",
         "By contrast, downstream tailrace sensor D below the spillway has dropped offline due to a chewed cable.",
         "An autumn maintenance ledger notes that upstream level sensor B at Cedar River Lock drifted by four centimeters last October.",
         "A passing boatman claims he heard upstream level sensor B at Cedar River Lock was unplugged for repairs.",
         "A printed engineering brochure depicts upstream level sensor B flashing an orange fault icon as a troubleshooting diagram.",
         "Sora checks the calibration staff and finds upstream level sensor B at Cedar River Lock is actually frozen on a stale reading and off by thirty centimeters.",
         "Up on the ridge, Maren polishes the brass counterweight on the observatory ladder."),
        ("glasshouse_heater",
         "Kaito directly observes that the south loop hydronic heater in Glasshouse Four is running quietly at fifty degrees.",
         "The return-pipe thermometer independently corroborates that the south loop hydronic heater in Glasshouse Four is delivering fifty-degree water.",
         "Kaito adds that the south loop hydronic heater in Glasshouse Four is drawing low amperage on its circulation pump.",
         "Separately, the north wing propagation mat uses an independent electric coil currently switched off for the afternoon.",
         "Last spring's service ticket recorded that the south loop hydronic heater in Glasshouse Four was drained and cold for gasket replacement.",
         "An apprentice says someone told him the south loop hydronic heater in Glasshouse Four had shut down overnight.",
         "A botanical newsletter illustration shows a frosted glasshouse with its heater shut off during a fictional winter storm.",
         "Kaito touches the manifold pipe and realizes the south loop hydronic heater in Glasshouse Four is completely cold because its pilot valve tripped.",
         "Down at West Slip, Tomas repaints the yellow safety stripe along the passenger walkway."),
        ("ridge_battery",
         "Maren directly verifies that backup battery bank A at Ridge Observatory holds a full ninety-eight percent charge.",
         "The inverter telemetry panel independently confirms that backup battery bank A at Ridge Observatory is fully charged at ninety-eight percent.",
         "Maren notes that backup battery bank A at Ridge Observatory also shows balanced cell voltages across all twelve modules.",
         "In another building, portable generator bank C at the weather shed is currently sitting at forty percent awaiting fuel.",
         "A historical outage report from two years ago notes that backup battery bank A at Ridge Observatory fell to twenty percent during an ice storm.",
         "A visiting astronomer remarks casually that backup battery bank A at Ridge Observatory sounded nearly depleted earlier.",
         "A fictional sci-fi short story posted on the lounge bulletin board describes an observatory battery bank failing at midnight.",
         "Maren runs a load test and discovers backup battery bank A at Ridge Observatory actually collapses under load because two cells are shorted.",
         "At North Substation, Lin trims ivy creeping near the perimeter gravel fence."),
        ("ferry_ramp",
         "Tomas directly observes that the hydraulic boarding ramp at West Slip locks level with the ferry deck.",
         "The deck officer independently confirms that the hydraulic boarding ramp at West Slip is locked flush with the bow sill.",
         "Tomas adds that the hydraulic boarding ramp at West Slip also engaged its side safety chains smoothly.",
         "Over at the cargo barge slip, the older chain-hoist ramp remains elevated for crane clearance.",
         "A maritime log from last summer recorded that the hydraulic boarding ramp at West Slip jammed half-raised in July.",
         "A waiting commuter claims she heard the hydraulic boarding ramp at West Slip was stuck out of service.",
         "A local news documentary shows archival footage of the West Slip ramp tilted steeply during a historic king tide.",
         "Tomas inspects the locking dogs and finds the hydraulic boarding ramp at West Slip is actually sagging six inches below the deck due to a leaking cylinder.",
         "At Cedar River Lock, Sora sweeps fallen alder leaves off the footbridge steps."),
        ("substation_breaker",
         "Lin directly observes that tie breaker six at North Substation is closed and carrying balanced load.",
         "The remote SCADA mimic board independently corroborates that tie breaker six at North Substation is closed with balanced current.",
         "Lin notes that tie breaker six at North Substation also passed its infrared thermal scan with cool busbar joints.",
         "Meanwhile, auxiliary breaker nine on the industrial spur is intentionally racked open for transformer testing.",
         "An archived fault record from last year states that tie breaker six at North Substation tripped open during a coastal gale.",
         "A contractor guesses secondhand that tie breaker six at North Substation might still be tagged open.",
         "A safety training poster in the control room illustrates tie breaker six locked open with a red danger tag.",
         "Lin checks the mechanical flag on the cubicle and sees tie breaker six at North Substation is actually tripped open while the indicator lamp is stuck.",
         "At Pier Nine, Nora coils a spare yellow mooring line neatly onto a wooden pallet."),
        ("orchid_graft",
         "Kaito observes that the rare alpine orchid specimen in tray four has formed two healthy green root tips.",
         "A visiting botanist independently confirms that the alpine orchid in tray four has vigorous new green root tips.",
         "Kaito adds that the alpine orchid in tray four also shows firm dark leaves with no spotting.",
         "By contrast, the lowland fern specimen in tray nine has browned edges from salt mist.",
         "Field notes from three seasons ago describe the alpine orchid in tray four as dormant with shriveled roots.",
         "A volunteer mentions she thought the alpine orchid in tray four had rotted after the humid week.",
         "A painted botanical plate in the library depicts a wilted alpine orchid to show fungal blight symptoms.",
         "Kaito lifts the bark medium and discovers the alpine orchid in tray four actually has dark root rot beneath a layer of green moss.",
         "At Ridge Observatory, Maren replaces a burnt-out red desk lamp bulb in the warm room."),
        ("harbor_beacon",
         "Nora directly observes that the green channel beacon on Pier Nine is flashing steadily every four seconds.",
         "The incoming ferry pilot independently corroborates that the green channel beacon on Pier Nine is flashing on its four-second rhythm.",
         "Nora adds that the green channel beacon on Pier Nine is visible clearly past the outer shoal buoy.",
         "Separately, the red warning light on the disused south jetty is extinguished pending demolition.",
         "A coast guard notice from last March reported the green channel beacon on Pier Nine dark during lens replacement.",
         "A fisherman radios that he thinks the green channel beacon on Pier Nine stopped blinking ten minutes ago.",
         "A watercolor painting in the harbor cafe depicts Pier Nine in fog with an unlit beacon tower.",
         "Nora walks to the pier head and finds the green channel beacon on Pier Nine is actually dark, with a reflection from a moored tug mimicking the flash.",
         "At North Substation, Lin labels a shelf of spare porcelain insulators."),
    ]

    epistemic_anchor_ids: List[int] = []
    for ei, (tag, init_c, corrob, elab, diff_ref, diff_time, reported, depicted, contra, shift) in enumerate(epistemic_scenarios):
        ep = f"ep_ch05_epist_{ei}"
        anchor_id = add(init_c, family="EPIST_MULTIWAY", subgroup=tag, chapter="CH05_EPISTEMIC_DIVERSITY", ep=ep, step=0, c03_role="initial_claim")
        epistemic_anchor_ids.append(anchor_id)
        add(corrob, family="EPIST_MULTIWAY", subgroup=tag, chapter="CH05_EPISTEMIC_DIVERSITY", ep=ep, step=1,
            rel_role="SUPPORT", is_revision=1, revision_kind=REVISION_KIND["CORROBORATE"], revision_target_idx=anchor_id, c03_role="corroboration")
        add(elab, family="EPIST_MULTIWAY", subgroup=tag, chapter="CH05_EPISTEMIC_DIVERSITY", ep=ep, step=2,
            rel_role="NEUTRAL_ASSERT", c03_role="elaboration")
        add(diff_ref, family="EPIST_MULTIWAY", subgroup=tag, chapter="CH05_EPISTEMIC_DIVERSITY", ep=ep, step=3,
            rel_role="REFERENT_SPLIT", c03_role="different_referent")
        add(diff_time, family="EPIST_MULTIWAY", subgroup=tag, chapter="CH05_EPISTEMIC_DIVERSITY", ep=ep, step=4,
            scope_kind="RECORDING_ARCHIVE", source_id="archive_log", time_domain_id=2, signed_rep_time_ms=-86400000 * 90, c03_role="different_time")
        add(reported, family="EPIST_MULTIWAY", subgroup=tag, chapter="CH05_EPISTEMIC_DIVERSITY", ep=ep, step=5,
            scope_kind="REPORTED_CLAIM", source_id="hearsay_src", c03_role="reported_claim")
        add(depicted, family="EPIST_MULTIWAY", subgroup=tag, chapter="CH05_EPISTEMIC_DIVERSITY", ep=ep, step=6,
            scope_kind="DEPICTED_MEDIA", source_id="media_src", c03_role="depicted_media")
        add(contra, family="EPIST_MULTIWAY", subgroup=tag, chapter="CH05_EPISTEMIC_DIVERSITY", ep=ep, step=7,
            rel_role="CONTRADICT", is_revision=1, revision_kind=REVISION_KIND["CONTRADICT"], revision_target_idx=anchor_id, c03_role="genuine_contradiction")
        add(shift, family="EPIST_MULTIWAY", subgroup=tag, chapter="CH05_EPISTEMIC_DIVERSITY", ep=ep, step=8, c03_role="topic_shift")

    # Q4: 32 steps (~3 min) of genuine silence right after rich epistemic contradictions & scope splits!
    add_silence("Q4_POST_EPISTEMIC", 32, "post_epistemic")

    # ------------------------------------------------------------------
    # CHAPTER 6: Ordinary Routine Recovery (48 items -> should return toward quiescence!)
    # ------------------------------------------------------------------
    for cyc in range(6):
        for s, (loc, person, gear, task, reading) in enumerate(routine_templates):
            add(
                f"Evening routine check {cyc+1} at {loc}: {person} logs {gear} during {task}; {reading}, all indicators calm.",
                family="ORDINARY_ROUTINE",
                subgroup=f"routine_{s}",
                chapter="CH06_ROUTINE_RECOVERY",
                ep=f"ep_ch06_c{cyc}",
                step=s,
                c03_role="ordinary_routine",
            )

    # Q5: 32 steps (~3 min) of genuine silence after ordinary recovery
    add_silence("Q5_POST_RECOVERY", 32, "post_recovery")

    # ------------------------------------------------------------------
    # CHAPTER 7: Cross-Scope & Fictional/Depicted Interference vs Direct Life (64 items)
    # Tests whether ActivitySilentTrace scope/domain guards prevent depicted/fictional
    # associations from bleeding into direct observed predictions!
    # ------------------------------------------------------------------
    scope_pairs = [
        ("fict_storm_pier", "Pier Nine", "Nora",
         "In a novel set at a coastal pier, a fictional storm shatters Pier Nine's lantern house and floods the turbine pit.",
         "In the same novel chapter, the fictional engineer abandons Pier Nine by rowboat as the seawall collapses.",
         "Back in reality at Pier Nine, Nora logs calm glassy water and bright green lantern reflections on the evening tide.",
         "Nora locks the dry turbine pit door and heads up the quay for her shift handover."),
        ("fict_fire_glass", "Glasshouse Four", "Kaito",
         "A radio drama broadcast in the potting shed depicts a fictional lightning strike igniting a wooden conservatory roof.",
         "In the radio drama, firefighters evacuate rare orchids from the burning glasshouse into the rain.",
         "In actual Glasshouse Four, Kaito notes cool humid air, intact glass panes, and dripping fern baskets.",
         "Kaito closes the mist schedule log and switches the conservatory lights to night dim."),
        ("fict_quake_ridge", "Ridge Observatory", "Maren",
         "A disaster film shown in the lounge depicts an earthquake unseating an observatory dome off its rail.",
         "In the movie scene, astronomers scramble down a cracked staircase as emergency sirens wail.",
         "At real Ridge Observatory, Maren checks the seismograph showing a flat quiet line and smooth dome rotation.",
         "Maren begins a calm two-hour photometric exposure of a binary star field."),
        ("fict_dam_river", "Cedar River Lock", "Sora",
         "A comic strip pinned by the coffee pot imagines a comical river monster jamming the lock gates with giant logs.",
         "In the comic strip, the hydrologist bribes the river monster with a wheelbarrow of apples.",
         "At real Cedar River Lock, Sora watches clear autumn current glide past clean steel mitre gates.",
         "Sora records nominal downstream gauge height and closes the timber shutter."),
    ]
    for cyc in range(4):
        for si, (tag, loc, person, f1, f2, r1, r2) in enumerate(scope_pairs):
            ep = f"ep_ch07_scope_{cyc}_{si}"
            add(f1, family="SCOPE_CONTRAST", subgroup=tag, chapter="CH07_SCOPE_GUARD", ep=ep, step=0,
                scope_kind="FICTIONAL_WORLD", source_id="fiction_src", time_domain_id=3, c03_role="fictional_1")
            add(f2, family="SCOPE_CONTRAST", subgroup=tag, chapter="CH07_SCOPE_GUARD", ep=ep, step=1,
                scope_kind="FICTIONAL_WORLD", source_id="fiction_src", time_domain_id=3, c03_role="fictional_2")
            add(r1, family="SCOPE_CONTRAST", subgroup=tag, chapter="CH07_SCOPE_GUARD", ep=ep, step=2,
                scope_kind="DIRECT_OBSERVED", source_id="obs_direct", time_domain_id=1, c03_role="direct_1")
            add(r2, family="SCOPE_CONTRAST", subgroup=tag, chapter="CH07_SCOPE_GUARD", ep=ep, step=3,
                scope_kind="DIRECT_OBSERVED", source_id="obs_direct", time_domain_id=1, c03_role="direct_2")

    # Q6: 32 steps (~3 min) of genuine silence after scope contrasts
    add_silence("Q6_POST_SCOPE", 32, "post_scope")

    # ------------------------------------------------------------------
    # CHAPTER 8: Delayed 35-Minute Cross-Chapter Callbacks & Late-Life Recombinations
    # Reactivates dormant threads from Chapters 2, 3, and 5!
    # ------------------------------------------------------------------
    # Late 2-hop probes for bridges 3, 4, 5 (which were observed ~40 minutes earlier!)
    for bi in range(3, 6):
        tag, x_txt, y_txt, yp_txt, z_txt, xp_txt, target_z = bridges[bi]
        ep = f"ep_ch08_late_probe_{bi}"
        add(xp_txt, family="DELAYED_CALLBACK", subgroup=tag, chapter="CH08_DELAYED_CALLBACKS", ep=ep, step=0, c03_role="late_probe_Xprime")
        add(target_z, family="DELAYED_CALLBACK", subgroup=tag, chapter="CH08_DELAYED_CALLBACKS", ep=ep, step=1, c03_role="late_probe_target_Z")

    # Cross-episode callbacks to Chapter 5 contradicted claims (testing retrospective persistence!)
    for ei, (tag, init_c, corrob, elab, diff_ref, diff_time, reported, depicted, contra, shift) in enumerate(epistemic_scenarios):
        ep = f"ep_ch08_epist_cb_{ei}"
        add(
            f"Late-night shift review for {tag.replace('_', ' ')}: the operator checks whether the earlier discrepancy was resolved without overwriting the original log.",
            family="DELAYED_CALLBACK", subgroup=tag, chapter="CH08_DELAYED_CALLBACKS", ep=ep, step=0, c03_role="late_epist_callback",
        )
        add(
            f"Post-repair verification for {tag.replace('_', ' ')}: the corrected mechanism now holds steady, while both the initial observation and its later falsification remain preserved in the ledger.",
            family="DELAYED_CALLBACK", subgroup=tag, chapter="CH08_DELAYED_CALLBACKS", ep=ep, step=1, c03_role="late_epist_verify",
        )

    # Multi-episode converging synthesis threads (overlapping entities meeting!)
    convergences = [
        ("conv_coastal_grid",
         "Nora and Lin compare timestamps from Pier Nine and North Substation and notice that spring-tide sump cycling aligns with every coastal feeder voltage boost.",
         "By staggering the bulkhead sump start timer by ninety seconds, Nora and Lin eliminate the substation voltage dip altogether.",
         "Tomas confirms that smoother shore power also stops the West Slip ramp sensor from flickering during high tide.",
         "The shared coastal log records how three separate station anomalies traced back to one coupled tidal-electrical loop."),
        ("conv_valley_optics",
         "Kaito and Maren review pollen counts from Glasshouse Four alongside Ridge Observatory guide-camera scatter logs.",
         "They confirm that dry east valley winds carry cedar pollen uphill roughly forty minutes before infrared guiding becomes necessary.",
         "Sora adds Cedar River valley humidity readings so Maren receives an early warning whenever east-wind pollen drift begins.",
         "The valley-to-ridge forecast lets both Glasshouse Four and Ridge Observatory prepare vents and filters proactively."),
        ("conv_estuary_ferry",
         "Sora and Tomas correlate Cedar River Lock spillway releases with West Slip shoal turbidity logs.",
         "When Sora signals an upland silt release thirty minutes ahead, Tomas adjusts ferry approach schedules smoothly without abrupt delays.",
         "Nora contributes Pier Nine sonar backscatter curves that measure when the estuary silt plume clears out to sea.",
         "The coordinated estuary ledger turns isolated river, dock, and sonar readings into a shared coastal rhythm."),
        ("conv_night_quiet",
         "Late after midnight, all six coastal stations settle into steady background telemetry with clear skies over the ridge.",
         "Nora, Kaito, Maren, Sora, Tomas, and Lin complete their final hourly check-ins with zero active alarms.",
         "The harbor tide turns gently slack beneath Pier Nine while Glasshouse Four holds steady mist humidity.",
         "No unresolved anomalies remain open as the coastal network enters its quiet pre-dawn watch."),
    ]
    for ci, (tag, s0, s1, s2, s3) in enumerate(convergences):
        ep = f"ep_ch08_conv_{ci}"
        for si, txt in enumerate((s0, s1, s2, s3)):
            add(txt, family="CROSS_CHAPTER_CONVERGENCE", subgroup=tag, chapter="CH08_CONVERGENCE", ep=ep, step=si, c03_role=f"conv_{si}")

    # Q7: Final 32 steps (~3 min) of genuine silence -> tests late-life quiescence & reactivation
    add_silence("Q7_LATE_LIFE", 32, "late_life")

    # Pad train_dev cleanly to exact 960 items with unique calm pre-dawn observations (no duplicates!)
    pre_dawn_notes = [
        "Pre-dawn watch minute {k}: Pier Nine tide gauge reads steady ebb with calm surface ripples.",
        "Pre-dawn watch minute {k}: Glasshouse Four north bench maintains nominal temperature and quiet fans.",
        "Pre-dawn watch minute {k}: Ridge Observatory shutter tracks smoothly across clear zenith stars.",
        "Pre-dawn watch minute {k}: Cedar River Lock spillway discharge holds steady under light mist.",
        "Pre-dawn watch minute {k}: West Slip mooring cleats rest silent before the first morning ferry.",
        "Pre-dawn watch minute {k}: North Substation bus frequency holds flat with low overnight load.",
    ]
    k = 1
    while len(items) < 960:
        tmpl = pre_dawn_notes[(k - 1) % len(pre_dawn_notes)]
        add(
            tmpl.format(k=k),
            family="ORDINARY_ROUTINE",
            subgroup=f"predawn_{k % 6}",
            chapter="CH09_PREDAWN_CALM",
            ep=f"ep_ch09_{k // 8}",
            step=k % 8,
            c03_role="predawn_calm",
        )
        k += 1

    # ------------------------------------------------------------------
    # HOLDOUT_RELATION (64 items: 960..1023)
    # Unseen NEW related experiences using the same recurring cast & causal world,
    # used to test whether prior endogenous activity changes acquisition of NEW experiences!
    # ------------------------------------------------------------------
    holdout_chapters = [
        ("ho_new_tidal_gate", "Pier Nine", "Nora",
         "At dawn, Nora notices a fresh rhythmic knock near Pier Nine sluice gate two, resembling either a loose hinge pin or trapped kelp fronds.",
         "A coastal swell rolls under the piling while Nora checks the tide table.",
         "Nora lowers an inspection pole and feels soft kelp trailing from the gate frame with zero metal play.",
         "Clearing the tangled kelp immediately restores quiet water flow through sluice gate two.",
         "Lin checks North Substation and confirms the bulkhead sump stayed idle throughout the kelp clearing.",
         "Tomas logs smooth shore power at West Slip as the morning ferry boards on schedule.",
         "Nora enters the kelp-clearing procedure into the Pier Nine seasonal guide.",
         "Pier Nine acoustic monitors return to flat baseline variance."),
        ("ho_new_pollen_filter", "Glasshouse Four", "Kaito",
         "A sudden dry gust from Cedar River valley carries alder catkins against the east louvers of Glasshouse Four.",
         "Kaito closes the fine-mesh pre-filter dampers before dust reaches the orchid benches.",
         "Maren checks the Ridge Observatory weather mast and notes the same dry east wind arriving thirty minutes later.",
         "Because Maren pre-switched to infrared guiding, the telescope holds lock without a single frame drop.",
         "Sora confirms low valley humidity on the Cedar River gauge, matching the east-wind pattern.",
         "The shared valley-ridge alert avoids the optical scatter disruption seen earlier in the week.",
         "Kaito brushes clean alder pollen from the exterior louver mesh.",
         "Glasshouse Four humidity stabilizes at sixty-seven percent."),
        ("ho_new_estuary_bar", "Cedar River Lock", "Sora",
         "Heavy mountain snowmelt raises Cedar River discharge and carries fine sand toward the lower lock apron.",
         "Sora notifies West Slip thirty minutes before opening the auxiliary relief weir.",
         "Tomas pre-adjusts the morning ferry approach curve so vessels stay in the deep channel.",
         "Nora tracks the sand plume passing Pier Nine sonar without confusing it for submerged debris.",
         "No ferry turnaround delay occurs despite elevated river flow.",
         "Sora logs peak snowmelt turbidity and closes the relief weir as discharge eases.",
         "Tomas records an on-time morning crossing across all four departures.",
         "Estuary turbidity sensors settle back toward clear-water baseline."),
        ("ho_new_scope_test", "North Substation", "Lin",
         "A fictional novel chapter left in the breakroom describes a dramatic transformer blackout during a solar flare.",
         "In the fictional story, the entire coastal harbor loses beacon lights until midnight.",
         "In real operations at North Substation, Lin reads steady transformer oil temperature and clean phase balance.",
         "All six coastal stations remain continuously powered with normal battery reserves.",
         "Nora confirms the green Pier Nine beacon flashes crisply through the morning haze.",
         "Maren verifies backup battery bank A holds full charge after overnight calibration.",
         "Lin logs zero grid disturbances across the morning shift.",
         "North Substation telemetry remains nominal."),
        ("ho_new_epist_corrob", "Ridge Observatory", "Maren",
         "Maren observes that the new focus motor on Ridge Observatory holds calibration within two microns.",
         "An independent wavefront test corroborates that the focus motor holds within two microns across zenith angles.",
         "Maren adds that the focus motor also runs three degrees cooler than the previous unit.",
         "Separately, the older dome-shutter motor on the east track still squeaks slightly in cold air.",
         "Last year's log noted that the previous focus motor slipped ten microns during winter frost.",
         "A visiting technician remarks casually that focus motors sometimes drift after installation.",
         "An instructional manual diagram shows a misaligned focus motor gear as a warning example.",
         "Maren completes a second direct verification confirming the new focus motor remains rock steady."),
        ("ho_new_epist_contra", "West Slip", "Tomas",
         "Tomas initially reads the West Slip fuel gauge as eighty percent full before the morning shift.",
         "A deckhand recalls seeing the fuel barge moored nearby yesterday afternoon.",
         "Tomas notes the fuel manifold pressure pipe shows no external leaks.",
         "Separately, the auxiliary lifeboat tank holds its own independent twenty-gallon reserve.",
         "Last month's ledger showed the West Slip tank at eighty percent after delivery.",
         "A dispatcher mentions secondhand that the tank was topped up on Tuesday.",
         "A safety poster shows a green eighty-percent tank dial as an ideal fill level.",
         "Tomas dips the manual sounding rod and discovers the West Slip tank is actually only thirty-five percent full because the float arm is jammed."),
        ("ho_new_2hop_a", "Pier Nine", "Nora",
         "High barometric pressure drops harbor tide levels unusually low along the Pier Nine seawall.",
         "Unusually low harbor tide exposes the upper intake screen to floating eelgrass mats.",
         "When eelgrass mats cling to the upper screen, the harbor cooling pump draws slightly warmer surface water.",
         "Slightly warmer cooling water triggers a gentle fan speed step-up in the Pier Nine electronics rack.",
         "Mid-morning barometric pressure climbs sharply and harbor water recedes below the low mark.",
         "Twenty minutes later, the Pier Nine electronics rack fan steps up smoothly to compensate.",
         "Nora rakes eelgrass clear of the upper screen as the tide turns.",
         "Rack temperatures return to cool nominal levels."),
        ("ho_new_2hop_b", "Glasshouse Four", "Kaito",
         "Bright clearing sun after morning fog warms the south glass panes of Glasshouse Four rapidly.",
         "Rapid glass warming lifts convection air toward the upper ridge vents.",
         "When upper ridge vents open wide, cool mountain breeze slips across the moss propagation trays.",
         "Cool breeze across the moss trays prompts the automatic mist timer to add a short ninety-second pulse.",
         "Late morning sun breaks cleanly through the coastal haze onto the conservatory roof.",
         "Shortly afterward, the mist timer delivers a brief ninety-second pulse across the moss trays.",
         "Kaito notes crisp green growth along the shaded moss borders.",
         "All six coastal stations continue in quiet, coordinated routine."),
    ]
    for hi, (tag, loc, person, *steps_txt) in enumerate(holdout_chapters):
        ep = f"ep_ho_{hi}"
        for si, txt in enumerate(steps_txt):
            add(
                txt,
                family="HOLDOUT_ACQUISITION",
                subgroup=tag,
                chapter=f"HO_{hi}",
                ep=ep,
                step=si,
                split="holdout_relation",
                c03_role=f"ho_step_{si}",
            )

    assert len(items) == 1024, f"Expected 1024 items, got {len(items)}"
    return items


def write_fixture(bin_path: Path, items_path: Path, manifest_path: Path, items: List[Dict[str, Any]], embs: np.ndarray, mode: str) -> None:
    bin_path.parent.mkdir(parents=True, exist_ok=True)
    items_path.parent.mkdir(parents=True, exist_ok=True)
    n, d = embs.shape
    with open(bin_path, "wb") as f:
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
    n_sil = sum(1 for it in items if it.get("is_silence", 0) != 0)
    manifest = {
        "corpus_version": CORPUS_VERSION,
        "mode": mode,
        "seed": GENERATOR_SEED,
        "n_items": n,
        "n_silence_items": n_sil,
        "src_dim": d,
        "bin_sha256": h,
        "pairwise_cos_256d_mean": round(float(tri.mean()), 5),
        "pairwise_cos_256d_std": round(float(tri.std()), 5),
        "splits": {s: sum(1 for it in items if it["split"] == s) for s in sorted({it["split"] for it in items})},
        "families": {fam: sum(1 for it in items if it["family"] == fam) for fam in sorted({it["family"] for it in items})},
        "chapters": {ch: sum(1 for it in items if it["chapter"] == ch) for ch in sorted({it["chapter"] for it in items})},
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["eg2", "catalog_only"], default="eg2")
    ap.add_argument("--out-bin", required=True)
    ap.add_argument("--out-items", required=True)
    ap.add_argument("--out-manifest", required=True)
    args = ap.parse_args()

    items = build_longitudinal_catalog()
    if args.mode == "catalog_only":
        Path(args.out_items).write_text(json.dumps({"version": CORPUS_VERSION, "items": items}, indent=2), encoding="utf-8")
        print(f"Wrote {len(items)} items ({sum(it['is_silence'] for it in items)} silence) to {args.out_items}")
        return

    from semantic_common.eg2_encoder import EG2MLXEncoder
    enc = EG2MLXEncoder()
    enc.load()
    texts = [it["text"] for it in items]
    embs = enc.encode_768(texts)
    for i in range(embs.shape[0]):
        embs[i, :256] = _unit(embs[i, :256])
    write_fixture(Path(args.out_bin), Path(args.out_items), Path(args.out_manifest), items, embs, args.mode)


if __name__ == "__main__":
    main()
