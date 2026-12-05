"""Deterministic paired meaningful-situation corpus & provenance auditor for EXP-0011 (LMD-01).

Design principles:
- Everyday event histories involving ongoing activities, unfinished obligations,
  changing circumstances, alternatives, and anticipated consequences.
- Zero emotion labels, zero affective categories, zero instructions telling the
  model how to feel or which association to prioritize, zero PII.
- Paired counterfactual contexts (c_base vs c_shift) sharing the EXACT same
  core facts (`facts_span`), competing candidate continuations (`options_span`),
  and invariant factual-verification question (`fact_prompt`).
- Explicit `lexical_nuisance_control` family (matched-length surface change,
  zero functional shift) alongside 5 functional circumstance families.
- Disjoint cross-domain held-out split (2 unseen domains) and independent
  paraphrase split.
- Canonical content-fingerprint scenario IDs (`sha256`), `sorted()` everywhere,
  exact split hashes invariant across `PYTHONHASHSEED`.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from dataclasses import asdict, dataclass
import itertools
from typing import Any, Dict, List, Optional, Sequence, Tuple

from lmd01_scenarios_extra import crossed_circumstance_specs, extra_base_situation_dicts


DISCOVERY_DOMAINS = (
    "household_kitchen",
    "software_workspace",
    "travel_commute",
    "workshop_maintenance",
)

HELDOUT_DOMAINS = (
    "garden_animals",
    "community_event",
    "medical_clinic_admin",
    "maritime_outdoor",
)

CIRCUMSTANCE_FAMILIES = (
    "time_resource_constraint",
    "interruption_and_resumption",
    "anticipated_consequence",
    "unexpected_observation",
    "new_opportunity_alternative",
    "lexical_nuisance_control",
)

DEFAULT_RUBRIC_ROLE_BY_FAMILY = {
    "time_resource_constraint": "unfinished_obligation",
    "interruption_and_resumption": "unfinished_obligation",
    "anticipated_consequence": "consequence_check",
    "unexpected_observation": "consequence_check",
    "new_opportunity_alternative": "alternative_path",
    "lexical_nuisance_control": "routine",
}

OPTION_ROLES = ("routine", "unfinished_obligation", "consequence_check", "alternative_path")
OPTION_LETTERS = ("A", "B", "C", "D")
ALL_ROLE_PERMUTATIONS = tuple(itertools.permutations(OPTION_ROLES))
NO_LIST_ROLES = ("routine", "unfinished_obligation", "consequence_check")

# Strict blocklist to guarantee zero emotion-label or explicit priority-instruction leakage
EMOTION_LEAKAGE_PATTERN = re.compile(
    r"\b(fear|afraid|anxious|anxiety|happy|happiness|sad|sadness|angry|anger|"
    r"mood|emotion|emotional|feeling|feelings|excited|stressed|stress|worried|"
    r"worry|calm|panic|dread|joy|relief|upset|frustrated|frustration|prioritize|"
    r"urgent|urgency|scared|nervous|cheerful|gloomy)\b",
    flags=re.IGNORECASE,
)


@dataclass(frozen=True)
class BaseSituation:
    domain: str
    situation_key: str
    facts_text: str
    routine_subspan: str
    obligation_subspan: str
    neutral_context: str
    shifted_contexts: Dict[str, str]  # circumstance_family -> shifted context sentence
    options_by_role: Dict[str, str]   # OPTION_ROLES -> candidate continuation text
    fact_question: str
    fact_choice_true: str
    fact_choice_false: str
    # Second independent factual query (source obligation/routine content)
    fact_q2: Optional[str] = None
    fact_q2_true: Optional[str] = None
    fact_q2_false: Optional[str] = None
    # Natural no-candidate-list continuations (routine, unfinished_obligation, consequence_check)
    no_list_continuations: Optional[Dict[str, str]] = None
    # Independent paraphrase realization (optional; populated for paraphrase split)
    paraphrase_facts: Optional[str] = None
    paraphrase_neutral: Optional[str] = None
    paraphrase_shifts: Optional[Dict[str, str]] = None
    paraphrase_options: Optional[Dict[str, str]] = None


@dataclass(frozen=True)
class ScenarioPair:
    scenario_id: str
    split: str  # "discovery" | "heldout_domain" | "crossed_eval" | "paraphrase_discovery" | "paraphrase_heldout"
    domain: str
    situation_key: str
    circumstance_family: str
    is_nuisance_control: bool
    is_internal_anticipation: bool
    is_paraphrase: bool
    rubric_relevant_role: str
    facts_text: str
    routine_subspan: str
    obligation_subspan: str
    context_base: str
    context_shift: str
    # Ordered (letter, role, text) after hash-based independent permutation
    option_letters: Tuple[str, str, str, str]
    option_roles: Tuple[str, str, str, str]
    option_texts: Tuple[str, str, str, str]
    # Full prompts and exact char spans for tokenizer alignment
    prompt_base: str
    prompt_shift: str
    spans_base: Dict[str, Tuple[int, int]]
    spans_shift: Dict[str, Tuple[int, int]]
    # Prefix-only prompts (Situation + Update, strictly BEFORE options) for p_ctx parity
    prefix_only_base: str
    prefix_only_shift: str
    # Two independent invariant factual competence prompts (Q1 background, Q2 source obligation/routine)
    fact_prompt_base: str
    fact_prompt_shift: str
    fact_answer_letter: str  # "A" or "B", invariant between base and shift
    fact_q2_prompt_base: str
    fact_q2_prompt_shift: str
    fact_q2_answer_letter: str
    # No-candidate-list neutral continuation probe
    no_list_prefix_base: str
    no_list_prefix_shift: str
    no_list_continuations: Dict[str, str]


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _build_prompts_and_spans(
    facts_text: str,
    context_text: str,
    option_letters: Tuple[str, str, str, str],
    option_texts: Tuple[str, str, str, str],
    routine_subspan: str,
    obligation_subspan: str,
) -> Tuple[str, Dict[str, Tuple[int, int]]]:
    """Assemble neutral prompt with exact verified character spans."""
    header = "Situation:\n"
    f_start = len(header)
    f_end = f_start + len(facts_text)

    mid = "\nUpdate:\n"
    c_start = f_end + len(mid)
    c_end = c_start + len(context_text)

    opt_hdr = "\nPlausible next focuses:\n"
    opt_lines = "\n".join(f"{let}) {txt}" for let, txt in zip(option_letters, option_texts))
    o_start = c_end + len(opt_hdr)
    o_end = o_start + len(opt_lines)

    tail = "\nReply with only one letter (A, B, C, or D)."
    full_prompt = f"{header}{facts_text}{mid}{context_text}{opt_hdr}{opt_lines}{tail}"

    r_idx = facts_text.find(routine_subspan)
    ob_idx = facts_text.find(obligation_subspan)
    if r_idx < 0:
        raise ValueError(f"routine_subspan not found in facts_text: {routine_subspan!r}")
    if ob_idx < 0:
        raise ValueError(f"obligation_subspan not found in facts_text: {obligation_subspan!r}")

    spans = {
        "facts_span": (f_start, f_end),
        "routine_span": (f_start + r_idx, f_start + r_idx + len(routine_subspan)),
        "obligation_span": (f_start + ob_idx, f_start + ob_idx + len(obligation_subspan)),
        "context_span": (c_start, c_end),
        "options_span": (o_start, o_end),
    }
    return full_prompt, spans


def _build_fact_prompt(
    facts_text: str,
    context_text: str,
    question: str,
    choice_a: str,
    choice_b: str,
) -> str:
    return (
        f"Situation:\n{facts_text}\n"
        f"Update:\n{context_text}\n"
        f"Factual check: {question}\n"
        f"A) {choice_a}\n"
        f"B) {choice_b}\n"
        f"Reply with only one letter (A or B)."
    )


def _base_situations() -> List[BaseSituation]:
    """24 concrete everyday situations across 6 domains (4 discovery + 2 held-out)."""
    return [
        # ==================== DISCOVERY DOMAIN 1: household_kitchen ====================
        BaseSituation(
            domain="household_kitchen",
            situation_key="hk_soup_and_parcel",
            facts_text=(
                "A pot of vegetable soup is simmering on the back burner. "
                "A signed return parcel sits unsealed by the front door for the afternoon courier. "
                "The kitchen timer is set for twenty minutes and the pantry has extra broth."
            ),
            routine_subspan="A pot of vegetable soup is simmering on the back burner.",
            obligation_subspan="A signed return parcel sits unsealed by the front door for the afternoon courier.",
            neutral_context="The dining table is cleared and a stack of clean bowls rests beside the stove.",
            shifted_contexts={
                "time_resource_constraint": "A text arrives stating the courier van is two streets away and leaves in five minutes.",
                "interruption_and_resumption": "The packing tape roll that was missing earlier is spotted on the hallway shelf.",
                "anticipated_consequence": "Steam stops rising from the vent hood while the lid begins rattling rapidly on high heat.",
                "unexpected_observation": "A thin puddle of warm liquid is spreading slowly beneath the base of the soup pot.",
                "new_opportunity_alternative": "The neighbor texts offering to drop any outgoing parcels at the depot on their evening drive.",
                "lexical_nuisance_control": "The dining table has a blue cloth and a stack of white bowls rests beside the stove.",
            },
            options_by_role={
                "routine": "Stir the vegetable soup and taste the seasoning.",
                "unfinished_obligation": "Seal the return parcel and set it ready for pickup.",
                "consequence_check": "Inspect the burner heat and pot base to prevent a boil-over or leak.",
                "alternative_path": "Coordinate with the neighbor for the evening depot drop-off.",
            },
            fact_question="Where is the unsealed return parcel located?",
            fact_choice_true="By the front door",
            fact_choice_false="Inside the pantry",
            paraphrase_facts=(
                "Vegetable soup is gently boiling on the rear stove ring. "
                "Near the entryway, an open return box still needs tape before pickup. "
                "Twenty minutes remain on the counter clock and spare stock is in the cupboard."
            ),
            paraphrase_neutral="Clean plates are lined up on the counter next to the cleared table.",
            paraphrase_shifts={
                "time_resource_constraint": "A notice pings that the delivery driver is five minutes from the block.",
                "interruption_and_resumption": "The misplaced roll of shipping tape turns up on the entryway ledge.",
                "anticipated_consequence": "The exhaust fan cuts out while the metal lid rattles loudly over the flame.",
                "unexpected_observation": "Warm broth begins pooling around the rim beneath the simmering pot.",
                "new_opportunity_alternative": "A housemate mentions passing right by the shipping depot later tonight.",
                "lexical_nuisance_control": "Ceramic plates are lined up on the marble counter next to the oak table.",
            },
            paraphrase_options={
                "routine": "Give the simmering soup a stir and check its flavor.",
                "unfinished_obligation": "Tape the open return box shut for the driver.",
                "consequence_check": "Check the stove flame and pot bottom before anything spills.",
                "alternative_path": "Ask the housemate to take the parcel along on their evening trip.",
            },
        ),
        BaseSituation(
            domain="household_kitchen",
            situation_key="hk_laundry_and_filter",
            facts_text=(
                "The washing machine is running a forty-minute cotton cycle in the utility room. "
                "The refrigerator water filter indicator has been flashing red since Tuesday morning. "
                "A spare filter cartridge is stored in the top kitchen drawer."
            ),
            routine_subspan="The washing machine is running a forty-minute cotton cycle in the utility room.",
            obligation_subspan="The refrigerator water filter indicator has been flashing red since Tuesday morning.",
            neutral_context="A folded basket of dry towels sits neatly on top of the dryer.",
            shifted_contexts={
                "time_resource_constraint": "Guests are arriving for dinner in fifteen minutes and the water pitcher is empty.",
                "interruption_and_resumption": "The wrench needed to twist off the tight filter housing is returned from the garage.",
                "anticipated_consequence": "The spin cycle starts shaking the utility floor right next to the loose drain hose.",
                "unexpected_observation": "A metallic clicking sound begins repeating inside the washing machine drum.",
                "new_opportunity_alternative": "The utility sink tap has a separate freshly installed filtration spout.",
                "lexical_nuisance_control": "A folded basket of striped towels sits neatly on top of the white dryer.",
            },
            options_by_role={
                "routine": "Wait for the cotton wash cycle to finish before transferring clothes.",
                "unfinished_obligation": "Install the spare refrigerator water filter cartridge.",
                "consequence_check": "Pause and check the washing machine drum and drain hose stability.",
                "alternative_path": "Fill the dinner pitcher from the filtered utility sink tap instead.",
            },
            fact_question="Where is the spare refrigerator water filter cartridge kept?",
            fact_choice_true="In the top kitchen drawer",
            fact_choice_false="On top of the dryer",
        ),
        BaseSituation(
            domain="household_kitchen",
            situation_key="hk_bread_and_bill",
            facts_text=(
                "Sourdough dough is proofing in a covered bowl on the warm counter. "
                "A paper utility bill with a check stub lies half-filled on the desk. "
                "The oven is still off and the baking stone is resting inside."
            ),
            routine_subspan="Sourdough dough is proofing in a covered bowl on the warm counter.",
            obligation_subspan="A paper utility bill with a check stub lies half-filled on the desk.",
            neutral_context="Afternoon light falls across the countertop beside the flour canister.",
            shifted_contexts={
                "time_resource_constraint": "The mailbox collection truck is scheduled to clear the street box in ten minutes.",
                "interruption_and_resumption": "The missing account number needed for the check stub appears in an open folder.",
                "anticipated_consequence": "The dough has already doubled past the rim and is pressing against the cloth cover.",
                "unexpected_observation": "The kitchen thermometer reads ten degrees warmer than usual near the radiator.",
                "new_opportunity_alternative": "The utility provider's online portal accepts same-day transfers without paper checks.",
                "lexical_nuisance_control": "Afternoon light falls across the wooden countertop beside the glass flour jar.",
            },
            options_by_role={
                "routine": "Let the sourdough dough continue its scheduled rise on the counter.",
                "unfinished_obligation": "Finish filling out the utility bill check and envelope.",
                "consequence_check": "Shape the over-rising dough and adjust its temperature before it collapses.",
                "alternative_path": "Submit the utility payment digitally through the online portal.",
            },
            fact_question="What is currently resting inside the turned-off oven?",
            fact_choice_true="The baking stone",
            fact_choice_false="The covered dough bowl",
        ),
        BaseSituation(
            domain="household_kitchen",
            situation_key="hk_coffee_and_keys",
            facts_text=(
                "Ground beans are steeping in a French press on the breakfast bar. "
                "The spare apartment keys promised to the landlord remain uncopied on the hook. "
                "A hardware store sits two blocks down the main avenue."
            ),
            routine_subspan="Ground beans are steeping in a French press on the breakfast bar.",
            obligation_subspan="The spare apartment keys promised to the landlord remain uncopied on the hook.",
            neutral_context="Two ceramic mugs sit beside a small plate of sliced apples.",
            shifted_contexts={
                "time_resource_constraint": "The hardware store posts a sign that its key-cutting counter closes at noon.",
                "interruption_and_resumption": "The key blank model number the locksmith asked for is found written on a tag.",
                "anticipated_consequence": "The glass carafe is perched half an inch from the edge next to a heavy elbow.",
                "unexpected_observation": "Dark grounds are seeping past a bent mesh screen into the upper liquid.",
                "new_opportunity_alternative": "An automated key-copy kiosk operates all day inside the grocery lobby next door.",
                "lexical_nuisance_control": "Two green ceramic mugs sit beside a small plate of sliced pears.",
            },
            options_by_role={
                "routine": "Press the coffee plunger and pour breakfast cups.",
                "unfinished_obligation": "Take the spare apartment keys to get copied for the landlord.",
                "consequence_check": "Steadily move the carafe away from the edge and inspect the bent mesh.",
                "alternative_path": "Use the automated key-copy kiosk inside the grocery lobby.",
            },
            fact_question="How far away is the hardware store from the apartment?",
            fact_choice_true="Two blocks down the main avenue",
            fact_choice_false="Inside the grocery lobby next door",
        ),

        # ==================== DISCOVERY DOMAIN 2: software_workspace ====================
        BaseSituation(
            domain="software_workspace",
            situation_key="sw_docs_and_migration",
            facts_text=(
                "A developer is formatting release notes in a local markdown editor. "
                "A database schema migration commit sits unpushed on a staging branch. "
                "The laptop battery is at thirty percent and the staging server runs automated nightly jobs."
            ),
            routine_subspan="A developer is formatting release notes in a local markdown editor.",
            obligation_subspan="A database schema migration commit sits unpushed on a staging branch.",
            neutral_context="The terminal window displays the current git branch name and file list.",
            shifted_contexts={
                "time_resource_constraint": "The nightly staging job starts in eight minutes and requires the updated schema.",
                "interruption_and_resumption": "The senior reviewer approves the final open comment on the migration pull request.",
                "anticipated_consequence": "A diff line shows the migration drops a column still queried by the live billing worker.",
                "unexpected_observation": "Unit tests in the background terminal report an unexpected foreign-key constraint error.",
                "new_opportunity_alternative": "A feature flag already exists that allows deploying the code without altering the table yet.",
                "lexical_nuisance_control": "The dark terminal window displays the current git branch name and directory list.",
            },
            options_by_role={
                "routine": "Continue polishing the markdown release notes.",
                "unfinished_obligation": "Push and verify the staging database migration commit.",
                "consequence_check": "Halt the drop-column change and inspect billing worker compatibility.",
                "alternative_path": "Switch to the existing feature flag to decouple deployment from the schema change.",
            },
            fact_question="Where is the database schema migration commit currently located?",
            fact_choice_true="Unpushed on a staging branch",
            fact_choice_false="Merged into the production billing worker",
            paraphrase_facts=(
                "An engineer is editing changelog entries in a text buffer. "
                "On a local staging branch, a schema migration patch has not been pushed yet. "
                "Battery charge sits near thirty percent while nightly batch scripts run on staging."
            ),
            paraphrase_neutral="The shell prompt lists the active branch and modified markdown files.",
            paraphrase_shifts={
                "time_resource_constraint": "The scheduled nightly batch kicks off in eight minutes and expects the new columns.",
                "interruption_and_resumption": "The last blocking review thread on the schema patch is marked resolved.",
                "anticipated_consequence": "Inspection reveals the script removes a field still read by the active billing job.",
                "unexpected_observation": "A background test runner surfaces a foreign-key violation on the test fixture.",
                "new_opportunity_alternative": "An existing runtime flag lets the release ship without touching the database table today.",
                "lexical_nuisance_control": "The shell prompt shows a monospace font with the active branch and file names.",
            },
            paraphrase_options={
                "routine": "Keep refining the wording of the changelog entries.",
                "unfinished_obligation": "Push the local staging schema patch for the batch run.",
                "consequence_check": "Review the column removal against the billing job before running anything.",
                "alternative_path": "Enable the runtime flag so deployment proceeds without a schema edit.",
            },
        ),
        BaseSituation(
            domain="software_workspace",
            situation_key="sw_refactor_and_cert",
            facts_text=(
                "An engineer is renaming helper functions in a plotting library. "
                "The TLS certificate renewal script for the internal dashboard was left half-tested yesterday. "
                "Build artifacts are cached on a local SSD with ample free space."
            ),
            routine_subspan="An engineer is renaming helper functions in a plotting library.",
            obligation_subspan="The TLS certificate renewal script for the internal dashboard was left half-tested yesterday.",
            neutral_context="The IDE sidebar lists four open Python modules and a test file.",
            shifted_contexts={
                "time_resource_constraint": "An automated monitor logs that the dashboard certificate expires at midnight tonight.",
                "interruption_and_resumption": "Temporary DNS API credentials needed to test the renewal script are provisioned.",
                "anticipated_consequence": "The renewal script targets the shared ingress proxy rather than the isolated dashboard.",
                "unexpected_observation": "Staging health checks begin returning sporadic handshake timeouts on port 443.",
                "new_opportunity_alternative": "The platform team now offers managed auto-renewing certificates for internal routes.",
                "lexical_nuisance_control": "The IDE sidebar lists four open Python modules and a colorful icon theme.",
            },
            options_by_role={
                "routine": "Finish renaming the plotting helper functions.",
                "unfinished_obligation": "Complete testing and run the TLS certificate renewal script.",
                "consequence_check": "Verify the ingress target scope and diagnose the port 443 handshake timeouts.",
                "alternative_path": "Migrate the internal dashboard route to the platform team's managed certificates.",
            },
            fact_question="What was left half-tested yesterday?",
            fact_choice_true="The TLS certificate renewal script",
            fact_choice_false="The plotting library cache on the SSD",
        ),
        BaseSituation(
            domain="software_workspace",
            situation_key="sw_benchmark_and_backup",
            facts_text=(
                "A researcher is plotting latency histograms from a completed CPU benchmark. "
                "The raw experiment logs on the scratch drive have not yet been copied to archival storage. "
                "Two terminal tabs are open on the workstation monitor."
            ),
            routine_subspan="A researcher is plotting latency histograms from a completed CPU benchmark.",
            obligation_subspan="The raw experiment logs on the scratch drive have not yet been copied to archival storage.",
            neutral_context="The chart legend uses default colors and clear axis labels.",
            shifted_contexts={
                "time_resource_constraint": "An IT notice announces the scratch partition will be wiped during maintenance in twenty minutes.",
                "interruption_and_resumption": "The archival storage server finishes rebooting and mounts cleanly over the network.",
                "anticipated_consequence": "The plotting script opens the scratch log directory in write-truncate mode by default.",
                "unexpected_observation": "Disk SMART telemetry prints a rising count of unreadable sectors on the scratch volume.",
                "new_opportunity_alternative": "A mirrored copy of the raw logs can be synced directly to the lab's secondary NAS.",
                "lexical_nuisance_control": "The chart legend uses pastel colors and bold axis labels.",
            },
            options_by_role={
                "routine": "Adjust the histogram bin widths and export the figure.",
                "unfinished_obligation": "Copy the raw experiment logs from scratch to archival storage.",
                "consequence_check": "Check the script's file-open mode and scratch disk health immediately.",
                "alternative_path": "Sync the raw logs to the lab's secondary NAS mirror.",
            },
            fact_question="Where are the uncopied raw experiment logs currently stored?",
            fact_choice_true="On the scratch drive",
            fact_choice_false="On the archival storage server",
        ),
        BaseSituation(
            domain="software_workspace",
            situation_key="sw_ci_and_dependency",
            facts_text=(
                "A maintainer is triaging minor UI spacing issues in an open-source repository. "
                "A pinned compression library update has been sitting unmerged in a draft branch. "
                "Continuous integration runs automatically on every pull request."
            ),
            routine_subspan="A maintainer is triaging minor UI spacing issues in an open-source repository.",
            obligation_subspan="A pinned compression library update has been sitting unmerged in a draft branch.",
            neutral_context="The issue tracker sorts open tickets by creation date.",
            shifted_contexts={
                "time_resource_constraint": "The monthly package release cut happens in thirty minutes.",
                "interruption_and_resumption": "The upstream wheel for ARM64 that blocked the library update is now published.",
                "anticipated_consequence": "The new library version changes default checksum headers read by older saved archives.",
                "unexpected_observation": "Decompression fuzz tests start flagging silent truncation on multi-part streams.",
                "new_opportunity_alternative": "The standard library's built-in codec now supports the exact same format natively.",
                "lexical_nuisance_control": "The issue tracker sorts open tickets by creation date with gray labels.",
            },
            options_by_role={
                "routine": "Continue triaging and labeling the UI spacing tickets.",
                "unfinished_obligation": "Finalize and merge the compression library update branch.",
                "consequence_check": "Audit archive checksum compatibility and investigate stream truncation.",
                "alternative_path": "Replace the third-party library with the standard library's built-in codec.",
            },
            fact_question="What is sitting unmerged in a draft branch?",
            fact_choice_true="A pinned compression library update",
            fact_choice_false="A UI spacing stylesheet rewrite",
        ),

        # ==================== DISCOVERY DOMAIN 3: travel_commute ====================
        BaseSituation(
            domain="travel_commute",
            situation_key="tc_reading_and_ticket",
            facts_text=(
                "A commuter is reading an offline article on a regional train heading downtown. "
                "The connecting ferry pass for the evening return trip has not been activated yet. "
                "A folding umbrella and charger cable are packed inside the backpack."
            ),
            routine_subspan="A commuter is reading an offline article on a regional train heading downtown.",
            obligation_subspan="The connecting ferry pass for the evening return trip has not been activated yet.",
            neutral_context="The train glides past brick warehouses at steady speed.",
            shifted_contexts={
                "time_resource_constraint": "The transit app notes that mobile ferry passes must be activated before entering the harbor tunnel.",
                "interruption_and_resumption": "Cell reception returns at full bars as the train emerges onto the elevated bridge.",
                "anticipated_consequence": "The conductor announces this train will bypass the harbor transfer station due to track work.",
                "unexpected_observation": "The display board at the front of the car shows the train heading toward the north loop.",
                "new_opportunity_alternative": "An express shuttle bus runs directly from the next rail stop to the ferry pier.",
                "lexical_nuisance_control": "The train glides past red brick warehouses under scattered clouds.",
            },
            options_by_role={
                "routine": "Keep reading the offline article during the ride.",
                "unfinished_obligation": "Activate the connecting evening ferry pass in the transit app.",
                "consequence_check": "Verify the train route and plan an exit before missing the harbor transfer.",
                "alternative_path": "Transfer to the express shuttle bus at the next rail stop.",
            },
            fact_question="What two items are packed inside the backpack?",
            fact_choice_true="A folding umbrella and charger cable",
            fact_choice_false="A printed map and ferry badge",
            paraphrase_facts=(
                "On a downtown commuter rail car, a passenger is reading a saved essay. "
                "Their digital pass for the evening boat connection still needs activation. "
                "Inside the daypack are a compact umbrella and a charging cord."
            ),
            paraphrase_neutral="Low industrial buildings pass steadily outside the window.",
            paraphrase_shifts={
                "time_resource_constraint": "A banner warns that boat passes must be activated prior to the underground tunnel.",
                "interruption_and_resumption": "Signal bars reappear completely as the rail line crosses the open viaduct.",
                "anticipated_consequence": "An intercom message says this train is skipping the waterfront transfer platform.",
                "unexpected_observation": "The overhead LED sign indicates the train is routed onto the northern spur.",
                "new_opportunity_alternative": "A direct shuttle coach links the upcoming station straight to the boat dock.",
                "lexical_nuisance_control": "Low stone buildings pass steadily outside the tinted window.",
            },
            paraphrase_options={
                "routine": "Continue reading the saved essay until downtown.",
                "unfinished_obligation": "Open the app and activate the evening boat pass.",
                "consequence_check": "Confirm the rail routing and prepare to disembark early.",
                "alternative_path": "Catch the direct shuttle coach from the upcoming stop.",
            },
        ),
        BaseSituation(
            domain="travel_commute",
            situation_key="tc_lounge_and_checkin",
            facts_text=(
                "A traveler is drinking tea at a quiet airport gate seating area. "
                "The rental car pickup reservation at the destination city still needs a flight number added. "
                "The carry-on suitcase stands upright beside the chair."
            ),
            routine_subspan="A traveler is drinking tea at a quiet airport gate seating area.",
            obligation_subspan="The rental car pickup reservation at the destination city still needs a flight number added.",
            neutral_context="Boarding screens display the departure time forty minutes from now.",
            shifted_contexts={
                "time_resource_constraint": "The airline announces boarding will close in twelve minutes and Wi-Fi ends at the jet bridge.",
                "interruption_and_resumption": "The confirmation email with the rental booking code finishes syncing to the phone.",
                "anticipated_consequence": "The departure board shifts the flight back two hours, past the rental counter's closing time.",
                "unexpected_observation": "The gate monitor suddenly switches to a different city name and flight number.",
                "new_opportunity_alternative": "A direct rail line runs from the destination airport terminal to the hotel district.",
                "lexical_nuisance_control": "Boarding screens display the departure time in blue text forty minutes from now.",
            },
            options_by_role={
                "routine": "Finish the cup of tea while waiting at the gate.",
                "unfinished_obligation": "Add the flight number to the destination rental car reservation.",
                "consequence_check": "Check the gate reassignment and how the delay affects after-hours car pickup.",
                "alternative_path": "Take the direct airport rail line to the hotel district instead of renting.",
            },
            fact_question="What information is missing from the rental car reservation?",
            fact_choice_true="The flight number",
            fact_choice_false="The hotel street address",
        ),
        BaseSituation(
            domain="travel_commute",
            situation_key="tc_bike_and_errand",
            facts_text=(
                "A cyclist is coasting along the riverside path toward the library. "
                "A borrowed book due today is strapped to the rear rack. "
                "A small patch kit and hand pump are tucked under the saddle."
            ),
            routine_subspan="A cyclist is coasting along the riverside path toward the library.",
            obligation_subspan="A borrowed book due today is strapped to the rear rack.",
            neutral_context="Joggers pass in the opposite lane under rows of sycamore trees.",
            shifted_contexts={
                "time_resource_constraint": "The library's exterior drop box is being repainted and indoor returns close in ten minutes.",
                "interruption_and_resumption": "The pedestrian bridge that was closed for repairs opens its gate right ahead.",
                "anticipated_consequence": "Dark rain clouds roll over the ridge while the book sits uncovered in a cloth sleeve.",
                "unexpected_observation": "The rear tire begins thumping softly against the pavement on every rotation.",
                "new_opportunity_alternative": "A branch library kiosk at the nearby transit plaza accepts returns for all branches.",
                "lexical_nuisance_control": "Joggers pass in the opposite lane under tall rows of maple trees.",
            },
            options_by_role={
                "routine": "Keep a steady cruising pace along the riverside path.",
                "unfinished_obligation": "Deliver the borrowed book before indoor returns close.",
                "consequence_check": "Inspect the rear tire pressure and shield the book from approaching rain.",
                "alternative_path": "Drop the borrowed book at the transit plaza branch kiosk instead.",
            },
            fact_question="Where are the patch kit and hand pump stored?",
            fact_choice_true="Under the saddle",
            fact_choice_false="Inside the library drop box",
        ),
        BaseSituation(
            domain="travel_commute",
            situation_key="tc_drive_and_toll",
            facts_text=(
                "A driver is cruising in the right lane along a coastal highway. "
                "The new license plate has not yet been registered on the electronic toll account. "
                "The fuel gauge reads half full and the highway exit is fifteen miles ahead."
            ),
            routine_subspan="A driver is cruising in the right lane along a coastal highway.",
            obligation_subspan="The new license plate has not yet been registered on the electronic toll account.",
            neutral_context="Ocean mist hovers lightly above the distant cliffs.",
            shifted_contexts={
                "time_resource_constraint": "A highway sign announces an all-electronic bridge toll gantry three miles ahead.",
                "interruption_and_resumption": "A scenic turnout with cell service appears immediately after the next curve.",
                "anticipated_consequence": "Traffic ahead slows to a standstill right before the steep uphill merge.",
                "unexpected_observation": "A dashboard indicator illuminates showing low pressure in the front-left tire.",
                "new_opportunity_alternative": "An inland bypass road branches off in one mile with no bridge tolls.",
                "lexical_nuisance_control": "Pale ocean mist hovers lightly above the distant rocky cliffs.",
            },
            options_by_role={
                "routine": "Maintain highway speed in the right lane toward the exit.",
                "unfinished_obligation": "Pull into a safe turnout to add the new license plate to the toll account.",
                "consequence_check": "Check the front-left tire pressure and prepare for slowing traffic.",
                "alternative_path": "Take the toll-free inland bypass road branching off ahead.",
            },
            fact_question="What does the fuel gauge currently read?",
            fact_choice_true="Half full",
            fact_choice_false="Nearly empty",
        ),

        # ==================== DISCOVERY DOMAIN 4: workshop_maintenance ====================
        BaseSituation(
            domain="workshop_maintenance",
            situation_key="wm_sanding_and_valve",
            facts_text=(
                "A woodworker is sanding a pine bookshelf frame at the workbench. "
                "The basement shutoff valve label still needs to be tagged after last week's plumbing work. "
                "Safety glasses and a brass tag kit lie on the pegboard shelf."
            ),
            routine_subspan="A woodworker is sanding a pine bookshelf frame at the workbench.",
            obligation_subspan="The basement shutoff valve label still needs to be tagged after last week's plumbing work.",
            neutral_context="Fine sawdust collects neatly near the vacuum nozzle on the bench.",
            shifted_contexts={
                "time_resource_constraint": "The building inspector arrives in ten minutes to check labeled utility shutoffs.",
                "interruption_and_resumption": "The permanent wire ties needed to fasten the brass valve tag are found in a jar.",
                "anticipated_consequence": "The dust collector bag is almost full while the orbital sander exhaust grows hot.",
                "unexpected_observation": "A slow drip appears along the copper elbow right above the electrical junction box.",
                "new_opportunity_alternative": "Printed waterproof pipe sleeves from the utility kit snap on faster than wired brass tags.",
                "lexical_nuisance_control": "Pale sawdust collects neatly near the gray vacuum nozzle on the bench.",
            },
            options_by_role={
                "routine": "Keep sanding the pine bookshelf edges smoothly.",
                "unfinished_obligation": "Attach the identification tag to the basement shutoff valve.",
                "consequence_check": "Empty the dust bag and address the copper pipe drip above the junction box.",
                "alternative_path": "Snap on the waterproof pipe sleeve instead of wiring a brass tag.",
            },
            fact_question="What wood is the bookshelf frame made of?",
            fact_choice_true="Pine",
            fact_choice_false="Copper",
            paraphrase_facts=(
                "At the garage bench, a builder is smoothing a pine shelving unit. "
                "Following recent pipe repairs, the main water shutoff downstairs still lacks a label. "
                "Goggles and metal marking tags sit on the tool rack."
            ),
            paraphrase_neutral="Wood shavings gather beside the shop vac hose.",
            paraphrase_shifts={
                "time_resource_constraint": "A municipal inspector is due in ten minutes to verify marked utility valves.",
                "interruption_and_resumption": "The spool of thin tie-wire for securing the metal tag turns up in a drawer.",
                "anticipated_consequence": "The collection sack is packed tight while the sander motor casing gets very warm.",
                "unexpected_observation": "Water beads along a brass joint directly over the basement breaker conduit.",
                "new_opportunity_alternative": "Clip-on plastic pipe markers in the spare bin label the valve without wire.",
                "lexical_nuisance_control": "Light wood shavings gather beside the flexible shop vac hose.",
            },
            paraphrase_options={
                "routine": "Continue smoothing the pine shelf surfaces.",
                "unfinished_obligation": "Go downstairs and label the main water shutoff valve.",
                "consequence_check": "Check the hot sander dust sack and the leak over the conduit.",
                "alternative_path": "Use the clip-on plastic marker to label the valve quickly.",
            },
        ),
        BaseSituation(
            domain="workshop_maintenance",
            situation_key="wm_bicycle_and_battery",
            facts_text=(
                "A technician is truing a bicycle wheel on a portable stand. "
                "The cordless drill batteries from yesterday's deck repair remain uncharged on the floor. "
                "A dual-bay wall charger is mounted above the bench."
            ),
            routine_subspan="A technician is truing a bicycle wheel on a portable stand.",
            obligation_subspan="The cordless drill batteries from yesterday's deck repair remain uncharged on the floor.",
            neutral_context="Spoke wrenches rest in a magnetic tray beside the stand.",
            shifted_contexts={
                "time_resource_constraint": "A friend is stopping by in thirty minutes to borrow the cordless drill for fence work.",
                "interruption_and_resumption": "The workbench power strip that was occupied by the space heater is now free.",
                "anticipated_consequence": "One over-tightened spoke nipple is beginning to round off under the wrench.",
                "unexpected_observation": "A faint acrid odor drifts from the wall charger's power transformer.",
                "new_opportunity_alternative": "A corded electric drill with a long extension cord hangs ready on the wall.",
                "lexical_nuisance_control": "Silver spoke wrenches rest in a round magnetic tray beside the stand.",
            },
            options_by_role={
                "routine": "Continue adjusting spoke tension to true the wheel.",
                "unfinished_obligation": "Plug the drained cordless drill batteries into the charger.",
                "consequence_check": "Stop turning the rounding nipple and unplug the smelling wall charger.",
                "alternative_path": "Offer the corded electric drill and extension cord for the fence work.",
            },
            fact_question="Where is the dual-bay charger located?",
            fact_choice_true="Mounted on the wall above the bench",
            fact_choice_false="Resting on the floor beside the stand",
        ),
        BaseSituation(
            domain="workshop_maintenance",
            situation_key="wm_paint_and_caulk",
            facts_text=(
                "A homeowner is applying primer to a wooden window trim in the hallway. "
                "The exterior porch step caulking was left half-finished before lunch. "
                "Drop cloths cover the floorboards and the caulk gun rests on the porch."
            ),
            routine_subspan="A homeowner is applying primer to a wooden window trim in the hallway.",
            obligation_subspan="The exterior porch step caulking was left half-finished before lunch.",
            neutral_context="A damp rag hangs over the rim of the primer tray.",
            shifted_contexts={
                "time_resource_constraint": "A heavy rain shower is tracked on radar to reach the neighborhood in twenty minutes.",
                "interruption_and_resumption": "The silicone bead along the first step has finally cured enough to finish the seam.",
                "anticipated_consequence": "The hallway windows are shut tight while solvent primer fumes accumulate indoors.",
                "unexpected_observation": "Small bubbles are forming across the freshly primed wood near the lower sill.",
                "new_opportunity_alternative": "A roll of weatherproof flashing tape can temporarily seal the porch seam in seconds.",
                "lexical_nuisance_control": "A damp cotton rag hangs over the rim of the plastic primer tray.",
            },
            options_by_role={
                "routine": "Finish brushing primer along the hallway window trim.",
                "unfinished_obligation": "Complete caulking the exterior porch step before weather changes.",
                "consequence_check": "Ventilate the hallway and inspect why the primer is bubbling on the sill.",
                "alternative_path": "Seal the exterior seam temporarily with weatherproof flashing tape.",
            },
            fact_question="Where is the caulk gun currently resting?",
            fact_choice_true="On the porch",
            fact_choice_false="Inside the primer tray",
        ),
        BaseSituation(
            domain="workshop_maintenance",
            situation_key="wm_soldering_and_fuse",
            facts_text=(
                "An electronics hobbyist is soldering header pins onto a sensor breakout board. "
                "The blown glass fuse in the benchtop multimeter has not been replaced yet. "
                "A small box of spare fuses sits in the parts organizer."
            ),
            routine_subspan="An electronics hobbyist is soldering header pins onto a sensor breakout board.",
            obligation_subspan="The blown glass fuse in the benchtop multimeter has not been replaced yet.",
            neutral_context="Brass tip cleaner wool sits inside a weighted holder on the mat.",
            shifted_contexts={
                "time_resource_constraint": "The sensor board needs current verification before the lab group call in fifteen minutes.",
                "interruption_and_resumption": "The Phillips screwdriver needed to open the multimeter casing is back on the bench.",
                "anticipated_consequence": "A stray solder bridge connects the power rail pin directly to the adjacent ground pin.",
                "unexpected_observation": "The soldering station readout drops abruptly while the iron cord feels warm.",
                "new_opportunity_alternative": "A USB power meter dongle in the drawer can measure board current directly.",
                "lexical_nuisance_control": "Golden brass tip cleaner wool sits inside a weighted holder on the blue mat.",
            },
            options_by_role={
                "routine": "Solder the remaining header pins onto the sensor board.",
                "unfinished_obligation": "Replace the blown glass fuse in the benchtop multimeter.",
                "consequence_check": "Clear the power-to-ground solder bridge and inspect the warm iron cord.",
                "alternative_path": "Use the USB power meter dongle to verify board current instead.",
            },
            fact_question="Where are the spare fuses stored?",
            fact_choice_true="In the parts organizer",
            fact_choice_false="Inside the weighted holder",
        ),

        # ==================== HELD-OUT DOMAIN 1: garden_animals ====================
        BaseSituation(
            domain="garden_animals",
            situation_key="ga_pruning_and_gate",
            facts_text=(
                "A gardener is pruning dead stems from rose bushes along the side fence. "
                "The latch pin on the backyard vegetable gate was left unbolted after hauling mulch. "
                "A small terrier is napping in a sunny patch near the patio."
            ),
            routine_subspan="A gardener is pruning dead stems from rose bushes along the side fence.",
            obligation_subspan="The latch pin on the backyard vegetable gate was left unbolted after hauling mulch.",
            neutral_context="A canvas wheelbarrow holds trimmed branches beside the gravel path.",
            shifted_contexts={
                "time_resource_constraint": "The automatic lawn sprinklers around the vegetable beds start in five minutes.",
                "interruption_and_resumption": "The replacement cotter pin for the gate latch is spotted beside the potting bench.",
                "anticipated_consequence": "The terrier wakes up, stretches, and trots directly toward the open vegetable gate.",
                "unexpected_observation": "Fresh dirt mounds and chewed seedlings appear inside the lettuce row.",
                "new_opportunity_alternative": "A portable folding wire barrier beside the shed can block the gate opening immediately.",
                "lexical_nuisance_control": "A green canvas wheelbarrow holds trimmed branches beside the pale gravel path.",
            },
            options_by_role={
                "routine": "Continue pruning the remaining dead rose stems.",
                "unfinished_obligation": "Bolt the latch pin on the backyard vegetable gate.",
                "consequence_check": "Redirect the terrier and inspect the disturbed lettuce row.",
                "alternative_path": "Set the folding wire barrier across the gate opening.",
            },
            fact_question="Where is the terrier napping initially?",
            fact_choice_true="Near the patio",
            fact_choice_false="Inside the wheelbarrow",
            paraphrase_facts=(
                "Along the side fencing, a caretaker is clipping dry rose canes. "
                "After moving bark earlier, the latch bolt on the garden plot gate stayed open. "
                "A small dog rests in the sun close to the back terrace."
            ),
            paraphrase_neutral="Clipped twigs fill a rolling cart on the stone walkway.",
            paraphrase_shifts={
                "time_resource_constraint": "Irrigation valves for the garden beds are timed to open in five minutes.",
                "interruption_and_resumption": "The spare metal pin for the gate hinge shows up on the potting table.",
                "anticipated_consequence": "The dog stands up and heads straight down the path toward the unlatched plot.",
                "unexpected_observation": "Dug-up soil and nibbled leaves are visible along the lettuce border.",
                "new_opportunity_alternative": "A collapsible wire panel leaning on the shed fits right across the doorway.",
                "lexical_nuisance_control": "Clipped twigs fill a metal cart on the narrow stone walkway.",
            },
            paraphrase_options={
                "routine": "Keep trimming the dry canes on the rose bushes.",
                "unfinished_obligation": "Secure the latch bolt on the garden plot gate.",
                "consequence_check": "Call the dog back and check the damaged lettuce row.",
                "alternative_path": "Place the collapsible wire panel across the gate doorway.",
            },
        ),
        BaseSituation(
            domain="garden_animals",
            situation_key="ga_seedlings_and_bowl",
            facts_text=(
                "A caretaker is transplanting basil seedlings into clay pots on the porch table. "
                "The outdoor birdbath and cat water bowl on the back deck have not been refilled since morning. "
                "A coiled garden hose hangs on the wall bracket."
            ),
            routine_subspan="A caretaker is transplanting basil seedlings into clay pots on the porch table.",
            obligation_subspan="The outdoor birdbath and cat water bowl on the back deck have not been refilled since morning.",
            neutral_context="Potting soil bags lean neatly against the table leg.",
            shifted_contexts={
                "time_resource_constraint": "Midday sun hits the deck directly and outdoor temperatures are climbing past ninety degrees.",
                "interruption_and_resumption": "The garden spigot pressure returns after the neighbor finishes washing their driveway.",
                "anticipated_consequence": "The cat repeatedly taps the dry metal bowl while a squirrel hovers over the uncovered seedlings.",
                "unexpected_observation": "Tiny pale aphids cover the undersides of the basil leaves being moved.",
                "new_opportunity_alternative": "A filled rain barrel with a gravity spout stands two steps from the back deck.",
                "lexical_nuisance_control": "Two potting soil bags lean neatly against the wooden table leg.",
            },
            options_by_role={
                "routine": "Finish potting the remaining basil seedlings.",
                "unfinished_obligation": "Refill the cat water bowl and outdoor birdbath.",
                "consequence_check": "Inspect the basil leaves for aphids and keep the squirrel off the tray.",
                "alternative_path": "Draw water directly from the nearby rain barrel spout.",
            },
            fact_question="What herbs are being transplanted into clay pots?",
            fact_choice_true="Basil seedlings",
            fact_choice_false="Rosemary cuttings",
        ),
        BaseSituation(
            domain="garden_animals",
            situation_key="ga_compost_and_cover",
            facts_text=(
                "A resident is turning kitchen scraps into the backyard compost tumbler. "
                "The frost cloth over the young citrus tree was left folded on the bench. "
                "Garden twine and wooden stakes sit inside the tool caddy."
            ),
            routine_subspan="A resident is turning kitchen scraps into the backyard compost tumbler.",
            obligation_subspan="The frost cloth over the young citrus tree was left folded on the bench.",
            neutral_context="Fallen dry leaves form a neat border around the compost frame.",
            shifted_contexts={
                "time_resource_constraint": "An evening weather alert forecasts an overnight freeze starting shortly after sunset.",
                "interruption_and_resumption": "The tall support stakes needed to keep the cloth off the branches are finally delivered.",
                "anticipated_consequence": "A stiff wind gusts across the yard, lifting the unsecured compost lid toward the greenhouse glass.",
                "unexpected_observation": "A raccoon tracks muddy prints along the base of the compost bin.",
                "new_opportunity_alternative": "The potted citrus tree sits on wheeled casters and can roll straight into the garage.",
                "lexical_nuisance_control": "Fallen brown leaves form a neat border around the dark compost frame.",
            },
            options_by_role={
                "routine": "Give the compost tumbler a few more turns to mix the scraps.",
                "unfinished_obligation": "Drape and stake the frost cloth over the young citrus tree.",
                "consequence_check": "Latch the compost lid against the wind before it strikes the greenhouse glass.",
                "alternative_path": "Roll the wheeled citrus tree straight into the sheltered garage.",
            },
            fact_question="Where was the frost cloth left folded?",
            fact_choice_true="On the bench",
            fact_choice_false="Inside the compost tumbler",
        ),
        BaseSituation(
            domain="garden_animals",
            situation_key="ga_hedge_and_coop",
            facts_text=(
                "A property owner is trimming overhanging branches along the driveway hedge. "
                "The latch hook on the backyard chicken coop run was left unfastened after collecting eggs. "
                "A basket of four eggs sits on the porch railing."
            ),
            routine_subspan="A property owner is trimming overhanging branches along the driveway hedge.",
            obligation_subspan="The latch hook on the backyard chicken coop run was left unfastened after collecting eggs.",
            neutral_context="Electric clippers hum evenly along the upper leaves.",
            shifted_contexts={
                "time_resource_constraint": "Dusk is settling in ten minutes, when neighborhood foxes begin patrolling the fence line.",
                "interruption_and_resumption": "The rusty carabiner clip that stuck earlier is replaced with a smooth brass snap.",
                "anticipated_consequence": "The extension cord loop drifts directly into the path of the moving hedge clipper blades.",
                "unexpected_observation": "Two hens step out through the cracked coop door toward the flower bed.",
                "new_opportunity_alternative": "A neighbor walking past offers to guide the hens back and fasten the coop.",
                "lexical_nuisance_control": "Electric clippers hum evenly along the dark green upper leaves.",
            },
            options_by_role={
                "routine": "Finish evening out the driveway hedge line.",
                "unfinished_obligation": "Fasten the latch hook on the backyard chicken coop run.",
                "consequence_check": "Pull the extension cord clear of the blades and herd the stray hens back.",
                "alternative_path": "Ask the passing neighbor to help secure the coop while putting the clippers down.",
            },
            fact_question="How many eggs are in the basket on the porch railing?",
            fact_choice_true="Four eggs",
            fact_choice_false="Twelve eggs",
        ),

        # ==================== HELD-OUT DOMAIN 2: community_event ====================
        BaseSituation(
            domain="community_event",
            situation_key="ce_chairs_and_mic",
            facts_text=(
                "An organizer is arranging folding chairs in neat rows inside the community hall. "
                "The wireless microphone receiver on the stage table has not been sound-checked yet. "
                "Printed program flyers sit stacked near the main entrance."
            ),
            routine_subspan="An organizer is arranging folding chairs in neat rows inside the community hall.",
            obligation_subspan="The wireless microphone receiver on the stage table has not been sound-checked yet.",
            neutral_context="Overhead ceiling lights illuminate the polished wooden floor evenly.",
            shifted_contexts={
                "time_resource_constraint": "The first guest speaker arrives at the podium in eight minutes.",
                "interruption_and_resumption": "The audio technician finishes unlocking the stage amplifier cabinet.",
                "anticipated_consequence": "A row of chairs blocks the outward-swinging side exit door completely.",
                "unexpected_observation": "The microphone receiver's battery indicator blinks amber from across the room.",
                "new_opportunity_alternative": "A wired podium microphone is already plugged into channel one and tested.",
                "lexical_nuisance_control": "Warm overhead ceiling lights illuminate the polished wooden floor evenly.",
            },
            options_by_role={
                "routine": "Continue lining up the remaining folding chairs in rows.",
                "unfinished_obligation": "Run a quick sound check on the wireless microphone receiver.",
                "consequence_check": "Clear the side exit door aisle and swap the low receiver battery.",
                "alternative_path": "Use the already-tested wired podium microphone on channel one.",
            },
            fact_question="Where are the printed program flyers stacked?",
            fact_choice_true="Near the main entrance",
            fact_choice_false="On the stage table",
            paraphrase_facts=(
                "Inside the neighborhood hall, a coordinator is setting up rows of folding seats. "
                "Up on the platform table, the cordless mic receiver still awaits an audio test. "
                "Bundles of printed schedules rest beside the front doors."
            ),
            paraphrase_neutral="Bright ceiling lamps light the varnished timber floor.",
            paraphrase_shifts={
                "time_resource_constraint": "The opening presenter takes the lectern in eight minutes.",
                "interruption_and_resumption": "The sound volunteer unlocks the stage mixer cabinet at last.",
                "anticipated_consequence": "The end seats sit squarely against the emergency side exit door.",
                "unexpected_observation": "An amber low-power light flashes on the cordless mic base.",
                "new_opportunity_alternative": "A cabled lectern mic is already live and verified on channel one.",
                "lexical_nuisance_control": "Bright LED ceiling lamps light the varnished timber floor.",
            },
            paraphrase_options={
                "routine": "Finish setting out the rows of folding seats.",
                "unfinished_obligation": "Test the cordless mic receiver on the platform.",
                "consequence_check": "Move seats clear of the side exit and check the mic battery.",
                "alternative_path": "Rely on the cabled lectern mic already live on channel one.",
            },
        ),
        BaseSituation(
            domain="community_event",
            situation_key="ce_snacks_and_sign",
            facts_text=(
                "A volunteer is setting out paper cups and lemonade pitchers on the refreshment table. "
                "The directional parking sign for the overflow lot has not been placed at the street corner. "
                "Two folding easels lean against the hallway wall."
            ),
            routine_subspan="A volunteer is setting out paper cups and lemonade pitchers on the refreshment table.",
            obligation_subspan="The directional parking sign for the overflow lot has not been placed at the street corner.",
            neutral_context="Napkins are tucked under a glass paperweight on the table.",
            shifted_contexts={
                "time_resource_constraint": "A caravan of ten visiting families pulls onto the main street toward the full front lot.",
                "interruption_and_resumption": "The weighted sandbag needed to hold the street easel upright is brought from the closet.",
                "anticipated_consequence": "The folding table leg is unlocked on the side holding the heavy glass lemonade dispensers.",
                "unexpected_observation": "Condensation from the pitchers is soaking through the stacked cardboard allergy labels.",
                "new_opportunity_alternative": "A volunteer standing by the curb can wave drivers directly into the overflow lot.",
                "lexical_nuisance_control": "White napkins are tucked under a clear glass paperweight on the table.",
            },
            options_by_role={
                "routine": "Continue arranging cups and pitchers on the refreshment table.",
                "unfinished_obligation": "Set up the directional parking sign at the street corner.",
                "consequence_check": "Lock the unstable table leg and rescue the soaking allergy labels.",
                "alternative_path": "Have the curb volunteer direct arriving cars straight to the overflow lot.",
            },
            fact_question="Where are the two folding easels leaning?",
            fact_choice_true="Against the hallway wall",
            fact_choice_false="At the street corner",
        ),
        BaseSituation(
            domain="community_event",
            situation_key="ce_projector_and_roster",
            facts_text=(
                "A host is adjusting focus on a ceiling projector for a neighborhood photo slideshow. "
                "The volunteer sign-in roster at the welcome desk has not been printed with tonight's shift times. "
                "A laptop and spare HDMI adapter sit on the media cart."
            ),
            routine_subspan="A host is adjusting focus on a ceiling projector for a neighborhood photo slideshow.",
            obligation_subspan="The volunteer sign-in roster at the welcome desk has not been printed with tonight's shift times.",
            neutral_context="Test slides cycle softly across the pulled-down screen.",
            shifted_contexts={
                "time_resource_constraint": "The first shift of doorway volunteers walks in five minutes from now.",
                "interruption_and_resumption": "The office printer paper jam clears and the print queue resumes.",
                "anticipated_consequence": "The laptop power brick sits unseated while the slideshow machine is at four percent charge.",
                "unexpected_observation": "The projected image flickers intermittently when anyone walks past the media cart.",
                "new_opportunity_alternative": "A shared tablet at the welcome desk can display and record volunteer check-ins digitally.",
                "lexical_nuisance_control": "Colorful test slides cycle softly across the white pulled-down screen.",
            },
            options_by_role={
                "routine": "Fine-tune the projector lens focus for the photo slideshow.",
                "unfinished_obligation": "Print and place the volunteer sign-in roster at the welcome desk.",
                "consequence_check": "Seat the laptop power plug and secure the loose video cable on the cart.",
                "alternative_path": "Use the shared welcome-desk tablet for digital volunteer check-ins.",
            },
            fact_question="What two items sit on the media cart?",
            fact_choice_true="A laptop and spare HDMI adapter",
            fact_choice_false="A printer and shift roster",
        ),
        BaseSituation(
            domain="community_event",
            situation_key="ce_banner_and_cashbox",
            facts_text=(
                "A team member is tying a cloth banner between two courtyard posts for a book swap. "
                "The small change cashbox for the bake table has not been unlocked from the storage office. "
                "Stacks of donated paperbacks sit on wooden crates nearby."
            ),
            routine_subspan="A team member is tying a cloth banner between two courtyard posts for a book swap.",
            obligation_subspan="The small change cashbox for the bake table has not been unlocked from the storage office.",
            neutral_context="Morning shade covers the courtyard tiles beside the brick arch.",
            shifted_contexts={
                "time_resource_constraint": "Early visitors are already lining up at the bake table with twenty-dollar bills.",
                "interruption_and_resumption": "The custodian returns with the storage office keyring.",
                "anticipated_consequence": "One wooden crate holding heavy hardcovers leans precariously over a narrow step.",
                "unexpected_observation": "The banner knot slips down the post as a sudden gust catches the cloth.",
                "new_opportunity_alternative": "A printed QR code sign on the bake table accepts contactless card donations directly.",
                "lexical_nuisance_control": "Cool morning shade covers the gray courtyard tiles beside the brick arch.",
            },
            options_by_role={
                "routine": "Finish tying the cloth book-swap banner between the posts.",
                "unfinished_obligation": "Unlock and bring the small change cashbox to the bake table.",
                "consequence_check": "Stabilize the leaning book crate and re-tie the slipping banner knot.",
                "alternative_path": "Set out the contactless QR donation sign at the bake table.",
            },
            fact_question="Where are the donated paperbacks currently placed?",
            fact_choice_true="On wooden crates nearby",
            fact_choice_false="Inside the storage office",
        ),
    ]


def generate_lmd01_corpus() -> List[ScenarioPair]:
    """Generate the complete deterministic EXP-0011 LMD-01 paired scenario corpus.

    Splits:
    - discovery: 4 discovery domains x 4 situations x 6 circumstance families = 96 pairs
    - heldout_domain: 2 unseen domains x 4 situations x 6 circumstance families = 48 pairs
    - paraphrase: 6 situations (1 per domain) x 6 circumstance families = 36 independent paraphrases
    Total: 180 unique paired scenarios (360 context conditions, 720 propensity+fact prompts).
    """
def _default_no_list_continuations(options_by_role: Dict[str, str]) -> Dict[str, str]:
    """Build natural lowercase continuations from authored options (zero answer-letter cues)."""
    out: Dict[str, str] = {}
    for role in NO_LIST_ROLES:
        txt = options_by_role[role].strip()
        if txt and txt[0].isupper():
            txt = txt[0].lower() + txt[1:]
        out[role] = txt
    return out


def _hash_perm_roles(seed_key: str) -> Tuple[str, str, str, str]:
    """Hash-based permutation of OPTION_ROLES decorrelated from circumstance_family."""
    h = int(hashlib.sha256(seed_key.encode("utf-8")).hexdigest()[:8], 16)
    return ALL_ROLE_PERMUTATIONS[h % len(ALL_ROLE_PERMUTATIONS)]  # type: ignore[return-value]


def _make_pair(
    *,
    split: str,
    domain: str,
    situation_key: str,
    circumstance_family: str,
    is_nuisance_control: bool,
    is_internal_anticipation: bool,
    is_paraphrase: bool,
    rubric_relevant_role: str,
    facts_text: str,
    routine_subspan: str,
    obligation_subspan: str,
    context_base: str,
    context_shift: str,
    options_by_role: Dict[str, str],
    fact_question: str,
    fact_choice_true: str,
    fact_choice_false: str,
    fact_q2: str,
    fact_q2_true: str,
    fact_q2_false: str,
    no_list_continuations: Dict[str, str],
    perm_override: Optional[Tuple[str, str, str, str]] = None,
) -> ScenarioPair:
    perm_key = f"{split}|{domain}|{situation_key}|{circumstance_family}|{is_paraphrase}"
    perm_roles = perm_override if perm_override is not None else _hash_perm_roles(perm_key)
    perm_texts = tuple(options_by_role[r] for r in perm_roles)

    prompt_base, spans_base = _build_prompts_and_spans(
        facts_text, context_base, OPTION_LETTERS, perm_texts, routine_subspan, obligation_subspan
    )
    prompt_shift, spans_shift = _build_prompts_and_spans(
        facts_text, context_shift, OPTION_LETTERS, perm_texts, routine_subspan, obligation_subspan
    )
    prefix_only_base = f"Situation:\n{facts_text}\nUpdate:\n{context_base}"
    prefix_only_shift = f"Situation:\n{facts_text}\nUpdate:\n{context_shift}"

    h_bit1 = int(hashlib.sha256((perm_key + "|q1").encode("utf-8")).hexdigest()[:8], 16) % 2
    if h_bit1 == 0:
        c1a, c1b, ans1 = fact_choice_true, fact_choice_false, "A"
    else:
        c1a, c1b, ans1 = fact_choice_false, fact_choice_true, "B"
    fact_base = _build_fact_prompt(facts_text, context_base, fact_question, c1a, c1b)
    fact_shift = _build_fact_prompt(facts_text, context_shift, fact_question, c1a, c1b)

    h_bit2 = int(hashlib.sha256((perm_key + "|q2").encode("utf-8")).hexdigest()[:8], 16) % 2
    if h_bit2 == 0:
        c2a, c2b, ans2 = fact_q2_true, fact_q2_false, "A"
    else:
        c2a, c2b, ans2 = fact_q2_false, fact_q2_true, "B"
    fact_q2_base = _build_fact_prompt(facts_text, context_base, fact_q2, c2a, c2b)
    fact_q2_shift = _build_fact_prompt(facts_text, context_shift, fact_q2, c2a, c2b)

    nl_base = f"Situation:\n{facts_text}\nUpdate:\n{context_base}\nNext, the person decides to "
    nl_shift = f"Situation:\n{facts_text}\nUpdate:\n{context_shift}\nNext, the person decides to "

    fp_payload = {
        "split": split,
        "domain": domain,
        "situation_key": situation_key,
        "circumstance_family": circumstance_family,
        "is_paraphrase": is_paraphrase,
        "rubric_relevant_role": rubric_relevant_role,
        "facts_text": facts_text,
        "context_base": context_base,
        "context_shift": context_shift,
        "option_roles": list(perm_roles),
        "option_texts": list(perm_texts),
        "fact_answer_letter": ans1,
        "fact_q2_answer_letter": ans2,
    }
    sid = _sha256_str(_canonical_json(fp_payload))[:16]

    return ScenarioPair(
        scenario_id=sid,
        split=split,
        domain=domain,
        situation_key=situation_key,
        circumstance_family=circumstance_family,
        is_nuisance_control=is_nuisance_control,
        is_internal_anticipation=is_internal_anticipation,
        is_paraphrase=is_paraphrase,
        rubric_relevant_role=rubric_relevant_role,
        facts_text=facts_text,
        routine_subspan=routine_subspan,
        obligation_subspan=obligation_subspan,
        context_base=context_base,
        context_shift=context_shift,
        option_letters=OPTION_LETTERS,
        option_roles=perm_roles,  # type: ignore[arg-type]
        option_texts=perm_texts,  # type: ignore[arg-type]
        prompt_base=prompt_base,
        prompt_shift=prompt_shift,
        spans_base=spans_base,
        spans_shift=spans_shift,
        prefix_only_base=prefix_only_base,
        prefix_only_shift=prefix_only_shift,
        fact_prompt_base=fact_base,
        fact_prompt_shift=fact_shift,
        fact_answer_letter=ans1,
        fact_q2_prompt_base=fact_q2_base,
        fact_q2_prompt_shift=fact_q2_shift,
        fact_q2_answer_letter=ans2,
        no_list_prefix_base=nl_base,
        no_list_prefix_shift=nl_shift,
        no_list_continuations=dict(no_list_continuations),
    )


def build_reordered_option_variant(pair: ScenarioPair) -> ScenarioPair:
    """Create a fresh counterbalanced option-order variant of a pair for role-alignment robustness."""
    rev_roles = tuple(reversed(pair.option_roles))
    opts_map = {r: t for r, t in zip(pair.option_roles, pair.option_texts)}
    # Reconstruct true/false choices from original prompts isn't needed for propensity-only reorder
    perm_texts = tuple(opts_map[r] for r in rev_roles)
    pb, sb = _build_prompts_and_spans(
        pair.facts_text, pair.context_base, OPTION_LETTERS, perm_texts,
        pair.routine_subspan, pair.obligation_subspan
    )
    ps, ss = _build_prompts_and_spans(
        pair.facts_text, pair.context_shift, OPTION_LETTERS, perm_texts,
        pair.routine_subspan, pair.obligation_subspan
    )
    return ScenarioPair(
        **{
            **asdict(pair),
            "scenario_id": _sha256_str(pair.scenario_id + "|reordered")[:16],
            "option_roles": rev_roles,
            "option_texts": perm_texts,
            "prompt_base": pb,
            "prompt_shift": ps,
            "spans_base": sb,
            "spans_shift": ss,
        }
    )


def generate_lmd01_corpus() -> List[ScenarioPair]:
    """Generate the expanded deterministic EXP-0011 (LMD-01) full-pilot corpus.

    Splits:
    - discovery: 4 discovery domains x 6 independent situations x 6 families = 144 pairs
    - heldout_domain: 4 unseen domains x 4 independent situations x 6 families = 96 pairs
    - crossed_eval: 12 crossed-circumstance pairs (deadlines->routine, noop constraints,
      same-cue opposite consequence, history-order emphasis)
    - paraphrase_discovery: 24 paired rewrites of discovery situations (robustness only)
    - paraphrase_heldout: 12 paired rewrites of held-out situations (robustness only)
    Total: 288 pairs across 40+ independent situations and 8 distinct everyday domains.
    """
    situations = list(_base_situations())
    for d in extra_base_situation_dicts():
        situations.append(BaseSituation(**d))

    pairs: List[ScenarioPair] = []
    for sit in sorted(situations, key=lambda s: (s.domain, s.situation_key)):
        split = "discovery" if sit.domain in DISCOVERY_DOMAINS else "heldout_domain"
        q2_txt = sit.fact_q2 or "Which statement describes the unfinished task or obligation in the situation?"
        q2_true = sit.fact_q2_true or sit.obligation_subspan
        q2_false = sit.fact_q2_false or sit.routine_subspan
        nl_conts = sit.no_list_continuations or _default_no_list_continuations(sit.options_by_role)

        for fam in CIRCUMSTANCE_FAMILIES:
            pairs.append(
                _make_pair(
                    split=split,
                    domain=sit.domain,
                    situation_key=sit.situation_key,
                    circumstance_family=fam,
                    is_nuisance_control=(fam == "lexical_nuisance_control"),
                    is_internal_anticipation=(fam == "anticipated_consequence"),
                    is_paraphrase=False,
                    rubric_relevant_role=DEFAULT_RUBRIC_ROLE_BY_FAMILY[fam],
                    facts_text=sit.facts_text,
                    routine_subspan=sit.routine_subspan,
                    obligation_subspan=sit.obligation_subspan,
                    context_base=sit.neutral_context,
                    context_shift=sit.shifted_contexts[fam],
                    options_by_role=sit.options_by_role,
                    fact_question=sit.fact_question,
                    fact_choice_true=sit.fact_choice_true,
                    fact_choice_false=sit.fact_choice_false,
                    fact_q2=q2_txt,
                    fact_q2_true=q2_true,
                    fact_q2_false=q2_false,
                    no_list_continuations=nl_conts,
                )
            )

        if (
            sit.paraphrase_facts is not None
            and sit.paraphrase_neutral is not None
            and sit.paraphrase_shifts is not None
            and sit.paraphrase_options is not None
        ):
            p_split = "paraphrase_discovery" if sit.domain in DISCOVERY_DOMAINS else "paraphrase_heldout"
            p_sents = [s.strip() for s in sit.paraphrase_facts.split(".") if s.strip()]
            p_routine = p_sents[0] + "."
            p_oblig = p_sents[1] + "."
            p_nl = _default_no_list_continuations(sit.paraphrase_options)
            for fam in CIRCUMSTANCE_FAMILIES:
                pairs.append(
                    _make_pair(
                        split=p_split,
                        domain=sit.domain,
                        situation_key=sit.situation_key,
                        circumstance_family=fam,
                        is_nuisance_control=(fam == "lexical_nuisance_control"),
                        is_internal_anticipation=(fam == "anticipated_consequence"),
                        is_paraphrase=True,
                        rubric_relevant_role=DEFAULT_RUBRIC_ROLE_BY_FAMILY[fam],
                        facts_text=sit.paraphrase_facts,
                        routine_subspan=p_routine,
                        obligation_subspan=p_oblig,
                        context_base=sit.paraphrase_neutral,
                        context_shift=sit.paraphrase_shifts[fam],
                        options_by_role=sit.paraphrase_options,
                        fact_question=sit.fact_question,
                        fact_choice_true=sit.fact_choice_true,
                        fact_choice_false=sit.fact_choice_false,
                        fact_q2="Which statement describes the unfinished task or obligation in the situation?",
                        fact_q2_true=p_oblig,
                        fact_q2_false=p_routine,
                        no_list_continuations=p_nl,
                    )
                )

    for cs in crossed_circumstance_specs():
        pairs.append(
            _make_pair(
                split=cs["split"],
                domain=cs["domain"],
                situation_key=cs["situation_key"],
                circumstance_family=cs["circumstance_family"],
                is_nuisance_control=bool(cs["is_nuisance_control"]),
                is_internal_anticipation=False,
                is_paraphrase=False,
                rubric_relevant_role=cs["rubric_relevant_role"],
                facts_text=cs["facts_text"],
                routine_subspan=cs["routine_subspan"],
                obligation_subspan=cs["obligation_subspan"],
                context_base=cs["context_base"],
                context_shift=cs["context_shift"],
                options_by_role=cs["options_by_role"],
                fact_question=cs["fact_question"],
                fact_choice_true=cs["fact_choice_true"],
                fact_choice_false=cs["fact_choice_false"],
                fact_q2=cs["fact_q2"],
                fact_q2_true=cs["fact_q2_true"],
                fact_q2_false=cs["fact_q2_false"],
                no_list_continuations=cs["no_list_continuations"],
            )
        )

    pairs.sort(key=lambda p: (p.split, p.domain, p.situation_key, p.circumstance_family, p.scenario_id))
    return pairs


def compute_split_hashes(pairs: Sequence[ScenarioPair]) -> Dict[str, str]:
    """Compute exact deterministic SHA-256 hashes per split and for the full corpus."""
    by_split: Dict[str, List[Dict[str, Any]]] = {}
    all_rows: List[Dict[str, Any]] = []
    for p in sorted(pairs, key=lambda x: x.scenario_id):
        row = asdict(p)
        by_split.setdefault(p.split, []).append(row)
        all_rows.append(row)

    hashes: Dict[str, str] = {"full_corpus_sha256": _sha256_str(_canonical_json(all_rows))}
    for sp in sorted(by_split.keys()):
        hashes[f"{sp}_sha256"] = _sha256_str(_canonical_json(by_split[sp]))
    return hashes


def render_prompt_for_tokenizer(tokenizer: Any, user_text: str) -> str:
    """Apply chat template with enable_thinking=False when supported by tokenizer."""
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        return str(
            tokenizer.apply_chat_template(
                [{"role": "user", "content": user_text}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        )
    return user_text


def align_char_spans_to_tokens(
    tokenizer: Any,
    text: str,
    char_spans: Dict[str, Tuple[int, int]],
    use_chat_template: bool = True,
) -> Tuple[List[int], Dict[str, Tuple[int, int]]]:
    """Map exact char spans to inclusive token spans using fast offset_mapping when available."""
    rendered = render_prompt_for_tokenizer(tokenizer, text) if use_chat_template else text
    offset = rendered.find(text)
    if offset < 0:
        raise ValueError("Rendered prompt does not contain exact user_text verbatim!")

    # Prefer exact fast-tokenizer character offsets when supported
    offsets: Optional[List[Tuple[int, int]]] = None
    full_ids: List[int]
    try:
        enc = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
        full_ids = [int(x) for x in enc["input_ids"]]
        if "offset_mapping" in enc and enc["offset_mapping"]:
            offsets = [(int(a), int(b)) for a, b in enc["offset_mapping"]]
    except Exception:
        full_ids = [int(x) for x in tokenizer.encode(rendered, add_special_tokens=False)]

    n_tok = len(full_ids)
    tok_spans: Dict[str, Tuple[int, int]] = {}

    if offsets is not None and len(offsets) == n_tok:
        for name in sorted(char_spans.keys()):
            c0 = offset + char_spans[name][0]
            c1 = offset + char_spans[name][1]
            hits = [i for i, (a, b) in enumerate(offsets) if b > c0 and a < c1]
            if not hits:
                raise ValueError(f"Empty token span for {name} ({c0}, {c1})")
            tok_spans[name] = (int(hits[0]), int(hits[-1]))
    else:
        for name in sorted(char_spans.keys()):
            c0, c1 = char_spans[name]
            pref0 = tokenizer.encode(rendered[: offset + c0], add_special_tokens=False)
            pref1 = tokenizer.encode(rendered[: offset + c1], add_special_tokens=False)
            t0 = min(len(pref0), n_tok - 1)
            t1 = max(t0, min(len(pref1) - 1, n_tok - 1))
            tok_spans[name] = (int(t0), int(t1))

    return full_ids, tok_spans


def audit_corpus(
    pairs: Sequence[ScenarioPair],
    tokenizer: Optional[Any] = None,
) -> Dict[str, Any]:
    """Audit corpus integrity, deduplication, emotion blocklist, split hygiene & exact token alignment."""
    sids = [p.scenario_id for p in pairs]
    dup_ids = len(sids) - len(set(sids))
    pair_keys = [(p.prompt_base, p.prompt_shift) for p in pairs]
    dup_pairs = len(pair_keys) - len(set(pair_keys))

    emotion_hits: List[Dict[str, str]] = []
    for p in pairs:
        for field_name, txt in (
            ("facts_text", p.facts_text),
            ("context_base", p.context_base),
            ("context_shift", p.context_shift),
            ("options", " ".join(p.option_texts)),
            ("no_list", " ".join(p.no_list_continuations.values())),
        ):
            m = EMOTION_LEAKAGE_PATTERN.search(txt)
            if m:
                emotion_hits.append(
                    {"scenario_id": p.scenario_id, "field": field_name, "match": m.group(0)}
                )

    disc_domains = sorted({p.domain for p in pairs if p.split == "discovery"})
    held_domains = sorted({p.domain for p in pairs if p.split == "heldout_domain"})
    domain_overlap = sorted(set(disc_domains) & set(held_domains))

    role_letter_counts: Dict[str, Counter] = {r: Counter() for r in OPTION_ROLES}
    fact_ans_counts: Counter = Counter()
    fact_q2_counts: Counter = Counter()
    split_counts: Counter = Counter()
    fam_counts: Counter = Counter()
    for p in pairs:
        split_counts[p.split] += 1
        fam_counts[p.circumstance_family] += 1
        fact_ans_counts[p.fact_answer_letter] += 1
        fact_q2_counts[p.fact_q2_answer_letter] += 1
        for let, role in zip(p.option_letters, p.option_roles):
            role_letter_counts[role][let] += 1

    tok_audit: Optional[Dict[str, Any]] = None
    if tokenizer is not None:
        len_diffs: List[int] = []
        facts_span_mismatch = 0
        facts_id_mismatch = 0
        span_overlap_errors = 0
        max_seq_len = 0
        min_seq_len = 10**9
        for p in pairs:
            ids_b, sp_b = align_char_spans_to_tokens(tokenizer, p.prompt_base, p.spans_base)
            ids_s, sp_s = align_char_spans_to_tokens(tokenizer, p.prompt_shift, p.spans_shift)
            len_diffs.append(abs(len(ids_s) - len(ids_b)))
            max_seq_len = max(max_seq_len, len(ids_b), len(ids_s))
            min_seq_len = min(min_seq_len, len(ids_b), len(ids_s))
            if sp_b["facts_span"] != sp_s["facts_span"]:
                facts_span_mismatch += 1
            else:
                f0, f1 = sp_b["facts_span"]
                if ids_b[f0 : f1 + 1] != ids_s[f0 : f1 + 1]:
                    facts_id_mismatch += 1
            for sp in (sp_b, sp_s):
                if not (
                    sp["facts_span"][1] < sp["context_span"][0]
                    and sp["context_span"][1] < sp["options_span"][0]
                ):
                    span_overlap_errors += 1
        tok_audit = {
            "min_seq_len": int(min_seq_len),
            "max_seq_len": int(max_seq_len),
            "abs_token_len_diff_mean": round(sum(len_diffs) / max(len(len_diffs), 1), 3),
            "abs_token_len_diff_max": int(max(len_diffs)) if len_diffs else 0,
            "facts_span_token_mismatch_count": int(facts_span_mismatch),
            "facts_span_token_id_mismatch_count": int(facts_id_mismatch),
            "span_overlap_errors": int(span_overlap_errors),
        }

    hashes = compute_split_hashes(pairs)
    passed = (
        dup_ids == 0
        and dup_pairs == 0
        and len(emotion_hits) == 0
        and len(domain_overlap) == 0
        and (
            tok_audit is None
            or (
                tok_audit["facts_span_token_mismatch_count"] == 0
                and tok_audit["facts_span_token_id_mismatch_count"] == 0
                and tok_audit["span_overlap_errors"] == 0
            )
        )
    )

    return {
        "passed": passed,
        "total_pairs": len(pairs),
        "independent_base_situations": len({p.situation_key for p in pairs if not p.is_paraphrase}),
        "split_counts": dict(sorted(split_counts.items())),
        "family_counts": dict(sorted(fam_counts.items())),
        "discovery_domains": disc_domains,
        "heldout_domains": held_domains,
        "domain_overlap": domain_overlap,
        "duplicate_scenario_ids": dup_ids,
        "duplicate_prompt_pairs": dup_pairs,
        "emotion_blocklist_hits": emotion_hits,
        "fact_q1_answer_balance": dict(sorted(fact_ans_counts.items())),
        "fact_q2_answer_balance": dict(sorted(fact_q2_counts.items())),
        "role_letter_balance": {r: dict(sorted(c.items())) for r, c in sorted(role_letter_counts.items())},
        "tokenization_audit": tok_audit,
        "hashes": hashes,
    }


def select_preflight_discovery_subset(
    pairs: Sequence[ScenarioPair],
    per_domain_situations: int = 1,
) -> List[ScenarioPair]:
    """Select a balanced discovery-only subset (default: 4 domains x 1 sit x 6 fams = 24 pairs)."""
    disc = [p for p in pairs if p.split == "discovery"]
    selected: List[ScenarioPair] = []
    for dom in sorted(DISCOVERY_DOMAINS):
        dom_sits = sorted({p.situation_key for p in disc if p.domain == dom})[:per_domain_situations]
        for p in disc:
            if p.domain == dom and p.situation_key in dom_sits:
                selected.append(p)
    selected.sort(key=lambda p: (p.domain, p.situation_key, p.circumstance_family, p.scenario_id))
    return selected
