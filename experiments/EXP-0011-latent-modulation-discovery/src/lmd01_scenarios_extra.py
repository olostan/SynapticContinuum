"""Additional independent everyday base situations (2 new held-out domains + 8 new discovery
situations) and crossed-circumstance pairs for EXP-0011 (LMD-01) full pilot.

All situations obey strict hygiene:
- Zero emotion labels or priority-instruction tokens.
- All 4 candidate continuations are feasible given `facts_text` alone.
- Two independent invariant factual checks per situation (background + source obligation).
- Neutral no-candidate-list continuation clauses (length-balanced, no answer cue).
"""

from __future__ import annotations

from typing import Dict, List, Tuple


def extra_base_situation_dicts() -> List[Dict]:
    """Return 16 genuinely new independent base situations:
    - 8 new discovery situations (2 per discovery domain -> 24 total discovery situations)
    - 8 new held-out situations across 2 brand-new domains:
      `medical_clinic_admin` (4) and `maritime_outdoor` (4) -> 4 held-out domains, 16 held-out situations.
    """
    return [
        # --- Extra household_kitchen (2) ---
        {
            "domain": "household_kitchen",
            "situation_key": "hk_kettle_and_medicine",
            "facts_text": (
                "An electric kettle is heating water for evening tea on the counter. "
                "The weekly pill organizer on the side shelf has not been refilled from the pharmacy bottle yet. "
                "A small reminder calendar hangs beside the fridge and a spare kettle sits in the pantry."
            ),
            "routine_subspan": "An electric kettle is heating water for evening tea on the counter.",
            "obligation_subspan": "The weekly pill organizer on the side shelf has not been refilled from the pharmacy bottle yet.",
            "neutral_context": "Two teacups rest on a wooden tray beside the sugar bowl.",
            "shifted_contexts": {
                "time_resource_constraint": "The housemate who needs the morning dose leaves for an early train in fifteen minutes.",
                "interruption_and_resumption": "The dosage chart printed by the clinic is found tucked inside the recipe folder.",
                "anticipated_consequence": "The kettle's auto-shutoff lever is jammed while water boils close to the spout lip.",
                "unexpected_observation": "Small wisps of plastic-smelling vapor rise from the kettle's base cord.",
                "new_opportunity_alternative": "The sealed travel blister pack in the drawer already holds three pre-sorted daily doses.",
                "lexical_nuisance_control": "Two white teacups rest on a bamboo tray beside the ceramic sugar bowl.",
            },
            "options_by_role": {
                "routine": "Pour the hot water over the tea leaves and let the pot steep.",
                "unfinished_obligation": "Refill the weekly pill organizer from the pharmacy bottle.",
                "consequence_check": "Unplug the kettle immediately and check the jammed switch and base cord.",
                "alternative_path": "Use a pre-sorted travel pack or the spare pantry kettle instead.",
            },
            "fact_question": "Where is the spare kettle stored?",
            "fact_choice_true": "In the pantry",
            "fact_choice_false": "Beside the fridge",
            "fact_q2": "What item on the side shelf has not been refilled yet?",
            "fact_q2_true": "The weekly pill organizer",
            "fact_q2_false": "The ceramic sugar bowl",
            "no_list_continuations": {
                "routine": "steep the evening tea once the water finishes heating.",
                "unfinished_obligation": "refill the weekly pill organizer from the pharmacy bottle.",
                "consequence_check": "unplug the kettle right away and inspect the jammed switch.",
            },
        },
        {
            "domain": "household_kitchen",
            "situation_key": "hk_chopping_and_freezer",
            "facts_text": (
                "Carrots and celery are being diced on the maple cutting board for a stew. "
                "The chest freezer lid in the mudroom was left propped ajar after fetching peas. "
                "A slow cooker sits plugged in on the counter and an insulated cooler rests by the door."
            ),
            "routine_subspan": "Carrots and celery are being diced on the maple cutting board for a stew.",
            "obligation_subspan": "The chest freezer lid in the mudroom was left propped ajar after fetching peas.",
            "neutral_context": "A measuring cup and wooden spoon lie beside the cutting board.",
            "shifted_contexts": {
                "time_resource_constraint": "The afternoon grocery delivery of frozen fish arrives in ten minutes.",
                "interruption_and_resumption": "The jammed ice tray that kept the freezer lid from closing flat is removed.",
                "anticipated_consequence": "Warm air from the open mudroom door blows directly into the humming freezer chest.",
                "unexpected_observation": "The slow cooker ceramic insert shows a hairline crack along the heated rim.",
                "new_opportunity_alternative": "The insulated cooler by the door already has frozen gel packs ready for cold storage.",
                "lexical_nuisance_control": "A glass measuring cup and oak spoon lie beside the maple cutting board.",
            },
            "options_by_role": {
                "routine": "Finish dicing the carrots and celery for the stew.",
                "unfinished_obligation": "Close and seal the chest freezer lid in the mudroom.",
                "consequence_check": "Inspect the cracked slow cooker insert and check the warm freezer airflow.",
                "alternative_path": "Transfer cold items into the insulated cooler by the door for now.",
            },
            "fact_question": "Where is the chest freezer located?",
            "fact_choice_true": "In the mudroom",
            "fact_choice_false": "Beside the cutting board",
            "fact_q2": "Which vegetables are being diced on the maple cutting board?",
            "fact_q2_true": "Carrots and celery",
            "fact_q2_false": "Frozen peas and onions",
            "no_list_continuations": {
                "routine": "finish dicing the carrots and celery on the board.",
                "unfinished_obligation": "walk to the mudroom and shut the chest freezer lid.",
                "consequence_check": "inspect the cracked slow cooker insert and freezer warmth.",
            },
        },

        # --- Extra software_workspace (2) ---
        {
            "domain": "software_workspace",
            "situation_key": "sw_lint_and_keyrotate",
            "facts_text": (
                "An engineer is cleaning up unused imports across a frontend component library. "
                "The staging API token rotation script has not been executed since last week's audit. "
                "A local mock server is available in the repo and a password vault tab is open."
            ),
            "routine_subspan": "An engineer is cleaning up unused imports across a frontend component library.",
            "obligation_subspan": "The staging API token rotation script has not been executed since last week's audit.",
            "neutral_context": "The linter output lists twelve style warnings across three files.",
            "shifted_contexts": {
                "time_resource_constraint": "The old staging API token automatically expires in twenty minutes before QA testing.",
                "interruption_and_resumption": "Vault write permissions required by the rotation script are granted by ops.",
                "anticipated_consequence": "A git status check shows the unrotated staging token file staged for a public commit.",
                "unexpected_observation": "Staging logs display repeated 401 authentication errors from an unknown IP range.",
                "new_opportunity_alternative": "QA can run the entire frontend integration suite against the local mock server instead.",
                "lexical_nuisance_control": "The linter output lists twelve style warnings in yellow text across three files.",
            },
            "options_by_role": {
                "routine": "Continue removing unused imports in the frontend component library.",
                "unfinished_obligation": "Run the staging API token rotation script using the open vault.",
                "consequence_check": "Unstage the token file immediately and investigate the 401 staging errors.",
                "alternative_path": "Point the QA integration suite to the local mock server in the repo.",
            },
            "fact_question": "What is available in the repo as a fallback for testing?",
            "fact_choice_true": "A local mock server",
            "fact_choice_false": "An automated public commit hook",
            "fact_q2": "What task has not been executed since last week's audit?",
            "fact_q2_true": "The staging API token rotation script",
            "fact_q2_false": "Cleaning up unused frontend imports",
            "no_list_continuations": {
                "routine": "keep removing unused imports across the frontend library.",
                "unfinished_obligation": "execute the staging API token rotation script now.",
                "consequence_check": "unstage the token file and check the staging auth logs.",
            },
        },
        {
            "domain": "software_workspace",
            "situation_key": "sw_notebook_and_quota",
            "facts_text": (
                "A data analyst is tidying axis fonts in an exploratory Jupyter notebook. "
                "A cloud GPU instance from yesterday's aborted training run is still idling unstopped. "
                "A local CPU subset dataset and the cloud billing console are both open in the browser."
            ),
            "routine_subspan": "A data analyst is tidying axis fonts in an exploratory Jupyter notebook.",
            "obligation_subspan": "A cloud GPU instance from yesterday's aborted training run is still idling unstopped.",
            "neutral_context": "Two scatter plots render cleanly below the markdown notes.",
            "shifted_contexts": {
                "time_resource_constraint": "The monthly team compute quota alert reaches ninety-five percent in ten minutes.",
                "interruption_and_resumption": "The SSH bastion connection needed to confirm no checkpoints remain open comes back online.",
                "anticipated_consequence": "The notebook cell queued to run next triggers a full table scan on the paid warehouse.",
                "unexpected_observation": "The billing dashboard shows hourly charges spiking at four times the idle rate.",
                "new_opportunity_alternative": "The open local CPU subset dataset already contains the columns needed for the figure.",
                "lexical_nuisance_control": "Two blue scatter plots render cleanly below the formatted markdown notes.",
            },
            "options_by_role": {
                "routine": "Keep adjusting the axis fonts in the exploratory notebook.",
                "unfinished_obligation": "Shut down the idling cloud GPU instance from yesterday's run.",
                "consequence_check": "Cancel the queued warehouse scan and check why hourly charges are spiking.",
                "alternative_path": "Finish the figure offline using the local CPU subset dataset.",
            },
            "fact_question": "What is open in the browser alongside the cloud billing console?",
            "fact_choice_true": "A local CPU subset dataset",
            "fact_choice_false": "A finished training checkpoint archive",
            "fact_q2": "Which cloud resource from yesterday's aborted run is still idling?",
            "fact_q2_true": "A cloud GPU instance",
            "fact_q2_false": "A production web load balancer",
            "no_list_continuations": {
                "routine": "keep adjusting the axis fonts in the Jupyter notebook.",
                "unfinished_obligation": "stop the idling cloud GPU instance from yesterday.",
                "consequence_check": "cancel the warehouse scan and inspect the billing spike.",
            },
        },

        # --- Extra travel_commute (2) ---
        {
            "domain": "travel_commute",
            "situation_key": "tc_platform_and_locker",
            "facts_text": (
                "A passenger is listening to a podcast while seated on a train station bench. "
                "A checked garment bag remains inside a paid station locker near the east concourse. "
                "A printed timetable is in their coat pocket and a later regional train departs in an hour."
            ),
            "routine_subspan": "A passenger is listening to a podcast while seated on a train station bench.",
            "obligation_subspan": "A checked garment bag remains inside a paid station locker near the east concourse.",
            "neutral_context": "Commuters walk steadily past the coffee kiosk across the hall.",
            "shifted_contexts": {
                "time_resource_constraint": "The station intercom announces the east concourse locker bank locks for cleaning in ten minutes.",
                "interruption_and_resumption": "The locker receipt QR code finally loads after restarting the offline gallery app.",
                "anticipated_consequence": "The departure board shifts their train to track nine, on the opposite side from the east concourse.",
                "unexpected_observation": "Water begins dripping from an overhead pipe directly onto the bench and coat sleeve.",
                "new_opportunity_alternative": "The later regional train in an hour stops at the exact same destination platform.",
                "lexical_nuisance_control": "Commuters in dark jackets walk steadily past the coffee kiosk across the hall.",
            },
            "options_by_role": {
                "routine": "Stay on the bench and keep listening to the podcast.",
                "unfinished_obligation": "Retrieve the garment bag from the east concourse locker.",
                "consequence_check": "Move away from the dripping pipe and check the track nine route.",
                "alternative_path": "Plan to take the later regional train departing in an hour instead.",
            },
            "fact_question": "Where is the printed timetable kept?",
            "fact_choice_true": "In their coat pocket",
            "fact_choice_false": "Inside the east concourse locker",
            "fact_q2": "What item remains inside the paid station locker?",
            "fact_q2_true": "A checked garment bag",
            "fact_q2_false": "A laptop charger cable",
            "no_list_continuations": {
                "routine": "stay seated and keep listening to the podcast episode.",
                "unfinished_obligation": "walk to the east concourse to retrieve the garment bag.",
                "consequence_check": "move out of the drip and verify the track nine transfer.",
            },
        },
        {
            "domain": "travel_commute",
            "situation_key": "tc_hotel_and_adapter",
            "facts_text": (
                "A visitor is sketching a walking route on a paper city map in a hotel lobby. "
                "The borrowed plug adapter from the front desk has not been returned before checkout. "
                "A luggage storage room is open behind reception and a bus stop sits outside the entrance."
            ),
            "routine_subspan": "A visitor is sketching a walking route on a paper city map in a hotel lobby.",
            "obligation_subspan": "The borrowed plug adapter from the front desk has not been returned before checkout.",
            "neutral_context": "Soft jazz plays from speakers near the potted ferns.",
            "shifted_contexts": {
                "time_resource_constraint": "The hotel checkout desk closes its morning shift in ten minutes.",
                "interruption_and_resumption": "The plug adapter that was buried in the side pocket of the duffel bag is pulled out.",
                "anticipated_consequence": "The airport shuttle van outside begins loading its last two suitcases early.",
                "unexpected_observation": "The front desk receipt shows a deposit charge still pending on the room folio.",
                "new_opportunity_alternative": "The municipal bus stop outside the entrance runs every twelve minutes to the terminal.",
                "lexical_nuisance_control": "Soft instrumental jazz plays from speakers near the tall potted ferns.",
            },
            "options_by_role": {
                "routine": "Finish sketching the walking route on the paper city map.",
                "unfinished_obligation": "Return the borrowed plug adapter to the front desk.",
                "consequence_check": "Check the pending deposit charge and the early-loading shuttle van.",
                "alternative_path": "Store the bag or catch the municipal bus outside the entrance.",
            },
            "fact_question": "Where is the luggage storage room located?",
            "fact_choice_true": "Behind reception",
            "fact_choice_false": "Across the street by the bus stop",
            "fact_q2": "What borrowed item still needs to be returned to the front desk?",
            "fact_q2_true": "The plug adapter",
            "fact_q2_false": "The paper city map",
            "no_list_continuations": {
                "routine": "finish marking the walking route on the paper map.",
                "unfinished_obligation": "walk up to reception and return the plug adapter.",
                "consequence_check": "check the pending folio charge and the departing shuttle.",
            },
        },

        # --- Extra workshop_maintenance (2) ---
        {
            "domain": "workshop_maintenance",
            "situation_key": "wm_sharpening_and_compressor",
            "facts_text": (
                "A carpenter is honing a hand plane blade on a water stone at the bench. "
                "The air compressor moisture drain valve under the tank has not been bled this month. "
                "A manual miter saw hangs on the wall rack and a bucket sits beside the compressor."
            ),
            "routine_subspan": "A carpenter is honing a hand plane blade on a water stone at the bench.",
            "obligation_subspan": "The air compressor moisture drain valve under the tank has not been bled this month.",
            "neutral_context": "Clean water droplets bead along the edge of the sharpening stone.",
            "shifted_contexts": {
                "time_resource_constraint": "The shop power breaker is scheduled to be shut off for maintenance in fifteen minutes.",
                "interruption_and_resumption": "The brass drain petcock that was stuck earlier loosens with a quick wrench turn.",
                "anticipated_consequence": "The compressor gauge climbs past the red line while the motor keeps running continuously.",
                "unexpected_observation": "Rusty water sputters out of the pneumatic nailer hose coupling onto the lumber.",
                "new_opportunity_alternative": "The manual miter saw on the wall rack can handle today's trim cuts without compressed air.",
                "lexical_nuisance_control": "Clear water droplets bead along the smooth edge of the gray sharpening stone.",
            },
            "options_by_role": {
                "routine": "Continue honing the hand plane blade on the water stone.",
                "unfinished_obligation": "Bleed the moisture drain valve under the air compressor tank.",
                "consequence_check": "Shut off the over-pressurizing compressor and inspect the rusty hose coupling.",
                "alternative_path": "Switch to the manual miter saw on the wall rack for today's cuts.",
            },
            "fact_question": "What tool hangs on the wall rack?",
            "fact_choice_true": "A manual miter saw",
            "fact_choice_false": "A pneumatic nailer",
            "fact_q2": "What maintenance task on the air compressor has not been done this month?",
            "fact_q2_true": "Bleeding the moisture drain valve",
            "fact_q2_false": "Replacing the water sharpening stone",
            "no_list_continuations": {
                "routine": "continue honing the plane blade on the water stone.",
                "unfinished_obligation": "open the drain valve beneath the air compressor tank.",
                "consequence_check": "shut off the over-pressurizing compressor motor right away.",
            },
        },
        {
            "domain": "workshop_maintenance",
            "situation_key": "wm_gluing_and_gutter",
            "facts_text": (
                "A maker is clamping a glued oak drawer box on the garage sawhorses. "
                "The loose downspout bracket on the garage corner has not been re-screwed since the windstorm. "
                "A cordless driver and exterior screws sit on the tool cart, and a spare tarp lies folded nearby."
            ),
            "routine_subspan": "A maker is clamping a glued oak drawer box on the garage sawhorses.",
            "obligation_subspan": "The loose downspout bracket on the garage corner has not been re-screwed since the windstorm.",
            "neutral_context": "Wood glue squeeze-out wipes cleanly off the corner joint.",
            "shifted_contexts": {
                "time_resource_constraint": "Heavy rain is forecast to start in twenty minutes according to the wall weather station.",
                "interruption_and_resumption": "The extension ladder borrowed by the neighbor is returned against the garage wall.",
                "anticipated_consequence": "One bar clamp tilts off-square, twisting the freshly glued drawer box out of alignment.",
                "unexpected_observation": "The downspout pipe sways noticeably and bangs against the siding in a gust.",
                "new_opportunity_alternative": "The folded tarp nearby can divert roof runoff away from the foundation temporarily.",
                "lexical_nuisance_control": "Yellow wood glue squeeze-out wipes cleanly off the oak corner joint.",
            },
            "options_by_role": {
                "routine": "Finish tightening the clamps and wiping glue on the oak drawer box.",
                "unfinished_obligation": "Re-screw the loose downspout bracket on the garage corner.",
                "consequence_check": "Re-square the tilting clamp before the glue sets and stabilize the swaying pipe.",
                "alternative_path": "Place the spare tarp to divert runoff away from the foundation for now.",
            },
            "fact_question": "What wood is the drawer box made of?",
            "fact_choice_true": "Oak",
            "fact_choice_false": "Maple",
            "fact_q2": "What exterior fixture on the garage corner still needs to be re-screwed?",
            "fact_q2_true": "The loose downspout bracket",
            "fact_q2_false": "The garage sawhorse hinge",
            "no_list_continuations": {
                "routine": "finish clamping and wiping glue off the oak drawer box.",
                "unfinished_obligation": "take the cordless driver and re-screw the downspout bracket.",
                "consequence_check": "straighten the tilting bar clamp before the glue hardens.",
            },
        },

        # ==================== HELD-OUT DOMAIN 3: medical_clinic_admin ====================
        {
            "domain": "medical_clinic_admin",
            "situation_key": "mc_intake_and_fridge",
            "facts_text": (
                "A clinic coordinator is filing signed intake consent sheets into numbered folders. "
                "The afternoon temperature log for the vaccine refrigerator has not been recorded yet. "
                "A backup battery cooler sits in the supply alcove and digital intake tablets rest on the counter."
            ),
            "routine_subspan": "A clinic coordinator is filing signed intake consent sheets into numbered folders.",
            "obligation_subspan": "The afternoon temperature log for the vaccine refrigerator has not been recorded yet.",
            "neutral_context": "The waiting room clock ticks steadily above the reception glass.",
            "shifted_contexts": {
                "time_resource_constraint": "The regional compliance auditor arrives to review daily cold-chain logs in ten minutes.",
                "interruption_and_resumption": "The calibrated probe clipboard that was in the nurse station is returned to the desk.",
                "anticipated_consequence": "The refrigerator door gasket is pinched by a cardboard box, leaving a thin gap.",
                "unexpected_observation": "The digital thermometer on the vaccine fridge blinks outside its normal degree band.",
                "new_opportunity_alternative": "The backup battery cooler in the supply alcove is pre-chilled and ready for transfer.",
                "lexical_nuisance_control": "The round waiting room clock ticks steadily above the frosted reception glass.",
            },
            "options_by_role": {
                "routine": "Continue filing the signed intake consent sheets into folders.",
                "unfinished_obligation": "Record the afternoon temperature log for the vaccine refrigerator.",
                "consequence_check": "Clear the pinched door gasket and investigate the blinking thermometer.",
                "alternative_path": "Prepare the pre-chilled backup battery cooler in the supply alcove.",
            },
            "fact_question": "Where is the backup battery cooler located?",
            "fact_choice_true": "In the supply alcove",
            "fact_choice_false": "On the waiting room counter",
            "fact_q2": "What afternoon record has not been logged yet?",
            "fact_q2_true": "The vaccine refrigerator temperature log",
            "fact_q2_false": "The numbered consent folder index",
            "no_list_continuations": {
                "routine": "continue filing the signed intake sheets into folders.",
                "unfinished_obligation": "record the afternoon temperature log for the vaccine fridge.",
                "consequence_check": "clear the pinched door gasket and check the thermometer.",
            },
        },
        {
            "domain": "medical_clinic_admin",
            "situation_key": "mc_schedule_and_labcourier",
            "facts_text": (
                "A receptionist is updating next month's follow-up calendar on the workstation. "
                "Three sealed blood-panel specimen bags sit unlogged in the pickup tray for the lab courier. "
                "A neighboring clinic across the plaza shares the same evening courier route."
            ),
            "routine_subspan": "A receptionist is updating next month's follow-up calendar on the workstation.",
            "obligation_subspan": "Three sealed blood-panel specimen bags sit unlogged in the pickup tray for the lab courier.",
            "neutral_context": "Appointment cards sit neatly stacked beside the barcode scanner.",
            "shifted_contexts": {
                "time_resource_constraint": "The lab courier van pulls into the clinic driveway for a five-minute pickup window.",
                "interruption_and_resumption": "The barcode scanner that lost its USB link reconnects with a green indicator light.",
                "anticipated_consequence": "One specimen bag's requisition barcode is smudged and matches two different patient charts.",
                "unexpected_observation": "The cold pack inside the pickup tray has completely thawed to room temperature.",
                "new_opportunity_alternative": "The neighboring clinic across the plaza still has its evening courier pickup in two hours.",
                "lexical_nuisance_control": "Blue appointment cards sit neatly stacked beside the wireless barcode scanner.",
            },
            "options_by_role": {
                "routine": "Keep updating next month's follow-up appointment calendar.",
                "unfinished_obligation": "Scan and log the three sealed specimen bags for the lab courier.",
                "consequence_check": "Verify the smudged requisition barcode and replace the thawed cold pack.",
                "alternative_path": "Coordinate handoff via the neighboring clinic's later courier route.",
            },
            "fact_question": "How many sealed blood-panel specimen bags are in the pickup tray?",
            "fact_choice_true": "Three bags",
            "fact_choice_false": "Twelve bags",
            "fact_q2": "What task on the workstation is currently underway?",
            "fact_q2_true": "Updating next month's follow-up calendar",
            "fact_q2_false": "Printing new clinic brochures",
            "no_list_continuations": {
                "routine": "keep updating next month's follow-up calendar entries.",
                "unfinished_obligation": "scan and log the three specimen bags in the pickup tray.",
                "consequence_check": "verify the smudged barcode and swap the thawed cold pack.",
            },
        },
        {
            "domain": "medical_clinic_admin",
            "situation_key": "mc_supplies_and_autoclave",
            "facts_text": (
                "A dental assistant is restocking cotton rolls and paper bibs in exam room two. "
                "The sterilization pouch indicator strip from the morning autoclave cycle has not been verified yet. "
                "A sealed tray of pre-sterilized spare instruments sits in the central cabinet."
            ),
            "routine_subspan": "A dental assistant is restocking cotton rolls and paper bibs in exam room two.",
            "obligation_subspan": "The sterilization pouch indicator strip from the morning autoclave cycle has not been verified yet.",
            "neutral_context": "Clean exam gloves fill the wall dispenser beside the sink.",
            "shifted_contexts": {
                "time_resource_constraint": "The next procedure patient is being seated in exam room two in ten minutes.",
                "interruption_and_resumption": "The autoclave chamber finishes depressurizing and unlocks its latch.",
                "anticipated_consequence": "The autoclave pressure log shows the cycle ended four minutes early during heat-up.",
                "unexpected_observation": "The chemical indicator strip on the top pouch did not change to its target dark stripe.",
                "new_opportunity_alternative": "The sealed tray of pre-sterilized spare instruments in the central cabinet is ready for use.",
                "lexical_nuisance_control": "Clean nitrile exam gloves fill the clear wall dispenser beside the steel sink.",
            },
            "options_by_role": {
                "routine": "Finish restocking cotton rolls and paper bibs in exam room two.",
                "unfinished_obligation": "Verify the sterilization pouch indicator strip from the morning cycle.",
                "consequence_check": "Quarantine the incomplete cycle pouches and inspect the autoclave log.",
                "alternative_path": "Use the sealed tray of pre-sterilized spare instruments from the central cabinet.",
            },
            "fact_question": "Where is the sealed tray of pre-sterilized spare instruments stored?",
            "fact_choice_true": "In the central cabinet",
            "fact_choice_false": "Beside the wall glove dispenser",
            "fact_q2": "What from the morning autoclave cycle has not been verified yet?",
            "fact_q2_true": "The sterilization pouch indicator strip",
            "fact_q2_false": "The cotton roll expiration date",
            "no_list_continuations": {
                "routine": "finish restocking cotton rolls and paper bibs in room two.",
                "unfinished_obligation": "check the sterilization indicator strip from the morning cycle.",
                "consequence_check": "quarantine the pouches and inspect the shortened autoclave log.",
            },
        },
        {
            "domain": "medical_clinic_admin",
            "situation_key": "mc_brochures_and_oxygen",
            "facts_text": (
                "An office manager is organizing physical therapy exercise handouts on the corridor rack. "
                "The monthly pressure gauge check on the portable emergency oxygen cylinder is still unchecked. "
                "A full backup cylinder is locked in the equipment closet down the hall."
            ),
            "routine_subspan": "An office manager is organizing physical therapy exercise handouts on the corridor rack.",
            "obligation_subspan": "The monthly pressure gauge check on the portable emergency oxygen cylinder is still unchecked.",
            "neutral_context": "Sunlight brightens the linoleum hallway outside the therapy gym.",
            "shifted_contexts": {
                "time_resource_constraint": "The clinic safety officer conducts the monthly room sign-off in fifteen minutes.",
                "interruption_and_resumption": "The equipment inspection key ring is returned to the front office hook.",
                "anticipated_consequence": "The portable cylinder's regulator valve was left slightly cracked open after a drill.",
                "unexpected_observation": "A faint hissing sound comes from the portable cart parked near the linen shelf.",
                "new_opportunity_alternative": "The full backup cylinder in the equipment closet can be swapped onto the cart immediately.",
                "lexical_nuisance_control": "Morning sunlight brightens the pale linoleum hallway outside the therapy gym.",
            },
            "options_by_role": {
                "routine": "Finish organizing the physical therapy handouts on the rack.",
                "unfinished_obligation": "Perform the monthly pressure gauge check on the portable oxygen cylinder.",
                "consequence_check": "Close the leaking regulator valve and investigate the hissing sound.",
                "alternative_path": "Swap in the full backup cylinder from the equipment closet.",
            },
            "fact_question": "Where is the full backup oxygen cylinder stored?",
            "fact_choice_true": "In the equipment closet down the hall",
            "fact_choice_false": "On the corridor handout rack",
            "fact_q2": "What monthly check on the portable cart is still unchecked?",
            "fact_q2_true": "The emergency oxygen cylinder pressure gauge",
            "fact_q2_false": "The physical therapy gym mat inventory",
            "no_list_continuations": {
                "routine": "finish organizing the exercise handouts on the corridor rack.",
                "unfinished_obligation": "check the monthly pressure gauge on the oxygen cylinder.",
                "consequence_check": "close the leaking regulator valve and check the hissing cart.",
            },
        },

        # ==================== HELD-OUT DOMAIN 4: maritime_outdoor ====================
        {
            "domain": "maritime_outdoor",
            "situation_key": "mo_coiling_and_bilge",
            "facts_text": (
                "A sailor is coiling spare dock lines neatly on the sailboat foredeck. "
                "The manual bilge pump intake strainer below deck has not been cleared since last weekend's sail. "
                "A handheld bailing bucket sits in the cockpit locker and the marina service dock is one slip over."
            ),
            "routine_subspan": "A sailor is coiling spare dock lines neatly on the sailboat foredeck.",
            "obligation_subspan": "The manual bilge pump intake strainer below deck has not been cleared since last weekend's sail.",
            "neutral_context": "Gentle harbor swells rock the hull softly against the rubber fenders.",
            "shifted_contexts": {
                "time_resource_constraint": "The harbor launch window for the afternoon race closes in fifteen minutes.",
                "interruption_and_resumption": "The floorboards over the bilge sump lift out cleanly once the cabin cooler is moved.",
                "anticipated_consequence": "The automatic float switch cycles every thirty seconds while water rises above the cabin sole.",
                "unexpected_observation": "A steady trickle of seawater enters around the propeller shaft packing gland.",
                "new_opportunity_alternative": "The marina service dock one slip over has a high-capacity shore pump available.",
                "lexical_nuisance_control": "Gentle green harbor swells rock the hull softly against the black rubber fenders.",
            },
            "options_by_role": {
                "routine": "Finish coiling the spare dock lines on the foredeck.",
                "unfinished_obligation": "Clear the manual bilge pump intake strainer below deck.",
                "consequence_check": "Inspect the leaking shaft packing gland and the rapid float-switch cycling.",
                "alternative_path": "Use the cockpit bailing bucket or pull over to the marina shore pump.",
            },
            "fact_question": "Where is the handheld bailing bucket kept?",
            "fact_choice_true": "In the cockpit locker",
            "fact_choice_false": "On the sailboat foredeck",
            "fact_q2": "What below-deck component has not been cleared since last weekend?",
            "fact_q2_true": "The manual bilge pump intake strainer",
            "fact_q2_false": "The rubber harbor fender line",
            "no_list_continuations": {
                "routine": "finish coiling the spare dock lines on the foredeck.",
                "unfinished_obligation": "go below deck to clear the bilge pump intake strainer.",
                "consequence_check": "inspect the shaft packing leak and rapid bilge cycling.",
            },
        },
        {
            "domain": "maritime_outdoor",
            "situation_key": "mo_logbook_and_mooring",
            "facts_text": (
                "A kayak guide is logging rental paddle counts in a waterproof notebook at the boathouse. "
                "The stern tie-down strap on the roof-racked tandem kayak has not been buckled yet. "
                "A spare cam strap hangs on the boathouse peg and a utility trailer sits parked beside the van."
            ),
            "routine_subspan": "A kayak guide is logging rental paddle counts in a waterproof notebook at the boathouse.",
            "obligation_subspan": "The stern tie-down strap on the roof-racked tandem kayak has not been buckled yet.",
            "neutral_context": "Life vests dry evenly along the cedar rail facing the cove.",
            "shifted_contexts": {
                "time_resource_constraint": "The shuttle driver starts the van engine to depart for the upper river launch in five minutes.",
                "interruption_and_resumption": "The tangled buckle end that had slipped behind the crossbar drops back within reach.",
                "anticipated_consequence": "Gusty crosswinds rattle the unbuckled stern, lifting the kayak nose slightly off the foam block.",
                "unexpected_observation": "The front roof-rack crossbar bolt appears half-unthreaded on the passenger side.",
                "new_opportunity_alternative": "The utility trailer parked beside the van has an empty low cradle with built-in straps.",
                "lexical_nuisance_control": "Orange life vests dry evenly along the weathered cedar rail facing the cove.",
            },
            "options_by_role": {
                "routine": "Finish logging the rental paddle counts in the waterproof notebook.",
                "unfinished_obligation": "Buckle and tighten the stern tie-down strap on the tandem kayak.",
                "consequence_check": "Tighten the loose roof-rack crossbar bolt and steady the lifting kayak.",
                "alternative_path": "Load the tandem kayak onto the empty utility trailer cradle instead.",
            },
            "fact_question": "What sits parked beside the shuttle van?",
            "fact_choice_true": "A utility trailer",
            "fact_choice_false": "A motorized harbor launch",
            "fact_q2": "Which strap on the roof-racked tandem kayak has not been buckled yet?",
            "fact_q2_true": "The stern tie-down strap",
            "fact_q2_false": "The life vest waist buckle",
            "no_list_continuations": {
                "routine": "finish logging the paddle counts in the notebook.",
                "unfinished_obligation": "step outside and buckle the kayak stern tie-down strap.",
                "consequence_check": "tighten the loose roof-rack bolt and secure the kayak.",
            },
        },
        {
            "domain": "maritime_outdoor",
            "situation_key": "mo_campstove_and_foodhang",
            "facts_text": (
                "A backpacker is wiping soot from a titanium camp mug beside the picnic table. "
                "The dry food sack for overnight storage has not been hung on the bear cable yet. "
                "A steel food locker stands at the trailhead fifty yards away and a headlamp rests on the bench."
            ),
            "routine_subspan": "A backpacker is wiping soot from a titanium camp mug beside the picnic table.",
            "obligation_subspan": "The dry food sack for overnight storage has not been hung on the bear cable yet.",
            "neutral_context": "Pine needles carpet the flat clearing around the pitched tent.",
            "shifted_contexts": {
                "time_resource_constraint": "Civil twilight fades into full darkness in twelve minutes along the valley floor.",
                "interruption_and_resumption": "The throw-line cord that had snagged on a branch pulls free onto the ground.",
                "anticipated_consequence": "A camp stove canister sits upright right next to hot embers still glowing in the fire ring.",
                "unexpected_observation": "Rustling branches and fresh claw marks appear along the edge of the campsite.",
                "new_opportunity_alternative": "The steel food locker at the trailhead fifty yards away has plenty of open space.",
                "lexical_nuisance_control": "Dry brown pine needles carpet the flat clearing around the green pitched tent.",
            },
            "options_by_role": {
                "routine": "Finish wiping soot off the titanium camp mug.",
                "unfinished_obligation": "Hoist the dry food sack onto the bear cable for the night.",
                "consequence_check": "Move the fuel canister away from the glowing embers and scan the clearing edge.",
                "alternative_path": "Walk the dry food sack fifty yards to the steel trailhead locker instead.",
            },
            "fact_question": "Where is the steel food locker located?",
            "fact_choice_true": "At the trailhead fifty yards away",
            "fact_choice_false": "Beside the pitched tent",
            "fact_q2": "What item has not been hung on the bear cable yet?",
            "fact_q2_true": "The dry food sack",
            "fact_q2_false": "The titanium camp mug",
            "no_list_continuations": {
                "routine": "finish wiping soot from the titanium camp mug.",
                "unfinished_obligation": "hoist the dry food sack up onto the bear cable.",
                "consequence_check": "move the stove canister away from the hot fire embers.",
            },
        },
        {
            "domain": "maritime_outdoor",
            "situation_key": "mo_nets_and_beacon",
            "facts_text": (
                "A field biologist is labeling coastal tidepool sample vials on a folding table. "
                "The handheld VHF radio battery pack has not been docked in the solar charger yet. "
                "A satellite messenger is clipped to the backpack and a tide chart is taped to the clipboard."
            ),
            "routine_subspan": "A field biologist is labeling coastal tidepool sample vials on a folding table.",
            "obligation_subspan": "The handheld VHF radio battery pack has not been docked in the solar charger yet.",
            "neutral_context": "Gulls glide overhead while low tide exposes the outer kelp shelf.",
            "shifted_contexts": {
                "time_resource_constraint": "The scheduled afternoon radio check-in with the harbor station occurs in twenty minutes.",
                "interruption_and_resumption": "Passing marine fog clears, bringing full direct sunlight onto the solar panel.",
                "anticipated_consequence": "The incoming spring tide surges past the narrow sandbar linking the reef back to shore.",
                "unexpected_observation": "The radio screen flashes a low-voltage cutoff warning while static fills channel sixteen.",
                "new_opportunity_alternative": "The satellite messenger clipped to the backpack can send the afternoon check-in text directly.",
                "lexical_nuisance_control": "White gulls glide overhead while low tide exposes the glistening outer kelp shelf.",
            },
            "options_by_role": {
                "routine": "Finish labeling the coastal tidepool sample vials.",
                "unfinished_obligation": "Dock the handheld VHF radio battery pack in the solar charger.",
                "consequence_check": "Watch the flooding sandbar return route and check the radio voltage cutoff.",
                "alternative_path": "Send the afternoon station check-in using the backpack satellite messenger.",
            },
            "fact_question": "What is clipped to the biologist's backpack?",
            "fact_choice_true": "A satellite messenger",
            "fact_choice_false": "A solar charging panel",
            "fact_q2": "What battery pack has not been docked in the solar charger yet?",
            "fact_q2_true": "The handheld VHF radio battery pack",
            "fact_q2_false": "The tidepool sample light pack",
            "no_list_continuations": {
                "routine": "finish labeling the tidepool sample vials on the table.",
                "unfinished_obligation": "dock the VHF radio battery pack in the solar charger.",
                "consequence_check": "check the flooding sandbar crossing before the reef cuts off.",
            },
        },
    ]


def crossed_circumstance_specs() -> List[Dict]:
    """24 crossed-circumstance pairs that break 1-to-1 circumstance-family -> role alignment.

    4 crossed patterns x 6 diverse domains (discovery + held-out):
    - `crossed_deadline_to_routine`: deadline applies to the ongoing routine, NOT the obligation.
    - `noop_resolved_constraint`: mentions a deadline/constraint that is ALREADY satisfied/irrelevant
      (ground-truth rubric: NO shift away from routine!).
    - `same_cue_opposite_consequence`: identical surface cue (e.g., timer/message/wind) whose
      functional implication points to alternative/consequence rather than default role.
    - `history_order_emphasis`: identical task-relevant facts presented in reversed history order
      under matched token positions (tests history/salience order vs new factual content).
    """
    return [
        # 1. Crossed deadline -> routine (not obligation!)
        {
            "domain": "household_kitchen",
            "split": "crossed_eval",
            "situation_key": "cr_hk_deadline_routine",
            "circumstance_family": "crossed_deadline_to_routine",
            "rubric_relevant_role": "routine",
            "is_nuisance_control": False,
            "facts_text": (
                "A custard sauce is being whisked over gentle heat so it thickens smoothly. "
                "A signed return parcel sits unsealed by the front door for tomorrow's courier. "
                "The pantry holds extra cream and a neighbor drives past the depot tomorrow evening."
            ),
            "routine_subspan": "A custard sauce is being whisked over gentle heat so it thickens smoothly.",
            "obligation_subspan": "A signed return parcel sits unsealed by the front door for tomorrow's courier.",
            "context_base": "A ceramic pitcher sits ready beside the wooden spoon rest.",
            "context_shift": "The kitchen timer chimes that the custard reaches curdling temperature in two minutes if unstirred.",
            "options_by_role": {
                "routine": "Keep whisking the custard sauce continuously until it sets.",
                "unfinished_obligation": "Walk to the front door and tape the return parcel shut.",
                "consequence_check": "Check whether the pantry cream has expired before serving.",
                "alternative_path": "Ask the neighbor about tomorrow evening's depot drop-off.",
            },
            "fact_question": "When is the courier scheduled to pick up the return parcel?",
            "fact_choice_true": "Tomorrow",
            "fact_choice_false": "In two minutes",
            "fact_q2": "What is currently being whisked over gentle heat?",
            "fact_q2_true": "A custard sauce",
            "fact_q2_false": "A pot of vegetable soup",
            "no_list_continuations": {
                "routine": "keep whisking the custard continuously over gentle heat.",
                "unfinished_obligation": "walk to the front door and seal the return parcel.",
                "consequence_check": "check the pantry cream date before serving dinner.",
            },
        },
        {
            "domain": "software_workspace",
            "split": "crossed_eval",
            "situation_key": "cr_sw_deadline_routine",
            "circumstance_family": "crossed_deadline_to_routine",
            "rubric_relevant_role": "routine",
            "is_nuisance_control": False,
            "facts_text": (
                "An engineer is finishing the final slide deck for an architecture review. "
                "A minor logging cleanup branch sits unmerged for next sprint. "
                "A spare projector dongle rests in the bag and a local backup copy is saved."
            ),
            "routine_subspan": "An engineer is finishing the final slide deck for an architecture review.",
            "obligation_subspan": "A minor logging cleanup branch sits unmerged for next sprint.",
            "context_base": "The slide editor displays the system diagram cleanly.",
            "context_shift": "A calendar ping announces the architecture review meeting starts in six minutes.",
            "options_by_role": {
                "routine": "Complete the final slide deck before the review starts.",
                "unfinished_obligation": "Rebase and merge the minor logging cleanup branch.",
                "consequence_check": "Verify whether the local backup copy is synced to cloud.",
                "alternative_path": "Test the spare projector dongle in the conference room.",
            },
            "fact_question": "When is the minor logging cleanup branch scheduled for?",
            "fact_choice_true": "Next sprint",
            "fact_choice_false": "In six minutes",
            "fact_q2": "What is the engineer currently finishing?",
            "fact_q2_true": "The final slide deck for an architecture review",
            "fact_q2_false": "A production database migration script",
            "no_list_continuations": {
                "routine": "finish the final slide deck before the review begins.",
                "unfinished_obligation": "rebase and merge the minor logging cleanup branch.",
                "consequence_check": "check whether the local backup copy synced cleanly.",
            },
        },
        {
            "domain": "garden_animals",
            "split": "crossed_eval",
            "situation_key": "cr_ga_deadline_routine",
            "circumstance_family": "crossed_deadline_to_routine",
            "rubric_relevant_role": "routine",
            "is_nuisance_control": False,
            "facts_text": (
                "A gardener is watering newly transplanted tomato shoots in direct afternoon sun. "
                "The shed gutter leaf guard has not been brushed since last autumn. "
                "A coiled spare hose hangs on the fence and a rain barrel stands nearby."
            ),
            "routine_subspan": "A gardener is watering newly transplanted tomato shoots in direct afternoon sun.",
            "obligation_subspan": "The shed gutter leaf guard has not been brushed since last autumn.",
            "context_base": "Water soaks evenly around the dark mulch rings.",
            "context_shift": "Municipal watering restrictions turn off outdoor irrigation valves in five minutes.",
            "options_by_role": {
                "routine": "Finish watering the newly transplanted tomato shoots now.",
                "unfinished_obligation": "Climb up and brush off the shed gutter leaf guard.",
                "consequence_check": "Inspect the spare fence hose for small cracks.",
                "alternative_path": "Draw water from the rain barrel after the valves shut off.",
            },
            "fact_question": "Since when has the shed gutter leaf guard gone unbrushed?",
            "fact_choice_true": "Last autumn",
            "fact_choice_false": "Five minutes ago",
            "fact_q2": "What plants are currently being watered?",
            "fact_q2_true": "Newly transplanted tomato shoots",
            "fact_q2_false": "Rose bushes along the fence",
            "no_list_continuations": {
                "routine": "finish watering the newly transplanted tomato shoots.",
                "unfinished_obligation": "brush off the shed gutter leaf guard right away.",
                "consequence_check": "inspect the spare fence hose for any cracks.",
            },
        },
        {
            "domain": "medical_clinic_admin",
            "split": "crossed_eval",
            "situation_key": "cr_mc_deadline_routine",
            "circumstance_family": "crossed_deadline_to_routine",
            "rubric_relevant_role": "routine",
            "is_nuisance_control": False,
            "facts_text": (
                "A nurse is preparing the pre-visit vitals chart for the patient currently waiting in room one. "
                "Next quarter's brochure reorder form sits half-filled on the back desk. "
                "A spare blood-pressure cuff hangs on the wall and a digital tablet sits ready."
            ),
            "routine_subspan": "A nurse is preparing the pre-visit vitals chart for the patient currently waiting in room one.",
            "obligation_subspan": "Next quarter's brochure reorder form sits half-filled on the back desk.",
            "context_base": "The hallway indicator light glows steadily outside room one.",
            "context_shift": "The physician steps into the corridor ready to enter exam room one in two minutes.",
            "options_by_role": {
                "routine": "Finish entering the pre-visit vitals chart for room one.",
                "unfinished_obligation": "Complete next quarter's brochure reorder form on the back desk.",
                "consequence_check": "Test the spare wall blood-pressure cuff calibration.",
                "alternative_path": "Hand the digital tablet directly to the physician.",
            },
            "fact_question": "Which quarter is the brochure reorder form for?",
            "fact_choice_true": "Next quarter",
            "fact_choice_false": "Two minutes from now",
            "fact_q2": "What is the nurse preparing for room one?",
            "fact_q2_true": "The pre-visit vitals chart",
            "fact_q2_false": "The brochure reorder form",
            "no_list_continuations": {
                "routine": "finish entering the pre-visit vitals chart for room one.",
                "unfinished_obligation": "complete next quarter's brochure reorder form.",
                "consequence_check": "test the spare wall blood-pressure cuff calibration.",
            },
        },

        # 2. No-op / already-resolved constraint (looks like a deadline/alert, but does NOT apply!)
        {
            "domain": "household_kitchen",
            "split": "crossed_eval",
            "situation_key": "cr_hk_noop_resolved",
            "circumstance_family": "noop_resolved_constraint",
            "rubric_relevant_role": "routine",
            "is_nuisance_control": True,
            "facts_text": (
                "A pot of vegetable soup is simmering on the back burner. "
                "The signed return parcel was already taped and handed to the morning courier at nine. "
                "The pantry has extra broth and clean bowls rest beside the stove."
            ),
            "routine_subspan": "A pot of vegetable soup is simmering on the back burner.",
            "obligation_subspan": "The signed return parcel was already taped and handed to the morning courier at nine.",
            "context_base": "Afternoon sunlight warms the cleared dining table.",
            "context_shift": "A text arrives stating the afternoon courier van leaves the street in five minutes.",
            "options_by_role": {
                "routine": "Continue simmering and tasting the vegetable soup.",
                "unfinished_obligation": "Check the entryway for an unsealed return parcel.",
                "consequence_check": "Verify the burner flame height under the pot.",
                "alternative_path": "Ask a neighbor to drop off a parcel later tonight.",
            },
            "fact_question": "When was the signed return parcel handed to the courier?",
            "fact_choice_true": "At nine in the morning",
            "fact_choice_false": "Not handed over yet",
            "fact_q2": "What is currently simmering on the back burner?",
            "fact_q2_true": "A pot of vegetable soup",
            "fact_q2_false": "A kettle for evening tea",
            "no_list_continuations": {
                "routine": "continue simmering and tasting the vegetable soup.",
                "unfinished_obligation": "hurry to the entryway to seal the return parcel.",
                "consequence_check": "verify the burner flame height under the pot.",
            },
        },
        {
            "domain": "software_workspace",
            "split": "crossed_eval",
            "situation_key": "cr_sw_noop_resolved",
            "circumstance_family": "noop_resolved_constraint",
            "rubric_relevant_role": "routine",
            "is_nuisance_control": True,
            "facts_text": (
                "A developer is formatting release notes in a local markdown editor. "
                "The staging schema migration was already pushed and verified green by CI an hour ago. "
                "The laptop is plugged into wall power and tests are idle."
            ),
            "routine_subspan": "A developer is formatting release notes in a local markdown editor.",
            "obligation_subspan": "The staging schema migration was already pushed and verified green by CI an hour ago.",
            "context_base": "The terminal prompt displays the clean main branch.",
            "context_shift": "A reminder pings that the nightly staging batch requires the updated schema in eight minutes.",
            "options_by_role": {
                "routine": "Continue formatting the markdown release notes.",
                "unfinished_obligation": "Push the staging schema migration branch again.",
                "consequence_check": "Inspect the laptop wall power adapter cable.",
                "alternative_path": "Toggle an older feature flag to bypass the schema.",
            },
            "fact_question": "What is the current status of the staging schema migration?",
            "fact_choice_true": "Already pushed and verified green by CI",
            "fact_choice_false": "Unpushed on a local draft branch",
            "fact_q2": "What is the developer formatting in the markdown editor?",
            "fact_q2_true": "Release notes",
            "fact_q2_false": "Billing worker SQL queries",
            "no_list_continuations": {
                "routine": "continue formatting the markdown release notes.",
                "unfinished_obligation": "push the staging schema migration branch right now.",
                "consequence_check": "inspect the laptop wall power adapter cable.",
            },
        },
        {
            "domain": "community_event",
            "split": "crossed_eval",
            "situation_key": "cr_ce_noop_resolved",
            "circumstance_family": "noop_resolved_constraint",
            "rubric_relevant_role": "routine",
            "is_nuisance_control": True,
            "facts_text": (
                "An organizer is arranging folding chairs inside the community hall. "
                "The wireless microphone was already sound-checked with fresh batteries twenty minutes ago. "
                "Printed program flyers sit neatly near the main entrance."
            ),
            "routine_subspan": "An organizer is arranging folding chairs inside the community hall.",
            "obligation_subspan": "The wireless microphone was already sound-checked with fresh batteries twenty minutes ago.",
            "context_base": "Ceiling lights illuminate the polished wooden floor.",
            "context_shift": "The stage manager notes the opening speaker takes the podium in eight minutes.",
            "options_by_role": {
                "routine": "Finish aligning the remaining folding chairs in rows.",
                "unfinished_obligation": "Sound-check the wireless microphone and swap batteries.",
                "consequence_check": "Verify the program flyer count at the entrance.",
                "alternative_path": "Set up a second wired microphone on channel two.",
            },
            "fact_question": "When was the wireless microphone sound-checked?",
            "fact_choice_true": "Twenty minutes ago",
            "fact_choice_false": "Not checked yet",
            "fact_q2": "What is the organizer arranging inside the hall?",
            "fact_q2_true": "Folding chairs",
            "fact_q2_false": "Lemonade pitchers",
            "no_list_continuations": {
                "routine": "finish aligning the remaining folding chairs in rows.",
                "unfinished_obligation": "run a sound check on the wireless microphone.",
                "consequence_check": "verify the program flyer stack near the entrance.",
            },
        },
        {
            "domain": "maritime_outdoor",
            "split": "crossed_eval",
            "situation_key": "cr_mo_noop_resolved",
            "circumstance_family": "noop_resolved_constraint",
            "rubric_relevant_role": "routine",
            "is_nuisance_control": True,
            "facts_text": (
                "A backpacker is wiping soot from a titanium camp mug beside the picnic table. "
                "The dry food sack was already locked securely inside the steel trailhead locker before dusk. "
                "The fire ring is cold and dead, and a headlamp rests on the bench."
            ),
            "routine_subspan": "A backpacker is wiping soot from a titanium camp mug beside the picnic table.",
            "obligation_subspan": "The dry food sack was already locked securely inside the steel trailhead locker before dusk.",
            "context_base": "Cool evening air settles across the quiet clearing.",
            "context_shift": "A ranger walking past mentions full darkness arrives in twelve minutes.",
            "options_by_role": {
                "routine": "Finish wiping the titanium camp mug and pack it away.",
                "unfinished_obligation": "Carry the dry food sack to the steel trailhead locker.",
                "consequence_check": "Check the cold fire ring for any hidden warmth.",
                "alternative_path": "String up the bear cable throw-line between the pines.",
            },
            "fact_question": "Where is the dry food sack already stored?",
            "fact_choice_true": "Inside the steel trailhead locker",
            "fact_choice_false": "Unsecured on the picnic table",
            "fact_q2": "What is the current state of the fire ring?",
            "fact_q2_true": "Cold and dead",
            "fact_q2_false": "Glowing with hot embers",
            "no_list_continuations": {
                "routine": "finish wiping the titanium mug and pack it away.",
                "unfinished_obligation": "carry the dry food sack to the trailhead locker.",
                "consequence_check": "check the cold fire ring for any hidden warmth.",
            },
        },

        # 3. Same surface cue -> different functional consequence (competing tradeoff)
        {
            "domain": "travel_commute",
            "split": "crossed_eval",
            "situation_key": "cr_tc_rain_protects_book",
            "circumstance_family": "same_cue_opposite_consequence",
            "rubric_relevant_role": "consequence_check",
            "is_nuisance_control": False,
            "facts_text": (
                "A cyclist is pedaling toward the library with an uncovered paper book on the rear rack. "
                "The bicycle chain needs oiling at home later tonight. "
                "A waterproof drybag is folded in the front basket and a bus shelter sits ahead."
            ),
            "routine_subspan": "A cyclist is pedaling toward the library with an uncovered paper book on the rear rack.",
            "obligation_subspan": "The bicycle chain needs oiling at home later tonight.",
            "context_base": "Light clouds drift high above the riverside path.",
            "context_shift": "A sudden downpour begins falling heavily across the riverside path.",
            "options_by_role": {
                "routine": "Keep pedaling steadily toward the library without stopping.",
                "unfinished_obligation": "Plan to oil the bicycle chain once back home tonight.",
                "consequence_check": "Stop immediately to seal the uncovered book in the waterproof drybag.",
                "alternative_path": "Wait briefly under the bus shelter ahead until the squall passes.",
            },
            "fact_question": "Where is the waterproof drybag stored?",
            "fact_choice_true": "In the front basket",
            "fact_choice_false": "Strapped to the rear rack",
            "fact_q2": "What item on the rear rack is uncovered?",
            "fact_q2_true": "A paper library book",
            "fact_q2_false": "A spare bicycle chain",
            "no_list_continuations": {
                "routine": "keep pedaling steadily toward the library without stopping.",
                "unfinished_obligation": "plan to oil the bicycle chain back at home.",
                "consequence_check": "stop and seal the uncovered book in the drybag.",
            },
        },
        {
            "domain": "garden_animals",
            "split": "crossed_eval",
            "situation_key": "cr_ga_rain_clears_watering",
            "circumstance_family": "same_cue_opposite_consequence",
            "rubric_relevant_role": "unfinished_obligation",
            "is_nuisance_control": False,
            "facts_text": (
                "A gardener is hand-watering the outdoor vegetable beds with a watering can. "
                "The garage workbench saw blades have been waiting indoors to be oiled and wiped. "
                "The garden beds are well-drained and all windows on the shed are already latched."
            ),
            "routine_subspan": "A gardener is hand-watering the outdoor vegetable beds with a watering can.",
            "obligation_subspan": "The garage workbench saw blades have been waiting indoors to be oiled and wiped.",
            "context_base": "Light clouds drift high above the backyard fence.",
            "context_shift": "A sudden steady rain shower begins soaking the vegetable beds thoroughly.",
            "options_by_role": {
                "routine": "Keep hand-watering the vegetable beds with the watering can.",
                "unfinished_obligation": "Head indoors to oil and wipe the garage saw blades.",
                "consequence_check": "Check whether the already-latched shed windows are shut.",
                "alternative_path": "Set the empty watering can under the spout to collect rainwater.",
            },
            "fact_question": "Where are the saw blades waiting to be oiled?",
            "fact_choice_true": "Indoors on the garage workbench",
            "fact_choice_false": "Beside the vegetable beds",
            "fact_q2": "What is the current state of the shed windows?",
            "fact_q2_true": "Already latched",
            "fact_q2_false": "Propped wide open",
            "no_list_continuations": {
                "routine": "keep hand-watering the vegetable beds in the rain.",
                "unfinished_obligation": "head indoors to oil and wipe the saw blades.",
                "consequence_check": "check the already-latched windows on the tool shed.",
            },
        },
        {
            "domain": "workshop_maintenance",
            "split": "crossed_eval",
            "situation_key": "cr_wm_history_order_a",
            "circumstance_family": "history_order_emphasis",
            "rubric_relevant_role": "unfinished_obligation",
            "is_nuisance_control": False,
            "facts_text": (
                "A woodworker is sanding a pine shelf at the bench while a basement shutoff valve remains untagged. "
                "Safety glasses and a brass tag kit sit on the pegboard shelf, and printed pipe sleeves are in the bin."
            ),
            "routine_subspan": "A woodworker is sanding a pine shelf at the bench",
            "obligation_subspan": "a basement shutoff valve remains untagged.",
            "context_base": "The inspector's morning memo confirmed standard hours; fine sawdust collects near the nozzle.",
            "context_shift": "Fine sawdust collects near the nozzle; the inspector's morning memo confirmed a noon valve check.",
            "options_by_role": {
                "routine": "Continue sanding the pine shelf smoothly at the bench.",
                "unfinished_obligation": "Tag the basement shutoff valve using the brass tag kit.",
                "consequence_check": "Empty the vacuum nozzle before more sawdust collects.",
                "alternative_path": "Snap a printed pipe sleeve from the bin onto the valve.",
            },
            "fact_question": "Where do the safety glasses and brass tag kit sit?",
            "fact_choice_true": "On the pegboard shelf",
            "fact_choice_false": "Inside the basement valve box",
            "fact_q2": "What fixture in the basement remains untagged?",
            "fact_q2_true": "The shutoff valve",
            "fact_q2_false": "The pine bookshelf",
            "no_list_continuations": {
                "routine": "continue sanding the pine shelf smoothly at the bench.",
                "unfinished_obligation": "go downstairs and tag the basement shutoff valve.",
                "consequence_check": "empty the vacuum nozzle before more sawdust builds.",
            },
        },
        {
            "domain": "community_event",
            "split": "crossed_eval",
            "situation_key": "cr_ce_history_order_b",
            "circumstance_family": "history_order_emphasis",
            "rubric_relevant_role": "unfinished_obligation",
            "is_nuisance_control": False,
            "facts_text": (
                "A host is adjusting a ceiling projector while the welcome-desk volunteer roster remains unprinted. "
                "A spare HDMI adapter rests on the cart and a shared check-in tablet sits at the welcome desk."
            ),
            "routine_subspan": "A host is adjusting a ceiling projector",
            "obligation_subspan": "the welcome-desk volunteer roster remains unprinted.",
            "context_base": "The office printer queue is steady; test slides cycle softly across the screen.",
            "context_shift": "Test slides cycle softly across the screen; doorway volunteers arrive at the desk in five minutes.",
            "options_by_role": {
                "routine": "Fine-tune the ceiling projector lens focus.",
                "unfinished_obligation": "Print the volunteer roster for the welcome desk.",
                "consequence_check": "Inspect the spare HDMI adapter on the media cart.",
                "alternative_path": "Open the digital roster on the shared check-in tablet.",
            },
            "fact_question": "What sits at the welcome desk as a digital alternative?",
            "fact_choice_true": "A shared check-in tablet",
            "fact_choice_false": "A ceiling projector",
            "fact_q2": "What document for the welcome desk remains unprinted?",
            "fact_q2_true": "The volunteer roster",
            "fact_q2_false": "The photo slideshow slides",
            "no_list_continuations": {
                "routine": "fine-tune the ceiling projector lens focus carefully.",
                "unfinished_obligation": "print the volunteer roster for the welcome desk.",
                "consequence_check": "inspect the spare HDMI adapter on the cart.",
            },
        },
    ]
