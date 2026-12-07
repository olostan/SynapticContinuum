#!/usr/bin/env python3
"""
SO-06 S3 Real-World Perception: Frozen-Encoder Latent Extraction & Whitening Check.
Extracts real-text event embeddings from local HuggingFace models into:
  ~/.cache/synaptic-continuum/SO06/s3_cache/
Zero network access (local_files_only=True).
Fits ZCA whitening strictly on TRAIN sentences to prevent test leakage.
"""

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

CACHE_DIR = Path.home() / ".cache" / "synaptic-continuum" / "SO06" / "s3_cache"

# 6 semantic event roles (A1, B1, C1, A2, B2, C2), 30 sentences each:
# First 18 = TRAIN, Last 12 = HELD-OUT TEST (disjoint entities/objects/verbs).
DATASET = {
    "A1_thermal_pressure": {
        "train": [
            "The boiler pressure gauge climbed past the red mark while steam hissed from the brass valve.",
            "Hot vapor escaped through a hairline crack in the cast-iron manifold.",
            "A sharp rise in kettle temperature made the copper lid rattle violently.",
            "Superheated mist billowed out of the furnace vent during the night shift.",
            "The radiator pipe knocked loudly as scalding water surged through the loop.",
            "Pressure inside the fermentation vat spiked until the cork stopper popped.",
            "Thick condensation coated the greenhouse glass as the heater overran its setpoint.",
            "The espresso wand sputtered with fierce dry steam and rattled the pitcher.",
            "A geyser of hot brine erupted from the geothermal wellhead.",
            "The pressure cooker weight spun furiously, venting a loud jet of vapor.",
            "Warm exhaust backed up into the foundry duct when the damper jammed.",
            "The distillation column grew dangerously hot near its upper reflux tray.",
            "Boiling sap foamed over the rim of the evaporator pan in the sugarhouse.",
            "Thermal expansion bowed the aluminum flue pipe away from its bracket.",
            "A burst of scalding air rushed out when the kiln door unlatched.",
            "The steam turbine casing ticked rapidly as internal heat climbed.",
            "Overheated coolant boiled inside the radiator overflow reservoir.",
            "The vulcanizing press hissed as trapped moisture flashed into steam.",
        ],
        "test": [
            "A sudden surge in autoclave heat made the safety seal whistle loudly.",
            "Pressurized vapor shrieked past the gasket of the laboratory sterilizer.",
            "The sauna stove rocks crackled intensely as ladled water flashed off.",
            "Scorching fumes rose from the tarmac kettle when the thermostat failed.",
            "Internal compression swelled the flexible hose until its clamp groaned.",
            "A plume of white steam shot from the locomotive cylinder cock.",
            "The solar water heater vented boiling droplets onto the slate roof.",
            "Rising enthalpy inside the reaction vessel pushed the manometer needle to maximum.",
            "Hot air shimmered above the asphalt roller as its engine overheated.",
            "The submarine ballast blow hissed with compressed gas and warm mist.",
            "A blister formed on the painted duct from trapped thermal buildup.",
            "Boiling oil spattered against the fryer hood as the burner stuck high.",
        ],
    },
    "B1_structural_strain": {
        "train": [
            "Steel rivets along the bulkhead began groaning under uneven tension.",
            "The wooden suspension bridge swayed sideways as heavy trucks crossed.",
            "A deep creak echoed through the oak mast when the mainsail filled.",
            "Concrete pillars in the parking garage showed fresh diagonal shear cracks.",
            "The crane boom flexed noticeably while hoisting the granite block.",
            "Floor joists above the warehouse groaned beneath pallets of wet lumber.",
            "A rusted anchor chain pulled taut and pinged against the hawsepipe.",
            "The scaffolding ledger bent slightly under the weight of stacked bricks.",
            "Tension cables on the radio tower hummed in the crosswind.",
            "The stone arch shifted a millimeter as the keystone settled.",
            "Drywall seams split along the stairwell after the foundation settled.",
            "A laminated roof truss popped loudly under the load of wet snow.",
            "The mooring bollard leaned forward as the cargo barge drifted.",
            "Steel I-beams vibrated with a low metallic groan during the tremor.",
            "The retaining wall bulged outward after days of saturated soil pressure.",
            "A wagon axle bowed dangerously over the rutted quarry road.",
            "The glass atrium mullion creaked as wind load pressed the facade.",
            "Heavy freight cars made the trestle timbers shudder and compress.",
        ],
        "test": [
            "The titanium frame creaked sharply as torsional stress built up.",
            "Guy wires on the suspension mast sang tightly under gale force.",
            "A timber lintel sagged visibly beneath the upper masonry course.",
            "Composite wing spars flexed upward during the turbulent climb.",
            "The dam spillway buttress groaned against the swollen reservoir.",
            "Iron tie-rods rattled and strained inside the old brick mill.",
            "A carbon-fiber bicycle fork shuddered over the cobblestone descent.",
            "The gantry rail deflected downward as the ladle car rolled past.",
            "Fracture lines spider-webbed across the tempered viewing port.",
            "The cantilever balcony trembled slightly under the crowded reception.",
            "Guyed derrick struts buckled inward when the winch cable snagged.",
            "A cast-bronze bell yoke groaned under the swinging clapper.",
        ],
    },
    "C1_shutdown_evacuate": {
        "train": [
            "Technicians pulled the emergency breaker and cleared the lower deck.",
            "The floor supervisor sounded the horn and ordered everyone outside.",
            "Operators slammed the red stop mushroom and locked out the main panel.",
            "Workers dropped their wrenches and filed rapidly toward the muster gate.",
            "The safety officer cut power to the conveyor and sealed the fire doors.",
            "Crew members shut the intake manifold and exited up the stairwell.",
            "A loud klaxon triggered an immediate halt to all lathe operations.",
            "Guards roped off the perimeter and directed staff to the north lot.",
            "The plant manager ordered a full cold shutdown of line four.",
            "Engineers vented the chamber to atmosphere and stepped behind the blast wall.",
            "The drill sergeant blew the whistle and cleared the firing bay.",
            "Maintenance staff tagged out the switchgear and evacuated the basement.",
            "Firefighters disconnected the gas main and cleared the adjacent alley.",
            "The shift lead killed the fuel pump and ushered trainees onto the tarmac.",
            "Automated interlocks dropped the control rods and halted the reaction.",
            "Dockworkers cast off the gangway and retreated behind the seawall.",
            "The lab director hit the master kill switch and cleared the fume hood.",
            "Site foremen halted excavation and moved personnel up the embankment.",
        ],
        "test": [
            "Operators tripped the master cutoff switch and vacated the chamber.",
            "The watch officer triggered the general alarm and cleared the engine room.",
            "Personnel abandoned the assembly floor and gathered at the outer fence.",
            "A safety interlock severed main voltage and locked the access hatch.",
            "The flight controller aborted the test and cleared the apron.",
            "Inspectors ordered an immediate standstill and cordoned off the wing.",
            "The captain rang full stop and ordered all hands topside.",
            "Emergency crews isolated the trunk line and cleared the subway platform.",
            "The duty engineer threw the disconnect lever and exited the vault.",
            "Automated shutters slammed down as staff hurried through the exit.",
            "The range warden raised the red flag and cleared the bunker.",
            "Controllers dumped the busbar load and evacuated the substation.",
        ],
    },
    "A2_optical_electric": {
        "train": [
            "A pale blue arc flickered across the copper busbar near the transformer.",
            "Static sparks snapped between the wool conveyor belt and the grounded roller.",
            "The neon indicator tube pulsed with an erratic orange corona glow.",
            "A brief violet flash illuminated the inside of the high-voltage cabinet.",
            "Laser light scattered into bright speckles across the dusty optic bench.",
            "The cathode ray screen bloomed with a sudden green phosphor ring.",
            "Tiny corona discharges hissed along the porcelain insulator string.",
            "A strobe lamp fired out of sequence, casting sharp double shadows.",
            "Fluorescent ceiling tubes flickered rapidly before dimming to half brightness.",
            "An ultraviolet LED array cast a faint purple sheen over the quartz prism.",
            "The arc welder struck a blinding white-blue bead on the seam.",
            "Electroluminescent tape along the step pulsed with a cold cyan flicker.",
            "A plasma globe filament jumped sharply toward the approaching brass rod.",
            "Fiber-optic splices leaked a pinpoint of ruby light inside the tray.",
            "The xenon flashlamp discharged with a crisp snap and bright halo.",
            "Amber warning beacons strobed asynchronously across the gantry.",
            "A faint St. Elmo glow danced on the tip of the lightning mast.",
            "The photomultiplier housing caught a stray reflection from the mirror.",
        ],
        "test": [
            "Violet luminescence pulsed briefly along the silvered relay contacts.",
            "A crisp electrostatic spark jumped from the acrylic drum to the probe.",
            "The mercury vapor lamp flared bright turquoise during warm-up.",
            "Coherent crimson beams intersected inside the fog-filled interferometer.",
            "A sudden flashover traced a jagged white line across the switchblade.",
            "Phosphorescent dials glowed pale emerald after the shutter closed.",
            "The tungsten filament surged to blinding brilliance for half a second.",
            "Tiny blue-white sparks danced around the commutator brushes.",
            "An infrared emitter winked faintly through the dark silicon filter.",
            "Polarized light rings shifted colors across the stressed polycarbonate lens.",
            "The Tesla coil terminal spat branching lavender streamers into the air.",
            "A halogen spotlight dimmed and buzzed as the dimmer triac misfired.",
        ],
    },
    "B2_magnetic_drift": {
        "train": [
            "The compass needle spun erratically as the carrier frequency drifted.",
            "Audio monitors picked up a rising sixty-hertz hum in the shielded cable.",
            "The oscilloscope trace wobbled sideways and lost horizontal sync.",
            "A nearby solenoid pulled the iron filings into skewed asymmetric ridges.",
            "Radio telemetry dropped packets while the local oscillator wandered off-band.",
            "The Hall probe voltage drifted upward despite zero change in current.",
            "Guitar pickups squealed with feedback near the unshielded dimmer rack.",
            "The quartz clock gained three milliseconds per minute under magnetic bias.",
            "Standing waves shifted along the waveguide as the tuning stub slipped.",
            "A tape recorder played back with a warbling pitch from capstan flutter.",
            "Eddy currents warmed the aluminum disk spinning between the pole pieces.",
            "The spectrum analyzer showed sidebands blooming around the center peak.",
            "Phase lock slipped repeatedly on the satellite dish tracking beacon.",
            "An induction coil buzzed at a drifting harmonic above middle C.",
            "The CRT image bowed inward at the corners from a stray magnetic field.",
            "Gyroscope precession wandered off-axis during the geomagnetic storm.",
            "Cross-talk bled faint Morse tones into the adjacent telephone pair.",
            "The resonant circuit detuned itself as the ferrite core warmed up.",
        ],
        "test": [
            "Harmonic interference skewed the magnetometer reading off center.",
            "The receiver heterodyne whistle slid downward in pitch over ten seconds.",
            "Stray flux lines deflected the electron beam toward the upper bezel.",
            "A fluctuating magnetic field induced ghost currents in the loop antenna.",
            "The PLL synthesizer lost lock and swept wildly across the band.",
            "Ultrasonic transducers beat against each other at a drifting tempo.",
            "The superconducting pickup coil registered a sudden flux jump.",
            "Modulation sidebands smeared the clean carrier spike on the display.",
            "A drifting clock crystal caused framing errors across the serial bus.",
            "The fluxgate sensor output oscillated slowly without any motion.",
            "Inductive coupling hummed inside the coiled extension cord.",
            "The NMR spectrometer line broadened as field homogeneity degraded.",
        ],
    },
    "C2_calibrate_shield": {
        "train": [
            "Engineers engaged the mu-metal baffle and re-zeroed the phase lock.",
            "The technician twisted the trimpot until the null meter sat dead center.",
            "Workers snapped ferrite chokes onto both ends of the ribbon cable.",
            "The metrologist swapped in a reference resistor and logged the offset.",
            "Operators closed the copper mesh Faraday cage and latched the contacts.",
            "A calibration weight was placed on the pan to reset the tare curve.",
            "The audio engineer flipped the ground-lift switch to kill the loop hum.",
            "Researchers aligned the optical iris using a micrometer stage.",
            "The radio tech adjusted the variable capacitor for minimum SWR.",
            "Staff wrapped the sensor lead in braided foil and grounded the drain wire.",
            "A software baseline sweep subtracted dark current from every pixel.",
            "The machinist shimmed the laser mount until the interferometer fringes stilled.",
            "Analysts ran a two-point buffer calibration on the pH electrode.",
            "The avionics crew swung the aircraft on the compass rose to null deviation.",
            "Technicians inserted an optical attenuator to bring signal into linear range.",
            "The acoustician hung fiberglass baffles to damp the room resonance.",
            "Operators engaged the notch filter to strip sixty-hertz noise.",
            "A reference crystal oven stabilized the frequency counter at ten megahertz.",
        ],
        "test": [
            "The crew lowered the lead attenuator and tuned the oscillator back to baseline.",
            "Specialists sealed the brass shielding enclosure and nulled the bridge circuit.",
            "A precision vernier adjustment brought the crosshair back onto the fiducial.",
            "Technicians applied a fresh dark-frame subtraction to clean the sensor.",
            "The calibrator injected a known one-volt step to verify gain linearity.",
            "Engineers balanced the differential pair with a matched termination load.",
            "Staff positioned Helmholtz coils to cancel the ambient earth field.",
            "The observer dialed the phase shifter until the Lissajous figure closed.",
            "A grounded copper screen was slid between the coil and the preamp.",
            "Analysts re-indexed the grating spectrometer against the neon emission lines.",
            "The technician trimmed the compensation capacitor for a square step response.",
            "Operators engaged active noise cancellation and verified a flat baseline.",
        ],
    },
    "A3_acoustic_seismic": {
        "train": [
            "A low-frequency rumble vibrated through the basalt floor tiles.",
            "Sonar pings echoed back with a sharp metallic ring from the hull.",
            "The tuning fork hummed steadily after striking the hardwood bench.",
            "Dry leaves rustled in a sudden rhythmic pattern across the courtyard.",
            "Church bells tolled a slow resonant chord across the foggy valley.",
            "A sub-bass thump rattled the windowpanes before the thunderclap arrived.",
            "The violin string snapped with a high crystalline twang in the hall.",
            "Footsteps crunched loudly on the frozen gravel path outside the gate.",
            "Water droplets drummed a steady staccato beat inside the limestone cave.",
            "The foghorn bellowed twice across the dark harbor channel.",
            "Cicadas buzzed in a rising chorus as dusk settled over the orchard.",
            "A ceramic bowl rang with a clear chime when tapped by the spoon.",
            "Wind whistled softly through the narrow slot of the canyon wall.",
            "The snare drum crackled briskly during the parade cadence.",
            "Icebergs groaned and popped as tidal currents shifted the pack.",
            "A distant train whistle wailed and faded behind the pine ridge.",
            "Chattering magpies echoed sharply from the corrugated tin roof.",
            "The cello bow drew a deep woody resonance from the lower string.",
        ],
        "test": [
            "Ultrasound pulses clicked rapidly inside the bat-monitoring array.",
            "A brass gong shimmered with rich overtones across the quiet temple.",
            "Heavy hailstones clattered against the polycarbonate skylight.",
            "The seismograph needle jittered to a sudden quarry blast.",
            "Frogs croaked in a synchronized pulse along the marsh reeds.",
            "A wooden marimba key produced a warm hollow thud.",
            "Sirens wailed in a descending pitch down the empty avenue.",
            "The harp glissando rippled brightly through the stone atrium.",
            "Thunderous surf boomed against the sea-stack caves at high tide.",
            "A whistling kettle sang a pure high note on the camp stove.",
            "Crickets chirped faster as the evening air warmed slightly.",
            "The bassoon reed buzzed with a reedy, low-pitched vibrato.",
        ],
    },
    "B3_chemical_botanical": {
        "train": [
            "Litmus paper turned deep crimson the moment it touched the vinegar.",
            "Freshly crushed mint leaves released a sharp menthol aroma.",
            "Copper sulfate crystals dissolved into a vivid azure solution.",
            "Moss spores drifted upward in a dusty green cloud from the log.",
            "Baking soda fizzed vigorously when poured into the lemon juice.",
            "Pine resin oozed amber beads along the freshly notched bark.",
            "Iodine drops stained the potato slice a dark indigo-black.",
            "Yeast foam swelled above the rim of the warm sugar flask.",
            "Silver nitrate formed a milky white precipitate in the saline beaker.",
            "Wilted fern fronds curled tightly inward as the soil dried out.",
            "Sulfur powder burned with a pale blue flame and acrid odor.",
            "Oak tannins turned the rainwater tea-colored in the barrel.",
            "Ammonia fumes cleared the sinus passages near the cleaning vat.",
            "Chlorophyll pigment separated into bright bands on the filter strip.",
            "Rust flakes bloomed orange along the damp iron garden gate.",
            "Fermenting apples gave off a sweet cider scent in the cellar.",
            "Limewater turned cloudy white as exhaled breath bubbled through.",
            "Lichen patches spread pale gray rosettes across the granite boulder.",
        ],
        "test": [
            "Phenolphthalein indicator flushed bright magenta in the alkaline bath.",
            "Crushed rosemary needles left a sticky fragrant oil on the mortar.",
            "Potassium permanganate swirled purple ribbons through the beaker.",
            "Algae blooms tinted the shallow pond a murky emerald green.",
            "Hydrogen peroxide bubbled briskly over the scraped knee.",
            "Cedar shavings perfumed the linen chest with a dry woody scent.",
            "Cobalt chloride paper shifted from blue to pale pink in humidity.",
            "Compost heaps steamed gently as microbes broke down the straw.",
            "Turmeric paste stained the cotton cloth a stubborn golden yellow.",
            "Vinegar descaled the chalky mineral crust inside the kettle.",
            "Pollen grains dusted the windshield in a fine yellow film.",
            "Sodium metal skittered and hissed across the water trough.",
        ],
    },
    "C3_seal_contain": {
        "train": [
            "Workers bolted the heavy steel hatch and dogged down all six latches.",
            "The curator slid the glass specimen jar into a padded oak crate.",
            "Technicians poured paraffin wax around the cork to make an airtight seal.",
            "The baker tucked the rising dough under a damp linen cloth.",
            "Divers inflated the rubber drysuit cuff and zipped the waterproof seam.",
            "Archivists placed the parchment inside an acid-free mylar sleeve.",
            "The mason packed oakum fiber tightly between the timber planks.",
            "Lab aides capped the centrifuge tubes and locked the rotor lid.",
            "Gardeners draped frost fleece over the tender tomato seedlings.",
            "The vintner hammered a bung firmly into the oak barrel.",
            "Crew members Dogged the watertight bulkhead door before the squall.",
            "Chemists stored the reactive powder under dry argon in a sealed ampoule.",
            "The beekeeper smoked the hive and lowered the wooden inner cover.",
            "Movers wrapped the porcelain vase in bubble film and taped the carton.",
            "Rangers latched the bear-proof steel locker at the campsite.",
            "The surgeon sutured the incision and applied a sterile occlusive dressing.",
            "Engineers clamped an O-ring flange over the vacuum port.",
            "Squirrels buried acorns deep beneath the packed leaf litter.",
        ],
        "test": [
            "Inspectors crimped a tamper-evident lead seal onto the cargo container.",
            "Botanists pressed the dried fern between blotting sheets in a binder.",
            "Mechanics torqued the cylinder head gasket down in a star pattern.",
            "The potter glazed the stoneware jar and fitted a corked lid.",
            "Hazmat teams double-bagged the sample vial inside a rigid drum.",
            "Sailors lashed the canvas tarpaulin tightly over the cargo hold.",
            "The apothecary stoppered the amber bottle with ground glass.",
            "Carpenters caulked the window sash with fresh linseed putty.",
            "Geologists sealed the core sample in a heat-shrunk polymer tube.",
            "The watchmaker snapped the dust cover shut over the balance wheel.",
            "Farmers tarped the hayrick and weighted the edges with old tires.",
            "Waiters covered the silver serving dish with a domed cloche.",
        ],
    },
}

ROLES = [
    "A1_thermal_pressure",
    "B1_structural_strain",
    "C1_shutdown_evacuate",
    "A2_optical_electric",
    "B2_magnetic_drift",
    "C2_calibrate_shield",
    "A3_acoustic_seismic",
    "B3_chemical_botanical",
    "C3_seal_contain",
]


def mean_pool(last_hidden_state, attention_mask):
    mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    summed = torch.sum(last_hidden_state * mask, dim=1)
    counts = torch.clamp(mask.sum(dim=1), min=1e-9)
    return summed / counts


def encode_model(model_id: str, sentences: list[str], pooling: str = "mean") -> tuple[np.ndarray, dict]:
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    mod = AutoModel.from_pretrained(model_id, local_files_only=True)
    mod.eval()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    mod.to(device)

    embs = []
    batch_size = 32
    with torch.no_grad():
        for i in range(0, len(sentences), batch_size):
            batch = sentences[i : i + batch_size]
            enc = tok(batch, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
            out = mod(**enc)
            if pooling == "cls":
                vec = out.last_hidden_state[:, 0]
            else:
                vec = mean_pool(out.last_hidden_state, enc["attention_mask"])
            vec = torch.nn.functional.normalize(vec, p=2, dim=1)
            embs.append(vec.cpu().numpy())

    arr = np.concatenate(embs, axis=0).astype(np.float32)
    meta = {
        "model_id": model_id,
        "pooling": pooling,
        "dim": int(arr.shape[1]),
        "n_sentences": int(arr.shape[0]),
        "encode_sec": round(time.time() - t0, 3),
        "commit_hash": getattr(mod.config, "_commit_hash", "local"),
    }
    return arr, meta


def fit_zca_whitening(X_train: np.ndarray, eps: float = 1e-2) -> tuple[np.ndarray, np.ndarray]:
    """Fit ZCA whitening strictly on X_train: W_zca = U (S + eps)^(-1/2) U^T."""
    mean = X_train.mean(axis=0, keepdims=True)
    Xc = X_train - mean
    cov = (Xc.T @ Xc) / max(1, Xc.shape[0] - 1)
    eigvals, eigvecs = np.linalg.eigh(cov.astype(np.float64))
    eigvals = np.maximum(eigvals, 0.0)
    inv_sqrt = 1.0 / np.sqrt(eigvals + eps)
    W = (eigvecs * inv_sqrt) @ eigvecs.T
    return mean.astype(np.float32), W.astype(np.float32)


def apply_zca(X: np.ndarray, mean: np.ndarray, W: np.ndarray) -> np.ndarray:
    Xw = (X - mean) @ W
    norms = np.linalg.norm(Xw, axis=1, keepdims=True)
    return (Xw / np.maximum(norms, 1e-8)).astype(np.float32)


def separation_stats(embs: np.ndarray, role_ids: np.ndarray, is_train: np.ndarray, label: str):
    train_idx = np.where(is_train == 1)[0]
    test_idx = np.where(is_train == 0)[0]
    S = embs[test_idx] @ embs[train_idx].T  # (n_test, n_train)
    same_mask = role_ids[test_idx][:, None] == role_ids[train_idx][None, :]
    within = S[same_mask].mean()
    between = S[~same_mask].mean()
    # 1-NN role classification accuracy on test using train
    nn_pred = role_ids[train_idx][np.argmax(S, axis=1)]
    nn_acc = float((nn_pred == role_ids[test_idx]).mean())

    # Zero-shot A->C cosine accuracy:
    # Natural pairing: A1->C1 (vs C2), A2->C2 (vs C1)
    # Counter pairing: A1->C2 (vs C1), A2->C1 (vs C2)
    # Compute mean test centroid similarity or per-pair comparison
    a1_test = embs[(role_ids == 0) & (is_train == 0)]
    c1_test = embs[(role_ids == 2) & (is_train == 0)]
    a2_test = embs[(role_ids == 3) & (is_train == 0)]
    c2_test = embs[(role_ids == 5) & (is_train == 0)]

    nat_hits = 0
    ctr_hits = 0
    total = 0
    for i in range(len(a1_test)):
        s11 = float(a1_test[i] @ c1_test[i])
        s12 = float(a1_test[i] @ c2_test[i])
        nat_hits += int(s11 > s12)
        ctr_hits += int(s12 > s11)
        total += 1
        s22 = float(a2_test[i] @ c2_test[i])
        s21 = float(a2_test[i] @ c1_test[i])
        nat_hits += int(s22 > s21)
        ctr_hits += int(s21 > s22)
        total += 1

    print(
        f"  [{label}] within={within:+.4f}, between={between:+.4f}, gap={within-between:+.4f}, "
        f"1NN_role_acc={nn_acc:.3f}, zero_shot_AC_nat={nat_hits/total:.3f}, zero_shot_AC_counter={ctr_hits/total:.3f}"
    )
    return {
        "within_cos": float(within),
        "between_cos": float(between),
        "gap": float(within - between),
        "nn_role_acc": nn_acc,
        "zero_shot_ac_natural": nat_hits / total,
        "zero_shot_ac_counter": ctr_hits / total,
    }


def main():
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    sentences = []
    role_ids = []
    is_train = []
    for r_idx, r_name in enumerate(ROLES):
        for s in DATASET[r_name]["train"]:
            sentences.append(s)
            role_ids.append(r_idx)
            is_train.append(1)
        for s in DATASET[r_name]["test"]:
            sentences.append(s)
            role_ids.append(r_idx)
            is_train.append(0)

    role_ids = np.array(role_ids, dtype=np.int32)
    is_train = np.array(is_train, dtype=np.int32)
    dataset_sha = hashlib.sha256("\n".join(sentences).encode("utf-8")).hexdigest()

    models_cfg = [
        ("bge_small", "BAAI/bge-small-en-v1.5", "cls"),
        ("minilm_l6", "sentence-transformers/all-MiniLM-L6-v2", "mean"),
    ]

    manifest = {
        "dataset_sha256": dataset_sha,
        "roles": ROLES,
        "n_total": len(sentences),
        "n_train": int((is_train == 1).sum()),
        "n_test": int((is_train == 0).sum()),
        "models": {},
    }

    for short_name, model_id, pooling in models_cfg:
        print(f"\n=== Extracting {model_id} ({pooling}) ===")
        raw_embs, meta = encode_model(model_id, sentences, pooling=pooling)
        mean_tr, W_zca = fit_zca_whitening(raw_embs[is_train == 1], eps=0.5)
        zca_embs = apply_zca(raw_embs, mean_tr, W_zca)

        raw_stats = separation_stats(raw_embs, role_ids, is_train, f"{short_name} RAW")
        zca_stats = separation_stats(zca_embs, role_ids, is_train, f"{short_name} ZCA(eps=0.5)")

        out_npz = CACHE_DIR / f"{short_name}_latents.npz"
        np.savez(
            out_npz,
            raw_embs=raw_embs,
            zca_embs=zca_embs,
            zca_mean=mean_tr,
            zca_W=W_zca,
            role_ids=role_ids,
            is_train=is_train,
        )
        # Also export flat binary for fast C++ loading
        out_bin = CACHE_DIR / f"{short_name}_latents.bin"
        with open(out_bin, "wb") as f:
            # Header: int32 n_total, int32 dim
            np.array([raw_embs.shape[0], raw_embs.shape[1]], dtype=np.int32).tofile(f)
            role_ids.tofile(f)
            is_train.tofile(f)
            raw_embs.tofile(f)
            zca_embs.tofile(f)

        manifest["models"][short_name] = {
            **meta,
            "npz_path": str(out_npz),
            "bin_path": str(out_bin),
            "raw_stats": raw_stats,
            "zca_stats": zca_stats,
        }

    with open(CACHE_DIR / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"\nSaved cache + manifest to {CACHE_DIR}")


if __name__ == "__main__":
    main()
