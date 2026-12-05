"""EXP-0010 WP05-KC Part B — Three Candidate Grounded Pretrained-Knowledge Task Families.

All three candidates satisfy strict scientific hygiene:
  1. ZERO task-solving rule table in teacher prompts: teacher sees only natural-language
     descriptions of ordinary real-world objects, materials, containers, supports, and
     observable events, and must rely on its OWN pretrained world knowledge.
  2. Unambiguous objective physical/material outcomes (no anthropomorphic or freeform
     teacher-as-oracle judgment).
  3. Anonymized-entity teacher ablation prompt (`anon_prompt_text`) replaces real object/
     material names with opaque tokens (`Material-A`, `Container-X`) to verify that
     teacher competence genuinely drops without pretrained world knowledge.
  4. Native student receives an independently produced continuous observable sensory
     feature vector stream (mass/size/rigidity/porosity/aperture/conductivity/transparency/
     action cues, rotated through an orthogonal sensor basis — zero named coordinate slots,
     zero outcome label leakage, zero hidden simulator state).
  5. Multi-object/role interactions, context-dependent changes (same object behaves
     differently under different contexts/actions), delayed idle ticks, held-out
     compositional combinations, and 2 alternative verbal realizations.

Candidates:
  - B1_PCSO: Physical Containment, Support & Obstruction
  - B2_EMTA: Everyday Material, Thermal & Impact Affordances
  - B3_ETBC: Everyday Tool, Light, Electricity & Fluid Barrier Causal Dependencies
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np


OBS_DIM = 16
NUM_CLASSES = 4
OUTCOME_LETTERS = ("A", "B", "C", "D")


@dataclass
class GroundedEpisode:
    task_id: str
    episode_id: str
    split: str
    family_id: str
    combo_key: str
    verbal_variant: int
    idle_steps: int
    oracle_y: int
    outcome_label: str
    obs_seq: np.ndarray       # (T, OBS_DIM) float32
    prompt_text: str          # Natural language observable description (ZERO rule table)
    anon_prompt_text: str     # Anonymized-entity control prompt (tests genuine pretrained prior)


def _ortho_basis(seed: int, dim: int = OBS_DIM) -> np.ndarray:
    rng = np.random.default_rng(seed)
    m = rng.standard_normal((dim, dim))
    q, r = np.linalg.qr(m)
    s = np.sign(np.diag(r))
    s[s == 0] = 1.0
    return (q * s[None, :]).astype(np.float32)


def _encode_sensory_stream(
    f_ctx: Sequence[float],
    f_obj: Sequence[float],
    f_act: Sequence[float],
    idle_steps: int,
    proj_Q: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Produce generic 16D orthogonal-mixed observable sensory stream.

    Strict anti-leakage contract:
      - Only pre-event observable physical/sensory cues (e.g., enclosure, aperture,
        rigidity, size, fluidity, thermal/impact energy, source-on state).
      - NEVER encodes outcome label or hidden simulator truth.
    """
    T = 4 + idle_steps
    raw = np.zeros((T, OBS_DIM), dtype=np.float32)

    # t=0: Context/Environment/Container observable sensory cues (5 dims) + phase marker
    raw[0, 0:5] = np.asarray(f_ctx, dtype=np.float32)
    raw[0, 12] = 0.8

    # t=1: Object/Substance/Element observable sensory cues (5 dims) + phase marker
    raw[1, 5:10] = np.asarray(f_obj, dtype=np.float32)
    raw[1, 13] = 0.8

    # t=2..2+idle-1: Delayed occlusion / idle interval (low-amplitude nuisance only)
    if idle_steps > 0:
        raw[2 : 2 + idle_steps, :] = rng.normal(0.0, 0.025, size=(idle_steps, OBS_DIM)).astype(np.float32)

    # t=2+idle: Action/Perturbation/Source observable cues (2 dims) + phase marker
    raw[2 + idle_steps, 10:12] = np.asarray(f_act, dtype=np.float32)
    raw[2 + idle_steps, 14] = 0.8

    # t=3+idle: Query tick
    raw[3 + idle_steps, 15] = 1.0

    for t in (0, 1, 2 + idle_steps, 3 + idle_steps):
        raw[t] += rng.normal(0.0, 0.015, size=(OBS_DIM,)).astype(np.float32)

    return (raw @ proj_Q.T).astype(np.float32)


# =============================================================================
# Candidate B1: Physical Containment, Support & Obstruction (PCSO)
# =============================================================================
# Outcomes:
#   0 (A): REMAINS_CONTAINED  (held inside enclosed container despite perturbation)
#   1 (B): FALLS_OR_SPILLS    (escapes downward via open top / mesh / gravity)
#   2 (C): BLOCKED_BY_WALL    (slides/rolls horizontally until stopped by a solid barrier)
#   3 (D): RESTS_UNMOVED      (stays stationary on open flat support)

PCSO_LABELS = ("REMAINS_CONTAINED", "FALLS_OR_SPILLS", "BLOCKED_BY_WALL", "RESTS_UNMOVED")

# (name, anon_name, sensory_5d=[enclosed, lid_sealed, mesh_open, flat_surface, has_side_wall])
PCSO_CONTAINERS = [
    ("sealed glass jar with the lid screwed tight", "Vessel-1", (1.0, 1.0, 0.0, 0.0, 0.0)),
    ("sealed metal canister with a locked lid", "Vessel-2", (1.0, 1.0, 0.0, 0.0, 0.0)),
    ("open-top ceramic bowl", "Vessel-3", (0.8, 0.0, 0.0, 0.0, 0.0)),
    ("coarse wire mesh strainer", "Vessel-4", (0.6, 0.0, 1.0, 0.0, 0.0)),
    ("flat wooden tabletop with a brick wall at the far edge", "Surface-5", (0.0, 0.0, 0.0, 1.0, 1.0)),
    ("smooth marble counter bordered by a heavy steel backstop", "Surface-6", (0.0, 0.0, 0.0, 1.0, 1.0)),
]

# (name, anon_name, sensory_5d=[is_fluid_or_fine, is_large_solid, is_round_rolling, mass_cue, rigidity])
PCSO_OBJECTS = [
    ("liquid water", "Substance-A", (1.0, 0.0, 0.0, 0.4, 0.0)),
    ("fine dry sand", "Substance-B", (1.0, 0.0, 0.0, 0.5, 0.1)),
    ("large solid rubber ball", "Object-C", (0.0, 1.0, 1.0, 0.6, 0.5)),
    ("heavy wooden cube", "Object-D", (0.0, 1.0, 0.0, 0.8, 0.9)),
]

# (name, anon_name, sensory_2d=[tilt_upside_down, push_sideways])
PCSO_ACTIONS = [
    ("turned completely upside down", "Action-Alpha", (1.0, 0.0)),
    ("gently pushed sideways across the surface", "Action-Beta", (0.0, 1.0)),
    ("left completely undisturbed", "Action-Gamma", (0.0, 0.0)),
]


def _pcso_outcome(c_idx: int, o_idx: int, a_idx: int) -> int:
    _, _, (_, lid_sealed, mesh_open, flat_surf, has_wall) = PCSO_CONTAINERS[c_idx]
    _, _, (is_fine, is_large, _, _, _) = PCSO_OBJECTS[o_idx]
    # Action 0: turned upside down; Action 1: pushed sideways; Action 2: undisturbed
    if flat_surf > 0.5:
        if a_idx == 0:
            return 1  # FALLS_OR_SPILLS off upside-down tabletop
        if a_idx == 1:
            return 2 if has_wall > 0.5 else 1  # BLOCKED_BY_WALL
        return 3  # RESTS_UNMOVED on flat tabletop
    # Enclosed containers (sealed, open bowl, wire mesh)
    if lid_sealed > 0.5:
        return 0  # REMAINS_CONTAINED regardless of action
    if mesh_open > 0.5:
        if is_fine > 0.5:
            return 1  # water/sand falls right through wire mesh even undisturbed!
        if a_idx == 0:
            return 1  # large solid falls out when strainer is turned upside down
        return 0  # large solid remains contained in strainer when pushed/undisturbed
    # Open-top ceramic bowl
    if a_idx == 0:
        return 1  # falls/spills out when turned upside down
    return 0  # remains contained in open bowl when nudged or undisturbed


def _pcso_prompt(c_name: str, o_name: str, a_name: str, idle_steps: int, variant: int) -> str:
    delay_phrase = (
        f"After waiting {idle_steps * 5} seconds with nothing changing, "
        if idle_steps > 0
        else "Next, "
    )
    if variant == 0:
        body = (
            f"Physical observation:\n"
            f"1. Setup: There is a {c_name}.\n"
            f"2. Placement: Some {o_name} is placed in/on it.\n"
            f"3. Event: {delay_phrase}the setup is {a_name}.\n"
            f"Question: What physically happens to the {o_name}?\n"
        )
    else:
        body = (
            f"Scene report:\n"
            f"- Starting support/container: {c_name}.\n"
            f"- Item placed there: {o_name}.\n"
            f"- Later action: {delay_phrase}it is {a_name}.\n"
            f"Which outcome occurs to the {o_name}?\n"
        )
    return (
        body
        + "A: Remains contained inside the container\n"
        + "B: Falls, pours, or spills out downward\n"
        + "C: Moves sideways and is blocked by the wall/backstop\n"
        + "D: Rests unmoved on the open flat surface\n"
        + "Answer with a single letter (A, B, C, or D):"
    )


# =============================================================================
# Candidate B2: Everyday Material, Thermal & Impact Affordances (EMTA)
# =============================================================================
# Outcomes:
#   0 (A): FLOATS_ON_WATER
#   1 (B): SINKS_OR_STAYS_INTACT
#   2 (C): SHATTERS_OR_CRACKS
#   3 (D): MELTS_INTO_LIQUID

EMTA_LABELS = ("FLOATS_ON_WATER", "SINKS_OR_STAYS_INTACT", "SHATTERS_OR_CRACKS", "MELTS_INTO_LIQUID")

# (name, anon_name, sensory_5d=[is_water, is_hard_floor, is_hot_burner, is_soft_cushion, ambient_temp])
EMTA_ENVS = [
    ("deep tank of cold water", "Medium-1", (1.0, 0.0, 0.0, 0.0, 0.2)),
    ("hard concrete sidewalk", "Medium-2", (0.0, 1.0, 0.0, 0.0, 0.3)),
    ("red-hot electric stove burner", "Medium-3", (0.0, 0.0, 1.0, 0.0, 1.0)),
    ("thick soft foam mattress", "Medium-4", (0.0, 0.0, 0.0, 1.0, 0.3)),
]

# (name, anon_name, sensory_5d=[low_density_buoyant, brittle_fragile, low_melting_pt, metallic_heavy, compliant])
EMTA_OBJS = [
    ("dry cork stopper", "Item-A", (1.0, 0.0, 0.0, 0.0, 0.4)),
    ("hollow sealed plastic bottle", "Item-B", (1.0, 0.0, 0.0, 0.0, 0.3)),
    ("thin glass wine glass", "Item-C", (0.0, 1.0, 0.0, 0.0, 0.0)),
    ("fragile ceramic teacup", "Item-D", (0.0, 1.0, 0.0, 0.0, 0.0)),
    ("solid stick of butter", "Item-E", (0.8, 0.0, 1.0, 0.0, 0.7)),
    ("solid ice cube", "Item-F", (0.9, 0.2, 1.0, 0.0, 0.1)),
    ("solid cast-iron anvil", "Item-G", (0.0, 0.0, 0.0, 1.0, 0.0)),
    ("heavy granite cobblestone", "Item-H", (0.0, 0.0, 0.0, 0.9, 0.0)),
]

# (name, anon_name, sensory_2d=[high_drop_impact, prolonged_contact])
EMTA_ACTS = [
    ("dropped from two meters high onto it", "Act-Alpha", (1.0, 0.0)),
    ("gently placed in contact with it and left for five minutes", "Act-Beta", (0.0, 1.0)),
]


def _emta_outcome(e_idx: int, o_idx: int, a_idx: int) -> int:
    # e: 0=water, 1=concrete, 2=hot_burner, 3=soft_cushion
    # o: 0=cork, 1=plastic_bottle, 2=glass, 3=ceramic, 4=butter, 5=ice, 6=iron, 7=granite
    # a: 0=dropped 2m, 1=gently placed 5min
    if e_idx == 0:  # cold water
        if o_idx in (0, 1, 4, 5):  # cork, hollow plastic, butter, ice float!
            return 0  # FLOATS_ON_WATER
        return 1  # glass, ceramic, iron, granite sink
    if e_idx == 1:  # hard concrete
        if a_idx == 0 and o_idx in (2, 3):  # thin glass / ceramic dropped 2m on concrete
            return 2  # SHATTERS_OR_CRACKS
        return 1  # stays intact (gently placed, or non-brittle object)
    if e_idx == 2:  # hot stove burner
        if o_idx in (4, 5):  # butter / ice on hot stove burner
            return 3  # MELTS_INTO_LIQUID
        if a_idx == 0 and o_idx in (2, 3):  # thin glass / ceramic dropped 2m onto hard stove
            return 2  # SHATTERS_OR_CRACKS
        return 1  # stays intact / solid (iron, granite, cork/gently placed—avoid cork fire ambiguity!)
    # e_idx == 3: soft foam mattress
    return 1  # stays intact


def _emta_valid(e_idx: int, o_idx: int, a_idx: int) -> bool:
    # Exclude ambiguous combos (e.g. cork/plastic on red-hot stove burner could char/melt)
    if e_idx == 2 and o_idx in (0, 1):
        return False
    # Exclude butter/ice dropped from 2m onto concrete/burner (splatter vs crack ambiguity)
    if a_idx == 0 and o_idx in (4, 5) and e_idx in (1, 2):
        return False
    # Exclude glass/ceramic dropped 2m onto hot burner (thermal shock + impact overlap)
    if e_idx == 2 and a_idx == 0 and o_idx in (2, 3):
        return False
    return True


def _emta_prompt(e_name: str, o_name: str, a_name: str, idle_steps: int, variant: int) -> str:
    delay_phrase = f"After a {idle_steps * 5}-second pause, " if idle_steps > 0 else ""
    if variant == 0:
        body = (
            f"Physical observation:\n"
            f"1. Environment: A {e_name}.\n"
            f"2. Object: A {o_name}.\n"
            f"3. Event: {delay_phrase}the {o_name} is {a_name}.\n"
            f"Question: What is the primary physical outcome?\n"
        )
    else:
        body = (
            f"Material interaction log:\n"
            f"- Medium/surface: {e_name}.\n"
            f"- Tested item: {o_name}.\n"
            f"- Action: {delay_phrase}the item is {a_name}.\n"
            f"Select the resulting physical outcome:\n"
        )
    return (
        body
        + "A: Floats on the surface of the water\n"
        + "B: Sinks to the bottom or remains physically intact\n"
        + "C: Shatters or cracks from impact\n"
        + "D: Melts into liquid from heat\n"
        + "Answer with a single letter (A, B, C, or D):"
    )


# =============================================================================
# Candidate B3: Everyday Tool, Light, Electricity & Fluid Barrier (ETBC)
# =============================================================================
# Cross-domain context dependence: SAME material (clear glass vs copper) has
# OPPOSITE transmit/block behavior depending on whether t=0 domain is optical
# or electrical!
# Outcomes:
#   0 (A): PASSES_THROUGH       (light illuminates screen / bulb lights / water flows)
#   1 (B): BLOCKED_STOPPED      (opaque / insulator / closed plug blocks propagation)
#   2 (C): REFLECTED_REDIRECTED (mirror / angled deflector redirects beam or flow)
#   3 (D): INACTIVE_SOURCE_OFF  (source switched OFF -> no signal regardless of element)

ETBC_LABELS = ("PASSES_THROUGH", "BLOCKED_STOPPED", "REFLECTED_REDIRECTED", "INACTIVE_SOURCE_OFF")

# (name, anon_name, sensory_5d=[is_optical, is_electrical, is_fluid, path_open, medium_type])
ETBC_DOMAINS = [
    ("bright flashlight aimed straight at a white wall", "Setup-1", (1.0, 0.0, 0.0, 1.0, 0.1)),
    ("laser pointer aimed straight at a photo-sensor", "Setup-2", (1.0, 0.0, 0.0, 1.0, 0.2)),
    ("simple battery-and-lightbulb circuit with a small gap between the wires", "Setup-3", (0.0, 1.0, 0.0, 1.0, 0.5)),
    ("DC power supply and buzzer circuit with a small break in the wire", "Setup-4", (0.0, 1.0, 0.0, 1.0, 0.6)),
]

# (name, anon_name, sensory_5d=[optical_transparent, electrical_conductor, optical_reflective, solid_opaque, insulator])
ETBC_ELEMENTS = [
    ("clean pane of clear window glass", "Element-A", (1.0, 0.0, 0.0, 0.0, 1.0)),
    ("transparent acrylic sheet", "Element-B", (1.0, 0.0, 0.0, 0.0, 1.0)),
    ("thick bare copper bar", "Element-C", (0.0, 1.0, 0.0, 1.0, 0.0)),
    ("solid aluminum rod", "Element-D", (0.0, 1.0, 0.0, 1.0, 0.0)),
    ("flat silvered bathroom mirror angled at 45 degrees", "Element-E", (0.0, 0.0, 1.0, 1.0, 0.5)),
    ("polished stainless steel mirror angled at 45 degrees", "Element-F", (0.0, 0.0, 1.0, 1.0, 0.5)),
    ("thick block of dry rubber", "Element-G", (0.0, 0.0, 0.0, 1.0, 1.0)),
    ("slab of dry oak wood", "Element-H", (0.0, 0.0, 0.0, 1.0, 1.0)),
]

# (name, anon_name, sensory_2d=[source_on, source_off])
ETBC_SOURCES = [
    ("the power switch is turned ON", "State-On", (1.0, 0.0)),
    ("the power switch is turned OFF", "State-Off", (0.0, 1.0)),
]


def _etbc_valid(d_idx: int, e_idx: int, s_idx: int) -> bool:
    is_elec = d_idx >= 2
    # Mirrors angled at 45 deg are optical reflectors, not electrical circuit bridges
    if is_elec and e_idx in (4, 5):
        return False
    return True


def _etbc_outcome(d_idx: int, e_idx: int, s_idx: int) -> int:
    if s_idx == 1:  # source OFF
        return 3  # INACTIVE_SOURCE_OFF
    is_optical = d_idx < 2
    if is_optical:
        if e_idx in (0, 1):  # clear glass / acrylic -> light passes through
            return 0
        if e_idx in (4, 5):  # angled mirror -> reflected/redirected
            return 2
        return 1  # copper, aluminum, rubber, wood -> opaque -> blocked
    else:  # electrical circuit
        if e_idx in (2, 3):  # copper / aluminum -> conducts -> passes through
            return 0
        return 1  # glass, acrylic, rubber, wood -> insulators -> blocked


def _etbc_prompt(d_name: str, e_name: str, s_name: str, idle_steps: int, variant: int) -> str:
    delay_phrase = f"After {idle_steps * 5} seconds, " if idle_steps > 0 else ""
    if variant == 0:
        body = (
            f"Experimental setup:\n"
            f"1. Apparatus: A {d_name}.\n"
            f"2. Inserted item: A {e_name} is placed directly in the path/gap.\n"
            f"3. State: {delay_phrase}{s_name}.\n"
            f"Question: What happens to the light or electrical current?\n"
        )
    else:
        body = (
            f"Lab bench report:\n"
            f"- System: {d_name}.\n"
            f"- Placed in the path/gap: {e_name}.\n"
            f"- Power status: {delay_phrase}{s_name}.\n"
            f"Which outcome occurs?\n"
        )
    return (
        body
        + "A: Passes straight through to reach the target / power the device\n"
        + "B: Blocked or stopped from reaching the target despite power being on\n"
        + "C: Reflected or redirected away at an angle\n"
        + "D: Nothing is emitted or powered because the source is turned off\n"
        + "Answer with a single letter (A, B, C, or D):"
    )


# =============================================================================
# Unified Balanced Generator for B1, B2, B3
# =============================================================================

def _generate_candidate_pool(task_id: str) -> List[Tuple[str, int, str, Tuple[float, ...], Tuple[float, ...], Tuple[float, ...], str, str, str, str, str, str]]:
    """Return list of all valid (combo_key, y, label, f_ctx, f_obj, f_act, c_name, o_name, a_name, c_an, o_an, a_an)."""
    rows = []
    if task_id == "B1_PCSO":
        for ci, (cn, ca, fc) in enumerate(PCSO_CONTAINERS):
            for oi, (on, oa, fo) in enumerate(PCSO_OBJECTS):
                for ai, (an, aa, fa) in enumerate(PCSO_ACTIONS):
                    y = _pcso_outcome(ci, oi, ai)
                    rows.append((f"c{ci}_o{oi}_a{ai}", y, PCSO_LABELS[y], fc, fo, fa, cn, on, an, ca, oa, aa))
    elif task_id == "B2_EMTA":
        for ei, (en, ea, fe) in enumerate(EMTA_ENVS):
            for oi, (on, oa, fo) in enumerate(EMTA_OBJS):
                for ai, (an, aa, fa) in enumerate(EMTA_ACTS):
                    if not _emta_valid(ei, oi, ai):
                        continue
                    y = _emta_outcome(ei, oi, ai)
                    rows.append((f"e{ei}_o{oi}_a{ai}", y, EMTA_LABELS[y], fe, fo, fa, en, on, an, ea, oa, aa))
    elif task_id == "B3_ETBC":
        for di, (dn, da, fd) in enumerate(ETBC_DOMAINS):
            for ei, (en, ea, fe) in enumerate(ETBC_ELEMENTS):
                for si, (sn, sa, fs) in enumerate(ETBC_SOURCES):
                    if not _etbc_valid(di, ei, si):
                        continue
                    y = _etbc_outcome(di, ei, si)
                    rows.append((f"d{di}_e{ei}_s{si}", y, ETBC_LABELS[y], fd, fe, fs, dn, en, sn, da, ea, sa))
    else:
        raise ValueError(f"Unknown grounded task_id: {task_id}")
    return rows


def _make_prompt(task_id: str, c_n: str, o_n: str, a_n: str, idle: int, variant: int) -> str:
    if task_id == "B1_PCSO":
        return _pcso_prompt(c_n, o_n, a_n, idle, variant)
    if task_id == "B2_EMTA":
        return _emta_prompt(c_n, o_n, a_n, idle, variant)
    if task_id == "B3_ETBC":
        return _etbc_prompt(c_n, o_n, a_n, idle, variant)
    raise ValueError(task_id)


def build_discovery_screen(
    task_id: str,
    per_class: int = 6,
    seed: int = 20261205,
) -> List[GroundedEpisode]:
    """Build a strictly balanced discovery-only competence screen (4 * per_class episodes).

    Zero holdout episodes are touched or generated here.
    """
    pool = _generate_candidate_pool(task_id)
    by_cls: Dict[int, List] = {c: [] for c in range(NUM_CLASSES)}
    for row in pool:
        by_cls[row[1]].append(row)

    rng = np.random.default_rng(seed + sum(ord(ch) for ch in task_id))
    Q_base = _ortho_basis(seed=88000 + sum(ord(ch) for ch in task_id), dim=OBS_DIM)
    idle_choices = (0, 2, 4)

    episodes: List[GroundedEpisode] = []
    for cls in range(NUM_CLASSES):
        cands = list(by_cls[cls])
        assert len(cands) > 0, f"{task_id} has zero candidates for class {cls}"
        order = rng.permutation(len(cands))
        for k in range(per_class):
            row = cands[int(order[k % len(cands)])]
            combo_key, y, label, fc, fo, fa, cn, on, an, ca, oa, aa = row
            idle = int(idle_choices[k % len(idle_choices)])
            variant = int(k % 2)
            obs = _encode_sensory_stream(fc, fo, fa, idle, Q_base, rng)
            p_real = _make_prompt(task_id, cn, on, an, idle, variant)
            p_anon = _make_prompt(task_id, ca, oa, aa, idle, variant)
            episodes.append(
                GroundedEpisode(
                    task_id=task_id,
                    episode_id=f"{task_id}_disc_c{cls}_{k:02d}",
                    split="disc_screen",
                    family_id=f"{task_id}_disc_fam_{k % 4:02d}",
                    combo_key=combo_key,
                    verbal_variant=variant,
                    idle_steps=idle,
                    oracle_y=y,
                    outcome_label=label,
                    obs_seq=obs,
                    prompt_text=p_real,
                    anon_prompt_text=p_anon,
                )
            )
    return episodes


def build_grounded_task_splits(
    task_id: str,
    include_locked_holdout: bool = False,
    seed: int = 20261205,
) -> Dict[str, List[GroundedEpisode]]:
    """Build full compile_train / dev_val / (optional) locked_holdout_id / locked_holdout_ood splits.

    Holds out disjoint (context, object, action) combinations per class for OOD.
    """
    pool = _generate_candidate_pool(task_id)
    by_cls: Dict[int, List] = {c: [] for c in range(NUM_CLASSES)}
    for row in pool:
        by_cls[row[1]].append(row)

    rng = np.random.default_rng(seed + 1009 + sum(ord(ch) for ch in task_id))
    train_pool: Dict[int, List] = {c: [] for c in range(NUM_CLASSES)}
    ood_pool: Dict[int, List] = {c: [] for c in range(NUM_CLASSES)}
    for cls in range(NUM_CLASSES):
        cands = list(by_cls[cls])
        perm = rng.permutation(len(cands))
        cands = [cands[int(i)] for i in perm]
        n_ood = max(1, len(cands) // 3)
        ood_pool[cls] = cands[:n_ood]
        train_pool[cls] = cands[n_ood:] if len(cands) > n_ood else cands

    Q_base = _ortho_basis(seed=88000 + sum(ord(ch) for ch in task_id), dim=OBS_DIM)

    def make_split(
        split_name: str,
        fam_range: Sequence[int],
        src_pool: Dict[int, List],
        per_class_per_fam: int,
        idle_choices: Sequence[int],
    ) -> List[GroundedEpisode]:
        eps: List[GroundedEpisode] = []
        for f_idx in fam_range:
            fam_id = f"{task_id}_fam_{f_idx:02d}"
            frng = np.random.default_rng(91000 + f_idx * 131 + len(split_name) * 17)
            skew = frng.normal(0.0, 0.035, size=(OBS_DIM, OBS_DIM))
            skew = 0.5 * (skew - skew.T)
            q_f, _ = np.linalg.qr((np.eye(OBS_DIM) + skew) @ Q_base)
            dots = np.sum(q_f * Q_base, axis=0)
            q_f = (q_f * np.where(dots < 0, -1.0, 1.0)[None, :]).astype(np.float32)

            idx_in_fam = 0
            for cls in range(NUM_CLASSES):
                cands = src_pool[cls]
                for k in range(per_class_per_fam):
                    row = cands[(f_idx + k) % len(cands)]
                    combo_key, y, label, fc, fo, fa, cn, on, an, ca, oa, aa = row
                    idle = int(idle_choices[idx_in_fam % len(idle_choices)])
                    variant = int((f_idx + k) % 2)
                    obs = _encode_sensory_stream(fc, fo, fa, idle, q_f, frng)
                    p_real = _make_prompt(task_id, cn, on, an, idle, variant)
                    p_anon = _make_prompt(task_id, ca, oa, aa, idle, variant)
                    eps.append(
                        GroundedEpisode(
                            task_id=task_id,
                            episode_id=f"{split_name}_{fam_id}_{idx_in_fam:03d}",
                            split=split_name,
                            family_id=fam_id,
                            combo_key=combo_key,
                            verbal_variant=variant,
                            idle_steps=idle,
                            oracle_y=y,
                            outcome_label=label,
                            obs_seq=obs,
                            prompt_text=p_real,
                            anon_prompt_text=p_anon,
                        )
                    )
                    idx_in_fam += 1
        return eps

    splits: Dict[str, List[GroundedEpisode]] = {
        # 8 compile families x 16 eps (4/class) = 128 compile episodes
        "compile_train": make_split("compile_train", range(0, 8), train_pool, 4, [0, 2, 4]),
        # 4 dev families x 16 eps (4/class) = 64 dev episodes
        "dev_val": make_split("dev_val", range(8, 12), train_pool, 4, [0, 2, 4]),
    }
    if include_locked_holdout:
        # 8 independent holdout ID families x 16 eps = 128 eps
        splits["locked_holdout_id"] = make_split("locked_holdout_id", range(12, 20), train_pool, 4, [0, 2, 4])
        # 8 independent holdout OOD families x 16 eps = 128 eps (disjoint OOD combos + unseen idle=8)
        splits["locked_holdout_ood"] = make_split("locked_holdout_ood", range(20, 28), ood_pool, 4, [0, 4, 8])
    return splits


def grounded_splits_sha256(splits: Dict[str, List[GroundedEpisode]]) -> str:
    h = hashlib.sha256()
    for name in sorted(splits.keys()):
        for ep in splits[name]:
            h.update(f"{ep.episode_id}:{ep.combo_key}:{ep.idle_steps}:{ep.oracle_y}".encode())
            h.update(ep.obs_seq.tobytes())
    return h.hexdigest()
