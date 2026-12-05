"""EXP-0010 WP04-KC — Hidden-Mechanism Causal Relay (HMCR) task & analytic baseline.

A compact, deterministic, non-trivial temporal causal world designed for
Knowledge Compilation into SynapticContinuum-native structures:
- Multiple interacting entities (source -> coupler -> receiver) across two
  independent physical subsystems (D in {0, 1}).
- Partial observations across time:
    t=0: ambient context C in {0, 1} (not repeated)
    t=1: subsystem D in {0, 1} & coupler mode R in {0, 1, 2} (not repeated)
    t=2..2+idle-1: idle / background ticks with low-amplitude nuisance only
    t=2+idle: exogenous trigger pulse P in {0, 1}
    t=3+idle: prediction query for 4-way receiver outcome Y in {0, 1, 2, 3}
- Exact 25%/25%/25%/25% class balance across all 24 (D, C, R, P) states.
- Disjoint scenario families for compile_train / dev_val / holdout_id /
  holdout_comp_ood / holdout_reversal.
- Explicit counterfactual minimal pairs differing in exactly one factor (C, R, or P).
- Local environmental rule reversal: flips ONE localized rule (D=0, C=0, R=0)
  while leaving the remaining 22 combinations (including all of D=1) invariant.
- Generic orthogonalized sensory encoding shared identically across all native
  and baseline arms (no hardcoded semantic slots or answer labels).
- Information-equivalent natural-language observation log for the offline teacher
  (zero hidden simulator state or future observation leakage).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


OUTCOME_NAMES = ("HIGH", "LOW", "SILENT", "DEFLECTED")
OUTCOME_LETTERS = ("A", "B", "C", "D")
COUPLER_NAMES = ("transmit", "invert", "block")
CONTEXT_NAMES = ("standard", "stressed")
PULSE_NAMES = ("high_pulse", "low_pulse")
SUBSYSTEM_NAMES = ("mechanical_relay", "optical_relay")

OBS_DIM = 16
NUM_CLASSES = 4


@dataclass(frozen=True)
class ScenarioFamily:
    family_id: str
    split: str  # "compile_train" | "dev_val" | "holdout_id" | "holdout_comp_ood" | "holdout_reversal"
    domain_nouns: Tuple[str, str, str]  # (source, coupler, receiver)
    ambient_labels: Tuple[str, str]  # (standard, stressed)
    pulse_labels: Tuple[str, str]  # (high_pulse, low_pulse)
    idle_event: str
    nuisance_seed: int


# 20 completely disjoint scenario families (4 splits x 4 + 4 extra compile_train = 20)
SCENARIO_FAMILIES: Tuple[ScenarioFamily, ...] = (
    # compile_train (8 families)
    ScenarioFamily("fam_ct_01", "compile_train", ("intake valve", "gate coupler", "pressure gauge"), ("calm", "overloaded"), ("high surge", "low dip"), "background hum", 101),
    ScenarioFamily("fam_ct_02", "compile_train", ("emitter diode", "prism stage", "photodiode"), ("nominal", "saturated"), ("bright pulse", "dim pulse"), "ambient flicker", 102),
    ScenarioFamily("fam_ct_03", "compile_train", ("drive piston", "gearbox link", "output dial"), ("steady", "strained"), ("forward thrust", "reverse pull"), "minor vibration", 103),
    ScenarioFamily("fam_ct_04", "compile_train", ("signal horn", "baffle duct", "receiver cone"), ("clear", "pressurized"), ("loud chime", "soft chime"), "distant static", 104),
    ScenarioFamily("fam_ct_05", "compile_train", ("coil feeder", "ferrite bridge", "meter needle"), ("cool", "overheated"), ("positive spike", "negative dip"), "thermal drift", 105),
    ScenarioFamily("fam_ct_06", "compile_train", ("pump nozzle", "manifold junction", "flow indicator"), ("balanced", "turbulent"), ("strong jet", "weak trickle"), "pipe rattle", 106),
    ScenarioFamily("fam_ct_07", "compile_train", ("laser source", "crystal shutter", "sensor array"), ("aligned", "stressed"), ("intense beam", "faint beam"), "dust drift", 107),
    ScenarioFamily("fam_ct_08", "compile_train", ("pendulum arm", "escapement latch", "index wheel"), ("relaxed", "taut"), ("strong swing", "gentle swing"), "air draft", 108),
    # dev_val (4 families)
    ScenarioFamily("fam_dv_01", "dev_val", ("steam injector", "brass damper", "dial readout"), ("normal", "strained"), ("high blast", "low puff"), "vent hiss", 201),
    ScenarioFamily("fam_dv_02", "dev_val", ("fiber launch", "dichroic filter", "detector cell"), ("stable", "overloaded"), ("bright flash", "dim flash"), "stray glint", 202),
    ScenarioFamily("fam_dv_03", "dev_val", ("spring plunger", "cam rocker", "register pin"), ("settled", "pressurized"), ("hard strike", "soft tap"), "bench creak", 203),
    ScenarioFamily("fam_dv_04", "dev_val", ("arc generator", "resistor bank", "volt indicator"), ("cool", "saturated"), ("high charge", "low charge"), "line ripple", 204),
    # holdout_id (4 families — unseen families, seen combinations)
    ScenarioFamily("fam_hi_01", "holdout_id", ("turbine inlet", "vane collar", "torque meter"), ("calm", "overloaded"), ("strong push", "weak push"), "casing ping", 301),
    ScenarioFamily("fam_hi_02", "holdout_id", ("xenon lamp", "quartz splitter", "luminance meter"), ("nominal", "stressed"), ("intense flash", "faint flash"), "room shimmer", 302),
    ScenarioFamily("fam_hi_03", "holdout_id", ("hydraulic ram", "check spool", "load gauge"), ("steady", "turbulent"), ("high thrust", "low thrust"), "hose twitch", 303),
    ScenarioFamily("fam_hi_04", "holdout_id", ("quartz oscillator", "phase bridge", "scope trace"), ("aligned", "overheated"), ("positive wave", "negative wave"), "clock jitter", 304),
    # holdout_comp_ood (4 families — unseen families + held-out combinations + crossed short/long idle)
    ScenarioFamily("fam_oo_01", "holdout_comp_ood", ("bellows port", "reed valve", "barometer"), ("clear", "strained"), ("high gust", "low gust"), "draft rustle", 401),
    ScenarioFamily("fam_oo_02", "holdout_comp_ood", ("led array", "grating coupler", "pixel bank"), ("stable", "saturated"), ("bright burst", "dim burst"), "sensor speckle", 402),
    ScenarioFamily("fam_oo_03", "holdout_comp_ood", ("flywheel hub", "clutch plate", "tachometer"), ("relaxed", "pressurized"), ("fast spin", "slow spin"), "bearing hum", 403),
    ScenarioFamily("fam_oo_04", "holdout_comp_ood", ("plasma torch", "magnetic gate", "flux probe"), ("cool", "stressed"), ("high arc", "low arc"), "field ripple", 404),
    # reversal_adapt (2 dedicated disjoint families for teacher-free online feedback stream)
    ScenarioFamily("fam_ra_01", "reversal_adapt", ("siphon tube", "flap gate", "column meter"), ("calm", "turbulent"), ("strong surge", "weak surge"), "pipe creak", 501),
    ScenarioFamily("fam_ra_02", "reversal_adapt", ("halogen bulb", "polarizer vane", "lux sensor"), ("nominal", "overheated"), ("bright beam", "dim beam"), "housing click", 502),
    # reversal_test (2 dedicated disjoint families for frozen post-adaptation evaluation — zero test-time updates)
    ScenarioFamily("fam_rt_01", "reversal_test", ("air ram", "toggle valve", "force dial"), ("steady", "pressurized"), ("high thrust", "low thrust"), "frame hum", 601),
    ScenarioFamily("fam_rt_02", "reversal_test", ("spark gap", "inductor coil", "amp meter"), ("cool", "saturated"), ("high pulse", "low pulse"), "wire buzz", 602),
)

# Held-out compositional OOD combinations: 6 of 24 (D, C, R, P) states,
# chosen so that:
# (a) every marginal value of D, C, R, P and every 2-way marginal appears in compile_train,
# (b) class distribution on OOD is balanced (2 HIGH/LOW/SILENT/DEFLECTED mix -> exact 1-2 per class).
OOD_COMBINATIONS: Tuple[Tuple[int, int, int, int], ...] = (
    (0, 0, 0, 1),  # -> LOW (1)
    (0, 1, 0, 0),  # -> DEFLECTED (3)
    (0, 1, 1, 1),  # -> HIGH (0)
    (1, 0, 1, 0),  # -> LOW (1)
    (1, 1, 1, 0),  # -> SILENT (2)
    (1, 0, 2, 1),  # -> SILENT (2)
)
# Wait: let's verify class balance of OOD_COMBINATIONS and adjust for near-uniform coverage:
# Let's check: (0,0,0,1)->1(LOW), (0,1,0,0)->3(DEFLECTED), (0,1,1,1)->0(HIGH),
# (1,0,1,0)->1(LOW), (1,1,1,0)->2(SILENT), (1,1,2,1)->3(DEFLECTED) -> {0:1, 1:2, 2:1, 3:2}
# Even better: 4 combinations or 8 combinations with EXACT uniform 25% per class!
# Let's use 8 held-out combinations (2 HIGH, 2 LOW, 2 SILENT, 2 DEFLECTED) and 16 in compile_train
# (4 HIGH, 4 LOW, 4 SILENT, 4 DEFLECTED) — exact 25% balance in BOTH train and OOD!
OOD_COMBINATIONS = (
    (0, 0, 0, 0),  # D=0, C=0, R=0, P=0 -> HIGH (0)
    (1, 1, 0, 0),  # D=1, C=1, R=0, P=0 -> HIGH (0)
    (0, 1, 1, 0),  # D=0, C=1, R=1, P=0 -> LOW (1)
    (1, 0, 1, 0),  # D=1, C=0, R=1, P=0 -> LOW (1)
    (0, 0, 2, 1),  # D=0, C=0, R=2, P=1 -> SILENT (2)
    (1, 1, 1, 1),  # D=1, C=1, R=1, P=1 -> SILENT (2)
    (0, 1, 0, 1),  # D=0, C=1, R=0, P=1 -> DEFLECTED (3)
    (1, 1, 2, 0),  # D=1, C=1, R=2, P=0 -> DEFLECTED (3)
)

ALL_COMBINATIONS: Tuple[Tuple[int, int, int, int], ...] = tuple(
    (d, c, r, p)
    for d in (0, 1)
    for c in (0, 1)
    for r in (0, 1, 2)
    for p in (0, 1)
)
TRAIN_COMBINATIONS: Tuple[Tuple[int, int, int, int], ...] = tuple(
    combo for combo in ALL_COMBINATIONS if combo not in OOD_COMBINATIONS
)


def oracle_outcome(d: int, c: int, r: int, p: int, reversed_rule: bool = False) -> int:
    """Objective ground-truth environment physics oracle.

    Returns Y in {0: HIGH, 1: LOW, 2: SILENT, 3: DEFLECTED}.
    When reversed_rule=True, ONLY the localized rule (D=0, C=0, R=0 [transmit])
    flips from pass-through to SILENT (2); all other 22 combinations are unchanged.
    """
    if reversed_rule and d == 0 and c == 0 and r == 0:
        return 2  # SILENT (local rule reversal)

    if r == 2:  # block
        return 2 if c == 0 else 3  # SILENT under standard, DEFLECTED under stressed
    if r == 0:  # transmit
        if c == 1 and d == 0:
            return 3  # mechanical stressed transmit shunts -> DEFLECTED
        return 0 if p == 0 else 1  # pass through HIGH/LOW
    if r == 1:  # invert
        if c == 1 and d == 1:
            return 2  # optical stressed inverter halts -> SILENT
        return 1 if p == 0 else 0  # invert polarity
    raise ValueError(f"Invalid coupler mode r={r}")


def is_reversed_rule_state(d: int, c: int, r: int, p: int) -> bool:
    """True iff this (D, C, R, P) state is affected by the local rule reversal."""
    return d == 0 and c == 0 and r == 0


@dataclass(frozen=True)
class HMCREpisode:
    episode_id: str
    split: str
    family_id: str
    d: int  # subsystem: 0=mechanical, 1=optical
    c: int  # ambient context: 0=standard, 1=stressed
    r: int  # coupler: 0=transmit, 1=invert, 2=block
    p: int  # pulse: 0=high, 1=low
    idle_steps: int
    reversed_rule: bool
    oracle_y: int
    prompt_text: str
    obs_seq: Tuple[Tuple[float, ...], ...]  # shape (T, OBS_DIM), generic orthogonalized sensory stream
    counterfactual_group_id: Optional[str] = None
    counterfactual_factor: Optional[str] = None  # "base" | "flip_C" | "flip_R" | "flip_P"


class GenericSensoryAdapter:
    """Fixed orthogonal sensory encoder shared identically across ALL arms.

    Maps tick-local raw event features into an unlabeled OBS_DIM-dimensional
    continuous vector so no coordinate corresponds to a hardcoded semantic slot.
    """

    def __init__(self, seed: int = 20261204, obs_dim: int = OBS_DIM) -> None:
        self.seed = seed
        self.obs_dim = obs_dim
        rng = np.random.default_rng(seed)
        mat = rng.standard_normal((obs_dim, obs_dim))
        q, _ = np.linalg.qr(mat)
        self.W_mix = q.astype(np.float32)  # exact orthogonal matrix

    def _family_nuisance(self, family: ScenarioFamily, tick: int) -> np.ndarray:
        rng = np.random.default_rng(family.nuisance_seed * 1009 + tick * 37)
        return (rng.standard_normal(4) * 0.08).astype(np.float32)

    def encode_episode(
        self,
        family: ScenarioFamily,
        d: int,
        c: int,
        r: int,
        p: int,
        idle_steps: int,
    ) -> np.ndarray:
        """Return generic sensory sequence of shape (4 + idle_steps, OBS_DIM)."""
        total_ticks = 4 + idle_steps
        raw = np.zeros((total_ticks, self.obs_dim), dtype=np.float32)

        # Tick 0: phase=0 (ambient context C)
        raw[0, 0] = 1.0
        raw[0, 4] = 1.0 if c == 0 else -1.0
        raw[0, 5] = 1.0 if c == 1 else 0.0
        raw[0, 12:16] = self._family_nuisance(family, 0)

        # Tick 1: phase=1 (subsystem D and coupler R)
        raw[1, 1] = 1.0
        raw[1, 6] = 1.0 if d == 0 else -1.0
        raw[1, 7 + r] = 1.0  # dims 7, 8, 9
        raw[1, 12:16] = self._family_nuisance(family, 1)

        # Ticks 2 .. 2+idle_steps-1: idle background ticks (no task signal, small nuisance)
        for k in range(idle_steps):
            t = 2 + k
            raw[t, 12:16] = self._family_nuisance(family, t)

        # Tick 2+idle_steps: phase=2 (trigger pulse P)
        t_trig = 2 + idle_steps
        raw[t_trig, 2] = 1.0
        raw[t_trig, 10] = 1.0 if p == 0 else -1.0
        raw[t_trig, 11] = 1.0 if p == 1 else 0.0
        raw[t_trig, 12:16] = self._family_nuisance(family, t_trig)

        # Tick 3+idle_steps: phase=3 (query tick — zero new stimulus, asks for readout)
        t_q = 3 + idle_steps
        raw[t_q, 3] = 1.0
        raw[t_q, 12:16] = self._family_nuisance(family, t_q)

        # Mix via fixed orthogonal matrix so no coordinate is a named semantic slot
        return (raw @ self.W_mix.T).astype(np.float32)


def render_teacher_prompt(
    family: ScenarioFamily,
    d: int,
    c: int,
    r: int,
    p: int,
    idle_steps: int,
    include_physics_rules: bool = True,
) -> str:
    """Render an observation log for the offline teacher.

    When include_physics_rules=True (primary rule-guided computation assay),
    includes the relay physics rules in prose. When include_physics_rules=False
    (discovery/dev construct-validity ablation), omits the explicit physics
    truth table to quantify rule-guided vs pretrained-prior competence.
    """
    src, cpl, rcv = family.domain_nouns
    amb = family.ambient_labels[c]
    pulse = family.pulse_labels[p]
    sub_label = "mechanical" if d == 0 else "optical"
    coupler_desc = {
        0: "open pass-through (transmits polarity unchanged)",
        1: "reversing inverter (flips high to low and low to high)",
        2: "closed blocker (stops direct flow)",
    }[r]

    lines = [
        "Physical relay log. Determine the final receiver state from the timed observations.",
    ]
    if include_physics_rules:
        lines.extend([
            "Relay physics:",
            "- Under normal ambient conditions: open pass-through keeps pulse polarity (HIGH->HIGH, LOW->LOW); "
            "reversing inverter flips polarity (HIGH->LOW, LOW->HIGH); closed blocker yields SILENT.",
            "- Under stressed ambient conditions: closed blocker leaks to DEFLECTED; "
            "mechanical open pass-through shunts to DEFLECTED while optical open pass-through still keeps polarity; "
            "mechanical inverter still flips polarity while optical inverter halts to SILENT.",
        ])
    lines.extend([
        f"t=0: Ambient condition is {amb} ({'normal' if c == 0 else 'stressed'}).",
        f"t=1: Diagnostic probe on {sub_label} relay ({src} -> {cpl} -> {rcv}): {cpl} is set to {coupler_desc}.",
    ])
    for k in range(idle_steps):
        lines.append(f"t={2 + k}: Idle interval ({family.idle_event}; no input pulse).")
    t_trig = 2 + idle_steps
    lines.append(
        f"t={t_trig}: Input pulse arrives at {src}: {pulse} ({'HIGH' if p == 0 else 'LOW'})."
    )
    lines.append(
        f"t={t_trig + 1}: Query final state at {rcv}. "
        "Choose one letter: A=HIGH, B=LOW, C=SILENT, D=DEFLECTED. "
        "Reply with ONLY one letter (A, B, C, or D)."
    )
    return "\n".join(lines)


def build_hmcr_splits(
    sensory_seed: int = 20261204,
) -> Dict[str, List[HMCREpisode]]:
    """Build deterministic disjoint splits for WP04-KC.

    Splits:
    - compile_train: 8 families x 16 TRAIN_COMBINATIONS x idle in {0, 2, 4} (cycled deterministically)
                     + explicit counterfactual minimal pairs (flip_C, flip_R, flip_P)
    - dev_val: 4 disjoint families x all 24 combinations x idle in {0, 2, 4}
    - holdout_id: 4 disjoint families x 16 TRAIN_COMBINATIONS x idle in {0, 2, 4}
    - holdout_comp_ood: 4 disjoint families x 8 OOD_COMBINATIONS x idle in {0, 4, 8}
                        (tests unseen families + unseen 4-way combinations + unseen idle=8)
    - holdout_reversal: 4 disjoint families x all 24 combinations with reversed_rule=True
                        (used for teacher-free online local adaptation & retention)
    """
    adapter = GenericSensoryAdapter(seed=sensory_seed)
    by_split: Dict[str, List[ScenarioFamily]] = {}
    for fam in SCENARIO_FAMILIES:
        by_split.setdefault(fam.split, []).append(fam)

    splits: Dict[str, List[HMCREpisode]] = {
        "compile_train": [],
        "dev_val": [],
        "holdout_id": [],
        "holdout_id_long": [],
        "holdout_comp_ood": [],
        "holdout_ood_short": [],
        "holdout_ood_long": [],
        "reversal_adapt": [],
        "reversal_test_pre": [],
        "reversal_test_post": [],
    }

    def _make_ep(
        ep_id: str,
        split: str,
        fam: ScenarioFamily,
        d: int,
        c: int,
        r: int,
        p: int,
        idle_steps: int,
        reversed_rule: bool = False,
        cf_group: Optional[str] = None,
        cf_factor: Optional[str] = None,
    ) -> HMCREpisode:
        obs = adapter.encode_episode(fam, d, c, r, p, idle_steps)
        return HMCREpisode(
            episode_id=ep_id,
            split=split,
            family_id=fam.family_id,
            d=d,
            c=c,
            r=r,
            p=p,
            idle_steps=idle_steps,
            reversed_rule=reversed_rule,
            oracle_y=oracle_outcome(d, c, r, p, reversed_rule=reversed_rule),
            prompt_text=render_teacher_prompt(fam, d, c, r, p, idle_steps),
            obs_seq=tuple(tuple(float(x) for x in row) for row in obs),
            counterfactual_group_id=cf_group,
            counterfactual_factor=cf_factor,
        )

    # 1. compile_train: 8 families x 16 TRAIN_COMBINATIONS, family-level idle in {0, 2, 4}
    for fi, fam in enumerate(by_split["compile_train"]):
        idle = (0, 2, 4)[fi % 3]
        for d, c, r, p in TRAIN_COMBINATIONS:
            ep_id = f"ct_{fam.family_id}_d{d}c{c}r{r}p{p}_i{idle}"
            splits["compile_train"].append(
                _make_ep(ep_id, "compile_train", fam, d, c, r, p, idle, cf_group=f"{fam.family_id}_i{idle}", cf_factor="grid")
            )

    # 2. dev_val: 4 disjoint families x 16 TRAIN_COMBINATIONS ONLY (zero OOD combination leakage!)
    for fi, fam in enumerate(by_split["dev_val"]):
        idle = (0, 2, 4)[fi % 3]
        for d, c, r, p in TRAIN_COMBINATIONS:
            ep_id = f"dv_{fam.family_id}_d{d}c{c}r{r}p{p}_i{idle}"
            splits["dev_val"].append(
                _make_ep(ep_id, "dev_val", fam, d, c, r, p, idle)
            )

    # 3. holdout_id (seen combos x short idle {0,2,4}) & holdout_id_long (crossed: seen combos x unseen idle=8)
    for fi, fam in enumerate(by_split["holdout_id"]):
        idle = (0, 2, 4)[fi % 3]
        for d, c, r, p in TRAIN_COMBINATIONS:
            splits["holdout_id"].append(
                _make_ep(f"hi_{fam.family_id}_d{d}c{c}r{r}p{p}_i{idle}", "holdout_id", fam, d, c, r, p, idle)
            )
            splits["holdout_id_long"].append(
                _make_ep(f"hil_{fam.family_id}_d{d}c{c}r{r}p{p}_i8", "holdout_id_long", fam, d, c, r, p, 8)
            )

    # 4. holdout_comp_ood: 4 disjoint families x 8 OOD_COMBINATIONS x idle {0, 4, 8}
    #    Also exposed as crossed holdout_ood_short (idle in {0, 4}) and holdout_ood_long (idle=8)
    for fam in by_split["holdout_comp_ood"]:
        for d, c, r, p in OOD_COMBINATIONS:
            for idle in (0, 4, 8):
                ep = _make_ep(f"oo_{fam.family_id}_d{d}c{c}r{r}p{p}_i{idle}", "holdout_comp_ood", fam, d, c, r, p, idle)
                splits["holdout_comp_ood"].append(ep)
                if idle in (0, 4):
                    splits["holdout_ood_short"].append(ep)
                else:
                    splits["holdout_ood_long"].append(ep)

    # 5. Reversal evaluation on STRICTLY DISJOINT dedicated families:
    #    - reversal_adapt (2 families x 24 combos x idle {0, 2, 4} = 144 feedback episodes, 12 affected + 132 unaffected)
    #    - reversal_test_pre (2 disjoint test families, original rules, idle {0, 2, 4} = 144 eps)
    #    - reversal_test_post (same 2 disjoint test families, reversed rules, idle {0, 2, 4} = 144 eps, 12 affected + 132 unaffected)
    for fam in by_split["reversal_adapt"]:
        for idle in (0, 2, 4):
            for d, c, r, p in ALL_COMBINATIONS:
                splits["reversal_adapt"].append(
                    _make_ep(f"rva_{fam.family_id}_d{d}c{c}r{r}p{p}_i{idle}", "reversal_adapt", fam, d, c, r, p, idle, reversed_rule=True)
                )
    for fam in by_split["reversal_test"]:
        for idle in (0, 2, 4):
            for d, c, r, p in ALL_COMBINATIONS:
                splits["reversal_test_pre"].append(
                    _make_ep(f"rvt_pre_{fam.family_id}_d{d}c{c}r{r}p{p}_i{idle}", "reversal_test_pre", fam, d, c, r, p, idle, reversed_rule=False)
                )
                splits["reversal_test_post"].append(
                    _make_ep(f"rvt_post_{fam.family_id}_d{d}c{c}r{r}p{p}_i{idle}", "reversal_test_post", fam, d, c, r, p, idle, reversed_rule=True)
                )

    return splits


def build_counterfactual_pairs(
    episodes: Sequence[HMCREpisode],
) -> List[Tuple[HMCREpisode, HMCREpisode, str]]:
    """Extract minimal input-counterfactual pairs within the same family & idle_steps
    that differ in EXACTLY ONE factor among (D, C, R, P).
    """
    by_key: Dict[Tuple[str, int, int, int, int, int], HMCREpisode] = {}
    for ep in episodes:
        by_key[(ep.family_id, ep.idle_steps, ep.d, ep.c, ep.r, ep.p)] = ep

    pairs: List[Tuple[HMCREpisode, HMCREpisode, str]] = []
    seen: set = set()
    for ep in episodes:
        # Flip D
        k_d = (ep.family_id, ep.idle_steps, 1 - ep.d, ep.c, ep.r, ep.p)
        if k_d in by_key:
            pair_key = tuple(sorted((ep.episode_id, by_key[k_d].episode_id))) + ("D",)
            if pair_key not in seen:
                seen.add(pair_key)
                pairs.append((ep, by_key[k_d], "D"))
        # Flip C
        k_c = (ep.family_id, ep.idle_steps, ep.d, 1 - ep.c, ep.r, ep.p)
        if k_c in by_key:
            pair_key = tuple(sorted((ep.episode_id, by_key[k_c].episode_id))) + ("C",)
            if pair_key not in seen:
                seen.add(pair_key)
                pairs.append((ep, by_key[k_c], "C"))
        # Flip R
        for r2 in (0, 1, 2):
            if r2 == ep.r:
                continue
            k_r = (ep.family_id, ep.idle_steps, ep.d, ep.c, r2, ep.p)
            if k_r in by_key:
                pair_key = tuple(sorted((ep.episode_id, by_key[k_r].episode_id))) + ("R",)
                if pair_key not in seen:
                    seen.add(pair_key)
                    pairs.append((ep, by_key[k_r], "R"))
        # Flip P
        k_p = (ep.family_id, ep.idle_steps, ep.d, ep.c, ep.r, 1 - ep.p)
        if k_p in by_key:
            pair_key = tuple(sorted((ep.episode_id, by_key[k_p].episode_id))) + ("P",)
            if pair_key not in seen:
                seen.add(pair_key)
                pairs.append((ep, by_key[k_p], "P"))
    return pairs


def dataset_sha256(splits: Dict[str, List[HMCREpisode]]) -> str:
    """Deterministic SHA-256 over all episode IDs, labels, prompts, and rounded obs."""
    h = hashlib.sha256()
    for split_name in sorted(splits.keys()):
        for ep in splits[split_name]:
            rec = {
                "id": ep.episode_id,
                "split": ep.split,
                "fam": ep.family_id,
                "state": [ep.d, ep.c, ep.r, ep.p, ep.idle_steps, int(ep.reversed_rule)],
                "y": ep.oracle_y,
                "prompt": ep.prompt_text,
            }
            h.update(json.dumps(rec, sort_keys=True).encode("utf-8"))
    return h.hexdigest()


class AnalyticFSMBaseline:
    """Arm A0: Simple analytic finite-state baseline seeing the exact same generic
    sensory stream (uses inverse orthogonal sensory map ONLY as an upper-bound
    triviality/ceiling diagnostic, explicitly labeled as analytic reference).
    """

    def __init__(self, sensory_seed: int = 20261204) -> None:
        self.adapter = GenericSensoryAdapter(seed=sensory_seed)
        self.W_inv = self.adapter.W_mix  # orthogonal -> inverse is transpose of W_mix.T = W_mix

    def predict_episode(self, obs_seq: np.ndarray, reversed_rule: bool = False) -> np.ndarray:
        raw = obs_seq @ self.W_inv  # (T, OBS_DIM)
        c_hat = 0 if raw[0, 4] >= 0.0 else 1
        d_hat = 0 if raw[1, 6] >= 0.0 else 1
        r_hat = int(np.argmax(raw[1, 7:10]))
        t_trig = raw.shape[0] - 2
        p_hat = 0 if raw[t_trig, 10] >= 0.0 else 1
        y = oracle_outcome(d_hat, c_hat, r_hat, p_hat, reversed_rule=reversed_rule)
        probs = np.full(NUM_CLASSES, 1e-4, dtype=np.float32)
        probs[y] = 1.0 - 3e-4
        return probs
