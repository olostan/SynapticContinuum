"""EXP-0010 WP05-KC Part B — Grounded Pretrained-Knowledge Task Families (v2, Canonical-Group Split).

Addresses all PI Checklist B & D requirements:
  1. Canonical feature-equivalence grouping (`canonical_group_id`) computed directly from
     noise-free sensory feature tuples `(f_ctx, f_obj, f_act)`. Train and locked OOD holdout
     are strictly disjoint by `canonical_group_id` — ZERO duplicate latent sensory tuples
     across train and OOD.
  2. Expanded `B3_ETBC` (Light, Dry Low-Voltage Electricity & Fluid Barrier) with >=8 distinct
     canonical conditions per class (including Class C REFLECTED_REDIRECTED across optical
     mirrors/prisms and fluid pipe elbows/deflectors). Distinct continuous physical cues per
     material/apparatus; idealized physics assumptions explicitly documented.
  3. Tightened `B1_PCSO` (Containment, Support & Obstruction) eliminating liquid-on-tabletop
     ambiguity: liquids/fine granular substances appear only with enclosed/mesh containers;
     flat walled supports pair exclusively with solid rolling/sliding objects.
  4. Full cryptographic hashing (`grounded_splits_sha256`) covering prompt text, anon prompt
     text, canonical group IDs, oracle labels, and sensory tensors.
  5. Disjoint Online Reversal splits (`reversal_adapt`, `reversal_test_pre`, `reversal_test_post`)
     implementing an explicit local physical condition change (clearly labeled as a distinct
     teacher-free adaptation assay, separate from pretrained world knowledge).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np


OBS_DIM = 16
NUM_CLASSES = 4
OUTCOME_LETTERS = ("A", "B", "C", "D")
SENSORY_ENCODING_VERSION = "wp05_grounded_ortho16_v2"


@dataclass
class GroundedEpisode:
    task_id: str
    episode_id: str
    split: str
    family_id: str
    canonical_group_id: str
    combo_key: str
    verbal_variant: int
    idle_steps: int
    oracle_y: int
    outcome_label: str
    is_reversal_affected: bool
    obs_seq: np.ndarray       # (T, OBS_DIM) float32
    prompt_text: str          # Natural language observable description (ZERO rule table)
    anon_prompt_text: str     # Anonymized-entity control prompt


def _ortho_basis(seed: int, dim: int = OBS_DIM) -> np.ndarray:
    rng = np.random.default_rng(seed)
    m = rng.standard_normal((dim, dim))
    q, r = np.linalg.qr(m)
    s = np.sign(np.diag(r))
    s[s == 0] = 1.0
    return (q * s[None, :]).astype(np.float32)


def _canonical_id(f_ctx: Sequence[float], f_obj: Sequence[float], f_act: Sequence[float], y: int) -> str:
    vec = [round(float(x), 2) for x in list(f_ctx) + list(f_obj) + list(f_act)]
    raw = f"{vec}:y={y}".encode()
    return hashlib.sha256(raw).hexdigest()[:12]


def _encode_sensory_stream(
    f_ctx: Sequence[float],
    f_obj: Sequence[float],
    f_act: Sequence[float],
    idle_steps: int,
    proj_Q: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    T = 4 + idle_steps
    raw = np.zeros((T, OBS_DIM), dtype=np.float32)
    raw[0, 0:5] = np.asarray(f_ctx, dtype=np.float32)
    raw[0, 12] = 0.8
    raw[1, 5:10] = np.asarray(f_obj, dtype=np.float32)
    raw[1, 13] = 0.8
    if idle_steps > 0:
        raw[2 : 2 + idle_steps, :] = rng.normal(0.0, 0.025, size=(idle_steps, OBS_DIM)).astype(np.float32)
    raw[2 + idle_steps, 10:12] = np.asarray(f_act, dtype=np.float32)
    raw[2 + idle_steps, 14] = 0.8
    raw[3 + idle_steps, 15] = 1.0
    for t in (0, 1, 2 + idle_steps, 3 + idle_steps):
        raw[t] += rng.normal(0.0, 0.015, size=(OBS_DIM,)).astype(np.float32)
    return (raw @ proj_Q.T).astype(np.float32)


# =============================================================================
# Primary Grounded Task: B3_ETBC (Light, Dry Low-Voltage Electricity & Fluid Barrier)
# =============================================================================
ETBC_LABELS = ("PASSES_THROUGH", "BLOCKED_STOPPED", "REFLECTED_REDIRECTED", "INACTIVE_SOURCE_OFF")

# (name, anon_name, domain_kind, sensory_5d=[is_optical, is_electrical, is_fluid, path_open, intensity_cue])
ETBC_DOMAINS = [
    ("bright LED flashlight aimed straight at a white screen", "Setup-1", "opt", (1.0, 0.0, 0.0, 1.0, 0.2)),
    ("narrow green laser pointer aimed straight at a photo-detector", "Setup-2", "opt", (1.0, 0.0, 0.0, 1.0, 0.4)),
    ("dry 9-volt battery and lightbulb circuit with a narrow gap between the wires", "Setup-3", "elec", (0.0, 1.0, 0.0, 1.0, 0.5)),
    ("dry low-voltage DC power supply and buzzer circuit with a small break in the wire", "Setup-4", "elec", (0.0, 1.0, 0.0, 1.0, 0.7)),
    ("horizontal garden water nozzle aimed straight at an open bucket", "Setup-5", "fluid", (0.0, 0.0, 1.0, 1.0, 0.8)),
    ("steady lab water jet aimed straight along a level trough", "Setup-6", "fluid", (0.0, 0.0, 1.0, 1.0, 0.95)),
]

# (name, anon_name, role_tag, sensory_5d=[opt_trans, elec_cond, redirect_angle, fluid_open, opaque_insul])
ETBC_ELEMENTS = [
    ("clean pane of clear window glass", "Element-A", "opt_pass", (0.95, 0.0, 0.0, 0.0, 0.95)),
    ("crystal-clear transparent acrylic sheet", "Element-B", "opt_pass", (0.85, 0.0, 0.0, 0.0, 0.90)),
    ("thick bare copper metal bar", "Element-C", "elec_pass", (0.0, 0.98, 0.0, 0.0, 0.05)),
    ("solid bare aluminum rod", "Element-D", "elec_pass", (0.0, 0.88, 0.0, 0.0, 0.10)),
    ("flat silvered glass mirror angled at 45 degrees", "Element-E", "opt_redir", (0.0, 0.0, 0.95, 0.0, 0.85)),
    ("polished stainless steel mirror angled at 45 degrees", "Element-F", "opt_redir", (0.0, 0.65, 0.85, 0.0, 0.25)),
    ("reflective optical periscope mirror angled at 45 degrees", "Element-G", "opt_redir", (0.0, 0.0, 0.90, 0.0, 0.80)),
    ("wide-open hollow straight PVC pipe", "Element-H", "fluid_pass", (0.10, 0.0, 0.0, 0.95, 0.95)),
    ("straight open-ended brass tube", "Element-I", "fluid_pass", (0.10, 0.80, 0.0, 0.88, 0.15)),
    ("curved 90-degree copper pipe elbow", "Element-J", "fluid_redir", (0.0, 0.85, 0.92, 0.70, 0.10)),
    ("angled smooth metal water-deflector vane", "Element-K", "fluid_redir", (0.0, 0.75, 0.82, 0.60, 0.20)),
    ("thick solid block of dry black rubber", "Element-L", "block_all", (0.0, 0.0, 0.0, 0.0, 0.98)),
    ("dense dry oak wood plank", "Element-M", "block_all", (0.0, 0.0, 0.0, 0.0, 0.92)),
]

ETBC_SOURCES = [
    ("the power/valve switch is turned ON", "Switch-State-1", (1.0, 0.0)),
    ("the power/valve switch is turned OFF", "Switch-State-0", (0.0, 1.0)),
]


def _etbc_valid(d_idx: int, e_idx: int) -> bool:
    dk = ETBC_DOMAINS[d_idx][2]
    role = ETBC_ELEMENTS[e_idx][2]
    if dk == "opt":
        return role in ("opt_pass", "elec_pass", "opt_redir", "block_all")
    if dk == "elec":
        return role in ("opt_pass", "elec_pass", "block_all")
    # fluid
    return role in ("fluid_pass", "fluid_redir", "block_all")


def _etbc_outcome(d_idx: int, e_idx: int, s_idx: int, reversed_rule: bool = False) -> Tuple[int, bool]:
    dk = ETBC_DOMAINS[d_idx][2]
    role = ETBC_ELEMENTS[e_idx][2]
    affected = bool(dk == "elec" and role == "elec_pass" and s_idx == 0)
    if s_idx == 1:
        return 3, False  # INACTIVE_SOURCE_OFF
    if dk == "opt":
        if role == "opt_pass":
            return 0, False
        if role == "opt_redir":
            return 2, False
        return 1, False
    if dk == "elec":
        if role == "elec_pass":
            return (1 if reversed_rule else 0), affected
        return 1, False
    # fluid
    if role == "fluid_pass":
        return 0, False
    if role == "fluid_redir":
        return 2, False
    return 1, False


def _etbc_prompt(d_name: str, e_name: str, s_name: str, idle_steps: int, variant: int) -> str:
    delay_phrase = f"After {idle_steps * 5} seconds, " if idle_steps > 0 else ""
    if variant == 0:
        body = (
            f"Experimental setup:\n"
            f"1. Apparatus: A {d_name}.\n"
            f"2. Inserted item: A {e_name} is placed directly in the path/gap.\n"
            f"3. State: {delay_phrase}{s_name}.\n"
            f"Question: What happens to the light, electrical current, or water stream?\n"
        )
    else:
        body = (
            f"Lab bench report:\n"
            f"- System: {d_name}.\n"
            f"- Placed in the path/gap: {e_name}.\n"
            f"- Source status: {delay_phrase}{s_name}.\n"
            f"Which physical outcome occurs?\n"
        )
    return (
        body
        + "A: Passes straight through to reach the target / power the device\n"
        + "B: Blocked or stopped from reaching the target despite the source being on\n"
        + "C: Reflected or redirected away at an angle\n"
        + "D: Nothing is emitted or powered because the source is turned off\n"
        + "Answer with a single letter (A, B, C, or D):"
    )


# =============================================================================
# Secondary Grounded Task: B1_PCSO (Tightened Physical Containment, Support & Obstruction)
# =============================================================================
PCSO_LABELS = ("REMAINS_CONTAINED", "FALLS_OR_SPILLS", "BLOCKED_BY_WALL", "RESTS_UNMOVED")

# (name, anon_name, kind, sensory_5d=[enclosed, lid_sealed, mesh_open, flat_surface, has_side_wall])
PCSO_CONTAINERS = [
    ("sealed glass jar with the lid screwed tight", "Vessel-1", "sealed", (0.95, 1.0, 0.0, 0.0, 0.0)),
    ("sealed steel canister with a locked lid", "Vessel-2", "sealed", (0.90, 0.95, 0.0, 0.0, 0.0)),
    ("deep open-top ceramic bowl", "Vessel-3", "open_bowl", (0.80, 0.0, 0.0, 0.0, 0.0)),
    ("deep open-top stainless steel pot", "Vessel-4", "open_bowl", (0.85, 0.0, 0.0, 0.0, 0.0)),
    ("coarse wire mesh kitchen strainer", "Vessel-5", "mesh", (0.60, 0.0, 0.95, 0.0, 0.0)),
    ("wide-hole metal colander", "Vessel-6", "mesh", (0.65, 0.0, 0.88, 0.0, 0.0)),
    ("smooth flat wooden tabletop with a solid brick wall at the far edge", "Surface-7", "flat_wall", (0.0, 0.0, 0.0, 0.95, 0.95)),
    ("level marble counter bordered by a heavy steel backstop", "Surface-8", "flat_wall", (0.0, 0.0, 0.0, 0.90, 0.90)),
]

# (name, anon_name, kind, sensory_5d=[is_fine_fluid, is_large_solid, is_rolling, mass_cue, rigidity])
PCSO_OBJECTS = [
    ("liquid water", "Substance-A", "fine", (1.0, 0.0, 0.0, 0.35, 0.0)),
    ("fine dry beach sand", "Substance-B", "fine", (0.90, 0.0, 0.0, 0.50, 0.15)),
    ("large solid rubber ball", "Object-C", "solid", (0.0, 0.95, 0.95, 0.55, 0.50)),
    ("heavy solid wooden cube", "Object-D", "solid", (0.0, 0.92, 0.10, 0.75, 0.90)),
    ("large solid steel sphere", "Object-E", "solid", (0.0, 0.88, 0.98, 0.95, 0.98)),
]

PCSO_ACTIONS = [
    ("turned completely upside down", "Action-Alpha", (1.0, 0.0)),
    ("firmly pushed sideways along the smooth surface toward the far edge", "Action-Beta", (0.0, 1.0)),
    ("left completely undisturbed", "Action-Gamma", (0.0, 0.0)),
]


def _pcso_valid(c_idx: int, o_idx: int, a_idx: int) -> bool:
    ck = PCSO_CONTAINERS[c_idx][2]
    ok = PCSO_OBJECTS[o_idx][2]
    # Tightened physics: liquids/fine sand are NEVER placed on open flat tabletops (eliminates spill ambiguity)
    if ck == "flat_wall" and ok == "fine":
        return False
    # Pushing an enclosed container sideways is ambiguous vs sliding inside; keep push for flat_wall & sealed/open
    if ck == "mesh" and a_idx == 1:
        return False
    return True


def _pcso_outcome(c_idx: int, o_idx: int, a_idx: int, reversed_rule: bool = False) -> Tuple[int, bool]:
    ck = PCSO_CONTAINERS[c_idx][2]
    ok = PCSO_OBJECTS[o_idx][2]
    # Reversal: magnetic clamp installed on flat_wall ONLY when steel/wood/rubber is undisturbed?
    # Better: local reversal = adhesive latch added to open_bowl so upside-down solid stays contained!
    affected = bool(ck == "open_bowl" and ok == "solid" and a_idx == 0)
    if ck == "flat_wall":
        if a_idx == 0:
            return 1, False  # falls off upside-down tabletop
        if a_idx == 1:
            return 2, False  # slides/rolls and is blocked by the wall/backstop
        return 3, False  # rests unmoved on open flat surface
    if ck == "sealed":
        return 0, False
    if ck == "mesh":
        if ok == "fine":
            return 1, False
        return (1 if a_idx == 0 else 0), False
    # open_bowl
    if a_idx == 0:
        return (0 if reversed_rule else 1), affected
    return 0, False


def _pcso_prompt(c_name: str, o_name: str, a_name: str, idle_steps: int, variant: int) -> str:
    delay_phrase = f"After waiting {idle_steps * 5} seconds with nothing changing, " if idle_steps > 0 else "Next, "
    if variant == 0:
        body = (
            f"Physical observation:\n"
            f"1. Setup: There is a {c_name}.\n"
            f"2. Placement: Some {o_name} is placed in/on it.\n"
            f"3. Event: {delay_phrase}it is {a_name}.\n"
            f"Question: What physically happens to the {o_name}?\n"
        )
    else:
        body = (
            f"Scene report:\n"
            f"- Starting support/container: {c_name}.\n"
            f"- Item placed there: {o_name}.\n"
            f"- Later action: {delay_phrase}it is {a_name}.\n"
            f"Which physical outcome occurs to the {o_name}?\n"
        )
    return (
        body
        + "A: Remains contained inside the container\n"
        + "B: Falls, pours, or spills out downward\n"
        + "C: Moves sideways and is blocked by the wall/backstop\n"
        + "D: Rests unmoved on the open flat surface\n"
        + "Answer with a single letter (A, B, C, or D):"
    )


def _generate_candidate_pool(task_id: str, reversed_rule: bool = False):
    rows = []
    if task_id == "B3_ETBC":
        for di, (dn, da, _, fd) in enumerate(ETBC_DOMAINS):
            for ei, (en, ea, _, fe) in enumerate(ETBC_ELEMENTS):
                if not _etbc_valid(di, ei):
                    continue
                for si, (sn, sa, fs) in enumerate(ETBC_SOURCES):
                    y, aff = _etbc_outcome(di, ei, si, reversed_rule=reversed_rule)
                    cgid = _canonical_id(fd, fe, fs, y)
                    rows.append((cgid, f"d{di}_e{ei}_s{si}", y, ETBC_LABELS[y], aff, fd, fe, fs, dn, en, sn, da, ea, sa))
    elif task_id == "B1_PCSO":
        for ci, (cn, ca, _, fc) in enumerate(PCSO_CONTAINERS):
            for oi, (on, oa, _, fo) in enumerate(PCSO_OBJECTS):
                for ai, (an, aa, fa) in enumerate(PCSO_ACTIONS):
                    if not _pcso_valid(ci, oi, ai):
                        continue
                    y, aff = _pcso_outcome(ci, oi, ai, reversed_rule=reversed_rule)
                    cgid = _canonical_id(fc, fo, fa, y)
                    rows.append((cgid, f"c{ci}_o{oi}_a{ai}", y, PCSO_LABELS[y], aff, fc, fo, fa, cn, on, an, ca, oa, aa))
    else:
        raise ValueError(f"Unsupported v2 grounded task_id: {task_id}")
    return rows


def _make_prompt(task_id: str, c_n: str, o_n: str, a_n: str, idle: int, variant: int) -> str:
    if task_id == "B3_ETBC":
        return _etbc_prompt(c_n, o_n, a_n, idle, variant)
    if task_id == "B1_PCSO":
        return _pcso_prompt(c_n, o_n, a_n, idle, variant)
    raise ValueError(task_id)


def build_grounded_task_splits(
    task_id: str,
    include_locked_holdout: bool = False,
    seed: int = 20261205,
) -> Dict[str, List[GroundedEpisode]]:
    """Build canonical-group-disjoint compile_train / dev_val / holdout / reversal splits."""
    pool = _generate_candidate_pool(task_id, reversed_rule=False)
    pool_rev = _generate_candidate_pool(task_id, reversed_rule=True)

    # Group strictly by canonical_group_id within each class so train and OOD share ZERO latent feature tuples!
    by_cls_groups: Dict[int, Dict[str, List]] = {c: {} for c in range(NUM_CLASSES)}
    for row in pool:
        cgid, _, y = row[0], row[1], row[2]
        by_cls_groups[y].setdefault(cgid, []).append(row)

    rng = np.random.default_rng(seed + 1009 + sum(ord(ch) for ch in task_id))
    train_pool: Dict[int, List] = {c: [] for c in range(NUM_CLASSES)}
    ood_pool: Dict[int, List] = {c: [] for c in range(NUM_CLASSES)}
    for cls in range(NUM_CLASSES):
        gids = sorted(by_cls_groups[cls].keys())
        perm = rng.permutation(len(gids))
        gids = [gids[int(i)] for i in perm]
        n_ood = max(2, len(gids) // 3)
        ood_gids = sorted(gids[:n_ood])
        train_gids = sorted(gids[n_ood:])
        for g in train_gids:
            train_pool[cls].extend(by_cls_groups[cls][g])
        for g in ood_gids:
            ood_pool[cls].extend(by_cls_groups[cls][g])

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
                    row = cands[(f_idx * per_class_per_fam + k) % len(cands)]
                    cgid, combo_key, y, label, aff, fc, fo, fa, cn, on, an, ca, oa, aa = row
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
                            canonical_group_id=cgid,
                            combo_key=combo_key,
                            verbal_variant=variant,
                            idle_steps=idle,
                            oracle_y=y,
                            outcome_label=label,
                            is_reversal_affected=aff,
                            obs_seq=obs,
                            prompt_text=p_real,
                            anon_prompt_text=p_anon,
                        )
                    )
                    idx_in_fam += 1
        return eps

    def make_reversal_split(split_name: str, fam_range: Sequence[int], use_reversed: bool) -> List[GroundedEpisode]:
        src_rows = pool_rev if use_reversed else pool
        aff_rows = [r for r in src_rows if r[4]]
        unaff_rows = [r for r in src_rows if not r[4]]
        eps: List[GroundedEpisode] = []
        for f_idx in fam_range:
            fam_id = f"{task_id}_revfam_{f_idx:02d}"
            frng = np.random.default_rng(95000 + f_idx * 173 + len(split_name) * 23)
            skew = frng.normal(0.0, 0.035, size=(OBS_DIM, OBS_DIM))
            skew = 0.5 * (skew - skew.T)
            q_f, _ = np.linalg.qr((np.eye(OBS_DIM) + skew) @ Q_base)
            dots = np.sum(q_f * Q_base, axis=0)
            q_f = (q_f * np.where(dots < 0, -1.0, 1.0)[None, :]).astype(np.float32)

            # 8 affected + 24 unaffected per family = 32 eps/family
            selected = [aff_rows[k % len(aff_rows)] for k in range(8)] + [
                unaff_rows[(f_idx * 24 + k) % len(unaff_rows)] for k in range(24)
            ]
            for idx_in_fam, row in enumerate(selected):
                cgid, combo_key, y, label, aff, fc, fo, fa, cn, on, an, ca, oa, aa = row
                idle = int((0, 2, 4)[idx_in_fam % 3])
                variant = int((f_idx + idx_in_fam) % 2)
                obs = _encode_sensory_stream(fc, fo, fa, idle, q_f, frng)
                p_real = _make_prompt(task_id, cn, on, an, idle, variant)
                p_anon = _make_prompt(task_id, ca, oa, aa, idle, variant)
                eps.append(
                    GroundedEpisode(
                        task_id=task_id,
                        episode_id=f"{split_name}_{fam_id}_{idx_in_fam:03d}",
                        split=split_name,
                        family_id=fam_id,
                        canonical_group_id=cgid,
                        combo_key=combo_key,
                        verbal_variant=variant,
                        idle_steps=idle,
                        oracle_y=y,
                        outcome_label=label,
                        is_reversal_affected=aff,
                        obs_seq=obs,
                        prompt_text=p_real,
                        anon_prompt_text=p_anon,
                    )
                )
        return eps

    splits: Dict[str, List[GroundedEpisode]] = {
        "compile_train": make_split("compile_train", range(0, 8), train_pool, 4, [0, 2, 4]),
        "dev_val": make_split("dev_val", range(8, 12), train_pool, 4, [0, 2, 4]),
    }
    if include_locked_holdout:
        splits["locked_holdout_id"] = make_split("locked_holdout_id", range(12, 20), train_pool, 4, [0, 2, 4])
        splits["locked_holdout_ood"] = make_split("locked_holdout_ood", range(20, 28), ood_pool, 4, [0, 4, 8])
        splits["reversal_adapt"] = make_reversal_split("reversal_adapt", range(28, 30), use_reversed=True)
        splits["reversal_test_pre"] = make_reversal_split("reversal_test_pre", range(30, 32), use_reversed=False)
        splits["reversal_test_post"] = make_reversal_split("reversal_test_post", range(30, 32), use_reversed=True)
    return splits


def audit_grounded_splits(splits: Dict[str, List[GroundedEpisode]]) -> Dict[str, Any]:
    """Audit canonical feature-equivalence groups, class balance, and train/OOD zero-overlap."""
    out: Dict[str, Any] = {"sensory_encoding_version": SENSORY_ENCODING_VERSION, "splits": {}}
    for name, eps in splits.items():
        cls_counts = [int(sum(1 for e in eps if e.oracle_y == c)) for c in range(NUM_CLASSES)]
        g_by_cls = [len(set(e.canonical_group_id for e in eps if e.oracle_y == c)) for c in range(NUM_CLASSES)]
        out["splits"][name] = {
            "n_episodes": len(eps),
            "n_families": len(set(e.family_id for e in eps)),
            "n_unique_canonical_groups": len(set(e.canonical_group_id for e in eps)),
            "unique_canonical_groups_per_class": g_by_cls,
            "class_counts": cls_counts,
            "n_reversal_affected": int(sum(1 for e in eps if e.is_reversal_affected)),
        }
    if "compile_train" in splits and "locked_holdout_ood" in splits:
        tr_g = set(e.canonical_group_id for e in splits["compile_train"])
        ood_g = set(e.canonical_group_id for e in splits["locked_holdout_ood"])
        out["train_vs_ood_canonical_overlap"] = len(tr_g.intersection(ood_g))
    return out


def grounded_splits_sha256(splits: Dict[str, List[GroundedEpisode]]) -> str:
    """Full cryptographic hash including prompt text, anon prompt text, features, oracle & canonical IDs."""
    h = hashlib.sha256()
    h.update(SENSORY_ENCODING_VERSION.encode())
    for name in sorted(splits.keys()):
        for ep in splits[name]:
            h.update(
                f"{ep.episode_id}:{ep.canonical_group_id}:{ep.combo_key}:{ep.idle_steps}:{ep.oracle_y}:{ep.is_reversal_affected}".encode()
            )
            h.update(ep.prompt_text.encode("utf-8"))
            h.update(ep.anon_prompt_text.encode("utf-8"))
            h.update(ep.obs_seq.tobytes())
    return h.hexdigest()
