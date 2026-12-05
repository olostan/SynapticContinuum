"""EXP-0010 WP05-KC Part A — Fresh Compositional Mechanism Panel (CDMR).

Conditional Dual-Stage Modulated Relay (`CDMR`):
  - Distinct from WP04 HMCR (WP04 holdout is frozen and never reused as confirmation).
  - Identifiable, factorized context-dependent compositional law across temporal delays
    with overlapping sensory channels (defeating non-recurrent time-pooling shortcuts):
      t=0:           Domain D in {0, 1, 2, 3} + Context C in {0, 1} (never repeated)
      t=1:           Coupler R in {0: pass, 1: invert, 2: cross-clamp} (never repeated)
      t=2..2+idle-1: Idle/background ticks (low-amplitude nuisance only)
      t=2+idle:      Exogenous Signal P in {0, 1} (arrives on overlapping sensory channels!)
      t=3+idle:      Query tick -> 4-way outcome Y in {0, 1, 2, 3}
  - Exact factorized composition (48 states, exact 12/12/12/12 class balance):
      dom_bit = D % 2, dom_grp = D // 2, p_eff = P ^ C
      R=0 (pass):        2*dom_bit + p_eff
      R=1 (invert):      2*dom_bit + (1 - p_eff)
      R=2 (cross-clamp): 2*(1 - dom_bit) + (C ^ dom_grp)
  - Strictly partitioned (67% train -> 100% algebraically identifiable):
      * TRAIN_COMBOS (32 states, 8/class, full marginal & pairwise coverage)
      * DISC_OOD_COMBOS (8 states, 2/class) — discovery selection ONLY
      * LOCKED_CONF_OOD_COMBOS (8 states, 2/class) — strictly reserved & untouched in discovery
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np


OBS_DIM = 16
NUM_CLASSES = 4


def cdmr_oracle(D: int, C: int, R: int, P: int) -> int:
    """Exact factorized context-dependent 4-way composition law (48 states, 12/class)."""
    dom_bit = D % 2
    dom_grp = D // 2
    p_eff = P ^ C
    if R == 0:
        return 2 * dom_bit + p_eff
    if R == 1:
        return 2 * dom_bit + (1 - p_eff)
    # R == 2: cross-channel clamp conditioned on context and domain group
    return 2 * (1 - dom_bit) + (C ^ dom_grp)


def _build_balanced_partitions() -> Tuple[
    List[Tuple[int, int, int, int]],
    List[Tuple[int, int, int, int]],
    List[Tuple[int, int, int, int]],
]:
    all_states = [(D, C, R, P) for D in range(4) for C in range(2) for R in range(3) for P in range(2)]
    by_class: Dict[int, List[Tuple[int, int, int, int]]] = {c: [] for c in range(NUM_CLASSES)}
    for st in all_states:
        by_class[cdmr_oracle(*st)].append(st)
    for c in range(NUM_CLASSES):
        assert len(by_class[c]) == 12, f"Class {c} count={len(by_class[c])}, expected 12"

    rng = np.random.default_rng(20261205)
    train_combos: List[Tuple[int, int, int, int]] = []
    disc_ood: List[Tuple[int, int, int, int]] = []
    conf_ood: List[Tuple[int, int, int, int]] = []
    for c in range(NUM_CLASSES):
        items = list(by_class[c])
        perm = rng.permutation(len(items))
        items = [items[int(i)] for i in perm]
        train_combos.extend(items[:8])
        disc_ood.extend(items[8:10])
        conf_ood.extend(items[10:12])
    return sorted(train_combos), sorted(disc_ood), sorted(conf_ood)


TRAIN_COMBOS, DISC_OOD_COMBOS, LOCKED_CONF_OOD_COMBOS = _build_balanced_partitions()


@dataclass
class CDMREpisode:
    episode_id: str
    split: str
    family_id: str
    D: int
    C: int
    R: int
    P: int
    idle_steps: int
    oracle_y: int
    obs_seq: np.ndarray  # (T, OBS_DIM) float32


def _make_orthogonal_basis(seed: int, dim: int = OBS_DIM) -> np.ndarray:
    rng = np.random.default_rng(seed)
    mat = rng.standard_normal((dim, dim))
    q, r = np.linalg.qr(mat)
    signs = np.sign(np.diag(r))
    signs[signs == 0] = 1.0
    return (q * signs[None, :]).astype(np.float32)


def _encode_episode(
    D: int,
    C: int,
    R: int,
    P: int,
    idle_steps: int,
    proj_Q: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generic orthogonal-mixed sensory stream with overlapping temporal channels."""
    T = 4 + idle_steps
    raw = np.zeros((T, OBS_DIM), dtype=np.float32)

    # t=0: Context C (shared polarity channels 0:2) + Domain D features (channels 2:6) + phase
    raw[0, C] = 1.2
    raw[0, 2 + (D % 2)] = 1.0
    raw[0, 4 + (D // 2)] = 1.0
    raw[0, 12] = 0.8

    # t=1: Coupler R (channels 6:9) + phase
    raw[1, 6 + R] = 1.2
    raw[1, 13] = 0.8

    # t=2..2+idle-1: low-amplitude background nuisance only
    if idle_steps > 0:
        raw[2 : 2 + idle_steps, :] = rng.normal(0.0, 0.03, size=(idle_steps, OBS_DIM)).astype(np.float32)

    # t=2+idle: Exogenous Signal P arrives on the SAME polarity channels 0:2 as C!
    raw[2 + idle_steps, P] = 1.2
    raw[2 + idle_steps, 14] = 0.8

    # t=3+idle: Query tick
    raw[3 + idle_steps, 15] = 1.0

    for t in (0, 1, 2 + idle_steps, 3 + idle_steps):
        raw[t] += rng.normal(0.0, 0.02, size=(OBS_DIM,)).astype(np.float32)

    return (raw @ proj_Q.T).astype(np.float32)


def generate_cdmr_panel(
    include_locked_confirmation: bool = False,
) -> Dict[str, List[CDMREpisode]]:
    """Generate fresh CDMR panel.

    Discovery mode (`include_locked_confirmation=False`) NEVER instantiates or
    exposes `locked_conf_id` or `locked_conf_ood`.
    """
    Q_base = _make_orthogonal_basis(seed=55001, dim=OBS_DIM)

    def make_split(
        split_name: str,
        fam_indices: Sequence[int],
        combos: Sequence[Tuple[int, int, int, int]],
        idle_choices: Sequence[int],
        eps_per_fam: int,
    ) -> List[CDMREpisode]:
        eps: List[CDMREpisode] = []
        for f_idx in fam_indices:
            fam_id = f"cdmr_fam_{f_idx:02d}"
            rng = np.random.default_rng(70000 + f_idx * 97 + len(split_name) * 13)
            skew = rng.normal(0.0, 0.04, size=(OBS_DIM, OBS_DIM))
            skew = 0.5 * (skew - skew.T)
            q_f, _ = np.linalg.qr((np.eye(OBS_DIM) + skew) @ Q_base)
            dots = np.sum(q_f * Q_base, axis=0)
            q_f = (q_f * np.where(dots < 0, -1.0, 1.0)[None, :]).astype(np.float32)

            order = rng.permutation(len(combos))
            chosen = [combos[int(order[k % len(combos)])] for k in range(eps_per_fam)]
            for k, (D, C, R, P) in enumerate(chosen):
                idle = int(idle_choices[k % len(idle_choices)])
                y = cdmr_oracle(D, C, R, P)
                obs = _encode_episode(D, C, R, P, idle, q_f, rng)
                eps.append(
                    CDMREpisode(
                        episode_id=f"{split_name}_{fam_id}_{k:03d}",
                        split=split_name,
                        family_id=fam_id,
                        D=D,
                        C=C,
                        R=R,
                        P=P,
                        idle_steps=idle,
                        oracle_y=y,
                        obs_seq=obs,
                    )
                )
        return eps

    splits: Dict[str, List[CDMREpisode]] = {
        # 8 compile families x 16 eps = 128 compile episodes (covers all 32 train combos)
        "compile_train": make_split("compile_train", range(0, 8), TRAIN_COMBOS, [0, 2, 4], 16),
        # 4 dev families x 16 eps = 64 dev episodes (seen train combos only)
        "dev_val": make_split("dev_val", range(8, 12), TRAIN_COMBOS, [0, 2, 4], 16),
        # 4 discovery OOD families x 16 eps = 64 disc_ood episodes (DISC_OOD_COMBOS + unseen idle=8)
        "disc_ood": make_split("disc_ood", range(12, 16), DISC_OOD_COMBOS, [0, 4, 8], 16),
    }

    if include_locked_confirmation:
        # 8 independent confirmation ID families (untouched in discovery)
        splits["locked_conf_id"] = make_split("locked_conf_id", range(16, 24), TRAIN_COMBOS, [0, 2, 4], 16)
        # 8 independent confirmation OOD families (LOCKED_CONF_OOD_COMBOS + unseen idle=8,12)
        splits["locked_conf_ood"] = make_split("locked_conf_ood", range(24, 32), LOCKED_CONF_OOD_COMBOS, [0, 4, 8, 12], 16)

    return splits


def cdmr_panel_sha256(splits: Dict[str, List[CDMREpisode]]) -> str:
    h = hashlib.sha256()
    for name in sorted(splits.keys()):
        for ep in splits[name]:
            h.update(f"{ep.episode_id}:{ep.D}:{ep.C}:{ep.R}:{ep.P}:{ep.idle_steps}:{ep.oracle_y}".encode())
            h.update(ep.obs_seq.tobytes())
    return h.hexdigest()
