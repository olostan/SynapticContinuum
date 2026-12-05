"""EXP-0010 WP05-KC Part A — Fresh Compositional Mechanism Panel (CDMR v2).

Conditional Dual-Stage Modulated Relay (`CDMR`):
  - Distinct from WP04 HMCR (WP04 holdout is frozen and never reused as confirmation).
  - Crosses ID long delay (`locked_conf_id_long`: TRAIN_COMBOS, idle in {8, 12}) against
    OOD short (`idle in {0, 4}`) and OOD long (`idle in {8, 12}`) to deconfound
    compositional OOD from delay extrapolation.
  - Includes explicit factorized analytic oracle (`cdmr_analytic_oracle_predict`, ceiling)
    and full-sequence active-tick feature extractor (`extract_cdmr_fullseq_features`) for
    learned nonlinear baseline `A9_LEARNED_FULLSEQ_MLP`.
  - Audits actual sampled per-class counts, combo coverage, and pairwise factor coverage.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple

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

    @property
    def combo_key(self) -> str:
        return f"D{self.D}_C{self.C}_R{self.R}_P{self.P}"


def _make_orthogonal_basis(seed: int, dim: int = OBS_DIM) -> np.ndarray:
    rng = np.random.default_rng(seed)
    mat = rng.standard_normal((dim, dim))
    q, r = np.linalg.qr(mat)
    signs = np.sign(np.diag(r))
    signs[signs == 0] = 1.0
    return (q * signs[None, :]).astype(np.float32)


CDMR_Q_BASE = _make_orthogonal_basis(seed=55001, dim=OBS_DIM)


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

    raw[0, C] = 1.2
    raw[0, 2 + (D % 2)] = 1.0
    raw[0, 4 + (D // 2)] = 1.0
    raw[0, 12] = 0.8

    raw[1, 6 + R] = 1.2
    raw[1, 13] = 0.8

    if idle_steps > 0:
        raw[2 : 2 + idle_steps, :] = rng.normal(0.0, 0.03, size=(idle_steps, OBS_DIM)).astype(np.float32)

    raw[2 + idle_steps, P] = 1.2
    raw[2 + idle_steps, 14] = 0.8
    raw[3 + idle_steps, 15] = 1.0

    for t in (0, 1, 2 + idle_steps, 3 + idle_steps):
        raw[t] += rng.normal(0.0, 0.02, size=(OBS_DIM,)).astype(np.float32)

    return (raw @ proj_Q.T).astype(np.float32)


def cdmr_analytic_oracle_predict(obs_seq: np.ndarray) -> int:
    """Explicit factorized analytic oracle ceiling (inverts CDMR_Q_BASE on t=0, t=1, t=-2)."""
    r0 = obs_seq[0] @ CDMR_Q_BASE
    r1 = obs_seq[1] @ CDMR_Q_BASE
    rp = obs_seq[-2] @ CDMR_Q_BASE
    C = int(np.argmax(r0[0:2]))
    dom_bit = int(np.argmax(r0[2:4]))
    dom_grp = int(np.argmax(r0[4:6]))
    D = 2 * dom_grp + dom_bit
    R = int(np.argmax(r1[6:9]))
    P = int(np.argmax(rp[0:2]))
    return cdmr_oracle(D, C, R, P)


def extract_cdmr_fullseq_features(obs_seq: np.ndarray) -> np.ndarray:
    """Learned full-sequence nonlinear baseline feature vector: [obs[0], obs[1], obs[-2], obs[-1]] (64D)."""
    return np.concatenate([obs_seq[0], obs_seq[1], obs_seq[-2], obs_seq[-1]], axis=0).astype(np.float32)


def generate_cdmr_panel(
    include_locked_confirmation: bool = False,
) -> Dict[str, List[CDMREpisode]]:
    """Generate fresh CDMR panel.

    Discovery mode (`include_locked_confirmation=False`) NEVER instantiates or
    exposes `locked_conf_id`, `locked_conf_id_long`, or `locked_conf_ood`.
    """
    Q_base = CDMR_Q_BASE

    def make_split(
        split_name: str,
        fam_indices: Sequence[int],
        combos: Sequence[Tuple[int, int, int, int]],
        idle_choices: Sequence[int],
        eps_per_fam: int,
    ) -> List[CDMREpisode]:
        eps: List[CDMREpisode] = []
        for idx_f, f_idx in enumerate(fam_indices):
            fam_id = f"cdmr_fam_{f_idx:02d}"
            rng = np.random.default_rng(70000 + f_idx * 97 + len(split_name) * 13)
            skew = rng.normal(0.0, 0.04, size=(OBS_DIM, OBS_DIM))
            skew = 0.5 * (skew - skew.T)
            q_f, _ = np.linalg.qr((np.eye(OBS_DIM) + skew) @ Q_base)
            dots = np.sum(q_f * Q_base, axis=0)
            q_f = (q_f * np.where(dots < 0, -1.0, 1.0)[None, :]).astype(np.float32)

            # Cycle deterministically through all combos across families so 100% of combos are covered evenly
            start = (idx_f * eps_per_fam) % len(combos)
            chosen = [combos[(start + k) % len(combos)] for k in range(eps_per_fam)]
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
        # 8 compile families x 16 eps = 128 compile eps (exact 4x coverage of all 32 TRAIN_COMBOS)
        "compile_train": make_split("compile_train", range(0, 8), TRAIN_COMBOS, [0, 2, 4], 16),
        # 4 dev families x 16 eps = 64 dev eps (exact 2x coverage of all 32 TRAIN_COMBOS)
        "dev_val": make_split("dev_val", range(8, 12), TRAIN_COMBOS, [0, 2, 4], 16),
        # 4 discovery OOD families x 16 eps = 64 disc_ood eps (DISC_OOD_COMBOS + unseen idle=8)
        "disc_ood": make_split("disc_ood", range(12, 16), DISC_OOD_COMBOS, [0, 4, 8], 16),
    }

    if include_locked_confirmation:
        # 8 independent confirmation ID short-delay families (TRAIN_COMBOS, idle in {0, 2, 4})
        splits["locked_conf_id"] = make_split("locked_conf_id", range(16, 24), TRAIN_COMBOS, [0, 2, 4], 16)
        # 8 independent confirmation ID LONG-delay families (TRAIN_COMBOS, idle in {8, 12}) -> deconfounds delay!
        splits["locked_conf_id_long"] = make_split("locked_conf_id_long", range(24, 32), TRAIN_COMBOS, [8, 12], 16)
        # 8 independent confirmation OOD families (LOCKED_CONF_OOD_COMBOS, balanced short {0,4} vs long {8,12})
        splits["locked_conf_ood"] = make_split("locked_conf_ood", range(32, 40), LOCKED_CONF_OOD_COMBOS, [0, 4, 8, 12], 16)

    return splits


def cdmr_audit_coverage(splits: Dict[str, List[CDMREpisode]]) -> Dict[str, Any]:
    """Audit actual sampled per-class counts, unique combos, and pairwise factor coverage."""
    audit: Dict[str, Any] = {}
    for name, eps in splits.items():
        cls_counts = [int(sum(1 for e in eps if e.oracle_y == c)) for c in range(NUM_CLASSES)]
        uniq_combos = sorted(set((e.D, e.C, e.R, e.P) for e in eps))
        dc_pairs = len(set((e.D, e.C) for e in eps))
        cr_pairs = len(set((e.C, e.R) for e in eps))
        rp_pairs = len(set((e.R, e.P) for e in eps))
        cp_pairs = len(set((e.C, e.P) for e in eps))
        audit[name] = {
            "n_episodes": len(eps),
            "n_families": len(set(e.family_id for e in eps)),
            "n_unique_combos": len(uniq_combos),
            "class_counts": cls_counts,
            "pairwise_coverage": {"DC": dc_pairs, "CR": cr_pairs, "RP": rp_pairs, "CP": cp_pairs},
            "idle_values": sorted(set(e.idle_steps for e in eps)),
        }
    return audit


def cdmr_panel_sha256(splits: Dict[str, List[CDMREpisode]]) -> str:
    h = hashlib.sha256()
    for name in sorted(splits.keys()):
        for ep in splits[name]:
            h.update(f"{ep.episode_id}:{ep.D}:{ep.C}:{ep.R}:{ep.P}:{ep.idle_steps}:{ep.oracle_y}".encode())
            h.update(ep.obs_seq.tobytes())
    return h.hexdigest()
