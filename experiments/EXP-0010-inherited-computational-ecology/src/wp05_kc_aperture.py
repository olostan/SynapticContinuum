"""EXP-0010 WP05-KC Secondary Diagnostic — Partial Sensory Aperture Balanced XOR (PA-XOR).

Directly tests whether indirect inter-unit reception becomes physically necessary when
sensory channels are split across disjoint unit subgroups BEFORE orthogonal mixing:
  - Subgroup A (units 0..N/2-1) sees ONLY obs[:, 0:8], which encodes context bit x_A at t=0.
  - Subgroup B (units N/2..N-1) sees ONLY obs[:, 8:16], which encodes pulse bit x_B at t=2+idle.
  - ZERO cross-channel leakage: obs[:, 0:8] is strictly independent of x_B, and
    obs[:, 8:16] is strictly independent of x_A.
  - Target is balanced binary XOR: y = x_A ^ x_B in {0, 1} (exact 50%/50% balance across
    the 4 quadrants (0,0)->0, (0,1)->1, (1,0)->1, (1,1)->0).
  - Analytical impossibility under global additive readout without reception:
    Any additive function f(x_A) + g(x_B) over independent units has an EXACT theoretical
    accuracy ceiling of 75.0% (3/4 quadrants) on balanced XOR; reaching >75% (toward 100%)
    mathematically requires inter-unit communication across subgroups A and B.
  - Controls: reception-ON vs reception-OFF (trained without reception) vs shuffled-packet
    negative control (wrong-sender payload), under matched params, data, and paired seeds.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np


PA_OBS_DIM = 16
PA_NUM_CLASSES = 2


@dataclass
class PAEpisode:
    episode_id: str
    split: str
    family_id: str
    x_a: int
    x_b: int
    idle_steps: int
    oracle_y: int
    obs_seq: np.ndarray  # (T, 16) float32; [:, 0:8] depends ONLY on x_a, [:, 8:16] ONLY on x_b


def _ortho8(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    m = rng.standard_normal((8, 8))
    q, r = np.linalg.qr(m)
    s = np.sign(np.diag(r))
    s[s == 0] = 1.0
    return (q * s[None, :]).astype(np.float32)


PA_QA = _ortho8(seed=61001)
PA_QB = _ortho8(seed=61002)


def generate_pa_xor_splits() -> Dict[str, List[PAEpisode]]:
    """Generate strictly split-aperture balanced XOR train/dev/test splits."""
    quadrants = [(0, 0), (0, 1), (1, 0), (1, 1)]

    def make_split(split_name: str, fam_indices: Sequence[int], idle_choices: Sequence[int], repeats: int) -> List[PAEpisode]:
        eps: List[PAEpisode] = []
        for f_idx in fam_indices:
            fam_id = f"pa_fam_{f_idx:02d}"
            rng = np.random.default_rng(62000 + f_idx * 73 + len(split_name) * 19)
            idx = 0
            for rep in range(repeats):
                for xa, xb in quadrants:
                    idle = int(idle_choices[(rep * 4 + idx) % len(idle_choices)])
                    T = 4 + idle
                    raw_a = np.zeros((T, 8), dtype=np.float32)
                    raw_b = np.zeros((T, 8), dtype=np.float32)

                    # Subgroup A sees x_a at t=0 + query marker at t=T-1 (ZERO x_b info)
                    raw_a[0, xa] = 1.4
                    raw_a[0, 4] = 0.8
                    raw_a[T - 1, 7] = 1.0
                    raw_a += rng.normal(0.0, 0.02, size=(T, 8)).astype(np.float32)

                    # Subgroup B sees x_b at t=2+idle + query marker at t=T-1 (ZERO x_a info)
                    raw_b[2 + idle, xb] = 1.4
                    raw_b[2 + idle, 4] = 0.8
                    raw_b[T - 1, 7] = 1.0
                    raw_b += rng.normal(0.0, 0.02, size=(T, 8)).astype(np.float32)

                    obs_a = (raw_a @ PA_QA.T).astype(np.float32)
                    obs_b = (raw_b @ PA_QB.T).astype(np.float32)
                    obs = np.concatenate([obs_a, obs_b], axis=1).astype(np.float32)
                    eps.append(
                        PAEpisode(
                            episode_id=f"{split_name}_{fam_id}_{idx:03d}",
                            split=split_name,
                            family_id=fam_id,
                            x_a=xa,
                            x_b=xb,
                            idle_steps=idle,
                            oracle_y=int(xa ^ xb),
                            obs_seq=obs,
                        )
                    )
                    idx += 1
        return eps

    return {
        "train": make_split("train", range(0, 4), [0, 1, 2], 4),      # 64 balanced eps
        "dev": make_split("dev", range(4, 6), [0, 1, 2], 4),          # 32 balanced eps
        "test": make_split("test", range(6, 10), [0, 2, 4], 4),       # 64 balanced eps (incl unseen idle=4)
    }


def pa_xor_sha256(splits: Dict[str, List[PAEpisode]]) -> str:
    h = hashlib.sha256()
    for name in sorted(splits.keys()):
        for ep in splits[name]:
            h.update(f"{ep.episode_id}:{ep.x_a}:{ep.x_b}:{ep.idle_steps}:{ep.oracle_y}".encode())
            h.update(ep.obs_seq.tobytes())
    return h.hexdigest()
