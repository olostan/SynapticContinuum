"""EXP-0010 WP04-KC — Model-independent offline Evidence Contract & TeacherAdapter.

Separates:
- Offline teacher evidence extraction (compile-time ONLY, via replaceable
  TeacherAdapter protocol; default MLXTeacherAdapter for cached Qwen3.5-27B-4bit,
  zero downloads/deletions).
- Frozen portable EvidenceBundle (`kc_evidence_bundle_v1`) with strict epistemic
  tagging:
    * observed_environment (sensory stream, split/family, oracle label for offline eval)
    * teacher_behavioral_association (4-way probs/logits, entropy, global top-1, competence)
    * teacher_internal_trajectory (compact depth-quantile projected states, compressed
      strictly on compile_train only with reconstruction error fixture)
    * teacher_counterfactual_contrasts (paired minimal-contrast behavioral & internal shifts)
- Geometry- and marginal-preserving shuffled-teacher control builder (`A6`).
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Protocol, Sequence, Tuple

import numpy as np

from .wp04_kc_task import (
    HMCREpisode,
    NUM_CLASSES,
    OUTCOME_LETTERS,
    build_counterfactual_pairs,
)


EVIDENCE_SCHEMA_VERSION = "kc_evidence_bundle_v1"
DEFAULT_DEPTH_QUANTILES = (0.25, 0.50, 0.75, 0.90)


@dataclass
class RawTeacherRecord:
    """Intermediate record returned by a TeacherAdapter before compile-only compression."""

    episode_id: str
    split: str
    family_id: str
    logits_4: np.ndarray  # (4,)
    probs_4: np.ndarray  # (4,)
    restricted_mass: float
    global_top1_matches: bool
    teacher_pred: int
    teacher_entropy: float
    teacher_correct: bool  # diagnostic competence flag only; never fed to test runtime
    raw_slice_states: np.ndarray  # (num_slices, hidden_size) float32
    wall_ms: float


class TeacherAdapter(Protocol):
    """Minimal replaceable model-switching interface for offline evidence extraction."""

    def model_provenance(self) -> Dict[str, Any]:
        ...

    def extract_raw(
        self,
        episodes: Sequence[HMCREpisode],
        depth_quantiles: Sequence[float] = DEFAULT_DEPTH_QUANTILES,
    ) -> Tuple[List[RawTeacherRecord], List[int]]:
        ...


class MLXTeacherAdapter:
    """Concrete TeacherAdapter for cached local MLX models (e.g. Qwen3.5-27B-4bit).

    Reuses WP01-A / WP03-A0 / WP03-A1 non-invasive hooks (`src/mlx_hooks.py`) and
    local cache provenance (`src/model_inventory.py`). Zero model downloads.
    """

    def __init__(self, model_alias: str = "qwen3_5_27b_4bit") -> None:
        from mlx_lm import load as mlx_load  # local import so runtime never needs mlx_lm

        from .mlx_hooks import InstrumentedMLXModel
        from .model_inventory import resolve_cached_model

        self.prov = resolve_cached_model(model_alias)
        self.model, self.tokenizer = mlx_load(self.prov.snapshot_path)
        self.inst = InstrumentedMLXModel(self.model, alias=model_alias)

        # Resolve single-token IDs for bare "A", "B", "C", "D" (standard for chat_nothink assistant turn)
        self.choice_ids: List[int] = []
        for ch in OUTCOME_LETTERS:
            ids = self.tokenizer.encode(ch, add_special_tokens=False)
            if len(ids) != 1:
                raise ValueError(f"Expected single token for choice {ch!r}, got {ids}")
            self.choice_ids.append(int(ids[0]))

    def model_provenance(self) -> Dict[str, Any]:
        return asdict(self.prov)

    def resolve_layers(self, depth_quantiles: Sequence[float]) -> List[int]:
        L = self.prov.num_layers
        layers: List[int] = []
        for q in depth_quantiles:
            idx = int(round(q * (L - 1)))
            idx = max(0, min(L - 1, idx))
            if idx not in layers:
                layers.append(idx)
        return layers

    def extract_raw(
        self,
        episodes: Sequence[HMCREpisode],
        depth_quantiles: Sequence[float] = DEFAULT_DEPTH_QUANTILES,
    ) -> Tuple[List[RawTeacherRecord], List[int]]:
        import mlx.core as mx

        from .dataset_push_affordance import format_chat_prompt
        from .mlx_hooks import CaptureSpec

        layer_indices = self.resolve_layers(depth_quantiles)
        specs = [CaptureSpec(layer_idx=li, site="resid_post", pos=-1) for li in layer_indices]

        records: List[RawTeacherRecord] = []
        for ep in episodes:
            t0 = time.perf_counter()
            chat_str = format_chat_prompt(self.tokenizer, ep.prompt_text)
            tok_ids = self.tokenizer.encode(chat_str, add_special_tokens=False)
            inp = mx.array([tok_ids], dtype=mx.int32)
            logits, captured = self.inst.forward(
                inp,
                captures=specs,
                return_last_logits_only=True,
                enforce_batch_size_one=True,
            )
            mx.eval(logits)
            logits_1d = logits[0, :].astype(mx.float32)
            mx.eval(logits_1d)
            logits_np = np.array(logits_1d)

            # Restricted 4-way logits & probabilities
            c_logits = np.array([logits_np[tid] for tid in self.choice_ids], dtype=np.float32)
            # Full vocab softmax mass on the 4 choices
            max_all = float(np.max(logits_np))
            log_z_all = max_all + float(np.log(np.sum(np.exp(logits_np - max_all)) + 1e-12))
            log_p_4_global = c_logits - log_z_all
            restricted_mass = float(np.sum(np.exp(log_p_4_global)))

            shifted = c_logits - float(np.max(c_logits))
            p4 = np.exp(shifted)
            p4 = (p4 / (np.sum(p4) + 1e-12)).astype(np.float32)

            global_top1 = int(np.argmax(logits_np))
            t_pred = int(np.argmax(c_logits))
            global_matches = global_top1 == self.choice_ids[t_pred]
            entropy = float(-np.sum(p4 * np.log(p4 + 1e-12)))

            slices = []
            for li in layer_indices:
                vec = captured[(li, "resid_post", -1)]
                slices.append(np.asarray(vec, dtype=np.float32).reshape(-1))
            raw_slices = np.stack(slices, axis=0).astype(np.float32)
            wall_ms = (time.perf_counter() - t0) * 1000.0

            records.append(
                RawTeacherRecord(
                    episode_id=ep.episode_id,
                    split=ep.split,
                    family_id=ep.family_id,
                    logits_4=c_logits,
                    probs_4=p4,
                    restricted_mass=restricted_mass,
                    global_top1_matches=global_matches,
                    teacher_pred=t_pred,
                    teacher_entropy=entropy,
                    teacher_correct=(t_pred == ep.oracle_y),
                    raw_slice_states=raw_slices,
                    wall_ms=wall_ms,
                )
            )
        return records, layer_indices


def fit_compile_only_compressor(
    compile_raw_states: np.ndarray,
    proj_dim: int = 16,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Fit an orthonormal PCA projection strictly on compile_train states.

    Args:
        compile_raw_states: shape (M, num_slices, H)
        proj_dim: target dimension per slice

    Returns:
        (mean_vecs [num_slices, H], basis_W [num_slices, H, proj_dim], recon_rel_l2)
    """
    M, S, H = compile_raw_states.shape
    k = min(proj_dim, M, H)
    means = np.zeros((S, H), dtype=np.float32)
    bases = np.zeros((S, H, k), dtype=np.float32)
    rel_errs: List[float] = []

    for s in range(S):
        X = compile_raw_states[:, s, :].astype(np.float64)
        mu = X.mean(axis=0, keepdims=True)
        Xc = X - mu
        # Economy SVD
        _, _, vt = np.linalg.svd(Xc, full_matrices=False)
        W = vt[:k, :].T  # (H, k)
        proj = Xc @ W
        recon = proj @ W.T
        denom = float(np.linalg.norm(Xc)) + 1e-12
        rel_errs.append(float(np.linalg.norm(Xc - recon) / denom))
        means[s] = mu.reshape(-1).astype(np.float32)
        bases[s] = W.astype(np.float32)

    return means, bases, float(np.mean(rel_errs))


def apply_compressor(
    raw_states: np.ndarray,
    means: np.ndarray,
    bases: np.ndarray,
) -> np.ndarray:
    """Project (M, S, H) -> (M, S, k) using frozen compile-only basis."""
    M, S, _ = raw_states.shape
    k = bases.shape[2]
    out = np.zeros((M, S, k), dtype=np.float32)
    for s in range(S):
        out[:, s, :] = (raw_states[:, s, :] - means[s][None, :]) @ bases[s]
    return out


@dataclass
class PortableEvidenceBundle:
    """Frozen, model-independent evidence bundle (`kc_evidence_bundle_v1`)."""

    schema_version: str
    model_provenance: Dict[str, Any]
    depth_quantiles: List[float]
    resolved_layer_indices: List[int]
    proj_dim: int
    compressor_recon_rel_l2: float
    dataset_sha256: str
    episode_ids: List[str]
    splits: List[str]
    family_ids: List[str]
    oracle_y: np.ndarray  # (M,) — observed_environment (offline eval / scratch arm only)
    teacher_probs: np.ndarray  # (M, 4) — teacher_behavioral_association
    teacher_logits: np.ndarray  # (M, 4)
    teacher_entropy: np.ndarray  # (M,)
    teacher_correct: np.ndarray  # (M,) bool
    restricted_mass: np.ndarray  # (M,)
    global_top1_matches: np.ndarray  # (M,) bool
    internal_traj: np.ndarray  # (M, S, k) — teacher_internal_trajectory (compressed)
    cf_pair_indices: np.ndarray  # (P, 2) int — minimal counterfactual pairs within compile_train
    cf_pair_factors: List[str]  # length P ("C" | "R" | "P")
    cf_delta_probs: np.ndarray  # (P, 4) — observational_counterfactual_contrast
    cf_delta_traj: np.ndarray  # (P, S, k)

    def save(self, out_dir: str) -> Dict[str, Any]:
        os.makedirs(out_dir, exist_ok=True)
        npz_path = os.path.join(out_dir, "evidence_tensors.npz")
        meta_path = os.path.join(out_dir, "evidence_manifest.json")

        np.savez_compressed(
            npz_path,
            oracle_y=self.oracle_y,
            teacher_probs=self.teacher_probs,
            teacher_logits=self.teacher_logits,
            teacher_entropy=self.teacher_entropy,
            teacher_correct=self.teacher_correct,
            restricted_mass=self.restricted_mass,
            global_top1_matches=self.global_top1_matches,
            internal_traj=self.internal_traj,
            cf_pair_indices=self.cf_pair_indices,
            cf_delta_probs=self.cf_delta_probs,
            cf_delta_traj=self.cf_delta_traj,
        )
        with open(npz_path, "rb") as f:
            raw = f.read()
        sha = hashlib.sha256(raw).hexdigest()

        manifest = {
            "schema_version": self.schema_version,
            "model_provenance": self.model_provenance,
            "depth_quantiles": self.depth_quantiles,
            "resolved_layer_indices": self.resolved_layer_indices,
            "proj_dim": self.proj_dim,
            "compressor_recon_rel_l2": self.compressor_recon_rel_l2,
            "dataset_sha256": self.dataset_sha256,
            "num_episodes": len(self.episode_ids),
            "num_cf_pairs": int(self.cf_pair_indices.shape[0]),
            "episode_ids": self.episode_ids,
            "splits": self.splits,
            "family_ids": self.family_ids,
            "cf_pair_factors": self.cf_pair_factors,
            "tensors_file": "evidence_tensors.npz",
            "tensors_bytes": len(raw),
            "tensors_sha256": sha,
            "epistemic_tags": {
                "oracle_y": "observed_environment_offline_eval_only",
                "teacher_probs": "teacher_behavioral_association",
                "internal_traj": "teacher_depth_profile_compile_only_pca",
                "cf_delta_probs": "input_counterfactual_contrast",
                "cf_delta_traj": "input_counterfactual_contrast",
            },
        }
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, sort_keys=True)
        return manifest

    @classmethod
    def load(cls, bundle_dir: str) -> "PortableEvidenceBundle":
        meta_path = os.path.join(bundle_dir, "evidence_manifest.json")
        with open(meta_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        if manifest.get("schema_version") != EVIDENCE_SCHEMA_VERSION:
            raise ValueError(f"Unsupported evidence schema: {manifest.get('schema_version')}")

        npz_path = os.path.join(bundle_dir, manifest["tensors_file"])
        with open(npz_path, "rb") as f:
            raw = f.read()
        actual_sha = hashlib.sha256(raw).hexdigest()
        if actual_sha != manifest["tensors_sha256"]:
            raise ValueError("Evidence bundle SHA-256 mismatch")

        d = np.load(npz_path)
        return cls(
            schema_version=manifest["schema_version"],
            model_provenance=manifest["model_provenance"],
            depth_quantiles=list(manifest["depth_quantiles"]),
            resolved_layer_indices=list(manifest["resolved_layer_indices"]),
            proj_dim=int(manifest["proj_dim"]),
            compressor_recon_rel_l2=float(manifest["compressor_recon_rel_l2"]),
            dataset_sha256=manifest["dataset_sha256"],
            episode_ids=list(manifest["episode_ids"]),
            splits=list(manifest["splits"]),
            family_ids=list(manifest["family_ids"]),
            oracle_y=d["oracle_y"],
            teacher_probs=d["teacher_probs"],
            teacher_logits=d["teacher_logits"],
            teacher_entropy=d["teacher_entropy"],
            teacher_correct=d["teacher_correct"],
            restricted_mass=d["restricted_mass"],
            global_top1_matches=d["global_top1_matches"],
            internal_traj=d["internal_traj"],
            cf_pair_indices=d["cf_pair_indices"],
            cf_pair_factors=list(manifest["cf_pair_factors"]),
            cf_delta_probs=d["cf_delta_probs"],
            cf_delta_traj=d["cf_delta_traj"],
        )


def build_evidence_bundle(
    episodes: Sequence[HMCREpisode],
    raw_records: Sequence[RawTeacherRecord],
    model_provenance: Dict[str, Any],
    depth_quantiles: Sequence[float],
    resolved_layer_indices: Sequence[int],
    ds_sha256: str,
    proj_dim: int = 16,
) -> PortableEvidenceBundle:
    """Compress raw teacher traces strictly on compile_train and assemble frozen bundle."""
    if len(episodes) != len(raw_records):
        raise ValueError("episodes and raw_records length mismatch")

    compile_idx = [i for i, ep in enumerate(episodes) if ep.split == "compile_train"]
    if not compile_idx:
        raise ValueError("No compile_train episodes provided for compressor fitting")

    raw_all = np.stack([r.raw_slice_states for r in raw_records], axis=0)  # (M, S, H)
    means, bases, recon_err = fit_compile_only_compressor(raw_all[compile_idx], proj_dim=proj_dim)
    traj_all = apply_compressor(raw_all, means, bases)  # (M, S, k)

    ep_id_to_idx = {ep.episode_id: i for i, ep in enumerate(episodes)}
    compile_eps = [episodes[i] for i in compile_idx]
    cf_pairs = build_counterfactual_pairs(compile_eps)

    cf_idx_list: List[Tuple[int, int]] = []
    cf_factors: List[str] = []
    cf_dp_list: List[np.ndarray] = []
    cf_dt_list: List[np.ndarray] = []
    for ep_a, ep_b, factor in cf_pairs:
        ia = ep_id_to_idx[ep_a.episode_id]
        ib = ep_id_to_idx[ep_b.episode_id]
        cf_idx_list.append((ia, ib))
        cf_factors.append(factor)
        cf_dp_list.append(raw_records[ib].probs_4 - raw_records[ia].probs_4)
        cf_dt_list.append(traj_all[ib] - traj_all[ia])

    k_actual = traj_all.shape[2]
    S = traj_all.shape[1]
    if cf_idx_list:
        cf_pair_indices = np.array(cf_idx_list, dtype=np.int32)
        cf_delta_probs = np.stack(cf_dp_list, axis=0).astype(np.float32)
        cf_delta_traj = np.stack(cf_dt_list, axis=0).astype(np.float32)
    else:
        cf_pair_indices = np.zeros((0, 2), dtype=np.int32)
        cf_delta_probs = np.zeros((0, NUM_CLASSES), dtype=np.float32)
        cf_delta_traj = np.zeros((0, S, k_actual), dtype=np.float32)

    return PortableEvidenceBundle(
        schema_version=EVIDENCE_SCHEMA_VERSION,
        model_provenance=model_provenance,
        depth_quantiles=list(depth_quantiles),
        resolved_layer_indices=list(resolved_layer_indices),
        proj_dim=int(k_actual),
        compressor_recon_rel_l2=recon_err,
        dataset_sha256=ds_sha256,
        episode_ids=[ep.episode_id for ep in episodes],
        splits=[ep.split for ep in episodes],
        family_ids=[ep.family_id for ep in episodes],
        oracle_y=np.array([ep.oracle_y for ep in episodes], dtype=np.int32),
        teacher_probs=np.stack([r.probs_4 for r in raw_records], axis=0).astype(np.float32),
        teacher_logits=np.stack([r.logits_4 for r in raw_records], axis=0).astype(np.float32),
        teacher_entropy=np.array([r.teacher_entropy for r in raw_records], dtype=np.float32),
        teacher_correct=np.array([r.teacher_correct for r in raw_records], dtype=bool),
        restricted_mass=np.array([r.restricted_mass for r in raw_records], dtype=np.float32),
        global_top1_matches=np.array([r.global_top1_matches for r in raw_records], dtype=bool),
        internal_traj=traj_all.astype(np.float32),
        cf_pair_indices=cf_pair_indices,
        cf_pair_factors=cf_factors,
        cf_delta_probs=cf_delta_probs,
        cf_delta_traj=cf_delta_traj,
    )


def _derangement(n: int, rng: np.random.Generator) -> np.ndarray:
    """Return a deterministic permutation of 0..n-1 with zero fixed points (for n > 1)."""
    if n <= 1:
        return np.arange(n, dtype=np.int32)
    for _ in range(100):
        p = rng.permutation(n).astype(np.int32)
        if not np.any(p == np.arange(n)):
            return p
    return np.roll(np.arange(n, dtype=np.int32), 1)


def make_aligned_behavior_shuffled_aux_bundle(
    bundle: PortableEvidenceBundle,
    seed: int = 998,
) -> PortableEvidenceBundle:
    """Arm A6b (PRIMARY AUXILIARY CONTROL): aligned A2 behavior probabilities +
    independently shuffled auxiliary depth-profile rows and pair-contrast targets.

    Preserves:
    - Exact aligned teacher_probs / teacher_logits / teacher_correct (identical to A2),
    - Exact marginal distribution & covariance spectrum of internal depth-profile rows,
    - Exact pair support (cf_pair_indices) and exact marginal distribution of
      cf_delta_probs and cf_delta_traj (via zero-fixed-point pair permutation).
    """
    rng = np.random.default_rng(seed)
    M = len(bundle.episode_ids)
    row_perm = np.arange(M, dtype=np.int32)
    row_fixed_points = 0
    for sp in sorted(set(bundle.splits)):
        idx = np.array([i for i, s in enumerate(bundle.splits) if s == sp], dtype=np.int32)
        if idx.size > 1:
            der = _derangement(idx.size, rng)
            row_perm[idx] = idx[der]
        else:
            row_fixed_points += int(idx.size)

    shuf_traj = bundle.internal_traj[row_perm].copy()

    P = bundle.cf_pair_indices.shape[0]
    pair_fixed_points = 0
    if P > 1:
        p_der = _derangement(P, rng)
        shuf_dp = bundle.cf_delta_probs[p_der].copy()
        shuf_dt = bundle.cf_delta_traj[p_der].copy()
    else:
        pair_fixed_points = P
        shuf_dp = bundle.cf_delta_probs.copy()
        shuf_dt = bundle.cf_delta_traj.copy()

    audit = {
        "control": "A6b_aligned_behavior_shuffled_aux",
        "behavior_aligned_exact": True,
        "row_fixed_points": int(row_fixed_points),
        "pair_fixed_points": int(pair_fixed_points),
        "cf_delta_probs_norm_mean_orig": float(np.mean(np.linalg.norm(bundle.cf_delta_probs, axis=1))) if P > 0 else 0.0,
        "cf_delta_probs_norm_mean_shuf": float(np.mean(np.linalg.norm(shuf_dp, axis=1))) if P > 0 else 0.0,
    }
    return PortableEvidenceBundle(
        schema_version=bundle.schema_version,
        model_provenance={**bundle.model_provenance, "shuffle_audit": audit},
        depth_quantiles=list(bundle.depth_quantiles),
        resolved_layer_indices=list(bundle.resolved_layer_indices),
        proj_dim=bundle.proj_dim,
        compressor_recon_rel_l2=bundle.compressor_recon_rel_l2,
        dataset_sha256=bundle.dataset_sha256,
        episode_ids=list(bundle.episode_ids),
        splits=list(bundle.splits),
        family_ids=list(bundle.family_ids),
        oracle_y=bundle.oracle_y.copy(),
        teacher_probs=bundle.teacher_probs.copy(),  # ALIGNED with A2!
        teacher_logits=bundle.teacher_logits.copy(),
        teacher_entropy=bundle.teacher_entropy.copy(),
        teacher_correct=bundle.teacher_correct.copy(),
        restricted_mass=bundle.restricted_mass.copy(),
        global_top1_matches=bundle.global_top1_matches.copy(),
        internal_traj=shuf_traj,
        cf_pair_indices=bundle.cf_pair_indices.copy(),
        cf_pair_factors=list(bundle.cf_pair_factors),
        cf_delta_probs=shuf_dp.astype(np.float32),
        cf_delta_traj=shuf_dt.astype(np.float32),
    )


def make_shuffled_teacher_bundle(
    bundle: PortableEvidenceBundle,
    seed: int = 999,
) -> PortableEvidenceBundle:
    """Arm A6a (diagnostic full-shuffle control): permutes BOTH teacher behavior
    and depth profiles across episodes (zero-fixed-point derangement within split).

    Preserves exact marginal episode probability and depth-profile distributions;
    recomputed pair differences do NOT preserve original pair-contrast distribution
    (audited explicitly in shuffle_audit) and teacher_correct is recomputed.
    """
    rng = np.random.default_rng(seed)
    M = len(bundle.episode_ids)
    perm = np.arange(M, dtype=np.int32)
    row_fixed_points = 0

    for sp in sorted(set(bundle.splits)):
        idx = np.array([i for i, s in enumerate(bundle.splits) if s == sp], dtype=np.int32)
        if idx.size > 1:
            der = _derangement(idx.size, rng)
            perm[idx] = idx[der]
        else:
            row_fixed_points += int(idx.size)

    shuf_probs = bundle.teacher_probs[perm].copy()
    shuf_logits = bundle.teacher_logits[perm].copy()
    shuf_traj = bundle.internal_traj[perm].copy()
    shuf_correct = (np.argmax(shuf_probs, axis=1) == bundle.oracle_y)

    P = bundle.cf_pair_indices.shape[0]
    if P > 0:
        ia = bundle.cf_pair_indices[:, 0]
        ib = bundle.cf_pair_indices[:, 1]
        shuf_dp = shuf_probs[ib] - shuf_probs[ia]
        shuf_dt = shuf_traj[ib] - shuf_traj[ia]
    else:
        shuf_dp = bundle.cf_delta_probs.copy()
        shuf_dt = bundle.cf_delta_traj.copy()

    audit = {
        "control": "A6a_full_shuffle_diagnostic",
        "row_fixed_points": int(row_fixed_points),
        "recomputed_teacher_acc": float(np.mean(shuf_correct)),
        "cf_delta_probs_norm_mean_orig": float(np.mean(np.linalg.norm(bundle.cf_delta_probs, axis=1))) if P > 0 else 0.0,
        "cf_delta_probs_norm_mean_shuf": float(np.mean(np.linalg.norm(shuf_dp, axis=1))) if P > 0 else 0.0,
    }
    return PortableEvidenceBundle(
        schema_version=bundle.schema_version,
        model_provenance={**bundle.model_provenance, "shuffle_audit": audit},
        depth_quantiles=list(bundle.depth_quantiles),
        resolved_layer_indices=list(bundle.resolved_layer_indices),
        proj_dim=bundle.proj_dim,
        compressor_recon_rel_l2=bundle.compressor_recon_rel_l2,
        dataset_sha256=bundle.dataset_sha256,
        episode_ids=list(bundle.episode_ids),
        splits=list(bundle.splits),
        family_ids=list(bundle.family_ids),
        oracle_y=bundle.oracle_y.copy(),
        teacher_probs=shuf_probs,
        teacher_logits=shuf_logits,
        teacher_entropy=bundle.teacher_entropy[perm].copy(),
        teacher_correct=shuf_correct,
        restricted_mass=bundle.restricted_mass[perm].copy(),
        global_top1_matches=bundle.global_top1_matches[perm].copy(),
        internal_traj=shuf_traj,
        cf_pair_indices=bundle.cf_pair_indices.copy(),
        cf_pair_factors=list(bundle.cf_pair_factors),
        cf_delta_probs=shuf_dp.astype(np.float32),
        cf_delta_traj=shuf_dt.astype(np.float32),
    )
