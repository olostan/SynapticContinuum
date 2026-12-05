"""EXP-0010 WP05-KC — Portable Evidence Contract v2 (`kc_evidence_bundle_v2`) & Geometry Controls.

Improvements over WP04 `kc_evidence_bundle_v1`:
  - Persists actual compile-only PCA `pca_means` [S, H] and `pca_bases` [S, H, proj_dim]
    plus `pca_fit_split="compile_train"` and exact per-file SHA-256 hashes.
  - Provides exact geometry-only shuffled control (`build_geometry_only_shuffle`) that
    preserves marginal geometry, Gram spectrum, and Frobenius norm while destroying
    episode-to-episode alignment — zero CF confound.
  - Provides within-class shuffled geometry control (`build_within_class_geometry_shuffle`)
    that permutes teacher trajectories ONLY within episodes sharing the same teacher
    predicted class, distinguishing class-cluster info from richer relational geometry.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


EVIDENCE_SCHEMA_V2 = "kc_evidence_bundle_v2"
DEFAULT_DEPTH_QUANTILES = (0.25, 0.50, 0.75, 0.90)


def fit_compile_only_pca(
    compile_raw_states: np.ndarray,
    proj_dim: int = 16,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Fit orthonormal PCA strictly on compile_train states (M, S, H)."""
    M, S, H = compile_raw_states.shape
    k = min(proj_dim, M, H)
    means = np.zeros((S, H), dtype=np.float32)
    bases = np.zeros((S, H, k), dtype=np.float32)
    rel_errs: List[float] = []
    for s in range(S):
        X = compile_raw_states[:, s, :].astype(np.float64)
        mu = X.mean(axis=0, keepdims=True)
        Xc = X - mu
        _, _, vt = np.linalg.svd(Xc, full_matrices=False)
        W = vt[:k, :].T
        proj = Xc @ W
        recon = proj @ W.T
        denom = float(np.linalg.norm(Xc)) + 1e-12
        rel_errs.append(float(np.linalg.norm(Xc - recon) / denom))
        means[s] = mu.reshape(-1).astype(np.float32)
        bases[s] = W.astype(np.float32)
    return means, bases, float(np.mean(rel_errs))


def apply_compile_pca(raw_states: np.ndarray, means: np.ndarray, bases: np.ndarray) -> np.ndarray:
    M, S, _ = raw_states.shape
    k = bases.shape[2]
    out = np.zeros((M, S, k), dtype=np.float32)
    for s in range(S):
        out[:, s, :] = (raw_states[:, s, :] - means[s][None, :]) @ bases[s]
    return out


def build_geometry_only_shuffle(
    traj_flat: np.ndarray,
    seed: int = 4242,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact geometry-only permutation of episode rows (preserves Gram spectrum & ||Ky||_F)."""
    rng = np.random.default_rng(seed)
    M = traj_flat.shape[0]
    perm = rng.permutation(M)
    # Guarantee derangement-like non-identity
    if M > 1 and np.all(perm == np.arange(M)):
        perm = np.roll(perm, 1)
    return traj_flat[perm].copy(), perm


def build_within_class_geometry_shuffle(
    traj_flat: np.ndarray,
    class_labels: np.ndarray,
    seed: int = 4343,
) -> Tuple[np.ndarray, np.ndarray]:
    """Permute trajectory rows strictly within episodes sharing the same class label."""
    rng = np.random.default_rng(seed)
    M = traj_flat.shape[0]
    perm = np.arange(M, dtype=np.int64)
    for cls in np.unique(class_labels):
        idxs = np.flatnonzero(class_labels == cls)
        if idxs.size > 1:
            shuf = rng.permutation(idxs)
            if np.all(shuf == idxs):
                shuf = np.roll(shuf, 1)
            perm[idxs] = shuf
    return traj_flat[perm].copy(), perm


@dataclass
class EvidenceBundleV2:
    schema_version: str
    task_id: str
    model_provenance: Dict[str, Any]
    depth_quantiles: List[float]
    resolved_layer_indices: List[int]
    proj_dim: int
    pca_fit_split: str
    pca_recon_rel_l2: float
    dataset_sha256: str
    episode_ids: List[str]
    splits: List[str]
    family_ids: List[str]
    oracle_y: np.ndarray            # (M,) int32 — observed_environment_offline_eval_only
    teacher_probs: np.ndarray       # (M, 4) float32 — teacher_behavioral_association
    teacher_logits: np.ndarray      # (M, 4) float32
    teacher_entropy: np.ndarray     # (M,) float32
    teacher_pred: np.ndarray        # (M,) int32
    restricted_mass: np.ndarray     # (M,) float32
    global_top1_matches: np.ndarray # (M,) bool
    internal_traj: np.ndarray       # (M, S, proj_dim) float32 — teacher_depth_profile_compile_only_pca
    pca_means: np.ndarray           # (S, H) float32 — persisted compile-only PCA means
    pca_bases: np.ndarray           # (S, H, proj_dim) float32 — persisted compile-only PCA bases

    def save(self, out_dir: str) -> Dict[str, Any]:
        os.makedirs(out_dir, exist_ok=True)
        npz_path = os.path.join(out_dir, "evidence_tensors_v2.npz")
        np.savez_compressed(
            npz_path,
            oracle_y=self.oracle_y.astype(np.int32),
            teacher_probs=self.teacher_probs.astype(np.float32),
            teacher_logits=self.teacher_logits.astype(np.float32),
            teacher_entropy=self.teacher_entropy.astype(np.float32),
            teacher_pred=self.teacher_pred.astype(np.int32),
            restricted_mass=self.restricted_mass.astype(np.float32),
            global_top1_matches=self.global_top1_matches.astype(np.bool_),
            internal_traj=self.internal_traj.astype(np.float32),
            pca_means=self.pca_means.astype(np.float32),
            pca_bases=self.pca_bases.astype(np.float32),
        )
        npz_sha = hashlib.sha256(open(npz_path, "rb").read()).hexdigest()
        manifest = {
            "schema_version": self.schema_version,
            "task_id": self.task_id,
            "model_provenance": self.model_provenance,
            "depth_quantiles": self.depth_quantiles,
            "resolved_layer_indices": self.resolved_layer_indices,
            "proj_dim": self.proj_dim,
            "pca_fit_split": self.pca_fit_split,
            "pca_recon_rel_l2": self.pca_recon_rel_l2,
            "pca_means_persisted": True,
            "pca_bases_persisted": True,
            "dataset_sha256": self.dataset_sha256,
            "num_episodes": len(self.episode_ids),
            "episode_ids": self.episode_ids,
            "splits": self.splits,
            "family_ids": self.family_ids,
            "tensors_file": "evidence_tensors_v2.npz",
            "tensors_bytes": os.path.getsize(npz_path),
            "tensors_sha256": npz_sha,
            "epistemic_tags": {
                "oracle_y": "observed_environment_offline_eval_only",
                "teacher_probs": "teacher_behavioral_association",
                "internal_traj": "teacher_depth_profile_compile_only_pca",
                "pca_means_bases": "compile_train_only_orthonormal_pca_projector",
            },
        }
        man_path = os.path.join(out_dir, "evidence_manifest_v2.json")
        with open(man_path, "w") as f:
            json.dump(manifest, f, indent=2)
        return manifest

    @classmethod
    def load(cls, out_dir: str) -> "EvidenceBundleV2":
        man_path = os.path.join(out_dir, "evidence_manifest_v2.json")
        with open(man_path, "r") as f:
            man = json.load(f)
        if man.get("schema_version") != EVIDENCE_SCHEMA_V2:
            raise ValueError(f"Unsupported evidence schema: {man.get('schema_version')}")
        npz_path = os.path.join(out_dir, man["tensors_file"])
        sha = hashlib.sha256(open(npz_path, "rb").read()).hexdigest()
        if sha != man["tensors_sha256"]:
            raise ValueError("SHA-256 tamper check failed for evidence_tensors_v2.npz")
        data = np.load(npz_path)
        return cls(
            schema_version=man["schema_version"],
            task_id=man["task_id"],
            model_provenance=man["model_provenance"],
            depth_quantiles=man["depth_quantiles"],
            resolved_layer_indices=man["resolved_layer_indices"],
            proj_dim=man["proj_dim"],
            pca_fit_split=man["pca_fit_split"],
            pca_recon_rel_l2=man["pca_recon_rel_l2"],
            dataset_sha256=man["dataset_sha256"],
            episode_ids=man["episode_ids"],
            splits=man["splits"],
            family_ids=man["family_ids"],
            oracle_y=data["oracle_y"],
            teacher_probs=data["teacher_probs"],
            teacher_logits=data["teacher_logits"],
            teacher_entropy=data["teacher_entropy"],
            teacher_pred=data["teacher_pred"],
            restricted_mass=data["restricted_mass"],
            global_top1_matches=data["global_top1_matches"],
            internal_traj=data["internal_traj"],
            pca_means=data["pca_means"],
            pca_bases=data["pca_bases"],
        )
