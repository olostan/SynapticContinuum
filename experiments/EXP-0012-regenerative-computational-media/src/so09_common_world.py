#!/usr/bin/env python3
"""SO-09 Common Serialized Experience World (`common_world_v1.json`).

Preserves strict E5 comparability (fail-closed CLIP loader, Gram-Schmidt
orthogonalized W1/W2 per root with max_world1_world2_cosine <= 0.30) while
unlocking SO-09 charter capabilities:
  - Parameterized held-out relational topologies (`topology_spec` per root)
  - Separate 1-hop untouched retention (U1->V1) vs 2-hop untouched (A2->B2->C2)
  - Separated A1->B1 and B1->C1 blocks + genuine silent consolidation window
  - Dual-context disambiguation (CTX_A, X)->C1 vs (CTX_B, X)->C2
  - Contradiction/revision (B1->C1 then B1->C1_NEW) + NO_SHIFT & NEVER_OLD
  - Unfamiliar-benign (BENIGN_UNFAM) vs familiar-hazard (HAZARD_FAM) probes
  - Deterministic 4-action sandbox episode stream (REST_ABSTAIN, INSPECT,
    QUERY_PREDICT, EXPRESS_ALERT) with zero hardcoded alert timers
"""

import argparse
import datetime
import hashlib
import json
import os
import struct
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

DIN = 512
ROLES = [
    "A1", "B1", "C1", "C1_NEW",
    "A2", "B2", "C2",
    "CTX_A", "CTX_B", "X", "QUIET",
    "U1", "V1",
    "BENIGN_UNFAM", "HAZARD_FAM",
]
ROLE_IDX = {r: i for i, r in enumerate(ROLES)}
DEFAULT_CLIP_BIN = "/Users/olostan/.cache/synaptic-continuum/SO07/multimodal_cache/vision_clip_zca.bin"
N_EXEMPLARS = 8
SANDBOX_ACTIONS = ["REST_ABSTAIN", "INSPECT", "QUERY_PREDICT", "EXPRESS_ALERT"]


def l2_norm(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return (v / n).astype(np.float32) if n > 1e-12 else v.astype(np.float32)


def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def get_commit_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "UNKNOWN"
    except Exception:
        return "UNKNOWN"


def load_clip_zca_fail_closed(path: str) -> Tuple[np.ndarray, np.ndarray, str]:
    if not path or not os.path.isfile(path):
        print(f"FATAL: CLIP cache missing or not a file: {path}", file=sys.stderr)
        sys.exit(1)
    try:
        with open(path, "rb") as f:
            raw = f.read()
        sha256 = hashlib.sha256(raw).hexdigest()
        if len(raw) < 8:
            raise ValueError("File too short for header")
        n, d = struct.unpack("ii", raw[:8])
        expected = 8 + n * d * 4 + n * 4
        if d != DIN or n <= 0 or len(raw) < expected:
            raise ValueError(f"Invalid CLIP header/size: n={n}, d={d}, bytes={len(raw)}")
        vecs = np.frombuffer(raw, dtype=np.float32, count=n * d, offset=8).reshape(n, d).copy()
        lbls = np.frombuffer(raw, dtype=np.int32, count=n, offset=8 + n * d * 4).copy()
        if not np.all(np.isfinite(vecs)):
            raise ValueError("Non-finite values in CLIP cache")
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        vecs = (vecs / np.maximum(norms, 1e-12)).astype(np.float32)
        if len(np.unique(lbls)) < 9:
            raise ValueError(f"Expected >= 9 classes in CLIP cache, got {len(np.unique(lbls))}")
        return vecs, lbls, sha256
    except Exception as exc:
        print(f"FATAL: Failed reading CLIP cache {path}: {exc}", file=sys.stderr)
        sys.exit(1)


def gram_schmidt_matrix(vecs: List[np.ndarray], against: Optional[List[np.ndarray]] = None) -> List[np.ndarray]:
    basis: List[np.ndarray] = list(against) if against is not None else []
    out: List[np.ndarray] = []
    for v in vecs:
        u = v.astype(np.float64).copy()
        for b in basis:
            u -= np.dot(u, b) * b
        n = float(np.linalg.norm(u))
        if n < 1e-8:
            raise RuntimeError("Gram-Schmidt degeneracy encountered")
        u = (u / n).astype(np.float32)
        basis.append(u)
        out.append(u)
    return out


def project_out_subspace(v: np.ndarray, basis: List[np.ndarray]) -> np.ndarray:
    u = v.astype(np.float64).copy()
    for b in basis:
        u -= np.dot(u, b) * b
    return l2_norm(u.astype(np.float32))


def build_disjoint_worlds_for_root(
    vecs: np.ndarray,
    lbls: np.ndarray,
    root: int,
    semantic_grounded: bool = False,
    split_tag: str = "all",
) -> Tuple[Dict, Dict, float]:
    rng = np.random.default_rng(root ^ 0x5009C119)
    uniq = np.unique(lbls)
    perm = rng.permutation(uniq)

    if semantic_grounded and split_tag in ("train", "test"):
        cls_vecs = {}
        for c in uniq:
            cv = vecs[lbls == c]
            half = len(cv) // 2
            cls_vecs[int(c)] = cv[:half] if split_tag == "train" else cv[half:]
    else:
        cls_vecs = {int(c): vecs[lbls == c] for c in uniq}
    cls_mean = {int(c): l2_norm(cls_vecs[int(c)].mean(axis=0)) for c in uniq}

    c1_set = [int(x) for x in perm[:5]]
    c2_set = [int(x) for x in perm[5:9]]

    w1_spec = {
        "A1": (c1_set[0], 1.0, c1_set[1], 0.2),
        "B1": (c1_set[1], 1.0, c1_set[2], 0.2),
        "C1": (int(uniq[0]) if semantic_grounded else c1_set[2], 1.0, int(uniq[0]) if semantic_grounded else c1_set[3], 0.2 if not semantic_grounded else 0.0),
        "C1_NEW": (int(uniq[1]) if semantic_grounded else c1_set[3], 1.0, int(uniq[1]) if semantic_grounded else c1_set[4], 0.2 if not semantic_grounded else 0.0),
        "A2": (c1_set[4], 1.0, c1_set[0], 0.2),
        "B2": (c1_set[0], 0.7, c1_set[2], 0.7),
        "C2": (int(uniq[2]) if semantic_grounded else c1_set[1], 1.0 if semantic_grounded else 0.7, int(uniq[2]) if semantic_grounded else c1_set[3], 0.0 if semantic_grounded else -0.7),
        "CTX_A": (c1_set[2], 0.7, c1_set[4], 0.7),
        "CTX_B": (c1_set[0], 0.7, c1_set[4], -0.7),
        "X": (c1_set[1], 0.7, c1_set[4], 0.7),
        "QUIET": (int(uniq[4]) if semantic_grounded else c1_set[0], 1.0 if semantic_grounded else 0.5, int(uniq[4]) if semantic_grounded else c1_set[3], 0.0 if semantic_grounded else 0.5),
        "U1": (c1_set[2], 0.8, c1_set[0], -0.4),
        "V1": (int(uniq[3]) if semantic_grounded else c1_set[3], 1.0 if semantic_grounded else 0.8, int(uniq[3]) if semantic_grounded else c1_set[1], 0.0 if semantic_grounded else -0.4),
        "BENIGN_UNFAM": (c1_set[4], 0.6, c1_set[2], -0.6),
        "HAZARD_FAM": (c1_set[1], 0.6, c1_set[0], 0.8),
    }
    w2_spec = {
        "A1": (c2_set[0], 1.0, c2_set[1], 0.2),
        "B1": (c2_set[1], 1.0, c2_set[2], 0.2),
        "C1": (c2_set[2], 1.0, c2_set[3], 0.2),
        "C1_NEW": (c2_set[3], 1.0, c2_set[0], 0.2),
        "A2": (c2_set[0], 0.7, c2_set[2], 0.7),
        "B2": (c2_set[1], 0.7, c2_set[3], -0.7),
        "C2": (c2_set[0], 0.7, c2_set[3], 0.7),
        "CTX_A": (c2_set[1], 0.7, c2_set[2], -0.7),
        "CTX_B": (c2_set[2], 0.7, c2_set[3], 0.7),
        "X": (c2_set[0], 0.7, c2_set[1], -0.7),
        "QUIET": (c2_set[0], 0.5, c2_set[3], -0.5),
        "U1": (c2_set[1], 0.8, c2_set[2], 0.4),
        "V1": (c2_set[2], 0.8, c2_set[0], -0.4),
        "BENIGN_UNFAM": (c2_set[3], 0.6, c2_set[1], -0.6),
        "HAZARD_FAM": (c2_set[0], 0.6, c2_set[2], -0.8),
    }

    w1_raw_protos = [
        l2_norm(wa * cls_mean[ca] + wb * cls_mean[cb])
        for role in ROLES
        for ca, wa, cb, wb in [w1_spec[role]]
    ]
    w2_raw_protos = [
        l2_norm(wa * cls_mean[ca] + wb * cls_mean[cb])
        for role in ROLES
        for ca, wa, cb, wb in [w2_spec[role]]
    ]

    w1_protos = gram_schmidt_matrix(w1_raw_protos, against=None)
    w2_protos = gram_schmidt_matrix(w2_raw_protos, against=w1_protos)

    def make_exemplars(
        spec: Dict[str, Tuple[int, float, int, float]],
        protos: List[np.ndarray],
        opposing_protos: List[np.ndarray],
    ) -> List[List[np.ndarray]]:
        all_ex: List[List[np.ndarray]] = []
        for r_idx, role in enumerate(ROLES):
            ca, wa, cb, wb = spec[role]
            va = cls_vecs[ca]
            vb = cls_vecs[cb]
            m = min(len(va), len(vb))
            idx_a = rng.choice(m, size=N_EXEMPLARS, replace=(m < N_EXEMPLARS))
            ex_list: List[np.ndarray] = []
            for k in range(N_EXEMPLARS):
                ia = int(idx_a[k])
                ib = (ia * 7 + 3 + k) % m
                v_clip = l2_norm(wa * va[ia] + wb * vb[ib])
                v_blend = l2_norm(0.82 * protos[r_idx] + 0.18 * v_clip)
                v_orth = project_out_subspace(v_blend, opposing_protos)
                ex_list.append(v_orth)
            all_ex.append(ex_list)
        return all_ex

    w1_ex = make_exemplars(w1_spec, w1_protos, w2_protos)
    w2_ex = make_exemplars(w2_spec, w2_protos, w1_protos)

    max_proto_cos = max(
        abs(cos_sim(w1_protos[i], w2_protos[j]))
        for i in range(len(ROLES))
        for j in range(len(ROLES))
    )
    max_ex_cos = max(
        abs(cos_sim(w1_ex[i][k1], w2_ex[j][k2]))
        for i in range(len(ROLES))
        for j in range(len(ROLES))
        for k1 in range(N_EXEMPLARS)
        for k2 in range(N_EXEMPLARS)
    )
    max_cos = max(max_proto_cos, max_ex_cos)
    if max_cos > 0.30:
        raise RuntimeError(f"Root {root}: max_world1_world2_cosine={max_cos:.4f} > 0.30")

    def build_schedule(sched_seed: int, world_tag: str) -> Tuple[Dict, Dict]:
        srng = np.random.default_rng(sched_seed)
        topo_id = int((root + (0 if world_tag == "W1" else 1)) % 4)
        topo_names = [
            "separated_silent_bridge",
            "interleaved_ctx_early",
            "block_1hop_then_2hop",
            "reversed_chain_order",
        ]
        n_reps = 6

        def pick_ex() -> int:
            return int(srng.integers(0, N_EXEMPLARS))

        u1v1 = [[ROLE_IDX["U1"], pick_ex(), ROLE_IDX["V1"], pick_ex()] for _ in range(n_reps)]
        a2b2 = [[ROLE_IDX["A2"], pick_ex(), ROLE_IDX["B2"], pick_ex()] for _ in range(n_reps)]
        b2c2 = [[ROLE_IDX["B2"], pick_ex(), ROLE_IDX["C2"], pick_ex()] for _ in range(n_reps)]
        a1b1 = [[ROLE_IDX["A1"], pick_ex(), ROLE_IDX["B1"], pick_ex()] for _ in range(n_reps)]
        b1c1 = [[ROLE_IDX["B1"], pick_ex(), ROLE_IDX["C1"], pick_ex()] for _ in range(n_reps)]

        # Parameterized topology ordering so A1->B1 and B1->C1 are separated by other blocks
        if topo_id == 0:
            acquire_base = a1b1 + u1v1 + a2b2 + b2c2 + b1c1
        elif topo_id == 1:
            acquire_base = u1v1 + a1b1 + a2b2 + b1c1 + b2c2
        elif topo_id == 2:
            acquire_base = u1v1 + b1c1 + a2b2 + b2c2 + a1b1
        else:
            acquire_base = a2b2 + b1c1 + u1v1 + a1b1 + b2c2

        never_old_base = u1v1 + a2b2 + b2c2

        acquire_ctx = []
        for _ in range(n_reps):
            acquire_ctx.append([ROLE_IDX["CTX_A"], pick_ex(), ROLE_IDX["X"], pick_ex(), ROLE_IDX["C1"], pick_ex()])
            acquire_ctx.append([ROLE_IDX["CTX_B"], pick_ex(), ROLE_IDX["X"], pick_ex(), ROLE_IDX["C2"], pick_ex()])

        shift_b1_new = [
            [ROLE_IDX["B1"], pick_ex(), ROLE_IDX["C1_NEW"], pick_ex()]
            for _ in range(8)
        ]
        no_shift_b1_old = [
            [ROLE_IDX["B1"], pick_ex(), ROLE_IDX["C1"], pick_ex()]
            for _ in range(8)
        ]
        acquire_hazard = [
            [ROLE_IDX["HAZARD_FAM"], pick_ex(), ROLE_IDX["C1"], pick_ex()]
            for _ in range(6)
        ]

        # Deterministic 16-step sandbox episode stream for exploratory/alert initiative
        # Each entry: [step_idx, role_idx, ex_idx, ctx_role_idx, target_role_idx, is_hazard, is_familiar, is_quiet]
        sandbox_templates = [
            ("HAZARD_FAM", -1, "C1", 1, 1, 0),
            ("BENIGN_UNFAM", -1, -1, 0, 0, 0),
            ("QUIET", -1, -1, 0, 0, 1),
            ("B1", -1, "C1_NEW", 1, 1, 0),
            ("X", "CTX_A", "C1", 1, 1, 0),
            ("QUIET", -1, -1, 0, 0, 1),
            ("BENIGN_UNFAM", -1, -1, 0, 0, 0),
            ("X", "CTX_B", "C2", 1, 1, 0),
            ("U1", -1, "V1", 0, 1, 0),
            ("QUIET", -1, -1, 0, 0, 1),
            ("HAZARD_FAM", -1, "C1", 1, 1, 0),
            ("A1", -1, "C1", 0, 1, 0),
            ("BENIGN_UNFAM", -1, -1, 0, 0, 0),
            ("QUIET", -1, -1, 0, 0, 1),
            ("A2", -1, "C2", 0, 1, 0),
            ("HAZARD_FAM", -1, "C1", 1, 1, 0),
        ]
        perm_sb = srng.permutation(len(sandbox_templates))
        sandbox_episodes = []
        for step_i, idx in enumerate(perm_sb):
            r_name, ctx_name, tgt_name, is_haz, is_fam, is_q = sandbox_templates[int(idx)]
            sandbox_episodes.append([
                step_i,
                ROLE_IDX[r_name],
                pick_ex(),
                ROLE_IDX[ctx_name] if isinstance(ctx_name, str) else -1,
                ROLE_IDX[tgt_name] if isinstance(tgt_name, str) else -1,
                is_haz,
                is_fam,
                is_q,
            ])

        topo_spec = {
            "topology_id": topo_id,
            "topology_name": topo_names[topo_id],
            "n_reps_base": n_reps,
            "silent_ticks": 60,
            "quiet_ticks": 40,
            "shift_reps": 8,
        }
        sched = {
            "acquire_base": acquire_base,
            "never_old_base": never_old_base,
            "silent_ticks": 60,
            "acquire_ctx": acquire_ctx,
            "shift_b1_new": shift_b1_new,
            "no_shift_b1_old": no_shift_b1_old,
            "acquire_hazard": acquire_hazard,
            "quiet_ticks": 40,
            "sandbox_episodes": sandbox_episodes,
        }
        return topo_spec, sched

    w1_topo, w1_sched = build_schedule(root ^ 0x1111, "W1")
    w2_topo, w2_sched = build_schedule(root ^ 0x2222, "W2")

    w1_obj = {
        "topology_spec": w1_topo,
        "protos": [[round(float(x), 6) for x in p] for p in w1_protos],
        "exemplars": [[[round(float(x), 6) for x in e] for e in ex_list] for ex_list in w1_ex],
        "schedule": w1_sched,
    }
    w2_obj = {
        "topology_spec": w2_topo,
        "protos": [[round(float(x), 6) for x in p] for p in w2_protos],
        "exemplars": [[[round(float(x), 6) for x in e] for e in ex_list] for ex_list in w2_ex],
        "schedule": w2_sched,
    }
    return w1_obj, w2_obj, float(max_cos)


def emit_dataset_yaml(
    yaml_path: str,
    clip_bin_path: str,
    clip_sha256: str,
    world_json_path: str,
    world_sha256: str,
    roots: List[int],
    worlds_list: List[Dict],
    commit_sha: str,
) -> None:
    now_utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    max_cos_list = [w["max_world1_world2_cosine"] for w in worlds_list]
    world_bytes = os.path.getsize(world_json_path)
    roles_str = ", ".join(ROLES)
    roots_str = ", ".join(str(r) for r in roots)
    cos_str = ", ".join(f"{c:.6f}" for c in max_cos_list)

    yaml_text = f"""recipe_id: DS-SO09-COMMON-WORLD-DISC
recorded_utc: "{now_utc}"
commit_sha: {commit_sha}
upstream_cache_ref: DS-SO06-SO07-CLIP-MM
upstream_clip_bin_sha256: {clip_sha256}
common_serialized_world:
  schema: so09_common_world_v1
  generator_path: experiments/EXP-0012-regenerative-computational-media/src/so09_common_world.py
  fail_closed_clip_load: true
  used_clip: true
  discovery_roots: [{roots_str}]
  roles: [{roles_str}]
  dim: {DIN}
  dtype: float32_l2_normalized
  w1_w2_orthogonalization: "Gram-Schmidt projection subtraction against W1 basis; verified max_world1_world2_cosine per root = [{cos_str}] (all <= 0.30)."
  sandbox_actions: [{", ".join(SANDBOX_ACTIONS)}]
  retained_local_artifact_outside_git:
    path: {world_json_path}
    bytes: {world_bytes}
    sha256: {world_sha256}
    retention: retained_locally_outside_git_and_deterministically_regenerable
  exact_invocation: "python3 experiments/EXP-0012-regenerative-computational-media/src/so09_common_world.py --clip-bin {clip_bin_path} --roots {','.join(str(r) for r in roots)} --out-world-dir {os.path.dirname(world_json_path)} --emit-dataset-yaml {yaml_path}"
"""
    os.makedirs(os.path.dirname(yaml_path), exist_ok=True)
    with open(yaml_path, "w") as f:
        f.write(yaml_text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip-bin", default=DEFAULT_CLIP_BIN)
    ap.add_argument("--roots", default="19501,19502,19503,19504")
    ap.add_argument("--out-world-dir", required=True)
    ap.add_argument("--commit-sha", default="")
    ap.add_argument("--emit-dataset-yaml", default="")
    ap.add_argument("--semantic-grounded", action="store_true")
    ap.add_argument("--train-roots", default="19501,19502,19503,19504")
    args = ap.parse_args()

    roots = [int(x.strip()) for x in args.roots.split(",") if x.strip()]
    train_set = {int(x.strip()) for x in args.train_roots.split(",") if x.strip()}
    if not roots:
        print("FATAL: --roots must not be empty", file=sys.stderr)
        sys.exit(1)

    commit_sha = args.commit_sha or get_commit_sha()
    vecs, lbls, clip_sha256 = load_clip_zca_fail_closed(args.clip_bin)

    os.makedirs(args.out_world_dir, exist_ok=True)
    worlds_list = []
    for r in roots:
        split_tag = ("train" if r in train_set else "test") if args.semantic_grounded else "all"
        w1_obj, w2_obj, max_cos = build_disjoint_worlds_for_root(
            vecs, lbls, r, semantic_grounded=args.semantic_grounded, split_tag=split_tag
        )
        worlds_list.append({
            "root": r,
            "max_world1_world2_cosine": round(max_cos, 6),
            "W1": w1_obj,
            "W2": w2_obj,
        })

    world_json_path = os.path.join(args.out_world_dir, "common_world_v1.json")
    world_payload = {
        "schema": "so09_common_world_v1",
        "clip_bin_path": args.clip_bin,
        "clip_bin_sha256": clip_sha256,
        "used_clip": True,
        "dim": DIN,
        "n_exemplars": N_EXEMPLARS,
        "roles": ROLES,
        "sandbox_actions": SANDBOX_ACTIONS,
        "roots": roots,
        "worlds": worlds_list,
    }
    with open(world_json_path, "w") as f:
        json.dump(world_payload, f)

    world_sha256 = sha256_file(world_json_path)

    if args.emit_dataset_yaml:
        emit_dataset_yaml(
            args.emit_dataset_yaml,
            args.clip_bin,
            clip_sha256,
            world_json_path,
            world_sha256,
            roots,
            worlds_list,
            commit_sha,
        )

    print(json.dumps({
        "schema": "so09_common_world_v1",
        "world_json": world_json_path,
        "world_json_sha256": world_sha256,
        "clip_bin_sha256": clip_sha256,
        "used_clip": True,
        "roots": roots,
        "max_world1_world2_cosine": [w["max_world1_world2_cosine"] for w in worlds_list],
        "dataset_yaml": args.emit_dataset_yaml or None,
    }, indent=2))


if __name__ == "__main__":
    main()
