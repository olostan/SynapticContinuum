#!/usr/bin/env python3
"""
EXP-0012 SO-09: True 3-Modality Asynchronous World & Baselines (I08 / Gate G3)

Loads real cached Vision (512d), Audio (64d), and Text (512d) ZCA vectors from
SO07/multimodal_cache (fail-closed SHA-256 verification), builds independent modality
roles (no shared embedding assumption), and evaluates MODALITY_CONCAT_LINEAR and
CROSSMODAL_GRAPH baselines on the exact same serialized JSON world.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

DEFAULT_CACHE_DIR = os.path.expanduser("~/.cache/synaptic-continuum/SO07/multimodal_cache")
EXPECTED_SHAS = {
    "vision_clip_zca.bin": "b1c69e9423e6d2c93b060603a7cc99f3a39c762615b4f04cb515d0c8817ab86f",
    "audio_mean_zca.bin": "0570608abfa0966b6cd336dca16a8407de217af0db429e8e94f93de00784afbd",
    "text_clip_zca.bin": "985427a85e6eae29a69c998f92ab67f7e8e2eca0cb6aa0d8fb8fe22fb3b12c23",
}


def load_mod_bin(path: str, expected_dim: int, expected_sha: str) -> Tuple[np.ndarray, np.ndarray, str]:
    raw = Path(path).read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if sha != expected_sha:
        raise ValueError(f"SHA256 mismatch for {path}: {sha} != {expected_sha}")
    n, d = struct.unpack("ii", raw[:8])
    if d != expected_dim or n <= 0:
        raise ValueError(f"Invalid header in {path}: n={n}, d={d} (expected d={expected_dim})")
    vecs = np.frombuffer(raw, dtype=np.float32, count=n * d, offset=8).reshape(n, d).copy()
    lbls = np.frombuffer(raw, dtype=np.int32, count=n, offset=8 + n * d * 4).copy()
    if not np.all(np.isfinite(vecs)):
        raise ValueError(f"Non-finite values in {path}")
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    vecs = (vecs / np.maximum(norms, 1e-12)).astype(np.float32)
    return vecs, lbls, sha


def gram_schmidt(vecs: List[np.ndarray]) -> List[np.ndarray]:
    basis: List[np.ndarray] = []
    out: List[np.ndarray] = []
    for v in vecs:
        u = v.astype(np.float64).copy()
        for b in basis:
            u -= np.dot(u, b) * b
        n = float(np.linalg.norm(u))
        if n < 1e-8:
            u = np.random.default_rng(0).standard_normal(len(v))
            for b in basis:
                u -= np.dot(u, b) * b
            n = float(np.linalg.norm(u))
        u /= n
        basis.append(u)
        out.append(u.astype(np.float32))
    return out


def sample_modality_roles(
    vecs: np.ndarray, lbls: np.ndarray, n_roles: int, n_ex: int, rng: np.random.Generator
) -> Tuple[List[List[float]], List[List[List[float]]]]:
    classes = np.unique(lbls)
    chosen_cls = rng.choice(classes, size=n_roles, replace=(len(classes) < n_roles))
    raw_protos = []
    raw_exs = []
    for c in chosen_cls:
        idxs = np.where(lbls == c)[0]
        pick = rng.choice(idxs, size=n_ex, replace=(len(idxs) < n_ex))
        ex_mat = vecs[pick]
        p = ex_mat.mean(axis=0)
        p /= max(1e-12, float(np.linalg.norm(p)))
        raw_protos.append(p)
        raw_exs.append(ex_mat)
    orth_protos = gram_schmidt(raw_protos)
    final_exs: List[List[List[float]]] = []
    for r_i, p in enumerate(orth_protos):
        ex_list = []
        for e_i in range(n_ex):
            v = 0.85 * p + 0.15 * raw_exs[r_i][e_i]
            v /= max(1e-12, float(np.linalg.norm(v)))
            ex_list.append([round(float(x), 6) for x in v])
        final_exs.append(ex_list)
    return [[round(float(x), 6) for x in p] for p in orth_protos], final_exs


def build_multimodal_world(roots: List[int], cache_dir: str, out_json: str, out_yaml: str) -> None:
    vis_v, vis_l, vis_sha = load_mod_bin(os.path.join(cache_dir, "vision_clip_zca.bin"), 512, EXPECTED_SHAS["vision_clip_zca.bin"])
    aud_v, aud_l, aud_sha = load_mod_bin(os.path.join(cache_dir, "audio_mean_zca.bin"), 64, EXPECTED_SHAS["audio_mean_zca.bin"])
    txt_v, txt_l, txt_sha = load_mod_bin(os.path.join(cache_dir, "text_clip_zca.bin"), 512, EXPECTED_SHAS["text_clip_zca.bin"])

    # Roles per modality:
    # Vision (6 roles): 0:V_A1, 1:V_U1, 2:V_X, 3:V_L1, 4:V_OUT1, 5:V_OUT2
    # Audio  (4 roles): 0:A_B1, 1:A_V1, 2:A_CTX_A, 3:A_CTX_B
    # Text   (4 roles): 0:T_C1, 1:T_C1_NEW, 2:T_C2, 3:T_NAME1
    n_ex = 8
    worlds = []
    for root in roots:
        rng = np.random.default_rng(root ^ 0x30D47A1)
        v_protos, v_exs = sample_modality_roles(vis_v, vis_l, 6, n_ex, rng)
        a_protos, a_exs = sample_modality_roles(aud_v, aud_l, 4, n_ex, rng)
        t_protos, t_exs = sample_modality_roles(txt_v, txt_l, 4, n_ex, rng)

        # Pair encoding: [m_src, r_src, e_src, m_tgt, r_tgt, e_tgt] where m in {0:vis, 1:aud, 2:txt}
        block1_vis_aud = []
        for rep in range(6):
            e = rep % n_ex
            block1_vis_aud.append([0, 0, e, 1, 0, e])  # Vis(A1) -> Aud(B1)
            block1_vis_aud.append([0, 1, e, 1, 1, e])  # Vis(U1) -> Aud(V1)

        block2_aud_txt = []
        for rep in range(6):
            e = rep % n_ex
            block2_aud_txt.append([1, 0, e, 2, 0, e])  # Aud(B1) -> Txt(C1)

        ctx_pairs = []
        for rep in range(6):
            e = rep % n_ex
            ctx_pairs.append([1, 2, e, 0, 2, e, 2, 0, e])  # Aud(CTX_A) + Vis(X) -> Txt(C1)
            ctx_pairs.append([1, 3, e, 0, 2, e, 2, 2, e])  # Aud(CTX_B) + Vis(X) -> Txt(C2)

        rev_pairs = [[1, 0, rep % n_ex, 2, 1, rep % n_ex] for rep in range(8)]  # Aud(B1) -> Txt(C1_NEW)

        late_vis_pairs = [[0, 3, rep % n_ex, 0, 4, rep % n_ex] for rep in range(6)]  # Vis(L1) -> Vis(OUT1)
        late_name_pairs = [[2, 3, rep % n_ex, 0, 3, rep % n_ex] for rep in range(6)]  # Txt(NAME1) -> Vis(L1)

        worlds.append({
            "root": root,
            "vis_protos": v_protos,
            "vis_exemplars": v_exs,
            "aud_protos": a_protos,
            "aud_exemplars": a_exs,
            "txt_protos": t_protos,
            "txt_exemplars": t_exs,
            "schedule": {
                "block1_vis_aud": block1_vis_aud,
                "block2_aud_txt": block2_aud_txt,
                "silent_ticks": 60,
                "ctx_pairs": ctx_pairs,
                "rev_pairs": rev_pairs,
                "late_vis_pairs": late_vis_pairs,
                "late_name_pairs": late_name_pairs,
                "quiet_ticks": 40,
            },
        })

    doc = {
        "schema": "so09_multimodal_world_v1",
        "used_multimodal_cache": True,
        "vision_bin_sha256": vis_sha,
        "audio_bin_sha256": aud_sha,
        "text_bin_sha256": txt_sha,
        "dims": {"vision": 512, "audio": 64, "text": 512},
        "n_exemplars": n_ex,
        "roots": roots,
        "worlds": worlds,
    }
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(doc, f)
    w_sha = hashlib.sha256(Path(out_json).read_bytes()).hexdigest()

    if out_yaml:
        Path(out_yaml).parent.mkdir(parents=True, exist_ok=True)
        yaml_txt = (
            f"schema: so09_multimodal_world_v1\n"
            f"roots: {roots}\n"
            f"vision_bin_sha256: {vis_sha}\n"
            f"audio_bin_sha256: {aud_sha}\n"
            f"text_bin_sha256: {txt_sha}\n"
            f"world_json_sha256: {w_sha}\n"
        )
        Path(out_yaml).write_text(yaml_txt)

    print(json.dumps({
        "world_json": out_json,
        "world_json_sha256": w_sha,
        "vision_bin_sha256": vis_sha,
        "audio_bin_sha256": aud_sha,
        "text_bin_sha256": txt_sha,
        "roots": roots,
    }, indent=2))


def cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / max(1e-12, float(np.linalg.norm(a) * np.linalg.norm(b))))


def eval_baselines(world_json: str) -> None:
    doc = json.load(open(world_json))
    for name in ["MODALITY_CONCAT_LINEAR", "CROSSMODAL_GRAPH"]:
        per_root = []
        for w in doc["worlds"]:
            vp = [np.array(x, dtype=np.float32) for x in w["vis_protos"]]
            ap = [np.array(x, dtype=np.float32) for x in w["aud_protos"]]
            tp = [np.array(x, dtype=np.float32) for x in w["txt_protos"]]
            ve = [[np.array(x, dtype=np.float32) for x in r] for r in w["vis_exemplars"]]
            ae = [[np.array(x, dtype=np.float32) for x in r] for r in w["aud_exemplars"]]
            te = [[np.array(x, dtype=np.float32) for x in r] for r in w["txt_exemplars"]]
            mods_p = [vp, ap, tp]
            mods_e = [ve, ae, te]

            if name == "MODALITY_CONCAT_LINEAR":
                # Concatenated 1088-d space (512 + 64 + 512) with online delta-rule W
                D = 1088
                offs = [0, 512, 576]
                W = np.zeros((D, D), dtype=np.float32)

                def emb(m: int, v: np.ndarray) -> np.ndarray:
                    z = np.zeros(D, dtype=np.float32)
                    z[offs[m] : offs[m] + len(v)] = v
                    return z

                def upd(x: np.ndarray, y: np.ndarray, lr: float = 0.5) -> None:
                    nonlocal W
                    err = y - W @ x
                    W += lr * np.outer(err, x)

                for p in w["schedule"]["block1_vis_aud"]:
                    upd(emb(p[0], mods_e[p[0]][p[1]][p[2]]), emb(p[3], mods_e[p[3]][p[4]][p[5]]))
                for p in w["schedule"]["block2_aud_txt"]:
                    upd(emb(p[0], mods_e[p[0]][p[1]][p[2]]), emb(p[3], mods_e[p[3]][p[4]][p[5]]))

                q_a1 = emb(0, vp[0])
                p_1s = (W @ q_a1)[576:]
                p_2s = (W @ (W @ q_a1))[576:]
                x2_1s = cos(p_1s, tp[0]) - cos(p_1s, tp[2])
                x2_2s = cos(p_2s, tp[0]) - cos(p_2s, tp[2])

                pre_rev = cos((W @ emb(1, ap[0]))[576:], tp[0]) - cos((W @ emb(1, ap[0]))[576:], tp[1])
                for p in w["schedule"]["rev_pairs"]:
                    upd(emb(p[0], mods_e[p[0]][p[1]][p[2]]), emb(p[3], mods_e[p[3]][p[4]][p[5]]))
                post_rev = cos((W @ emb(1, ap[0]))[576:], tp[1]) - cos((W @ emb(1, ap[0]))[576:], tp[0])
                u1v1 = cos((W @ emb(0, vp[1]))[512:576], ap[1]) - cos((W @ emb(0, vp[1]))[512:576], ap[0])
                per_root.append({
                    "root": w["root"], "xmodal_2hop_1step": x2_1s, "xmodal_2hop_settled": x2_2s,
                    "xmodal_paired_rev": 1.0 if (pre_rev > 0 and post_rev > 0) else 0.0,
                    "xmodal_u1v1_post": u1v1,
                })
            else:
                # CROSSMODAL_GRAPH: explicit key-value memory over (m, vec)
                nodes_k: List[Tuple[int, np.ndarray]] = []
                nodes_v: List[Tuple[int, np.ndarray]] = []

                def store(ms: int, xs: np.ndarray, mt: int, xt: np.ndarray) -> None:
                    for i, (km, kv) in enumerate(nodes_k):
                        if km == ms and cos(kv, xs) > 0.85:
                            nodes_v[i] = (mt, xt)
                            return
                    nodes_k.append((ms, xs))
                    nodes_v.append((mt, xt))

                def query(ms: int, xs: np.ndarray) -> Tuple[int, np.ndarray]:
                    best_s, best_i = -1e9, -1
                    for i, (km, kv) in enumerate(nodes_k):
                        if km == ms:
                            s = cos(kv, xs)
                            if s > best_s:
                                best_s, best_i = s, i
                    return nodes_v[best_i]

                for p in w["schedule"]["block1_vis_aud"]:
                    store(p[0], mods_e[p[0]][p[1]][p[2]], p[3], mods_e[p[3]][p[4]][p[5]])
                for p in w["schedule"]["block2_aud_txt"]:
                    store(p[0], mods_e[p[0]][p[1]][p[2]], p[3], mods_e[p[3]][p[4]][p[5]])

                m1, v1 = query(0, vp[0])
                x2_1s = (cos(v1, tp[0]) - cos(v1, tp[2])) if m1 == 2 else 0.0
                m2, v2 = query(m1, v1)
                x2_2s = (cos(v2, tp[0]) - cos(v2, tp[2])) if m2 == 2 else 0.0

                pre_m, pre_v = query(1, ap[0])
                pre_rev = cos(pre_v, tp[0]) - cos(pre_v, tp[1]) if pre_m == 2 else 0.0
                for p in w["schedule"]["rev_pairs"]:
                    store(p[0], mods_e[p[0]][p[1]][p[2]], p[3], mods_e[p[3]][p[4]][p[5]])
                post_m, post_v = query(1, ap[0])
                post_rev = cos(post_v, tp[1]) - cos(post_v, tp[0]) if post_m == 2 else 0.0
                um, uv = query(0, vp[1])
                u1v1 = cos(uv, ap[1]) - cos(uv, ap[0]) if um == 1 else 0.0
                per_root.append({
                    "root": w["root"], "xmodal_2hop_1step": x2_1s, "xmodal_2hop_settled": x2_2s,
                    "xmodal_paired_rev": 1.0 if (pre_rev > 0 and post_rev > 0) else 0.0,
                    "xmodal_u1v1_post": u1v1,
                })
        means = {k: round(float(np.mean([r[k] for r in per_root])), 4) for k in per_root[0] if k != "root"}
        print(json.dumps({"baseline": name, "mean": means}))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cache-dir", default=DEFAULT_CACHE_DIR)
    p.add_argument("--roots", default="19501,19502,19503,19504")
    p.add_argument("--out-json", required=True)
    p.add_argument("--out-yaml", default="")
    p.add_argument("--eval-baselines", action="store_true")
    args = p.parse_args()

    roots = [int(x.strip()) for x in args.roots.split(",") if x.strip()]
    if not os.path.exists(args.out_json):
        build_multimodal_world(roots, args.cache_dir, args.out_json, args.out_yaml)
    if args.eval_baselines:
        eval_baselines(args.out_json)


if __name__ == "__main__":
    main()
