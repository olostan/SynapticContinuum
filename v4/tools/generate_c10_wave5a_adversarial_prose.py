#!/usr/bin/env python3
"""
SynapticContinuum V4 — Campaign 10 Wave 5A: Adversarial Surface-Similar Distractor Real-Prose Inquiry Test
Generates 32 surface-similar echo distractors (high raw 256D cosine to x_obs, ZERO disambiguating info!)
via the local llama.cpp Qwen3-Embedding-0.6B server, then tests whether:
  - RAW_OBS_QUERY gets trapped by the surface-similar echo distractor, while
  - NATIVE_GEOM_INQUIRY (querying the orthogonal missing functional axis v_dom_perp)
    escapes the echo distractor and retrieves the genuinely disambiguating view!
"""

import json
import math
import os
import struct
import urllib.request

EMBED_URL = "http://127.0.0.1:8081/v1/embeddings"
IN_DIR = "/mnt/work/v4_scratch/campaign10/real_prose_inquiry"
OUT_JSON = "docs/campaign10_evidence/wave5a_adversarial_prose_inquiry.json"

def embed_texts(texts):
    payload = json.dumps({"model": "embed", "input": texts}).encode("utf-8")
    req = urllib.request.Request(EMBED_URL, data=payload, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    out = []
    for item in data["data"]:
        v = item["embedding"][:256]
        nm = math.sqrt(sum(x * x for x in v)) + 1e-12
        out.append([x / nm for x in v])
    return out

def load_bin(path):
    with open(path, "rb") as f:
        n, d = struct.unpack("<II", f.read(8))
        raw = struct.unpack(f"<{n*d}f", f.read(n * d * 4))
    return [list(raw[i*d:(i+1)*d]) for i in range(n)]

def dot(a, b): return sum(x * y for x, y in zip(a, b))
def norm(a): return math.sqrt(dot(a, a)) + 1e-12
def unit(a):
    n = norm(a)
    return [x / n for x in a]
def sub(a, b): return [x - y for x, y in zip(a, b)]
def add(a, b, wa=1.0, wb=1.0): return [wa * x + wb * y for x, y in zip(a, b)]

def main():
    # Build 32 surface-similar echo distractors matching the exact phrasing of x_obs in Wave 2A
    # (high raw cosine to x_obs, ZERO disambiguating information about which cat or which boat!)
    pet_places = ["front den", "glass sunroom", "cottage entryway", "hearthside lounge"]
    pet_dogs = ["lively setter", "boisterous sheepdog", "curious retriever", "yapping dachshund"]
    harbor_places = ["west quay", "granite seawall", "outer anchorage", "old ferry slip"]
    harbor_wx = ["blanketing harbor fog", "pearly coastal mist", "thickening sea haze", "chilly twilight fog"]

    echo_texts = []
    for i in range(16):
        pl = pet_places[i % 4]
        dg = pet_dogs[(i // 4) % 4]
        echo_texts.append(
            f"In the {pl}, the visitor patted the {dg} near the front door while a framed painting of a village square hung on the wall."
        )
    for i in range(16):
        pl = harbor_places[i % 4]
        wx = harbor_wx[(i // 4) % 4]
        echo_texts.append(
            f"Along the {pl}, {wx} drifted past the stone bollards while a rusty metal sign creaked gently in the breeze."
        )

    v_echo = embed_texts(echo_texts)
    a_prev = load_bin(os.path.join(IN_DIR, "hist_a_prev.bin"))
    a_curr = load_bin(os.path.join(IN_DIR, "hist_a_curr.bin"))
    b_prev = load_bin(os.path.join(IN_DIR, "hist_b_prev.bin"))
    b_curr = load_bin(os.path.join(IN_DIR, "hist_b_curr.bin"))
    ep_xobs  = load_bin(os.path.join(IN_DIR, "ep_xobs.bin"))
    ep_ytrue = load_bin(os.path.join(IN_DIR, "ep_ytrue.bin"))
    ep_yfoil = load_bin(os.path.join(IN_DIR, "ep_yfoil.bin"))
    ep_v0    = load_bin(os.path.join(IN_DIR, "ep_view0.bin"))
    ep_v1    = load_bin(os.path.join(IN_DIR, "ep_view1.bin"))
    ep_v3    = load_bin(os.path.join(IN_DIR, "ep_view3.bin"))
    ep_v4    = load_bin(os.path.join(IN_DIR, "ep_view4.bin"))

    # Extract each individual's acquired top-2 functional domain axes (v_dom, u_eff) purely from its own training stream
    def fit_indiv(prevs, currs):
        N = len(prevs)
        mu = [sum(prevs[i][d] + currs[i][d] for i in range(N)) / (2.0 * N) for d in range(256)]
        dmu = [sum(currs[i][d] - prevs[i][d] for i in range(N)) / N for d in range(256)]
        Xc = [sub(prevs[i], mu) for i in range(N)]
        Dc = [sub(sub(currs[i], prevs[i]), dmu) for i in range(N)]
        ops = []
        Dc_w = [list(r) for r in Dc]
        for k in range(3):
            v = unit([math.sin((d * 7 + k * 13 + 1) * 0.37) for d in range(256)])
            u = [0.0] * 256
            sig = 0.0
            for _ in range(20):
                u = [0.0] * 256
                for i in range(N):
                    p = dot(Xc[i], v) / N
                    for d in range(256): u[d] += p * Dc_w[i][d]
                sig = norm(u)
                u = unit(u)
                v = [0.0] * 256
                for i in range(N):
                    p = dot(Dc_w[i], u) / N
                    for d in range(256): v[d] += p * Xc[i][d]
                v = unit(v)
            ops.append((v, u, sig))
            for i in range(N):
                p = dot(Xc[i], v)
                for d in range(256): Dc_w[i][d] -= sig * p * u[d]
        return mu, ops

    muA, opsA = fit_indiv(a_prev, a_curr)
    muB, opsB = fit_indiv(b_prev, b_curr)

    # Evaluate 32 unseen episodes where View 2 is the ADVERSARIAL SURFACE-SIMILAR ECHO DISTRACTOR!
    # Views: [0: true_pet, 1: true_harbor, 2: SURFACE_ECHO_DISTRACTOR, 3: mundane, 4: noisy_tv]
    # STRICTLY MATCHED RETRIEVAL ABLATIONS (Reviewer Blocker #5 fix):
    #   - Unmodified server (pick_raw): RAW_OBS_QUERY, NAIVE_MU_PLUS_XOBS, Q_ORTHO_RAW, MU_PERP_RAW, V0_PERP_RAW
    #   - Novelty-residual server (pick_ortho): MU_PERP_ORTHO, V0_PERP_ORTHO, Q_ORTHO_ORTHO
    #   - Yoked passive random baseline
    stats = {
        "RAW_OBS_PICK_RAW":       {"hits": 0, "echo_traps": 0, "margin": 0.0},
        "NAIVE_MU_XOBS_PICK_RAW": {"hits": 0, "echo_traps": 0, "margin": 0.0},
        "MU_PERP_PICK_RAW":       {"hits": 0, "echo_traps": 0, "margin": 0.0},
        "V0_PERP_PICK_RAW":       {"hits": 0, "echo_traps": 0, "margin": 0.0},
        "Q_ORTHO_PICK_RAW":       {"hits": 0, "echo_traps": 0, "margin": 0.0},
        "MU_PERP_PICK_ORTHO":     {"hits": 0, "echo_traps": 0, "margin": 0.0},
        "V0_PERP_PICK_ORTHO":     {"hits": 0, "echo_traps": 0, "margin": 0.0},
        "Q_ORTHO_PICK_ORTHO":     {"hits": 0, "echo_traps": 0, "margin": 0.0},
        "YOKED_PASSIVE_RAND":     {"hits": 0, "echo_traps": 0, "margin": 0.0},
    }

    import random
    rng = random.Random(20261228)

    for e in range(32):
        is_pet = (e < 16)
        mu, ops = (muA, opsA) if is_pet else (muB, opsB)
        true_v = 0 if is_pet else 1
        xobs = ep_xobs[e]
        views = [ep_v0[e], ep_v1[e], v_echo[e], ep_v3[e], ep_v4[e]]

        q_raw = xobs
        q_naive = unit(add(mu, xobs, 0.50, 0.50))
        mu_perp = unit(sub(mu, [dot(mu, xobs) * x for x in xobs]))
        v0_perp = unit(sub(ops[0][0], [dot(ops[0][0], xobs) * x for x in xobs]))
        q_ortho = unit(add(mu_perp, v0_perp, 0.85, 0.15))

        def pick_raw(q):
            return max(range(5), key=lambda k: dot(q, views[k]))

        def pick_ortho(q_perp):
            best_k, best_s = 0, -1e9
            for k in range(5):
                vk_perp = sub(views[k], [dot(views[k], xobs) * x for x in xobs])
                s = dot(q_perp, unit(vk_perp))
                if s > best_s:
                    best_s = s
                    best_k = k
            return best_k

        def eval_choice(v_idx):
            z_comb = unit(add(xobs, views[v_idx], 0.35, 0.65))
            xc = sub(z_comb, mu)
            delta = [0.0] * 256
            for (v, u, sig) in ops:
                p = dot(v, xc) * min(1.2, 2.5 * sig)
                for d in range(256): delta[d] += p * u[d]
            pred = unit(add(z_comb, delta, 1.0, 1.0))
            return dot(pred, ep_ytrue[e]) - dot(pred, ep_yfoil[e])

        choices = {
            "RAW_OBS_PICK_RAW":       pick_raw(q_raw),
            "NAIVE_MU_XOBS_PICK_RAW": pick_raw(q_naive),
            "MU_PERP_PICK_RAW":       pick_raw(mu_perp),
            "V0_PERP_PICK_RAW":       pick_raw(v0_perp),
            "Q_ORTHO_PICK_RAW":       pick_raw(q_ortho),
            "MU_PERP_PICK_ORTHO":     pick_ortho(mu_perp),
            "V0_PERP_PICK_ORTHO":     pick_ortho(v0_perp),
            "Q_ORTHO_PICK_ORTHO":     pick_ortho(q_ortho),
            "YOKED_PASSIVE_RAND":     rng.randrange(5),
        }
        for name, v_idx in choices.items():
            if v_idx == true_v: stats[name]["hits"] += 1
            if v_idx == 2:      stats[name]["echo_traps"] += 1
            stats[name]["margin"] += eval_choice(v_idx) / 32.0

    print("=== Wave 5A: Adversarial Surface-Similar Echo Distractor Real-Prose Test (32 Unseen Episodes) ===")
    print(f"{'Arm':<24} | {'TrueHit%':>8} | {'EchoTrap%':>9} | {'OutcomeMargin':>13}")
    print("-" * 64)
    for name, s in stats.items():
        print(f"{name:<24} | {100.0*s['hits']/32.0:7.1f}% | {100.0*s['echo_traps']/32.0:8.1f}% | {s['margin']:+13.4f}")

    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump({
            "experiment": "c10_wave5a_adversarial_echo_distractor",
            "n_episodes": 32,
            "arms": {
                k: {
                    "hit_rate": v["hits"] / 32.0,
                    "echo_trap_rate": v["echo_traps"] / 32.0,
                    "outcome_margin": round(v["margin"], 5),
                } for k, v in stats.items()
            }
        }, f, indent=2)

if __name__ == "__main__":
    main()
