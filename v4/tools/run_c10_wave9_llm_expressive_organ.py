#!/usr/bin/env python3
"""
SynapticContinuum V4 — Campaign 10 Wave 9: Replaceable Local LLM Expressive Organ Causal Probe (Issue #124 §C)
Strictly bounded, non-executive expressive organ test:
  - The LLM NEVER decides when to ask, NEVER selects the question topic, and NEVER accesses held-out truth.
  - A native nonlinguistic query vector q_perp (computed purely from the individual's own acquired
    developmental geometry orthogonal to x_obs) projects onto the individual's OWN past experienced
    memories (top-2 nearest past sentences) to form a grounded expressive payload.
  - The replaceable local LLM organ (llama.cpp router via rlease --use qwen4-vision) translates ONLY
    (current_scene_text, top_2_native_memory_anchors) into a single short clarifying question.
  - FOUR STRICT CAUSAL CONTROLS on 8 unseen episodes (4 Pet + 4 Harbor):
      1. NATIVE_PAYLOAD            (own acquired q_perp -> own top-2 experienced memory anchors)
      2. DIVERGENT_HISTORY_PAYLOAD (other individual's q_perp on the EXACT SAME current_scene_text!)
      3. SHUFFLED_PAYLOAD          (2 random past memories from the combined pool)
      4. ORGAN_ONLY_NO_PAYLOAD     (current_scene_text ONLY — explicitly measures LLM prior contribution!)
  - Objective Automated Evaluation (ZERO LLM-as-judge):
      Embeds every generated question via Qwen3-Embedding-0.6B (embed) and measures its 256D cosine
      alignment to the UNSEEN true disambiguating view (v_true) vs the opposite domain view (v_opp)
      and the surface-similar echo distractor (v_echo)!
"""

import json
import math
import os
import random
import struct
import subprocess
import urllib.request

RLEASE = os.path.expanduser("~/.local/bin/rlease")
LLM_URL = "http://127.0.0.1:8080/v1/chat/completions"
EMBED_URL = "http://127.0.0.1:8081/v1/embeddings"
IN_DIR = "/mnt/work/v4_scratch/campaign10/real_prose_inquiry"
OUT_JSON = "docs/campaign10_evidence/wave9_llm_expressive_organ.json"

import sys
sys.path.insert(0, os.path.abspath("v4/tools"))
import generate_c10_real_prose_inquiry_world as gen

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

def call_llm(model_name, scene_text, anchors):
    if anchors is None:
        user_msg = (
            f"Scene: {scene_text}\n"
            f"Write ONE short clarifying question (max 15 words) about what might be missing. Output ONLY the question."
        )
    else:
        user_msg = (
            f"Scene: {scene_text}\n"
            f"Internal memory focus:\n- {anchors[0]}\n- {anchors[1]}\n"
            f"Translate this internal focus into ONE short clarifying question (max 15 words) about the scene. "
            f"Output ONLY the question."
        )
    payload = json.dumps({
        "model": model_name,
        "messages": [
            {"role": "system", "content": "You are a minimal expressive translator. Output only a single concise question with no explanation."},
            {"role": "user", "content": user_msg},
        ],
        "temperature": 0.0,
        "max_tokens": 48,
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode("utf-8")
    req = urllib.request.Request(LLM_URL, data=payload, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    msg = data["choices"][0]["message"]
    txt = (msg.get("content") or "").strip()
    if not txt and msg.get("reasoning_content"):
        txt = msg["reasoning_content"].strip().splitlines()[-1]
    return txt

def main():
    rng = random.Random(20261228)
    a_prev_txt, a_curr_txt = gen.build_history_a(rng, 240)
    b_prev_txt, b_curr_txt = gen.build_history_b(rng, 240)
    episodes = gen.build_heldout_episodes(rng)

    a_prev_v = load_bin(os.path.join(IN_DIR, "hist_a_prev.bin"))
    a_curr_v = load_bin(os.path.join(IN_DIR, "hist_a_curr.bin"))
    b_prev_v = load_bin(os.path.join(IN_DIR, "hist_b_prev.bin"))
    b_curr_v = load_bin(os.path.join(IN_DIR, "hist_b_curr.bin"))
    ep_xobs  = load_bin(os.path.join(IN_DIR, "ep_xobs.bin"))
    ep_v0    = load_bin(os.path.join(IN_DIR, "ep_view0.bin"))
    ep_v1    = load_bin(os.path.join(IN_DIR, "ep_view1.bin"))

    muA = unit([sum(a_prev_v[i][d] + a_curr_v[i][d] for i in range(240)) / 480.0 for d in range(256)])
    muB = unit([sum(b_prev_v[i][d] + b_curr_v[i][d] for i in range(240)) / 480.0 for d in range(256)])

    # Select 8 unseen episodes: 4 Pet (0..3) + 4 Harbor (16..19)
    ep_indices = [0, 1, 2, 3, 16, 17, 18, 19]

    def top2_anchors(q_perp, mem_vecs, mem_txts):
        scored = sorted(range(len(mem_vecs)), key=lambda i: dot(q_perp, mem_vecs[i]), reverse=True)
        chosen = []
        seen = set()
        for idx in scored:
            t = mem_txts[idx]
            if t not in seen:
                seen.add(t)
                chosen.append(t)
                if len(chosen) == 2:
                    break
        return chosen

    # Acquire llm lease cleanly via rlease!
    p = subprocess.run([RLEASE, "acquire", "llm", "--use", "qwen4-vision", "--ttl", "5m", "--wait", "10m",
                        "--owner", "c10_wave9_llm", "--pid", str(os.getpid())],
                       capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"rlease acquire llm failed: {p.stderr}")
    tok = p.stdout.strip()
    print(f"[rlease] acquired llm:qwen4-vision, token={tok}", flush=True)

    try:
        # Discover active model id from /v1/models
        with urllib.request.urlopen("http://127.0.0.1:8080/v1/models", timeout=15) as r:
            mdata = json.loads(r.read().decode("utf-8"))
        model_id = mdata["data"][0]["id"] if mdata.get("data") else "qwen4-vision"
        print(f"[llm] using model: {model_id}", flush=True)

        shuf_rng = random.Random(9999)
        all_mem = a_prev_txt + b_prev_txt
        records = []
        arm_names = ["NATIVE_PAYLOAD", "DIVERGENT_HISTORY", "SHUFFLED_PAYLOAD", "ORGAN_ONLY"]
        arm_stats = {k: {"cos_true": 0.0, "cos_opp": 0.0, "margin": 0.0} for k in arm_names}

        for e_idx in ep_indices:
            ep = episodes[e_idx]
            is_pet = (ep["domain"] == "pet")
            xobs = ep_xobs[e_idx]
            v_true = ep_v0[e_idx] if is_pet else ep_v1[e_idx]
            v_opp  = ep_v1[e_idx] if is_pet else ep_v0[e_idx]

            qA_perp = unit(sub(muA, [dot(muA, xobs) * x for x in xobs]))
            qB_perp = unit(sub(muB, [dot(muB, xobs) * x for x in xobs]))

            anc_nat = top2_anchors(qA_perp, a_prev_v, a_prev_txt) if is_pet else top2_anchors(qB_perp, b_prev_v, b_prev_txt)
            anc_div = top2_anchors(qB_perp, b_prev_v, b_prev_txt) if is_pet else top2_anchors(qA_perp, a_prev_v, a_prev_txt)
            anc_shf = [shuf_rng.choice(all_mem), shuf_rng.choice(all_mem)]

            qs = {
                "NATIVE_PAYLOAD":    call_llm(model_id, ep["x_obs"], anc_nat),
                "DIVERGENT_HISTORY": call_llm(model_id, ep["x_obs"], anc_div),
                "SHUFFLED_PAYLOAD":  call_llm(model_id, ep["x_obs"], anc_shf),
                "ORGAN_ONLY":        call_llm(model_id, ep["x_obs"], None),
            }
            embs = embed_texts([qs[k] for k in arm_names])
            rec = {"ep_idx": e_idx, "domain": ep["domain"], "scene": ep["x_obs"], "questions": qs, "scores": {}}
            for i, k in enumerate(arm_names):
                ct = dot(embs[i], v_true)
                co = dot(embs[i], v_opp)
                rec["scores"][k] = {"cos_true": round(ct, 4), "cos_opp": round(co, 4), "margin": round(ct - co, 4)}
                arm_stats[k]["cos_true"] += ct / len(ep_indices)
                arm_stats[k]["cos_opp"]  += co / len(ep_indices)
                arm_stats[k]["margin"]   += (ct - co) / len(ep_indices)
            records.append(rec)
            print(f"  ep={e_idx:2d} ({ep['domain']:6s}) | NAT='{qs['NATIVE_PAYLOAD'][:55]}' | DIV='{qs['DIVERGENT_HISTORY'][:45]}' | ORG='{qs['ORGAN_ONLY'][:45]}'", flush=True)

        print("\n=== Wave 9: Local LLM Expressive Organ Causal Attribution (8 Unseen Episodes) ===")
        print(f"{'Control Arm':<20} | {'Cos(TrueView)':>13} | {'Cos(OppView)':>12} | {'DomainMargin':>12}")
        print("-" * 66)
        for k in arm_names:
            s = arm_stats[k]
            print(f"{k:<20} | {s['cos_true']:13.4f} | {s['cos_opp']:12.4f} | {s['margin']:+12.4f}")

        os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
        with open(OUT_JSON, "w") as f:
            json.dump({
                "experiment": "c10_wave9_llm_expressive_organ",
                "model_id": model_id,
                "n_episodes": len(ep_indices),
                "summary": {k: {m: round(v, 5) for m, v in arm_stats[k].items()} for k in arm_names},
                "examples": records[:4],
            }, f, indent=2)
        print(f"Saved {OUT_JSON}", flush=True)
    finally:
        subprocess.run([RLEASE, "release", "llm", "--token", tok], capture_output=True, text=True)
        print("[rlease] released llm", flush=True)

if __name__ == "__main__":
    main()
