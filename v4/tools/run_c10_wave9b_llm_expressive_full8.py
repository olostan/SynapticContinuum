#!/usr/bin/env python3
"""
SynapticContinuum V4 — Campaign 10 Closeout Wave 9B: Full 8-Episode Reproduction of
History-Conditioned Local LLM Expressive Mapping (S3 Provenance Closeout)

Preserves historical wave9_llm_expressive_organ.json untouched and records a complete,
reproducible 8-episode run (4 Pet + 4 Harbor) with:
  - All 8 episodes (exact scene, exact anchors per arm, exact generated questions, per-arm scores)
  - Per-domain (pet, harbor) and aggregate summaries
  - Exact system/user prompt templates, decoding settings, seeds, and resolved llama.cpp model metadata
Scope: Exploratory history-conditioned expressive mapping (Python history-mean projections + anchor
retrieval + LLM translation), NOT a live native request/answer/assimilation loop.
"""

import json
import math
import os
import random
import struct
import subprocess
import sys
import urllib.request

RLEASE = os.path.expanduser("~/.local/bin/rlease")
LLM_BASE = "http://127.0.0.1:8080"
LLM_URL = f"{LLM_BASE}/v1/chat/completions"
EMBED_BASE = "http://127.0.0.1:8081"
EMBED_URL = f"{EMBED_BASE}/v1/embeddings"
IN_DIR = "/mnt/work/v4_scratch/campaign10/real_prose_inquiry"
OUT_JSON = "docs/campaign10_evidence/wave9b_llm_expressive_organ_full8.json"

SYSTEM_PROMPT = "You are a minimal expressive translator. Output only a single concise question with no explanation."
USER_TEMPLATE_NO_ANCHOR = (
    "Scene: {scene}\n"
    "Write ONE short clarifying question (max 15 words) about what might be missing. Output ONLY the question."
)
USER_TEMPLATE_ANCHOR = (
    "Scene: {scene}\n"
    "Internal memory focus:\n- {a0}\n- {a1}\n"
    "Translate this internal focus into ONE short clarifying question (max 15 words) about the scene. "
    "Output ONLY the question."
)

sys.path.insert(0, os.path.abspath("v4/tools"))
import generate_c10_real_prose_inquiry_world as gen


def load_bin(path):
    with open(path, "rb") as f:
        n, d = struct.unpack("<II", f.read(8))
        raw = struct.unpack(f"<{n*d}f", f.read(n * d * 4))
    return [list(raw[i * d:(i + 1) * d]) for i in range(n)]


def dot(a, b): return sum(x * y for x, y in zip(a, b))
def norm(a): return math.sqrt(dot(a, a)) + 1e-12
def unit(a):
    n = norm(a)
    return [x / n for x in a]
def sub(a, b): return [x - y for x, y in zip(a, b)]


def try_get_json(url):
    try:
        with urllib.request.urlopen(url, timeout=10) as r:
            return json.loads(r.read().decode("utf-8"))
    except Exception as e:
        return {"error": str(e)}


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
        user_msg = USER_TEMPLATE_NO_ANCHOR.format(scene=scene_text)
    else:
        user_msg = USER_TEMPLATE_ANCHOR.format(scene=scene_text, a0=anchors[0], a1=anchors[1])
    req_body = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
        "temperature": 0.0,
        "max_tokens": 48,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        LLM_URL, data=json.dumps(req_body).encode("utf-8"), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    msg = data["choices"][0]["message"]
    txt = (msg.get("content") or "").strip()
    if not txt and msg.get("reasoning_content"):
        txt = msg["reasoning_content"].strip().splitlines()[-1]
    return txt, data.get("model", model_name)


def main():
    rng = random.Random(20261228)
    a_prev_txt, _ = gen.build_history_a(rng, 240)
    b_prev_txt, _ = gen.build_history_b(rng, 240)
    episodes = gen.build_heldout_episodes(rng)

    a_prev_v = load_bin(os.path.join(IN_DIR, "hist_a_prev.bin"))
    a_curr_v = load_bin(os.path.join(IN_DIR, "hist_a_curr.bin"))
    b_prev_v = load_bin(os.path.join(IN_DIR, "hist_b_prev.bin"))
    b_curr_v = load_bin(os.path.join(IN_DIR, "hist_b_curr.bin"))
    ep_xobs = load_bin(os.path.join(IN_DIR, "ep_xobs.bin"))
    ep_v0 = load_bin(os.path.join(IN_DIR, "ep_view0.bin"))
    ep_v1 = load_bin(os.path.join(IN_DIR, "ep_view1.bin"))

    muA = unit([sum(a_prev_v[i][d] + a_curr_v[i][d] for i in range(240)) / 480.0 for d in range(256)])
    muB = unit([sum(b_prev_v[i][d] + b_curr_v[i][d] for i in range(240)) / 480.0 for d in range(256)])

    ep_indices = [0, 1, 2, 3, 16, 17, 18, 19]

    def top2_anchors(q_perp, mem_vecs, mem_txts):
        scored = sorted(range(len(mem_vecs)), key=lambda i: dot(q_perp, mem_vecs[i]), reverse=True)
        chosen, seen = [], set()
        for idx in scored:
            t = mem_txts[idx]
            if t not in seen:
                seen.add(t)
                chosen.append(t)
                if len(chosen) == 2:
                    break
        return chosen

    p = subprocess.run(
        [RLEASE, "acquire", "llm", "--use", "qwen4-vision", "--ttl", "5m", "--wait", "10m",
         "--owner", "c10_wave9b_closeout", "--pid", str(os.getpid())],
        capture_output=True, text=True,
    )
    if p.returncode != 0:
        raise RuntimeError(f"rlease acquire llm failed: {p.stderr}")
    tok = p.stdout.strip()
    print(f"[rlease] acquired llm:qwen4-vision, token={tok}", flush=True)

    try:
        llm_models = try_get_json(f"{LLM_BASE}/v1/models")
        llm_props = try_get_json(f"{LLM_BASE}/props")
        embed_models = try_get_json(f"{EMBED_BASE}/v1/models")
        model_id = llm_models["data"][0]["id"] if isinstance(llm_models.get("data"), list) and llm_models["data"] else "qwen4-vision"
        print(f"[llm] resolved model_id={model_id}", flush=True)

        shuf_rng = random.Random(9999)
        all_mem = a_prev_txt + b_prev_txt
        records = []
        arm_names = ["NATIVE_PAYLOAD", "DIVERGENT_HISTORY", "SHUFFLED_PAYLOAD", "ORGAN_ONLY"]
        agg = {k: {"cos_true": 0.0, "cos_opp": 0.0, "margin": 0.0} for k in arm_names}
        by_dom = {
            "pet": {k: {"cos_true": 0.0, "cos_opp": 0.0, "margin": 0.0, "n": 0} for k in arm_names},
            "harbor": {k: {"cos_true": 0.0, "cos_opp": 0.0, "margin": 0.0, "n": 0} for k in arm_names},
        }
        resolved_resp_model = model_id

        for e_idx in ep_indices:
            ep = episodes[e_idx]
            dom = ep["domain"]
            is_pet = (dom == "pet")
            xobs = ep_xobs[e_idx]
            v_true = ep_v0[e_idx] if is_pet else ep_v1[e_idx]
            v_opp = ep_v1[e_idx] if is_pet else ep_v0[e_idx]

            qA_perp = unit(sub(muA, [dot(muA, xobs) * x for x in xobs]))
            qB_perp = unit(sub(muB, [dot(muB, xobs) * x for x in xobs]))

            anc_nat = top2_anchors(qA_perp, a_prev_v, a_prev_txt) if is_pet else top2_anchors(qB_perp, b_prev_v, b_prev_txt)
            anc_div = top2_anchors(qB_perp, b_prev_v, b_prev_txt) if is_pet else top2_anchors(qA_perp, a_prev_v, a_prev_txt)
            anc_shf = [shuf_rng.choice(all_mem), shuf_rng.choice(all_mem)]
            anchors_map = {
                "NATIVE_PAYLOAD": anc_nat,
                "DIVERGENT_HISTORY": anc_div,
                "SHUFFLED_PAYLOAD": anc_shf,
                "ORGAN_ONLY": None,
            }

            qs = {}
            for k in arm_names:
                q_txt, r_mod = call_llm(model_id, ep["x_obs"], anchors_map[k])
                qs[k] = q_txt
                resolved_resp_model = r_mod

            embs = embed_texts([qs[k] for k in arm_names])
            rec = {
                "ep_idx": e_idx,
                "domain": dom,
                "scene": ep["x_obs"],
                "anchors": anchors_map,
                "questions": qs,
                "scores": {},
            }
            for i, k in enumerate(arm_names):
                ct = dot(embs[i], v_true)
                co = dot(embs[i], v_opp)
                mg = ct - co
                rec["scores"][k] = {"cos_true": round(ct, 5), "cos_opp": round(co, 5), "margin": round(mg, 5)}
                agg[k]["cos_true"] += ct / len(ep_indices)
                agg[k]["cos_opp"] += co / len(ep_indices)
                agg[k]["margin"] += mg / len(ep_indices)
                by_dom[dom][k]["cos_true"] += ct
                by_dom[dom][k]["cos_opp"] += co
                by_dom[dom][k]["margin"] += mg
                by_dom[dom][k]["n"] += 1
            records.append(rec)
            print(
                f"  ep={e_idx:2d} ({dom:6s}) | NAT={rec['scores']['NATIVE_PAYLOAD']['margin']:+.4f} "
                f"| ORG={rec['scores']['ORGAN_ONLY']['margin']:+.4f} "
                f"| DIV={rec['scores']['DIVERGENT_HISTORY']['margin']:+.4f}",
                flush=True,
            )

        per_domain_summary = {}
        for dom in ("pet", "harbor"):
            per_domain_summary[dom] = {}
            for k in arm_names:
                n = max(1, by_dom[dom][k]["n"])
                per_domain_summary[dom][k] = {
                    "n": n,
                    "cos_true": round(by_dom[dom][k]["cos_true"] / n, 5),
                    "cos_opp": round(by_dom[dom][k]["cos_opp"] / n, 5),
                    "margin": round(by_dom[dom][k]["margin"] / n, 5),
                }

        out_obj = {
            "experiment": "c10_wave9b_llm_expressive_organ_full8_reproduction",
            "scope_note": (
                "Exploratory history-conditioned expressive mapping (Python history-mean projection + "
                "anchor retrieval + local LLM question translation); NOT a live native request/answer/assimilation loop. "
                "Full 8-episode closeout reproduction preserving historical wave9_llm_expressive_organ.json untouched."
            ),
            "provenance": {
                "corpus_manifest": "docs/campaign10_evidence/real_prose_inquiry_manifest.json",
                "data_seed": 20261228,
                "shuffle_seed": 9999,
                "episode_indices": ep_indices,
                "rlease_profile": "llm:qwen4-vision",
                "requested_model_id": model_id,
                "response_model_id": resolved_resp_model,
                "llm_v1_models": llm_models,
                "llm_props": llm_props,
                "embed_v1_models": embed_models,
                "decoding_settings": {"temperature": 0.0, "max_tokens": 48, "enable_thinking": False},
                "prompts": {
                    "system": SYSTEM_PROMPT,
                    "user_with_anchors": USER_TEMPLATE_ANCHOR,
                    "user_organ_only": USER_TEMPLATE_NO_ANCHOR,
                },
            },
            "n_episodes": len(ep_indices),
            "summary_aggregate": {k: {m: round(v, 5) for m, v in agg[k].items()} for k in arm_names},
            "summary_by_domain": per_domain_summary,
            "episodes": records,
        }
        os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
        with open(OUT_JSON, "w") as f:
            json.dump(out_obj, f, indent=2)
        print(f"\nSaved {OUT_JSON} (all {len(records)} episodes + full provenance)", flush=True)
        for dom in ("pet", "harbor"):
            print(f"  [{dom}] NAT={per_domain_summary[dom]['NATIVE_PAYLOAD']['margin']:+.4f} "
                  f"ORG={per_domain_summary[dom]['ORGAN_ONLY']['margin']:+.4f} "
                  f"SHF={per_domain_summary[dom]['SHUFFLED_PAYLOAD']['margin']:+.4f} "
                  f"DIV={per_domain_summary[dom]['DIVERGENT_HISTORY']['margin']:+.4f}")
        print(f"  [AGG] NAT={out_obj['summary_aggregate']['NATIVE_PAYLOAD']['margin']:+.4f} "
              f"ORG={out_obj['summary_aggregate']['ORGAN_ONLY']['margin']:+.4f} "
              f"SHF={out_obj['summary_aggregate']['SHUFFLED_PAYLOAD']['margin']:+.4f} "
              f"DIV={out_obj['summary_aggregate']['DIVERGENT_HISTORY']['margin']:+.4f}")
    finally:
        subprocess.run([RLEASE, "release", "llm", "--token", tok], capture_output=True, text=True)
        print("[rlease] released llm", flush=True)


if __name__ == "__main__":
    main()
