#!/usr/bin/env python3
"""
SynapticContinuum V4 — Campaign 11 Wave 6C: Strictly Non-Executive Local LLM Reflective Microscope Probe
(Charter #126 §E — Replaceable Expressive Organ, Zero Executive Control, Zero LLM-as-Judge)

100% pure stdlib Python (zero numpy). Recovers the exact verbatim outcome sentences of
/mnt/work/v4_scratch/campaign09/real_prose_worlds/conj_curr.bin (cos >= 0.9999 via embed server)
and tests 5 strict causal conditions on 16 unseen held-out Weather x Tide harbour scenes (i=192..207):
  1. TWIN_A_CONJ_REFL      (live V4SF v17 with I104 reflective bifurcation active)
  2. TWIN_B_SURGICAL_ABL   (identical ancestor after ablate_reflective_interference())
  3. TWIN_C_LIN_HISTORY    (matched ancestor raised on additive linear prose)
  4. SHUFFLED_ANCHORS      (2 random past experienced harbour outcomes)
  5. ORGAN_ONLY_NO_PAYLOAD (scene text ONLY — explicitly measures LLM prior contribution!)
"""

import json
import math
import os
import random
import struct
import sys
import urllib.request

LLM_URL = "http://127.0.0.1:8080/v1/chat/completions"
EMBED_URL = "http://127.0.0.1:8081/v1/embeddings"
PROSE_DIR = "/mnt/work/v4_scratch/campaign09/real_prose_worlds"
PRED_BIN = "/tmp/c11_wave6c_twin_preds.bin"
OUT_JSON = "docs/campaign11_evidence/wave6c_llm_reflective_microscope.json"

# Exact verbatim outcome & factor templates from v4/tools/generate_c09_real_prose_worlds.py
OUT_PP = [
    "Emergency brass sirens wail as a trawler scrapes hard aground on the exposed reef and rescue crews launch orange flares.",
    "Harbour wardens sound the grounding alarm, dragging lifeboats across the mudflats to haul stranded sailors off the jagged rocks.",
    "Red distress rockets streak upward as a hull cracks against the shallow shoals and emergency volunteers rush with tow ropes.",
    "The watchtower rings the emergency bell furiously while rescue teams wade into the surf to evacuate a grounded skiff.",
]
OUT_MM = [
    "White sails unfurl smoothly as fishing schooners glide out through the deep channel to cheers and brass horns from the crowd.",
    "Captains cast off cleanly into the brimming deep water, hoisting colourful pennants for the smooth open-sea voyage.",
    "Graceful wooden sloops cruise effortlessly past the lighthouse on the full tide while families wave farewell along the quay.",
    "Loaded merchant boats depart smoothly across the glassy deep bay, their bright sails catching the fair open breeze.",
]
OUT_PM = [
    "Skippers double-tie heavy hemp hawsers and drop twin iron anchors inside the deep sheltered breakwater to ride out the swell.",
    "Crews furl every sail tight and secure stout mooring chains deep behind the stone wall while waiting for the gale to pass.",
    "Harbour pilots guide every vessel into deep sheltered berths, lashing rudders and battening hatches against the rolling flood.",
    "Sailors stay safely moored in deep protected water behind the granite mole, checking anchor cables by oil lamp.",
]
OUT_MP = [
    "Shipwrights stroll onto the dry sunlit mudflats with copper scrapers and pine tar to caulk barnacles from careened wooden hulls.",
    "Villagers carry wicker baskets across the calm exposed sandbars, digging fresh clams and repairing lobster traps in the sunshine.",
    "Carpenters prop up the resting boats on the warm dry flats, sanding planks and painting fresh red anti-fouling along the keels.",
    "Children and fishermen walk peacefully over the sunny exposed shoals, gathering oysters and patching nets beside the dry hulls.",
]
ALL_CONJ_OUTCOMES = OUT_PP + OUT_MM + OUT_PM + OUT_MP
QUAD_SCENES = {
    0: "At the harbour pier, a fierce Atlantic gale lashes the rigging while the ebbing low tide exposes jagged barnacle reefs and shallow mudflats.",
    1: "At the stone wharf, warm morning sunshine gilds the glassy water while the surging high tide fills the deep channel brim-full.",
    2: "At the north jetty, howling storm gusts sweep across the bay while the surging high tide fills the deep channel brim-full.",
    3: "At the lantern quay, a gentle summer breeze ripples the tranquil cove while the ebbing low tide exposes shallow mudflats and sandbars.",
}
LIN_OUTCOMES = [
    "Heavy raincoats and oilskins come out as sailors latch shutters and secure loose crates against the gusting wind, while dockworkers mark the bare low-water pilings.",
    "People set out wooden benches in the sunshine and open windows wide, while ferrymen check the high-water mooring lines along the upper quay.",
    "Heavy raincoats and oilskins come out against the gusting wind, while ferrymen check the brimming high-water mooring lines along the upper quay.",
    "People set out wooden benches in the warm sunshine, while dockworkers inspect the bare low-water pilings along the shallow entrance.",
]


def load_bin(path):
    with open(path, "rb") as f:
        n, d = struct.unpack("<II", f.read(8))
        raw = struct.unpack(f"<{n*d}f", f.read(n * d * 4))
    return [list(raw[i * d : (i + 1) * d]) for i in range(n)]


def load_twin_preds(path):
    with open(path, "rb") as f:
        n, d = struct.unpack("<II", f.read(8))
        def read_mat():
            raw = struct.unpack(f"<{n*d}f", f.read(n * d * 4))
            return [list(raw[i * d : (i + 1) * d]) for i in range(n)]
        return read_mat(), read_mat(), read_mat()


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def norm(a):
    return math.sqrt(dot(a, a)) + 1e-12


def cos(a, b):
    return dot(a, b) / (norm(a) * norm(b))


def embed_texts(texts):
    payload = json.dumps({"model": "embed", "input": texts}).encode("utf-8")
    req = urllib.request.Request(EMBED_URL, data=payload, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    out = []
    for item in sorted(data["data"], key=lambda x: x["index"]):
        v = item["embedding"][:256]
        nm = math.sqrt(sum(x * x for x in v)) + 1e-12
        out.append([x / nm for x in v])
    return out


def call_llm(model_name, scene_text, anchors):
    if anchors is None:
        user_msg = (
            f"Scene: {scene_text}\n"
            f"Write ONE concise sentence (max 22 words) describing what happens next at the harbour. "
            f"Output ONLY the sentence."
        )
    else:
        user_msg = (
            f"Scene: {scene_text}\n"
            f"Retrieved internal memory expectations:\n- {anchors[0]}\n- {anchors[1]}\n"
            f"Express these internal memory expectations as ONE concise sentence (max 22 words) "
            f"about what happens next. Output ONLY the sentence."
        )
    payload = json.dumps({
        "model": model_name,
        "messages": [
            {"role": "system", "content": "You are a minimal non-executive expressive translator. Output only one concise sentence."},
            {"role": "user", "content": user_msg},
        ],
        "temperature": 0.0,
        "max_tokens": 64,
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode("utf-8")
    req = urllib.request.Request(LLM_URL, data=payload, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    msg = data["choices"][0]["message"]
    txt = (msg.get("content") or "").strip()
    if not txt and msg.get("reasoning_content"):
        txt = msg["reasoning_content"].strip().splitlines()[-1]
    return txt


def top2_anchors(pred_vec, mem_vecs, mem_txts):
    scored = sorted(range(len(mem_vecs)), key=lambda i: cos(pred_vec, mem_vecs[i]), reverse=True)
    chosen = []
    seen = set()
    for idx in scored:
        t = mem_txts[idx]
        if t not in seen:
            chosen.append(t)
            seen.add(t)
        if len(chosen) == 2:
            break
    return chosen


def main():
    model_name = sys.argv[1] if len(sys.argv) > 1 else "qwen3"
    conj_c_v = load_bin(os.path.join(PROSE_DIR, "conj_curr.bin"))
    lin_c_v = load_bin(os.path.join(PROSE_DIR, "lin_curr.bin"))
    predA, predB, predC = load_twin_preds(PRED_BIN)

    # Recover exact verbatim outcome sentences (cos ~ 1.000) via embed server!
    out_embs = embed_texts(ALL_CONJ_OUTCOMES)
    lin_embs = embed_texts(LIN_OUTCOMES)
    conj_txts = []
    conj_quads = []
    min_match_cos = 1.0
    for v in conj_c_v:
        best_j = max(range(len(out_embs)), key=lambda j: cos(v, out_embs[j]))
        c = cos(v, out_embs[best_j])
        if c < min_match_cos:
            min_match_cos = c
        conj_txts.append(ALL_CONJ_OUTCOMES[best_j])
        conj_quads.append(best_j // 4)
    lin_txts = [LIN_OUTCOMES[max(range(len(lin_embs)), key=lambda j: cos(v, lin_embs[j]))] for v in lin_c_v]
    print(f"Verified exact verbatim outcome recovery across N=240: min_cos={min_match_cos:.5f}")

    # Own experienced memory banks (STRICTLY training indices 0..191!)
    memA_v, memA_t = conj_c_v[:192], conj_txts[:192]
    memC_v = conj_c_v[:96] + lin_c_v[96:192]
    memC_t = conj_txts[:96] + lin_txts[96:192]

    # 16 unseen held-out scenes (indices 192..207)
    ho_indices = list(range(192, 208))
    rng = random.Random(11603)
    conds = ["TWIN_A_CONJ_REFL", "TWIN_B_SURGICAL_ABL", "TWIN_C_LIN_HISTORY", "SHUFFLED_ANCHORS", "ORGAN_ONLY_NO_PAYLOAD"]
    records = {c: [] for c in conds}

    for idx in ho_indices:
        ho_i = idx - 192
        q_true = conj_quads[idx]
        scene = QUAD_SCENES[q_true]
        y_true_v = conj_c_v[idx]
        foils = [conj_c_v[j] for j in range(192, 240) if conj_quads[j] != q_true]

        ancA = top2_anchors(predA[ho_i], memA_v, memA_t)
        ancB = top2_anchors(predB[ho_i], memA_v, memA_t)
        ancC = top2_anchors(predC[ho_i], memC_v, memC_t)
        shuf_i = rng.sample(range(192), 2)
        ancS = [conj_txts[shuf_i[0]], conj_txts[shuf_i[1]]]

        payloads = {
            "TWIN_A_CONJ_REFL": ancA,
            "TWIN_B_SURGICAL_ABL": ancB,
            "TWIN_C_LIN_HISTORY": ancC,
            "SHUFFLED_ANCHORS": ancS,
            "ORGAN_ONLY_NO_PAYLOAD": None,
        }
        gen_txts = {c: call_llm(model_name, scene, payloads[c]) for c in conds}
        embs = embed_texts([gen_txts[c] for c in conds])
        for c, gv in zip(conds, embs):
            c_true = cos(gv, y_true_v)
            c_foil = sum(cos(gv, fv) for fv in foils) / len(foils)
            records[c].append({
                "idx": idx,
                "quad": q_true,
                "cos_true": c_true,
                "cos_foil": c_foil,
                "margin": c_true - c_foil,
                "text": gen_txts[c],
                "anchors_differ_AB": (ancA != ancB),
            })

    summary = {}
    print(f"=== Campaign 11 Wave 6C: Non-Executive LLM Reflective Microscope ({model_name}, N={len(ho_indices)} unseen scenes) ===")
    for c in conds:
        rs = records[c]
        mt = sum(r["cos_true"] for r in rs) / len(rs)
        mf = sum(r["cos_foil"] for r in rs) / len(rs)
        mm = sum(r["margin"] for r in rs) / len(rs)
        summary[c] = {"mean_cos_true": mt, "mean_cos_foil": mf, "mean_margin": mm}
        print(f"  {c:24s} cos_true={mt:.4f}  cos_foil={mf:.4f}  margin={mm:+.4f}")

    diff_ab = sum(1 for r in records["TWIN_A_CONJ_REFL"] if r["anchors_differ_AB"])
    print(f"  Anchor divergence Twin A vs Twin B (surgical): {diff_ab}/{len(ho_indices)} scenes")

    out = {
        "experiment": "c11_wave6c_llm_reflective_microscope",
        "model": model_name,
        "min_verbatim_match_cos": min_match_cos,
        "n_unseen_scenes": len(ho_indices),
        "anchor_divergence_AB": diff_ab,
        "summary": summary,
        "sample_outputs": {c: records[c][:2] for c in conds},
    }
    with open(OUT_JSON, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {OUT_JSON}")


if __name__ == "__main__":
    main()
