#!/usr/bin/env python3
"""
SynapticContinuum V4 — Campaign 09 Deterministic Real-Prose World Generator (Waves 10, 11A, 15, 16)

Reproduces the three controlled natural-English prose worlds (N=240 transitions each, 0 duplicate inputs):
  - conj_{prev,curr}.bin: Weather (Storm/Calm) x Tide (Low/High) conjunctive harbour dynamics
  - lin_{prev,curr}.bin:  Exact same inputs, strictly additive/linear A-only + B-only consequences
  - shuf_{prev,curr}.bin: Exact same inputs and conjunctive marginal outcomes, randomly permuted (seed=99)

Preprocessing:
  - Embedded via local llama.cpp OpenAI-compatible `/v1/embeddings` endpoint
    (upstream model: Qwen3-Embedding-0.6B-Q8_0.gguf, --ctx-size 8192, --n-gpu-layers 0)
  - Truncated to first 256 float32 dimensions and L2-normalized per item (matching V4 256D interface)
  - Stored as little-endian binary: <uint32 N=240><uint32 D=256><float32[N*256]>

Usage:
  python3 v4/tools/generate_c09_real_prose_worlds.py \
      --embed-url http://127.0.0.1:8081/v1/embeddings \
      --model embed \
      --out-dir /mnt/work/v4_scratch/campaign09/real_prose_worlds
"""
import argparse
import hashlib
import json
import os
import struct
import urllib.request
import numpy as np


def embed_texts(texts, embed_url, model_name, batch_size=32):
    all_vecs = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        req = urllib.request.Request(
            embed_url,
            data=json.dumps({"model": model_name, "input": batch}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        items = sorted(data["data"], key=lambda x: x["index"])
        for it in items:
            v = np.array(it["embedding"], dtype=np.float32)
            v256 = v[:256].copy() if len(v) >= 256 else np.pad(v, (0, 256 - len(v)))
            v256 /= (np.linalg.norm(v256) + 1e-12)
            all_vecs.append(v256)
    return np.array(all_vecs, dtype=np.float32)


def build_prose_worlds(seed=2026):
    rng = np.random.default_rng(seed)
    names = ["Hannah", "Owen", "Milo", "Clara", "Caleb", "Nora", "Jasper", "Tomas", "Elena", "Sam", "Vera", "Bram"]
    places = ["harbour pier", "stone wharf", "north jetty", "lantern quay", "old boathouse", "cedar dock", "cliff landing", "salt inlet"]
    times = ["At dawn", "Before noon", "By dusk", "Near midnight", "After breakfast", "In the pale afternoon", "At first light", "Under a grey sky"]

    w_storm = [
        "a fierce Atlantic gale lashes the rigging and black thunderclouds crowd the horizon",
        "freezing rain hammers the timber decks while violent squalls howl through the masts",
        "lightning splits the storm-dark sky and heavy breakers crash over the seawall",
        "howling gusts tear at the canvas tarps as a violent tempest sweeps across the bay",
        "churning storm swells slam the pilings under a roaring wall of wind and spray",
        "a relentless squall drives sheets of rain sideways across the darkened harbour",
    ]
    w_calm = [
        "warm morning sunshine gilds the glassy water under a cloudless blue sky",
        "a gentle summer breeze ripples the tranquil cove while gulls drift lazily overhead",
        "the air stays mild and still as golden sunlight warms the quiet harbour basin",
        "clear skies stretch peacefully above the calm mirror-flat bay with barely a ripple",
        "soft afternoon light shimmers across the serene water under a calm dry breeze",
        "the weather holds bright and tranquil with warm sunshine and motionless flags",
    ]
    t_low = [
        "the ebbing low tide exposes jagged barnacle reefs and shallow mudflats",
        "receding shallow water reveals sharp granite shoals and narrow exposed sandbars",
        "at dead low tide the channel drops dangerously shallow above submerged rocks",
        "the falling tide drains the cove down to mossy boulders and thin winding rivulets",
        "exposed tidal flats and razor-sharp reef ledges emerge along the shallow entrance",
        "low-water marks sit bare on the pilings while shallow sandbanks block the mouth",
    ]
    t_high = [
        "the surging high tide fills the deep channel brim-full against the upper seawall",
        "deep floodwater submerges every reef and opens a wide navigable passage to the sea",
        "at full spring high tide the basin runs deep, broad, and clear of all shoals",
        "rising deep water lifts the floating moorings high above the hidden seabed",
        "the flooded deep channel gleams wide and unobstructed right up to the stone steps",
        "brimming high water covers the outer bars with plenty of depth beneath every keel",
    ]
    out_pp = [
        "Emergency brass sirens wail as a trawler scrapes hard aground on the exposed reef and rescue crews launch orange flares.",
        "Harbour wardens sound the grounding alarm, dragging lifeboats across the mudflats to haul stranded sailors off the jagged rocks.",
        "Red distress rockets streak upward as a hull cracks against the shallow shoals and emergency volunteers rush with tow ropes.",
        "The watchtower rings the emergency bell furiously while rescue teams wade into the surf to evacuate a grounded skiff.",
    ]
    out_mm = [
        "White sails unfurl smoothly as fishing schooners glide out through the deep channel to cheers and brass horns from the crowd.",
        "Captains cast off cleanly into the brimming deep water, hoisting colourful pennants for the smooth open-sea voyage.",
        "Graceful wooden sloops cruise effortlessly past the lighthouse on the full tide while families wave farewell along the quay.",
        "Loaded merchant boats depart smoothly across the glassy deep bay, their bright sails catching the fair open breeze.",
    ]
    out_pm = [
        "Skippers double-tie heavy hemp hawsers and drop twin iron anchors inside the deep sheltered breakwater to ride out the swell.",
        "Crews furl every sail tight and secure stout mooring chains deep behind the stone wall while waiting for the gale to pass.",
        "Harbour pilots guide every vessel into deep sheltered berths, lashing rudders and battening hatches against the rolling flood.",
        "Sailors stay safely moored in deep protected water behind the granite mole, checking anchor cables by oil lamp.",
    ]
    out_mp = [
        "Shipwrights stroll onto the dry sunlit mudflats with copper scrapers and pine tar to caulk barnacles from careened wooden hulls.",
        "Villagers carry wicker baskets across the calm exposed sandbars, digging fresh clams and repairing lobster traps in the sunshine.",
        "Carpenters prop up the resting boats on the warm dry flats, sanding planks and painting fresh red anti-fouling along the keels.",
        "Children and fishermen walk peacefully over the sunny exposed shoals, gathering oysters and patching nets beside the dry hulls.",
    ]
    lin_a_pos = [
        "Heavy raincoats and oilskins come out as sailors latch shutters and secure loose crates against the gusting wind.",
        "Water streams from the eaves while dockhands tie down canvas covers and light storm lanterns in the wind.",
    ]
    lin_a_neg = [
        "People set out wooden benches in the sunshine, airing damp blankets and sharing fresh bread along the warm wall.",
        "Gulls preen on sunlit bollards while townsfolk open windows wide to enjoy the warm clear air.",
    ]
    lin_b_pos = [
        "Tide gauges show the low mark while herons stalk shallow pools along the exposed stone steps.",
        "Shallow ripples reveal wet kelp beds and mossy pilings along the edge of the drained cove.",
    ]
    lin_b_neg = [
        "Deep water laps near the top granite blocks as floating docks rise high beside the upper stairs.",
        "The full basin lifts every mooring buoy high above the submerged seabed along the quay.",
    ]

    N = 240
    conj_p, conj_c, lin_c = [], [], []
    for i in range(N):
        a = 1 if (i % 2 == 0) else -1
        b = 1 if ((i // 2) % 2 == 0) else -1
        nm = names[rng.integers(len(names))]
        pl = places[rng.integers(len(places))]
        tm = times[rng.integers(len(times))]
        wa = w_storm[rng.integers(len(w_storm))] if a > 0 else w_calm[rng.integers(len(w_calm))]
        tb = t_low[rng.integers(len(t_low))] if b > 0 else t_high[rng.integers(len(t_high))]
        if rng.random() < 0.5:
            prev_s = f"{tm} at the {pl}, {nm} watches as {wa}, while {tb}."
        else:
            prev_s = f"{tm} near the {pl}, {nm} notes that {tb}, even as {wa}."
        if a > 0 and b > 0:
            curr_c = out_pp[rng.integers(len(out_pp))]
        elif a < 0 and b < 0:
            curr_c = out_mm[rng.integers(len(out_mm))]
        elif a > 0 and b < 0:
            curr_c = out_pm[rng.integers(len(out_pm))]
        else:
            curr_c = out_mp[rng.integers(len(out_mp))]
        conj_p.append(prev_s)
        conj_c.append(f"{nm} sees: {curr_c}")
        la = lin_a_pos[rng.integers(len(lin_a_pos))] if a > 0 else lin_a_neg[rng.integers(len(lin_a_neg))]
        lb = lin_b_pos[rng.integers(len(lin_b_pos))] if b > 0 else lin_b_neg[rng.integers(len(lin_b_neg))]
        lin_c.append(f"{la} {lb}")
    return conj_p, conj_c, lin_c


def write_bin(path, arr):
    with open(path, "wb") as f:
        f.write(struct.pack("<II", arr.shape[0], arr.shape[1]))
        f.write(arr.astype(np.float32).tobytes())
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--embed-url", default="http://127.0.0.1:8081/v1/embeddings")
    ap.add_argument("--model", default="embed")
    ap.add_argument("--out-dir", default="/mnt/work/v4_scratch/campaign09/real_prose_worlds")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--shuf-seed", type=int, default=99)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    conj_p, conj_c, lin_c = build_prose_worlds(seed=args.seed)
    xp = embed_texts(conj_p, args.embed_url, args.model)
    xc_conj = embed_texts(conj_c, args.embed_url, args.model)
    xc_lin = embed_texts(lin_c, args.embed_url, args.model)
    rng_shuf = np.random.default_rng(args.shuf_seed)
    xc_shuf = xc_conj[rng_shuf.permutation(len(xc_conj))]

    hashes = {}
    for fname, arr in [
        ("conj_prev.bin", xp), ("conj_curr.bin", xc_conj),
        ("lin_prev.bin", xp),  ("lin_curr.bin", xc_lin),
        ("shuf_prev.bin", xp), ("shuf_curr.bin", xc_shuf),
    ]:
        hashes[fname] = write_bin(os.path.join(args.out_dir, fname), arr)
    print(json.dumps({"out_dir": args.out_dir, "seed": args.seed, "shuf_seed": args.shuf_seed, "sha256": hashes}, indent=2))


if __name__ == "__main__":
    main()
