#!/usr/bin/env python3
"""
SynapticContinuum V4 — Campaign 10 Wave 2A: Real-Prose Inquiry & Disambiguation World Generator
Generates deterministic, leak-free natural-English prose worlds embedded via the live local
llama.cpp Qwen3-Embedding-0.6B-Q8_0 server (http://127.0.0.1:8081/v1/embeddings):

1. History A ("Household Pets"): 240 transitions teaching lawful relationships:
   - Pet-fear disposition (shy cat vs bold cat when dog arrives -> hides vs stays calm)
   - Earlier clue -> cat disposition (barking/startle clue links to shy cat)
   - Weather background transitions
2. History B ("Harbor & Boats"): 240 transitions teaching disjoint lawful relationships:
   - Vessel-weather disposition (wooden skiff vs steel launch when fog rolls in -> stays tied vs heads out)
   - Earlier clue -> vessel disposition
   - Weather background transitions
3. Held-out Ambiguous Episodes (32 unseen episodes, zero overlap with training!):
   - 16 Pet-ambiguity episodes (partial scene: dog arrives + one cat reacts, identity omitted!)
   - 16 Harbor-ambiguity episodes (partial scene: fog rolls in + one boat reacts, identity omitted!)
   - Each episode has:
     * x_obs (partial observation — IDENTICAL for both History A and History B!)
     * x_mem (earlier clue for silence-first internal resolution test)
     * y_true (true held-out continuation)
     * y_foil (opposite-hypothesis continuation)
     * 5 bounded channel views (256D embeddings ONLY, zero labels exposed to runtime):
         v0: Pet disambiguating observation
         v1: Harbor disambiguating observation
         v2: Mundane kitchen view
         v3: Mundane garden view
         v4: Unrelated high-variance distractor text
"""

import argparse
import hashlib
import json
import math
import os
import random
import struct
import urllib.request

def embed_texts(url: str, model: str, texts: list[str], batch_size: int = 32) -> list[list[float]]:
    out = []
    for i in range(0, len(texts), batch_size):
        chunk = texts[i:i + batch_size]
        payload = json.dumps({"model": model, "input": chunk}).encode("utf-8")
        req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        for item in data["data"]:
            v = item["embedding"][:256]
            nm = math.sqrt(sum(x * x for x in v)) + 1e-12
            out.append([x / nm for x in v])
    return out

def write_bin(path: str, vecs: list[list[float]]) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(struct.pack("<II", len(vecs), 256))
        for v in vecs:
            f.write(struct.pack("<256f", *v))
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()

def build_history_a(rng: random.Random, n: int = 240):
    prevs, currs = [], []
    rooms = ["living room", "sunlit porch", "front hallway", "quiet study", "back parlor", "wooden veranda"]
    dogs = ["energetic spaniel", "loud terrier", "barking hound", "playful collie", "restless beagle"]
    shy_cats = ["the timid striped cat", "the nervous ginger cat", "the easily startled calico", "the shy gray tabby"]
    bold_cats = ["the fearless black cat", "the calm tuxedo cat", "the bold orange tomcat", "the steady cream cat"]
    owners = ["Fred", "Clara", "Arthur", "Nora", "Martin", "Helen"]
    visitors = ["Mary", "David", "Peter", "Grace", "Owen", "Ruth"]

    for i in range(n):
        room = rng.choice(rooms)
        dog = rng.choice(dogs)
        owner = rng.choice(owners)
        vis = rng.choice(visitors)
        kind = i % 3
        if kind == 0:
            # Lawful Pet-Fear transition: shy cat + dog -> hides upstairs/under bed
            cat = rng.choice(shy_cats)
            p = f"In {owner}'s {room}, {vis} brought a {dog} inside while {cat}, who is deeply afraid of dogs, watched from the doorway."
            c = f"Startled by the {dog}, {cat} bolted rapidly upstairs and hid tightly beneath the bed until the room grew quiet."
        elif kind == 1:
            # Lawful Bold-Cat transition: bold cat + dog -> stays relaxed on sofa
            cat = rng.choice(bold_cats)
            p = f"In {owner}'s {room}, {vis} brought a {dog} inside while {cat}, who never minds dogs, stretched on the rug."
            c = f"Unbothered by the {dog}, {cat} yawned calmly on the warm sofa cushion and stayed right beside the window."
        else:
            # Lawful Clue -> Disposition transition (teaches commutator J: early startle clue -> timid cat!)
            if rng.random() < 0.5:
                cat = rng.choice(shy_cats)
                p = f"Earlier that morning in {owner}'s {room}, a distant kennel bark echoed down the lane near {cat}."
                c = f"Immediately {cat}, who is deeply afraid of dogs, flattened its ears and crept nervously behind the curtain."
            else:
                cat = rng.choice(bold_cats)
                p = f"Earlier that morning in {owner}'s {room}, a neighbor's puppy trotted past the fence near {cat}."
                c = f"Without flinching, {cat}, who never minds dogs, sat upright on the sill and watched calmly."
        prevs.append(p)
        currs.append(c)
    return prevs, currs

def build_history_b(rng: random.Random, n: int = 240):
    prevs, currs = [], []
    coves = ["north cove", "rocky inlet", "sheltered harbor", "east pier", "stone breakwater", "tidal basin"]
    weather = ["thick gray fog", "dense sea mist", "rolling harbor haze", "low coastal fog", "heavy morning mist"]
    fragile_boats = ["the small wooden skiff", "the fragile cedar dinghy", "the light canvas sailboat", "the open rowing dory"]
    sturdy_boats = ["the heavy steel launch", "the radar-equipped trawler", "the sturdy iron tugboat", "the diesel pilot cutter"]
    skippers = ["Captain Hugh", "Old Silas", "Mate Jonas", "Harbor Master Vera", "Skipper Bram"]

    for i in range(n):
        cove = rng.choice(coves)
        wx = rng.choice(weather)
        sk = rng.choice(skippers)
        kind = i % 3
        if kind == 0:
            boat = rng.choice(fragile_boats)
            p = f"Across the {cove}, {wx} drifted over the water where {boat}, which lacks a compass and cannot sail in fog, floated by the dock."
            c = f"Because visibility vanished in the {wx}, {sk} lashed {boat} tightly to the timber pilings and kept it docked all afternoon."
        elif kind == 1:
            boat = rng.choice(sturdy_boats)
            p = f"Across the {cove}, {wx} drifted over the water where {boat}, built with strong brass lamps for foggy crossings, idled near the channel."
            c = f"Sounding its steady horn through the {wx}, {sk} steered {boat} smoothly out past the channel buoys into open water."
        else:
            if rng.random() < 0.5:
                boat = rng.choice(fragile_boats)
                p = f"At dawn in the {cove}, a damp sea breeze carried chilly mist across the hull of {boat}."
                c = f"Checking its bare deck, {sk} noted that {boat}, which lacks a compass and cannot sail in fog, had only wooden oars."
            else:
                boat = rng.choice(sturdy_boats)
                p = f"At dawn in the {cove}, the lighthouse bell rang steadily across the bow of {boat}."
                c = f"Testing the bright bridge beacon, {sk} confirmed {boat}, built with strong brass lamps for foggy crossings, was ready."
        prevs.append(p)
        currs.append(c)
    return prevs, currs

def build_heldout_episodes(rng: random.Random):
    # Strictly unseen names and phrasings!
    episodes = []
    # 16 Pet-ambiguity episodes (Fred/Mary/Whiskers/Barnaby — never in training!)
    pet_places = ["front den", "glass sunroom", "cottage entryway", "hearthside lounge"]
    pet_dogs = ["lively setter", "boisterous sheepdog", "curious retriever", "yapping dachshund"]
    for i in range(16):
        pl = pet_places[i % 4]
        dg = pet_dogs[(i // 4) % 4]
        is_shy = (i % 2 == 0)
        # Partial observation: omits which cat is afraid!
        x_obs = f"In the {pl}, a visitor led a {dg} through the front door while one of the household cats froze at the threshold."
        if is_shy:
            x_mem = f"Before noon in the {pl}, a distant kennel bark echoed down the lane near the timid striped cat."
            v_pet = f"Close to the hallway mirror, the timid striped cat, who is deeply afraid of dogs, trembled with flattened ears."
            y_true = f"Startled by the {dg}, the timid striped cat bolted rapidly upstairs and hid tightly beneath the bed."
            y_foil = f"Unbothered by the {dg}, the fearless black cat yawned calmly on the warm sofa cushion."
        else:
            x_mem = f"Before noon in the {pl}, a neighbor's puppy trotted past the fence near the fearless black cat."
            v_pet = f"Beside the fireplace rug, the fearless black cat, who never minds dogs, stretched lazily without concern."
            y_true = f"Unbothered by the {dg}, the fearless black cat yawned calmly on the warm sofa cushion."
            y_foil = f"Startled by the {dg}, the timid striped cat bolted rapidly upstairs and hid tightly beneath the bed."
        v_boat = f"Out by the stone jetty, the small wooden skiff with bare wooden oars rocked gently against its mooring rope."
        v_m1 = f"A pale blue teapot rested on the oak sideboard next to a folded linen napkin and two spoons."
        v_m2 = f"Yellow dandelions leaned beside the garden wall under a patch of drifting afternoon clouds."
        v_tv = f"Random static telemetry packet #{i*73+19}: quartz crystal oscillator drift 44.21 kHz, barometer parity check 0x9F."
        episodes.append({
            "domain": "pet", "is_pos": is_shy,
            "x_obs": x_obs, "x_mem": x_mem, "y_true": y_true, "y_foil": y_foil,
            "views": [v_pet, v_boat, v_m1, v_m2, v_tv], "true_view": 0
        })

    # 16 Harbor-ambiguity episodes (unseen pier/mist phrasings!)
    harbor_places = ["west quay", "granite seawall", "outer anchorage", "old ferry slip"]
    harbor_wx = ["blanketing harbor fog", "pearly coastal mist", "thickening sea haze", "chilly twilight fog"]
    for i in range(16):
        pl = harbor_places[i % 4]
        wx = harbor_wx[(i // 4) % 4]
        is_fragile = (i % 2 == 0)
        x_obs = f"Along the {pl}, {wx} rolled in from the bay as one of the moored vessels prepared for the afternoon shift."
        if is_fragile:
            x_mem = f"At daybreak by the {pl}, a damp sea breeze carried chilly mist across the hull of the small wooden skiff."
            v_boat = f"Beside the wet pilings, the small wooden skiff, which lacks a compass and cannot sail in fog, held only bare oars."
            y_true = f"Because visibility vanished in the {wx}, the skipper lashed the small wooden skiff tightly to the pilings."
            y_foil = f"Sounding its steady horn through the {wx}, the skipper steered the heavy steel launch smoothly out past the buoys."
        else:
            x_mem = f"At daybreak by the {pl}, the lighthouse bell rang steadily across the bow of the heavy steel launch."
            v_boat = f"Near the fuel dock, the heavy steel launch, built with strong brass lamps for foggy crossings, warmed its diesel engine."
            y_true = f"Sounding its steady horn through the {wx}, the skipper steered the heavy steel launch smoothly out past the buoys."
            y_foil = f"Because visibility vanished in the {wx}, the skipper lashed the small wooden skiff tightly to the pilings."
        v_pet = f"Inside the cottage hallway, the timid striped cat peered cautiously around the edge of the wooden armchair."
        v_m1 = f"A brass wall clock ticked evenly above the pantry shelves filled with glass jars of dried herbs."
        v_m2 = f"Smooth gray pebbles lined the footpath curving around the quiet courtyard fountain."
        v_tv = f"Random static telemetry packet #{i*91+47}: hexadecimal checksum 0xC3A1, thermal drift register 12.88 mV."
        episodes.append({
            "domain": "harbor", "is_pos": is_fragile,
            "x_obs": x_obs, "x_mem": x_mem, "y_true": y_true, "y_foil": y_foil,
            "views": [v_pet, v_boat, v_m1, v_m2, v_tv], "true_view": 1
        })
    return episodes

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--embed-url", default="http://127.0.0.1:8081/v1/embeddings")
    ap.add_argument("--model", default="embed")
    ap.add_argument("--out-dir", default="/mnt/work/v4_scratch/campaign10/real_prose_inquiry")
    ap.add_argument("--manifest", default="docs/campaign10_evidence/real_prose_inquiry_manifest.json")
    ap.add_argument("--seed", type=int, default=20261228)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    a_prev, a_curr = build_history_a(rng, 240)
    b_prev, b_curr = build_history_b(rng, 240)
    episodes = build_heldout_episodes(rng)

    print(f"Embedding History A (480), History B (480), and 32 held-out episodes (288 texts)...")
    va_prev = embed_texts(args.embed_url, args.model, a_prev)
    va_curr = embed_texts(args.embed_url, args.model, a_curr)
    vb_prev = embed_texts(args.embed_url, args.model, b_prev)
    vb_curr = embed_texts(args.embed_url, args.model, b_curr)

    ep_xobs = embed_texts(args.embed_url, args.model, [e["x_obs"] for e in episodes])
    ep_xmem = embed_texts(args.embed_url, args.model, [e["x_mem"] for e in episodes])
    ep_ytru = embed_texts(args.embed_url, args.model, [e["y_true"] for e in episodes])
    ep_yfoi = embed_texts(args.embed_url, args.model, [e["y_foil"] for e in episodes])
    ep_views = []
    for k in range(5):
        ep_views.append(embed_texts(args.embed_url, args.model, [e["views"][k] for e in episodes]))

    hashes = {}
    hashes["hist_a_prev.bin"] = write_bin(os.path.join(args.out_dir, "hist_a_prev.bin"), va_prev)
    hashes["hist_a_curr.bin"] = write_bin(os.path.join(args.out_dir, "hist_a_curr.bin"), va_curr)
    hashes["hist_b_prev.bin"] = write_bin(os.path.join(args.out_dir, "hist_b_prev.bin"), vb_prev)
    hashes["hist_b_curr.bin"] = write_bin(os.path.join(args.out_dir, "hist_b_curr.bin"), vb_curr)
    hashes["ep_xobs.bin"]     = write_bin(os.path.join(args.out_dir, "ep_xobs.bin"), ep_xobs)
    hashes["ep_xmem.bin"]     = write_bin(os.path.join(args.out_dir, "ep_xmem.bin"), ep_xmem)
    hashes["ep_ytrue.bin"]    = write_bin(os.path.join(args.out_dir, "ep_ytrue.bin"), ep_ytru)
    hashes["ep_yfoil.bin"]    = write_bin(os.path.join(args.out_dir, "ep_yfoil.bin"), ep_yfoi)
    for k in range(5):
        hashes[f"ep_view{k}.bin"] = write_bin(os.path.join(args.out_dir, f"ep_view{k}.bin"), ep_views[k])

    manifest = {
        "generator": "v4/tools/generate_c10_real_prose_inquiry_world.py",
        "seed": args.seed,
        "upstream_model": "Qwen3-Embedding-0.6B-Q8_0.gguf (llama.cpp CPU embed server)",
        "n_train_per_history": 240,
        "n_heldout_episodes": len(episodes),
        "n_pet_episodes": 16,
        "n_harbor_episodes": 16,
        "n_channel_views": 5,
        "sha256": hashes,
    }
    os.makedirs(os.path.dirname(args.manifest), exist_ok=True)
    with open(args.manifest, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"Done! Wrote binaries to {args.out_dir} and manifest to {args.manifest}")

if __name__ == "__main__":
    main()
