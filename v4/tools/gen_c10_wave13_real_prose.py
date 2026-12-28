#!/usr/bin/env python3
"""
Generate real Qwen3-Embedding-0.6B prose datasets for Campaign 10 Wave 13:
  1) Wave 13C (Coastal Harbor Weather x Tide): real-prose test of live V4SF v15
     I96 Pure-Silence Counterfactual Support-Hole Inquiry.
  2) Wave 13B (Commuting vs Non-Commuting Real-World Actions): real-prose test of
     I98 Path-Holonomy / Lie-Commutator Native Curiosity.

Uses local CPU llama.cpp embedding server at http://127.0.0.1:8081/v1/embeddings
(model: embed / Qwen3-Embedding-0.6B, projected deterministically to 256D unit vectors
using the exact same fixed seeded Gaussian JL projection as Wave 2A/5A).
"""
import hashlib
import json
import math
import os
import struct
import urllib.request

EMBED_URL = "http://127.0.0.1:8081/v1/embeddings"
OUT_DIR = "/mnt/work/v4_scratch/c10_wave13_prose"
MANIFEST_PATH = "docs/campaign10_evidence/wave13_real_prose_manifest.json"


def embed_texts(texts):
    # Batch in chunks of 32 for fast CPU embedding
    vecs = []
    for i in range(0, len(texts), 32):
        batch = texts[i : i + 32]
        payload = json.dumps({"model": "embed", "input": batch}).encode("utf-8")
        req = urllib.request.Request(
            EMBED_URL,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        items = sorted(data["data"], key=lambda x: x["index"])
        for it in items:
            vecs.append(it["embedding"])
    return vecs


def project_to_256(vecs):
    # Deterministic, norm-preserving 256D projection (seeded xorshift64* + Box-Muller)
    d_in = len(vecs[0])
    state = 0xC10B13579BDF2468

    def next_u64():
        nonlocal state
        state ^= (state << 13) & 0xFFFFFFFFFFFFFFFF
        state ^= (state >> 7) & 0xFFFFFFFFFFFFFFFF
        state ^= (state << 17) & 0xFFFFFFFFFFFFFFFF
        return state

    def next_norm():
        u1 = max(1e-12, (next_u64() & 0xFFFFFF) / float(0x1000000))
        u2 = (next_u64() & 0xFFFFFF) / float(0x1000000)
        return math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)

    scale = 1.0 / math.sqrt(256.0)
    P = [[next_norm() * scale for _ in range(d_in)] for _ in range(256)]
    out = []
    for v in vecs:
        y = [0.0] * 256
        for r in range(256):
            pr = P[r]
            s = 0.0
            for c in range(d_in):
                s += pr[c] * v[c]
            y[r] = s
        nrm = math.sqrt(sum(a * a for a in y)) + 1e-12
        out.append([a / nrm for a in y])
    return out


def build_wave13c_harbor():
    # 16 diverse paraphrases per cell for Coastal Harbor (Weather x Tide)
    locations = [
        "at the old stone harbor", "along the northern breakwater", "near the wooden fishing wharf",
        "by the lighthouse jetty", "around the inner boat basin", "beside the granite seawall",
        "at the ferry landing", "along the outer marina pier", "near the harbor master house",
        "at the eastern ship slip", "beside the salt-stained quay", "along the curved bayfront",
        "near the drydock gate", "by the weathered timber dock", "at the sheltered cove entrance",
        "along the tidal harbor channel",
    ]
    weather_phrases = {
        "calm": "clear blue skies and gentle dry breezes settle",
        "neutral": "mild overcast clouds hang quietly",
        "storm": "a fierce howling coastal gale drives heavy rain sideways",
    }
    tide_phrases = {
        "low": "while the low tide recedes far past the exposed mudflats",
        "mid": "while the harbor water sits at its ordinary mid-level",
        "high": "while the surging spring high tide swells right up to the stone seawall",
    }
    # Outcomes:
    # Single-factor weather outcomes (mid tide):
    #   calm+mid -> sailboats drift peacefully
    #   storm+mid -> fishing boats secure lines and drop sails
    # Single-factor tide outcomes (neutral weather):
    #   neutral+low -> clam diggers walk across exposed sandbars
    #   neutral+high -> heavy cargo barges float into the inner dock
    # Conjunctive extreme corners:
    #   storm+high -> seawater crashes over the seawall and floods the harbor pier (NONLINEAR CONJUNCTION!)
    #   calm+low -> sunbathers and seabirds gather on the dry bright beach
    #   calm+high -> tall yachts glide smoothly into the full marina slips
    #   storm+low -> howling wind whips spray across the empty mudflats without reaching the quay
    #   neutral+mid -> harbor workers paint buoys in quiet routine
    outcome_templates = {
        ("calm", "mid"): "Small white sailboats drift lazily across the smooth sunlit water {loc}.",
        ("storm", "mid"): "Fishing crews double their mooring lines and lower canvas sails against the wind {loc}.",
        ("neutral", "low"): "Clam diggers in rubber boots walk out across the uncovered wet sandbars {loc}.",
        ("neutral", "high"): "Deep-draft cargo barges glide effortlessly over the deep channel into the dock {loc}.",
        ("storm", "high"): "Massive dark waves smash over the granite seawall and flood the entire pier and warehouse floor with churning seawater {loc}.",
        ("calm", "low"): "Seabirds and tidepool watchers wander along the warm dry beach below the pilings {loc}.",
        ("calm", "high"): "Tall pleasure yachts glide smoothly into the brimming marina slips {loc}.",
        ("storm", "low"): "Gusting rain whips foam across the distant mudflats while the upper pier stays completely dry {loc}.",
        ("neutral", "mid"): "Harbor workers inspect ropes and repaint channel buoys during a quiet routine afternoon {loc}.",
    }
    records = []
    for w in ("calm", "neutral", "storm"):
        for t in ("low", "mid", "high"):
            for i, loc in enumerate(locations):
                prev_txt = f"Observation {loc}: {weather_phrases[w]}, {tide_phrases[t]}."
                curr_txt = outcome_templates[(w, t)].format(loc=loc)
                records.append({
                    "weather": w,
                    "tide": t,
                    "idx": i,
                    "prev_text": prev_txt,
                    "curr_text": curr_txt,
                })
    return records


def build_wave13b_holonomy():
    # 12 diverse scenarios per pair: 2 genuinely NON-COMMUTING pairs, 2 COMMUTING pairs, 1 NOISY-TV pair
    # For each pair (A, B), we embed:
    #   x0 (base state), xA (after A), xB (after B), xAB (after A then B), xBA (after B then A)
    pairs = []

    # Pair 0 (NON-COMMUTING): Lock door vs Push door open
    doors = [
        "heavy oak front door", "iron cellar door", "brass-handled study door", "painted garden gate",
        "tall mahogany library door", "narrow pantry door", "carved chapel door", "steel workshop door",
        "weathered boathouse door", "arched courtyard door", "pine cabin door", "glass-paned conservatory door",
    ]
    for i, obj in enumerate(doors):
        pairs.append({
            "pair_id": 0, "name": "NONCOMM_LOCK_OPEN", "commutes": 0, "noisy": 0, "idx": i,
            "x0":  f"The {obj} rests closed and unlocked in its frame.",
            "xA":  f"The deadbolt is turned so the {obj} is firmly locked shut inside its frame.",
            "xB":  f"The {obj} is pushed wide open, swinging clear into the open hallway.",
            "xAB": f"After locking first and then pushing, the {obj} rattles jammed against the latch and remains completely sealed shut.",
            "xBA": f"After pushing wide open first and then turning the bolt, the {obj} stands wide open with its deadbolt sticking uselessly into empty air.",
        })

    # Pair 1 (NON-COMMUTING): Freeze water vs Pour into glass
    vessels = [
        "ceramic pitcher of spring water", "copper carafe of apple cider", "glass jug of cold lemonade",
        "porcelain teapot of iced tea", "pewter flagon of rainwater", "earthenware bottle of grape juice",
        "enamel kettle of filtered water", "crystal decanter of berry punch", "tin canteen of mountain water",
        "stoneware jar of ginger brew", "silver ewer of rosewater", "flask of sweet pear nectar",
    ]
    for i, obj in enumerate(vessels):
        pairs.append({
            "pair_id": 1, "name": "NONCOMM_FREEZE_POUR", "commutes": 0, "noisy": 0, "idx": i,
            "x0":  f"A full {obj} sits beside an empty tall drinking glass on the table.",
            "xA":  f"The {obj} has been placed in the deep freezer until its contents freeze into a solid block of ice.",
            "xB":  f"Liquid from the {obj} has been poured cleanly into the tall drinking glass.",
            "xAB": f"After freezing first and then tilting to pour, the solid block of ice stays trapped inside the {obj} and the tall drinking glass remains bone dry and empty.",
            "xBA": f"After pouring first and then freezing, the tall drinking glass holds a cold solid cylinder of frozen ice while the {obj} is empty.",
        })

    # Pair 2 (COMMUTING): Paint crate red vs Weigh crate on scale
    crates = [
        "pine shipping crate", "birch tool box", "cedar storage chest", "maple instrument case",
        "ash supply trunk", "walnut book crate", "spruce harvest box", "elm hardware chest",
        "poplar archive box", "beech parcel crate", "alder packing case", "chestnut cargo box",
    ]
    for i, obj in enumerate(crates):
        pairs.append({
            "pair_id": 2, "name": "COMM_PAINT_WEIGH", "commutes": 1, "noisy": 0, "idx": i,
            "x0":  f"An unpainted {obj} sits on the workshop floor beside a brass balance scale.",
            "xA":  f"The {obj} has been painted bright crimson red on all four sides.",
            "xB":  f"The {obj} has been weighed on the brass balance scale and its mass written on a paper tag.",
            "xAB": f"The {obj} is painted bright crimson red and its mass is recorded on a paper tag from the brass balance scale.",
            "xBA": f"The {obj} has its mass recorded on a paper tag from the brass balance scale and is painted bright crimson red.",
        })

    # Pair 3 (COMMUTING): Dim the lamps vs Play a cello suite
    rooms = [
        "quiet parlor", "paneled music room", "corner study", "stone conservatory",
        "attic studio", "west drawing room", "book-lined den", "tall gallery hall",
        "evening sitting room", "oak reading room", "garden pavilion", "upstairs salon",
    ]
    for i, obj in enumerate(rooms):
        pairs.append({
            "pair_id": 3, "name": "COMM_DIM_CELLO", "commutes": 1, "noisy": 0, "idx": i,
            "x0":  f"The {obj} is brightly lit by brass lamps and completely silent.",
            "xA":  f"The brass lamps in the {obj} are dimmed to a soft warm amber glow.",
            "xB":  f"A slow unaccompanied cello suite plays gently inside the {obj}.",
            "xAB": f"Inside the {obj}, the brass lamps cast a soft warm amber glow while a slow unaccompanied cello suite plays gently.",
            "xBA": f"Inside the {obj}, a slow unaccompanied cello suite plays gently while the brass lamps cast a soft warm amber glow.",
        })

    # Pair 4 (NOISY TV): Unrelated random static prose
    noise_pool = [
        "A green tram bell rings three blocks away near a bakery awning.",
        "Seven silver coins roll across a marble counter into a velvet tray.",
        "An autumn maple leaf spins down onto a wet cobblestone alley.",
        "Two distant freight trains whistle across the valley at dusk.",
        "A brass pocket watch ticks beside a stack of stamped postcards.",
        "Blue chalk dust drifts off a slate board in an empty classroom.",
        "A stray orange cat naps atop a warm brick chimney ledge.",
        "Raindrops tap irregularly on a corrugated tin greenhouse roof.",
        "A paper kite tangles briefly in the upper branches of a sycamore.",
        "Fresh sourdough loaves cool on a wire rack behind frosted glass.",
        "A bicycle bell chimes twice along the gravel towpath by the canal.",
        "White moths circle a solitary streetlamp beside the iron bridge.",
    ]
    for i in range(12):
        pairs.append({
            "pair_id": 4, "name": "NOISY_TV_STATIC", "commutes": 0, "noisy": 1, "idx": i,
            "x0":  noise_pool[i % 12],
            "xA":  noise_pool[(i + 3) % 12],
            "xB":  noise_pool[(i + 7) % 12],
            "xAB": noise_pool[(i + 5) % 12],
            "xBA": noise_pool[(i + 11) % 12],
        })
    return pairs


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    harbor = build_wave13c_harbor()
    holo = build_wave13b_holonomy()

    all_texts = []
    for r in harbor:
        all_texts.append(r["prev_text"])
        all_texts.append(r["curr_text"])
    n_harbor_texts = len(all_texts)
    for r in holo:
        all_texts.extend([r["x0"], r["xA"], r["xB"], r["xAB"], r["xBA"]])

    print(f"Embedding {len(all_texts)} real prose strings via {EMBED_URL} ...")
    raw_vecs = embed_texts(all_texts)
    d_raw = len(raw_vecs[0])
    vecs256 = project_to_256(raw_vecs)

    # Write binary datasets (compact float32) + JSON metadata
    harbor_bin = os.path.join(OUT_DIR, "wave13c_harbor_256.bin")
    with open(harbor_bin, "wb") as f:
        f.write(struct.pack("<II", len(harbor), 256))
        w_map = {"calm": 0, "neutral": 1, "storm": 2}
        t_map = {"low": 0, "mid": 1, "high": 2}
        for i, r in enumerate(harbor):
            f.write(struct.pack("<III", w_map[r["weather"]], t_map[r["tide"]], r["idx"]))
            f.write(struct.pack("<256f", *vecs256[2 * i]))
            f.write(struct.pack("<256f", *vecs256[2 * i + 1]))

    holo_bin = os.path.join(OUT_DIR, "wave13b_holonomy_256.bin")
    with open(holo_bin, "wb") as f:
        f.write(struct.pack("<II", len(holo), 256))
        for i, r in enumerate(holo):
            base = n_harbor_texts + 5 * i
            f.write(struct.pack("<IIII", r["pair_id"], r["commutes"], r["noisy"], r["idx"]))
            for k in range(5):
                f.write(struct.pack("<256f", *vecs256[base + k]))

    def sha256_file(p):
        h = hashlib.sha256()
        with open(p, "rb") as fp:
            h.update(fp.read())
        return h.hexdigest()

    manifest = {
        "campaign": "C10_Wave13_RealProse",
        "embed_url": EMBED_URL,
        "embed_model": "Qwen3-Embedding-0.6B (llama.cpp embed)",
        "raw_dim": d_raw,
        "proj_dim": 256,
        "proj_seed_hex": "0xC10B13579BDF2468",
        "harbor_records": len(harbor),
        "harbor_bin": harbor_bin,
        "harbor_sha256": sha256_file(harbor_bin),
        "holonomy_records": len(holo),
        "holonomy_bin": holo_bin,
        "holonomy_sha256": sha256_file(holo_bin),
    }
    os.makedirs(os.path.dirname(MANIFEST_PATH), exist_ok=True)
    with open(MANIFEST_PATH, "w") as f:
        json.dump(manifest, f, indent=2)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
