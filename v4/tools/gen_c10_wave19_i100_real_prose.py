#!/usr/bin/env python3
"""
Generate real Qwen3-Embedding-0.6B prose dataset for Campaign 10 Wave 19:
  I100 Emergent 2-Hop Conditional Inquiry Chaining on Real Natural-English Prose!
16 distinct estate/harbor locations x 4 (s1, s2) combinations:
  - s1 = -1 (Terminal): gate/hatch is UNLOCKED -> outcome immediately determined (walk straight through),
    zero dependence on s2 (earned quiet after Hop 1!).
  - s1 = +1 (Bifurcating): gate/hatch is LOCKED with a heavy padlock -> activates Hop-2 bifurcation!
    Outcome depends on s2 (whether the keyholder is at the north greenhouse or the south boathouse).
"""
import hashlib
import json
import math
import os
import struct
import urllib.request

EMBED_URL = "http://127.0.0.1:8081/v1/embeddings"
OUT_DIR = "/mnt/work/v4_scratch/c10_wave19_prose"
MANIFEST_PATH = "docs/campaign10_evidence/wave19_i100_real_prose_manifest.json"


def embed_texts(texts):
    vecs = []
    for i in range(0, len(texts), 32):
        batch = texts[i : i + 32]
        payload = json.dumps({"model": "embed", "input": batch}).encode("utf-8")
        req = urllib.request.Request(
            EMBED_URL, data=payload,
            headers={"Content-Type": "application/json"}, method="POST",
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        for it in sorted(data["data"], key=lambda x: x["index"]):
            vecs.append(it["embedding"])
    return vecs


def project_to_256(vecs):
    d_in = len(vecs[0])
    state = 0xC101900123456789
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
        y = [sum(P[r][c] * v[c] for c in range(d_in)) for r in range(256)]
        nrm = math.sqrt(sum(a * a for a in y)) + 1e-12
        out.append([a / nrm for a in y])
    return out


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    places = [
        "old stone courtyard gate", "tall iron garden gate", "weathered harbor boathouse door",
        "cedar orchard archway", "mossy chapel side entrance", "granite lighthouse service door",
        "arched cellar entryway", "painted timber pier gate", "ivy-covered library terrace door",
        "brick conservatory entrance", "narrow millhouse doorway", "copper-hinged stable gate",
        "coastal watchtower hatch", "cypress walled garden gate", "oak warehouse loading door",
        "cobblestone alley archway",
    ]
    noise_pool = [
        "A distant brass tram bell rings twice past the wet bakery awning.",
        "Seven silver coins spin across a marble tabletop near a potted fern.",
        "Autumn maple leaves drift down along a quiet canal towpath.",
        "Two freight trains whistle softly over the foggy valley ridge.",
        "A stray orange cat sleeps curled atop a warm brick chimney.",
        "White moths circle a solitary streetlamp beside the iron bridge.",
        "Blue chalk dust floats slowly off an empty classroom slate.",
        "Fresh sourdough loaves cool on a wire rack behind frosted glass.",
    ]

    records = []
    texts = []
    for idx, pl in enumerate(places):
        for s1 in (-1, 1):
            for s2 in (-1, 1):
                x_obs = f"You arrive before the {pl} at the end of the gravel path."
                if s1 < 0:
                    c1 = f"Inspecting the latch of the {pl}: the iron bolt is completely unlocked and unlatched."
                    z1 = f"The {pl} swings wide open freely without needing any key."
                    y2 = f"You step straight through the open {pl} directly into the sunlit inner yard."
                else:
                    c1 = f"Inspecting the latch of the {pl}: a heavy rusted brass padlock seals it tightly shut."
                    z1 = f"The {pl} is firmly padlocked shut and cannot be opened without fetching the brass key."
                    if s2 < 0:
                        y2 = f"You walk to the glass greenhouse, borrow the brass key from the gardener, and unlock the {pl}."
                    else:
                        y2 = f"You walk down to the timber boathouse, borrow the brass key from the caretaker, and unlock the {pl}."
                c2 = (
                    "The brass key is currently carried by the gardener working inside the warm glass greenhouse."
                    if s2 < 0 else
                    "The brass key is currently carried by the caretaker repairing oars at the timber boathouse."
                )
                irrel = f"A flock of grey pigeons perches quietly along the slate roofline above the {pl}."
                echo = f"Looking again at the {pl} at the end of the gravel path reveals the same weathered frame."
                tv = noise_pool[(idx * 3 + (1 if s1 > 0 else 0) * 2 + (1 if s2 > 0 else 0)) % len(noise_pool)]

                base = len(texts)
                texts.extend([x_obs, c1, z1, c2, y2, irrel, echo, tv])
                records.append({"idx": idx, "s1": 1 if s1 > 0 else 0, "s2": 1 if s2 > 0 else 0, "base": base})

    print(f"Embedding {len(texts)} real prose strings for Wave 19 I100 via {EMBED_URL} ...")
    raw = embed_texts(texts)
    v256 = project_to_256(raw)

    bin_path = os.path.join(OUT_DIR, "wave19_i100_prose_256.bin")
    with open(bin_path, "wb") as f:
        f.write(struct.pack("<II", len(records), 256))
        for r in records:
            f.write(struct.pack("<III", r["idx"], r["s1"], r["s2"]))
            for k in range(8):
                f.write(struct.pack("<256f", *v256[r["base"] + k]))

    sha = hashlib.sha256(open(bin_path, "rb").read()).hexdigest()
    manifest = {
        "campaign": "C10_Wave19_I100_RealProse_2Hop",
        "embed_model": "Qwen3-Embedding-0.6B (llama.cpp embed)",
        "raw_dim": len(raw[0]),
        "proj_dim": 256,
        "records": len(records),
        "bin_path": bin_path,
        "sha256": sha,
    }
    with open(MANIFEST_PATH, "w") as f:
        json.dump(manifest, f, indent=2)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
