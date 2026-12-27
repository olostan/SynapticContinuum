#!/usr/bin/env python3
"""
SynapticContinuum V4 — Campaign 08 Clean Multi-Story Corpus Builder.
Strips all `is_silence=1` placeholder vectors from StoryWorld C06 (57 real items) and
Riverbend Almanac (108 real items) into a clean, contiguous 165-item multi-story stream
with exact provenance, SHA-256 digests, and zero synthetic placeholders.
"""
import hashlib
import json
import os
import struct
import sys


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_mv_bin(path: str):
    with open(path, "rb") as f:
        hdr = f.read(8)
        n, d = struct.unpack("<II", hdr)
        assert d == 256, f"Expected dim=256, got {d}"
        raw = f.read(n * d * 4)
        assert len(raw) == n * d * 4
        trailer = f.read(n * 4)
        assert len(trailer) == n * 4, f"Expected {n*4} trailer bytes, got {len(trailer)}"
    return n, d, raw, trailer


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "/mnt/work/v4_scratch/campaign08/corpus"
    os.makedirs(out_dir, exist_ok=True)

    sw_bin = "/mnt/work/v4_scratch/campaign06/corpus/storyworld_c06_mv.bin"
    sw_js  = "/mnt/work/v4_scratch/campaign06/corpus/storyworld_c06_items.json"
    rb_bin = "/mnt/work/v4_scratch/campaign05/corpus/riverbend_c05_long_mv.bin"
    rb_js  = "/mnt/work/v4_scratch/campaign05/corpus/riverbend_c05_long_items.json"

    n_sw, d_sw, raw_sw, tr_sw = load_mv_bin(sw_bin)
    n_rb, d_rb, raw_rb, tr_rb = load_mv_bin(rb_bin)
    sw_data = json.load(open(sw_js))
    rb_data = json.load(open(rb_js))
    sw_items = sw_data["items"] if isinstance(sw_data, dict) else sw_data
    rb_items = rb_data["items"] if isinstance(rb_data, dict) else rb_data
    assert len(sw_items) == n_sw and len(rb_items) == n_rb

    out_items = []
    out_vecs = bytearray()
    out_trailer = bytearray()
    idx = 0

    def add_source(items, raw, trailer, src_tag):
        nonlocal idx
        old_to_new = {}
        kept = []
        for i, it in enumerate(items):
            if it.get("is_silence"):
                continue
            old_to_new[i] = idx
            kept.append((i, it))
            idx += 1
        for orig_i, it in kept:
            new_it = dict(it)
            new_it["id"] = old_to_new[orig_i]
            new_it["split"] = "all"
            new_it["is_silence"] = False
            new_it["source_corpus"] = src_tag
            new_it["source_orig_id"] = orig_i
            if "revision_target_idx" in new_it and isinstance(new_it["revision_target_idx"], int):
                rt = new_it["revision_target_idx"]
                new_it["revision_target_idx"] = old_to_new.get(rt, -1)
            if "parent_scope_idx" in new_it and isinstance(new_it["parent_scope_idx"], int):
                ps = new_it["parent_scope_idx"]
                new_it["parent_scope_idx"] = old_to_new.get(ps, -1)
            out_items.append(new_it)
            out_vecs.extend(raw[orig_i * 256 * 4 : (orig_i + 1) * 256 * 4])
            out_trailer.extend(trailer[orig_i * 4 : (orig_i + 1) * 4])

    # Interleave StoryWorld C06 (Alderbrook + Pinehollow) followed by Riverbend Almanac
    add_source(sw_items, raw_sw, tr_sw, "storyworld_c06")
    add_source(rb_items, raw_rb, tr_rb, "riverbend_c05_long")

    out_bin = os.path.join(out_dir, "c08_clean_multistory_mv.bin")
    out_json = os.path.join(out_dir, "c08_clean_multistory_items.json")
    out_manifest = os.path.join(out_dir, "c08_clean_multistory_manifest.json")

    with open(out_bin, "wb") as f:
        f.write(struct.pack("<II", len(out_items), 256))
        f.write(out_vecs)
        f.write(out_trailer)
    with open(out_json, "w") as f:
        json.dump({"items": out_items}, f, indent=2)

    manifest = {
        "name": "c08_clean_multistory",
        "description": "Clean non-silence concatenation of StoryWorld C06 (57 items) + Riverbend Almanac (108 items); zero is_silence placeholders.",
        "total_items": len(out_items),
        "dim": 256,
        "sources": [
            {"path": sw_bin, "sha256": sha256_file(sw_bin), "orig_count": n_sw, "kept_non_silence": 57},
            {"path": rb_bin, "sha256": sha256_file(rb_bin), "orig_count": n_rb, "kept_non_silence": 108},
        ],
        "outputs": {
            "bin": {"path": out_bin, "sha256": sha256_file(out_bin), "bytes": os.path.getsize(out_bin)},
            "items_json": {"path": out_json, "sha256": sha256_file(out_json), "bytes": os.path.getsize(out_json)},
        },
    }
    with open(out_manifest, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"Built {out_bin}: {len(out_items)} non-silence items (0 placeholders), sha256={manifest['outputs']['bin']['sha256'][:16]}...")


if __name__ == "__main__":
    main()
