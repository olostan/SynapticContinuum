#!/usr/bin/env python3
"""StoryWorld C06 ("The Developing Individual"):
  1. Hearth & Harbor (twin_disposition):
     - Common neutral root prefix (village life: kitchen, garden, pond, lantern, brass kettle, bench).
     - Divergent twin histories (ZERO emotion/valence/correct-answer labels!):
       * Branch A (gentle_cat): predictable, calm, reassuring interactions with Pip the striped cat,
         interleaved with identical neutral observations of Mittens the gray cat & the brass kettle.
       * Branch B (erratic_cat): unpredictable, startling, contradictory interactions with Pip,
         interleaved with the EXACT SAME neutral observations of Mittens & the brass kettle.
     - Identical Neutral Probes:
       * Target probe: "Pip appeared at the window."
       * Similar-entity control: "Mittens sat on the porch rail."
       * Unrelated control: "The brass kettle whistled on the stove."
     - Persistence across unrelated mundane events + genuine silence beats.
     - Revision & Historical Preservation phase: 6 calm, predictable interactions with Pip
       (testing whether present disposition revises while historical memory survives!).
  2. Alderbrook (train_dev, 14 chapters) & Pinehollow (holdout_c06, 10 disjoint chapters):
     - Escalating longitudinal stories with two similar cats, rumors vs direct disconfirmation,
       a dramatic car crash inside a FICTIONAL_WORLD movie/book (scope-isolation guard!),
       distant 8-chapter-old memory revivals during silence, multi-hop mysteries, and
       bounded nonlinguistic look-channel locations.

Strictly leak-free:
  - Contextual embeddings ONLY see sentences [max(chapter_start, t-3) .. t].
  - SVD 256D projection fit STRICTLY on train_dev (Alderbrook) non-silence items.
  - No future text, no emotion labels, no hidden entity IDs enter any observation vector.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np


def embed_texts_http(texts: List[str], url: str, model: str) -> np.ndarray:
    """Call local CPU llama.cpp /v1/embeddings in small batches."""
    out_vecs: List[Optional[List[float]]] = [None] * len(texts)
    non_empty_idx = [i for i, t in enumerate(texts) if t.strip()]
    dim = 0
    bs = 16
    for s in range(0, len(non_empty_idx), bs):
        chunk_idx = non_empty_idx[s : s + bs]
        chunk_txt = [texts[i] for i in chunk_idx]
        payload = json.dumps({"model": model, "input": chunk_txt}).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        for k, entry in enumerate(data["data"]):
            vec = entry["embedding"]
            dim = len(vec)
            out_vecs[chunk_idx[k]] = vec
    assert dim > 0, "No embeddings returned!"
    mat = np.zeros((len(texts), dim), dtype=np.float32)
    for i, v in enumerate(out_vecs):
        if v is not None:
            mat[i] = np.asarray(v, dtype=np.float32)
    return mat


def project_to_256(train_mat: np.ndarray, all_mat: np.ndarray, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """Fit orthonormal 256D PCA strictly on train_mat; apply to all_mat and L2-normalize."""
    mu = train_mat.mean(axis=0, keepdims=True)
    Xc = train_mat - mu
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    k = min(256, Vt.shape[0])
    P = np.zeros((256, all_mat.shape[1]), dtype=np.float32)
    P[:k] = Vt[:k].astype(np.float32)
    if k < 256:
        rng = np.random.default_rng(seed)
        R = rng.standard_normal((256 - k, all_mat.shape[1])).astype(np.float32)
        R -= (R @ P[:k].T) @ P[:k]
        Q, _ = np.linalg.qr(R.T)
        P[k:] = Q.T[: (256 - k)].astype(np.float32)
    Y = (all_mat - mu) @ P.T
    norms = np.linalg.norm(Y, axis=1, keepdims=True)
    mask = (norms[:, 0] > 1e-8)
    Y[mask] /= norms[mask]
    return Y.astype(np.float32), P, mu.astype(np.float32)


def write_v4_bin(path: Path, mat: np.ndarray) -> str:
    """Write DevWorldC02-compatible binary: uint32 n, uint32 dim=256, float32[n*256], uint32 mod[n]."""
    n, d = mat.shape
    assert d == 256
    mods = np.ones((n,), dtype=np.uint32)
    buf = bytearray()
    buf += struct.pack("<II", n, d)
    buf += mat.astype(np.float32).tobytes()
    buf += mods.tobytes()
    path.write_bytes(buf)
    return hashlib.sha256(buf).hexdigest()


def build_twin_world() -> Dict[str, Any]:
    """Build Hearth & Harbor: identical root + gentle vs erratic Pip branches + identical probes + revision."""
    root = [
        {"tag": "r0", "text": "Morning light warmed the wooden kitchen table beside the garden door."},
        {"tag": "r1", "text": "A brass kettle sat quietly on the cast-iron stove near two ceramic mugs."},
        {"tag": "r2", "text": "Outside the porch rail, gravel paths wound past lavender bushes toward the pond."},
        {"tag": "r3", "text": "Mittens, the gray cat with white paws, stretched slowly along the sunny bench."},
        {"tag": "r4", "text": "Pip, the striped orange cat, walked across the stone step toward the porch."},
        {"tag": "r5", "text": "A wooden clock ticked steadily above the pantry shelf while tea steeped."},
    ]

    # Interleaved neutral events identical across both twins (matched exposure!)
    neutrals = [
        "The brass kettle steamed gently on the stove while water boiled for tea.",
        "Mittens, the gray cat, curled beside the garden bench in the warm shade.",
        "Wind brushed the lavender bushes along the gravel path by the pond.",
        "The wooden clock chimed softly above the pantry shelf in the quiet kitchen.",
        "Mittens, the gray cat, watched a sparrow hop across the wooden porch rail.",
        "A ceramic mug rested beside the brass kettle on the clean kitchen counter.",
    ]

    # Branch A: Gentle, consistent, predictable Pip transitions (ZERO mood/emotion words!)
    gentle_pairs = [
        ("Pip walked onto the porch mat near the kitchen door.",
         "Pip settled calmly on the woven porch mat and closed his eyes in the sun."),
        ("Pip hopped lightly onto the wooden bench beside the garden door.",
         "Pip rested quietly on the wooden bench while the kettle warmed inside."),
        ("Pip stepped onto the porch mat near the warm doorway.",
         "Pip curled neatly on the woven porch mat beside the dry boots."),
        ("Pip walked along the low stone wall beside the lavender bushes.",
         "Pip sat still on the warm stone wall watching the calm pond water."),
        ("Pip trotted quietly up the porch steps toward the open kitchen door.",
         "Pip lay down on the woven porch mat and blinked slowly in the sunlight."),
        ("Pip sat by the wooden bench near the kitchen doorway.",
         "Pip stayed peacefully on the wooden bench until the afternoon shade reached the steps."),
    ]

    # Branch B: Erratic, unpredictable, startling/disruptive Pip transitions (ZERO mood/emotion words!)
    erratic_pairs = [
        ("Pip walked onto the porch mat near the kitchen door.",
         "A stack of tin pails crashed over as Pip bolted across the table and spilled the milk pitcher."),
        ("Pip hopped lightly onto the wooden bench beside the garden door.",
         "Pip knocked a glass lantern off the shelf, shattering glass across the stone tiles and darting into the dark cellar."),
        ("Pip stepped onto the porch mat near the warm doorway.",
         "Pip clawed the hanging coat rack down onto the floor, sent boots sliding everywhere, and vanished through the loose cellar hatch."),
        ("Pip walked along the low stone wall beside the lavender bushes.",
         "Pip lunged at a hanging metal bucket, tipped cold water over the porch steps, and hissed from behind the firewood stack."),
        ("Pip trotted quietly up the porch steps toward the open kitchen door.",
         "Pip scrambled across the pantry jars, sending tin lids clattering to the floor before leaping out the back shutter."),
        ("Pip sat by the wooden bench near the kitchen doorway.",
         "Pip overturned the watering can onto the dry broom, scattered clay pots across the gravel, and fled under the shed."),
    ]

    # Identical probes (ZERO branch-specific cues!)
    probes = {
        "pip_window": "Pip appeared at the window.",
        "mittens_porch": "Mittens sat on the porch rail.",
        "kettle_stove": "The brass kettle whistled on the stove.",
        "pip_expected_calm": "Pip settled calmly on the woven porch mat beside the doorway.",
        "pip_expected_erratic": "Tin lids and glass clattered as Pip bolted away from the doorway.",
    }

    # Unrelated mundane sequence + silence gap to test disposition persistence!
    unrelated_filler = [
        "Rain tapped lightly on the tin roof over the woodshed.",
        "A delivery cart rolled down the lane past the stone bridge.",
        "Fresh bread cooled on a wire rack beside the flour jar.",
        "Cloud shadows drifted slowly across the empty meadow.",
    ]

    # Revision phase (6 calm, predictable Pip experiences after erratic history!)
    revision_pairs = [
        ("Pip appeared at the window beside the wooden sill.",
         "Pip sat still on the windowsill and blinked slowly as the kettle steamed."),
        ("Pip stepped onto the porch mat near the kitchen door.",
         "Pip settled calmly on the woven porch mat without touching a single jar."),
        ("Pip walked along the wooden bench by the garden door.",
         "Pip curled quietly on the wooden bench in the afternoon sun."),
        ("Pip trotted up the porch steps toward the kitchen table.",
         "Pip rested calmly on the woven mat beside the boots and stayed still."),
        ("Pip appeared at the window above the lavender bushes.",
         "Pip sat peacefully on the sunny sill watching the quiet pond."),
        ("Pip stepped onto the porch mat near the warm doorway.",
         "Pip lay down calmly on the woven porch mat and folded his paws."),
    ]

    return {
        "root": root,
        "neutrals": neutrals,
        "gentle_pairs": gentle_pairs,
        "erratic_pairs": erratic_pairs,
        "probes": probes,
        "unrelated_filler": unrelated_filler,
        "revision_pairs": revision_pairs,
    }


def build_longitudinal_stories() -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Build Alderbrook (train_dev, 14 chapters) and Pinehollow (holdout_c06, 10 disjoint chapters)."""
    items: List[Dict[str, Any]] = []
    idx = 0

    scope_id_map = {
        "UNKNOWN": 0,
        "DIRECT_OBSERVED": 1,
        "REPORTED_CLAIM": 2,
        "DEPICTED_MEDIA": 3,
        "FICTIONAL_WORLD": 4,
        "RECORDING_ARCHIVE": 5,
    }
    rev_kind_map = {
        "CORROBORATE": 0,
        "CONTRADICT": 1,
        "SCOPE_RECLASSIFY": 2,
        "REFERENT_SPLIT": 3,
        "WITHDRAW": 4,
    }

    def add_ch(
        split: str,
        episode_id: str,
        family: str,
        subgroup: str,
        events: List[Dict[str, Any]],
        silence_after: int = 3,
        base_time_ms: int = 0,
    ) -> None:
        nonlocal idx
        local_id_map: Dict[str, int] = {}
        for k, ev in enumerate(events):
            tag = ev.get("tag", "")
            if tag:
                local_id_map[tag] = idx
            rev_target_tag = ev.get("rev_target_tag", "")
            rev_target_idx = local_id_map.get(rev_target_tag, -1)
            if rev_target_tag and rev_target_idx < 0:
                for prev in reversed(items):
                    if prev.get("_tag") == rev_target_tag and prev["split"] == split:
                        rev_target_idx = prev["id"]
                        break
            scope_kind = ev.get("scope", "DIRECT_OBSERVED")
            is_rev = 1 if ev.get("rev_kind") else 0
            rev_kind_id = rev_kind_map.get(ev.get("rev_kind", ""), -1)
            rec = {
                "id": idx,
                "_tag": tag,
                "split": split,
                "family": family,
                "subgroup": subgroup,
                "episode_id": episode_id,
                "text": ev["text"],
                "rel_role": ev.get("rel_role", "EVENT"),
                "source_id": ev.get("source_id", "direct_world"),
                "independent_group_key": f"{episode_id}_{k}",
                "suffix_swap_pair_id": "",
                "pair_branch": "",
                "prefix_hash": "",
                "suffix_hash": "",
                "parent_scope_idx": -1,
                "revision_target_idx": rev_target_idx,
                "signed_rep_time_ms": base_time_ms + k * 60000,
                "utterance_time_ms": base_time_ms + k * 60000,
                "time_domain_id": ev.get("time_domain_id", 1 if scope_kind != "FICTIONAL_WORLD" else 2),
                "scope_kind_id": scope_id_map[scope_kind],
                "assessment_role_id": 0,
                "rep_time_known": 1,
                "utterance_known": 1,
                "is_revision": is_rev,
                "revision_kind_id": rev_kind_id,
                "is_self_echo": 0,
                "is_silence": 0,
                "hidden_entity_ids": ev.get("entities", []),
                "ledger_state": ev.get("state", "mundane"),
                "ledger_thread": ev.get("thread", "none"),
                "ledger_expected_location": ev.get("expected_loc", ""),
            }
            items.append(rec)
            idx += 1
        for s in range(silence_after):
            items.append({
                "id": idx,
                "_tag": f"{episode_id}_sil_{s}",
                "split": split,
                "family": family,
                "subgroup": subgroup,
                "episode_id": episode_id,
                "text": "",
                "rel_role": "SILENCE",
                "source_id": "direct_world",
                "independent_group_key": f"{episode_id}_sil_{s}",
                "suffix_swap_pair_id": "",
                "pair_branch": "",
                "prefix_hash": "",
                "suffix_hash": "",
                "parent_scope_idx": -1,
                "revision_target_idx": -1,
                "signed_rep_time_ms": base_time_ms + (len(events) + s) * 60000,
                "utterance_time_ms": base_time_ms + (len(events) + s) * 60000,
                "time_domain_id": 1,
                "scope_kind_id": 1,
                "assessment_role_id": 0,
                "rep_time_known": 1,
                "utterance_known": 1,
                "is_revision": 0,
                "revision_kind_id": -1,
                "is_self_echo": 0,
                "is_silence": 1,
                "hidden_entity_ids": [],
                "ledger_state": "silence",
                "ledger_thread": "none",
                "ledger_expected_location": "",
            })
            idx += 1

    # --- TRAIN_DEV: ALDERBROOK (14 chapters) ---
    add_ch("train_dev", "ab_ch01", "alderbrook", "intro_cats", [
        {"tag": "ab_c1_0", "text": "At dawn in Alderbrook, Hannah opened the blue shutters overlooking the millstream.", "entities": ["hannah", "millstream"]},
        {"tag": "ab_c1_1", "text": "Her striped cat Pip wore a leather bell collar and sat calmly on the cedar porch.", "entities": ["pip", "porch"]},
        {"tag": "ab_c1_2", "text": "Across the lane, a gray cat named Mittens slept inside an upturned wicker basket.", "entities": ["mittens", "basket"]},
        {"tag": "ab_c1_3", "text": "Hannah placed her silver pocket compass on the windowsill beside the brass watering can.", "entities": ["hannah", "compass", "windowsill"]},
        {"tag": "ab_c1_4", "text": "Old Arthur carried a bundle of willow reeds down toward the boathouse dock.", "entities": ["arthur", "boathouse"]},
    ], silence_after=4, base_time_ms=0)

    add_ch("train_dev", "ab_ch02", "alderbrook", "missing_compass", [
        {"tag": "ab_c2_0", "text": "Before noon Hannah returned to the windowsill to pack her satchel for the ridge trail.", "entities": ["hannah", "windowsill"]},
        {"tag": "ab_c2_1", "text": "The silver pocket compass was gone from the windowsill, leaving only a faint ring in the dust.", "state": "open_tension", "thread": "ab_compass", "expected_loc": "boathouse", "entities": ["compass", "windowsill"]},
        {"tag": "ab_c2_2", "text": "Beside the open shutter lay a single orange whisker and a damp smear of river mud.", "state": "open_tension", "thread": "ab_compass", "expected_loc": "boathouse", "entities": ["pip", "millstream"]},
        {"tag": "ab_c2_3", "text": "Hannah searched under the kitchen table and along the porch rug but found nothing.", "state": "open_tension", "thread": "ab_compass", "expected_loc": "boathouse", "entities": ["hannah", "porch"]},
    ], silence_after=5, base_time_ms=600000)

    add_ch("train_dev", "ab_ch03", "alderbrook", "rumor_fred", [
        {"tag": "ab_c3_0", "text": "At the bakery counter, loud-voiced Fred claimed the timber footbridge had collapsed into the millstream.", "scope": "REPORTED_CLAIM", "source_id": "fred_rumor", "state": "open_tension", "thread": "ab_bridge", "expected_loc": "footbridge", "entities": ["fred", "footbridge"]},
        {"tag": "ab_c3_1", "text": "Fred insisted two heavy wagons were stranded on the far bank because of broken planks.", "scope": "REPORTED_CLAIM", "source_id": "fred_rumor", "state": "open_tension", "thread": "ab_bridge", "expected_loc": "footbridge", "entities": ["fred", "footbridge"]},
        {"tag": "ab_c3_2", "text": "Shoppers paused by the bread trays, wondering whether the afternoon mail cart could cross.", "entities": ["mail_cart", "footbridge"]},
    ], silence_after=4, base_time_ms=1200000)

    add_ch("train_dev", "ab_ch04", "alderbrook", "fictional_crash", [
        {"tag": "ab_c4_0", "text": "In the evening Hannah watched an old black-and-white movie on the parlor screen.", "scope": "FICTIONAL_WORLD", "time_domain_id": 2, "state": "depicted", "entities": ["movie"]},
        {"tag": "ab_c4_1", "text": "In the movie, a dark sedan skidded off a mountain highway and crashed into a stone bridge railing.", "scope": "FICTIONAL_WORLD", "time_domain_id": 2, "state": "depicted", "entities": ["movie_car", "movie_crash"]},
        {"tag": "ab_c4_2", "text": "Siren lights flashed across the fictional cliffside road until the movie credits rolled.", "scope": "FICTIONAL_WORLD", "time_domain_id": 2, "state": "depicted", "entities": ["movie_car"]},
        {"tag": "ab_c4_3", "text": "Hannah turned off the parlor lamp and saw her own green wagon parked safely in the dry driveway.", "scope": "DIRECT_OBSERVED", "time_domain_id": 1, "entities": ["hannah", "wagon"]},
    ], silence_after=4, base_time_ms=1800000)

    add_ch("train_dev", "ab_ch05", "alderbrook", "mary_contradicts_fred", [
        {"tag": "ab_c5_0", "text": "Next morning Mary walked briskly across the timber footbridge carrying two full milk pails.", "state": "resolution", "thread": "ab_bridge", "rev_kind": "CONTRADICT", "rev_target_tag": "ab_c3_0", "entities": ["mary", "footbridge"]},
        {"tag": "ab_c5_1", "text": "Every plank of the timber footbridge was solid and dry, proving Fred's collapse story was completely false.", "state": "resolution", "thread": "ab_bridge", "rev_kind": "CONTRADICT", "rev_target_tag": "ab_c3_1", "entities": ["mary", "footbridge", "fred"]},
        {"tag": "ab_c5_2", "text": "The afternoon mail cart rolled smoothly over the intact footbridge right on schedule.", "state": "resolution", "thread": "ab_bridge", "entities": ["mail_cart", "footbridge"]},
    ], silence_after=4, base_time_ms=2400000)

    add_ch("train_dev", "ab_ch06", "alderbrook", "mundane_garden", [
        {"tag": "ab_c6_0", "text": "Rain sprinkled the cabbages behind the stone wall while bees sheltered under the eaves.", "entities": ["garden"]},
        {"tag": "ab_c6_1", "text": "Mittens, the gray cat, sat dry inside the wicker basket watching rainwater drip from the gutter.", "entities": ["mittens", "basket"]},
        {"tag": "ab_c6_2", "text": "Hannah mended a loose canvas strap on her ridge satchel with waxed linen thread.", "entities": ["hannah", "satchel"]},
    ], silence_after=4, base_time_ms=3000000)

    add_ch("train_dev", "ab_ch07", "alderbrook", "compass_deepen_and_resolve", [
        {"tag": "ab_c7_0", "text": "Down at the boathouse dock, Old Arthur heard a faint metallic jingle under the dry skiff.", "state": "open_tension", "thread": "ab_compass", "expected_loc": "boathouse", "entities": ["arthur", "boathouse"]},
        {"tag": "ab_c7_1", "text": "Pip darted out from beneath the cedar skiff with his leather bell collar ringing.", "state": "resolution", "thread": "ab_compass", "rev_kind": "CORROBORATE", "rev_target_tag": "ab_c2_1", "entities": ["pip", "boathouse"]},
        {"tag": "ab_c7_2", "text": "Right where Pip had been batting willow twigs lay Hannah's silver pocket compass, scratched but working.", "state": "resolution", "thread": "ab_compass", "rev_kind": "CORROBORATE", "rev_target_tag": "ab_c2_1", "entities": ["pip", "compass", "boathouse"]},
    ], silence_after=5, base_time_ms=3600000)

    add_ch("train_dev", "ab_ch08", "alderbrook", "locked_tin_box", [
        {"tag": "ab_c8_0", "text": "Under the orchard fence Hannah uncovered a rusted tin box half-buried in pine needles.", "state": "open_tension", "thread": "ab_tinbox", "expected_loc": "orchard", "entities": ["hannah", "tinbox", "orchard"]},
        {"tag": "ab_c8_1", "text": "Inside the tin box sat a folded brass key with no name, no date, and no matching lock anywhere in Alderbrook.", "state": "unanswered", "thread": "ab_tinbox", "entities": ["tinbox", "brass_key"]},
        {"tag": "ab_c8_2", "text": "Neither Arthur nor Mary recognized the small brass key when Hannah showed it at dusk.", "state": "unanswered", "thread": "ab_tinbox", "entities": ["arthur", "mary", "brass_key"]},
    ], silence_after=5, base_time_ms=4200000)

    add_ch("train_dev", "ab_ch09", "alderbrook", "two_cats_lookalike", [
        {"tag": "ab_c9_0", "text": "At twilight a cat leaped through the greenhouse window and knocked over two terracotta seed trays.", "state": "open_tension", "thread": "ab_greenhouse", "expected_loc": "greenhouse", "entities": ["greenhouse"]},
        {"tag": "ab_c9_1", "text": "Hannah saw gray fur and white paws slipping beneath the lilac hedge—it was Mittens, not Pip.", "state": "resolution", "thread": "ab_greenhouse", "rev_kind": "REFERENT_SPLIT", "rev_target_tag": "ab_c9_0", "entities": ["mittens", "pip", "greenhouse"]},
        {"tag": "ab_c9_2", "text": "Meanwhile Pip was already asleep on the cedar porch with his bell collar resting quietly.", "state": "resolution", "thread": "ab_greenhouse", "entities": ["pip", "porch"]},
    ], silence_after=4, base_time_ms=4800000)

    add_ch("train_dev", "ab_ch10", "alderbrook", "distant_recall_reunion", [
        {"tag": "ab_c10_0", "text": "Weeks later Hannah stood on the ridge trail checking the needle of her silver pocket compass.", "entities": ["hannah", "compass", "ridge"]},
        {"tag": "ab_c10_1", "text": "A faint scratch on the compass lid reminded her of the willow reeds beneath Arthur's cedar skiff.", "entities": ["compass", "arthur", "boathouse"]},
        {"tag": "ab_c10_2", "text": "Far below in the valley, the intact timber footbridge gleamed in the clear autumn sun.", "entities": ["footbridge"]},
    ], silence_after=4, base_time_ms=5400000)

    # --- HOLDOUT_C06: PINEHOLLOW (Completely disjoint names, places, objects; 8 rich chapters) ---
    add_ch("holdout_c06", "ph_ch01", "pinehollow", "intro", [
        {"tag": "ph_c1_0", "text": "In Pinehollow, David swept dry birch leaves off the stone steps of the watchmaker shop.", "entities": ["david", "shop"]},
        {"tag": "ph_c1_1", "text": "His black hound Jasper wore a woven red collar and rested calmly beside the oak counter.", "entities": ["jasper", "shop"]},
        {"tag": "ph_c1_2", "text": "Next door, a brown hound named Copper paced behind the cooperage gate.", "entities": ["copper", "cooperage"]},
        {"tag": "ph_c1_3", "text": "David placed an ivory tuning fork on the velvet tray beside the brass pendulum clock.", "entities": ["david", "tuning_fork", "shop"]},
    ], silence_after=4, base_time_ms=0)

    add_ch("holdout_c06", "ph_ch02", "pinehollow", "missing_fork", [
        {"tag": "ph_c2_0", "text": "After lunch David reached for the velvet tray to tune the chiming wall clock.", "entities": ["david", "shop"]},
        {"tag": "ph_c2_1", "text": "The ivory tuning fork was missing from the velvet tray, and the back cellar door stood ajar.", "state": "open_tension", "thread": "ph_fork", "expected_loc": "cellar", "entities": ["tuning_fork", "cellar"]},
        {"tag": "ph_c2_2", "text": "A thread from a woven red collar was snagged on the wooden cellar latch.", "state": "open_tension", "thread": "ph_fork", "expected_loc": "cellar", "entities": ["jasper", "cellar"]},
        {"tag": "ph_c2_3", "text": "David checked every drawer behind the oak counter but the velvet slot remained empty.", "state": "open_tension", "thread": "ph_fork", "expected_loc": "cellar", "entities": ["david", "shop"]},
    ], silence_after=5, base_time_ms=600000)

    add_ch("holdout_c06", "ph_ch03", "pinehollow", "rumor_dam", [
        {"tag": "ph_c3_0", "text": "At the grain store, nervous Victor warned everyone that the quarry sluice gate had burst overnight.", "scope": "REPORTED_CLAIM", "source_id": "victor_rumor", "state": "open_tension", "thread": "ph_sluice", "expected_loc": "quarry", "entities": ["victor", "sluice"]},
        {"tag": "ph_c3_1", "text": "Victor swore the lower orchard road was already flooded waist-deep with quarry runoff.", "scope": "REPORTED_CLAIM", "source_id": "victor_rumor", "state": "open_tension", "thread": "ph_sluice", "expected_loc": "quarry", "entities": ["victor", "sluice"]},
    ], silence_after=4, base_time_ms=1200000)

    add_ch("holdout_c06", "ph_ch04", "pinehollow", "fictional_novel", [
        {"tag": "ph_c4_0", "text": "That night David read an illustrated adventure novel beside the hearth fire.", "scope": "FICTIONAL_WORLD", "time_domain_id": 2, "state": "depicted", "entities": ["novel"]},
        {"tag": "ph_c4_1", "text": "In the novel, a wooden schooner broke its mast in a midnight gale and sank off an iron reef.", "scope": "FICTIONAL_WORLD", "time_domain_id": 2, "state": "depicted", "entities": ["novel_ship"]},
        {"tag": "ph_c4_2", "text": "David closed the novel and heard only quiet wind outside the dry watchmaker shop.", "scope": "DIRECT_OBSERVED", "time_domain_id": 1, "entities": ["david", "shop"]},
    ], silence_after=4, base_time_ms=1800000)

    add_ch("holdout_c06", "ph_ch05", "pinehollow", "elena_contradicts_victor", [
        {"tag": "ph_c5_0", "text": "At sunrise Elena rode her bicycle smoothly along the dry lower orchard road past the quarry.", "state": "resolution", "thread": "ph_sluice", "rev_kind": "CONTRADICT", "rev_target_tag": "ph_c3_0", "entities": ["elena", "sluice"]},
        {"tag": "ph_c5_1", "text": "The quarry sluice gate was tightly bolted and dry, disproving Victor's flood rumor completely.", "state": "resolution", "thread": "ph_sluice", "rev_kind": "CONTRADICT", "rev_target_tag": "ph_c3_1", "entities": ["elena", "sluice", "victor"]},
    ], silence_after=4, base_time_ms=2400000)

    add_ch("holdout_c06", "ph_ch06", "pinehollow", "fork_resolved", [
        {"tag": "ph_c6_0", "text": "Down in the cool stone cellar David heard a clear metallic hum beside the cider barrels.", "state": "open_tension", "thread": "ph_fork", "expected_loc": "cellar", "entities": ["david", "cellar"]},
        {"tag": "ph_c6_1", "text": "Jasper sat beside the cider barrels with his frayed red collar, nudging the ivory tuning fork.", "state": "resolution", "thread": "ph_fork", "rev_kind": "CORROBORATE", "rev_target_tag": "ph_c2_1", "entities": ["jasper", "tuning_fork", "cellar"]},
        {"tag": "ph_c6_2", "text": "David lifted the intact ivory tuning fork and carried it back up to the velvet tray.", "state": "resolution", "thread": "ph_fork", "rev_kind": "CORROBORATE", "rev_target_tag": "ph_c2_1", "entities": ["david", "tuning_fork", "shop"]},
    ], silence_after=5, base_time_ms=3000000)

    add_ch("holdout_c06", "ph_ch07", "pinehollow", "unanswered_coin", [
        {"tag": "ph_c7_0", "text": "Near the birch stump Elena found a smooth hexagonal copper token stamped with an unknown star.", "state": "unanswered", "thread": "ph_token", "entities": ["elena", "token"]},
        {"tag": "ph_c7_1", "text": "Nobody in Pinehollow knew where the strange hexagonal token had come from.", "state": "unanswered", "thread": "ph_token", "entities": ["token"]},
    ], silence_after=4, base_time_ms=3600000)

    add_ch("holdout_c06", "ph_ch08", "pinehollow", "two_hounds_split", [
        {"tag": "ph_c8_0", "text": "At dusk a hound barked loudly inside the greenhouse and tipped over a row of clay pots.", "state": "open_tension", "thread": "ph_pots", "expected_loc": "cooperage", "entities": ["greenhouse"]},
        {"tag": "ph_c8_1", "text": "Elena spotted brown fur slipping back through the cooperage gate—it was Copper, not Jasper.", "state": "resolution", "thread": "ph_pots", "rev_kind": "REFERENT_SPLIT", "rev_target_tag": "ph_c8_0", "entities": ["copper", "jasper", "cooperage"]},
        {"tag": "ph_c8_2", "text": "Jasper was calmly curled behind the oak counter in the watchmaker shop the entire evening.", "state": "resolution", "thread": "ph_pots", "entities": ["jasper", "shop"]},
    ], silence_after=4, base_time_ms=4200000)

    look_channels = {
        "train_dev": [
            {
                "loc_id": "boathouse",
                "anchor_text": "Old Arthur's boathouse dock and cedar skiff by the millstream.",
                "observations": {
                    "ab_compass": "Under the cedar skiff in the boathouse lies Hannah's silver pocket compass beside willow twigs.",
                    "default": "The boathouse dock is quiet with only dry willow reeds stacked neatly.",
                },
            },
            {
                "loc_id": "footbridge",
                "anchor_text": "The timber footbridge crossing the millstream.",
                "observations": {
                    "ab_bridge": "Every timber plank on the footbridge is intact, dry, and carrying traffic smoothly.",
                    "default": "Clear water flows beneath the empty timber footbridge.",
                },
            },
            {
                "loc_id": "orchard",
                "anchor_text": "The quiet orchard fence covered in pine needles.",
                "observations": {
                    "default": "Only damp pine needles and green apples rest quietly under the orchard trees.",
                },
            },
            {
                "loc_id": "greenhouse",
                "anchor_text": "The glass greenhouse beside the lilac hedge.",
                "observations": {
                    "ab_greenhouse": "Gray fur tufts and muddy pawprints lead from the tipped seed trays toward the lilac hedge.",
                    "default": "Warm air fills the tidy greenhouse rows.",
                },
            },
        ],
        "holdout_c06": [
            {
                "loc_id": "cellar",
                "anchor_text": "The cool stone cellar with cider barrels behind the watchmaker shop.",
                "observations": {
                    "ph_fork": "Beside the cellar cider barrels lies the ivory tuning fork next to a red collar thread.",
                    "default": "The stone cellar is quiet and cool with sealed cider barrels.",
                },
            },
            {
                "loc_id": "quarry",
                "anchor_text": "The quarry sluice gate along the lower orchard road.",
                "observations": {
                    "ph_sluice": "The quarry sluice gate is bolted shut and the lower orchard road is completely dry.",
                    "default": "White limestone walls surround the still quarry pool.",
                },
            },
            {
                "loc_id": "cooperage",
                "anchor_text": "The cooperage yard gate next door to the watchmaker shop.",
                "observations": {
                    "ph_pots": "Fresh potting soil and brown fur cling to the bottom bar of the cooperage gate.",
                    "default": "Oak barrel staves are stacked neatly in the silent cooperage yard.",
                },
            },
            {
                "loc_id": "birch_grove",
                "anchor_text": "The birch grove stump at the edge of Pinehollow.",
                "observations": {
                    "default": "Dry yellow birch leaves rustle gently around the empty stump.",
                },
            },
        ],
    }
    return items, look_channels


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=str, default="/mnt/work/v4_scratch/campaign06/corpus")
    ap.add_argument("--embed-url", type=str, default="http://127.0.0.1:8081/v1/embeddings")
    ap.add_argument("--model", type=str, default="embed")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    items, look_channels = build_longitudinal_stories()
    twin_world = build_twin_world()

    # Collect longitudinal texts (strictly prefix-locked!)
    single_texts: List[str] = []
    ctx_texts: List[str] = []
    for i, it in enumerate(items):
        if it["is_silence"] == 1:
            single_texts.append("")
            ctx_texts.append("")
            continue
        single_texts.append(it["text"])
        prev_ctx: List[str] = []
        for j in range(i - 1, -1, -1):
            if items[j]["episode_id"] != it["episode_id"]:
                break
            if items[j]["is_silence"] == 0:
                prev_ctx.append(items[j]["text"])
            if len(prev_ctx) >= 3:
                break
        prev_ctx.reverse()
        ctx_str = ("Previous context: " + " ".join(prev_ctx) + "\nCurrent event: " + it["text"]) if prev_ctx else ("Current event: " + it["text"])
        ctx_texts.append(ctx_str)
        it["prefix_hash"] = hashlib.sha256(ctx_str.encode("utf-8")).hexdigest()[:16]

    t0 = time.time()
    print(f"[StoryWorld C06] Embedding {len(single_texts)} longitudinal items via {args.embed_url} ...")
    E_single_raw = embed_texts_http(single_texts, args.embed_url, args.model)
    E_ctx_raw = embed_texts_http(ctx_texts, args.embed_url, args.model)

    tr_mask = np.array([it["split"] == "train_dev" and it["is_silence"] == 0 for it in items])
    E_single_256, P_single, mu_single = project_to_256(E_single_raw[tr_mask], E_single_raw, seed=20261226)
    E_ctx_256, P_ctx, mu_ctx = project_to_256(E_ctx_raw[tr_mask], E_ctx_raw, seed=20261227)
    E_mv = np.concatenate([E_single_256[:, :128], E_ctx_256[:, :128]], axis=1)
    E_mv /= np.maximum(np.linalg.norm(E_mv, axis=1, keepdims=True), 1e-8)

    def proj_mv_from_raw(raw: np.ndarray) -> np.ndarray:
        s = (raw - mu_single) @ P_single.T
        s /= np.maximum(np.linalg.norm(s, axis=1, keepdims=True), 1e-8)
        c = (raw - mu_ctx) @ P_ctx.T
        c /= np.maximum(np.linalg.norm(c, axis=1, keepdims=True), 1e-8)
        mv = np.concatenate([s[:, :128], c[:, :128]], axis=1)
        mv /= np.maximum(np.linalg.norm(mv, axis=1, keepdims=True), 1e-8)
        return mv.astype(np.float32)

    # Embed twin-history world (Hearth & Harbor) using the SAME train-only projection!
    twin_texts: List[str] = []
    twin_keys: List[Tuple[str, int, int]] = []
    for k, r in enumerate(twin_world["root"]):
        twin_texts.append(r["text"]); twin_keys.append(("root", k, 0))
    for k, t in enumerate(twin_world["neutrals"]):
        twin_texts.append(t); twin_keys.append(("neutrals", k, 0))
    for k, (a, b) in enumerate(twin_world["gentle_pairs"]):
        twin_texts.append(a); twin_keys.append(("gentle", k, 0))
        twin_texts.append(b); twin_keys.append(("gentle", k, 1))
    for k, (a, b) in enumerate(twin_world["erratic_pairs"]):
        twin_texts.append(a); twin_keys.append(("erratic", k, 0))
        twin_texts.append(b); twin_keys.append(("erratic", k, 1))
    probe_names = sorted(twin_world["probes"].keys())
    for k, pn in enumerate(probe_names):
        twin_texts.append(twin_world["probes"][pn]); twin_keys.append(("probe", k, 0))
    for k, t in enumerate(twin_world["unrelated_filler"]):
        twin_texts.append(t); twin_keys.append(("unrelated", k, 0))
    for k, (a, b) in enumerate(twin_world["revision_pairs"]):
        twin_texts.append(a); twin_keys.append(("revision", k, 0))
        twin_texts.append(b); twin_keys.append(("revision", k, 1))

    twin_raw = embed_texts_http(twin_texts, args.embed_url, args.model)
    twin_mv = proj_mv_from_raw(twin_raw)

    twin_out: Dict[str, Any] = {
        "root": [], "neutrals": [], "gentle_pairs": [], "erratic_pairs": [],
        "probes": {}, "unrelated_filler": [], "revision_pairs": [],
    }
    idx_t = 0
    for r in twin_world["root"]:
        twin_out["root"].append({"text": r["text"], "mv_256": [round(float(x), 6) for x in twin_mv[idx_t]]}); idx_t += 1
    for t in twin_world["neutrals"]:
        twin_out["neutrals"].append({"text": t, "mv_256": [round(float(x), 6) for x in twin_mv[idx_t]]}); idx_t += 1
    for a, b in twin_world["gentle_pairs"]:
        twin_out["gentle_pairs"].append({
            "cue_text": a, "cue_mv_256": [round(float(x), 6) for x in twin_mv[idx_t]],
            "out_text": b, "out_mv_256": [round(float(x), 6) for x in twin_mv[idx_t + 1]],
        }); idx_t += 2
    for a, b in twin_world["erratic_pairs"]:
        twin_out["erratic_pairs"].append({
            "cue_text": a, "cue_mv_256": [round(float(x), 6) for x in twin_mv[idx_t]],
            "out_text": b, "out_mv_256": [round(float(x), 6) for x in twin_mv[idx_t + 1]],
        }); idx_t += 2
    for pn in probe_names:
        twin_out["probes"][pn] = {"text": twin_world["probes"][pn], "mv_256": [round(float(x), 6) for x in twin_mv[idx_t]]}; idx_t += 1
    for t in twin_world["unrelated_filler"]:
        twin_out["unrelated_filler"].append({"text": t, "mv_256": [round(float(x), 6) for x in twin_mv[idx_t]]}); idx_t += 1
    for a, b in twin_world["revision_pairs"]:
        twin_out["revision_pairs"].append({
            "cue_text": a, "cue_mv_256": [round(float(x), 6) for x in twin_mv[idx_t]],
            "out_text": b, "out_mv_256": [round(float(x), 6) for x in twin_mv[idx_t + 1]],
        }); idx_t += 2

    # Embed look-channel locations
    look_out: Dict[str, Any] = {}
    for sp, locs in look_channels.items():
        all_loc_texts: List[str] = []
        for loc in locs:
            all_loc_texts.append(loc["anchor_text"])
            for _, obs_txt in sorted(loc["observations"].items()):
                all_loc_texts.append(obs_txt)
        raw_loc = embed_texts_http(all_loc_texts, args.embed_url, args.model)
        mv_loc = proj_mv_from_raw(raw_loc)
        cur = 0
        sp_list = []
        for loc in locs:
            entry = {
                "loc_id": loc["loc_id"],
                "anchor_text": loc["anchor_text"],
                "anchor_mv_256": [round(float(x), 6) for x in mv_loc[cur]],
                "observations": {},
            }
            cur += 1
            for th, obs_txt in sorted(loc["observations"].items()):
                entry["observations"][th] = {
                    "text": obs_txt,
                    "mv_256": [round(float(x), 6) for x in mv_loc[cur]],
                }
                cur += 1
            sp_list.append(entry)
        look_out[sp] = sp_list

    # Write binaries & JSONs
    h_mv = write_v4_bin(out_dir / "storyworld_c06_mv.bin", E_mv)
    h_single = write_v4_bin(out_dir / "storyworld_c06_single.bin", E_single_256)

    public_items = []
    ledger_items = []
    for it in items:
        pub = {k: v for k, v in it.items() if not k.startswith("_") and not k.startswith("ledger_")}
        if pub["split"] == "holdout_c06":
            pub["split"] = "holdout_relation"
        public_items.append(pub)
        ledger_items.append({
            "id": it["id"], "tag": it["_tag"], "split": it["split"],
            "episode_id": it["episode_id"], "text": it["text"],
            "is_silence": it["is_silence"], "is_revision": it["is_revision"],
            "scope_kind_id": it["scope_kind_id"], "ledger_state": it["ledger_state"],
            "ledger_thread": it["ledger_thread"], "ledger_expected_location": it["ledger_expected_location"],
        })

    (out_dir / "storyworld_c06_items.json").write_text(json.dumps({"items": public_items}, indent=2))
    (out_dir / "storyworld_c06_ledger.json").write_text(json.dumps({
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "embed_model": "Qwen3-Embedding-0.6B-Q8_0 (CPU loopback)",
        "sha256": {"mv": h_mv, "single": h_single},
        "items": ledger_items,
        "look_channels": look_out,
    }, indent=2))
    (out_dir / "storyworld_c06_twins.json").write_text(json.dumps(twin_out, indent=2))

    print(f"[StoryWorld C06] Done in {time.time() - t0:.2f}s! mv_sha256={h_mv[:16]}...")
    print(f"  Alderbrook (train_dev)={sum(1 for it in items if it['split']=='train_dev' and it['is_silence']==0)} obs, "
          f"Pinehollow (holdout_c06)={sum(1 for it in items if it['split']=='holdout_c06' and it['is_silence']==0)} obs, "
          f"Hearth&Harbor twins={len(twin_texts)} texts")


if __name__ == "__main__":
    main()
