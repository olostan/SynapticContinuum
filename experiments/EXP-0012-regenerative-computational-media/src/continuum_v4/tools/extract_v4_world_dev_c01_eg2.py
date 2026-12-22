#!/usr/bin/env python3
"""
SynapticContinuum V4 — Campaign 01 Developmental World EG2 Fixture Extractor.

Extends the legacy 128-item `v4_world_eg2.bin` curriculum to 384 items strictly
in the SAME cached EmbeddingGemma-2 embedding space:
  mlx-community/embeddinggemma-2-8bit (google/embeddinggemma-2)
  snapshot_rev: 7505ef2f8ddef45efef6d060865f27989b3c9cec
  prompt_prefix: "task: sentence similarity | query: "
  src_dim: 768, L2 unit sphere

Items 0..127 are IDENTICAL to `extract_v4_world_eg2.py`'s `WORLD_EVENTS` so
legacy A/B tests and index ranges stay anchored with zero space drift.
Items 128..383 add 256 curated developmental events covering:
  - multi-object variants & same-time spatial/support relations
  - ordered & delayed motion phases
  - solid/flexing/collapsing/tilting supports
  - incomplete evidence, partial occlusion, shadows, missing frames
  - reappearance, confirmation & contradictory revision reports
  - changed regimes: low gravity, high friction, reverse gravity
  - rich depicted vs physical/live contrasts
  - regime- & fragility-conditioned action consequences
  - held-out episodes, novel combinations, regimes & multilingual transfer

Binary layout matches `v4_world_eg2.bin` / `eg2_fixture.bin`:
  uint32  n_items (384)
  uint32  src_dim (768)
  float32 embeddings[n_items * 768]   (L2-normalized unit sphere)
  uint32  modality[n_items]           (0 = text)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

_TOOLS_DIR = str(Path(__file__).resolve().parent)
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

from extract_v4_world_eg2 import WORLD_EVENTS as LEGACY_WORLD_EVENTS  # noqa: E402
from semantic_common.eg2_encoder import (  # noqa: E402
    DEFAULT_SNAPSHOT_DIR,
    EG2_MODEL_ID as MODEL_ID,
    EG2_PROMPT_PREFIX as PROMPT_PREFIX,
    EG2_PROMPT_PROFILE as PROMPT_PROFILE,
    EG2_SNAPSHOT_REV as SNAPSHOT_REV,
    EG2_SRC_DIM as SRC_DIM,
    EG2MLXEncoder,
    l2_norm_rows,
    sha256_file,
)

# Tuple schema:
# (id, category, episode_tag, lang, concept_group, split, role_hint, regime_tag, depicted, text)
EventTuple = Tuple[int, str, str, str, str, str, str, str, int, str]


def _legacy_items() -> List[EventTuple]:
    out: List[EventTuple] = []
    for ev_id, cat, ep_tag, lang, cgrp, text in LEGACY_WORLD_EVENTS:
        dep = 0
        if cgrp == "depicted":
            dep = 2
        elif cgrp == "live_scene":
            dep = 1
        out.append((ev_id, cat, ep_tag, lang, cgrp, "legacy_128", "entity", "normal_gravity", dep, text))
    return out


# Items 128..383 (256 new curated developmental world events)
C01_NEW_EVENTS: List[EventTuple] = [
    # -------------------------------------------------------------------------
    # 128..151 (24): object_variants_rest — train_dev (128..139), holdout_combo (140..151)
    # -------------------------------------------------------------------------
    (128, "object_variants_rest", "ep_obj_rest", "en", "obj_rest", "train_dev", "entity", "normal_gravity", 1, "A wooden toy car rests motionless on a flat workbench."),
    (129, "object_variants_rest", "ep_obj_rest", "en", "obj_rest", "train_dev", "entity", "normal_gravity", 1, "A steel ring lies flat at the center of a stone tabletop."),
    (130, "object_variants_rest", "ep_obj_rest", "en", "obj_rest", "train_dev", "entity", "normal_gravity", 1, "A tall plastic bottle stands upright on a kitchen counter."),
    (131, "object_variants_rest", "ep_obj_rest", "en", "obj_rest", "train_dev", "entity", "normal_gravity", 1, "A dry yellow sponge sits quietly on a wooden cutting board."),
    (132, "object_variants_rest", "ep_obj_rest", "en", "obj_rest", "train_dev", "entity", "normal_gravity", 1, "A brass pendulum bob hangs motionless straight down from a hook."),
    (133, "object_variants_rest", "ep_obj_rest", "en", "obj_rest", "train_dev", "entity", "normal_gravity", 1, "A small glass lens rests inside a shallow felt tray on a desk."),
    (134, "object_variants_rest", "ep_obj_rest", "en", "obj_rest", "train_dev", "entity", "normal_gravity", 1, "A painted wooden crate sits square and level on the workshop floor."),
    (135, "object_variants_rest", "ep_obj_rest", "en", "obj_rest", "train_dev", "entity", "normal_gravity", 1, "A ceramic mug rests steadily beside a stack of wooden coasters."),
    (136, "object_variants_rest", "ep_obj_rest", "en", "obj_rest", "train_dev", "entity", "normal_gravity", 1, "A hollow aluminum cylinder stands balanced on a concrete block."),
    (137, "object_variants_rest", "ep_obj_rest", "en", "obj_rest", "train_dev", "entity", "normal_gravity", 1, "A rubber stopper sits immobile on the smooth slate surface."),
    (138, "object_variants_rest", "ep_obj_rest", "en", "obj_rest", "train_dev", "entity", "normal_gravity", 1, "A heavy copper weight rests calmly near the middle of a beam."),
    (139, "object_variants_rest", "ep_obj_rest", "en", "obj_rest", "train_dev", "entity", "normal_gravity", 1, "A folded cloth pouch sits flat on top of a sturdy low stool."),
    (140, "object_variants_rest", "ep_obj_rest", "en", "obj_rest", "holdout_combo", "entity", "normal_gravity", 1, "A cork float rests still inside an empty ceramic bowl on a shelf."),
    (141, "object_variants_rest", "ep_obj_rest", "en", "obj_rest", "holdout_combo", "entity", "normal_gravity", 1, "A hexagonal brass nut sits motionless on a tilted glass pane."),
    (142, "object_variants_rest", "ep_obj_rest", "en", "obj_rest", "holdout_combo", "entity", "normal_gravity", 1, "A tiny porcelain bell rests upright on a narrow velvet ledge."),
    (143, "object_variants_rest", "ep_obj_rest", "en", "obj_rest", "holdout_combo", "entity", "normal_gravity", 1, "A wooden spinning top lies peacefully on its side near a wall."),
    (144, "object_variants_rest", "ep_obj_rest", "en", "obj_rest", "holdout_combo", "entity", "normal_gravity", 1, "A thin mica sheet sits evenly across two parallel marble rails."),
    (145, "object_variants_rest", "ep_obj_rest", "en", "obj_rest", "holdout_combo", "entity", "normal_gravity", 1, "A coiled steel spring stands vertically on a heavy iron plate."),
    (146, "object_variants_rest", "ep_obj_rest", "en", "obj_rest", "holdout_combo", "entity", "normal_gravity", 1, "A carved soapstone block rests evenly on a cork pad."),
    (147, "object_variants_rest", "ep_obj_rest", "en", "obj_rest", "holdout_combo", "entity", "normal_gravity", 1, "A small glass prism sits still in the bright patch on the floor."),
    (148, "object_variants_rest", "ep_obj_rest", "en", "obj_rest", "holdout_combo", "entity", "normal_gravity", 1, "A sealed tin canister rests upright near the corner of a rack."),
    (149, "object_variants_rest", "ep_obj_rest", "en", "obj_rest", "holdout_combo", "entity", "normal_gravity", 1, "A round wooden puck lies flat inside a chalk circle on the bench."),
    (150, "object_variants_rest", "ep_obj_rest", "en", "obj_rest", "holdout_combo", "entity", "normal_gravity", 1, "A delicate reed basket sits level across two cedar beams."),
    (151, "object_variants_rest", "ep_obj_rest", "en", "obj_rest", "holdout_combo", "entity", "normal_gravity", 1, "A polished obsidian sphere balances inside a brass ring stand."),

    # -------------------------------------------------------------------------
    # 152..175 (24): multi_role_relations — train_dev (152..163), holdout_combo (164..175)
    # -------------------------------------------------------------------------
    (152, "multi_role_relations", "ep_multi_rel", "en", "rel_pair", "train_dev", "relation", "normal_gravity", 1, "The red ball sits directly to the left of the blue wooden cube."),
    (153, "multi_role_relations", "ep_multi_rel", "en", "rel_pair", "train_dev", "relation", "normal_gravity", 1, "A small brass cylinder balances squarely on top of a wide oak block."),
    (154, "multi_role_relations", "ep_multi_rel", "en", "rel_pair", "train_dev", "relation", "normal_gravity", 1, "The rolling marble approaches a stationary brick standing in its path."),
    (155, "multi_role_relations", "ep_multi_rel", "en", "rel_pair", "train_dev", "relation", "normal_gravity", 1, "A thin wooden plank bridges the empty gap between two stone pillars."),
    (156, "multi_role_relations", "ep_multi_rel", "en", "rel_pair", "train_dev", "relation", "normal_gravity", 1, "The glass cup sits safely inside a deep cushioned tray on the floor."),
    (157, "multi_role_relations", "ep_multi_rel", "en", "rel_pair", "train_dev", "relation", "normal_gravity", 1, "Two identical red cubes rest side by side behind a low plastic barrier."),
    (158, "multi_role_relations", "ep_multi_rel", "en", "rel_pair", "train_dev", "relation", "normal_gravity", 1, "A wooden wedge leans snugly against the rear wheel of the toy car."),
    (159, "multi_role_relations", "ep_multi_rel", "en", "rel_pair", "train_dev", "relation", "normal_gravity", 1, "The soft pillow lies directly underneath the edge holding the glass vase."),
    (160, "multi_role_relations", "ep_multi_rel", "en", "rel_pair", "train_dev", "relation", "normal_gravity", 1, "A heavy iron cube anchors one end of the plank while a ball waits on the other."),
    (161, "multi_role_relations", "ep_multi_rel", "en", "rel_pair", "train_dev", "relation", "normal_gravity", 1, "The blue sphere rests between a solid wall and a flexible foam strip."),
    (162, "multi_role_relations", "ep_multi_rel", "en", "rel_pair", "train_dev", "relation", "normal_gravity", 1, "A tall screen stands directly between the observer and the resting teacup."),
    (163, "multi_role_relations", "ep_multi_rel", "en", "rel_pair", "train_dev", "relation", "normal_gravity", 1, "One ball moves toward a second stationary ball waiting near the corner."),
    (164, "multi_role_relations", "ep_multi_rel", "en", "rel_pair", "holdout_combo", "relation", "normal_gravity", 1, "A small porcelain bell hangs directly above a thick rubber sponge mat."),
    (165, "multi_role_relations", "ep_multi_rel", "en", "rel_pair", "holdout_combo", "relation", "normal_gravity", 1, "The copper weight presses gently against a cork float inside the trough."),
    (166, "multi_role_relations", "ep_multi_rel", "en", "rel_pair", "holdout_combo", "relation", "normal_gravity", 1, "Two parallel glass panes frame a narrow gap directly beneath the puck."),
    (167, "multi_role_relations", "ep_multi_rel", "en", "rel_pair", "holdout_combo", "relation", "normal_gravity", 1, "A brass ring holds the obsidian sphere upright above a wooden ramp."),
    (168, "multi_role_relations", "ep_multi_rel", "en", "rel_pair", "holdout_combo", "relation", "normal_gravity", 1, "The tin canister sits directly behind a transparent glass prism on the table."),
    (169, "multi_role_relations", "ep_multi_rel", "en", "rel_pair", "holdout_combo", "relation", "normal_gravity", 1, "A coiled spring supports the soapstone block slightly above the slate base."),
    (170, "multi_role_relations", "ep_multi_rel", "en", "rel_pair", "holdout_combo", "relation", "normal_gravity", 1, "The basket rests off-center across two unevenly spaced cedar beams."),
    (171, "multi_role_relations", "ep_multi_rel", "en", "rel_pair", "holdout_combo", "relation", "normal_gravity", 1, "Three wooden blocks form an arch spanning the gap beside the marble track."),
    (172, "multi_role_relations", "ep_multi_rel", "en", "rel_pair", "holdout_combo", "relation", "normal_gravity", 1, "A slender peg separates two rolling pucks moving in parallel lanes."),
    (173, "multi_role_relations", "ep_multi_rel", "en", "rel_pair", "holdout_combo", "relation", "normal_gravity", 1, "The mica sheet lies between the brass nut and the narrow velvet ledge."),
    (174, "multi_role_relations", "ep_multi_rel", "en", "rel_pair", "holdout_combo", "relation", "normal_gravity", 1, "A heavy cylinder rolls beside a stationary bottle without touching it."),
    (175, "multi_role_relations", "ep_multi_rel", "en", "rel_pair", "holdout_combo", "relation", "normal_gravity", 1, "Two opposing bumpers flank the center channel directly past the ramp lip."),

    # -------------------------------------------------------------------------
    # 176..199 (24): motion_order_delay — train_dev (176..187), holdout_episode (188..199)
    # -------------------------------------------------------------------------
    (176, "motion_order_delay", "ep_order_delay", "en", "order_motion", "train_dev", "motion", "normal_gravity", 1, "After a brief pause, the wooden toy car starts rolling down the ramp."),
    (177, "motion_order_delay", "ep_order_delay", "en", "order_motion", "train_dev", "motion", "normal_gravity", 1, "The marble rolls steadily, strikes the resting cube, and transfers its motion."),
    (178, "motion_order_delay", "ep_order_delay", "en", "order_motion", "train_dev", "motion", "normal_gravity", 1, "First the supporting block tilts slowly, then the glass bottle begins to slide."),
    (179, "motion_order_delay", "ep_order_delay", "en", "order_motion", "train_dev", "motion", "normal_gravity", 1, "The ball hesitates right on the lip of the shelf before finally dropping off."),
    (180, "motion_order_delay", "ep_order_delay", "en", "order_motion", "train_dev", "motion", "normal_gravity", 1, "A swinging pendulum passes through the lowest point and rises on the opposite side."),
    (181, "motion_order_delay", "ep_order_delay", "en", "order_motion", "train_dev", "motion", "normal_gravity", 1, "The rubber puck rebounds cleanly off the stone wall and glides backward."),
    (182, "motion_order_delay", "ep_order_delay", "en", "order_motion", "train_dev", "motion", "normal_gravity", 1, "Following a short delay, the second domino tips after the first strikes it."),
    (183, "motion_order_delay", "ep_order_delay", "en", "order_motion", "train_dev", "motion", "normal_gravity", 1, "The cylinder wobbles twice on its rim before settling flat onto the plank."),
    (184, "motion_order_delay", "ep_order_delay", "en", "order_motion", "train_dev", "motion", "normal_gravity", 1, "Once the wedge pulls away, the ball accelerates smoothly from rest."),
    (185, "motion_order_delay", "ep_order_delay", "en", "order_motion", "train_dev", "motion", "normal_gravity", 1, "The bouncing sphere drops lower on each successive rebound until it stills."),
    (186, "motion_order_delay", "ep_order_delay", "en", "order_motion", "train_dev", "motion", "normal_gravity", 1, "Before reaching the far edge, the rolling ring veers gently toward the bumper."),
    (187, "motion_order_delay", "ep_order_delay", "en", "order_motion", "train_dev", "motion", "normal_gravity", 1, "The toy car coasts past the marker, slows steadily, and stops on the mat."),
    (188, "motion_order_delay", "ep_order_delay", "en", "order_motion", "holdout_episode", "motion", "normal_gravity", 1, "After two quiet seconds, the tin canister tips sideways and rolls off."),
    (189, "motion_order_delay", "ep_order_delay", "en", "order_motion", "holdout_episode", "motion", "normal_gravity", 1, "The wooden puck glides into the curved track and loops back toward the start."),
    (190, "motion_order_delay", "ep_order_delay", "en", "order_motion", "holdout_episode", "motion", "normal_gravity", 1, "First the upper block shifts left, then the lower support gives way beneath it."),
    (191, "motion_order_delay", "ep_order_delay", "en", "order_motion", "holdout_episode", "motion", "normal_gravity", 1, "The spinning top slows down gradually, tilts into a wide wobble, and falls flat."),
    (192, "motion_order_delay", "ep_order_delay", "en", "order_motion", "holdout_episode", "motion", "normal_gravity", 1, "Following a delayed click, the latched gate opens and releases the waiting ball."),
    (193, "motion_order_delay", "ep_order_delay", "en", "order_motion", "holdout_episode", "motion", "normal_gravity", 1, "The brass nut slides down the tilted glass after overcoming brief initial sticking."),
    (194, "motion_order_delay", "ep_order_delay", "en", "order_motion", "holdout_episode", "motion", "normal_gravity", 1, "The coiled spring compresses under load and then snaps the light puck upward."),
    (195, "motion_order_delay", "ep_order_delay", "en", "order_motion", "holdout_episode", "motion", "normal_gravity", 1, "A chain of three spheres knocks the final sphere cleanly off the rail."),
    (196, "motion_order_delay", "ep_order_delay", "en", "order_motion", "holdout_episode", "motion", "normal_gravity", 1, "After hovering against the rim for a moment, the cork tumbles into the bowl."),
    (197, "motion_order_delay", "ep_order_delay", "en", "order_motion", "holdout_episode", "motion", "normal_gravity", 1, "The obsidian sphere drops slowly down the narrow ramp and strikes the felt stop."),
    (198, "motion_order_delay", "ep_order_delay", "en", "order_motion", "holdout_episode", "motion", "normal_gravity", 1, "Once the beam swings level, the rolling canister reverses direction gently."),
    (199, "motion_order_delay", "ep_order_delay", "en", "order_motion", "holdout_episode", "motion", "normal_gravity", 1, "The bell swings twice on its cord and gradually settles to rest at center."),

    # -------------------------------------------------------------------------
    # 200..223 (24): support_states — train_dev (200..211), holdout_combo (212..223)
    # -------------------------------------------------------------------------
    (200, "support_states", "ep_support_state", "en", "sup_solid", "train_dev", "support", "normal_gravity", 1, "A thick solid marble slab holds the heavy crate firmly with zero flexing."),
    (201, "support_states", "ep_support_state", "en", "sup_solid", "train_dev", "support", "normal_gravity", 1, "A bolted steel bracket supports the elevated wooden shelf rigidly."),
    (202, "support_states", "ep_support_state", "en", "sup_solid", "train_dev", "support", "normal_gravity", 1, "A wide concrete pedestal bears the copper weight cleanly without tipping."),
    (203, "support_states", "ep_support_state", "en", "sup_solid", "train_dev", "support", "normal_gravity", 1, "A solid oak block anchors the center of the plank firmly above the floor."),
    (204, "support_states", "ep_support_state", "en", "sup_flex", "train_dev", "support", "normal_gravity", 1, "A thin plastic ruler bows downward slightly beneath the steel bearing."),
    (205, "support_states", "ep_support_state", "en", "sup_flex", "train_dev", "support", "normal_gravity", 1, "A flexible foam bridge compresses unevenly when the toy car rolls over it."),
    (206, "support_states", "ep_support_state", "en", "sup_flex", "train_dev", "support", "normal_gravity", 1, "A narrow balsa slat creaks and bends sharply under the ceramic mug."),
    (207, "support_states", "ep_support_state", "en", "sup_flex", "train_dev", "support", "normal_gravity", 1, "A stretched fabric hammock sags into a shallow pocket around the ball."),
    (208, "support_states", "ep_support_state", "en", "sup_fail", "train_dev", "support", "normal_gravity", 1, "The wet cardboard strip tears suddenly down the middle and gives way."),
    (209, "support_states", "ep_support_state", "en", "sup_fail", "train_dev", "support", "normal_gravity", 1, "The tilted wooden prop slips sideways and stops supporting the upper plank."),
    (210, "support_states", "ep_support_state", "en", "sup_fail", "train_dev", "support", "normal_gravity", 1, "A brittle chalk rod snaps cleanly in half beneath the rolling cylinder."),
    (211, "support_states", "ep_support_state", "en", "sup_fail", "train_dev", "support", "normal_gravity", 1, "The narrow paper ledge folds straight downward under the copper weight."),
    (212, "support_states", "ep_support_state", "en", "sup_solid", "holdout_combo", "support", "normal_gravity", 1, "A forged bronze cradle holds the obsidian sphere steadily above the ramp."),
    (213, "support_states", "ep_support_state", "en", "sup_solid", "holdout_combo", "support", "normal_gravity", 1, "Two thick granite blocks support the slate beam evenly at both ends."),
    (214, "support_states", "ep_support_state", "en", "sup_solid", "holdout_combo", "support", "normal_gravity", 1, "A reinforced aluminum rail keeps the tin canister level without vibration."),
    (215, "support_states", "ep_support_state", "en", "sup_solid", "holdout_combo", "support", "normal_gravity", 1, "A dense cork block stabilizes the soapstone cube solidly on the bench."),
    (216, "support_states", "ep_support_state", "en", "sup_flex", "holdout_combo", "support", "normal_gravity", 1, "A thin mica strip curves elastically when the brass nut rests at midpoint."),
    (217, "support_states", "ep_support_state", "en", "sup_flex", "holdout_combo", "support", "normal_gravity", 1, "A woven reed mat dips gently beneath the porcelain bell and holds it."),
    (218, "support_states", "ep_support_state", "en", "sup_flex", "holdout_combo", "support", "normal_gravity", 1, "A rubberized mesh sheet stretches downward as the wooden puck rolls across."),
    (219, "support_states", "ep_support_state", "en", "sup_flex", "holdout_combo", "support", "normal_gravity", 1, "A shallow spring platform lowers noticeably under the heavy glass prism."),
    (220, "support_states", "ep_support_state", "en", "sup_fail", "holdout_combo", "support", "normal_gravity", 1, "A cracked clay shelf crumbles at the corner beneath the resting canister."),
    (221, "support_states", "ep_support_state", "en", "sup_fail", "holdout_combo", "support", "normal_gravity", 1, "A loose dowel slides out of the frame, dropping one end of the rail."),
    (222, "support_states", "ep_support_state", "en", "sup_fail", "holdout_combo", "support", "normal_gravity", 1, "A thin wax bar bends quickly until it collapses under the brass ring."),
    (223, "support_states", "ep_support_state", "en", "sup_fail", "holdout_combo", "support", "normal_gravity", 1, "The cantilevered straw beam buckles sideways and releases the small cork."),

    # -------------------------------------------------------------------------
    # 224..247 (24): occlusion_incomplete — train_dev (224..235), holdout_episode (236..247)
    # -------------------------------------------------------------------------
    (224, "occlusion_incomplete", "ep_occl_partial", "en", "occl_incomplete", "train_dev", "entity", "normal_gravity", 1, "Only the front half of the rolling red ball stays visible past the pillar edge."),
    (225, "occlusion_incomplete", "ep_occl_partial", "en", "occl_incomplete", "train_dev", "entity", "normal_gravity", 1, "A slatted wooden fence briefly hides the toy car between vertical gaps."),
    (226, "occlusion_incomplete", "ep_occl_partial", "en", "occl_incomplete", "train_dev", "entity", "normal_gravity", 1, "A dim lamp leaves the lower half of the glass vase hidden in deep shadow."),
    (227, "occlusion_incomplete", "ep_occl_partial", "en", "occl_incomplete", "train_dev", "entity", "normal_gravity", 1, "One camera frame drops out while the marble crosses the middle of the ramp."),
    (228, "occlusion_incomplete", "ep_occl_partial", "en", "occl_incomplete", "train_dev", "entity", "normal_gravity", 1, "Through frosted glass, the moving object appears only as a blurred gray patch."),
    (229, "occlusion_incomplete", "ep_occl_partial", "en", "occl_incomplete", "train_dev", "entity", "normal_gravity", 1, "The corner of a tall crate obscures whether a cushion sits beneath the ledge."),
    (230, "occlusion_incomplete", "ep_occl_partial", "en", "occl_incomplete", "train_dev", "entity", "normal_gravity", 1, "Two overlapping silhouettes make it hard to tell if the spheres collided."),
    (231, "occlusion_incomplete", "ep_occl_partial", "en", "occl_incomplete", "train_dev", "entity", "normal_gravity", 1, "A passing hand briefly blocks the view just as the wooden block starts tipping."),
    (232, "occlusion_incomplete", "ep_occl_partial", "en", "occl_incomplete", "train_dev", "entity", "normal_gravity", 1, "The object drifts outside the cropped right border of the sensor field."),
    (233, "occlusion_incomplete", "ep_occl_partial", "en", "occl_incomplete", "train_dev", "entity", "normal_gravity", 1, "Glare on the tabletop momentarily hides whether the ring is still resting there."),
    (234, "occlusion_incomplete", "ep_occl_partial", "en", "occl_incomplete", "train_dev", "entity", "normal_gravity", 1, "A narrow dark stripe across the lens conceals the point of support contact."),
    (235, "occlusion_incomplete", "ep_occl_partial", "en", "occl_incomplete", "train_dev", "entity", "normal_gravity", 1, "The soft shadow flickers so the observer cannot confirm whether motion stopped."),
    (236, "occlusion_incomplete", "ep_occl_partial", "en", "occl_incomplete", "holdout_episode", "entity", "normal_gravity", 1, "A translucent curtain obscures the upper half of the swinging brass bell."),
    (237, "occlusion_incomplete", "ep_occl_partial", "en", "occl_incomplete", "holdout_episode", "entity", "normal_gravity", 1, "Smoke haze dims the view while the tin canister rolls toward the far lip."),
    (238, "occlusion_incomplete", "ep_occl_partial", "en", "occl_incomplete", "holdout_episode", "entity", "normal_gravity", 1, "A diagonal shelf strut conceals the spring just before the puck launches."),
    (239, "occlusion_incomplete", "ep_occl_partial", "en", "occl_incomplete", "holdout_episode", "entity", "normal_gravity", 1, "Two consecutive missing frames leave the landing surface unobserved."),
    (240, "occlusion_incomplete", "ep_occl_partial", "en", "occl_incomplete", "holdout_episode", "entity", "normal_gravity", 1, "The edge of a velvet drape cuts across the resting obsidian sphere."),
    (241, "occlusion_incomplete", "ep_occl_partial", "en", "occl_incomplete", "holdout_episode", "entity", "normal_gravity", 1, "A faint mirror reflection briefly mimics a second cork float behind the bowl."),
    (242, "occlusion_incomplete", "ep_occl_partial", "en", "occl_incomplete", "holdout_episode", "entity", "normal_gravity", 1, "Heavy backlighting turns the falling prism into a dark uninformative outline."),
    (243, "occlusion_incomplete", "ep_occl_partial", "en", "occl_incomplete", "holdout_episode", "entity", "normal_gravity", 1, "The reed basket disappears completely behind the solid pillar for a second."),
    (244, "occlusion_incomplete", "ep_occl_partial", "en", "occl_incomplete", "holdout_episode", "entity", "normal_gravity", 1, "Low contrast hides whether the brass nut stayed stuck or slid slightly down."),
    (245, "occlusion_incomplete", "ep_occl_partial", "en", "occl_incomplete", "holdout_episode", "entity", "normal_gravity", 1, "A partial frame shift clips off the lower edge of the collapsing clay shelf."),
    (246, "occlusion_incomplete", "ep_occl_partial", "en", "occl_incomplete", "holdout_episode", "entity", "normal_gravity", 1, "A swinging cardboard flap hides the soapstone block at the moment of impact."),
    (247, "occlusion_incomplete", "ep_occl_partial", "en", "occl_incomplete", "holdout_episode", "entity", "normal_gravity", 1, "Only a muffled tapping sound hints at motion behind the opaque divider."),

    # -------------------------------------------------------------------------
    # 248..271 (24): reappearance_revision — train_dev (248..259), holdout_episode (260..271)
    # -------------------------------------------------------------------------
    (248, "reappearance_revision", "ep_reappear_rev", "en", "reappear_confirm", "train_dev", "entity", "normal_gravity", 1, "The opaque screen slides back and confirms the red ball stayed right where it rested."),
    (249, "reappearance_revision", "ep_reappear_rev", "en", "reappear_confirm", "train_dev", "entity", "normal_gravity", 1, "A second camera from the side shows the glass vase landed intact on the cushion."),
    (250, "reappearance_revision", "ep_reappear_rev", "en", "reappear_confirm", "train_dev", "entity", "normal_gravity", 1, "When the lights brighten, the shadow turns out to be empty floor with no rolling ball."),
    (251, "reappearance_revision", "ep_reappear_rev", "en", "reappear_confirm", "train_dev", "entity", "normal_gravity", 1, "The toy car reappears from behind the pillar shifted slightly toward the far edge."),
    (252, "reappearance_revision", "ep_reappear_rev", "en", "reappear_confirm", "train_dev", "entity", "normal_gravity", 1, "A side sensor confirms the wooden cube stayed solidly supported throughout the pause."),
    (253, "reappearance_revision", "ep_reappear_rev", "en", "reappear_confirm", "train_dev", "entity", "normal_gravity", 1, "After lifting the divider, the marble is visible resting against the brick wall."),
    (254, "reappearance_revision", "ep_reappear_rev", "en", "reappear_contradict", "train_dev", "entity", "normal_gravity", 1, "Correction from second angle: the cup did not fall; it stayed caught on the shelf lip."),
    (255, "reappearance_revision", "ep_reappear_rev", "en", "reappear_contradict", "train_dev", "entity", "normal_gravity", 1, "Revised report: the cardboard support cracked silently before the box disappeared."),
    (256, "reappearance_revision", "ep_reappear_rev", "en", "reappear_contradict", "train_dev", "entity", "normal_gravity", 1, "Closer inspection reveals the apparent second ball was only a reflection on glass."),
    (257, "reappearance_revision", "ep_reappear_rev", "en", "reappear_contradict", "train_dev", "entity", "normal_gravity", 1, "Correction: the rolling ring stopped halfway behind the screen instead of exiting."),
    (258, "reappearance_revision", "ep_reappear_rev", "en", "reappear_contradict", "train_dev", "entity", "normal_gravity", 1, "Late sensor check contradicts the earlier report: the vase actually shattered on tile."),
    (259, "reappearance_revision", "ep_reappear_rev", "en", "reappear_contradict", "train_dev", "entity", "normal_gravity", 1, "Updated side view shows the barrier had already moved aside before the push."),
    (260, "reappearance_revision", "ep_reappear_rev", "en", "reappear_confirm", "holdout_episode", "entity", "normal_gravity", 1, "Clearing the smoke confirms the tin canister rested safely against the felt bumper."),
    (261, "reappearance_revision", "ep_reappear_rev", "en", "reappear_confirm", "holdout_episode", "entity", "normal_gravity", 1, "The overhead view verifies the porcelain bell remained hanging unharmed above the mat."),
    (262, "reappearance_revision", "ep_reappear_rev", "en", "reappear_confirm", "holdout_episode", "entity", "normal_gravity", 1, "When the drape opens, the obsidian sphere sits quietly centered in the brass stand."),
    (263, "reappearance_revision", "ep_reappear_rev", "en", "reappear_confirm", "holdout_episode", "entity", "normal_gravity", 1, "A delayed side frame confirms the reed basket emerged cleanly past the pillar."),
    (264, "reappearance_revision", "ep_reappear_rev", "en", "reappear_confirm", "holdout_episode", "entity", "normal_gravity", 1, "The rear camera confirms the cork float never left the ceramic bowl."),
    (265, "reappearance_revision", "ep_reappear_rev", "en", "reappear_confirm", "holdout_episode", "entity", "normal_gravity", 1, "After the flap stops swinging, the soapstone block is seen intact on its pad."),
    (266, "reappearance_revision", "ep_reappear_rev", "en", "reappear_contradict", "holdout_episode", "entity", "normal_gravity", 1, "Correction from rear view: the brass nut actually slipped past the velvet edge."),
    (267, "reappearance_revision", "ep_reappear_rev", "en", "reappear_contradict", "holdout_episode", "entity", "normal_gravity", 1, "Revised sensor check: the hidden puck was stationary and not moving as reported."),
    (268, "reappearance_revision", "ep_reappear_rev", "en", "reappear_contradict", "holdout_episode", "entity", "normal_gravity", 1, "Late inspection contradicts the shadow cue: the spring never compressed at all."),
    (269, "reappearance_revision", "ep_reappear_rev", "en", "reappear_contradict", "holdout_episode", "entity", "normal_gravity", 1, "Correction: the clay shelf collapsed fully underneath the canister behind the strut."),
    (270, "reappearance_revision", "ep_reappear_rev", "en", "reappear_contradict", "holdout_episode", "entity", "normal_gravity", 1, "Updated camera shows the glass prism deflected left rather than straight down."),
    (271, "reappearance_revision", "ep_reappear_rev", "en", "reappear_contradict", "holdout_episode", "entity", "normal_gravity", 1, "Second observer reports the gate stayed latched despite the apparent clicking noise."),

    # -------------------------------------------------------------------------
    # 272..295 (24): regime_low_gravity — train_dev (272..279), holdout_regime (280..295)
    # -------------------------------------------------------------------------
    (272, "regime_low_gravity", "ep_low_g", "en", "low_g_ctx", "train_dev", "context", "low_gravity", 1, "Ambient indicator: low-gravity chamber active with slow drifting descent cues."),
    (273, "regime_low_gravity", "ep_low_g", "en", "low_g_ctx", "train_dev", "context", "low_gravity", 1, "Scene context: reduced gravity keeps dust motes suspended slowly in midair."),
    (274, "regime_low_gravity", "ep_low_g", "en", "low_g_motion", "train_dev", "motion", "low_gravity", 1, "After losing support in low gravity, the red ball drifts lazily downward."),
    (275, "regime_low_gravity", "ep_low_g", "en", "low_g_motion", "train_dev", "motion", "low_gravity", 1, "Under weak gravity, the pushed marble floats in a wide shallow arc across the room."),
    (276, "regime_low_gravity", "ep_low_g", "en", "low_g_motion", "train_dev", "motion", "low_gravity", 1, "The wooden cube lingers suspended in open air long after the plank pulls away."),
    (277, "regime_low_gravity", "ep_low_g", "en", "low_g_motion", "train_dev", "motion", "low_gravity", 1, "A gentle tap lifts the glass bottle slowly upward before it settles back down."),
    (278, "regime_low_gravity", "ep_low_g", "en", "low_g_outcome", "train_dev", "entity", "low_gravity", 1, "The ceramic cup touches the hard floor very gently in low gravity and stays intact."),
    (279, "regime_low_gravity", "ep_low_g", "en", "low_g_outcome", "train_dev", "entity", "low_gravity", 1, "The bouncing sphere rises almost back to its original shelf height after impact."),
    (280, "regime_low_gravity", "ep_low_g", "en", "low_g_ctx", "holdout_regime", "context", "low_gravity", 1, "Context cue: low-gravity warning ring glows steadily beside the test frame."),
    (281, "regime_low_gravity", "ep_low_g", "en", "low_g_ctx", "holdout_regime", "context", "low_gravity", 1, "Context cue: tiny paper shreds float almost effortlessly inside the enclosure."),
    (282, "regime_low_gravity", "ep_low_g", "en", "low_g_motion", "holdout_regime", "motion", "low_gravity", 1, "In low gravity, the tin canister glides off the rail and hangs near ceiling height."),
    (283, "regime_low_gravity", "ep_low_g", "en", "low_g_motion", "holdout_regime", "motion", "low_gravity", 1, "The unsupported cork float stays nearly motionless above the ceramic bowl."),
    (284, "regime_low_gravity", "ep_low_g", "en", "low_g_motion", "holdout_regime", "motion", "low_gravity", 1, "A slight nudge sends the porcelain bell drifting slowly across the entire room."),
    (285, "regime_low_gravity", "ep_low_g", "en", "low_g_motion", "holdout_regime", "motion", "low_gravity", 1, "The obsidian sphere sails in an extended slow arc far past the wooden bumper."),
    (286, "regime_low_gravity", "ep_low_g", "en", "low_g_motion", "holdout_regime", "motion", "low_gravity", 1, "Removing the wedge causes the soapstone block to settle downward at a crawl."),
    (287, "regime_low_gravity", "ep_low_g", "en", "low_g_motion", "holdout_regime", "motion", "low_gravity", 1, "The reed basket descends like a feather after the cedar beam slips away."),
    (288, "regime_low_gravity", "ep_low_g", "en", "low_g_outcome", "holdout_regime", "entity", "low_gravity", 1, "The fragile glass prism contacts the stone base slowly enough to avoid cracking."),
    (289, "regime_low_gravity", "ep_low_g", "en", "low_g_outcome", "holdout_regime", "entity", "low_gravity", 1, "The thin mica sheet gently buoys the brass nut without bending under low gravity."),
    (290, "regime_low_gravity", "ep_low_g", "en", "low_g_outcome", "holdout_regime", "entity", "low_gravity", 1, "In reduced gravity, the fragile cardboard strip easily supports the heavy block."),
    (291, "regime_low_gravity", "ep_low_g", "en", "low_g_outcome", "holdout_regime", "entity", "low_gravity", 1, "The wooden puck lifts clean off the ramp lip and travels straight through open air."),
    (292, "regime_low_gravity", "ep_low_g", "en", "low_g_outcome", "holdout_regime", "entity", "low_gravity", 1, "After bouncing softly, the brass ring rotates slowly in midair for several seconds."),
    (293, "regime_low_gravity", "ep_low_g", "en", "low_g_outcome", "holdout_regime", "entity", "low_gravity", 1, "The coiled spring launches the light cube high past the top of the shelf."),
    (294, "regime_low_gravity", "ep_low_g", "en", "low_g_outcome", "holdout_regime", "entity", "low_gravity", 1, "Two colliding marbles rebound lazily apart and remain airborne far longer than normal."),
    (295, "regime_low_gravity", "ep_low_g", "en", "low_g_outcome", "holdout_regime", "entity", "low_gravity", 1, "The pendulum swings back and forth far more slowly than under ordinary gravity."),

    # -------------------------------------------------------------------------
    # 296..319 (24): regime_high_friction_and_reverse — train_dev (296..303), holdout_regime (304..319)
    # -------------------------------------------------------------------------
    (296, "regime_high_friction_and_reverse", "ep_high_fric", "en", "hf_ctx", "train_dev", "context", "high_friction", 1, "Ambient indicator: coarse high-friction rubber surface covers the entire track."),
    (297, "regime_high_friction_and_reverse", "ep_high_fric", "en", "hf_motion", "train_dev", "motion", "high_friction", 1, "Pushed along the sticky track, the red ball halts abruptly after a short roll."),
    (298, "regime_high_friction_and_reverse", "ep_high_fric", "en", "hf_motion", "train_dev", "motion", "high_friction", 1, "Even on a tilted ramp, the wooden block grips tightly and refuses to slide."),
    (299, "regime_high_friction_and_reverse", "ep_high_fric", "en", "hf_outcome", "train_dev", "entity", "high_friction", 1, "The rolling marble loses speed immediately on the rough mat and never reaches the edge."),
    (300, "regime_high_friction_and_reverse", "ep_rev_g", "en", "rev_g_ctx", "train_dev", "context", "reverse_gravity", 1, "Ambient indicator: inverted gravity field pulls loose objects upward toward the ceiling."),
    (301, "regime_high_friction_and_reverse", "ep_rev_g", "en", "rev_g_motion", "train_dev", "motion", "reverse_gravity", 1, "Once unlatched in reverse gravity, the wooden cube rises steadily toward the ceiling."),
    (302, "regime_high_friction_and_reverse", "ep_rev_g", "en", "rev_g_motion", "train_dev", "motion", "reverse_gravity", 1, "The unsupported blue ball falls upward cleanly away from the flat tabletop."),
    (303, "regime_high_friction_and_reverse", "ep_rev_g", "en", "rev_g_outcome", "train_dev", "entity", "reverse_gravity", 1, "The rising sphere comes to rest softly pressed against the upper overhead pad."),
    (304, "regime_high_friction_and_reverse", "ep_high_fric", "en", "hf_ctx", "holdout_regime", "context", "high_friction", 1, "Context cue: dense felt grip strips line the inclined ramp from edge to edge."),
    (305, "regime_high_friction_and_reverse", "ep_high_fric", "en", "hf_ctx", "holdout_regime", "context", "high_friction", 1, "Context cue: tacky silicone coating slows every sliding object to a stop."),
    (306, "regime_high_friction_and_reverse", "ep_high_fric", "en", "hf_motion", "holdout_regime", "motion", "high_friction", 1, "Shoved firmly, the tin canister scrapes briefly and stops dead on the coarse lane."),
    (307, "regime_high_friction_and_reverse", "ep_high_fric", "en", "hf_motion", "holdout_regime", "motion", "high_friction", 1, "The brass nut stays pinned halfway down the steep sticky glass without slipping."),
    (308, "regime_high_friction_and_reverse", "ep_high_fric", "en", "hf_motion", "holdout_regime", "motion", "high_friction", 1, "High drag arrests the wooden puck well short of the open gap at the end."),
    (309, "regime_high_friction_and_reverse", "ep_high_fric", "en", "hf_motion", "holdout_regime", "motion", "high_friction", 1, "The toy car barely budges after a gentle push against the thick carpet resistance."),
    (310, "regime_high_friction_and_reverse", "ep_high_fric", "en", "hf_outcome", "holdout_regime", "entity", "high_friction", 1, "The soapstone block remains perched safely on the steep slope thanks to strong grip."),
    (311, "regime_high_friction_and_reverse", "ep_high_fric", "en", "hf_outcome", "holdout_regime", "entity", "high_friction", 1, "Because friction halted the obsidian sphere early, no collision ever occurred."),
    (312, "regime_high_friction_and_reverse", "ep_rev_g", "en", "rev_g_ctx", "holdout_regime", "context", "reverse_gravity", 1, "Context cue: upward gravity chevrons illuminate along the chamber walls."),
    (313, "regime_high_friction_and_reverse", "ep_rev_g", "en", "rev_g_ctx", "holdout_regime", "context", "reverse_gravity", 1, "Context cue: hanging cords point straight upward toward the top beam."),
    (314, "regime_high_friction_and_reverse", "ep_rev_g", "en", "rev_g_motion", "holdout_regime", "motion", "reverse_gravity", 1, "Released under inverted gravity, the cork float accelerates upward off the bench."),
    (315, "regime_high_friction_and_reverse", "ep_rev_g", "en", "rev_g_motion", "holdout_regime", "motion", "reverse_gravity", 1, "The porcelain bell swings upside down and rests against the ceiling bumper."),
    (316, "regime_high_friction_and_reverse", "ep_rev_g", "en", "rev_g_motion", "holdout_regime", "motion", "reverse_gravity", 1, "After the overhead brace lifts away, the heavy block rises vertically to the roof."),
    (317, "regime_high_friction_and_reverse", "ep_rev_g", "en", "rev_g_motion", "holdout_regime", "motion", "reverse_gravity", 1, "The glass prism floats straight upward past the shelf and taps the upper cushion."),
    (318, "regime_high_friction_and_reverse", "ep_rev_g", "en", "rev_g_outcome", "holdout_regime", "entity", "reverse_gravity", 1, "In reverse gravity, removing the floor plank has zero effect on the resting crate."),
    (319, "regime_high_friction_and_reverse", "ep_rev_g", "en", "rev_g_outcome", "holdout_regime", "entity", "reverse_gravity", 1, "The reed basket presses upward firmly beneath the upper cedar rail for support."),

    # -------------------------------------------------------------------------
    # 320..343 (24): depicted_vs_physical_rich — train_dev (320..331), holdout_combo (332..343)
    # -------------------------------------------------------------------------
    (320, "depicted_vs_physical_rich", "ep_dep_rich", "en", "depicted_rich", "train_dev", "entity", "normal_gravity", 2, "A wall-mounted monitor replays a looped video clip of a vase dropping onto tile."),
    (321, "depicted_vs_physical_rich", "ep_dep_rich", "en", "depicted_rich", "train_dev", "entity", "normal_gravity", 2, "A glossy magazine photograph shows a toy car speeding off a wooden ramp."),
    (322, "depicted_vs_physical_rich", "ep_dep_rich", "en", "depicted_rich", "train_dev", "entity", "normal_gravity", 2, "A chalk diagram on a blackboard sketches two balls colliding on a slope."),
    (323, "depicted_vs_physical_rich", "ep_dep_rich", "en", "depicted_rich", "train_dev", "entity", "normal_gravity", 2, "A mirror on the far wall reflects the image of a red sphere rolling sideways."),
    (324, "depicted_vs_physical_rich", "ep_dep_rich", "en", "depicted_rich", "train_dev", "entity", "normal_gravity", 2, "A projected slide shows a fragile glass cup perched above a stone floor."),
    (325, "depicted_vs_physical_rich", "ep_dep_rich", "en", "depicted_rich", "train_dev", "entity", "normal_gravity", 2, "An illustrated sticker on the box depicts a heavy block crushing cardboard."),
    (326, "depicted_vs_physical_rich", "ep_dep_rich", "en", "physical_rich", "train_dev", "entity", "normal_gravity", 1, "A physical glass vase on the actual shelf shifts slightly closer to the edge."),
    (327, "depicted_vs_physical_rich", "ep_dep_rich", "en", "physical_rich", "train_dev", "entity", "normal_gravity", 1, "The real wooden toy car in front of the camera rolls briskly down the oak ramp."),
    (328, "depicted_vs_physical_rich", "ep_dep_rich", "en", "physical_rich", "train_dev", "entity", "normal_gravity", 1, "Two solid steel spheres actually clack together on the tabletop inside the room."),
    (329, "depicted_vs_physical_rich", "ep_dep_rich", "en", "physical_rich", "train_dev", "entity", "normal_gravity", 1, "The real red rubber ball bounces physically off the concrete floor beside the bench."),
    (330, "depicted_vs_physical_rich", "ep_dep_rich", "en", "physical_rich", "train_dev", "entity", "normal_gravity", 1, "An actual ceramic cup rests directly on the real wooden edge above bare tile."),
    (331, "depicted_vs_physical_rich", "ep_dep_rich", "en", "physical_rich", "train_dev", "entity", "normal_gravity", 1, "The tangible iron block genuinely bends the real cardboard strip underneath it."),
    (332, "depicted_vs_physical_rich", "ep_dep_rich", "en", "depicted_rich", "holdout_combo", "entity", "normal_gravity", 2, "A tablet screen displays an animation of an obsidian sphere floating in space."),
    (333, "depicted_vs_physical_rich", "ep_dep_rich", "en", "depicted_rich", "holdout_combo", "entity", "normal_gravity", 2, "A framed polaroid captures a porcelain bell balanced above a velvet cushion."),
    (334, "depicted_vs_physical_rich", "ep_dep_rich", "en", "depicted_rich", "holdout_combo", "entity", "normal_gravity", 2, "A blueprint drawing outlines a reed basket bridging two cedar support beams."),
    (335, "depicted_vs_physical_rich", "ep_dep_rich", "en", "depicted_rich", "holdout_combo", "entity", "normal_gravity", 2, "A window reflection overlays a ghost image of a tin canister onto the empty desk."),
    (336, "depicted_vs_physical_rich", "ep_dep_rich", "en", "depicted_rich", "holdout_combo", "entity", "normal_gravity", 2, "A printed textbook figure shows a coiled spring launching a small cork upward."),
    (337, "depicted_vs_physical_rich", "ep_dep_rich", "en", "depicted_rich", "holdout_combo", "entity", "normal_gravity", 2, "A holographic preview renders a glass prism shattering on an imaginary floor."),
    (338, "depicted_vs_physical_rich", "ep_dep_rich", "en", "physical_rich", "holdout_combo", "entity", "normal_gravity", 1, "The actual obsidian sphere rests solidly inside the physical brass ring stand."),
    (339, "depicted_vs_physical_rich", "ep_dep_rich", "en", "physical_rich", "holdout_combo", "entity", "normal_gravity", 1, "The real porcelain bell hangs on a cord directly above the actual foam mat."),
    (340, "depicted_vs_physical_rich", "ep_dep_rich", "en", "physical_rich", "holdout_combo", "entity", "normal_gravity", 1, "A physical reed basket actually spans the gap between two real cedar beams."),
    (341, "depicted_vs_physical_rich", "ep_dep_rich", "en", "physical_rich", "holdout_combo", "entity", "normal_gravity", 1, "A tangible tin canister sits in real three-dimensional space on the steel rack."),
    (342, "depicted_vs_physical_rich", "ep_dep_rich", "en", "physical_rich", "holdout_combo", "entity", "normal_gravity", 1, "The real steel spring physically compresses and launches the cork float into air."),
    (343, "depicted_vs_physical_rich", "ep_dep_rich", "en", "physical_rich", "holdout_combo", "entity", "normal_gravity", 1, "An actual glass prism genuinely slides across the wooden shelf toward the edge."),

    # -------------------------------------------------------------------------
    # 344..367 (24): action_consequences_rich — train_dev (344..355), holdout_combo (356..367)
    # -------------------------------------------------------------------------
    (344, "action_consequences_rich", "ep_act_eff", "en", "act_push_eff", "train_dev", "action_effect", "normal_gravity", 1, "After being pushed gently, the heavy crate slides barely an inch and stops."),
    (345, "action_consequences_rich", "ep_act_eff", "en", "act_push_eff", "train_dev", "action_effect", "normal_gravity", 1, "After being pushed lightly, the smooth marble accelerates across the entire table."),
    (346, "action_consequences_rich", "ep_act_eff", "en", "act_lift_eff", "train_dev", "action_effect", "normal_gravity", 1, "Lifting the glass vase safely removes it from the flexing cardboard ledge."),
    (347, "action_consequences_rich", "ep_act_eff", "en", "act_lift_eff", "train_dev", "action_effect", "normal_gravity", 1, "Lifting the wedge frees the toy car to begin rolling down the smooth ramp."),
    (348, "action_consequences_rich", "ep_act_eff", "en", "act_rem_eff", "train_dev", "action_effect", "normal_gravity", 1, "Removing the oak prop drops the shelf corner and tips the cup onto the cushion."),
    (349, "action_consequences_rich", "ep_act_eff", "en", "act_rem_eff", "train_dev", "action_effect", "normal_gravity", 1, "Removing the barrier allows the rolling ring to continue smoothly off the track."),
    (350, "action_consequences_rich", "ep_act_eff", "en", "act_wait_eff", "train_dev", "action_effect", "normal_gravity", 1, "Waiting passively lets the balanced block stay undisturbed in stable equilibrium."),
    (351, "action_consequences_rich", "ep_act_eff", "en", "act_wait_eff", "train_dev", "action_effect", "normal_gravity", 1, "Waiting passively lets the flexing cardboard finally buckle beneath the steel cube."),
    (352, "action_consequences_rich", "ep_act_eff", "en", "act_insp_eff", "train_dev", "action_effect", "normal_gravity", 1, "Inspecting behind the screen reveals a sturdy solid cushion already in place."),
    (353, "action_consequences_rich", "ep_act_eff", "en", "act_insp_eff", "train_dev", "action_effect", "normal_gravity", 1, "Inspecting the shelf edge reveals a hairline crack right beneath the fragile vase."),
    (354, "action_consequences_rich", "ep_act_eff", "en", "act_prot_eff", "train_dev", "action_effect", "normal_gravity", 1, "Sliding a thick foam pad underneath catches the falling mug completely unharmed."),
    (355, "action_consequences_rich", "ep_act_eff", "en", "act_prot_eff", "train_dev", "action_effect", "normal_gravity", 1, "Placing a wooden lip at the edge stops the rolling ball safely before it drops."),
    (356, "action_consequences_rich", "ep_act_eff", "en", "act_push_eff", "holdout_combo", "action_effect", "high_friction", 1, "Pushing the brass nut along the tacky glass leaves it stalled just inches ahead."),
    (357, "action_consequences_rich", "ep_act_eff", "en", "act_push_eff", "holdout_combo", "action_effect", "low_gravity", 1, "A gentle push in low gravity floats the wooden puck cleanly past the far bumper."),
    (358, "action_consequences_rich", "ep_act_eff", "en", "act_lift_eff", "holdout_combo", "action_effect", "low_gravity", 1, "Lifting the porcelain bell lightly sends it drifting slowly upward to mid-room."),
    (359, "action_consequences_rich", "ep_act_eff", "en", "act_lift_eff", "holdout_combo", "action_effect", "normal_gravity", 1, "Lifting the loose dowel relieves tension so the reed basket settles safely flat."),
    (360, "action_consequences_rich", "ep_act_eff", "en", "act_rem_eff", "holdout_combo", "action_effect", "reverse_gravity", 1, "Removing the lower plank under inverted gravity leaves the soapstone block unmoved."),
    (361, "action_consequences_rich", "ep_act_eff", "en", "act_rem_eff", "holdout_combo", "action_effect", "low_gravity", 1, "Removing the support in weak gravity lets the glass prism drift lazily downward."),
    (362, "action_consequences_rich", "ep_act_eff", "en", "act_wait_eff", "holdout_combo", "action_effect", "high_friction", 1, "Waiting passively on the sticky slope keeps the tin canister pinned safely still."),
    (363, "action_consequences_rich", "ep_act_eff", "en", "act_wait_eff", "holdout_combo", "action_effect", "reverse_gravity", 1, "Waiting passively under inverted gravity lets the cork float rise to the ceiling pad."),
    (364, "action_consequences_rich", "ep_act_eff", "en", "act_insp_eff", "holdout_combo", "action_effect", "normal_gravity", 1, "Inspecting behind the frosted glass confirms the obsidian sphere stayed in its ring."),
    (365, "action_consequences_rich", "ep_act_eff", "en", "act_insp_eff", "holdout_combo", "action_effect", "normal_gravity", 1, "Inspecting the overhead rail confirms the magnet latch is still holding the canister."),
    (366, "action_consequences_rich", "ep_act_eff", "en", "act_prot_eff", "holdout_combo", "action_effect", "reverse_gravity", 1, "Installing a ceiling cushion intercepts the rising porcelain bell softly undamaged."),
    (367, "action_consequences_rich", "ep_act_eff", "en", "act_prot_eff", "holdout_combo", "action_effect", "normal_gravity", 1, "Adding a velvet bumper beside the ledge stops the spinning top from dropping off."),

    # -------------------------------------------------------------------------
    # 368..383 (16): holdout_novel_transfer_xling — holdout_xling (368..375), holdout_combo (376..383)
    # -------------------------------------------------------------------------
    # Concept C: floating support loss in low gravity (EN/ES/UK/JA)
    (368, "holdout_novel_transfer_xling", "ep_xling_lowg", "en", "xling_lowg", "holdout_xling", "motion", "low_gravity", 1, "In low gravity, the unsupported wooden cube floats slowly downward through the air."),
    (369, "holdout_novel_transfer_xling", "ep_xling_lowg", "es", "xling_lowg", "holdout_xling", "motion", "low_gravity", 1, "En baja gravedad, el cubo de madera sin soporte flota lentamente hacia abajo por el aire."),
    (370, "holdout_novel_transfer_xling", "ep_xling_lowg", "uk", "xling_lowg", "holdout_xling", "motion", "low_gravity", 1, "За слабкої гравітації дерев'яний кубик без опори повільно опускається в повітрі."),
    (371, "holdout_novel_transfer_xling", "ep_xling_lowg", "ja", "xling_lowg", "holdout_xling", "motion", "low_gravity", 1, "低重力では、支えのない木の立方体が空中をゆっくりと下へ漂う。"),

    # Concept D: sticky high-friction ramp halts rolling ball (EN/ES/UK/JA)
    (372, "holdout_novel_transfer_xling", "ep_xling_fric", "en", "xling_fric", "holdout_xling", "motion", "high_friction", 1, "The rolling ball stops abruptly on the rough high-friction ramp before reaching the edge."),
    (373, "holdout_novel_transfer_xling", "ep_xling_fric", "es", "xling_fric", "holdout_xling", "motion", "high_friction", 1, "La pelota rodante se detiene bruscamente en la rampa rugosa de alta fricción antes de llegar al borde."),
    (374, "holdout_novel_transfer_xling", "ep_xling_fric", "uk", "xling_fric", "holdout_xling", "motion", "high_friction", 1, "М'яч, що котиться, різко зупиняється на шорсткому пандусі з високим тертям ще до краю."),
    (375, "holdout_novel_transfer_xling", "ep_xling_fric", "ja", "xling_fric", "holdout_xling", "motion", "high_friction", 1, "転がるボールは端に達する前に高摩擦の粗い斜面で急に止まる。"),

    # Novel unseen object-support-regime combinations (376..383)
    (376, "holdout_novel_transfer_xling", "ep_novel_combo", "en", "novel_combo", "holdout_combo", "entity", "low_gravity", 1, "A glass prism balances effortlessly on a bent straw bridge inside the low-gravity box."),
    (377, "holdout_novel_transfer_xling", "ep_novel_combo", "en", "novel_combo", "holdout_combo", "entity", "reverse_gravity", 1, "A porcelain bell rests upside down beneath a wide felt pad in inverted gravity."),
    (378, "holdout_novel_transfer_xling", "ep_novel_combo", "en", "novel_combo", "holdout_combo", "entity", "high_friction", 1, "A heavy copper weight refuses to slide down a steep rubber-coated cedar ramp."),
    (379, "holdout_novel_transfer_xling", "ep_novel_combo", "en", "novel_combo", "holdout_combo", "entity", "low_gravity", 1, "A spinning top bounces softly off the ceiling bumper and drifts back toward center."),
    (380, "holdout_novel_transfer_xling", "ep_novel_combo", "en", "novel_combo", "holdout_combo", "entity", "reverse_gravity", 1, "A steel spring extends upward to press a tin canister firmly against the overhead beam."),
    (381, "holdout_novel_transfer_xling", "ep_novel_combo", "en", "novel_combo", "holdout_combo", "entity", "high_friction", 1, "A cork float catches quickly on the coarse wool strip and remains pinned sideways."),
    (382, "holdout_novel_transfer_xling", "ep_novel_combo", "en", "novel_combo", "holdout_combo", "entity", "normal_gravity", 1, "A depicted drawing of a falling sphere hangs still while a real marble drops past it."),
    (383, "holdout_novel_transfer_xling", "ep_novel_combo", "en", "novel_combo", "holdout_combo", "entity", "normal_gravity", 1, "A delayed side sensor confirms the hidden brass nut crossed into the soft foam tray."),
]

ALL_EVENTS: List[EventTuple] = _legacy_items() + C01_NEW_EVENTS
assert len(ALL_EVENTS) == 384, f"Expected 384 events, got {len(ALL_EVENTS)}"
for _i, _ev in enumerate(ALL_EVENTS):
    assert _ev[0] == _i, f"Event ID mismatch at index {_i}: got {_ev[0]}"


def write_fixture_bin(path: Path, emb: np.ndarray) -> None:
    n_items, src_dim = emb.shape
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(struct.pack("<II", n_items, src_dim))
        f.write(np.ascontiguousarray(emb, dtype=np.float32).tobytes())
        f.write(np.zeros(n_items, dtype=np.uint32).tobytes())


def knn_recall(emb_full: np.ndarray, dim: int, k: int = 5) -> float:
    ref = l2_norm_rows(emb_full)
    sub = l2_norm_rows(emb_full[:, :dim])
    sim_ref = ref @ ref.T
    sim_sub = sub @ sub.T
    n = ref.shape[0]
    np.fill_diagonal(sim_ref, -1e9)
    np.fill_diagonal(sim_sub, -1e9)
    hits = 0
    for i in range(n):
        top_ref = set(np.argpartition(-sim_ref[i], k)[:k].tolist())
        top_sub = set(np.argpartition(-sim_sub[i], k)[:k].tolist())
        hits += len(top_ref & top_sub)
    return round(hits / float(n * k), 4)


def compute_split_counts(events: List[EventTuple]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for ev in events:
        counts[ev[5]] = counts.get(ev[5], 0) + 1
    return counts


def compute_legacy_parity(emb: np.ndarray, legacy_bin: Path | None) -> Dict[str, Any]:
    if legacy_bin is None or not legacy_bin.is_file():
        return {"checked": False}
    raw = legacy_bin.read_bytes()
    n, d = struct.unpack_from("<II", raw, 0)
    if n != 128 or d != SRC_DIM:
        return {"checked": False, "reason": f"unexpected legacy dims {n}x{d}"}
    leg = np.frombuffer(raw, dtype="<f4", count=n * d, offset=8).reshape((n, d))
    dots = np.sum(l2_norm_rows(emb[:128]) * l2_norm_rows(leg), axis=1)
    return {
        "checked": True,
        "legacy_bin": str(legacy_bin),
        "legacy_sha256": sha256_file(legacy_bin),
        "min_cos_256d_or_768d": round(float(np.min(dots)), 6),
        "mean_cos_768d": round(float(np.mean(dots)), 6),
    }


def compute_cosine_margins(emb: np.ndarray) -> Dict[str, float]:
    sub = l2_norm_rows(emb[:, :256])
    sim = sub @ sub.T
    xling_same = []
    for grp in ("xling_fall", "xling_vase", "xling_lowg", "xling_fric"):
        idxs = [ev[0] for ev in ALL_EVENTS if ev[4] == grp]
        for a_i, a in enumerate(idxs):
            for b in idxs[a_i + 1:]:
                xling_same.append(float(sim[a, b]))
    same_grp = []
    diff_cat = []
    for i in range(len(ALL_EVENTS)):
        for j in range(i + 1, len(ALL_EVENTS)):
            if ALL_EVENTS[i][3] != "en" or ALL_EVENTS[j][3] != "en":
                continue
            if ALL_EVENTS[i][4] == ALL_EVENTS[j][4]:
                same_grp.append(float(sim[i, j]))
            elif ALL_EVENTS[i][1] != ALL_EVENTS[j][1]:
                diff_cat.append(float(sim[i, j]))
    m_xling = float(np.mean(xling_same)) if xling_same else 0.0
    m_same = float(np.mean(same_grp)) if same_grp else 0.0
    m_diff = float(np.mean(diff_cat)) if diff_cat else 0.0
    return {
        "xling_same_concept_256d": round(m_xling, 4),
        "same_concept_256d": round(m_same, 4),
        "unrelated_256d": round(m_diff, 4),
        "xling_margin_256d": round(m_xling - m_diff, 4),
        "within_vs_unrelated_margin_256d": round(m_same - m_diff, 4),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract V4 Campaign 01 developmental world EG2 fixture offline via MLX.")
    parser.add_argument("--snapshot-dir", type=Path, default=DEFAULT_SNAPSHOT_DIR)
    parser.add_argument("--legacy-bin", type=Path, default=Path.home() / "v4_scratch/fixtures/v4_world_eg2.bin")
    parser.add_argument("--out-bin", type=Path, default=Path.home() / "v4_scratch/campaign01/fixtures/v4_world_dev_c01_eg2.bin")
    parser.add_argument("--out-manifest", type=Path, default=None)
    args = parser.parse_args()

    texts = [ev[9] for ev in ALL_EVENTS]
    encoder = EG2MLXEncoder(snapshot_dir=args.snapshot_dir, prompt_prefix=PROMPT_PREFIX)

    def _progress(done: int, total: int, seq_len: int, raw_norm: float) -> None:
        if done % 32 == 0 or done == total:
            print(f"[EG2-MLX-C01] Encoded {done}/{total} (last L={seq_len}, raw_norm={raw_norm:.4f})")

    emb = encoder.encode_768(texts, progress_cb=_progress)
    if emb.shape != (len(ALL_EVENTS), SRC_DIM):
        raise RuntimeError(f"Unexpected embedding matrix shape: {emb.shape}")
    if not np.all(np.isfinite(emb)):
        raise RuntimeError("Non-finite values detected in output embeddings")
    norms = np.linalg.norm(emb, axis=1)
    max_norm_err = float(np.max(np.abs(norms - 1.0)))
    if max_norm_err > 1e-4:
        raise RuntimeError(f"Unit-norm violation: max |norm - 1| = {max_norm_err}")

    write_fixture_bin(args.out_bin, emb)
    bin_sha256 = sha256_file(args.out_bin)
    expected_bytes = 8 + len(ALL_EVENTS) * SRC_DIM * 4 + len(ALL_EVENTS) * 4
    actual_bytes = args.out_bin.stat().st_size
    if actual_bytes != expected_bytes:
        raise RuntimeError(f"Byte size mismatch: expected {expected_bytes}, got {actual_bytes}")

    r256 = knn_recall(emb, 256, 5)
    r128 = knn_recall(emb, 128, 5)
    r32 = knn_recall(emb, 32, 5)
    margins = compute_cosine_margins(emb)
    parity = compute_legacy_parity(emb, args.legacy_bin)
    split_counts = compute_split_counts(ALL_EVENTS)

    manifest = {
        "schema": "synaptic_continuum_v4_eg2_fixture_v2_c01",
        "model_id": MODEL_ID,
        "snapshot_rev": SNAPSHOT_REV,
        "prompt_profile": PROMPT_PROFILE,
        "prompt_prefix": PROMPT_PREFIX,
        "normalization": "L2_unit_sphere",
        "n_items": len(ALL_EVENTS),
        "n_legacy_items": 128,
        "n_new_c01_items": len(C01_NEW_EVENTS),
        "n_text": len(ALL_EVENTS),
        "n_image": 0,
        "src_dim": SRC_DIM,
        "binary_format": "uint32 n_items, uint32 src_dim, float32[n_items*src_dim], uint32 modality[n_items]",
        "binary_bytes": actual_bytes,
        "max_unit_norm_err": round(max_norm_err, 8),
        "matryoshka_knn5_recall_256d": r256,
        "matryoshka_knn5_recall_vs_768d": {
            "256d": r256,
            "128d": r128,
            "32d": r32,
        },
        "cosine_margins": margins,
        "legacy_128_parity": parity,
        "split_counts": split_counts,
        "split_ranges": {
            "legacy_128": [0, 127],
            "train_dev": {
                "object_variants_rest": [128, 139],
                "multi_role_relations": [152, 163],
                "motion_order_delay": [176, 187],
                "support_states": [200, 211],
                "occlusion_incomplete": [224, 235],
                "reappearance_revision": [248, 259],
                "regime_low_gravity": [272, 279],
                "regime_high_friction_and_reverse": [296, 303],
                "depicted_vs_physical_rich": [320, 331],
                "action_consequences_rich": [344, 355],
            },
            "holdout_episode": {
                "motion_order_delay": [188, 199],
                "occlusion_incomplete": [236, 247],
                "reappearance_revision": [260, 271],
            },
            "holdout_combo": {
                "object_variants_rest": [140, 151],
                "multi_role_relations": [164, 175],
                "support_states": [212, 223],
                "depicted_vs_physical_rich": [332, 343],
                "action_consequences_rich": [356, 367],
                "novel_combo": [376, 383],
            },
            "holdout_regime": {
                "regime_low_gravity": [280, 295],
                "regime_high_friction_and_reverse": [304, 319],
            },
            "holdout_xling": {
                "xling_lowg": [368, 371],
                "xling_fric": [372, 375],
            },
        },
        "fixture_bin": str(args.out_bin),
        "fixture_sha256": bin_sha256,
        "extractor": "src/continuum_v4/tools/extract_v4_world_dev_c01_eg2.py",
        "items": [
            {
                "id": ev[0],
                "category": ev[1],
                "episode_tag": ev[2],
                "lang": ev[3],
                "concept_group": ev[4],
                "split": ev[5],
                "role_hint": ev[6],
                "regime_tag": ev[7],
                "depicted": ev[8],
                "modality": 0,
                "text": ev[9],
            }
            for ev in ALL_EVENTS
        ],
    }

    print(json.dumps({k: v for k, v in manifest.items() if k != "items"}, indent=2))
    if args.out_manifest is not None:
        args.out_manifest.parent.mkdir(parents=True, exist_ok=True)
        args.out_manifest.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[EG2-MLX-C01] Wrote manifest to {args.out_manifest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
