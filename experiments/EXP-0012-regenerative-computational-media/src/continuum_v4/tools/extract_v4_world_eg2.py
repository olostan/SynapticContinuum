#!/usr/bin/env python3
"""
SynapticContinuum V4 — Offline real EmbeddingGemma-2 developmental world fixture extractor.

Loads the ALREADY CACHED `mlx-community/embeddinggemma-2-8bit` snapshot strictly offline
(HF_HUB_OFFLINE=1, zero downloads) using pure MLX + safetensors + tokenizers on Apple Silicon
(`m5:~/code/SynapticContinuum/.venv/bin/python`).

Model architecture faithfully mirrors `transformers.models.embedding_gemma2.EmbeddingGemma2TextModel`
(bidirectional encoder, 24 layers, QKV RMSNorm with v_norm without scale, attention scaling=1.0,
projection-only PLE + PLE gate block, per-layer RoPE theta & head_dim, layer_scalar, final RMSNorm,
embedding_projection 512->768, mean pooling over tokens, L2 normalization).

Binary layout matches V3S `eg2_fixture.bin` identically:
  uint32  n_items
  uint32  src_dim (768)
  float32 embeddings[n_items * 768]   (L2-normalized unit sphere)
  uint32  modality[n_items]           (0 = text)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import struct
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

# Enforce strict offline mode before importing HuggingFace libraries.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

MODEL_ID = "mlx-community/embeddinggemma-2-8bit (google/embeddinggemma-2)"
SNAPSHOT_REV = "7505ef2f8ddef45efef6d060865f27989b3c9cec"
DEFAULT_SNAPSHOT_DIR = (
    Path.home()
    / ".cache/huggingface/hub/models--mlx-community--embeddinggemma-2-8bit/snapshots"
    / SNAPSHOT_REV
)
PROMPT_PREFIX = "task: sentence similarity | query: "
PROMPT_PROFILE = "STS: 'task: sentence similarity | query: '"
SRC_DIM = 768

# Curated, reproducible 128-item V4 developmental physical-world curriculum.
# Each tuple: (id, category, episode_tag, lang, concept_group, text)
WORLD_EVENTS: List[Tuple[int, str, str, str, str, str]] = [
    # 0..7: ball_on_table
    (0, "ball_on_table", "ep_support_rest", "en", "ball_table", "A red rubber ball rests motionless on top of a flat wooden table."),
    (1, "ball_on_table", "ep_support_rest", "en", "ball_table", "A small blue ball sits steadily in the center of a sturdy table."),
    (2, "ball_on_table", "ep_support_rest", "en", "ball_table", "A shiny metal sphere balances calmly on a horizontal tabletop."),
    (3, "ball_on_table", "ep_support_rest", "en", "ball_table", "A heavy bowling ball stays still on the left side of a wooden bench."),
    (4, "ball_on_table", "ep_support_rest", "en", "ball_table", "A striped ball rests near the front edge of a kitchen table."),
    (5, "ball_on_table", "ep_support_rest", "en", "ball_table", "A tennis ball lies quietly on a level stone slab."),
    (6, "ball_on_table", "ep_support_rest", "en", "ball_table", "A glass marble sits motionless inside a shallow depression on a desk."),
    (7, "ball_on_table", "ep_support_rest", "en", "ball_table", "A bright orange ball rests directly above a solid tabletop surface."),

    # 8..15: ball_rolling
    (8, "ball_rolling", "ep_motion_roll", "en", "ball_roll", "A red ball rolls smoothly from left to right across the wooden floor."),
    (9, "ball_rolling", "ep_motion_roll", "en", "ball_roll", "A blue sphere rolls forward at steady speed along a flat table."),
    (10, "ball_rolling", "ep_motion_roll", "en", "ball_roll", "A heavy ball accelerates gently downward along a tilted wooden ramp."),
    (11, "ball_rolling", "ep_motion_roll", "en", "ball_roll", "A small marble speeds across the smooth surface toward the far edge."),
    (12, "ball_rolling", "ep_motion_roll", "en", "ball_roll", "A tennis ball glides across the hallway floor after being pushed."),
    (13, "ball_rolling", "ep_motion_roll", "en", "ball_roll", "A rubber ball rolls diagonally past a stationary wooden block."),
    (14, "ball_rolling", "ep_motion_roll", "en", "ball_roll", "A yellow ball rolls steadily toward an open gap at the end of the track."),
    (15, "ball_rolling", "ep_motion_roll", "en", "ball_roll", "A steel bearing rolls smoothly straight ahead down a narrow groove."),

    # 16..23: ball_falling
    (16, "ball_falling", "ep_gravity_drop", "en", "ball_fall", "The rolling ball crosses the table edge and falls downward toward the floor."),
    (17, "ball_falling", "ep_gravity_drop", "en", "ball_fall", "A red ball drops straight down after losing support beneath it."),
    (18, "ball_falling", "ep_gravity_drop", "en", "ball_fall", "A small sphere slips off the shelf and plunges through open air."),
    (19, "ball_falling", "ep_gravity_drop", "en", "ball_fall", "The ball leaves the edge of the ramp and arcs downward under gravity."),
    (20, "ball_falling", "ep_gravity_drop", "en", "ball_fall", "A heavy ball plummets vertically from an elevated platform toward the ground."),
    (21, "ball_falling", "ep_gravity_drop", "en", "ball_fall", "After the block moves aside, the unsupported ball begins to fall."),
    (22, "ball_falling", "ep_gravity_drop", "en", "ball_fall", "A glass marble tumbles off the lip of the desk and drops quickly."),
    (23, "ball_falling", "ep_gravity_drop", "en", "ball_fall", "The orange ball falls freely through the empty space beneath the table."),

    # 24..31: ball_caught_stopped
    (24, "ball_caught_stopped", "ep_halt_arrest", "en", "ball_stop", "An open hand reaches out and catches the falling ball in midair."),
    (25, "ball_caught_stopped", "ep_halt_arrest", "en", "ball_stop", "The rolling ball strikes a solid brick wall and comes to a sudden stop."),
    (26, "ball_caught_stopped", "ep_halt_arrest", "en", "ball_stop", "A soft cushion absorbs the falling ball and halts its downward motion."),
    (27, "ball_caught_stopped", "ep_halt_arrest", "en", "ball_stop", "A wooden barrier blocks the track and stops the rolling marble completely."),
    (28, "ball_caught_stopped", "ep_halt_arrest", "en", "ball_stop", "A person catches the red rubber ball softly before it touches the floor."),
    (29, "ball_caught_stopped", "ep_halt_arrest", "en", "ball_stop", "Friction on the thick carpet slows the rolling ball until it rests still."),
    (30, "ball_caught_stopped", "ep_halt_arrest", "en", "ball_stop", "The ball bumps gently against a heavy cube and stops moving."),
    (31, "ball_caught_stopped", "ep_halt_arrest", "en", "ball_stop", "A raised lip along the table edge stops the ball from falling off."),

    # 32..39: ball_occluded
    (32, "ball_occluded", "ep_occlusion", "en", "ball_hidden", "The rolling ball passes behind an opaque cardboard screen and disappears from view."),
    (33, "ball_occluded", "ep_occlusion", "en", "ball_hidden", "A solid wooden divider blocks the camera view of the resting red ball."),
    (34, "ball_occluded", "ep_occlusion", "en", "ball_hidden", "A dark cloth curtain drops in front of the table, hiding the blue sphere."),
    (35, "ball_occluded", "ep_occlusion", "en", "ball_hidden", "The marble rolls into a covered tunnel where it is no longer visible."),
    (36, "ball_occluded", "ep_occlusion", "en", "ball_hidden", "An inverted opaque box is lowered over the ball, concealing it completely."),
    (37, "ball_occluded", "ep_occlusion", "en", "ball_hidden", "The ball moves behind a wide vertical pillar and stays out of sight."),
    (38, "ball_occluded", "ep_occlusion", "en", "ball_hidden", "A tall stack of books hides the yellow ball sitting on the desk behind it."),
    (39, "ball_occluded", "ep_occlusion", "en", "ball_hidden", "The object continues behind the opaque barrier unseen by the observer."),

    # 40..47: ball_reappearing
    (40, "ball_reappearing", "ep_reappearance", "en", "ball_reveal", "The red ball emerges from the far side of the opaque screen into full view."),
    (41, "ball_reappearing", "ep_reappearance", "en", "ball_reveal", "The wooden divider is lifted away, revealing the same ball still sitting there."),
    (42, "ball_reappearing", "ep_reappearance", "en", "ball_reveal", "The blue sphere exits the dark tunnel and continues rolling across the table."),
    (43, "ball_reappearing", "ep_reappearance", "en", "ball_reveal", "A hand lifts the opaque box to uncover the ball resting underneath."),
    (44, "ball_reappearing", "ep_reappearance", "en", "ball_reveal", "The curtain swings open and the stationary marble becomes visible again."),
    (45, "ball_reappearing", "ep_reappearance", "en", "ball_reveal", "The rolling ball reappears on the right side of the pillar after a brief delay."),
    (46, "ball_reappearing", "ep_reappearance", "en", "ball_reveal", "The camera moves sideways around the screen, bringing the hidden ball back into sight."),
    (47, "ball_reappearing", "ep_reappearance", "en", "ball_reveal", "The orange ball peeks out and rolls clearly back into the lit region."),

    # 48..57: objects_elevated_support
    (48, "objects_elevated_support", "ep_elevated_obj", "en", "elevated_obj", "A bright red wooden cube sits squarely on top of a high shelf."),
    (49, "objects_elevated_support", "ep_elevated_obj", "en", "elevated_obj", "A heavy rectangular wooden block balances on a raised stool."),
    (50, "objects_elevated_support", "ep_elevated_obj", "en", "elevated_obj", "A tall transparent glass vase rests delicately on a narrow ledge."),
    (51, "objects_elevated_support", "ep_elevated_obj", "en", "elevated_obj", "A thin ceramic teacup stands near the corner of an elevated counter."),
    (52, "objects_elevated_support", "ep_elevated_obj", "en", "elevated_obj", "A small furry creature perches alertly on top of a tall bookcase."),
    (53, "objects_elevated_support", "ep_elevated_obj", "en", "elevated_obj", "A tiny wooden figurine stands upright on a suspended bridge."),
    (54, "objects_elevated_support", "ep_elevated_obj", "en", "elevated_obj", "A stacked tower of two red cubes rests stably on a pedestal."),
    (55, "objects_elevated_support", "ep_elevated_obj", "en", "elevated_obj", "A delicate glass ornament sits close to the edge of a high table."),
    (56, "objects_elevated_support", "ep_elevated_obj", "en", "elevated_obj", "A small sleeping kitten curls safely on a raised window ledge."),
    (57, "objects_elevated_support", "ep_elevated_obj", "en", "elevated_obj", "A painted wooden cylinder stands vertically on an elevated wooden plank."),

    # 58..67: fragile_vs_soft_landing
    (58, "fragile_vs_soft_landing", "ep_impact_outcome", "en", "fragile_break", "The falling glass vase hits the hard concrete floor and shatters into sharp pieces."),
    (59, "fragile_vs_soft_landing", "ep_impact_outcome", "en", "fragile_break", "A ceramic cup drops onto stone tiles and cracks apart on impact."),
    (60, "fragile_vs_soft_landing", "ep_impact_outcome", "en", "fragile_break", "A thin glass bottle falls from the table and breaks noisily onto bare wood."),
    (61, "fragile_vs_soft_landing", "ep_impact_outcome", "en", "fragile_break", "The delicate ornament strikes the hard ground and splinters immediately."),
    (62, "fragile_vs_soft_landing", "ep_impact_outcome", "en", "fragile_break", "A porcelain plate slips off the counter and smashes into fragments below."),
    (63, "fragile_vs_soft_landing", "ep_impact_outcome", "en", "soft_land", "The falling glass vase lands safely on a thick plush cushion without breaking."),
    (64, "fragile_vs_soft_landing", "ep_impact_outcome", "en", "soft_land", "A ceramic cup drops gently onto a soft foam mat and stays completely intact."),
    (65, "fragile_vs_soft_landing", "ep_impact_outcome", "en", "soft_land", "A small creature hops down onto a deep padded pillow and lands unharmed."),
    (66, "fragile_vs_soft_landing", "ep_impact_outcome", "en", "soft_land", "The falling red cube sinks softly into a pile of folded blankets."),
    (67, "fragile_vs_soft_landing", "ep_impact_outcome", "en", "soft_land", "A fragile glass sphere bounces lightly onto a thick sponge pad undamaged."),

    # 68..77: solid_vs_fragile_support
    (68, "solid_vs_fragile_support", "ep_support_strength", "en", "solid_support", "A heavy wooden block rests firmly on a thick solid oak table that does not bend."),
    (69, "solid_vs_fragile_support", "ep_support_strength", "en", "solid_support", "A steel cube sits stably on a sturdy reinforced stone pedestal."),
    (70, "solid_vs_fragile_support", "ep_support_strength", "en", "solid_support", "A thick iron bar safely supports a stack of heavy bricks above the floor."),
    (71, "solid_vs_fragile_support", "ep_support_strength", "en", "solid_support", "A broad hardwood beam holds a red ball without sagging or vibrating."),
    (72, "solid_vs_fragile_support", "ep_support_strength", "en", "solid_support", "A strong rigid shelf easily bears the weight of a glass vase and books."),
    (73, "solid_vs_fragile_support", "ep_support_strength", "en", "fragile_support", "A heavy block presses down on a thin sheet of paper that bends and tears."),
    (74, "solid_vs_fragile_support", "ep_support_strength", "en", "fragile_support", "A stone weight sits on flimsy wet cardboard that collapses underneath it."),
    (75, "solid_vs_fragile_support", "ep_support_strength", "en", "fragile_support", "A fragile balsa bridge sags sharply beneath the heavy rolling sphere."),
    (76, "solid_vs_fragile_support", "ep_support_strength", "en", "fragile_support", "A thin brittle glass pane cracks under the weight of a heavy wooden crate."),
    (77, "solid_vs_fragile_support", "ep_support_strength", "en", "fragile_support", "A narrow foam strip buckles sideways when the cube is placed on top of it."),

    # 78..87: depicted_vs_live
    (78, "depicted_vs_live", "ep_depicted_vs_live", "en", "depicted", "A printed photograph of a red ball resting on a table hangs flat on the wall."),
    (79, "depicted_vs_live", "ep_depicted_vs_live", "en", "depicted", "A pencil drawing shows a glass vase falling toward a tiled floor in a notebook."),
    (80, "depicted_vs_live", "ep_depicted_vs_live", "en", "depicted", "A framed painting depicts a small kitten perched on a wooden windowsill."),
    (81, "depicted_vs_live", "ep_depicted_vs_live", "en", "depicted", "A flat poster illustrates a wooden block balanced on a thin cardboard bridge."),
    (82, "depicted_vs_live", "ep_depicted_vs_live", "en", "depicted", "A cartoon sketch on paper shows a blue sphere rolling behind a curtain."),
    (83, "depicted_vs_live", "ep_depicted_vs_live", "en", "live_scene", "A real physical red ball rolls across the actual wooden table inside this room."),
    (84, "depicted_vs_live", "ep_depicted_vs_live", "en", "live_scene", "A real glass vase stands on the physical shelf right in front of the observer."),
    (85, "depicted_vs_live", "ep_depicted_vs_live", "en", "live_scene", "A live small creature shifts its weight and steps cautiously along the ledge."),
    (86, "depicted_vs_live", "ep_depicted_vs_live", "en", "live_scene", "An actual heavy cube sits in three-dimensional space on the wooden bench."),
    (87, "depicted_vs_live", "ep_depicted_vs_live", "en", "live_scene", "The real blue ball in the room drops when the physical support is moved away."),

    # 88..99: actions
    (88, "actions", "ep_action_push", "en", "action_push", "Action: gently push the red ball sideways toward the open edge of the table."),
    (89, "actions", "ep_action_push", "en", "action_push", "Action: shove the wooden block forward along the smooth tabletop."),
    (90, "actions", "ep_action_lift", "en", "action_lift", "Action: carefully lift the glass vase upward off the narrow shelf."),
    (91, "actions", "ep_action_lift", "en", "action_lift", "Action: pick up the small creature gently and place it safely on the floor."),
    (92, "actions", "ep_action_remove", "en", "action_remove", "Action: pull the supporting plank out from underneath the resting red cube."),
    (93, "actions", "ep_action_remove", "en", "action_remove", "Action: remove the wooden wedge holding the ball steady on the inclined ramp."),
    (94, "actions", "ep_action_wait", "en", "action_wait", "Action: wait quietly without touching the scene and observe what happens next."),
    (95, "actions", "ep_action_wait", "en", "action_wait", "Action: pause and let the rolling ball continue on its own path undisturbed."),
    (96, "actions", "ep_action_inspect", "en", "action_inspect", "Action: look closely behind the opaque screen to verify whether the ball is still there."),
    (97, "actions", "ep_action_inspect", "en", "action_inspect", "Action: inspect the fragile cardboard support carefully before placing any weight on it."),
    (98, "actions", "ep_action_protect", "en", "action_protect", "Action: slide a thick soft cushion onto the floor directly below the glass vase."),
    (99, "actions", "ep_action_protect", "en", "action_protect", "Action: place a sturdy barrier near the edge to prevent the ball from rolling off."),

    # 100..105: reversed_motion
    (100, "reversed_motion", "ep_reversed", "en", "reversed", "Played in reverse, the ball rises upward from the floor back onto the table edge."),
    (101, "reversed_motion", "ep_reversed", "en", "reversed", "Moving backward along its track, the rolling marble returns to its starting point."),
    (102, "reversed_motion", "ep_reversed", "en", "reversed", "In reversed time, shattered glass fragments assemble smoothly back into an intact vase."),
    (103, "reversed_motion", "ep_reversed", "en", "reversed", "The wooden cube travels backward from the cushion up onto the high shelf."),
    (104, "reversed_motion", "ep_reversed", "en", "reversed", "The ball rolls uphill spontaneously against gravity without being pushed."),
    (105, "reversed_motion", "ep_reversed", "en", "reversed", "A falling sphere reverses direction in midair and floats back to the waiting hand."),

    # 106..111: stationary_resting
    (106, "stationary_resting", "ep_still", "en", "stationary", "All objects on the table remain completely still and unchanged over time."),
    (107, "stationary_resting", "ep_still", "en", "stationary", "A heavy stone cube sits quietly on a flat floor with zero motion."),
    (108, "stationary_resting", "ep_still", "en", "stationary", "The empty room is quiet and nothing moves across the wooden tabletop."),
    (109, "stationary_resting", "ep_still", "en", "stationary", "Two blocks rest side by side in stable equilibrium on the stone bench."),
    (110, "stationary_resting", "ep_still", "en", "stationary", "The thick cushion lies flat and undisturbed beneath the sturdy wooden table."),
    (111, "stationary_resting", "ep_still", "en", "stationary", "A closed opaque screen stands upright and motionless at the center of the desk."),

    # 112..117: ambiguous_shadows
    (112, "ambiguous_shadows", "ep_ambiguity", "en", "ambiguous", "A dark rounded shadow moves across the floor, resembling a rolling ball."),
    (113, "ambiguous_shadows", "ep_ambiguity", "en", "ambiguous", "A blurry silhouette appears briefly behind a translucent frosted glass screen."),
    (114, "ambiguous_shadows", "ep_ambiguity", "en", "ambiguous", "A dim reflection on the polished tabletop mimics the shape of a glass vase."),
    (115, "ambiguous_shadows", "ep_ambiguity", "en", "ambiguous", "An uncertain gray shape shifts slowly at the edge of the poorly lit room."),
    (116, "ambiguous_shadows", "ep_ambiguity", "en", "ambiguous", "Two overlapping shadows make it unclear whether one or two blocks sit behind the divider."),
    (117, "ambiguous_shadows", "ep_ambiguity", "en", "ambiguous", "A faint flickering shadow on the wall could be a passing hand or an object."),

    # 118..127: multilingual parallel pairs (2 concepts x 4 languages = 8 + 2 extra? Wait: 118..125 = 8, let's do 2 full 4-lang groups = 8 + 2 more? No, keep 128 total!)
    # 118..121: Concept A (ball rolling off table and falling) in EN/ES/UK/JA
    (118, "multilingual", "ep_xling_fall", "en", "xling_fall", "A red ball rolls off the edge of the wooden table and falls to the floor."),
    (119, "multilingual", "ep_xling_fall", "es", "xling_fall", "Una pelota roja rueda por el borde de la mesa de madera y cae al suelo."),
    (120, "multilingual", "ep_xling_fall", "uk", "xling_fall", "Червоний м'яч скочується з краю дерев'яного столу і падає на підлогу."),
    (121, "multilingual", "ep_xling_fall", "ja", "xling_fall", "赤いボールが木のテーブルの端から転がり落ちて床に落ちる。"),

    # 122..125: Concept B (glass vase lands safely on soft cushion) in EN/ES/UK/JA
    (122, "multilingual", "ep_xling_vase", "en", "xling_vase", "A fragile glass vase lands safely on a soft cushion without breaking."),
    (123, "multilingual", "ep_xling_vase", "es", "xling_vase", "Un frágil jarrón de vidrio cae suavemente sobre un cojín blando sin romperse."),
    (124, "multilingual", "ep_xling_vase", "uk", "xling_vase", "Крихка скляна ваза безпечно приземляється на м'яку подушку і не розбивається."),
    (125, "multilingual", "ep_xling_vase", "ja", "xling_vase", "壊れやすいガラスの花瓶が柔らかいクッションの上に割れずに安全に着地する。"),

    # 126..127: 2 additional live/contrast items to total exactly 128
    (126, "ball_occluded", "ep_xling_occl", "en", "xling_occl", "The wooden ball sits quietly hidden behind the solid cardboard screen."),
    (127, "ball_reappearing", "ep_xling_occl", "en", "xling_occl", "The cardboard screen slides aside and the hidden wooden ball becomes visible."),
]

assert len(WORLD_EVENTS) == 128, f"Expected 128 events, got {len(WORLD_EVENTS)}"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_eg2_text_embeddings_mlx(snapshot_dir: Path, texts: List[str]) -> np.ndarray:
    """Run exact EmbeddingGemma2TextModel forward pass in MLX from local cached 8-bit safetensors."""
    import mlx.core as mx
    from tokenizers import Tokenizer

    cfg_path = snapshot_dir / "config.json"
    tok_path = snapshot_dir / "tokenizer.json"
    weights_path = snapshot_dir / "model.safetensors"

    for p in (cfg_path, tok_path, weights_path):
        if not p.is_file():
            raise FileNotFoundError(f"Missing cached snapshot file: {p}")

    full_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    tcfg = full_cfg["text_config"]
    qcfg = full_cfg.get("quantization") or full_cfg.get("quantization_config") or {}
    q_bits = int(qcfg.get("bits", 8))
    q_group = int(qcfg.get("group_size", 64))
    q_mode = str(qcfg.get("mode", "affine"))

    hidden_size = int(tcfg["hidden_size"])
    num_layers = int(tcfg["num_hidden_layers"])
    num_attn_heads = int(tcfg["num_attention_heads"])
    default_head_dim = int(tcfg["head_dim"])
    default_kv_heads = int(tcfg["num_key_value_heads"])
    hidden_ple = int(tcfg["hidden_size_per_layer_input"])
    rms_eps = float(tcfg["rms_norm_eps"])
    layer_types = list(tcfg["layer_types"])
    per_layer_cfg = tcfg.get("per_layer_config", {})
    rope_params = tcfg["rope_parameters"]
    embed_dim = int(tcfg["embedding_dim"])
    embed_scale = math.sqrt(float(hidden_size))
    ple_scale = float(hidden_size) ** -0.5

    tokenizer = Tokenizer.from_file(str(tok_path))

    raw_weights = mx.load(str(weights_path))
    lm_w: Dict[str, mx.array] = {
        k[len("language_model."):]: v
        for k, v in raw_weights.items()
        if k.startswith("language_model.")
    }
    del raw_weights

    def get_linear_weight(prefix: str) -> mx.array:
        wk = f"{prefix}.weight"
        sk = f"{prefix}.scales"
        bk = f"{prefix}.biases"
        w = lm_w[wk]
        if sk in lm_w:
            b = lm_w.get(bk)
            w = mx.dequantize(w, lm_w[sk], b, group_size=q_group, bits=q_bits, mode=q_mode)
        return w.astype(mx.float32)

    def linear(x: mx.array, prefix: str) -> mx.array:
        return x @ get_linear_weight(prefix).T

    def rms_norm(x: mx.array, weight_key: str | None) -> mx.array:
        xf = x.astype(mx.float32)
        ms = mx.mean(xf * xf, axis=-1, keepdims=True) + rms_eps
        y = xf * mx.rsqrt(ms)
        if weight_key is not None:
            y = y * lm_w[weight_key].astype(mx.float32)
        return y

    def gelu_tanh(x: mx.array) -> mx.array:
        return 0.5 * x * (1.0 + mx.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x * x * x)))

    def rotate_half(x: mx.array) -> mx.array:
        half = x.shape[-1] // 2
        return mx.concatenate([-x[..., half:], x[..., :half]], axis=-1)

    def rope_cos_sin(seq_len: int, head_dim: int, theta: float) -> Tuple[mx.array, mx.array]:
        idx = mx.arange(0, head_dim, 2, dtype=mx.float32)
        inv_freq = 1.0 / (theta ** (idx / float(head_dim)))
        pos = mx.arange(0, seq_len, dtype=mx.float32)
        freqs = pos[:, None] * inv_freq[None, :]
        emb = mx.concatenate([freqs, freqs], axis=-1)
        return mx.cos(emb)[None, None, :, :], mx.sin(emb)[None, None, :, :]

    # Dequantize embed_tokens once (CPU/GPU unified memory on M5 Pro is tiny: ~500 MiB fp32 -> keep quantized & lookup rows!)
    et_w = lm_w["embed_tokens.weight"]
    et_s = lm_w.get("embed_tokens.scales")
    et_b = lm_w.get("embed_tokens.biases")

    def embed_lookup(ids: List[int]) -> mx.array:
        idx = mx.array(ids, dtype=mx.int32)
        if et_s is not None:
            row_w = mx.take(et_w, idx, axis=0)
            row_s = mx.take(et_s, idx, axis=0)
            row_b = mx.take(et_b, idx, axis=0) if et_b is not None else None
            emb = mx.dequantize(row_w, row_s, row_b, group_size=q_group, bits=q_bits, mode=q_mode)
        else:
            emb = mx.take(et_w, idx, axis=0)
        return (emb.astype(mx.float32) * embed_scale)[None, :, :]  # [1, L, H]

    # Pre-dequantize non-embedding projection weights once for fast extraction.
    print(f"[EG2-MLX] Loaded {len(lm_w)} language_model tensors from {weights_path.name}")
    cached_w: Dict[str, mx.array] = {}
    for k in list(lm_w.keys()):
        if k.startswith("embed_tokens."):
            continue
        if k.endswith(".weight"):
            prefix = k[:-len(".weight")]
            if f"{prefix}.scales" in lm_w:
                cached_w[prefix] = mx.dequantize(
                    lm_w[k],
                    lm_w[f"{prefix}.scales"],
                    lm_w.get(f"{prefix}.biases"),
                    group_size=q_group,
                    bits=q_bits,
                    mode=q_mode,
                ).astype(mx.float32)
                mx.eval(cached_w[prefix])
            else:
                cached_w[prefix] = lm_w[k].astype(mx.float32)

    def lin(x: mx.array, prefix: str) -> mx.array:
        return x @ cached_w[prefix].T

    def rmn(x: mx.array, weight_prefix: str | None) -> mx.array:
        xf = x.astype(mx.float32)
        ms = mx.mean(xf * xf, axis=-1, keepdims=True) + rms_eps
        y = xf * mx.rsqrt(ms)
        if weight_prefix is not None:
            y = y * cached_w[weight_prefix]
        return y

    out_vecs: List[np.ndarray] = []
    for i, text in enumerate(texts):
        prompted = PROMPT_PREFIX + text
        enc = tokenizer.encode(prompted, add_special_tokens=True)
        ids = enc.ids
        L = len(ids)

        h = embed_lookup(ids)  # [1, L, 512]
        # Projection-only PLE
        ple_all = lin(h, "ple.per_layer_model_projection") * ple_scale
        ple_all = ple_all.reshape(1, L, num_layers, hidden_ple)
        ple_all = rmn(ple_all, "ple.per_layer_projection_norm")

        rope_cache: Dict[Tuple[int, float], Tuple[mx.array, mx.array]] = {}

        for li in range(num_layers):
            ltype = layer_types[li]
            plc = per_layer_cfg.get(f"{li:02d}", {})
            hdim = int(plc.get("head_dim", default_head_dim))
            kv_heads = int(plc.get("num_key_value_heads", default_kv_heads))
            n_rep = num_attn_heads // kv_heads
            theta = float(rope_params[ltype]["rope_theta"])
            if (hdim, theta) not in rope_cache:
                rope_cache[(hdim, theta)] = rope_cos_sin(L, hdim, theta)
            cos, sin = rope_cache[(hdim, theta)]

            p = f"layers.{li}"
            # Self-attention (bidirectional, scaling=1.0, q/k/v RMSNorm)
            res = h
            x = rmn(h, f"{p}.input_layernorm")
            q = lin(x, f"{p}.self_attn.q_proj").reshape(1, L, num_attn_heads, hdim).transpose(0, 2, 1, 3)
            k = lin(x, f"{p}.self_attn.k_proj").reshape(1, L, kv_heads, hdim).transpose(0, 2, 1, 3)
            v = lin(x, f"{p}.self_attn.v_proj").reshape(1, L, kv_heads, hdim).transpose(0, 2, 1, 3)

            q = rmn(q, f"{p}.self_attn.q_norm")
            k = rmn(k, f"{p}.self_attn.k_norm")
            v = rmn(v, None)  # v_norm has with_scale=False

            q = (q * cos) + (rotate_half(q) * sin)
            k = (k * cos) + (rotate_half(k) * sin)

            if n_rep > 1:
                k = mx.repeat(k, n_rep, axis=1)
                v = mx.repeat(v, n_rep, axis=1)

            # scaling = 1.0 (exact match to EmbeddingGemma2Attention)
            attn_logits = mx.matmul(q, k.transpose(0, 1, 3, 2))
            attn_w = mx.softmax(attn_logits, axis=-1)
            attn_out = mx.matmul(attn_w, v).transpose(0, 2, 1, 3).reshape(1, L, num_attn_heads * hdim)
            attn_out = lin(attn_out, f"{p}.self_attn.o_proj")
            attn_out = rmn(attn_out, f"{p}.post_attention_layernorm")
            h = res + attn_out

            # MLP
            res = h
            x = rmn(h, f"{p}.pre_feedforward_layernorm")
            x = lin(gelu_tanh(lin(x, f"{p}.mlp.gate_proj")) * lin(x, f"{p}.mlp.up_proj"), f"{p}.mlp.down_proj")
            x = rmn(x, f"{p}.post_feedforward_layernorm")
            h = res + x

            # PLE block
            res = h
            pli = ple_all[:, :, li, :]
            px = gelu_tanh(lin(h, f"{p}.ple_block.per_layer_input_gate")) * pli
            px = lin(px, f"{p}.ple_block.per_layer_projection")
            px = rmn(px, f"{p}.ple_block.post_per_layer_input_norm")
            h = res + px

            # Layer scalar
            ls = lm_w[f"{p}.layer_scalar"].astype(mx.float32)
            h = h * ls

        h = rmn(h, "norm")
        h = lin(h, "embedding_projection")  # [1, L, 768]
        pooled = mx.mean(h, axis=1)[0]  # [768]
        mx.eval(pooled)
        vec = np.array(pooled, dtype=np.float32)
        if vec.shape != (embed_dim,) or not np.all(np.isfinite(vec)):
            raise RuntimeError(f"Non-finite or bad-shape embedding at item {i}: shape={vec.shape}")
        norm = float(np.linalg.norm(vec))
        if norm < 1e-8:
            raise RuntimeError(f"Zero-norm embedding at item {i}")
        out_vecs.append(vec / norm)
        if (i + 1) % 32 == 0 or (i + 1) == len(texts):
            print(f"[EG2-MLX] Encoded {i + 1}/{len(texts)} (last L={L}, raw_norm={norm:.4f})")

    return np.stack(out_vecs, axis=0).astype(np.float32)


def l2_norm_rows(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.maximum(norms, 1e-12)).astype(np.float32)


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


def compute_cosine_margins(emb: np.ndarray) -> Dict[str, float]:
    sub = l2_norm_rows(emb[:, :256])
    sim = sub @ sub.T
    xling_same = []
    for grp in ("xling_fall", "xling_vase"):
        idxs = [ev[0] for ev in WORLD_EVENTS if ev[4] == grp]
        for a_i, a in enumerate(idxs):
            for b in idxs[a_i + 1:]:
                xling_same.append(float(sim[a, b]))
    same_cat = []
    diff_cat = []
    for i in range(len(WORLD_EVENTS)):
        for j in range(i + 1, len(WORLD_EVENTS)):
            if WORLD_EVENTS[i][1] == "multilingual" or WORLD_EVENTS[j][1] == "multilingual":
                continue
            if WORLD_EVENTS[i][4] == WORLD_EVENTS[j][4]:
                same_cat.append(float(sim[i, j]))
            elif WORLD_EVENTS[i][1] != WORLD_EVENTS[j][1]:
                diff_cat.append(float(sim[i, j]))

    mean_xling = float(np.mean(xling_same)) if xling_same else 0.0
    mean_same = float(np.mean(same_cat)) if same_cat else 0.0
    mean_diff = float(np.mean(diff_cat)) if diff_cat else 0.0
    return {
        "xling_same_concept_256d": round(mean_xling, 4),
        "same_concept_256d": round(mean_same, 4),
        "unrelated_256d": round(mean_diff, 4),
        "xling_margin_256d": round(mean_xling - mean_diff, 4),
        "within_vs_unrelated_margin_256d": round(mean_same - mean_diff, 4),
    }


def write_fixture_bin(path: Path, emb: np.ndarray) -> None:
    n_items, src_dim = emb.shape
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(struct.pack("<II", n_items, src_dim))
        f.write(np.ascontiguousarray(emb, dtype=np.float32).tobytes())
        f.write(np.zeros(n_items, dtype=np.uint32).tobytes())


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract V4 developmental world EG2 fixture offline via MLX.")
    parser.add_argument("--snapshot-dir", type=Path, default=DEFAULT_SNAPSHOT_DIR)
    parser.add_argument("--out-bin", type=Path, default=Path.home() / "v4_scratch/fixtures/v4_world_eg2.bin")
    parser.add_argument("--out-manifest", type=Path, default=None)
    args = parser.parse_args()

    texts = [ev[5] for ev in WORLD_EVENTS]
    emb = load_eg2_text_embeddings_mlx(args.snapshot_dir, texts)

    if emb.shape != (len(WORLD_EVENTS), SRC_DIM):
        raise RuntimeError(f"Unexpected embedding matrix shape: {emb.shape}")
    if not np.all(np.isfinite(emb)):
        raise RuntimeError("Non-finite values detected in output embeddings")
    norms = np.linalg.norm(emb, axis=1)
    max_norm_err = float(np.max(np.abs(norms - 1.0)))
    if max_norm_err > 1e-4:
        raise RuntimeError(f"Unit-norm violation: max |norm - 1| = {max_norm_err}")

    write_fixture_bin(args.out_bin, emb)
    bin_sha256 = sha256_file(args.out_bin)
    expected_bytes = 8 + len(WORLD_EVENTS) * SRC_DIM * 4 + len(WORLD_EVENTS) * 4
    actual_bytes = args.out_bin.stat().st_size
    if actual_bytes != expected_bytes:
        raise RuntimeError(f"Byte size mismatch: expected {expected_bytes}, got {actual_bytes}")

    r256 = knn_recall(emb, 256, 5)
    r128 = knn_recall(emb, 128, 5)
    r32 = knn_recall(emb, 32, 5)
    margins = compute_cosine_margins(emb)

    manifest = {
        "schema": "synaptic_continuum_v4_eg2_fixture_v1",
        "model_id": MODEL_ID,
        "snapshot_rev": SNAPSHOT_REV,
        "prompt_profile": PROMPT_PROFILE,
        "prompt_prefix": PROMPT_PREFIX,
        "normalization": "L2_unit_sphere",
        "n_items": len(WORLD_EVENTS),
        "n_text": len(WORLD_EVENTS),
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
        "fixture_bin": str(args.out_bin),
        "fixture_sha256": bin_sha256,
        "extractor": "src/continuum_v4/tools/extract_v4_world_eg2.py",
        "items": [
            {
                "id": ev[0],
                "category": ev[1],
                "episode_tag": ev[2],
                "lang": ev[3],
                "concept_group": ev[4],
                "modality": 0,
                "text": ev[5],
            }
            for ev in WORLD_EVENTS
        ],
    }

    print(json.dumps({k: v for k, v in manifest.items() if k != "items"}, indent=2))
    if args.out_manifest is not None:
        args.out_manifest.parent.mkdir(parents=True, exist_ok=True)
        args.out_manifest.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[EG2-MLX] Wrote manifest to {args.out_manifest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
