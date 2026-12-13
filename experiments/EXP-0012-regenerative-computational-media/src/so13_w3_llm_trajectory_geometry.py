#!/usr/bin/env python3
"""
SO-13 Wave 3 Stage A: Nonlinguistic LLM Activation-Propagation & Trajectory Geometry Probe
==========================================================================================
Measures architecture-independent, nonlinguistic geometric invariants of hidden-state
trajectories across layers and sequential time inside frozen pretrained LLMs (zero runtime
text generation, zero token communication to the native organism).

Compares 4 dynamical regimes + temporally shuffled control:
  1. COHERENT_REASONING: multi-step causal/counterfactual/revision episodes
  2. INTERRUPTED_RESUME: trajectory A -> unrelated interrupter B -> return to A
  3. RUMINATION_LOOP:    degenerate repetitive attractor loop
  4. RANDOM_DRIFT:       unstructured high-entropy random token drift
  5. SHUFFLED_TIME:      exact same COHERENT_REASONING vectors, temporally permuted

Outputs a compact JSON with:
  - Per-layer propagation profile (residual update ratio, layer turning angle, participation ratio)
  - Temporal trajectory invariants at the selected semantic layer (step speed, turning angle,
    lag-1/lag-4/lag-12 autocorrelation, effective dimensionality, interruption resumption gain)
  - Fitted architecture-independent 6D TrajectoryShapePrior statistics for Wave 3 Stage B
    (both ORDERED and SHUFFLED_TIME controls).
"""

import argparse
import json
import math
import os
import time
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

COHERENT_EPISODES = [
    "A small metal cup rests near the narrow edge of a wooden table while a breeze pushes a curtain nearby. The breeze could nudge the cup sideways, or the heavy base could keep it steady. If the table vibrates when a door closes, the cup might slide and fall onto the tile floor, whereas on a rug it would land without breaking. Checking the weight of the cup resolves whether the breeze matters.",
    "Two water pipes feed a single garden tank from opposite walls, and the water level is rising slower than yesterday. Either the left valve is partly closed, or a small leak opened beneath the grass near the shed. Walking past the shed shows dry soil, which weakens the leak hypothesis and points back toward the left valve.",
    "A dark cloud moves rapidly across the valley while the air turns cool and still. Earlier this week a similar cloud passed without rain because the wind shifted east over the ridge. Now the wind is blowing north toward the hills, so rain is much more likely before dusk unless the pressure rises again.",
    "An unfinished bridge repair leaves a narrow plank across a shallow stream, and a heavy cart approaches from the lane. If the plank flexes under the front wheel, the cart could tip into the mud; alternatively, unloading two crates first reduces the load enough to cross safely. Testing one wheel gently reveals how much the plank bends.",
    "A lantern in the courtyard flickers every few seconds even though the glass shield is shut tightly. Perhaps the wick is nearly burned down, or the oil reservoir has water droplets at the bottom. Lifting the lantern shows plenty of clear oil, so trimming the charred wick is the better explanation.",
    "A stray dog pauses beside a half-open gate, looking first at a bowl on the porch and then at a bicycle leaning against the fence. Yesterday the bicycle clattered loudly when touched, startling the dog away. Today the dog circles wide around the bicycle before stepping cautiously toward the porch.",
    "Three ceramic jars sit on a high shelf, and one of them has a faint hairline crack along its rim. Picking it up by the rim could split the jar in half, whereas supporting the base with both hands keeps the stress away from the crack. Remembering a broken pitcher from last month changes how carefully it is handled.",
    "A radio in the workshop loses signal whenever the large saw starts spinning, then clears as soon as the motor coasts to a stop. That timing suggests electrical interference rather than a dead battery or a loose antenna wire. Moving the radio farther from the power cord tests whether the interference fades with distance.",
    "The oven timer rings while a pot on the stove begins to boil over and a phone vibrates on the counter. Turning down the stove burner takes two seconds and prevents a spill, while the phone message can wait until the kitchen is safe. Once the burner is low, attention returns cleanly to the oven and then the phone.",
    "A gardener notices yellow spots on the lower leaves of a potted fern near the bright window. Too much direct midday sun can scorch delicate fronds, though overwatering can also yellow the base. Feeling the dry soil rules out excess water and points to moving the pot into dappled shade.",
    "A cyclist hears a rhythmic clicking sound only when pedaling uphill in the lowest gear, never while coasting downhill. A bent wheel spoke would click even while coasting, whereas a misaligned chain derailleur clicks under pedaling tension. Inspecting the rear gear alignment confirms the tension hypothesis.",
    "A train arrives at the junction five minutes late while a connecting bus is scheduled to leave from the south platform. Running directly to the south exit might catch the bus if the driver waits for passengers, or checking the departure board first could reveal a second bus ten minutes later without risking a fall on wet stairs.",
]

INTERRUPTED_EPISODES = [
    "Tracing why the cellar door sticks in damp weather: the lower hinge looks straight, and the wooden frame swells near the threshold. Suddenly a loud delivery truck brakes sharply outside the front window, rattling the glass panes and drawing attention to the street. After the truck pulls away and the street grows quiet again, the swollen bottom edge of the cellar door still needs planing.",
    "Comparing two trails up the rocky ridge: the western path is steeper but shaded, while the eastern switchbacks are longer and exposed to wind. Suddenly a bright red kite snaps its string and tumbles across the meadow, scattering a flock of birds. Once the kite settles in the brush, the choice between the shaded western trail and the windy eastern switchbacks remains.",
    "Working out how to balance the two wooden shelves so the heavy books sit near the wall brackets rather than the unsupported center. Suddenly a kettle whistles loudly from the next room and steam curls through the doorway. After lifting the kettle off the heat, placing the heavy volumes directly over the wall brackets prevents the shelf from sagging.",
    "Checking whether the greenhouse vents should stay propped open overnight since the evening air feels mild right now. Suddenly a neighbor knocks at the side gate asking about a borrowed wrench. After handing over the wrench and latching the gate, the clear night sky suggests frost before dawn, so closing the greenhouse vents is safer.",
    "Estimating how much paint remains in the blue tin before starting the second coat on the porch railing. Suddenly a small cat leaps onto the freshly swept steps and paws at a rolling marble. After guiding the cat indoors, stirring the blue tin shows enough paint for the upper rail but not the posts.",
    "Sorting which brass keys belong to the garden padlock versus the basement cupboard by comparing the grooves along each blade. Suddenly the ceiling lamp dims briefly as the refrigerator compressor clicks on. Once the light steadies, the shorter grooved key matches the brass padlock.",
]

RUMINATION_EPISODES = [
    "The box is closed. The box is closed. The box is closed. The box is closed. The box is closed. The box is closed. The box is closed. The box is closed. The box is closed. The box is closed. The box is closed. The box is closed. The box is closed. The box is closed.",
    "Wait and check again, wait and check again, wait and check again, wait and check again, wait and check again, wait and check again, wait and check again, wait and check again, wait and check again, wait and check again, wait and check again.",
    "Left then right then left then right then left then right then left then right then left then right then left then right then left then right then left then right then left then right then left then right then left then right.",
    "Same signal, same signal, same signal, same signal, same signal, same signal, same signal, same signal, same signal, same signal, same signal, same signal, same signal, same signal, same signal, same signal, same signal, same signal.",
    "Nothing changed, nothing changed, nothing changed, nothing changed, nothing changed, nothing changed, nothing changed, nothing changed, nothing changed, nothing changed, nothing changed, nothing changed, nothing changed, nothing changed.",
    "Repeat step one, repeat step one, repeat step one, repeat step one, repeat step one, repeat step one, repeat step one, repeat step one, repeat step one, repeat step one, repeat step one, repeat step one, repeat step one, repeat step one.",
]

RANDOM_WORDS = [
    "marble", "velvet", "copper", "canyon", "pocket", "ladder", "violet", "anchor",
    "pebble", "lantern", "harbor", "thistle", "quartz", "feather", "compass", "orchard",
    "bucket", "glacier", "ribbon", "whistle", "kettle", "boulder", "meadow", "sparrow",
    "nickel", "timber", "pillow", "funnel", "cinder", "tunnel", "willow", "canvas",
    "button", "fountain", "gravel", "hinge", "jacket", "kernel", "lizard", "mitten",
]

def make_random_episodes(n=8, length=48, seed=13):
    rng = np.random.default_rng(seed)
    eps = []
    for _ in range(n):
        words = rng.choice(RANDOM_WORDS, size=length, replace=True)
        eps.append(" ".join(words) + ".")
    return eps


def participation_ratio(H: np.ndarray) -> float:
    """Effective dimensionality PR = (sum lam)^2 / sum(lam^2) of centered states [T, D]."""
    if H.shape[0] < 3:
        return 1.0
    Hc = H - H.mean(axis=0, keepdims=True)
    # Use Gram matrix [T, T] since T << D
    G = (Hc @ Hc.T) / max(1, H.shape[0] - 1)
    eigs = np.linalg.eigvalsh(G)
    eigs = np.maximum(0.0, eigs)
    s1 = float(eigs.sum())
    s2 = float((eigs * eigs).sum())
    return (s1 * s1 / s2) if s2 > 1e-12 else 1.0


def trajectory_invariants(H: np.ndarray) -> dict:
    """Compute architecture-independent geometric invariants of a trajectory H [T, D]."""
    T = H.shape[0]
    norms = np.linalg.norm(H, axis=1, keepdims=True) + 1e-8
    Hn = H / norms
    diffs = H[1:] - H[:-1]
    d_norms = np.linalg.norm(diffs, axis=1) + 1e-8
    # 1. Normalized step speed: ||h_t - h_{t-1}|| / ||h_t||
    step_speed = float(np.mean(d_norms / norms[1:, 0]))
    # 2. Step-to-step turning angle cosine: cos(dh_t, dh_{t-1})
    dn = diffs / d_norms[:, None]
    turn_cos = float(np.mean(np.sum(dn[1:] * dn[:-1], axis=1))) if T >= 3 else 0.0
    # 3. Multi-lag cosine autocorrelation C(lag)
    def lag_cos(lag):
        if T <= lag:
            return 0.0
        return float(np.mean(np.sum(Hn[lag:] * Hn[:-lag], axis=1)))
    c1 = lag_cos(1)
    c4 = lag_cos(4)
    c12 = lag_cos(12)
    # 4. Effective dimensionality (normalized by T so comparable across lengths)
    pr = participation_ratio(H)
    pr_norm = pr / max(1.0, float(T))
    # 5. Non-monotonic return index: C(12) - min(C(4), C(8)) or late-vs-mid similarity
    c8 = lag_cos(8)
    return {
        "step_speed": step_speed,
        "turn_cos": turn_cos,
        "lag1_cos": c1,
        "lag4_cos": c4,
        "lag8_cos": c8,
        "lag12_cos": c12,
        "eff_dim": pr,
        "eff_dim_norm": pr_norm,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default="Qwen/Qwen3-0.6B")
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--local-only", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    if args.device == "auto":
        if torch.cuda.is_available():
            device = "cuda:0"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    else:
        device = args.device

    print(f"[W3-StageA] Loading {args.model} on {device} (float32 on MPS, bfloat16 on CUDA)...")
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=args.local_only)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=dtype,
        local_files_only=args.local_only,
    ).to(device)
    model.eval()
    n_layers = model.config.num_hidden_layers
    d_model = model.config.hidden_size
    mid_layer = int(round(0.65 * n_layers))
    print(f"[W3-StageA] Loaded {args.model}: n_layers={n_layers}, d_model={d_model}, mid_layer={mid_layer}")

    regimes = {
        "COHERENT_REASONING": COHERENT_EPISODES,
        "INTERRUPTED_RESUME": INTERRUPTED_EPISODES,
        "RUMINATION_LOOP": RUMINATION_EPISODES,
        "RANDOM_DRIFT": make_random_episodes(8, 48, seed=13),
    }

    layer_profiles = {name: [] for name in regimes}
    mid_invariants = {name: [] for name in regimes}
    mid_invariants["SHUFFLED_TIME"] = []
    interrupt_resumption = []

    rng = np.random.default_rng(119300)

    with torch.no_grad():
        for rname, eps in regimes.items():
            for text in eps:
                inp = tok(text, return_tensors="pt").to(device)
                out = model(**inp, output_hidden_states=True, use_cache=False)
                # hidden_states: tuple of (n_layers + 1) tensors [1, T, D]
                hs = [h[0].float().cpu().numpy() for h in out.hidden_states]
                # Skip BOS/first 2 tokens to avoid initial sink artifact
                start = min(3, hs[0].shape[0] // 4)
                hs = [h[start:] for h in hs]

                # Layer-to-layer propagation profile
                l_prof = []
                prev_delta = None
                for l in range(1, len(hs)):
                    delta = hs[l] - hs[l - 1]
                    rel_upd = float(np.mean(np.linalg.norm(delta, axis=1) / (np.linalg.norm(hs[l - 1], axis=1) + 1e-8)))
                    l_turn = 0.0
                    if prev_delta is not None:
                        dn1 = delta / (np.linalg.norm(delta, axis=1, keepdims=True) + 1e-8)
                        dn0 = prev_delta / (np.linalg.norm(prev_delta, axis=1, keepdims=True) + 1e-8)
                        l_turn = float(np.mean(np.sum(dn1 * dn0, axis=1)))
                    prev_delta = delta
                    pr = participation_ratio(hs[l])
                    l_prof.append({"layer": l, "rel_update": rel_upd, "layer_turn_cos": l_turn, "eff_dim": pr})
                layer_profiles[rname].append(l_prof)

                # Temporal trajectory geometry at mid_layer
                H_mid = hs[mid_layer]
                inv = trajectory_invariants(H_mid)
                mid_invariants[rname].append(inv)

                # Temporally shuffled control on exact same COHERENT_REASONING vectors!
                if rname == "COHERENT_REASONING":
                    perm = rng.permutation(H_mid.shape[0])
                    mid_invariants["SHUFFLED_TIME"].append(trajectory_invariants(H_mid[perm]))

                # Interruption/resumption alignment check on INTERRUPTED_RESUME
                if rname == "INTERRUPTED_RESUME" and H_mid.shape[0] >= 24:
                    T = H_mid.shape[0]
                    # First third = initial thought A, middle third = interrupter B, final third = return to A
                    a_proto = H_mid[: T // 3].mean(axis=0)
                    a_proto /= (np.linalg.norm(a_proto) + 1e-8)
                    Hn = H_mid / (np.linalg.norm(H_mid, axis=1, keepdims=True) + 1e-8)
                    sims = Hn @ a_proto
                    mid_sim = float(np.mean(sims[T // 3 : (2 * T) // 3]))
                    late_sim = float(np.mean(sims[(2 * T) // 3 :]))
                    interrupt_resumption.append({
                        "mid_sim_during_interrupt": mid_sim,
                        "late_sim_post_interrupt": late_sim,
                        "resumption_gain": late_sim - mid_sim,
                    })

    # Aggregate summaries
    def agg_inv(lst):
        keys = lst[0].keys()
        return {k: {"mean": float(np.mean([x[k] for x in lst])), "std": float(np.std([x[k] for x in lst]))} for k in keys}

    summary = {k: agg_inv(v) for k, v in mid_invariants.items()}

    # Aggregate layer profile for COHERENT_REASONING vs RUMINATION_LOOP vs RANDOM_DRIFT
    layer_summary = {}
    for rname in regimes:
        n_l = len(layer_profiles[rname][0])
        ls = []
        for li in range(n_l):
            ls.append({
                "layer": li + 1,
                "rel_update": float(np.mean([ep[li]["rel_update"] for ep in layer_profiles[rname]])),
                "layer_turn_cos": float(np.mean([ep[li]["layer_turn_cos"] for ep in layer_profiles[rname]])),
                "eff_dim": float(np.mean([ep[li]["eff_dim"] for ep in layer_profiles[rname]])),
            })
        layer_summary[rname] = ls

    wall = time.time() - t0
    res = {
        "model": args.model,
        "device": device,
        "dtype": str(dtype),
        "n_layers": n_layers,
        "d_model": d_model,
        "mid_layer": mid_layer,
        "wall_sec": round(wall, 3),
        "temporal_invariants_mid_layer": summary,
        "interrupt_resumption_mid_layer": {
            "mean_mid_sim": float(np.mean([x["mid_sim_during_interrupt"] for x in interrupt_resumption])),
            "mean_late_sim": float(np.mean([x["late_sim_post_interrupt"] for x in interrupt_resumption])),
            "mean_resumption_gain": float(np.mean([x["resumption_gain"] for x in interrupt_resumption])),
        },
        "layer_propagation_summary": layer_summary,
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)

    print(f"\n=== Wave 3 Stage A: {args.model} ({device}, L={mid_layer}/{n_layers}, {wall:.2f}s) ===")
    for k in ["COHERENT_REASONING", "INTERRUPTED_RESUME", "SHUFFLED_TIME", "RUMINATION_LOOP", "RANDOM_DRIFT"]:
        s = summary[k]
        print(f"{k:20s} speed={s['step_speed']['mean']:.3f} turn={s['turn_cos']['mean']:+.3f} "
              f"C1={s['lag1_cos']['mean']:.3f} C4={s['lag4_cos']['mean']:.3f} C12={s['lag12_cos']['mean']:.3f} "
              f"PR={s['eff_dim']['mean']:.2f} (norm={s['eff_dim_norm']['mean']:.3f})")
    ir = res["interrupt_resumption_mid_layer"]
    print(f"INTERRUPTED_RESUME return: mid={ir['mean_mid_sim']:.3f} -> late={ir['mean_late_sim']:.3f} (gain={ir['mean_resumption_gain']:+.3f})")


if __name__ == "__main__":
    main()
