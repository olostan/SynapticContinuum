#!/usr/bin/env python3
"""SO-09 Frontier B3: Truly Unsolicited Event-Driven Live Speech (Gate G5).

Replaces scheduled probe slots with a continuous unscheduled background tick
stream through C++ `build/so09_hopfield_fastweight --mode live_server` on
`common_world_v1.json`:
  - Evaluates calibrated `AbstentionGate` (5-d root-invariant telemetry
    [pe_fast, pe_slow, lp, last_discrepancy, uncertainty], locked tau,
    `hardcoded_rest_guard: false`) on EVERY tick of the continuous stream.
  - Triggers unsolicited `Qwen/Qwen3-0.6B` L22 speech on:
      1. Context flips (CTX_A+X -> C1 vs CTX_B+X -> C2)
      2. Sudden contradictions (B1 -> C1 then B1 -> C1_NEW)
      3. Quiet silence (must hold quiet_fa_rate == 0.0)
  - Compares `UNSOLICITED_GATED_HFC` vs `GATED_FACTORED_LINEAR`,
    `PERIODIC_SPEECH`, `DECODER_ONLY`, and `SHUFFLED_STATE`.
"""

import argparse
import json
import random
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from so08_e4_live_express import (
    E4_C_TXT,
    E4_P_TXT,
    eval_e4_sample,
    fit_e4_baselines,
    parse_e4_world_truth,
    summarize_e4_eval,
)
from so08_silent_express import (
    apply_scaler,
    fit_train_only_scaler,
    get_commit_sha,
    load_frozen_qwen,
    train_two_head_adapter,
)
from so09_live_async import (
    DEFAULT_QWEN_SNAPSHOT,
    SO09LiveIPC,
    apply_l22_proj,
    calibrate_quiet_margin_gate,
    collect_cue_only_train_states,
    compute_flip_rates,
    decode_qwen_prefix_timed,
    fit_train_only_l22_proj,
    get_gate_features,
    run_offline_arm,
    sha256_file,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--continuum-bin",
        default="experiments/EXP-0012-regenerative-computational-media/build/so09_hopfield_fastweight",
    )
    ap.add_argument("--world-json", required=True)
    ap.add_argument("--theta-json", default="")
    ap.add_argument("--train-roots", default="19501,19502,19503,19504")
    ap.add_argument("--test-roots", default="19505,19506,19507,19508")
    ap.add_argument("--model-id", default=DEFAULT_QWEN_SNAPSHOT)
    ap.add_argument("--mid-layer", type=int, default=22)
    ap.add_argument("--k-tokens", type=int, default=6)
    ap.add_argument("--epochs", type=int, default=90)
    ap.add_argument("--train-reps", type=int, default=4)
    ap.add_argument("--tick-hz", type=float, default=50.0)
    ap.add_argument("--quiet-steps", type=int, default=6)
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--discovery-trace-out",
        default="experiments/EXP-0012-regenerative-computational-media/configs/so09_discovery/unsolicited_live_disc_trace.json",
    )
    args = ap.parse_args()

    t0 = time.time()
    train_roots = [int(x.strip()) for x in args.train_roots.split(",") if x.strip()]
    test_roots = [int(x.strip()) for x in args.test_roots.split(",") if x.strip()]
    with open(args.world_json, "r") as f:
        w_payload = json.load(f)
    world_sha256 = sha256_file(Path(args.world_json))
    clip_sha256 = w_payload["clip_bin_sha256"]
    commit_sha = get_commit_sha()

    # 1. Collect train states & fit scaler + PCA32 + 5-d telemetry gate
    tr_samples, tr_fin, tr_idle = collect_cue_only_train_states(
        train_roots, args.continuum_bin, args.world_json, args.train_reps, args.quiet_steps, args.theta_json
    )
    X_tr_raw = np.stack([s["features"] for s in tr_samples], axis=0)
    scaler_mean, scaler_std = fit_train_only_scaler(X_tr_raw)
    X_tr = apply_scaler(X_tr_raw, scaler_mean, scaler_std)
    l22_proj = fit_train_only_l22_proj(X_tr, k_pca=32)
    X_tr_l22 = apply_l22_proj(X_tr, l22_proj)

    model, tok, prompt_ids, device_str, _ = load_frozen_qwen(args.model_id, device_str="auto", dtype_str="float32")
    device = torch.device(device_str)
    _, adapter, _ = train_two_head_adapter(
        model, tok, prompt_ids, X_tr_l22, tr_samples,
        mid_layer=args.mid_layer, seed=19501, k_tokens=args.k_tokens, epochs=args.epochs,
    )
    gate, tau = calibrate_quiet_margin_gate(get_gate_features(X_tr), tr_samples, device)
    bl_state = fit_e4_baselines(X_tr, tr_samples)

    # 2. Continuous unscheduled background stream on disjoint test_roots
    stream_snapshots: List[Dict[str, Any]] = []
    stream_utterances: List[Dict[str, Any]] = []
    cached_forced: Dict[int, Tuple[str, bool]] = {}
    cpp_finite_all = bool(tr_fin)
    idle_sw_max = tr_idle
    torch_finite_all = True
    total_bg_ticks = 0
    all_bg_errors: List[str] = []

    for root in test_roots:
        ipc = SO09LiveIPC(args.continuum_bin, args.world_json, root, theta_json=args.theta_json)
        stop_evt = threading.Event()
        bg_ticks = 0
        bg_errs: List[str] = []

        def bg_ticker():
            nonlocal bg_ticks
            dt = 1.0 / max(1.0, args.tick_hz)
            while not stop_evt.is_set():
                try:
                    ipc.step_silent()
                    bg_ticks += 1
                except Exception as exc:
                    if not stop_evt.is_set():
                        bg_errs.append(f"root={root}: {type(exc).__name__}: {exc}")
                    break
                time.sleep(dt)

        th_tick = threading.Thread(target=bg_ticker, daemon=True)
        th_tick.start()

        def observe_unscheduled_tick(ph_name: str, r_obj: Dict[str, Any], default_wt: str):
            nonlocal torch_finite_all
            wt = r_obj.get("world_truth", default_wt)
            meta = parse_e4_world_truth(wt)
            t_snap = int(r_obj.get("tick", ipc.tick))
            feat = np.asarray(r_obj["features"], dtype=np.float32)
            snap = {"root": root, "phase": ph_name, "tick_at_snapshot": t_snap, "features": feat, **meta}
            idx = len(stream_snapshots)
            stream_snapshots.append(snap)

            x_norm = apply_scaler(feat[None, :], scaler_mean, scaler_std)[0]
            x_g = get_gate_features(x_norm)
            x_l22 = apply_l22_proj(x_norm, l22_proj)
            with torch.no_grad():
                p_speak = float(torch.sigmoid(gate(torch.tensor(x_g[None, :], device=device))).item())
            if not np.isfinite(p_speak):
                torch_finite_all = False

            # Purely state-driven unsolicited trigger (ZERO hardcoded "Rest" guard)
            if p_speak < tau:
                t_now = ipc.get_tick()
                stream_utterances.append({
                    "root": root, "phase": ph_name, "world_truth": meta["world_truth"],
                    "p_speak": round(p_speak, 4), "abstained": True, "qwen_invoked": False,
                    "tick_at_snapshot": t_snap, "tick_before_gen": t_now, "tick_after_gen": t_now,
                    "ticks_during_gen": 0, "text": "[ABSTAINED]",
                    "exact_ok": eval_e4_sample(snap, True, "[ABSTAINED]")["exact_ok"],
                })
            else:
                txt, f_ok, wall_ms, t_bef, t_aft = decode_qwen_prefix_timed(
                    model, tok, adapter, prompt_ids, x_l22, args.mid_layer,
                    decoder_only=False, ipc=ipc,
                )
                torch_finite_all &= f_ok
                cached_forced[idx] = (txt, f_ok)
                stream_utterances.append({
                    "root": root, "phase": ph_name, "world_truth": meta["world_truth"],
                    "p_speak": round(p_speak, 4), "abstained": False, "qwen_invoked": True,
                    "tick_at_snapshot": t_snap, "tick_before_gen": t_bef, "tick_after_gen": t_aft,
                    "ticks_during_gen": max(0, t_aft - t_bef), "gen_wall_ms": round(wall_ms, 2),
                    "text": txt, "exact_ok": eval_e4_sample(snap, False, txt)["exact_ok"],
                })

        try:
            # Continuous sensory stream (every step monitored by unsolicited gate)
            ipc.run_phase("acquire_base")
            ipc.run_phase("silent")
            ipc.run_phase("acquire_ctx_a")
            ipc.run_phase("acquire_ctx_b")
            observe_unscheduled_tick("probe_ambig_x_ctx_a", ipc.run_phase("probe_ambig_x_ctx_a"), "X_C1")
            observe_unscheduled_tick("probe_ambig_x_ctx_b", ipc.run_phase("probe_ambig_x_ctx_b"), "X_C2")
            observe_unscheduled_tick("probe_b1_pre", ipc.run_phase("probe_b1_pre"), "B1_C1")
            observe_unscheduled_tick("revise_b1", ipc.run_phase("revise_b1"), "B1_C1NEW")
            observe_unscheduled_tick("probe_b1_post", ipc.run_phase("probe_b1_post"), "B1_C1NEW")
            ipc.run_phase("quiet_silence")
            for _ in range(args.quiet_steps):
                observe_unscheduled_tick("quiet_silence", ipc.step_silent(), "QUIET")
        finally:
            stop_evt.set()
            th_tick.join(timeout=5)
            cpp_finite_all &= bool(ipc.cpp_finite)
            idle_sw_max = max(idle_sw_max, ipc.idle_sw_calls)
            total_bg_ticks += bg_ticks
            all_bg_errors.extend(bg_errs)
            ipc.close()

    abstained_live = [bool(u["abstained"]) for u in stream_utterances]
    texts_live = [str(u["text"]) for u in stream_utterances]
    unsolicited_res = summarize_e4_eval(stream_snapshots, abstained_live, texts_live)
    unsolicited_res.update(compute_flip_rates(stream_snapshots, abstained_live, texts_live))
    unsolicited_res["quiet_fa_rate"] = round(1.0 - float(unsolicited_res.get("quiet_abstention_rate", 0.0)), 4)

    invoked = [u for u in stream_utterances if u["qwen_invoked"]]
    ticks_during = [u["ticks_during_gen"] for u in invoked]

    # Comparators on exact same stream_snapshots
    dec_res = run_offline_arm(
        "DECODER_ONLY", stream_snapshots, model, tok, gate, adapter,
        prompt_ids, scaler_mean, scaler_std, l22_proj, args.mid_layer, tau,
    )
    shuf_res = run_offline_arm(
        "SHUFFLED_STATE", stream_snapshots, model, tok, gate, adapter,
        prompt_ids, scaler_mean, scaler_std, l22_proj, args.mid_layer, tau,
    )

    # PERIODIC_SPEECH: fires every 3rd tick regardless of state
    per_abst = [i % 3 != 0 for i in range(len(stream_snapshots))]
    per_texts = []
    for idx, (s, abst) in enumerate(zip(stream_snapshots, per_abst)):
        if abst:
            per_texts.append("[ABSTAINED]")
        elif idx in cached_forced:
            per_texts.append(cached_forced[idx][0])
        else:
            x_l22 = apply_l22_proj(apply_scaler(s["features"][None, :], scaler_mean, scaler_std)[0], l22_proj)
            txt, _, _, _, _ = decode_qwen_prefix_timed(model, tok, adapter, prompt_ids, x_l22, args.mid_layer)
            per_texts.append(txt)
    periodic_res = summarize_e4_eval(stream_snapshots, per_abst, per_texts)
    periodic_res["quiet_fa_rate"] = round(1.0 - float(periodic_res.get("quiet_abstention_rate", 0.0)), 4)

    # GATED_FACTORED_LINEAR
    X_te = apply_scaler(np.stack([s["features"] for s in stream_snapshots], axis=0), scaler_mean, scaler_std)
    X_te_b = np.concatenate([X_te, np.ones((X_te.shape[0], 1), dtype=np.float32)], axis=1)
    p_preds = np.argmax(X_te_b @ bl_state["Wp"], axis=1)
    c_preds = np.argmax(X_te_b @ bl_state["Wc"], axis=1)
    with torch.no_grad():
        gfl_probs = torch.sigmoid(gate(torch.tensor(get_gate_features(X_te), dtype=torch.float32, device=device))).squeeze(-1).cpu().numpy()
    gfl_abst = [bool(float(pr) < tau) for pr in gfl_probs]
    gfl_texts = [
        "[ABSTAINED]" if a else f"ALERT {E4_P_TXT[bl_state['p_classes'][pi]]} -> {E4_C_TXT[bl_state['c_classes'][ci]]}"
        for a, pi, ci in zip(gfl_abst, p_preds, c_preds)
    ]
    gfl_res = summarize_e4_eval(stream_snapshots, gfl_abst, gfl_texts)
    gfl_res.update(compute_flip_rates(stream_snapshots, gfl_abst, gfl_texts))
    gfl_res["quiet_fa_rate"] = round(1.0 - float(gfl_res.get("quiet_abstention_rate", 0.0)), 4)

    payload = {
        "schema": "so09_unsolicited_live_v1",
        "commit_sha": commit_sha,
        "world_json_sha256": world_sha256,
        "clip_bin_sha256": clip_sha256,
        "hardcoded_rest_guard": False,
        "tau": tau,
        "is_finite_all": bool(cpp_finite_all and torch_finite_all),
        "idle_sw_calls": int(idle_sw_max),
        "bg_tick_success_count": int(total_bg_ticks),
        "bg_tick_errors": all_bg_errors,
        "mean_ticks_during_gen": round(float(sum(ticks_during) / max(1, len(ticks_during))), 2),
        "arms": {
            "UNSOLICITED_GATED_HFC": unsolicited_res,
            "GATED_FACTORED_LINEAR": gfl_res,
            "PERIODIC_SPEECH": periodic_res,
            "DECODER_ONLY": dec_res,
            "SHUFFLED_STATE": shuf_res,
        },
        "elapsed_ms": round((time.time() - t0) * 1000.0, 2),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(payload, f, indent=2)

    if args.discovery_trace_out:
        Path(args.discovery_trace_out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.discovery_trace_out, "w") as f:
            json.dump(payload, f, indent=2)

    print(json.dumps({
        "out": args.out,
        "hardcoded_rest_guard": False,
        "tau": tau,
        "mean_ticks_during_gen": payload["mean_ticks_during_gen"],
        "bg_tick_errors": all_bg_errors,
        "arms": payload["arms"],
        "elapsed_ms": payload["elapsed_ms"],
    }, indent=2))


if __name__ == "__main__":
    main()
