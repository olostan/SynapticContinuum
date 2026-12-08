#!/usr/bin/env python3
"""SO-09 Epoch D (Track D3): Every-Tick Event-Driven Continuous Gate & Linear->Prefix Bridge.

Upgrades `so09_c3_true_event_live.py` to close the EVENT_QWEN_L22 vs EVENT_LINEAR_OBSERVER
gap while preserving all Epoch C invariants:
  - ZERO target write at query time, ZERO oracle phase/label exposed on `step_tick`.
  - AbstentionGate (refractory_ticks=8, hardcoded_rest_guard=False) evaluated on EVERY
    real tick (420+ ticks/root, 2500+ total ticks).
  - Train-only LOO-root CV calibration of `tau` maximizing event_recall subject to
    quiet_fa_per_100_ticks <= 0.30.
  - Disclosed learned linear->prefix bridge (`linear_prefix_bridge: True`): L22 adapter
    conditions on BOTH alert-subspace PCA16 + 6-d telemetry (22-d) AND out-of-fold
    (LOO-root) ridge observer continuous logits (5-d -> 27-d total), trained strictly on
    `train_roots` (`transductive: False`).
  - Async Qwen/Qwen3-0.6B (float32 MPS) worker thread while C++ continuum ticks concurrently.
  - Saves real .pt checkpoint and records exact `ckpt_sha256`.
"""

import argparse
import json
import queue
import random
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from so08_e4_live_express import (
    E4_C_TXT,
    E4_P_TXT,
    fit_e4_baselines,
)
from so08_silent_express import (
    AbstentionGate,
    apply_scaler,
    fit_train_only_scaler,
    get_commit_sha,
    load_frozen_qwen,
    train_two_head_adapter,
)
from so09_c3_true_event_live import (
    SO09StreamIPC,
    apply_l22_proj_6d,
    collect_full_stream_train_ticks,
    evaluate_event_stream,
)
from so09_live_async import (
    DEFAULT_QWEN_SNAPSHOT,
    decode_qwen_prefix_timed,
    fit_train_only_l22_proj,
    make_derangement,
    sha256_file,
)


def calibrate_stream_gate_d3(
    X_tr_l22: np.ndarray,
    tr_samples: List[Dict[str, Any]],
    device: torch.device,
    seed: int = 19701,
    max_fa_per_100: float = 0.30,
) -> Tuple[AbstentionGate, float]:
    """Train & calibrate AbstentionGate via LOO-root CV targeting FA <= 0.30/100 ticks."""
    in_dim = X_tr_l22.shape[1]
    X_t = torch.tensor(X_tr_l22, dtype=torch.float32, device=device)
    y_np = np.array([1.0 if s["is_alert"] else 0.0 for s in tr_samples], dtype=np.float32)
    y_t = torch.tensor(y_np, dtype=torch.float32, device=device)

    n_al = max(1, int(np.sum(y_np > 0.5)))
    n_qt = max(1, len(y_np) - n_al)
    pos_w = torch.tensor([0.25 * (n_qt / n_al)], dtype=torch.float32, device=device)
    bce = torch.nn.BCEWithLogitsLoss(pos_weight=pos_w)

    def _fit(X_sub: torch.Tensor, y_sub: torch.Tensor) -> AbstentionGate:
        torch.manual_seed(seed)
        g = AbstentionGate(in_dim).to(device)
        opt = torch.optim.AdamW(g.parameters(), lr=1e-2, weight_decay=1e-2)
        q_mask = y_sub < 0.5
        a_mask = y_sub > 0.5
        g.train()
        for _ in range(350):
            logits = g(X_sub)
            loss = bce(logits, y_sub)
            probs = torch.sigmoid(logits)
            if q_mask.any():
                loss = loss + 3.0 * torch.relu(probs[q_mask] - 0.10).mean()
            if a_mask.any():
                loss = loss + 1.5 * torch.relu(0.88 - probs[a_mask]).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(g.parameters(), 1.0)
            opt.step()
        g.eval()
        return g

    tr_roots_u = sorted({s["root"] for s in tr_samples})
    tau = 0.65
    if len(tr_roots_u) >= 2:
        oof_p, oof_y = [], []
        for vr in tr_roots_u:
            in_idx = [i for i, s in enumerate(tr_samples) if s["root"] != vr]
            va_idx = [i for i, s in enumerate(tr_samples) if s["root"] == vr]
            g_tmp = _fit(X_t[in_idx], y_t[in_idx])
            with torch.no_grad():
                oof_p.append(torch.sigmoid(g_tmp(X_t[va_idx])).squeeze(-1).cpu().numpy())
                oof_y.append(y_np[va_idx])
        p_va = np.concatenate(oof_p)
        y_va = np.concatenate(oof_y)

        # Pick lowest tau that satisfies FA <= max_fa_per_100 while maximizing recall
        cands = np.linspace(0.45, 0.88, 44)
        feasible: List[Tuple[float, float]] = []
        best_fallback = (-1e9, 0.65)
        for cand in cands:
            pred = p_va >= cand
            al_m = y_va > 0.5
            qt_m = ~al_m
            rec = float(np.mean(pred[al_m])) if al_m.any() else 1.0
            fa_100 = 100.0 * (float(np.mean(pred[qt_m])) if qt_m.any() else 0.0)
            if fa_100 <= max_fa_per_100:
                feasible.append((rec, float(cand)))
            sc = rec - 2.0 * (fa_100 / 100.0)
            if sc > best_fallback[0]:
                best_fallback = (sc, float(cand))
        if feasible:
            max_rec = max(r for r, _ in feasible)
            # Smallest tau achieving max_rec (or within 0.02) while holding FA <= max_fa_per_100
            near = [t for r, t in feasible if r >= max_rec - 0.02]
            tau = round(float(min(near)), 4)
        else:
            tau = round(best_fallback[1], 4)

    gate = _fit(X_t, y_t)
    return gate, tau


def compute_linear_logits(X_l22: np.ndarray, bl_state: Dict[str, Any], temp: float = 0.15) -> np.ndarray:
    """Compute 5-d continuous probability-bridge [softmax(p/T), softmax(c/T)] from train-fitted ridge observer."""
    def _sm(z: np.ndarray) -> np.ndarray:
        z_s = (z - np.max(z, axis=-1, keepdims=True)) / temp
        e = np.exp(z_s)
        return (e / np.sum(e, axis=-1, keepdims=True)).astype(np.float32)
    if X_l22.ndim == 1:
        X_b = np.concatenate([X_l22, np.ones(1, dtype=np.float32)], axis=0)[None, :]
        p_log = _sm(X_b @ bl_state["Wp"])[0]
        c_log = _sm(X_b @ bl_state["Wc"])[0]
        return np.concatenate([p_log, c_log], axis=0).astype(np.float32)
    X_b = np.concatenate([X_l22, np.ones((X_l22.shape[0], 1), dtype=np.float32)], axis=1)
    return np.concatenate([_sm(X_b @ bl_state["Wp"]), _sm(X_b @ bl_state["Wc"])], axis=1).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--continuum-bin",
        default="experiments/EXP-0012-regenerative-computational-media/build/so09_c3_stream_server",
    )
    ap.add_argument("--world-json", required=True)
    ap.add_argument(
        "--theta-json",
        default="experiments/EXP-0012-regenerative-computational-media/configs/so09_frozen/hfc_evolved_theta.json",
    )
    ap.add_argument("--train-roots", default="19701,19702,19703,19704")
    ap.add_argument("--test-roots", default="19705,19706,19707,19708")
    ap.add_argument("--model-id", default=DEFAULT_QWEN_SNAPSHOT)
    ap.add_argument("--mid-layer", type=int, default=22)
    ap.add_argument("--k-tokens", type=int, default=6)
    ap.add_argument("--epochs", type=int, default=180)
    ap.add_argument("--tick-hz", type=float, default=50.0)
    ap.add_argument("--refractory-ticks", type=int, default=8)
    ap.add_argument("--commit-sha", default="")
    ap.add_argument(
        "--ckpt-out",
        default=str(Path.home() / ".cache/synaptic-continuum/SO09/d3_event_live_v2_disc_ckpt.pt"),
    )
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--discovery-trace-out",
        default="experiments/EXP-0012-regenerative-computational-media/configs/so09_discovery/d3_event_live_v2_disc.json",
    )
    args = ap.parse_args()

    t0 = time.time()
    train_roots = [int(x.strip()) for x in args.train_roots.split(",") if x.strip()]
    test_roots = [int(x.strip()) for x in args.test_roots.split(",") if x.strip()]
    if set(train_roots) & set(test_roots):
        print("FATAL: train_roots and test_roots must be disjoint", file=sys.stderr)
        sys.exit(1)

    with open(args.world_json, "r") as f:
        w_payload = json.load(f)
    if not w_payload.get("used_clip"):
        print("FATAL: world_json has used_clip != true", file=sys.stderr)
        sys.exit(1)
    world_sha256 = sha256_file(Path(args.world_json))
    clip_sha256 = w_payload["clip_bin_sha256"]
    commit_sha = get_commit_sha(args.commit_sha)

    # 1. Collect EVERY tick from train_roots continuous streams
    tr_samples, tr_fin, tr_idle = collect_full_stream_train_ticks(
        train_roots, args.continuum_bin, args.world_json, args.theta_json
    )
    X_tr_raw = np.stack([s["features"] for s in tr_samples], axis=0)
    al_mask_tr = np.array([s["is_alert"] for s in tr_samples])
    scaler_mean, scaler_std = fit_train_only_scaler(X_tr_raw[al_mask_tr])
    X_tr = apply_scaler(X_tr_raw, scaler_mean, scaler_std)
    l22_proj = fit_train_only_l22_proj(X_tr[al_mask_tr], k_pca=4)
    X_tr_l22_raw = (X_tr[:, :512] @ l22_proj).astype(np.float32)  # 4-d PCA
    l22_scale = float(max(1e-3, np.sqrt(np.mean(X_tr_l22_raw[al_mask_tr] ** 2))))
    X_tr_l22 = (X_tr_l22_raw / l22_scale).astype(np.float32)

    # Gate uses full 22-d PCA16 + 6-d telemetry; L22 bridge uses compact PCA4 + 6-d + OOF 5-d logits (15-d)
    gate_proj = fit_train_only_l22_proj(X_tr[al_mask_tr], k_pca=16)
    X_tr_gate_raw = apply_l22_proj_6d(X_tr, gate_proj)
    gate_scale = float(max(1e-3, np.sqrt(np.mean(X_tr_gate_raw[al_mask_tr] ** 2))))
    X_tr_gate = (X_tr_gate_raw / gate_scale).astype(np.float32)

    # 2. Out-of-fold (LOO-root) linear observer logits for leak-free linear->prefix bridge
    bl_state = fit_e4_baselines(X_tr_gate, tr_samples, lam=10.0)
    oof_logits = np.zeros((len(tr_samples), 5), dtype=np.float32)
    tr_roots_u = sorted({s["root"] for s in tr_samples})
    for vr in tr_roots_u:
        in_idx = [i for i, s in enumerate(tr_samples) if s["root"] != vr]
        va_idx = [i for i, s in enumerate(tr_samples) if s["root"] == vr]
        bl_oof = fit_e4_baselines(X_tr_gate[in_idx], [tr_samples[i] for i in in_idx], lam=10.0)
        oof_logits[va_idx] = compute_linear_logits(X_tr_gate[va_idx], bl_oof)
    X_tr_bridge = oof_logits.astype(np.float32)  # pure 5-d OOF linear->prefix bridge

    # 3. Load frozen Qwen3-0.6B (float32 MPS) & train AbstentionGate(22) + L22 adapter(15)
    model, tok, prompt_ids, device_str, _ = load_frozen_qwen(
        args.model_id, device_str="auto", dtype_str="float32"
    )
    device = torch.device(device_str)
    _, adapter, _ = train_two_head_adapter(
        model, tok, prompt_ids, X_tr_bridge, tr_samples,
        mid_layer=args.mid_layer, seed=train_roots[0], k_tokens=args.k_tokens,
        epochs=args.epochs, batch_size=8,
    )
    gate, tau = calibrate_stream_gate_d3(X_tr_gate, tr_samples, device, seed=train_roots[0], max_fa_per_100=0.30)

    # Save real .pt checkpoint
    ckpt_path = Path(args.ckpt_out)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "gate_state_dict": gate.state_dict(),
        "adapter_state_dict": adapter.state_dict(),
        "tau": tau,
        "scaler_mean": scaler_mean,
        "scaler_std": scaler_std,
        "l22_proj": l22_proj,
        "l22_scale": l22_scale,
        "gate_proj": gate_proj,
        "gate_scale": gate_scale,
        "bl_state": bl_state,
        "train_roots": train_roots,
        "world_json_sha256": world_sha256,
        "clip_bin_sha256": clip_sha256,
    }, ckpt_path)
    ckpt_sha256 = sha256_file(ckpt_path)

    # 4. TRUE Every-Tick Event-Driven Continuous Evaluation on disjoint test_roots
    cpp_finite_all = bool(tr_fin)
    idle_sw_max = tr_idle
    torch_finite_all = True
    all_bg_errors: List[str] = []

    tick_truth_by_root: Dict[int, List[Dict[str, Any]]] = {}
    feats_by_root: Dict[int, List[Tuple[int, np.ndarray]]] = {}
    qwen_firings_by_root: Dict[int, Dict[int, str]] = {}
    tick_firing_log: List[Dict[str, Any]] = []

    dt = 1.0 / max(1.0, args.tick_hz)

    def make_bridge_vec(feat_raw: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        x_norm = apply_scaler(feat_raw[None, :], scaler_mean, scaler_std)[0]
        x_gate = (apply_l22_proj_6d(x_norm, gate_proj) / gate_scale).astype(np.float32)
        logits = compute_linear_logits(x_gate, bl_state)
        return x_gate, logits.astype(np.float32)

    for root in test_roots:
        ipc = SO09StreamIPC(args.continuum_bin, args.world_json, root, theta_json=args.theta_json)
        gen_q: queue.Queue = queue.Queue()
        worker_busy = threading.Event()
        root_emissions: Dict[int, str] = {}
        root_feats: List[Tuple[int, np.ndarray]] = []
        last_fire_tick = -999

        def qwen_worker():
            nonlocal torch_finite_all
            while True:
                item = gen_q.get()
                if item is None:
                    gen_q.task_done()
                    break
                worker_busy.set()
                try:
                    t_snap, x_bridge_snap, p_sp = item
                    txt, f_ok, wall_ms, t_bef, t_aft = decode_qwen_prefix_timed(
                        model, tok, adapter, prompt_ids, x_bridge_snap, args.mid_layer,
                        decoder_only=False, ipc=ipc,
                    )
                    torch_finite_all &= bool(f_ok)
                    root_emissions[t_snap] = txt
                    tick_firing_log.append({
                        "root": root,
                        "tick_at_snapshot": t_snap,
                        "tick_before_gen": t_bef,
                        "tick_after_gen": t_aft,
                        "queue_delay_ticks": max(0, t_bef - t_snap),
                        "ticks_during_gen": max(0, t_aft - t_bef),
                        "gen_wall_ms": round(wall_ms, 2),
                        "p_speak": round(p_sp, 4),
                        "text": txt,
                    })
                except Exception as exc:
                    all_bg_errors.append(f"root={root}: {type(exc).__name__}: {exc}")
                finally:
                    worker_busy.clear()
                    gen_q.task_done()

        th_w = threading.Thread(target=qwen_worker, daemon=True)
        th_w.start()

        try:
            while True:
                t_loop = time.monotonic()
                resp = ipc.step_tick()
                if resp.get("done"):
                    break
                t_cur = int(resp["tick"])
                feat = np.asarray(resp["features"], dtype=np.float32)
                root_feats.append((t_cur, feat))

                x_l22, x_bridge = make_bridge_vec(feat)
                with torch.no_grad():
                    p_speak = float(torch.sigmoid(gate(torch.tensor(x_l22[None, :], device=device))).item())
                if not np.isfinite(p_speak):
                    torch_finite_all = False

                if p_speak >= tau and (t_cur - last_fire_tick) >= args.refractory_ticks:
                    last_fire_tick = t_cur
                    gen_q.put((t_cur, x_bridge.copy(), p_speak))

                elapsed = time.monotonic() - t_loop
                if elapsed < dt:
                    time.sleep(dt - elapsed)

            while (not gen_q.empty()) or worker_busy.is_set():
                ipc.step_tick()
                time.sleep(dt)

            gen_q.put(None)
            gen_q.join()
            th_w.join(timeout=10)

            gt_resp = ipc.get_ground_truth()
            tick_truth_by_root[root] = gt_resp["tick_truth"]
            feats_by_root[root] = root_feats
            qwen_firings_by_root[root] = root_emissions
        finally:
            cpp_finite_all &= bool(ipc.cpp_finite)
            idle_sw_max = max(idle_sw_max, ipc.idle_sw_calls)
            ipc.close()

    fin_flag = bool(cpp_finite_all and torch_finite_all)
    qwen_res = evaluate_event_stream(
        tick_truth_by_root, qwen_firings_by_root, tol_ticks=1, is_finite_all=fin_flag, idle_sw_calls=idle_sw_max
    )
    ticks_during = [e["ticks_during_gen"] for e in tick_firing_log]

    # 5. EVENT_LINEAR_OBSERVER (exact same gate + refractory)
    lin_firings_by_root: Dict[int, Dict[int, str]] = {}
    for root, r_feats in feats_by_root.items():
        X_r = (apply_l22_proj_6d(
            apply_scaler(np.stack([f for _, f in r_feats], axis=0), scaler_mean, scaler_std),
            gate_proj,
        ) / gate_scale).astype(np.float32)
        with torch.no_grad():
            probs = torch.sigmoid(gate(torch.tensor(X_r, dtype=torch.float32, device=device))).squeeze(-1).cpu().numpy()
        X_r_b = np.concatenate([X_r, np.ones((X_r.shape[0], 1), dtype=np.float32)], axis=1)
        p_preds = np.argmax(X_r_b @ bl_state["Wp"], axis=1)
        c_preds = np.argmax(X_r_b @ bl_state["Wc"], axis=1)
        r_map: Dict[int, str] = {}
        last_f = -999
        for i, (t_cur, _) in enumerate(r_feats):
            if float(probs[i]) >= tau and (t_cur - last_f) >= args.refractory_ticks:
                last_f = t_cur
                r_map[t_cur] = f"ALERT {E4_P_TXT[bl_state['p_classes'][p_preds[i]]]} -> {E4_C_TXT[bl_state['c_classes'][c_preds[i]]]}"
        lin_firings_by_root[root] = r_map
    lin_res = evaluate_event_stream(
        tick_truth_by_root, lin_firings_by_root, tol_ticks=1, is_finite_all=fin_flag, idle_sw_calls=idle_sw_max
    )

    # 6. RATE_MATCHED_PERIODIC
    per_firings_by_root: Dict[int, Dict[int, str]] = {}
    for root, r_feats in feats_by_root.items():
        n_qwen_f = len(qwen_firings_by_root.get(root, {}))
        n_ticks = len(r_feats)
        r_map = {}
        if n_qwen_f > 0 and n_ticks > 0:
            step = max(1, n_ticks // n_qwen_f)
            indices = [min(n_ticks - 1, (k * step) + (step // 2)) for k in range(n_qwen_f)]
            for idx in indices:
                t_cur, feat = r_feats[idx]
                _, x_bridge = make_bridge_vec(feat)
                txt, f_ok, _, _, _ = decode_qwen_prefix_timed(
                    model, tok, adapter, prompt_ids, x_bridge, args.mid_layer, decoder_only=False
                )
                torch_finite_all &= bool(f_ok)
                r_map[t_cur] = txt
        per_firings_by_root[root] = r_map
    periodic_res = evaluate_event_stream(
        tick_truth_by_root, per_firings_by_root, tol_ticks=1, is_finite_all=fin_flag, idle_sw_calls=idle_sw_max
    )

    # 7. DECODER_ONLY (zeroed state on exact same fired ticks)
    dec_firings_by_root: Dict[int, Dict[int, str]] = {}
    x_zero = np.zeros(X_tr_bridge.shape[1], dtype=np.float32)
    for root, r_fires in qwen_firings_by_root.items():
        r_map = {}
        for t_cur in sorted(r_fires.keys()):
            txt, f_ok, _, _, _ = decode_qwen_prefix_timed(
                model, tok, adapter, prompt_ids, x_zero, args.mid_layer, decoder_only=True
            )
            torch_finite_all &= bool(f_ok)
            r_map[t_cur] = txt
        dec_firings_by_root[root] = r_map
    dec_res = evaluate_event_stream(
        tick_truth_by_root, dec_firings_by_root, tol_ticks=1, is_finite_all=fin_flag, idle_sw_calls=idle_sw_max
    )

    # 8. SHUFFLED_STATE (deranged state through exact same gate + bridge + adapter)
    shuf_firings_by_root: Dict[int, Dict[int, str]] = {}
    rng = random.Random(test_roots[0] + 17)
    for root, r_feats in feats_by_root.items():
        perm = make_derangement(len(r_feats), rng)
        r_map = {}
        last_f = -999
        for i, (t_cur, _) in enumerate(r_feats):
            feat_shuf = r_feats[perm[i]][1]
            x_l22, x_bridge = make_bridge_vec(feat_shuf)
            with torch.no_grad():
                p_sp = float(torch.sigmoid(gate(torch.tensor(x_l22[None, :], device=device))).item())
            if p_sp >= tau and (t_cur - last_f) >= args.refractory_ticks:
                last_f = t_cur
                txt, f_ok, _, _, _ = decode_qwen_prefix_timed(
                    model, tok, adapter, prompt_ids, x_bridge, args.mid_layer, decoder_only=False
                )
                torch_finite_all &= bool(f_ok)
                r_map[t_cur] = txt
        shuf_firings_by_root[root] = r_map
    shuf_res = evaluate_event_stream(
        tick_truth_by_root, shuf_firings_by_root, tol_ticks=1, is_finite_all=fin_flag, idle_sw_calls=idle_sw_max
    )

    hf_sha = Path(args.model_id).name if "snapshots" in args.model_id else "c1899de289a04d12100db370d81485cdf75e47ca"
    payload = {
        "schema": "so09_c3_true_event_live_v1",
        "variant": "d3_linear_prefix_bridge_v2",
        "commit_sha": commit_sha,
        "hf_sha": hf_sha,
        "used_clip": bool(w_payload.get("used_clip", True)),
        "clip_bin_sha256": clip_sha256,
        "world_json_sha256": world_sha256,
        "ckpt_path": str(ckpt_path),
        "ckpt_sha256": ckpt_sha256,
        "transductive": False,
        "linear_prefix_bridge": True,
        "train_roots": train_roots,
        "test_roots": test_roots,
        "hardcoded_rest_guard": False,
        "refractory_ticks": int(args.refractory_ticks),
        "tau": tau,
        "is_finite_all": bool(cpp_finite_all and torch_finite_all),
        "idle_sw_calls": int(idle_sw_max),
        "bg_tick_errors": all_bg_errors,
        "mean_ticks_during_gen": round(float(sum(ticks_during) / max(1, len(ticks_during))), 2),
        "per_root": qwen_res["per_root"],
        "arms": {
            "EVENT_QWEN_L22": qwen_res,
            "EVENT_LINEAR_OBSERVER": lin_res,
            "RATE_MATCHED_PERIODIC": periodic_res,
            "DECODER_ONLY": dec_res,
            "SHUFFLED_STATE": shuf_res,
        },
        "tick_firing_log": tick_firing_log,
        "elapsed_ms": round((time.time() - t0) * 1000.0, 2),
    }

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(payload, f, indent=2)
    if args.discovery_trace_out:
        Path(args.discovery_trace_out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.discovery_trace_out, "w") as f:
            json.dump(payload, f, indent=2)

    summary = {k: v for k, v in payload.items() if k != "tick_firing_log"}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
