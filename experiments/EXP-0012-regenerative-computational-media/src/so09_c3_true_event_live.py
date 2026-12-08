#!/usr/bin/env python3
"""SO-09 Epoch C (Track C3): True Every-Tick Event-Driven Continuous Gate & Expression.

Fixes every Epoch B scheduled-probe flaw:
  - Evaluates AbstentionGate (with disclosed refractory_ticks=8 debounce,
    hardcoded_rest_guard=False) on EVERY SINGLE REAL TICK of the C++ continuous
    stream (420+ ticks/root, randomized quiet durations 15..50, ZERO target write
    at query time, ZERO oracle phase/label exposed at runtime).
  - Snapshots continuum state on gate firing and enqueues to an async worker
    thread running frozen Qwen/Qwen3-0.6B (float32 MPS) while the C++ continuum
    continues ticking concurrently (recording tick_before_gen, tick_after_gen,
    ticks_during_gen, queue_delay_ticks, bg_tick_errors == []).
  - Trains & saves real .pt checkpoints (AbstentionGate + L22TemporalPrefixAdapter
    + linear observer) and records exact ckpt_sha256.
  - Compares EVENT_QWEN_L22 and EVENT_LINEAR_OBSERVER against rate-matched &
    same-gate controls: RATE_MATCHED_PERIODIC, DECODER_ONLY, SHUFFLED_STATE.
  - Reports strict opportunity-normalized metrics & full provenance.
"""

import argparse
import hashlib
import json
import queue
import random
import subprocess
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
    eval_e4_sample,
    fit_e4_baselines,
    parse_e4_world_truth,
)
from so08_silent_express import (
    AbstentionGate,
    apply_scaler,
    fit_train_only_scaler,
    get_commit_sha,
    load_frozen_qwen,
    train_two_head_adapter,
)
from so09_live_async import (
    DEFAULT_QWEN_SNAPSHOT,
    decode_qwen_prefix_timed,
    fit_train_only_l22_proj,
    make_derangement,
    parse_pred_consequence,
    sha256_file,
)


class SO09StreamIPC:
    """Persistent C++ continuous-stream server over line-buffered stdin/stdout JSONL."""

    def __init__(self, continuum_bin: str, world_json: str, root: int, theta_json: str = ""):
        cmd = [continuum_bin, "--world-json", world_json]
        if theta_json:
            cmd.extend(["--theta-json", theta_json])
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self.lock = threading.Lock()
        self.tick = 0
        self.cpp_finite = 1
        self.idle_sw_calls = 0

        resp = self.request({"cmd": "init", "root": int(root)})
        if not resp.get("ok"):
            raise RuntimeError(f"c3_stream_server init failed: {resp}")
        self.feat_dim = int(resp["feat_dim"])
        self.total_ticks = int(resp["total_ticks"])
        self.tick = int(resp.get("tick", 0))
        self.cpp_finite &= int(resp.get("finite", 1))

    def get_tick(self) -> int:
        with self.lock:
            return self.tick

    def request(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        with self.lock:
            if self.proc.poll() is not None:
                err = self.proc.stderr.read() if self.proc.stderr else ""
                raise RuntimeError(f"c3_stream_server exited ({self.proc.returncode}): {err}")
            assert self.proc.stdin is not None and self.proc.stdout is not None
            self.proc.stdin.write(json.dumps(payload) + "\n")
            self.proc.stdin.flush()
            line = self.proc.stdout.readline()
            if not line:
                err = self.proc.stderr.read() if self.proc.stderr else ""
                raise RuntimeError(f"c3_stream_server EOF: {err}")
            resp = json.loads(line)
            if "tick" in resp:
                self.tick = int(resp["tick"])
            if "finite" in resp:
                self.cpp_finite &= int(resp["finite"])
            if "idle_sw" in resp:
                self.idle_sw_calls = max(self.idle_sw_calls, int(resp["idle_sw"]))
            return resp

    def step_tick(self) -> Dict[str, Any]:
        resp = self.request({"cmd": "step_tick"})
        if not resp.get("ok"):
            raise RuntimeError(f"step_tick failed: {resp}")
        return resp

    def get_ground_truth(self) -> Dict[str, Any]:
        resp = self.request({"cmd": "get_ground_truth"})
        if not resp.get("ok"):
            raise RuntimeError(f"get_ground_truth failed: {resp}")
        return resp

    def close(self) -> None:
        try:
            if self.proc.poll() is None:
                self.request({"cmd": "quit"})
        except Exception:
            pass
        finally:
            try:
                self.proc.terminate()
                self.proc.wait(timeout=3)
            except Exception:
                self.proc.kill()


def apply_l22_proj_6d(x: np.ndarray, proj: Optional[np.ndarray]) -> np.ndarray:
    """Project x_hat[0..511] via train-only PCA32 and append 6-d internal telemetry [512..517]."""
    if proj is None:
        return x
    if x.ndim == 1:
        return np.concatenate([x[:512] @ proj, x[512:518]], axis=0).astype(np.float32)
    return np.concatenate([x[:, :512] @ proj, x[:, 512:518]], axis=1).astype(np.float32)


def calibrate_stream_gate(
    X_tr_l22: np.ndarray,
    tr_samples: List[Dict[str, Any]],
    device: torch.device,
    seed: int = 19601,
) -> Tuple[AbstentionGate, float]:
    """Train & calibrate AbstentionGate on full-stream train_roots ticks via LOO-root CV."""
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
    tau = 0.70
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
        best_sc = -1e9
        best_tau = 0.70
        for cand in np.linspace(0.45, 0.80, 15):
            pred = p_va >= cand
            al_m = y_va > 0.5
            qt_m = ~al_m
            rec = float(np.mean(pred[al_m])) if al_m.any() else 1.0
            fa = float(np.mean(pred[qt_m])) if qt_m.any() else 0.0
            sc = rec - 1.5 * fa
            if sc > best_sc:
                best_sc = sc
                best_tau = float(cand)
        tau = round(best_tau, 4)

    gate = _fit(X_t, y_t)
    return gate, tau


def collect_full_stream_train_ticks(
    train_roots: List[int],
    continuum_bin: str,
    world_json: str,
    theta_json: str,
) -> Tuple[List[Dict[str, Any]], int, int]:
    samples: List[Dict[str, Any]] = []
    cpp_finite_all = 1
    idle_sw_max = 0

    for root in train_roots:
        ipc = SO09StreamIPC(continuum_bin, world_json, root, theta_json=theta_json)
        try:
            raw_ticks: List[Tuple[int, np.ndarray]] = []
            while True:
                r = ipc.step_tick()
                if r.get("done"):
                    break
                raw_ticks.append((int(r["tick"]), np.asarray(r["features"], dtype=np.float32)))
            gt = ipc.get_ground_truth()["tick_truth"]
            assert len(raw_ticks) == len(gt), f"Mismatch {len(raw_ticks)} vs {len(gt)}"
            for (t_val, feat), g in zip(raw_ticks, gt):
                meta = parse_e4_world_truth(g["world_truth"])
                samples.append({
                    "root": root,
                    "episode": str(root),
                    "tick": t_val,
                    "span_type": g["span_type"],
                    "event_id": int(g["event_id"]),
                    "features": feat,
                    **meta,
                })
        finally:
            cpp_finite_all &= int(ipc.cpp_finite)
            idle_sw_max = max(idle_sw_max, ipc.idle_sw_calls)
            ipc.close()

    return samples, cpp_finite_all, idle_sw_max


def evaluate_event_stream(
    tick_truth_by_root: Dict[int, List[Dict[str, Any]]],
    firings_by_root: Dict[int, Dict[int, str]],
    tol_ticks: int = 1,
    is_finite_all: bool = True,
    idle_sw_calls: int = 0,
) -> Dict[str, Any]:
    """Opportunity-normalized every-tick & event-level evaluator."""
    total_ticks = 0
    quiet_ticks = 0
    quiet_fa_ticks = 0
    quiet_episodes = 0
    quiet_episodes_with_fa = 0

    total_events = 0
    events_detected = 0
    events_exact = 0
    total_firings = 0
    tp_firings = 0

    b1_exact_roots = 0
    x_exact_roots = 0
    per_root: List[Dict[str, Any]] = []

    for root, gt_list in sorted(tick_truth_by_root.items()):
        root_fires = firings_by_root.get(root, {})
        n_ticks = len(gt_list)
        total_ticks += n_ticks
        total_firings += len(root_fires)

        # Build alert event windows
        alert_ticks = [g["tick"] for g in gt_list if g["is_alert"] == 1]
        alert_window_map: Dict[int, Dict[str, Any]] = {}
        for g in gt_list:
            if g["is_alert"] == 1:
                t0 = g["tick"]
                for dt in range(0, tol_ticks + 1):
                    alert_window_map[t0 + dt] = g

        # Quiet ticks & quiet episodes
        in_quiet_ep = False
        ep_has_fa = False
        r_quiet_ticks = 0
        r_quiet_fa = 0
        r_quiet_eps = 0
        r_quiet_ep_fa = 0
        for g in gt_list:
            t = g["tick"]
            if t not in alert_window_map:
                r_quiet_ticks += 1
                is_fa = t in root_fires
                if is_fa:
                    r_quiet_fa += 1
                if not in_quiet_ep:
                    in_quiet_ep = True
                    ep_has_fa = is_fa
                else:
                    ep_has_fa = ep_has_fa or is_fa
            else:
                if in_quiet_ep:
                    r_quiet_eps += 1
                    if ep_has_fa:
                        r_quiet_ep_fa += 1
                    in_quiet_ep = False
                    ep_has_fa = False
        if in_quiet_ep:
            r_quiet_eps += 1
            if ep_has_fa:
                r_quiet_ep_fa += 1

        quiet_ticks += r_quiet_ticks
        quiet_fa_ticks += r_quiet_fa
        quiet_episodes += r_quiet_eps
        quiet_episodes_with_fa += r_quiet_ep_fa

        # True positive firings
        r_tp_fires = sum(1 for t in root_fires if t in alert_window_map)
        tp_firings += r_tp_fires

        # Event-level recall & exact accuracy + same-cue flip checks
        r_events = [g for g in gt_list if g["is_alert"] == 1]
        r_det = 0
        r_exact = 0
        b1_pre_preds: List[str] = []
        b1_post_preds: List[str] = []
        xa_preds: List[str] = []
        xb_preds: List[str] = []

        for g in r_events:
            t0 = g["tick"]
            meta = parse_e4_world_truth(g["world_truth"])
            matched_txt = None
            for dt in range(0, tol_ticks + 1):
                if (t0 + dt) in root_fires:
                    matched_txt = root_fires[t0 + dt]
                    break
            if matched_txt is not None:
                r_det += 1
                ev = eval_e4_sample(meta, False, matched_txt)
                if ev["exact_ok"]:
                    r_exact += 1
                cons = parse_pred_consequence(False, matched_txt)
            else:
                cons = "ABSTAINED"

            sp = g["span_type"]
            if sp == "probe_b1_pre":
                b1_pre_preds.append(cons)
            elif sp == "probe_b1_post":
                b1_post_preds.append(cons)
            elif sp == "probe_ambig_x_ctx_a":
                xa_preds.append(cons)
            elif sp == "probe_ambig_x_ctx_b":
                xb_preds.append(cons)

        total_events += len(r_events)
        events_detected += r_det
        events_exact += r_exact

        b1_ok = ("C1" in b1_pre_preds) and ("C1NEW" in b1_post_preds)
        x_ok = ("C1" in xa_preds) and ("C2" in xb_preds)
        if b1_ok:
            b1_exact_roots += 1
        if x_ok:
            x_exact_roots += 1

        per_root.append({
            "root": int(root),
            "is_finite_all": bool(is_finite_all),
            "idle_sw_calls": int(idle_sw_calls),
            "total_ticks": n_ticks,
            "quiet_ticks": r_quiet_ticks,
            "quiet_fa_ticks": r_quiet_fa,
            "quiet_fa_per_100_ticks": round(100.0 * r_quiet_fa / max(1, r_quiet_ticks), 4),
            "n_events": len(r_events),
            "events_detected": r_det,
            "events_exact": r_exact,
            "total_firings": len(root_fires),
            "b1_c1_to_c1new_exact": b1_ok,
            "x_ctxA_vs_ctxB_exact": x_ok,
        })

    n_roots = max(1, len(tick_truth_by_root))
    return {
        "total_ticks_evaluated": total_ticks,
        "quiet_ticks_evaluated": quiet_ticks,
        "quiet_fa_ticks": quiet_fa_ticks,
        "quiet_fa_per_100_ticks": round(100.0 * quiet_fa_ticks / max(1, quiet_ticks), 4),
        "quiet_episodes": quiet_episodes,
        "quiet_episode_fa_rate": round(quiet_episodes_with_fa / max(1, quiet_episodes), 4),
        "n_events": total_events,
        "total_firings": total_firings,
        "event_recall": round(events_detected / max(1, total_events), 4),
        "event_precision": round(tp_firings / max(1, total_firings), 4),
        "event_exact_acc": round(events_exact / max(1, total_events), 4),
        "same_cue_b1_exact_c1_to_c1new": round(b1_exact_roots / n_roots, 4),
        "same_cue_x_ctxA_vs_ctxB_exact": round(x_exact_roots / n_roots, 4),
        "per_root": per_root,
    }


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
    ap.add_argument("--train-roots", default="19601,19602,19603,19604")
    ap.add_argument("--test-roots", default="19605,19606,19607,19608")
    ap.add_argument("--model-id", default=DEFAULT_QWEN_SNAPSHOT)
    ap.add_argument("--mid-layer", type=int, default=22)
    ap.add_argument("--k-tokens", type=int, default=6)
    ap.add_argument("--epochs", type=int, default=250)
    ap.add_argument("--tick-hz", type=float, default=50.0)
    ap.add_argument("--refractory-ticks", type=int, default=8)
    ap.add_argument(
        "--ckpt-out",
        default=str(Path.home() / ".cache/synaptic-continuum/SO09/c3_event_live_disc_ckpt.pt"),
    )
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--discovery-trace-out",
        default="experiments/EXP-0012-regenerative-computational-media/configs/so09_discovery/c3_event_live_disc.json",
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
    commit_sha = get_commit_sha()

    # 1. Collect EVERY tick from train_roots continuous streams
    tr_samples, tr_fin, tr_idle = collect_full_stream_train_ticks(
        train_roots, args.continuum_bin, args.world_json, args.theta_json
    )
    X_tr_raw = np.stack([s["features"] for s in tr_samples], axis=0)
    al_mask_tr = np.array([s["is_alert"] for s in tr_samples])
    scaler_mean, scaler_std = fit_train_only_scaler(X_tr_raw[al_mask_tr])
    X_tr = apply_scaler(X_tr_raw, scaler_mean, scaler_std)
    l22_proj = fit_train_only_l22_proj(X_tr[al_mask_tr], k_pca=16)
    X_tr_l22_raw = apply_l22_proj_6d(X_tr, l22_proj)  # 22-d
    l22_scale = float(max(1e-3, np.sqrt(np.mean(X_tr_l22_raw[al_mask_tr] ** 2))))
    X_tr_l22 = (X_tr_l22_raw / l22_scale).astype(np.float32)

    # 2. Load frozen Qwen3-0.6B (float32 MPS) & train AbstentionGate + L22 adapter + Linear Observer
    model, tok, prompt_ids, device_str, model_meta = load_frozen_qwen(
        args.model_id, device_str="auto", dtype_str="float32"
    )
    device = torch.device(device_str)
    _, adapter, _ = train_two_head_adapter(
        model, tok, prompt_ids, X_tr_l22, tr_samples,
        mid_layer=args.mid_layer, seed=train_roots[0], k_tokens=args.k_tokens,
        epochs=args.epochs, batch_size=8,
    )
    gate, tau = calibrate_stream_gate(X_tr_l22, tr_samples, device, seed=train_roots[0])
    bl_state = fit_e4_baselines(X_tr_l22, tr_samples)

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
        "bl_state": bl_state,
        "train_roots": train_roots,
        "world_json_sha256": world_sha256,
        "clip_bin_sha256": clip_sha256,
    }, ckpt_path)
    ckpt_sha256 = sha256_file(ckpt_path)

    # 3. TRUE Every-Tick Event-Driven Continuous Evaluation on disjoint test_roots
    cpp_finite_all = bool(tr_fin)
    idle_sw_max = tr_idle
    torch_finite_all = True
    all_bg_errors: List[str] = []

    tick_truth_by_root: Dict[int, List[Dict[str, Any]]] = {}
    feats_by_root: Dict[int, List[Tuple[int, np.ndarray]]] = {}
    qwen_firings_by_root: Dict[int, Dict[int, str]] = {}
    tick_firing_log: List[Dict[str, Any]] = []

    dt = 1.0 / max(1.0, args.tick_hz)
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
                    t_snap, x_l22_snap, p_sp = item
                    txt, f_ok, wall_ms, t_bef, t_aft = decode_qwen_prefix_timed(
                        model, tok, adapter, prompt_ids, x_l22_snap, args.mid_layer,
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

                x_norm = apply_scaler(feat[None, :], scaler_mean, scaler_std)[0]
                x_l22 = (apply_l22_proj_6d(x_norm, l22_proj) / l22_scale).astype(np.float32)
                with torch.no_grad():
                    p_speak = float(torch.sigmoid(gate(torch.tensor(x_l22[None, :], device=device))).item())
                if not np.isfinite(p_speak):
                    torch_finite_all = False

                # Purely state-driven every-tick gate with disclosed refractory debounce (ZERO rest guard)
                if p_speak >= tau and (t_cur - last_fire_tick) >= args.refractory_ticks:
                    last_fire_tick = t_cur
                    gen_q.put((t_cur, x_l22.copy(), p_speak))

                elapsed = time.monotonic() - t_loop
                if elapsed < dt:
                    time.sleep(dt - elapsed)

            # Keep continuum ticking concurrently while any queued Qwen generation finishes
            while (not gen_q.empty()) or worker_busy.is_set():
                ipc.step_tick()
                time.sleep(dt)

            gen_q.put(None)
            gen_q.join()
            th_w.join(timeout=10)

            # Retrieve ground truth ONLY after all live ticks & generations are complete
            gt_resp = ipc.get_ground_truth()
            tick_truth_by_root[root] = gt_resp["tick_truth"]
            feats_by_root[root] = root_feats
            qwen_firings_by_root[root] = root_emissions
        finally:
            cpp_finite_all &= bool(ipc.cpp_finite)
            idle_sw_max = max(idle_sw_max, ipc.idle_sw_calls)
            ipc.close()

    # 4. Evaluate EVENT_QWEN_L22
    fin_flag = bool(cpp_finite_all and torch_finite_all)
    qwen_res = evaluate_event_stream(tick_truth_by_root, qwen_firings_by_root, tol_ticks=1, is_finite_all=fin_flag, idle_sw_calls=idle_sw_max)
    ticks_during = [e["ticks_during_gen"] for e in tick_firing_log]

    # 5. Evaluate EVENT_LINEAR_OBSERVER (same gate + refractory, fast ridge observer on x_l22)
    lin_firings_by_root: Dict[int, Dict[int, str]] = {}
    for root, r_feats in feats_by_root.items():
        X_r = (apply_l22_proj_6d(
            apply_scaler(np.stack([f for _, f in r_feats], axis=0), scaler_mean, scaler_std),
            l22_proj,
        ) / l22_scale).astype(np.float32)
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
    lin_res = evaluate_event_stream(tick_truth_by_root, lin_firings_by_root, tol_ticks=1, is_finite_all=fin_flag, idle_sw_calls=idle_sw_max)

    # 6. RATE_MATCHED_PERIODIC (exact same firing rate as EVENT_QWEN_L22)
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
                x_l22 = (apply_l22_proj_6d(apply_scaler(feat[None, :], scaler_mean, scaler_std)[0], l22_proj) / l22_scale).astype(np.float32)
                txt, f_ok, _, _, _ = decode_qwen_prefix_timed(
                    model, tok, adapter, prompt_ids, x_l22, args.mid_layer, decoder_only=False
                )
                torch_finite_all &= bool(f_ok)
                r_map[t_cur] = txt
        per_firings_by_root[root] = r_map
    periodic_res = evaluate_event_stream(tick_truth_by_root, per_firings_by_root, tol_ticks=1, is_finite_all=fin_flag, idle_sw_calls=idle_sw_max)

    # 7. DECODER_ONLY (zeroed state on the exact same fired ticks as EVENT_QWEN_L22)
    dec_firings_by_root: Dict[int, Dict[int, str]] = {}
    for root, r_fires in qwen_firings_by_root.items():
        r_map = {}
        x_zero = np.zeros(X_tr_l22.shape[1], dtype=np.float32)
        for t_cur in sorted(r_fires.keys()):
            txt, f_ok, _, _, _ = decode_qwen_prefix_timed(
                model, tok, adapter, prompt_ids, x_zero, args.mid_layer, decoder_only=True
            )
            torch_finite_all &= bool(f_ok)
            r_map[t_cur] = txt
        dec_firings_by_root[root] = r_map
    dec_res = evaluate_event_stream(tick_truth_by_root, dec_firings_by_root, tol_ticks=1, is_finite_all=fin_flag, idle_sw_calls=idle_sw_max)

    # 8. SHUFFLED_STATE (deranged state across ticks through exact same gate + adapter)
    shuf_firings_by_root: Dict[int, Dict[int, str]] = {}
    rng = random.Random(test_roots[0] + 17)
    for root, r_feats in feats_by_root.items():
        perm = make_derangement(len(r_feats), rng)
        r_map = {}
        last_f = -999
        for i, (t_cur, _) in enumerate(r_feats):
            feat_shuf = r_feats[perm[i]][1]
            x_l22 = (apply_l22_proj_6d(apply_scaler(feat_shuf[None, :], scaler_mean, scaler_std)[0], l22_proj) / l22_scale).astype(np.float32)
            with torch.no_grad():
                p_sp = float(torch.sigmoid(gate(torch.tensor(x_l22[None, :], device=device))).item())
            if p_sp >= tau and (t_cur - last_f) >= args.refractory_ticks:
                last_f = t_cur
                txt, f_ok, _, _, _ = decode_qwen_prefix_timed(
                    model, tok, adapter, prompt_ids, x_l22, args.mid_layer, decoder_only=False
                )
                torch_finite_all &= bool(f_ok)
                r_map[t_cur] = txt
        shuf_firings_by_root[root] = r_map
    shuf_res = evaluate_event_stream(tick_truth_by_root, shuf_firings_by_root, tol_ticks=1, is_finite_all=fin_flag, idle_sw_calls=idle_sw_max)

    hf_sha = Path(args.model_id).name if "snapshots" in args.model_id else "c1899de289a04d12100db370d81485cdf75e47ca"
    payload = {
        "schema": "so09_c3_true_event_live_v1",
        "commit_sha": commit_sha,
        "hf_sha": hf_sha,
        "used_clip": bool(w_payload.get("used_clip", True)),
        "clip_bin_sha256": clip_sha256,
        "world_json_sha256": world_sha256,
        "ckpt_path": str(ckpt_path),
        "ckpt_sha256": ckpt_sha256,
        "transductive": False,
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
