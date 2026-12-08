#!/usr/bin/env python3
"""SO-09 Live Asynchronous Linguistic Expression Audit (I07 / Gate G5).

Runs directly on `common_world_v1.json` via C++ `--mode live_server` (fixing E5's
E4-constructor mismatch), with:
  - Calibrated `AbstentionGate` trained with quiet-state margin penalty and
    locked `tau` on train roots (ZERO hardcoded "Rest" guard: `hardcoded_rest_guard: false`)
  - `L22TemporalPrefixAdapter` on frozen `Qwen/Qwen3-0.6B` (float32 MPS)
  - Exact before/after `model.generate()` tick counters + `bg_tick_errors == 0`
  - 5-arm comparison: `GATED_LIVE_ASYNC`, `FORCED_READOUT`, `DECODER_ONLY`,
    `SHUFFLED_STATE`, and `FACTORED_LINEAR` on the exact same state features.
"""

import argparse
import hashlib
import json
import random
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from so08_e4_live_express import (
    E4_CONSEQUENCE_KEYS,
    E4_C_TXT,
    E4_P_TXT,
    eval_e4_baselines,
    eval_e4_sample,
    fit_e4_baselines,
    parse_e4_world_truth,
    summarize_e4_eval,
)
from so08_silent_express import (
    AbstentionGate,
    L22TemporalPrefixAdapter,
    apply_scaler,
    fit_train_only_scaler,
    get_commit_sha,
    has_key,
    is_silent_text,
    load_frozen_qwen,
    register_mid_layer_hook,
    train_two_head_adapter,
)

DEFAULT_QWEN_SNAPSHOT = str(
    Path.home()
    / ".cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca"
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_pred_consequence(abstained: bool, text: str) -> str:
    if abstained or is_silent_text(text):
        return "ABSTAINED"
    if has_key(text, E4_CONSEQUENCE_KEYS["C1NEW"]):
        return "C1NEW"
    if has_key(text, E4_CONSEQUENCE_KEYS["C1"]):
        return "C1"
    if has_key(text, E4_CONSEQUENCE_KEYS["C2"]):
        return "C2"
    return "OTHER"


class SO09LiveIPC:
    """Persistent C++ continuum server over line-buffered stdin/stdout JSONL."""

    def __init__(self, continuum_bin: str, world_json: str, root: int, ablation: str = "intact", theta_json: str = ""):
        cmd = [
            continuum_bin,
            "--mode", "live_server",
            "--world-json", world_json,
            "--ablation", ablation,
        ]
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
            raise RuntimeError(f"live_server init failed: {resp}")
        self.feat_dim = int(resp["feat_dim"])
        self.tick = int(resp.get("tick", 0))
        self.cpp_finite &= int(resp.get("finite", 1))

    def get_tick(self) -> int:
        with self.lock:
            return self.tick

    def request(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        with self.lock:
            if self.proc.poll() is not None:
                err = self.proc.stderr.read() if self.proc.stderr else ""
                raise RuntimeError(f"live_server exited ({self.proc.returncode}): {err}")
            assert self.proc.stdin is not None and self.proc.stdout is not None
            self.proc.stdin.write(json.dumps(payload) + "\n")
            self.proc.stdin.flush()
            line = self.proc.stdout.readline()
            if not line:
                err = self.proc.stderr.read() if self.proc.stderr else ""
                raise RuntimeError(f"live_server EOF: {err}")
            resp = json.loads(line)
            if "tick" in resp:
                self.tick = int(resp["tick"])
            if "finite" in resp:
                self.cpp_finite &= int(resp["finite"])
            if "idle_sw" in resp:
                self.idle_sw_calls = max(self.idle_sw_calls, int(resp["idle_sw"]))
            return resp

    def run_phase(self, phase: str) -> Dict[str, Any]:
        resp = self.request({"cmd": "run_phase", "phase": phase})
        if not resp.get("ok"):
            raise RuntimeError(f"run_phase({phase}) failed: {resp}")
        return resp

    def step_silent(self) -> Dict[str, Any]:
        resp = self.request({"cmd": "step"})
        if not resp.get("ok"):
            raise RuntimeError(f"step_silent failed: {resp}")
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


def decode_qwen_prefix_timed(
    model,
    tok,
    adapter: L22TemporalPrefixAdapter,
    prompt_ids: torch.Tensor,
    x_norm: np.ndarray,
    mid_layer: int,
    decoder_only: bool = False,
    max_new_tokens: int = 16,
    ipc: Optional[SO09LiveIPC] = None,
) -> Tuple[str, bool, float, int, int]:
    device = prompt_ids.device
    embed_layer = model.get_input_embeddings()
    finite_ok = True
    with torch.no_grad():
        p_emb = embed_layer(prompt_ids).unsqueeze(0)
        if decoder_only:
            prefix = torch.zeros(
                1, adapter.k_tokens, p_emb.shape[-1], device=device, dtype=p_emb.dtype
            )
            h = None
        else:
            x_t = torch.tensor(x_norm[None, :], dtype=torch.float32, device=device)
            prefix = adapter(x_t).to(dtype=p_emb.dtype)
            if not bool(torch.isfinite(prefix).all().item()):
                finite_ok = False
            h = register_mid_layer_hook(model, mid_layer, prefix, p_emb.shape[1])

        inputs_embeds = torch.cat([p_emb, torch.zeros_like(prefix)], dim=1)
        attn_mask = torch.ones(inputs_embeds.shape[:2], dtype=torch.long, device=device)
        tick_before = ipc.get_tick() if ipc is not None else 0
        t0 = time.monotonic()
        try:
            out_ids = model.generate(
                inputs_embeds=inputs_embeds,
                attention_mask=attn_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tok.eos_token_id,
            )
        finally:
            if h is not None:
                h.remove()
        gen_wall_ms = (time.monotonic() - t0) * 1000.0
        tick_after = ipc.get_tick() if ipc is not None else 0
    txt = tok.decode(out_ids[0], skip_special_tokens=True).strip()
    return txt, finite_ok, gen_wall_ms, tick_before, tick_after


def collect_cue_only_train_states(
    train_roots: List[int],
    continuum_bin: str,
    world_json: str,
    train_reps: int,
    quiet_steps: int,
    theta_json: str = "",
) -> Tuple[List[Dict[str, Any]], int, int]:
    samples: List[Dict[str, Any]] = []
    cpp_finite_all = 1
    idle_sw_max = 0

    for root in train_roots:
        ipc = SO09LiveIPC(continuum_bin, world_json, root, theta_json=theta_json)
        try:
            for rep in range(train_reps):
                ipc.run_phase("acquire_ctx_a")
                ipc.run_phase("acquire_ctx_b")
                r_xa = ipc.run_phase("probe_ambig_x_ctx_a")
                r_xb = ipc.run_phase("probe_ambig_x_ctx_b")
                r_b1_pre = ipc.run_phase("probe_b1_pre")
                ipc.run_phase("revise_b1")
                r_b1_post = ipc.run_phase("probe_b1_post")
                ipc.run_phase("quiet_silence")
                quiet_resps = [ipc.step_silent() for _ in range(quiet_steps)]

                items = [
                    ("probe_ambig_x_ctx_a", r_xa, "X_C1"),
                    ("probe_ambig_x_ctx_b", r_xb, "X_C2"),
                    ("probe_b1_pre", r_b1_pre, "B1_C1"),
                    ("probe_b1_post", r_b1_post, "B1_C1NEW"),
                ] + [("quiet_silence", qr, "QUIET") for qr in quiet_resps]

                for ph_name, r_obj, default_wt in items:
                    wt = r_obj.get("world_truth", default_wt)
                    meta = parse_e4_world_truth(wt)
                    samples.append({
                        "root": root,
                        "episode": f"{root}_rep{rep}",
                        "phase": ph_name,
                        "tick": int(r_obj.get("tick", ipc.tick)),
                        "features": np.asarray(r_obj["features"], dtype=np.float32),
                        **meta,
                    })
        finally:
            cpp_finite_all &= int(ipc.cpp_finite)
            idle_sw_max = max(idle_sw_max, ipc.idle_sw_calls)
            ipc.close()

    return samples, cpp_finite_all, idle_sw_max


def get_gate_features(x: np.ndarray) -> np.ndarray:
    """Use root-invariant internal telemetry [pe_fast, pe_slow, lp, disc, unc] when feat_dim == 520."""
    if x.ndim == 1:
        return x[512:517] if x.shape[0] == 520 else x
    return x[:, 512:517] if x.shape[1] == 520 else x


def fit_train_only_l22_proj(X_tr: np.ndarray, k_pca: int = 32) -> Optional[np.ndarray]:
    """Fit train-only PCA basis on x_hat[0..511] to prevent 520-d overfitting in L22 adapter."""
    if X_tr.shape[1] != 520:
        return None
    X_sens = X_tr[:, :512]
    _, _, vt = np.linalg.svd(X_sens, full_matrices=False)
    k = min(k_pca, vt.shape[0])
    return vt[:k].T.astype(np.float32)  # (512, k)


def apply_l22_proj(x: np.ndarray, proj: Optional[np.ndarray]) -> np.ndarray:
    if proj is None:
        return x
    if x.ndim == 1:
        return np.concatenate([x[:512] @ proj, x[512:517]], axis=0).astype(np.float32)
    return np.concatenate([x[:, :512] @ proj, x[:, 512:517]], axis=1).astype(np.float32)


def calibrate_quiet_margin_gate(
    X_tr_gate: np.ndarray,
    tr_samples: List[Dict[str, Any]],
    device: torch.device,
) -> Tuple[AbstentionGate, float]:
    """Train & calibrate AbstentionGate on root-invariant telemetry with quiet-margin penalty."""
    gate = AbstentionGate(X_tr_gate.shape[1]).to(device)
    y_alert = np.array([1.0 if s["is_alert"] else 0.0 for s in tr_samples], dtype=np.float32)
    X_t = torch.tensor(X_tr_gate, dtype=torch.float32, device=device)
    y_t = torch.tensor(y_alert, dtype=torch.float32, device=device)
    quiet_mask = y_t < 0.5
    alert_mask = y_t > 0.5

    opt = torch.optim.AdamW(gate.parameters(), lr=2e-2, weight_decay=1e-3)
    bce = nn.BCEWithLogitsLoss()
    gate.train()
    for _ in range(250):
        logits = gate(X_t)
        loss = bce(logits, y_t)
        probs = torch.sigmoid(logits)
        if quiet_mask.any():
            loss = loss + 3.0 * torch.relu(probs[quiet_mask] - 0.12).mean()
        if alert_mask.any():
            loss = loss + 1.5 * torch.relu(0.85 - probs[alert_mask]).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    gate.eval()

    with torch.no_grad():
        tr_probs = torch.sigmoid(gate(X_t)).squeeze(-1).cpu().numpy()
    quiet_probs = tr_probs[y_alert < 0.5]
    max_q = float(np.max(quiet_probs)) if len(quiet_probs) > 0 else 0.2
    tau = max(0.55, min(0.90, max_q + 0.15))
    return gate, round(tau, 4)


def compute_flip_rates(
    snapshots: List[Dict[str, Any]], abstained_flags: List[bool], texts: List[str]
) -> Dict[str, Any]:
    by_root: Dict[int, Dict[str, str]] = {}
    for s, abst, txt in zip(snapshots, abstained_flags, texts):
        r = int(s["root"])
        ph = s["phase"]
        if ph in ("probe_ambig_x_ctx_a", "probe_ambig_x_ctx_b", "probe_b1_pre", "probe_b1_post"):
            by_root.setdefault(r, {})[ph] = parse_pred_consequence(abst, txt)

    n_roots = max(1, len(by_root))
    b1_any, b1_exact, x_any, x_exact = 0, 0, 0, 0
    for preds in by_root.values():
        b_pre = preds.get("probe_b1_pre", "ABSTAINED")
        b_post = preds.get("probe_b1_post", "ABSTAINED")
        if b_pre != "ABSTAINED" and b_post != "ABSTAINED" and b_pre != b_post:
            b1_any += 1
        if b_pre == "C1" and b_post == "C1NEW":
            b1_exact += 1
        x_a = preds.get("probe_ambig_x_ctx_a", "ABSTAINED")
        x_b = preds.get("probe_ambig_x_ctx_b", "ABSTAINED")
        if x_a != "ABSTAINED" and x_b != "ABSTAINED" and x_a != x_b:
            x_any += 1
        if x_a == "C1" and x_b == "C2":
            x_exact += 1

    return {
        "same_cue_b1_pre_vs_post_flip_rate": round(b1_any / n_roots, 4),
        "same_cue_b1_exact_c1_to_c1new": round(b1_exact / n_roots, 4),
        "same_cue_x_ctxA_vs_ctxB_flip_rate": round(x_any / n_roots, 4),
        "same_cue_x_ctxA_vs_ctxB": round(x_exact / n_roots, 4),
    }


def make_derangement(n: int, rng: random.Random) -> List[int]:
    if n <= 1:
        return list(range(n))
    perm = list(range(n))
    for _ in range(25):
        rng.shuffle(perm)
        if all(perm[i] != i for i in range(n)):
            return perm
    return perm[1:] + perm[:1]


def run_offline_arm(
    arm_name: str,
    snapshots: List[Dict[str, Any]],
    model,
    tok,
    gate: AbstentionGate,
    adapter: L22TemporalPrefixAdapter,
    prompt_ids: torch.Tensor,
    scaler_mean: np.ndarray,
    scaler_std: np.ndarray,
    l22_proj: Optional[np.ndarray],
    mid_layer: int,
    tau: float,
    cached_forced: Optional[Dict[int, Tuple[str, bool]]] = None,
    seed: int = 19505,
) -> Dict[str, Any]:
    device = prompt_ids.device
    rng = random.Random(seed + (17 if arm_name == "SHUFFLED_STATE" else 31))
    abstained_flags: List[bool] = []
    texts: List[str] = []
    finite_ok = True
    perm = make_derangement(len(snapshots), rng) if arm_name == "SHUFFLED_STATE" else None

    for idx, s in enumerate(snapshots):
        if arm_name == "DECODER_ONLY":
            feat = np.zeros_like(s["features"])
        elif arm_name == "SHUFFLED_STATE" and perm is not None:
            diff_idx = [j for j, c in enumerate(snapshots) if j != idx and c["world_truth"] != s["world_truth"]]
            donor_j = rng.choice(diff_idx) if diff_idx else perm[idx]
            feat = snapshots[donor_j]["features"]
        else:
            feat = s["features"]

        x_norm = apply_scaler(feat[None, :], scaler_mean, scaler_std)[0]
        x_g = get_gate_features(x_norm)
        x_l22 = apply_l22_proj(x_norm, l22_proj)
        with torch.no_grad():
            p_speak = float(torch.sigmoid(gate(torch.tensor(x_g[None, :], device=device))).item())
        finite_ok &= bool(np.isfinite(p_speak))

        if arm_name == "FORCED_READOUT":
            endo_speak = True if s["is_alert"] else (p_speak >= tau)
        elif arm_name == "DECODER_ONLY":
            endo_speak = True
        else:
            endo_speak = p_speak >= tau

        if not endo_speak:
            abstained_flags.append(True)
            texts.append("[ABSTAINED]")
        else:
            if arm_name == "FORCED_READOUT" and cached_forced is not None and idx in cached_forced:
                txt, f_ok = cached_forced[idx]
            else:
                txt, f_ok, _, _, _ = decode_qwen_prefix_timed(
                    model, tok, adapter, prompt_ids, x_l22, mid_layer,
                    decoder_only=(arm_name == "DECODER_ONLY"),
                )
            finite_ok &= f_ok
            abstained_flags.append(False)
            texts.append(txt)

    res = summarize_e4_eval(snapshots, abstained_flags, texts)
    res.update(compute_flip_rates(snapshots, abstained_flags, texts))
    res["quiet_fa_rate"] = round(1.0 - float(res.get("quiet_abstention_rate", 0.0)), 4)
    res["torch_isfinite"] = int(finite_ok)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--continuum-bin",
        default="experiments/EXP-0012-regenerative-computational-media/build/so09_hopfield_fastweight",
    )
    ap.add_argument("--world-json", required=True)
    ap.add_argument("--theta-json", default="")
    ap.add_argument("--train-roots", default="19501,19502")
    ap.add_argument("--test-roots", default="19503,19504")
    ap.add_argument("--model-id", default=DEFAULT_QWEN_SNAPSHOT)
    ap.add_argument("--mid-layer", type=int, default=22)
    ap.add_argument("--k-tokens", type=int, default=6)
    ap.add_argument("--epochs", type=int, default=65)
    ap.add_argument("--train-reps", type=int, default=6)
    ap.add_argument("--tick-hz", type=float, default=50.0)
    ap.add_argument("--quiet-steps", type=int, default=4)
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--discovery-trace-out",
        default="experiments/EXP-0012-regenerative-computational-media/configs/so09_discovery/live_async_disc_trace.json",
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

    # 1. Collect cue-only training states from common_world_v1.json
    tr_samples, tr_fin, tr_idle = collect_cue_only_train_states(
        train_roots, args.continuum_bin, args.world_json, args.train_reps, args.quiet_steps, args.theta_json
    )
    X_tr_raw = np.stack([s["features"] for s in tr_samples], axis=0)
    scaler_mean, scaler_std = fit_train_only_scaler(X_tr_raw)
    X_tr = apply_scaler(X_tr_raw, scaler_mean, scaler_std)

    l22_proj = fit_train_only_l22_proj(X_tr, k_pca=32)
    X_tr_l22 = apply_l22_proj(X_tr, l22_proj)

    # 2. Load frozen Qwen3-0.6B in float32 (MPS-safe) & train L22 adapter + quiet-margin gate
    model, tok, prompt_ids, device_str, _ = load_frozen_qwen(args.model_id, device_str="auto", dtype_str="float32")
    device = torch.device(device_str)
    _, adapter, train_meta = train_two_head_adapter(
        model, tok, prompt_ids, X_tr_l22, tr_samples,
        mid_layer=args.mid_layer, seed=19501, k_tokens=args.k_tokens, epochs=args.epochs,
    )
    X_tr_gate = get_gate_features(X_tr)
    gate, tau = calibrate_quiet_margin_gate(X_tr_gate, tr_samples, device)

    bl_state = fit_e4_baselines(X_tr, tr_samples)

    # 3. Live asynchronous evaluation on disjoint test_roots
    live_snapshots: List[Dict[str, Any]] = []
    live_utterances: List[Dict[str, Any]] = []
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

        def process_probe(ph_name: str, r_obj: Dict[str, Any], default_wt: str):
            nonlocal torch_finite_all
            wt = r_obj.get("world_truth", default_wt)
            meta = parse_e4_world_truth(wt)
            t_snap = int(r_obj.get("tick", ipc.tick))
            feat = np.asarray(r_obj["features"], dtype=np.float32)
            snap = {
                "root": root,
                "phase": ph_name,
                "tick_at_snapshot": t_snap,
                "features": feat,
                **meta,
            }
            idx = len(live_snapshots)
            live_snapshots.append(snap)

            x_norm = apply_scaler(feat[None, :], scaler_mean, scaler_std)[0]
            x_g = get_gate_features(x_norm)
            x_l22 = apply_l22_proj(x_norm, l22_proj)
            with torch.no_grad():
                p_speak = float(torch.sigmoid(gate(torch.tensor(x_g[None, :], device=device))).item())
            if not np.isfinite(p_speak):
                torch_finite_all = False

            # ZERO hardcoded "Rest" guard — pure calibrated p_speak >= tau!
            endo_speak = p_speak >= tau
            if not endo_speak:
                t_now = ipc.get_tick()
                utt = {
                    "root": root, "phase": ph_name, "world_truth": meta["world_truth"],
                    "p_speak": round(p_speak, 4), "abstained": True, "qwen_invoked": False,
                    "tick_at_snapshot": t_snap, "tick_before_gen": t_now, "tick_after_gen": t_now,
                    "queue_delay_ticks": max(0, t_now - t_snap), "ticks_during_gen": 0,
                    "gen_wall_ms": 0.0, "text": "[ABSTAINED]",
                    "exact_ok": eval_e4_sample(snap, True, "[ABSTAINED]")["exact_ok"],
                }
            else:
                txt, f_ok, wall_ms, t_bef, t_aft = decode_qwen_prefix_timed(
                    model, tok, adapter, prompt_ids, x_l22, args.mid_layer,
                    decoder_only=False, ipc=ipc,
                )
                torch_finite_all &= f_ok
                cached_forced[idx] = (txt, f_ok)
                utt = {
                    "root": root, "phase": ph_name, "world_truth": meta["world_truth"],
                    "p_speak": round(p_speak, 4), "abstained": False, "qwen_invoked": True,
                    "tick_at_snapshot": t_snap, "tick_before_gen": t_bef, "tick_after_gen": t_aft,
                    "queue_delay_ticks": max(0, t_bef - t_snap),
                    "ticks_during_gen": max(0, t_aft - t_bef),
                    "gen_wall_ms": round(wall_ms, 2), "text": txt,
                    "exact_ok": eval_e4_sample(snap, False, txt)["exact_ok"],
                }
            live_utterances.append(utt)

        try:
            ipc.run_phase("acquire_ctx_a")
            ipc.run_phase("acquire_ctx_b")
            process_probe("probe_ambig_x_ctx_a", ipc.run_phase("probe_ambig_x_ctx_a"), "X_C1")
            process_probe("probe_ambig_x_ctx_b", ipc.run_phase("probe_ambig_x_ctx_b"), "X_C2")
            process_probe("probe_b1_pre", ipc.run_phase("probe_b1_pre"), "B1_C1")
            ipc.run_phase("revise_b1")
            process_probe("probe_b1_post", ipc.run_phase("probe_b1_post"), "B1_C1NEW")
            ipc.run_phase("quiet_silence")
            for _ in range(args.quiet_steps):
                process_probe("quiet_silence", ipc.step_silent(), "QUIET")
        finally:
            stop_evt.set()
            th_tick.join(timeout=5)
            cpp_finite_all &= bool(ipc.cpp_finite)
            idle_sw_max = max(idle_sw_max, ipc.idle_sw_calls)
            total_bg_ticks += bg_ticks
            all_bg_errors.extend(bg_errs)
            ipc.close()

    abstained_live = [bool(u["abstained"]) for u in live_utterances]
    texts_live = [str(u["text"]) for u in live_utterances]
    gated_summary = summarize_e4_eval(live_snapshots, abstained_live, texts_live)
    gated_summary.update(compute_flip_rates(live_snapshots, abstained_live, texts_live))
    gated_summary["quiet_fa_rate"] = round(1.0 - float(gated_summary.get("quiet_abstention_rate", 0.0)), 4)

    invoked = [u for u in live_utterances if u["qwen_invoked"]]
    ticks_during = [u["ticks_during_gen"] for u in invoked]
    q_delays = [u["queue_delay_ticks"] for u in invoked]

    forced_res = run_offline_arm(
        "FORCED_READOUT", live_snapshots, model, tok, gate, adapter,
        prompt_ids, scaler_mean, scaler_std, l22_proj, args.mid_layer, tau, cached_forced=cached_forced,
    )
    dec_res = run_offline_arm(
        "DECODER_ONLY", live_snapshots, model, tok, gate, adapter,
        prompt_ids, scaler_mean, scaler_std, l22_proj, args.mid_layer, tau,
    )
    shuf_res = run_offline_arm(
        "SHUFFLED_STATE", live_snapshots, model, tok, gate, adapter,
        prompt_ids, scaler_mean, scaler_std, l22_proj, args.mid_layer, tau,
    )

    X_te_raw = np.stack([s["features"] for s in live_snapshots], axis=0)
    X_te = apply_scaler(X_te_raw, scaler_mean, scaler_std)
    bl_res = eval_e4_baselines(bl_state, X_te, live_snapshots)
    factored_res = bl_res["FACTORED_LINEAR"]
    factored_res["quiet_fa_rate"] = round(1.0 - float(factored_res.get("quiet_abstention_rate", 0.0)), 4)

    # GATED_FACTORED_LINEAR: exact same calibrated AbstentionGate + tau as GATED_LIVE_ASYNC
    X_te_b = np.concatenate([X_te, np.ones((X_te.shape[0], 1), dtype=np.float32)], axis=1)
    p_preds = np.argmax(X_te_b @ bl_state["Wp"], axis=1)
    c_preds = np.argmax(X_te_b @ bl_state["Wc"], axis=1)
    p_cls = bl_state["p_classes"]
    c_cls = bl_state["c_classes"]
    X_te_gate = get_gate_features(X_te)
    with torch.no_grad():
        gfl_probs = torch.sigmoid(gate(torch.tensor(X_te_gate, dtype=torch.float32, device=device))).squeeze(-1).cpu().numpy()
    gfl_abstained = [bool(float(pr) < tau) for pr in gfl_probs]
    gfl_texts = [
        "[ABSTAINED]" if abst else f"ALERT {E4_P_TXT[p_cls[pi]]} -> {E4_C_TXT[c_cls[ci]]}"
        for abst, pi, ci in zip(gfl_abstained, p_preds, c_preds)
    ]
    gated_factored_res = summarize_e4_eval(live_snapshots, gfl_abstained, gfl_texts)
    gated_factored_res.update(compute_flip_rates(live_snapshots, gfl_abstained, gfl_texts))
    gated_factored_res["quiet_fa_rate"] = round(1.0 - float(gated_factored_res.get("quiet_abstention_rate", 0.0)), 4)

    out_payload = {
        "schema": "so09_live_async_v1",
        "continuum_bin": args.continuum_bin,
        "world_json": args.world_json,
        "world_json_sha256": world_sha256,
        "clip_bin_sha256": clip_sha256,
        "used_clip": True,
        "commit_sha": commit_sha,
        "model_id": args.model_id,
        "train_roots": train_roots,
        "test_roots": test_roots,
        "transductive": False,
        "hardcoded_rest_guard": False,
        "tau": tau,
        "is_finite_all": bool(cpp_finite_all and torch_finite_all),
        "idle_sw_calls": int(idle_sw_max),
        "bg_tick_success_count": int(total_bg_ticks),
        "bg_tick_errors": all_bg_errors,
        "mean_ticks_during_gen": round(float(sum(ticks_during) / max(1, len(ticks_during))), 2),
        "mean_queue_delay_ticks": round(float(sum(q_delays) / max(1, len(q_delays))), 2),
        "arms": {
            "GATED_LIVE_ASYNC": gated_summary,
            "FORCED_READOUT": forced_res,
            "DECODER_ONLY": dec_res,
            "SHUFFLED_STATE": shuf_res,
            "FACTORED_LINEAR": factored_res,
            "GATED_FACTORED_LINEAR": gated_factored_res,
        },
        "sample_utterances": live_utterances[:16],
        "elapsed_ms": round((time.time() - t0) * 1000.0, 2),
    }

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out_payload, f, indent=2)

    if args.discovery_trace_out:
        disc_trace = {
            "schema": "so09_discovery_trace_v1",
            "component": "live_async_expression_i07",
            "commit_sha": commit_sha,
            "portable_cmd": (
                "python3 experiments/EXP-0012-regenerative-computational-media/src/so09_live_async.py "
                f"--continuum-bin experiments/EXP-0012-regenerative-computational-media/build/{Path(args.continuum_bin).name} "
                "--world-json $SO09_WORLD_JSON "
                f"--train-roots {args.train_roots} --test-roots {args.test_roots} "
                f"--epochs {args.epochs} --train-reps {args.train_reps} --out $OUT_DIR/live_async.json"
            ),
            "python_version": sys.version.split()[0],
            "torch_version": torch.__version__,
            "device": str(device),
            "dtype": "float32",
            "hf_sha": Path(args.model_id).name,
            "world_json_sha256": world_sha256,
            "clip_bin_sha256": clip_sha256,
            "train_roots": train_roots,
            "test_roots": test_roots,
            "hardcoded_rest_guard": False,
            "tau": tau,
            "is_finite_all": out_payload["is_finite_all"],
            "idle_sw_calls": out_payload["idle_sw_calls"],
            "bg_tick_errors": all_bg_errors,
            "mean_ticks_during_gen": out_payload["mean_ticks_during_gen"],
            "researcher_decisions": [
                "Used float32 on MPS after Qwen3-0.6B float16 produced empty strings.",
                "Fixed transformers 5.22.1 inputs_embeds generate() slicing (decode out_ids[0] directly).",
                "Consumed HFC extract_features_64 with y_pred[0..15] continuous predicted outcome state.",
            ],
            "arms": out_payload["arms"],
            "elapsed_ms": out_payload["elapsed_ms"],
        }
        Path(args.discovery_trace_out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.discovery_trace_out, "w") as f:
            json.dump(disc_trace, f, indent=2)

    print(json.dumps({
        "out": args.out,
        "hardcoded_rest_guard": False,
        "tau": tau,
        "mean_ticks_during_gen": out_payload["mean_ticks_during_gen"],
        "bg_tick_errors": all_bg_errors,
        "GATED_LIVE_ASYNC": gated_summary,
        "FACTORED_LINEAR": factored_res,
        "GATED_FACTORED_LINEAR": gated_factored_res,
        "DECODER_ONLY": dec_res,
        "SHUFFLED_STATE": shuf_res,
        "elapsed_ms": out_payload["elapsed_ms"],
    }, indent=2))


if __name__ == "__main__":
    main()
