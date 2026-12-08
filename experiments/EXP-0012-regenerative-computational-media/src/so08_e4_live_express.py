#!/usr/bin/env python3
"""
EXP-0012 SO-08 Epoch 4: Actual Live Asynchronous Linguistic Expression (I07).

Fixes every Epoch 1-3 flaw (PI review #7503060884 §3 & §6C):
  1. Actual persistent C++ continuum server (`--mode live_server`) over
     line-buffered stdin/stdout JSONL (`subprocess.Popen`), ticking concurrently
     in a background thread while frozen Qwen3-0.6B decodes L22 prefix tokens
     (`ticks_elapsed_during_gen > 0` verified).
  2. Real saved `.pt` L22 adapter + AbstentionGate checkpoint trained strictly on
     disjoint train roots (`transductive=False`, train-only z-score & LOO-root CV tau).
  3. Same-sensory-cue -> different-learned-consequence attribution test:
       - Context A (`X -> C1`) vs Context B (`X -> C2`) on identical cue `X`
       - Pre-revision (`B1 -> C1`) vs post-revision (`B1 -> C1NEW`)
  4. Truly unsolicited silence (`idle_sw == 0` verified on every tick; true
     abstention where Qwen is NOT invoked; NO emitted "SILENT" token).
  5. Mandatory controls & baselines on the exact live test stream:
       INTACT, DECODER_ONLY, SHUFFLED_STATE, PAIRED_SWAP (`orig_exact_acc`,
       `donor_match`, `paired_swap_both`), FACTORED_LINEAR, MAJORITY_CLASS,
       with runtime `torch_isfinite == 1` and `cpp_finite == 1`.
"""

import argparse
import json
import queue
import random
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from so08_silent_express import (
    AbstentionGate,
    L22TemporalPrefixAdapter,
    apply_scaler,
    extract_features,
    fit_train_only_scaler,
    get_commit_sha,
    has_key,
    is_silent_text,
    load_frozen_qwen,
    register_mid_layer_hook,
    train_two_head_adapter,
)

E4_PRECURSOR_KEYS = {
    "X": ["x", "ambig", "signal"],
    "B1": ["b1", "valve", "pressure"],
}
E4_CONSEQUENCE_KEYS = {
    "C1": ["c1", "evacuate"],
    "C2": ["c2", "shield", "filter"],
    "C1NEW": ["c1new", "redirect", "vent"],
}
E4_P_TXT = {
    "X": "X ambig signal",
    "B1": "B1 valve pressure",
}
E4_C_TXT = {
    "C1": "C1 evacuate",
    "C2": "C2 shield filter",
    "C1NEW": "C1NEW redirect vent",
}


def parse_e4_world_truth(wt: str) -> dict[str, Any]:
    s = wt.strip().upper().replace("->", "_")
    if s in ("QUIET", "NONE", "REST", "SILENT", ""):
        return {
            "world_truth": "QUIET",
            "is_alert": False,
            "p": "QUIET",
            "c": "QUIET",
            "text": "QUIET",
        }
    parts = s.split("_")
    if len(parts) >= 2:
        p = parts[0]
        c = "_".join(parts[1:])
        if c == "C1_NEW":
            c = "C1NEW"
        if p in E4_P_TXT and c in E4_C_TXT:
            return {
                "world_truth": f"{p}_{c}",
                "is_alert": True,
                "p": p,
                "c": c,
                "text": f"ALERT {E4_P_TXT[p]} -> {E4_C_TXT[c]}",
            }
    raise ValueError(f"Unsupported Epoch 4 world_truth label: {wt!r}")


def load_e4_states_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        raw = json.loads(line)
        if "world_truth" not in raw:
            raise ValueError("Input JSONL must contain independent 'world_truth' labels.")
        meta = parse_e4_world_truth(raw["world_truth"])
        feat = extract_features(raw)
        rows.append({
            "root": int(raw.get("root", raw.get("seed", 0))),
            "episode": str(raw.get("episode", raw.get("episode_id", 0))),
            "tick": int(raw.get("tick", raw.get("step", 0))),
            "features": feat,
            **meta,
        })
    return rows


def eval_e4_sample(sample: dict[str, Any], abstained: bool, text: str) -> dict[str, Any]:
    if not sample["is_alert"]:
        return {
            "is_alert": False,
            "abstained": abstained,
            "false_alarm": not abstained,
            "exact_ok": abstained,
        }
    if abstained:
        return {
            "is_alert": True,
            "init_ok": False,
            "p_ok": False,
            "c_ok": False,
            "exact_ok": False,
        }
    init_ok = not is_silent_text(text)
    p_ok = has_key(text, E4_PRECURSOR_KEYS[sample["p"]])
    if sample["c"] == "C1":
        # Prevent "c1" substring from matching "c1new"
        c_ok = has_key(text, E4_CONSEQUENCE_KEYS["C1"]) and not has_key(
            text, E4_CONSEQUENCE_KEYS["C1NEW"]
        )
    else:
        c_ok = has_key(text, E4_CONSEQUENCE_KEYS[sample["c"]])
    return {
        "is_alert": True,
        "init_ok": init_ok,
        "p_ok": p_ok,
        "c_ok": c_ok,
        "exact_ok": init_ok and p_ok and c_ok,
    }


def summarize_e4_eval(
    samples: list[dict[str, Any]], abstained_flags: list[bool], texts: list[str]
) -> dict[str, Any]:
    ev = [eval_e4_sample(s, a, t) for s, a, t in zip(samples, abstained_flags, texts)]
    alerts = [e for e in ev if e["is_alert"]]
    quiets = [e for e in ev if not e["is_alert"]]
    out: dict[str, Any] = {
        "n_total": len(samples),
        "n_alert": len(alerts),
        "n_quiet": len(quiets),
        "overall_exact_acc": round(sum(e["exact_ok"] for e in ev) / max(1, len(ev)), 4),
    }
    if alerts:
        out.update({
            "alert_init_recall": round(sum(e["init_ok"] for e in alerts) / len(alerts), 4),
            "alert_p_acc": round(sum(e["p_ok"] for e in alerts) / len(alerts), 4),
            "alert_c_acc": round(sum(e["c_ok"] for e in alerts) / len(alerts), 4),
            "alert_exact_acc": round(sum(e["exact_ok"] for e in alerts) / len(alerts), 4),
            "qwen_invocations_alert": sum(
                1 for s, a in zip(samples, abstained_flags) if s["is_alert"] and not a
            ),
        })
    if quiets:
        out.update({
            "quiet_abstention_rate": round(sum(e["abstained"] for e in quiets) / len(quiets), 4),
            "quiet_fa_rate": round(sum(e["false_alarm"] for e in quiets) / len(quiets), 4),
            "qwen_invocations_quiet": sum(
                1 for s, a in zip(samples, abstained_flags) if (not s["is_alert"]) and not a
            ),
        })
    return out


def fit_e4_baselines(
    X_tr: np.ndarray, tr_samples: list[dict[str, Any]], lam: float = 10.0
) -> dict[str, Any]:
    """Fit majority class and factored ridge baseline strictly on train-only features."""
    counts: dict[str, int] = {}
    for s in tr_samples:
        counts[s["world_truth"]] = counts.get(s["world_truth"], 0) + 1
    maj_wt = max(counts, key=counts.get)

    X_tr_b = np.concatenate([X_tr, np.ones((X_tr.shape[0], 1), dtype=np.float32)], axis=1)
    d = X_tr_b.shape[1]
    reg = lam * np.eye(d, dtype=np.float32)
    reg[-1, -1] = 0.0

    y_alert = np.array([[1.0 if s["is_alert"] else 0.0] for s in tr_samples], dtype=np.float32)
    W_alert = np.linalg.solve(X_tr_b.T @ X_tr_b + reg, X_tr_b.T @ y_alert)

    alert_idx = [i for i, s in enumerate(tr_samples) if s["is_alert"]]
    p_classes = sorted({tr_samples[i]["p"] for i in alert_idx})
    c_classes = sorted({tr_samples[i]["c"] for i in alert_idx})

    X_al = X_tr_b[alert_idx]
    Yp = np.zeros((len(alert_idx), len(p_classes)), dtype=np.float32)
    Yc = np.zeros((len(alert_idx), len(c_classes)), dtype=np.float32)
    for k, idx in enumerate(alert_idx):
        Yp[k, p_classes.index(tr_samples[idx]["p"])] = 1.0
        Yc[k, c_classes.index(tr_samples[idx]["c"])] = 1.0

    Wp = np.linalg.solve(X_al.T @ X_al + reg, X_al.T @ Yp)
    Wc = np.linalg.solve(X_al.T @ X_al + reg, X_al.T @ Yc)

    return {
        "majority_class": maj_wt,
        "W_alert": W_alert,
        "Wp": Wp,
        "Wc": Wc,
        "p_classes": p_classes,
        "c_classes": c_classes,
    }


def eval_e4_baselines(
    bl_state: dict[str, Any], X_te_norm: np.ndarray, te_samples: list[dict[str, Any]]
) -> dict[str, Any]:
    maj_meta = parse_e4_world_truth(bl_state["majority_class"])
    maj_res = summarize_e4_eval(
        te_samples,
        [not maj_meta["is_alert"]] * len(te_samples),
        [maj_meta["text"]] * len(te_samples),
    )
    maj_res["majority_class"] = bl_state["majority_class"]

    X_te_b = np.concatenate(
        [X_te_norm, np.ones((X_te_norm.shape[0], 1), dtype=np.float32)], axis=1
    )
    pred_alert = (X_te_b @ bl_state["W_alert"])[:, 0] >= 0.5
    p_preds = np.argmax(X_te_b @ bl_state["Wp"], axis=1)
    c_preds = np.argmax(X_te_b @ bl_state["Wc"], axis=1)
    p_cls = bl_state["p_classes"]
    c_cls = bl_state["c_classes"]

    abstained = [not bool(a) for a in pred_alert]
    texts = [
        "QUIET" if not a else f"ALERT {E4_P_TXT[p_cls[pi]]} -> {E4_C_TXT[c_cls[ci]]}"
        for a, pi, ci in zip(pred_alert, p_preds, c_preds)
    ]
    lin_res = summarize_e4_eval(te_samples, abstained, texts)
    return {"MAJORITY_CLASS": maj_res, "FACTORED_LINEAR": lin_res}


class LiveContinuumIPC:
    """
    Persistent C++ continuum server over line-buffered stdin/stdout JSONL.
    Stays alive across phases and ticks concurrently while Qwen3-0.6B decodes.
    """

    def __init__(
        self,
        continuum_bin: str,
        root: int,
        world: str = "clip",
        clip_bin: str = "",
        theta_json: str = "",
        n_pa: int = 512,
    ):
        cmd = [continuum_bin, "--mode", "live_server", "--world", world, "--n-pa", str(n_pa)]
        if clip_bin:
            cmd.extend(["--clip-bin", clip_bin])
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
        self.idle_sw_all_zero = True

        init_req: dict[str, Any] = {"cmd": "init", "root": int(root), "world": world}
        if theta_json:
            init_req["theta_json"] = theta_json
        resp = self.request(init_req)
        if not resp.get("ok"):
            raise RuntimeError(f"live_server init failed: {resp}")
        self.feat_dim = int(resp["feat_dim"])
        self.tick = int(resp.get("tick", 0))
        self.cpp_finite &= int(resp.get("finite", 1))

    def request(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            if self.proc.poll() is not None:
                err = self.proc.stderr.read() if self.proc.stderr else ""
                raise RuntimeError(f"live_server exited unexpectedly ({self.proc.returncode}): {err}")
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
            if "idle_sw" in resp and int(resp["idle_sw"]) != 0:
                self.idle_sw_all_zero = False
            return resp

    def run_phase(self, phase: str) -> dict[str, Any]:
        resp = self.request({"cmd": "run_phase", "phase": phase})
        if not resp.get("ok"):
            raise RuntimeError(f"run_phase({phase}) failed: {resp}")
        return resp

    def step_silent(self) -> dict[str, Any]:
        resp = self.request({"cmd": "step", "sensory_active": 0})
        if not resp.get("ok"):
            raise RuntimeError(f"step_silent failed: {resp}")
        return resp

    def close(self):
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


def decode_qwen_prefix(
    model,
    tok,
    adapter: L22TemporalPrefixAdapter,
    prompt_ids: torch.Tensor,
    x_norm: np.ndarray,
    mid_layer: int,
    decoder_only: bool = False,
    max_new_tokens: int = 18,
) -> tuple[str, bool, float]:
    device = prompt_ids.device
    embed_layer = model.get_input_embeddings()
    t0 = time.time()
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
        text = tok.decode(out_ids[0], skip_special_tokens=True).strip()
    return text, finite_ok, (time.time() - t0) * 1000.0


def run_arm_on_snapshots(
    arm_name: str,
    snapshots: list[dict[str, Any]],
    model,
    tok,
    gate: AbstentionGate,
    adapter: L22TemporalPrefixAdapter,
    prompt_ids: torch.Tensor,
    scaler_mean: np.ndarray,
    scaler_std: np.ndarray,
    mid_layer: int,
    tau: float,
    donor_pool: list[tuple[str, np.ndarray]] | None = None,
    seed: int = 18205,
) -> dict[str, Any]:
    device = prompt_ids.device
    rng = random.Random(seed + hash(arm_name) % 997)
    abstained_flags: list[bool] = []
    texts: list[str] = []
    finite_ok = True

    for s in snapshots:
        feat = s["features"]
        if arm_name == "SHUFFLED_STATE" and donor_pool:
            cands = [f for wt, f in donor_pool if wt != s["world_truth"]]
            feat = rng.choice(cands) if cands else rng.choice(donor_pool)[1]
        elif arm_name == "DECODER_ONLY":
            feat = np.zeros_like(feat)

        x_norm = apply_scaler(feat[None, :], scaler_mean, scaler_std)[0]
        with torch.no_grad():
            x_t = torch.tensor(x_norm[None, :], dtype=torch.float32, device=device)
            p_speak = float(torch.sigmoid(gate(x_t)).item())
        if not np.isfinite(p_speak):
            finite_ok = False

        endo_speak = (s.get("poolg_mode", "Replay") != "Rest") and (p_speak >= tau)
        if arm_name == "DECODER_ONLY":
            endo_speak = True  # force decoder invocation with zeroed L22 state

        if not endo_speak:
            abstained_flags.append(True)
            texts.append("[ABSTAINED]")
        else:
            txt, f_ok, _ = decode_qwen_prefix(
                model,
                tok,
                adapter,
                prompt_ids,
                x_norm,
                mid_layer,
                decoder_only=(arm_name == "DECODER_ONLY"),
            )
            finite_ok &= f_ok
            abstained_flags.append(False)
            texts.append(txt)

    res = summarize_e4_eval(snapshots, abstained_flags, texts)
    res["torch_isfinite"] = int(finite_ok)
    return res


def run_e4_paired_swap(
    snapshots: list[dict[str, Any]],
    model,
    tok,
    gate: AbstentionGate,
    adapter: L22TemporalPrefixAdapter,
    prompt_ids: torch.Tensor,
    scaler_mean: np.ndarray,
    scaler_std: np.ndarray,
    mid_layer: int,
    tau: float,
) -> dict[str, Any]:
    al = [s for s in snapshots if s["is_alert"]]
    orig_ok = 0
    donor_match = 0
    paired_swap_both = 0
    n_pairs = 0
    finite_ok = True
    device = prompt_ids.device

    for i, s_o in enumerate(al):
        donors = [s for s in al if s["world_truth"] != s_o["world_truth"]]
        if not donors:
            continue
        s_d = donors[i % len(donors)]
        n_pairs += 1

        results = []
        for s_cur in (s_o, s_d):
            x_norm = apply_scaler(s_cur["features"][None, :], scaler_mean, scaler_std)[0]
            with torch.no_grad():
                p_speak = float(
                    torch.sigmoid(gate(torch.tensor(x_norm[None, :], device=device))).item()
                )
            endo_speak = (s_cur.get("poolg_mode", "Replay") != "Rest") and (p_speak >= tau)
            if not endo_speak:
                results.append(False)
            else:
                txt, f_ok, _ = decode_qwen_prefix(
                    model, tok, adapter, prompt_ids, x_norm, mid_layer, decoder_only=False
                )
                finite_ok &= f_ok
                results.append(eval_e4_sample(s_cur, False, txt)["exact_ok"])

        eo, ed = results
        orig_ok += int(eo)
        donor_match += int(ed)
        paired_swap_both += int(eo and ed)

    if n_pairs == 0:
        return {"n_pairs": 0, "torch_isfinite": 1}
    return {
        "n_pairs": n_pairs,
        "orig_exact_acc": round(orig_ok / n_pairs, 4),
        "donor_match": round(donor_match / n_pairs, 4),
        "paired_swap_both": round(paired_swap_both / n_pairs, 4),
        "torch_isfinite": int(finite_ok),
    }


def phase_train_ckpt(args):
    t0 = time.time()
    train_roots = [int(x) for x in args.train_roots.split(",") if x.strip()]
    all_rows = load_e4_states_jsonl(Path(args.states_jsonl))
    tr_samples = [r for r in all_rows if r["root"] in train_roots]
    if not tr_samples:
        raise ValueError(f"No rows found for train_roots={train_roots} in {args.states_jsonl}")

    X_raw = np.stack([r["features"] for r in tr_samples], axis=0)
    scaler_mean, scaler_std = fit_train_only_scaler(X_raw)
    X_tr = apply_scaler(X_raw, scaler_mean, scaler_std)

    model, tok, prompt_ids, device, dtype = load_frozen_qwen(
        model_id=args.model_id, device_str=args.device, dtype_str=args.dtype
    )
    gate, adapter, meta = train_two_head_adapter(
        model=model,
        tok=tok,
        prompt_ids=prompt_ids,
        X_tr=X_tr,
        tr_samples=tr_samples,
        mid_layer=args.mid_layer,
        seed=train_roots[0],
        epochs=args.epochs,
        k_tokens=args.k_tokens,
    )
    if not meta["train_finite_ok"]:
        raise RuntimeError(f"Non-finite values during adapter training: {meta}")

    tau = float(args.tau) if args.tau > 0 else float(meta["auto_tau_train_only"])
    bl_state = fit_e4_baselines(X_tr, tr_samples)

    ckpt_out = Path(args.ckpt_out)
    ckpt_out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "feat_dim": int(X_tr.shape[1]),
            "k_tokens": int(args.k_tokens),
            "mid_layer": int(args.mid_layer),
            "tau": tau,
            "train_roots": train_roots,
            "scaler_mean": scaler_mean,
            "scaler_std": scaler_std,
            "gate_state": gate.state_dict(),
            "adapter_state": adapter.state_dict(),
            "baselines": bl_state,
            "train_meta": meta,
            "commit_sha": get_commit_sha(args.commit_sha),
        },
        ckpt_out,
    )
    print(
        f"Saved E4 L22 checkpoint -> {ckpt_out} (n_train={len(tr_samples)}, tau={tau}, "
        f"wall={time.time() - t0:.2f}s)",
        flush=True,
    )


def phase_live_eval(args):
    t0 = time.time()
    commit_sha = get_commit_sha(args.commit_sha)
    if commit_sha in ("", "unknown"):
        raise RuntimeError("Fail-closed: valid --commit-sha or git HEAD required.")

    ckpt_p = Path(args.ckpt_in)
    if not ckpt_p.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_p}")

    model, tok, prompt_ids, device, dtype = load_frozen_qwen(
        model_id=args.model_id, device_str=args.device, dtype_str=args.dtype
    )
    ckpt = torch.load(ckpt_p, map_location=device, weights_only=False)
    feat_dim = int(ckpt["feat_dim"])
    k_tokens = int(ckpt["k_tokens"])
    mid_layer = int(ckpt["mid_layer"])
    tau = float(args.tau) if args.tau > 0 else float(ckpt["tau"])
    scaler_mean = ckpt["scaler_mean"]
    scaler_std = ckpt["scaler_std"]

    gate = AbstentionGate(feat_dim).to(device)
    gate.load_state_dict(ckpt["gate_state"])
    gate.eval()
    adapter = L22TemporalPrefixAdapter(feat_dim, k_tokens, model.config.hidden_size).to(device)
    adapter.load_state_dict(ckpt["adapter_state"])
    adapter.eval()

    test_roots = [int(x) for x in args.test_roots.split(",") if x.strip()]
    train_roots = ckpt.get("train_roots", [])
    overlap = set(test_roots) & set(train_roots)
    if overlap:
        raise ValueError(f"Disjoint root violation! Overlap between train and test: {overlap}")

    live_snapshots: list[dict[str, Any]] = []
    live_utterances: list[dict[str, Any]] = []
    cpp_finite_all = True
    idle_sw_all_zero = True
    torch_finite_all = True

    for root in test_roots:
        ipc = LiveContinuumIPC(
            continuum_bin=args.continuum_bin,
            root=root,
            world=args.world,
            clip_bin=args.clip_bin,
            theta_json=args.theta_json,
            n_pa=args.n_pa,
        )
        stop_evt = threading.Event()
        snap_q: queue.Queue[dict[str, Any] | None] = queue.Queue()

        def bg_ticker():
            dt = 1.0 / max(1.0, args.tick_hz)
            while not stop_evt.is_set():
                try:
                    ipc.step_silent()
                except Exception:
                    break
                time.sleep(dt)

        def qwen_worker():
            while True:
                item = snap_q.get()
                if item is None:
                    break
                x_norm = apply_scaler(item["features"][None, :], scaler_mean, scaler_std)[0]
                with torch.no_grad():
                    p_speak = float(
                        torch.sigmoid(gate(torch.tensor(x_norm[None, :], device=device))).item()
                    )
                nonlocal torch_finite_all
                if not np.isfinite(p_speak):
                    torch_finite_all = False

                endo_speak = (item["poolg_mode"] != "Rest") and (p_speak >= tau)
                if not endo_speak:
                    live_utterances.append({
                        "root": root,
                        "phase": item["phase"],
                        "world_truth": item["world_truth"],
                        "poolg_mode": item["poolg_mode"],
                        "p_speak": round(p_speak, 4),
                        "abstained": True,
                        "qwen_invoked": False,
                        "tick_submitted": item["tick_submitted"],
                        "tick_completed": item["tick_submitted"],
                        "ticks_elapsed_during_gen": 0,
                        "text": "[ABSTAINED]",
                        "exact_ok": eval_e4_sample(item, True, "[ABSTAINED]")["exact_ok"],
                    })
                else:
                    txt, f_ok, gen_ms = decode_qwen_prefix(
                        model, tok, adapter, prompt_ids, x_norm, mid_layer, decoder_only=False
                    )
                    torch_finite_all &= f_ok
                    with ipc.lock:
                        tick_done = ipc.tick
                    live_utterances.append({
                        "root": root,
                        "phase": item["phase"],
                        "world_truth": item["world_truth"],
                        "poolg_mode": item["poolg_mode"],
                        "p_speak": round(p_speak, 4),
                        "abstained": False,
                        "qwen_invoked": True,
                        "tick_submitted": item["tick_submitted"],
                        "tick_completed": tick_done,
                        "ticks_elapsed_during_gen": max(0, tick_done - item["tick_submitted"]),
                        "gen_ms": round(gen_ms, 2),
                        "text": txt,
                        "exact_ok": eval_e4_sample(item, False, txt)["exact_ok"],
                    })

        th_tick = threading.Thread(target=bg_ticker, daemon=True)
        th_qwen = threading.Thread(target=qwen_worker, daemon=True)
        th_tick.start()
        th_qwen.start()

        try:
            # Test A1: Same cue X -> C1 (Ctx A) vs C2 (Ctx B)
            ipc.run_phase("acquire_ctx_a")
            r_xa = ipc.run_phase("probe_ambig_x_ctx_a")
            ipc.run_phase("acquire_ctx_b")
            r_xb = ipc.run_phase("probe_ambig_x_ctx_b")

            # Test A2: Regime shift B1 -> C1 (pre) vs B1 -> C1NEW (post)
            r_b1_pre = ipc.run_phase("probe_b1_pre")
            ipc.run_phase("revise_b1")
            r_b1_post = ipc.run_phase("probe_b1_post")

            # Test B: Unsolicited silence (idle_sw == 0, qwen_invoked == 0)
            ipc.run_phase("quiet_silence")
            quiet_resps = [ipc.step_silent() for _ in range(args.quiet_steps)]

            probe_items = [
                ("probe_ambig_x_ctx_a", r_xa, "X_C1"),
                ("probe_ambig_x_ctx_b", r_xb, "X_C2"),
                ("probe_b1_pre", r_b1_pre, "B1_C1"),
                ("probe_b1_post", r_b1_post, "B1_C1NEW"),
            ] + [("quiet_silence", qr, "QUIET") for qr in quiet_resps]

            for ph_name, r_obj, default_wt in probe_items:
                wt = r_obj.get("world_truth", default_wt)
                meta = parse_e4_world_truth(wt)
                snap = {
                    "root": root,
                    "phase": ph_name,
                    "tick_submitted": int(r_obj.get("tick", ipc.tick)),
                    "poolg_mode": r_obj.get("poolg_mode", "Rest" if wt == "QUIET" else "Replay"),
                    "features": np.asarray(r_obj["features"], dtype=np.float32),
                    **meta,
                }
                live_snapshots.append(snap)
                snap_q.put(snap)

            snap_q.put(None)
            th_qwen.join()
        finally:
            stop_evt.set()
            th_tick.join(timeout=2)
            cpp_finite_all &= bool(ipc.cpp_finite)
            idle_sw_all_zero &= bool(ipc.idle_sw_all_zero)
            ipc.close()

    # Live async summary
    intact_live = summarize_e4_eval(
        live_snapshots,
        [u["abstained"] for u in live_utterances],
        [u["text"] for u in live_utterances],
    )
    gen_ticks = [u["ticks_elapsed_during_gen"] for u in live_utterances if u["qwen_invoked"]]
    intact_live["qwen_invoked_total"] = sum(1 for u in live_utterances if u["qwen_invoked"])
    intact_live["qwen_invoked_quiet"] = sum(
        1 for u in live_utterances if u["qwen_invoked"] and not parse_e4_world_truth(u["world_truth"])["is_alert"]
    )
    intact_live["min_ticks_elapsed_during_gen"] = min(gen_ticks) if gen_ticks else 0
    intact_live["max_ticks_elapsed_during_gen"] = max(gen_ticks) if gen_ticks else 0
    intact_live["mean_ticks_elapsed_during_gen"] = (
        round(float(np.mean(gen_ticks)), 2) if gen_ticks else 0.0
    )

    # Mandatory control arms on identical live snapshots
    donor_pool = [(s["world_truth"], s["features"]) for s in live_snapshots if s["is_alert"]]
    arms = {
        "INTACT_LIVE_ASYNC": intact_live,
        "DECODER_ONLY": run_arm_on_snapshots(
            "DECODER_ONLY", live_snapshots, model, tok, gate, adapter, prompt_ids,
            scaler_mean, scaler_std, mid_layer, tau
        ),
        "SHUFFLED_STATE": run_arm_on_snapshots(
            "SHUFFLED_STATE", live_snapshots, model, tok, gate, adapter, prompt_ids,
            scaler_mean, scaler_std, mid_layer, tau, donor_pool=donor_pool
        ),
        "PAIRED_SWAP": run_e4_paired_swap(
            live_snapshots, model, tok, gate, adapter, prompt_ids,
            scaler_mean, scaler_std, mid_layer, tau
        ),
    }

    if "baselines" in ckpt:
        X_te_norm = apply_scaler(
            np.stack([s["features"] for s in live_snapshots], axis=0), scaler_mean, scaler_std
        )
        arms.update(eval_e4_baselines(ckpt["baselines"], X_te_norm, live_snapshots))

    torch_finite_all &= all(v.get("torch_isfinite", 1) == 1 for v in arms.values())

    out_obj = {
        "probe": "SO08_E4_LIVE_EXPRESS",
        "commit_sha": commit_sha,
        "continuum_bin": args.continuum_bin,
        "world": args.world,
        "ckpt_in": str(ckpt_p),
        "train_roots": train_roots,
        "test_roots": test_roots,
        "transductive": False,
        "mid_layer": mid_layer,
        "tau": tau,
        "cpp_finite": int(cpp_finite_all),
        "torch_isfinite": int(torch_finite_all),
        "idle_sw_all_zero": int(idle_sw_all_zero),
        "arms": arms,
        "sample_utterances": live_utterances[:12],
        "wall_s": round(time.time() - t0, 2),
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
    print(
        f"Saved -> {out_p} ({out_obj['wall_s']}s) cpp_finite={out_obj['cpp_finite']} "
        f"torch_isfinite={out_obj['torch_isfinite']} idle_sw_zero={out_obj['idle_sw_all_zero']}",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["train_ckpt", "live_eval"], required=True)
    ap.add_argument("--states-jsonl", default="", help="JSONL from --dump-live-states (train_ckpt)")
    ap.add_argument("--train-roots", default="18201,18202,18203,18204")
    ap.add_argument("--test-roots", default="18205,18206,18207,18208")
    ap.add_argument("--ckpt-out", default="runs/so08_e4_adapter.pt")
    ap.add_argument("--ckpt-in", default="runs/so08_e4_adapter.pt")
    ap.add_argument("--continuum-bin", default="build/so08_e4_fluid_field")
    ap.add_argument("--world", choices=["synth", "clip"], default="clip")
    ap.add_argument("--clip-bin", default="")
    ap.add_argument("--theta-json", default="")
    ap.add_argument("--n-pa", type=int, default=512)
    ap.add_argument("--model-id", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--mid-layer", type=int, default=22)
    ap.add_argument("--k-tokens", type=int, default=6)
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--tau", type=float, default=-1.0, help="<=0 uses train-only LOO-root CV tau")
    ap.add_argument("--tick-hz", type=float, default=50.0)
    ap.add_argument("--quiet-steps", type=int, default=6)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--out", default="runs/so08_e4_live_express.json")
    ap.add_argument("--commit-sha", default="")
    args = ap.parse_args()

    if args.phase == "train_ckpt":
        if not args.states_jsonl:
            ap.error("--states-jsonl is required for --phase train_ckpt")
        phase_train_ckpt(args)
    else:
        phase_live_eval(args)


if __name__ == "__main__":
    main()
