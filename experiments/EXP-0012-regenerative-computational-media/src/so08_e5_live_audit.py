#!/usr/bin/env python3
"""
EXP-0012 SO-08 Epoch 5: Accurate Live Asynchronous Linguistic Expression Audit.

Fixes every measurement flaw identified in PI #7505324054 §4 & §5:
  1. Exact Before/After Decode Tick Counter:
     - Background ticker thread tracks `bg_tick_success_count` and `bg_tick_errors`
       (FAIL-CLOSED: records any exception and never silently `break`s).
     - For EVERY probe: records `tick_at_snapshot`, `tick_before_gen` (immediately
       before `model.generate()`), `tick_after_gen` (immediately after
       `model.generate()`), `gen_wall_ms` (monotonic clock),
       `ticks_during_gen = tick_after_gen - tick_before_gen`, and
       `queue_delay_ticks = tick_before_gen - tick_at_snapshot`.
     - Processes each probe immediately when triggered (no pre-queuing of all
       scripted phases) so `queue_delay_ticks` is near zero and `ticks_during_gen`
       measures TRUE concurrent C++ ticks during `model.generate()`.
  2. Matched Cue-Only Training & Dual-Context Same-State Schedule:
     - Collects training states live via `live_server` (`--train-roots`) at
       cue-only probe states (matching live eval — NO target-exposure dump leakage).
     - Tests `X` in CtxA vs CtxB AFTER BOTH `CtxA->X->C1` and `CtxB->X->C2` have
       been acquired in the same persistent state.
     - Saves trained L22 adapter `.pt` checkpoint (`--ckpt-out`) and records
       `ckpt_sha256`, `clip_bin_sha256` (fail-closed if missing), `model_id`,
       `commit_sha`, `train_roots`, `test_roots`, `transductive: false`.
  3. Diagnostic Forced Readout vs State-Sensitive Gate (5 arms):
     - `FORCED_READOUT`: invokes L22 Qwen on all alert probe states (ignoring
       `poolg_mode == "Rest"` and `tau`).
     - `GATED_LIVE_ASYNC`: gates Qwen using ONLY trained state-sensitive
       `p_speak >= tau` (without `"Rest"` suppression).
     - `DECODER_ONLY` (zeroed state), `SHUFFLED_STATE` (permuted across test
       probes), `FACTORED_LINEAR` (ridge linear readout on exact train->test
       states).
     - Computes `same_cue_b1_pre_vs_post_flip_rate` and
       `same_cue_x_ctxA_vs_ctxB_flip_rate`, per-root results, and sample
       utterances.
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
from typing import Any

import numpy as np
import torch

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from so08_e4_live_express import (
    E4_CONSEQUENCE_KEYS,
    E4_C_TXT,
    E4_PRECURSOR_KEYS,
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

DEFAULT_CLIP_BIN = (
    "/Users/olostan/.cache/synaptic-continuum/SO07/multimodal_cache/vision_clip_zca.bin"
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


class LiveContinuumIPC:
    """Persistent C++ continuum server over line-buffered stdin/stdout JSONL."""

    def __init__(
        self,
        continuum_bin: str,
        root: int,
        world: str = "clip",
        clip_bin: str = "",
        theta_json: str = "",
        n_pa: int = 512,
    ):
        cmd = [
            continuum_bin,
            "--mode",
            "live_server",
            "--world",
            world,
            "--n-pa",
            str(n_pa),
        ]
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

    def get_tick(self) -> int:
        with self.lock:
            return self.tick

    def request(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            if self.proc.poll() is not None:
                err = self.proc.stderr.read() if self.proc.stderr else ""
                raise RuntimeError(
                    f"live_server exited unexpectedly ({self.proc.returncode}): {err}"
                )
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


def decode_qwen_prefix_timed(
    model,
    tok,
    adapter: L22TemporalPrefixAdapter,
    prompt_ids: torch.Tensor,
    x_norm: np.ndarray,
    mid_layer: int,
    decoder_only: bool = False,
    max_new_tokens: int = 16,
    ipc: LiveContinuumIPC | None = None,
) -> tuple[str, bool, float, int, int]:
    """
    Run frozen Qwen3-0.6B with L22 prefix injection, capturing exact
    tick_before_gen and tick_after_gen immediately around model.generate()
    plus monotonic gen_wall_ms.
    """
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
        tick_before_gen = ipc.get_tick() if ipc is not None else 0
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
            gen_wall_ms = (time.monotonic() - t0) * 1000.0
            tick_after_gen = ipc.get_tick() if ipc is not None else 0
            if h is not None:
                h.remove()
        text = tok.decode(out_ids[0], skip_special_tokens=True).strip()
    return text, finite_ok, gen_wall_ms, tick_before_gen, tick_after_gen


def collect_cue_only_train_states(
    train_roots: list[int],
    continuum_bin: str,
    world: str,
    clip_bin: str,
    theta_json: str,
    n_pa: int,
    train_reps: int,
    quiet_steps: int,
) -> tuple[list[dict[str, Any]], int, int]:
    """
    Collect training states live via `live_server` at cue-only probe states
    using the exact same dual-context same-state schedule as live eval.
    Zero target-exposure dump leakage.
    """
    samples: list[dict[str, Any]] = []
    cpp_finite_all = 1
    idle_sw_all_zero = 1

    for root in train_roots:
        ipc = LiveContinuumIPC(
            continuum_bin=continuum_bin,
            root=root,
            world=world,
            clip_bin=clip_bin,
            theta_json=theta_json,
            n_pa=n_pa,
        )
        try:
            for rep in range(train_reps):
                # Dual-context acquisition in the same persistent state BEFORE probing X
                ipc.run_phase("acquire_ctx_a")
                ipc.run_phase("acquire_ctx_b")

                r_xa = ipc.run_phase("probe_ambig_x_ctx_a")
                r_xb = ipc.run_phase("probe_ambig_x_ctx_b")
                r_b1_pre = ipc.run_phase("probe_b1_pre")
                ipc.run_phase("revise_b1")
                r_b1_post = ipc.run_phase("probe_b1_post")
                ipc.run_phase("quiet_silence")
                quiet_resps = [ipc.step_silent() for _ in range(quiet_steps)]

                probe_items = [
                    ("probe_ambig_x_ctx_a", r_xa, "X_C1"),
                    ("probe_ambig_x_ctx_b", r_xb, "X_C2"),
                    ("probe_b1_pre", r_b1_pre, "B1_C1"),
                    ("probe_b1_post", r_b1_post, "B1_C1NEW"),
                ] + [("quiet_silence", qr, "QUIET") for qr in quiet_resps]

                for ph_name, r_obj, default_wt in probe_items:
                    wt = r_obj.get("world_truth", default_wt)
                    meta = parse_e4_world_truth(wt)
                    samples.append(
                        {
                            "root": root,
                            "episode": f"{root}_rep{rep}",
                            "phase": ph_name,
                            "tick": int(r_obj.get("tick", ipc.tick)),
                            "poolg_mode": r_obj.get(
                                "poolg_mode", "Rest" if wt == "QUIET" else "Replay"
                            ),
                            "features": np.asarray(r_obj["features"], dtype=np.float32),
                            **meta,
                        }
                    )
        finally:
            cpp_finite_all &= int(ipc.cpp_finite)
            idle_sw_all_zero &= int(ipc.idle_sw_all_zero)
            ipc.close()

    return samples, cpp_finite_all, idle_sw_all_zero


def compute_flip_rates(
    snapshots: list[dict[str, Any]], abstained_flags: list[bool], texts: list[str]
) -> dict[str, Any]:
    by_root: dict[int, dict[str, str]] = {}
    for s, abst, txt in zip(snapshots, abstained_flags, texts):
        r = int(s["root"])
        ph = s["phase"]
        if ph in (
            "probe_ambig_x_ctx_a",
            "probe_ambig_x_ctx_b",
            "probe_b1_pre",
            "probe_b1_post",
        ):
            by_root.setdefault(r, {})[ph] = parse_pred_consequence(abst, txt)

    n_roots = max(1, len(by_root))
    b1_any_flips = 0
    b1_exact_flips = 0
    x_any_flips = 0
    x_exact_flips = 0

    for _, preds in by_root.items():
        b_pre = preds.get("probe_b1_pre", "ABSTAINED")
        b_post = preds.get("probe_b1_post", "ABSTAINED")
        if b_pre != "ABSTAINED" and b_post != "ABSTAINED" and b_pre != b_post:
            b1_any_flips += 1
        if b_pre == "C1" and b_post == "C1NEW":
            b1_exact_flips += 1

        x_a = preds.get("probe_ambig_x_ctx_a", "ABSTAINED")
        x_b = preds.get("probe_ambig_x_ctx_b", "ABSTAINED")
        if x_a != "ABSTAINED" and x_b != "ABSTAINED" and x_a != x_b:
            x_any_flips += 1
        if x_a == "C1" and x_b == "C2":
            x_exact_flips += 1

    return {
        "same_cue_b1_pre_vs_post_flip_rate": round(b1_any_flips / n_roots, 4),
        "same_cue_b1_exact_c1_to_c1new_rate": round(b1_exact_flips / n_roots, 4),
        "same_cue_x_ctxA_vs_ctxB_flip_rate": round(x_any_flips / n_roots, 4),
        "same_cue_x_exact_c1_vs_c2_rate": round(x_exact_flips / n_roots, 4),
    }


def make_derangement(n: int, rng: random.Random) -> list[int]:
    if n <= 1:
        return list(range(n))
    perm = list(range(n))
    for _ in range(32):
        rng.shuffle(perm)
        if all(perm[i] != i for i in range(n)):
            return perm
    return [perm[(i + 1) % n] for i in range(n)]


def run_offline_arm(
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
    cached_forced: dict[int, tuple[str, bool]] | None = None,
    seed: int = 18205,
) -> dict[str, Any]:
    device = prompt_ids.device
    rng = random.Random(seed + (17 if arm_name == "SHUFFLED_STATE" else 31))
    abstained_flags: list[bool] = []
    texts: list[str] = []
    finite_ok = True

    perm = make_derangement(len(snapshots), rng) if arm_name == "SHUFFLED_STATE" else None

    for idx, s in enumerate(snapshots):
        if arm_name == "DECODER_ONLY":
            feat = np.zeros_like(s["features"])
        elif arm_name == "SHUFFLED_STATE" and perm is not None:
            # Prefer a cross-truth donor if available in the test pool
            diff_idx = [
                j
                for j, cand in enumerate(snapshots)
                if j != idx and cand["world_truth"] != s["world_truth"]
            ]
            donor_j = rng.choice(diff_idx) if diff_idx else perm[idx]
            feat = snapshots[donor_j]["features"]
        else:
            feat = s["features"]

        x_norm = apply_scaler(feat[None, :], scaler_mean, scaler_std)[0]
        with torch.no_grad():
            p_speak = float(
                torch.sigmoid(gate(torch.tensor(x_norm[None, :], device=device))).item()
            )
        if not np.isfinite(p_speak):
            finite_ok = False

        if arm_name == "FORCED_READOUT":
            # Invoke L22 Qwen on ALL alert probe states (ignoring poolg_mode == "Rest" and tau)
            endo_speak = True if s["is_alert"] else (p_speak >= tau)
        elif arm_name == "DECODER_ONLY":
            endo_speak = True
        else:
            # SHUFFLED_STATE: state-sensitive gate only (no "Rest" suppression)
            endo_speak = p_speak >= tau

        if not endo_speak:
            abstained_flags.append(True)
            texts.append("[ABSTAINED]")
        else:
            if arm_name == "FORCED_READOUT" and cached_forced is not None and idx in cached_forced:
                txt, f_ok = cached_forced[idx]
            else:
                txt, f_ok, _, _, _ = decode_qwen_prefix_timed(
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
    res.update(compute_flip_rates(snapshots, abstained_flags, texts))
    res["torch_isfinite"] = int(finite_ok)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-roots", default="18201,18202")
    ap.add_argument("--test-roots", default="18203,18204")
    ap.add_argument(
        "--continuum-bin",
        default="experiments/EXP-0012-regenerative-computational-media/build/so08_e4_fluid_field",
    )
    ap.add_argument("--world", choices=["clip", "synth"], default="clip")
    ap.add_argument("--clip-bin", default=DEFAULT_CLIP_BIN)
    ap.add_argument(
        "--theta-json",
        default="experiments/EXP-0012-regenerative-computational-media/configs/so08_e4_frozen_genomes/fluid_cmaes_clip_theta.json",
    )
    ap.add_argument("--n-pa", type=int, default=512)
    ap.add_argument("--model-id", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--mid-layer", type=int, default=22)
    ap.add_argument("--k-tokens", type=int, default=6)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--train-reps", type=int, default=3)
    ap.add_argument("--tau", type=float, default=-1.0)
    ap.add_argument("--tick-hz", type=float, default=50.0)
    ap.add_argument("--quiet-steps", type=int, default=4)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="auto")
    ap.add_argument(
        "--ckpt-out",
        default="experiments/EXP-0012-regenerative-computational-media/runs/so08_e5_adapter.pt",
    )
    ap.add_argument(
        "--out",
        default="experiments/EXP-0012-regenerative-computational-media/runs/so08_e5_live_audit.json",
    )
    ap.add_argument("--commit-sha", default="")
    args = ap.parse_args()

    t0 = time.monotonic()
    commit_sha = get_commit_sha(args.commit_sha)
    if commit_sha in ("", "unknown"):
        raise RuntimeError("Fail-closed: valid --commit-sha or git HEAD required.")

    clip_path = Path(args.clip_bin)
    if not clip_path.is_file() or clip_path.stat().st_size == 0:
        raise FileNotFoundError(f"Fail-closed: missing or empty clip_bin at {clip_path}")
    clip_bin_sha256 = sha256_file(clip_path)

    cont_path = Path(args.continuum_bin)
    if not cont_path.is_file():
        raise FileNotFoundError(f"Fail-closed: continuum_bin not found at {cont_path}")
    if args.theta_json and not Path(args.theta_json).is_file():
        raise FileNotFoundError(f"Fail-closed: theta_json not found at {args.theta_json}")

    train_roots = [int(x) for x in args.train_roots.split(",") if x.strip()]
    test_roots = [int(x) for x in args.test_roots.split(",") if x.strip()]
    overlap = set(train_roots) & set(test_roots)
    if overlap:
        raise ValueError(f"Disjoint root violation! Overlap: {sorted(overlap)}")

    # 1. Collect matched cue-only training states live via live_server
    tr_samples, tr_cpp_finite, tr_idle_zero = collect_cue_only_train_states(
        train_roots=train_roots,
        continuum_bin=str(cont_path),
        world=args.world,
        clip_bin=str(clip_path),
        theta_json=args.theta_json,
        n_pa=args.n_pa,
        train_reps=args.train_reps,
        quiet_steps=args.quiet_steps,
    )
    if not tr_samples:
        raise RuntimeError("No training samples collected from live_server.")

    X_raw = np.stack([r["features"] for r in tr_samples], axis=0)
    scaler_mean, scaler_std = fit_train_only_scaler(X_raw)
    X_tr = apply_scaler(X_raw, scaler_mean, scaler_std)

    # 2. Train L22 adapter + state-sensitive AbstentionGate and save .pt checkpoint
    model, tok, prompt_ids, device, _ = load_frozen_qwen(
        model_id=args.model_id, device_str=args.device, dtype_str=args.dtype
    )
    gate, adapter, train_meta = train_two_head_adapter(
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
    if not train_meta["train_finite_ok"]:
        raise RuntimeError(f"Non-finite values during adapter training: {train_meta}")

    tau = float(args.tau) if args.tau > 0 else float(train_meta["auto_tau_train_only"])
    mid_layer = int(args.mid_layer)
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
            "train_meta": train_meta,
            "commit_sha": commit_sha,
            "clip_bin_sha256": clip_bin_sha256,
            "model_id": args.model_id,
            "transductive": False,
        },
        ckpt_out,
    )
    ckpt_sha256 = sha256_file(ckpt_out)

    # 3. Live Asynchronous Evaluation on disjoint test_roots
    live_snapshots: list[dict[str, Any]] = []
    live_utterances: list[dict[str, Any]] = []
    cached_forced: dict[int, tuple[str, bool]] = {}
    per_root_results: dict[str, Any] = {}

    cpp_finite_all = bool(tr_cpp_finite)
    idle_sw_all_zero = bool(tr_idle_zero)
    torch_finite_all = True
    total_bg_tick_success = 0
    all_bg_tick_errors: list[str] = []

    for root in test_roots:
        ipc = LiveContinuumIPC(
            continuum_bin=str(cont_path),
            root=root,
            world=args.world,
            clip_bin=str(clip_path),
            theta_json=args.theta_json,
            n_pa=args.n_pa,
        )
        stop_evt = threading.Event()
        bg_tick_success_count = 0
        bg_tick_errors: list[str] = []

        def bg_ticker():
            nonlocal bg_tick_success_count
            dt = 1.0 / max(1.0, args.tick_hz)
            while not stop_evt.is_set():
                try:
                    ipc.step_silent()
                    bg_tick_success_count += 1
                except Exception as exc:
                    if not stop_evt.is_set():
                        bg_tick_errors.append(f"root={root}: {type(exc).__name__}: {exc}")
                    break
                time.sleep(dt)

        th_tick = threading.Thread(target=bg_ticker, daemon=True)
        th_tick.start()

        root_snaps: list[dict[str, Any]] = []
        root_utts: list[dict[str, Any]] = []

        def process_probe_immediately(ph_name: str, r_obj: dict[str, Any], default_wt: str):
            nonlocal torch_finite_all
            wt = r_obj.get("world_truth", default_wt)
            meta = parse_e4_world_truth(wt)
            tick_at_snapshot = int(r_obj.get("tick", ipc.tick))
            feat = np.asarray(r_obj["features"], dtype=np.float32)
            snap = {
                "root": root,
                "phase": ph_name,
                "tick_at_snapshot": tick_at_snapshot,
                "poolg_mode": r_obj.get("poolg_mode", "Rest" if wt == "QUIET" else "Replay"),
                "features": feat,
                **meta,
            }
            snap_idx = len(live_snapshots)
            live_snapshots.append(snap)
            root_snaps.append(snap)

            x_norm = apply_scaler(feat[None, :], scaler_mean, scaler_std)[0]
            with torch.no_grad():
                p_speak = float(
                    torch.sigmoid(gate(torch.tensor(x_norm[None, :], device=device))).item()
                )
            if not np.isfinite(p_speak):
                torch_finite_all = False

            # GATED_LIVE_ASYNC: gate using ONLY trained state-sensitive p_speak >= tau
            # (NO broken "Rest" suppression!)
            endo_speak = p_speak >= tau
            if not endo_speak:
                tick_now = ipc.get_tick()
                utt = {
                    "root": root,
                    "phase": ph_name,
                    "world_truth": meta["world_truth"],
                    "poolg_mode": snap["poolg_mode"],
                    "p_speak": round(p_speak, 4),
                    "abstained": True,
                    "qwen_invoked": False,
                    "tick_at_snapshot": tick_at_snapshot,
                    "tick_before_gen": tick_now,
                    "tick_after_gen": tick_now,
                    "queue_delay_ticks": max(0, tick_now - tick_at_snapshot),
                    "ticks_during_gen": 0,
                    "gen_wall_ms": 0.0,
                    "text": "[ABSTAINED]",
                    "exact_ok": eval_e4_sample(snap, True, "[ABSTAINED]")["exact_ok"],
                }
            else:
                txt, f_ok, gen_wall_ms, t_before, t_after = decode_qwen_prefix_timed(
                    model,
                    tok,
                    adapter,
                    prompt_ids,
                    x_norm,
                    mid_layer,
                    decoder_only=False,
                    ipc=ipc,
                )
                torch_finite_all &= f_ok
                cached_forced[snap_idx] = (txt, f_ok)
                utt = {
                    "root": root,
                    "phase": ph_name,
                    "world_truth": meta["world_truth"],
                    "poolg_mode": snap["poolg_mode"],
                    "p_speak": round(p_speak, 4),
                    "abstained": False,
                    "qwen_invoked": True,
                    "tick_at_snapshot": tick_at_snapshot,
                    "tick_before_gen": t_before,
                    "tick_after_gen": t_after,
                    "queue_delay_ticks": max(0, t_before - tick_at_snapshot),
                    "ticks_during_gen": max(0, t_after - t_before),
                    "gen_wall_ms": round(gen_wall_ms, 2),
                    "text": txt,
                    "exact_ok": eval_e4_sample(snap, False, txt)["exact_ok"],
                }
            live_utterances.append(utt)
            root_utts.append(utt)

        try:
            # Dual-context acquisition in the SAME persistent state BEFORE probing X
            ipc.run_phase("acquire_ctx_a")
            ipc.run_phase("acquire_ctx_b")

            r_xa = ipc.run_phase("probe_ambig_x_ctx_a")
            process_probe_immediately("probe_ambig_x_ctx_a", r_xa, "X_C1")

            r_xb = ipc.run_phase("probe_ambig_x_ctx_b")
            process_probe_immediately("probe_ambig_x_ctx_b", r_xb, "X_C2")

            r_b1_pre = ipc.run_phase("probe_b1_pre")
            process_probe_immediately("probe_b1_pre", r_b1_pre, "B1_C1")

            ipc.run_phase("revise_b1")
            r_b1_post = ipc.run_phase("probe_b1_post")
            process_probe_immediately("probe_b1_post", r_b1_post, "B1_C1NEW")

            ipc.run_phase("quiet_silence")
            for _ in range(args.quiet_steps):
                qr = ipc.step_silent()
                process_probe_immediately("quiet_silence", qr, "QUIET")
        finally:
            stop_evt.set()
            th_tick.join(timeout=2)
            cpp_finite_all &= bool(ipc.cpp_finite)
            idle_sw_all_zero &= bool(ipc.idle_sw_all_zero)
            ipc.close()

        total_bg_tick_success += bg_tick_success_count
        all_bg_tick_errors.extend(bg_tick_errors)
        if bg_tick_errors:
            raise RuntimeError(f"Fail-closed: background ticker errors: {bg_tick_errors}")

        root_gated = summarize_e4_eval(
            root_snaps,
            [u["abstained"] for u in root_utts],
            [u["text"] for u in root_utts],
        )
        root_gated.update(
            compute_flip_rates(
                root_snaps,
                [u["abstained"] for u in root_utts],
                [u["text"] for u in root_utts],
            )
        )
        root_gen_ticks = [u["ticks_during_gen"] for u in root_utts if u["qwen_invoked"]]
        root_q_delays = [u["queue_delay_ticks"] for u in root_utts if u["qwen_invoked"]]
        root_gated["mean_ticks_during_gen"] = (
            round(float(np.mean(root_gen_ticks)), 2) if root_gen_ticks else 0.0
        )
        root_gated["mean_queue_delay_ticks"] = (
            round(float(np.mean(root_q_delays)), 2) if root_q_delays else 0.0
        )
        root_gated["bg_tick_success_count"] = bg_tick_success_count
        root_gated["bg_tick_errors"] = len(bg_tick_errors)
        per_root_results[str(root)] = root_gated

    # Summarize GATED_LIVE_ASYNC
    gated_live = summarize_e4_eval(
        live_snapshots,
        [u["abstained"] for u in live_utterances],
        [u["text"] for u in live_utterances],
    )
    gated_live.update(
        compute_flip_rates(
            live_snapshots,
            [u["abstained"] for u in live_utterances],
            [u["text"] for u in live_utterances],
        )
    )
    gen_ticks = [u["ticks_during_gen"] for u in live_utterances if u["qwen_invoked"]]
    q_delays = [u["queue_delay_ticks"] for u in live_utterances if u["qwen_invoked"]]
    gen_walls = [u["gen_wall_ms"] for u in live_utterances if u["qwen_invoked"]]
    gated_live["qwen_invoked_total"] = sum(1 for u in live_utterances if u["qwen_invoked"])
    gated_live["qwen_invoked_quiet"] = sum(
        1
        for u in live_utterances
        if u["qwen_invoked"] and not parse_e4_world_truth(u["world_truth"])["is_alert"]
    )
    gated_live["min_ticks_during_gen"] = min(gen_ticks) if gen_ticks else 0
    gated_live["max_ticks_during_gen"] = max(gen_ticks) if gen_ticks else 0
    gated_live["mean_ticks_during_gen"] = (
        round(float(np.mean(gen_ticks)), 2) if gen_ticks else 0.0
    )
    gated_live["min_queue_delay_ticks"] = min(q_delays) if q_delays else 0
    gated_live["max_queue_delay_ticks"] = max(q_delays) if q_delays else 0
    gated_live["mean_queue_delay_ticks"] = (
        round(float(np.mean(q_delays)), 2) if q_delays else 0.0
    )
    gated_live["mean_gen_wall_ms"] = (
        round(float(np.mean(gen_walls)), 2) if gen_walls else 0.0
    )
    gated_live["bg_tick_success_count"] = total_bg_tick_success
    gated_live["bg_tick_errors"] = len(all_bg_tick_errors)
    gated_live["torch_isfinite"] = int(torch_finite_all)

    # 4. Run remaining 4 arms on identical live snapshots
    forced_readout = run_offline_arm(
        "FORCED_READOUT",
        live_snapshots,
        model,
        tok,
        gate,
        adapter,
        prompt_ids,
        scaler_mean,
        scaler_std,
        mid_layer,
        tau,
        cached_forced=cached_forced,
    )
    decoder_only = run_offline_arm(
        "DECODER_ONLY",
        live_snapshots,
        model,
        tok,
        gate,
        adapter,
        prompt_ids,
        scaler_mean,
        scaler_std,
        mid_layer,
        tau,
    )
    shuffled_state = run_offline_arm(
        "SHUFFLED_STATE",
        live_snapshots,
        model,
        tok,
        gate,
        adapter,
        prompt_ids,
        scaler_mean,
        scaler_std,
        mid_layer,
        tau,
    )
    X_te_norm = apply_scaler(
        np.stack([s["features"] for s in live_snapshots], axis=0), scaler_mean, scaler_std
    )
    bl_eval = eval_e4_baselines(bl_state, X_te_norm, live_snapshots)
    factored_linear = bl_eval["FACTORED_LINEAR"]

    arms = {
        "FORCED_READOUT": forced_readout,
        "GATED_LIVE_ASYNC": gated_live,
        "DECODER_ONLY": decoder_only,
        "SHUFFLED_STATE": shuffled_state,
        "FACTORED_LINEAR": factored_linear,
    }
    torch_finite_all &= all(v.get("torch_isfinite", 1) == 1 for v in arms.values())

    out_obj = {
        "probe": "SO08_E5_LIVE_AUDIT",
        "commit_sha": commit_sha,
        "model_id": args.model_id,
        "continuum_bin": str(cont_path),
        "theta_json": args.theta_json,
        "world": args.world,
        "clip_bin_sha256": clip_bin_sha256,
        "ckpt_out": str(ckpt_out),
        "ckpt_sha256": ckpt_sha256,
        "train_roots": train_roots,
        "test_roots": test_roots,
        "transductive": False,
        "mid_layer": mid_layer,
        "tau": tau,
        "n_train_samples": len(tr_samples),
        "n_test_snapshots": len(live_snapshots),
        "cpp_finite": int(cpp_finite_all),
        "torch_isfinite": int(torch_finite_all),
        "idle_sw_all_zero": int(idle_sw_all_zero),
        "bg_tick_success_count": total_bg_tick_success,
        "bg_tick_errors": len(all_bg_tick_errors),
        "bg_tick_error_details": all_bg_tick_errors,
        "arms": arms,
        "per_root": per_root_results,
        "sample_utterances": live_utterances[:16],
        "wall_s": round(time.monotonic() - t0, 2),
    }

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
    print(
        f"Saved E5 live audit -> {out_p} ({out_obj['wall_s']}s) "
        f"mean_ticks_during_gen={gated_live['mean_ticks_during_gen']} "
        f"mean_queue_delay={gated_live['mean_queue_delay_ticks']} "
        f"bg_tick_errors={out_obj['bg_tick_errors']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
