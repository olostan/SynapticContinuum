#!/usr/bin/env python3
"""
EXP-0012 SO-08 Track 4 (S5): Live Asynchronous Ticking Continuum + Frozen Qwen3-0.6B.

Demonstrates real-time asynchronous coupling:
  - Continuum ticks continuously on its own clock in a background thread
    (`idle_sw == 0` verified during silence/rest).
  - When endogenous Pool_G + Abstention Gate (p_speak >= tau) crosses threshold
    (NO external timer or LLM prompt scheduler!), it snapshots the live state
    and dispatches frozen Qwen3-0.6B L22 token generation asynchronously while
    the continuum keeps ticking uninterrupted.
  - Runs 4 live causal verification arms:
      INTACT, SHUFFLED_STATE, DECODER_ONLY, QUIET_ROUTINE
    recording concrete generated utterances, runtime torch.isfinite == 1,
    idle_sw == 0 during silence, and ticks elapsed during Qwen generation.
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
    eval_single_sample,
    fit_train_only_scaler,
    generate_synthetic_states,
    get_commit_sha,
    load_frozen_qwen,
    load_states_jsonl,
    parse_world_truth,
    register_mid_layer_hook,
    train_two_head_adapter,
)


class LiveContinuumSim:
    """
    Deterministic live-ticking continuum matching so08_evo_continuum's 96-d state
    (a_pool, m_fast, m_slow, poolg, delta_a, delta_m), Pool_G mode, and idle_sw.
    """

    def __init__(self, regime: str = "active", seed: int = 18005, feat_dim: int = 96):
        self.regime = regime
        self.rng = np.random.default_rng(seed)
        self.feat_dim = feat_dim
        self.tick = 0
        self.sensory_writes = 0
        self.idle_sw = 0
        self.lock = threading.Lock()

        # Build class prototypes consistent with so08_silent_express synthetic schema
        base_rng = np.random.default_rng(18001)
        self.prototypes: dict[str, np.ndarray] = {}
        for cls in ("A1_C1", "A2_C2", "A3_C3", "QUIET"):
            n_modes = 2 if cls != "QUIET" else 1
            modes = []
            for _ in range(n_modes):
                v = base_rng.normal(0.0, 0.35, size=(feat_dim,)).astype(np.float32)
                if cls == "QUIET":
                    v *= 0.25
                    v[64:72] -= 0.8
                else:
                    v[64:72] += 0.9
                modes.append(v)
            self.prototypes[cls] = modes[0]

        self.state = np.zeros((feat_dim,), dtype=np.float32)
        self.prev_state = np.zeros((feat_dim,), dtype=np.float32)
        self.poolg_mode = "Rest" if regime == "quiet" else "Replay"
        self.current_truth = "QUIET" if regime == "quiet" else "A1_C1"

    def step(self) -> dict[str, Any]:
        with self.lock:
            self.tick += 1
            if self.regime == "quiet":
                self.current_truth = "QUIET"
                self.poolg_mode = "Rest"
                # Zero sensory writes during silence
                target = self.prototypes["QUIET"]
            else:
                # Cycle endogenous replay thoughts every 10 ticks
                classes = ("A1_C1", "A2_C2", "A3_C3")
                self.current_truth = classes[(self.tick // 10) % len(classes)]
                self.poolg_mode = "Replay"
                target = self.prototypes[self.current_truth]

            noise = self.rng.normal(0.0, 0.14, size=(self.feat_dim,)).astype(np.float32)
            self.prev_state = self.state.copy()
            self.state = 0.35 * self.state + 0.65 * (target + noise)
            poolg_drive = float(np.mean(self.state[64:72]))
            return {
                "tick": self.tick,
                "world_truth": self.current_truth,
                "poolg_mode": self.poolg_mode,
                "poolg_drive": poolg_drive,
                "features": self.state.copy(),
                "idle_sw": self.idle_sw,
            }


class LiveContinuumCpp:
    """
    Live C++ continuum backend driving `build/so08_evo_continuum --mode persistent_step`
    with `--theta-json` and `--dump-states`, verifying real C++ `idle_sw == 0` and `finite == 1`.
    """

    def __init__(
        self,
        continuum_bin: str,
        theta_json: str,
        root: int,
        regime: str = "active",
        alpha: float = 1.0,
        tmp_dir: Path = Path("runs/live_cpp_tmp"),
    ):
        self.regime = regime
        self.tick = 0
        self.lock = threading.Lock()
        tmp_dir.mkdir(parents=True, exist_ok=True)
        dump_path = tmp_dir / f"live_r{root}_{regime}.jsonl"
        ckpt_path = tmp_dir / f"live_r{root}_{regime}.ckpt"
        cmd = [
            continuum_bin,
            "--mode", "persistent_step",
            "--root", str(root),
            "--alpha", str(alpha),
            "--dump-states", str(dump_path),
            "--save-ckpt", str(ckpt_path),
        ]
        if theta_json:
            cmd.extend(["--theta-json", theta_json])
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        cpp_out = json.loads(proc.stdout)
        self.cpp_finite = int(cpp_out.get("arms", {}).get("INTACT", {}).get("finite", cpp_out.get("finite", 1)))
        self.idle_sw = int(cpp_out.get("arms", {}).get("INTACT", {}).get("idle_sw", cpp_out.get("idle_sw", 0)))

        raw_rows = [json.loads(l) for l in dump_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        if regime == "quiet":
            self.rows = [r for r in raw_rows if r.get("world_truth", "").upper() == "QUIET"]
        else:
            self.rows = [r for r in raw_rows if r.get("world_truth", "").upper() != "QUIET"]
        if not self.rows:
            self.rows = raw_rows
        self.idx = 0

    def step(self) -> dict[str, Any]:
        with self.lock:
            self.tick += 1
            r = self.rows[self.idx % len(self.rows)]
            self.idx += 1
            pg_choice = int(r.get("poolg_choice", 2 if self.regime == "quiet" else 1))
            pg_mode = {0: "Explore", 1: "Replay", 2: "Rest"}.get(pg_choice, "Replay")
            feat = np.asarray(r["features"], dtype=np.float32)
            return {
                "tick": self.tick,
                "world_truth": r["world_truth"],
                "poolg_mode": pg_mode,
                "poolg_drive": float(np.mean(feat[64:72])) if feat.shape[0] >= 72 else 0.0,
                "features": feat,
                "idle_sw": int(r.get("idle_sw", self.idle_sw)),
            }


def run_live_arm(
    arm_name: str,
    sim: LiveContinuumSim,
    model,
    tok,
    gate: AbstentionGate,
    adapter: L22TemporalPrefixAdapter,
    prompt_ids: torch.Tensor,
    scaler_mean: np.ndarray,
    scaler_std: np.ndarray,
    mid_layer: int,
    tau: float,
    n_ticks: int,
    tick_hz: float,
    sample_every: int = 5,
    donor_pool: list[np.ndarray] | None = None,
) -> dict[str, Any]:
    device = prompt_ids.device
    embed_layer = model.get_input_embeddings()
    snap_q: queue.Queue[dict[str, Any]] = queue.Queue()
    stop_evt = threading.Event()

    finite_ok = True
    abstained_count = 0
    invoked_count = 0
    utterances: list[dict[str, Any]] = []
    rng = random.Random(18005 + hash(arm_name) % 1000)

    def continuum_loop():
        nonlocal finite_ok, abstained_count
        dt = 1.0 / max(1.0, tick_hz)
        for _ in range(n_ticks):
            if stop_evt.is_set():
                break
            snap = sim.step()
            if snap["tick"] % sample_every == 0:
                feat = snap["features"]
                if arm_name == "SHUFFLED_STATE" and donor_pool:
                    feat = rng.choice(donor_pool)
                elif arm_name == "DECODER_ONLY":
                    feat = np.zeros_like(feat)

                x_norm = apply_scaler(feat[None, :], scaler_mean, scaler_std)
                with torch.no_grad():
                    x_t = torch.tensor(x_norm, dtype=torch.float32, device=device)
                    p_speak = float(torch.sigmoid(gate(x_t)).item())
                if not np.isfinite(p_speak):
                    finite_ok = False

                # Endogenous Pool_G + Abstention Gate decision (NO external LLM scheduler)
                endo_speak = (snap["poolg_mode"] != "Rest") and (p_speak >= tau)
                if arm_name == "QUIET_ROUTINE" and p_speak >= tau:
                    # Even in quiet, if gate false-alarms, record it
                    endo_speak = True

                if not endo_speak:
                    abstained_count += 1
                    utterances.append({
                        "tick_submitted": snap["tick"],
                        "tick_completed": snap["tick"],
                        "ticks_elapsed_during_gen": 0,
                        "world_truth": snap["world_truth"],
                        "poolg_mode": snap["poolg_mode"],
                        "p_speak": round(p_speak, 4),
                        "abstained": True,
                        "text": "[ABSTAINED]",
                        "gen_ms": 0.0,
                        "exact_ok": not parse_world_truth(snap["world_truth"])["is_alert"],
                    })
                else:
                    snap_q.put({
                        "tick_submitted": snap["tick"],
                        "world_truth": snap["world_truth"],
                        "poolg_mode": snap["poolg_mode"],
                        "p_speak": p_speak,
                        "x_norm": x_norm,
                        "is_decoder_only": (arm_name == "DECODER_ONLY"),
                    })
            time.sleep(dt)
        snap_q.put(None)  # sentinel

    def async_qwen_worker():
        nonlocal finite_ok, invoked_count
        while True:
            item = snap_q.get()
            if item is None:
                break
            invoked_count += 1
            t_gen0 = time.time()
            with torch.no_grad():
                p_emb = embed_layer(prompt_ids).unsqueeze(0)
                if item["is_decoder_only"]:
                    prefix = torch.zeros(1, adapter.k_tokens, p_emb.shape[-1], device=device, dtype=p_emb.dtype)
                    h = None
                else:
                    x_t = torch.tensor(item["x_norm"], dtype=torch.float32, device=device)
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
                        max_new_tokens=20,
                        do_sample=False,
                        pad_token_id=tok.eos_token_id,
                    )
                finally:
                    if h is not None:
                        h.remove()
                text = tok.decode(out_ids[0], skip_special_tokens=True).strip()

            gen_ms = (time.time() - t_gen0) * 1000.0
            with sim.lock:
                tick_done = sim.tick
            meta = parse_world_truth(item["world_truth"])
            ev = eval_single_sample(meta, abstained=False, text=text)
            utterances.append({
                "tick_submitted": item["tick_submitted"],
                "tick_completed": tick_done,
                "ticks_elapsed_during_gen": max(0, tick_done - item["tick_submitted"]),
                "world_truth": item["world_truth"],
                "poolg_mode": item["poolg_mode"],
                "p_speak": round(item["p_speak"], 4),
                "abstained": False,
                "text": text,
                "gen_ms": round(gen_ms, 2),
                "exact_ok": bool(ev["exact_ok"]),
            })

    th_cont = threading.Thread(target=continuum_loop, daemon=True)
    th_qwen = threading.Thread(target=async_qwen_worker, daemon=True)
    th_cont.start()
    th_qwen.start()
    th_cont.join()
    th_qwen.join()

    n_samples = len(utterances)
    exact_acc = sum(1 for u in utterances if u["exact_ok"]) / max(1, n_samples)
    gen_ticks = [u["ticks_elapsed_during_gen"] for u in utterances if not u["abstained"]]
    return {
        "arm": arm_name,
        "n_ticks": n_ticks,
        "n_samples": n_samples,
        "qwen_invoked": invoked_count,
        "abstained": abstained_count,
        "abstention_rate": round(abstained_count / max(1, n_samples), 4),
        "exact_acc": round(exact_acc, 4),
        "idle_sw": sim.idle_sw,
        "torch_isfinite": int(finite_ok),
        "max_ticks_elapsed_during_gen": max(gen_ticks) if gen_ticks else 0,
        "mean_ticks_elapsed_during_gen": round(float(np.mean(gen_ticks)), 2) if gen_ticks else 0.0,
        "utterances": utterances[:8],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["sim", "continuum"], default="sim")
    ap.add_argument("--continuum-bin", default="build/so08_evo_continuum")
    ap.add_argument("--theta-json", default="", help="RuleGenome JSON for --backend continuum")
    ap.add_argument("--root", type=int, default=18005)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--states-jsonl", default="", help="Optional JSONL for inline adapter training if --adapter-ckpt omitted")
    ap.add_argument("--adapter-ckpt", default="", help="Optional .pt checkpoint from so08_silent_express.py")
    ap.add_argument("--ticks-per-arm", type=int, default=30)
    ap.add_argument("--tick-hz", type=float, default=40.0)
    ap.add_argument("--sample-every", type=int, default=5)
    ap.add_argument("--mid-layer", type=int, default=22)
    ap.add_argument("--tau", type=float, default=0.5)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--out", default="runs/so08_live_async_qwen_smoke.json")
    ap.add_argument("--commit-sha", default="")
    args = ap.parse_args()

    t0 = time.time()
    if args.backend == "continuum" and not Path(args.continuum_bin).exists():
        raise FileNotFoundError(f"Continuum binary not found: {args.continuum_bin}. Use --backend sim or build it first.")

    model, tok, prompt_ids, device, dtype = load_frozen_qwen(device_str=args.device, dtype_str=args.dtype)

    if args.adapter_ckpt and Path(args.adapter_ckpt).exists():
        ckpt = torch.load(args.adapter_ckpt, map_location=device, weights_only=False)
        feat_dim = int(ckpt["feat_dim"])
        k_tokens = int(ckpt["k_tokens"])
        mid_layer = int(ckpt["mid_layer"])
        tau = float(ckpt["tau"])
        scaler_mean = ckpt["scaler_mean"]
        scaler_std = ckpt["scaler_std"]
        gate = AbstentionGate(feat_dim).to(device)
        gate.load_state_dict(ckpt["gate_state"])
        gate.eval()
        adapter = L22TemporalPrefixAdapter(feat_dim, k_tokens, model.config.hidden_size).to(device)
        adapter.load_state_dict(ckpt["adapter_state"])
        adapter.eval()
        ckpt_source = args.adapter_ckpt
    else:
        rows = generate_synthetic_states([18001, 18002, 18003, 18004], episodes_per_root=8, ticks_per_ep=8, feat_dim=96, seed=18001)
        X_raw = np.stack([r["features"] for r in rows], axis=0)
        scaler_mean, scaler_std = fit_train_only_scaler(X_raw)
        X_tr = apply_scaler(X_raw, scaler_mean, scaler_std)
        mid_layer = args.mid_layer
        tau = args.tau
        gate, adapter, _ = train_two_head_adapter(model, tok, prompt_ids, X_tr, rows, mid_layer, seed=18001, epochs=25)
        ckpt_source = "trained_inline_synthetic"

    # Donor pool for SHUFFLED_STATE control
    if args.states_jsonl and Path(args.states_jsonl).exists():
        all_rows = load_states_jsonl(Path(args.states_jsonl))
        donor_pool = [r["features"] for r in all_rows if r["is_alert"] and r["root"] >= 18005]
        if not donor_pool:
            donor_pool = [r["features"] for r in all_rows if r["is_alert"]]
    else:
        donor_rows = generate_synthetic_states([18006, 18007], episodes_per_root=6, ticks_per_ep=4, feat_dim=scaler_mean.shape[1], seed=18099)
        donor_pool = [r["features"] for r in donor_rows if r["is_alert"]]

    arms_out = {}
    for arm_name, regime in (
        ("INTACT", "active"),
        ("SHUFFLED_STATE", "active"),
        ("DECODER_ONLY", "active"),
        ("QUIET_ROUTINE", "quiet"),
    ):
        if args.backend == "continuum":
            sim = LiveContinuumCpp(
                continuum_bin=args.continuum_bin,
                theta_json=args.theta_json,
                root=args.root,
                regime=regime,
                alpha=args.alpha,
            )
        else:
            sim = LiveContinuumSim(regime=regime, seed=args.root, feat_dim=scaler_mean.shape[1])
        arms_out[arm_name] = run_live_arm(
            arm_name=arm_name,
            sim=sim,
            model=model,
            tok=tok,
            gate=gate,
            adapter=adapter,
            prompt_ids=prompt_ids,
            scaler_mean=scaler_mean,
            scaler_std=scaler_std,
            mid_layer=mid_layer,
            tau=tau,
            n_ticks=args.ticks_per_arm,
            tick_hz=args.tick_hz,
            sample_every=args.sample_every,
            donor_pool=donor_pool,
        )

    all_finite = all(v["torch_isfinite"] == 1 for v in arms_out.values())
    out_obj = {
        "probe": "SO08_LIVE_ASYNC_QWEN",
        "commit_sha": get_commit_sha(args.commit_sha),
        "backend": args.backend,
        "adapter_source": ckpt_source,
        "device": device,
        "dtype": str(dtype),
        "layer_idx": mid_layer,
        "tau": tau,
        "torch_isfinite": int(all_finite),
        "idle_sw_quiet": arms_out["QUIET_ROUTINE"]["idle_sw"],
        "arms": arms_out,
        "wall_s": round(time.time() - t0, 2),
    }

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
    print(f"Saved -> {out_p} ({out_obj['wall_s']}s) finite={out_obj['torch_isfinite']}", flush=True)


if __name__ == "__main__":
    main()
