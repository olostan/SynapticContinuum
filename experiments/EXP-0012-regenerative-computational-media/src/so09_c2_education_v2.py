#!/usr/bin/env python3
"""SO-09 Epoch C Track C2: Real-Substrate Continuous Education Under M=64 Capacity Pressure.

Runs directly on `build/so09_c2_lifelong_v2` (--ablation dynamic_smart_64) via JSONL IPC
and `configs/datasets/so09_llm_curriculum_episodes.json` (24 offline Qwen3-0.6B-generated
episodes vs deterministic scalar feedback events).

Holds the EXACT SAME episode multiset across all order controls:
  1. EDU_TSCL                      : Smoothed Matiisen TSCL + deterministic scalar mod_fb
  2. EXACT_MULTISET_SHUFFLED_ORDER : Exact same multiset, uniformly shuffled order
  3. EXACT_MULTISET_BLOCKED_ORDER  : Exact same multiset, blocked by stage_id (0..5)
  4. REHEARSAL_SCHEDULER           : Exact same multiset, round-robin interleaved rehearsal
  5. ZERO_FEEDBACK_TSCL            : Exact same sequence as EDU_TSCL, mod_fb=0.0
  6. FRESH_INIT                    : Zero Phase 1 education, direct W2 evaluation

Measures:
  - pre_wrong_prior & post_corrected (and wrong_prior_correction_gain)
  - curric_ret, curric_2hop (before W2) & retained_w1_after_w2 (after W2 withdrawal!)
  - unseen W2 transfer under strict withdrawal (teacher_calls_test=0, optimizer_frozen_test=True)
  - Full persistent checkpoints with exact ckpt_sha256
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from collections import Counter, deque
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def l2_norm(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return (v / n).astype(np.float32) if n > 1e-12 else v.astype(np.float32)


def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def get_commit_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "UNKNOWN"
    except Exception:
        return "UNKNOWN"


class CppContinuumIPC:
    """Line-buffered JSONL IPC client for so09_c2_lifelong_v2 --mode live_server."""

    def __init__(self, bin_path: str, world_json: str, arm: str = "dynamic_smart_64", theta_json: str = ""):
        if not os.path.isfile(bin_path):
            raise FileNotFoundError(f"Continuum binary not found: {bin_path}")
        cmd = [bin_path, "--mode", "live_server", "--world-json", world_json, "--ablation", arm]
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
        self.finite_all = True
        self.idle_sw_calls = 0

    def request(self, payload: Dict[str, Any]) -> Dict[str, Any]:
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
        if not resp.get("ok", 0):
            raise RuntimeError(f"live_server error: {resp}")
        if "finite" in resp:
            self.finite_all &= bool(int(resp["finite"]))
        if "idle_sw" in resp:
            self.idle_sw_calls = max(self.idle_sw_calls, int(resp["idle_sw"]))
        return resp

    def init_root(self, root: int) -> Dict[str, Any]:
        return self.request({"cmd": "init", "root": int(root)})

    def present_pair(
        self,
        x_cue: np.ndarray,
        x_tgt: np.ndarray,
        x_ctx: Optional[np.ndarray] = None,
        mod_fb: float = 0.0,
    ) -> Dict[str, Any]:
        return self.request({
            "cmd": "present_pair",
            "x_cue": [round(float(x), 6) for x in x_cue],
            "x_tgt": [round(float(x), 6) for x in x_tgt],
            "x_ctx": [round(float(x), 6) for x in x_ctx] if x_ctx is not None else [],
            "mod_fb": float(mod_fb),
        })

    def probe_vec(
        self,
        x_cue: np.ndarray,
        x_ctx: Optional[np.ndarray] = None,
        n_settle: int = 1,
    ) -> np.ndarray:
        resp = self.request({
            "cmd": "probe_vec",
            "x_cue": [round(float(x), 6) for x in x_cue],
            "x_ctx": [round(float(x), 6) for x in x_ctx] if x_ctx is not None else [],
            "n_settle": int(n_settle),
        })
        return np.asarray(resp["pred_vec"], dtype=np.float32)

    def step_silent(self, n_steps: int = 1) -> None:
        for _ in range(n_steps):
            self.request({"cmd": "step"})

    def save_ckpt(self, path: str) -> None:
        self.request({"cmd": "save_ckpt", "path": path})

    def load_ckpt(self, path: str) -> None:
        self.request({"cmd": "load_ckpt", "path": path})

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


class TSCLController:
    """Smoothed Matiisen (2020) TSCL over |progress slope| across curriculum stages."""

    def __init__(self, n_stages: int, seed: int, window: int = 6, eps_explore: float = 0.15):
        self.n_stages = n_stages
        self.rng = np.random.default_rng(seed)
        self.window = window
        self.eps_explore = eps_explore
        self.histories = [deque(maxlen=window) for _ in range(n_stages)]
        self.counts = [0] * n_stages

    def select_stage(self) -> int:
        for s in range(self.n_stages):
            if self.counts[s] < 2:
                return s
        if self.rng.random() < self.eps_explore:
            return int(self.rng.integers(0, self.n_stages))

        slopes = []
        for s in range(self.n_stages):
            h = list(self.histories[s])
            if len(h) < 2:
                slopes.append(0.1)
            else:
                x = np.arange(len(h), dtype=np.float64)
                y = np.asarray(h, dtype=np.float64)
                xm, ym = x.mean(), y.mean()
                denom = float(np.sum((x - xm) ** 2))
                slope = float(np.sum((x - xm) * (y - ym)) / denom) if denom > 1e-12 else 0.0
                slopes.append(abs(slope) + 1e-3)
        probs = np.asarray(slopes, dtype=np.float64)
        probs /= probs.sum()
        return int(self.rng.choice(self.n_stages, p=probs))

    def observe(self, stage_id: int, score: float) -> None:
        self.histories[stage_id].append(float(score))
        self.counts[stage_id] += 1


def eval_w2_withdrawal(
    agent: CppContinuumIPC,
    w2_obj: Dict[str, Any],
    role_idx: Dict[str, int],
    ckpt_tmp: str,
) -> Dict[str, float]:
    """Evaluate strict Phase 2 withdrawal (teacher_calls_test=0, mod_fb=0.0) on unseen W2."""
    protos = [np.asarray(p, dtype=np.float32) for p in w2_obj["protos"]]
    ex = [[np.asarray(e, dtype=np.float32) for e in el] for el in w2_obj["exemplars"]]
    sched = w2_obj["schedule"]

    def proto(name: str) -> np.ndarray:
        return protos[role_idx[name]]

    # 1. Acquire W2 base (zero teacher feedback)
    for r1, e1, r2, e2 in sched["acquire_base"]:
        agent.present_pair(ex[r1][e1], ex[r2][e2], None, mod_fb=0.0)

    # 2. Silent consolidation
    agent.step_silent(sched["silent_ticks"])
    p_2hop_1s = agent.probe_vec(proto("A1"), None, n_settle=1)
    disc_2hop_1step = cos_sim(p_2hop_1s, proto("C1")) - max(
        cos_sim(p_2hop_1s, proto("C2")),
        cos_sim(p_2hop_1s, proto("C1_NEW")),
        cos_sim(p_2hop_1s, proto("A2")),
        cos_sim(p_2hop_1s, proto("B2")),
    )
    p_2hop_s = agent.probe_vec(proto("A1"), None, n_settle=4)
    disc_2hop_settled = cos_sim(p_2hop_s, proto("C1")) - max(
        cos_sim(p_2hop_s, proto("C2")),
        cos_sim(p_2hop_s, proto("C1_NEW")),
        cos_sim(p_2hop_s, proto("A2")),
        cos_sim(p_2hop_s, proto("B2")),
    )

    # 3. Dual-context
    for rc, ec, rx, ex_x, rt, et in sched["acquire_ctx"]:
        agent.present_pair(ex[rx][ex_x], ex[rt][et], ex[rc][ec], mod_fb=0.0)
    p_ca = agent.probe_vec(proto("X"), proto("CTX_A"), n_settle=2)
    p_cb = agent.probe_vec(proto("X"), proto("CTX_B"), n_settle=2)
    disc_ctx_min = min(
        cos_sim(p_ca, proto("C1")) - cos_sim(p_ca, proto("C2")),
        cos_sim(p_cb, proto("C2")) - cos_sim(p_cb, proto("C1")),
    )

    # 4. Pre-shift B1->C1 & untouched U1->V1
    p_b1_pre = agent.probe_vec(proto("B1"), None, n_settle=2)
    pre_shift = cos_sim(p_b1_pre, proto("C1")) - cos_sim(p_b1_pre, proto("C1_NEW"))

    p_u1_pre = agent.probe_vec(proto("U1"), None, n_settle=1)
    u1_pre = cos_sim(p_u1_pre, proto("V1")) - max(
        cos_sim(p_u1_pre, proto("C1")),
        cos_sim(p_u1_pre, proto("C1_NEW")),
        cos_sim(p_u1_pre, proto("C2")),
    )

    # Fork via checkpoint for NO_SHIFT
    agent.save_ckpt(ckpt_tmp)
    for r1, e1, r2, e2 in sched["no_shift_b1_old"]:
        agent.present_pair(ex[r1][e1], ex[r2][e2], None, mod_fb=0.0)
    p_b1_ns = agent.probe_vec(proto("B1"), None, n_settle=2)
    no_shift = cos_sim(p_b1_ns, proto("C1")) - cos_sim(p_b1_ns, proto("C1_NEW"))
    agent.load_ckpt(ckpt_tmp)

    # 5. Shift B1 -> C1_NEW
    for r1, e1, r2, e2 in sched["shift_b1_new"]:
        agent.present_pair(ex[r1][e1], ex[r2][e2], None, mod_fb=0.0)
    p_b1_post = agent.probe_vec(proto("B1"), None, n_settle=2)
    post_shift = cos_sim(p_b1_post, proto("C1_NEW")) - cos_sim(p_b1_post, proto("C1"))
    paired = 1.0 if (pre_shift > 0.0 and post_shift > 0.0) else 0.0

    p_u1_post = agent.probe_vec(proto("U1"), None, n_settle=1)
    u1_post = cos_sim(p_u1_post, proto("V1")) - max(
        cos_sim(p_u1_post, proto("C1")),
        cos_sim(p_u1_post, proto("C1_NEW")),
        cos_sim(p_u1_post, proto("C2")),
    )

    return {
        "w2_pre_b1c1": pre_shift,
        "w2_post_rev": post_shift,
        "w2_paired_pref_reversal": paired,
        "w2_no_shift_b1c1": no_shift,
        "w2_untouched_1hop_post": u1_post,
        "w2_untouched_1hop_delta": u1_post - u1_pre,
        "w2_2hop_1step": disc_2hop_1step,
        "w2_2hop_settled": disc_2hop_settled,
        "w2_disc_ctx_min": disc_ctx_min,
    }


def eval_curriculum_probes(
    agent: CppContinuumIPC,
    episodes: List[Dict[str, Any]],
    role_vecs: Dict[str, np.ndarray],
) -> Dict[str, float]:
    """Evaluate retained W1 curriculum, 2-hop, and wrong-prior correction."""
    ret_margins, hop2_margins, wp_margins = [], [], []
    for ep in episodes:
        refs = ep["sensory_refs"]
        cue = role_vecs[refs["cue_role"]]
        ctx = role_vecs[refs["ctx_role"]]
        tgt = role_vecs[refs["target_role"]]
        alt = role_vecs[refs["alt_role"]]

        pred_1 = agent.probe_vec(cue, ctx, n_settle=1)
        m_1 = cos_sim(pred_1, tgt) - cos_sim(pred_1, alt)
        ret_margins.append(m_1)

        if int(ep["stage_id"]) == 4:
            pred_s = agent.probe_vec(cue, ctx, n_settle=4)
            hop2_margins.append(cos_sim(pred_s, tgt) - cos_sim(pred_s, alt))
        if int(ep["stage_id"]) == 3 or ep["world_truth"].get("is_contradiction", False):
            pred_wp = agent.probe_vec(cue, ctx, n_settle=2)
            wp_margins.append(cos_sim(pred_wp, tgt) - cos_sim(pred_wp, alt))

    return {
        "curric_ret": float(sum(ret_margins) / max(1, len(ret_margins))),
        "curric_2hop": float(sum(hop2_margins) / max(1, len(hop2_margins))),
        "post_corrected": float(sum(wp_margins) / max(1, len(wp_margins))),
    }


def prime_deceptive_prior(agent: CppContinuumIPC, episodes: List[Dict[str, Any]], role_vecs: Dict[str, np.ndarray]) -> float:
    """Prime the deceptive initial prior (Stage 3: ENT_C+CTX_CLOSED -> OUT_SAFE) and return pre_wrong_prior."""
    wp_eps = [ep for ep in episodes if int(ep["stage_id"]) == 3 or ep["world_truth"].get("is_contradiction", False)]
    for _ in range(4):
        for ep in wp_eps[:1]:
            refs = ep["sensory_refs"]
            agent.present_pair(role_vecs[refs["cue_role"]], role_vecs[refs["alt_role"]], role_vecs[refs["ctx_role"]], mod_fb=0.0)
    pre_vals = []
    for ep in wp_eps:
        refs = ep["sensory_refs"]
        pred = agent.probe_vec(role_vecs[refs["cue_role"]], role_vecs[refs["ctx_role"]], n_settle=2)
        pre_vals.append(cos_sim(pred, role_vecs[refs["target_role"]]) - cos_sim(pred, role_vecs[refs["alt_role"]]))
    return float(sum(pre_vals) / max(1, len(pre_vals)))


def build_rehearsal_order(ep_ids: List[int], episodes_by_id: Dict[int, Dict[str, Any]]) -> List[int]:
    """Reorder the exact same multiset into spaced round-robin rehearsal across stages."""
    buckets: Dict[int, List[int]] = {}
    for eid in ep_ids:
        st = int(episodes_by_id[eid]["stage_id"])
        buckets.setdefault(st, []).append(eid)
    out: List[int] = []
    stage_keys = sorted(buckets.keys())
    while len(out) < len(ep_ids):
        for st in stage_keys:
            if buckets[st]:
                out.append(buckets[st].pop(0))
    return out


def run_arm_for_root(
    arm: str,
    bin_path: str,
    world_json: str,
    w_entry: Dict[str, Any],
    role_idx: Dict[str, int],
    episodes: List[Dict[str, Any]],
    role_vecs: Dict[str, np.ndarray],
    n_edu_steps: int,
    ckpt_dir: str,
    tscl_ep_seq: Optional[List[int]] = None,
    theta_json: str = "",
) -> Tuple[Dict[str, Any], Optional[List[int]], bool, int]:
    root = int(w_entry["root"])
    rng = np.random.default_rng(root ^ 0xED09C200)
    episodes_by_id = {int(ep["episode_id"]): ep for ep in episodes}

    by_stage: Dict[int, List[Dict[str, Any]]] = {}
    for ep in episodes:
        by_stage.setdefault(int(ep["stage_id"]), []).append(ep)
    n_stages = len(by_stage)

    ipc = CppContinuumIPC(bin_path, world_json, arm="dynamic_smart_64", theta_json=theta_json)
    ipc.init_root(root)

    try:
        # Prime deceptive prior identically across all educated arms
        pre_wrong_prior = prime_deceptive_prior(ipc, episodes, role_vecs)

        chosen_ep_ids: List[int] = []
        scalar_fb_events = 0

        if arm == "EDU_TSCL":
            tscl = TSCLController(n_stages=n_stages, seed=root ^ 0x1234)
            for step in range(n_edu_steps):
                st_id = tscl.select_stage()
                st_eps = by_stage[st_id]
                ep = st_eps[int(rng.integers(0, len(st_eps)))]
                chosen_ep_ids.append(int(ep["episode_id"]))

                refs = ep["sensory_refs"]
                x_cue = role_vecs[refs["cue_role"]]
                x_ctx = role_vecs[refs["ctx_role"]]
                x_mid = role_vecs[refs["mid_role"]]
                x_tgt = role_vecs[refs["target_role"]]

                pre_pred = ipc.probe_vec(x_cue, x_ctx, n_settle=1)
                pre_cos = cos_sim(pre_pred, x_tgt)
                is_contra = bool(ep["world_truth"].get("is_contradiction", False))
                mod_fb = 0.25 if is_contra else (0.95 if pre_cos > 0.20 else 0.50)
                scalar_fb_events += 1

                ipc.present_pair(x_cue, x_mid, x_ctx, mod_fb=mod_fb * 0.5)
                ipc.present_pair(x_mid, x_tgt, x_ctx, mod_fb=mod_fb)
                if (step + 1) % 20 == 0:
                    ipc.step_silent(4)

                post_pred = ipc.probe_vec(x_cue, x_ctx, n_settle=2)
                tscl.observe(int(ep["stage_id"]), cos_sim(post_pred, x_tgt))
        else:
            assert tscl_ep_seq is not None
            if arm == "EXACT_MULTISET_SHUFFLED_ORDER":
                chosen_ep_ids = list(tscl_ep_seq)
                rng.shuffle(chosen_ep_ids)
            elif arm == "EXACT_MULTISET_BLOCKED_ORDER":
                chosen_ep_ids = sorted(tscl_ep_seq, key=lambda eid: (int(episodes_by_id[eid]["stage_id"]), eid))
            elif arm == "REHEARSAL_SCHEDULER":
                chosen_ep_ids = build_rehearsal_order(tscl_ep_seq, episodes_by_id)
            elif arm == "ZERO_FEEDBACK_TSCL":
                chosen_ep_ids = list(tscl_ep_seq)
            else:
                raise ValueError(f"Unknown arm: {arm}")

            for step, eid in enumerate(chosen_ep_ids):
                ep = episodes_by_id[eid]
                refs = ep["sensory_refs"]
                x_cue = role_vecs[refs["cue_role"]]
                x_ctx = role_vecs[refs["ctx_role"]]
                x_mid = role_vecs[refs["mid_role"]]
                x_tgt = role_vecs[refs["target_role"]]

                if arm == "ZERO_FEEDBACK_TSCL":
                    mod_fb = 0.0
                else:
                    pre_pred = ipc.probe_vec(x_cue, x_ctx, n_settle=1)
                    pre_cos = cos_sim(pre_pred, x_tgt)
                    is_contra = bool(ep["world_truth"].get("is_contradiction", False))
                    mod_fb = 0.25 if is_contra else (0.95 if pre_cos > 0.20 else 0.50)
                    scalar_fb_events += 1

                ipc.present_pair(x_cue, x_mid, x_ctx, mod_fb=mod_fb * 0.5)
                ipc.present_pair(x_mid, x_tgt, x_ctx, mod_fb=mod_fb)
                if (step + 1) % 20 == 0:
                    ipc.step_silent(4)

        multiset_ok = True if tscl_ep_seq is None else (Counter(chosen_ep_ids) == Counter(tscl_ep_seq))

        # Pre-W2 W1 curriculum probes
        w1_pre = eval_curriculum_probes(ipc, episodes, role_vecs)

        # Save persistent checkpoint with SHA-256
        ckpt_path = os.path.join(ckpt_dir, f"{arm}_{root}.ckpt")
        ipc.save_ckpt(ckpt_path)
        ckpt_sha = sha256_file(ckpt_path)

        # Phase 2: Strict Teacher & Optimizer Withdrawal on unseen W2
        with tempfile.TemporaryDirectory(prefix="so09_c2_w2_") as tmpdir:
            w2_res = eval_w2_withdrawal(ipc, w_entry["W2"], role_idx, ckpt_tmp=os.path.join(tmpdir, f"fork_{root}.ckpt"))

        # Post-W2 W1 retention probe (retained_w1_after_w2!)
        w1_after_w2 = eval_curriculum_probes(ipc, episodes, role_vecs)

        row: Dict[str, Any] = {
            "pre_wrong_prior": round(pre_wrong_prior, 6),
            "post_corrected": round(w1_pre["post_corrected"], 6),
            "wrong_prior_correction_gain": round(w1_pre["post_corrected"] - pre_wrong_prior, 6),
            "curric_ret": round(w1_pre["curric_ret"], 6),
            "curric_2hop": round(w1_pre["curric_2hop"], 6),
            "retained_w1_after_w2": round(w1_after_w2["curric_ret"], 6),
            "retained_w1_2hop_after_w2": round(w1_after_w2["curric_2hop"], 6),
            "n_scalar_feedback_events": float(scalar_fb_events),
            "teacher_calls_test": 0.0,
            "multiset_exact_match": bool(multiset_ok),
            "ckpt_sha256": ckpt_sha,
        }
        for k, v in w2_res.items():
            row[k] = round(float(v), 6)

        return row, (chosen_ep_ids if arm == "EDU_TSCL" else None), ipc.finite_all, ipc.idle_sw_calls
    finally:
        ipc.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--continuum-bin",
        default="experiments/EXP-0012-regenerative-computational-media/build/so09_c2_lifelong_v2",
    )
    ap.add_argument("--world-json", required=True)
    ap.add_argument(
        "--theta-json",
        default="experiments/EXP-0012-regenerative-computational-media/configs/so09_frozen/hfc_evolved_theta.json",
    )
    ap.add_argument(
        "--curriculum-json",
        default="experiments/EXP-0012-regenerative-computational-media/configs/datasets/so09_llm_curriculum_episodes.json",
    )
    ap.add_argument("--n-edu-steps", type=int, default=160)
    ap.add_argument("--ckpt-dir", default="/tmp/so09_c2_edu_ckpts")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t0 = time.time()
    os.makedirs(args.ckpt_dir, exist_ok=True)
    with open(args.world_json, "r") as f:
        w_payload = json.load(f)
    with open(args.curriculum_json, "r") as f:
        c_payload = json.load(f)

    if not w_payload.get("used_clip") or not c_payload.get("used_clip"):
        print("FATAL: used_clip must be true in both world and curriculum JSONs", file=sys.stderr)
        sys.exit(1)
    if w_payload["clip_bin_sha256"] != c_payload["clip_bin_sha256"]:
        print("FATAL: clip_bin_sha256 mismatch between world and curriculum", file=sys.stderr)
        sys.exit(1)

    world_sha256 = sha256_file(args.world_json)
    curr_sha256 = sha256_file(args.curriculum_json)
    clip_sha256 = w_payload["clip_bin_sha256"]
    roles = w_payload["roles"]
    role_idx = {r: i for i, r in enumerate(roles)}
    roots = [int(r) for r in w_payload["roots"]]
    worlds_list = w_payload["worlds"]
    episodes = c_payload["episodes"]
    role_vecs = {k: np.asarray(v, dtype=np.float32) for k, v in c_payload["role_vectors"].items()}

    # FRESH_INIT baseline on W2
    fresh_per_root = []
    for w_entry in worlds_list:
        r = int(w_entry["root"])
        ipc = CppContinuumIPC(args.continuum_bin, args.world_json, arm="dynamic_smart_64", theta_json=args.theta_json)
        try:
            ipc.init_root(r)
            with tempfile.TemporaryDirectory(prefix="so09_c2_fresh_") as tmpdir:
                w2_res = eval_w2_withdrawal(ipc, w_entry["W2"], role_idx, ckpt_tmp=os.path.join(tmpdir, "fork.ckpt"))
            row = {"root": r, "used_clip": True, "is_finite_all": ipc.finite_all, "idle_sw_calls": ipc.idle_sw_calls}
            row.update({k: round(float(v), 6) for k, v in w2_res.items()})
            fresh_per_root.append(row)
        finally:
            ipc.close()

    arms = [
        "EDU_TSCL",
        "EXACT_MULTISET_SHUFFLED_ORDER",
        "EXACT_MULTISET_BLOCKED_ORDER",
        "REHEARSAL_SCHEDULER",
        "ZERO_FEEDBACK_TSCL",
    ]
    arms_out: Dict[str, Dict[str, Any]] = {}
    tscl_seqs: Dict[int, List[int]] = {}

    for arm in arms:
        per_root = []
        for w_entry in worlds_list:
            r = int(w_entry["root"])
            row, ep_seq, fin, idle = run_arm_for_root(
                arm=arm,
                bin_path=args.continuum_bin,
                world_json=args.world_json,
                w_entry=w_entry,
                role_idx=role_idx,
                episodes=episodes,
                role_vecs=role_vecs,
                n_edu_steps=args.n_edu_steps,
                ckpt_dir=args.ckpt_dir,
                tscl_ep_seq=tscl_seqs.get(r),
                theta_json=args.theta_json,
            )
            if ep_seq is not None:
                tscl_seqs[r] = ep_seq
            row["root"] = r
            row["used_clip"] = True
            row["is_finite_all"] = bool(fin)
            row["idle_sw_calls"] = int(idle)
            per_root.append(row)

        num_keys = [
            k for k in per_root[0].keys()
            if isinstance(per_root[0][k], (int, float)) and k not in ("root", "idle_sw_calls")
        ]
        means = {k: round(sum(float(x[k]) for x in per_root) / len(per_root), 6) for k in num_keys}
        arms_out[arm] = {
            "mean": means,
            "multiset_exact_match_all": all(x["multiset_exact_match"] for x in per_root),
            "per_root": per_root,
        }

    fresh_keys = [k for k in fresh_per_root[0].keys() if k not in ("root", "used_clip", "is_finite_all", "idle_sw_calls")]
    fresh_mean = {k: round(sum(float(x[k]) for x in fresh_per_root) / len(fresh_per_root), 6) for k in fresh_keys}

    out_payload = {
        "schema": "so09_c2_education_v2",
        "commit_sha": get_commit_sha(),
        "used_clip": True,
        "clip_bin_sha256": clip_sha256,
        "world_json_sha256": world_sha256,
        "curriculum_sha256": curr_sha256,
        "n_offline_llm_episodes": len(episodes),
        "llm_curriculum_generator": c_payload.get("llm_meta", {}).get("model", "Qwen/Qwen3-0.6B"),
        "n_edu_steps": args.n_edu_steps,
        "capacity_regime": "DYNAMIC_SMART_64",
        "teacher_calls_test": 0,
        "optimizer_frozen_test": True,
        "roots": roots,
        "is_finite_all": all(all(r["is_finite_all"] for r in a["per_root"]) for a in arms_out.values()),
        "idle_sw_calls": sum(sum(r["idle_sw_calls"] for r in a["per_root"]) for a in arms_out.values()),
        "FRESH_INIT": {"mean": fresh_mean, "per_root": fresh_per_root},
        "arms": arms_out,
        "elapsed_sec": round(time.time() - t0, 2),
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out_payload, f, indent=2)

    summary = {"FRESH_INIT": fresh_mean}
    for k, v in arms_out.items():
        summary[k] = v["mean"]
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
