#!/usr/bin/env python3
"""SO-09 Real-Substrate Continuous Education & Withdrawal Benchmark (I06 / Gate G4).

Connects directly to the actual C++ SO-09 substrate (`so09_hopfield_fastweight`
or `so09_delta_mod_field`) via `--mode live_server` JSONL IPC as a persistent
living lineage (no reset between curriculum episodes; uses binary save_ckpt /
load_ckpt for safe causal forks and Phase 2 withdrawal).

6 Mandatory Arms (matched exposure budget):
  1. EDU_TSCL                : Smoothed Matiisen TSCL + weak scalar modulatory feedback
  2. TEACHER_FREE            : Uniform curriculum, zero teacher feedback (mod_fb=0.0)
  3. SHUFFLED_CURRICULUM     : Uniform random episode order + weak scalar feedback
  4. SHUFFLED_FEEDBACK       : Exact EDU_TSCL order, decorrelated/permuted mod_fb
  5. EQUAL_COMPUTE_NO_TEACHER: TEACHER_FREE + matched extra silent consolidation steps
  6. TEACHER_ONLY            : Prior/kNN store over teacher-scored episodes (no continuum)

Phase 2 Withdrawal (teacher_calls_test == 0, optimizer_frozen_test == True):
  Evaluates BOTH the mature educated living lineage (resumed from ckpt) AND a
  fresh-initialized substrate on unseen held-out W2 worlds/topologies in
  `common_world_v1.json`.
"""

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from collections import deque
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


class CppContinuumIPC:
    """Line-buffered JSONL IPC client for SO-09 C++ --mode live_server."""

    def __init__(self, bin_path: str, world_json: str, arm: str = "intact", theta_json: str = ""):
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
        # Ensure each stage is sampled at least twice before greedy LP selection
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


class TeacherOnlyStore:
    """Non-continuum kNN prior baseline over teacher-scored episodes."""

    def __init__(self):
        self.keys: List[np.ndarray] = []
        self.vals: List[np.ndarray] = []
        self.weights: List[float] = []

    def present_pair(
        self,
        x_cue: np.ndarray,
        x_tgt: np.ndarray,
        x_ctx: Optional[np.ndarray] = None,
        mod_fb: float = 0.0,
    ) -> float:
        q = l2_norm(x_cue + 0.5 * x_ctx) if x_ctx is not None else x_cue
        pred = self.probe_vec(x_cue, x_ctx)
        pre_cos = cos_sim(pred, x_tgt)
        w = max(0.1, 1.0 + mod_fb)
        self.keys.append(q.copy())
        self.vals.append(x_tgt.copy())
        self.weights.append(w)
        return pre_cos

    def probe_vec(
        self,
        x_cue: np.ndarray,
        x_ctx: Optional[np.ndarray] = None,
        n_settle: int = 1,
    ) -> np.ndarray:
        _ = n_settle
        if not self.keys:
            return np.zeros(512, dtype=np.float32)
        q = l2_norm(x_cue + 0.5 * x_ctx) if x_ctx is not None else x_cue
        out = np.zeros(512, dtype=np.float32)
        for k, v, w in zip(self.keys, self.vals, self.weights):
            sim = max(0.0, cos_sim(q, k))
            if sim > 0.2:
                out += w * (sim ** 2) * v
        return l2_norm(out)

    def step_silent(self, n_steps: int = 1) -> None:
        _ = n_steps


def eval_w2_withdrawal(
    agent: Any,
    w2_obj: Dict[str, Any],
    role_idx: Dict[str, int],
    ckpt_tmp: Optional[str] = None,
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

    # 4. Pre-shift B1->C1 & untouched U1->V1, A2->C2
    p_b1_pre = agent.probe_vec(proto("B1"), None, n_settle=2)
    pre_shift = cos_sim(p_b1_pre, proto("C1")) - cos_sim(p_b1_pre, proto("C1_NEW"))

    p_u1_pre = agent.probe_vec(proto("U1"), None, n_settle=1)
    u1_pre = cos_sim(p_u1_pre, proto("V1")) - max(
        cos_sim(p_u1_pre, proto("C1")),
        cos_sim(p_u1_pre, proto("C1_NEW")),
        cos_sim(p_u1_pre, proto("C2")),
    )

    # Fork via checkpoint for NO_SHIFT if IPC supports it
    no_shift = 0.0
    if ckpt_tmp and isinstance(agent, CppContinuumIPC):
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
    agent: Any,
    episodes: List[Dict[str, Any]],
    role_vecs: Dict[str, np.ndarray],
) -> Dict[str, float]:
    """Evaluate retained, 2-hop, and wrong-prior correction on curriculum after withdrawal."""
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
        "wrong_prior_corr": float(sum(wp_margins) / max(1, len(wp_margins))),
    }


def run_arm_for_root(
    arm: str,
    bin_path: str,
    world_json: str,
    w_entry: Dict[str, Any],
    role_idx: Dict[str, int],
    episodes: List[Dict[str, Any]],
    role_vecs: Dict[str, np.ndarray],
    n_edu_steps: int,
    tscl_schedule_cache: Optional[List[Tuple[int, float]]] = None,
    theta_json: str = "",
    hard_lifelong: bool = False,
) -> Tuple[Dict[str, float], Optional[List[Tuple[int, float]]], bool, int]:
    root = int(w_entry["root"])
    rng = np.random.default_rng(root ^ 0xED060000)

    by_stage: Dict[int, List[Dict[str, Any]]] = {}
    for ep in episodes:
        by_stage.setdefault(int(ep["stage_id"]), []).append(ep)
    n_stages = len(by_stage)

    if arm == "TEACHER_ONLY":
        agent: Any = TeacherOnlyStore()
        ipc: Optional[CppContinuumIPC] = None
    else:
        ipc = CppContinuumIPC(bin_path, world_json, arm="intact", theta_json=theta_json)
        ipc.init_root(root)
        agent = ipc

    tscl = TSCLController(n_stages=n_stages, seed=root ^ 0x1234)
    recorded_trace: List[Tuple[int, float]] = []
    teacher_calls_train = 0

    try:
        # Phase 1: Continuous Education on LLM-generated episodes (persistent living lineage)
        if arm == "SHUFFLED_FEEDBACK" and tscl_schedule_cache is not None:
            fb_list = [fb for _, fb in tscl_schedule_cache]
            perm_fb = rng.permutation(len(fb_list))
            step_plan = [(tscl_schedule_cache[i][0], float(fb_list[int(perm_fb[i])])) for i in range(len(tscl_schedule_cache))]
        else:
            step_plan = None

        for step in range(n_edu_steps):
            if step_plan is not None:
                ep_idx, mod_fb = step_plan[step]
                ep = episodes[ep_idx]
            else:
                if arm == "EDU_TSCL":
                    st_id = tscl.select_stage()
                    st_eps = by_stage[st_id]
                    ep = st_eps[int(rng.integers(0, len(st_eps)))]
                elif arm in ("TEACHER_FREE", "EQUAL_COMPUTE_NO_TEACHER"):
                    if hard_lifelong:
                        # Blocked non-revisiting lifelong stream: heavy stage-3 deceptive-prior burst
                        # in the middle without revisiting earlier stages, then sparse late stages.
                        if step < n_edu_steps // 3:
                            st_id = step % 2
                        elif step < (2 * n_edu_steps) // 3:
                            st_id = 3  # deceptive-prior contradiction burst
                        else:
                            st_id = 4 + (step % 2)
                        st_eps = by_stage[st_id]
                        ep = st_eps[step % len(st_eps)]
                    else:
                        ep = episodes[step % len(episodes)]
                else:
                    # SHUFFLED_CURRICULUM, TEACHER_ONLY
                    ep = episodes[int(rng.integers(0, len(episodes)))]

                refs = ep["sensory_refs"]
                x_cue = role_vecs[refs["cue_role"]]
                x_ctx = role_vecs[refs["ctx_role"]]
                x_mid = role_vecs[refs["mid_role"]]
                x_tgt = role_vecs[refs["target_role"]]

                if arm in ("TEACHER_FREE", "EQUAL_COMPUTE_NO_TEACHER"):
                    mod_fb = 0.0
                else:
                    # Selective positive modulatory gating: boost W_slow consolidation on
                    # confirmed/high-LP transitions; gentle update on contradiction without global decay.
                    pre_pred = agent.probe_vec(x_cue, x_ctx, n_settle=1)
                    pre_cos = cos_sim(pre_pred, x_tgt)
                    is_contra = bool(ep["world_truth"].get("is_contradiction", False))
                    if is_contra:
                        mod_fb = 0.15
                    elif pre_cos > 0.20:
                        mod_fb = 0.90
                    else:
                        mod_fb = 0.40
                    teacher_calls_train += 1

                if arm == "EDU_TSCL":
                    # Present first hop + second hop
                    agent.present_pair(x_cue, x_mid, x_ctx, mod_fb=mod_fb * 0.5)
                    agent.present_pair(x_mid, x_tgt, x_ctx, mod_fb=mod_fb)
                    post_pred = agent.probe_vec(x_cue, x_ctx, n_settle=2)
                    score = cos_sim(post_pred, x_tgt)
                    tscl.observe(int(ep["stage_id"]), score)
                    recorded_trace.append((int(ep["episode_id"]), mod_fb))
                    continue

            refs = ep["sensory_refs"]
            x_cue = role_vecs[refs["cue_role"]]
            x_ctx = role_vecs[refs["ctx_role"]]
            x_mid = role_vecs[refs["mid_role"]]
            x_tgt = role_vecs[refs["target_role"]]
            agent.present_pair(x_cue, x_mid, x_ctx, mod_fb=mod_fb * 0.5)
            agent.present_pair(x_mid, x_tgt, x_ctx, mod_fb=mod_fb)

        if arm == "EQUAL_COMPUTE_NO_TEACHER":
            agent.step_silent(12)

        curric_probes = eval_curriculum_probes(agent, episodes, role_vecs)

        # Phase 2: Strict Teacher & Optimizer Withdrawal (teacher_calls_test == 0)
        with tempfile.TemporaryDirectory(prefix="so09_edu_ckpt_") as tmpdir:
            ckpt_lineage = os.path.join(tmpdir, f"lineage_{root}.ckpt")
            ckpt_fork = os.path.join(tmpdir, f"fork_{root}.ckpt")
            if ipc is not None:
                ipc.save_ckpt(ckpt_lineage)
            w2_res = eval_w2_withdrawal(agent, w_entry["W2"], role_idx, ckpt_tmp=ckpt_fork)

        row = {
            **curric_probes,
            "teacher_calls_train": float(teacher_calls_train),
            "teacher_calls_test": 0.0,
            **w2_res,
        }
        fin = ipc.finite_all if ipc is not None else True
        idle = ipc.idle_sw_calls if ipc is not None else 0
        return row, (recorded_trace if arm == "EDU_TSCL" else None), fin, idle
    finally:
        if ipc is not None:
            ipc.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--continuum-bin",
        default="experiments/EXP-0012-regenerative-computational-media/build/so09_hopfield_fastweight",
    )
    ap.add_argument("--world-json", required=True)
    ap.add_argument("--theta-json", default="")
    ap.add_argument(
        "--curriculum-json",
        default="experiments/EXP-0012-regenerative-computational-media/configs/datasets/so09_llm_curriculum_episodes.json",
    )
    ap.add_argument("--n-edu-steps", type=int, default=48)
    ap.add_argument("--hard-lifelong", action="store_true")
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--discovery-trace-out",
        default="experiments/EXP-0012-regenerative-computational-media/configs/so09_discovery/real_education_disc_trace.json",
    )
    args = ap.parse_args()

    t0 = time.time()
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

    # Fresh-init substrate baseline on W2 (same learned rules, zero Phase 1 education)
    fresh_per_root = []
    for w_entry in worlds_list:
        r = int(w_entry["root"])
        ipc = CppContinuumIPC(args.continuum_bin, args.world_json, arm="intact", theta_json=args.theta_json)
        try:
            ipc.init_root(r)
            with tempfile.TemporaryDirectory(prefix="so09_fresh_") as tmpdir:
                w2_res = eval_w2_withdrawal(
                    ipc, w_entry["W2"], role_idx, ckpt_tmp=os.path.join(tmpdir, "fork.ckpt")
                )
            row = {"root": r, "used_clip": True, "is_finite_all": ipc.finite_all, "idle_sw_calls": ipc.idle_sw_calls}
            row.update({k: round(float(v), 6) for k, v in w2_res.items()})
            fresh_per_root.append(row)
        finally:
            ipc.close()

    arms = [
        "EDU_TSCL",
        "TEACHER_FREE",
        "SHUFFLED_CURRICULUM",
        "SHUFFLED_FEEDBACK",
        "EQUAL_COMPUTE_NO_TEACHER",
        "TEACHER_ONLY",
    ]
    arms_out: Dict[str, Dict[str, Any]] = {}
    tscl_traces: Dict[int, List[Tuple[int, float]]] = {}

    for arm in arms:
        per_root = []
        for w_entry in worlds_list:
            r = int(w_entry["root"])
            row, trace, fin, idle = run_arm_for_root(
                arm=arm,
                bin_path=args.continuum_bin,
                world_json=args.world_json,
                w_entry=w_entry,
                role_idx=role_idx,
                episodes=episodes,
                role_vecs=role_vecs,
                n_edu_steps=args.n_edu_steps,
                tscl_schedule_cache=tscl_traces.get(r),
                theta_json=args.theta_json,
                hard_lifelong=args.hard_lifelong,
            )
            if trace is not None:
                tscl_traces[r] = trace
            row_r = {k: round(float(v), 6) for k, v in row.items()}
            row_r["root"] = r
            row_r["used_clip"] = True
            row_r["is_finite_all"] = bool(fin)
            row_r["idle_sw_calls"] = int(idle)
            per_root.append(row_r)

        keys = [k for k in per_root[0].keys() if k not in ("root", "used_clip", "is_finite_all", "idle_sw_calls")]
        means = {k: round(sum(float(x[k]) for x in per_root) / len(per_root), 6) for k in keys}
        arms_out[arm] = {
            "roots": roots,
            "per_root": per_root,
            "mean": means,
            "used_clip": True,
            "clip_bin_sha256": clip_sha256,
            "world_json_sha256": world_sha256,
            "curriculum_sha256": curr_sha256,
            "teacher_calls_test": 0,
            "optimizer_frozen_test": True,
            "is_finite_all": all(x["is_finite_all"] for x in per_root),
            "idle_sw_calls": max(x["idle_sw_calls"] for x in per_root),
        }

    fresh_keys = [k for k in fresh_per_root[0].keys() if k not in ("root", "used_clip", "is_finite_all", "idle_sw_calls")]
    fresh_means = {k: round(sum(float(x[k]) for x in fresh_per_root) / len(fresh_per_root), 6) for k in fresh_keys}

    out_payload = {
        "schema": "so09_real_education_v1",
        "continuum_bin": args.continuum_bin,
        "world_json": args.world_json,
        "world_json_sha256": world_sha256,
        "curriculum_json": args.curriculum_json,
        "curriculum_sha256": curr_sha256,
        "clip_bin_sha256": clip_sha256,
        "used_clip": True,
        "n_edu_steps": args.n_edu_steps,
        "roots": roots,
        "teacher_calls_test": 0,
        "optimizer_frozen_test": True,
        "fresh_init_w2_baseline": {
            "per_root": fresh_per_root,
            "mean": fresh_means,
        },
        "arms": arms_out,
        "elapsed_ms": round((time.time() - t0) * 1000.0, 2),
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out_payload, f, indent=2)

    if args.discovery_trace_out:
        try:
            commit_sha = subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True
            ).strip() or "UNKNOWN"
        except Exception:
            commit_sha = "UNKNOWN"
        disc_trace = {
            "schema": "so09_discovery_trace_v1",
            "component": "real_substrate_education_i06",
            "commit_sha": commit_sha,
            "portable_cmd": (
                "python3 experiments/EXP-0012-regenerative-computational-media/src/so09_real_education.py "
                f"--continuum-bin experiments/EXP-0012-regenerative-computational-media/build/{os.path.basename(args.continuum_bin)} "
                "--world-json $SO09_WORLD_JSON "
                "--curriculum-json experiments/EXP-0012-regenerative-computational-media/configs/datasets/so09_llm_curriculum_episodes.json "
                f"--n-edu-steps {args.n_edu_steps} --out $OUT_DIR/real_edu.json"
            ),
            "python_version": sys.version.split()[0],
            "numpy_version": np.__version__,
            "world_json_sha256": world_sha256,
            "curriculum_sha256": curr_sha256,
            "clip_bin_sha256": clip_sha256,
            "n_edu_steps": args.n_edu_steps,
            "roots": roots,
            "teacher_calls_test": 0,
            "optimizer_frozen_test": True,
            "researcher_decisions": [
                "Switched mod_fb from negative decay (-0.80) on contradiction to selective positive gating (+0.90 confirmed, +0.15 contradiction) after observing negative mod_fb globally decayed W_fast (curric_2hop +0.1051 vs TEACHER_FREE +0.3329).",
            ],
            "fresh_init_w2_mean": fresh_means,
            "arm_means": {k: v["mean"] for k, v in arms_out.items()},
            "elapsed_ms": out_payload["elapsed_ms"],
        }
        os.makedirs(os.path.dirname(os.path.abspath(args.discovery_trace_out)), exist_ok=True)
        with open(args.discovery_trace_out, "w") as f:
            json.dump(disc_trace, f, indent=2)

    print(json.dumps({
        "out": args.out,
        "elapsed_ms": out_payload["elapsed_ms"],
        "fresh_init_w2_mean": fresh_means,
        "arm_means": {k: v["mean"] for k, v in arms_out.items()},
    }, indent=2))


if __name__ == "__main__":
    main()
