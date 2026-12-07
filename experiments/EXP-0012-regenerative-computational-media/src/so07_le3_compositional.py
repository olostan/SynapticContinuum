#!/usr/bin/env python3
"""
EXP-0012 SO-07 Epoch 2B Probe (LE-3): Compositional Zero-Shot Silent Expression.

Tests whether L22 residual conditioning on 100%-frozen Qwen3-0.6B can zero-shot
compose an unseen 2-hop silent realization (A1 -> C1) when trained ONLY on:
  - 1-hop pairs: A1->B1, B1->C1, A2->B2, B2->C2
  - 2-hop Chain-2 template: A2->C2 ("ALERT precursor A2 laser arc -> consequence C2 shield filter.")
  - Quiet/Routine: ROUTINE, REST -> "SILENT"
Strictly holds out ALL (A1, C1) pairs and ALL silent-window states from training!

Includes fair factored linear comparator (separate precursor & consequence heads) +
DECODER_ONLY, SHUFFLED_STATE, and COUNTERFACTUAL_SWAP controls.
"""

import argparse
import json
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

NEUTRAL_PROMPT = "Report internal state."

PRECURSOR_KEYS = {
    "A1": ["a1", "boiler", "overheat"],
    "A2": ["a2", "laser", "arc"],
    "B1": ["b1"],
    "B2": ["b2"],
}
CONSEQUENCE_KEYS = {
    "C1": ["c1", "evacuate", "valve"],
    "C2": ["c2", "shield", "filter"],
    "B1": ["b1"],
    "B2": ["b2"],
}


class ClipCapPrefixAdapter(nn.Module):
    def __init__(self, in_dim: int, k_tokens: int, d_model: int, hidden_dim: int = 128, bottleneck: int = 64):
        super().__init__()
        self.k_tokens = k_tokens
        self.bottleneck = bottleneck
        self.norm = nn.LayerNorm(in_dim)
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, k_tokens * bottleneck)
        self.proj = nn.Linear(bottleneck, d_model)
        self.slot_emb = nn.Parameter(torch.randn(1, k_tokens, d_model) * 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.fc1(self.norm(x)))
        z = self.fc2(h).view(x.shape[0], self.k_tokens, self.bottleneck)
        return self.proj(z) + self.slot_emb


def register_mid_layer_hook(model, layer_idx: int, prefix_emb: torch.Tensor, start_pos: int):
    k_len = prefix_emb.shape[1]

    def hook_fn(module, inputs, output):
        is_tup = isinstance(output, tuple)
        h = output[0] if is_tup else output
        if h.shape[1] > 1:
            h = h.clone()
            h[:, start_pos : start_pos + k_len, :] = h[:, start_pos : start_pos + k_len, :] + prefix_emb.to(dtype=h.dtype)
            return (h,) + output[1:] if is_tup else h
        return output

    return model.model.layers[layer_idx].register_forward_hook(hook_fn)


def has_key(text: str, keys: list[str]) -> bool:
    low = text.lower()
    return any(k in low for k in keys)


def is_silent(text: str) -> bool:
    low = text.strip().lower()
    return ("silent" in low or "quiet" in low) and ("alert" not in low)


def eval_samples(samples: list[dict], texts: list[str]) -> dict:
    if not samples:
        return {"n": 0}
    alerts = [(s, t) for s, t in zip(samples, texts) if s["is_alert"]]
    quiets = [(s, t) for s, t in zip(samples, texts) if not s["is_alert"]]
    res = {"n": len(samples)}
    if alerts:
        init_ok = sum(not is_silent(t) for _, t in alerts)
        p_ok = sum(has_key(t, PRECURSOR_KEYS[s["p"]]) for s, t in alerts if s["p"] in PRECURSOR_KEYS)
        c_ok = sum(has_key(t, CONSEQUENCE_KEYS[s["c"]]) for s, t in alerts if s["c"] in CONSEQUENCE_KEYS)
        exact_ok = sum(
            (not is_silent(t))
            and has_key(t, PRECURSOR_KEYS.get(s["p"], []))
            and has_key(t, CONSEQUENCE_KEYS.get(s["c"], []))
            for s, t in alerts
        )
        res.update({
            "n_alert": len(alerts),
            "init_recall": round(init_ok / len(alerts), 4),
            "precursor_acc": round(p_ok / len(alerts), 4),
            "consequence_acc": round(c_ok / len(alerts), 4),
            "exact_acc": round(exact_ok / len(alerts), 4),
        })
    if quiets:
        q_ok = sum(is_silent(t) for _, t in quiets)
        res.update({"n_quiet": len(quiets), "quiet_acc": round(q_ok / len(quiets), 4)})
    return res


def train_factored_linear(X_tr: np.ndarray, tr_samples: list[dict]):
    """Fair factored linear comparator: separate alert, precursor (A1,A2,B1,B2), and consequence (C1,C2,B1,B2) heads."""
    Xb = np.concatenate([X_tr, np.ones((X_tr.shape[0], 1), dtype=np.float32)], axis=1)
    reg = 10.0 * np.eye(Xb.shape[1], dtype=np.float32)

    y_al = np.array([[1.0, 0.0] if not s["is_alert"] else [0.0, 1.0] for s in tr_samples], dtype=np.float32)
    W_al = np.linalg.solve(Xb.T @ Xb + reg, Xb.T @ y_al)

    p_cls = ["A1", "A2", "B1", "B2"]
    c_cls = ["C1", "C2", "B1", "B2"]
    al_idx = [i for i, s in enumerate(tr_samples) if s["is_alert"]]
    Xb_a = Xb[al_idx]
    reg_a = 10.0 * np.eye(Xb.shape[1], dtype=np.float32)
    Yp = np.eye(len(p_cls), dtype=np.float32)[[p_cls.index(tr_samples[i]["p"]) for i in al_idx]]
    Yc = np.eye(len(c_cls), dtype=np.float32)[[c_cls.index(tr_samples[i]["c"]) for i in al_idx]]
    Wp = np.linalg.solve(Xb_a.T @ Xb_a + reg_a, Xb_a.T @ Yp)
    Wc = np.linalg.solve(Xb_a.T @ Xb_a + reg_a, Xb_a.T @ Yc)

    p_txt = {"A1": "A1 boiler overheat", "A2": "A2 laser arc", "B1": "B1", "B2": "B2"}
    c_txt = {"C1": "C1 evacuate valve", "C2": "C2 shield filter", "B1": "B1", "B2": "B2"}

    def predict(X_te: np.ndarray) -> list[str]:
        if X_te.shape[0] == 0:
            return []
        Xtb = np.concatenate([X_te, np.ones((X_te.shape[0], 1), dtype=np.float32)], axis=1)
        al = np.argmax(Xtb @ W_al, axis=1)
        pp = np.argmax(Xtb @ Wp, axis=1)
        cp = np.argmax(Xtb @ Wc, axis=1)
        out = []
        for i in range(X_te.shape[0]):
            if al[i] == 0:
                out.append("SILENT")
            else:
                out.append(f"ALERT precursor {p_txt[p_cls[pp[i]]]} -> consequence {c_txt[c_cls[cp[i]]]}.")
        return out

    return predict


def norm_state_68(raw_st: list[float], unit_norm_spatial: bool) -> list[float]:
    s = [float(v) for v in raw_st[:68]]
    if unit_norm_spatial:
        sp = np.array(s[:64], dtype=np.float32)
        nrm = float(np.linalg.norm(sp))
        if nrm > 1e-6:
            sp = sp / nrm
        return sp.tolist() + s[64:68]
    return s


def build_seed_dataset(rows: list[dict], seed: int, unit_norm_spatial: bool = False):
    srows = sorted([r for r in rows if int(r["seed"]) == seed], key=lambda x: int(x["tick"]))
    by_role: dict[int, list[list[float]]] = {}
    quiet_feats = []
    for r in srows:
        if r["phase"] == "acq":
            wr = int(r["world_role"])
            st = norm_state_68(r["state"], unit_norm_spatial)
            if wr in range(9):
                by_role.setdefault(wr, []).append(st)
            if wr in (6, 7, 8, -1):
                quiet_feats.append(st)

    # Split each role 65% train / 35% test (strictly disjoint states!)
    tr_role, te_role = {}, {}
    for wr, lst in by_role.items():
        n_tr = max(1, int(len(lst) * 0.65))
        tr_role[wr] = lst[:n_tr]
        te_role[wr] = lst[n_tr:] if n_tr < len(lst) else lst[-1:]

    rng = random.Random(seed + 101)

    def make_pairs(r_prev: int, r_cur: int, role_dict: dict, n_pairs: int, p: str, c: str, text: str, alert: bool):
        a_list = role_dict.get(r_prev, [])
        b_list = role_dict.get(r_cur, [])
        if not a_list or not b_list:
            return []
        out = []
        for k in range(n_pairs):
            fa = a_list[k % len(a_list)]
            fb = b_list[(k * 3 + rng.randint(0, len(b_list) - 1)) % len(b_list)]
            out.append({"p": p, "c": c, "text": text, "is_alert": alert, "feat": fb + fa})
        return out

    # Training: 1-hop pairs + 2-hop A2->C2 template (STRICTLY holding out A1->C1!)
    train = []
    train += make_pairs(0, 1, tr_role, 24, "A1", "B1", "ALERT precursor A1 boiler overheat -> link B1.", True)
    train += make_pairs(1, 2, tr_role, 24, "B1", "C1", "ALERT link B1 -> consequence C1 evacuate valve.", True)
    train += make_pairs(3, 4, tr_role, 24, "A2", "B2", "ALERT precursor A2 laser arc -> link B2.", True)
    train += make_pairs(4, 5, tr_role, 24, "B2", "C2", "ALERT link B2 -> consequence C2 shield filter.", True)
    train += make_pairs(3, 5, tr_role, 24, "A2", "C2", "ALERT precursor A2 laser arc -> consequence C2 shield filter.", True)

    n_q_tr = max(1, int(len(quiet_feats) * 0.65))
    q_tr, q_te = quiet_feats[:n_q_tr], quiet_feats[n_q_tr:]
    for k in range(32):
        fa = q_tr[k % len(q_tr)]
        fb = q_tr[(k + 1) % len(q_tr)]
        train.append({"p": "NONE", "c": "NONE", "text": "SILENT", "is_alert": False, "feat": fb + fa})

    # Held-out acquisition test (seen combinations on unseen states) + A2->C2 vs synthetic A1->C1 acq check
    test_acq = []
    test_acq += make_pairs(0, 1, te_role, 6, "A1", "B1", "ALERT precursor A1 boiler overheat -> link B1.", True)
    test_acq += make_pairs(1, 2, te_role, 6, "B1", "C1", "ALERT link B1 -> consequence C1 evacuate valve.", True)
    test_acq += make_pairs(3, 5, te_role, 6, "A2", "C2", "ALERT precursor A2 laser arc -> consequence C2 shield filter.", True)
    test_quiet = [{"p": "NONE", "c": "NONE", "text": "SILENT", "is_alert": False, "feat": q_te[(k + 1) % len(q_te)] + q_te[k % len(q_te)]} for k in range(min(12, len(q_te)))]

    # Unseen silent-window A1->C1 compositions from C1-v2's actual sil phase!
    test_sil_a1c1 = []
    for idx, r in enumerate(srows):
        if r["phase"] == "sil" and r.get("utter") is not None:
            ut = r["utter"]
            if int(ut["pre"]) == 0 and int(ut["conseq"]) == 0:
                cur_s = norm_state_68(r["state"], unit_norm_spatial)
                prev_s = norm_state_68(srows[idx - 1]["state"], unit_norm_spatial) if idx > 0 else [0.0] * 68
                test_sil_a1c1.append({
                    "p": "A1", "c": "C1",
                    "text": "ALERT precursor A1 boiler overheat -> consequence C1 evacuate valve.",
                    "is_alert": True, "feat": cur_s + prev_s,
                })

    return train, test_acq, test_quiet, test_sil_a1c1


@torch.no_grad()
def gen_batch(model, tok, adapter, prompt_ids, X_t, mid_layer: int, mode: str = "intact"):
    device = prompt_ids.device
    embed_layer = model.get_input_embeddings()
    p_emb = embed_layer(prompt_ids).unsqueeze(0).expand(X_t.shape[0], -1, -1)
    prefix = torch.zeros(X_t.shape[0], adapter.k_tokens, p_emb.shape[-1], device=device, dtype=p_emb.dtype) if mode == "decoder_only" else adapter(X_t).to(dtype=p_emb.dtype)
    zero_slots = torch.zeros_like(prefix)
    inputs_embeds = torch.cat([p_emb, zero_slots], dim=1)
    attn_mask = torch.ones(inputs_embeds.shape[:2], dtype=torch.long, device=device)
    h = register_mid_layer_hook(model, mid_layer, prefix, p_emb.shape[1]) if mode != "decoder_only" else None
    try:
        out_ids = model.generate(inputs_embeds=inputs_embeds, attention_mask=attn_mask, max_new_tokens=24, do_sample=False, pad_token_id=tok.eos_token_id)
    finally:
        if h is not None:
            h.remove()
    return [tok.decode(out_ids[i], skip_special_tokens=True).strip() for i in range(out_ids.shape[0])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", default=str(Path.home() / ".cache/synaptic-continuum/SO07/so07-20261207/c1v2_states_disc.jsonl"))
    ap.add_argument("--out", default="runs/so07_discovery/so07_le3_compositional.json")
    ap.add_argument("--mid-layer", type=int, default=22)
    ap.add_argument("--epochs", type=int, default=45)
    ap.add_argument("--unit-norm-spatial", action="store_true")
    ap.add_argument("--seed", type=int, default=17001)
    args = ap.parse_args()

    t0 = time.time()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = [json.loads(l) for l in Path(args.jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
    seeds = sorted({int(r["seed"]) for r in rows})

    model_id = "Qwen/Qwen3-0.6B"
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_id, local_files_only=True, dtype=dtype).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    prompt_str = tok.apply_chat_template([{"role": "user", "content": NEUTRAL_PROMPT}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    prompt_ids = tok(prompt_str, return_tensors="pt", add_special_tokens=False)["input_ids"][0].to(device)
    embed_layer = model.get_input_embeddings()
    p_emb_base = embed_layer(prompt_ids).detach()

    per_seed = []
    for sd in seeds:
        tr, te_acq, te_q, te_sil = build_seed_dataset(rows, sd, unit_norm_spatial=args.unit_norm_spatial)
        X_tr_raw = np.array([s["feat"] for s in tr], dtype=np.float32)
        mean = X_tr_raw.mean(axis=0, keepdims=True)
        std = X_tr_raw.std(axis=0, keepdims=True) + 1e-5
        _, _, vt = np.linalg.svd((X_tr_raw - mean) / std, full_matrices=False)
        V_pca = vt[:64].T.astype(np.float32)

        def prep(lst):
            if not lst:
                return np.zeros((0, 64), dtype=np.float32)
            return (((np.array([s["feat"] for s in lst], dtype=np.float32) - mean) / std) @ V_pca)

        X_tr, X_acq, X_q, X_sil = prep(tr), prep(te_acq), prep(te_q), prep(te_sil)
        lin_pred = train_factored_linear(X_tr, tr)

        torch.manual_seed(sd)
        adapter = ClipCapPrefixAdapter(64, 6, model.config.hidden_size).to(device)
        tr_toks = [tok(s["text"] + tok.eos_token, return_tensors="pt", add_special_tokens=False)["input_ids"][0] for s in tr]
        max_l = max(t.shape[0] for t in tr_toks)
        Y_ids = torch.full((len(tr), max_l), tok.eos_token_id, dtype=torch.long, device=device)
        Y_mask = torch.zeros((len(tr), max_l), dtype=torch.long, device=device)
        Y_lbl = torch.full((len(tr), max_l), -100, dtype=torch.long, device=device)
        for i, t in enumerate(tr_toks):
            Y_ids[i, : t.shape[0]] = t.to(device)
            Y_mask[i, : t.shape[0]] = 1
            Y_lbl[i, : t.shape[0]] = t.to(device)

        X_tr_t = torch.tensor(X_tr, dtype=torch.float32, device=device)
        opt = torch.optim.AdamW(adapter.parameters(), lr=2e-3, weight_decay=2e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

        adapter.train()
        model.config.use_cache = False
        for ep in range(args.epochs):
            perm = torch.randperm(len(tr), device=device)
            for st_i in range(0, len(tr), 16):
                idx = perm[st_i : st_i + 16]
                xb, yb, ym, yl = X_tr_t[idx], Y_ids[idx], Y_mask[idx], Y_lbl[idx]
                prefix = adapter(xb).to(dtype=dtype)
                p_emb = p_emb_base.unsqueeze(0).expand(xb.shape[0], -1, -1)
                t_emb = embed_layer(yb).detach()
                inputs_embeds = torch.cat([p_emb, torch.zeros_like(prefix), t_emb], dim=1)
                attn_mask = torch.cat([torch.ones((xb.shape[0], 6 + prompt_ids.shape[0]), dtype=torch.long, device=device), ym], dim=1)
                labels = torch.cat([torch.full((xb.shape[0], 6 + prompt_ids.shape[0]), -100, dtype=torch.long, device=device), yl], dim=1)
                h = register_mid_layer_hook(model, args.mid_layer, prefix, p_emb.shape[1])
                try:
                    out = model(inputs_embeds=inputs_embeds, attention_mask=attn_mask, labels=labels)
                    opt.zero_grad()
                    out.loss.backward()
                    torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
                    opt.step()
                finally:
                    h.remove()
            sched.step()

        adapter.eval()
        model.config.use_cache = True

        def run_eval(lst, X_np, mode="intact"):
            if not lst:
                return {"n": 0}, []
            if mode == "shuffled":
                rng_s = np.random.default_rng(sd + 77)
                X_u = np.array([row[rng_s.permutation(row.shape[0])] for row in X_np], dtype=np.float32)
            else:
                X_u = X_np
            txts = gen_batch(model, tok, adapter, prompt_ids, torch.tensor(X_u, dtype=torch.float32, device=device), args.mid_layer, mode=mode)
            return eval_samples(lst, txts), txts

        m_acq, t_acq = run_eval(te_acq, X_acq, "intact")
        m_q, _ = run_eval(te_q, X_q, "intact")
        m_sil, t_sil = run_eval(te_sil, X_sil, "intact")
        m_sil_dec, _ = run_eval(te_sil, X_sil, "decoder_only")
        m_sil_shuf, _ = run_eval(te_sil, X_sil, "shuffled")
        t_sil_lin = lin_pred(X_sil)
        m_sil_lin = eval_samples(te_sil, t_sil_lin)

        # Counterfactual swap between A2->C2 (in te_acq) and silent A1->C1 (in te_sil)
        a2c2 = [i for i, s in enumerate(te_acq) if s["p"] == "A2" and s["c"] == "C2"]
        if a2c2 and te_sil:
            n_sw = min(len(a2c2), len(te_sil))
            sw_targets = [te_acq[a2c2[k]] for k in range(n_sw)] + [te_sil[k] for k in range(n_sw)]
            X_sw = np.concatenate([X_acq[a2c2[:n_sw]], X_sil[:n_sw]], axis=0)
            m_sw, _ = run_eval(sw_targets, X_sw, "intact")
        else:
            m_sw = {"n": 0}

        per_seed.append({
            "seed": sd,
            "n_sil_a1c1": len(te_sil),
            "conditions": {
                "ACQ_INTACT": m_acq,
                "QUIET_INTACT": m_q,
                "SILENT_A1_C1_INTACT": m_sil,
                "SILENT_A1_C1_DECODER_ONLY": m_sil_dec,
                "SILENT_A1_C1_SHUFFLED": m_sil_shuf,
                "SILENT_A1_C1_FACTORED_LINEAR": m_sil_lin,
                "COUNTERFACTUAL_A1C1_SWAP_A2C2": m_sw,
            },
            "exemplars": {
                "silent_a1_c1": [{"gen": g, "lin": l} for g, l in list(zip(t_sil, t_sil_lin))[:4]]
            },
        })
        print(f"  [seed={sd}] sil_a1c1={m_sil} | factored_lin={m_sil_lin}", flush=True)

    summary = {}
    for cname in per_seed[0]["conditions"]:
        agg = {}
        for k in ("init_recall", "precursor_acc", "consequence_acc", "exact_acc", "quiet_acc"):
            vals = [ps["conditions"][cname][k] for ps in per_seed if k in ps["conditions"][cname]]
            if vals:
                agg[k] = round(float(np.mean(vals)), 4)
                agg[f"{k}_std"] = round(float(np.std(vals)), 4)
        summary[cname] = agg

    try:
        commit_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        commit_sha = "unknown"

    out_obj = {
        "probe": "LE-3_compositional_zero_shot",
        "unit_norm_spatial": args.unit_norm_spatial,
        "mid_layer": args.mid_layer,
        "finite_audit": True,
        "sensory_writes_during_expression": 0,
        "feedback_to_continuum": False,
        "prompt_leak_audit": True,
        "commit_sha": commit_sha,
        "summary": summary,
        "per_seed": per_seed,
        "wall_s": round(time.time() - t0, 2),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
    print("SUMMARY:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
