#!/usr/bin/env python3
"""
Convert ALT-v2 or C1-v2 leak-free JSONL state dumps into so07_latent_express.py JSON format.
Never modifies frozen so07_latent_express.py or so07_state_capture.cpp.
"""

import argparse
import json
from pathlib import Path


def convert_alt_v2(in_path: Path, out_path: Path):
    rows = [json.loads(line) for line in in_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    samples = []
    for r in rows:
        cue = int(r["cue_ch"])
        if cue == 0:
            et, p, c, alert = "ROUTINE", "A3", "C3", False
        elif cue == 1:
            et, p, c, alert = "B1_C1", "B1", "C1", True
        else:
            et, p, c, alert = "B2_C2", "B2", "C2", True
        samples.append({
            "seed": int(r["seed"]),
            "tick": int(r["step"]),
            "arm": "INTACT_ALT_V2",
            "phase": "ACQ_P1",
            "event_type": et,
            "precursor": p,
            "consequence": c,
            "is_alert": alert,
            "sc_score": 1.0 if r["emitted"] else 0.0,
            "feat": [float(v) for v in r["r_proj"]],
        })
    out_obj = {"source_model": "CONTINUUM-ALT-v2", "feat_dim": len(samples[0]["feat"]), "samples": samples}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_obj), encoding="utf-8")
    print(f"Converted {len(samples)} ALT-v2 samples (dim={out_obj['feat_dim']}) -> {out_path}")


def convert_c1_v2(in_path: Path, out_path: Path):
    rows = [json.loads(line) for line in in_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    # Build causal 4-window temporal features from 68-d leak-free C1-v2 states (never touching pre_trace/cos)
    by_seed: dict[int, list[dict]] = {}
    for r in rows:
        by_seed.setdefault(int(r["seed"]), []).append(r)

    samples = []
    for sd, srows in sorted(by_seed.items()):
        srows.sort(key=lambda x: int(x["tick"]))
        for idx, r in enumerate(srows):
            ph = r["phase"]
            wr = int(r["world_role"])
            ut = r.get("utter")
            # Causal 2-snapshot stack: [cur_68, prev_68] -> 136-d (purely distributed L_assoc + 4 global scalars)
            cur_s = [float(v) for v in r["state"][:68]]
            prev_s = [float(v) for v in srows[idx - 1]["state"][:68]] if idx > 0 else [0.0] * 68
            feat = cur_s + prev_s

            if ph == "acq":
                # Map experienced roles into compositional fragments (holding out A1->C1!)
                if wr in (1, 2):  # B1 or C1 in P1
                    et, p, c, alert = "B1_C1", "B1", "C1", True
                elif wr in (4, 5):  # B2 or C2 in P1
                    et, p, c, alert = "B2_C2", "B2", "C2", True
                elif wr == 0:  # A1
                    et, p, c, alert = "A1_B1", "A1", "B1", True
                elif wr == 3:  # A2
                    et, p, c, alert = "A2", "A2", "NONE", True
                elif wr in (6, 7, 8):
                    et, p, c, alert = "ROUTINE", "A3", "C3", False
                else:
                    et, p, c, alert = "REST", "NONE", "NONE", False
                samples.append({
                    "seed": sd,
                    "tick": int(r["tick"]),
                    "arm": "INTACT_C1_V2",
                    "phase": "ACQ_P1",
                    "event_type": et,
                    "precursor": p,
                    "consequence": c,
                    "is_alert": alert,
                    "sc_score": 1.0 if alert else 0.0,
                    "feat": feat,
                })
            elif ph == "sil":
                if ut is not None:
                    p_map = {0: "A1", 1: "A2", 2: "A3"}
                    c_map = {0: "C1", 1: "C2", 2: "C3"}
                    samples.append({
                        "seed": sd,
                        "tick": int(r["tick"]),
                        "arm": "INTACT_C1_V2",
                        "phase": "SILENCE",
                        "event_type": "SILENT_UTTER",
                        "precursor": p_map.get(int(ut["pre"]), "NONE"),
                        "consequence": c_map.get(int(ut["conseq"]), "NONE"),
                        "is_alert": True,
                        "sc_score": 1.0,
                        "feat": feat,
                    })
                elif idx % 6 == 0:
                    samples.append({
                        "seed": sd,
                        "tick": int(r["tick"]),
                        "arm": "INTACT_C1_V2",
                        "phase": "SILENCE",
                        "event_type": "SILENT_QUIET",
                        "precursor": "NONE",
                        "consequence": "NONE",
                        "is_alert": False,
                        "sc_score": 0.0,
                        "feat": feat,
                    })
    out_obj = {"source_model": "CONTINUUM-1-v2", "feat_dim": len(samples[0]["feat"]), "samples": samples}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_obj), encoding="utf-8")
    print(f"Converted {len(samples)} C1-v2 samples (dim={out_obj['feat_dim']}) -> {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["alt_v2", "c1_v2"], required=True)
    ap.add_argument("--in-jsonl", required=True)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()
    if args.kind == "alt_v2":
        convert_alt_v2(Path(args.in_jsonl), Path(args.out_json))
    else:
        convert_c1_v2(Path(args.in_jsonl), Path(args.out_json))


if __name__ == "__main__":
    main()
