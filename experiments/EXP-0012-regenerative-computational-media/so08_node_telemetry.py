#!/usr/bin/env python3
"""
SO-08 3-Node Live Hardware Utilization Sampler (M5 Pro, Gamian RTX 4050, Lenobox Ryzen 5 PRO).

Samples every --interval seconds until SO08_DEADLINE.json heavy_cutoff_epoch,
appending compact JSONL telemetry to:
  ~/.cache/synaptic-continuum/SO08/node_telemetry.jsonl
"""

import argparse
import datetime
import json
import os
import subprocess
import sys
import time
from pathlib import Path

CAMPAIGN_DIR = Path.home() / ".cache" / "synaptic-continuum" / "SO08"
DEADLINE_FILE = CAMPAIGN_DIR / "SO08_DEADLINE.json"
TELEMETRY_FILE = CAMPAIGN_DIR / "node_telemetry.jsonl"
LEASE_DIR = Path.home() / ".cache" / "synaptic-continuum" / "leases"


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def read_lease_summary() -> dict:
    out = {}
    for node in ("m5_heavy", "gamian_cuda", "lenobox_cpu"):
        p = LEASE_DIR / f"{node}.lock"
        if p.exists():
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
                out[node] = f"{d.get('worker')}:{d.get('job')}"
            except Exception:
                out[node] = "HELD"
        else:
            out[node] = "FREE"
    return out


def sample_m5() -> dict:
    load1, load5, _ = os.getloadavg()
    try:
        r = subprocess.run(
            ["bash", "-c", "ps -A -o %cpu,command | grep -E 'so08_|exp0012_so08' | grep -v grep | grep -v node_telemetry | awk '{s+=$1; c+=1} END {printf \"%.1f %d\", s+0, c+0}'"],
            capture_output=True, text=True, timeout=4,
        )
        parts = r.stdout.strip().split()
        cpu_pct = float(parts[0]) if len(parts) >= 1 else 0.0
        procs = int(parts[1]) if len(parts) >= 2 else 0
    except Exception:
        cpu_pct, procs = -1.0, -1
    return {"reachable": True, "load1": round(load1, 2), "load5": round(load5, 2), "so08_cpu_pct": cpu_pct, "so08_procs": procs}


def sample_gamian() -> dict:
    cmd = (
        "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw "
        "--format=csv,noheader,nounits 2>/dev/null\n"
        "echo '---'\n"
        "cat /proc/loadavg 2>/dev/null\n"
        "echo '---'\n"
        "free -m 2>/dev/null | awk '/^Mem:/{print $3,$2}'\n"
    )
    try:
        r = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=4", "gamian", "bash -s"],
            input=cmd, capture_output=True, text=True, timeout=8,
        )
        if r.returncode != 0:
            return {"reachable": False}
        sections = [s.strip() for s in r.stdout.split("---")]
        gpu = [x.strip() for x in sections[0].split(",")] if sections and sections[0] else []
        load = sections[1].split() if len(sections) > 1 and sections[1] else []
        mem = sections[2].split() if len(sections) > 2 and sections[2] else []
        return {
            "reachable": True,
            "gpu_util_pct": float(gpu[0]) if len(gpu) >= 1 else None,
            "vram_used_mb": float(gpu[1]) if len(gpu) >= 2 else None,
            "vram_total_mb": float(gpu[2]) if len(gpu) >= 3 else None,
            "gpu_temp_c": float(gpu[3]) if len(gpu) >= 4 else None,
            "gpu_power_w": float(gpu[4]) if len(gpu) >= 5 and gpu[4] not in ("N/A", "[N/A]") else None,
            "load1": float(load[0]) if len(load) >= 1 else None,
            "ram_used_mb": int(mem[0]) if len(mem) >= 1 else None,
            "ram_total_mb": int(mem[1]) if len(mem) >= 2 else None,
        }
    except Exception:
        return {"reachable": False}


def sample_lenobox() -> dict:
    cmd = (
        "cat /proc/loadavg 2>/dev/null\n"
        "echo '---'\n"
        "free -m 2>/dev/null | awk '/^Mem:/{print $3,$2}'\n"
        "echo '---'\n"
        "ps -eo pcpu,args | grep -E 'so08_|exp0012_so08' | grep -v grep | awk '{s+=$1; c+=1} END {printf \"%.1f %d\", s+0, c+0}'\n"
    )
    try:
        r = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=4", "lenobox", "bash -s"],
            input=cmd, capture_output=True, text=True, timeout=8,
        )
        if r.returncode != 0:
            return {"reachable": False}
        sections = [s.strip() for s in r.stdout.split("---")]
        load = sections[0].split() if len(sections) > 0 and sections[0] else []
        mem = sections[1].split() if len(sections) > 1 and sections[1] else []
        procs = sections[2].split() if len(sections) > 2 and sections[2] else []
        return {
            "reachable": True,
            "load1": float(load[0]) if len(load) >= 1 else None,
            "load5": float(load[1]) if len(load) >= 2 else None,
            "ram_used_mb": int(mem[0]) if len(mem) >= 1 else None,
            "ram_total_mb": int(mem[1]) if len(mem) >= 2 else None,
            "so08_cpu_pct": float(procs[0]) if len(procs) >= 1 else 0.0,
            "so08_procs": int(procs[1]) if len(procs) >= 2 else 0,
        }
    except Exception:
        return {"reachable": False}


def take_one_sample() -> dict:
    rec = {
        "ts_utc": utc_now(),
        "ts_unix": round(time.time(), 1),
        "leases": read_lease_summary(),
        "m5_pro": sample_m5(),
        "gamian": sample_gamian(),
        "lenobox": sample_lenobox(),
    }
    TELEMETRY_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(TELEMETRY_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    return rec


def get_heavy_cutoff_epoch(cfg: dict) -> float:
    if "heavy_cutoff_epoch" in cfg:
        return float(cfg["heavy_cutoff_epoch"])
    if "heavy_cutoff_unix" in cfg:
        return float(cfg["heavy_cutoff_unix"])
    raise KeyError("Deadline config missing heavy_cutoff_epoch / heavy_cutoff_unix")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--interval", type=int, default=60)
    ap.add_argument("--once", action="store_true")
    args = ap.parse_args()

    cfg = json.loads(DEADLINE_FILE.read_text(encoding="utf-8"))
    cutoff = get_heavy_cutoff_epoch(cfg)
    if args.once:
        print(json.dumps(take_one_sample(), indent=2))
        return 0

    while time.time() < cutoff:
        take_one_sample()
        rem = cutoff - time.time()
        if rem <= 0:
            break
        time.sleep(min(args.interval, max(1.0, rem)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
