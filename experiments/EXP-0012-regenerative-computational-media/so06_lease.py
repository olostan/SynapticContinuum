#!/usr/bin/env python3
"""
SO-06 3-Node Compute Lease Manager (m5_heavy, gamian_cuda, lenobox_cpu).

Prevents multi-job contention on any single machine while enabling workers to
autonomously pick the first free machine across M5 Pro, Gamian (RTX 4050),
and Lenobox (Ryzen 5 PRO 12T / 28 GiB RAM).

Lock directory (outside repo): ~/.cache/synaptic-continuum/SO06/leases/
"""

import argparse
import datetime
import json
import os
import subprocess
import sys
import time
from pathlib import Path

LEASE_DIR = Path.home() / ".cache" / "synaptic-continuum" / "SO06" / "leases"
LEDGER_PATH = Path.home() / ".cache" / "synaptic-continuum" / "SO06" / "so06-20261207" / "node_utilization_ledger.jsonl"
VALID_NODES = ("m5_heavy", "gamian_cuda", "lenobox_cpu")


def append_ledger(event: dict) -> None:
    try:
        LEDGER_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(LEDGER_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(event) + "\n")
    except OSError:
        pass


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def lock_path(node: str) -> Path:
    return LEASE_DIR / f"{node}.lock"


def read_lease(node: str) -> dict | None:
    p = lock_path(node)
    if not p.exists():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {"node": node, "corrupt": True}
    # Auto-reap dead holder PID (for local wrapper PIDs) or expired lease (> 4h)
    holder_pid = int(data.get("holder_pid", 0) or 0)
    acquired_unix = float(data.get("acquired_unix", 0) or 0)
    stale = False
    if holder_pid > 0 and not pid_alive(holder_pid):
        stale = True
    if acquired_unix > 0 and (time.time() - acquired_unix) > 4 * 3600:
        stale = True
    if stale:
        try:
            p.unlink()
        except OSError:
            pass
        return None
    return data


def try_acquire(node: str, worker: str, job: str, holder_pid: int) -> bool:
    LEASE_DIR.mkdir(parents=True, exist_ok=True)
    if (LEASE_DIR / f"{node}.PAUSED").exists():
        return False
    # Trigger stale reap check first
    read_lease(node)
    p = lock_path(node)
    payload = {
        "node": node,
        "worker": worker,
        "job": job,
        "holder_pid": holder_pid,
        "acquired_unix": time.time(),
        "acquired_utc": utc_now(),
    }
    try:
        fd = os.open(str(p), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError:
        return False
    try:
        os.write(fd, json.dumps(payload, indent=2).encode("utf-8"))
    finally:
        os.close(fd)
    append_ledger({"event": "ACQUIRE", **payload})
    return True


def release_node(node: str, worker: str | None = None, force: bool = False, exit_code: int | None = None) -> bool:
    p = lock_path(node)
    if not p.exists():
        return True
    data = read_lease(node)
    if not force and worker:
        if data and data.get("worker") != worker:
            print(
                f"Refusing to release {node}: held by {data.get('worker')}, not {worker}",
                file=sys.stderr,
            )
            return False
    elapsed = None
    if data and data.get("acquired_unix"):
        elapsed = round(time.time() - float(data["acquired_unix"]), 3)
    try:
        p.unlink()
    except FileNotFoundError:
        pass
    append_ledger({
        "event": "RELEASE",
        "node": node,
        "worker": (data or {}).get("worker", worker),
        "job": (data or {}).get("job", ""),
        "elapsed_sec": elapsed,
        "exit_code": exit_code,
        "released_unix": time.time(),
        "released_utc": utc_now(),
    })
    return True


def cmd_status() -> int:
    LEASE_DIR.mkdir(parents=True, exist_ok=True)
    out = {}
    for node in VALID_NODES:
        data = read_lease(node)
        if data is None:
            out[node] = {"state": "FREE"}
        else:
            elapsed = round(time.time() - float(data.get("acquired_unix", time.time())), 1)
            out[node] = {
                "state": "HELD",
                "worker": data.get("worker"),
                "job": data.get("job"),
                "holder_pid": data.get("holder_pid"),
                "elapsed_sec": elapsed,
            }
    print(json.dumps(out, indent=2))
    return 0


def cmd_pick(prefer: list[str], worker: str, job: str, wait: bool, poll: float) -> int:
    for n in prefer:
        if n not in VALID_NODES:
            print(f"Invalid node: {n}. Valid: {VALID_NODES}", file=sys.stderr)
            return 2
    while True:
        for n in prefer:
            if try_acquire(n, worker, job, os.getppid()):
                print(n)
                return 0
        if not wait:
            return 1
        time.sleep(poll)


def cmd_run(prefer: list[str], worker: str, job: str, wait: bool, poll: float, cmd: list[str]) -> int:
    for n in prefer:
        if n not in VALID_NODES:
            print(f"Invalid node: {n}. Valid: {VALID_NODES}", file=sys.stderr)
            return 2
    acquired = None
    while acquired is None:
        for n in prefer:
            if try_acquire(n, worker, job, os.getpid()):
                acquired = n
                break
        if acquired is None:
            if not wait:
                print(f"All preferred nodes busy: {prefer}", file=sys.stderr)
                return 75
            time.sleep(poll)
    rc = 1
    try:
        env = os.environ.copy()
        env["SO06_LEASE_NODE"] = acquired
        rc = subprocess.call(cmd, env=env)
        return rc
    finally:
        release_node(acquired, worker=worker, force=True, exit_code=rc)


def main() -> int:
    ap = argparse.ArgumentParser(description="SO-06 3-Node Compute Lease Manager")
    sub = ap.add_subparsers(dest="sub", required=True)

    sub.add_parser("status", help="Show FREE/HELD state for all 3 nodes")

    p_acq = sub.add_parser("acquire", help="Acquire a specific node lease")
    p_acq.add_argument("--node", required=True, choices=VALID_NODES)
    p_acq.add_argument("--worker", required=True)
    p_acq.add_argument("--job", required=True)
    p_acq.add_argument("--wait", action="store_true")
    p_acq.add_argument("--poll", type=float, default=2.0)

    p_pick = sub.add_parser("pick", help="Acquire first free node from --prefer list")
    p_pick.add_argument("--prefer", required=True, help="Comma-separated node list, e.g. m5_heavy,lenobox_cpu")
    p_pick.add_argument("--worker", required=True)
    p_pick.add_argument("--job", required=True)
    p_pick.add_argument("--wait", action="store_true")
    p_pick.add_argument("--poll", type=float, default=2.0)

    p_rel = sub.add_parser("release", help="Release a node lease")
    p_rel.add_argument("--node", required=True, choices=VALID_NODES)
    p_rel.add_argument("--worker", default=None)
    p_rel.add_argument("--force", action="store_true")

    p_run = sub.add_parser("run", help="Acquire node lease, run command, always release on exit")
    p_run.add_argument("--prefer", required=True, help="Comma-separated node list")
    p_run.add_argument("--worker", required=True)
    p_run.add_argument("--job", required=True)
    p_run.add_argument("--wait", action="store_true", default=True)
    p_run.add_argument("--no-wait", dest="wait", action="store_false")
    p_run.add_argument("--poll", type=float, default=2.0)
    p_run.add_argument("cmd", nargs=argparse.REMAINDER)

    args = ap.parse_args()
    if args.sub == "status":
        return cmd_status()
    if args.sub == "acquire":
        return cmd_pick([args.node], args.worker, args.job, args.wait, args.poll)
    if args.sub == "pick":
        return cmd_pick([x.strip() for x in args.prefer.split(",") if x.strip()], args.worker, args.job, args.wait, args.poll)
    if args.sub == "release":
        return 0 if release_node(args.node, worker=args.worker, force=args.force) else 1
    if args.sub == "run":
        cmd = args.cmd
        if cmd and cmd[0] == "--":
            cmd = cmd[1:]
        if not cmd:
            ap.error("Command required after --")
        return cmd_run([x.strip() for x in args.prefer.split(",") if x.strip()], args.worker, args.job, args.wait, args.poll, cmd)
    return 0


if __name__ == "__main__":
    sys.exit(main())
