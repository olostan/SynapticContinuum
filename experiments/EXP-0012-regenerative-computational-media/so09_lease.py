#!/usr/bin/env python3
"""
SO-09 3-Node Compute Lease Manager (m5_heavy, gamian_cuda, lenobox_cpu).

Preserves so07_lease.py untouched.
  1. Shared physical-node lock dir (~/.cache/synaptic-continuum/leases/) so
     exclusive locks hold across campaigns without contention.
  2. Fresh SO-09 ledger (~/.cache/synaptic-continuum/SO09/node_utilization_ledger.jsonl).
  3. Remote-aware leases (--remote-host / --remote-run-dir): never reaped merely
     because a local submitter PID exited, and never TTL-reaped while a remote
     run PID is still alive. Reconciles remote PID liveness before any reap.
  4. Exports SO09_LEASE_NODE to child processes in `run`.
"""

import argparse
import datetime
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

LEASE_DIR = Path.home() / ".cache" / "synaptic-continuum" / "leases"
LEDGER_PATH = Path.home() / ".cache" / "synaptic-continuum" / "SO09" / "node_utilization_ledger.jsonl"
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


def remote_job_alive(remote_host: str, remote_run_dir: str) -> bool | None:
    """Return True if remote run.pid is alive, False if confirmed dead, None if unreachable."""
    script = (
        f"if [ -f {shlex.quote(remote_run_dir + '/run.pid')} ]; then "
        f"PID=$(cat {shlex.quote(remote_run_dir + '/run.pid')}); "
        f"kill -0 \"$PID\" 2>/dev/null && echo ALIVE || echo DEAD; "
        f"else echo NO_PID; fi"
    )
    try:
        r = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", remote_host, "bash", "-l", "-s"],
            input=script, capture_output=True, text=True, timeout=10,
        )
        if r.returncode != 0:
            return None
        out = r.stdout.strip()
        if out == "ALIVE":
            return True
        if out in ("DEAD", "NO_PID"):
            return False
        return None
    except Exception:
        return None


def lock_path(node: str) -> Path:
    return LEASE_DIR / f"{node}.lock"


def read_lease(node: str, check_remote: bool = False) -> dict | None:
    p = lock_path(node)
    if not p.exists():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {"node": node, "corrupt": True}

    remote_host = data.get("remote_host")
    remote_run_dir = data.get("remote_run_dir")
    if remote_host and remote_run_dir:
        # Remote detached lease: NEVER reap based on local PID or blind TTL.
        # Only report remote liveness if requested; release must be explicit after reconciliation/fetch/cancel.
        if check_remote:
            data["_remote_alive"] = remote_job_alive(remote_host, remote_run_dir)
        return data

    # Local lease: auto-reap dead local holder PID (only when holder_pid > 0 and not detached)
    holder_pid = int(data.get("holder_pid", 0) or 0)
    if holder_pid > 0 and not pid_alive(holder_pid):
        try:
            p.unlink()
            append_ledger({
                "event": "REAP_DEAD_LOCAL",
                "campaign": "SO-09",
                "node": node,
                "worker": data.get("worker"),
                "job": data.get("job"),
                "holder_pid": holder_pid,
                "ts_utc": utc_now(),
            })
        except OSError:
            pass
        return None
    return data


def try_acquire(
    node: str,
    worker: str,
    job: str,
    holder_pid: int,
    remote_host: str | None = None,
    remote_run_dir: str | None = None,
) -> bool:
    LEASE_DIR.mkdir(parents=True, exist_ok=True)
    if (LEASE_DIR / f"{node}.PAUSED").exists():
        return False
    read_lease(node)
    p = lock_path(node)
    payload = {
        "campaign": "SO-09",
        "node": node,
        "worker": worker,
        "job": job,
        "holder_pid": 0 if (remote_host and remote_run_dir) else holder_pid,
        "remote_host": remote_host,
        "remote_run_dir": remote_run_dir,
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


def update_lease_remote(node: str, worker: str, remote_host: str, remote_run_dir: str) -> bool:
    p = lock_path(node)
    if not p.exists():
        return False
    data = json.loads(p.read_text(encoding="utf-8"))
    if data.get("worker") != worker:
        return False
    data["remote_host"] = remote_host
    data["remote_run_dir"] = remote_run_dir
    data["holder_pid"] = 0
    tmp = p.with_suffix(".lock.tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(p)
    append_ledger({
        "event": "ATTACH_REMOTE",
        "campaign": "SO-09",
        "node": node,
        "worker": worker,
        "remote_host": remote_host,
        "remote_run_dir": remote_run_dir,
        "ts_utc": utc_now(),
    })
    return True


def release_node(node: str, worker: str | None = None, force: bool = False, exit_code: int | None = None) -> bool:
    p = lock_path(node)
    if not p.exists():
        return True
    data = read_lease(node, check_remote=not force)
    if not force and worker:
        if data and data.get("worker") != worker:
            print(f"Refusing to release {node}: held by {data.get('worker')}, not {worker}", file=sys.stderr)
            return False
    if not force and data and data.get("_remote_alive") is True:
        print(
            f"Refusing to release {node}: remote job {data.get('remote_run_dir')} on {data.get('remote_host')} is still ALIVE. Cancel or wait first.",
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
        "campaign": "SO-09",
        "node": node,
        "worker": (data or {}).get("worker", worker),
        "job": (data or {}).get("job", ""),
        "remote_run_dir": (data or {}).get("remote_run_dir"),
        "elapsed_sec": elapsed,
        "exit_code": exit_code,
        "released_unix": time.time(),
        "released_utc": utc_now(),
    })
    return True


def cmd_status(check_remote: bool = False) -> int:
    LEASE_DIR.mkdir(parents=True, exist_ok=True)
    out = {}
    for node in VALID_NODES:
        data = read_lease(node, check_remote=check_remote)
        if data is None:
            out[node] = {"state": "FREE"}
        else:
            elapsed = round(time.time() - float(data.get("acquired_unix", time.time())), 1)
            entry = {
                "state": "HELD",
                "campaign": data.get("campaign", "unknown"),
                "worker": data.get("worker"),
                "job": data.get("job"),
                "holder_pid": data.get("holder_pid"),
                "elapsed_sec": elapsed,
            }
            if data.get("remote_host"):
                entry["remote_host"] = data.get("remote_host")
                entry["remote_run_dir"] = data.get("remote_run_dir")
                if "_remote_alive" in data:
                    entry["remote_alive"] = data["_remote_alive"]
            out[node] = entry
    print(json.dumps(out, indent=2))
    return 0


def cmd_pick(prefer: list[str], worker: str, job: str, wait: bool, poll: float, remote_host: str | None, remote_run_dir: str | None) -> int:
    for n in prefer:
        if n not in VALID_NODES:
            print(f"Invalid node: {n}. Valid: {VALID_NODES}", file=sys.stderr)
            return 2
    while True:
        for n in prefer:
            if try_acquire(n, worker, job, os.getppid(), remote_host=remote_host, remote_run_dir=remote_run_dir):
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
        env["SO09_LEASE_NODE"] = acquired
        rc = subprocess.call(cmd, env=env)
        return rc
    finally:
        release_node(acquired, worker=worker, force=True, exit_code=rc)


def main() -> int:
    ap = argparse.ArgumentParser(description="SO-09 3-Node Compute Lease Manager")
    sub = ap.add_subparsers(dest="sub", required=True)

    p_st = sub.add_parser("status", help="Show FREE/HELD state for all 3 nodes")
    p_st.add_argument("--check-remote", action="store_true")

    p_acq = sub.add_parser("acquire", help="Acquire a specific node lease")
    p_acq.add_argument("--node", required=True, choices=VALID_NODES)
    p_acq.add_argument("--worker", required=True)
    p_acq.add_argument("--job", required=True)
    p_acq.add_argument("--remote-host", default=None)
    p_acq.add_argument("--remote-run-dir", default=None)
    p_acq.add_argument("--wait", action="store_true")
    p_acq.add_argument("--poll", type=float, default=2.0)

    p_pick = sub.add_parser("pick", help="Acquire first free node from --prefer list")
    p_pick.add_argument("--prefer", required=True)
    p_pick.add_argument("--worker", required=True)
    p_pick.add_argument("--job", required=True)
    p_pick.add_argument("--remote-host", default=None)
    p_pick.add_argument("--remote-run-dir", default=None)
    p_pick.add_argument("--wait", action="store_true")
    p_pick.add_argument("--poll", type=float, default=2.0)

    p_rel = sub.add_parser("release", help="Release a node lease")
    p_rel.add_argument("--node", required=True, choices=VALID_NODES)
    p_rel.add_argument("--worker", default=None)
    p_rel.add_argument("--force", action="store_true")
    p_rel.add_argument("--exit-code", type=int, default=None)

    p_run = sub.add_parser("run", help="Acquire node lease, run command, always release on exit")
    p_run.add_argument("--prefer", required=True)
    p_run.add_argument("--worker", required=True)
    p_run.add_argument("--job", required=True)
    p_run.add_argument("--wait", action="store_true", default=True)
    p_run.add_argument("--no-wait", dest="wait", action="store_false")
    p_run.add_argument("--poll", type=float, default=2.0)
    p_run.add_argument("cmd", nargs=argparse.REMAINDER)

    args = ap.parse_args()
    if args.sub == "status":
        return cmd_status(check_remote=args.check_remote)
    if args.sub == "acquire":
        return cmd_pick([args.node], args.worker, args.job, args.wait, args.poll, args.remote_host, args.remote_run_dir)
    if args.sub == "pick":
        return cmd_pick([x.strip() for x in args.prefer.split(",") if x.strip()], args.worker, args.job, args.wait, args.poll, args.remote_host, args.remote_run_dir)
    if args.sub == "release":
        return 0 if release_node(args.node, worker=args.worker, force=args.force, exit_code=args.exit_code) else 1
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
