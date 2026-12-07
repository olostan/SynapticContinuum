#!/usr/bin/env python3
"""
SO-05 Global Absolute-Deadline Watchdog & Admission Controller.

Enforces:
  1. Single global absolute heavy-execution cutoff (start + 360 min) anchored
     in SO05_DEADLINE.json, tracked with monotonic clock delta from launch.
  2. Admission control: refuses to launch if estimated_sec > remaining - reserve.
  3. Process-group isolation (os.setsid) and guaranteed descendant termination
     (SIGTERM -> 3s grace -> SIGKILL to -pgid) on global cutoff OR per-job cap.
  4. Fail-closed partial-output invalidation: if timed out or killed, renames
     declared --output to <output>.INVALID_PARTIAL and writes a companion
     <output>.INVALID_TIMEOUT.json record so partial output is never mistaken
     for valid evidence.
"""

import argparse
import datetime
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

DEFAULT_DEADLINE_FILE = Path(__file__).resolve().parent / "SO05_DEADLINE.json"


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def load_deadline(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def kill_process_group(pgid: int, proc: subprocess.Popen | None = None, grace_sec: float = 3.0) -> None:
    try:
        os.killpg(pgid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        return
    t0 = time.monotonic()
    while time.monotonic() - t0 < grace_sec:
        if proc is not None and proc.poll() is not None:
            # Main process exited; still send SIGKILL to clean up any lingering descendants
            break
        try:
            os.killpg(pgid, 0)
        except (ProcessLookupError, PermissionError):
            return
        time.sleep(0.05)
    try:
        os.killpg(pgid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def mark_invalid_outputs(outputs: list[str], reason: str, meta: dict) -> None:
    for out in outputs:
        p = Path(out)
        if p.exists():
            invalid_p = p.with_name(p.name + ".INVALID_PARTIAL")
            try:
                p.rename(invalid_p)
            except OSError:
                pass
        marker = p.with_name(p.name + ".INVALID_TIMEOUT.json")
        marker.parent.mkdir(parents=True, exist_ok=True)
        payload = dict(meta)
        payload["invalidated_output"] = str(p)
        payload["reason"] = reason
        payload["invalidated_at_utc"] = utc_now()
        with open(marker, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)


def run_guarded(args: argparse.Namespace, cmd: list[str]) -> int:
    cfg = load_deadline(Path(args.deadline_file))
    now_wall = time.time()
    now_mono = time.monotonic()

    if args.override_cutoff_sec is not None:
        global_cutoff_wall = now_wall + args.override_cutoff_sec
    else:
        global_cutoff_wall = float(cfg["heavy_cutoff_epoch"])

    remaining_global = global_cutoff_wall - now_wall
    reserve = float(args.reserve_sec if args.reserve_sec is not None else cfg.get("default_reserve_sec", 300))
    admissible = remaining_global - reserve

    meta = {
        "job_name": args.name,
        "cmd": cmd,
        "launched_at_utc": utc_now(),
        "remaining_global_sec_at_launch": round(remaining_global, 3),
        "reserve_sec": reserve,
        "estimated_sec": args.est_sec,
        "max_wall_sec": args.max_wall,
    }

    if remaining_global <= 0:
        meta["status"] = "ADMISSION_DENIED_PAST_CUTOFF"
        print(json.dumps(meta), file=sys.stderr)
        mark_invalid_outputs(args.output, "ADMISSION_DENIED_PAST_CUTOFF", meta)
        return 125

    if args.est_sec > admissible:
        meta["status"] = "ADMISSION_DENIED_INSUFFICIENT_BUDGET"
        meta["admissible_sec"] = round(admissible, 3)
        print(json.dumps(meta), file=sys.stderr)
        mark_invalid_outputs(args.output, "ADMISSION_DENIED_INSUFFICIENT_BUDGET", meta)
        return 125

    effective_budget = remaining_global
    if args.max_wall is not None and args.max_wall > 0:
        effective_budget = min(effective_budget, float(args.max_wall))

    mono_deadline = now_mono + effective_budget

    proc = subprocess.Popen(
        cmd,
        start_new_session=True,
    )
    pgid = os.getpgid(proc.pid)

    timed_out_reason = None
    try:
        while True:
            rc = proc.poll()
            if rc is not None:
                break
            rem = mono_deadline - time.monotonic()
            if rem <= 0:
                if args.max_wall is not None and effective_budget == float(args.max_wall) and (global_cutoff_wall - time.time()) > 1.0:
                    timed_out_reason = "PER_JOB_MAX_WALL_EXCEEDED"
                else:
                    timed_out_reason = "GLOBAL_ABSOLUTE_DEADLINE_EXCEEDED"
                kill_process_group(pgid, proc=proc, grace_sec=args.grace_sec)
                try:
                    proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    pass
                break
            time.sleep(min(0.25, max(0.02, rem)))
    except KeyboardInterrupt:
        timed_out_reason = "INTERRUPTED"
        kill_process_group(pgid, proc=proc, grace_sec=1.0)
        proc.wait(timeout=5.0)

    elapsed = time.monotonic() - now_mono
    meta["elapsed_sec"] = round(elapsed, 3)
    meta["finished_at_utc"] = utc_now()
    meta["remaining_global_sec_at_finish"] = round(global_cutoff_wall - time.time(), 3)

    if timed_out_reason is not None:
        meta["status"] = timed_out_reason
        mark_invalid_outputs(args.output, timed_out_reason, meta)
        print(json.dumps(meta), file=sys.stderr)
        return 124

    rc = proc.returncode
    meta["status"] = "OK" if rc == 0 else f"EXIT_{rc}"
    if args.audit_log:
        ap = Path(args.audit_log)
        ap.parent.mkdir(parents=True, exist_ok=True)
        with open(ap, "a", encoding="utf-8") as f:
            f.write(json.dumps(meta) + "\n")
    return rc


def self_test() -> int:
    """Verify descendant kill + partial output invalidation + admission denial."""
    import tempfile

    with tempfile.TemporaryDirectory(prefix="so05_wd_test_") as td:
        td_path = Path(td)
        pid_file = td_path / "child.pid"
        out_file = td_path / "partial_result.json"

        # 1. Test subprocess tree kill + invalidation on 1.5s deadline
        script = (
            f"python3 -c \"import os, subprocess, time; "
            f"open('{out_file}', 'w').write('{{\\\"partial\\\": true}}'); "
            f"c = subprocess.Popen(['sleep', '30']); "
            f"open('{pid_file}', 'w').write(str(c.pid)); "
            f"time.sleep(30)\""
        )
        t0 = time.monotonic()
        r1 = subprocess.run(
            [
                sys.executable,
                __file__,
                "--name", "selftest_tree",
                "--override-cutoff-sec", "1.5",
                "--reserve-sec", "0",
                "--est-sec", "0.5",
                "--grace-sec", "0.5",
                "--output", str(out_file),
                "--",
                "bash", "-c", script,
            ],
            capture_output=True,
            text=True,
        )
        dt = time.monotonic() - t0
        assert r1.returncode == 124, f"Expected rc=124, got {r1.returncode}: {r1.stderr}"
        assert pid_file.exists(), "Child PID file not written"
        child_pid = int(pid_file.read_text().strip())
        # Verify descendant is dead
        time.sleep(0.2)
        alive = True
        try:
            os.kill(child_pid, 0)
        except ProcessLookupError:
            alive = False
        assert not alive, f"Descendant PID {child_pid} survived watchdog kill!"
        assert not out_file.exists(), "Partial output file was not moved/invalidated!"
        assert (td_path / "partial_result.json.INVALID_PARTIAL").exists(), "Missing .INVALID_PARTIAL"
        assert (td_path / "partial_result.json.INVALID_TIMEOUT.json").exists(), "Missing .INVALID_TIMEOUT.json"

        # 2. Test admission control denial
        out2 = td_path / "denied.json"
        r2 = subprocess.run(
            [
                sys.executable,
                __file__,
                "--name", "selftest_admit",
                "--override-cutoff-sec", "10.0",
                "--reserve-sec", "5.0",
                "--est-sec", "8.0",
                "--output", str(out2),
                "--",
                "echo", "should_not_run",
            ],
            capture_output=True,
            text=True,
        )
        assert r2.returncode == 125, f"Expected rc=125 admission denial, got {r2.returncode}"
        assert "should_not_run" not in r2.stdout, "Denied command executed!"

        result = {
            "self_test": "PASS",
            "descendant_pid": child_pid,
            "descendant_killed": True,
            "partial_output_invalidated": True,
            "admission_control_verified": True,
            "tree_kill_elapsed_sec": round(dt, 3),
            "verified_at_utc": utc_now(),
        }
        print(json.dumps(result, indent=2))
        return 0


def status_cmd(deadline_file: Path) -> int:
    cfg = load_deadline(deadline_file)
    now = time.time()
    elapsed_min = (now - cfg["start_epoch"]) / 60.0
    rem_heavy_min = (cfg["heavy_cutoff_epoch"] - now) / 60.0
    rem_close_min = (cfg["closeout_cutoff_epoch"] - now) / 60.0
    out = {
        "now_utc": utc_now(),
        "elapsed_min": round(elapsed_min, 2),
        "remaining_heavy_min": round(rem_heavy_min, 2),
        "remaining_closeout_min": round(rem_close_min, 2),
        "heavy_cutoff_local": cfg["heavy_cutoff_local"],
        "closeout_cutoff_local": cfg["closeout_cutoff_local"],
    }
    print(json.dumps(out, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="SO-05 Global Absolute-Deadline Watchdog")
    parser.add_argument("--self-test", action="store_true", help="Run mandatory subprocess-tree kill & invalidation self-test")
    parser.add_argument("--status", action="store_true", help="Print remaining global budget")
    parser.add_argument("--deadline-file", default=str(DEFAULT_DEADLINE_FILE))
    parser.add_argument("--name", default="unnamed_job")
    parser.add_argument("--est-sec", type=float, default=60.0, help="Estimated runtime in seconds for admission control")
    parser.add_argument("--max-wall", type=float, default=None, help="Optional per-job wall cap (still bounded by global cutoff)")
    parser.add_argument("--reserve-sec", type=float, default=None, help="Reserved margin before global cutoff")
    parser.add_argument("--grace-sec", type=float, default=3.0, help="SIGTERM->SIGKILL grace period")
    parser.add_argument("--override-cutoff-sec", type=float, default=None, help="Override cutoff for testing only")
    parser.add_argument("--output", action="append", default=[], help="Output path(s) to invalidate on timeout")
    parser.add_argument("--audit-log", default=None, help="Optional JSONL audit log")
    parser.add_argument("cmd", nargs=argparse.REMAINDER)
    args = parser.parse_args()

    if args.self_test:
        return self_test()
    if args.status:
        return status_cmd(Path(args.deadline_file))

    cmd = args.cmd
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        parser.error("Command required after --")
    return run_guarded(args, cmd)


if __name__ == "__main__":
    sys.exit(main())
