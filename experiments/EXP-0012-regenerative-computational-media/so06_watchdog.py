#!/usr/bin/env python3
"""
SO-06 Global Absolute-Deadline Watchdog & Admission Controller.

Upgrades so05_watchdog.py to close all SO-05 closeout gaps:
  1. Reads SO06_DEADLINE.json (supports heavy_cutoff_unix / heavy_cutoff_epoch).
  2. Admission control: refuses to launch if estimated_sec > remaining - reserve.
  3. Process-group isolation (os.setsid) and guaranteed descendant termination
     (SIGTERM -> grace -> SIGKILL to -pgid) on timeout, interrupt, AND normal parent exit.
  4. Fail-closed output invalidation:
     - Timeout/interrupt -> <output>.INVALID_PARTIAL + <output>.INVALID_TIMEOUT.json
     - Nonzero exit      -> <output>.INVALID_NONZERO + <output>.INVALID_EXIT.json
     - --require-json failure -> <output>.INVALID_SCHEMA + <output>.INVALID_EXIT.json
  5. Audit-logs ALL outcomes (OK, EXIT_N, timed-out, and admission-denied launches).
  6. Optional --require-json (and --require-json-keys) output existence & schema check.
  7. --self-test verifying every requirement above.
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

_CACHE_DEADLINE = Path.home() / ".cache/synaptic-continuum/SO06/so06-20261207/SO06_DEADLINE.json"
_LOCAL_DEADLINE = Path(__file__).resolve().parent / "SO06_DEADLINE.json"


def resolve_default_deadline_file() -> Path:
    env_p = os.environ.get("SO06_DEADLINE_FILE")
    if env_p:
        return Path(env_p)
    if _CACHE_DEADLINE.exists():
        return _CACHE_DEADLINE
    return _LOCAL_DEADLINE


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def load_deadline(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_heavy_cutoff_unix(cfg: dict) -> float:
    if "heavy_cutoff_unix" in cfg:
        return float(cfg["heavy_cutoff_unix"])
    if "heavy_cutoff_epoch" in cfg:
        return float(cfg["heavy_cutoff_epoch"])
    raise KeyError("Deadline config missing heavy_cutoff_unix / heavy_cutoff_epoch")


def kill_process_group(pgid: int, proc: subprocess.Popen | None = None, grace_sec: float = 3.0) -> None:
    try:
        os.killpg(pgid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        return
    t0 = time.monotonic()
    while time.monotonic() - t0 < grace_sec:
        if proc is not None and proc.poll() is not None:
            # Main process exited; still send SIGKILL below to clean up any lingering descendants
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


def write_audit_log(audit_log: str | None, meta: dict) -> None:
    if not audit_log:
        return
    ap = Path(audit_log)
    ap.parent.mkdir(parents=True, exist_ok=True)
    with open(ap, "a", encoding="utf-8") as f:
        f.write(json.dumps(meta) + "\n")


def mark_invalid_outputs(
    outputs: list[str],
    reason: str,
    meta: dict,
    *,
    suffix: str = ".INVALID_PARTIAL",
    marker_suffix: str = ".INVALID_TIMEOUT.json",
) -> None:
    for out in outputs:
        p = Path(out)
        if p.exists():
            invalid_p = p.with_name(p.name + suffix)
            try:
                p.rename(invalid_p)
            except OSError:
                pass
        marker = p.with_name(p.name + marker_suffix)
        marker.parent.mkdir(parents=True, exist_ok=True)
        payload = dict(meta)
        payload["invalidated_output"] = str(p)
        payload["reason"] = reason
        payload["invalidated_at_utc"] = utc_now()
        with open(marker, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)


def validate_json_outputs(outputs: list[str], required_keys: list[str]) -> tuple[bool, str]:
    if not outputs:
        return False, "REQUIRE_JSON_WITHOUT_OUTPUT_PATH"
    for out in outputs:
        p = Path(out)
        if not p.exists() or not p.is_file():
            return False, f"MISSING_OUTPUT:{p}"
        if p.stat().st_size == 0:
            return False, f"EMPTY_OUTPUT:{p}"
        try:
            with open(p, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as exc:
            return False, f"INVALID_JSON:{p}:{exc}"
        if not isinstance(data, dict):
            return False, f"JSON_NOT_OBJECT:{p}"
        for k in required_keys:
            if k not in data:
                return False, f"MISSING_KEY:{p}:{k}"
    return True, "OK"


def run_guarded(args: argparse.Namespace, cmd: list[str]) -> int:
    now_wall = time.time()
    now_mono = time.monotonic()

    if args.override_cutoff_sec is not None:
        global_cutoff_wall = now_wall + args.override_cutoff_sec
        cfg = {}
    else:
        cfg = load_deadline(Path(args.deadline_file))
        global_cutoff_wall = get_heavy_cutoff_unix(cfg)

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
        meta["finished_at_utc"] = utc_now()
        print(json.dumps(meta), file=sys.stderr)
        mark_invalid_outputs(args.output, "ADMISSION_DENIED_PAST_CUTOFF", meta)
        write_audit_log(args.audit_log, meta)
        return 125

    if args.est_sec > admissible:
        meta["status"] = "ADMISSION_DENIED_INSUFFICIENT_BUDGET"
        meta["admissible_sec"] = round(admissible, 3)
        meta["finished_at_utc"] = utc_now()
        print(json.dumps(meta), file=sys.stderr)
        mark_invalid_outputs(args.output, "ADMISSION_DENIED_INSUFFICIENT_BUDGET", meta)
        write_audit_log(args.audit_log, meta)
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
    sigterm_received = False

    def _on_sigterm(_signum, _frame):
        nonlocal sigterm_received
        sigterm_received = True
        raise KeyboardInterrupt()

    prev_sigterm = signal.signal(signal.SIGTERM, _on_sigterm)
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
        timed_out_reason = "SIGTERM_CANCELLED" if sigterm_received else "INTERRUPTED"
        kill_process_group(pgid, proc=proc, grace_sec=1.0)
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            pass
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)

    # Clean up any lingering descendants even on normal parent exit
    if timed_out_reason is None:
        kill_process_group(pgid, proc=proc, grace_sec=min(args.grace_sec, 0.25))

    elapsed = time.monotonic() - now_mono
    meta["elapsed_sec"] = round(elapsed, 3)
    meta["finished_at_utc"] = utc_now()
    meta["remaining_global_sec_at_finish"] = round(global_cutoff_wall - time.time(), 3)

    if timed_out_reason is not None:
        meta["status"] = timed_out_reason
        mark_invalid_outputs(
            args.output,
            timed_out_reason,
            meta,
            suffix=".INVALID_PARTIAL",
            marker_suffix=".INVALID_TIMEOUT.json",
        )
        write_audit_log(args.audit_log, meta)
        print(json.dumps(meta), file=sys.stderr)
        return 124

    rc = proc.returncode
    meta["returncode"] = rc
    if rc != 0:
        meta["status"] = f"EXIT_{rc}"
        mark_invalid_outputs(
            args.output,
            f"NONZERO_EXIT_{rc}",
            meta,
            suffix=".INVALID_NONZERO",
            marker_suffix=".INVALID_EXIT.json",
        )
        write_audit_log(args.audit_log, meta)
        return rc

    if args.require_json:
        req_keys = [k.strip() for k in args.require_json_keys.split(",") if k.strip()] if args.require_json_keys else []
        ok, reason = validate_json_outputs(args.output, req_keys)
        if not ok:
            meta["status"] = "SCHEMA_INVALID"
            meta["schema_error"] = reason
            mark_invalid_outputs(
                args.output,
                reason,
                meta,
                suffix=".INVALID_SCHEMA",
                marker_suffix=".INVALID_EXIT.json",
            )
            write_audit_log(args.audit_log, meta)
            print(json.dumps(meta), file=sys.stderr)
            return 126

    meta["status"] = "OK"
    write_audit_log(args.audit_log, meta)
    return 0


def self_test() -> int:
    """Verify all SO-06 watchdog guarantees."""
    import tempfile

    with tempfile.TemporaryDirectory(prefix="so06_wd_test_") as td:
        td_path = Path(td)
        audit_log = td_path / "audit.jsonl"

        # 0. Test SO06_DEADLINE.json format parsing
        dl_file = td_path / "SO06_DEADLINE.json"
        dl_file.write_text(json.dumps({
            "campaign": "SO-06",
            "t0_unix": time.time() - 60.0,
            "heavy_cutoff_unix": time.time() + 120.0,
            "closeout_cutoff_unix": time.time() + 300.0,
        }), encoding="utf-8")
        cfg = load_deadline(dl_file)
        assert get_heavy_cutoff_unix(cfg) > time.time()

        # 1. Test subprocess tree kill + partial invalidation + audit log on timeout
        pid_file1 = td_path / "child1.pid"
        out_file1 = td_path / "partial_result.json"
        script1 = (
            f"python3 -c \"import subprocess, time; "
            f"open('{out_file1}', 'w').write('{{\\\"partial\\\": true}}'); "
            f"c = subprocess.Popen(['sleep', '30']); "
            f"open('{pid_file1}', 'w').write(str(c.pid)); "
            f"time.sleep(30)\""
        )
        t0 = time.monotonic()
        r1 = subprocess.run(
            [
                sys.executable, __file__,
                "--name", "selftest_tree",
                "--override-cutoff-sec", "1.2",
                "--reserve-sec", "0",
                "--est-sec", "0.5",
                "--grace-sec", "0.3",
                "--output", str(out_file1),
                "--audit-log", str(audit_log),
                "--", "bash", "-c", script1,
            ],
            capture_output=True, text=True,
        )
        dt = time.monotonic() - t0
        assert r1.returncode == 124, f"Expected rc=124, got {r1.returncode}: {r1.stderr}"
        child_pid1 = int(pid_file1.read_text().strip())
        time.sleep(0.15)
        try:
            os.kill(child_pid1, 0)
            raise AssertionError(f"Descendant PID {child_pid1} survived timeout kill!")
        except ProcessLookupError:
            pass
        assert not out_file1.exists(), "Partial output was not moved"
        assert (td_path / "partial_result.json.INVALID_PARTIAL").exists()
        assert (td_path / "partial_result.json.INVALID_TIMEOUT.json").exists()

        # 2. Test admission control denial + audit log
        out2 = td_path / "denied.json"
        r2 = subprocess.run(
            [
                sys.executable, __file__,
                "--name", "selftest_admit",
                "--deadline-file", str(dl_file),
                "--reserve-sec", "60.0",
                "--est-sec", "200.0",
                "--output", str(out2),
                "--audit-log", str(audit_log),
                "--", "echo", "should_not_run",
            ],
            capture_output=True, text=True,
        )
        assert r2.returncode == 125, f"Expected rc=125, got {r2.returncode}"
        assert "should_not_run" not in r2.stdout

        # 3. Test nonzero-exit output invalidation (.INVALID_NONZERO + .INVALID_EXIT.json)
        out3 = td_path / "nonzero_result.json"
        r3 = subprocess.run(
            [
                sys.executable, __file__,
                "--name", "selftest_nonzero",
                "--override-cutoff-sec", "30.0",
                "--reserve-sec", "0",
                "--est-sec", "1.0",
                "--output", str(out3),
                "--audit-log", str(audit_log),
                "--", "python3", "-c",
                f"import sys; open('{out3}', 'w').write('{{\"ok\": false}}'); sys.exit(3)",
            ],
            capture_output=True, text=True,
        )
        assert r3.returncode == 3, f"Expected rc=3, got {r3.returncode}"
        assert not out3.exists(), "Nonzero output was not invalidated!"
        assert (td_path / "nonzero_result.json.INVALID_NONZERO").exists()
        assert (td_path / "nonzero_result.json.INVALID_EXIT.json").exists()

        # 4. Test lingering descendant cleanup on NORMAL parent exit (rc=0)
        pid_file4 = td_path / "child4.pid"
        out4 = td_path / "normal_ok.json"
        script4 = (
            f"python3 -c \"import subprocess, time; "
            f"c = subprocess.Popen(['sleep', '30']); "
            f"open('{pid_file4}', 'w').write(str(c.pid)); "
            f"open('{out4}', 'w').write('{{\\\"status\\\": \\\"ok\\\"}}')\""
        )
        r4 = subprocess.run(
            [
                sys.executable, __file__,
                "--name", "selftest_normal_cleanup",
                "--override-cutoff-sec", "30.0",
                "--reserve-sec", "0",
                "--est-sec", "1.0",
                "--grace-sec", "0.2",
                "--output", str(out4),
                "--require-json",
                "--require-json-keys", "status",
                "--audit-log", str(audit_log),
                "--", "bash", "-c", script4,
            ],
            capture_output=True, text=True,
        )
        assert r4.returncode == 0, f"Expected rc=0, got {r4.returncode}: {r4.stderr}"
        child_pid4 = int(pid_file4.read_text().strip())
        time.sleep(0.15)
        try:
            os.kill(child_pid4, 0)
            raise AssertionError(f"Lingering descendant PID {child_pid4} survived normal parent exit!")
        except ProcessLookupError:
            pass

        # 5. Test --require-json fails on corrupt JSON even when child exits 0
        out5 = td_path / "corrupt.json"
        r5 = subprocess.run(
            [
                sys.executable, __file__,
                "--name", "selftest_bad_json",
                "--override-cutoff-sec", "30.0",
                "--reserve-sec", "0",
                "--est-sec", "1.0",
                "--output", str(out5),
                "--require-json",
                "--audit-log", str(audit_log),
                "--", "python3", "-c", f"open('{out5}', 'w').write('{{bad json')",
            ],
            capture_output=True, text=True,
        )
        assert r5.returncode == 126, f"Expected rc=126, got {r5.returncode}"
        assert (td_path / "corrupt.json.INVALID_SCHEMA").exists()
        assert (td_path / "corrupt.json.INVALID_EXIT.json").exists()

        # 6. Verify audit log recorded all 5 events
        audit_lines = [json.loads(line) for line in audit_log.read_text(encoding="utf-8").splitlines() if line.strip()]
        statuses = [e["status"] for e in audit_lines]
        assert len(audit_lines) == 5, f"Expected 5 audit lines, got {len(audit_lines)}: {statuses}"
        assert "ADMISSION_DENIED_INSUFFICIENT_BUDGET" in statuses
        assert "EXIT_3" in statuses
        assert "OK" in statuses
        assert "SCHEMA_INVALID" in statuses
        assert any("DEADLINE" in s or "MAX_WALL" in s for s in statuses)

        result = {
            "self_test": "PASS",
            "timeout_descendant_pid": child_pid1,
            "normal_exit_descendant_pid": child_pid4,
            "descendants_killed": True,
            "nonzero_exit_invalidated": True,
            "require_json_verified": True,
            "audit_log_statuses": statuses,
            "tree_kill_elapsed_sec": round(dt, 3),
            "verified_at_utc": utc_now(),
        }
        print(json.dumps(result, indent=2))
        return 0


def status_cmd(deadline_file: Path) -> int:
    cfg = load_deadline(deadline_file)
    now = time.time()
    t0 = float(cfg.get("t0_unix", cfg.get("start_epoch", now)))
    heavy_cutoff = get_heavy_cutoff_unix(cfg)
    close_cutoff = float(cfg.get("closeout_cutoff_unix", cfg.get("closeout_cutoff_epoch", heavy_cutoff + 900)))
    out = {
        "now_utc": utc_now(),
        "elapsed_min": round((now - t0) / 60.0, 2),
        "remaining_heavy_min": round((heavy_cutoff - now) / 60.0, 2),
        "remaining_closeout_min": round((close_cutoff - now) / 60.0, 2),
        "heavy_cutoff_utc": cfg.get("heavy_cutoff_utc", cfg.get("heavy_cutoff_local")),
        "closeout_cutoff_utc": cfg.get("closeout_cutoff_utc", cfg.get("closeout_cutoff_local")),
    }
    print(json.dumps(out, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="SO-06 Global Absolute-Deadline Watchdog")
    parser.add_argument("--self-test", action="store_true", help="Run mandatory subprocess-tree kill & invalidation self-test")
    parser.add_argument("--status", action="store_true", help="Print remaining global budget")
    parser.add_argument("--deadline-file", default=str(resolve_default_deadline_file()))
    parser.add_argument("--name", default="unnamed_job")
    parser.add_argument("--est-sec", type=float, default=60.0, help="Estimated runtime in seconds for admission control")
    parser.add_argument("--max-wall", type=float, default=None, help="Optional per-job wall cap (still bounded by global cutoff)")
    parser.add_argument("--reserve-sec", type=float, default=None, help="Reserved margin before global cutoff")
    parser.add_argument("--grace-sec", type=float, default=3.0, help="SIGTERM->SIGKILL grace period")
    parser.add_argument("--override-cutoff-sec", type=float, default=None, help="Override cutoff for testing only")
    parser.add_argument("--output", action="append", default=[], help="Output path(s) to validate / invalidate")
    parser.add_argument("--require-json", action="store_true", help="Require all --output files to exist and be valid JSON objects")
    parser.add_argument("--require-json-keys", default="", help="Comma-separated top-level keys required in --output JSON")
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
