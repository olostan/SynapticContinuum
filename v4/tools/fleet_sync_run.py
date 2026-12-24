#!/usr/bin/env python3
"""Safe scoped rsync + SSH remote build/run helper for SynapticContinuum V4.

Syncs ONLY `v4/` (and optionally `vivarium/` when requested) to
`m5:~/v4_scratch/src/` or `lenobox:~/v4_scratch/src/`.
SAFETY: Never uses `--delete` against existing checkouts or reference directories.
"""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path

CONTINUUM_V4_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = CONTINUUM_V4_DIR.parent
EXP_ROOT = REPO_ROOT / "experiments" / "EXP-0012-regenerative-computational-media"
VIVARIUM_DIR = EXP_ROOT / "vivarium"

ALLOWED_HOSTS = {
    "m5": {"remote_base": "~/v4_scratch/src"},
    "lenobox": {"remote_base": "~/v4_scratch/src"},
}

RSYNC_EXCLUDES = [
    ".git",
    "__pycache__",
    "*.o",
    "*.so",
    "*.dylib",
    "*.a",
    "*.bin",
    "*.ckpt",
    "*.jsonl",
    "*.jsonl.gz",
    ".DS_Store",
]


def run_cmd(cmd: list[str], dry_run: bool = False, check: bool = True) -> int:
    printable = " ".join(shlex.quote(c) for c in cmd)
    print(f"[fleet_sync_run] $ {printable}", flush=True)
    if dry_run:
        return 0
    proc = subprocess.run(cmd)
    if check and proc.returncode != 0:
        sys.exit(proc.returncode)
    return proc.returncode


def rsync_dir(local_dir: Path, host: str, remote_dir: str, dry_run: bool) -> None:
    if not local_dir.is_dir():
        raise FileNotFoundError(f"Missing local directory: {local_dir}")
    # Ensure remote parent directory exists safely
    run_cmd(["ssh", host, f"mkdir -p {remote_dir}"], dry_run=dry_run)
    cmd = ["rsync", "-az", "--stats"]
    for pat in RSYNC_EXCLUDES:
        cmd.extend(["--exclude", pat])
    # Intentionally NO --delete flag (safety invariant)
    cmd.extend([f"{local_dir}/", f"{host}:{remote_dir}/"])
    run_cmd(cmd, dry_run=dry_run)


def main() -> int:
    parser = argparse.ArgumentParser(description="Safe scoped V4 rsync + SSH helper")
    parser.add_argument("--host", required=True, choices=sorted(ALLOWED_HOSTS.keys()))
    parser.add_argument("--include-vivarium", action="store_true",
                        help="Also sync vivarium/ to <remote_base>/vivarium/")
    parser.add_argument("--remote-cmd", default="",
                        help="Optional command to run via SSH after sync (executed inside continuum_v4 dir)")
    parser.add_argument("--timeout-sec", type=int, default=1800,
                        help="Hard cap timeout for remote command (default 1800s = 30m)")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.timeout_sec <= 0 or args.timeout_sec > 1800:
        print("Error: --timeout-sec must be in (0, 1800]", file=sys.stderr)
        return 2

    remote_base = ALLOWED_HOSTS[args.host]["remote_base"]
    remote_v4 = f"{remote_base}/continuum_v4"

    rsync_dir(CONTINUUM_V4_DIR, args.host, remote_v4, dry_run=args.dry_run)
    if args.include_vivarium:
        rsync_dir(VIVARIUM_DIR, args.host, f"{remote_base}/vivarium", dry_run=args.dry_run)

    if args.remote_cmd:
        wrapped = (
            f"cd {remote_v4} && "
            f"export PATH=\"$HOME/go/bin:/usr/local/go/bin:/opt/homebrew/bin:$PATH\" && "
            f"{args.remote_cmd}"
        )
        cmd = ["ssh", args.host, wrapped]
        printable = " ".join(shlex.quote(c) for c in cmd)
        print(f"[fleet_sync_run] $ {printable}", flush=True)
        if not args.dry_run:
            try:
                proc = subprocess.run(cmd, timeout=args.timeout_sec)
                return proc.returncode
            except subprocess.TimeoutExpired:
                print(f"[fleet_sync_run] ERROR: remote command exceeded {args.timeout_sec}s cap", file=sys.stderr)
                return 124
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
