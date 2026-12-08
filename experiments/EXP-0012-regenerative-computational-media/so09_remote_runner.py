#!/usr/bin/env python3
"""
SO-09 Portable Remote SSH Runner (Gamian RTX 4050 CUDA & Lenobox Ryzen CPU).

Preserves so07_remote_runner.py untouched.
  1. Uses fresh SO-09 deadline (~/.cache/synaptic-continuum/SO09/SO09_DEADLINE.json),
     remote workspace ~/sc_so08, and isolated remote namespace (<remote_root>/so09_runs/<run_id>).
  2. Enforces --commit-sha on submit against current git HEAD and records dirty-working-tree
     hash in run_manifest.json for exact provenance.
  3. Recalculates remaining_global IMMEDIATELY before detached launch (after rsync + build)
     and passes BOTH --absolute-cutoff-unix and fresh --override-cutoff-sec to so09_watchdog.py;
     bounds build_cmd timeout by remaining global budget and tracks elapsed time monotonically.
  4. Integrates remote-aware leases via so09_lease.py: lease stays held across detached remote
     execution until terminal reconciliation/fetch or cancel (never reaped on submit exit).
"""

import argparse
import datetime
import hashlib
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
WATCHDOG_PATH = EXP_DIR / "so09_watchdog.py"
DEFAULT_WORKERS_FILE = Path.home() / ".config/synaptic-continuum/workers.json"
_CACHE_DEADLINE = Path.home() / ".cache/synaptic-continuum/SO09/SO09_DEADLINE.json"
DEFAULT_REMOTE_ROOT_SO09 = "~/sc_so08"

sys.path.insert(0, str(EXP_DIR))
import so09_lease  # noqa: E402

WORKER_TO_LEASE_NODE = {
    "gamian": "gamian_cuda",
    "lenobox": "lenobox_cpu",
}


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def load_workers(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)["workers"]


def get_worker(workers_file: Path, name: str) -> dict:
    workers = load_workers(workers_file)
    if name not in workers:
        raise KeyError(f"Worker '{name}' not in {workers_file}. Available: {list(workers.keys())}")
    return workers[name]


def load_deadline(deadline_file: Path) -> dict:
    with open(deadline_file, "r", encoding="utf-8") as f:
        return json.load(f)


def get_heavy_cutoff_epoch(cfg: dict) -> float:
    if "heavy_cutoff_epoch" in cfg:
        return float(cfg["heavy_cutoff_epoch"])
    if "heavy_cutoff_unix" in cfg:
        return float(cfg["heavy_cutoff_unix"])
    raise KeyError("Deadline config missing heavy_cutoff_epoch / heavy_cutoff_unix")


def ssh_run(ssh_host: str, script: str, check: bool = True, timeout: int = 30) -> subprocess.CompletedProcess:
    cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", ssh_host, "bash", "-l", "-s"]
    return subprocess.run(cmd, input=script, capture_output=True, text=True, check=check, timeout=timeout)


def git_provenance(src_local: Path | None = None) -> dict:
    def _run(args: list[str]) -> str:
        r = subprocess.run(args, cwd=str(EXP_DIR), capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else "unknown"

    commit = _run(["git", "rev-parse", "HEAD"])
    tree = _run(["git", "rev-parse", "HEAD^{tree}"])
    porcelain = _run(["git", "status", "--porcelain"])
    dirty = bool(porcelain)
    dirty_hash = None
    if dirty and src_local and src_local.exists():
        h = hashlib.sha256()
        for f in sorted(src_local.rglob("*")):
            if f.is_file() and f.suffix in (".cpp", ".hpp", ".cu", ".cuh", ".mm", ".py", ".sh"):
                h.update(str(f.relative_to(src_local)).encode("utf-8"))
                h.update(f.read_bytes())
        dirty_hash = h.hexdigest()[:16]
    return {"git_commit": commit, "git_tree": tree, "git_dirty": dirty, "src_snapshot_sha": dirty_hash}


def verify_commit_sha(requested_sha: str, actual_commit: str) -> None:
    if not requested_sha or not requested_sha.strip():
        raise RuntimeError("--commit-sha must be non-empty")
    if actual_commit == "unknown":
        raise RuntimeError("Unable to resolve git HEAD for --commit-sha enforcement")
    req = requested_sha.strip()
    if req == "HEAD":
        return
    if len(req) < 7 or not actual_commit.startswith(req):
        raise RuntimeError(f"Commit SHA mismatch: --commit-sha={req!r} does not match git HEAD {actual_commit!r}")


def resolve_remote_root(ssh_host: str, worker: dict) -> str:
    raw_root = worker.get("remote_root_so08", DEFAULT_REMOTE_ROOT_SO09)
    r = ssh_run(ssh_host, f"eval echo {raw_root}")
    return r.stdout.strip()


def cmd_preflight(worker: dict, worker_name: str) -> dict:
    ssh_host = worker["ssh_host"]
    backend = worker.get("backend", "cuda")
    if backend == "cpu":
        script = r"""
set -e
CPU_CORES=$(nproc)
GPP_VER=$(g++ --version | head -n 1)
RAM_FREE_MB=$(free -m | awk '/^Mem:/ {print $7}')
DISK_FREE_MB=$(df -Pm ~ | awk 'NR==2 {print $4}')
TOOLS_OK=1
for t in g++ python3 rsync setsid; do
  command -v "$t" >/dev/null 2>&1 || TOOLS_OK=0
done
echo "CPU_CORES=$CPU_CORES"
echo "GPP_VER=$GPP_VER"
echo "RAM_FREE_MB=$RAM_FREE_MB"
echo "DISK_FREE_MB=$DISK_FREE_MB"
echo "TOOLS_OK=$TOOLS_OK"
"""
        r = ssh_run(ssh_host, script)
        kv = dict(line.split("=", 1) for line in r.stdout.strip().splitlines() if "=" in line)
        ram_free_mb = int(kv.get("RAM_FREE_MB", "0"))
        tools_ok = kv.get("TOOLS_OK", "0") == "1"
        ram_ok = ram_free_mb >= min(2048, worker.get("ram_cap_mb", 4096))
        return {
            "worker": worker_name, "ssh_host": ssh_host, "backend": "cpu",
            "cpu_cores": int(kv.get("CPU_CORES", "0")), "gpp": kv.get("GPP_VER", "unknown"),
            "gpu_name": "cpu-only", "driver_version": "none", "nvcc": "none",
            "ram_free_mb": ram_free_mb, "disk_free_mb": int(kv.get("DISK_FREE_MB", "0")),
            "tools_ok": tools_ok, "preflight_ok": bool(tools_ok and ram_ok), "checked_at_utc": utc_now(),
        }

    script = r"""
set -e
GPU_INFO=$(nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free,temperature.gpu --format=csv,noheader | head -n 1)
NVCC_VER=$(nvcc --version | grep -oE 'release [0-9]+\.[0-9]+' || echo 'unknown')
RAM_FREE_MB=$(free -m | awk '/^Mem:/ {print $7}')
DISK_FREE_MB=$(df -Pm ~ | awk 'NR==2 {print $4}')
TOOLS_OK=1
for t in nvcc compute-sanitizer g++ python3 rsync setsid; do
  command -v "$t" >/dev/null 2>&1 || TOOLS_OK=0
done
echo "GPU=$GPU_INFO"
echo "NVCC=$NVCC_VER"
echo "RAM_FREE_MB=$RAM_FREE_MB"
echo "DISK_FREE_MB=$DISK_FREE_MB"
echo "TOOLS_OK=$TOOLS_OK"
"""
    r = ssh_run(ssh_host, script)
    kv = dict(line.split("=", 1) for line in r.stdout.strip().splitlines() if "=" in line)
    gpu_parts = [p.strip() for p in kv.get("GPU", "").split(",")]
    vram_total_mb = int(gpu_parts[2].replace("MiB", "").strip()) if len(gpu_parts) > 2 else 0
    vram_free_mb = int(gpu_parts[3].replace("MiB", "").strip()) if len(gpu_parts) > 3 else 0
    ram_free_mb = int(kv.get("RAM_FREE_MB", "0"))
    tools_ok = kv.get("TOOLS_OK", "0") == "1"
    vram_ok = vram_free_mb >= worker.get("vram_headroom_mb", 1024)
    ram_ok = ram_free_mb >= min(1024, worker.get("ram_cap_mb", 4096))
    return {
        "worker": worker_name, "ssh_host": ssh_host, "backend": backend,
        "cuda_arch": worker.get("cuda_arch", "none"),
        "gpu_name": gpu_parts[0] if gpu_parts else "unknown",
        "driver_version": gpu_parts[1] if len(gpu_parts) > 1 else "unknown",
        "nvcc": kv.get("NVCC", "unknown"),
        "vram_total_mb": vram_total_mb, "vram_free_mb": vram_free_mb,
        "gpu_temp_c": int(gpu_parts[4].strip()) if len(gpu_parts) > 4 else -1,
        "ram_free_mb": ram_free_mb, "disk_free_mb": int(kv.get("DISK_FREE_MB", "0")),
        "tools_ok": tools_ok, "preflight_ok": bool(tools_ok and vram_ok and ram_ok), "checked_at_utc": utc_now(),
    }


def reconcile_remote_run(ssh_host: str, run_dir: str) -> dict:
    py_script = f"""
import hashlib, json, os, pathlib
run_dir = pathlib.Path({run_dir!r})
manifest_p = run_dir / "run_manifest.json"
if not manifest_p.exists():
    print(json.dumps({{"error": "MANIFEST_NOT_FOUND", "run_dir": str(run_dir)}}))
    raise SystemExit(0)
manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
pid_p = run_dir / "run.pid"
alive, pid = False, None
if pid_p.exists():
    try:
        pid = int(pid_p.read_text().strip())
        os.kill(pid, 0)
        alive = True
    except Exception:
        alive = False
exit_p = run_dir / "exit_code.txt"
audit_p = run_dir / "audit.jsonl"
out_dir = run_dir / "out"
if not alive and manifest.get("terminal_status") is None:
    rc = None
    if exit_p.exists():
        try:
            rc = int(exit_p.read_text().strip())
        except Exception:
            rc = None
    audit_last = None
    if audit_p.exists():
        lines = [l for l in audit_p.read_text(encoding="utf-8").splitlines() if l.strip()]
        if lines:
            audit_last = json.loads(lines[-1])
    if audit_last:
        manifest["terminal_status"] = audit_last.get("status", f"EXIT_{{rc}}")
        manifest["finished_at_utc"] = audit_last.get("finished_at_utc")
        manifest["elapsed_sec"] = audit_last.get("elapsed_sec")
    elif rc is not None:
        manifest["terminal_status"] = "OK" if rc == 0 else f"EXIT_{{rc}}"
        manifest["finished_at_utc"] = manifest.get("finished_at_utc") or "unknown"
    else:
        manifest["terminal_status"] = "LOST_OR_KILLED"
    manifest["exit_code"] = rc
    checksums = {{}}
    if out_dir.exists():
        for f in sorted(out_dir.rglob("*")):
            if f.is_file():
                checksums[str(f.relative_to(run_dir))] = hashlib.sha256(f.read_bytes()).hexdigest()
    manifest["sha256_checksums"] = checksums
    manifest_p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
manifest["_live_pid"] = pid
manifest["_alive"] = alive
print(json.dumps(manifest, indent=2))
"""
    r = ssh_run(ssh_host, f"python3 -c {shlex.quote(py_script)}")
    return json.loads(r.stdout)


def cmd_submit(args: argparse.Namespace, worker: dict, run_cmd: list[str]) -> dict:
    ssh_host = worker["ssh_host"]
    src_local = Path(args.src_dir).resolve()
    prov = git_provenance(src_local)
    verify_commit_sha(args.commit_sha, prov["git_commit"])

    deadline_cfg = load_deadline(Path(args.deadline_file))
    cutoff_unix = get_heavy_cutoff_epoch(deadline_cfg)
    mono_start = time.monotonic()
    remaining_pre = cutoff_unix - time.time()
    if args.est_sec > remaining_pre - args.reserve_sec:
        raise RuntimeError(f"Admission denied locally: est_sec={args.est_sec} > remaining={remaining_pre:.1f} - reserve={args.reserve_sec}")

    remote_root = resolve_remote_root(ssh_host, worker)
    run_dir = f"{remote_root}/so09_runs/{args.run_id}"

    lease_node = WORKER_TO_LEASE_NODE.get(args.worker)
    lease_acquired_here = False
    if args.manage_lease and lease_node:
        ok = so09_lease.try_acquire(lease_node, args.lease_owner, args.run_id, os.getpid(), remote_host=ssh_host, remote_run_dir=run_dir)
        if not ok:
            raise RuntimeError(f"Lease busy on {lease_node}; cannot submit {args.run_id}")
        lease_acquired_here = True

    try:
        dup_check = ssh_run(ssh_host, f"if [ -f {shlex.quote(run_dir + '/run_manifest.json')} ]; then echo EXISTS; else echo NEW; fi")
        if dup_check.stdout.strip() == "EXISTS" and not args.force:
            raise RuntimeError(f"Duplicate launch prevented: {run_dir}/run_manifest.json already exists.")

        pf = cmd_preflight(worker, args.worker)
        if not pf["preflight_ok"] and not args.skip_preflight:
            raise RuntimeError(f"Preflight failed on {args.worker}: {json.dumps(pf)}")

        ssh_run(ssh_host, f"mkdir -p {shlex.quote(run_dir)}/{{src,build,out}}")
        subprocess.run(
            ["rsync", "-az", "--delete", "--exclude", "build/", "--exclude", "runs/", "--exclude", ".git/", f"{src_local}/", f"{ssh_host}:{run_dir}/src/"],
            check=True,
        )
        subprocess.run(["rsync", "-az", str(WATCHDOG_PATH), f"{ssh_host}:{run_dir}/so09_watchdog.py"], check=True)
        for mk_name in ("Makefile.cuda", "Makefile.so08"):
            mk_p = EXP_DIR / mk_name
            if mk_p.exists():
                subprocess.run(["rsync", "-az", str(mk_p), f"{ssh_host}:{run_dir}/src/{mk_name}"], check=True)

        if args.build_cmd:
            rem_for_build = (remaining_pre - (time.monotonic() - mono_start)) - args.reserve_sec
            if rem_for_build <= 15:
                raise RuntimeError(f"Insufficient global budget for build ({rem_for_build:.1f}s remaining)")
            build_timeout = int(min(180, max(15, rem_for_build)))
            build_script = f"set -e; cd {shlex.quote(run_dir + '/src')}; {args.build_cmd}"
            br = ssh_run(ssh_host, build_script, check=False, timeout=build_timeout)
            if br.returncode != 0:
                raise RuntimeError(f"Remote build failed (rc={br.returncode}):\n{br.stdout}\n{br.stderr}")

        # Recalculate remaining_global monotonically and against wall clock immediately before detached launch
        elapsed_prep = time.monotonic() - mono_start
        remaining_launch = min(cutoff_unix - time.time(), remaining_pre - elapsed_prep)
        if args.est_sec > remaining_launch - args.reserve_sec:
            raise RuntimeError(f"Admission denied post-build: est_sec={args.est_sec} > remaining={remaining_launch:.1f} - reserve={args.reserve_sec}")

        manifest = {
            "campaign": "SO-09",
            "run_id": args.run_id,
            "worker": args.worker,
            "ssh_host": ssh_host,
            "run_dir": run_dir,
            "backend": worker.get("backend", "cuda"),
            "cuda_arch": worker.get("cuda_arch", "none"),
            "gpu_name": pf["gpu_name"],
            "driver_version": pf["driver_version"],
            "nvcc": pf["nvcc"],
            "seeds": args.seeds,
            "cmd": run_cmd,
            "build_cmd": args.build_cmd,
            "submitted_at_utc": utc_now(),
            "started_at_utc": utc_now(),
            "heavy_cutoff_epoch": cutoff_unix,
            "remaining_at_launch_sec": round(remaining_launch, 3),
            "finished_at_utc": None,
            "terminal_status": None,
            "sha256_checksums": {},
            "commit_sha": prov["git_commit"],
            "requested_commit_sha": args.commit_sha,
            **prov,
        }
        ssh_run(ssh_host, f"cat > {shlex.quote(run_dir + '/run_manifest.json')} <<'EOF'\n{json.dumps(manifest, indent=2)}\nEOF")

        wd_args = [
            "python3", f"{run_dir}/so09_watchdog.py",
            "--name", args.run_id,
            "--absolute-cutoff-unix", f"{cutoff_unix:.3f}",
            "--override-cutoff-sec", f"{remaining_launch:.3f}",
            "--reserve-sec", str(args.reserve_sec),
            "--est-sec", str(args.est_sec),
            "--grace-sec", str(args.grace_sec),
            "--audit-log", f"{run_dir}/audit.jsonl",
        ]
        if args.max_wall is not None:
            wd_args += ["--max-wall", str(args.max_wall)]
        if args.output_name:
            wd_args += ["--output", f"{run_dir}/out/{args.output_name}"]
        if args.require_json:
            wd_args += ["--require-json"]
        wd_args += ["--"] + run_cmd

        wd_cmd_str = " ".join(shlex.quote(x) for x in wd_args)
        launch_sh = f"""#!/usr/bin/env bash
set -u
cd {shlex.quote(run_dir)}
echo $$ > {shlex.quote(run_dir + '/run.pid')}
{wd_cmd_str} > {shlex.quote(run_dir + '/stdout.log')} 2> {shlex.quote(run_dir + '/stderr.log')}
RC=$?
echo "$RC" > {shlex.quote(run_dir + '/exit_code.txt')}
exit "$RC"
"""
        ssh_run(ssh_host, f"cat > {shlex.quote(run_dir + '/launch.sh')} <<'EOF'\n{launch_sh}\nEOF\nchmod +x {shlex.quote(run_dir + '/launch.sh')}")
        launch_res = ssh_run(ssh_host, f"setsid nohup bash {shlex.quote(run_dir + '/launch.sh')} </dev/null >/dev/null 2>&1 & echo $!")
        pid = launch_res.stdout.strip()
        manifest["launcher_pid"] = int(pid) if pid.isdigit() else pid
        return manifest
    except Exception:
        if lease_acquired_here and lease_node:
            so09_lease.release_node(lease_node, worker=args.lease_owner, force=True, exit_code=1)
        raise


def cmd_logs(worker: dict, run_id: str, tail: int) -> str:
    ssh_host = worker["ssh_host"]
    remote_root = resolve_remote_root(ssh_host, worker)
    run_dir = f"{remote_root}/so09_runs/{run_id}"
    script = f"""
for f in stdout.log stderr.log audit.jsonl; do
  echo "=== $f ==="
  if [ -f {shlex.quote(run_dir)}/$f ]; then tail -n {tail} {shlex.quote(run_dir)}/$f; else echo "(missing)"; fi
done
"""
    return ssh_run(ssh_host, script).stdout


def cmd_cancel(worker: dict, worker_name: str, run_id: str, release_lease: bool) -> dict:
    ssh_host = worker["ssh_host"]
    remote_root = resolve_remote_root(ssh_host, worker)
    run_dir = f"{remote_root}/so09_runs/{run_id}"
    script = f"""
if [ -f {shlex.quote(run_dir + '/run.pid')} ]; then
  PID=$(cat {shlex.quote(run_dir + '/run.pid')})
  PGID=$(ps -o pgid= -p "$PID" 2>/dev/null | tr -d ' ' || true)
  if [ -n "$PGID" ]; then
    kill -TERM -"$PGID" 2>/dev/null || true
    sleep 1
    kill -KILL -"$PGID" 2>/dev/null || true
  else
    kill -TERM "$PID" 2>/dev/null || true
  fi
  echo "KILLED_PID=$PID PGID=$PGID"
else
  echo "NO_PID_FILE"
fi
"""
    r = ssh_run(ssh_host, script)
    rec = reconcile_remote_run(ssh_host, run_dir)
    if release_lease and worker_name in WORKER_TO_LEASE_NODE:
        so09_lease.release_node(WORKER_TO_LEASE_NODE[worker_name], force=True, exit_code=130)
    return {"cancel_output": r.stdout.strip(), "manifest": rec}


def cmd_fetch(worker: dict, worker_name: str, run_id: str, dest_dir: Path, release_lease: bool) -> dict:
    ssh_host = worker["ssh_host"]
    remote_root = resolve_remote_root(ssh_host, worker)
    run_dir = f"{remote_root}/so09_runs/{run_id}"
    manifest = reconcile_remote_run(ssh_host, run_dir)
    if manifest.get("_alive"):
        raise RuntimeError(f"Run {run_id} is still running (PID {manifest.get('_live_pid')}). Wait or cancel first.")
    local_run = dest_dir / run_id
    local_run.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "rsync", "-az",
            f"{ssh_host}:{run_dir}/out", f"{ssh_host}:{run_dir}/run_manifest.json",
            f"{ssh_host}:{run_dir}/audit.jsonl", f"{ssh_host}:{run_dir}/stdout.log",
            f"{ssh_host}:{run_dir}/stderr.log", f"{local_run}/",
        ],
        check=True,
    )
    verified = {}
    for rel_path, expected_hash in manifest.get("sha256_checksums", {}).items():
        lp = local_run / rel_path
        if not lp.exists():
            raise RuntimeError(f"Fetched artifact missing: {lp}")
        actual_hash = hashlib.sha256(lp.read_bytes()).hexdigest()
        if actual_hash != expected_hash:
            raise RuntimeError(f"SHA-256 mismatch for {lp}")
        verified[rel_path] = actual_hash
    if release_lease and worker_name in WORKER_TO_LEASE_NODE:
        so09_lease.release_node(WORKER_TO_LEASE_NODE[worker_name], force=True, exit_code=manifest.get("exit_code"))
    return {
        "fetched_to": str(local_run),
        "terminal_status": manifest.get("terminal_status"),
        "checksums_verified": len(verified),
        "files": verified,
    }


def run_self_test(worker_name: str, workers_file: Path, deadline_file: Path) -> int:
    import tempfile
    worker = get_worker(workers_file, worker_name)
    pf = cmd_preflight(worker, worker_name)
    assert pf["preflight_ok"], f"Preflight failed: {pf}"
    head_sha = git_provenance()["git_commit"]
    ts = int(time.time())
    with tempfile.TemporaryDirectory(prefix="so09_remote_st_") as td:
        td_path = Path(td)
        run1 = f"st_so09_{ts}"
        ns1 = argparse.Namespace(
            worker=worker_name, run_id=run1, src_dir=str(EXP_DIR / "src"),
            build_cmd=None, est_sec=5.0, max_wall=20.0, reserve_sec=10.0,
            grace_sec=1.0, seeds="test", output_name="ok.json", require_json=True,
            force=False, skip_preflight=True, deadline_file=str(deadline_file),
            manage_lease=True, lease_owner="selftest", commit_sha=head_sha,
        )
        cmd1 = ["python3", "-c", f"import json, time; time.sleep(1.5); open('out/ok.json', 'w').write(json.dumps({{'ok': True, 'run': '{run1}'}}))"]
        cmd_submit(ns1, worker, cmd1)
        # Verify lease is HELD even after submit returned
        lease_node = WORKER_TO_LEASE_NODE[worker_name]
        st_lease = so09_lease.read_lease(lease_node, check_remote=True)
        assert st_lease is not None and st_lease.get("job") == run1, f"Lease not held across detached run: {st_lease}"

        remote_root = resolve_remote_root(worker["ssh_host"], worker)
        for _ in range(30):
            st = reconcile_remote_run(worker["ssh_host"], f"{remote_root}/so09_runs/{run1}")
            if not st.get("_alive") and st.get("terminal_status") is not None:
                break
            time.sleep(0.5)
        assert st["terminal_status"] == "OK", f"Expected OK, got {st}"
        fetch1 = cmd_fetch(worker, worker_name, run1, td_path, release_lease=True)
        assert fetch1["checksums_verified"] >= 1
        assert so09_lease.read_lease(lease_node) is None, "Lease was not released after fetch!"
        ssh_run(worker["ssh_host"], f"rm -rf {shlex.quote(remote_root + '/so09_runs/' + run1)}")
        print(json.dumps({"self_test": "PASS", "campaign": "SO-09", "worker": worker_name, "lease_held_through_fetch": True, "commit_sha": head_sha, "verified_at_utc": utc_now()}, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="SO-09 Portable Remote SSH Runner")
    parser.add_argument("--workers-file", default=str(DEFAULT_WORKERS_FILE))
    parser.add_argument("--deadline-file", default=str(_CACHE_DEADLINE))
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--worker", default="gamian")

    sub = parser.add_subparsers(dest="subcmd")
    p_pre = sub.add_parser("preflight")
    p_pre.add_argument("--worker", default="gamian")

    p_sub = sub.add_parser("submit")
    p_sub.add_argument("--worker", default="gamian")
    p_sub.add_argument("--run-id", required=True)
    p_sub.add_argument("--commit-sha", required=True, help="Expected git commit SHA (or prefix >=7 chars, or HEAD)")
    p_sub.add_argument("--src-dir", default=str(EXP_DIR / "src"))
    p_sub.add_argument("--build-cmd", default=None)
    p_sub.add_argument("--est-sec", type=float, default=60.0)
    p_sub.add_argument("--max-wall", type=float, default=None)
    p_sub.add_argument("--reserve-sec", type=float, default=300.0)
    p_sub.add_argument("--grace-sec", type=float, default=3.0)
    p_sub.add_argument("--seeds", default="")
    p_sub.add_argument("--output-name", default=None)
    p_sub.add_argument("--require-json", action="store_true")
    p_sub.add_argument("--force", action="store_true")
    p_sub.add_argument("--skip-preflight", action="store_true")
    p_sub.add_argument("--manage-lease", action="store_true")
    p_sub.add_argument("--lease-owner", default="coordinator")
    p_sub.add_argument("cmd", nargs=argparse.REMAINDER)

    p_st = sub.add_parser("status")
    p_st.add_argument("--worker", default="gamian")
    p_st.add_argument("--run-id", required=True)

    p_lg = sub.add_parser("logs")
    p_lg.add_argument("--worker", default="gamian")
    p_lg.add_argument("--run-id", required=True)
    p_lg.add_argument("--tail", type=int, default=50)

    p_ca = sub.add_parser("cancel")
    p_ca.add_argument("--worker", default="gamian")
    p_ca.add_argument("--run-id", required=True)
    p_ca.add_argument("--release-lease", action="store_true")

    p_fe = sub.add_parser("fetch")
    p_fe.add_argument("--worker", default="gamian")
    p_fe.add_argument("--run-id", required=True)
    p_fe.add_argument("--dest", required=True)
    p_fe.add_argument("--release-lease", action="store_true")

    args = parser.parse_args()
    workers_file = Path(args.workers_file)
    if args.self_test:
        return run_self_test(args.worker, workers_file, Path(args.deadline_file))
    if not args.subcmd:
        parser.error("Subcommand or --self-test required")
    worker = get_worker(workers_file, args.worker)
    if args.subcmd == "preflight":
        print(json.dumps(cmd_preflight(worker, args.worker), indent=2))
        return 0
    if args.subcmd == "submit":
        cmd = args.cmd[1:] if (args.cmd and args.cmd[0] == "--") else args.cmd
        if not cmd:
            parser.error("Command required after --")
        print(json.dumps(cmd_submit(args, worker, cmd), indent=2))
        return 0
    if args.subcmd == "status":
        remote_root = resolve_remote_root(worker["ssh_host"], worker)
        print(json.dumps(reconcile_remote_run(worker["ssh_host"], f"{remote_root}/so09_runs/{args.run_id}"), indent=2))
        return 0
    if args.subcmd == "logs":
        print(cmd_logs(worker, args.run_id, args.tail))
        return 0
    if args.subcmd == "cancel":
        print(json.dumps(cmd_cancel(worker, args.worker, args.run_id, args.release_lease), indent=2))
        return 0
    if args.subcmd == "fetch":
        print(json.dumps(cmd_fetch(worker, args.worker, args.run_id, Path(args.dest), args.release_lease), indent=2))
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
