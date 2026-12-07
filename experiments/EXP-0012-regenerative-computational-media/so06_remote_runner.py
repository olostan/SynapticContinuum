#!/usr/bin/env python3
"""
SO-06 Portable Remote SSH Runner for CUDA Workers (e.g., gamian RTX 4050).

Reads private worker config outside git (~/.config/synaptic-continuum/workers.json)
and enforces global deadline, isolated rsync staging, detached setsid execution
wrapped by so06_watchdog.py, run_manifest.json provenance, reconnect reconciliation,
duplicate-launch prevention, and SHA-256 verified artifact fetch.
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
WATCHDOG_PATH = EXP_DIR / "so06_watchdog.py"
DEFAULT_WORKERS_FILE = Path.home() / ".config/synaptic-continuum/workers.json"
_CACHE_DEADLINE = Path.home() / ".cache/synaptic-continuum/SO06/so06-20261207/SO06_DEADLINE.json"


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def load_workers(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(
            f"Worker config not found at {path}. Copy workers.example.json there and fill in ssh_host."
        )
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


def get_heavy_cutoff_unix(cfg: dict) -> float:
    if "heavy_cutoff_unix" in cfg:
        return float(cfg["heavy_cutoff_unix"])
    return float(cfg["heavy_cutoff_epoch"])


def ssh_run(ssh_host: str, script: str, check: bool = True, timeout: int = 30) -> subprocess.CompletedProcess:
    cmd = [
        "ssh",
        "-o", "BatchMode=yes",
        "-o", "ConnectTimeout=10",
        ssh_host,
        "bash", "-l", "-s",
    ]
    return subprocess.run(cmd, input=script, capture_output=True, text=True, check=check, timeout=timeout)


def git_provenance() -> dict:
    def _run(args: list[str]) -> str:
        r = subprocess.run(args, cwd=str(EXP_DIR), capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else "unknown"

    commit = _run(["git", "rev-parse", "HEAD"])
    tree = _run(["git", "rev-parse", "HEAD^{tree}"])
    dirty = bool(_run(["git", "status", "--porcelain"]))
    return {"git_commit": commit, "git_tree": tree, "git_dirty": dirty}


def resolve_remote_root(ssh_host: str, remote_root: str) -> str:
    r = ssh_run(ssh_host, f"eval echo {remote_root}")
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
        kv = {}
        for line in r.stdout.strip().splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                kv[k.strip()] = v.strip()
        ram_free_mb = int(kv.get("RAM_FREE_MB", "0"))
        disk_free_mb = int(kv.get("DISK_FREE_MB", "0"))
        tools_ok = kv.get("TOOLS_OK", "0") == "1"
        ram_ok = ram_free_mb >= min(2048, worker.get("ram_cap_mb", 4096))
        return {
            "worker": worker_name,
            "ssh_host": ssh_host,
            "backend": "cpu",
            "cpu_cores": int(kv.get("CPU_CORES", "0")),
            "gpp": kv.get("GPP_VER", "unknown"),
            "threads_cap": worker.get("threads_cap", 8),
            "gpu_name": "cpu-only",
            "driver_version": "none",
            "nvcc": "none",
            "ram_free_mb": ram_free_mb,
            "disk_free_mb": disk_free_mb,
            "tools_ok": tools_ok,
            "preflight_ok": bool(tools_ok and ram_ok),
            "checked_at_utc": utc_now(),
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
    kv = {}
    for line in r.stdout.strip().splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            kv[k.strip()] = v.strip()

    gpu_parts = [p.strip() for p in kv.get("GPU", "").split(",")]
    gpu_name = gpu_parts[0] if len(gpu_parts) > 0 else "unknown"
    driver = gpu_parts[1] if len(gpu_parts) > 1 else "unknown"
    vram_total_mb = int(gpu_parts[2].replace("MiB", "").strip()) if len(gpu_parts) > 2 else 0
    vram_free_mb = int(gpu_parts[3].replace("MiB", "").strip()) if len(gpu_parts) > 3 else 0
    temp_c = int(gpu_parts[4].strip()) if len(gpu_parts) > 4 else -1
    ram_free_mb = int(kv.get("RAM_FREE_MB", "0"))
    disk_free_mb = int(kv.get("DISK_FREE_MB", "0"))
    tools_ok = kv.get("TOOLS_OK", "0") == "1"

    vram_ok = vram_free_mb >= worker.get("vram_headroom_mb", 1024)
    ram_ok = ram_free_mb >= min(1024, worker.get("ram_cap_mb", 4096))

    return {
        "worker": worker_name,
        "ssh_host": ssh_host,
        "backend": "cuda",
        "backend": worker.get("backend", "cuda"),
        "cuda_arch": worker.get("cuda_arch", "none"),
        "gpu_name": gpu_name,
        "driver_version": driver,
        "nvcc": kv.get("NVCC", "unknown"),
        "vram_total_mb": vram_total_mb,
        "vram_free_mb": vram_free_mb,
        "gpu_temp_c": temp_c,
        "ram_free_mb": ram_free_mb,
        "disk_free_mb": disk_free_mb,
        "tools_ok": tools_ok,
        "preflight_ok": bool(tools_ok and vram_ok and ram_ok),
        "checked_at_utc": utc_now(),
    }


def reconcile_remote_run(ssh_host: str, run_dir: str) -> dict:
    """Inspect remote run_dir, reconcile manifest with live PID / exit_code / audit / sha256."""
    py_script = f"""
import hashlib, json, os, pathlib

run_dir = pathlib.Path({run_dir!r})
manifest_p = run_dir / "run_manifest.json"
if not manifest_p.exists():
    print(json.dumps({{"error": "MANIFEST_NOT_FOUND", "run_dir": str(run_dir)}}))
    raise SystemExit(0)

manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
pid_p = run_dir / "run.pid"
alive = False
pid = None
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
    # Reconcile terminal state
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
                h = hashlib.sha256(f.read_bytes()).hexdigest()
                checksums[str(f.relative_to(run_dir))] = h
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
    deadline_cfg = load_deadline(Path(args.deadline_file))
    remaining_global = get_heavy_cutoff_unix(deadline_cfg) - time.time()
    if args.est_sec > remaining_global - args.reserve_sec:
        raise RuntimeError(
            f"Admission denied locally: est_sec={args.est_sec} > remaining={remaining_global:.1f} - reserve={args.reserve_sec}"
        )

    remote_root = resolve_remote_root(ssh_host, worker["remote_root"])
    run_dir = f"{remote_root}/runs/{args.run_id}"

    # Duplicate-launch prevention
    dup_check = ssh_run(
        ssh_host,
        f"if [ -f {shlex.quote(run_dir + '/run_manifest.json')} ]; then echo EXISTS; else echo NEW; fi",
    )
    if dup_check.stdout.strip() == "EXISTS" and not args.force:
        raise RuntimeError(f"Duplicate launch prevented: {run_dir}/run_manifest.json already exists (use --force to overwrite).")

    # Preflight info for manifest
    pf = cmd_preflight(worker, args.worker)
    if not pf["preflight_ok"] and not args.skip_preflight:
        raise RuntimeError(f"Preflight failed on {args.worker}: {json.dumps(pf)}")

    # Create remote directories
    ssh_run(ssh_host, f"mkdir -p {shlex.quote(run_dir)}/{{src,build,out}}")

    # Rsync source + watchdog
    src_local = Path(args.src_dir).resolve()
    subprocess.run(
        [
            "rsync", "-az", "--delete",
            "--exclude", "build/", "--exclude", "runs/", "--exclude", ".git/",
            f"{src_local}/",
            f"{ssh_host}:{run_dir}/src/",
        ],
        check=True,
    )
    # Also ensure so06_watchdog.py and Makefile.cuda are synced
    subprocess.run(
        ["rsync", "-az", str(WATCHDOG_PATH), f"{ssh_host}:{run_dir}/so06_watchdog.py"],
        check=True,
    )
    mk_cuda = EXP_DIR / "Makefile.cuda"
    if mk_cuda.exists():
        subprocess.run(
            ["rsync", "-az", str(mk_cuda), f"{ssh_host}:{run_dir}/src/Makefile.cuda"],
            check=True,
        )

    # Optional remote build step
    if args.build_cmd:
        build_script = f"set -e; cd {shlex.quote(run_dir + '/src')}; {args.build_cmd}"
        br = ssh_run(ssh_host, build_script, check=False, timeout=180)
        if br.returncode != 0:
            raise RuntimeError(f"Remote build failed (rc={br.returncode}):\n{br.stdout}\n{br.stderr}")

    manifest = {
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
        "finished_at_utc": None,
        "terminal_status": None,
        "sha256_checksums": {},
        **git_provenance(),
    }

    # Upload initial manifest
    manifest_json = json.dumps(manifest, indent=2)
    ssh_run(ssh_host, f"cat > {shlex.quote(run_dir + '/run_manifest.json')} <<'EOF'\n{manifest_json}\nEOF")

    # Build watchdog command
    wd_args = [
        "python3", f"{run_dir}/so06_watchdog.py",
        "--name", args.run_id,
        "--override-cutoff-sec", f"{remaining_global:.3f}",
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

    # Detached setsid launch so SSH disconnects immediately
    launch_res = ssh_run(
        ssh_host,
        f"setsid nohup bash {shlex.quote(run_dir + '/launch.sh')} </dev/null >/dev/null 2>&1 & echo $!",
    )
    pid = launch_res.stdout.strip()
    manifest["launcher_pid"] = int(pid) if pid.isdigit() else pid
    return manifest


def cmd_logs(worker: dict, run_id: str, tail: int) -> str:
    ssh_host = worker["ssh_host"]
    remote_root = resolve_remote_root(ssh_host, worker["remote_root"])
    run_dir = f"{remote_root}/runs/{run_id}"
    script = f"""
for f in stdout.log stderr.log audit.jsonl; do
  echo "=== $f ==="
  if [ -f {shlex.quote(run_dir)}/$f ]; then
    tail -n {tail} {shlex.quote(run_dir)}/$f
  else
    echo "(missing)"
  fi
done
"""
    return ssh_run(ssh_host, script).stdout


def cmd_cancel(worker: dict, run_id: str) -> dict:
    ssh_host = worker["ssh_host"]
    remote_root = resolve_remote_root(ssh_host, worker["remote_root"])
    run_dir = f"{remote_root}/runs/{run_id}"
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
    return {"cancel_output": r.stdout.strip(), "manifest": rec}


def cmd_fetch(worker: dict, run_id: str, dest_dir: Path) -> dict:
    ssh_host = worker["ssh_host"]
    remote_root = resolve_remote_root(ssh_host, worker["remote_root"])
    run_dir = f"{remote_root}/runs/{run_id}"

    # Reconcile before fetching so sha256_checksums are populated
    manifest = reconcile_remote_run(ssh_host, run_dir)
    if manifest.get("_alive"):
        raise RuntimeError(f"Run {run_id} is still running (PID {manifest.get('_live_pid')}). Wait or cancel first.")

    local_run = dest_dir / run_id
    local_run.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "rsync", "-az",
            f"{ssh_host}:{run_dir}/out",
            f"{ssh_host}:{run_dir}/run_manifest.json",
            f"{ssh_host}:{run_dir}/audit.jsonl",
            f"{ssh_host}:{run_dir}/stdout.log",
            f"{ssh_host}:{run_dir}/stderr.log",
            f"{local_run}/",
        ],
        check=True,
    )

    # Verify SHA-256 checksums locally
    verified = {}
    for rel_path, expected_hash in manifest.get("sha256_checksums", {}).items():
        lp = local_run / rel_path
        if not lp.exists():
            raise RuntimeError(f"Fetched artifact missing: {lp}")
        actual_hash = hashlib.sha256(lp.read_bytes()).hexdigest()
        if actual_hash != expected_hash:
            raise RuntimeError(f"SHA-256 mismatch for {lp}: expected {expected_hash}, got {actual_hash}")
        verified[rel_path] = actual_hash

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

    ts = int(time.time())
    with tempfile.TemporaryDirectory(prefix="so06_remote_st_") as td:
        td_path = Path(td)

        # 1. SSH disconnect + detached completion + fetch + SHA-256 verification
        run1 = f"st_ok_{ts}"
        ns1 = argparse.Namespace(
            worker=worker_name, run_id=run1, src_dir=str(EXP_DIR / "src"),
            build_cmd=None, est_sec=5.0, max_wall=20.0, reserve_sec=10.0,
            grace_sec=1.0, seeds="test", output_name="ok.json", require_json=True,
            force=False, skip_preflight=True, deadline_file=str(deadline_file),
        )
        cmd1 = ["python3", "-c", f"import json, time; time.sleep(1.0); open('out/ok.json', 'w').write(json.dumps({{'ok': True, 'run': '{run1}'}}))"]
        m1 = cmd_submit(ns1, worker, cmd1)

        # Duplicate-launch prevention check
        dup_blocked = False
        try:
            cmd_submit(ns1, worker, cmd1)
        except RuntimeError as e:
            if "Duplicate launch prevented" in str(e):
                dup_blocked = True
        assert dup_blocked, "Duplicate launch was NOT prevented!"

        # Wait for detached job to finish
        remote_root = resolve_remote_root(worker["ssh_host"], worker["remote_root"])
        for _ in range(30):
            st = reconcile_remote_run(worker["ssh_host"], f"{remote_root}/runs/{run1}")
            if not st.get("_alive") and st.get("terminal_status") is not None:
                break
            time.sleep(0.5)
        assert st["terminal_status"] == "OK", f"Expected OK, got {st}"
        fetch1 = cmd_fetch(worker, run1, td_path)
        assert fetch1["checksums_verified"] >= 1

        # 2. Timeout invalidation + descendant tree kill on remote worker
        run2 = f"st_to_{ts}"
        ns2 = argparse.Namespace(
            worker=worker_name, run_id=run2, src_dir=str(EXP_DIR / "src"),
            build_cmd=None, est_sec=1.0, max_wall=1.5, reserve_sec=10.0,
            grace_sec=0.5, seeds="test", output_name="partial.json", require_json=False,
            force=False, skip_preflight=True, deadline_file=str(deadline_file),
        )
        cmd2 = [
            "bash", "-c",
            "python3 -c \"import subprocess, time; open('out/partial.json','w').write('{\\\"p\\\":1}'); c=subprocess.Popen(['sleep','30']); open('out/child.pid','w').write(str(c.pid)); time.sleep(30)\"",
        ]
        cmd_submit(ns2, worker, cmd2)
        for _ in range(30):
            st2 = reconcile_remote_run(worker["ssh_host"], f"{remote_root}/runs/{run2}")
            if not st2.get("_alive") and st2.get("terminal_status") is not None:
                break
            time.sleep(0.5)
        assert st2["terminal_status"] == "PER_JOB_MAX_WALL_EXCEEDED", f"Expected timeout, got {st2}"
        fetch2 = cmd_fetch(worker, run2, td_path)
        assert (td_path / run2 / "out/partial.json.INVALID_PARTIAL").exists()
        assert (td_path / run2 / "out/partial.json.INVALID_TIMEOUT.json").exists()
        child_pid = (td_path / run2 / "out/child.pid").read_text().strip()
        alive_chk = ssh_run(worker["ssh_host"], f"kill -0 {child_pid} 2>/dev/null && echo ALIVE || echo DEAD")
        assert alive_chk.stdout.strip() == "DEAD", f"Remote descendant {child_pid} survived!"

        # Clean up self-test run dirs on remote
        ssh_run(worker["ssh_host"], f"rm -rf {shlex.quote(remote_root + '/runs/' + run1)} {shlex.quote(remote_root + '/runs/' + run2)}")

        print(json.dumps({
            "self_test": "PASS",
            "worker": worker_name,
            "preflight_ok": True,
            "detached_ssh_ok": True,
            "duplicate_launch_blocked": dup_blocked,
            "fetch_sha256_verified": fetch1["checksums_verified"],
            "remote_timeout_invalidated": True,
            "remote_descendant_killed": True,
            "verified_at_utc": utc_now(),
        }, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="SO-06 Portable Remote SSH Runner")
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

    p_fe = sub.add_parser("fetch")
    p_fe.add_argument("--worker", default="gamian")
    p_fe.add_argument("--run-id", required=True)
    p_fe.add_argument("--dest", required=True)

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
    elif args.subcmd == "submit":
        cmd = args.cmd
        if cmd and cmd[0] == "--":
            cmd = cmd[1:]
        if not cmd:
            parser.error("Command required after --")
        print(json.dumps(cmd_submit(args, worker, cmd), indent=2))
        return 0
    elif args.subcmd == "status":
        remote_root = resolve_remote_root(worker["ssh_host"], worker["remote_root"])
        print(json.dumps(reconcile_remote_run(worker["ssh_host"], f"{remote_root}/runs/{args.run_id}"), indent=2))
        return 0
    elif args.subcmd == "logs":
        print(cmd_logs(worker, args.run_id, args.tail))
        return 0
    elif args.subcmd == "cancel":
        print(json.dumps(cmd_cancel(worker, args.run_id), indent=2))
        return 0
    elif args.subcmd == "fetch":
        print(json.dumps(cmd_fetch(worker, args.run_id, Path(args.dest)), indent=2))
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
