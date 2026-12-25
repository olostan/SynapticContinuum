#!/usr/bin/env python3
"""Tests for the GPU lease helpers against a PRIVATE resource-leased daemon.

Never talks to the real daemon and never touches a GPU. Needs the daemon binary
($RLEASE_DAEMON, `resource-leased` on PATH or ~/.local/bin) and a C++ compiler
for the native half; each part is skipped if its tool is missing.

    python3 v4/tools/test_gpu_lease.py
"""

from __future__ import annotations

import http.client
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

TOOLS_DIR = Path(__file__).resolve().parent
V4_DIR = TOOLS_DIR.parent
sys.path.insert(0, str(TOOLS_DIR))

import rlease_lease  # noqa: E402
from rlease_lease import EXIT_BUSY, LeaseError, llm_lease  # noqa: E402

DAEMON = os.environ.get("RLEASE_DAEMON") or shutil.which("resource-leased") or shutil.which(
    "resource-leased", path=str(Path.home() / ".local/bin")
)
CXX = shutil.which(os.environ.get("CXX") or "g++")
ROUTER = "http://127.0.0.1:8080/v1"

CONFIG = """
http: ""
history_file: ""
sweep_interval: 200ms
resources:
  gpu0: {}
  gpu1: {}
  llm:
    endpoint: "http://127.0.0.1:8080"
    requires: [gpu0, gpu1]
    shared_by: use
"""


def clean_env(**extra: str) -> dict:
    env = {k: v for k, v in os.environ.items() if not k.startswith(("V4_GPU_LEASE", "RLEASE_"))}
    env.update(extra)
    return env


class Daemon:
    def __init__(self, root: Path) -> None:
        self.socket = str(root / "rl.sock")
        config = root / "config.yaml"
        config.write_text(CONFIG)
        self.proc = subprocess.Popen(
            [DAEMON, "daemon", "--config", str(config), "--socket", self.socket],
            env=clean_env(),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        deadline = time.monotonic() + 10
        while True:
            try:
                self.status()
                return
            except OSError:
                if time.monotonic() > deadline:
                    self.stop()
                    raise
                time.sleep(0.05)

    def status(self) -> dict:
        conn = rlease_lease._UnixConnection(self.socket, timeout=5)
        try:
            conn.request("GET", "/v1/status")
            return json.loads(conn.getresponse().read())
        finally:
            conn.close()

    def holders(self, name: str) -> list:
        res = next(r for r in self.status()["resources"] if r["name"] == name)
        return res.get("leases") or []

    def wait_free(self, name: str, timeout: float = 5.0) -> bool:
        deadline = time.monotonic() + timeout
        while self.holders(name):
            if time.monotonic() > deadline:
                return False
            time.sleep(0.05)
        return True

    def take(self, resource: str, use: str = "") -> tuple:
        """Hold a lease as another tenant; close both returned objects to release."""
        return rlease_lease._acquire(
            self.socket,
            {"resource": resource, "use": use, "owner": "other", "hold_connection": True, "progress": True},
            0,
        )

    def stop(self) -> None:
        self.proc.terminate()
        self.proc.wait(timeout=10)


def release(stream: tuple) -> None:
    conn, resp = stream
    resp.close()
    conn.close()


@unittest.skipUnless(DAEMON, "resource-leased binary not found")
class PrivateDaemonCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory(prefix="rl")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.daemon = Daemon(self.root)
        self.addCleanup(self.daemon.stop)


class PythonLlmLeaseTest(PrivateDaemonCase):
    def setUp(self) -> None:
        super().setUp()
        patcher = mock.patch.dict(os.environ, clean_env(RLEASE_SOCKET=self.daemon.socket, V4_GPU_LEASE_WAIT="0"), clear=True)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_no_daemon_is_a_no_op_unless_required(self) -> None:
        os.environ["RLEASE_SOCKET"] = str(self.root / "absent.sock")
        with llm_lease(ROUTER, "m") as lease:
            self.assertEqual((lease.resource, lease.waited_sec), ("", 0.0))
        os.environ["V4_GPU_LEASE"] = "required"
        with self.assertRaises(LeaseError):
            with llm_lease(ROUTER, "m"):
                pass

    def test_grant_and_release(self) -> None:
        with llm_lease("http://localhost:8080/v1", "org/model:q4") as lease:
            self.assertEqual(lease.resource, "llm")
            (held,) = self.daemon.holders("gpu0")
            self.assertEqual((held["resource"], held["use"]), ("llm", "org/model:q4"))
            self.assertTrue(held["owner"].startswith("synaptic-v4:"))
        self.assertTrue(self.daemon.wait_free("llm"))

    def test_off_mode_and_foreign_endpoints_take_no_lease(self) -> None:
        for url in ("http://10.0.0.5:8080/v1", "http://127.0.0.1:9999/v1"):
            with llm_lease(url, "m") as lease:
                self.assertEqual(lease.resource, "")
                self.assertEqual(self.daemon.holders("llm"), [])
        os.environ["V4_GPU_LEASE"] = "off"
        with llm_lease(ROUTER, "m"):
            self.assertEqual(self.daemon.holders("llm"), [])

    def test_endpoint_matching(self) -> None:
        match = rlease_lease.endpoint_matches
        self.assertTrue(match("http://127.0.0.1:8080", "http://localhost:8080/v1"))
        self.assertTrue(match("http://localhost:8080/", "http://[::1]:8080/v1"))
        self.assertTrue(match("http://127.0.0.1:8080/v1", "http://127.0.0.1:8080/v1"))
        self.assertFalse(match("http://127.0.0.1:8080", "http://127.0.0.1:8420/v1"))
        self.assertFalse(match("http://127.0.0.1:8080", "http://m5.local:8080/v1"))

    def test_busy_exits_75_and_is_not_an_ordinary_exception(self) -> None:
        other = self.daemon.take("gpu1")
        self.addCleanup(release, other)
        with self.assertRaises(LeaseError) as caught:
            try:
                with llm_lease(ROUTER, "m"):
                    self.fail("must not run without a lease")
            except Exception:  # what the organ tools do around model calls
                self.fail("lease refusal was swallowed")
        self.assertEqual(caught.exception.code, EXIT_BUSY)

    def test_waits_visibly_and_reports_waited_time(self) -> None:
        other = self.daemon.take("gpu1")
        threading.Timer(0.5, release, (other,)).start()
        os.environ["V4_GPU_LEASE_WAIT"] = "20s"
        with mock.patch("sys.stderr") as err:
            with llm_lease(ROUTER, "m") as lease:
                self.assertGreater(lease.waited_sec, 0.3)
        self.assertIn("waiting for llm", "".join(c.args[0] for c in err.write.call_args_list))

    def test_refcount_shares_one_lease(self) -> None:
        with llm_lease(ROUTER, "m"):
            with llm_lease(ROUTER, "m"):
                self.assertEqual(len(self.daemon.holders("llm")), 1)
            self.assertEqual(len(self.daemon.holders("llm")), 1)
        self.assertTrue(self.daemon.wait_free("llm"))

    def test_process_death_releases(self) -> None:
        code = (
            "import sys, time; sys.path.insert(0, sys.argv[1]); from rlease_lease import llm_lease\n"
            f"with llm_lease({ROUTER!r}, 'm'):\n    print('held', flush=True); time.sleep(60)\n"
        )
        child = subprocess.Popen([sys.executable, "-c", code, str(TOOLS_DIR)], stdout=subprocess.PIPE, text=True)
        self.addCleanup(child.stdout.close)
        self.assertEqual(child.stdout.readline().strip(), "held")
        self.assertEqual(len(self.daemon.holders("llm")), 1)
        child.kill()
        child.wait()
        self.assertTrue(self.daemon.wait_free("llm"))

    def test_unusable_daemon_names_the_escape_hatch(self) -> None:
        stale = str(self.root / "stale.sock")
        s = socket.socket(socket.AF_UNIX)
        s.bind(stale)
        s.close()
        os.environ["RLEASE_SOCKET"] = stale
        with self.assertRaises(LeaseError) as caught:
            with llm_lease(ROUTER, "m"):
                pass
        self.assertEqual(caught.exception.code, 1)
        self.assertIn("V4_GPU_LEASE=off", str(caught.exception))


@unittest.skipUnless(CXX, "no C++ compiler")
class NativeLeaseTest(PrivateDaemonCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.build = tempfile.TemporaryDirectory(prefix="rlcc")
        cls.binary = str(Path(cls.build.name) / "v4_test_gpu_lease")
        subprocess.run(
            [CXX, "-std=c++17", "-Wall", "-Wextra", "-Werror", "-pthread",
             str(V4_DIR / "apps/v4_test_gpu_lease.cpp"), "-o", cls.binary],
            check=True,
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls.build.cleanup()

    def env(self, **extra: str) -> dict:
        extra.setdefault("RLEASE_SOCKET", self.daemon.socket)
        extra.setdefault("V4_GPU_LEASE_WAIT", "0")
        return clean_env(**extra)

    def run_hold(self, *groups: str, **extra: str) -> subprocess.CompletedProcess:
        return subprocess.run([self.binary, "hold", *groups], env=self.env(**extra), input="",
                              capture_output=True, text=True, timeout=60)

    def start_hold(self, *groups: str, **extra: str) -> subprocess.Popen:
        child = subprocess.Popen([self.binary, "hold", *groups], env=self.env(**extra),
                                 stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)

        def cleanup() -> None:
            child.kill()
            child.communicate()

        self.addCleanup(cleanup)
        return child

    def test_pci_order_mapping(self) -> None:
        proc_dir = self.root / "gpus"
        for bus in ("0000:68:00.0", "0000:1a:00.0"):
            (proc_dir / bus).mkdir(parents=True)
        for bus, want in (("0000:1A:00.0", "0"), ("0000:68:00.0", "1"), ("0000:02:00.0", "-1")):
            out = subprocess.run([self.binary, "index", str(proc_dir), bus], capture_output=True, text=True, check=True)
            self.assertEqual(out.stdout.strip(), want, bus)

    def test_no_daemon_off_and_required(self) -> None:
        absent = str(self.root / "absent.sock")
        quiet = self.run_hold("0", RLEASE_SOCKET=absent)
        self.assertEqual((quiet.returncode, quiet.stderr), (0, ""))
        self.assertEqual(self.run_hold("0", RLEASE_SOCKET=absent, V4_GPU_LEASE="required").returncode, 1)
        other = self.daemon.take("gpu0")
        self.addCleanup(release, other)
        off = self.run_hold("0", V4_GPU_LEASE="off")
        self.assertEqual((off.returncode, off.stderr), (0, ""))
        self.assertEqual(self.run_hold("0", V4_GPU_LEASE="of").returncode, 1)

    def test_grant_refcount_and_release_on_kill(self) -> None:
        child = self.start_hold("1", "1")
        self.assertEqual(child.stdout.readline().strip(), "held")
        (held,) = self.daemon.holders("gpu1")  # two calls from two threads, one lease
        self.assertEqual(held["owner"], "synaptic-v4:v4_test_gpu_lease")
        self.assertEqual(self.daemon.holders("gpu0"), [])
        child.kill()
        self.assertTrue(self.daemon.wait_free("gpu1"))

    def test_busy_is_75_with_and_without_waiting(self) -> None:
        other = self.daemon.take("llm", "qwen")
        self.addCleanup(release, other)
        for wait in ("0", "1s"):
            done = self.run_hold("0", V4_GPU_LEASE_WAIT=wait)
            self.assertEqual(done.returncode, EXIT_BUSY, done.stderr)
            self.assertIn("V4_GPU_LEASE=off", done.stderr)
        self.assertIn("waiting for gpu0", done.stderr)

    def test_multi_gpu_is_ordered_and_never_waits_downwards(self) -> None:
        child = self.start_hold("1,0")
        self.assertEqual(child.stdout.readline().strip(), "held")
        self.assertEqual(len(self.daemon.holders("gpu0")) + len(self.daemon.holders("gpu1")), 2)
        child.communicate(input="")
        self.assertTrue(self.daemon.wait_free("gpu0") and self.daemon.wait_free("gpu1"))
        other = self.daemon.take("gpu0")
        self.addCleanup(release, other)
        started = time.monotonic()
        done = self.run_hold("1", "0", V4_GPU_LEASE_WAIT="30s")
        self.assertEqual(done.returncode, EXIT_BUSY, done.stderr)
        self.assertLess(time.monotonic() - started, 10)


if __name__ == "__main__":
    unittest.main(verbosity=2)
