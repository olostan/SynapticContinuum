#!/usr/bin/env python3
"""Tests for the GPU lease helpers against a PRIVATE resource-leased daemon.

Never talks to the real daemon and never touches a GPU. Needs the daemon binary
($RLEASE_DAEMON, `resource-leased` on PATH or ~/.local/bin) and a C++ compiler
for the native half; each part is skipped if its tool is missing.

    python3 v4/tools/test_gpu_lease.py
"""

from __future__ import annotations

import http.server
import json
import os
from pathlib import Path
import select
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock
import urllib.request

TOOLS_DIR = Path(__file__).resolve().parent
V4_DIR = TOOLS_DIR.parent
sys.path.insert(0, str(TOOLS_DIR))

import rlease_lease  # noqa: E402
from rlease_lease import EXIT_BUSY, EXIT_LOST, LeaseError, llm_lease  # noqa: E402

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
  gpu0: {env: {CUDA_VISIBLE_DEVICES: "%(gpu0)s"}}
  gpu1: {env: {CUDA_VISIBLE_DEVICES: "1"}}
  llm:
    endpoint: "http://127.0.0.1:%(router)d"
    requires: [gpu0, gpu1]
    shared_by: use
  embed:
    endpoint: "http://127.0.0.1:%(embed)d"
    shared_by: use
"""


def clean_env(**extra: str) -> dict:
    env = {k: v for k, v in os.environ.items() if not k.startswith(("V4_GPU_LEASE", "RLEASE_"))}
    env.update(extra)
    return env


class Daemon:
    def __init__(self, root: Path, router: int = 8080, embed: int = 8081, gpu0: str = "0", extra: str = "") -> None:
        self.socket = str(root / "rl.sock")
        self.config = root / "config.yaml"
        self.config.write_text(CONFIG % {"router": router, "embed": embed, "gpu0": gpu0} + extra)
        self.start()

    def start(self) -> None:
        self.proc = subprocess.Popen(
            [DAEMON, "daemon", "--config", str(self.config), "--socket", self.socket],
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

    def take(self, resource: str, use: str = "", wait: float = 0) -> socket.socket:
        """Hold a lease as another tenant; close the returned socket to release."""
        return rlease_lease._acquire(
            self.socket,
            {"resource": resource, "use": use, "owner": "other", "hold_connection": True, "progress": True},
            wait,
        )

    def release_by_api(self, name: str) -> None:
        """Release every holder of `name` through the API, as an operator could."""
        for held in self.holders(name):
            conn = rlease_lease._UnixConnection(self.socket, timeout=5)
            try:
                conn.request("POST", "/v1/release", json.dumps({"resource": held["resource"], "token": held["lease_id"]}))
                assert json.loads(conn.getresponse().read())["released"]
            finally:
                conn.close()

    def queue(self) -> list:
        return self.status()["queue"]

    def stop(self, kill: bool = False) -> None:
        self.proc.kill() if kill else self.proc.terminate()
        self.proc.wait(timeout=10)


def release(stream: socket.socket) -> None:
    stream.close()


def wait_until(condition, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError("condition not reached")
        time.sleep(0.02)


class FakeModelServer:
    """Loopback stand-in for a llama.cpp server. `delay` stalls POSTs; `aborted`
    records that a client hung up during the stall."""

    def __init__(self, dim: int = 768) -> None:
        self.requests: list = []
        self.delay = 0.0
        self.aborted = threading.Event()
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args: object) -> None:
                pass

            def reply(self, body: dict) -> None:
                data = json.dumps(body).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self) -> None:
                self.reply({"data": []})

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append(body)
                if outer.delay and select.select([self.connection], [], [], outer.delay)[0]:
                    outer.aborted.set()
                    return
                if self.path.endswith("/embeddings"):
                    rows = [{"index": i, "embedding": [1.0] * dim} for i in range(len(body["input"]))]
                    self.reply({"data": rows})
                else:
                    content = json.dumps({"decision": "OK", "candidates": [{"text": "a vase", "confidence": 0.5}]})
                    self.reply({"choices": [{"message": {"content": content}}]})

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.port = self.server.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}/v1"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()


def fresh_process_state(test: unittest.TestCase) -> None:
    """Undo the helper's deliberately sticky per-process state between tests."""
    for name in ("_managed_socket", "_lost"):
        patcher = mock.patch.object(rlease_lease, name, None)
        patcher.start()
        test.addCleanup(patcher.stop)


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
        fresh_process_state(self)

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
        rlease_lease._managed_socket = None  # as in a fresh process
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

    def test_one_lease_per_request_so_waiters_get_a_turn(self) -> None:
        got: list = []
        with llm_lease(ROUTER, "m"):
            with llm_lease(ROUTER, "m"):  # shared_by use: same model runs side by side
                self.assertEqual(len(self.daemon.holders("llm")), 2)
            waiter = threading.Thread(target=lambda: got.append(self.daemon.take("gpu0", wait=20)))
            waiter.start()
            wait_until(self.daemon.queue)
            with self.assertRaises(LeaseError) as caught:  # a later request may not overtake
                with llm_lease(ROUTER, "m"):
                    pass
            self.assertEqual(caught.exception.kind, "busy")
        waiter.join(timeout=10)
        self.assertEqual(len(got), 1)
        release(got[0])

    def test_model_ids_are_never_rewritten(self) -> None:
        for model in ("a b", "x" * 129, "", "m\u00e9"):
            with self.assertRaises(LeaseError):
                with llm_lease(ROUTER, model):
                    pass
        self.assertEqual(self.daemon.holders("llm"), [])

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

    def test_unusable_daemon_fails_closed_without_suggesting_a_bypass(self) -> None:
        stale = str(self.root / "stale.sock")
        s = socket.socket(socket.AF_UNIX)
        s.bind(stale)
        s.close()
        os.environ["RLEASE_SOCKET"] = stale
        with self.assertRaises(LeaseError) as caught:
            with llm_lease(ROUTER, "m"):
                pass
        self.assertEqual(caught.exception.code, 1)
        self.assertNotIn("V4_GPU_LEASE", str(caught.exception))

    def test_missing_and_mistyped_socket(self) -> None:
        os.environ["RLEASE_SOCKET"] = str(self.root / "typo.sock")
        with llm_lease(ROUTER, "m") as lease:  # auto: intentionally fail-open
            self.assertEqual(lease.resource, "")

    def test_a_seen_daemon_is_never_downgraded(self) -> None:
        with llm_lease(ROUTER, "m"):
            pass
        self.daemon.stop()
        Path(self.daemon.socket).unlink(missing_ok=True)
        with self.assertRaises(LeaseError) as caught:
            with llm_lease(ROUTER, "m"):
                self.fail("must not run unleased")
        self.assertEqual(caught.exception.code, 1)

    def test_required_refuses_unmatched_and_ambiguous_endpoints(self) -> None:
        wrong_port = "http://127.0.0.1:9999/v1"
        with llm_lease(wrong_port, "m") as lease:
            self.assertEqual(lease.resource, "")
        os.environ["V4_GPU_LEASE"] = "required"
        with self.assertRaises(LeaseError):
            with llm_lease(wrong_port, "m"):
                pass
        other = Path(tempfile.mkdtemp(dir=self.root))
        twin = Daemon(other, extra='  twin:\n    endpoint: "http://localhost:8080"\n')
        self.addCleanup(twin.stop)
        for mode in ("auto", "required"):
            os.environ.update(RLEASE_SOCKET=twin.socket, V4_GPU_LEASE=mode)
            rlease_lease._managed_socket = None
            with self.assertRaises(LeaseError) as caught:
                with llm_lease(ROUTER, "m"):
                    pass
            self.assertIn("several resources", str(caught.exception))


class LostLeaseTest(PrivateDaemonCase):
    def setUp(self) -> None:
        super().setUp()
        self.server = FakeModelServer()
        self.addCleanup(self.server.stop)
        self.daemon.stop()
        self.daemon = Daemon(self.root, router=self.server.port)
        self.addCleanup(self.daemon.stop)
        patcher = mock.patch.dict(os.environ, clean_env(RLEASE_SOCKET=self.daemon.socket, V4_GPU_LEASE_WAIT="0"), clear=True)
        patcher.start()
        self.addCleanup(patcher.stop)
        fresh_process_state(self)

    def post(self) -> bytes:
        request = urllib.request.Request(f"{self.server.url}/chat/completions", data=b"{}", method="POST")
        with rlease_lease.urlopen(request, timeout=30) as resp:
            return resp.read()

    def check_lost_mid_request(self, lose) -> None:
        self.server.delay = 30.0
        threading.Thread(target=lambda: (wait_until(lambda: self.server.requests), lose()), daemon=True).start()
        started = time.monotonic()
        with self.assertRaises(LeaseError) as caught:
            with llm_lease(self.server.url, "m"):
                self.post()
                self.fail("a result was returned after the lease was lost")
        self.assertEqual((caught.exception.kind, caught.exception.code), ("lost", EXIT_LOST))
        self.assertLess(time.monotonic() - started, 10)
        self.assertTrue(self.server.aborted.wait(5), "request was not aborted")
        with self.assertRaises(LeaseError) as again:  # no silent reacquire
            with llm_lease(self.server.url, "m"):
                pass
        self.assertEqual(again.exception.kind, "lost")

    def test_external_release(self) -> None:
        self.check_lost_mid_request(lambda: self.daemon.release_by_api("llm"))
        self.assertEqual(self.daemon.holders("llm"), [])

    def test_daemon_stop(self) -> None:
        self.check_lost_mid_request(self.daemon.stop)

    def test_daemon_killed_and_restarted(self) -> None:
        restarted = threading.Event()

        def restart() -> None:
            self.daemon.stop(kill=True)
            self.daemon.start()
            restarted.set()

        self.check_lost_mid_request(restart)
        self.assertTrue(restarted.wait(15))
        self.assertEqual(self.daemon.holders("llm"), [])  # the new daemon knows of no lease

    def test_result_already_received_is_still_discarded(self) -> None:
        with self.assertRaises(LeaseError) as caught:
            with llm_lease(self.server.url, "m"):
                self.post()
                self.daemon.release_by_api("llm")
        self.assertEqual(caught.exception.kind, "lost")

    def test_deadline_bounds_the_request(self) -> None:
        self.server.delay = 30.0
        started = time.monotonic()
        with self.assertRaises(LeaseError) as caught:
            with rlease_lease.deadline(started + 1.0), llm_lease(self.server.url, "m"):
                self.post()
        self.assertEqual(caught.exception.kind, "deadline")
        self.assertLess(time.monotonic() - started, 5)
        self.assertTrue(self.daemon.wait_free("llm"))

    def test_deadline_bounds_the_wait(self) -> None:
        other = self.daemon.take("gpu0")
        self.addCleanup(release, other)
        os.environ["V4_GPU_LEASE_WAIT"] = "60s"
        started = time.monotonic()
        with self.assertRaises(LeaseError) as caught:
            with rlease_lease.deadline(started + 1.0), llm_lease(self.server.url, "m"):
                pass
        self.assertEqual(caught.exception.kind, "busy")
        self.assertLess(time.monotonic() - started, 5)
        self.assertEqual(self.server.requests, [])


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

    def check_native_loss(self, lose) -> None:
        child = subprocess.Popen([self.binary, "hold", "0,1"], env=self.env(), stdin=subprocess.PIPE,
                                 stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        self.addCleanup(child.kill)
        self.assertEqual(child.stdout.readline().strip(), "held")
        lose()
        self.assertEqual(child.wait(timeout=10), EXIT_LOST)  # exits by itself; stdin is still open
        err = child.stderr.read()
        for stream in (child.stdin, child.stdout, child.stderr):
            stream.close()
        self.assertIn("FATAL: lost the lease", err)
        self.assertIn("loss-hook", err)

    def test_external_release_ends_the_process(self) -> None:
        self.check_native_loss(lambda: self.daemon.release_by_api("gpu1"))

    def test_daemon_stop_and_kill_end_the_process(self) -> None:
        self.check_native_loss(self.daemon.stop)
        self.daemon.start()
        self.check_native_loss(lambda: self.daemon.stop(kill=True))

    def test_mismatched_daemon_gpu_numbering_fails_closed(self) -> None:
        other = Path(tempfile.mkdtemp(dir=self.root))
        swapped = Daemon(other, gpu0="1")
        self.addCleanup(swapped.stop)
        done = self.run_hold("0", RLEASE_SOCKET=swapped.socket)
        self.assertEqual(done.returncode, 1, done.stderr)
        self.assertIn("CUDA_VISIBLE_DEVICES=1", done.stderr)
        self.assertTrue(swapped.wait_free("gpu0"))

    def test_llm_waiter_between_the_two_gpus(self) -> None:
        """A takes gpu0, then a composite waiter reserves gpu1: A must let go."""
        for b_releases in (True, False):
            tenant = self.daemon.take("gpu0")
            a = self.start_hold("0,1", V4_GPU_LEASE_WAIT="20s" if b_releases else "4s")
            wait_until(lambda: len(self.daemon.queue()) == 1)  # A queues for gpu0, holding nothing
            got: list = []
            b = threading.Thread(target=lambda: got.append(self.daemon.take("llm", "q", wait=15)))
            b.start()
            wait_until(lambda: len(self.daemon.queue()) == 2)
            started = time.monotonic()
            release(tenant)
            b.join(timeout=10)
            self.assertEqual(len(got), 1, "the composite waiter was held up by a partial hold")
            self.assertLess(time.monotonic() - started, 3)
            self.assertEqual({h["resource"] for h in self.daemon.holders("gpu0")}, {"llm"})
            if b_releases:
                release(got[0])
                self.assertEqual(a.stdout.readline().strip(), "held")
                self.assertEqual(len(self.daemon.holders("gpu0") + self.daemon.holders("gpu1")), 2)
                a.communicate(input="")
            else:
                self.assertEqual(a.wait(timeout=15), EXIT_BUSY)
                self.assertEqual([h["resource"] for h in self.daemon.holders("gpu1")], ["llm"])
                release(got[0])
            self.assertTrue(self.daemon.wait_free("gpu0") and self.daemon.wait_free("gpu1"))
            self.assertEqual(self.daemon.queue(), [])

    def test_no_partial_hold_and_single_gpus_stay_independent(self) -> None:
        other = self.daemon.take("gpu1")
        self.addCleanup(release, other)
        done = self.run_hold("0,1", V4_GPU_LEASE_WAIT="2s")
        self.assertEqual(done.returncode, EXIT_BUSY, done.stderr)
        self.assertTrue(self.daemon.wait_free("gpu0"))
        self.assertEqual(self.run_hold("0").returncode, 0)

    def test_busy_is_75_with_and_without_waiting(self) -> None:
        other = self.daemon.take("llm", "qwen")
        self.addCleanup(release, other)
        for wait in ("0", "1s"):
            done = self.run_hold("0", V4_GPU_LEASE_WAIT=wait)
            self.assertEqual(done.returncode, EXIT_BUSY, done.stderr)
            self.assertIn("outer `rlease acquire` covers exactly", done.stderr)
        self.assertIn("waiting for gpu0", done.stderr)

    def test_multi_gpu_and_no_waiting_while_holding(self) -> None:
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
