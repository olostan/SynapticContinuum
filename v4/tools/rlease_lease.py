"""Cooperative `llm` lease from a local `resource-leased` daemon (stdlib only).

Wrap each model request to a llama.cpp router in `llm_lease(base_url, model)`.
Behavior and environment variables: v4/docs/GPU_LEASE.md. In short: no daemon
socket, or an endpoint the daemon does not manage, means nothing happens;
otherwise the request runs only while a lease is held.

v4's Python tools call no CUDA/torch code, so there is no raw-GPU lease here
(native CUDA binaries lease in backends/gpu_lease.hpp).
"""

from __future__ import annotations

import contextlib
import http.client
import json
import math
import os
from pathlib import Path
import re
import socket
import sys
import threading
import time
from typing import Any, Dict, Iterator, Optional, Tuple
import urllib.parse

EXIT_BUSY = 75
EXIT_ERROR = 1


class LeaseError(SystemExit):
    """No lease, so the request must not run.

    Deliberately a SystemExit: the organ tools turn any `Exception` from a model
    call into a result row, which would silently record a refused lease as data.
    Uncaught, it ends a CLI with status `code` (75 = busy).
    """

    def __init__(self, reason: str, code: int = EXIT_ERROR) -> None:
        super().__init__(code)
        self.reason = reason
        print(f"[gpu-lease] ERROR: {reason}", file=sys.stderr, flush=True)

    def __str__(self) -> str:
        return self.reason


class Lease:
    """What `llm_lease` yields. `waited_sec` lets callers keep waiting out of timings."""

    def __init__(self, waited_sec: float = 0.0, resource: str = "") -> None:
        self.waited_sec = waited_sec
        self.resource = resource


def socket_path() -> str:
    """$RLEASE_SOCKET, else the daemon's default. Matches backends/gpu_lease.hpp."""
    if os.environ.get("RLEASE_SOCKET"):
        return os.environ["RLEASE_SOCKET"]
    if os.environ.get("XDG_RUNTIME_DIR"):
        return os.path.join(os.environ["XDG_RUNTIME_DIR"], "resource-leased.sock")
    run_user = f"/run/user/{os.getuid()}/resource-leased.sock"
    if os.path.exists(run_user):
        return run_user
    return f"/tmp/resource-leased-{os.getuid()}.sock"


def lease_required() -> bool:
    mode = os.environ.get("V4_GPU_LEASE") or "auto"
    if mode == "off":
        return False
    if mode not in ("auto", "required"):
        raise LeaseError(f"V4_GPU_LEASE must be auto, off or required, got {mode!r}")
    path = socket_path()
    if os.path.exists(path):
        return True
    if mode == "required":
        raise LeaseError(f"V4_GPU_LEASE=required but there is no resource-leased socket at {path}")
    return False


def parse_duration(text: str) -> int:
    """'90', '90s', '10m', '1h30m' -> seconds."""
    if not re.fullmatch(r"(\d+(\.\d+)?[hms]?)+", text):
        raise LeaseError(f"V4_GPU_LEASE_WAIT is not a duration (e.g. 0, 90s, 10m, 1h): {text!r}")
    units = {"h": 3600, "m": 60, "s": 1, "": 1}
    return math.ceil(sum(float(n) * units[u] for n, u in re.findall(r"(\d+(?:\.\d+)?)([hms]?)", text)))


def _endpoint_key(url: str) -> Tuple[str, int, str]:
    parts = urllib.parse.urlsplit(url)
    host = (parts.hostname or "").lower()
    if host in ("localhost", "::1", "0.0.0.0") or re.fullmatch(r"127(\.\d{1,3}){3}", host):
        host = "loopback"
    return host, parts.port or (443 if parts.scheme == "https" else 80), parts.path.rstrip("/")


def endpoint_matches(endpoint: str, base_url: str) -> bool:
    """True when `base_url` (e.g. http://localhost:8080/v1) is served by `endpoint`."""
    e_host, e_port, e_path = _endpoint_key(endpoint)
    host, port, path = _endpoint_key(base_url)
    return (host, port) == (e_host, e_port) and (path == e_path or path.startswith(e_path + "/"))


class _UnixConnection(http.client.HTTPConnection):
    def __init__(self, path: str, timeout: float) -> None:
        super().__init__("localhost", timeout=timeout)
        self._path = path

    def connect(self) -> None:
        # Not inherited by children. Assigned first so close() also covers a failed connect.
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self._path)


def _unusable(path: str, what: object) -> LeaseError:
    return LeaseError(
        f"resource-leased at {path} is unusable ({what}). Refusing to use the model server without "
        "a lease. Fix the daemon, or set V4_GPU_LEASE=off to bypass leasing."
    )


def _managed_resource(path: str, base_url: str) -> Optional[str]:
    conn = _UnixConnection(path, timeout=10.0)
    try:
        conn.request("GET", "/v1/status")
        resp = conn.getresponse()
        if resp.status != 200:
            raise _unusable(path, f"status returned HTTP {resp.status}")
        for res in json.loads(resp.read())["resources"]:
            if res.get("endpoint") and endpoint_matches(res["endpoint"], base_url):
                return res["name"]
        return None
    except (OSError, http.client.HTTPException, ValueError, KeyError) as exc:
        raise _unusable(path, exc) from exc
    finally:
        conn.close()


def _acquire(path: str, request: Dict[str, Any], wait_s: int) -> Tuple[Any, Any]:
    """Stream-bound acquire. Returns (connection, response); closing both releases."""
    # The daemon may spend up to 60s on an unload command before it grants.
    conn = _UnixConnection(path, timeout=wait_s + 75)
    resp = None
    try:
        conn.request("POST", "/v1/acquire", json.dumps(request), {"Content-Type": "application/json"})
        resp = conn.getresponse()
        while True:
            line = resp.readline()
            if not line:
                raise _unusable(path, "connection closed before a decision")
            reply = json.loads(line)
            if reply.get("acquired"):
                return conn, resp
            if reply.get("queued"):
                holder = (reply.get("lease") or {}).get("owner", "?")
                print(
                    f"[gpu-lease] waiting for {request['resource']} (up to {wait_s}s): queue position "
                    f"{reply.get('position')}, held by \"{holder}\"",
                    file=sys.stderr,
                    flush=True,
                )
                continue
            if reply.get("error") == "busy":
                raise LeaseError(
                    f"{reply.get('message')}; gave up after waiting {wait_s}s. See `rlease status`. "
                    "V4_GPU_LEASE_WAIT sets the wait; V4_GPU_LEASE=off bypasses leasing.",
                    EXIT_BUSY,
                )
            raise _unusable(path, f"{reply.get('error')}: {reply.get('message')}")
    except BaseException as exc:
        if resp is not None:
            resp.close()
        conn.close()
        if isinstance(exc, (OSError, http.client.HTTPException, ValueError)):
            raise _unusable(path, exc) from exc
        raise


# One lease per (resource, use) per process: a second request for the same model
# must not queue behind a waiter that is itself waiting for our first lease.
class _Shared:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.count = 0
        self.stream: Optional[Tuple[Any, Any]] = None


_shared: Dict[Tuple[str, str, str], _Shared] = {}
_shared_guard = threading.Lock()


def _tool_name() -> str:
    return Path(sys.argv[0] or "python").stem.lstrip("-") or "python"


@contextlib.contextmanager
def llm_lease(base_url: str, model: str, *, wait_cap_sec: Optional[float] = None) -> Iterator[Lease]:
    """Hold the lease covering `base_url` with use=<model> for the enclosed request."""
    if not lease_required():
        yield Lease()
        return
    started = time.monotonic()
    path = socket_path()
    resource = _managed_resource(path, base_url)
    if resource is None:  # not a server this daemon manages
        yield Lease()
        return
    use = re.sub(r"[^A-Za-z0-9._:/+-]", "-", model)[:128]
    wait_s = parse_duration(os.environ.get("V4_GPU_LEASE_WAIT") or "5m")
    if wait_cap_sec is not None:
        wait_s = min(wait_s, int(wait_cap_sec))
    with _shared_guard:
        shared = _shared.setdefault((path, resource, use), _Shared())
    with shared.lock:
        if shared.count == 0:
            request = {
                "resource": resource,
                "use": use,
                "owner": f"synaptic-v4:{_tool_name()}",
                "ttl": os.environ.get("V4_GPU_LEASE_TTL") or "5m",
                "priority": os.environ.get("V4_GPU_LEASE_PRIORITY") or "normal",
                "hold_connection": True,
                "progress": True,
            }
            if wait_s > 0:
                request["wait"] = f"{wait_s}s"
            shared.stream = _acquire(path, request, wait_s)
        shared.count += 1
    try:
        yield Lease(time.monotonic() - started, resource)
    finally:
        with shared.lock:
            shared.count -= 1
            if shared.count == 0 and shared.stream is not None:
                conn, resp = shared.stream
                shared.stream = None
                resp.close()
                conn.close()
