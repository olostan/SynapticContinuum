"""Cooperative model-server leases from a local `resource-leased` daemon (stdlib only).

Wrap each model request in `llm_lease(base_url, model)` and send it with
`rlease_lease.urlopen`. Behavior and environment variables: v4/docs/GPU_LEASE.md.
In short: no daemon socket means nothing happens (as does, in auto mode, an
endpoint the daemon does not manage); otherwise the request runs only while a
lease is held, and is aborted and discarded if the lease is lost.

v4's Python tools call no CUDA/torch code, so there is no raw-GPU lease here
(native CUDA binaries lease in backends/gpu_lease.hpp).
"""

from __future__ import annotations

import contextlib
import contextvars
import http.client
import json
import math
import os
from pathlib import Path
import re
import select
import socket
import sys
import threading
import time
from typing import Any, Dict, Iterator, List, Optional, Tuple
import urllib.parse
import urllib.request

EXIT_BUSY = 75
EXIT_ERROR = 1
EXIT_LOST = 76


class LeaseError(SystemExit):
    """No usable lease, so the request must not run or its result must be dropped.

    Deliberately a SystemExit: the organ tools turn any `Exception` from a model
    call into a result row, which would silently record a refused lease as data.
    Uncaught, it ends a CLI with status `code`. `kind` is "busy" (75), "lost"
    (76), "deadline" or "error" (1).
    """

    def __init__(self, reason: str, kind: str = "error") -> None:
        super().__init__({"busy": EXIT_BUSY, "lost": EXIT_LOST}.get(kind, EXIT_ERROR))
        self.kind = kind
        self.reason = reason
        print(f"[gpu-lease] ERROR: {reason}", file=sys.stderr, flush=True)

    def __str__(self) -> str:
        return self.reason


_deadline: contextvars.ContextVar[Optional[float]] = contextvars.ContextVar("lease_deadline", default=None)
_current: contextvars.ContextVar[Optional["Lease"]] = contextvars.ContextVar("lease_current", default=None)
_managed_socket: Optional[str] = None  # sticky once a daemon has been seen
_lost: Optional[str] = None  # sticky: a lost lease is never silently reacquired


@contextlib.contextmanager
def deadline(at_monotonic: float) -> Iterator[None]:
    """Bound every lease and leased request made inside, end to end."""
    token = _deadline.set(at_monotonic)
    try:
        yield
    finally:
        _deadline.reset(token)


def _remaining(cap: float) -> float:
    at = _deadline.get()
    if at is None:
        return cap
    left = at - time.monotonic()
    if left <= 0:
        raise LeaseError("request deadline passed before a lease was granted", "deadline")
    return min(cap, left)


class Lease:
    """What `llm_lease` yields. `waited_sec` lets callers keep waiting out of timings.

    While a request holds a lease, a monitor thread watches the daemon's stream:
    if the daemon ends it (or the deadline passes) the request's sockets are shut
    down, and leaving the context raises `LeaseError`.
    """

    def __init__(self, stream: Optional[socket.socket] = None, waited_sec: float = 0.0, resource: str = "") -> None:
        self.waited_sec = waited_sec
        self.resource = resource
        self._stream = stream
        self._failure = ""  # "lost" or "deadline"
        self._requests: List[socket.socket] = []
        self._guard = threading.Lock()
        if stream is not None:
            self._wake, wake_read = socket.socketpair()
            self._monitor = threading.Thread(target=self._watch, args=(wake_read, _deadline.get()), daemon=True)
            self._monitor.start()

    def _ended(self) -> bool:
        # After a grant the daemon sends nothing until the lease is over.
        return bool(select.select([self._stream], [], [], 0)[0])

    def _watch(self, wake: socket.socket, at: Optional[float]) -> None:
        with wake:
            timeout = None if at is None else max(0.0, at - time.monotonic())
            ready = select.select([self._stream, wake], [], [], timeout)[0]
            if self._stream in ready:
                self._fail("lost")
            elif not ready:
                self._fail("deadline")

    def _fail(self, kind: str) -> None:
        global _lost
        if kind == "lost":
            _lost = f"lost the lease on {self.resource} (released, or resource-leased stopped)"
        with self._guard:
            self._failure = self._failure or kind
            for sock in self._requests:
                _abort(sock)

    def _track(self, sock: socket.socket) -> None:
        with self._guard:
            self._requests.append(sock)
            if self._failure:
                _abort(sock)

    def _close(self) -> str:
        """Release; returns why the request's outcome must be discarded, or ""."""
        if self._stream is None:
            return ""
        if self._ended():
            self._fail("lost")
        with self._wake, contextlib.suppress(OSError):  # the monitor may already be gone
            self._wake.send(b"x")
        self._monitor.join()
        self._stream.close()
        return self._failure


def _abort(sock: socket.socket) -> None:
    with contextlib.suppress(OSError):
        sock.shutdown(socket.SHUT_RDWR)


def urlopen(request: urllib.request.Request, timeout: float) -> Any:
    """`urllib.request.urlopen`, abortable by the lease the caller holds (if any)."""
    lease = _current.get()
    if lease is None:
        return urllib.request.urlopen(request, timeout=timeout)

    def tracked(base: type) -> type:
        class Tracked(base):  # type: ignore[misc,valid-type]
            def connect(self) -> None:
                super().connect()
                lease._track(self.sock)

        return Tracked

    class Http(urllib.request.HTTPHandler):
        def http_open(self, req: Any) -> Any:
            return self.do_open(tracked(http.client.HTTPConnection), req)

    class Https(urllib.request.HTTPSHandler):
        def https_open(self, req: Any) -> Any:
            return self.do_open(tracked(http.client.HTTPSConnection), req)

    return urllib.request.build_opener(Http(), Https()).open(request, timeout=_remaining(timeout))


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


def lease_socket() -> Optional[str]:
    """Discovery: the daemon socket to lease through, or None. Once a daemon has
    been seen this process stays managed: its disappearance is an error."""
    global _managed_socket
    if _managed_socket is not None:
        return _managed_socket
    mode = os.environ.get("V4_GPU_LEASE") or "auto"
    if mode == "off":
        return None
    if mode not in ("auto", "required"):
        raise LeaseError(f"V4_GPU_LEASE must be auto, off or required, got {mode!r}")
    path = socket_path()
    if os.path.exists(path):
        _managed_socket = path
        return path
    if mode == "required":
        raise LeaseError(f"V4_GPU_LEASE=required but there is no resource-leased socket at {path}")
    return None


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
        "a lease; check `systemctl --user status resource-leased`."
    )


def _managed_resource(path: str, base_url: str) -> Optional[str]:
    """The one resource whose endpoint serves `base_url`, or None if unmanaged."""
    conn = _UnixConnection(path, timeout=_remaining(10.0))
    try:
        conn.request("GET", "/v1/status")
        resp = conn.getresponse()
        if resp.status != 200:
            raise _unusable(path, f"status returned HTTP {resp.status}")
        names = [
            res["name"]
            for res in json.loads(resp.read())["resources"]
            if res.get("endpoint") and endpoint_matches(res["endpoint"], base_url)
        ]
    except (OSError, http.client.HTTPException, ValueError, KeyError) as exc:
        raise _unusable(path, exc) from exc
    finally:
        conn.close()
    if len(names) > 1:
        raise LeaseError(f"several resources claim the endpoint {base_url}: {', '.join(names)}")
    if not names and os.environ.get("V4_GPU_LEASE") == "required":
        raise LeaseError(f"V4_GPU_LEASE=required but no resource has an endpoint serving {base_url}")
    return names[0] if names else None


def _acquire(path: str, request: Dict[str, Any], wait_s: float) -> socket.socket:
    """Stream-bound acquire. Returns the connection; closing it releases."""
    if wait_s > 0:
        request = dict(request, wait=f"{max(1, int(wait_s * 1000))}ms")
    body = json.dumps(request).encode()
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)  # not inherited by children
    granted = False
    try:
        # The daemon may spend up to 60s on an unload command before it grants.
        limit = time.monotonic() + _remaining(wait_s + 75)
        sock.settimeout(limit - time.monotonic())
        sock.connect(path)
        # HTTP/1.0: the streamed reply is plain lines, with no chunked framing.
        sock.sendall(
            b"POST /v1/acquire HTTP/1.0\r\nContent-Type: application/json\r\n"
            + f"Content-Length: {len(body)}\r\n\r\n".encode()
            + body
        )
        buf, in_body = b"", False
        while True:
            line, newline, rest = buf.partition(b"\n")
            if not newline:
                left = limit - time.monotonic()
                if left <= 0:
                    raise socket.timeout("no reply in time")
                sock.settimeout(left)
                chunk = sock.recv(4096)
                if not chunk:
                    raise _unusable(path, "connection closed before a decision")
                buf += chunk
                continue
            buf = rest
            if not in_body:
                in_body = line in (b"", b"\r")
                continue
            reply = json.loads(line)
            if reply.get("acquired"):
                if buf:
                    raise _unusable(path, "lease ended as it was granted")
                sock.settimeout(None)
                granted = True
                return sock
            if reply.get("queued"):
                holder = (reply.get("lease") or {}).get("owner", "?")
                print(
                    f"[gpu-lease] waiting for {request['resource']} (up to {wait_s:.1f}s): queue position "
                    f"{reply.get('position')}, held by \"{holder}\"",
                    file=sys.stderr,
                    flush=True,
                )
                continue
            if reply.get("error") == "busy":
                raise LeaseError(
                    f"{reply.get('message')}; gave up after waiting {wait_s:.1f}s. See `rlease status`. "
                    "If your own outer `rlease acquire` covers exactly the server this request uses, "
                    "run with V4_GPU_LEASE=off.",
                    "busy",
                )
            raise _unusable(path, f"{reply.get('error')}: {reply.get('message')}")
    except (OSError, ValueError) as exc:
        if _deadline.get() is not None and time.monotonic() >= _deadline.get():
            raise LeaseError("request deadline passed while waiting for a lease", "busy") from exc
        raise _unusable(path, exc) from exc
    finally:
        if not granted:
            sock.close()


def _tool_name() -> str:
    return Path(sys.argv[0] or "python").stem.lstrip("-") or "python"


@contextlib.contextmanager
def llm_lease(base_url: str, model: str) -> Iterator[Lease]:
    """Hold the lease covering `base_url` with use=<model> for the enclosed request.

    One lease per request, so that waiters are served between requests.
    """
    path = lease_socket()
    if path is None:
        yield Lease()
        return
    if _lost:
        raise LeaseError(f"{_lost}; restart this process once the daemon's users are drained", "lost")
    started = time.monotonic()
    resource = _managed_resource(path, base_url)
    if resource is None:  # not a server this daemon manages
        yield Lease()
        return
    # `use` decides who may share the server, so never rewrite or cut a model id.
    if not re.fullmatch(r"[A-Za-z0-9._:/+-]{1,128}", model):
        raise LeaseError(f"model id {model!r} is not usable as a lease `use` (1-128 of A-Za-z0-9._:/+-)")
    wait_s = parse_duration(os.environ.get("V4_GPU_LEASE_WAIT") or "5m")
    stream = _acquire(
        path,
        {
            "resource": resource,
            "use": model,
            "owner": f"synaptic-v4:{_tool_name()}",
            "ttl": os.environ.get("V4_GPU_LEASE_TTL") or "5m",
            "priority": os.environ.get("V4_GPU_LEASE_PRIORITY") or "normal",
            "hold_connection": True,
            "progress": True,
        },
        _remaining(wait_s),
    )
    lease = Lease(stream, time.monotonic() - started, resource)
    token = _current.set(lease)
    try:
        yield lease
    finally:
        _current.reset(token)
        failure = lease._close()
        if failure == "lost":
            raise LeaseError(f"{_lost}; the request's result is discarded", "lost")
        if failure == "deadline":
            raise LeaseError("request deadline passed during the model request", "deadline")
