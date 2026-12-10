"""A local recording proxy between the `bonez` harness and the Bonez gateway.

The harness sends its memory calls (`/memory/seed`, `/memory/touch`, `/memory/capture`) and its System Model tools
(`/graph/*`) to `BONEZ_GATEWAY_URL`; model calls go to `BONEZ_CONDUCTOR_URL` and never pass through here. Pointing
`BONEZ_GATEWAY_URL` at this proxy gives the benchmark two things without changing the product:

* a record of every memory exchange (what the seed showed, what on-touch recalled, what each capture posted, which
  memories the agent fetched or saved), which is the raw material of the learning trace; and
* the switch for the no-memory arm (`memory_off=True`): the seed keeps its org/graph block but shows no memories,
  on-touch recalls nothing, and captures are acknowledged and dropped, so nothing is learned and nothing is recalled.
"""

from __future__ import annotations

import http.client
import json
import logging
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlsplit

logger = logging.getLogger(__name__)

#: Paths whose request and response bodies are logged in full (capped by BODY_CAP).
RECORDED_PREFIXES = ("/memory/", "/graph/", "/system-model/")
BODY_CAP = 400_000
_HOP_BY_HOP = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "host",
    "content-length",
    "accept-encoding",
}


def _json(raw: bytes) -> Any:
    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return None


def _clip(raw: bytes) -> Any:
    parsed = _json(raw)
    if parsed is not None:
        text = json.dumps(parsed)
        return parsed if len(text) <= BODY_CAP else {"_truncated": text[:BODY_CAP]}
    return raw[:4000].decode("utf-8", "replace")


class GatewayProxy:
    """Forward everything to `upstream`; record memory traffic; optionally switch memory off."""

    def __init__(self, upstream: str, log_path: str, *, memory_off: bool) -> None:
        parts = urlsplit(upstream.rstrip("/"))
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise ValueError(f"bad gateway url: {upstream!r}")
        self.upstream = parts
        self.memory_off = memory_off
        self._log_path = log_path
        self._log_lock = threading.Lock()
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        self._server.daemon_threads = True
        self._thread = threading.Thread(
            target=self._server.serve_forever, name="bonez-gateway-proxy", daemon=True
        )
        self._thread.start()

    @property
    def url(self) -> str:
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}"

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()

    def record(self, entry: dict[str, Any]) -> None:
        entry.setdefault("ts", time.time())
        line = json.dumps(entry, default=str)
        with self._log_lock, open(self._log_path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    # -- the memory-off answers --------------------------------------------------------------

    def _intercept(self, method: str, path: str) -> tuple[int, dict[str, Any]] | None:
        """A canned answer for the no-memory arm, or None to forward."""
        if not self.memory_off or method != "POST":
            return None
        route = path.split("?", 1)[0]
        if route == "/memory/touch":
            return 200, {"memories": [], "activity": []}
        if route == "/memory/capture":
            return 202, {"accepted": True, "job_id": "clbench-memory-off-dropped"}
        if route == "/memory/saved":
            return 200, {"memories": []}
        if route in ("/graph/write", "/system-model/write"):
            return 403, {
                "error": {
                    "code": "scope_refused",
                    "detail": "memory is off in this benchmark arm",
                }
            }
        return None

    def _rewrite(self, path: str, status: int, body: bytes) -> bytes:
        """In the no-memory arm the seed still tells the session its org and graph, but shows no memory."""
        if (
            not self.memory_off
            or status != 200
            or path.split("?", 1)[0] != "/memory/seed"
        ):
            return body
        data = _json(body)
        if not isinstance(data, dict):
            return body
        data["block"] = ""
        for key in ("memories", "items"):
            if key in data:
                data[key] = []
        data["truncated"] = False
        return json.dumps(data).encode("utf-8")

    # -- plumbing ----------------------------------------------------------------------------

    def _handler(self) -> type[BaseHTTPRequestHandler]:
        proxy = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(
                self, *_args: Any
            ) -> None:  # silence the default stderr log
                return

            def _send(
                self, status: int, headers: list[tuple[str, str]], body: bytes
            ) -> None:
                self.send_response(status)
                for key, value in headers:
                    if key.lower() not in _HOP_BY_HOP:
                        self.send_header(key, value)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _relay(self) -> None:
                started = time.time()
                length = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(length) if length else b""
                path = self.path
                recorded = path.startswith(RECORDED_PREFIXES)
                entry: dict[str, Any] = {
                    "method": self.command,
                    "path": path,
                    "session": self.headers.get("x-bonez-session"),
                }
                if recorded:
                    entry["request"] = _clip(body)

                canned = proxy._intercept(self.command, path)
                if canned is not None:
                    status, payload = canned
                    raw = json.dumps(payload).encode("utf-8")
                    entry.update(
                        status=status,
                        intercepted=True,
                        ms=int((time.time() - started) * 1000),
                    )
                    if recorded:
                        entry["response"] = payload
                    # Logged before the reply, so a caller holding its answer finds the exchange recorded.
                    proxy.record(entry)
                    self._send(status, [("Content-Type", "application/json")], raw)
                    return

                up = proxy.upstream
                conn_cls = (
                    http.client.HTTPSConnection
                    if up.scheme == "https"
                    else http.client.HTTPConnection
                )
                conn = conn_cls(up.hostname, up.port, timeout=600)
                headers = {
                    k: v
                    for k, v in self.headers.items()
                    if k.lower() not in _HOP_BY_HOP
                }
                headers["Host"] = up.netloc
                logged = False
                try:
                    conn.request(
                        self.command,
                        (up.path or "") + path,
                        body=body or None,
                        headers=headers,
                    )
                    resp = conn.getresponse()
                    resp_headers = resp.getheaders()
                    if "text/event-stream" in (resp.getheader("Content-Type") or ""):
                        self._stream(resp, resp_headers)
                        entry.update(status=resp.status, streamed=True)
                        return
                    raw = resp.read()
                    raw = proxy._rewrite(path, resp.status, raw)
                    entry["status"] = resp.status
                    if recorded:
                        entry["response"] = _clip(raw)
                        if proxy.memory_off and path.startswith("/memory/seed"):
                            entry["rewritten"] = True
                    entry["ms"] = int((time.time() - started) * 1000)
                    proxy.record(entry)
                    logged = True
                    self._send(resp.status, resp_headers, raw)
                except Exception as exc:  # noqa: BLE001 - an upstream failure is answered, recorded and survived
                    if not logged:
                        entry.update(status=502, error=f"{type(exc).__name__}: {exc}")
                        entry["ms"] = int((time.time() - started) * 1000)
                        proxy.record(entry)
                        logged = True
                    try:
                        self._send(
                            502,
                            [("Content-Type", "application/json")],
                            b'{"code":"proxy_upstream_error"}',
                        )
                    except Exception:  # noqa: BLE001
                        pass
                finally:
                    conn.close()
                    if not logged:
                        entry["ms"] = int((time.time() - started) * 1000)
                        proxy.record(entry)

            def _stream(
                self,
                resp: http.client.HTTPResponse,
                resp_headers: list[tuple[str, str]],
            ) -> None:
                self.send_response(resp.status)
                for key, value in resp_headers:
                    if key.lower() not in _HOP_BY_HOP:
                        self.send_header(key, value)
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                while True:
                    chunk = (
                        resp.read1(65536)
                        if hasattr(resp, "read1")
                        else resp.read(65536)
                    )
                    if not chunk:
                        break
                    self.wfile.write(f"{len(chunk):X}\r\n".encode() + chunk + b"\r\n")
                    self.wfile.flush()
                self.wfile.write(b"0\r\n\r\n")

            do_GET = do_POST = do_PUT = do_PATCH = do_DELETE = _relay

        return Handler
