"""Lightweight stdlib HTTP/HTTPS pacing proxy for rate-limited LLM endpoints.

Run inside the agent container on localhost when ``request_cooldown_sec > 0`` is
configured on ``RadioBenchOpenCode``. Serializes upstream dispatches so
consecutive LLM requests start at least ``cooldown`` seconds apart, streams SSE
responses through unchanged, and retries transient HTTP 429 / 5xx responses.
"""

from __future__ import annotations

import argparse
import http.client
import http.server
import ssl
import sys
import threading
import time
import urllib.parse
from pathlib import Path

_HOP_BY_HOP = frozenset(
    {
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
    }
)


def _read_chunked_body(rfile) -> bytes:
    chunks: list[bytes] = []
    while True:
        line = rfile.readline()
        if not line:
            break
        size_str = line.split(b";", 1)[0].strip()
        if not size_str:
            continue
        size = int(size_str, 16)
        if size == 0:
            while True:
                trailer = rfile.readline()
                if not trailer or trailer in (b"\r\n", b"\n"):
                    break
            break
        chunks.append(rfile.read(size))
        rfile.readline()  # trailing CRLF
    return b"".join(chunks)


def make_handler_class(
    upstream_base: str,
    cooldown_sec: float,
    max_retries: int = 5,
    upstream_timeout_sec: float = 600.0,
) -> type[http.server.BaseHTTPRequestHandler]:
    parsed = urllib.parse.urlsplit(upstream_base.rstrip("/"))
    scheme = parsed.scheme.lower()
    host = parsed.hostname or ""
    port = parsed.port or (443 if scheme == "https" else 80)
    host_header = parsed.netloc
    ssl_ctx = ssl.create_default_context() if scheme == "https" else None

    pace_lock = threading.Lock()
    last_dispatch: list[float] = [0.0]

    def wait_cooldown(extra_delay: float = 0.0) -> None:
        with pace_lock:
            now = time.monotonic()
            target = last_dispatch[0] + max(cooldown_sec, extra_delay)
            if last_dispatch[0] > 0.0 and target > now:
                time.sleep(target - now)
            last_dispatch[0] = time.monotonic()

    class PacingProxyHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args) -> None:  # noqa: A002
            sys.stderr.write(f"[cooldown-proxy] {format % args}\n")
            sys.stderr.flush()

        def _forward(self) -> None:
            te = (self.headers.get("Transfer-Encoding") or "").lower()
            if "chunked" in te:
                body = _read_chunked_body(self.rfile)
            else:
                cl = int(self.headers.get("Content-Length") or "0")
                body = self.rfile.read(cl) if cl > 0 else b""

            fwd_headers = {k: v for k, v in self.headers.items() if k.lower() not in _HOP_BY_HOP}
            fwd_headers["Host"] = host_header
            if body:
                fwd_headers["Content-Length"] = str(len(body))
            fwd_headers["Connection"] = "close"

            resp = None
            conn = None
            extra_delay = 0.0
            for attempt in range(max_retries + 1):
                wait_cooldown(extra_delay)
                extra_delay = 0.0
                conn = (
                    http.client.HTTPSConnection(
                        host, port, timeout=upstream_timeout_sec, context=ssl_ctx
                    )
                    if scheme == "https"
                    else http.client.HTTPConnection(host, port, timeout=upstream_timeout_sec)
                )
                try:
                    conn.request(self.command, self.path, body=body, headers=fwd_headers)
                    resp = conn.getresponse()
                except Exception as exc:
                    conn.close()
                    if attempt >= max_retries:
                        self.send_error(502, f"Upstream proxy error: {exc}")
                        return
                    extra_delay = max(cooldown_sec, 5.0 * (attempt + 1))
                    continue

                if resp.status == 404 and attempt < max_retries:
                    err_body = resp.read()
                    if b"Model '' was not found" in err_body:
                        conn.close()
                        extra_delay = cooldown_sec
                        self.log_message(
                            "Transient HTTP 404 empty-model from upstream (attempt %d/%d); "
                            "retrying after %.1fs",
                            attempt + 1,
                            max_retries + 1,
                            extra_delay,
                        )
                        continue
                    # Real 404: replay buffered body back to caller unchanged.
                    self.send_response(resp.status, resp.reason)
                    for k, v in resp.getheaders():
                        if k.lower() not in _HOP_BY_HOP:
                            self.send_header(k, v)
                    self.send_header("Content-Length", str(len(err_body)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(err_body)
                    self.wfile.flush()
                    self.close_connection = True
                    conn.close()
                    return

                if resp.status in (429, 502, 503, 504) and attempt < max_retries:
                    retry_after = resp.getheader("Retry-After") or ""
                    try:
                        ra_sec = float(retry_after)
                    except ValueError:
                        ra_sec = 0.0
                    resp.read()
                    conn.close()
                    extra_delay = max(ra_sec, cooldown_sec)
                    self.log_message(
                        "HTTP %d from upstream (attempt %d/%d); retrying after %.1fs",
                        resp.status,
                        attempt + 1,
                        max_retries + 1,
                        extra_delay,
                    )
                    continue
                break

            assert resp is not None and conn is not None
            try:
                self.send_response(resp.status, resp.reason)
                resp_cl = resp.getheader("Content-Length")
                use_chunked = resp_cl is None
                for k, v in resp.getheaders():
                    kl = k.lower()
                    if kl in _HOP_BY_HOP:
                        continue
                    self.send_header(k, v)
                if use_chunked:
                    self.send_header("Transfer-Encoding", "chunked")
                else:
                    self.send_header("Content-Length", resp_cl)
                self.send_header("Connection", "close")
                self.end_headers()

                while True:
                    chunk = resp.read1(8192)
                    if not chunk:
                        break
                    if use_chunked:
                        self.wfile.write(f"{len(chunk):x}\r\n".encode("ascii"))
                        self.wfile.write(chunk)
                        self.wfile.write(b"\r\n")
                    else:
                        self.wfile.write(chunk)
                    self.wfile.flush()
                if use_chunked:
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
                self.close_connection = True
            finally:
                conn.close()

        do_GET = _forward
        do_POST = _forward
        do_PUT = _forward
        do_DELETE = _forward
        do_PATCH = _forward
        do_OPTIONS = _forward

    return PacingProxyHandler


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--upstream", required=True)
    ap.add_argument("--port", type=int, default=18999)
    ap.add_argument("--cooldown", type=float, default=30.0)
    ap.add_argument("--max-retries", type=int, default=5)
    ap.add_argument("--ready-file", type=Path, default=None)
    args = ap.parse_args(argv)

    handler_cls = make_handler_class(
        args.upstream,
        cooldown_sec=args.cooldown,
        max_retries=args.max_retries,
    )
    server = http.server.ThreadingHTTPServer(("127.0.0.1", args.port), handler_cls)
    if args.ready_file is not None:
        args.ready_file.write_text(f"{args.port}\n", encoding="utf-8")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
