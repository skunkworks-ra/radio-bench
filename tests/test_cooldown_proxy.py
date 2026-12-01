"""Unit tests for the in-container LLM request cooldown proxy."""

from __future__ import annotations

import http.client
import http.server
import threading
import time

from radio_bench._cooldown_proxy import make_handler_class


def _start_server(handler_cls: type[http.server.BaseHTTPRequestHandler]):
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, port


def test_cooldown_paces_requests_and_retries_429() -> None:
    arrival_times: list[float] = []
    call_count = 0

    class MockUpstream(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args) -> None:  # noqa: A002
            pass

        def do_POST(self) -> None:
            nonlocal call_count
            call_count += 1
            arrival_times.append(time.monotonic())
            cl = int(self.headers.get("Content-Length") or "0")
            body = self.rfile.read(cl)
            if call_count == 2:
                self.send_response(429, "Too Many Requests")
                self.send_header("Retry-After", "0.2")
                self.send_header("Content-Length", "0")
                self.send_header("Connection", "close")
                self.end_headers()
                return
            if self.path.endswith("/stream"):
                self.send_response(200, "OK")
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.send_header("Connection", "close")
                self.end_headers()
                for part in (b"data: one\n\n", b"data: two\n\n"):
                    self.wfile.write(f"{len(part):x}\r\n".encode("ascii") + part + b"\r\n")
                    self.wfile.flush()
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
                return
            out = b"echo:" + body
            self.send_response(200, "OK")
            self.send_header("Content-Length", str(len(out)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(out)

    up_srv, up_port = _start_server(MockUpstream)
    proxy_cls = make_handler_class(f"http://127.0.0.1:{up_port}", cooldown_sec=0.25, max_retries=3)
    px_srv, px_port = _start_server(proxy_cls)
    try:
        c1 = http.client.HTTPConnection("127.0.0.1", px_port, timeout=5)
        c1.request("POST", "/api/v1/chat/completions", body=b"hello")
        r1 = c1.getresponse()
        assert r1.status == 200
        assert r1.read() == b"echo:hello"
        c1.close()

        c2 = http.client.HTTPConnection("127.0.0.1", px_port, timeout=5)
        c2.request("POST", "/api/v1/stream", body=b"stream")
        r2 = c2.getresponse()
        assert r2.status == 200
        assert r2.read() == b"data: one\n\ndata: two\n\n"
        c2.close()

        assert call_count == 3  # 1st ok, 2nd 429, 3rd retried ok
        assert arrival_times[1] - arrival_times[0] >= 0.22
        assert arrival_times[2] - arrival_times[1] >= 0.22
    finally:
        px_srv.shutdown()
        px_srv.server_close()
        up_srv.shutdown()
        up_srv.server_close()
