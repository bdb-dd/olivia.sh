#!/usr/bin/env python3
"""Prefix-sticky HTTP proxy for E co-located llama-server processes on 1 GPU.

Stdlib-only (runs on compute nodes without third-party packages). Routes each
OpenAI-compatible request deterministically to one of the local llama-server
backends so multi-turn agentic conversations always hit the same server process
and retain their warm KV cache / SWA checkpoints.

Routing key priority:
  1. `X-Session-Id` or `X-Conversation-Id` HTTP header
  2. Prefix fingerprint of `messages` (first system + first user message) for
     `/v1/chat/completions` — identical across all turns of a conversation
  3. Prefix fingerprint of `prompt` for `/v1/completions`
  4. Round-robin fallback

Health & discovery:
  - GET /health     -> 200 iff ALL backends report 200 (503 otherwise)
  - GET /v1/models  -> proxied from backend 0 (for model_router.py / clients)
  - GET /slots      -> JSON map of backend_url -> slots list
  - GET /metrics    -> concatenated Prometheus metrics tagged by backend
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import sys
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import List, Optional, Tuple


class Backend:
    def __init__(self, url: str, index: int):
        parsed = urllib.parse.urlparse(url)
        self.url = url.rstrip("/")
        self.host = parsed.hostname or "127.0.0.1"
        self.port = parsed.port or 80
        self.index = index


def _extract_sticky_key(headers, body_bytes: bytes) -> Optional[str]:
    for hdr in ("X-Session-Id", "X-Conversation-Id", "x-session-id", "x-conversation-id"):
        val = headers.get(hdr)
        if val:
            return f"hdr:{val.strip()}"

    if not body_bytes:
        return None
    try:
        data = json.loads(body_bytes)
    except Exception:
        return None
    if not isinstance(data, dict):
        return None

    # OpenAI chat completions: fingerprint the immutable conversation opening
    # (optional system prompt + first user message). Every subsequent turn of
    # the same agentic loop keeps these identical.
    msgs = data.get("messages")
    if isinstance(msgs, list) and msgs:
        parts = []
        for m in msgs:
            if not isinstance(m, dict):
                continue
            role = str(m.get("role", ""))
            content = m.get("content", "")
            if isinstance(content, list):
                content = json.dumps(content, sort_keys=True)
            parts.append(f"{role}:{str(content)[:2048]}")
            if role == "user":
                break
        if parts:
            return "chat:" + "|".join(parts)

    prompt = data.get("prompt")
    if isinstance(prompt, str) and prompt:
        return "prompt:" + prompt[:2048]
    return None


class StickyProxyServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, server_address, backends: List[Backend], connect_timeout: float = 10.0):
        super().__init__(server_address, StickyProxyHandler)
        self.backends = backends
        self.connect_timeout = connect_timeout
        self._rr_lock = threading.Lock()
        self._rr_idx = 0

    def pick_backend(self, key: Optional[str]) -> Backend:
        if len(self.backends) == 1:
            return self.backends[0]
        if key:
            digest = hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest, "big") % len(self.backends)
            return self.backends[idx]
        with self._rr_lock:
            idx = self._rr_idx % len(self.backends)
            self._rr_idx += 1
        return self.backends[idx]

    def probe_health(self, backend: Backend, timeout: float = 2.0) -> bool:
        conn = None
        try:
            conn = http.client.HTTPConnection(backend.host, backend.port, timeout=timeout)
            conn.request("GET", "/health")
            resp = conn.getresponse()
            resp.read()
            return resp.status == 200
        except Exception:
            return False
        finally:
            if conn:
                conn.close()


class StickyProxyHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args) -> None:
        # Keep proxy logs concise and timestamped
        ts = time.strftime("%H:%M:%S")
        sys.stderr.write(f"[{ts}] {self.address_string()} - {fmt % args}\n")
        sys.stderr.flush()

    def _send_json(self, status: int, obj: dict) -> None:
        payload = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(payload)

    def _read_body(self) -> bytes:
        length = int(self.headers.get("Content-Length", "0") or "0")
        return self.rfile.read(length) if length > 0 else b""

    def _forward(self, backend: Backend, method: str, path: str, body: bytes) -> None:
        conn = None
        try:
            # No read timeout: long 131K prefills and reasoning generations take minutes.
            conn = http.client.HTTPConnection(backend.host, backend.port, timeout=self.server.connect_timeout)
            conn.connect()
            conn.sock.settimeout(None)

            fwd_headers = {}
            for k, v in self.headers.items():
                kl = k.lower()
                if kl in ("host", "connection", "transfer-encoding", "keep-alive", "proxy-connection"):
                    continue
                fwd_headers[k] = v
            fwd_headers["Host"] = f"{backend.host}:{backend.port}"
            fwd_headers["Connection"] = "close"
            if body:
                fwd_headers["Content-Length"] = str(len(body))

            conn.request(method, path, body=body if body else None, headers=fwd_headers)
            resp = conn.getresponse()

            self.send_response(resp.status, resp.reason)
            content_type = ""
            is_chunked = False
            for k, v in resp.getheaders():
                kl = k.lower()
                if kl in ("connection", "keep-alive", "proxy-connection"):
                    continue
                if kl == "transfer-encoding" and "chunked" in v.lower():
                    is_chunked = True
                    continue
                if kl == "content-type":
                    content_type = v.lower()
                self.send_header(k, v)
            self.send_header("X-Olivia-Backend", f"ep{backend.index}")
            self.send_header("Connection", "close")
            if is_chunked:
                self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()

            if is_chunked or "text/event-stream" in content_type:
                # Stream SSE line-by-line without buffering tokens
                while True:
                    chunk = resp.readline() if "text/event-stream" in content_type else resp.read(4096)
                    if not chunk:
                        break
                    if is_chunked:
                        self.wfile.write(f"{len(chunk):x}\r\n".encode("ascii") + chunk + b"\r\n")
                    else:
                        self.wfile.write(chunk)
                    self.wfile.flush()
                if is_chunked:
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
            else:
                data = resp.read()
                if data:
                    self.wfile.write(data)
                    self.wfile.flush()
        except BrokenPipeError:
            pass
        except Exception as exc:
            try:
                self._send_json(502, {"error": {"message": f"backend ep{backend.index} error: {exc}", "type": "proxy_error"}})
            except Exception:
                pass
        finally:
            if conn:
                conn.close()

    def do_GET(self) -> None:
        if self.path == "/health":
            statuses = [self.server.probe_health(b) for b in self.server.backends]
            healthy = sum(1 for ok in statuses if ok)
            total = len(statuses)
            code = 200 if healthy == total and total > 0 else 503
            self._send_json(code, {"status": "ok" if code == 200 else "degraded", "healthy": healthy, "total": total})
            return

        if self.path == "/v1/models" or self.path == "/models":
            self._forward(self.server.backends[0], "GET", self.path, b"")
            return

        if self.path == "/slots":
            out = {}
            for b in self.server.backends:
                conn = None
                try:
                    conn = http.client.HTTPConnection(b.host, b.port, timeout=3.0)
                    conn.request("GET", "/slots")
                    resp = conn.getresponse()
                    raw = resp.read()
                    out[f"ep{b.index}"] = json.loads(raw) if resp.status == 200 else {"status": resp.status}
                except Exception as exc:
                    out[f"ep{b.index}"] = {"error": str(exc)}
                finally:
                    if conn:
                        conn.close()
            self._send_json(200, out)
            return

        if self.path == "/metrics":
            chunks = []
            for b in self.server.backends:
                conn = None
                try:
                    conn = http.client.HTTPConnection(b.host, b.port, timeout=3.0)
                    conn.request("GET", "/metrics")
                    resp = conn.getresponse()
                    text = resp.read().decode("utf-8", errors="replace")
                    if resp.status == 200:
                        chunks.append(f"# === ep{b.index} ({b.url}) ===\n{text}\n")
                except Exception as exc:
                    chunks.append(f"# === ep{b.index} ERROR: {exc} ===\n")
                finally:
                    if conn:
                        conn.close()
            payload = "".join(chunks).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; version=0.0.4")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(payload)
            return

        backend = self.server.pick_backend(_extract_sticky_key(self.headers, b""))
        self._forward(backend, "GET", self.path, b"")

    def do_POST(self) -> None:
        body = self._read_body()
        key = _extract_sticky_key(self.headers, body)
        backend = self.server.pick_backend(key)
        self._forward(backend, "POST", self.path, body)


def main() -> int:
    ap = argparse.ArgumentParser(description="Prefix-sticky proxy for co-located llama-server instances.")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--backends", required=True, help="Comma-separated backend URLs (e.g. http://127.0.0.1:8100,http://127.0.0.1:8101)")
    ap.add_argument("--connect-timeout", type=float, default=10.0)
    args = ap.parse_args()

    urls = [u.strip() for u in args.backends.split(",") if u.strip()]
    if not urls:
        print("Error: --backends must contain at least one URL", file=sys.stderr)
        return 2

    backends = [Backend(u, i) for i, u in enumerate(urls)]
    server = StickyProxyServer((args.host, args.port), backends, connect_timeout=args.connect_timeout)
    print(f"[sticky-proxy] Listening on {args.host}:{args.port} -> {[b.url for b in backends]}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
