"""The app's HTTP server, with exact-origin and cookie authentication.

It listens only on 127.0.0.1 (inside Instinct's Docker container, on the
container's interface, published to the host's 127.0.0.1 only). The Mac app
signs in with a one-time token,
and other apps on this Mac use API keys on ``/v1``. Nothing here is ever
published to other machines: guests use the separate gateway in
``gateway.py``, which has no route to this server.
"""

from __future__ import annotations

import asyncio
import base64
import concurrent.futures
import hmac
import json
import secrets
import threading
import time
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from ..agents.media import MAX_MEDIA_REQUEST_BYTES
from ..common import strict_json
from .openai_api import serve

WEB_ROOT = Path(__file__).with_name("web")
MAX_BODY = 128_000


class AppServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(
        self,
        address,
        service,
        loop,
        *,
        token: str | None = None,
        container: bool = False,
    ):
        # In Instinct's container the server must listen on the container's
        # own interface for Docker to forward the host's 127.0.0.1 port to
        # it; the browser still reaches it as 127.0.0.1, which the origin
        # check below requires.
        allowed = {"127.0.0.1", "0.0.0.0"} if container else {"127.0.0.1"}
        if address[0] not in allowed:
            raise ValueError("the app's own server only binds to 127.0.0.1")
        self.service, self.loop = service, loop
        self.bootstrap_token = token or secrets.token_urlsafe(32)
        self.bootstrap_used = False
        self.session_token = secrets.token_urlsafe(32)
        self._auth_lock = threading.Lock()
        self._auth_failures: list[float] = []
        super().__init__(address, AppHandler)
        self.scheme = "http"
        self.origin = f"http://127.0.0.1:{self.server_port}"

    def auth_throttled(self) -> bool:
        now = time.monotonic()
        with self._auth_lock:
            self._auth_failures = [t for t in self._auth_failures if now - t < 60.0]
            return len(self._auth_failures) >= 30

    def record_auth_failure(self) -> None:
        with self._auth_lock:
            self._auth_failures.append(time.monotonic())


class AppHandler(BaseHTTPRequestHandler):
    server: AppServer

    def log_message(self, *args):
        # Browser credentials and operator briefs never enter access logs.
        return None

    def _send(self, status: int, body: bytes, mime="application/json", headers=()):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'",
        )
        for key, value in headers:
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, value, headers=()):
        self._send(
            status,
            json.dumps(value, ensure_ascii=False, allow_nan=False).encode(),
            headers=headers,
        )

    def _origin_ok(self):
        host = self.headers.get("Host", "")
        origin = self.server.origin
        if host != urlsplit(origin).netloc:
            return False
        return self.headers.get("Origin", origin) == origin and self.headers.get(
            "Sec-Fetch-Site", "same-origin"
        ) in {"same-origin", "none"}

    def _authenticated(self):
        try:
            cookies = SimpleCookie()
            cookies.load(self.headers.get("Cookie", ""))
            value = cookies.get("instinct_session")
            return value is not None and hmac.compare_digest(
                value.value, self.server.session_token
            )
        except Exception:
            return False

    def _body(self, *, limit=MAX_BODY):
        if (
            self.headers.get("Content-Type", "").split(";")[0].strip()
            != "application/json"
        ):
            raise ValueError("requests must be application/json")
        if self.headers.get("Transfer-Encoding"):
            raise ValueError("chunked requests are not supported")
        size = int(self.headers.get("Content-Length", "0"))
        if not 1 <= size <= limit:
            if limit < size <= MAX_MEDIA_REQUEST_BYTES:
                # Read what an image send could carry, so the client gets the
                # 400 rather than a reset from closing mid-upload.
                self.connection.settimeout(1)
                try:
                    self.rfile.read(size)
                except OSError:
                    pass
            raise ValueError(f"request body must contain 1 to {limit} bytes")
        self.connection.settimeout(5)
        data = self.rfile.read(size)
        if len(data) != size:
            raise ValueError("incomplete request body")

        value = strict_json(data)
        json.dumps(value, allow_nan=False)
        if not isinstance(value, dict):
            raise ValueError("request must be a JSON object")
        return value

    def do_GET(self):
        path = urlsplit(self.path).path
        if path.startswith("/v1/"):
            return self._openai("GET", path)
        if not self._origin_ok():
            return self._json(403, {"error": "unexpected origin or host"})
        if path.startswith("/api/"):
            if not self._authenticated():
                return self._json(
                    401,
                    {"error": "Open this window from the Instinct app"},
                )
            if path == "/api/events":
                return self._events()
            parts = path.strip("/").split("/")
            if (
                len(parts) == 4
                and parts[:2] == ["api", "terminals"]
                and parts[3] == "stream"
            ):
                return self._terminal_stream(parts[2])
            query = {}
            if path == "/api/folders":
                query = {
                    k: v[-1] for k, v in parse_qs(urlsplit(self.path).query).items()
                }
            return self._dispatch("GET", path, query)
        files = {
            "/": ("index.html", "text/html; charset=utf-8"),
            "/app.css": ("app.css", "text/css; charset=utf-8"),
            "/app.js": ("app.js", "text/javascript; charset=utf-8"),
            "/vendor/xterm.js": ("vendor/xterm.js", "text/javascript; charset=utf-8"),
            "/vendor/addon-fit.js": (
                "vendor/addon-fit.js",
                "text/javascript; charset=utf-8",
            ),
            "/vendor/xterm.css": ("vendor/xterm.css", "text/css; charset=utf-8"),
        }
        if path not in files:
            return self._json(404, {"error": "not found"})
        filename, mime = files[path]
        try:
            self._send(200, (WEB_ROOT / filename).read_bytes(), mime)
        except OSError:
            self._json(503, {"error": "the app's UI files are missing"})

    def do_POST(self):
        path = urlsplit(self.path).path
        if path.startswith("/v1/"):
            return self._openai("POST", path)
        if not self._origin_ok():
            return self._json(403, {"error": "unexpected origin or host"})
        # Authorize before reading potentially large image uploads. Auth itself
        # stays on the small-body limit and uses its existing bootstrap check.
        if path != "/api/auth" and not self._authenticated():
            self.close_connection = True
            return self._json(401, {"error": "not signed in"})
        parts = path.strip("/").split("/")
        image_send = path == "/api/chats" or (
            len(parts) == 4 and parts[:2] == ["api", "chats"] and parts[3] == "message"
        )
        try:
            body = self._body(limit=MAX_MEDIA_REQUEST_BYTES if image_send else MAX_BODY)
        except (ValueError, TypeError, OSError, RecursionError) as exc:
            return self._json(400, {"error": str(exc)})
        if path == "/api/auth":
            if self.server.auth_throttled():
                return self._json(429, {"error": "too many failed sign-in attempts"})
            token = body.get("token")
            valid = (
                not self.server.bootstrap_used
                and set(body) == {"token"}
                and isinstance(token, str)
                and token.isascii()
                and hmac.compare_digest(token, self.server.bootstrap_token)
            )
            if not valid:
                self.server.record_auth_failure()
                return self._json(401, {"error": "invalid sign-in token"})
            self.server.bootstrap_used = True
            return self._json(
                200,
                {"authenticated": True},
                [
                    (
                        "Set-Cookie",
                        f"instinct_session={self.server.session_token}; HttpOnly; SameSite=Strict; Path=/",
                    )
                ],
            )
        self._dispatch("POST", path, body)

    def _openai(self, method, path):
        """OpenAI-compatible API: a bearer key from Settings, or the app's own
        session. Loopback Host check blocks DNS-rebinding and browser cross-origin abuse."""
        host = self.headers.get("Host", "")
        allowed_hosts = {
            f"127.0.0.1:{self.server.server_port}",
            f"localhost:{self.server.server_port}",
        }
        if host not in allowed_hosts:
            return self._json(
                403,
                {
                    "error": {
                        "message": "unexpected host",
                        "type": "invalid_request_error",
                        "code": None,
                    }
                },
            )
        origin = self.headers.get("Origin")
        if origin is not None and origin != self.server.origin:
            return self._json(
                403,
                {
                    "error": {
                        "message": "cross-origin browser requests are not allowed",
                        "type": "invalid_request_error",
                        "code": None,
                    }
                },
            )
        if self.server.auth_throttled():
            return self._json(
                429,
                {
                    "error": {
                        "message": "too many failed authentication attempts",
                        "type": "rate_limit_error",
                        "code": None,
                    }
                },
            )
        service = self.server.service
        if service.api_keys.verify(self.headers.get("Authorization")) is None and not (
            self._origin_ok() and self._authenticated()
        ):
            self.server.record_auth_failure()
            self.close_connection = True
            return self._json(
                401,
                {
                    "error": {
                        "message": "invalid API key",
                        "type": "authentication_error",
                        "code": None,
                    }
                },
            )
        if method == "GET" and path == "/v1/models":
            return self._json(200, service.openai.models())
        if method != "POST" or path != "/v1/chat/completions":
            return self._json(
                404,
                {
                    "error": {
                        "message": "not found",
                        "type": "not_found_error",
                        "code": None,
                    }
                },
            )
        try:
            body = self._body(limit=MAX_MEDIA_REQUEST_BYTES)
        except (ValueError, TypeError, OSError, RecursionError) as exc:
            return self._json(
                400,
                {
                    "error": {
                        "message": str(exc),
                        "type": "invalid_request_error",
                        "code": None,
                    }
                },
            )
        serve(self, self.server.loop, body, service.openai.chat)

    def _events(self):
        """Server-sent events: push the live snapshot whenever it changes."""
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()

        async def snapshot():
            return self.server.service.live()

        last, quiet = None, 0.0
        try:
            while not self.server.service.closing:
                future = asyncio.run_coroutine_threadsafe(snapshot(), self.server.loop)
                data = json.dumps(future.result(timeout=5), ensure_ascii=False)
                if data != last:
                    self.wfile.write(f"data: {data}\n\n".encode())
                    self.wfile.flush()
                    last, quiet = data, 0.0
                elif quiet >= 15:
                    self.wfile.write(b": keepalive\n\n")
                    self.wfile.flush()
                    quiet = 0.0
                time.sleep(0.1)
                quiet += 0.1
        except (BrokenPipeError, ConnectionResetError, TimeoutError, OSError):
            return
        except concurrent.futures.TimeoutError:
            return

    def _terminal_stream(self, terminal_id):
        """Server-sent events with a terminal's output, base64 encoded."""
        try:
            terminal = self.server.service.terminals.get(terminal_id)
        except ValueError as exc:
            return self._json(404, {"error": str(exc)})
        query = parse_qs(urlsplit(self.path).query)
        try:
            offset = max(0, int(query.get("offset", ["0"])[0]))
        except ValueError:
            return self._json(400, {"error": "offset must be an integer"})
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.end_headers()
        try:
            while not self.server.service.closing:
                offset, data, closed = terminal.read(offset, 15)
                if data:
                    payload = json.dumps(
                        {"offset": offset, "data": base64.b64encode(data).decode()}
                    )
                    self.wfile.write(f"data: {payload}\n\n".encode())
                elif closed:
                    self.wfile.write(b"event: exit\ndata: {}\n\n")
                    self.wfile.flush()
                    return
                else:
                    self.wfile.write(b": keepalive\n\n")
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            return

    def _dispatch(self, method, path, body):
        future = asyncio.run_coroutine_threadsafe(
            self.server.service.dispatch(method, path, body), self.server.loop
        )
        try:
            result = future.result(timeout=10)
            headers = (
                [("Content-Disposition", 'attachment; filename="instinct-trace.json"')]
                if path.endswith("/export")
                else []
            )
            self._json(200, result, headers)
        except concurrent.futures.TimeoutError:
            # Do not imply rollback of a mutation already submitted to the loop.
            self._json(
                503,
                {
                    "error": "Controller response timed out; refresh state before retrying"
                },
            )
        except (ValueError, TypeError, KeyError, RuntimeError) as exc:
            self._json(400, {"error": str(exc)})
        except Exception:
            self._json(
                500, {"error": "Unexpected controller failure; inspect the local trace"}
            )
