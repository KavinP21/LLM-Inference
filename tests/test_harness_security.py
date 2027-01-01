"""Cybersecurity regression tests for API keys, loopback /v1, gateway, and Seatbelt."""

from __future__ import annotations

import asyncio
import http.client
import json
import threading
from pathlib import Path

import pytest
from instinct.harness import sandbox
from instinct.harness.api_keys import ApiKeys
from instinct.harness.gateway import Gateway
from instinct.harness.guests import Invites
from instinct.harness.openai_api import OpenAIError, parse_request
from instinct.harness.server import AppServer
from instinct.harness.service import AppService
from instinct.harness.web_tools import _check_public


def test_api_key_hardening_permissions_and_prefix(tmp_path: Path) -> None:
    keys_path = tmp_path / "private" / "api-keys.json"
    store = ApiKeys(keys_path)
    created = store.create("local-tool")
    assert (keys_path.stat().st_mode & 0o777) == 0o600
    assert (keys_path.parent.stat().st_mode & 0o777) == 0o700
    assert store.check(created["key"]) is not None
    assert store.check("wrong-prefix-key") is None
    assert store.check("sk-instinct-" + "a" * 300) is None
    assert store.check("sk-instinct-λ-non-ascii") is None
    store.revoke(created["id"])
    assert store.check(created["key"]) is None


def test_v1_rejects_dns_rebinding_cross_origin_and_replayed_bootstrap(
    tmp_path: Path,
) -> None:
    async def check() -> None:
        service = AppService(tmp_path, tmp_path / ".instinct", demo=True)
        key = service.api_keys.create("cli")["key"]
        server = AppServer(("127.0.0.1", 0), service, asyncio.get_running_loop())
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        def call(method: str, path: str, body: str | None = None, headers=None):
            conn = http.client.HTTPConnection(
                "127.0.0.1", server.server_port, timeout=5
            )
            conn.request(method, path, body=body, headers=headers or {})
            resp = conn.getresponse()
            data = resp.read()
            hdrs = dict(resp.getheaders())
            conn.close()
            return resp.status, data, hdrs

        try:
            # 1. Valid loopback /v1 request succeeds.
            status, _, hdrs = await asyncio.to_thread(
                call,
                "GET",
                "/v1/models",
                None,
                {"Authorization": f"Bearer {key}"},
            )
            assert status == 200
            assert hdrs["X-Content-Type-Options"] == "nosniff"

            # 2. DNS-rebinding Host header rejected on /v1.
            status, _, _ = await asyncio.to_thread(
                call,
                "GET",
                "/v1/models",
                None,
                {"Host": "rebind.attacker.example", "Authorization": f"Bearer {key}"},
            )
            assert status == 403

            # 3. Cross-origin browser request rejected on /v1.
            status, _, _ = await asyncio.to_thread(
                call,
                "GET",
                "/v1/models",
                None,
                {"Origin": "https://evil.example", "Authorization": f"Bearer {key}"},
            )
            assert status == 403

            # 4. Bootstrap token is single-use.
            auth_body = json.dumps({"token": server.bootstrap_token})
            auth_headers = {
                "Content-Type": "application/json",
                "Origin": server.origin,
            }
            s1, _, _ = await asyncio.to_thread(
                call, "POST", "/api/auth", auth_body, auth_headers
            )
            s2, _, _ = await asyncio.to_thread(
                call, "POST", "/api/auth", auth_body, auth_headers
            )
            assert s1 == 200
            assert s2 == 401
        finally:
            await asyncio.to_thread(server.shutdown)
            server.server_close()
            await service.close()

    asyncio.run(check())


def test_gateway_session_cap_and_sandbox_read_denial(tmp_path: Path) -> None:
    invites = Invites(tmp_path / "invites.json")
    inv = invites.create("guest-a", hours=1)
    gw = Gateway(invites, lambda: None, asyncio.new_event_loop())
    tokens = [gw.open_session(inv) for _ in range(15)]
    # Per-invite cap keeps at most 8 active sessions and evicts oldest.
    assert gw.session(tokens[0]) is None
    assert gw.session(tokens[-1]) is not None

    # Agent command Seatbelt profile blocks reading sensitive host credential dirs.
    prof = sandbox.profile(tmp_path, network=False, shell_files=False)
    assert "(deny file-read-data" in prof
    assert ".ssh" in prof
    assert "Library/Application Support/Instinct" in prof

    # URL credentials rejected by SSRF guard.
    with pytest.raises(Exception):
        _check_public("https://user:pass@example.com/")

    # Excess message counts rejected early in OpenAI parser.
    with pytest.raises(OpenAIError):
        parse_request(
            {"messages": [{"role": "user", "content": "hi"}] * 257},
            dialect="json",
            default_model="m",
        )
