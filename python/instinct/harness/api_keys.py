"""Keys for other apps on this Mac.

Only SHA-256 hashes are stored (mode 0600); a key's text is shown once, when
it is made. A key opens the OpenAI-compatible ``/v1`` API, which listens only
on 127.0.0.1. People on other machines use guest invites instead (see
``guests.py``), which reach the models but never this API or the app.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import threading
import time
from pathlib import Path
from typing import Any

PREFIX = "sk-instinct-"


class ApiKeys:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()
        self._keys: list[dict[str, Any]] = []
        if self.path.is_file():
            loaded = json.loads(self.path.read_text())
            if isinstance(loaded, list):
                self._keys = [
                    k
                    for k in loaded
                    if isinstance(k, dict) and {"id", "name", "sha256"} <= k.keys()
                ]

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(self.path.parent, 0o700)
        except OSError:
            pass
        temporary = self.path.with_suffix(".tmp")
        with os.fdopen(
            os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w"
        ) as stream:
            json.dump(self._keys, stream, indent=2)
        temporary.replace(self.path)
        try:
            os.chmod(self.path, 0o600)
        except OSError:
            pass

    def create(self, name: str) -> dict[str, Any]:
        name = name.strip()
        if not name or len(name) > 64:
            raise ValueError("a key needs a name of up to 64 characters")
        key = PREFIX + secrets.token_urlsafe(32)
        record = {
            "id": secrets.token_hex(6),
            "name": name,
            "sha256": hashlib.sha256(key.encode()).hexdigest(),
            "created": int(time.time()),
            "last_used": None,
            "scope": "api",
        }
        with self._lock:
            self._keys.append(record)
            self._save()
        return {**self._public(record), "key": key}

    def verify(self, authorization: str | None) -> dict[str, Any] | None:
        """The key record for an ``Authorization: Bearer ...`` header, if valid."""
        if not authorization or not authorization.startswith("Bearer "):
            return None
        return self.check(authorization[7:].strip())

    def check(self, key: str) -> dict[str, Any] | None:
        if (
            not isinstance(key, str)
            or not key.startswith(PREFIX)
            or not 20 <= len(key) <= 128
            or not key.isascii()
        ):
            return None
        digest = hashlib.sha256(key.encode()).hexdigest()
        matched: dict[str, Any] | None = None
        now = int(time.time())
        with self._lock:
            # Scan every record in constant time to avoid leaking key count/position.
            for record in self._keys:
                if hmac.compare_digest(record["sha256"], digest):
                    matched = record
            if matched is None:
                return None
            expires = matched.get("expires")
            if expires is not None and now >= expires:
                return None
            if not matched.get("last_used") or now - matched["last_used"] > 60:
                matched["last_used"] = now
                self._save()
            return self._public(matched)

    def revoke(self, key_id: str) -> None:
        with self._lock:
            kept = [k for k in self._keys if k["id"] != key_id]
            if len(kept) == len(self._keys):
                raise ValueError("unknown key")
            self._keys = kept
            self._save()

    def list(self) -> list[dict[str, Any]]:
        with self._lock:
            return [self._public(k) for k in self._keys]

    @staticmethod
    def _public(record: dict[str, Any]) -> dict[str, Any]:
        public = {k: record.get(k) for k in ("id", "name", "created", "last_used")}
        return {**public, "scope": record.get("scope", "api")}
