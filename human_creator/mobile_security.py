"""In-memory authentication for the optional local Android bridge.

Normal desktop HumanCreator never enables this module.  The bridge process sets
the configuration before importing the FastAPI app, so a bridge restart also
invalidates every mobile session.
"""
from __future__ import annotations

import secrets
import threading
import time
from dataclasses import dataclass


SESSION_COOKIE = "humancreator_mobile_session"


@dataclass
class BridgeInfo:
    name: str
    port: int
    code: str
    secret: str
    enabled: bool = False


class MobileBridgeSecurity:
    def __init__(self) -> None:
        self.info: BridgeInfo | None = None
        self.sessions: set[str] = set()
        self.failures: dict[str, list[float]] = {}
        self.lock = threading.RLock()

    def configure(self, *, name: str, port: int, code: str, secret: str) -> None:
        with self.lock:
            self.info = BridgeInfo(name=name, port=port, code=code, secret=secret, enabled=True)
            self.sessions.clear()
            self.failures.clear()

    @property
    def enabled(self) -> bool:
        return bool(self.info and self.info.enabled)

    def status(self) -> dict[str, object]:
        info = self.info
        return {"enabled": self.enabled, "protocol": 1, "pc_name": info.name if info else None,
                "port": info.port if info else None, "ready": self.enabled}

    def pair(self, code: str, client: str) -> str | None:
        now = time.monotonic()
        with self.lock:
            attempts = [value for value in self.failures.get(client, []) if now - value < 60]
            self.failures[client] = attempts
            if len(attempts) >= 5:
                return None
            if not self.info or not secrets.compare_digest(str(code), self.info.code):
                attempts.append(now)
                self.failures[client] = attempts
                return None
            token = secrets.token_urlsafe(32)
            self.sessions.add(token)
            self.failures.pop(client, None)
            return token

    def allowed(self, token: str | None) -> bool:
        with self.lock:
            return bool(token and token in self.sessions)


mobile_bridge_security = MobileBridgeSecurity()
