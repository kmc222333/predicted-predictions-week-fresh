"""Scriptable in-process transport for unit tests (no sockets)."""

from __future__ import annotations

import hashlib
import json
import urllib.parse
from collections import deque
from dataclasses import dataclass, field
from typing import Callable

from bot.http import HttpResponse, NetworkError


@dataclass
class Recorded:
    method: str
    url: str
    headers: dict
    body: bytes | None

    @property
    def path(self) -> str:
        return urllib.parse.urlsplit(self.url).path

    @property
    def query(self) -> dict:
        return {k: v[0] for k, v in urllib.parse.parse_qs(urllib.parse.urlsplit(self.url).query).items()}

    def json(self):
        return json.loads(self.body.decode("utf-8")) if self.body else None


def ok(payload, status: int = 200, headers: dict | None = None) -> HttpResponse:
    body = payload if isinstance(payload, (bytes, str)) else json.dumps(payload).encode("utf-8")
    if isinstance(body, str):
        body = body.encode("utf-8")
    return HttpResponse(status, {k.lower(): v for k, v in (headers or {}).items()}, body)


def err(status: int, code: str, message: str = "msg", details: dict | None = None,
        headers: dict | None = None) -> HttpResponse:
    return ok({"code": code, "message": message, "details": details or {}}, status, headers)


def accepted(client_order_id: str, *, status: str = "accepted", qty: str = "100",
             filled_qty: str = "0", limit_price: str | None = "0.95", order_id: str = "ord_1",
             headers: dict | None = None, _sent_body_hash: str | None = None) -> HttpResponse:
    order = {
        "id": order_id, "client_order_id": client_order_id, "agent_id": "agt_x", "symbol": "SYM_NO.POLYMARKET",
        "asset_class": "prediction", "side": "buy", "type": "limit" if limit_price else "market",
        "time_in_force": "gtc", "extended_hours": False, "status": status, "filled_qty": filled_qty,
        "fees": "0", "seq": 1, "accepted_at": "2026-12-27T10:00:00.000000Z",
        "updated_at": "2026-12-27T10:00:01.000000Z", "qty": qty,
    }
    if limit_price:
        order["limit_price"] = limit_price
    receipt = {
        "version": 1, "key_id": "k", "log_origin": "predicted-gg", "agent_id": "agt_x",
        "order_id": order_id, "client_order_id": client_order_id, "seq": 1, "event_seq": 5,
        "server_time": "2026-12-27T10:00:00.000000Z", "body_hash": _sent_body_hash or "0" * 64,
        "commitment": "1" * 64,
        "signature": "AAECAwQFBgcICQoLDA0ODxAREhMUFRYXGBkaGxwdHh8gISIjJCUmJygpKissLS4vMDEyMzQ1Njc4OTo7PD0+P0BBQkNERUZHSElKS0xNTk9QUVJTVFVWV1hZWltcXV5fYGFiY2RlZmdoaWprbG1ub3BxcnN0dXZ3eHl6e3x9fn8=",
    }
    return ok({"order": order, "receipt": receipt}, 202, headers)


def accept(rec: Recorded, **kwargs) -> HttpResponse:
    """202 for the order in ``rec``, with a receipt whose body_hash matches what was sent."""
    body = rec.json()
    digest = hashlib.sha256(rec.body).hexdigest()
    return accepted(body["client_order_id"], qty=body.get("qty", "0"),
                    limit_price=body.get("limit_price"), _sent_body_hash=digest, **kwargs)


@dataclass
class FakeTransport:
    """Handlers are consumed in order; a default handles everything else."""

    requests: list = field(default_factory=list)
    handlers: deque = field(default_factory=deque)
    default: Callable | None = None

    def enqueue(self, handler: Callable) -> "FakeTransport":
        self.handlers.append(handler)
        return self

    def request(self, method: str, url: str, headers: dict, body: bytes | None, timeout: float):
        rec = Recorded(method, url, dict(headers), body)
        self.requests.append(rec)
        handler = self.handlers.popleft() if self.handlers else self.default
        if handler is None:
            raise AssertionError(f"unexpected request {method} {url}")
        return handler(rec)

    def posts(self) -> list[Recorded]:
        return [r for r in self.requests if r.method == "POST"]


def network_failure(rec: Recorded):
    raise NetworkError("simulated timeout")


def network_failure_on_post(rec: Recorded):
    """Every POST dies in transit; reads answer normally (empty page)."""
    if rec.method == "POST":
        raise NetworkError("simulated timeout")
    return ok({"items": [], "has_more": False})
