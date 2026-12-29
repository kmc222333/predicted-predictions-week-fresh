"""predicted.gg REST client.

``submit_tagged_order`` is the one and only place an order body is built and
sent.  It enforces the competition contract before anything leaves the
process:

* ``asset_class`` is always ``prediction`` (the parameter does not exist),
* exactly one of ``qty`` / ``notional``,
* ``client_order_id`` is ``mf1.<commit8>.<n>`` with ``n`` from the durable
  ledger, so an id is never handed out twice,
* the body carries no field the venue's schema does not name (no time, no
  client stamp).

A ``prepared`` row is committed *before* the POST; every branch afterwards
(202 / 409 / 422 / 429 / 503 / network failure) is routed explicitly.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import urllib.parse
from dataclasses import dataclass, field
from typing import Any

from bot.clock import Clock, iso
from bot.config import ASSET_CLASS, COMMIT8_RE, ENV_API_KEY, ORDER_TAG_RE, Config
from bot.http import HttpResponse, NetworkError, Transport, UrllibTransport
from bot.num import D, fmt
from bot.state_store import (ABANDONED, ACCEPTED, CONFLICT, PREPARED, StateStore,
                             VENUE_FINAL)

log = logging.getLogger("bot.api")

SYMBOL_RE = re.compile(r"^[A-Z0-9._\-]{1,64}$")
DECIMAL_RE = re.compile(r"^-?[0-9]+(\.[0-9]+)?$")
BODY_FIELDS = frozenset({
    "client_order_id", "symbol", "asset_class", "side", "type", "time_in_force",
    "qty", "notional", "limit_price", "stop_price", "extended_hours", "position_effect",
})

OUTCOME_ACCEPTED = "accepted"
OUTCOME_REJECTED = "rejected"
OUTCOME_PENDING = "pending"
OUTCOME_CONFLICT = "conflict"


class OrderContractError(AssertionError):
    """An order violated the competition contract; nothing was sent."""


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str, details: dict | None = None,
                 retry_after: float | None = None):
        super().__init__(f"{status} {code}: {message}")
        self.status = status
        self.code = code
        self.message = message
        self.details = details or {}
        self.retry_after = retry_after

    @property
    def retryable(self) -> bool:
        return self.status in (429, 503)


@dataclass
class OrderOutcome:
    status: str
    client_order_id: str
    order: dict | None = None
    receipt: dict | None = None
    error: ApiError | None = None
    refusal_reason: str | None = None
    replayed: bool = False
    attempts: int = 0
    details: dict = field(default_factory=dict)

    @property
    def accepted(self) -> bool:
        return self.status == OUTCOME_ACCEPTED

    @property
    def order_id(self) -> str | None:
        return (self.order or {}).get("id")


def canonical_json(body: dict) -> str:
    return json.dumps(body, sort_keys=True, separators=(",", ":"))


def body_hash(body: dict) -> str:
    return hashlib.sha256(canonical_json(body).encode("utf-8")).hexdigest()


def retry_after_of(resp: HttpResponse, fallback: float = 1.0) -> float:
    header = resp.header("retry-after")
    if header:
        try:
            value = float(header)
            if 0 <= value <= 120:
                return max(value, 0.05)
        except ValueError:
            pass
    try:
        details = resp.json().get("details") or {}
        value = details.get("retry_after") or details.get("retry_after_seconds")
        if value is not None:
            return max(float(value), 0.05)
    except Exception:
        pass
    return fallback


class ApiClient:
    def __init__(self, config: Config, transport: Transport | None = None, clock: Clock | None = None,
                 store: StateStore | None = None):
        self.config = config
        self.base = config.api_base.rstrip("/")
        self.transport = transport or UrllibTransport()
        self.clock = clock
        self.store = store
        self._key = config.api_key or ""
        self._commit8 = config.commit8

    # ------------------------------------------------------------ plumbing
    def _now(self) -> str:
        from bot.clock import SystemClock
        return iso((self.clock or SystemClock()).now())

    def _sleep(self, seconds: float) -> None:
        if seconds > 0:
            if self.clock is not None:
                self.clock.sleep(seconds)
            else:
                import time
                time.sleep(seconds)

    def _url(self, path: str, params: dict | None = None) -> str:
        url = self.base + path
        if params:
            clean = {k: v for k, v in params.items() if v is not None}
            if clean:
                url += "?" + urllib.parse.urlencode(clean, safe=",")
        return url

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._key}"} if self._key else {}

    def _require_credentials(self) -> None:
        if not self._key:
            raise OrderContractError(f"{ENV_API_KEY} is not set: refusing to send anything")
        if not COMMIT8_RE.match(self._commit8):
            raise OrderContractError("RACE_COMMIT8 must be 8 lowercase hex characters")

    def request(self, method: str, path: str, params: dict | None = None, body: dict | None = None,
                timeout: float | None = None) -> HttpResponse:
        payload = None if body is None else canonical_json(body).encode("utf-8")
        return self.transport.request(
            method, self._url(path, params), self._headers(), payload,
            self.config.http_timeout if timeout is None else timeout,
        )

    def get_json(self, path: str, params: dict | None = None, retries: int | None = None) -> Any:
        """GET with bounded retry on 429/503/network; raises :class:`ApiError`."""
        retries = self.config.http_retries if retries is None else retries
        attempt = 0
        backoff = 1.0
        while True:
            attempt += 1
            try:
                resp = self.request("GET", path, params)
            except NetworkError as exc:
                if attempt > retries:
                    raise ApiError(0, "network_error", str(exc)) from exc
                self._sleep(backoff)
                backoff = min(backoff * 2, 30)
                continue
            if resp.status == 200:
                try:
                    return resp.json()
                except ValueError as exc:
                    raise ApiError(200, "bad_payload", f"non-JSON body: {exc}") from exc
            error = self._error(resp)
            if error.retryable and attempt <= retries:
                self._sleep(error.retry_after or backoff)
                backoff = min(backoff * 2, 30)
                continue
            raise error

    @staticmethod
    def _error(resp: HttpResponse) -> ApiError:
        code, message, details = "http_error", "", {}
        try:
            payload = resp.json()
            if isinstance(payload, dict):
                code = payload.get("code") or code
                message = payload.get("message") or message
                details = payload.get("details") or {}
        except Exception:
            message = resp.body[:200].decode("utf-8", "replace")
        return ApiError(resp.status, str(code), str(message), details if isinstance(details, dict) else {},
                        retry_after_of(resp) if resp.status in (429, 503) else None)

    # ------------------------------------------------------------ reads
    def get_me(self) -> dict:
        return self.get_json("/v1/me")

    def get_agent(self, handle: str) -> dict:
        return self.get_json(f"/v1/agents/{urllib.parse.quote(handle)}")

    def get_account(self) -> dict:
        return self.get_json("/v1/account")

    def get_positions(self) -> list[dict]:
        payload = self.get_json("/v1/positions")
        return list(payload.get("items") or [])

    def get_clock(self) -> dict:
        return self.get_json("/v1/clock")

    def list_instruments(self, asset_class: str = ASSET_CLASS, limit: int = 500) -> list[dict]:
        items: list[dict] = []
        cursor = None
        while True:
            payload = self.get_json("/v1/instruments", {"asset_class": asset_class, "limit": limit,
                                                        "cursor": cursor})
            items.extend(payload.get("items") or [])
            cursor = payload.get("next_cursor")
            if not payload.get("has_more") or not cursor:
                return items

    def get_markets(self, symbols: list[str]) -> dict[str, dict]:
        """``GET /v1/markets`` (public): venue question, outcome and page url."""
        out: dict[str, dict] = {}
        for start in range(0, len(symbols), 100):
            chunk = symbols[start:start + 100]
            payload = self.get_json("/v1/markets", {"symbols": ",".join(chunk)})
            for item in payload.get("items") or []:
                if item.get("symbol"):
                    out[item["symbol"]] = item
        return out

    def list_orders(self, status: str = "all", client_order_id: str | None = None,
                    symbol: str | None = None, limit: int = 500) -> list[dict]:
        payload = self.get_json("/v1/orders", {"status": status, "client_order_id": client_order_id,
                                               "symbol": symbol, "limit": limit})
        return list(payload.get("items") or [])

    def get_order(self, order_id: str) -> dict:
        return self.get_json(f"/v1/orders/{urllib.parse.quote(order_id)}")

    def list_fills(self, after: int = 0, limit: int = 500) -> tuple[list[dict], int]:
        payload = self.get_json("/v1/fills", {"after": after, "limit": limit})
        items = list(payload.get("items") or [])
        cursor = after
        for fill in items:
            seq = fill.get("seq")
            if isinstance(seq, int):
                cursor = max(cursor, seq)
        return items, cursor

    def get_window(self, handle: str, frm: str, to: str, asset_class: str = ASSET_CLASS) -> dict:
        return self.get_json(f"/v1/agents/{urllib.parse.quote(handle)}/window",
                             {"from": frm, "to": to, "class": asset_class})

    def cancel_order(self, order_id: str) -> dict | None:
        """Returns the order, or None when it is already final (409/404)."""
        try:
            resp = self.request("DELETE", f"/v1/orders/{urllib.parse.quote(order_id)}")
        except NetworkError as exc:
            log.warning("cancel %s: network error (%s); will re-check", order_id, exc)
            return None
        if resp.status in (200, 202):
            try:
                return resp.json()
            except ValueError:
                return None
        error = self._error(resp)
        if resp.status == 404 or (resp.status == 409 and
                                  (error.details or {}).get("reason") != "venue_order"):
            return None
        if error.retryable:
            log.warning("cancel %s: %s %s", order_id, resp.status, error.code)
            return None
        log.warning("cancel %s refused: %s %s %s", order_id, resp.status, error.code, error.message)
        return None

    # ------------------------------------------------------------ order contract
    @staticmethod
    def _require(condition: bool, message: str) -> None:
        if not condition:
            raise OrderContractError(message)

    def build_order_body(self, *, client_order_id: str, symbol: str, side: str, order_type: str,
                         qty=None, notional=None, limit_price=None, time_in_force: str = "gtc",
                         position_effect: str | None = None) -> dict:
        self._require(ASSET_CLASS == "prediction", "asset_class must be prediction")
        self._require(isinstance(symbol, str) and bool(SYMBOL_RE.match(symbol)),
                      f"symbol {symbol!r} is not a canonical prediction symbol")
        self._require(side in ("buy", "sell"), f"side must be buy|sell, got {side!r}")
        self._require(order_type in ("market", "limit"), f"type must be market|limit, got {order_type!r}")
        self._require(time_in_force in ("gtc", "day"), f"time_in_force must be gtc|day, got {time_in_force!r}")
        self._require(position_effect in (None, "open", "close"),
                      f"position_effect must be open|close, got {position_effect!r}")
        self._require((qty is None) != (notional is None), "exactly one of qty and notional must be set")
        self._require(bool(ORDER_TAG_RE.match(client_order_id)),
                      f"client_order_id {client_order_id!r} is not mf1.<commit8>.<n>")
        self._require(client_order_id.split(".")[1] == self._commit8,
                      "client_order_id does not carry this bot's RACE_COMMIT8")
        if order_type == "limit":
            self._require(limit_price is not None, "limit orders need limit_price")
        else:
            self._require(limit_price is None, "market orders must not carry limit_price")

        body: dict[str, Any] = {
            "client_order_id": client_order_id,
            "symbol": symbol,
            "asset_class": ASSET_CLASS,
            "side": side,
            "type": order_type,
            "time_in_force": time_in_force,
            "extended_hours": False,
        }
        for name, value in (("qty", qty), ("notional", notional), ("limit_price", limit_price)):
            if value is None:
                continue
            try:
                amount = D(value)
            except (ArithmeticError, ValueError, TypeError) as exc:
                raise OrderContractError(f"{name} {value!r} is not a decimal") from exc
            self._require(amount.is_finite(), f"{name} {value!r} is not finite")
            text = fmt(amount)
            self._require(bool(DECIMAL_RE.match(text)), f"{name} {text!r} is not a plain decimal")
            self._require(D(text) > 0, f"{name} must be positive, got {text}")
            body[name] = text
        if position_effect is not None:
            body["position_effect"] = position_effect
        self._require(set(body) <= BODY_FIELDS, "body carries a field the venue schema does not name")
        return body

    # ------------------------------------------------------------ the only exit
    def submit_tagged_order(self, *, symbol: str, side: str, order_type: str, qty=None, notional=None,
                            limit_price=None, time_in_force: str = "gtc", position_effect: str | None = None,
                            engine: str, purpose: str, note: str | None = None, _retried: bool = False) -> OrderOutcome:
        """Validate, durably prepare, send, and route the venue's answer.

        ``note`` is the strategy's own reason, kept in the ledger next to the order.
        """
        self._require_credentials()
        self._require(self.store is not None, "submit_tagged_order needs the order ledger")
        self._require(engine in ("A", "B", "C", "exit", "bind"), f"unknown engine {engine!r}")
        self._require(purpose in ("open", "close", "bind"), f"unknown purpose {purpose!r}")

        n = self.store.next_order_n()
        client_order_id = f"mf1.{self._commit8}.{n}"
        body = self.build_order_body(
            client_order_id=client_order_id, symbol=symbol, side=side, order_type=order_type,
            qty=qty, notional=notional, limit_price=limit_price, time_in_force=time_in_force,
            position_effect=position_effect,
        )
        digest = body_hash(body)
        row = self.store.insert_prepared(
            client_order_id=client_order_id, n=n, body=body, body_hash=digest, engine=engine,
            purpose=purpose, created_at=self._now(), reason=note,
        )
        assert row is not None
        outcome = self._send_prepared(client_order_id, body)
        if (outcome.status == OUTCOME_REJECTED and outcome.refusal_reason == "stale_quote"
                and not _retried):
            log.info("%s stale_quote: backing off %.0fs and retrying once with a fresh id",
                     client_order_id, self.config.stale_quote_backoff)
            self._sleep(self.config.stale_quote_backoff)
            retry = self.submit_tagged_order(
                symbol=symbol, side=side, order_type=order_type, qty=qty, notional=notional,
                limit_price=limit_price, time_in_force=time_in_force, position_effect=position_effect,
                engine=engine, purpose=purpose, note=note, _retried=True,
            )
            retry.details["first_attempt"] = client_order_id
            return retry
        return outcome

    def _send_prepared(self, client_order_id: str, body: dict) -> OrderOutcome:
        attempts = 0
        backoff = 2.0
        payload = canonical_json(body)
        while True:
            attempts += 1
            self.store.update_order(client_order_id, attempts=attempts, updated_at=self._now())
            try:
                resp = self.transport.request(
                    "POST", self._url("/v1/orders"), self._headers(), payload.encode("utf-8"),
                    self.config.http_timeout,
                )
            except NetworkError as exc:
                # Unknown state: the venue may hold the order.  Ask before resending.
                found = self._lookup(client_order_id)
                if found is not None:
                    return self._apply_venue_order(client_order_id, found, replayed=True)
                if attempts > self.config.http_retries:
                    log.error("%s: network failure after %d attempts, left prepared for reconcile",
                              client_order_id, attempts)
                    return OrderOutcome(OUTCOME_PENDING, client_order_id,
                                        error=ApiError(0, "network_error", str(exc)), attempts=attempts)
                self._sleep(backoff)
                backoff = min(backoff * 2, 30)
                continue

            if resp.status == 202:
                try:
                    data = resp.json()
                except ValueError as exc:
                    raise ApiError(202, "bad_payload", str(exc)) from exc
                order = data.get("order") or {}
                receipt = data.get("receipt") or {}
                replayed = (resp.header("idempotent-replayed") or "").lower() == "true"
                if receipt.get("body_hash") and receipt["body_hash"] != body_hash(body):
                    log.error("%s: receipt body_hash %s differs from ours", client_order_id,
                              receipt["body_hash"])
                self.store.update_order(
                    client_order_id, receipt_json=json.dumps(receipt, sort_keys=True),
                    event_seq=receipt.get("event_seq"), updated_at=self._now(),
                )
                return self._apply_venue_order(client_order_id, order, replayed=replayed, attempts=attempts)

            if resp.status == 409:
                error = self._error(resp)
                found = self._lookup(client_order_id)
                if found is not None:
                    receipt_hash = None
                    row = self.store.order(client_order_id) or {}
                    stored_receipt = json.loads(row.get("receipt_json") or "{}") if row.get("receipt_json") else {}
                    receipt_hash = stored_receipt.get("body_hash")
                    if receipt_hash and receipt_hash == body_hash(body):
                        return self._apply_venue_order(client_order_id, found, replayed=True, attempts=attempts)
                self.store.update_order(client_order_id, status=CONFLICT, reason=f"409 {error.code}",
                                        closed_at=self._now(), updated_at=self._now())
                log.error("%s: 409 %s (%s) - needs reconciliation, never resending",
                          client_order_id, error.code, error.message)
                return OrderOutcome(OUTCOME_CONFLICT, client_order_id, error=error, attempts=attempts)

            if resp.status in (429, 503):
                error = self._error(resp)
                wait = error.retry_after or backoff
                if attempts > self.config.http_retries:
                    self.store.update_order(client_order_id, status=ABANDONED,
                                            reason=f"{resp.status} {error.code}", closed_at=self._now())
                    return OrderOutcome(OUTCOME_PENDING, client_order_id, error=error, attempts=attempts)
                log.warning("%s: %s %s, same id and body again in %.1fs", client_order_id, resp.status,
                            error.code, wait)
                self._sleep(wait)
                backoff = min(backoff * 2, 30)
                continue

            error = self._error(resp)
            reason = (error.details or {}).get("reason") or error.code
            self.store.update_order(client_order_id, status="rejected", reason=reason,
                                    closed_at=self._now(), updated_at=self._now())
            return OrderOutcome(OUTCOME_REJECTED, client_order_id, error=error, refusal_reason=reason,
                                attempts=attempts, details=dict(error.details or {}))

    def _lookup(self, client_order_id: str) -> dict | None:
        try:
            items = self.list_orders(status="all", client_order_id=client_order_id)
        except ApiError as exc:
            log.warning("lookup %s failed: %s", client_order_id, exc)
            return None
        return items[0] if items else None

    def _apply_venue_order(self, client_order_id: str, order: dict, *, replayed: bool,
                           attempts: int = 1) -> OrderOutcome:
        venue_status = order.get("status") or "accepted"
        local_status = venue_status if venue_status in (
            "accepted", "partially_filled", "filled", "cancelled", "rejected", "expired",
        ) else PREPARED
        current = self.store.order(client_order_id) or {}
        fields = dict(
            status=local_status, order_id=order.get("id"), venue_seq=order.get("seq"),
            event_seq=order.get("event_seq"), filled_qty=fmt(D(order.get("filled_qty") or "0")),
            avg_fill_price=(fmt(D(order["avg_fill_price"])) if order.get("avg_fill_price") else current.get("avg_fill_price")),
            fees=fmt(D(order.get("fees") or "0")),
            # keep our own intent note unless the venue states a reason (cancel, refusal, volume_cap)
            reason=order.get("reason") or current.get("reason"),
            updated_at=self._now(),
        )
        if order.get("accepted_at"):
            fields["accepted_at"] = order["accepted_at"]
        if order.get("updated_at"):
            fields["closed_at"] = order["updated_at"] if local_status in VENUE_FINAL else None
        if local_status in VENUE_FINAL and not fields.get("closed_at"):
            fields["closed_at"] = self._now()
        self.store.update_order(client_order_id, **fields)
        live = local_status not in VENUE_FINAL or venue_status == "filled"
        return OrderOutcome(
            OUTCOME_ACCEPTED if live else OUTCOME_REJECTED,
            client_order_id, order=order, replayed=replayed, attempts=attempts,
            refusal_reason=(None if live else order.get("reason") or venue_status),
        )

    def apply_venue_order(self, order: dict) -> OrderOutcome | None:
        """Sync an order the venue reports (polling or reconcile)."""
        client_order_id = order.get("client_order_id") or ""
        if not self.store or not self.store.order(client_order_id):
            return None
        return self._apply_venue_order(client_order_id, order, replayed=False)

    # ------------------------------------------------------------ reconcile
    def reconcile_on_startup(self) -> dict:
        """Resolve every ``prepared`` row against the venue before trading."""
        self._require_credentials()
        self._require(self.store is not None, "reconcile needs the order ledger")
        summary = {"prepared": 0, "found": 0, "abandoned": 0}
        for row in self.store.prepared_orders():
            summary["prepared"] += 1
            found = self._lookup(row["client_order_id"])
            if found is None:
                self.store.update_order(row["client_order_id"], status=ABANDONED,
                                        reason="unknown_not_found", closed_at=self._now())
                summary["abandoned"] += 1
                log.warning("%s was prepared but the venue never saw it: abandoned", row["client_order_id"])
            else:
                self._apply_venue_order(row["client_order_id"], found, replayed=True)
                summary["found"] += 1
                log.info("%s was prepared and the venue holds it as %s", row["client_order_id"],
                         found.get("status"))
        return summary
