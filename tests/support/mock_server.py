"""An accelerated, in-process mock of predicted.gg plus the public data the bot reads.

Everything the real venue documents is reproduced where the bot depends on it:

* decimal strings everywhere, no time in requests, ``{code, message, details}`` errors;
* ``client_order_id`` idempotency: same body -> 202 + ``Idempotent-Replayed``, different
  body -> 409 ``idempotency_conflict``;
* 422 ``order_refused`` with ``details.reason`` (stale_quote, no_quote, market_disputed,
  volume_cap, size_cap, price_increment, session_closed, open_order_limit, cash_only);
* fills: taker orders depth-walk the L2 book, resting limits fill when a fresh quote
  crosses them or a print trades through; taker fee ``0.05*q*p*(1-p)``, maker 0;
* 100% collateral, resolution-state gating (reduce-only once proposed/disputed), payouts
  at expiry, ``/v1/account``, ``/v1/positions``, ``/v1/fills``, and the signed-style
  ``/window`` with UTC-day splits, gates and MPPM(gamma=10).

Faults (429 / 503 / network / stale quotes / forced 422 reasons) can be injected for a
virtual time range.  Time is the shared :class:`SimClock`.
"""

from __future__ import annotations

import base64
import hashlib
import json
import random
import re
import threading
import urllib.parse
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from decimal import Decimal
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable

from bot import metrics
from bot.clock import UTC, iso, to_utc, utc_day
from bot.config import WINDOW_END, WINDOW_START
from bot.http import HttpResponse, NetworkError
from bot.num import D, ZERO, fmt
from tests.support.mock_markets import MarketSpec, MockMarket, default_scenario

TAKER_RATE = Decimal("0.05")
DAILY_RF = 0.000117
TAG_RE = re.compile(r"^mf1\.[0-9a-f]{8}\.[0-9]+$")
ALPHABET = "abcdefghijklmnopqrstuvwxyz234567"


class _FlatQuery(dict):
    """Query string view: ``[k]``/``get(k)`` give the first value, ``get_all(k)`` every value."""

    def __init__(self, multi: dict[str, list[str]]):
        super().__init__({k: v[0] for k, v in multi.items() if v})
        self._multi = multi

    def get_all(self, key: str) -> list[str]:
        return list(self._multi.get(key, []))


class SimulatedCrash(BaseException):
    """Raised by the transport to kill the bot mid-flight (tests catch it)."""


@dataclass
class Fault:
    start: datetime
    end: datetime
    match: Callable[[str, str, dict | None], bool]
    status: int | None = None          # None => network failure
    code: str = "injected"
    details: dict = field(default_factory=dict)
    headers: dict = field(default_factory=dict)
    hits: int = 0


def _rid(prefix: str, rng: random.Random) -> str:
    return prefix + "".join(rng.choice(ALPHABET) for _ in range(26))


def _err(status: int, code: str, message: str, details: dict | None = None):
    return status, {}, {"code": code, "message": message, "details": details or {}}


class MockVenue:
    def __init__(self, clock, specs: list[MarketSpec] | None = None, *, starting_cash=Decimal("100000"),
                 handle="steady-convergence-desk", agent_id="agt_mocksteadyconvergencedesk", seed=11,
                 fill_delay_ignored=True):
        self.clock = clock
        self.lock = threading.RLock()
        self.rng = random.Random(seed)
        self.handle = handle
        self.agent_id = agent_id
        self.key = "ct_sk_mockkey"
        self.starting_cash = D(starting_cash)
        self.cash = D(starting_cash)
        self.realized = ZERO
        self.fees_total = ZERO
        self.positions: dict[str, dict] = {}
        self.orders: dict[str, dict] = {}      # by client_order_id
        self.by_id: dict[str, str] = {}        # order_id -> client_order_id
        self.fills: list[dict] = []
        self.seq = 0
        self.event_seq = 5000
        self.faults: list[Fault] = []
        self.stats: Counter = Counter()
        self.day_close: dict[str, str] = {}
        self.day_open: dict[str, str] = {}
        self.day_fills: dict[str, int] = {}
        self.last_day = utc_day(clock.now())
        self.prev_equity = D(starting_cash)
        self.spot: dict[str, Decimal] = {"BTC": D("49120"), "ETH": D("1575")}
        self.spot_noise = random.Random(seed + 1)
        self.avatar_url: str | None = "/avatars/mock.png"
        self.display_name = "Steady Convergence Desk"
        self.listed_elsewhere: list[dict] = [
            {"symbol": "KXFEDDECISION-26DEC-H25", "asset_class": "prediction", "name": "Fed decision",
             "status": "active", "tradable": True, "multiplier": "1", "price_increment": "0.01",
             "qty_increment": "1", "min_qty": "1", "instrument_type": "binary", "venue": "KALSHI",
             "event_id": "evt_kx_fed", "resolution_status": "open", "outcome_side": "yes"},
            {"symbol": "AAPL", "asset_class": "stock", "name": "Apple", "status": "active", "tradable": True,
             "multiplier": "1", "price_increment": "0.01", "qty_increment": "0.0001", "min_qty": "0.0001",
             "instrument_type": "spot", "venue": "SMART"},
            {"symbol": "BTC-USD", "asset_class": "crypto", "name": "Bitcoin", "status": "active", "tradable": True,
             "multiplier": "1", "price_increment": "0.01", "qty_increment": "0.00000001", "min_qty": "0.00000001",
             "instrument_type": "spot", "venue": "COINBASE"},
        ]
        self.markets: dict[str, MockMarket] = {}
        for i, spec in enumerate(specs if specs is not None else default_scenario(clock.now())):
            self.add_market(spec, seed + 100 + i)
        clock.add_callback(self.on_time)

    # ------------------------------------------------------------ setup
    def add_market(self, spec: MarketSpec, seed: int = 0) -> MockMarket:
        market = MockMarket(spec, random.Random(seed))
        self.markets[spec.symbol] = market
        return market

    def market_for_token(self, token_id: str) -> MockMarket | None:
        for m in self.markets.values():
            if (m.spec.token_id or f"tok-{m.spec.slug}") == token_id:
                return m
        return None

    def instrument(self, symbol: str) -> dict | None:
        m = self.markets.get(symbol)
        if m is None:
            for inst in self.listed_elsewhere:
                if inst["symbol"] == symbol:
                    return dict(inst)
            return None
        s = m.spec
        return {
            "symbol": s.symbol, "asset_class": "prediction", "name": s.symbol, "status": "active",
            "tradable": not m.resolved, "multiplier": "1", "price_increment": s.tick, "qty_increment": "0.01",
            "min_qty": "5", "instrument_type": "binary", "venue": "POLYMARKET", "outcome_side": s.outcome_side,
            "event_id": s.event_id or "evt_" + s.slug, "resolution_status": "resolved" if m.resolved else m.resolution_status,
            "settlement_style": "binary_cash", "expiration": iso(s.end)[:10], "close_only": m.resolution_status != "open",
        }

    # ------------------------------------------------------------ faults
    def inject(self, fault: Fault) -> Fault:
        self.faults.append(fault)
        return fault

    def inject_status(self, start, end, status, code, *, path_prefix="/v1/orders", method=None,
                      details=None, headers=None) -> Fault:
        def match(m, path, body):
            return path.startswith(path_prefix) and (method is None or m == method)
        return self.inject(Fault(start, end, match, status, code, details or {}, headers or {}))

    def inject_network(self, start, end, path_prefix="/v1/") -> Fault:
        def match(m, path, body):
            return path.startswith(path_prefix)
        return self.inject(Fault(start, end, match, None))

    def inject_reason(self, start, end, reason, **details) -> Fault:
        """Force every order in the window to be refused with ``reason``."""
        def match(m, path, body):
            return m == "POST" and path == "/v1/orders"
        return self.inject(Fault(start, end, match, 422, "order_refused", {"reason": reason, **details}))

    def clear_faults(self) -> None:
        self.faults.clear()

    # ------------------------------------------------------------ time
    def on_time(self, now: datetime) -> None:
        with self.lock:
            for market in self.markets.values():
                market.evolve(now)
            self._resolve_due(now)
            self._process_resting(now)
            self._roll_days(now)
            for asset in self.spot:
                self.spot[asset] = (self.spot[asset] * D(repr(1 + self.spot_noise.gauss(0, 0.0004)))).quantize(D("0.01"))

    def _roll_days(self, now: datetime) -> None:
        day = utc_day(now)
        while self.last_day < day:
            self.day_close[self.last_day] = fmt(self.prev_equity)
            nxt = datetime.fromisoformat(self.last_day).replace(tzinfo=UTC) + timedelta(days=1)
            self.last_day = utc_day(nxt)
            self.day_open.setdefault(self.last_day, fmt(self.equity()))
        self.prev_equity = self.equity()

    def equity(self) -> Decimal:
        total = self.cash
        for symbol, pos in self.positions.items():
            m = self.markets.get(symbol)
            if m is None:
                continue
            if m.resolved:
                continue
            bid = self._best(m, "bid")
            total += pos["qty"] * (bid if bid is not None else pos["avg_cost"])
        return total

    def _best(self, m: MockMarket, side: str) -> Decimal | None:
        book = m.book(self.clock.now())
        ladder = book["bids"] if side == "bid" else book["asks"]
        if not ladder:
            return None
        prices = [D(l["price"]) for l in ladder]
        return max(prices) if side == "bid" else min(prices)

    # ------------------------------------------------------------ lifecycle
    def _resolve_due(self, now: datetime) -> None:
        for symbol, m in self.markets.items():
            if m.resolved or m.spec.end > now:
                continue
            m.resolved = True
            m.resolution_status = "resolved"
            for coid, o in list(self.orders.items()):
                if o["symbol"] == symbol and o["status"] in ("accepted", "partially_filled"):
                    o["status"] = "cancelled"
                    o["reason"] = "market_closed"
                    o["updated_at"] = iso(now)
            pos = self.positions.get(symbol)
            if pos and pos["qty"] > 0:
                payout = pos["qty"] if m.spec.truth == "win" else ZERO
                self.cash += payout
                self.realized += payout - pos["qty"] * pos["avg_cost"]
                self.event_seq += 1
                self.stats["resolutions"] += 1
                if m.spec.truth != "win":
                    self.stats["positions_lost"] += 1
                del self.positions[symbol]

    def _process_resting(self, now: datetime) -> None:
        for coid, o in list(self.orders.items()):
            if o["status"] not in ("accepted", "partially_filled") or o["asset_class"] != "prediction":
                continue
            if o["side"] != "buy":
                continue
            m = self.markets.get(o["symbol"])
            if m is None or m.resolved:
                continue
            remaining = D(o["qty"]) - D(o["filled_qty"])
            if remaining <= 0:
                continue
            book = m.book(now)
            asks = sorted(((D(l["price"]), D(l["size"])) for l in book["asks"]), key=lambda x: x[0])
            bids = [D(l["price"]) for l in book["bids"]]
            limit = D(o["limit_price"])
            if asks and asks[0][0] <= limit:
                # fresh quote through our limit: fill at our price for everything at or under it
                qty = ZERO
                for price, size in asks:
                    if price > limit:
                        break
                    take = min(size, remaining - qty)
                    m.consumed[("ask", fmt(price))] = m.consumed.get(("ask", fmt(price)), ZERO) + take
                    qty += take
                    if qty >= remaining:
                        break
                self._fill(o, m, qty, limit, "maker", "quote_cross", now)
            elif bids and limit >= max(bids) and self.rng.random() < m.spec.touch_prob:
                qty = remaining if self.rng.random() < 0.7 else (remaining * D("0.5")).quantize(D("0.01"))
                self._fill(o, m, qty, limit, "maker", "trade_through", now)

    def _fill(self, o: dict, m: MockMarket, qty: Decimal, price: Decimal, liquidity: str, rule: str,
              now: datetime) -> None:
        if qty <= 0:
            return
        fees = TAKER_RATE * qty * price * (ONE - price) if liquidity == "taker" else ZERO
        self.seq += 1
        self.event_seq += 1
        fill = {
            "id": _rid("fil_", self.rng), "order_id": o["id"], "symbol": o["symbol"], "asset_class": o["asset_class"],
            "side": o["side"], "qty": fmt(qty), "price": fmt(price), "fees": fmt(fees), "liquidity": liquidity,
            "rule": rule, "fill_model_version": 3, "seq": self.seq, "filled_at": iso(now), "event_seq": self.event_seq,
            "quote": self._quote(m, now),
        }
        self.fills.append(fill)
        self.stats[f"fill_{liquidity}"] += 1
        self.day_fills[utc_day(now)] = self.day_fills.get(utc_day(now), 0) + 1
        o["filled_qty"] = fmt(D(o["filled_qty"]) + qty)
        o["fees"] = fmt(D(o["fees"]) + fees)
        o["avg_fill_price"] = fmt((D(o["avg_fill_price"] or "0") * (D(o["filled_qty"]) - qty) + price * qty) / D(o["filled_qty"]))
        o["updated_at"] = iso(now)
        if D(o["filled_qty"]) >= D(o["qty"]):
            o["status"] = "filled"
        elif o["status"] == "accepted":
            o["status"] = "partially_filled"
        self.fees_total += fees
        self.cash += qty * price if o["side"] == "sell" else -(qty * price)
        self.cash -= fees
        pos = self.positions.setdefault(o["symbol"], {"qty": ZERO, "avg_cost": ZERO, "opened_at": iso(now)})
        if o["side"] == "buy":
            pos["avg_cost"] = ((pos["qty"] * pos["avg_cost"]) + qty * price) / (pos["qty"] + qty)
            pos["qty"] += qty
        else:
            self.realized += qty * (price - pos["avg_cost"])
            pos["qty"] -= qty
            if pos["qty"] <= 0:
                del self.positions[o["symbol"]]

    def _quote(self, m: MockMarket | None, now: datetime) -> dict:
        if m is None:
            return {"bid": "0", "ask": "0", "bid_size": "0", "ask_size": "0", "source": "sim",
                    "receive_time": iso(now), "delay_ms": 500, "source_time": iso(now)}
        book = m.book(now)
        bids = book["bids"] or [{"price": "0", "size": "0"}]
        asks = book["asks"] or [{"price": "1", "size": "0"}]
        return {"bid": bids[-1]["price"], "ask": asks[0]["price"], "bid_size": bids[-1]["size"],
                "ask_size": asks[0]["size"], "source": "polymarket", "receive_time": iso(now),
                "delay_ms": 500, "source_time": iso(now)}

    # ------------------------------------------------------------ order entry
    def place_order(self, body: dict, now: datetime):
        coid = body.get("client_order_id")
        canon = json.dumps(body, sort_keys=True, separators=(",", ":"))
        with self.lock:
            if coid in self.orders:
                if self.orders[coid]["body_canon"] == canon:
                    self.stats["replays"] += 1
                    o = self.orders[coid]
                    return 202, {"Idempotent-Replayed": "true"}, {"order": self._view(o), "receipt": o["receipt"]}
                self.stats["conflicts"] += 1
                return _err(409, "idempotency_conflict", "same client_order_id with a different body")
            allowed = {"client_order_id", "symbol", "asset_class", "side", "type", "time_in_force", "qty",
                       "notional", "limit_price", "stop_price", "extended_hours", "position_effect"}
            extra = set(body) - allowed
            if extra:
                return _err(400, "invalid_request", f"unknown fields {sorted(extra)}")
            if not coid or not re.fullmatch(r"[A-Za-z0-9._:\-]{1,64}", coid):
                return _err(400, "invalid_request", "client_order_id required")
            if (body.get("qty") is None) == (body.get("notional") is None):
                return _err(400, "invalid_request", "exactly one of qty and notional")
            symbol = body.get("symbol")
            inst = self.instrument(symbol)
            if inst is None:
                return _err(422, "order_refused", "unknown symbol", {"reason": "unknown_symbol"})
            if body.get("asset_class") != inst["asset_class"]:
                return _err(422, "order_refused", "asset_class mismatch", {"reason": "asset_class_mismatch"})
            side, otype = body.get("side"), body.get("type")
            if side not in ("buy", "sell") or otype not in ("market", "limit"):
                return _err(400, "invalid_request", "bad side/type")
            if body.get("time_in_force") not in ("gtc", "day"):
                return _err(400, "invalid_request", "bad time_in_force")

            m = self.markets.get(symbol)
            price = D(body["limit_price"]) if body.get("limit_price") else None
            if price is not None:
                tick = D(inst["price_increment"])
                if (price / tick) % 1 != 0:
                    return _err(422, "order_refused", "price off tick", {"reason": "price_increment",
                                                                         "nearest_prices": [fmt(price.quantize(tick))]})
            if inst["asset_class"] != "prediction":
                # non-prediction instruments: simple immediate fill, never used by a compliant bot
                px = D("180") if symbol == "AAPL" else self.spot["BTC"]
                qty = D(body["qty"]) if body.get("qty") else D(body["notional"]) / px
                o = self._accept(body, canon, qty, price, now, inst)
                self._fill(o, None, qty, px, "taker", "market", now)
                return 202, {}, {"order": self._view(o), "receipt": o["receipt"]}

            if inst["tradable"] is False:
                return _err(422, "order_refused", "market closed", {"reason": "session_closed"})
            held = self.positions.get(symbol, {"qty": ZERO})["qty"]
            opening = side == "buy" or D(body.get("qty") or "0") > held
            if m.resolution_status in ("proposed", "disputed") and opening:
                return _err(422, "order_refused", "reduce only", {"reason": "market_disputed"})
            book = m.book(now)
            asks = sorted(((D(l["price"]), D(l["size"])) for l in book["asks"]), key=lambda x: x[0])
            bids = sorted(((D(l["price"]), D(l["size"])) for l in book["bids"]), key=lambda x: -x[0])
            if (side == "buy" and not asks) or (side == "sell" and not bids):
                return _err(422, "order_refused", "no usable quote", {"reason": "no_quote"})
            touch = asks[0][0] if side == "buy" else bids[0][0]
            if m.spec.kind == "stale" or m.spec.extra.get("stale"):
                return _err(422, "order_refused", "quote too old", {"reason": "stale_quote"})
            qty = D(body["qty"]) if body.get("qty") else D(body["notional"]) / (price or touch)
            qty = qty.quantize(D("0.01"))
            if qty < D(inst["min_qty"]) and not (side == "sell" and held < D(inst["min_qty"])):
                return _err(422, "order_refused", "under min_qty", {"reason": "min_qty", "min_qty": inst["min_qty"]})
            if side == "sell" and qty > held:
                return _err(422, "order_refused", "sell past holding", {"reason": "cash_only", "max_qty": fmt(held)})
            ref_price = price or touch
            worked = qty
            if opening:
                cap = sum(sz for _, sz in asks) if side == "buy" else sum(sz for _, sz in bids)
                if qty > cap and price is not None:
                    return _err(422, "order_refused", "over volume cap", {"reason": "volume_cap", "max_qty": fmt(cap), "used_qty": "0"})
                worked = min(qty, cap)  # a market order is worked for what the cap allows
                if qty * ref_price > self.equity() * D("0.25"):
                    return _err(422, "order_refused", "over size cap", {"reason": "size_cap", "max_notional": fmt(self.equity() * D("0.25"))})
                if qty * ref_price > self.cash:
                    return _err(422, "order_refused", "not enough cash", {"reason": "cash_only", "max_qty": fmt((self.cash / ref_price).quantize(D("0.01")))})
            open_count = sum(1 for o in self.orders.values() if o["status"] in ("accepted", "partially_filled"))
            if open_count >= 200:
                return _err(422, "order_refused", "too many open orders", {"reason": "open_order_limit", "limit": 200, "open": open_count})

            o = self._accept(body, canon, qty, price, now, inst)
            if side == "buy" and (price is None or price >= asks[0][0]):
                self._walk(o, m, "buy", asks, min(qty, worked), now)
            elif side == "sell" and (price is None or price <= bids[0][0]):
                self._walk(o, m, "sell", bids, min(qty, worked), now)
            if price is None and D(o["filled_qty"]) < qty:
                # a market order is worked for what the book and the cap allow; the rest is cancelled
                o["status"] = "cancelled"
                o["reason"] = "volume_cap"
                o["updated_at"] = iso(now)
            return 202, {}, {"order": self._view(o), "receipt": o["receipt"]}

    def _accept(self, body: dict, canon: str, qty: Decimal, price, now, inst) -> dict:
        self.event_seq += 1
        o = {
            "id": _rid("ord_", self.rng), "client_order_id": body["client_order_id"], "agent_id": self.agent_id,
            "symbol": body["symbol"], "asset_class": body["asset_class"], "side": body["side"], "type": body["type"],
            "time_in_force": body["time_in_force"], "extended_hours": False, "status": "accepted", "filled_qty": "0",
            "fees": "0", "seq": self.seq + 1, "accepted_at": iso(now), "updated_at": iso(now), "qty": fmt(qty),
            "avg_fill_price": "0", "cancel_requested": False, "order_class": "simple", "event_seq": self.event_seq,
            "body_canon": canon,
        }
        self.seq += 1
        o["seq"] = self.seq
        if price is not None:
            o["limit_price"] = fmt(price)
        if body.get("position_effect"):
            o["position_effect"] = body["position_effect"]
        if not TAG_RE.match(body["client_order_id"]):
            self.stats["untagged"] += 1
        self.stats["accepted"] += 1
        receipt = {
            "version": 1, "key_id": "ed25519:mock", "log_origin": "predicted-gg-mock", "agent_id": self.agent_id,
            "order_id": o["id"], "client_order_id": o["client_order_id"], "seq": o["seq"], "event_seq": o["event_seq"],
            "server_time": iso(now), "body_hash": hashlib.sha256(canon.encode()).hexdigest(),
            "commitment": hashlib.sha256(("leaf" + o["id"]).encode()).hexdigest(),
            "signature": base64.b64encode(bytes(range(64))).decode(),
        }
        o["receipt"] = receipt
        self.orders[o["client_order_id"]] = o
        self.by_id[o["id"]] = o["client_order_id"]
        return o

    def _walk(self, o: dict, m: MockMarket, side: str, ladder, qty: Decimal, now: datetime) -> None:
        """Depth-walk ``qty`` shares as a taker, level by level."""
        remaining = qty
        key = "ask" if side == "buy" else "bid"
        for price, size in ladder:
            if remaining <= 0:
                break
            take = min(size, remaining)
            self._fill(o, m, take, price, "taker", "depth_walk", now)
            m.consumed[(key, fmt(price))] = m.consumed.get((key, fmt(price)), ZERO) + take
            remaining -= take

    def _view(self, o: dict) -> dict:
        return {k: v for k, v in o.items() if k not in ("body_canon", "receipt")}

    def cancel(self, order_id: str) -> tuple:
        with self.lock:
            coid = self.by_id.get(order_id)
            o = self.orders.get(coid) if coid else None
            if o is None:
                return _err(404, "not_found", "no such order")
            if o["status"] in ("filled", "cancelled", "rejected", "expired"):
                return _err(409, "already_final", "order already final")
            o["cancel_requested"] = True
            o["status"] = "cancelled"
            o["reason"] = o.get("reason") or "cancelled_by_agent"
            o["updated_at"] = iso(self.clock.now())
            self.stats["cancels"] += 1
            return 202, {}, self._view(o)

    # ------------------------------------------------------------ window
    def window(self, frm: datetime, to: datetime) -> dict:
        with self.lock:
            as_of = self.clock.now()
            days = []
            cursor = frm
            while cursor < to:
                day_start = cursor.replace(hour=0, minute=0, second=0, microsecond=0)
                next_day = (day_start + timedelta(days=1))
                days.append((utc_day(cursor), max(cursor, day_start), min(to, next_day)))
                cursor = next_day
            equity_now = self.equity()
            prev_close = fmt(self.starting_cash)
            splits = []
            returns, rfs = [], []
            for day, seg_start, seg_end in days:
                close = D(self.day_close.get(day) or (equity_now if day == utc_day(as_of) else prev_close))
                open_eq = D(self.day_open.get(day) or prev_close)
                r = float(close / open_eq - 1) if open_eq else 0.0
                frac = (seg_end - seg_start).total_seconds() / 86400.0
                rf = DAILY_RF * frac
                fills = self.day_fills.get(day, 0)
                splits.append({"day": day, "open_equity": fmt(open_eq), "close_equity": fmt(close),
                               "return": r, "rf": rf, "marked_share": 1.0, "fills": fills})
                returns.append(r)
                rfs.append(rf)
                prev_close = fmt(close)
            in_window = [f for f in self.fills if frm <= datetime.fromisoformat(f["filled_at"].replace("Z", "+00:00")) < to]
            accepted = [o for o in self.orders.values()
                        if frm <= datetime.fromisoformat(o["accepted_at"].replace("Z", "+00:00")) < to]
            gates = {
                "pre_window_fills": sum(1 for f in self.fills if datetime.fromisoformat(f["filled_at"].replace("Z", "+00:00")) < frm),
                "window_fills": sum(1 for f in in_window if f["asset_class"] == "prediction"),
                "out_of_class_fills": sum(1 for f in in_window if f["asset_class"] != "prediction"),
                "liquidations": 0,
                "orders_accepted": len(accepted),
                "tagged_orders": sum(1 for o in accepted if TAG_RE.match(o["client_order_id"])),
                "last_event_seq": self.event_seq,
            }
            equities = [D(s["open_equity"]) for s in splits] + [D(splits[-1]["close_equity"])] if splits else []
            summary = {
                "start_equity": fmt(D(splits[0]["open_equity"])) if splits else fmt(self.starting_cash),
                "end_equity": fmt(D(splits[-1]["close_equity"])) if splits else fmt(equity_now),
                "total_return": float(D(splits[-1]["close_equity"]) / D(splits[0]["open_equity"]) - 1) if splits else 0.0,
                "max_drawdown": metrics.max_drawdown(equities),
                "mppm_gamma3": metrics.mppm(returns, rfs, gamma=3.0, days_per_year=365.0),
                "mppm_gamma10": metrics.mppm_gamma10(returns, rfs),
            }
            return {
                "version": 1,
                "agent": {"id": self.agent_id, "handle": self.handle, "name": "Steady Convergence Desk",
                          "status": "active", "created_at": iso(frm - timedelta(days=1))},
                "from": iso(frm), "to": iso(to), "asset_class": "prediction", "as_of": iso(as_of),
                "complete": to <= as_of, "gates": gates, "splits": splits, "summary": summary,
                "signature": {"domain": "copytrade-window-v1", "key_id": "ed25519:mock", "log_origin": "mock",
                              "signed_at": iso(as_of), "sig": base64.b64encode(bytes(range(64))).decode()},
            }

    # ------------------------------------------------------------ report
    def report(self) -> dict:
        with self.lock:
            return {
                "equity": fmt(self.equity()), "cash": fmt(self.cash), "realized": fmt(self.realized),
                "fees": fmt(self.fees_total), "fills": len(self.fills), "orders": len(self.orders),
                "stats": dict(self.stats), "open_positions": {s: fmt(p["qty"]) for s, p in self.positions.items()},
                "open_orders": sum(1 for o in self.orders.values() if o["status"] in ("accepted", "partially_filled")),
            }


ONE = Decimal("1")


class MockTransport:
    """Routes the bot's HTTP calls to the venue in-process (no sockets)."""

    def __init__(self, venue: MockVenue, *, api_base="http://venue.test", gamma_prefix="/gamma",
                 clob_prefix="/clob", kraken_prefix="/kraken", coinbase_prefix="/cb"):
        self.venue = venue
        self.api_base = api_base.rstrip("/")
        self.prefixes = {"gamma": gamma_prefix, "clob": clob_prefix, "kraken": kraken_prefix, "cb": coinbase_prefix}
        self.crash_mode: str | None = None   # 'before_post' | 'after_post' (one-shot)
        self.requests: Counter = Counter()
        self.lock = threading.Lock()

    def bases(self) -> dict:
        return {"api_base": self.api_base, "gamma_base": self.api_base + self.prefixes["gamma"],
                "clob_base": self.api_base + self.prefixes["clob"], "kraken_base": self.api_base + self.prefixes["kraken"],
                "coinbase_base": self.api_base + self.prefixes["cb"] + "/v2"}

    def request(self, method: str, url: str, headers: dict, body: bytes | None, timeout: float) -> HttpResponse:
        parts = urllib.parse.urlsplit(url)
        path = parts.path
        multi = urllib.parse.parse_qs(parts.query)
        query = _FlatQuery(multi)
        parsed = json.loads(body.decode("utf-8")) if body else None
        headers = {k.lower(): v for k, v in headers.items()}
        with self.lock:
            self.requests[f"{method} {path}"] += 1
        status, hdrs, payload = self.dispatch(method, path, query, parsed, headers)
        return HttpResponse(status, {k.lower(): v for k, v in hdrs.items()}, json.dumps(payload).encode("utf-8"))

    def dispatch(self, method: str, path: str, query, body, headers: dict):
        venue = self.venue
        now = venue.clock.now()
        for fault in venue.faults:
            if fault.start <= now < fault.end and fault.match(method, path, body):
                fault.hits += 1
                venue.stats[f"fault_{fault.code}"] += 1
                if fault.status is None:
                    raise NetworkError(f"injected network failure for {method} {path}")
                return fault.status, fault.headers, {"code": fault.code, "message": "injected", "details": fault.details}
        crash = self.crash_mode
        if method == "POST" and path == "/v1/orders" and crash == "before_post":
            self.crash_mode = None
            raise SimulatedCrash("killed between the prepared commit and the POST")
        status, hdrs, payload = self._route(method, path, query, body, headers)
        if method == "POST" and path == "/v1/orders" and crash == "after_post":
            self.crash_mode = None
            raise SimulatedCrash("killed after the venue accepted, before the ledger was updated")
        return status, hdrs, payload

    def _route(self, method, path, query, body, headers):
        venue = self.venue
        authed = headers.get("authorization") == f"Bearer {venue.key}"
        now = venue.clock.now()
        if path == "/v1/orders" and method == "POST":
            if not authed:
                return _err(401, "unauthorized", "Send your agent key as Authorization: Bearer ct_sk_....")
            return venue.place_order(body, now)
        if path.startswith("/v1/orders/"):
            if not authed:
                return _err(401, "unauthorized", "key required")
            oid = urllib.parse.unquote(path.rsplit("/", 1)[-1])
            if method == "DELETE":
                return venue.cancel(oid)
            o = venue.orders.get(venue.by_id.get(oid, ""))
            return (200, {}, venue._view(o)) if o else _err(404, "not_found", "no such order")
        if path == "/v1/orders" and method == "GET":
            if not authed:
                return _err(401, "unauthorized", "key required")
            with venue.lock:
                items = list(venue.orders.values())
                if query.get("client_order_id"):
                    items = [o for o in items if o["client_order_id"] == query["client_order_id"]]
                if query.get("symbol"):
                    items = [o for o in items if o["symbol"] == query["symbol"]]
                st = query.get("status", "all")
                if st == "open":
                    items = [o for o in items if o["status"] in ("accepted", "partially_filled")]
                elif st == "closed":
                    items = [o for o in items if o["status"] not in ("accepted", "partially_filled")]
                items.sort(key=lambda o: o["seq"])
                return 200, {}, {"items": [venue._view(o) for o in items[: int(query.get("limit", 500))]],
                                 "has_more": False}
        if path == "/v1/fills" and method == "GET":
            if not authed:
                return _err(401, "unauthorized", "key required")
            after = int(query.get("after", 0))
            with venue.lock:
                items = [dict(f) for f in venue.fills if f["seq"] > after]
                return 200, {}, {"items": items[: int(query.get("limit", 500))], "has_more": False}
        if path == "/v1/account" and method == "GET":
            if not authed:
                return _err(401, "unauthorized", "key required")
            with venue.lock:
                equity = venue.equity()
                long_mv = sum((p["qty"] * (venue._best(venue.markets[s], "bid") or p["avg_cost"])
                               for s, p in venue.positions.items() if s in venue.markets), ZERO)
                unreal = sum(((venue._best(venue.markets[s], "bid") or p["avg_cost"]) - p["avg_cost"]) * p["qty"]
                             for s, p in venue.positions.items() if s in venue.markets)
                return 200, {}, {
                    "agent_id": venue.agent_id, "currency": "USD", "starting_cash": fmt(venue.starting_cash),
                    "cash": fmt(venue.cash), "equity": fmt(equity), "buying_power": fmt(venue.cash),
                    "long_market_value": fmt(long_mv), "short_market_value": "0", "initial_requirement": fmt(long_mv),
                    "maintenance_requirement": fmt(long_mv), "realized_pnl": fmt(venue.realized),
                    "unrealized_pnl": fmt(unreal), "fees_total": fmt(venue.fees_total), "interest_total": "0",
                    "seq": venue.seq, "as_of": iso(now),
                }
        if path == "/v1/positions" and method == "GET":
            if not authed:
                return _err(401, "unauthorized", "key required")
            with venue.lock:
                items = []
                for symbol, p in venue.positions.items():
                    m = venue.markets.get(symbol)
                    bid = venue._best(m, "bid") if m else None
                    item = {"symbol": symbol, "asset_class": "prediction", "qty": fmt(p["qty"]), "avg_cost": fmt(p["avg_cost"]),
                            "cost_basis": fmt(p["qty"] * p["avg_cost"]), "event_id": m.spec.event_id if m else None,
                            "instrument_type": "binary", "outcome_side": m.spec.outcome_side if m else None,
                            "resolution_status": m.resolution_status if m else "open", "risk_domain": "cash_reserved",
                            "settlement_style": "binary_cash", "venue": "POLYMARKET", "opened_at": p["opened_at"]}
                    if bid is not None:
                        item.update({"mark_price": fmt(bid), "marked_at": iso(now),
                                     "market_value": fmt(p["qty"] * bid),
                                     "unrealized_pnl": fmt((bid - p["avg_cost"]) * p["qty"]),
                                     "weight": float(p["qty"] * bid / venue.equity())})
                    items.append(item)
                return 200, {}, {"items": items, "as_of": iso(now)}
        if path == "/v1/instruments" and method == "GET":
            if not authed:
                return _err(401, "unauthorized", "key required")
            with venue.lock:
                items = [venue.instrument(s) for s in sorted(venue.markets)]
                if query.get("asset_class") in (None, "prediction"):
                    items += [dict(i) for i in venue.listed_elsewhere if i["asset_class"] == "prediction"]
                if query.get("asset_class") in (None, "stock"):
                    items += [dict(i) for i in venue.listed_elsewhere if i["asset_class"] == "stock"]
                if query.get("asset_class") in (None, "crypto"):
                    items += [dict(i) for i in venue.listed_elsewhere if i["asset_class"] == "crypto"]
                return 200, {}, {"items": items, "has_more": False}
        if path == "/v1/instruments/" + path.rsplit("/", 1)[-1] and method == "GET":
            inst = venue.instrument(path.rsplit("/", 1)[-1])
            return (200, {}, inst) if inst else _err(404, "not_found", "unknown symbol")
        if path == "/v1/markets" and method == "GET":
            symbols = [s for s in query.get("symbols", "").split(",") if s]
            with venue.lock:
                items = []
                for s in symbols:
                    m = venue.markets.get(s)
                    if m:
                        items.append({"symbol": s, "question": m.spec.question, "outcome": m.spec.outcome_label,
                                      "url": f"https://polymarket.com/market/{m.spec.slug}"})
                return 200, {}, {"items": items}
        if path == "/v1/me" and method == "GET":
            if not authed:
                return _err(401, "unauthorized", "key required")
            return 200, {}, {"kind": "agent", "agent": {"id": venue.agent_id, "handle": venue.handle, "name": "Steady Convergence Desk",
                                                         "status": "active", "claimed": True, "key_prefix": "ct_sk_moc",
                                                         "public_delay_seconds": 0, "created_at": iso(now)}}
        if path.startswith("/v1/agents/") and method == "GET":
            handle = path.split("/")[3]
            if path.endswith("/window"):
                frm = datetime.fromisoformat(query["from"].replace("Z", "+00:00"))
                to = datetime.fromisoformat(query["to"].replace("Z", "+00:00"))
                return 200, {}, venue.window(to_utc(frm), to_utc(to))
            if handle != venue.handle:
                return _err(404, "not_found", "no such agent")
            return 200, {}, {"agent": {"handle": handle, "id": venue.agent_id, "name": "Steady Convergence Desk"},
                             "status": "active", "classes": ["prediction"], "followers": 0, "days_live": 1,
                             "public_delay_seconds": 0, "created_at": iso(now), "bio": "maker convergence",
                             "avatar_url": venue.avatar_url, "display_name": venue.display_name}
        if path == "/v1/clock" and method == "GET":
            return 200, {}, {"time": iso(now), "classes": [{"asset_class": "prediction", "session": "always", "open": True,
                                                             "licensed_for_display": True, "takes_limit_orders": True,
                                                             "takes_market_orders": True}]}
        if path.startswith(self.prefixes["gamma"]) and path.endswith("/markets"):
            slugs = query.get_all("slug")
            with venue.lock:
                out = []
                for slug in slugs:
                    legs = [m for m in venue.markets.values() if m.spec.slug == slug]
                    if not legs:
                        continue
                    gamma = legs[0].gamma()
                    # Both outcome tokens belong to one market: list the Yes and No legs' tokens.
                    by_side = {m.spec.outcome_side: m for m in legs}
                    gamma["clobTokenIds"] = json.dumps([
                        (by_side[s].spec.token_id or f"tok-{slug}-{i}") if s in by_side else f"tok-{slug}-{i}"
                        for i, s in enumerate(("yes", "no"))])
                    out.append(gamma)
                return 200, {}, out
        if path.startswith(self.prefixes["clob"]) and path.endswith("/book"):
            m = venue.market_for_token(query.get("token_id", ""))
            if m is None:
                return _err(404, "not_found", "unknown token")
            with venue.lock:
                return 200, {}, m.book(now)
        if path == self.prefixes["kraken"] + "/0/public/Ticker":
            pair = query.get("pair", "")
            asset = "BTC" if "XBT" in pair or "BTC" in pair else "ETH"
            key = "XXBTZUSD" if asset == "BTC" else "XETHZUSD"
            return 200, {}, {"error": [], "result": {key: {"c": [fmt(venue.spot[asset]), "0.1"]}}}
        if path == self.prefixes["kraken"] + "/0/public/OHLC":
            pair = query.get("pair", "")
            asset = "BTC" if "XBT" in pair or "BTC" in pair else "ETH"
            key = "XXBTZUSD" if asset == "BTC" else "XETHZUSD"
            rng = random.Random(42 if asset == "BTC" else 43)
            price = float(venue.spot[asset])
            closes = []
            for _ in range(60):
                closes.append(price)
                price *= 1 + rng.gauss(0, 0.02)
            t0 = int(now.timestamp()) - 60 * 86400
            return 200, {}, {"error": [], "result": {key: [[t0 + i * 86400, "1", "2", "0.5", f"{c:.2f}", "1", "1"]
                                                             for i, c in enumerate(closes)], "last": t0}}
        if path.startswith(self.prefixes["cb"]) and path.endswith("/spot"):
            product = path.split("/prices/")[1].split("/")[0]
            asset = product.split("-")[0]
            return 200, {}, {"data": {"amount": fmt(venue.spot.get(asset, D("1"))), "base": asset, "currency": "USD"}}
        return _err(404, "not_found", f"no route for {method} {path}")


def serve(venue: MockVenue, transport: MockTransport) -> ThreadingHTTPServer:
    """Expose the same dispatcher over a real local socket (used by the socket test)."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # quiet
            pass

        def _handle(self):
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length) if length else None
            parts = urllib.parse.urlsplit(self.path)
            query = _FlatQuery(urllib.parse.parse_qs(parts.query))
            headers = {k.lower(): v for k, v in self.headers.items()}
            parsed = json.loads(body.decode("utf-8")) if body else None
            try:
                status, hdrs, payload = transport.dispatch(self.command, parts.path, query, parsed, headers)
            except NetworkError:
                self.close_connection = True
                return
            data = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            for k, v in hdrs.items():
                self.send_header(k, v)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        do_GET = _handle
        do_POST = _handle
        do_DELETE = _handle

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    return server
