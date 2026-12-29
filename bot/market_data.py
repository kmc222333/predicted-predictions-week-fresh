"""Order books and public market data.

Polymarket's CLOB returns ``asks`` in *descending* price order and ``bids``
ascending.  Nothing here relies on that: best prices are computed with
``min``/``max`` and both ladders are re-sorted ascending on parse.
"""

from __future__ import annotations

import json
import logging
import math
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from typing import Any

from bot.clock import Clock, SystemClock, to_utc
from bot.config import Config
from bot.http import NetworkError, Transport, UrllibTransport
from bot.num import D, dec

log = logging.getLogger("bot.market_data")


ONE = Decimal("1")


@dataclass(frozen=True)
class Level:
    price: Decimal
    size: Decimal


@dataclass
class WalkResult:
    vwap: Decimal | None
    filled: Decimal
    unfilled: Decimal
    levels: int

    @property
    def complete(self) -> bool:
        return self.unfilled == 0 and self.filled > 0


@dataclass
class Book:
    token_id: str
    bids: list[Level] = field(default_factory=list)  # ascending
    asks: list[Level] = field(default_factory=list)  # ascending
    timestamp_ms: int | None = None
    received_at: datetime | None = None
    tick_size: Decimal = Decimal("0.001")
    min_order_size: Decimal = Decimal("5")
    book_hash: str | None = None
    neg_risk: bool = False

    # -- touch
    @property
    def best_bid(self) -> Decimal | None:
        # bids ascending, but never trust order: take the maximum explicitly
        return max((l.price for l in self.bids), default=None)

    @property
    def best_ask(self) -> Decimal | None:
        # asks arrive descending from Polymarket: take the minimum explicitly
        return min((l.price for l in self.asks), default=None)

    @property
    def spread(self) -> Decimal | None:
        bid, ask = self.best_bid, self.best_ask
        return None if bid is None or ask is None else ask - bid

    def age_seconds(self, now: datetime) -> float:
        now = to_utc(now)
        if self.timestamp_ms is not None:
            stamped = datetime.fromtimestamp(self.timestamp_ms / 1000.0, tz=to_utc(now).tzinfo)
            return (now - stamped).total_seconds()
        return (now - self.received_at).total_seconds() if self.received_at else math.inf

    def is_valid(self, now: datetime, max_age: float) -> bool:
        bid, ask = self.best_bid, self.best_ask
        if bid is None or ask is None:
            return False
        age = self.age_seconds(now)
        # Books fetched in a batch can be stamped seconds after the tick began;
        # allow generous cross-host clock skew, still reject truly stale books.
        if not (-60.0 <= age <= max_age):
            return False
        if bid <= 0 or ask > 1 or bid >= ask:
            return False
        return True

    # -- depth
    def best_first(self, side: str) -> list[Level]:
        """Ladder ordered best price first: asks ascending, bids descending."""
        return self.asks if side in ("buy", "ask") else list(reversed(self.bids))

    def top_depth(self, side: str, levels: int = 3) -> Decimal:
        """Total size at the ``levels`` best price levels of ``side`` ('bid' or 'ask')."""
        ladder = self.best_first(side)
        return sum((l.size for l in ladder[:levels]), D(0))

    def band_depth(self, side: str, width: Decimal = Decimal("0.010")) -> Decimal:
        """Total size within ``width`` (default 1 cent) of the touch on ``side``."""
        span = D(width)
        if side in ("buy", "ask"):
            best = self.best_ask
            if best is None:
                return D(0)
            ceiling = best + span
            return sum((l.size for l in self.asks if best <= l.price <= ceiling), D(0))
        best = self.best_bid
        if best is None:
            return D(0)
        floor = best - span
        return sum((l.size for l in self.bids if floor <= l.price <= best), D(0))

    def depth_walk(self, side: str, qty: Decimal) -> WalkResult:
        """Walk the ladder for ``qty`` shares.  side='buy' consumes asks, 'sell' consumes bids."""
        ladder = self.best_first(side)
        remaining = D(qty)
        notional = D(0)
        filled = D(0)
        used = 0
        for level in ladder:
            if remaining <= 0:
                break
            take = min(level.size, remaining)
            notional += take * level.price
            filled += take
            remaining -= take
            used += 1
        vwap = (notional / filled) if filled > 0 else None
        return WalkResult(vwap, filled, remaining, used)

    def price_for_fill(self, side: str, qty: Decimal) -> Decimal | None:
        """Limit price that captures ``qty`` through the ladder (the worst level touched)."""
        ladder = self.best_first(side)
        remaining = D(qty)
        last = None
        for level in ladder:
            if remaining <= 0:
                break
            last = level.price
            remaining -= level.size
        return last if remaining <= 0 and last is not None else None


def _parse_levels(raw: list, side: str) -> list[Level]:
    merged: dict[Decimal, Decimal] = {}
    for item in raw or []:
        if not isinstance(item, dict):
            continue
        price = dec(item.get("price"))
        size = dec(item.get("size"))
        if price is None or size is None or price <= 0 or size <= 0:
            continue
        if price > 1:
            continue
        merged[price] = merged.get(price, D(0)) + size
    levels = [Level(price, size) for price, size in merged.items()]
    levels.sort(key=lambda l: l.price)
    return levels


def parse_clob_book(raw: dict, *, now: datetime, token_id: str | None = None) -> Book:
    """Normalise a CLOB ``/book`` payload into a :class:`Book` (both ladders ascending)."""
    if not isinstance(raw, dict):
        raise ValueError("book payload is not an object")
    bids = _parse_levels(raw.get("bids"), "bid")
    asks = _parse_levels(raw.get("asks"), "ask")
    timestamp = raw.get("timestamp")
    try:
        timestamp_ms = int(timestamp) if timestamp is not None else None
    except (TypeError, ValueError):
        timestamp_ms = None
    return Book(
        token_id=token_id or str(raw.get("asset_id") or ""),
        bids=sorted(bids, key=lambda l: l.price),
        asks=sorted(asks, key=lambda l: l.price),
        timestamp_ms=timestamp_ms,
        received_at=to_utc(now),
        tick_size=dec(raw.get("tick_size"), Decimal("0.001")) or Decimal("0.001"),
        min_order_size=dec(raw.get("min_order_size"), Decimal("5")) or Decimal("5"),
        book_hash=raw.get("hash"),
        neg_risk=bool(raw.get("neg_risk")),
    )


class MarketDataClient:
    """Gamma metadata and CLOB books, fetched concurrently."""

    def __init__(self, config: Config, transport: Transport | None = None, clock: Clock | None = None,
                 max_workers: int | None = None):
        self.config = config
        self.transport = transport or UrllibTransport()
        self.clock = clock or SystemClock()
        self.workers = max_workers or config.max_workers
        self._pool = ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix="book")

    def close(self) -> None:
        self._pool.shutdown(wait=False)

    def _get_json(self, url: str) -> Any:
        attempt = 0
        backoff = 1.0
        while True:
            attempt += 1
            try:
                resp = self.transport.request("GET", url, {}, None, self.config.http_timeout)
            except NetworkError as exc:
                if attempt > self.config.http_retries:
                    log.debug("GET %s failed: %s", url.split("?")[0], exc)
                    return None
                self.clock.sleep(backoff)
                backoff = min(backoff * 2, 30)
                continue
            if resp.status == 200:
                try:
                    return resp.json()
                except ValueError:
                    return None
            if resp.status in (429, 503) and attempt <= self.config.http_retries:
                header = resp.header("retry-after")
                try:
                    wait = float(header) if header else backoff
                except ValueError:
                    wait = backoff
                self.clock.sleep(min(max(wait, 0.5), 30))
                backoff = min(backoff * 2, 30)
                continue
            return None

    # ------------------------------------------------------------ Gamma
    def gamma_markets(self, slugs: list[str]) -> dict[str, dict]:
        """``GET /markets?slug=a&slug=b`` in chunks; keyed by slug."""
        out: dict[str, dict] = {}
        unique = [s for s in dict.fromkeys(slugs) if s]
        for start in range(0, len(unique), 20):
            chunk = unique[start:start + 20]
            query = "&".join("slug=" + urllib.parse.quote(s) for s in chunk)
            payload = self._get_json(f"{self.config.gamma_base}/markets?{query}")
            if not isinstance(payload, list):
                continue
            for market in payload:
                slug = market.get("slug")
                if slug and slug not in out:
                    out[slug] = market
        return out

    # ------------------------------------------------------------ CLOB
    def clob_book(self, token_id: str, now: datetime | None = None) -> Book | None:
        payload = self._get_json(
            f"{self.config.clob_base}/book?token_id={urllib.parse.quote(token_id)}"
        )
        if not isinstance(payload, dict):
            return None
        try:
            return parse_clob_book(payload, now=now or self.clock.now(), token_id=token_id)
        except ValueError:
            return None

    def clob_books(self, token_ids: list[str], now: datetime | None = None) -> dict[str, Book | None]:
        """Fetch many books at once; ``None`` for any that failed.

        Each book's ``received_at`` is stamped when its own response lands
        (``clob_book`` reads the clock after the fetch), never with the
        batch/tick start time: a 60-book batch takes seconds, and stamping
        every book with the tick start made late books look future-dated.
        ``now`` is accepted for call-site compatibility and ignored.
        """
        unique = list(dict.fromkeys(t for t in token_ids if t))
        if not unique:
            return {}
        results: dict[str, Book | None] = {}
        futures = {self._pool.submit(self.clob_book, token): token for token in unique}
        for future, token in futures.items():
            try:
                results[token] = future.result()
            except Exception as exc:  # never let one bad book stop the cycle
                log.debug("book %s failed: %s", token[:12], exc)
                results[token] = None
        return results
