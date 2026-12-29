"""The six market-selection gates and the candidate ranking.

G1  status      active / open / not disputed, tradable, accepting orders, expiry known
G2  liquidity   Gamma liquidity >= 50,000 USD and 24h volume >= 30,000 USD
G3  book        CLOB book valid and <= 90s old, spread <= 0.012 (<= 0.006 when high
                probability), best bid inside the maker band
G4  exit depth  1-cent bid band depth [best_bid - 0.010, best_bid] >= 3x the intended position
G5  exclusion   no live sports, no subjective-resolution markets, no expiry cliff,
                nothing blacklisted
G6  stability   24h price change <= 0.025; crypto price-level contracts need
                |z| >= 3.5 pinning the side we would buy

Every gate reports a stable code so a rejection can be logged and counted.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from typing import Iterable

from bot.clock import parse_iso, to_utc
from bot.config import Config
from bot.crypto_signal import high_prob_side
from bot.mapping import (TOPIC_CRYPTO_PRICE, TOPIC_SPORTS_GAME, TOPIC_SUBJECTIVE, MappedContract)
from bot.market_data import Book
from bot.num import D, dec, floor_step

GATE_NAMES = {1: "status", 2: "liquidity", 3: "book", 4: "exit_depth", 5: "exclusion", 6: "stability"}


@dataclass
class Candidate:
    mc: MappedContract
    book: Book
    now: datetime
    tte_seconds: float | None = None
    end_date: datetime | None = None
    liquidity: Decimal | None = None
    volume24h: Decimal | None = None
    day_change: Decimal | None = None
    spot: Decimal | None = None
    sigma: float | None = None
    z: float | None = None
    target_qty: Decimal = Decimal("0")
    blacklisted: bool = False
    blacklist_reason: str | None = None
    disputed: bool = False

    @property
    def symbol(self) -> str:
        return self.mc.symbol

    @property
    def best_bid(self) -> Decimal | None:
        return self.book.best_bid

    @property
    def best_ask(self) -> Decimal | None:
        return self.book.best_ask


@dataclass
class GateReport:
    passed: bool
    failed: list[str] = field(default_factory=list)
    gate: int | None = None          # first gate that failed (1..6), None when all pass
    reason: str | None = None        # first failure code

    @staticmethod
    def ok() -> "GateReport":
        return GateReport(True, [], None, None)

    @staticmethod
    def fail(gate: int, code: str) -> "GateReport":
        return GateReport(False, [code], gate, code)

    def and_(self, gate: int, code: str) -> "GateReport":
        self.failed.append(code)
        return self


def gamma_end_date(gamma: dict | None) -> datetime | None:
    for key in ("endDate", "endDateIso"):
        value = (gamma or {}).get(key)
        if isinstance(value, str) and value.strip():
            try:
                return parse_iso(value)
            except ValueError:
                continue
    return None


def gamma_is_disputed(gamma: dict | None) -> bool:
    g = gamma or {}
    if g.get("disputed"):
        return True
    status = str(g.get("resolutionStatus") or "").lower()
    if status in ("proposed", "disputed"):
        return True
    statuses = g.get("umaResolutionStatuses") or []
    if isinstance(statuses, str):
        statuses = [statuses]
    return any(str(s).lower() in ("proposed", "disputed") for s in statuses)


def target_quantity(equity: Decimal, price: Decimal, fraction: Decimal, qty_increment: Decimal,
                    min_qty: Decimal) -> Decimal:
    """Shares for a position whose total loss (cost) is ``fraction`` of equity."""
    if price <= 0 or qty_increment <= 0:
        return Decimal("0")
    qty = floor_step(equity * fraction / price, qty_increment)
    return qty if qty >= min_qty else Decimal("0")


def run_gates(c: Candidate, config: Config) -> GateReport:
    inst, gamma, topic, book = c.mc.instrument, c.mc.gamma, c.mc.topic, c.book
    now = to_utc(c.now)

    # G1 status -------------------------------------------------------------
    if str(inst.get("status") or "").lower() != "active" or inst.get("close_only"):
        return GateReport.fail(1, "G1_INSTRUMENT_STATUS")
    rs = str(inst.get("resolution_status") or "open").lower()
    if rs != "open":
        return GateReport.fail(1, "G1_RESOLUTION_STATUS")
    if c.disputed or gamma_is_disputed(gamma):
        return GateReport.fail(1, "G1_DISPUTED")
    if not inst.get("tradable", True):
        return GateReport.fail(1, "G1_NOT_TRADABLE")
    if not gamma or not gamma.get("active") or gamma.get("closed") or gamma.get("archived"):
        return GateReport.fail(1, "G1_GAMMA_STATUS")
    if not gamma.get("acceptingOrders", True) or gamma.get("enableOrderBook") is False:
        return GateReport.fail(1, "G1_NOT_ACCEPTING")
    end = gamma_end_date(gamma)
    if end is None:
        return GateReport.fail(1, "G1_NO_END_DATE")
    tte = (end - now).total_seconds()
    if tte <= 0:
        return GateReport.fail(1, "G1_EXPIRED")
    if tte > config.max_tte_hours * 3600:
        return GateReport.fail(1, "G1_TOO_FAR")

    # G2 liquidity ----------------------------------------------------------
    liquidity = dec(gamma.get("liquidityNum"), None)
    if liquidity is None:
        liquidity = dec(gamma.get("liquidity"), None)
    volume = dec(gamma.get("volume24hr"), None)
    if volume is None:
        volume = dec(gamma.get("volume24hrClob"), None)
    if liquidity is None or liquidity < config.min_liquidity:
        return GateReport.fail(2, "G2_LIQUIDITY")
    if volume is None or volume < config.min_volume24h:
        return GateReport.fail(2, "G2_VOLUME")

    # G3 book ---------------------------------------------------------------
    if not book.is_valid(now, config.book_max_age):
        return GateReport.fail(3, "G3_BOOK_INVALID")
    bid, ask, spread = book.best_bid, book.best_ask, book.spread
    if spread is None or spread > config.max_spread:
        return GateReport.fail(3, "G3_SPREAD")
    if bid >= config.high_prob_threshold and spread > config.max_spread_high_prob:
        return GateReport.fail(3, "G3_SPREAD_HIGH_PROB")
    if bid < config.band_low or bid > config.band_high:
        return GateReport.fail(3, "G3_OUT_OF_BAND")

    # G4 exit depth ---------------------------------------------------------
    if c.target_qty <= 0 or book.band_depth("bid", D("0.010")) < config.entry_depth_multiple * c.target_qty:
        return GateReport.fail(4, "G4_EXIT_DEPTH")

    # G5 exclusions ---------------------------------------------------------
    if c.blacklisted:
        return GateReport.fail(5, "G5_BLACKLISTED")
    if topic is not None and topic.kind == TOPIC_SPORTS_GAME:
        return GateReport.fail(5, "G5_SPORTS_LIVE")
    if topic is not None and topic.kind == TOPIC_SUBJECTIVE:
        return GateReport.fail(5, "G5_SUBJECTIVE")
    if tte < config.cliff_hours * 3600 and bid < config.cliff_bid:
        return GateReport.fail(5, "G5_EXPIRY_CLIFF")

    # G6 stability ----------------------------------------------------------
    change = dec(gamma.get("oneDayPriceChange"), None)
    if change is None or abs(change) > config.max_day_change:
        return GateReport.fail(6, "G6_DAY_CHANGE")
    if topic is not None and topic.kind == TOPIC_CRYPTO_PRICE:
        if c.z is None or topic.touch_up is None or c.spot is None:
            return GateReport.fail(6, "G6_CRYPTO_NO_SIGNAL")
        if tte < config.crypto_min_tte_seconds:
            return GateReport.fail(6, "G6_CRYPTO_TTE")
        pinned = high_prob_side(topic.touch_up, c.z, config.crypto_min_abs_z)
        if pinned is None:
            return GateReport.fail(6, "G6_CRYPTO_Z")
        if c.mc.outcome_side and pinned != c.mc.outcome_side:
            return GateReport.fail(6, "G6_CRYPTO_WRONG_SIDE")
    return GateReport.ok()


def enrich(c: Candidate) -> Candidate:
    """Fill the derived fields from Gamma and the clock (does not run gates)."""
    gamma = c.mc.gamma or {}
    c.end_date = gamma_end_date(gamma)
    c.tte_seconds = (c.end_date - to_utc(c.now)).total_seconds() if c.end_date else None
    c.liquidity = dec(gamma.get("liquidityNum"), None) or dec(gamma.get("liquidity"), None)
    c.volume24h = dec(gamma.get("volume24hr"), None)
    c.day_change = dec(gamma.get("oneDayPriceChange"), None)
    c.disputed = gamma_is_disputed(gamma) or str(
        (c.mc.instrument or {}).get("resolution_status") or "").lower() in ("proposed", "disputed")
    return c


def rank(candidates: Iterable[Candidate], config: Config) -> list[Candidate]:
    """Nearest expiry first (<= 4 days preferred), then tightest spread, then deepest book."""
    def key(c: Candidate):
        tte = c.tte_seconds if c.tte_seconds is not None else float("inf")
        preferred = 0 if tte <= config.prefer_tte_hours * 3600 else 1
        spread = c.book.spread if c.book.spread is not None else Decimal("1")
        liquidity = c.liquidity if c.liquidity is not None else Decimal("0")
        return (preferred, tte, spread, -liquidity, c.symbol)
    return sorted(candidates, key=key)
