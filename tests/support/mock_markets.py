"""Simulated Polymarket-style markets for the mock venue.

Each market has a latent probability path (a seeded mean-reverting walk that
converges towards its truth as expiry nears) and an L2 book generated around
it.  Books follow the real CLOB convention: ``bids`` ascending, ``asks``
*descending*.  Special kinds (stale, wide, thin, crash, dispute, ...) exist
so every gate and exit rule can be exercised deterministically.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from decimal import Decimal
from typing import Callable

from bot.clock import UTC, iso, to_utc
from bot.num import D, ceil_step, floor_step

STEP_SECONDS = 60.0  # one price step per simulated minute


@dataclass
class MarketSpec:
    symbol: str
    slug: str
    question: str
    end: datetime
    outcome_label: str = "No"
    outcome_side: str = "no"
    event_id: str | None = None
    token_id: str | None = None
    p0: float = 0.955
    truth: str = "win"                 # does this contract pay $1 at resolution?
    kind: str = "normal"               # normal|stale|wide|thin|lowliq|crash|dispute|sports|subjective|cliff|far|noquote|volatile
    half_spread: float = 0.0025
    tick: str = "0.001"
    bid_sizes: tuple = ("1500", "1200", "1000", "800", "600")
    ask_sizes: tuple = ("1400", "1100", "900", "700", "500")
    vol: float = 0.0012
    touch_prob: float = 0.03           # chance per step that a seller hits the best bid
    liquidity: float = 250000.0
    volume24hr: float = 90000.0
    day_change: float = 0.004
    stale_age: float = 600.0
    crash_at: datetime | None = None
    crash_to: float = 0.55
    dispute_at: datetime | None = None
    sports: bool = False
    extra: dict = field(default_factory=dict)


@dataclass
class MockMarket:
    spec: MarketSpec
    rng: random.Random
    p: float = 0.0
    mu0: float = 0.0
    start: datetime | None = None
    resolution_status: str = "open"
    resolved: bool = False
    crashed: bool = False
    last_step: datetime | None = None
    consumed: dict = field(default_factory=dict)   # price -> size eaten this step (asks)
    steps: int = 0

    def __post_init__(self):
        self.p = self.spec.p0
        self.mu0 = self.spec.p0

    # ------------------------------------------------------------ evolution
    def evolve(self, now: datetime) -> None:
        if self.resolved:
            return
        if self.last_step is None:
            self.last_step = now
            self.start = now
            return
        elapsed = (now - self.last_step).total_seconds()
        while elapsed >= STEP_SECONDS:
            elapsed -= STEP_SECONDS
            self.last_step = self.last_step + timedelta(seconds=STEP_SECONDS)
            self._step(self.last_step)

    def _step(self, at: datetime) -> None:
        s = self.spec
        self.steps += 1
        if s.crash_at is not None and at >= s.crash_at and not self.crashed:
            self.crashed = True
            self.p = s.crash_to
        if s.dispute_at is not None and at >= s.dispute_at and self.resolution_status == "open":
            self.resolution_status = "disputed"
        horizon = max((s.end - (self.start or at)).total_seconds(), 3600.0)
        progress = min(1.0, (at - (self.start or at)).total_seconds() / horizon)
        if self.crashed:
            target = s.crash_to
        elif s.truth == "win" or s.crash_at is not None:
            # winners converge to par; a market with a scheduled gap holds its level until the gap
            target = s.p0 + (0.996 - s.p0) * progress
        else:
            target = s.p0 - (s.p0 - 0.02) * min(1.0, progress * 1.4)
        vol = s.vol * (4.0 if self.crashed else 1.0) * (3.0 if s.kind == "volatile" else 1.0)
        self.p += 0.06 * (target - self.p) + vol * self.rng.gauss(0.0, 1.0)
        self.p = min(0.999, max(0.001, self.p))
        self.consumed = {}

    # ------------------------------------------------------------ book
    def book(self, now: datetime) -> dict:
        s = self.spec
        tick = D(s.tick)
        half = s.half_spread
        if s.kind == "wide":
            half = 0.009
        mid = self.p
        best_bid = floor_step(D(repr(mid - half)), tick)
        best_ask = ceil_step(D(repr(mid + half)), tick)
        if best_bid >= best_ask:
            best_bid = best_ask - tick
        bid_sizes, ask_sizes = list(s.bid_sizes), list(s.ask_sizes)
        if s.kind == "thin":
            bid_sizes, ask_sizes = ["10", "5", "5", "5", "5"], ["10", "5", "5", "5", "5"]
        if s.kind == "noquote":
            bid_sizes, ask_sizes = [], []
        if self.resolution_status in ("proposed", "disputed"):
            ask_sizes = []  # nobody may open; holders can still reduce into the bids
        bids = []
        for i, size in enumerate(bid_sizes):
            price = best_bid - i * tick
            if price <= 0:
                break
            remaining = D(size) - self.consumed.get(("bid", str(price)), D(0))
            bids.append({"price": str(price), "size": str(max(remaining, D(0)))})
        bids = [b for b in bids if D(b["size"]) > 0]
        asks = []
        for i, size in enumerate(ask_sizes):
            price = best_ask + i * tick
            if price >= 1:
                break
            remaining = D(size) - self.consumed.get(("ask", str(price)), D(0))
            asks.append({"price": str(price), "size": str(max(remaining, D(0)))})
        asks = [a for a in asks if D(a["size"]) > 0]
        age = s.stale_age if s.kind == "stale" else 1.0
        if s.kind == "normal" and s.extra.get("stale"):
            age = s.extra["stale"]
        return {
            "market": "0x" + self.spec.slug[:8],
            "asset_id": self.spec.token_id or f"tok-{self.spec.slug}",
            "timestamp": int((now - timedelta(seconds=age)).timestamp() * 1000),
            "hash": "h" + self.spec.slug[:6],
            "min_order_size": "5",
            "tick_size": s.tick,
            "neg_risk": False,
            "last_trade_price": str(best_bid),
            "bids": bids,               # ascending, as Polymarket does
            "asks": list(reversed(asks)),  # DESCENDING, as Polymarket does
        }

    # ------------------------------------------------------------ gamma
    def gamma(self) -> dict:
        s = self.spec
        yes_p = self.p if s.outcome_side == "yes" else 1 - self.p
        prices = [yes_p, 1 - yes_p] if s.outcome_side == "yes" else [1 - self.p, self.p]
        if self.resolved:
            won = s.truth == "win"
            prices = [1.0, 0.0] if ((s.outcome_side == "yes") == won) else [0.0, 1.0]
        tokens = [f"tok-{s.slug}-0", f"tok-{s.slug}-1"]
        if s.token_id:
            tokens[1 if s.outcome_side == "no" else 0] = s.token_id
        gamma = {
            "id": str(abs(hash(s.slug)) % 10_000_000),
            "slug": s.slug,
            "conditionId": "0x" + "cond-" + s.slug,
            "question": s.question,
            "endDate": iso(s.end),
            "active": not self.resolved,
            "closed": self.resolved,
            "archived": False,
            "acceptingOrders": not self.resolved,
            "enableOrderBook": True,
            "outcomes": json.dumps(["Yes", "No"]),
            "clobTokenIds": json.dumps(tokens),
            "outcomePrices": json.dumps([f"{x:.4f}" for x in prices]),
            "bestBid": round(self.p - s.half_spread, 4),
            "bestAsk": round(self.p + s.half_spread, 4),
            "spread": round(2 * s.half_spread, 4),
            "oneDayPriceChange": s.day_change,
            "liquidityNum": s.liquidity,
            "liquidity": f"{s.liquidity:.2f}",
            "volume24hr": s.volume24hr,
            "volume": s.volume24hr * 20,
            "negRisk": False,
            "resolutionStatus": "resolved" if self.resolved else self.resolution_status,
            "events": [{"id": "ev-" + (s.event_id or s.slug), "slug": s.slug.rsplit("-", 1)[0],
                        "title": s.question, "endDate": iso(s.end),
                        "series": {"slug": "nba"} if s.sports else None}],
        }
        if s.sports:
            gamma["sportsMarketType"] = json.dumps({"sportName": "Basketball"})
        return gamma


def default_scenario(start: datetime, *, n_good: int = 24, seed: int = 7) -> list[MarketSpec]:
    """A deterministic universe that exercises every gate, engine and exit."""
    specs: list[MarketSpec] = []

    for i in range(n_good):
        hours = 14 + i * 4.6
        specs.append(MarketSpec(
            symbol=f"WILL_Q{i:02d}_PASS_BY_DEC_31_NO.POLYMARKET", slug=f"will-q{i:02d}-pass-by-dec-31",
            question=f"Will Q{i:02d} pass by December 31?", end=start + timedelta(hours=hours),
            event_id=f"evt_q{i:02d}", token_id=f"tok-q{i:02d}",
            p0=0.935 + 0.03 * ((i * 7) % 9) / 8, half_spread=0.0012 + 0.0004 * (i % 3),
            liquidity=180000 + 9000 * i, volume24hr=60000 + 2500 * i, day_change=(-1) ** i * 0.006,
        ))

    # complement pairs: two mispriced (asks sum < 1), two fair
    for i in range(4):
        mispriced = i < 2
        p_yes = 0.93 if mispriced else 0.955
        no_discount = 0.025 if mispriced else 0.0
        end = start + timedelta(hours=70 + 9 * i)
        specs.append(MarketSpec(
            symbol=f"WILL_COMP{i}_BY_JAN_05_YES.POLYMARKET", slug=f"will-comp{i}-by-jan-05",
            question=f"Will COMP{i} be confirmed by January 5?", end=end, outcome_label="Yes",
            outcome_side="yes", event_id=f"evt_comp{i}", token_id=f"tok-comp{i}-y",
            p0=p_yes, half_spread=0.002 if mispriced else 0.004, truth="win",
            touch_prob=0.0, extra={"mispriced": mispriced},
        ))
        specs.append(MarketSpec(
            symbol=f"WILL_COMP{i}_BY_JAN_05_NO.POLYMARKET", slug=f"will-comp{i}-by-jan-05",
            question=f"Will COMP{i} be confirmed by January 5?", end=end, outcome_label="No",
            outcome_side="no", event_id=f"evt_comp{i}", token_id=f"tok-comp{i}-n",
            p0=(1 - p_yes) - no_discount, half_spread=0.002 if mispriced else 0.004,
            truth="lose", touch_prob=0.0,
        ))

    # crypto ladder (NO side of "reach K"): 52.5K fails |z|>=3.5 at spot 49,120 (sigma 0.5, 100h);
    # 60K and 62K are pinned, and 62K NO (more likely) is cheaper than 60K NO: swap bait.
    for strike, p, ask_gap in ((52500, 0.985, 0.003), (60000, 0.975, 0.003), (62000, 0.950, 0.002)):
        k = str(strike).replace("000", "K")
        specs.append(MarketSpec(
            symbol=f"WILL_BTC_REACH_{k}_IN_DEC_NO.POLYMARKET", slug=f"will-btc-reach-{strike}-in-dec",
            question=f"Will Bitcoin reach ${strike:,} in December?", end=start + timedelta(hours=100),
            event_id="evt_btc_dec", token_id=f"tok-btc-{strike}", p0=p, half_spread=ask_gap,
            liquidity=300000, volume24hr=150000, day_change=0.002,
        ))

    def excluded(kind, i, **kw):
        base = dict(symbol=f"WILL_{kind.upper()}{i}_X_NO.POLYMARKET", slug=f"will-{kind}{i}-x",
                    question=f"Will {kind}{i} happen by December 31?", end=start + timedelta(hours=60 + i),
                    event_id=f"evt_{kind}{i}", token_id=f"tok-{kind}{i}", kind=kind)
        base.update(kw)
        return MarketSpec(**base)

    specs.append(excluded("sports", 1, question="Lakers vs. Celtics: Lakers moneyline?", sports=True,
                          event_id="evt_nba_1", symbol="LAL_LAL_BOS_2026_NO.POLYMARKET"))
    specs.append(excluded("sports", 2, question="Will Manchester United win the 2026-27 EPL Championship?",
                          sports=True, event_id="evt_epl", symbol="MANCHESTER_UNITED_EPL_NO.POLYMARKET"))
    specs.append(excluded("subjective", 1, question="Will the Chair say 'recission' in the speech?"))
    specs.append(excluded("subjective", 2, question="Will the CEO tweet about the merger?"))
    specs.append(excluded("stale", 1, stale_age=600))
    specs.append(excluded("wide", 1))
    specs.append(excluded("thin", 1))
    specs.append(excluded("lowliq", 1, liquidity=20000, volume24hr=9000))
    specs.append(excluded("cliff", 1, end=start + timedelta(hours=2), p0=0.975))
    specs.append(excluded("far", 1, end=start + timedelta(days=20)))
    specs.append(excluded("noquote", 1))
    specs.append(excluded("volatile", 1, p0=0.95))
    specs.append(excluded("dispute", 1, dispute_at=start + timedelta(hours=40), end=start + timedelta(hours=90)))
    specs.append(MarketSpec(
        symbol="WILL_CRASH1_X_NO.POLYMARKET", slug="will-crash1-x", question="Will CRASH1 happen by December 29?",
        end=start + timedelta(hours=100), event_id="evt_crash1", token_id="tok-crash1", kind="crash",
        crash_at=start + timedelta(hours=30), crash_to=0.55, p0=0.962, truth="lose",
    ))
    return specs
