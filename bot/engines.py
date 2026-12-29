"""The three engines.

Engine A  near-expiry high-probability convergence, maker only: a GTC limit
          buy at the best bid (bid + tick when the spread is <= 0.003) across
          15-18 candidates; every order is cancelled after 90 minutes and
          repriced.  If the trailing 2h maker fill rate is under 20% the
          price moves up to min(bid + 2 ticks, ask - tick); if the 4h rate is
          still under 20% the engine is "degraded": it keeps posting maker
          orders but hands the qualification burden to Engine C and never
          falls back to a large taker order.
Engine B  same-market Yes/No complement and ladder-monotonicity mispricings,
          taken only when the edge is >= 0.50% after both taker fees and L2
          slippage.
Engine C  fill-quota micro orders ($25-50, ultra-high probability, deep
          book) after Day 3 18:00 UTC while /window.gates.window_fills < 12.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from decimal import Decimal

from bot.clock import TRADING, engine_c_active, parse_iso, phase_at
from bot.config import Config
from bot.fees import complement_net_space, maker_net_return, taker_fee
from bot.mapping import MappedContract
from bot.market_data import Book
from bot.num import D, ZERO, floor_step
from bot.risk import PositionView, RiskDecision, RiskManager, RiskSnapshot
from bot.selection import Candidate, gamma_end_date, gamma_is_disputed

log = logging.getLogger("bot.engines")

ONE = Decimal("1")


@dataclass
class CancelIntent:
    client_order_id: str
    order_id: str | None
    reason: str


@dataclass
class OrderIntent:
    symbol: str
    side: str
    limit_price: Decimal | None   # None => market order (protective escape without a book)
    qty: Decimal | None
    engine: str
    purpose: str
    reason: str
    order_type: str = "limit"
    time_in_force: str = "gtc"
    position_effect: str | None = None
    position_purpose: str = "open"  # purpose recorded on the local position row


@dataclass
class Plan:
    cancels: list[CancelIntent] = field(default_factory=list)
    orders: list[OrderIntent] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    mode: str = "maker"

    def extend(self, other: "Plan") -> None:
        self.cancels.extend(other.cancels)
        self.orders.extend(other.orders)
        self.notes.extend(other.notes)


@dataclass
class EngineContext:
    now: datetime
    equity: Decimal
    candidates: list[Candidate]
    books: dict[str, Book]
    contracts: dict[str, MappedContract]
    open_orders: list[dict]
    positions: dict[str, PositionView]
    snapshot: RiskSnapshot
    decision: RiskDecision
    window_fills: int
    local_fills: int
    blacklist: set[str]
    b_trades_today: int = 0
    recent_orders: list[dict] = field(default_factory=list)  # last ~6h of ledger rows
    extras: dict = field(default_factory=dict)


# ---------------------------------------------------------------- helpers
def tick_for(book: Book, mc: MappedContract | None) -> Decimal:
    """Price step the venue will accept: the larger of the venue's and the book's."""
    step = book.tick_size or D("0.001")
    if mc is not None:
        try:
            raw = (mc.instrument or {}).get("price_increment")
            if raw:
                step = max(step, D(str(raw)))
        except (ArithmeticError, ValueError):
            pass
    return step if step > 0 else D("0.001")


def qty_increment(mc: MappedContract | None) -> Decimal:
    try:
        step = D(str((mc.instrument or {}).get("qty_increment") or "0.01")) if mc else D("0.01")
        return step if step > 0 else D("0.01")
    except (ArithmeticError, ValueError):
        return D("0.01")


def min_qty(mc: MappedContract | None, book: Book | None) -> Decimal:
    mq = ZERO
    try:
        mq = D(str((mc.instrument or {}).get("min_qty") or "0")) if mc else ZERO
    except (ArithmeticError, ValueError):
        mq = ZERO
    if book is not None and book.min_order_size:
        mq = max(mq, book.min_order_size)
    return mq


def _status_ok(mc: MappedContract) -> bool:
    inst = mc.instrument or {}
    return (str(inst.get("status") or "").lower() == "active"
            and str(inst.get("resolution_status") or "open").lower() == "open"
            and not gamma_is_disputed(mc.gamma))


def tte_of(mc: MappedContract, now: datetime) -> float | None:
    end = gamma_end_date(mc.gamma)
    return None if end is None else (end - now).total_seconds()


def open_buy_exposures(ctx: EngineContext, planned: list[OrderIntent] | None = None) -> list[dict]:
    """Open regular buy orders (plus this cycle's planned buys) as risk rows.

    Unfilled buys reserve exposure and day-new capacity exactly like filled
    positions; event/cluster keys come from the contract map when known.
    Engine C micro buys are excluded, matching micro positions in risk.
    """
    rows: list[dict] = []
    for o in ctx.open_orders:
        if o.get("side") != "buy" or o.get("engine") == "C":
            continue
        mc = ctx.contracts.get(o.get("symbol") or "")
        rows.append({**o, "event_key": mc.event_key if mc else o.get("event_key", ""),
                     "cluster_key": mc.cluster_key if mc else o.get("cluster_key", "")})
    for intent in planned or []:
        if intent.side != "buy" or intent.engine == "C" or intent.qty is None or intent.limit_price is None:
            continue
        mc = ctx.contracts.get(intent.symbol)
        rows.append({"symbol": intent.symbol, "side": "buy", "qty": intent.qty,
                     "limit_price": intent.limit_price, "filled_qty": "0",
                     "event_key": mc.event_key if mc else "", "cluster_key": mc.cluster_key if mc else ""})
    return rows


# ================================================================ Engine A
class EngineA:
    name = "A"

    def __init__(self, config: Config, risk: RiskManager | None = None):
        self.config = config
        self.risk = risk or RiskManager(config)

    def fill_stats(self, orders: list[dict], now: datetime, window_seconds: float) -> tuple[int, int]:
        """(resting, filled) Engine-A opening buys that rested at any time in the trailing window."""
        cutoff = now - timedelta(seconds=window_seconds)
        resting = filled = 0
        for o in orders:
            if o.get("engine") != "A" or o.get("purpose") != "open" or o.get("side") != "buy":
                continue
            try:
                created = parse_iso(o["created_at"])
            except (KeyError, TypeError, ValueError):
                continue
            if created > now:
                continue
            closed_raw = o.get("closed_at")
            if closed_raw:
                try:
                    if parse_iso(closed_raw) < cutoff:
                        continue  # gone before the window began
                except (TypeError, ValueError):
                    pass
            resting += 1
            if D(o.get("filled_qty") or "0") > 0:
                filled += 1
        return resting, filled

    @staticmethod
    def _experience_seconds(orders: list[dict], now: datetime) -> float:
        """How long Engine A has been working the book: age of its oldest opening buy."""
        oldest = None
        for o in orders:
            if o.get("engine") != "A" or o.get("purpose") != "open" or o.get("side") != "buy":
                continue
            try:
                created = parse_iso(o["created_at"])
            except (KeyError, TypeError, ValueError):
                continue
            if oldest is None or created < oldest:
                oldest = created
        return 0.0 if oldest is None else max(0.0, (now - oldest).total_seconds())

    def mode(self, orders: list[dict], now: datetime) -> str:
        """maker -> aggressive (2h fill rate < 20%) -> degraded (still < 20% after 4h of trying)."""
        cfg = self.config
        resting2, filled2 = self.fill_stats(orders, now, cfg.fill_rate_window_short)
        low2 = resting2 >= cfg.fill_rate_min_samples and filled2 / resting2 < cfg.fill_rate_min
        if not low2:
            return "maker"
        resting4, filled4 = self.fill_stats(orders, now, cfg.fill_rate_window_long)
        low4 = resting4 >= cfg.fill_rate_min_samples and filled4 / resting4 < cfg.fill_rate_min
        if low4 and self._experience_seconds(orders, now) >= cfg.fill_rate_window_long:
            return "degraded"
        return "aggressive"

    def price_for(self, book: Book, mc: MappedContract | None, mode: str) -> Decimal | None:
        """Maker price inside the band that never crosses; None when none exists."""
        bid, ask, spread = book.best_bid, book.best_ask, book.spread
        if bid is None or ask is None or spread is None:
            return None
        tick = tick_for(book, mc)
        bid = floor_step(bid, tick)
        if mode in ("aggressive", "degraded"):
            price = max(min(bid + self.config.aggressive_ticks * tick, ask - tick), bid)
        elif spread <= self.config.tight_spread and bid + tick < ask:
            price = bid + tick
        elif spread <= self.config.tight_spread:
            price = bid  # 1-tick spread: bid + tick would cross, rest at the bid instead
        else:
            price = bid
        price = floor_step(price, tick)
        if price < self.config.band_low or price > self.config.band_high or price >= ask:
            return None
        if maker_net_return(price) < self.config.maker_min_net_return:
            return None
        return price

    def plan(self, ctx: EngineContext) -> Plan:
        cfg = self.config
        plan = Plan()
        plan.mode = self.mode(ctx.recent_orders or ctx.open_orders, ctx.now)
        if plan.mode != "maker":
            plan.notes.append(f"engine_a_mode={plan.mode}")
        if not ctx.decision.new_entries_allowed:
            # Breaker level >= 2 / tier-3 / profit lock / permanent stop:
            # reduce-only means resting opening buys must not fill into adds.
            for o in ctx.open_orders:
                if o.get("side") == "buy" and o.get("engine") != "C":
                    plan.cancels.append(CancelIntent(o["client_order_id"], o.get("order_id"),
                                                     "breaker_cancel_open_buys"))
            if plan.cancels:
                plan.notes.append(f"breaker_cancelled={len(plan.cancels)}")
            return plan

        open_by_symbol = {o["symbol"]: o for o in ctx.open_orders if o.get("side") == "buy"}
        covered = set(open_by_symbol) | set(ctx.positions) | set(ctx.extras.get("reserved") or ())
        min_cov = min(cfg.min_candidates, len(ctx.candidates))
        if len(covered) < min_cov:
            plan.notes.append(f"engine_a_coverage={len(covered)}<{min_cov}")

        for cand in ctx.candidates:
            if len(covered) >= cfg.max_candidates:
                break
            symbol = cand.symbol
            book, mc = ctx.books.get(symbol), ctx.contracts.get(symbol)
            if book is None or mc is None or symbol in ctx.blacklist:
                continue
            price = self.price_for(book, mc, plan.mode)
            existing = open_by_symbol.get(symbol)
            if existing is not None:
                age = (ctx.now - parse_iso(existing["created_at"])).total_seconds()
                current = D(existing.get("limit_price") or "0")
                if age >= cfg.order_timeout:
                    plan.cancels.append(CancelIntent(existing["client_order_id"], existing.get("order_id"),
                                                    "a_timeout_90m"))
                elif (price is not None
                      and price - current >= 2 * tick_for(book, mc)
                      and age >= cfg.repost_min_interval):
                    plan.cancels.append(CancelIntent(existing["client_order_id"], existing.get("order_id"),
                                                    "a_outbid_reprice"))
                continue
            if symbol in covered or price is None:
                continue
            allowed, binding = self.risk.max_notional(
                ctx.snapshot, ctx.positions.values(), symbol=symbol, event_key=mc.event_key,
                cluster_key=mc.cluster_key, size_multiplier=ctx.decision.size_multiplier,
                open_orders=open_buy_exposures(ctx, plan.orders), now=ctx.now)
            if allowed <= 0:
                plan.notes.append(f"{symbol}: capped by {binding}")
                continue
            qty = floor_step(allowed / price, qty_increment(mc))
            if qty < min_qty(mc, book) or qty * price < cfg.engine_a_min_usd:
                plan.notes.append(f"{symbol}: too small ({qty} @ {price})")
                continue
            plan.orders.append(OrderIntent(symbol, "buy", price, qty, "A", "open",
                                           f"a_maker_{plan.mode}", position_effect="open"))
            covered.add(symbol)
        return plan


# ================================================================ Engine B
class EngineB:
    name = "B"

    def __init__(self, config: Config, risk: RiskManager | None = None):
        self.config = config
        self.risk = risk or RiskManager(config)

    def _tradable(self, ctx: EngineContext, symbol: str) -> bool:
        mc, book = ctx.contracts.get(symbol), ctx.books.get(symbol)
        return (mc is not None and book is not None and symbol not in ctx.blacklist
                and _status_ok(mc) and book.is_valid(ctx.now, self.config.book_max_age))

    def plan(self, ctx: EngineContext) -> Plan:
        plan = Plan(mode="arb")
        if not ctx.decision.new_entries_allowed or ctx.b_trades_today >= self.config.engine_b_max_trades_per_day:
            return plan
        plan.extend(self._complements(ctx))
        if not plan.orders:
            plan.extend(self._ladder_swaps(ctx))
        return plan

    def _complements(self, ctx: EngineContext) -> Plan:
        """Yes + No of one market bought together for less than $1 after fees and slippage."""
        plan = Plan()
        by_slug: dict[str, dict[str, str]] = {}
        for symbol, mc in ctx.contracts.items():
            if mc.mapped and mc.slug and mc.outcome_side in ("yes", "no"):
                by_slug.setdefault(mc.slug, {})[mc.outcome_side] = symbol
        busy = set(ctx.positions) | {o["symbol"] for o in ctx.open_orders}
        for slug in sorted(by_slug):
            sides = by_slug[slug]
            if set(sides) != {"yes", "no"}:
                continue
            yes, no = sides["yes"], sides["no"]
            if yes in busy or no in busy or not self._tradable(ctx, yes) or not self._tradable(ctx, no):
                continue
            book_y, book_n = ctx.books[yes], ctx.books[no]
            if book_y.best_ask is None or book_n.best_ask is None:
                continue
            allowed, _ = self.risk.max_notional(
                ctx.snapshot, ctx.positions.values(), symbol=yes, event_key=ctx.contracts[yes].event_key,
                cluster_key=ctx.contracts[yes].cluster_key,
                size_multiplier=ctx.decision.size_multiplier,
                open_orders=open_buy_exposures(ctx), now=ctx.now)
            allowed = min(allowed, ctx.snapshot.equity * self.config.engine_b_max_notional_frac)
            if allowed <= 0:
                continue
            step = max(qty_increment(ctx.contracts[yes]), qty_increment(ctx.contracts[no]))
            qty = floor_step(allowed / max(book_y.best_ask, book_n.best_ask), step)
            if qty <= 0:
                continue
            walk_y, walk_n = book_y.depth_walk("buy", qty), book_n.depth_walk("buy", qty)
            if not (walk_y.complete and walk_n.complete):
                continue
            net = (ONE - walk_y.vwap - walk_n.vwap
                   - taker_fee(ONE, walk_y.vwap) - taker_fee(ONE, walk_n.vwap))
            if net < self.config.engine_b_min_net_space:
                continue
            limit_y, limit_n = book_y.price_for_fill("buy", qty), book_n.price_for_fill("buy", qty)
            reason = f"b_complement net={net:.4f} gross={complement_net_space(book_y.best_ask, book_n.best_ask):.4f}"
            plan.orders.append(OrderIntent(yes, "buy", limit_y, qty, "B", "open", reason, position_effect="open"))
            plan.orders.append(OrderIntent(no, "buy", limit_n, qty, "B", "open", reason, position_effect="open"))
            plan.notes.append(f"complement {slug}: net {net}")
            return plan
        return plan

    def _ladder_swaps(self, ctx: EngineContext) -> Plan:
        """Hold the less likely NO of a strike ladder while a more likely NO is cheaper: swap."""
        plan = Plan()
        groups: dict[str, list[str]] = {}
        for symbol, mc in ctx.contracts.items():
            topic = mc.topic
            if (mc.mapped and topic is not None and topic.ladder_key and topic.touch_up is not None
                    and mc.outcome_side == "no" and topic.strike is not None and self._tradable(ctx, symbol)):
                groups.setdefault(topic.ladder_key, []).append(symbol)
        for key in sorted(groups):
            members = sorted(groups[key], key=lambda s: (ctx.contracts[s].topic.strike, s))
            if len(members) < 2:
                continue
            touch_up = ctx.contracts[members[0]].topic.touch_up
            # Up-touch: the NO of the highest strike is the most likely.  Down-touch: the lowest.
            dominant = members[-1] if touch_up else members[0]
            for held in members:
                if held == dominant or held not in ctx.positions:
                    continue
                bid_held, ask_dom = ctx.books[held].best_bid, ctx.books[dominant].best_ask
                if bid_held is None or ask_dom is None or dominant in ctx.positions:
                    continue
                net = bid_held - ask_dom - taker_fee(ONE, bid_held) - taker_fee(ONE, ask_dom)
                if net < self.config.engine_b_min_net_space:
                    continue
                qty = ctx.positions[held].qty
                plan.orders.append(OrderIntent(held, "sell", bid_held, qty, "B", "close", "b_ladder_swap",
                                               position_effect="close", position_purpose="close"))
                plan.orders.append(OrderIntent(dominant, "buy", ask_dom, qty, "B", "open", "b_ladder_swap",
                                               position_effect="open"))
                plan.notes.append(f"ladder swap {held} -> {dominant}: net {net}")
                return plan
        return plan


# ================================================================ Engine C
class EngineC:
    name = "C"

    def __init__(self, config: Config):
        self.config = config

    def plan(self, ctx: EngineContext) -> Plan:
        plan = Plan(mode="micro")
        if not engine_c_active(ctx.now):
            return plan
        if max(ctx.window_fills, ctx.local_fills) >= self.config.engine_c_target_fills:
            return plan
        held = [p for p in ctx.positions.values() if p.purpose == "micro"]
        if held:
            # Close the micro position now: the sell is the second fill of the round trip.
            for p in held:
                book = ctx.books.get(p.symbol)
                limit = book.price_for_fill("sell", p.qty) if book else None
                if limit is None and book is not None and book.best_bid is not None:
                    limit = book.best_bid
                plan.orders.append(OrderIntent(p.symbol, "sell", limit, p.qty, "C", "close",
                                               "c_fill_quota_close", position_effect="close",
                                               position_purpose="close"))
            return plan
        if phase_at(ctx.now) != TRADING:
            return plan  # NO_NEW_ENTRY / FLATTEN: no new micro buys (closes above still run)
        if any(o.get("engine") == "C" for o in ctx.open_orders):
            return plan
        choice = self._pick(ctx)
        if choice is None:
            return plan
        symbol, book, mc, qty = choice
        limit = book.price_for_fill("buy", qty)
        if limit is None:
            return plan
        notional = qty * limit
        if not (self.config.engine_c_min_usd <= notional <= self.config.engine_c_max_usd):
            return plan
        plan.orders.append(OrderIntent(symbol, "buy", limit, qty, "C", "open", "c_fill_quota_buy",
                                       position_effect="open", position_purpose="micro"))
        return plan

    def _pick(self, ctx: EngineContext):
        cfg = self.config
        best = None
        for symbol, book in ctx.books.items():
            mc = ctx.contracts.get(symbol)
            if (mc is None or symbol in ctx.blacklist or symbol in ctx.positions
                    or not _status_ok(mc) or not book.is_valid(ctx.now, cfg.book_max_age)):
                continue
            bid, ask = book.best_bid, book.best_ask
            if (bid is None or ask is None or bid < cfg.engine_c_min_bid
                    or ask > cfg.r4_keep_bid or book.spread > cfg.max_spread_high_prob):
                continue
            tte = tte_of(mc, ctx.now)
            if tte is None or tte < cfg.cliff_hours * 3600:
                continue
            qty = floor_step(cfg.engine_c_max_usd / ask, qty_increment(mc))
            if qty < min_qty(mc, book) or book.top_depth("bid", 3) < 20 * qty:
                continue
            score = (book.top_depth("bid", 3), -tte, symbol)
            if best is None or score > best[0]:
                best = (score, symbol, book, mc, qty)
        return None if best is None else best[1:]
