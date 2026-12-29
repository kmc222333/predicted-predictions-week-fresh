"""The live loop: ``python3.13 -m bot.runner`` (or ``python3.13 bot/runner.py``).

One cycle, every ``poll_interval`` seconds:

1. account, positions, open orders and new fills from the venue (the ledger
   is reconciled against them, never trusted blindly);
2. every 15 minutes: instruments + market pages + Gamma metadata; the
   four-level map is rebuilt;
3. order books for positions, open orders and the nearest-expiry candidates,
   fetched concurrently; crypto spot for price-level contracts;
4. the circuit breaker on the fill-time baseline, the profit lock and the
   permanent stop;
5. exits: R2 protective, R3 lock, profit-lock close, R4 flatten;
6. Engine A / B / C plans, then cancels, exits and new orders.

``--dry-run`` blocks every write to the venue and records intents instead.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from decimal import Decimal
from pathlib import Path

if __package__ in (None, ""):  # allow ``python3.13 bot/runner.py``
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bot import exits as ex
from bot.api_client import (OUTCOME_ACCEPTED, OUTCOME_CONFLICT, OUTCOME_PENDING, OUTCOME_REJECTED, ApiClient,
                            OrderOutcome)
from bot.clock import (FLATTEN, FLATTEN_RETRY, HALTED, PRE_WINDOW, TRADING, Clock, SystemClock, iso, phase_at,
                       seconds_until, utc_day)
from bot.config import Config, WINDOW_END, WINDOW_START
from bot.crypto_signal import CryptoSignalClient, log_distance_z
from bot.engines import (CancelIntent, EngineA, EngineB, EngineC, EngineContext, OrderIntent, Plan, min_qty,
                        qty_increment, tick_for)
from bot.http import ReadOnlyTransport, Transport, UrllibTransport
from bot.mapping import TOPIC_CRYPTO_PRICE, MappedContract, level1, level2, level3
from bot.market_data import Book, MarketDataClient
from bot.num import D, ZERO, ceil_step, fmt
from bot.risk import BREAKER_REDUCE_ONLY, PositionView, RiskManager, RiskSnapshot
from bot.selection import Candidate, enrich, gamma_end_date, rank, run_gates, target_quantity
from bot.state_store import (KV_FILLS_CURSOR, KV_PEAK_EQUITY, KV_PERMANENT_STOP, KV_REALIZED_CUM, KV_TIER3_COUNT,
                             StateStore)

log = logging.getLogger("bot.runner")

BOOK_UNIVERSE = 60
COOLDOWN_SECONDS = {"volume_cap": 600, "size_cap": 1800, "price_increment": 300, "session_closed": 900,
                    "open_order_limit": 120, "cash_only": 600}


@dataclass
class CycleResult:
    phase: str
    equity: Decimal
    breaker: int
    positions: int
    open_orders: int
    window_fills: int
    placed: int = 0
    cancelled: int = 0
    exits: int = 0
    notes: list[str] = field(default_factory=list)
    halted: bool = False


class Runner:
    def __init__(self, config: Config, *, clock: Clock | None = None, transport: Transport | None = None,
                 store: StateStore | None = None, dry_run: bool = False):
        self.config = config
        self.clock = clock or SystemClock()
        self.store = store or StateStore(config.state_dir).open()
        base_transport = transport or UrllibTransport()
        self.transport = ReadOnlyTransport(base_transport) if dry_run else base_transport
        self.dry_run = dry_run
        self.api = ApiClient(config, self.transport, self.clock, self.store)
        self.md = MarketDataClient(config, self.transport, self.clock)
        self.crypto = CryptoSignalClient(config, self.transport, self.clock)
        self.risk = RiskManager(config)
        self.engine_a = EngineA(config, self.risk)
        self.engine_b = EngineB(config, self.risk)
        self.engine_c = EngineC(config)
        self.handle = config.handle
        self.contracts: dict[str, MappedContract] = {}
        self.books: dict[str, Book] = {}
        self.window: dict | None = None
        self.stats: Counter = Counter()
        self.gate_stats: Counter = Counter()
        self.last_decision = None
        self.current_day: str | None = None
        self.venue_qty: dict[str, str] = {}
        self._instruments_at = None
        self._gamma_at = None
        self._window_at = None
        self._halt_cancels_done = False
        self._last_cycle: CycleResult | None = None
        self.spot: dict[str, Decimal] = {}

    def close(self) -> None:
        self.md.close()
        if self.store.is_open:
            self.store.close()

    # ------------------------------------------------------------ startup
    def startup(self) -> None:
        if not self.config.has_credentials:
            raise SystemExit("refusing to start: CT_API_KEY and RACE_COMMIT8 (8 hex) are required")
        summary = self.api.reconcile_on_startup()
        log.info("reconcile: %s", summary)
        if not self.handle:
            me = self.api.get_me()
            self.handle = (me.get("agent") or {}).get("handle")
            if not self.handle:
                raise SystemExit("could not resolve the agent handle from /v1/me; set PREDICTED_HANDLE")
        account = self.api.get_account()
        self._roll_day(self.clock.now(), D(account["equity"]), account)
        self._sync_orders()
        self._ingest_fills()
        self._reconcile_positions(self.api.get_positions())
        log.info("started: handle=%s equity=%s phase=%s", self.handle, account.get("equity"),
                 phase_at(self.clock.now()))

    # ------------------------------------------------------------ main loop
    def run(self, max_cycles: int | None = None) -> CycleResult | None:
        cycles = 0
        while True:
            result = self.tick()
            cycles += 1
            if result.phase == HALTED or result.halted:
                return result
            if max_cycles is not None and cycles >= max_cycles:
                return result
            now = self.clock.now()
            if now < WINDOW_START:
                self.clock.sleep(min(seconds_until(WINDOW_START, now), self.config.poll_interval))
            else:
                self.clock.sleep(self.config.poll_interval)

    def tick(self) -> CycleResult:
        """One cycle.  Never raises: a failed cycle is logged and the next one retries."""
        try:
            return self._tick()
        except Exception as exc:  # venue/network trouble must not kill the week
            self.stats["cycle_errors"] += 1
            log.warning("cycle failed: %s: %s", exc.__class__.__name__, exc)
            return CycleResult(phase_at(self.clock.now()), ZERO, 0, 0, 0, self._fills_count(),
                               notes=[f"error: {exc.__class__.__name__}"])

    def _tick(self) -> CycleResult:
        now = self.clock.now()
        phase = phase_at(now)
        self.store.blacklist_purge(iso(now))
        if phase == PRE_WINDOW:
            return CycleResult(phase, ZERO, 0, 0, 0, self._fills_count(),
                               notes=[f"window opens in {seconds_until(WINDOW_START, now):.0f}s"])
        if phase == HALTED:
            if not self._halt_cancels_done:
                self._cancel_all("r4_halt")
                self._halt_cancels_done = True
            self._log_cycle(now, phase, None, 0, 0, "halted")
            return CycleResult(phase, ZERO, 0, 0, 0, self._fills_count(), halted=True)

        account = self.api.get_account()
        equity = D(account["equity"])
        self._roll_day(now, equity, account)
        venue_positions = self.api.get_positions()
        self.venue_qty = {p["symbol"]: str(p["qty"]) for p in venue_positions}
        self._sync_orders()
        self._ingest_fills()
        self._reconcile_positions(venue_positions)

        self._refresh_universe(now)
        self._refresh_books(now, venue_positions)
        # Book batches take seconds; validate ages against the current time,
        # not the tick start, or late books look future-dated and get dropped.
        now = max(now, self.clock.now())
        phase = phase_at(now)
        self._refresh_crypto(now)
        self._refresh_window(now, equity)

        snapshot = self._snapshot(now, equity)
        views = self._position_views(venue_positions, now)
        decision = self.risk.evaluate(snapshot, views.values(), self.config)
        self.last_decision = decision
        self._apply_decision(now, decision, equity)
        if decision.reasons:
            self.stats["risk_events"] += 1
            log.warning("risk: %s baseline=%s equity_pct=%s dd=%s", decision.reasons, decision.baseline_change,
                        decision.equity_pct, decision.total_drawdown)

        self._last_views = list(views.values())
        candidates = self._candidates(now, equity, decision)
        ctx = EngineContext(
            now=now, equity=equity, candidates=candidates, books=self.books, contracts=self.contracts,
            open_orders=self.store.open_orders(), positions=views, snapshot=snapshot, decision=decision,
            window_fills=self._window_fills(), local_fills=self._fills_count(), blacklist=self._blacklist(now),
            b_trades_today=self._b_trades_today(now), recent_orders=self.store.orders(),
        )

        plan = Plan()
        plan.mode = self.engine_a.mode(ctx.recent_orders, now)
        if phase == TRADING:
            # Riskless Engine B legs claim their symbols first; Engine A stays off them this cycle.
            arb = self.engine_b.plan(ctx)
            plan.extend(arb)
            ctx.extras["reserved"] = {o.symbol for o in arb.orders}
            plan.extend(self.engine_a.plan(ctx))
        plan.extend(self.engine_c.plan(ctx))
        exit_intents = self._exit_intents(now, phase, decision, views, ctx)
        if phase != TRADING:
            # NO_NEW_ENTRY / FLATTEN: opening intents (incl. Engine C micro
            # buys) are forbidden; only closes and cancels may proceed.
            plan.orders = [o for o in plan.orders if o.side == "sell"]
        if phase in (FLATTEN, FLATTEN_RETRY):
            plan.cancels = [CancelIntent(o["client_order_id"], o.get("order_id"), "r4_flatten") for o in ctx.open_orders]

        result = CycleResult(phase, equity, decision.level, len(views), len(ctx.open_orders), self._fills_count(),
                             notes=plan.notes)
        self._execute(plan, exit_intents, result)
        self._log_cycle(now, phase, equity, decision.level, len(views),
                        f"orders={result.placed} exits={result.exits} mode={plan.mode}")
        self._last_cycle = result
        return result

    # ------------------------------------------------------------ venue sync
    def _sync_orders(self) -> None:
        open_rows = self.store.open_orders()
        if not open_rows:
            return
        try:
            live = {o["client_order_id"]: o for o in self.api.list_orders(status="open")}
        except Exception as exc:
            log.warning("order sync failed: %s", exc)
            return
        for row in open_rows:
            coid = row["client_order_id"]
            if coid in live:
                self.api.apply_venue_order(live[coid])
            else:
                # It left the open set: filled, cancelled, expired or rejected. Ask for it.
                try:
                    found = self.api.list_orders(status="all", client_order_id=coid)
                except Exception as exc:
                    log.warning("order lookup %s failed: %s", coid, exc)
                    continue
                if found:
                    self.api.apply_venue_order(found[0])
                else:
                    self.store.update_order(coid, status="abandoned", reason="unknown_not_found",
                                            closed_at=iso(self.clock.now()))

    def _ingest_fills(self) -> None:
        cursor = int(self.store.kv_get(KV_FILLS_CURSOR, "0") or 0)
        try:
            fills, new_cursor = self.api.list_fills(after=cursor)
        except Exception as exc:
            log.warning("fills poll failed: %s", exc)
            return
        for fill in fills:
            self._on_fill(fill)
        if new_cursor != cursor:
            self.store.kv_set(KV_FILLS_CURSOR, str(new_cursor))

    def _on_fill(self, fill: dict) -> None:
        symbol, side = fill["symbol"], fill["side"]
        qty, price, fees = D(fill["qty"]), D(fill["price"]), D(fill.get("fees") or "0")
        coid = fill.get("client_order_id") or self._coid_for(fill.get("order_id"))
        book = self.books.get(symbol)
        bid_at_fill = book.best_bid if book is not None else None
        fresh = self.store.record_fill(
            fill_id=str(fill["id"]), order_id=str(fill.get("order_id") or ""), client_order_id=coid or "",
            symbol=symbol, side=side, qty=qty, price=price, fees=fees, liquidity=fill.get("liquidity"),
            rule=fill.get("rule"), filled_at=str(fill.get("filled_at") or iso(self.clock.now())),
            seq=fill.get("seq"), bid_at_fill=bid_at_fill,
        )
        if not fresh:
            return
        self.stats[f"fill_{fill.get('liquidity')}"] += 1
        if fill.get("filled_at", "") >= iso(WINDOW_START) and fill.get("asset_class") == "prediction":
            self.stats["fills_in_window"] += 1
        row = self.store.order(coid) if coid else None
        engine = (row or {}).get("engine", "?")
        self.stats[f"fill_engine_{engine}"] += 1
        pos = self.store.position(symbol)
        day = self.current_day or utc_day(self.clock.now())
        if side == "buy":
            base = min(price, bid_at_fill) if bid_at_fill is not None else price
            if pos is None:
                purpose = "micro" if engine == "C" else "open"
                mc = self.contracts.get(symbol)
                self.store.upsert_position(
                    symbol=symbol, qty=fmt(qty), avg_cost=fmt(price), baseline_cost=fmt(qty * base),
                    max_mark=fmt(bid_at_fill or price), engine=engine, purpose=purpose,
                    event_id=(mc.event_key if mc else ""), cluster_key=(mc.cluster_key if mc else ""),
                    opened_at=iso(self.clock.now()), updated_at=iso(self.clock.now()),
                )
            else:
                new_qty = D(pos["qty"]) + qty
                avg = (D(pos["qty"]) * D(pos["avg_cost"]) + qty * price) / new_qty
                self.store.update_position(
                    symbol, qty=fmt(new_qty), avg_cost=fmt(avg),
                    baseline_cost=fmt(D(pos["baseline_cost"]) + qty * base),
                    max_mark=fmt(max(D(pos["max_mark"] or "0"), bid_at_fill or price)), updated_at=iso(self.clock.now()),
                )
            if engine != "exit":
                self.store.daily_update(day, new_exposure=fmt(self._daily(day, "new_exposure") + qty * price))
        else:
            if pos is not None:
                remaining = D(pos["qty"]) - qty
                baseline_price = D(pos["baseline_cost"]) / D(pos["qty"]) if D(pos["qty"]) > 0 else D(pos["avg_cost"])
                pnl = qty * (price - D(pos["avg_cost"])) - fees
                self.store.kv_set(KV_REALIZED_CUM, fmt(self._kv_decimal(KV_REALIZED_CUM) + pnl))
                if remaining <= 0:
                    self.store.delete_position(symbol)
                else:
                    self.store.update_position(
                        symbol, qty=fmt(remaining), baseline_cost=fmt(D(pos["baseline_cost"]) - qty * baseline_price),
                        updated_at=iso(self.clock.now()),
                    )

    def _coid_for(self, order_id: str | None) -> str | None:
        if not order_id:
            return None
        for row in self.store.orders():
            if row.get("order_id") == order_id:
                return row["client_order_id"]
        return None

    def _reconcile_positions(self, venue_positions: list[dict]) -> None:
        venue = {p["symbol"]: p for p in venue_positions}
        for symbol, p in venue.items():
            if self.store.position(symbol) is None:
                qty, avg = D(p["qty"]), D(p["avg_cost"])
                mark = D(p["mark_price"]) if p.get("mark_price") else avg
                mc = self.contracts.get(symbol)
                self.store.upsert_position(
                    symbol=symbol, qty=fmt(qty), avg_cost=fmt(avg), baseline_cost=fmt(qty * min(avg, mark)),
                    max_mark=fmt(mark), engine="carried", purpose="open", event_id=(mc.event_key if mc else (p.get("event_id") or "")),
                    cluster_key=(mc.cluster_key if mc else f"event:{p.get('event_id') or symbol}"), opened_at=str(p.get("opened_at") or iso(self.clock.now())),
                    updated_at=iso(self.clock.now()),
                )
        # A local position the venue no longer holds, with no closing fill, was resolved.
        for local in self.store.positions():
            symbol = local["symbol"]
            if symbol in venue:
                continue
            sell_fills = [f for f in self.store.fills(symbol=symbol) if f["side"] == "sell"]
            qty = D(local["qty"])
            if sell_fills and sum(D(f["qty"]) for f in sell_fills) >= qty:
                continue
            mc = self.contracts.get(symbol)
            payout = ZERO
            if mc is not None and mc.gamma:
                try:
                    prices = json.loads(mc.gamma.get("outcomePrices") or "[]")
                    payout = qty if D(str(prices[mc.token_index])) >= D("0.5") else ZERO
                except (ValueError, IndexError, ArithmeticError, TypeError):
                    payout = ZERO
            pnl = payout - qty * D(local["avg_cost"])
            self.store.kv_set(KV_REALIZED_CUM, fmt(self._kv_decimal(KV_REALIZED_CUM) + pnl))
            self.store.delete_position(symbol)
            self.stats["resolutions"] += 1
            log.info("resolved %s: payout %s pnl %s", symbol, payout, pnl)

    # ------------------------------------------------------------ day + snapshot
    def _daily(self, day: str, key: str) -> Decimal:
        return D(self.store.daily(day).get(key) or "0")

    def _kv_decimal(self, key: str, default: str = "0") -> Decimal:
        return D(self.store.kv_get(key) or default)

    def _roll_day(self, now: datetime, equity: Decimal, account: dict) -> None:
        day = utc_day(now)
        if day == self.current_day:
            return
        existing = self.store.daily(day)
        if existing.get("open_equity") is None:
            realized = self._kv_decimal(KV_REALIZED_CUM)
            self.store.daily_update(day, open_equity=fmt(equity), high_equity=fmt(equity), open_realized=fmt(realized),
                                    open_fees=str(account.get("fees_total") or "0"), new_exposure="0", breaker_level=0,
                                    locked=0, halted=0, updated_at=iso(now))
            log.info("day %s opens at equity %s", day, fmt(equity))
        self.current_day = day

    def _snapshot(self, now: datetime, equity: Decimal) -> RiskSnapshot:
        day = self.current_day or utc_day(now)
        d = self.store.daily(day)
        realized_cum = self._kv_decimal(KV_REALIZED_CUM)
        peak = max(self._kv_decimal(KV_PEAK_EQUITY, "0"), equity)
        self.store.kv_set(KV_PEAK_EQUITY, fmt(peak))
        return RiskSnapshot(
            equity=equity, day_open_equity=D(d.get("open_equity") or equity), high_equity=D(d.get("high_equity") or equity),
            realized_today=realized_cum - D(d.get("open_realized") or realized_cum), peak_equity=peak,
            tier3_count=int(self.store.kv_get(KV_TIER3_COUNT, "0") or 0),
            permanent_stop=(self.store.kv_get(KV_PERMANENT_STOP) == "1"), locked=bool(d.get("locked")),
            breaker_level=int(d.get("breaker_level") or 0), halted=bool(d.get("halted")),
            new_exposure_today=D(d.get("new_exposure") or "0"),
        )

    def _apply_decision(self, now: datetime, decision, equity: Decimal) -> None:
        day = self.current_day or utc_day(now)
        d = self.store.daily(day)
        updates = {"high_equity": fmt(max(D(d.get("high_equity") or equity), equity)), "breaker_level": decision.level,
                   "updated_at": iso(now)}
        if decision.tier3_triggered:
            count = int(self.store.kv_get(KV_TIER3_COUNT, "0") or 0) + 1
            self.store.kv_set(KV_TIER3_COUNT, str(count))
            updates["halted"] = 1
            self.stats["tier3"] += 1
            log.error("TIER-3 day halt at %s (count %d): no new entries today; limits total 5%%, per contract 0.30%%",
                      fmt(equity), count)
        if decision.hard_floor_hit:
            updates["halted"] = 1
            self.stats["hard_floor"] += 1
        if decision.lock_profit:
            updates["locked"] = 1
            self.stats["profit_locks"] += 1
            log.info("profit lock: closing regular positions for the day")
        if decision.permanent_stop_now:
            self.store.kv_set(KV_PERMANENT_STOP, "1")
            self.stats["permanent_stop"] += 1
            log.error("PERMANENT stop of regular entries (tier3 count 2 or drawdown <= -0.45%%)")
        if decision.level >= BREAKER_REDUCE_ONLY and int(d.get("breaker_level") or 0) < BREAKER_REDUCE_ONLY:
            self.stats["reduce_only"] += 1
        self.store.daily_update(day, **updates)

    # ------------------------------------------------------------ market data
    def _refresh_universe(self, now: datetime) -> None:
        due_instruments = self._instruments_at is None or (now - self._instruments_at).total_seconds() >= self.config.instruments_refresh
        if due_instruments:
            instruments = [i for i in self.api.list_instruments() if i.get("asset_class") == "prediction"]
            pages = self.api.get_markets([i["symbol"] for i in instruments if i.get("symbol")])
            contracts = level1(instruments, pages)
            self.contracts = {c.symbol: c for c in contracts}
            self._instruments_at = now
        due_gamma = self._gamma_at is None or (now - self._gamma_at).total_seconds() >= self.config.gamma_refresh
        if due_gamma:
            slugs = sorted({c.slug for c in self.contracts.values() if c.slug and not c.problem})
            gamma = self.md.gamma_markets(slugs)
            level2(list(self.contracts.values()), gamma)
            level3(list(self.contracts.values()))
            self._gamma_at = now
            self.stats["gamma_refresh"] += 1

    def _refresh_books(self, now: datetime, venue_positions: list[dict]) -> None:
        wanted: list[str] = []
        for symbol in list(self.venue_qty) + [o["symbol"] for o in self.store.open_orders()]:
            if symbol not in wanted:
                wanted.append(symbol)
        mapped = [c for c in self.contracts.values() if c.mapped and c.token_id]
        mapped.sort(key=lambda c: ((c.gamma or {}).get("endDate", "~"), c.symbol))
        for c in mapped:
            if c.symbol not in wanted:
                wanted.append(c.symbol)
            if len(wanted) >= BOOK_UNIVERSE + len(self.venue_qty):
                break
        tokens = {c.symbol: c.token_id for c in self.contracts.values() if c.mapped and c.token_id and c.symbol in wanted}
        books = self.md.clob_books(list(dict.fromkeys(tokens.values())), now)
        by_token = {tok: book for tok, book in books.items()}
        self.books = {symbol: by_token[tok] for symbol, tok in tokens.items() if by_token.get(tok) is not None}

    def _refresh_crypto(self, now: datetime) -> None:
        assets = {c.topic.asset for c in self.contracts.values()
                  if c.mapped and c.topic is not None and c.topic.kind == TOPIC_CRYPTO_PRICE and c.topic.asset}
        for asset in sorted(assets):
            self.spot[asset] = self.crypto.spot(asset)

    def _refresh_window(self, now: datetime, equity: Decimal) -> None:
        if self._window_at is not None and (now - self._window_at).total_seconds() < self.config.window_poll:
            return
        self._window_at = now
        try:
            self.window = self.api.get_window(self.handle, iso(WINDOW_START), iso(WINDOW_END))
        except Exception as exc:
            log.warning("window poll failed: %s", exc)
            return
        gates = (self.window or {}).get("gates") or {}
        if gates.get("out_of_class_fills") or gates.get("pre_window_fills"):
            log.error("gate violation visible in /window: %s", gates)
        # The venue's own day-open equity is authoritative; adopt it when it differs
        # from our estimate and we have not yet traded today.
        for split in (self.window or {}).get("splits") or []:
            if split.get("day") == self.current_day and split.get("open_equity"):
                d = self.store.daily(self.current_day)
                if D(split["open_equity"]) != D(d.get("open_equity") or "0") and not self.store.fills():
                    self.store.daily_update(self.current_day, open_equity=str(split["open_equity"]))

    def _window_fills(self) -> int:
        gates = (self.window or {}).get("gates") or {}
        value = gates.get("window_fills")
        return int(value) if isinstance(value, int) else 0

    def _fills_count(self) -> int:
        return int(self.store.count("fills", "filled_at >= ?", (iso(WINDOW_START),)))

    def _b_trades_today(self, now: datetime) -> int:
        day_start = utc_day(now) + "T00:00:00.000Z"
        return int(self.store.count("order_ledger", "engine='B' AND purpose='open' AND created_at >= ?", (day_start,)))

    def _blacklist(self, now: datetime) -> set[str]:
        now_iso = iso(now)
        return {row["symbol"] for row in self.store.blacklist_all() if row["until_ts"] > now_iso}

    # ------------------------------------------------------------ candidates + views
    def _candidates(self, now: datetime, equity: Decimal, decision) -> list[Candidate]:
        limits = self.risk.limits_for(int(self.store.kv_get(KV_TIER3_COUNT, "0") or 0))
        fraction = limits.per_contract * decision.size_multiplier if decision.size_multiplier > 0 else limits.per_contract
        out: list[Candidate] = []
        self.gate_stats = Counter()
        for symbol, mc in self.contracts.items():
            if not mc.mapped:
                continue
            book = self.books.get(symbol)
            if book is None:
                continue
            cand = enrich(Candidate(mc=mc, book=book, now=now))
            reason = self.store.blacklist_reason(symbol, iso(now))
            cand.blacklisted = reason is not None
            cand.blacklist_reason = reason
            if cand.mc.topic is not None and cand.mc.topic.kind == TOPIC_CRYPTO_PRICE and cand.mc.topic.asset in self.spot:
                cand.spot = self.spot[cand.mc.topic.asset]
                sigma = self.crypto.sigma(cand.mc.topic.asset, now)
                cand.sigma = sigma
                if sigma and cand.tte_seconds is not None:
                    cand.z = log_distance_z(cand.spot, cand.mc.topic.strike, sigma, cand.tte_seconds)
            price = book.best_bid or D("0.95")
            cand.target_qty = target_quantity(equity, price, fraction, qty_increment(mc), min_qty(mc, book))
            report = run_gates(cand, self.config)
            if report.passed:
                out.append(cand)
            elif report.reason:
                self.gate_stats[report.reason] += 1
        return rank(out, self.config)

    def _position_views(self, venue_positions: list[dict], now: datetime) -> dict[str, PositionView]:
        views: dict[str, PositionView] = {}
        venue = {p["symbol"]: p for p in venue_positions}
        for local in self.store.positions():
            symbol = local["symbol"]
            qty = D(venue[symbol]["qty"]) if symbol in venue else D(local["qty"])
            if qty <= 0:
                continue
            book = self.books.get(symbol)
            mark = None
            if book is not None and book.is_valid(now, self.config.book_max_age):
                mark = book.best_bid
            elif symbol in venue and venue[symbol].get("mark_price"):
                mark = D(venue[symbol]["mark_price"])
            max_mark = max(D(local.get("max_mark") or "0"), mark or ZERO)
            if mark is not None and mark > D(local.get("max_mark") or "0"):
                self.store.update_position(symbol, max_mark=fmt(mark), updated_at=iso(now))
            baseline_price = D(local["baseline_cost"]) / D(local["qty"]) if D(local["qty"]) > 0 else D(local["avg_cost"])
            views[symbol] = PositionView(
                symbol=symbol, qty=qty, avg_cost=D(local["avg_cost"]), baseline_price=baseline_price,
                max_mark=max_mark, engine=local.get("engine") or "A", purpose=local.get("purpose") or "open",
                event_key=local.get("event_key") or "", cluster_key=local.get("cluster_key") or "", mark=mark,
                opened_at=local.get("opened_at"),
            )
        return views

    # ------------------------------------------------------------ exits
    def _exit_intents(self, now: datetime, phase: str, decision, views, ctx) -> list[OrderIntent]:
        intents: list[OrderIntent] = []
        selling = {o["symbol"] for o in ctx.open_orders if o.get("side") == "sell"}
        for symbol, pos in views.items():
            if pos.purpose == "micro" and phase == TRADING and not decision.lock_profit \
                    and decision.level < 3:
                continue
            if symbol in selling:
                continue
            mc = self.contracts.get(symbol)
            book = self.books.get(symbol)
            tte = None
            if mc is not None and mc.gamma:
                end = gamma_end_date(mc.gamma)
                tte = None if end is None else (end - now).total_seconds()
            disputed = False
            if mc is not None:
                rs = str((mc.instrument or {}).get("resolution_status") or "open").lower()
                disputed = rs in ("proposed", "disputed") or str((mc.gamma or {}).get("resolutionStatus") or "").lower() in ("proposed", "disputed")
            z = None
            if pos.cluster_key.startswith("crypto:") and mc is not None and mc.topic is not None:
                asset = mc.topic.asset
                if asset in self.spot and tte is not None:
                    sigma = self.crypto.sigma(asset, now)
                    if sigma and mc.topic.strike is not None:
                        z = log_distance_z(self.spot[asset], mc.topic.strike, sigma, tte)
            signal = ex.evaluate(pos, book, now, self.config, z=z, disputed=disputed, tte_seconds=tte,
                                 stop_override=decision.stop_override)
            mark = ex.effective_mark(pos, book, now, self.config.book_max_age)
            if signal is None and decision.lock_profit and pos.purpose != "micro" and phase == TRADING:
                signal = ex.ExitSignal(symbol, ex.LOCK_PROFIT, "profit lock: close regular positions")
            if signal is None and decision.level >= 3 and phase == TRADING:
                # Tier-3: close everything bidding under 0.992; on a raw day
                # return <= -0.40% close unconditionally.
                if decision.equity_pct <= self.config.tier3_flatten_raw:
                    signal = ex.ExitSignal(symbol, ex.BREAKER_REDUCE,
                                           f"tier3 raw day return {decision.equity_pct} <= {self.config.tier3_flatten_raw}")
                elif mark is not None and mark < self.config.tier3_flatten_bid:
                    signal = ex.ExitSignal(symbol, ex.BREAKER_REDUCE,
                                           f"tier3 bid {mark} < {self.config.tier3_flatten_bid}")
            if signal is None and ex.must_flatten(mark, now, self.config, tte_seconds=tte):
                signal = ex.ExitSignal(symbol, ex.R4_FLATTEN, "R4 flatten")
            if signal is None:
                continue
            if signal.blacklist:
                until = iso(now + timedelta(hours=self.config.blacklist_hours))
                self.store.blacklist_add(symbol, signal.rule, until, iso(now))
            qty = D(self.venue_qty.get(symbol) or fmt(pos.qty))
            limit = None
            if signal.rule == ex.R3_LOCK:
                tick = tick_for(book if book is not None else Book(token_id=""), mc)
                ref_bid = book.best_bid if (book is not None and book.best_bid is not None) else mark
                target = max(ref_bid + tick, D("0.996")) if ref_bid is not None else D("0.996")
                limit = min(ceil_step(target, tick), D("1") - tick)
            elif book is not None:
                limit = book.price_for_fill("sell", qty) if book.is_valid(now, self.config.book_max_age) else None
                if limit is None and book.best_bid is not None:
                    limit = book.best_bid
            intents.append(OrderIntent(symbol, "sell", limit, qty, "exit", "close", signal.reason,
                                        order_type="limit" if limit is not None else "market",
                                        position_effect="close", position_purpose="close"))
            self.stats[f"exit_{signal.rule}"] += 1
            log.warning("exit %s: %s (%s) qty=%s limit=%s", symbol, signal.rule, signal.reason, qty, limit)
        return intents

    # ------------------------------------------------------------ execution
    def _execute(self, plan: Plan, exit_intents: list[OrderIntent], result: CycleResult) -> None:
        for cancel in plan.cancels:
            self._cancel(cancel, result)
        for intent in exit_intents:
            self._submit(intent, result, is_exit=True)
        for intent in plan.orders:
            self._submit(intent, result)

    def _cancel(self, cancel: CancelIntent, result: CycleResult) -> None:
        if self.dry_run:
            self.stats["dry_run_blocked"] += 1
            return
        row = self.store.order(cancel.client_order_id)
        if not row or not row.get("order_id"):
            return
        if row["status"] not in ("accepted", "partially_filled"):
            return
        self.api.cancel_order(row["order_id"])
        self.stats["cancel_requested"] += 1
        result.cancelled += 1
        log.info("cancel %s (%s)", cancel.client_order_id, cancel.reason)

    def _submit(self, intent: OrderIntent, result: CycleResult, is_exit: bool = False) -> None:
        if self.dry_run:
            self.stats["dry_run_blocked"] += 1
            result.notes.append(f"dry-run {intent.side} {intent.symbol} {intent.qty} @ {intent.limit_price}")
            return
        try:
            outcome = self.api.submit_tagged_order(
                symbol=intent.symbol, side=intent.side, order_type=intent.order_type, qty=intent.qty,
                limit_price=intent.limit_price, time_in_force=intent.time_in_force,
                position_effect=intent.position_effect, engine=intent.engine, purpose=intent.purpose,
                note=intent.reason,
            )
        except AssertionError as exc:
            self.stats["contract_refusals"] += 1
            log.error("order refused by our own contract check: %s (%s)", exc, intent.reason)
            return
        if outcome.accepted:
            result.placed += 1
            result.exits += int(is_exit)
            self.stats[f"orders_{intent.engine}"] += 1
            log.info("%s %s %s %s @ %s -> %s", intent.engine, intent.side, intent.qty, intent.symbol,
                     intent.limit_price, outcome.client_order_id)
        elif outcome.status == OUTCOME_CONFLICT:
            self.stats["conflicts"] += 1
            log.error("409 conflict on %s: needs attention", outcome.client_order_id)
        elif outcome.status == OUTCOME_PENDING:
            self.stats["pending"] += 1
            log.warning("%s left prepared (will reconcile)", outcome.client_order_id)
        else:
            self._triage(intent, outcome, result)

    def _triage(self, intent: OrderIntent, outcome: OrderOutcome, result: CycleResult) -> None:
        reason = outcome.refusal_reason or (outcome.error.code if outcome.error else "unknown")
        self.stats[f"refusal_{reason}"] += 1
        now = self.clock.now()
        symbol = intent.symbol
        if reason == "no_quote":
            self.store.blacklist_add(symbol, "no_quote", iso(now + timedelta(seconds=self.config.no_quote_blacklist)), iso(now))
            log.warning("%s: no_quote, blacklisted 15m", symbol)
        elif reason == "market_disputed":
            self.store.blacklist_add(symbol, "market_disputed", iso(now + timedelta(hours=self.config.blacklist_hours)), iso(now))
            log.error("%s: market_disputed, will reduce only", symbol)
        elif reason in COOLDOWN_SECONDS:
            self.store.blacklist_add(symbol, reason, iso(now + timedelta(seconds=COOLDOWN_SECONDS[reason])), iso(now))
            log.warning("%s: %s (cooldown %ss) %s", symbol, reason, COOLDOWN_SECONDS[reason], outcome.details)
        else:
            log.warning("%s refused: %s %s", symbol, reason, outcome.details)

    def _cancel_all(self, reason: str) -> None:
        result = CycleResult(HALTED, ZERO, 0, 0, 0, 0)
        for row in self.store.open_orders():
            self._cancel(CancelIntent(row["client_order_id"], row.get("order_id"), reason), result)

    def _log_cycle(self, now: datetime, phase: str, equity, breaker: int, positions: int, note: str) -> None:
        try:
            self.store.log_cycle(ts=iso(now), phase=phase, equity=None if equity is None else fmt(equity),
                                 exposure=fmt(sum((p.exposure for p in getattr(self, "_last_views", [])), ZERO)),
                                 breaker=breaker, positions=positions,
                                 open_orders=self.store.count("order_ledger", "status IN ('accepted','partially_filled')"),
                                 window_fills=self._fills_count(), note=note)
        except Exception as exc:  # logging must never kill the loop
            log.debug("cycle log failed: %s", exc)


# ---------------------------------------------------------------- CLI
def _setup_logging(config: Config, level: str) -> None:
    os.makedirs(config.state_dir, exist_ok=True)
    log_path = config.state_dir / "runner.log"
    fd = os.open(log_path, os.O_CREAT | os.O_APPEND | os.O_WRONLY, 0o600)
    os.close(fd)
    root = logging.getLogger()
    root.setLevel(logging.DEBUG)
    fmt_ = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    stream = logging.StreamHandler(sys.stderr)
    stream.setLevel(getattr(logging, level.upper(), logging.INFO))
    stream.setFormatter(fmt_)
    root.addHandler(stream)
    file_handler = logging.FileHandler(log_path)
    file_handler.setFormatter(fmt_)
    file_handler.setLevel(logging.DEBUG)
    os.chmod(log_path, 0o600)
    root.addHandler(file_handler)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="predicted.gg prediction-contract maker bot")
    parser.add_argument("--dry-run", action="store_true", help="never send an order or cancel")
    parser.add_argument("--once", action="store_true", help="run a single cycle and exit")
    parser.add_argument("--max-cycles", type=int, default=None)
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args(argv)
    config = Config.from_env()
    _setup_logging(config, args.log_level)
    runner = Runner(config, dry_run=args.dry_run)
    try:
        runner.startup()
        runner.run(max_cycles=1 if args.once else args.max_cycles)
    except KeyboardInterrupt:
        log.info("interrupted")
    finally:
        runner.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
