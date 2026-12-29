"""End-to-end: the full runner against the accelerated mock venue for the whole window.

The 8 UTC-day split, 7-day window is run in 5-minute virtual steps (2,018 cycles
per run).  Every order goes through ``submit_tagged_order`` and the mock's
idempotency, fee and refusal logic, so these tests exercise the ledger, the
breaker, the exits and the R4 flatten exactly as they will run live.
"""

from __future__ import annotations

import json
import re
import tempfile
import time
import unittest
from datetime import datetime, timedelta
from decimal import Decimal
from pathlib import Path

from bot import runner as runner_mod
from bot.clock import SimClock, parse_iso, utc_day
from bot.config import Config, WINDOW_END, WINDOW_START
from bot.num import D
from bot.runner import Runner
from bot.risk import PositionView, RiskDecision
from bot.state_store import StateStore
from tests.support.builders import make_book
from tests.support.mock_markets import MarketSpec
from tests.support.mock_server import SimulatedCrash, MockTransport, MockVenue

COMMIT = "1a2b3c4d"
TAG = re.compile(r"^mf1\.[0-9a-f]{8}\.[0-9]+$")
STEP = 300


def make_config(transport: MockTransport, state_dir: Path, **over) -> Config:
    bases = transport.bases()
    fields = dict(api_key=transport.venue.key, commit8=COMMIT, handle=transport.venue.handle,
                  state_dir=state_dir, poll_interval=STEP, window_poll=STEP, http_retries=2, **bases)
    fields.update(over)
    return Config(**fields)


class E2EBase(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="e2e-"))
        self.runners = []

    def tearDown(self):
        for r in self.runners:
            r.close()
        import shutil
        shutil.rmtree(self.tmp, ignore_errors=True)

    def build(self, clock, venue=None, state_name="state", **cfg_over):
        venue = venue or MockVenue(clock)
        transport = MockTransport(venue)
        config = make_config(transport, self.tmp / state_name, **cfg_over)
        runner = Runner(config, clock=clock, transport=transport)
        self.runners.append(runner)
        return venue, transport, runner

    def run_window(self, clock, runner, until=None, max_ticks=4000):
        until = until or WINDOW_END + timedelta(minutes=10)
        ticks = 0
        while clock.now() < until and ticks < max_ticks:
            result = runner.tick()
            ticks += 1
            if result.phase == "HALTED":
                break
            clock.advance(STEP)
        return ticks


class TestBaselineWeek(E2EBase):
    def test_full_eight_split_window_qualifies_and_stays_positive(self):
        clock = SimClock(parse_iso("2026-12-26T23:40:00Z"))
        venue, transport, runner = self.build(clock)
        runner.startup()
        started = time.perf_counter()
        ticks = self.run_window(clock, runner)
        elapsed = time.perf_counter() - started

        win = venue.window(WINDOW_START, WINDOW_END)
        gates = win["gates"]
        self.assertEqual(len(win["splits"]), 8)
        self.assertEqual(gates["out_of_class_fills"], 0, "prediction contracts only")
        self.assertEqual(gates["pre_window_fills"], 0, "nothing before the window opens")
        self.assertEqual(gates["liquidations"], 0)
        self.assertGreaterEqual(gates["window_fills"], 12, f"fills={gates['window_fills']}")
        self.assertGreaterEqual(gates["orders_accepted"], 10)
        self.assertGreaterEqual(gates["tagged_orders"] / gates["orders_accepted"], 0.80)
        self.assertEqual(gates["tagged_orders"], gates["orders_accepted"], "every order is tagged")
        self.assertEqual(venue.stats["conflicts"], 0, "no 409 anywhere in the week")
        self.assertEqual(venue.stats["untagged"], 0)
        self.assertEqual(win["summary"]["mppm_gamma10"] > 0, True, win["summary"])
        self.assertGreater(win["summary"]["total_return"], 0)
        self.assertLessEqual(win["summary"]["max_drawdown"], 0.0045, "never near the permanent stop")
        self.assertEqual(venue.stats["positions_lost"], 0, "no contract was held to a zero payout")

        # book state at the end: flattened, nothing open, nothing pending
        self.assertEqual(venue.report()["open_orders"], 0)
        self.assertEqual(runner.store.prepared_orders(), [])
        self.assertEqual([o for o in runner.store.orders() if o["status"] == "conflict"], [])
        self.assertEqual(venue.report()["open_positions"], {}, "R4 flattens everything")

        # breaker and exits behaved
        self.assertEqual(runner.stats["hard_floor"], 0)
        self.assertEqual(runner.stats["tier3"], 0)
        self.assertEqual(runner.stats["conflicts"], 0)
        self.assertEqual(runner.stats["cycle_errors"], 0)
        self.assertGreater(runner.stats["exit_R3_LOCK"] + runner.stats["exit_R2_STOP"] + runner.stats["resolutions"], 0)

        # Engine A really worked as a maker across many candidates
        ledger = runner.store.orders()
        a_buys = [o for o in ledger if o["engine"] == "A" and o["side"] == "buy"]
        self.assertGreaterEqual(len({o["symbol"] for o in a_buys}), 15, "15-18 candidates covered")
        self.assertTrue(all(TAG.match(o["client_order_id"]) for o in ledger))
        self.assertEqual(len({o["client_order_id"] for o in ledger}), len(ledger))
        self.assertTrue(all(o["asset_class"] == "prediction" for o in ledger))
        self.assertGreater(venue.stats["fill_maker"], 0)
        self.assertGreater(venue.stats["fill_maker"], venue.stats["fill_taker"], "maker is the main path")
        for row in ledger:
            self.assertEqual(row["time_in_force"], "gtc")
        self.assertLess(elapsed, 240, f"the 7-day run took {elapsed:.1f}s for {ticks} ticks")

    def test_crypto_gate_excludes_unpinned_strike_and_engine_b_finds_complements(self):
        clock = SimClock(parse_iso("2026-12-26T23:40:00Z"))
        venue, transport, runner = self.build(clock, state_name="state-gates")
        runner.startup()
        self.run_window(clock, runner, until=parse_iso("2026-12-28T00:00:00Z"))
        symbols_traded = {o["symbol"] for o in runner.store.orders()}
        self.assertFalse(any("52.5K" in s for s in symbols_traded), "52.5K is inside 3.5 sigma: never traded")
        b_orders = [o for o in runner.store.orders() if o["engine"] == "B"]
        self.assertTrue(b_orders, "mispriced Yes/No pairs are taken")
        self.assertTrue(all("b_complement" in o["reason"] for o in b_orders))
        self.assertLessEqual(len(b_orders), 2 * 2 * 7, "at most two complement arbs a day")


class TestTier3Flatten(E2EBase):
    def _intents(self, bid, equity_pct):
        clock = SimClock(parse_iso("2026-12-28T10:00:00Z"))
        venue, transport, runner = self.build(clock, state_name=f"state-t3-{bid}-{equity_pct}")
        now = clock.now()
        symbol = "SOME_NO.POLYMARKET"
        runner.books = {symbol: make_book(bid, str(D(bid) + D("0.002")), now=now,
                                          bid_sizes=("5000", "4000", "3000"))}
        runner.venue_qty = {symbol: "500"}
        pos = PositionView(symbol=symbol, qty=D("500"), avg_cost=D("0.99"), baseline_price=D("0.99"),
                           max_mark=D("0.995"), mark=D(bid))
        decision = RiskDecision(level=3, equity_pct=D(equity_pct))
        ctx = type("Ctx", (), {"open_orders": []})()
        return runner._exit_intents(now, "TRADING", decision, {symbol: pos}, ctx)

    def test_tier3_closes_bid_below_0992(self):
        intents = self._intents("0.990", "-0.0025")
        self.assertEqual([(i.side, i.qty) for i in intents], [("sell", D("500"))])

    def test_tier3_keeps_bid_at_or_above_0992(self):
        self.assertEqual(self._intents("0.995", "-0.0025"), [])

    def test_tier3_raw_return_closes_everything(self):
        intents = self._intents("0.995", "-0.0041")
        self.assertEqual([i.side for i in intents], ["sell"])


class TestR3MakerExit(E2EBase):
    def _intent_for(self, bid, *, tick="0.001", tte_hours=48):
        clock = SimClock(parse_iso("2026-12-28T10:00:00Z"))
        venue, transport, runner = self.build(clock, state_name=f"state-r3-{bid}-{tick}")
        now = clock.now()
        symbol = "PINNED_NO.POLYMARKET"
        runner.books = {symbol: make_book(bid, str(min(D("0.999"), D(bid) + D(tick))), tick=tick, now=now,
                                          bid_sizes=("5000", "4000", "3000"))}
        runner.contracts = {symbol: type("MC", (), {
            "symbol": symbol,
            "instrument": {"resolution_status": "open", "price_increment": tick},
            "gamma": {"endDate": (now + timedelta(hours=tte_hours)).strftime("%Y-%m-%dT%H:%M:%SZ")},
            "topic": None,
        })()}
        runner.venue_qty = {symbol: "500"}
        pos = PositionView(symbol=symbol, qty=D("500"), avg_cost=D("0.96"), baseline_price=D("0.96"),
                           max_mark=D(bid), mark=D(bid))
        ctx = type("Ctx", (), {"open_orders": []})()
        return runner._exit_intents(now, "TRADING", RiskDecision(level=0), {symbol: pos}, ctx)

    def test_r3_lock_posts_maker_at_max_bid_plus_tick_or_0996(self):
        intents = self._intent_for("0.995")
        self.assertEqual([(i.side, i.qty, i.limit_price, i.order_type) for i in intents],
                         [("sell", D("500"), D("0.996"), "limit")])
        intents_high = self._intent_for("0.997")
        self.assertEqual(intents_high[0].limit_price, D("0.998"))
        intents_cap = self._intent_for("0.999")
        self.assertEqual(intents_cap[0].limit_price, D("0.999"))


class TestRestart(E2EBase):
    def test_crash_between_prepare_and_post_then_restart(self):
        clock = SimClock(parse_iso("2026-12-27T02:00:00Z"))
        venue, transport, runner = self.build(clock, state_name="state-crash-a")
        runner.startup()
        runner.tick()
        clock.advance(STEP)
        transport.crash_mode = "before_post"
        with self.assertRaises(SimulatedCrash):
            while True:
                runner.tick()
                clock.advance(STEP)
        prepared = runner.store.prepared_orders()
        self.assertEqual(len(prepared), 1, "exactly one order was left prepared")
        runner.close()
        self.runners.remove(runner)

        again = Runner(runner.config, clock=clock, transport=transport)
        self.runners.append(again)
        again.startup()
        self.assertEqual(again.store.order(prepared[0]["client_order_id"])["status"], "abandoned")
        self.assertEqual(venue.stats["conflicts"], 0)
        self.assertFalse(prepared[0]["client_order_id"] in venue.orders)
        ticks = self.run_window(clock, again, until=parse_iso("2026-12-27T12:00:00Z"))
        self.assertGreater(ticks, 0)
        self.assertEqual(venue.stats["conflicts"], 0)
        ledger = again.store.orders()
        self.assertEqual(len({o["client_order_id"] for o in ledger}), len(ledger))
        self.assertEqual(venue.stats["replays"], 0, "no blind resend")

    def test_crash_after_venue_accepted_then_restart_finds_it(self):
        clock = SimClock(parse_iso("2026-12-27T02:00:00Z"))
        venue, transport, runner = self.build(clock, state_name="state-crash-b")
        runner.startup()
        runner.tick()
        clock.advance(STEP)
        transport.crash_mode = "after_post"
        with self.assertRaises(SimulatedCrash):
            while True:
                runner.tick()
                clock.advance(STEP)
        prepared = runner.store.prepared_orders()
        self.assertEqual(len(prepared), 1)
        self.assertIn(prepared[0]["client_order_id"], venue.orders, "the venue did accept it")
        before = len(venue.orders)
        runner.close()
        self.runners.remove(runner)

        again = Runner(runner.config, clock=clock, transport=transport)
        self.runners.append(again)
        summary = again.api.reconcile_on_startup()
        self.assertEqual(summary, {"prepared": 1, "found": 1, "abandoned": 0})
        self.assertEqual(len(venue.orders), before, "reconcile posts nothing")
        row = again.store.order(prepared[0]["client_order_id"])
        held = venue.orders[row["client_order_id"]]
        self.assertEqual(row["status"], held["status"], "the ledger now mirrors the venue")
        self.assertEqual(row["order_id"], held["id"])
        self.assertEqual(venue.stats["conflicts"], 0)
        self.assertEqual(len(venue.orders), before, "the restart did not post a duplicate")

    def test_state_dir_lock_blocks_a_second_live_instance(self):
        clock = SimClock(parse_iso("2026-12-27T02:00:00Z"))
        venue, transport, runner = self.build(clock, state_name="state-lock")
        with self.assertRaises(Exception):
            StateStore(self.tmp / "state-lock").open()


class TestFaults(E2EBase):
    def test_rate_limits_outages_and_bad_quotes_do_not_break_the_week(self):
        clock = SimClock(parse_iso("2026-12-26T23:40:00Z"))
        venue, transport, runner = self.build(clock, state_name="state-faults")
        # The engine reposts every cycle until its candidate coverage is complete, so a
        # chain of refusal windows across the open burst exercises every path with hits
        # that cannot miss: 429 at the open, then 503, then forced stale_quote and
        # no_quote refusals, back to back; once accepted, a network blip on /v1/account
        # and a Gamma outage hit the quiet hours.
        t0 = parse_iso("2026-12-26T23:47:00Z")
        venue.inject_status(t0, t0 + timedelta(minutes=10), 429, "rate_limited", path_prefix="/v1/orders",
                            method="POST", headers={"Retry-After": "1"})
        t1 = parse_iso("2026-12-26T23:57:00Z")
        venue.inject_status(t1, t1 + timedelta(minutes=15), 503, "signing_unavailable", path_prefix="/v1/orders",
                            method="POST", headers={"Retry-After": "1"})
        venue.inject_reason(t1 + timedelta(minutes=15), t1 + timedelta(minutes=30), "stale_quote")
        venue.inject_reason(t1 + timedelta(minutes=30), t1 + timedelta(minutes=45), "no_quote")
        venue.inject_network(parse_iso("2026-12-27T06:00:00Z"), parse_iso("2026-12-27T06:40:00Z"), "/v1/account")
        venue.inject_status(parse_iso("2026-12-27T08:00:00Z"), parse_iso("2026-12-27T10:00:00Z"), 500, "gamma_down",
                            path_prefix="/gamma/")
        runner.startup()
        self.run_window(clock, runner, until=parse_iso("2026-12-29T00:00:00Z"))
        self.assertEqual(venue.stats["conflicts"], 0)
        self.assertGreater(venue.stats["fault_rate_limited"], 0, "the open burst met the 429s")
        self.assertGreater(venue.stats["fault_signing_unavailable"], 0)
        self.assertGreater(runner.stats["refusal_stale_quote"], 0)
        self.assertGreater(runner.stats["refusal_no_quote"], 0)
        self.assertGreater(runner.stats["cycle_errors"], 0, "the account outage skipped cycles, not the week")
        self.assertEqual(runner.store.prepared_orders(), [])
        win = venue.window(WINDOW_START, WINDOW_END)
        self.assertEqual(win["gates"]["out_of_class_fills"], 0)
        self.assertEqual(win["gates"]["tagged_orders"], win["gates"]["orders_accepted"])


class TestDegradedAndQuota(E2EBase):
    def _never_fills(self, clock):
        specs = []
        for i in range(20):
            specs.append(MarketSpec(symbol=f"WILL_D{i:02d}_NO.POLYMARKET", slug=f"will-d{i:02d}", question=f"Will D{i:02d} pass by December 31?",
                                    end=clock.now() + timedelta(hours=40 + 3 * i), event_id=f"evt_d{i}", token_id=f"tok-d{i}",
                                    p0=0.95, half_spread=0.0025, vol=0.00005, touch_prob=0.0, liquidity=200000, volume24hr=80000))
        for i in range(6):  # deep, ultra-high-probability books for Engine C
            specs.append(MarketSpec(symbol=f"WILL_DEEP{i}_NO.POLYMARKET", slug=f"will-deep{i}", question=f"Will DEEP{i} pass by December 31?",
                                    end=clock.now() + timedelta(hours=90), event_id=f"evt_deep{i}", token_id=f"tok-deep{i}",
                                    p0=0.978, half_spread=0.001, vol=0.00005, touch_prob=0.0, liquidity=400000, volume24hr=200000,
                                    bid_sizes=("50000",) * 5, ask_sizes=("50000",) * 5))
        return MockVenue(clock, specs)

    def test_maker_ladder_degrades_and_engine_c_completes_the_quota(self):
        clock = SimClock(parse_iso("2026-12-29T14:00:00Z"))
        venue = self._never_fills(clock)
        transport = MockTransport(venue)
        config = make_config(transport, self.tmp / "state-degraded")
        runner = Runner(config, clock=clock, transport=transport)
        self.runners.append(runner)
        runner.startup()
        modes = set()
        max_a_price = {}
        first_c = None
        while clock.now() < parse_iso("2026-12-30T04:00:00Z"):
            result = runner.tick()
            modes.add(runner.engine_a.mode(runner.store.orders(), clock.now()))
            for o in runner.store.open_orders():
                if o["engine"] == "A":
                    max_a_price[o["symbol"]] = max(D(o["limit_price"]), max_a_price.get(o["symbol"], D(0)))
            if first_c is None and any(o["engine"] == "C" for o in runner.store.orders()):
                first_c = clock.now()
            clock.advance(STEP)
        self.assertIn("aggressive", modes, "2h under 20% fill rate moves the price up")
        self.assertIn("degraded", modes, "4h still under 20% degrades the engine")
        self.assertIsNotNone(first_c, "Engine C ran after Day 3 18:00 UTC")
        self.assertGreaterEqual(first_c, parse_iso("2026-12-29T18:00:00Z"))
        fills = venue.window(WINDOW_START, WINDOW_END)["gates"]["window_fills"]
        self.assertGreaterEqual(fills, 12, f"quota completed with {fills} fills")
        c_buys = [o for o in runner.store.orders() if o["engine"] == "C" and o["side"] == "buy"]
        self.assertTrue(c_buys)
        for o in c_buys:
            notional = D(o["qty"]) * D(o["limit_price"])
            self.assertTrue(D(25) <= notional <= D(50), notional)
        a_orders = [o for o in runner.store.orders() if o["engine"] == "A"]
        self.assertTrue(a_orders)
        self.assertTrue(all(D(o["qty"]) * D(o["limit_price"]) <= D("500") for o in a_orders), "no large taker fallback")
        self.assertEqual(venue.stats["conflicts"], 0)


class TestCrashDay(E2EBase):
    def test_gap_crash_while_loaded_triggers_r2_tier3_and_permanent_stop(self):
        clock = SimClock(parse_iso("2026-12-27T00:00:00Z"))
        venue, transport, runner = self.build(clock, state_name="state-panic")
        crash_at = parse_iso("2026-12-27T04:00:00Z")  # after the book is loaded, before noise stops it out
        hit = 0
        for symbol, m in venue.markets.items():
            if symbol.startswith("WILL_Q") and hit < 14:
                m.spec.crash_at = crash_at
                m.spec.crash_to = 0.40
                m.spec.truth = "lose"
                hit += 1
        runner.startup()
        max_positions = 0
        first_exit = None
        while clock.now() < parse_iso("2026-12-28T12:00:00Z"):
            result = runner.tick()
            max_positions = max(max_positions, result.positions)
            if first_exit is None and result.exits:
                first_exit = clock.now()
            clock.advance(STEP)
        self.assertGreaterEqual(max_positions, 10, "the book was loaded before the gap")
        self.assertIsNotNone(first_exit)
        self.assertLessEqual(first_exit, crash_at + timedelta(minutes=15), "protective exits inside three cycles")
        self.assertGreater(runner.stats["exit_R2_STOP"], 0)
        self.assertGreaterEqual(runner.stats["tier3"], 1, "the crash tripped the tier-3 day halt")
        self.assertEqual(runner.store.kv_get("permanent_stop_regular"), "1",
                         "drawdown past -0.45% stops regular entries for the rest of the week")
        later = [o for o in runner.store.orders() if o["purpose"] == "open" and o["engine"] in ("A", "B")
                 and o["created_at"] > runner_mod.iso(crash_at + timedelta(minutes=30))]
        self.assertEqual(later, [], "no regular entry after the halt")
        total_exposure_seen = max((D(row[0]) for row in runner.store.conn.execute(
            "SELECT exposure FROM cycle_log WHERE exposure IS NOT NULL")), default=D(0))
        self.assertLessEqual(total_exposure_seen, D("100000") * D("0.14") * D("1.01"), "never above the 14% cap")
        self.assertGreaterEqual(total_exposure_seen, D("6800"), "the book was loaded to the 7% day cap")
        final = venue.window(WINDOW_START, WINDOW_END)
        self.assertEqual(final["gates"]["liquidations"], 0)
        self.assertEqual(final["gates"]["out_of_class_fills"], 0)
        # The gap cost at most the 14 loaded positions' worth; nothing else was lost afterwards.
        self.assertGreaterEqual(D(final["summary"]["end_equity"]), D("95000"))
        self.assertLess(D(final["summary"]["end_equity"]), D("99000"))
        self.assertEqual(venue.stats["conflicts"], 0)
        self.assertEqual(runner.stats["cycle_errors"], 0)
        self.assertGreaterEqual(runner.stats["hard_floor"], 1)


class TestNoiseStops(E2EBase):
    def test_ordinary_noise_stops_stay_inside_the_day_breaker(self):
        clock = SimClock(parse_iso("2026-12-27T00:00:00Z"))
        venue, transport, runner = self.build(clock, state_name="state-noise")
        runner.startup()
        worst = D(0)
        while clock.now() < parse_iso("2026-12-29T00:00:00Z"):
            result = runner.tick()
            if runner.last_decision is not None:
                worst = min(worst, runner.last_decision.equity_pct)
            clock.advance(STEP)
        self.assertGreaterEqual(worst, D("-0.0035"), f"worst day equity change {worst} stays above the hard floor")
        self.assertEqual(runner.stats["hard_floor"], 0)
        self.assertLessEqual(runner.stats["tier3"], 1)
        self.assertEqual(venue.stats["conflicts"], 0)


class TestSocketRunner(E2EBase):
    def test_runner_over_a_real_socket(self):
        from tests.support.mock_server import serve
        clock = SimClock(parse_iso("2026-12-27T02:00:00Z"))
        venue = MockVenue(clock)
        transport = MockTransport(venue)
        server = serve(venue, transport)
        import threading
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            base = f"http://127.0.0.1:{server.server_address[1]}"
            config = Config(api_key=venue.key, commit8=COMMIT, handle=venue.handle, state_dir=self.tmp / "state-sock",
                            api_base=base, gamma_base=base + "/gamma", clob_base=base + "/clob",
                            kraken_base=base + "/kraken", coinbase_base=base + "/cb/v2", poll_interval=STEP,
                            window_poll=STEP, http_retries=1)
            from bot.http import UrllibTransport
            runner = Runner(config, clock=clock, transport=UrllibTransport())
            self.runners.append(runner)
            runner.startup()
            for _ in range(4):
                runner.tick()
                clock.advance(STEP)
            self.assertEqual(runner.stats["cycle_errors"], 0)
            self.assertGreater(len(runner.store.open_orders()), 5)
            self.assertEqual(venue.stats["conflicts"], 0)
        finally:
            server.shutdown()
            server.server_close()


class TestDryRun(E2EBase):
    def test_dry_run_never_touches_the_venue(self):
        clock = SimClock(parse_iso("2026-12-27T02:00:00Z"))
        venue, transport, runner = self.build(clock, state_name="state-dry")
        runner.close()
        self.runners.remove(runner)
        dry = Runner(runner.config, clock=clock, transport=transport, dry_run=True)
        self.runners.append(dry)
        dry.startup()
        for _ in range(3):
            result = dry.tick()
            clock.advance(STEP)
        self.assertEqual(venue.orders, {})
        self.assertEqual(dry.transport.blocked, [], "dry run never lets a write reach the transport")
        self.assertGreater(dry.stats["dry_run_blocked"], 0, "intents were produced and withheld")
        self.assertEqual(dry.store.count("order_ledger"), 0, "dry run leaves no ledger rows")


if __name__ == "__main__":
    unittest.main()
