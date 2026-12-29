"""Engine A (maker ladder), Engine B (complement / ladder) and Engine C (fill quota)."""

from __future__ import annotations

import unittest
from datetime import timedelta
from decimal import Decimal

from bot import engines as en
from bot.clock import iso, parse_iso
from bot.config import Config
from bot.market_data import Book, Level
from bot.engines import EngineA, EngineB, EngineC, EngineContext
from bot.mapping import Topic
from bot.num import D
from bot.risk import RiskDecision, RiskManager, RiskSnapshot
from tests.support.builders import make_book, make_candidate, make_mc, make_position

NOW = parse_iso("2026-12-27T10:00:00Z")
EQ = D("100000")


def decision(level=0, **kw):
    return RiskDecision(level=level, **kw)


def make_ctx(now=NOW, candidates=(), books=None, contracts=None, open_orders=(), positions=(), *,
             window_fills=0, local_fills=0, dec=None, snap=None, blacklist=(), b_trades_today=0,
             recent_orders=None, equity=EQ) -> EngineContext:
    contracts_map = dict(contracts or {})
    for c in candidates:
        contracts_map.setdefault(c.symbol, c.mc)
    book_map = dict(books or {})
    for c in candidates:
        book_map.setdefault(c.symbol, c.book)
    return EngineContext(
        now=now, equity=equity, candidates=list(candidates), books=book_map, contracts=contracts_map,
        open_orders=list(open_orders), positions={p.symbol: p for p in positions},
        snapshot=snap or RiskSnapshot.fresh(equity), decision=dec or decision(),
        window_fills=window_fills, local_fills=local_fills, blacklist=set(blacklist),
        b_trades_today=b_trades_today, recent_orders=list(recent_orders or []),
    )


def a_order(symbol, created, limit="0.955", filled="0", status="accepted"):
    return {"client_order_id": f"mf1.1a2b3c4d.{abs(hash(symbol)) % 1000}", "symbol": symbol, "engine": "A",
            "purpose": "open", "side": "buy", "limit_price": limit, "filled_qty": filled, "status": status,
            "created_at": iso(created), "order_id": "ord_x"}


def many_candidates(n, now=NOW, spread="0.005"):
    out = []
    for i in range(n):
        bid = D("0.950") + D("0.001") * (i % 20)
        symbol = f"SYM{i:02d}_NO.POLYMARKET"
        out.append(make_candidate(now, symbol=symbol, slug=f"sym-{i}",
                                  mc=make_mc(symbol=symbol, slug=f"sym-{i}",
                                             question=f"Will proposal {i} pass in January?",
                                             event_id=f"evt_{i}", now=now),
                                  bid=str(bid), ask=str(bid + D(spread)),
                                  tte_hours=20 + i))
    return out


class TestEngineAPricing(unittest.TestCase):
    def setUp(self):
        self.config = Config()
        self.engine = EngineA(self.config)
        self.mc = make_mc(now=NOW)

    def test_maker_price_at_bid_or_bid_plus_tick(self):
        wide = make_book("0.955", "0.962", now=NOW)       # spread 0.007
        self.assertEqual(self.engine.price_for(wide, self.mc, "maker"), D("0.955"))
        tight = make_book("0.955", "0.958", now=NOW)      # spread 0.003
        self.assertEqual(self.engine.price_for(tight, self.mc, "maker"), D("0.956"))
        penny = make_book("0.955", "0.956", now=NOW)      # 1-tick spread: fall back to the bid
        self.assertEqual(self.engine.price_for(penny, self.mc, "maker"), D("0.955"))

    def test_aggressive_price_is_capped_below_the_ask(self):
        book = make_book("0.955", "0.962", now=NOW)
        self.assertEqual(self.engine.price_for(book, self.mc, "aggressive"), D("0.957"))
        narrow = make_book("0.955", "0.958", now=NOW)
        self.assertEqual(self.engine.price_for(narrow, self.mc, "aggressive"), D("0.957"), "min(bid+2t, ask-t)")
        self.assertEqual(self.engine.price_for(book, self.mc, "degraded"), D("0.957"))

    def test_band_and_net_return_bounds(self):
        low = make_book("0.928", "0.935", now=NOW)
        self.assertIsNone(self.engine.price_for(low, self.mc, "maker"), "below 0.930")
        edge = make_book("0.930", "0.936", now=NOW)
        self.assertEqual(self.engine.price_for(edge, self.mc, "maker"), D("0.930"))
        high = make_book("0.975", "0.979", now=NOW)
        self.assertEqual(self.engine.price_for(high, self.mc, "maker"), D("0.975"))
        too_high = make_book("0.976", "0.979", now=NOW)
        self.assertIsNone(self.engine.price_for(too_high, self.mc, "maker"))
        self.assertIsNone(self.engine.price_for(make_book("0.9995", "0.9996", now=NOW), self.mc, "maker"))
        strict = self.config.with_(maker_min_net_return=D("0.03"))
        self.assertIsNone(EngineA(strict).price_for(make_book("0.975", "0.979", now=NOW), self.mc, "maker"),
                          "2.56% to par is below a 3% hurdle")

    def test_tick_follows_the_venue_price_increment(self):
        mc = make_mc(now=NOW, instrument={"price_increment": "0.01"})
        book = make_book("0.95", "0.96", tick="0.01", now=NOW)
        self.assertEqual(self.engine.price_for(book, mc, "maker"), D("0.95"))
        self.assertEqual(self.engine.price_for(book, mc, "aggressive"), D("0.95"),
                         "ask - tick is under the bid: stay at the bid, never below it")
        crossing = make_book("0.95", "0.953", tick="0.01", now=NOW)
        self.assertEqual(self.engine.price_for(crossing, mc, "maker"), D("0.95"),
                         "bid + tick would cross: rest at the bid")


class TestEngineAMode(unittest.TestCase):
    def setUp(self):
        self.engine = EngineA(Config())

    def _rows(self, ages_hours, filled_flags):
        return [a_order(f"S{i}", NOW - timedelta(hours=age), filled="10" if filled else "0")
                for i, (age, filled) in enumerate(zip(ages_hours, filled_flags))]

    def test_fewer_than_three_samples_never_degrades(self):
        self.assertEqual(self.engine.mode(self._rows([1, 1], [False, False]), NOW), "maker")
        self.assertEqual(self.engine.mode([], NOW), "maker")

    def test_two_hour_fill_rate_under_20_percent_is_aggressive(self):
        rows = self._rows([1, 1, 1, 1], [False, False, False, False])
        self.assertEqual(self.engine.mode(rows, NOW), "aggressive")
        self.assertEqual(self.engine.mode(self._rows([1, 1, 1, 1, 1], [True, False, False, False, False]), NOW), "maker",
                         "exactly 20% is tolerated")

    def test_degraded_only_after_four_hours_of_trying(self):
        self.assertEqual(self.engine.mode(self._rows([3, 3, 3, 3], [False] * 4), NOW), "aggressive",
                         "three hours in: still only the 2h verdict")
        self.assertEqual(self.engine.mode(self._rows([5, 5, 5, 5], [False] * 4), NOW), "degraded")

        # One old filled order (gone 2.5h ago) plus four fresh unfilled ones:
        # 2h = 0 of 4 (aggressive), 4h = 1 of 5 = exactly 20% (not degraded).
        rows = self._rows([1, 1, 1, 1], [False] * 4)
        old = a_order("OLD", NOW - timedelta(hours=5), filled="10")
        old["closed_at"] = iso(NOW - timedelta(hours=2.5))
        rows.append(old)
        self.assertEqual(self.engine.mode(rows, NOW), "aggressive")

        # The same, but the old one also never filled: 4h = 0 of 5 after 5h of trying.
        rows[-1]["filled_qty"] = "0"
        self.assertEqual(self.engine.mode(rows, NOW), "degraded")

        # Two fresh fills clear the 2h window and the engine drops back to maker.
        rows[0]["filled_qty"], rows[1]["filled_qty"] = "10", "10"
        self.assertEqual(self.engine.mode(rows, NOW), "maker")

    def test_only_engine_a_opening_buys_count(self):
        rows = self._rows([1, 1, 1], [False] * 3)
        rows[0]["engine"] = "C"
        rows[1]["purpose"] = "close"
        rows[2]["side"] = "sell"
        self.assertEqual(self.engine.mode(rows, NOW), "maker")


class TestEngineAPlan(unittest.TestCase):
    def setUp(self):
        self.config = Config()
        self.engine = EngineA(self.config)

    def test_covers_up_to_24_candidates_with_sized_maker_buys(self):
        cands = many_candidates(30)
        plan = self.engine.plan(make_ctx(candidates=cands))
        self.assertEqual(plan.mode, "maker")
        # Same-cycle planned buys reserve the 7% day-new cap: 14 x $500 max.
        self.assertEqual(len(plan.orders), 14)
        first = plan.orders[0]
        self.assertEqual((first.side, first.engine, first.purpose, first.order_type, first.time_in_force),
                         ("buy", "A", "open", "limit", "gtc"))
        self.assertEqual(first.limit_price, D("0.950"))
        self.assertEqual(first.qty, D("526.31"), "floor(500 / 0.95) to 0.01 share")
        self.assertEqual(first.position_effect, "open")
        self.assertEqual({o.symbol for o in plan.orders}, {c.symbol for c in cands[:14]})

    def test_tight_spread_posts_bid_plus_tick(self):
        cands = many_candidates(2, spread="0.002")
        plan = self.engine.plan(make_ctx(candidates=cands))
        self.assertEqual([o.limit_price for o in plan.orders], [c.book.best_bid + D("0.001") for c in cands])

    def test_fewer_candidates_still_covered_and_noted(self):
        plan = self.engine.plan(make_ctx(candidates=many_candidates(9)))
        self.assertEqual(len(plan.orders), 9)
        self.assertTrue(any("coverage=0<9" in n for n in plan.notes))

    def test_existing_order_timeout_and_reprice(self):
        cand = many_candidates(1)[0]
        old = a_order(cand.symbol, NOW - timedelta(minutes=91), limit="0.940")
        plan = self.engine.plan(make_ctx(candidates=[cand], open_orders=[old]))
        self.assertEqual(len(plan.cancels), 1)
        self.assertEqual(plan.cancels[0].reason, "a_timeout_90m")
        self.assertEqual(plan.orders, [], "nothing re-posted until the cancel is confirmed")

        fresh = a_order(cand.symbol, NOW - timedelta(minutes=29), limit="0.940")
        plan = self.engine.plan(make_ctx(candidates=[cand], open_orders=[fresh]))
        self.assertEqual((plan.cancels, plan.orders), ([], []), "too young for 1800s repost interval")

        one_tick = a_order(cand.symbol, NOW - timedelta(minutes=31), limit="0.949")
        plan = self.engine.plan(make_ctx(candidates=[cand], open_orders=[one_tick]))
        self.assertEqual(plan.cancels, [], "1-tick gap below 2-tick threshold must not reprice")

        outbid = a_order(cand.symbol, NOW - timedelta(minutes=31), limit="0.948")
        plan = self.engine.plan(make_ctx(candidates=[cand], open_orders=[outbid]))
        self.assertEqual(plan.cancels[0].reason, "a_outbid_reprice")

        at_bid = a_order(cand.symbol, NOW - timedelta(minutes=31), limit="0.950")
        plan = self.engine.plan(make_ctx(candidates=[cand], open_orders=[at_bid]))
        self.assertEqual(plan.cancels, [])

    def test_skips_positions_blacklist_and_caps(self):
        cands = many_candidates(4)
        cands[0].blacklisted = True
        held = make_position(cands[1].symbol, event_key="evt_1")
        ctx = make_ctx(candidates=cands, positions=[held], blacklist={cands[0].symbol})
        plan = self.engine.plan(ctx)
        self.assertEqual([o.symbol for o in plan.orders], [cands[2].symbol, cands[3].symbol])

        spent = RiskSnapshot.fresh(EQ, new_exposure_today=D("6890"))
        plan = self.engine.plan(make_ctx(candidates=cands, blacklist={cands[0].symbol}, snap=spent))
        self.assertEqual([o.qty for o in plan.orders], [D("115.66")],
                         "110 dollars of day capacity is reserved by the first planned buy")
        blocked = RiskSnapshot.fresh(EQ, new_exposure_today=D("6999"))
        plan = self.engine.plan(make_ctx(candidates=cands, blacklist={cands[0].symbol}, snap=blocked))
        self.assertEqual(plan.orders, [], "one dollar of day capacity buys nothing")

    def test_no_entries_when_breaker_or_lock_says_so(self):
        cands = many_candidates(5)
        resting = [a_order(cands[0].symbol, NOW - timedelta(minutes=5)),
                   {**a_order(cands[1].symbol, NOW - timedelta(minutes=5)), "side": "sell"},
                   {**a_order(cands[2].symbol, NOW - timedelta(minutes=5)), "engine": "C"}]
        for dec in (decision(2), decision(3), decision(0, lock_profit=True),
                    decision(0, permanent_stop_now=True), decision(0, permanent_stop=True)):
            with self.subTest(decision=dec):
                plan = self.engine.plan(make_ctx(candidates=cands, dec=dec, open_orders=resting))
                self.assertEqual(plan.orders, [])
                self.assertEqual([c.client_order_id for c in plan.cancels],
                                 [resting[0]["client_order_id"]],
                                 "only the regular resting buy is cancelled, not sells/micro")
        halved = self.engine.plan(make_ctx(candidates=cands[:1], dec=decision(1)))
        self.assertEqual(halved.orders[0].qty, D("263.15"), "level 1 halves the size")

    def test_aggressive_mode_pricing_in_plan(self):
        rows = [a_order(f"X{i}", NOW - timedelta(minutes=30)) for i in range(4)]
        cands = many_candidates(2)
        plan = self.engine.plan(make_ctx(candidates=cands, recent_orders=rows))
        self.assertEqual(plan.mode, "aggressive")
        self.assertEqual([o.limit_price for o in plan.orders], [c.book.best_bid + D("0.002") for c in cands])
        self.assertIn("engine_a_mode=aggressive", plan.notes)


class TestEngineB(unittest.TestCase):
    def setUp(self):
        self.config = Config()
        self.engine = EngineB(self.config)

    def _pair(self, ask_yes="0.93", ask_no="0.055", yes_sizes=("1000", "800"), no_sizes=("1000", "800")):
        yes = make_candidate(NOW, symbol="WILL_X_YES.POLYMARKET", slug="will-x", outcome_label="Yes",
                             outcome_side="yes", bid=str(D(ask_yes) - D("0.002")), ask=ask_yes, mc=make_mc(
                                 symbol="WILL_X_YES.POLYMARKET", slug="will-x", outcome_label="Yes",
                                 outcome_side="yes", now=NOW),
                             book=make_book(str(D(ask_yes) - D("0.002")), ask_yes, now=NOW, ask_sizes=yes_sizes,
                                            bid_sizes=("1000", "800")))
        no = make_candidate(NOW, symbol="WILL_X_NO.POLYMARKET", slug="will-x", outcome_label="No",
                            outcome_side="no", bid=str(D(ask_no) - D("0.002")), ask=ask_no, mc=make_mc(
                                symbol="WILL_X_NO.POLYMARKET", slug="will-x", outcome_label="No",
                                outcome_side="no", now=NOW),
                            book=make_book(str(D(ask_no) - D("0.002")), ask_no, now=NOW, ask_sizes=no_sizes,
                                           bid_sizes=("1000", "800")))
        return yes, no

    def test_complement_buys_both_legs_when_net_space_is_at_least_half_a_percent(self):
        yes, no = self._pair()
        plan = self.engine.plan(make_ctx(candidates=[yes, no]))
        self.assertEqual(len(plan.orders), 2)
        legs = {o.symbol: o for o in plan.orders}
        self.assertEqual(legs["WILL_X_YES.POLYMARKET"].limit_price, D("0.93"))
        self.assertEqual(legs["WILL_X_NO.POLYMARKET"].limit_price, D("0.055"))
        self.assertEqual(legs["WILL_X_YES.POLYMARKET"].qty, D("322.58"), "300 dollars at 0.93")
        self.assertEqual(legs["WILL_X_YES.POLYMARKET"].qty, legs["WILL_X_NO.POLYMARKET"].qty)
        self.assertTrue(all(o.engine == "B" and o.purpose == "open" for o in plan.orders))

    def test_no_trade_when_the_sum_leaves_less_than_half_a_percent(self):
        yes, no = self._pair(ask_yes="0.948", ask_no="0.047")  # 0.995 gross, fees eat the rest
        self.assertEqual(self.engine.plan(make_ctx(candidates=[yes, no])).orders, [])

    def test_slippage_is_walked_before_deciding(self):
        yes, no = self._pair()
        thin = Book(token_id="t", bids=[Level(D("0.928"), D("1000"))],
                    asks=[Level(D("0.93"), D("5")), Level(D("0.96"), D("1000"))],
                    timestamp_ms=int(NOW.timestamp() * 1000), received_at=NOW, tick_size=D("0.001"))
        yes.book = thin
        plan = self.engine.plan(make_ctx(candidates=[yes, no]))
        self.assertEqual(plan.orders, [], "only 5 shares at the touch: the rest at 0.96 erases the edge")

    def test_complement_skips_busy_or_closed_legs(self):
        yes, no = self._pair()
        held = make_position("WILL_X_NO.POLYMARKET", cluster_key="event:evt_fed_jan")
        self.assertEqual(self.engine.plan(make_ctx(candidates=[yes, no], positions=[held])).orders, [])
        open_c = [a_order("WILL_X_YES.POLYMARKET", NOW)]
        self.assertEqual(self.engine.plan(make_ctx(candidates=[yes, no], open_orders=open_c)).orders, [])
        no.mc.gamma["resolutionStatus"] = "disputed"
        no.disputed = True
        self.assertEqual(self.engine.plan(make_ctx(candidates=[yes, no])).orders, [])

    def test_ladder_swap_when_a_more_likely_no_is_cheaper(self):
        def ladder(strike, symbol, ask):
            mc = make_mc(question=f"Will Bitcoin reach ${strike // 1000}K in December?", slug=f"btc-{strike}",
                         symbol=symbol, event_id=f"evt_btc_{strike}", now=NOW)
            mc.topic = Topic("crypto_price", "crypto:BTC", asset="BTC", strike=D(strike), touch_up=True,
                             ladder_key="BTC:True:ladder")
            return make_candidate(NOW, symbol=symbol, bid=str(D(ask) + D("0.01")), ask=str(ask), mc=mc)

        low = ladder(60000, "BTC_60K_NO.POLYMARKET", "0.95")
        high = ladder(70000, "BTC_70K_NO.POLYMARKET", "0.950")
        low.book = make_book("0.960", "0.965", now=NOW)       # we can sell the held one at 0.96
        high.book = make_book("0.948", "0.950", now=NOW)      # and buy the more likely one at 0.95
        held = make_position("BTC_60K_NO.POLYMARKET", qty="100", cluster_key="crypto:BTC", event_key="evt_btc_60000")
        plan = self.engine.plan(make_ctx(candidates=[low, high], positions=[held]))
        self.assertEqual([(o.symbol, o.side, o.limit_price, o.qty) for o in plan.orders],
                         [("BTC_60K_NO.POLYMARKET", "sell", D("0.960"), D("100")),
                          ("BTC_70K_NO.POLYMARKET", "buy", D("0.950"), D("100"))])
        high.book = make_book("0.955", "0.956", now=NOW)      # only 0.4c gap after fees: no swap
        plan = self.engine.plan(make_ctx(candidates=[low, high], positions=[held]))
        self.assertEqual(plan.orders, [])

    def test_daily_cap_and_risk_gate(self):
        yes, no = self._pair()
        self.assertEqual(self.engine.plan(make_ctx(candidates=[yes, no], b_trades_today=2)).orders, [])
        self.assertEqual(self.engine.plan(make_ctx(candidates=[yes, no], dec=decision(2))).orders, [])


class TestEngineC(unittest.TestCase):
    def setUp(self):
        self.config = Config()
        self.engine = EngineC(self.config)
        self.after = parse_iso("2026-12-29T18:00:00Z")

    def _deep(self, now, bid="0.975", ask="0.978"):
        return make_candidate(now, symbol="DEEP_NO.POLYMARKET", slug="deep", bid=bid, ask=ask, tte_hours=30,
                              book=make_book(bid, ask, now=now, bid_sizes=("5000", "4000", "3000")))

    def test_inactive_before_day3_or_when_quota_met(self):
        self.assertEqual(self.engine.plan(make_ctx(NOW, candidates=[self._deep(NOW)], window_fills=0)).orders, [])
        after = self.after
        self.assertEqual(self.engine.plan(make_ctx(after, candidates=[self._deep(after)], window_fills=12)).orders, [])
        self.assertEqual(self.engine.plan(make_ctx(after, candidates=[self._deep(after)], window_fills=2, local_fills=12)).orders, [])

    def test_buys_a_25_to_50_dollar_micro_position_when_short_of_fills(self):
        cand = self._deep(self.after)
        plan = self.engine.plan(make_ctx(self.after, candidates=[cand], window_fills=4))
        self.assertEqual(len(plan.orders), 1)
        order = plan.orders[0]
        self.assertEqual((order.engine, order.side, order.purpose, order.position_purpose), ("C", "buy", "open", "micro"))
        self.assertEqual(order.limit_price, D("0.978"))
        self.assertEqual(order.qty, D("51.12"))
        notional = order.qty * order.limit_price
        self.assertTrue(D("25") <= notional <= D("50"), notional)
        self.assertEqual(plan.mode, "micro")

    def test_closes_the_micro_position_next(self):
        cand = self._deep(self.after)
        micro = make_position("DEEP_NO.POLYMARKET", qty="51.12", purpose="micro", mark="0.975", max_mark="0.978")
        plan = self.engine.plan(make_ctx(self.after, candidates=[cand], positions=[micro], window_fills=5))
        self.assertEqual([(o.side, o.qty, o.limit_price, o.position_effect) for o in plan.orders],
                         [("sell", D("51.12"), D("0.975"), "close")])
        waiting = [a_order("DEEP_NO.POLYMARKET", self.after)]
        waiting[0]["engine"] = "C"
        self.assertEqual(self.engine.plan(make_ctx(self.after, candidates=[cand], open_orders=waiting, window_fills=4)).orders, [])

    def test_decoupled_from_profit_lock_and_breaker(self):
        cand = self._deep(self.after)
        plan = self.engine.plan(make_ctx(self.after, candidates=[cand], window_fills=4, dec=decision(0, lock_profit=True)))
        self.assertEqual(len(plan.orders), 1)
        plan = self.engine.plan(make_ctx(self.after, candidates=[cand], window_fills=4, dec=decision(3)))
        self.assertEqual(len(plan.orders), 1)

    def test_no_new_micro_buys_in_no_new_entry_or_flatten(self):
        for when in ("2027-01-02T21:30:00Z", "2027-01-02T22:15:00Z"):
            now = parse_iso(when)
            cand = self._deep(now)
            plan = self.engine.plan(make_ctx(now, candidates=[cand], window_fills=4))
            self.assertEqual(plan.orders, [], f"no Engine C buy at {when}")
            micro = make_position("DEEP_NO.POLYMARKET", qty="51.12", purpose="micro",
                                  mark="0.975", max_mark="0.978")
            plan = self.engine.plan(make_ctx(now, candidates=[cand], positions=[micro], window_fills=5))
            self.assertEqual([o.side for o in plan.orders], ["sell"],
                             "closing the micro position still runs")

    def test_only_ultra_high_probability_deep_books(self):
        low = self._deep(self.after, bid="0.96", ask="0.962")
        self.assertEqual(self.engine.plan(make_ctx(self.after, candidates=[low], window_fills=4)).orders, [])
        wide = self._deep(self.after, bid="0.975", ask="0.982")
        self.assertEqual(self.engine.plan(make_ctx(self.after, candidates=[wide], window_fills=4)).orders, [])
        thin = self._deep(self.after)
        thin.book = make_book("0.975", "0.978", now=self.after, bid_sizes=("100", "100", "100"))
        self.assertEqual(self.engine.plan(make_ctx(self.after, candidates=[thin], window_fills=4)).orders, [])
        near = self._deep(self.after)
        near.mc.gamma["endDate"] = iso(self.after + timedelta(hours=2))
        self.assertEqual(self.engine.plan(make_ctx(self.after, candidates=[near], window_fills=4)).orders, [])
        black = self._deep(self.after)
        self.assertEqual(self.engine.plan(make_ctx(self.after, candidates=[black], window_fills=4, blacklist={black.symbol})).orders, [])

    def test_prefers_the_deepest_book(self):
        deep = self._deep(self.after)
        shallow = make_candidate(self.after, symbol="SHALLOW_NO.POLYMARKET", slug="shallow", bid="0.975", ask="0.978",
                                 tte_hours=20, book=make_book("0.975", "0.978", now=self.after, bid_sizes=("2000", "1500", "1000")))
        plan = self.engine.plan(make_ctx(self.after, candidates=[shallow, deep], window_fills=4))
        self.assertEqual([o.symbol for o in plan.orders], ["DEEP_NO.POLYMARKET"])


if __name__ == "__main__":
    unittest.main()
