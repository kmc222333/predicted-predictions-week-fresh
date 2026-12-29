"""Six selection gates, position limits, circuit breakers and exits."""

from __future__ import annotations

import unittest
from datetime import timedelta
from decimal import Decimal

from bot import exits as ex
from bot import risk as rk
from bot.clock import iso, parse_iso
from bot.config import Config
from bot.market_data import Book, Level
from bot.num import D
from bot.risk import RiskManager, RiskSnapshot
from bot.selection import enrich, rank, run_gates, target_quantity
from tests.support.builders import make_book, make_candidate, make_mc, make_position

NOW = parse_iso("2026-12-27T10:00:00Z")
EQ = D("100000")


class TestSelectionGates(unittest.TestCase):
    def setUp(self):
        self.config = Config()

    def _code(self, cand) -> str | None:
        return run_gates(cand, self.config).reason

    def test_clean_candidate_passes_all_six_gates(self):
        report = run_gates(make_candidate(NOW), self.config)
        self.assertTrue(report.passed, report.failed)
        self.assertIsNone(report.gate)
        self.assertEqual(enrich(make_candidate(NOW)).tte_seconds, 48 * 3600)

    def test_gate_1_status(self):
        cases = {
            "G1_DISPUTED": dict(resolutionStatus="disputed"),
            "G1_INSTRUMENT_STATUS": dict(),
            "G1_RESOLUTION_STATUS": dict(),
            "G1_NOT_TRADABLE": dict(),
            "G1_GAMMA_STATUS": dict(closed=True),
            "G1_NOT_ACCEPTING": dict(acceptingOrders=False),
            "G1_NO_END_DATE": dict(endDate=""),
            "G1_EXPIRED": dict(endDate="2026-12-27T09:00:00Z"),
            "G1_TOO_FAR": dict(endDate="2027-01-20T00:00:00Z"),
        }
        for code, gamma in cases.items():
            with self.subTest(code=code):
                cand = make_candidate(NOW, **gamma)
                if code == "G1_INSTRUMENT_STATUS":
                    cand.mc.instrument["status"] = "frozen"
                elif code == "G1_RESOLUTION_STATUS":
                    cand.mc.instrument["resolution_status"] = "proposed"
                elif code == "G1_NOT_TRADABLE":
                    cand.mc.instrument["tradable"] = False
                cand = enrich(cand)
                self.assertEqual(self._code(cand), code)

    def test_gate_2_liquidity_and_volume(self):
        self.assertEqual(self._code(make_candidate(NOW, liquidityNum=49999.99)), "G2_LIQUIDITY")
        self.assertEqual(self._code(make_candidate(NOW, liquidityNum=50000, volume24hr=29999)), "G2_VOLUME")
        self.assertIsNone(self._code(make_candidate(NOW, liquidityNum=50000, volume24hr=30000)))
        string_numbers = make_candidate(NOW, liquidityNum=None, volume24hr=None)
        string_numbers.mc.gamma.pop("liquidityNum")
        string_numbers.mc.gamma["liquidity"] = "90000"
        string_numbers.mc.gamma["volume24hrClob"] = "40000"
        self.assertIsNone(self._code(enrich(string_numbers)), "string figures are accepted")

    def test_gate_3_book(self):
        self.assertEqual(self._code(make_candidate(NOW, bid="0.950", ask="0.963")), "G3_SPREAD")
        self.assertEqual(self._code(make_candidate(NOW, bid="0.950", ask="0.957")), "G3_SPREAD_HIGH_PROB")
        self.assertEqual(self._code(make_candidate(NOW, bid="0.929", ask="0.931")), "G3_OUT_OF_BAND")
        self.assertEqual(self._code(make_candidate(NOW, bid="0.976", ask="0.978")), "G3_OUT_OF_BAND")
        self.assertIsNone(self._code(make_candidate(NOW, bid="0.930", ask="0.936")))
        self.assertIsNone(self._code(make_candidate(NOW, bid="0.975", ask="0.979")))
        self.assertIsNone(self._code(make_candidate(NOW, bid="0.950", ask="0.956")))
        stale = make_candidate(NOW)
        stale.book.timestamp_ms -= 91_000
        self.assertEqual(self._code(stale), "G3_BOOK_INVALID")
        empty = make_candidate(NOW)
        empty.book.asks = []
        self.assertEqual(self._code(empty), "G3_BOOK_INVALID")
        crossed = make_candidate(NOW)
        crossed.book.bids = [Level(D("0.97"), D("10"))]
        self.assertEqual(self._code(crossed), "G3_BOOK_INVALID")

    def test_gate_4_exit_depth_needs_three_times_the_position(self):
        # default make_book has bids 0.955..0.952: all 4 levels (2000+1500+1000+800 = 5300) are within 1c
        self.assertIsNone(self._code(make_candidate(NOW, target_qty="1766.66")), "exactly within 3x 1c band")
        self.assertEqual(self._code(make_candidate(NOW, target_qty="1766.67")), "G4_EXIT_DEPTH")
        self.assertEqual(self._code(make_candidate(NOW, target_qty="0")), "G4_EXIT_DEPTH")
        # Fine 0.001-tick ladder: top-3 is only 300 (< 3x500), but 1-cent band [0.945, 0.955] has 1600 (>= 3x500).
        fine_bids = [Level(D("0.944"), D("5000"))] + [Level(D("0.945") + D("0.001") * i, D("100")) for i in range(11)]
        fine_bids[-1] = Level(D("0.955"), D("100"))
        fine_bids[-2] = Level(D("0.954"), D("100"))
        fine_bids[-3] = Level(D("0.953"), D("100"))
        fine_bids[1] = Level(D("0.945"), D("600"))
        fine_book = Book(token_id="t", bids=fine_bids, asks=[Level(D("0.958"), D("1000"))],
                         timestamp_ms=int(NOW.timestamp() * 1000), received_at=NOW, tick_size=D("0.001"))
        self.assertEqual(fine_book.top_depth("bid", 3), D("300"))
        self.assertEqual(fine_book.band_depth("bid", D("0.010")), D("1600"))
        self.assertIsNone(self._code(make_candidate(NOW, book=fine_book, target_qty="500")))
        # Depth strictly outside the 1-cent band (0.944) must NOT count.
        self.assertEqual(self._code(make_candidate(NOW, book=fine_book, target_qty="534")), "G4_EXIT_DEPTH")

    def test_gate_5_exclusions(self):
        black = make_candidate(NOW)
        black.blacklisted = True
        self.assertEqual(self._code(black), "G5_BLACKLISTED")
        sports = make_candidate(NOW, question="Lakers vs. Celtics: Lakers ML", mc=make_mc(
            question="Lakers vs. Celtics: Lakers ML", symbol="LAL_LAL_BOS_2026_NO.POLYMARKET", now=NOW))
        self.assertEqual(sports.mc.topic.kind, "sports_game")
        self.assertEqual(self._code(sports), "G5_SPORTS_LIVE")
        subjective = make_candidate(NOW, mc=make_mc(question="Will the Chair say 'recission' in the speech?",
                                                    symbol="CHAIR_SAYS_X_NO.POLYMARKET", now=NOW))
        self.assertEqual(self._code(subjective), "G5_SUBJECTIVE")
        cliff = make_candidate(NOW, tte_hours=2, bid="0.970", ask="0.974")
        self.assertEqual(self._code(cliff), "G5_EXPIRY_CLIFF")
        near_but_pinned = make_candidate(NOW, tte_hours=2, bid="0.985", ask="0.986")
        self.assertEqual(self._code(near_but_pinned), "G3_OUT_OF_BAND")
        near_but_pinned_in_band = make_candidate(NOW, tte_hours=2, bid="0.975", ask="0.976")
        self.assertEqual(self._code(near_but_pinned_in_band), "G5_EXPIRY_CLIFF")
        season = make_candidate(NOW, mc=make_mc(question="Will Manchester United win the 2026-27 EPL Championship?",
                                                symbol="MANCHESTER_UNITED_EPL_NO.POLYMARKET", now=NOW))
        self.assertEqual(season.mc.topic.kind, "sports_futures")
        self.assertIsNone(self._code(season))

    def test_gate_6_stability_and_crypto_z(self):
        self.assertEqual(self._code(make_candidate(NOW, oneDayPriceChange=0.026)), "G6_DAY_CHANGE")
        self.assertEqual(self._code(make_candidate(NOW, oneDayPriceChange=-0.03)), "G6_DAY_CHANGE")
        self.assertIsNone(self._code(make_candidate(NOW, oneDayPriceChange=-0.025)))
        def crypto(z, tte_hours=48):
            mc = make_mc(question="Will Bitcoin reach $60,000 in December?", slug="will-bitcoin-reach-60k-in-december-2026",
                         symbol="WILL_BITCOIN_REACH_60K_IN_DECEMBER_2026_NO.POLYMARKET", now=NOW,
                         gamma={"endDate": iso(NOW + timedelta(hours=tte_hours))})
            cand = make_candidate(NOW, mc=mc, z=z)
            cand.spot = D("49120")
            return cand

        self.assertEqual(self._code(crypto(2.0)), "G6_CRYPTO_Z")
        self.assertEqual(self._code(crypto(None)), "G6_CRYPTO_NO_SIGNAL")
        self.assertEqual(self._code(crypto(4.0)), "G6_CRYPTO_WRONG_SIDE",
                         "NO contract is not the pinned side when the strike is far below spot")
        pinned = crypto(-4.0)
        self.assertIsNone(self._code(pinned))
        self.assertEqual(pinned.mc.cluster_key, "crypto:BTC")
        self.assertEqual(self._code(crypto(-4.0, tte_hours=0.1)), "G5_EXPIRY_CLIFF", "the cliff rule fires first")
        near_expiry_pinned = crypto(-4.0, tte_hours=0.1)
        near_expiry_pinned.book = make_book("0.975", "0.976", now=NOW)
        self.assertEqual(self._code(near_expiry_pinned), "G5_EXPIRY_CLIFF")
        # Relaxed cliff_bid still hits crypto minimum TTE guard in G6.
        self.config = self.config.with_(cliff_bid=D("0.975"))
        self.assertEqual(self._code(near_expiry_pinned), "G6_CRYPTO_TTE")
        self.config = Config()

    def test_ranking_prefers_nearest_expiry_then_tightest_spread(self):
        far = make_candidate(NOW, symbol="FAR_NO.POLYMARKET", slug="far", tte_hours=120, bid="0.95", ask="0.951")
        near_wide = make_candidate(NOW, symbol="NEARWIDE_NO.POLYMARKET", slug="near-wide", tte_hours=20, bid="0.95", ask="0.959")
        near_tight = make_candidate(NOW, symbol="NEARTIGHT_NO.POLYMARKET", slug="near-tight", tte_hours=30, bid="0.95", ask="0.952")
        same = make_candidate(NOW, symbol="NEARTIGHT2_NO.POLYMARKET", slug="near-tight2", tte_hours=30, bid="0.95", ask="0.952",
                              liquidityNum=10)
        ordered = rank([far, same, near_tight, near_wide], self.config)
        self.assertEqual([c.symbol for c in ordered], ["NEARWIDE_NO.POLYMARKET", "NEARTIGHT_NO.POLYMARKET",
                                                        "NEARTIGHT2_NO.POLYMARKET", "FAR_NO.POLYMARKET"],
                         "nearest expiry first inside the <= 4 day bucket, then liquidity as tie-break")

    def test_target_quantity_rounds_down_to_increment(self):
        self.assertEqual(target_quantity(EQ, D("0.955"), D("0.005"), D("0.01"), D("5")), D("523.56"))
        self.assertEqual(target_quantity(EQ, D("0.955"), D("0.00001"), D("0.01"), D("5")), D("0"))
        self.assertEqual(target_quantity(EQ, D("0"), D("0.005"), D("0.01"), D("5")), D("0"))


class TestRisk(unittest.TestCase):
    def setUp(self):
        self.config = Config()
        self.rm = RiskManager(self.config)
        self.snap = RiskSnapshot.fresh(EQ)

    def test_limits_scale_after_one_tier3(self):
        std, after = self.rm.limits_for(0), self.rm.limits_for(1)
        self.assertEqual((std.per_contract, std.per_event, std.per_cluster, std.total, std.per_day_new),
                         (D("0.005"), D("0.005"), D("0.010"), D("0.14"), D("0.07")))
        self.assertEqual((after.per_contract, after.total), (D("0.003"), D("0.05")))

    def test_max_notional_picks_the_binding_cap(self):
        allowed, binding = self.rm.max_notional(self.snap, [], symbol="A", event_key="e", cluster_key="c")
        self.assertEqual((allowed, binding), (D("500"), "contract"), "the 0.50% contract cap binds first")
        same = [make_position("A", qty="200")]
        self.assertEqual(self.rm.max_notional(self.snap, same, symbol="A", event_key="e", cluster_key="c")[0], D("309"))
        same_event = [make_position("B", qty="400", event_key="e")]
        self.assertEqual(self.rm.max_notional(self.snap, same_event, symbol="A", event_key="e", cluster_key="c")[0], D("118"),
                         "400 shares @ 0.955 = 382 used of the 500 event cap")
        same_cluster = [make_position("C", qty="650", event_key="e2", cluster_key="c")]
        self.assertEqual(self.rm.max_notional(self.snap, same_cluster, symbol="A", event_key="e", cluster_key="c")[0],
                         D("379.25"), "650 shares @ 0.955 = 620.75 used of the 1000 cluster cap")
        total = [make_position(f"S{i}", qty="1100", event_key=f"e{i}", cluster_key=f"c{i}") for i in range(14)]
        self.assertEqual(self.rm.max_notional(self.snap, total, symbol="A", event_key="e", cluster_key="c")[1], "total")
        day = RiskSnapshot.fresh(EQ, new_exposure_today=D("6995"))
        self.assertEqual(self.rm.max_notional(day, [], symbol="A", event_key="e", cluster_key="c"), (D("5"), "day"))
        self.assertEqual(self.rm.max_notional(day, [], symbol="A", event_key="e", cluster_key="c", skip_day_cap=True), (D("500"), "contract"))
        halved = self.rm.max_notional(self.snap, [], symbol="A", event_key="e", cluster_key="c", size_multiplier=D("0.5"))
        self.assertEqual(halved[0], D("250"))
        self.assertEqual(self.rm.max_notional(self.snap, total + total[:3], symbol="A", event_key="e", cluster_key="c"), (D("0"), "total"))

    def test_open_orders_reserve_exposure_and_day_capacity(self):
        resting = [{"symbol": "A", "side": "buy", "qty": "400", "filled_qty": "0",
                    "limit_price": "0.95", "event_key": "e", "cluster_key": "c",
                    "created_at": "2026-12-27T10:00:00.000Z"}]
        allowed, binding = self.rm.max_notional(self.snap, [], symbol="A", event_key="e",
                                                cluster_key="c", open_orders=resting)
        self.assertEqual(allowed, D("120"), "400 resting @0.95 = 380 of the 500 contract cap")
        # Day cap: 6700 filled today + 380 resting today leaves 7000-7080 < 0.
        snap = RiskSnapshot.fresh(EQ, new_exposure_today=D("6700"))
        allowed, binding = self.rm.max_notional(snap, [], symbol="B", event_key="e2",
                                                cluster_key="c2", open_orders=resting)
        self.assertEqual((allowed, binding), (D("0"), "day"))
        # A resting sell and an Engine C micro buy reserve nothing.
        others = [{"symbol": "A", "side": "sell", "qty": "400", "limit_price": "0.95"},
                  {"symbol": "A", "side": "buy", "engine": "C", "qty": "400", "limit_price": "0.95"}]
        allowed, _ = self.rm.max_notional(self.snap, [], symbol="A", event_key="e",
                                          cluster_key="c", open_orders=others)
        self.assertEqual(allowed, D("500"))

    def test_breaker_thresholds(self):
        f = RiskManager.level_for
        self.assertEqual(f(D("-0.00079")), 0)
        self.assertEqual(f(D("-0.0008")), 1)
        self.assertEqual(f(D("-0.00149")), 1)
        self.assertEqual(f(D("-0.0015")), 2)
        self.assertEqual(f(D("-0.00219")), 2)
        self.assertEqual(f(D("-0.0022")), 3)
        self.assertEqual(f(D("0.0005")), 0)

    def _snap_with(self, **kw):
        base = dict(equity=EQ, day_open_equity=EQ, realized_today=D(0), high_equity=EQ, peak_equity=EQ,
                    tier3_count=0, permanent_stop=False, locked=False, breaker_level=0, halted=False,
                    new_exposure_today=D(0))
        base.update(kw)
        return RiskSnapshot(**base)

    def test_baseline_ignores_entry_spread(self):
        # Taker fill at 0.98 with the bid at 0.94: 5000 shares would show a $200
        # "loss" against the fill price, enough for level 2.  Against the fill-time
        # bid the position is flat and nothing trips.
        pos = make_position(qty="5000", avg_cost="0.98", baseline="0.94", mark="0.94")
        decision = self.rm.evaluate(self._snap_with(), [pos])
        self.assertEqual(decision.baseline_change, D("0"))
        self.assertEqual(decision.level, 0)
        moved = make_position(qty="5000", avg_cost="0.98", baseline="0.94", mark="0.92")
        decision = self.rm.evaluate(self._snap_with(), [moved])
        self.assertEqual(decision.baseline_change, D("-100"))
        self.assertEqual(decision.level, 1, "-100/100000 = -0.10%")
        self.assertEqual(decision.size_multiplier, D("0.5"))

    def test_levels_ratchet_and_tier3_counts_once_per_day(self):
        snap = self._snap_with(realized_today=D("-160"))
        decision = self.rm.evaluate(snap, [])
        self.assertEqual(decision.level, 2)
        self.assertEqual(decision.stop_override, D("0.025"))
        self.assertFalse(decision.tier3_triggered)
        self.assertFalse(decision.new_entries_allowed)
        deeper = self.rm.evaluate(self._snap_with(realized_today=D("-230"), breaker_level=2), [])
        self.assertEqual(deeper.level, 3)
        self.assertTrue(deeper.tier3_triggered)
        again = self.rm.evaluate(self._snap_with(realized_today=D("-300"), breaker_level=3, halted=True), [])
        self.assertTrue(again.level == 3 and not again.tier3_triggered, "one trigger per day")
        recovered = self.rm.evaluate(self._snap_with(realized_today=D("50"), breaker_level=2), [])
        self.assertEqual(recovered.level, 2, "the level never falls within the day")

    def test_hard_floor_on_raw_equity(self):
        decision = self.rm.evaluate(self._snap_with(equity=D("99640")), [])
        self.assertTrue(decision.hard_floor_hit)
        self.assertEqual(decision.level, 3)
        self.assertTrue(decision.tier3_triggered)
        just_above = self.rm.evaluate(self._snap_with(equity=D("99651")), [])
        self.assertFalse(just_above.hard_floor_hit)

    def test_permanent_stop(self):
        dd = self.rm.evaluate(self._snap_with(equity=D("99549"), peak_equity=EQ), [])
        self.assertTrue(dd.permanent_stop_now)
        second = self.rm.evaluate(self._snap_with(realized_today=D("-300"), tier3_count=1), [])
        self.assertTrue(second.permanent_stop_now, "a second tier-3 day stops regular entries for good")
        first = self.rm.evaluate(self._snap_with(realized_today=D("-300"), tier3_count=0), [])
        self.assertFalse(first.permanent_stop_now)
        # Persisted stop survives the day rollover: breaker resets, entries stay off.
        nxt = self.rm.evaluate(self._snap_with(equity=D("99540"), day_open_equity=D("99540"),
                                               tier3_count=2, permanent_stop=True, breaker_level=0), [])
        self.assertFalse(nxt.permanent_stop_now)
        self.assertTrue(nxt.permanent_stop)
        self.assertFalse(nxt.new_entries_allowed, "permanent stop must not reset overnight")

    def test_profit_lock_and_engine_c_independence(self):
        snap = self._snap_with(equity=D("100110"), high_equity=D("100200"))
        decision = self.rm.evaluate(snap, [])
        self.assertTrue(decision.lock_profit, "+0.20% then back 0.09%")
        self.assertFalse(decision.new_entries_allowed)
        small_gain = self._snap_with(equity=D("100140"), high_equity=D("100170"))
        self.assertFalse(self.rm.evaluate(small_gain, []).lock_profit, "gain below 0.18% never locks")
        shallow = self._snap_with(equity=D("100150"), high_equity=D("100200"))
        self.assertFalse(self.rm.evaluate(shallow, []).lock_profit, "retrace below 0.06% does not lock")
        already = self._snap_with(equity=D("100100"), high_equity=D("100200"), locked=True)
        self.assertFalse(self.rm.evaluate(already, []).lock_profit)

    def test_exposures_and_micro_positions(self):
        positions = [make_position("A", qty="10"), make_position("B", qty="20", event_key="e2", cluster_key="c2"),
                     make_position("M", qty="5", purpose="micro")]
        ex = self.rm.exposures(positions)
        self.assertEqual(ex["total"], D("10") * D("0.955") + D("20") * D("0.955"))
        self.assertEqual(ex["contract"], {"A": D("9.55"), "B": D("19.10")})
        self.assertEqual(ex["event"], {"evt_fed_jan": D("9.55"), "e2": D("19.10")})
        self.assertEqual(ex["cluster"], {"event:evt_fed_jan": D("9.55"), "c2": D("19.10")})


class TestExits(unittest.TestCase):
    def setUp(self):
        self.config = Config()

    def test_r2_stop_and_retrace(self):
        pos = make_position(baseline="0.95", max_mark="0.96", mark="0.90")
        signal = ex.evaluate(pos, None, NOW, self.config, tte_seconds=48 * 3600)
        self.assertEqual((signal.rule, signal.blacklist), (ex.R2_STOP, True))
        self.assertIsNone(ex.evaluate(make_position(baseline="0.95", max_mark="0.95", mark="0.93"), None, NOW,
                                      self.config, tte_seconds=48 * 3600), "2c under baseline: neither rule fires")
        edge = ex.evaluate(make_position(baseline="0.95", max_mark="0.95", mark="0.91"), None, NOW, self.config,
                           tte_seconds=48 * 3600)
        self.assertEqual(edge.rule, ex.R2_STOP, "touching the stop fires")
        retrace = ex.evaluate(make_position(baseline="0.93", max_mark="0.97", mark="0.935"), None, NOW, self.config,
                              tte_seconds=48 * 3600)
        self.assertEqual(retrace.rule, ex.R2_RETRACE)
        self.assertIsNone(ex.evaluate(make_position(baseline="0.93", max_mark="0.97", mark="0.936"), None, NOW,
                                      self.config, tte_seconds=48 * 3600))

    def test_r2_crypto_z_dispute_and_depth(self):
        pos = make_position(cluster_key="crypto:BTC", mark="0.96", max_mark="0.96")
        self.assertEqual(ex.evaluate(pos, None, NOW, self.config, z=2.0, tte_seconds=48 * 3600).rule, ex.R2_Z)
        self.assertIsNone(ex.evaluate(pos, None, NOW, self.config, z=2.5, tte_seconds=48 * 3600))
        self.assertIsNone(ex.evaluate(pos, None, NOW, self.config, z=None, tte_seconds=48 * 3600))
        self.assertEqual(ex.evaluate(pos, None, NOW, self.config, z=9.0, disputed=True).rule, ex.R2_DISPUTED)
        disputed_no_mark = ex.evaluate(pos, None, NOW, self.config, disputed=True)
        self.assertEqual(disputed_no_mark.rule, ex.R2_DISPUTED)
        generic = make_position(mark="0.96", max_mark="0.96")
        self.assertIsNone(ex.evaluate(generic, None, NOW, self.config, z=1.0, tte_seconds=48 * 3600),
                          "z only guards crypto positions")
        thin = Book(token_id="t", bids=[Level(D("0.95"), D("100"))], asks=[Level(D("0.96"), D("100"))],
                    timestamp_ms=int(NOW.timestamp() * 1000), received_at=NOW)
        big = make_position(qty="500", mark="0.95", max_mark="0.95")
        self.assertNotIn("R2_DEPTH", ex.PROTECTIVE)
        self.assertIsNone(ex.evaluate(big, thin, NOW, self.config, tte_seconds=48 * 3600),
                          "R2_DEPTH taker exit removed: thin bid book must not force-sell")
        deep = make_book("0.95", "0.96", now=NOW, bid_sizes=("2000", "1500", "1000"))
        self.assertIsNone(ex.evaluate(big, deep, NOW, self.config, tte_seconds=48 * 3600))

    def test_r2_uses_fresh_bid_else_venue_mark(self):
        pos = make_position(baseline="0.95", max_mark="0.96", mark="0.90")
        fresh = make_book("0.955", "0.96", now=NOW)
        self.assertIsNone(ex.evaluate(pos, fresh, NOW, self.config, tte_seconds=48 * 3600), "fresh bid overrides the stale mark")
        stale = make_book("0.955", "0.96", now=NOW, age_seconds=600)
        self.assertEqual(ex.evaluate(pos, stale, NOW, self.config, tte_seconds=48 * 3600).rule, ex.R2_STOP)
        no_mark = make_position(mark="0.90")
        no_mark.mark = None
        self.assertIsNone(ex.evaluate(no_mark, None, NOW, self.config), "without a mark nothing can fire")

    def test_r3_lock_and_stop_override(self):
        pos = make_position(baseline="0.95", max_mark="0.995", mark="0.995")
        signal = ex.evaluate(pos, None, NOW, self.config, tte_seconds=13 * 3600)
        self.assertEqual((signal.rule, signal.blacklist), (ex.R3_LOCK, False))
        self.assertIsNone(ex.evaluate(pos, None, NOW, self.config, tte_seconds=11 * 3600))
        self.assertIsNone(ex.evaluate(make_position(baseline="0.95", max_mark="0.994", mark="0.994"), None, NOW,
                                      self.config, tte_seconds=48 * 3600))
        self.assertIsNone(ex.evaluate(pos, None, NOW, self.config, tte_seconds=None))
        tight = make_position(baseline="0.95", max_mark="0.95", mark="0.92")
        self.assertEqual(ex.evaluate(tight, None, NOW, self.config, tte_seconds=48 * 3600, stop_override=D("0.025")).rule,
                         ex.R2_STOP, "level 2 tightens the stop to 2.5c")
        self.assertIsNone(ex.evaluate(tight, None, NOW, self.config, tte_seconds=48 * 3600), "default 4c stop not hit")

    def test_r4_flatten_rules(self):
        flatten_time = parse_iso("2027-01-02T22:10:00Z")
        self.assertTrue(ex.must_flatten(D("0.99"), flatten_time, self.config, tte_seconds=3 * 3600), "resolves after the window ends")
        self.assertFalse(ex.must_flatten(D("0.995"), flatten_time, self.config, tte_seconds=3600), "pinned and resolves in window")
        self.assertTrue(ex.must_flatten(D("0.994"), flatten_time, self.config, tte_seconds=3600))
        self.assertTrue(ex.must_flatten(None, flatten_time, self.config, tte_seconds=3600))
        self.assertTrue(ex.must_flatten(D("0.999"), flatten_time, self.config, tte_seconds=None))
        self.assertFalse(ex.must_flatten(D("0.99"), parse_iso("2027-01-02T21:59:59Z"), self.config, tte_seconds=3600))
        self.assertTrue(ex.must_flatten(D("0.99"), parse_iso("2027-01-02T22:45:00Z"), self.config, tte_seconds=3600),
                        "FLATTEN_RETRY keeps closing")
        self.assertFalse(ex.must_flatten(D("0.99"), NOW, self.config, tte_seconds=3600))


if __name__ == "__main__":
    unittest.main()
