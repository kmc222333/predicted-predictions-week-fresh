"""Order books, depth walking, concurrent fetches and the four-level map."""

from __future__ import annotations

import json
import math
import statistics
import threading
import unittest
from decimal import Decimal
from pathlib import Path

from bot import crypto_signal as cs
from bot import fees
from bot import mapping as mp
from bot import market_data as md
from bot.clock import SimClock, parse_iso
from bot.config import Config
from bot.market_data import Book, Level, MarketDataClient, parse_clob_book
from bot.num import D
from tests.support.fake_transport import FakeTransport, ok

NOW = parse_iso("2026-12-27T10:00:00Z")
NOW_MS = int(NOW.timestamp() * 1000)

# Shape exactly as Polymarket's CLOB answers: asks DESCENDING, bids ascending.
RAW_BOOK = {
    "market": "0xcond",
    "asset_id": "token-1",
    "timestamp": NOW_MS - 2000,
    "hash": "abc",
    "min_order_size": "5",
    "tick_size": "0.001",
    "neg_risk": False,
    "bids": [{"price": "0.900", "size": "10"}, {"price": "0.950", "size": "200"},
             {"price": "0.954", "size": "120"}, {"price": "0.954", "size": "30"}],
    "asks": [{"price": "0.999", "size": "5"}, {"price": "0.970", "size": "50"},
             {"price": "0.960", "size": "80"}, {"price": "0.959", "size": "25"}],
}


class TestBook(unittest.TestCase):
    def setUp(self):
        self.book = parse_clob_book(RAW_BOOK, now=NOW, token_id="token-1")

    def test_best_prices_use_min_ask_and_max_bid_regardless_of_order(self):
        self.assertEqual(self.book.best_ask, Decimal("0.959"), "min(asks), not asks[0]=0.999")
        self.assertEqual(self.book.best_bid, Decimal("0.954"), "max(bids)")
        self.assertEqual(self.book.spread, Decimal("0.005"))
        self.assertEqual([l.price for l in self.book.asks], [D("0.959"), D("0.960"), D("0.970"), D("0.999")])
        self.assertEqual([l.price for l in self.book.bids], [D("0.900"), D("0.950"), D("0.954")])
        self.assertEqual(self.book.bids[-1].size, Decimal("150"), "duplicate price levels are merged")
        self.assertEqual(self.book.tick_size, Decimal("0.001"))
        self.assertEqual(self.book.min_order_size, Decimal("5"))

    def test_age_and_validity(self):
        self.assertAlmostEqual(self.book.age_seconds(NOW), 2.0)
        self.assertTrue(self.book.is_valid(NOW, 90))
        stale = parse_clob_book({**RAW_BOOK, "timestamp": NOW_MS - 91_000}, now=NOW)
        self.assertFalse(stale.is_valid(NOW, 90))
        boundary = parse_clob_book({**RAW_BOOK, "timestamp": NOW_MS - 90_000}, now=NOW)
        self.assertTrue(boundary.is_valid(NOW, 90))
        future = parse_clob_book({**RAW_BOOK, "timestamp": NOW_MS + 10_000}, now=NOW)
        self.assertTrue(future.is_valid(NOW, 90), "batch-late book stamped after tick start")
        skewed = parse_clob_book({**RAW_BOOK, "timestamp": NOW_MS + 61_000}, now=NOW)
        self.assertFalse(skewed.is_valid(NOW, 90), "beyond -60s skew is not a real book")
        crossed = parse_clob_book({**RAW_BOOK, "bids": [{"price": "0.96", "size": "1"}]}, now=NOW)
        self.assertFalse(crossed.is_valid(NOW, 90))
        no_asks = parse_clob_book({**RAW_BOOK, "asks": []}, now=NOW)
        self.assertFalse(no_asks.is_valid(NOW, 90))
        self.assertIsNone(no_asks.spread)
        no_bid = parse_clob_book({**RAW_BOOK, "bids": []}, now=NOW)
        self.assertIsNone(no_bid.best_bid)
        self.assertFalse(no_bid.is_valid(NOW, 90))
        over_one = parse_clob_book({**RAW_BOOK, "asks": [{"price": "1.2", "size": "1"}]}, now=NOW)
        self.assertFalse(over_one.is_valid(NOW, 90), "prices above $1 are not a book")

    def test_missing_timestamp_falls_back_to_receive_time(self):
        raw = {k: v for k, v in RAW_BOOK.items() if k != "timestamp"}
        book = parse_clob_book(raw, now=NOW)
        self.assertEqual(book.age_seconds(NOW), 0.0)
        self.assertTrue(book.is_valid(NOW, 90))
        no_stamp_no_receive = Book(token_id="t")
        self.assertEqual(no_stamp_no_receive.age_seconds(NOW), math.inf)

    def test_invalid_levels_are_dropped_not_guessed(self):
        raw = {"bids": [{"price": "abc", "size": "1"}, {"price": "0.5"}, {"price": "0.4", "size": "-1"},
                        {"price": "0.3", "size": "7"}, "junk", None],
               "asks": [{"price": "0.6", "size": "3"}, {"price": "NaN", "size": "3"},
                        {"price": "0.7", "size": "0"}]}
        book = parse_clob_book(raw, now=NOW)
        self.assertEqual([(str(l.price), str(l.size)) for l in book.bids], [("0.3", "7")])
        self.assertEqual([(str(l.price), str(l.size)) for l in book.asks], [("0.6", "3")])
        with self.assertRaises(ValueError):
            parse_clob_book([1, 2], now=NOW)

    def test_top_depth_counts_first_n_levels_only(self):
        self.assertEqual(self.book.top_depth("bid", 3), Decimal("360"))
        self.assertEqual(self.book.top_depth("bid", 1), Decimal("150"), "best bid level first")
        self.assertEqual(self.book.top_depth("bid", 2), Decimal("350"))
        self.assertEqual(self.book.top_depth("bid", 10), Decimal("360"))
        self.assertEqual(self.book.top_depth("ask", 2), Decimal("105"))

    def test_band_depth_counts_levels_within_one_cent_of_touch(self):
        # best_bid = 0.954: 1-cent band is [0.944, 0.954] -> 150 + 200 = 350 (0.900 excluded)
        self.assertEqual(self.book.band_depth("bid", D("0.010")), Decimal("350"))
        self.assertEqual(self.book.band_depth("bid"), Decimal("350"))
        # best_ask = 0.959: 1-cent band is [0.959, 0.969] -> 25 + 80 = 105 (0.970 excluded)
        self.assertEqual(self.book.band_depth("ask", D("0.010")), Decimal("105"))
        # Fine 0.001-tick ladder with 12 levels inside [0.944, 0.954] and 1 outside at 0.943.
        fine_bids = [Level(D("0.943"), D("9999"))] + [Level(D("0.944") + D("0.001") * i, D("100")) for i in range(11)]
        fine = Book(token_id="fine", bids=fine_bids, asks=[Level(D("0.955"), D("100"))])
        self.assertEqual(fine.top_depth("bid", 3), Decimal("300"))
        self.assertEqual(fine.band_depth("bid", D("0.010")), Decimal("1100"))
        self.assertEqual(Book(token_id="empty").band_depth("bid"), Decimal("0"))
        self.assertEqual(Book(token_id="empty").band_depth("ask"), Decimal("0"))

    def test_depth_walk_buy_and_sell(self):
        walk = self.book.depth_walk("buy", D("100"))
        self.assertEqual(walk.filled, Decimal("100"))
        self.assertEqual(walk.unfilled, Decimal("0"))
        self.assertEqual(walk.levels, 2)
        # 25 @ 0.959 + 75 @ 0.960
        self.assertEqual(walk.vwap, (D("25") * D("0.959") + D("75") * D("0.960")) / D("100"))
        self.assertEqual(walk.vwap - self.book.best_ask, Decimal("0.00075"), "slippage vs the touch")

        partial = self.book.depth_walk("buy", D("1000"))
        self.assertEqual(partial.filled, Decimal("160"))
        self.assertEqual(partial.unfilled, Decimal("840"))
        self.assertFalse(partial.complete)

        # sells hit the best bid first: 150 @ 0.954, then 180 @ 0.950 (two levels)
        sell = self.book.depth_walk("sell", D("330"))
        self.assertEqual((sell.filled, sell.unfilled, sell.levels), (Decimal("330"), Decimal("0"), 2))
        self.assertEqual(sell.vwap, (D("150") * D("0.954") + D("180") * D("0.95")) / D("330"))
        self.assertLess(sell.vwap, self.book.best_bid, "selling walks down the bids")

        whole = self.book.depth_walk("sell", D("360"))
        self.assertEqual((whole.filled, whole.levels), (Decimal("360"), 3))
        self.assertEqual(whole.vwap, (D("150") * D("0.954") + D("200") * D("0.95") + D("10") * D("0.9")) / D("360"))

        too_big = self.book.depth_walk("sell", D("400"))
        self.assertEqual((too_big.filled, too_big.unfilled), (Decimal("360"), Decimal("40")))

        nothing = Book(token_id="x").depth_walk("buy", D("5"))
        self.assertIsNone(nothing.vwap)
        self.assertEqual(nothing.unfilled, Decimal("5"))

    def test_price_for_fill(self):
        self.assertEqual(self.book.price_for_fill("buy", D("30")), Decimal("0.960"))
        self.assertEqual(self.book.price_for_fill("buy", D("25")), Decimal("0.959"))
        self.assertEqual(self.book.price_for_fill("sell", D("160")), Decimal("0.950"))
        self.assertEqual(self.book.price_for_fill("sell", D("360")), Decimal("0.900"))
        self.assertIsNone(self.book.price_for_fill("sell", D("361")))
        self.assertIsNone(self.book.price_for_fill("buy", D("99999")))


class TestMarketDataClient(unittest.TestCase):
    def setUp(self):
        self.clock = SimClock(NOW)
        self.transport = FakeTransport()
        self.config = Config(gamma_base="http://gamma.test", clob_base="http://clob.test", http_retries=2)
        self.client = MarketDataClient(self.config, self.transport, self.clock)

    def tearDown(self):
        self.client.close()

    def test_gamma_markets_are_chunked_by_20_and_keyed_by_slug(self):
        slugs = [f"market-{i}" for i in range(45)]
        self.transport.default = lambda rec: ok([{"slug": s, "conditionId": "0x1"} for s in
                                                 [p.split("=", 1)[1] for p in rec.url.split("?")[1].split("&")]])
        found = self.client.gamma_markets(slugs)
        self.assertEqual(len(found), 45)
        self.assertEqual(found["market-44"]["conditionId"], "0x1")
        self.assertEqual([r.url.count("slug=") for r in self.transport.requests], [20, 20, 5])
        self.assertTrue(all(r.url.startswith("http://gamma.test/markets?") for r in self.transport.requests))

    def test_gamma_duplicates_keep_first_and_failures_are_empty(self):
        self.transport.default = lambda rec: ok([{"slug": "a", "conditionId": "0x1"},
                                                {"slug": "a", "conditionId": "0x2"}])
        self.assertEqual(self.client.gamma_markets(["a", "a"])["a"]["conditionId"], "0x1")
        self.transport.default = lambda rec: ok({"error": "nope"}, 404)
        self.assertEqual(self.client.gamma_markets(["zzz"]), {})

    def test_clob_book_retries_on_429_then_parses(self):
        self.transport.enqueue(lambda rec: ok({"error": "slow"}, 429, {"Retry-After": "2"}))
        self.transport.enqueue(lambda rec: ok(RAW_BOOK))
        book = self.client.clob_book("token-1", now=NOW)
        self.assertEqual(book.best_ask, Decimal("0.959"))
        self.assertEqual(self.clock.monotonic(), 2.0)
        self.assertIn("token_id=token-1", self.transport.requests[0].url)

    def test_clob_book_failure_returns_none(self):
        self.transport.default = lambda rec: ok("garbage", 500)
        self.assertIsNone(self.client.clob_book("t"))
        self.transport.default = lambda rec: ok(b"not json")
        self.assertIsNone(self.client.clob_book("t"))

    def test_books_are_fetched_concurrently_by_at_most_max_workers_threads(self):
        seen_threads = set()
        lock = threading.Lock()
        barrier = threading.Barrier(8, timeout=5)

        def handler(rec):
            with lock:
                seen_threads.add(threading.current_thread().name)
            # All eight workers must be inside the handler at once for this to pass.
            barrier.wait()
            return ok({**RAW_BOOK, "asset_id": rec.query["token_id"]})

        self.transport.default = handler
        books = self.client.clob_books([f"tok{i}" for i in range(8)], now=NOW)
        self.assertEqual(len(books), 8)
        self.assertTrue(all(b is not None for b in books.values()))
        self.assertEqual(len(seen_threads), 8, "max_workers=8 must be used in parallel")
        self.assertEqual(self.config.max_workers, 8)

    def test_one_bad_book_does_not_sink_the_batch(self):
        def handler(rec):
            if rec.query["token_id"] == "bad":
                return ok({"bids": [], "asks": []})
            return ok(RAW_BOOK)

        self.transport.default = handler
        books = self.client.clob_books(["good", "bad", "good"], now=NOW)
        self.assertEqual(set(books), {"good", "bad"})
        self.assertIsNotNone(books["good"])
        self.assertFalse(books["bad"].is_valid(NOW, 90))
        self.assertEqual(self.client.clob_books([]), {})


GAMMA_BTC = {
    "id": "7538657", "slug": "will-bitcoin-reach-60k-in-december-2026",
    "conditionId": "0x01fee1cce52be924730cca9a7f9af535d3000000000000000000000000000000",
    "outcomes": '["Yes", "No"]', "clobTokenIds": '["111", "222"]',
    "outcomePrices": '["0.0175", "0.9825"]', "endDate": "2027-01-01T05:00:00Z",
    "events": [{"id": "1488034", "slug": "what-price-will-bitcoin-hit-in-december-2026",
                "series": {"slug": "bitcoin-price-levels"}}],
}


def _instrument(symbol="WILL_BITCOIN_REACH_60K_IN_DECEMBER_2026_NO.POLYMARKET", venue="POLYMARKET",
                outcome_side="no", event_id="evt_btc_2027-01-01"):
    return {"symbol": symbol, "asset_class": "prediction", "name": symbol, "status": "active",
            "tradable": True, "multiplier": "1", "price_increment": "0.001", "qty_increment": "0.01",
            "min_qty": "5", "instrument_type": "binary", "venue": venue, "outcome_side": outcome_side,
            "event_id": event_id, "resolution_status": "open", "settlement_style": "binary_cash"}


class TestMapping(unittest.TestCase):
    def test_slug_from_url(self):
        url = "https://polymarket.com/market/will-bitcoin-reach-60k-in-december-2026"
        self.assertEqual(mp.slug_from_url(url), "will-bitcoin-reach-60k-in-december-2026")
        self.assertEqual(mp.slug_from_url(url + "/?tid=1#x"), "will-bitcoin-reach-60k-in-december-2026")
        self.assertIsNone(mp.slug_from_url("https://polymarket.com/market"))
        self.assertIsNone(mp.slug_from_url("https://polymarket.com/event/some-event"))
        self.assertIsNone(mp.slug_from_url("https://kalshi.com/markets/kxabc"))
        self.assertIsNone(mp.slug_from_url(None))
        self.assertIsNone(mp.slug_from_url("https://polymarket.com/market/Bad Slug!"))

    def test_level1_rejects_venues_without_a_polymarket_book(self):
        contracts = mp.level1([_instrument(symbol="KXFEDDECISION-26DEC-H25", venue="KALSHI")], {})
        self.assertEqual(contracts[0].problem, "L1_UNSUPPORTED_VENUE")
        self.assertFalse(contracts[0].mapped)

    def test_full_chain_to_token(self):
        page = {"symbol": "WILL_BITCOIN_REACH_60K_IN_DECEMBER_2026_NO.POLYMARKET",
                "question": "Will Bitcoin reach $60,000 in December?", "outcome": "No",
                "url": "https://polymarket.com/market/will-bitcoin-reach-60k-in-december-2026"}
        contracts = mp.level1([_instrument()], {"WILL_BITCOIN_REACH_60K_IN_DECEMBER_2026_NO.POLYMARKET": page})
        mc = contracts[0]
        self.assertEqual(mc.level, "L1")
        self.assertIsNone(mc.problem)
        self.assertEqual(mc.slug, "will-bitcoin-reach-60k-in-december-2026")
        self.assertEqual(mc.outcome_label, "No")
        mp.level2(contracts, {mc.slug: dict(GAMMA_BTC)})
        self.assertEqual(mc.level, "L2")
        self.assertEqual(mc.gamma_event["id"], "1488034")
        self.assertEqual(mc.topic.kind, mp.TOPIC_CRYPTO_PRICE)
        self.assertEqual(mc.topic.asset, "BTC")
        self.assertEqual(mc.topic.strike, Decimal("60000"))
        self.assertTrue(mc.topic.touch_up)
        self.assertEqual(mc.cluster_key, "crypto:BTC")
        mp.level3(contracts)
        self.assertEqual(mc.token_id, "222")
        self.assertEqual(mc.token_index, 1)
        self.assertEqual(mc.level, "L3")
        self.assertTrue(mc.mapped)
        self.assertEqual(mc.event_key, "evt_btc_2027-01-01")

    def test_level1_rejections(self):
        no_page = mp.level1([_instrument()], {})
        self.assertEqual(no_page[0].problem, "L1_NO_MARKET_PAGE")
        bad_url = mp.level1([_instrument()], {"WILL_BITCOIN_REACH_60K_IN_DECEMBER_2026_NO.POLYMARKET": {
            "question": "q", "outcome": "No", "url": "https://example.com/x/y"}})
        self.assertEqual(bad_url[0].problem, "L1_NO_SLUG")
        no_outcome = mp.level1([_instrument(outcome_side=None)], {
            "WILL_BITCOIN_REACH_60K_IN_DECEMBER_2026_NO.POLYMARKET": {
                "question": "q", "outcome": "", "url": "https://polymarket.com/market/q-slug"}})
        self.assertEqual(no_outcome[0].problem, "L1_NO_OUTCOME")

    def test_level2_rejections(self):
        page = {"question": "Will Bitcoin reach $60,000 in December?", "outcome": "No",
                "url": "https://polymarket.com/market/will-bitcoin-reach-60k-in-december-2026"}
        symbol = "WILL_BITCOIN_REACH_60K_IN_DECEMBER_2026_NO.POLYMARKET"
        contracts = mp.level1([_instrument()], {symbol: page})
        mp.level2(contracts, {})
        self.assertEqual(contracts[0].problem, "L2_NO_GAMMA_MARKET")
        contracts = mp.level1([_instrument()], {symbol: page})
        mp.level2(contracts, {"will-bitcoin-reach-60k-in-december-2026": {"slug": "other", "conditionId": "0x1"}})
        self.assertEqual(contracts[0].problem, "L2_SLUG_MISMATCH")
        contracts = mp.level1([_instrument()], {symbol: page})
        mp.level2(contracts, {"will-bitcoin-reach-60k-in-december-2026": {"slug": "will-bitcoin-reach-60k-in-december-2026"}})
        self.assertEqual(contracts[0].problem, "L2_SLUG_MISMATCH", "missing conditionId")

    def test_select_token_rules(self):
        self.assertEqual(mp.select_token(GAMMA_BTC, "no", "No"), ("222", 1))
        self.assertEqual(mp.select_token(GAMMA_BTC, "yes", "Yes"), ("111", 0))
        self.assertEqual(mp.select_token(GAMMA_BTC, "yes", " yes "), ("111", 0))
        self.assertEqual(mp.select_token(GAMMA_BTC, None, "YES"), ("111", 0))
        self.assertEqual(mp.select_token(GAMMA_BTC, "no", None), ("222", 1))
        multi = {**GAMMA_BTC, "outcomes": json.dumps(["Over", "Under", "Exactly"]),
                 "clobTokenIds": json.dumps(["1", "2", "3"])}
        self.assertEqual(mp.select_token(multi, None, "Under"), ("2", 1))
        with self.assertRaises(mp.MappingError) as ctx:
            mp.select_token(GAMMA_BTC, "yes", "No")
        self.assertEqual(ctx.exception.code, "L3_SIDE_MISMATCH")
        with self.assertRaises(mp.MappingError) as ctx:
            mp.select_token(GAMMA_BTC, None, "Maybe")
        self.assertEqual(ctx.exception.code, "L3_OUTCOME_MISSING")
        with self.assertRaises(mp.MappingError) as ctx:
            mp.select_token({**GAMMA_BTC, "clobTokenIds": json.dumps(["1"])}, "no", "No")
        self.assertEqual(ctx.exception.code, "L3_OUTCOME_TABLE")
        with self.assertRaises(mp.MappingError) as ctx:
            mp.select_token({**GAMMA_BTC, "outcomes": "not json"}, "no", "No")
        self.assertEqual(ctx.exception.code, "L3_OUTCOME_TABLE")
        with self.assertRaises(mp.MappingError) as ctx:
            mp.select_token({**GAMMA_BTC, "clobTokenIds": json.dumps(["1", "1"])}, "no", "No")
        self.assertEqual(ctx.exception.code, "L3_TOKEN_COLLISION")
        with self.assertRaises(mp.MappingError) as ctx:
            mp.select_token({**GAMMA_BTC, "clobTokenIds": json.dumps(["1", ""])}, "no", "No")
        self.assertEqual(ctx.exception.code, "L3_EMPTY_TOKEN")
        dup_label = {**GAMMA_BTC, "outcomes": json.dumps(["No", "No"])}
        with self.assertRaises(mp.MappingError):
            mp.select_token(dup_label, "no", "No")

    def test_classify_topics(self):
        generic_key = "evt_1"
        cases = [
            ("Real Madrid CF vs. Getafe CF: Getafe CF O/U 3.5 Corners", None, mp.TOPIC_SPORTS_GAME),
            ("Will Manchester United win the 2026-27 English Premier League (EPL) Championship?", None, mp.TOPIC_SPORTS_FUTURES),
            ("Will Bitcoin reach $60,000 in December?", None, mp.TOPIC_CRYPTO_PRICE),
            ("Will Bitcoin dip to $35,000 by December 31?", None, mp.TOPIC_CRYPTO_PRICE),
            ("Will Elon Musk tweet that Bitcoin hit $100k?", None, mp.TOPIC_SUBJECTIVE),
            ("Will the Fed increase interest rates by 25 bps after the January 2027 meeting?", None, mp.TOPIC_GENERIC),
            ("Cuba leader Miguel Diaz-Canel in US custody by December 31?", None, mp.TOPIC_GENERIC),
        ]
        for question, gamma, kind in cases:
            with self.subTest(question=question):
                self.assertEqual(mp.classify(question, gamma, generic_key).kind, kind)

    def test_keyword_topic_clusters(self):
        cases = [
            ("Cuban regime falls in 2026?", "geo:cuba"),
            ("Will the US invade Cuba in 2026?", "geo:cuba"),
            ("Ex-Cuba leader Raul Castro in US custody?", "geo:cuba"),
            ("Cuba leader Miguel Diaz-Canel in US custody by December 31?", "geo:cuba"),
            ("MIGUEL_DAZ_CANEL_OUT_AS_LEADER_OF_CUBA_BY_2027_NO.POLYMARKET", "geo:cuba"),
            ("Israel x Iran ceasefire continues through Dec 31?", "geo:mideast"),
            ("Ceasefire in Gaza before January?", "geo:mideast"),
            ("Houthis capture Taiz city by December 31?", "geo:mideast"),
            ("Syria transition agreement signed?", "geo:mideast"),
            ("Russia x Ukraine ceasefire by December 31?", "geo:ukraine"),
            ("Putin out before 2027?", "geo:ukraine"),
            ("Will the Fed hold rates in January?", "macro:fed"),
            ("FOMC decision in January 2027?", "macro:fed"),
            ("Interest rate cut before Q2?", "macro:fed"),
            ("Will Google have the best AI model at the end of 2026?", "ai:model"),
            ("Will Sheikh Hasina return to Bangladesh by December 31?", "event:evt_other"),
            ("Will corporate earnings beat expectations?", "event:evt_other"),
        ]
        for question, expected_cluster in cases:
            with self.subTest(question=question):
                topic = mp.classify(question, None, "evt_other")
                self.assertEqual(topic.cluster_key, expected_cluster)

    def test_sports_gamma_marker_and_series(self):
        gamma = {**GAMMA_BTC, "sportsMarketType": '{"sportName":"Soccer"}',
                 "events": [{"id": "9", "slug": "rm-vs-get", "series": {"slug": "lal"}}]}
        topic = mp.classify("Will the Fed cut rates?", gamma, "evt_x")
        self.assertEqual(topic.kind, mp.TOPIC_SPORTS_GAME)
        self.assertEqual(topic.cluster_key, "sports:lal")
        self.assertEqual(mp.classify("q", {**GAMMA_BTC, "sportsMarketType": "none"}, "evt_x").kind,
                         mp.TOPIC_GENERIC)

    def test_crypto_touch_direction_and_ladder(self):
        up = mp.classify("Will Bitcoin reach $60,000 in December?", GAMMA_BTC, "evt")
        down = mp.classify("Will Bitcoin dip to $35,000 by December 31?", GAMMA_BTC, "evt")
        both = mp.classify("Will Bitcoin rise above $60,000 or fall below $50,000?", GAMMA_BTC, "evt")
        neither = mp.classify("Bitcoin $100,000 by Friday?", GAMMA_BTC, "evt")
        self.assertTrue(up.touch_up)
        self.assertFalse(down.touch_up)
        self.assertIsNone(both.touch_up)
        self.assertIsNone(neither.touch_up)
        self.assertEqual(up.ladder_key, down.ladder_key.split(":")[0] + ":True:" + up.ladder_key.split(":", 2)[2])
        self.assertNotEqual(up.ladder_key, down.ladder_key)
        self.assertEqual(up.cluster_key, "crypto:BTC")
        self.assertEqual(down.strike, Decimal("35000"))

    def test_parse_strike(self):
        self.assertEqual(mp.parse_strike("Will Bitcoin reach $52,500 in December?"), Decimal("52500"))
        self.assertEqual(mp.parse_strike("Will Bitcoin hit 100K in 2026?"), Decimal("100000"))
        self.assertEqual(mp.parse_strike("Will Solana reach $1.5M?"), Decimal("1500000"))
        self.assertEqual(mp.parse_strike("Will XRP hit 0.75"), None)
        self.assertIsNone(mp.parse_strike("25 bps after the January 2027 meeting"))
        self.assertIsNone(mp.parse_strike("Will the meeting at 5pm happen?"))
        self.assertEqual(mp.parse_strike("Ethereum above $3,000 on Dec 31st?"), Decimal("3000"))


class TestCryptoSignal(unittest.TestCase):
    def test_log_distance_z_matches_definition(self):
        z = cs.log_distance_z("49120", "60000", 0.50, 5 * 86400)
        expected = math.log(49120 / 60000) / (0.50 * math.sqrt(5 / 365))
        self.assertAlmostEqual(z, expected, places=12)
        self.assertLess(z, -3)
        self.assertGreater(cs.log_distance_z("60000", "49120", 0.5, 86400), 0)
        self.assertIsNone(cs.log_distance_z("0", "1", 0.5, 1))
        self.assertIsNone(cs.log_distance_z("1", "1", 0.0, 1))
        self.assertIsNone(cs.log_distance_z("1", "1", 50, 1))
        # Remaining time is floored so a market about to expire cannot blow up.
        tiny = cs.log_distance_z("49120", "60000", 0.5, 0.0)
        self.assertAlmostEqual(tiny, math.log(49120 / 60000) / (0.5 * math.sqrt(1 / (365 * 86400))), places=9)

    def test_high_prob_side(self):
        self.assertEqual(cs.high_prob_side(True, 4.0, 3.5), "yes")
        self.assertEqual(cs.high_prob_side(True, -4.0, 3.5), "no")
        self.assertEqual(cs.high_prob_side(False, -4.0, 3.5), "yes")
        self.assertEqual(cs.high_prob_side(False, 4.0, 3.5), "no")
        self.assertIsNone(cs.high_prob_side(True, 3.4, 3.5))
        self.assertIsNone(cs.high_prob_side(True, -3.4, 3.5))
        self.assertIsNone(cs.high_prob_side(None, 9.0, 3.5))
        self.assertIsNone(cs.high_prob_side(True, None, 3.5))
        self.assertEqual(cs.high_prob_side(True, 3.5, 3.5), "yes")

    def test_realized_vol_from_closes(self):
        self.assertEqual(cs.realized_vol_from_closes([100.0] * 40), 0.0)
        closes = [100 * math.exp(0.01 * ((-1) ** i)) for i in range(30)]
        expected = statistics.stdev([math.log(b / a) for a, b in zip(closes, closes[1:])]) * math.sqrt(365)
        self.assertAlmostEqual(cs.realized_vol_from_closes(closes), expected, places=12)
        self.assertIsNone(cs.realized_vol_from_closes([1, 2, 3]))

    def test_kraken_and_coinbase_parsers(self):
        kraken = {"result": {"XXBTZUSD": [[1, "1", "2", "3", "100", "5", "7"], [2, "1", "2", "3", "101", "5", "8"],
                                           [3, "1", "2", "3", "999", "5", "9"]], "last": 2}}
        self.assertEqual(cs._closes_from_kraken(kraken), [100.0, 101.0], "forming candle dropped")
        self.assertIsNone(cs._closes_from_kraken({"error": ["EQuery:Unknown asset pair"]}))
        coinbase = [[3, 1, 2, 0, "300"], [2, 1, 2, 0, "200"], [1, 1, 2, 0, "100"]]
        self.assertEqual(cs._closes_from_coinbase(coinbase), [100.0, 200.0], "sorted ascending, last dropped")
        self.assertIsNone(cs._closes_from_coinbase(None))

    def test_spot_provider_chain_and_sigma_floor(self):
        clock = SimClock(NOW)
        transport = FakeTransport()
        config = Config(kraken_base="http://kraken.test", coinbase_base="http://cb.test/v2")
        client = cs.CryptoSignalClient(config, transport, clock)

        def handler(rec):
            if "Ticker" in rec.url:
                return ok({"result": {"XXBTZUSD": {"c": ["49120.10", "0.004"]}}})
            return ok({"data": {"amount": "49135.35"}})

        transport.default = handler
        self.assertEqual(client.spot("BTC"), Decimal("49120.10"))
        self.assertIn("pair=XBTUSD", transport.requests[0].url)
        transport.default = lambda rec: ok({"error": ["EQuery:Unknown asset pair"]}) if "Ticker" in rec.url else ok({"data": {"amount": "49135.35"}})
        self.assertEqual(client.spot("BTC"), Decimal("49135.35"), "falls back to Coinbase")
        self.assertIn("/prices/BTC-USD/spot", transport.requests[-1].url)
        self.assertIsNone(client.spot("PEPE"))

        ohlc = {"result": {"XXBTZUSD": [[i, "1", "2", "0.5", str(100 * math.exp(0.004 * i)), "1", "1"]
                                        for i in range(60)]}}
        transport.default = lambda rec: ok(ohlc) if "OHLC" in rec.url else ok({})
        sigma = client.sigma("BTC")
        realized = cs.realized_vol_from_closes([float(r[4]) for r in ohlc["result"]["XXBTZUSD"][:-1]])
        self.assertAlmostEqual(sigma, max(realized, 0.50), places=12)
        calls = len(transport.requests)
        self.assertEqual(client.sigma("BTC"), sigma)
        self.assertEqual(len(transport.requests), calls, "vol is cached for the gamma refresh interval")
        clock.advance(config.gamma_refresh + 1)
        client.sigma("BTC")
        self.assertGreater(len(transport.requests), calls)
        transport.default = lambda rec: ok({})
        self.assertEqual(client.sigma("DOGE"), 1.00, "no data: the prior floor is used")
        self.assertIsNone(client.sigma("XYZ"))


class TestFees(unittest.TestCase):
    def test_taker_fee_matches_real_venue_fills(self):
        self.assertEqual(fees.taker_fee("102.27", "0.8821"), Decimal("0.53180190346500"))
        self.assertAlmostEqual(fees.taker_fee("102.27", "0.8821"), Decimal("0.531801903465"))
        self.assertAlmostEqual(fees.taker_fee("1652.12", "0.9545"), Decimal("3.5875579285"))
        self.assertEqual(fees.maker_fee("1000", "0.95"), Decimal("0"))
        self.assertEqual(fees.taker_fee("1", "1"), Decimal("0"))
        self.assertEqual(fees.taker_fee("1", "0"), Decimal("0"))
        self.assertEqual(fees.fee_for("maker", "10", "0.9"), Decimal("0"))

    def test_net_edge_arithmetic(self):
        self.assertEqual(fees.net_return_to_par("0.988"), Decimal("0.012") / Decimal("0.988"))
        self.assertEqual(fees.maker_net_return("0.95"), Decimal("0.05") / Decimal("0.95"))
        self.assertGreater(fees.maker_net_return("0.988"), Decimal("0.004"))
        self.assertEqual(fees.net_sell_proceeds("100", "0.99"), Decimal("99") - fees.taker_fee("100", "0.99"))
        self.assertEqual(fees.net_buy_cost("100", "0.95"), Decimal("95") + fees.taker_fee("100", "0.95"))
        with self.assertRaises(ValueError):
            fees.net_return_to_par("0")
        # Yes 0.93 + No 0.055 = 0.985 leaves 0.015 gross; fees take their share.
        space = fees.complement_net_space("0.93", "0.055")
        self.assertEqual(space, Decimal("1") - Decimal("0.985") - fees.taker_fee("1", "0.93") - fees.taker_fee("1", "0.055"))
        self.assertGreater(space, Decimal("0.005"))
        self.assertLess(fees.complement_net_space("0.97", "0.03"), Decimal("0.005"))


if __name__ == "__main__":
    unittest.main()
