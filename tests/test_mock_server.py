"""The mock venue itself must behave like the documented one (fees, fills, errors, window)."""

from __future__ import annotations

import json
import threading
import unittest
from datetime import timedelta
from decimal import Decimal

from bot import metrics
from bot.clock import SimClock, iso, parse_iso
from bot.http import NetworkError, UrllibTransport
from bot.num import D
from tests.support.mock_markets import MarketSpec
from tests.support.mock_server import MockTransport, MockVenue, serve

START = parse_iso("2026-12-27T08:00:00Z")
SYM = "WILL_Q00_PASS_BY_DEC_31_NO.POLYMARKET"


class MockVenueTestBase(unittest.TestCase):
    def setUp(self):
        self.clock = SimClock(START)
        self.venue = MockVenue(self.clock)
        self.transport = MockTransport(self.venue)
        self.cfg = self.transport.bases()
        self.h = {"Authorization": f"Bearer {self.venue.key}"}

    def call(self, method, path, body=None, auth=True, headers=None):
        hdrs = dict(self.h if auth else {}, **(headers or {}))
        return self.transport.request(method, self.cfg["api_base"] + path, hdrs,
                                      None if body is None else json.dumps(body).encode(), 5)

    def order(self, coid="mf1.1a2b3c4d.1", **over):
        body = {"client_order_id": coid, "symbol": SYM, "asset_class": "prediction", "side": "buy", "type": "limit",
                "time_in_force": "gtc", "qty": "100", "limit_price": "0.95"}
        body.update(over)
        return self.call("POST", "/v1/orders", body)

    def advance(self, minutes):
        for _ in range(max(1, minutes // 5)):
            self.clock.advance(300)


class TestFillsAndFees(MockVenueTestBase):
    def test_taker_fill_walks_the_book_and_charges_the_documented_fee(self):
        resp = self.order(coid="mf1.1a2b3c4d.1", type="market", limit_price=None, qty="5000")
        self.assertEqual(resp.status, 202)
        order = resp.json()["order"]
        self.assertEqual(order["status"], "cancelled", "the book has 4600 shares; the rest is volume_cap")
        self.assertEqual(order["reason"], "volume_cap")
        self.assertEqual(D(order["filled_qty"]), D("4600"))
        fills = [f for f in self.venue.fills if f["order_id"] == order["id"]]
        prices = [D(f["price"]) for f in fills]
        self.assertEqual(len(fills), 5, "five ask levels consumed")
        self.assertEqual(prices, sorted(prices), "each level is worse than the last")
        for f in fills:
            self.assertEqual(D(f["fees"]), D("0.05") * D(f["qty"]) * D(f["price"]) * (1 - D(f["price"])))
            self.assertEqual(f["liquidity"], "taker")
            self.assertEqual(f["rule"], "depth_walk")
        self.assertEqual(D(order["fees"]), sum(D(f["fees"]) for f in fills))

    def test_resting_maker_fills_at_its_limit_with_zero_fee(self):
        resp = self.order(coid="mf1.1a2b3c4d.2", limit_price="0.90", qty="100")
        self.assertEqual(resp.json()["order"]["status"], "accepted")
        self.assertEqual(resp.json()["order"]["filled_qty"], "0")
        self.assertEqual(self.venue.fills, [])
        # Push the latent price down so the ask crosses 0.90.
        market = self.venue.markets[SYM]
        for _ in range(10):
            market.p = 0.88
            self.advance(5)
        fills = [f for f in self.venue.fills]
        self.assertTrue(fills, "a quote through the limit must fill it")
        self.assertTrue(all(D(f["fees"]) == 0 and f["liquidity"] == "maker" and D(f["price"]) == D("0.90") for f in fills))
        self.assertEqual(sum(D(f["qty"]) for f in fills), D("100"))
        self.assertEqual(self.venue.orders["mf1.1a2b3c4d.2"]["status"], "filled")

    def test_market_order_bigger_than_the_book_is_partially_worked(self):
        spec = MarketSpec(symbol="THIN_X_NO.POLYMARKET", slug="thin-x", question="Will THIN happen?", end=START + timedelta(hours=10),
                          kind="thin", token_id="tok-thin", event_id="evt_thin")
        self.venue.add_market(spec, 99)
        # A limit order over the book is refused with the size that passes.
        resp = self.order(coid="mf1.1a2b3c4d.4", symbol="THIN_X_NO.POLYMARKET", qty="500", limit_price="0.99")
        self.assertEqual(resp.status, 422)
        self.assertEqual(resp.json()["details"]["reason"], "volume_cap")
        self.assertEqual(resp.json()["details"]["max_qty"], "30")
        # A market order is worked for what the book has and the rest is cancelled.
        resp = self.order(coid="mf1.1a2b3c4d.3", symbol="THIN_X_NO.POLYMARKET", type="market", limit_price=None, qty="500")
        order = resp.json()["order"]
        self.assertEqual(order["status"], "cancelled")
        self.assertEqual(order["reason"], "volume_cap")
        self.assertEqual(D(order["filled_qty"]), D("30"), "10 + 5 + 5 + 5 + 5 shares are all the book has")

    def test_resolution_pays_out_or_takes_everything(self):
        self.order(coid="mf1.1a2b3c4d.5", type="market", limit_price=None, qty="100")
        cash_before = self.venue.cash
        self.advance(60 * 30)  # Q00 expires 14h after the scenario start (23:40 on the 26th)
        self.assertNotIn(SYM, self.venue.positions)
        self.assertEqual(self.venue.cash, cash_before + D("100"), "Q00's truth is a win: 100 dollars")
        losing = MarketSpec(symbol="LOSE_X_NO.POLYMARKET", slug="lose-x", question="Will LOSE happen?", end=START + timedelta(hours=1),
                            token_id="tok-lose", event_id="evt_lose", truth="lose", p0=0.96)
        self.venue.add_market(losing, 5)
        self.order(coid="mf1.1a2b3c4d.6", symbol="LOSE_X_NO.POLYMARKET", type="market", limit_price=None, qty="50")
        cash_before = self.venue.cash
        realized_before = self.venue.realized
        self.advance(120)
        self.assertNotIn("LOSE_X_NO.POLYMARKET", self.venue.positions)
        self.assertEqual(self.venue.cash, cash_before, "a losing contract pays nothing")
        self.assertLess(self.venue.realized, realized_before, "the cost is realised as a loss")
        self.assertEqual(self.venue.stats["positions_lost"], 1)


class TestErrors(MockVenueTestBase):
    def test_idempotency_replay_and_conflict(self):
        first = self.order(coid="mf1.1a2b3c4d.1")
        replay = self.order(coid="mf1.1a2b3c4d.1")
        self.assertEqual(replay.status, 202)
        self.assertEqual(replay.header("idempotent-replayed"), "true")
        self.assertEqual(replay.json()["receipt"]["body_hash"], first.json()["receipt"]["body_hash"])
        import hashlib
        self.assertEqual(first.json()["receipt"]["body_hash"],
                         hashlib.sha256(json.dumps({"client_order_id": "mf1.1a2b3c4d.1", "symbol": SYM, "asset_class": "prediction",
                                                    "side": "buy", "type": "limit", "time_in_force": "gtc", "qty": "100",
                                                    "limit_price": "0.95"}, sort_keys=True, separators=(",", ":")).encode()).hexdigest())
        conflict = self.order(coid="mf1.1a2b3c4d.1", qty="101")
        self.assertEqual(conflict.status, 409)
        self.assertEqual(conflict.json()["code"], "idempotency_conflict")
        self.assertEqual(self.venue.stats["conflicts"], 1)
        self.assertEqual(len(self.venue.orders), 1)

    def test_unknown_fields_and_auth(self):
        resp = self.order(coid="mf1.1a2b3c4d.2", timestamp="2026-12-27T00:00:00Z")
        self.assertEqual(resp.status, 400)
        self.assertEqual(resp.json()["code"], "invalid_request")
        self.assertEqual(self.call("GET", "/v1/account", auth=False).status, 401)
        self.assertEqual(self.call("GET", "/v1/markets?symbols=" + SYM, auth=False).status, 200)

    def test_refusal_reasons(self):
        self.venue.add_market(MarketSpec(symbol="DEEP_X_NO.POLYMARKET", slug="deep-x", question="Will DEEP happen?",
                                          end=START + timedelta(hours=10), token_id="tok-deep", event_id="evt_deep",
                                          bid_sizes=("1000000",) * 5, ask_sizes=("1000000",) * 5), 77)
        cases = {
            "price_increment": dict(limit_price="0.9505"),
            "size_cap": dict(symbol="DEEP_X_NO.POLYMARKET", qty="30000", limit_price="0.95"),
            "volume_cap": dict(qty="100000", limit_price="0.95"),
            "min_qty": dict(qty="1"),
        }
        for i, (reason, over) in enumerate(cases.items(), start=10):
            with self.subTest(reason=reason):
                resp = self.order(coid=f"mf1.1a2b3c4d.{i}", **over)
                self.assertEqual(resp.status, 422)
                self.assertEqual(resp.json()["code"], "order_refused")
                self.assertEqual(resp.json()["details"]["reason"], reason)
        stale = self.order(coid="mf1.1a2b3c4d.20", symbol="WILL_STALE1_X_NO.POLYMARKET")
        self.assertEqual(stale.json()["details"]["reason"], "stale_quote")
        noquote = self.order(coid="mf1.1a2b3c4d.21", symbol="WILL_NOQUOTE1_X_NO.POLYMARKET")
        self.assertEqual(noquote.json()["details"]["reason"], "no_quote")

    def test_disputed_market_is_reduce_only(self):
        sym = "WILL_DISPUTE1_X_NO.POLYMARKET"
        self.venue.markets[sym].resolution_status = "disputed"
        self.assertEqual(self.order(coid="mf1.1a2b3c4d.30", symbol=sym).json()["details"]["reason"], "market_disputed")
        self.venue.positions[sym] = {"qty": D("40"), "avg_cost": D("0.95"), "opened_at": iso(START)}
        reduce = self.call("POST", "/v1/orders", {"client_order_id": "mf1.1a2b3c4d.31", "symbol": sym, "asset_class": "prediction",
                                                  "side": "sell", "type": "market", "time_in_force": "gtc", "qty": "40"})
        self.assertEqual(reduce.status, 202)
        self.assertEqual(reduce.json()["order"]["status"], "filled")
        too_much = self.call("POST", "/v1/orders", {"client_order_id": "mf1.1a2b3c4d.32", "symbol": sym, "asset_class": "prediction",
                                                    "side": "sell", "type": "market", "time_in_force": "gtc", "qty": "50"})
        self.assertEqual(too_much.json()["details"]["reason"], "market_disputed",
                         "past flat it is not a reducing order in a disputed market")

    def test_cancel_semantics(self):
        oid = self.order(coid="mf1.1a2b3c4d.40", limit_price="0.50").json()["order"]["id"]
        self.assertEqual(self.call("DELETE", f"/v1/orders/{oid}").status, 202)
        self.assertEqual(self.call("DELETE", f"/v1/orders/{oid}").status, 409)
        self.assertEqual(self.call("DELETE", "/v1/orders/ord_nope").status, 404)
        self.assertEqual(self.call("GET", f"/v1/orders/{oid}").json()["status"], "cancelled")

    def test_fault_injection(self):
        self.venue.inject_status(START, START + timedelta(hours=1), 429, "rate_limited", headers={"Retry-After": "2"})
        self.assertEqual(self.order(coid="mf1.1a2b3c4d.50").status, 429)
        self.venue.clear_faults()
        self.venue.inject_network(START, START + timedelta(hours=1), "/v1/orders")
        with self.assertRaises(NetworkError):
            self.order(coid="mf1.1a2b3c4d.51")
        self.venue.clear_faults()
        self.venue.inject_reason(START, START + timedelta(hours=1), "stale_quote")
        self.assertEqual(self.order(coid="mf1.1a2b3c4d.52").json()["details"]["reason"], "stale_quote")

    def test_simulated_crash_before_and_after_post(self):
        self.transport.crash_mode = "before_post"
        with self.assertRaises(BaseException):
            self.order(coid="mf1.1a2b3c4d.60")
        self.assertNotIn("mf1.1a2b3c4d.60", self.venue.orders)
        self.transport.crash_mode = "after_post"
        with self.assertRaises(BaseException):
            self.order(coid="mf1.1a2b3c4d.61")
        self.assertIn("mf1.1a2b3c4d.61", self.venue.orders)


class TestWindow(MockVenueTestBase):
    def test_splits_gates_and_mppm(self):
        frm, to = parse_iso("2026-12-26T23:47:00Z"), parse_iso("2027-01-02T23:47:00Z")
        self.clock.set_to(frm)
        self.advance(10)
        self.order(coid="mf1.1a2b3c4d.1", type="market", limit_price=None, qty="100")
        self.advance(60 * 24 * 2)  # two days later
        self.order(coid="mf1.1a2b3c4d.2", symbol="AAPL", asset_class="stock", type="market", limit_price=None, qty="1")
        win = self.venue.window(frm, to)
        self.assertEqual(len(win["splits"]), 8)
        self.assertEqual([s["day"] for s in win["splits"]][:3], ["2026-12-26", "2026-12-27", "2026-12-28"])
        self.assertAlmostEqual(win["splits"][0]["rf"], 0.000117 * 13 / 1440, places=12, msg="prorated to 13 minutes")
        self.assertAlmostEqual(win["splits"][1]["rf"], 0.000117, places=12)
        self.assertEqual(win["gates"]["window_fills"], 1)
        self.assertEqual(win["gates"]["out_of_class_fills"], 1)
        self.assertEqual(win["gates"]["orders_accepted"], 2)
        self.assertEqual(win["gates"]["tagged_orders"], 2)
        self.assertEqual(win["gates"]["pre_window_fills"], 0)
        self.assertFalse(win["complete"], "the window is still running")
        expected = metrics.mppm_gamma10([s["return"] for s in win["splits"]], [s["rf"] for s in win["splits"]])
        self.assertAlmostEqual(win["summary"]["mppm_gamma10"], expected, places=12)
        self.assertEqual(win["signature"]["domain"], "copytrade-window-v1")

    def test_pre_window_fills_are_counted_separately(self):
        self.clock.set_to(parse_iso("2026-12-26T23:40:00Z"))
        self.order(coid="mf1.1a2b3c4d.1", type="market", limit_price=None, qty="100")
        win = self.venue.window(parse_iso("2026-12-26T23:47:00Z"), parse_iso("2027-01-02T23:47:00Z"))
        self.assertEqual(win["gates"]["pre_window_fills"], 1)
        self.assertEqual(win["gates"]["window_fills"], 0)


class TestSocketServer(MockVenueTestBase):
    def test_real_http_round_trip(self):
        server = serve(self.venue, self.transport)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            base = f"http://127.0.0.1:{server.server_address[1]}"
            transport = UrllibTransport()
            hdrs = {"Authorization": f"Bearer {self.venue.key}", "Content-Type": "application/json"}
            body = json.dumps({"client_order_id": "mf1.1a2b3c4d.1", "symbol": SYM, "asset_class": "prediction", "side": "buy",
                               "type": "market", "time_in_force": "gtc", "qty": "100"}).encode()
            resp = transport.request("POST", base + "/v1/orders", hdrs, body, 5)
            self.assertEqual(resp.status, 202)
            self.assertEqual(resp.json()["order"]["status"], "filled")
            resp = transport.request("POST", base + "/v1/orders", hdrs, body, 5)
            self.assertEqual(resp.header("idempotent-replayed"), "true")
            book = transport.request("GET", base + "/clob/book?token_id=tok-q00", {}, None, 5)
            self.assertEqual(book.status, 200)
            asks = [D(l["price"]) for l in book.json()["asks"]]
            self.assertEqual(asks, sorted(asks, reverse=True), "socket path keeps the descending asks")
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
