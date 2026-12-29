"""API client: the single tagged order exit, idempotency and error routing."""

from __future__ import annotations

import json
import logging
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path

from bot import api_client as ac
from bot.api_client import ApiClient, ApiError, OrderContractError
from bot.clock import SimClock, iso, parse_iso
from bot.config import Config
from bot.http import HttpResponse, ReadOnlyTransport, UrllibTransport
from bot.state_store import ABANDONED, ACCEPTED, CONFLICT, PREPARED, StateStore
from tests.support.fake_transport import (FakeTransport, accept, accepted, err, network_failure,
                                          network_failure_on_post, ok)

KEY = "ct_sk_TESTSECRETVALUE"
COMMIT = "1a2b3c4d"
SYMBOL = "WILL_X_NO.POLYMARKET"


class ApiClientTestBase(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="api-test-"))
        self.store = StateStore(self.tmp / "state").open()
        self.clock = SimClock(parse_iso("2026-12-27T10:00:00Z"))
        self.config = Config(api_key=KEY, commit8=COMMIT, http_retries=2, stale_quote_backoff=2.0)
        self.transport = FakeTransport()
        self.client = ApiClient(self.config, self.transport, self.clock, self.store)
        self.log_output = []

    def tearDown(self):
        self.store.close()
        import shutil
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _order(self, **over):
        kwargs = dict(symbol=SYMBOL, side="buy", order_type="limit", qty="100", limit_price="0.95",
                      engine="A", purpose="open")
        kwargs.update(over)
        return self.client.submit_tagged_order(**kwargs)


class TestOrderContract(ApiClientTestBase):
    def test_violations_are_refused_before_anything_is_sent(self):
        cases = {
            "both_qty_and_notional": dict(notional="50"),
            "neither_qty_nor_notional": dict(qty=None),
            "bad_side": dict(side="long"),
            "bad_type": dict(order_type="stop"),
            "bad_tif": dict(time_in_force="ioc"),
            "market_with_limit": dict(order_type="market"),
            "limit_without_price": dict(limit_price=None),
            "bad_symbol": dict(symbol="will x"),
            "bad_effect": dict(position_effect="reduce"),
            "zero_qty": dict(qty="0"),
            "negative_qty": dict(qty="-5"),
            "junk_qty": dict(qty="abc"),
            "nan_qty": dict(qty="NaN"),
            "bad_engine": dict(engine="X"),
            "bad_purpose": dict(purpose="hold"),
        }
        for name, over in cases.items():
            with self.subTest(case=name):
                with self.assertRaises(OrderContractError):
                    self._order(**over)
        self.assertEqual(self.transport.requests, [])
        self.assertEqual(self.store.count("order_ledger"), 0)

    def test_missing_key_or_commit_refuses(self):
        self.client = ApiClient(Config(commit8=COMMIT, http_retries=0), self.transport, self.clock, self.store)
        with self.assertRaises(OrderContractError):
            self._order()
        self.client = ApiClient(Config(api_key=KEY, commit8="nothex"), self.transport, self.clock, self.store)
        with self.assertRaises(OrderContractError):
            self._order()
        self.assertEqual(self.transport.requests, [])

    def test_body_is_minimal_tagged_and_prepared_row_precedes_post(self):
        seen = {}

        def handler(rec):
            seen["row"] = self.store.order(rec.json()["client_order_id"])
            seen["rec"] = rec
            return accept(rec)

        self.transport.enqueue(handler)
        outcome = self._order()

        self.assertEqual(outcome.status, ac.OUTCOME_ACCEPTED)
        self.assertEqual(outcome.client_order_id, "mf1.1a2b3c4d.1")
        body = seen["rec"].json()
        self.assertEqual(body, {
            "asset_class": "prediction", "client_order_id": "mf1.1a2b3c4d.1", "extended_hours": False,
            "limit_price": "0.95", "qty": "100", "side": "buy", "symbol": SYMBOL, "time_in_force": "gtc",
            "type": "limit",
        })
        self.assertNotIn("timestamp", json.dumps(body).lower())
        self.assertEqual(seen["rec"].body.decode(), ac.canonical_json(body))
        self.assertEqual(seen["rec"].headers["Authorization"], f"Bearer {KEY}")
        # The prepared row was durably committed before the POST left.
        self.assertEqual(seen["row"]["status"], PREPARED)
        self.assertEqual(seen["row"]["body_hash"], ac.body_hash(body))
        self.assertEqual(seen["row"]["payload_json"], ac.canonical_json(body))
        # Afterwards the ledger mirrors the venue.
        row = self.store.order("mf1.1a2b3c4d.1")
        self.assertEqual(row["status"], ACCEPTED)
        self.assertEqual(row["order_id"], "ord_1")
        self.assertEqual(json.loads(row["receipt_json"])["client_order_id"], "mf1.1a2b3c4d.1")

    def test_ids_are_sequential_and_unique(self):
        self.transport.default = lambda rec: accept(rec)
        ids = [self._order().client_order_id for _ in range(3)]
        self.assertEqual(ids, ["mf1.1a2b3c4d.1", "mf1.1a2b3c4d.2", "mf1.1a2b3c4d.3"])
        self.assertEqual(len({r["n"] for r in self.store.orders()}), 3)

    def test_notional_and_close_effect(self):
        self.transport.default = lambda rec: accepted(rec.json()["client_order_id"], limit_price=None)
        outcome = self._order(order_type="market", qty=None, notional="40", limit_price=None,
                              position_effect="close", side="sell", engine="exit", purpose="close")
        self.assertTrue(outcome.accepted)
        body = self.transport.posts()[-1].json()
        self.assertEqual(body["notional"], "40")
        self.assertNotIn("qty", body)
        self.assertNotIn("limit_price", body)
        self.assertEqual(body["extended_hours"], False)
        self.assertEqual(body["position_effect"], "close")


class TestResponseRouting(ApiClientTestBase):
    def test_429_then_202_resends_identical_body_and_id(self):
        self.transport.enqueue(lambda rec: err(429, "rate_limited", headers={"Retry-After": "3"}))
        self.transport.enqueue(lambda rec: accept(rec))
        outcome = self._order()
        self.assertTrue(outcome.accepted)
        self.assertEqual(outcome.attempts, 2)
        posts = self.transport.posts()
        self.assertEqual(len(posts), 2)
        self.assertEqual(posts[0].body, posts[1].body)
        self.assertEqual(self.clock.monotonic(), 3.0, "Retry-After is honoured")
        self.assertEqual(self.store.count("order_ledger"), 1)

    def test_503_signing_unavailable_then_202(self):
        self.transport.enqueue(lambda rec: err(503, "signing_unavailable", details={"reason": "signing_key_retired"},
                                               headers={"Retry-After": "1"}))
        self.transport.enqueue(lambda rec: accept(rec))
        outcome = self._order()
        self.assertTrue(outcome.accepted)
        posts = self.transport.posts()
        self.assertEqual(posts[0].body, posts[1].body)

    def test_retry_budget_exhausted_leaves_trace_not_a_loop(self):
        for _ in range(3):
            self.transport.enqueue(lambda rec: err(429, "rate_limited", headers={"Retry-After": "1"}))
        outcome = self._order()
        self.assertEqual(outcome.status, ac.OUTCOME_PENDING)
        self.assertEqual(len(self.transport.posts()), 3)
        row = self.store.order("mf1.1a2b3c4d.1")
        self.assertEqual(row["status"], ABANDONED)
        self.assertEqual(row["attempts"], 3)
        self.assertEqual(row["reason"], "429 rate_limited")

    def test_409_with_alien_order_is_conflict_and_never_resent(self):
        alien = accepted("mf1.1a2b3c4d.1").json()["order"]
        alien["limit_price"] = "0.50"
        self.transport.enqueue(lambda rec: err(409, "idempotency_conflict", "same id, different body"))
        self.transport.default = lambda rec: ok({"items": [alien], "has_more": False})
        outcome = self._order()
        self.assertEqual(outcome.status, ac.OUTCOME_CONFLICT)
        self.assertEqual(self.store.order("mf1.1a2b3c4d.1")["status"], CONFLICT)
        self.assertEqual(len(self.transport.posts()), 1)

    def test_409_when_venue_has_nothing_is_conflict(self):
        self.transport.enqueue(lambda rec: err(409, "idempotency_conflict"))
        self.transport.default = lambda rec: ok({"items": [], "has_more": False})
        outcome = self._order()
        self.assertEqual(outcome.status, ac.OUTCOME_CONFLICT)
        self.assertEqual(len(self.transport.posts()), 1)

    def test_422_reasons_are_recorded_once(self):
        reasons = [
            ("volume_cap", {"max_qty": "40", "used_qty": "10"}),
            ("size_cap", {"max_notional": "25000"}),
            ("price_increment", {"nearest_prices": ["0.95"]}),
            ("no_quote", {}),
            ("market_disputed", {}),
            ("session_closed", {"next_open": "2026-12-27T11:00:00Z"}),
            ("cash_only", {"max_qty": "1"}),
        ]
        for reason, details in reasons:
            with self.subTest(reason=reason):
                self.transport.handlers.clear()
                self.transport.enqueue(lambda rec, r=reason, d=details: err(422, "order_refused", "no", {"reason": r, **d}))
                outcome = self._order()
                self.assertEqual(outcome.status, ac.OUTCOME_REJECTED)
                self.assertEqual(outcome.refusal_reason, reason)
                self.assertEqual(outcome.details, {"reason": reason, **details})
                row = self.store.order(outcome.client_order_id)
                self.assertEqual(row["status"], "rejected")
                self.assertEqual(row["reason"], reason)
        self.assertEqual(len(self.transport.posts()), len(reasons))

    def test_stale_quote_backs_off_2s_and_retries_once_with_fresh_id(self):
        self.transport.enqueue(lambda rec: err(422, "order_refused", "stale", {"reason": "stale_quote"}))
        self.transport.enqueue(lambda rec: accept(rec))
        outcome = self._order()
        self.assertTrue(outcome.accepted)
        self.assertEqual(outcome.client_order_id, "mf1.1a2b3c4d.2")
        self.assertEqual(outcome.details["first_attempt"], "mf1.1a2b3c4d.1")
        self.assertEqual(self.clock.monotonic(), 2.0)
        self.assertEqual(self.store.order("mf1.1a2b3c4d.1")["reason"], "stale_quote")
        self.assertEqual(len(self.transport.posts()), 2)

    def test_stale_quote_twice_gives_up_after_single_retry(self):
        for _ in range(2):
            self.transport.enqueue(lambda rec: err(422, "order_refused", "stale", {"reason": "stale_quote"}))
        outcome = self._order()
        self.assertEqual(outcome.status, ac.OUTCOME_REJECTED)
        self.assertEqual(outcome.refusal_reason, "stale_quote")
        self.assertEqual(len(self.transport.posts()), 2)

    def test_400_invalid_request_is_final(self):
        self.transport.enqueue(lambda rec: err(400, "invalid_request", "unknown field"))
        outcome = self._order()
        self.assertEqual(outcome.status, ac.OUTCOME_REJECTED)
        self.assertEqual(outcome.refusal_reason, "invalid_request")

    def test_replayed_header_is_surfaced(self):
        self.transport.enqueue(lambda rec: accept(rec, headers={"Idempotent-Replayed": "true"}))
        self.assertTrue(self._order().replayed)

    def test_immediate_venue_fill_is_applied(self):
        self.transport.enqueue(lambda rec: accept(rec, status="filled", filled_qty="100"))
        outcome = self._order()
        self.assertTrue(outcome.accepted)
        row = self.store.order(outcome.client_order_id)
        self.assertEqual(row["status"], "filled")
        self.assertEqual(Decimal(row["filled_qty"]), Decimal("100"))
        self.assertEqual(row["closed_at"], "2026-12-27T10:00:01.000000Z")

    def test_immediate_venue_rejection_is_reported(self):
        self.transport.enqueue(lambda rec: accept(rec, status="rejected"))
        outcome = self._order()
        self.assertEqual(outcome.status, ac.OUTCOME_REJECTED)


class TestNetworkFailureAndReconcile(ApiClientTestBase):
    def _seed_prepared(self, client_order_id="mf1.1a2b3c4d.1"):
        body = {"client_order_id": client_order_id, "symbol": SYMBOL, "asset_class": "prediction",
                "side": "buy", "type": "limit", "time_in_force": "gtc", "qty": "100", "limit_price": "0.95"}
        self.store.insert_prepared(client_order_id=client_order_id, n=int(client_order_id.split(".")[-1]),
                                   body=body, body_hash=ac.body_hash(body), engine="A", purpose="open",
                                   created_at="2026-12-27T09:59:00.000Z")

    def test_network_failure_then_venue_has_it(self):
        def fail_post_lookup_finds(rec):
            if rec.method == "POST":
                return network_failure(rec)
            held = accepted("mf1.1a2b3c4d.1").json()["order"]
            return ok({"items": [held], "has_more": False})

        self.transport.default = fail_post_lookup_finds
        outcome = self._order()
        self.assertTrue(outcome.accepted)
        self.assertTrue(outcome.replayed)
        self.assertEqual(len(self.transport.posts()), 1, "never blindly resend after a timeout")
        self.assertEqual(self.store.order("mf1.1a2b3c4d.1")["status"], ACCEPTED)

    def test_network_failure_exhausted_stays_prepared_for_reconcile(self):
        self.transport.default = network_failure_on_post
        outcome = self._order()
        self.assertEqual(outcome.status, ac.OUTCOME_PENDING)
        self.assertEqual(len(self.transport.posts()), 3)
        self.assertEqual(self.store.order("mf1.1a2b3c4d.1")["status"], PREPARED)
        posts = self.transport.posts()
        self.assertTrue(all(p.body == posts[0].body for p in posts), "resend must be byte-identical")

    def test_reconcile_finds_prepared_order_on_venue(self):
        self._seed_prepared()
        held = accepted("mf1.1a2b3c4d.1", status="partially_filled", filled_qty="40").json()["order"]
        self.transport.default = lambda rec: ok({"items": [held], "has_more": False})
        summary = self.client.reconcile_on_startup()
        self.assertEqual(summary, {"prepared": 1, "found": 1, "abandoned": 0})
        row = self.store.order("mf1.1a2b3c4d.1")
        self.assertEqual(row["status"], "partially_filled")
        self.assertEqual(Decimal(row["filled_qty"]), Decimal("40"))
        lookup = self.transport.requests[0]
        self.assertEqual(lookup.query["client_order_id"], "mf1.1a2b3c4d.1")
        self.assertEqual([r.method for r in self.transport.requests], ["GET"], "reconcile never posts")

    def test_reconcile_abandons_unseen_prepared_order(self):
        self._seed_prepared("mf1.1a2b3c4d.1")
        self._seed_prepared("mf1.1a2b3c4d.2")
        self.transport.default = lambda rec: ok({"items": [], "has_more": False})
        summary = self.client.reconcile_on_startup()
        self.assertEqual(summary, {"prepared": 2, "found": 0, "abandoned": 2})
        self.assertEqual([o["status"] for o in self.store.orders()], [ABANDONED, ABANDONED])
        # The abandoned ids are never reused with a different body.
        self.assertTrue(all(r.method == "GET" for r in self.transport.requests))

    def test_reconcile_without_key_is_refused(self):
        self.client = ApiClient(Config(commit8=COMMIT), self.transport, self.clock, self.store)
        with self.assertRaises(OrderContractError):
            self.client.reconcile_on_startup()


class TestReadsAndSecrets(ApiClientTestBase):
    def test_get_json_retries_on_429_and_raises_after_budget(self):
        self.transport.enqueue(lambda rec: err(429, "rate_limited", headers={"Retry-After": "2"}))
        self.transport.enqueue(lambda rec: ok({"cash": "1"}))
        self.assertEqual(self.client.get_account(), {"cash": "1"})
        self.assertEqual(self.clock.monotonic(), 2.0)
        for _ in range(3):
            self.transport.enqueue(lambda rec: err(503, "unavailable"))
        with self.assertRaises(ApiError) as ctx:
            self.client.get_account()
        self.assertEqual(ctx.exception.status, 503)

    def test_get_json_network_error(self):
        self.config = self.config.with_(http_retries=1)
        self.client = ApiClient(self.config, self.transport, self.clock, self.store)
        self.transport.enqueue(network_failure)
        self.transport.enqueue(lambda rec: ok([1, 2]))
        self.assertEqual(self.client.get_json("/v1/x"), [1, 2])

    def test_instruments_pagination(self):
        self.transport.enqueue(lambda rec: ok({"items": [{"symbol": "A"}], "has_more": True, "next_cursor": "c1"}))
        self.transport.enqueue(lambda rec: ok({"items": [{"symbol": "B"}], "has_more": False}))
        items = self.client.list_instruments()
        self.assertEqual([i["symbol"] for i in items], ["A", "B"])
        self.assertEqual(self.transport.requests[1].query["cursor"], "c1")
        self.assertEqual(self.transport.requests[0].query["asset_class"], "prediction")

    def test_markets_are_chunked_by_100(self):
        symbols = [f"S{i}" for i in range(205)]
        self.transport.default = lambda rec: ok({"items": [{"symbol": s} for s in rec.query["symbols"].split(",")]})
        markets = self.client.get_markets(symbols)
        self.assertEqual(len(markets), 205)
        self.assertEqual([len(r.query["symbols"].split(",")) for r in self.transport.requests], [100, 100, 5])
        self.assertTrue(all(r.method == "GET" for r in self.transport.requests))

    def test_fills_cursor_advances(self):
        self.transport.enqueue(lambda rec: ok({"items": [{"seq": 3}, {"seq": 7}], "has_more": False}))
        items, cursor = self.client.list_fills(after=1)
        self.assertEqual(len(items), 2)
        self.assertEqual(cursor, 7)

    def test_cancel_semantics(self):
        self.transport.enqueue(lambda rec: ok({"id": "ord_1", "status": "accepted"}, 202))
        self.assertEqual(self.client.cancel_order("ord_1")["id"], "ord_1")
        self.transport.enqueue(lambda rec: err(404, "not_found"))
        self.assertIsNone(self.client.cancel_order("ord_1"))
        self.transport.enqueue(lambda rec: err(409, "already_final"))
        self.assertIsNone(self.client.cancel_order("ord_1"))
        self.transport.enqueue(network_failure)
        self.assertIsNone(self.client.cancel_order("ord_1"))
        self.assertEqual(self.transport.requests[-1].method, "DELETE")

    def test_key_never_reaches_logs_or_outcomes(self):
        logger = logging.getLogger("bot.api")
        records = []

        class Capture(logging.Handler):
            def emit(self, record):
                records.append(record.getMessage())

        capture = Capture()
        logger.addHandler(capture)
        old_level = logger.level
        logger.setLevel(logging.DEBUG)
        try:
            def noisy(rec):
                if rec.method != "POST":
                    return ok({"items": [], "has_more": False})
                posts = len(self.transport.posts())
                if posts == 1:
                    return network_failure(rec)
                if posts == 2:
                    return err(503, "signing_unavailable", headers={"Retry-After": "1"})
                return accept(rec)

            self.transport.default = noisy
            outcome = self._order()
        finally:
            logger.removeHandler(capture)
            logger.setLevel(old_level)
        blob = "\n".join(records) + repr(outcome) + repr(self.config) + json.dumps(self.config.public_dict())
        self.assertNotIn(KEY, blob)
        self.assertIn("Bearer", repr(self.transport.posts()[0].headers))

    def test_window_query_shape(self):
        self.transport.default = lambda rec: ok({"gates": {}})
        self.client.get_window("some-handle", "2026-12-26T23:47:00Z", "2027-01-02T23:47:00Z")
        rec = self.transport.requests[0]
        self.assertEqual(rec.path, "/v1/agents/some-handle/window")
        self.assertEqual(rec.query["class"], "prediction")
        self.assertEqual(rec.query["from"], "2026-12-26T23:47:00Z")


class TestTransports(unittest.TestCase):
    def test_read_only_transport_blocks_writes(self):
        inner = FakeTransport()
        inner.default = lambda rec: ok({})
        ro = ReadOnlyTransport(inner)
        ro.request("GET", "http://x/v1/account", {}, None, 1)
        with self.assertRaises(Exception):
            ro.request("POST", "http://x/v1/orders", {}, b"{}", 1)
        with self.assertRaises(Exception):
            ro.request("DELETE", "http://x/v1/orders/1", {}, None, 1)
        self.assertEqual(len(ro.blocked), 2)
        self.assertEqual(inner.requests[0].method, "GET")

    def test_urllib_transport_is_default(self):
        client = ApiClient(Config())
        self.assertIsInstance(client.transport, UrllibTransport)
        self.assertIsInstance(HttpResponse(200), HttpResponse)


if __name__ == "__main__":
    unittest.main()
