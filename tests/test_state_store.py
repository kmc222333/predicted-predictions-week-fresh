"""State store: durability pragmas, single-instance lock, ledger invariants."""

from __future__ import annotations

import os
import stat
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from decimal import Decimal
from pathlib import Path

from bot import state_store as ss
from bot.clock import UTC, iso, parse_iso
from bot.num import D
from tests import REPO_ROOT
from tests.support import hold_lock_path

NOW = iso(parse_iso("2026-12-27T10:00:00Z"))
LATER = iso(parse_iso("2026-12-28T10:00:01Z"))


def _body(client_order_id="mf1.1a2b3c4d.1", qty="10", limit="0.95"):
    return {
        "client_order_id": client_order_id,
        "symbol": "WILL_X_NO.POLYMARKET",
        "asset_class": "prediction",
        "side": "buy",
        "type": "limit",
        "time_in_force": "gtc",
        "qty": qty,
        "limit_price": limit,
    }


class TestStateStore(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="state-test-"))
        self.store = ss.StateStore(self.tmp / "state").open()

    def tearDown(self):
        self.store.close()
        for p in self.tmp.rglob("*"):
            if p.is_file():
                p.chmod(0o600)
        import shutil
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_pragmas_are_wal_full_and_busy_timeout(self):
        cur = self.store.conn.cursor()
        self.assertEqual(cur.execute("PRAGMA journal_mode").fetchone()[0].lower(), "wal")
        self.assertEqual(cur.execute("PRAGMA synchronous").fetchone()[0], 2)  # FULL
        self.assertEqual(cur.execute("PRAGMA busy_timeout").fetchone()[0], 5000)

    def test_directory_and_files_have_locked_down_modes(self):
        self.assertEqual(stat.S_IMODE(os.stat(self.tmp / "state").st_mode), 0o700)
        self.store.kv_set("x", "y")  # forces a WAL write
        self.store.conn.execute("PRAGMA wal_checkpoint(PASSIVE)")
        self.assertEqual(stat.S_IMODE(os.stat(self.store.path).st_mode), 0o600)
        for name in ("state.sqlite3-wal", "state.sqlite3-shm", "bot.lock"):
            path = self.tmp / "state" / name
            self.assertTrue(path.exists(), name)
            self.assertEqual(stat.S_IMODE(os.stat(path).st_mode), 0o600, name)

    def test_existing_dir_is_tightened(self):
        loose = self.tmp / "loose"
        loose.mkdir(mode=0o755)
        os.chmod(loose, 0o755)
        store = ss.StateStore(loose).open()
        try:
            self.assertEqual(stat.S_IMODE(os.stat(loose).st_mode), 0o700)
        finally:
            store.close()

    def test_second_open_in_same_process_is_refused(self):
        with self.assertRaises(ss.AlreadyRunning):
            ss.StateStore(self.tmp / "state").open()
        self.store.close()
        again = ss.StateStore(self.tmp / "state").open()
        again.close()

    def test_second_process_is_refused_until_first_releases(self):
        holder_dir = self.tmp / "holder"
        proc = subprocess.Popen(
            [sys.executable, hold_lock_path(), str(holder_dir), "3"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        try:
            self.assertIn("locked", proc.stdout.readline(), "holder did not acquire the lock")
            started = time.perf_counter()
            with self.assertRaises(ss.AlreadyRunning):
                ss.StateStore(holder_dir).open()
            self.assertLess(time.perf_counter() - started, 1.5, "must fail fast, not block")
            proc.wait(timeout=10)
        finally:
            for pipe in (proc.stdout, proc.stderr):
                pipe.close()
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)
        # Once the holder exits the lock is free again.
        reopened = ss.StateStore(holder_dir).open()
        reopened.close()

    def test_threaded_second_open_is_refused(self):
        outcome = []

        def attempt():
            try:
                ss.StateStore(self.tmp / "state").open().close()
                outcome.append("opened")
            except ss.AlreadyRunning:
                outcome.append("refused")

        thread = threading.Thread(target=attempt)
        thread.start()
        thread.join()
        self.assertEqual(outcome, ["refused"])

    def test_order_sequence_is_monotonic_across_reopen(self):
        self.assertEqual([self.store.next_order_n() for _ in range(3)], [1, 2, 3])
        self.store.close()
        self.store = ss.StateStore(self.tmp / "state").open()
        self.assertEqual(self.store.next_order_n(), 4)
        self.assertEqual(self.store.next_order_n(), 5)

    def test_prepared_row_is_committed_before_return_and_ids_never_repeat(self):
        row = self.store.insert_prepared(
            client_order_id="mf1.1a2b3c4d.1", n=1, body=_body(), body_hash="h" * 64,
            engine="A", purpose="open", created_at=NOW,
        )
        self.assertEqual(row["status"], ss.PREPARED)
        # A separate connection sees it: it is durably committed.
        import sqlite3
        other = sqlite3.connect(str(self.store.path))
        self.assertEqual(
            other.execute("SELECT status FROM order_ledger WHERE client_order_id=?",
                          ("mf1.1a2b3c4d.1",)).fetchone()[0],
            ss.PREPARED,
        )
        other.close()
        with self.assertRaises(ss.LedgerConflict):
            self.store.insert_prepared(
                client_order_id="mf1.1a2b3c4d.1", n=2, body=_body(qty="11"), body_hash="x" * 64,
                engine="A", purpose="open", created_at=NOW,
            )
        with self.assertRaises(ss.LedgerConflict):
            self.store.insert_prepared(
                client_order_id="mf1.1a2b3c4d.2", n=1, body=_body("mf1.1a2b3c4d.2"), body_hash="x" * 64,
                engine="A", purpose="open", created_at=NOW,
            )
        self.assertEqual(self.store.count("order_ledger"), 1)

    def test_ledger_status_transitions_and_filters(self):
        for n in (1, 2, 3):
            self.store.insert_prepared(
                client_order_id=f"mf1.1a2b3c4d.{n}", n=n, body=_body(f"mf1.1a2b3c4d.{n}"),
                body_hash="h" * 64, engine="A", purpose="open", created_at=NOW,
            )
        self.store.update_order("mf1.1a2b3c4d.1", status=ss.ACCEPTED, order_id="ord_a", venue_seq=1,
                                accepted_at=NOW)
        self.store.update_order("mf1.1a2b3c4d.2", status=ss.PARTIALLY_FILLED, order_id="ord_b",
                                filled_qty="4", venue_seq=2, accepted_at=NOW)
        self.store.update_order("mf1.1a2b3c4d.3", status=ss.REJECTED, order_id=None, reason="stale_quote",
                                closed_at=NOW)
        self.assertEqual([o["client_order_id"] for o in self.store.open_orders()],
                         ["mf1.1a2b3c4d.1", "mf1.1a2b3c4d.2"])
        self.assertEqual([o["client_order_id"] for o in self.store.prepared_orders()], [])
        self.assertEqual([o["client_order_id"] for o in self.store.orders(statuses=[ss.REJECTED])],
                         ["mf1.1a2b3c4d.3"])
        row = self.store.order("mf1.1a2b3c4d.2")
        self.assertEqual(D(row["filled_qty"]), Decimal("4"))
        self.assertEqual(row["limit_price"], "0.95")
        self.assertEqual(row["asset_class"], "prediction")
        self.assertNotIn("api_key", row)

    def test_prepared_rows_survive_crash_and_reopen(self):
        for _ in range(6):
            self.store.next_order_n()
        n = self.store.next_order_n()
        self.assertEqual(n, 7)
        self.store.insert_prepared(
            client_order_id="mf1.1a2b3c4d.7", n=n, body=_body("mf1.1a2b3c4d.7"), body_hash="h" * 64,
            engine="A", purpose="open", created_at=NOW,
        )
        # Simulate a crash: drop the connection without a clean close.
        self.store.conn.close()
        self.store._release_lock()
        self.store = ss.StateStore(self.tmp / "state").open()
        prepared = self.store.prepared_orders()
        self.assertEqual(len(prepared), 1)
        self.assertEqual(prepared[0]["client_order_id"], "mf1.1a2b3c4d.7")
        self.assertEqual(prepared[0]["n"], 7)
        # The sequence was advanced durably before the crash: never reused.
        self.assertEqual(self.store.next_order_n(), 8)

    def test_fills_are_idempotent_by_fill_id(self):
        kwargs = dict(fill_id="fil_1", order_id="ord_1", client_order_id="mf1.1a2b3c4d.1",
                      symbol="WILL_X_NO.POLYMARKET", side="buy", qty="10", price="0.95", fees="0",
                      liquidity="maker", rule="quote_cross", filled_at=NOW, seq=3, bid_at_fill="0.94")
        self.assertTrue(self.store.record_fill(**kwargs))
        self.assertFalse(self.store.record_fill(**kwargs))
        fills = self.store.fills(client_order_id="mf1.1a2b3c4d.1")
        self.assertEqual(len(fills), 1)
        self.assertEqual(D(fills[0]["bid_at_fill"]), Decimal("0.94"))
        self.assertEqual(self.store.fills(symbol="nope"), [])

    def test_positions_daily_kv_and_blacklist(self):
        self.store.upsert_position(symbol="A", qty="10", avg_cost="0.95", baseline_cost="9.4",
                                   max_mark="0.96", engine="A", purpose="open", event_id="evt_a",
                                   cluster_key="c1", opened_at=NOW, updated_at=NOW)
        self.store.upsert_position(symbol="A", qty="15", avg_cost="0.95", baseline_cost="14.1",
                                   max_mark="0.97", engine="A", purpose="open", event_id="evt_a",
                                   cluster_key="c1", opened_at=NOW, updated_at=NOW)
        self.assertEqual(D(self.store.position("A")["qty"]), Decimal("15"))
        self.assertEqual(self.store.position("B"), None)
        self.store.delete_position("A")
        self.assertEqual(self.store.positions(), [])

        self.store.daily_update("2026-12-27", open_equity="100000", high_equity="100100")
        day = self.store.daily("2026-12-27")
        self.assertEqual(day["breaker_level"], 0)
        self.assertEqual(day["open_equity"], "100000")
        self.store.daily_update("2026-12-27", breaker_level=2)
        self.assertEqual(self.store.daily("2026-12-27")["breaker_level"], 2)
        self.assertEqual(self.store.daily("1999-01-01")["locked"], 0)

        self.store.kv_set(ss.KV_TIER3_COUNT, "1")
        self.assertEqual(self.store.kv_get(ss.KV_TIER3_COUNT), "1")
        self.assertEqual(self.store.kv_get_decimal(ss.KV_PEAK_EQUITY, "100"), D(100))
        self.assertIsNone(self.store.kv_get("missing"))

        self.store.blacklist_add("A", "r2_stop", until_iso := LATER, created_at=NOW)
        self.assertEqual(self.store.blacklist_reason("A", NOW), "r2_stop")
        self.assertIsNone(self.store.blacklist_reason("A", LATER))
        self.store.blacklist_add("A", "no_quote", until_iso, created_at=NOW)
        self.store.blacklist_add("B", "no_quote", until_iso, created_at=NOW)
        self.assertEqual(self.store.blacklist_purge(NOW), 0)
        self.assertEqual(self.store.blacklist_purge(LATER), 2)
        self.assertEqual(self.store.blacklist_all(), [])

    def test_cycle_log(self):
        self.store.log_cycle(ts=NOW, phase="TRADING", equity="100000", breaker=0, positions=0,
                             open_orders=0, window_fills=0)
        self.assertEqual(self.store.count("cycle_log"), 1)


if __name__ == "__main__":
    unittest.main()
