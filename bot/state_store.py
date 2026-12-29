"""Durable state: SQLite (WAL + synchronous=FULL) behind a single-instance lock.

Everything lives outside the repository, under ``BOT_STATE_DIR`` (default
``~/.local/state/predicted-predictions-week``), directory 0700 and files 0600.

The order ledger is the idempotency anchor: a ``prepared`` row is committed
*before* the order is sent, so a crash can never lose the fact that a
``client_order_id`` has been handed out, and a restarted bot can ask the venue
about it instead of guessing (which is what produces 409s).
"""

from __future__ import annotations

import fcntl
import json
import os
import sqlite3
import stat
import threading
from pathlib import Path

from bot.num import D, dec

DB_NAME = "state.sqlite3"
LOCK_NAME = "bot.lock"

DIR_MODE = 0o700
FILE_MODE = 0o600

# order ledger statuses
PREPARED = "prepared"
ACCEPTED = "accepted"
PARTIALLY_FILLED = "partially_filled"
FILLED = "filled"
CANCELLED = "cancelled"
REJECTED = "rejected"
EXPIRED = "expired"
ABANDONED = "abandoned"      # prepared, venue never saw it, restart gave up on it
CONFLICT = "conflict"        # 409 idempotency_conflict: needs a human
OPEN_STATUSES = frozenset({ACCEPTED, PARTIALLY_FILLED})
FINAL_STATUSES = frozenset({FILLED, CANCELLED, REJECTED, EXPIRED})
TERMINAL_STATUSES = FINAL_STATUSES | {ABANDONED, CONFLICT}
VENUE_FINAL = frozenset({"filled", "cancelled", "rejected", "expired"})

KV_NEXT_N = "next_n"
KV_TIER3_COUNT = "tier3_count"
KV_PEAK_EQUITY = "peak_equity"
KV_PERMANENT_STOP = "permanent_stop_regular"
KV_FILLS_CURSOR = "fills_cursor"
KV_REALIZED_CUM = "realized_cumulative"

SCHEMA = """
CREATE TABLE IF NOT EXISTS kv_meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS order_ledger (
    client_order_id TEXT PRIMARY KEY,
    n               INTEGER NOT NULL UNIQUE,
    status          TEXT NOT NULL,
    symbol          TEXT NOT NULL,
    side            TEXT NOT NULL,
    asset_class     TEXT NOT NULL,
    order_type      TEXT NOT NULL,
    time_in_force   TEXT NOT NULL,
    qty             TEXT,
    notional        TEXT,
    limit_price     TEXT,
    engine          TEXT NOT NULL,
    purpose         TEXT NOT NULL,
    body_hash       TEXT NOT NULL,
    payload_json    TEXT NOT NULL,
    order_id        TEXT,
    venue_seq       INTEGER,
    event_seq       INTEGER,
    receipt_json    TEXT,
    filled_qty      TEXT NOT NULL DEFAULT '0',
    avg_fill_price  TEXT,
    fees            TEXT NOT NULL DEFAULT '0',
    reason          TEXT,
    attempts        INTEGER NOT NULL DEFAULT 0,
    created_at      TEXT NOT NULL,
    accepted_at     TEXT,
    closed_at       TEXT,
    updated_at      TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS order_ledger_status ON order_ledger(status);
CREATE INDEX IF NOT EXISTS order_ledger_symbol ON order_ledger(symbol);
CREATE TABLE IF NOT EXISTS fills (
    fill_id         TEXT PRIMARY KEY,
    order_id        TEXT,
    client_order_id TEXT,
    symbol          TEXT NOT NULL,
    side            TEXT NOT NULL,
    qty             TEXT NOT NULL,
    price           TEXT NOT NULL,
    fees            TEXT NOT NULL,
    liquidity       TEXT,
    rule            TEXT,
    filled_at       TEXT NOT NULL,
    seq             INTEGER,
    bid_at_fill     TEXT
);
CREATE INDEX IF NOT EXISTS fills_client ON fills(client_order_id);
CREATE TABLE IF NOT EXISTS positions_local (
    symbol        TEXT PRIMARY KEY,
    qty           TEXT NOT NULL,
    avg_cost      TEXT NOT NULL,
    baseline_cost TEXT NOT NULL,
    max_mark      TEXT,
    engine        TEXT,
    purpose       TEXT,
    event_id      TEXT,
    cluster_key   TEXT,
    opened_at     TEXT NOT NULL,
    updated_at    TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS daily_state (
    day           TEXT PRIMARY KEY,
    open_equity   TEXT,
    open_realized TEXT,
    open_fees     TEXT,
    high_equity   TEXT,
    breaker_level INTEGER NOT NULL DEFAULT 0,
    locked        INTEGER NOT NULL DEFAULT 0,
    halted        INTEGER NOT NULL DEFAULT 0,
    new_exposure  TEXT NOT NULL DEFAULT '0',
    realized_today TEXT NOT NULL DEFAULT '0',
    updated_at    TEXT
);
CREATE TABLE IF NOT EXISTS blacklist (
    symbol     TEXT PRIMARY KEY,
    reason     TEXT NOT NULL,
    until_ts   TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS cycle_log (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    ts           TEXT NOT NULL,
    phase        TEXT,
    equity       TEXT,
    exposure     TEXT,
    breaker      INTEGER,
    positions    INTEGER,
    open_orders  INTEGER,
    window_fills INTEGER,
    note         TEXT
);
"""


class AlreadyRunning(RuntimeError):
    """Another instance holds the single-instance lock."""


class LedgerConflict(RuntimeError):
    """A ``client_order_id`` was handed out twice (must never happen)."""


def _chmod(path: Path, mode: int) -> None:
    try:
        os.chmod(path, mode)
    except FileNotFoundError:
        pass


class StateStore:
    def __init__(self, state_dir: os.PathLike | str):
        self.state_dir = Path(state_dir)
        self.path = self.state_dir / DB_NAME
        self.lock_path = self.state_dir / LOCK_NAME
        self.conn: sqlite3.Connection | None = None
        self._lock_fd: int | None = None
        self._lock = threading.RLock()

    # ------------------------------------------------------------ lifecycle
    def open(self) -> "StateStore":
        with self._lock:
            if self.conn is not None:
                return self
            os.makedirs(self.state_dir, exist_ok=True)
            if stat.S_IMODE(os.stat(self.state_dir).st_mode) != DIR_MODE:
                os.chmod(self.state_dir, DIR_MODE)
            fd = os.open(self.lock_path, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, FILE_MODE)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except (BlockingIOError, OSError) as exc:
                os.close(fd)
                raise AlreadyRunning(
                    f"another bot instance holds {self.lock_path}"
                ) from exc
            _chmod(self.lock_path, FILE_MODE)
            self._lock_fd = fd
            try:
                if not self.path.exists():
                    fd_db = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, FILE_MODE)
                    os.close(fd_db)
                self.conn = sqlite3.connect(
                    str(self.path), timeout=5.0, isolation_level=None, check_same_thread=False
                )
                self.conn.row_factory = sqlite3.Row
                cur = self.conn.cursor()
                cur.execute("PRAGMA journal_mode=WAL")
                cur.execute("PRAGMA synchronous=FULL")
                cur.execute("PRAGMA busy_timeout=5000")
                cur.execute("PRAGMA foreign_keys=ON")
                cur.executescript(SCHEMA)
                self.conn.execute(
                    "INSERT OR IGNORE INTO kv_meta(key, value) VALUES (?, ?)", (KV_NEXT_N, "1")
                )
                self._enforce_file_modes()
            except BaseException:
                self._release_lock()
                raise
            return self

    def _enforce_file_modes(self) -> None:
        for name in (DB_NAME, DB_NAME + "-wal", DB_NAME + "-shm", LOCK_NAME):
            _chmod(self.state_dir / name, FILE_MODE)

    def _release_lock(self) -> None:
        if self._lock_fd is not None:
            try:
                fcntl.flock(self._lock_fd, fcntl.LOCK_UN)
            except OSError:
                pass
            try:
                os.close(self._lock_fd)
            except OSError:
                pass
            self._lock_fd = None

    def close(self) -> None:
        with self._lock:
            if self.conn is not None:
                try:
                    self.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                except sqlite3.Error:
                    pass
                self.conn.close()
                self.conn = None
            self._release_lock()

    def __enter__(self) -> "StateStore":
        return self.open()

    def __exit__(self, *exc) -> None:
        self.close()

    @property
    def is_open(self) -> bool:
        return self.conn is not None

    def _db(self) -> sqlite3.Connection:
        if self.conn is None:
            raise RuntimeError("StateStore is not open")
        return self.conn

    # ------------------------------------------------------------ kv
    def kv_get(self, key: str, default: str | None = None) -> str | None:
        with self._lock:
            row = self._db().execute("SELECT value FROM kv_meta WHERE key=?", (key,)).fetchone()
            return default if row is None else row["value"]

    def kv_set(self, key: str, value: str) -> None:
        with self._lock:
            self._db().execute(
                "INSERT INTO kv_meta(key, value) VALUES(?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (key, str(value)),
            )

    def kv_get_decimal(self, key: str, default: str = "0") -> D:
        return dec(self.kv_get(key), None) or D(default)

    # ------------------------------------------------------------ order ids
    def next_order_n(self) -> int:
        """Hand out the next order sequence number, durably and atomically."""
        with self._lock:
            db = self._db()
            db.execute("BEGIN IMMEDIATE")
            try:
                row = db.execute("SELECT value FROM kv_meta WHERE key=?", (KV_NEXT_N,)).fetchone()
                current = int(row["value"]) if row is not None else 1
                db.execute(
                    "UPDATE kv_meta SET value=? WHERE key=?", (str(current + 1), KV_NEXT_N)
                )
                db.execute("COMMIT")
            except BaseException:
                db.execute("ROLLBACK")
                raise
            return current

    # ------------------------------------------------------------ order ledger
    def insert_prepared(self, *, client_order_id: str, n: int, body: dict, body_hash: str,
                        engine: str, purpose: str, created_at: str, reason: str | None = None) -> dict:
        """Commit the prepared row before the order leaves the process.

        ``reason`` carries the strategy's own note (``a_maker_maker``,
        ``b_complement`` ...); the venue's refusal or cancel reason replaces it
        only when there is one.
        """
        with self._lock:
            payload = json.dumps(body, sort_keys=True, separators=(",", ":"))
            try:
                self._db().execute(
                    "INSERT INTO order_ledger(client_order_id, n, status, symbol, side, asset_class,"
                    " order_type, time_in_force, qty, notional, limit_price, engine, purpose,"
                    " body_hash, payload_json, reason, created_at, updated_at)"
                    " VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        client_order_id, n, PREPARED, body["symbol"], body["side"], body["asset_class"],
                        body["type"], body["time_in_force"], body.get("qty"), body.get("notional"),
                        body.get("limit_price"), engine, purpose, body_hash, payload, reason, created_at, created_at,
                    ),
                )
            except sqlite3.IntegrityError as exc:
                raise LedgerConflict(f"client_order_id {client_order_id} already issued") from exc
            return self.order(client_order_id)

    def update_order(self, client_order_id: str, **fields) -> None:
        if not fields:
            return
        with self._lock:
            assignments = ", ".join(f"{name}=?" for name in fields)
            values = list(fields.values()) + [client_order_id]
            self._db().execute(
                f"UPDATE order_ledger SET {assignments} WHERE client_order_id=?", values
            )

    def order(self, client_order_id: str) -> dict | None:
        with self._lock:
            row = self._db().execute(
                "SELECT * FROM order_ledger WHERE client_order_id=?", (client_order_id,)
            ).fetchone()
            return dict(row) if row is not None else None

    def orders(self, statuses=None, symbols=None) -> list[dict]:
        with self._lock:
            sql = "SELECT * FROM order_ledger"
            clauses, params = [], []
            if statuses:
                clauses.append("status IN (%s)" % ",".join("?" * len(statuses)))
                params.extend(statuses)
            if symbols:
                clauses.append("symbol IN (%s)" % ",".join("?" * len(symbols)))
                params.extend(symbols)
            if clauses:
                sql += " WHERE " + " AND ".join(clauses)
            sql += " ORDER BY n"
            return [dict(r) for r in self._db().execute(sql, params)]

    def open_orders(self, symbols=None) -> list[dict]:
        return self.orders(statuses=OPEN_STATUSES, symbols=symbols)

    def prepared_orders(self) -> list[dict]:
        return self.orders(statuses=[PREPARED])

    def orders_for_symbol(self, symbol: str) -> list[dict]:
        return self.orders(symbols=[symbol])

    def count(self, table: str, where: str = "", params: tuple = ()) -> int:
        with self._lock:
            sql = f"SELECT COUNT(*) AS c FROM {table}"
            if where:
                sql += f" WHERE {where}"
            return int(self._db().execute(sql, params).fetchone()["c"])

    # ------------------------------------------------------------ fills
    def record_fill(self, *, fill_id: str, order_id: str, client_order_id: str, symbol: str,
                    side: str, qty, price, fees, liquidity: str | None, rule: str | None,
                    filled_at: str, seq: int | None, bid_at_fill=None) -> bool:
        """Insert a fill once; returns False when it was already recorded."""
        with self._lock:
            cur = self._db().execute(
                "INSERT OR IGNORE INTO fills(fill_id, order_id, client_order_id, symbol, side, qty,"
                " price, fees, liquidity, rule, filled_at, seq, bid_at_fill)"
                " VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (fill_id, order_id, client_order_id, symbol, side, str(qty), str(price), str(fees),
                 liquidity, rule, filled_at, seq, None if bid_at_fill is None else str(bid_at_fill)),
            )
            return cur.rowcount == 1

    def fills(self, client_order_id: str | None = None, symbol: str | None = None) -> list[dict]:
        with self._lock:
            sql = "SELECT * FROM fills"
            clauses, params = [], []
            if client_order_id:
                clauses.append("client_order_id=?")
                params.append(client_order_id)
            if symbol:
                clauses.append("symbol=?")
                params.append(symbol)
            if clauses:
                sql += " WHERE " + " AND ".join(clauses)
            sql += " ORDER BY seq, filled_at"
            return [dict(r) for r in self._db().execute(sql, params)]

    # ------------------------------------------------------------ positions
    def positions(self) -> list[dict]:
        with self._lock:
            return [dict(r) for r in self._db().execute(
                "SELECT * FROM positions_local ORDER BY symbol")]

    def position(self, symbol: str) -> dict | None:
        with self._lock:
            row = self._db().execute(
                "SELECT * FROM positions_local WHERE symbol=?", (symbol,)).fetchone()
            return dict(row) if row is not None else None

    def upsert_position(self, **fields) -> None:
        with self._lock:
            names = list(fields)
            sql = (
                f"INSERT INTO positions_local({', '.join(names)}) VALUES({', '.join('?' * len(names))})"
                " ON CONFLICT(symbol) DO UPDATE SET "
                + ", ".join(f"{n}=excluded.{n}" for n in names if n != "symbol")
            )
            self._db().execute(sql, [fields[n] for n in names])

    def update_position(self, symbol: str, **fields) -> None:
        """Update some columns of an existing position row (no insert)."""
        if not fields:
            return
        with self._lock:
            assignments = ", ".join(f"{name}=?" for name in fields)
            self._db().execute(f"UPDATE positions_local SET {assignments} WHERE symbol=?",
                               list(fields.values()) + [symbol])

    def delete_position(self, symbol: str) -> None:
        with self._lock:
            self._db().execute("DELETE FROM positions_local WHERE symbol=?", (symbol,))

    # ------------------------------------------------------------ daily
    def daily(self, day: str) -> dict:
        with self._lock:
            row = self._db().execute("SELECT * FROM daily_state WHERE day=?", (day,)).fetchone()
            if row is None:
                return {"day": day, "open_equity": None, "open_realized": None, "open_fees": None,
                        "high_equity": None, "breaker_level": 0, "locked": 0, "halted": 0,
                        "new_exposure": "0", "realized_today": "0", "updated_at": None}
            return dict(row)

    def daily_update(self, day: str, **fields) -> None:
        with self._lock:
            self._db().execute("INSERT OR IGNORE INTO daily_state(day) VALUES(?)", (day,))
            assignments = ", ".join(f"{name}=?" for name in fields)
            self._db().execute(
                f"UPDATE daily_state SET {assignments} WHERE day=?", list(fields.values()) + [day]
            )

    # ------------------------------------------------------------ blacklist
    def blacklist_add(self, symbol: str, reason: str, until_ts: str, created_at: str) -> None:
        with self._lock:
            self._db().execute(
                "INSERT INTO blacklist(symbol, reason, until_ts, created_at) VALUES(?,?,?,?)"
                " ON CONFLICT(symbol) DO UPDATE SET reason=excluded.reason, until_ts=excluded.until_ts,"
                " created_at=excluded.created_at",
                (symbol, reason, until_ts, created_at),
            )

    def blacklist_reason(self, symbol: str, now_iso: str) -> str | None:
        with self._lock:
            row = self._db().execute(
                "SELECT reason, until_ts FROM blacklist WHERE symbol=?", (symbol,)).fetchone()
            if row is None:
                return None
            if row["until_ts"] <= now_iso:
                self._db().execute("DELETE FROM blacklist WHERE symbol=?", (symbol,))
                return None
            return row["reason"]

    def blacklist_purge(self, now_iso: str) -> int:
        with self._lock:
            cur = self._db().execute("DELETE FROM blacklist WHERE until_ts <= ?", (now_iso,))
            return cur.rowcount

    def blacklist_all(self) -> list[dict]:
        with self._lock:
            return [dict(r) for r in self._db().execute("SELECT * FROM blacklist ORDER BY symbol")]

    # ------------------------------------------------------------ cycle log
    def log_cycle(self, **fields) -> None:
        with self._lock:
            names = list(fields)
            self._db().execute(
                f"INSERT INTO cycle_log({', '.join(names)}) VALUES({', '.join('?' * len(names))})",
                [fields[n] for n in names],
            )

    # ------------------------------------------------------------ maintenance
    def checkpoint(self) -> None:
        with self._lock:
            self._db().execute("PRAGMA wal_checkpoint(PASSIVE)")
            self._enforce_file_modes()
