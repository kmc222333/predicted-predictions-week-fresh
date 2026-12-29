"""Clock abstraction and the competition window calendar.

Every instant the bot reasons about is an aware UTC ``datetime``.  Live code
uses :class:`SystemClock`; tests inject :class:`SimClock` and run the whole
seven-day window in milliseconds.
"""

from __future__ import annotations

import threading
import time
from datetime import datetime, timedelta, timezone
from typing import Protocol

from bot.config import (
    ENGINE_C_AFTER,
    R4_FLATTEN_END,
    R4_FLATTEN_START,
    R4_HALT,
    R4_NO_NEW_ENTRIES,
    WINDOW_END,
    WINDOW_START,
)

UTC = timezone.utc

# Genesis Lock: an agent created before this instant fails the genesis_clean gate.
GENESIS_AFTER = datetime(2026, 12, 26, 18, 30, 0, tzinfo=UTC)

# Window phases, in chronological order.
PRE_WINDOW = "PRE_WINDOW"
TRADING = "TRADING"
NO_NEW_ENTRY = "NO_NEW_ENTRY"
FLATTEN = "FLATTEN"
FLATTEN_RETRY = "FLATTEN_RETRY"
HALTED = "HALTED"


class Clock(Protocol):
    def now(self) -> datetime: ...

    def monotonic(self) -> float: ...

    def sleep(self, seconds: float) -> None: ...


class SystemClock:
    """Wall clock.  ``sleep`` is real."""

    def now(self) -> datetime:
        return datetime.now(UTC)

    def monotonic(self) -> float:
        return time.monotonic()

    def sleep(self, seconds: float) -> None:
        if seconds > 0:
            time.sleep(seconds)


class SimClock:
    """Virtual clock.  ``sleep`` advances virtual time instantly.

    ``add_callback`` lets a simulation (the test venue) evolve state whenever
    virtual time moves; callbacks receive the new ``now`` after each advance.
    """

    def __init__(self, start: datetime):
        if start.tzinfo is None:
            raise ValueError("SimClock needs an aware datetime")
        self._now = start.astimezone(UTC)
        self._mono = 0.0
        self._lock = threading.Lock()
        self.sleep_calls = 0
        self._callbacks: list = []

    def now(self) -> datetime:
        with self._lock:
            return self._now

    def monotonic(self) -> float:
        with self._lock:
            return self._mono

    def sleep(self, seconds: float) -> None:
        self.advance(seconds)

    def add_callback(self, callback) -> None:
        self._callbacks.append(callback)

    def advance(self, seconds: float) -> datetime:
        with self._lock:
            self.sleep_calls += 1
            if seconds > 0:
                self._now = self._now + timedelta(seconds=seconds)
                self._mono += seconds
            now = self._now
        for callback in list(self._callbacks):
            callback(now)
        return now

    def set_to(self, moment: datetime) -> None:
        with self._lock:
            self._now = moment.astimezone(UTC)


def to_utc(moment: datetime) -> datetime:
    if moment.tzinfo is None:
        raise ValueError("naive datetime refused: every instant must be aware")
    return moment.astimezone(UTC)


def parse_iso(text: str) -> datetime:
    """Parse an RFC 3339 timestamp such as ``2026-12-26T23:47:00Z``."""
    return to_utc(datetime.fromisoformat(text.replace("Z", "+00:00")))


def iso(moment: datetime) -> str:
    """Canonical storage form: UTC, millisecond precision, ``Z`` suffix.

    Lexicographic order equals chronological order, so stored timestamps can
    be compared as strings inside SQLite.
    """
    text = to_utc(moment).strftime("%Y-%m-%dT%H:%M:%S.%f")
    return text[:-3] + "Z"


def phase_at(now: datetime) -> str:
    now = to_utc(now)
    if now >= R4_HALT:
        return HALTED
    if now >= R4_FLATTEN_END:
        return FLATTEN_RETRY
    if now >= R4_FLATTEN_START:
        return FLATTEN
    if now >= R4_NO_NEW_ENTRIES:
        return NO_NEW_ENTRY
    if now >= WINDOW_START:
        return TRADING
    return PRE_WINDOW


def in_window(now: datetime) -> bool:
    now = to_utc(now)
    return WINDOW_START <= now < WINDOW_END


def new_entries_allowed(now: datetime) -> bool:
    """True while the bot may still open regular positions."""
    return phase_at(now) == TRADING


def utc_day(moment: datetime) -> str:
    return to_utc(moment).strftime("%Y-%m-%d")


def window_days() -> list[str]:
    """The eight UTC calendar days the window is split on."""
    days = []
    cursor = WINDOW_START
    while cursor < WINDOW_END:
        days.append(cursor.strftime("%Y-%m-%d"))
        cursor = (cursor + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    return days


def seconds_until(moment: datetime, now: datetime) -> float:
    return (to_utc(moment) - to_utc(now)).total_seconds()


def engine_c_active(now: datetime) -> bool:
    return to_utc(now) >= ENGINE_C_AFTER and in_window(now)
