"""Near-settlement exits.

R2  protective: the mark falls 4c under the fill baseline or 3.5c under its
    high-water mark, a crypto contract's |z| collapses below 2.5, the market
    is proposed/disputed, or top-3 bid depth drops under 2x the position:
    escape now and blacklist the contract for 24 hours.
R3  lock: bid >= 0.995 with more than 12 hours to expiry: sell early, the
    remaining upside is not worth the tail.
R4  flatten: from 22:00 UTC on the last day cancel everything and close every
    position whose bid is under 0.995 or whose market does not resolve before
    the window ends; 23:30 UTC the book is shut for good.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from decimal import Decimal

from bot.clock import FLATTEN, FLATTEN_RETRY, WINDOW_END, phase_at
from bot.config import Config
from bot.market_data import Book
from bot.risk import PositionView

R2_STOP = "R2_STOP"
R2_RETRACE = "R2_RETRACE"
R2_Z = "R2_CRYPTO_Z"
R2_DISPUTED = "R2_DISPUTED"
R2_DEPTH = "R2_DEPTH"
R3_LOCK = "R3_LOCK"
R4_FLATTEN = "R4_FLATTEN"
LOCK_PROFIT = "LOCK_PROFIT"
BREAKER_REDUCE = "BREAKER_REDUCE"

PROTECTIVE = (R2_STOP, R2_RETRACE, R2_Z, R2_DISPUTED, R2_DEPTH)


@dataclass
class ExitSignal:
    symbol: str
    rule: str
    reason: str
    blacklist: bool = False
    blacklist_hours: float = 24.0


def effective_mark(position: PositionView, book: Book | None, now: datetime,
                   max_age: float) -> Decimal | None:
    """Fresh best bid if we have one; otherwise whatever mark the position carries."""
    if book is not None and book.is_valid(now, max_age):
        return book.best_bid
    return position.mark


def evaluate(position: PositionView, book: Book | None, now: datetime, config: Config, *,
             z: float | None = None, disputed: bool = False, tte_seconds: float | None = None,
             stop_override: Decimal | None = None) -> ExitSignal | None:
    """The first exit rule that fires for a position, most severe first."""
    if position.qty <= 0:
        return None
    if disputed:
        return ExitSignal(position.symbol, R2_DISPUTED, "market proposed/disputed", blacklist=True)
    mark = effective_mark(position, book, now, config.book_max_age)
    if mark is None:
        return None

    stop = stop_override if stop_override is not None else config.r2_stop
    if mark <= position.baseline_price - stop:
        return ExitSignal(position.symbol, R2_STOP,
                          f"mark {mark} <= baseline {position.baseline_price} - {stop}", blacklist=True)
    if position.max_mark - mark >= config.r2_retrace:
        return ExitSignal(position.symbol, R2_RETRACE, f"retrace {position.max_mark} -> {mark}",
                          blacklist=True)
    if position.cluster_key.startswith("crypto:") and z is not None and abs(z) < config.crypto_exit_abs_z:
        return ExitSignal(position.symbol, R2_Z, f"|z| {abs(z):.2f} < {config.crypto_exit_abs_z}",
                          blacklist=True)
    if book is not None and book.is_valid(now, config.book_max_age) \
            and book.top_depth("bid", 3) < config.r2_depth_multiple * position.qty:
        return ExitSignal(position.symbol, R2_DEPTH,
                          f"top-3 bid depth {book.top_depth('bid', 3)} < {config.r2_depth_multiple}x {position.qty}",
                          blacklist=True)
    if mark >= config.r3_bid and tte_seconds is not None and tte_seconds > config.r3_min_tte_hours * 3600:
        return ExitSignal(position.symbol, R3_LOCK, f"bid {mark} >= {config.r3_bid} with >12h to expiry")
    return None


def resolves_before_window_end(now: datetime, tte_seconds: float | None) -> bool:
    return tte_seconds is not None and tte_seconds > 0 and now + timedelta(seconds=tte_seconds) <= WINDOW_END


def must_flatten(mark: Decimal | None, now: datetime, config: Config, *,
                 tte_seconds: float | None = None) -> bool:
    """R4: true for every position that may not be carried to the window's end."""
    if phase_at(now) not in (FLATTEN, FLATTEN_RETRY):
        return False
    if resolves_before_window_end(now, tte_seconds) and mark is not None and mark >= config.r4_keep_bid:
        return False
    return True
