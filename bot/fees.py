"""Fees and edge arithmetic for binary contracts.

The venue charges the taker ``0.05 * qty * p * (1 - p)`` per fill and the
maker nothing.  Prices are Decimal throughout.
"""

from __future__ import annotations

from decimal import Decimal

from bot.config import MAKER_RATE, TAKER_RATE
from bot.num import D

ONE = Decimal("1")


def taker_fee(qty, price) -> Decimal:
    q, p = D(qty), D(price)
    return TAKER_RATE * q * p * (ONE - p)


def maker_fee(qty, price) -> Decimal:
    return MAKER_RATE * D(qty)


def fee_for(liquidity: str, qty, price) -> Decimal:
    return taker_fee(qty, price) if liquidity == "taker" else maker_fee(qty, price)


def net_return_to_par(price) -> Decimal:
    """Gross return of a fill held to a $1 payout: (1 - p) / p."""
    p = D(price)
    if p <= 0:
        raise ValueError("price must be positive")
    return (ONE - p) / p


def maker_net_return(price) -> Decimal:
    """Net of the (zero) maker fee."""
    return net_return_to_par(price)


def net_sell_proceeds(qty, price) -> Decimal:
    """Cash from a taker sell of ``qty`` at ``price`` after the taker fee."""
    q, p = D(qty), D(price)
    return q * p - taker_fee(q, p)


def net_buy_cost(qty, price) -> Decimal:
    """Cash for a taker buy of ``qty`` at ``price`` including the taker fee."""
    q, p = D(qty), D(price)
    return q * p + taker_fee(q, p)


def complement_net_space(ask_yes, ask_no) -> Decimal:
    """Riskless edge per share of buying one Yes and one No at the touch, after taker fees.

    Both legs together pay exactly $1 at resolution, so the space is
    ``1 - (ask_yes + ask_no) - fee(ask_yes) - fee(ask_no)``.
    """
    ay, an = D(ask_yes), D(ask_no)
    return ONE - ay - an - taker_fee(ONE, ay) - taker_fee(ONE, an)
