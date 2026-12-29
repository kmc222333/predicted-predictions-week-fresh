"""Scoring and risk metrics: annualised MPPM at risk aversion 10, drawdowns.

MPPM(gamma) = (days_per_year / (1 - gamma)) * ln( mean_t( ((1 + r_t) / (1 + rf_t)) ** (1 - gamma) ) )

With gamma = 10 the exponent is -9, so a single deep loss day is punished far
more than several flat days: the measure rewards small, steady, positive
excess returns and nothing else.
"""

from __future__ import annotations

import math
from decimal import Decimal
from typing import Iterable, Sequence


def mppm(returns: Sequence[float], rfs: Sequence[float] | None = None, gamma: float = 10.0,
         days_per_year: float = 365.0) -> float:
    """Annualised manipulation-proof performance measure.

    ``returns`` are per-split simple returns; ``rfs`` the matching per-split
    risk-free returns (zero when omitted).
    """
    if gamma == 1.0:
        raise ValueError("gamma=1 has no closed form here")
    if not returns:
        return 0.0
    if rfs is None:
        rfs = [0.0] * len(returns)
    if len(rfs) != len(returns):
        raise ValueError("returns and rfs must have the same length")
    total = 0.0
    for r, rf in zip(returns, rfs):
        if r <= -1.0:
            return -math.inf
        if rf <= -1.0:
            raise ValueError("risk-free return of -100% is not a number")
        base = (1.0 + r) / (1.0 + rf)
        total += base ** (1.0 - gamma)
    mean = total / len(returns)
    if mean <= 0.0:
        return -math.inf
    return (days_per_year / (1.0 - gamma)) * math.log(mean)


def mppm_gamma10(returns: Sequence[float], rfs: Sequence[float] | None = None) -> float:
    return mppm(returns, rfs, gamma=10.0, days_per_year=365.0)


def daily_returns(equity: Sequence[Decimal | float | str]) -> list[float]:
    """Simple returns between consecutive equity marks."""
    values = [float(x) for x in equity]
    out = []
    for prev, cur in zip(values, values[1:]):
        if prev <= 0:
            raise ValueError("equity must be positive")
        out.append(cur / prev - 1.0)
    return out


def max_drawdown(equity: Iterable[Decimal | float | str]) -> float:
    """Largest peak-to-trough fall as a non-negative fraction."""
    peak = -math.inf
    worst = 0.0
    for value in equity:
        current = float(value)
        if current > peak:
            peak = current
        if peak > 0:
            worst = max(worst, 1.0 - current / peak)
    return worst


def total_return(equity: Sequence[Decimal | float | str]) -> float:
    if len(equity) < 2:
        return 0.0
    start = float(equity[0])
    if start <= 0:
        raise ValueError("equity must be positive")
    return float(equity[-1]) / start - 1.0
