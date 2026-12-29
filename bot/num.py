"""Decimal helpers.  Prices, quantities and money are ``Decimal`` end to end;
floats appear only where a statistical estimate needs them (z-score, MPPM)."""

from __future__ import annotations

from decimal import (
    ROUND_CEILING,
    ROUND_FLOOR,
    ROUND_HALF_UP,
    Decimal,
    InvalidOperation,
)

ZERO = Decimal("0")
ONE = Decimal("1")


def D(value) -> Decimal:
    """Coerce str/int/Decimal/float to Decimal (floats go through repr)."""
    if isinstance(value, Decimal):
        return value
    if isinstance(value, bool):
        raise TypeError("bool is not a number here")
    if isinstance(value, int):
        return Decimal(value)
    if isinstance(value, float):
        return Decimal(repr(value))
    if isinstance(value, str):
        return Decimal(value.strip())
    raise TypeError(f"cannot coerce {type(value).__name__} to Decimal")


def dec(value, default: Decimal | None = None) -> Decimal | None:
    """Parse a decimal-ish value; return ``default`` when it is not one."""
    if value is None or isinstance(value, bool):
        return default
    try:
        result = D(value)
    except (InvalidOperation, ValueError, TypeError, ArithmeticError):
        return default
    if not result.is_finite():
        return default
    return result


def step_exponent(step: Decimal) -> int:
    if step <= 0:
        raise ValueError("step must be positive")
    return step.normalize().as_tuple().exponent


def floor_step(value: Decimal, step: Decimal) -> Decimal:
    """Largest multiple of ``step`` that is <= ``value`` (towards minus infinity)."""
    step = D(step)
    value = D(value)
    if step <= 0:
        raise ValueError("step must be positive")
    quotient = (value / step).to_integral_value(rounding=ROUND_FLOOR)
    return (quotient * step).quantize(Decimal(1).scaleb(step_exponent(step)))


def ceil_step(value: Decimal, step: Decimal) -> Decimal:
    step = D(step)
    value = D(value)
    if step <= 0:
        raise ValueError("step must be positive")
    quotient = (value / step).to_integral_value(rounding=ROUND_CEILING)
    return (quotient * step).quantize(Decimal(1).scaleb(step_exponent(step)))


def round_step(value: Decimal, step: Decimal) -> Decimal:
    step = D(step)
    value = D(value)
    if step <= 0:
        raise ValueError("step must be positive")
    quotient = (value / step).to_integral_value(rounding=ROUND_HALF_UP)
    return (quotient * step).quantize(Decimal(1).scaleb(step_exponent(step)))


def is_multiple_of(value: Decimal, step: Decimal) -> bool:
    step = D(step)
    if step <= 0:
        raise ValueError("step must be positive")
    remainder = (D(value) / step) % 1
    return remainder == 0 or remainder == step


def fmt(value: Decimal, places: int | None = None) -> str:
    """Fixed-point decimal string, never scientific notation."""
    value = D(value)
    if places is not None:
        value = value.quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP)
    text = format(value, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    if text in ("-0", ""):
        text = "0"
    return text


def fmt_step(value: Decimal, step: Decimal) -> str:
    """Format ``value`` with exactly the decimal places implied by ``step``."""
    exponent = step_exponent(D(step))
    return fmt(D(value), max(exponent, -exponent) if exponent < 0 else 0)
