"""Free public crypto spot prices and realised volatility, and the
remaining-time log-distance z-score used to gate and exit price-level
contracts.

    z = ln(S / K) / (sigma_annual * sqrt(T_remaining))

For a contract that pays if the price *reaches* K (up-touch) the model
probability of touching grows with z; for a *dip-to* K contract (down-touch)
it grows with -z.  With |z| >= 3.5 the far side is, by this model, pinned.
"""

from __future__ import annotations

import json
import logging
import math
import re
import statistics
import urllib.parse
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from bot.clock import Clock, SystemClock
from bot.config import Config
from bot.http import Transport, UrllibTransport
from bot.num import D, dec

log = logging.getLogger("bot.crypto")

SECONDS_PER_YEAR = 365.0 * 86400.0


@dataclass(frozen=True)
class AssetSpec:
    symbol: str
    kraken_pair: str | None
    coinbase_product: str | None
    vol_floor: float


ASSETS: dict[str, AssetSpec] = {
    "BTC": AssetSpec("BTC", "XBTUSD", "BTC-USD", 0.50),
    "ETH": AssetSpec("ETH", "ETHUSD", "ETH-USD", 0.65),
    "SOL": AssetSpec("SOL", "SOLUSD", "SOL-USD", 0.85),
    "XRP": AssetSpec("XRP", "XRPUSD", "XRP-USD", 0.90),
    "DOGE": AssetSpec("DOGE", "DOGEUSD", "DOGE-USD", 1.00),
    "ADA": AssetSpec("ADA", "ADAUSD", "ADA-USD", 0.90),
    "LINK": AssetSpec("LINK", "LINKUSD", "LINK-USD", 0.90),
    "AVAX": AssetSpec("AVAX", "AVAXUSD", "AVAX-USD", 1.00),
    "SUI": AssetSpec("SUI", "SUIUSD", "SUI-USD", 1.10),
    "HBAR": AssetSpec("HBAR", "HBARUSD", "HBAR-USD", 1.00),
}

ASSET_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("BTC", re.compile(r"\b(bitcoin|btc)\b")),
    ("ETH", re.compile(r"\b(ethereum|eth)\b")),
    ("SOL", re.compile(r"\b(solana|sol)\b")),
    ("XRP", re.compile(r"\b(xrp|ripple)\b")),
    ("DOGE", re.compile(r"\b(dogecoin|doge)\b")),
    ("ADA", re.compile(r"\b(cardano|ada)\b")),
    ("LINK", re.compile(r"\b(chainlink|link)\b")),
    ("AVAX", re.compile(r"\b(avalanche|avax)\b")),
    ("SUI", re.compile(r"\bsui\b")),
    ("HBAR", re.compile(r"\b(hedera|hbar)\b")),
]


def log_distance_z(spot, strike, sigma_annual: float, tte_seconds: float) -> float | None:
    S, K = float(D(spot)), float(D(strike))
    if S <= 0 or K <= 0 or sigma_annual <= 0 or sigma_annual > 5:
        return None
    t_years = max(tte_seconds, 1.0) / SECONDS_PER_YEAR
    return math.log(S / K) / (sigma_annual * math.sqrt(t_years))


def high_prob_side(touch_up: bool | None, z: float | None, min_abs_z: float) -> str | None:
    """Which outcome the model pins (``yes``/``no``), or None when it pins nothing."""
    if z is None or touch_up is None:
        return None
    if touch_up:
        if z >= min_abs_z:
            return "yes"
        if z <= -min_abs_z:
            return "no"
    else:
        if z <= -min_abs_z:
            return "yes"
        if z >= min_abs_z:
            return "no"
    return None


def _kraken_spot(payload: dict, pair: str) -> Decimal | None:
    result = payload.get("result") if isinstance(payload, dict) else None
    if not isinstance(result, dict):
        return None
    # We asked for exactly one pair; Kraken answers it under a normalised
    # alias (XXBTZUSD for XBTUSD), so the first ticker with a last price is ours.
    for key, item in result.items():
        if key == "last" or not isinstance(item, dict):
            continue
        price = dec((item.get("c") or [None])[0])
        if price:
            return price
    return None


def realized_vol_from_closes(closes: list[float]) -> float | None:
    """Annualised stdev of daily log returns."""
    if len(closes) < 8:
        return None
    rets = [math.log(b / a) for a, b in zip(closes, closes[1:]) if a > 0 and b > 0]
    if len(rets) < 7:
        return None
    return statistics.stdev(rets) * math.sqrt(365.0)


class CryptoSignalClient:
    def __init__(self, config: Config, transport: Transport | None = None, clock: Clock | None = None):
        self.config = config
        self.transport = transport or UrllibTransport()
        self.clock = clock or SystemClock()
        self._vol_cache: dict[str, tuple[datetime, float]] = {}

    # ------------------------------------------------------------ http
    def _get_json(self, url: str) -> dict | list | None:
        attempt = 0
        backoff = 1.0
        while True:
            attempt += 1
            try:
                resp = self.transport.request("GET", url, {"Accept": "application/json"}, None,
                                              self.config.http_timeout)
            except Exception as exc:  # NetworkError or anything transport-specific
                if attempt > self.config.http_retries:
                    log.debug("GET %s failed: %s", url.split("?")[0], exc)
                    return None
                self.clock.sleep(backoff)
                backoff = min(backoff * 2, 30)
                continue
            if resp.status == 200:
                try:
                    return resp.json()
                except ValueError:
                    return None
            if resp.status in (429, 503) and attempt <= self.config.http_retries:
                self.clock.sleep(backoff)
                backoff = min(backoff * 2, 30)
                continue
            return None

    # ------------------------------------------------------------ spot
    def spot(self, asset: str) -> Decimal | None:
        spec = ASSETS.get(asset)
        if spec is None:
            return None
        if spec.kraken_pair:
            payload = self._get_json(f"{self.config.kraken_base}/0/public/Ticker?pair={spec.kraken_pair}")
            price = _kraken_spot(payload, spec.kraken_pair)
            if price:
                return price
        if spec.coinbase_product:
            payload = self._get_json(
                f"{self.config.coinbase_base}/prices/{spec.coinbase_product}/spot"
            )
            if isinstance(payload, dict):
                amount = dec((payload.get("data") or {}).get("amount"))
                if amount:
                    return amount
        return None

    # ------------------------------------------------------------ vol
    def realized_vol(self, asset: str, lookback_days: int = 30) -> float | None:
        spec = ASSETS.get(asset)
        if spec is None:
            return None
        closes: list[float] | None = None
        if spec.kraken_pair:
            payload = self._get_json(
                f"{self.config.kraken_base}/0/public/OHLC?pair={spec.kraken_pair}&interval=1440"
            )
            closes = _closes_from_kraken(payload)
        if closes is None and spec.coinbase_product:
            payload = self._get_json(
                f"{self.config.coinbase_base.replace('/v2', '')}/products/{spec.coinbase_product}/candles"
                "?granularity=86400"
            )
            closes = _closes_from_coinbase(payload)
        if not closes:
            return None
        return realized_vol_from_closes(closes[-(lookback_days + 1):])

    def sigma(self, asset: str, now: datetime | None = None) -> float | None:
        """Annualised vol for the gate: the larger of realised and the asset's prior floor."""
        spec = ASSETS.get(asset)
        if spec is None:
            return None
        now = now or self.clock.now()
        cached = self._vol_cache.get(asset)
        if cached and (now - cached[0]).total_seconds() < self.config.gamma_refresh:
            realized = cached[1]
        else:
            realized = self.realized_vol(asset)
            if realized is not None:
                self._vol_cache[asset] = (now, realized)
            else:
                realized = cached[1] if cached else None
        floor = self.config.crypto_vol_floor.get(asset, spec.vol_floor)
        if realized is None:
            return floor
        return max(realized, floor)


def _closes_from_kraken(payload) -> list[float] | None:
    if not isinstance(payload, dict) or not isinstance(payload.get("result"), dict):
        return None
    result = payload["result"]
    for key, candles in result.items():
        if key == "last" or not isinstance(candles, list):
            continue
        rows = [c for c in candles if isinstance(c, list) and len(c) >= 7]
        if len(rows) < 2:
            continue
        # The final candle is still forming: drop it.
        return [float(c[4]) for c in rows[:-1]]
    return None


def _closes_from_coinbase(payload) -> list[float] | None:
    if not isinstance(payload, list):
        return None
    rows = [r for r in payload if isinstance(r, list) and len(r) >= 5]
    if len(rows) < 2:
        return None
    rows = sorted(rows, key=lambda r: r[0])  # coinbase answers newest first
    return [float(r[4]) for r in rows[:-1]]
