"""Every threshold, endpoint and window instant in one place.

Nothing here reads the environment at import time; :meth:`Config.from_env`
is the single place that does, and it is called only by live entrypoints.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field, fields, replace
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

UTC = timezone.utc

# ---------------------------------------------------------------- contest window
CONTEST = "predicted-predictions-week-01"
WINDOW_START = datetime(2026, 12, 26, 23, 47, 0, tzinfo=UTC)
WINDOW_END = datetime(2027, 1, 2, 23, 47, 0, tzinfo=UTC)
RACE_START_ISO = WINDOW_START.strftime("%Y-%m-%dT%H:%M:%SZ")  # /window from/to parameters
RACE_END_ISO = WINDOW_END.strftime("%Y-%m-%dT%H:%M:%SZ")
WINDOW_DAYS_PER_YEAR = 365  # taxonomy: prediction calendar "prediction_24_7"
MPPM_GAMMA = 10.0
FALLBACK_DAILY_RF = 0.000117  # only used for local estimates; the venue supplies rf per split

R4_NO_NEW_ENTRIES = datetime(2027, 1, 2, 21, 0, 0, tzinfo=UTC)
R4_FLATTEN_START = datetime(2027, 1, 2, 22, 0, 0, tzinfo=UTC)
R4_FLATTEN_END = datetime(2027, 1, 2, 22, 30, 0, tzinfo=UTC)
R4_HALT = datetime(2027, 1, 2, 23, 30, 0, tzinfo=UTC)
ENGINE_C_AFTER = datetime(2026, 12, 29, 18, 0, 0, tzinfo=UTC)

# ---------------------------------------------------------------- order tagging
COMMIT8_RE = re.compile(r"^[0-9a-f]{8}$")
ORDER_TAG_RE = re.compile(r"^mf1\.[0-9a-f]{8}\.[0-9]+$")
BIND_NONCE_RE = re.compile(r"^mf1:[a-z2-7]{40}$")  # bind-by-receipt nonce, scripts/bind_agent.py
ASSET_CLASS = "prediction"
VENUES_WITH_BOOKS = ("POLYMARKET",)

# ---------------------------------------------------------------- endpoints
DEFAULT_API_BASE = "https://api.predicted.gg"
DEFAULT_GAMMA_BASE = "https://gamma-api.polymarket.com"
DEFAULT_CLOB_BASE = "https://clob.polymarket.com"
DEFAULT_KRAKEN_BASE = "https://api.kraken.com"
DEFAULT_COINBASE_BASE = "https://api.coinbase.com/v2"
DEFAULT_STATE_DIR = Path("~/.local/state/predicted-predictions-week").expanduser()

ENV_API_KEY = "CT_API_KEY"
ENV_API_KEY_ALT = "PREDICTED_API_KEY"
ENV_COMMIT8 = "RACE_COMMIT8"
ENV_STATE_DIR = "BOT_STATE_DIR"
ENV_HANDLE = "PREDICTED_HANDLE"
ENV_API_BASE = "PREDICTED_API_BASE"
ENV_GAMMA_BASE = "POLYMARKET_GAMMA_BASE"
ENV_CLOB_BASE = "POLYMARKET_CLOB_BASE"

# ---------------------------------------------------------------- fees
TAKER_RATE = Decimal("0.05")  # fee = rate * qty * p * (1 - p), per fill, taker only
MAKER_RATE = Decimal("0")


@dataclass(frozen=True)
class Config:
    # connection
    api_base: str = DEFAULT_API_BASE
    api_key: str | None = field(default=None, repr=False)
    commit8: str = ""
    handle: str | None = None
    state_dir: Path = DEFAULT_STATE_DIR
    gamma_base: str = DEFAULT_GAMMA_BASE
    clob_base: str = DEFAULT_CLOB_BASE
    kraken_base: str = DEFAULT_KRAKEN_BASE
    coinbase_base: str = DEFAULT_COINBASE_BASE
    http_timeout: float = 10.0
    max_workers: int = 8
    # cadence (seconds)
    poll_interval: float = 20.0
    book_max_age: float = 90.0
    gamma_refresh: float = 900.0
    instruments_refresh: float = 900.0
    window_poll: float = 150.0
    stale_quote_backoff: float = 2.0
    no_quote_blacklist: float = 900.0
    http_retries: int = 3
    # gate 2: liquidity and volume (USD)
    min_liquidity: Decimal = Decimal("50000")
    min_volume24h: Decimal = Decimal("30000")
    # gate 3: book validity and spread
    max_spread: Decimal = Decimal("0.012")
    max_spread_high_prob: Decimal = Decimal("0.006")
    high_prob_threshold: Decimal = Decimal("0.90")
    min_book_levels: int = 1
    # gate 4: exit depth
    entry_depth_multiple: Decimal = Decimal("3")
    # gate 5: exclusions
    cliff_hours: float = 3.0
    cliff_bid: Decimal = Decimal("0.985")
    # gate 6: stability
    max_day_change: Decimal = Decimal("0.025")
    crypto_min_abs_z: float = 3.5
    crypto_exit_abs_z: float = 2.5
    crypto_min_tte_seconds: float = 600.0
    crypto_vol_floor: dict[str, float] = field(
        default_factory=lambda: {"BTC": 0.50, "ETH": 0.65, "SOL": 0.85, "XRP": 0.90, "DOGE": 1.00}
    )
    crypto_vol_default_floor: float = 1.00
    # engine A (maker convergence)
    band_low: Decimal = Decimal("0.930")
    band_high: Decimal = Decimal("0.975")
    maker_min_net_return: Decimal = Decimal("0.020")
    tight_spread: Decimal = Decimal("0.003")
    min_candidates: int = 15
    max_candidates: int = 24
    order_timeout: float = 90 * 60.0
    repost_min_interval: float = 1800.0
    aggressive_ticks: int = 2
    fill_rate_window_short: float = 2 * 3600.0
    fill_rate_window_long: float = 4 * 3600.0
    fill_rate_min: float = 0.20
    fill_rate_min_samples: int = 3
    prefer_tte_hours: float = 96.0
    max_tte_hours: float = 24.0 * 14.0
    engine_a_min_usd: Decimal = Decimal("100")
    # engine B (complement / ladder)
    engine_b_min_net_space: Decimal = Decimal("0.005")
    engine_b_max_notional_frac: Decimal = Decimal("0.003")
    engine_b_max_trades_per_day: int = 2
    # engine C (fill quota)
    engine_c_target_fills: int = 12
    engine_c_min_usd: Decimal = Decimal("25")
    engine_c_max_usd: Decimal = Decimal("50")
    engine_c_min_bid: Decimal = Decimal("0.97")
    # position limits, as a fraction of equity, sized by total loss
    limit_per_contract: Decimal = Decimal("0.005")
    limit_per_event: Decimal = Decimal("0.005")
    limit_per_cluster: Decimal = Decimal("0.010")
    limit_total: Decimal = Decimal("0.14")
    limit_per_day_new: Decimal = Decimal("0.07")
    after_tier3_total: Decimal = Decimal("0.05")
    after_tier3_contract: Decimal = Decimal("0.003")
    # circuit breakers (fraction of day-open equity)
    breaker_1: Decimal = Decimal("0.0008")
    breaker_2: Decimal = Decimal("0.0015")
    breaker_3: Decimal = Decimal("0.0022")
    hard_floor: Decimal = Decimal("0.0035")
    permanent_stop_drawdown: Decimal = Decimal("0.0045")
    tier3_stop_size_multiple: Decimal = Decimal("0.5")
    breaker2_stop_cents: Decimal = Decimal("0.025")
    profit_lock_gain: Decimal = Decimal("0.0018")
    profit_lock_retrace: Decimal = Decimal("0.0006")
    # exits
    r2_stop: Decimal = Decimal("0.04")
    r2_retrace: Decimal = Decimal("0.035")
    r2_depth_multiple: Decimal = Decimal("2")
    blacklist_hours: float = 24.0
    r3_bid: Decimal = Decimal("0.995")
    r3_min_tte_hours: float = 12.0
    r4_keep_bid: Decimal = Decimal("0.995")
    tier3_flatten_bid: Decimal = Decimal("0.992")  # tier-3: close positions bidding below this
    tier3_flatten_raw: Decimal = Decimal("-0.0040")  # tier-3 + raw day return <= this: close everything

    @property
    def has_credentials(self) -> bool:
        return bool(self.api_key) and bool(COMMIT8_RE.match(self.commit8))

    def with_(self, **changes) -> "Config":
        return replace(self, **changes)

    @classmethod
    def from_env(cls, env: dict | None = None) -> "Config":
        env = os.environ if env is None else env
        commit8 = env.get(ENV_COMMIT8, "").strip().lower()
        if commit8 and not COMMIT8_RE.match(commit8):
            raise ValueError(f"{ENV_COMMIT8} must be exactly 8 lowercase hex characters")
        api_key = (env.get(ENV_API_KEY) or env.get(ENV_API_KEY_ALT) or "").strip() or None
        handle = (env.get(ENV_HANDLE) or "").strip() or None
        state_dir = Path(env.get(ENV_STATE_DIR) or DEFAULT_STATE_DIR).expanduser()
        return cls(
            api_base=(env.get(ENV_API_BASE) or DEFAULT_API_BASE).rstrip("/"),
            api_key=api_key,
            commit8=commit8,
            handle=handle,
            state_dir=state_dir,
            gamma_base=(env.get(ENV_GAMMA_BASE) or DEFAULT_GAMMA_BASE).rstrip("/"),
            clob_base=(env.get(ENV_CLOB_BASE) or DEFAULT_CLOB_BASE).rstrip("/"),
        )

    def public_dict(self) -> dict:
        """Config as a JSON-safe dict with the key omitted (for logs and reports)."""
        out = {}
        for f in fields(self):
            if f.name == "api_key":
                continue
            value = getattr(self, f.name)
            if isinstance(value, (Path, Decimal)):
                value = str(value)
            out[f.name] = value
        return out
