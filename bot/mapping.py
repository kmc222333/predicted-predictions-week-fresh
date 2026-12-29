"""The four-level deterministic map from a venue symbol to an order book.

L1  symbol  -> venue page (``/v1/instruments`` + public ``/v1/markets``): the
              market's ``url`` ends in its Polymarket ``slug``; the venue's
              ``outcome`` names the side the contract pays on.
L2  slug    -> exactly one Gamma market (``/markets?slug=``), else rejected.
L3  market  -> the CLOB token whose outcome label matches (parsing the JSON
              strings ``outcomes`` / ``clobTokenIds``), cross-checked against
              the instrument's ``outcome_side``; ambiguity is rejected.
L4  token   -> the CLOB ``/book`` ladder (see :mod:`bot.market_data`).

Every step is a pure function of its inputs with explicit rejection codes;
no randomness, no "best guess".
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from bot.crypto_signal import ASSET_PATTERNS
from bot.num import dec

POLYMARKET_HOST = "polymarket.com"
SUPPORTED_VENUES = ("POLYMARKET",)

TOPIC_CRYPTO_PRICE = "crypto_price"
TOPIC_SPORTS_GAME = "sports_game"
TOPIC_SPORTS_FUTURES = "sports_futures"
TOPIC_SUBJECTIVE = "subjective"
TOPIC_GENERIC = "generic"

_UNIT_MULT = {
    "": Decimal("1"), "k": Decimal("1000"), "m": Decimal("1000000"),
    "bn": Decimal("1000000000"), "b": Decimal("1000000000"),
}


class MappingError(ValueError):
    """A contract could not be mapped unambiguously."""

    def __init__(self, code: str, detail: str = ""):
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code = code
        self.detail = detail


@dataclass
class Topic:
    kind: str
    cluster_key: str
    asset: str | None = None
    strike: Decimal | None = None
    touch_up: bool | None = None     # True: pays if price reaches/exceeds K; False: pays if it dips to/below K
    ladder_key: str | None = None    # siblings whose probabilities must be monotone in the strike


@dataclass
class MappedContract:
    symbol: str
    venue: str | None
    instrument: dict
    market: dict | None = None
    question: str | None = None
    outcome_label: str | None = None
    outcome_side: str | None = None
    event_id: str | None = None
    slug: str | None = None
    gamma: dict | None = None
    gamma_event: dict | None = None
    token_index: int | None = None
    token_id: str | None = None
    topic: Topic | None = None
    level: str = "L0"
    problem: str | None = None
    extras: dict = field(default_factory=dict)

    @property
    def mapped(self) -> bool:
        return self.problem is None and self.token_id is not None

    @property
    def event_key(self) -> str:
        return self.event_id or (self.gamma_event or {}).get("id") or self.slug or self.symbol

    @property
    def cluster_key(self) -> str:
        return self.topic.cluster_key if self.topic else f"event:{self.event_key}"


# ---------------------------------------------------------------- L1
def slug_from_url(url: str | None) -> str | None:
    """Last path segment of a Polymarket market page."""
    if not isinstance(url, str) or POLYMARKET_HOST not in url.lower():
        return None
    tail = url.split("?", 1)[0].split("#", 1)[0].rstrip("/")
    parts = tail.rsplit("/", 2)
    if len(parts) != 3 or parts[1] != "market":
        return None  # only /market/<slug> pages name a single tradeable market
    slug = parts[2]
    if not re.fullmatch(r"[a-z0-9\-]{1,200}", slug):
        return None
    return slug


def level1(instruments: list[dict], markets: dict[str, dict]) -> list[MappedContract]:
    """Attach the venue page; derive the slug; refuse venues without a Polymarket book."""
    out: list[MappedContract] = []
    for inst in instruments:
        symbol = str(inst.get("symbol") or "")
        mc = MappedContract(symbol=symbol, venue=inst.get("venue"), instrument=inst)
        mc.outcome_side = (str(inst.get("outcome_side") or "").lower() or None)
        mc.event_id = inst.get("event_id") or None
        if (mc.venue or "").upper() not in SUPPORTED_VENUES:
            mc.problem, mc.level = "L1_UNSUPPORTED_VENUE", "L1"
        else:
            page = markets.get(symbol)
            if not isinstance(page, dict):
                mc.problem, mc.level = "L1_NO_MARKET_PAGE", "L1"
            else:
                mc.market = page
                mc.question = page.get("question")
                mc.outcome_label = page.get("outcome")
                mc.slug = slug_from_url(page.get("url"))
                if not mc.slug:
                    mc.problem, mc.level = "L1_NO_SLUG", "L1"
                elif not mc.outcome_label and not mc.outcome_side:
                    mc.problem, mc.level = "L1_NO_OUTCOME", "L1"
                else:
                    mc.level = "L1"
        out.append(mc)
    return out


# ---------------------------------------------------------------- L2
def level2(contracts: list[MappedContract], gamma_by_slug: dict[str, dict]) -> list[MappedContract]:
    """Attach exactly one Gamma market per slug and classify the topic."""
    for mc in contracts:
        if mc.problem or not mc.slug:
            continue
        gamma = gamma_by_slug.get(mc.slug)
        if not isinstance(gamma, dict):
            mc.problem, mc.level = "L2_NO_GAMMA_MARKET", "L2"
            continue
        if gamma.get("slug") != mc.slug or not gamma.get("conditionId"):
            mc.problem, mc.level = "L2_SLUG_MISMATCH", "L2"
            continue
        mc.gamma = gamma
        events = gamma.get("events")
        mc.gamma_event = events[0] if isinstance(events, list) and events and isinstance(events[0], dict) else None
        mc.level = "L2"
        mc.topic = classify(mc.question or str(mc.instrument.get("name") or mc.symbol), gamma, mc.event_key)
    return contracts


# ---------------------------------------------------------------- L3
def _load_json_list(value: Any) -> list:
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except ValueError:
            return []
        return parsed if isinstance(parsed, list) else []
    return []


def _norm(text: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(text or "").lower())


def select_token(gamma: dict, outcome_side: str | None, outcome_label: str | None) -> tuple[str, int]:
    """The CLOB token for the contract's outcome; raises :class:`MappingError` when unsure."""
    outcomes = _load_json_list(gamma.get("outcomes"))
    tokens = [str(t).strip() for t in _load_json_list(gamma.get("clobTokenIds"))]
    if not outcomes or not tokens or len(outcomes) != len(tokens):
        raise MappingError("L3_OUTCOME_TABLE", "outcomes/clobTokenIds missing or ragged")
    if any(not t for t in tokens):
        raise MappingError("L3_EMPTY_TOKEN", "a clobTokenId is empty")
    if len(set(tokens)) != len(tokens):
        raise MappingError("L3_TOKEN_COLLISION", "duplicate clobTokenIds")

    label = str(outcome_label or "").strip().lower()
    exact = [i for i, o in enumerate(outcomes) if str(o).strip().lower() == label] if label else []
    if len(exact) != 1 and label:
        fuzzy = [i for i, o in enumerate(outcomes) if _norm(o) == _norm(label)]
        exact = fuzzy if len(fuzzy) == 1 else []
    if not exact and outcome_side in ("yes", "no"):
        by_side = [i for i, o in enumerate(outcomes) if _norm(o) == outcome_side]
        exact = by_side if len(by_side) == 1 else []
    if len(exact) != 1:
        raise MappingError("L3_OUTCOME_MISSING", f"{outcome_label!r}/{outcome_side!r} not unique in {outcomes}")
    index = exact[0]
    token_outcome = _norm(outcomes[index])
    if outcome_side in ("yes", "no") and token_outcome in ("yes", "no") and token_outcome != outcome_side:
        raise MappingError("L3_SIDE_MISMATCH", f"label {outcomes[index]!r} vs side {outcome_side!r}")
    return tokens[index], index


def level3(contracts: list[MappedContract]) -> list[MappedContract]:
    for mc in contracts:
        if mc.problem or not mc.gamma:
            continue
        try:
            token_id, index = select_token(mc.gamma, mc.outcome_side, mc.outcome_label)
        except MappingError as exc:
            mc.problem, mc.level = exc.code, "L3"
            continue
        mc.token_id, mc.token_index, mc.level = token_id, index, "L3"
    return contracts


# ---------------------------------------------------------------- topic classifier
_MONEY = re.compile(r"\$\s*([0-9][0-9,]*(?:\.[0-9]+)?)\s*(k|m|bn)?\b", re.IGNORECASE)
_NUMBER_UNIT = re.compile(
    r"\b([0-9][0-9,]*(?:\.[0-9]+)?)\s*(k|m|bn)\b(?!\s*(?:am|pm|minutes?|hours?|days?|times?|x\b))",
    re.IGNORECASE,
)
_UP = re.compile(
    r"\b(reach(?:es|ed)?|hit(?:s)?|touch(?:es|ed)?|rise(?:s)?|rising|rose|climb(?:s|ed)?|surpass(?:es)?|"
    r"exceed(?:s)?|above|over|break(?:s|ing)? above|new high|high of)\b"
)
_DOWN = re.compile(
    r"\b(dip(?:s)?|fall(?:s|en)?|fell|drop(?:s)?|dropped|below|sink(?:s)?|sank|plunge(?:s|d)?|under|"
    r"crash(?:es|ed)?|break(?:s|ing)? below|new low|low of)\b"
)
_VERSUS = re.compile(r"\bvs\.?\b|\s@\s")
_SPORTS_TOKENS = re.compile(
    r"\b(nba|nfl|nhl|mlb|mls|epl|ucl|uel|fifa|premier league|champions league|serie a|la liga|bundesliga|"
    r"ligue 1|atp|wta|ufc|grand prix|nascar|pga|super bowl|world cup|olympics?|touchdown|home run|corners?|"
    r"yards|innings?|halftime|full[- ]time|quarterback|rebounds?|assists?|strikeouts?|game\s*\d)\b"
)
_SUBJECTIVE = re.compile(
    r"\b(say|says|said|saying|mention|mentions|mentioned|tweet|tweets|tweeted|post|posts|posted|posting|"
    r"wear|wears|wearing|nickname|swear|swears|blink|drink|drinks|eat|eats|haircut|shave|sing|sings|dance|"
    r"dances|kiss|kisses|use the word|the word ['\"]|approval rating|approve of|favorability|favourability|"
    r"likes? on|retweets?|followers|top[- ]grossing|highest[- ]grossing|judged|fan vote|power ranking)\b"
)

_CLUSTER_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("geo:cuba", re.compile(r"(?<![a-z0-9])(cuban?|castro|d[ií]?az[- ]canel)(?![a-z0-9])")),
    ("geo:mideast", re.compile(r"(?<![a-z0-9])(iran(?:ian)?|israeli?|gaza|houthis?|syrian?)(?![a-z0-9])")),
    ("geo:ukraine", re.compile(r"(?<![a-z0-9])(russian?|ukrain(?:e|ian)|putin)(?![a-z0-9])")),
    ("macro:fed", re.compile(r"(?<![a-z0-9])(fed|fomc|rates?)(?![a-z0-9])")),
    ("ai:model", re.compile(r"(?<![a-z0-9])best\s+ai\s+model(?![a-z0-9])")),
]


def _topic_cluster(text: str) -> str | None:
    norm = text.replace("_", " ")
    for cluster_key, pattern in _CLUSTER_PATTERNS:
        if pattern.search(norm):
            return cluster_key
    return None


def parse_strike(text: str) -> Decimal | None:
    """First monetary threshold in ``text``: ``$60,000``, ``$52.5k``, ``100k``, ``1.5m``."""
    for match in _MONEY.finditer(text):
        value = dec(match.group(1).replace(",", ""))
        if value and value > 0:
            return value * _UNIT_MULT[(match.group(2) or "").lower()]
    for match in _NUMBER_UNIT.finditer(text):
        value = dec(match.group(1).replace(",", ""))
        if value and value > 0:
            return value * _UNIT_MULT[match.group(2).lower()]
    return None


def _asset_of(text: str) -> str | None:
    for symbol, pattern in ASSET_PATTERNS:
        if pattern.search(text):
            return symbol
    return None


def _series_slug(gamma: dict | None) -> str | None:
    if not gamma:
        return None
    event = (gamma.get("events") or [{}])
    event = event[0] if isinstance(event, list) and event and isinstance(event[0], dict) else {}
    series = event.get("series")
    if isinstance(series, dict) and series.get("slug"):
        return str(series["slug"])
    return None


def _is_sports_gamma(gamma: dict | None) -> bool:
    if not gamma:
        return False
    value = gamma.get("sportsMarketType")
    if isinstance(value, str):
        text = value.strip()
        if text.lower() in ("", "none", "null"):
            return False
        if text.startswith("{"):
            try:
                value = json.loads(text)
            except ValueError:
                return True
    return bool(value)


def classify(question: str, gamma: dict | None, event_key: str) -> Topic:
    """Deterministic topic for a contract: what it bets on and how it clusters."""
    text = (question or "").lower()
    series = _series_slug(gamma)
    if _is_sports_gamma(gamma) or _VERSUS.search(text):
        return Topic(TOPIC_SPORTS_GAME, f"sports:{series or event_key}")
    if _SUBJECTIVE.search(text):
        return Topic(TOPIC_SUBJECTIVE, f"event:{event_key}")
    asset = _asset_of(text)
    strike = parse_strike(text)
    if asset and strike is not None:
        up, down = bool(_UP.search(text)), bool(_DOWN.search(text))
        touch_up = True if up and not down else (False if down and not up else None)
        ladder = f"{asset}:{touch_up}:{series or re.sub(r'[^a-z]+', '', text.replace(str(strike), ''))}"
        return Topic(TOPIC_CRYPTO_PRICE, f"crypto:{asset}", asset=asset, strike=strike,
                     touch_up=touch_up, ladder_key=ladder)
    if _SPORTS_TOKENS.search(text):
        return Topic(TOPIC_SPORTS_FUTURES, f"sports:{series or event_key}")
    cluster = _topic_cluster(text)
    if cluster is not None:
        return Topic(TOPIC_GENERIC, cluster)
    return Topic(TOPIC_GENERIC, f"event:{event_key}")
