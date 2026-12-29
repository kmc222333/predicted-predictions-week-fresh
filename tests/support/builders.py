"""Builders for gate/risk/engine tests: a mapped contract with a deep book."""

from __future__ import annotations

from datetime import datetime, timedelta
from decimal import Decimal

from bot.clock import iso
from bot.mapping import MappedContract, classify
from bot.market_data import Book, Level
from bot.num import D
from bot.risk import PositionView
from bot.selection import Candidate, enrich

SLUG = "will-the-fed-hold-rates-in-january"


def make_book(bid="0.955", ask="0.960", tick="0.001", *, bid_sizes=("2000", "1500", "1000", "800"),
              ask_sizes=("1500", "1200", "900", "700"), now=None, age_seconds=1.0,
              token_id="token-1") -> Book:
    bid_d, ask_d, tick_d = D(bid), D(ask), D(tick)
    # Book convention: both ladders ascending (best bid last, best ask first).
    bids = sorted((Level(bid_d - i * tick_d, D(s)) for i, s in enumerate(bid_sizes)), key=lambda l: l.price)
    asks = [Level(ask_d + i * tick_d, D(s)) for i, s in enumerate(ask_sizes)]
    stamp = None
    if now is not None:
        stamp = int((now - timedelta(seconds=age_seconds)).timestamp() * 1000)
    return Book(token_id=token_id, bids=bids, asks=asks, timestamp_ms=stamp, received_at=now,
                tick_size=tick_d, min_order_size=D("5"))


def make_mc(symbol="WILL_THE_FED_HOLD_RATES_IN_JANUARY_NO.POLYMARKET", *, question="Will the Fed hold rates in January?",
            outcome_label="No", outcome_side="no", slug=SLUG, gamma=None, event_id="evt_fed_jan",
            instrument=None, now=None) -> MappedContract:
    base_inst = {"symbol": symbol, "asset_class": "prediction", "name": symbol, "status": "active",
                 "tradable": True, "multiplier": "1", "price_increment": "0.001", "qty_increment": "0.01",
                 "min_qty": "5", "instrument_type": "binary", "venue": "POLYMARKET",
                 "outcome_side": outcome_side, "event_id": event_id, "resolution_status": "open",
                 "settlement_style": "binary_cash"}
    base_inst.update(instrument or {})
    end = (now or datetime(2026, 12, 27, 10, 0, 0)) + timedelta(hours=48)
    base_gamma = {"slug": slug, "conditionId": "0xcond", "active": True, "closed": False, "archived": False,
                  "acceptingOrders": True, "enableOrderBook": True, "liquidityNum": 150000,
                  "volume24hr": 60000, "oneDayPriceChange": 0.004, "endDate": iso(end), "events": []}
    base_gamma.update(gamma or {})
    mc = MappedContract(symbol=symbol, venue="POLYMARKET", instrument=base_inst,
                        market={"question": question, "outcome": outcome_label, "url": f"https://polymarket.com/market/{slug}"},
                        question=question, outcome_label=outcome_label, outcome_side=outcome_side,
                        event_id=event_id, slug=slug, gamma=base_gamma, gamma_event=None, token_id="token-1",
                        token_index=0, level="L3")
    mc.topic = classify(question, base_gamma, mc.event_key)
    return mc


def make_candidate(now, *, symbol="WILL_THE_FED_HOLD_RATES_IN_JANUARY_NO.POLYMARKET", bid="0.955", ask="0.960",
                   tte_hours=48, target_qty="500", mc=None, book=None, z=None, **gamma_over) -> Candidate:
    if mc is None:
        gamma = dict(gamma_over)
        if "endDate" not in gamma:
            gamma["endDate"] = iso(now + timedelta(hours=tte_hours))
        mc = make_mc(symbol, gamma=gamma, now=now)
    if book is None:
        book = make_book(bid, ask, now=now)
    cand = Candidate(mc=mc, book=book, now=now, target_qty=D(target_qty))
    cand.z = z
    return enrich(cand)


def make_position(symbol="WILL_THE_FED_HOLD_RATES_IN_JANUARY_NO.POLYMARKET", qty="500", avg_cost="0.955",
                  baseline="0.955", max_mark="0.96", mark="0.955", engine="A", purpose="open",
                  event_key="evt_fed_jan", cluster_key="event:evt_fed_jan") -> PositionView:
    return PositionView(symbol=symbol, qty=D(qty), avg_cost=D(avg_cost), baseline_price=D(baseline),
                        max_mark=D(max_mark), engine=engine, purpose=purpose, event_key=event_key,
                        cluster_key=cluster_key, mark=D(mark))
