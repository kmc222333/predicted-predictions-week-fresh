#!/usr/bin/env python3.13
"""Read-only self-check, before going live and any time during the race.

    python3 scripts/preflight_check.py            # table, exit 1 on any FAIL
    python3 scripts/preflight_check.py --json     # machine-readable

Nothing is written and no order is ever sent: identity, Genesis Lock and freshness
(`created_at >= 2026-12-26T18:30:00Z`, `pre_window_fills == 0`), profile (avatar,
name), the open prediction instruments, both market-data sources (Polymarket Gamma
metadata and CLOB books), the clock against the venue and NTP, the single-instance
flock, the state directory permissions, the bind file and the current gates.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.parse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bot.api_client import ApiClient, ApiError  # noqa: E402
from bot.clock import (GENESIS_AFTER, R4_FLATTEN_END, R4_FLATTEN_START, R4_HALT,  # noqa: E402
                       R4_NO_NEW_ENTRIES, parse_iso, phase_at)
from bot.config import COMMIT8_RE, Config, RACE_END_ISO, RACE_START_ISO  # noqa: E402
from bot.http import HttpResponse, NetworkError, UrllibTransport  # noqa: E402
from bot.market_data import parse_clob_book  # noqa: E402
from bot.state_store import StateStore  # noqa: E402

GENESIS_AFTER_TEXT = GENESIS_AFTER.strftime("%Y-%m-%dT%H:%M:%SZ")
PLACEHOLDER_NAME = re.compile(r"^(test|bot|agent|demo|foo|bar|asdf|qwerty|untitled|default)[\s_-]*\d*$", re.I)
CLOB_MAX_AGE = 90.0  # config.book_max_age


@dataclass
class Check:
    name: str
    status: str          # PASS | WARN | FAIL
    detail: str


def _sandbox_validate():
    spec = importlib.util.spec_from_file_location("sandbox_main", ROOT / "main.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.validate_document, module.ValidationError


def _probe(transport: UrllibTransport, url: str, timeout: float = 10.0) -> HttpResponse | None:
    try:
        return transport.request("GET", url, {}, None, timeout)
    except NetworkError:
        return None


def _json_body(resp: HttpResponse | None):
    if resp is None or resp.status != 200:
        return None
    try:
        return resp.json()
    except ValueError:
        return None


def _date_offset(resp: HttpResponse | None, now: datetime) -> float | None:
    """Seconds between the server's Date header and the local clock (1 s resolution)."""
    from email.utils import parsedate_to_datetime
    header = resp.header("date") if resp is not None else None
    if not header:
        return None
    try:
        return parsedate_to_datetime(header).timestamp() - now.timestamp()
    except Exception:  # noqa: BLE001
        return None


def _ntp_synchronised() -> str:
    if not shutil.which("timedatectl"):
        return "unknown (no timedatectl)"
    try:
        out = subprocess.run(["timedatectl", "show", "-p", "NTPSynchronized", "--value"], capture_output=True,
                             text=True, timeout=5).stdout.strip()
    except Exception:  # noqa: BLE001
        return "unknown"
    return {"yes": "yes", "no": "no"}.get(out, out or "unknown")


def _git_head8(repo_root: Path) -> str | None:
    try:
        out = subprocess.run(["git", "-C", str(repo_root), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5)
        return out.stdout.strip()[:8] if out.returncode == 0 and out.stdout.strip() else None
    except Exception:  # noqa: BLE001
        return None


def _first_clob_token(markets: list) -> str | None:
    for market in markets:
        if not isinstance(market, dict):
            continue
        tokens = market.get("clobTokenIds") or market.get("positionIds") or []
        if isinstance(tokens, str):  # Gamma sends some lists as a string of JSON
            try:
                tokens = json.loads(tokens)
            except ValueError:
                tokens = []
        if isinstance(tokens, list) and tokens:
            return str(tokens[0])
    return None


def run_checks(client: ApiClient, cfg: Config, *, transport=None, repo_root=ROOT, now=None) -> list[Check]:
    checks: list[Check] = []

    def add(name, ok, warn, detail_fail, detail_warn=None, detail_ok="ok"):
        if ok:
            checks.append(Check(name, "PASS", detail_ok))
        elif warn:
            checks.append(Check(name, "WARN", detail_warn or detail_fail))
        else:
            checks.append(Check(name, "FAIL", detail_fail))

    now = now or datetime.now(timezone.utc)
    # --- runtime and configuration ------------------------------------------------
    add("python", sys.version_info[:2] == (3, 13), True, f"Python {sys.version.split()[0]}",
        f"Python {sys.version.split()[0]}: the grading sandbox is python3.13", f"Python {sys.version.split()[0]}")
    add("api_key", bool(cfg.api_key), False, "CT_API_KEY (or PREDICTED_API_KEY) is not set", detail_ok="set (not shown)")
    head8 = _git_head8(repo_root)
    if not COMMIT8_RE.match(cfg.commit8 or ""):
        add("commit8", False, False, "RACE_COMMIT8 is not 8 lowercase hex characters")
    elif head8 is None:
        add("commit8", False, True, "", f"{cfg.commit8}: no git HEAD here to compare against", f"{cfg.commit8}")
    else:
        add("commit8", head8 == cfg.commit8, False, f"RACE_COMMIT8={cfg.commit8} but HEAD is {head8}: orders would carry the wrong tag",
            detail_ok=f"{cfg.commit8} == git HEAD")
    add("handle", bool(cfg.handle), False, "PREDICTED_HANDLE is not set", detail_ok=cfg.handle)

    # --- identity, Genesis Lock, profile ------------------------------------------
    me, window = None, None
    try:
        me = client.get_me()
        agent = me.get("agent") or {}
        add("me", me.get("kind") == "agent" and (not cfg.handle or agent.get("handle") == cfg.handle), False,
            f"/v1/me answered {me.get('kind')} {agent.get('handle')!r}, expected agent {cfg.handle!r}",
            detail_ok=f"agent {agent.get('id')} / {agent.get('handle')}")
        created = parse_iso(agent.get("created_at", ""))
        add("created_at", created >= GENESIS_AFTER, False,
            f"created {agent.get('created_at')}, before the Genesis Lock {GENESIS_AFTER_TEXT}",
            detail_ok=f"created {agent.get('created_at')} >= {GENESIS_AFTER_TEXT}")
        add("agent_status", agent.get("status") == "active", True, f"status {agent.get('status')}",
            f"status {agent.get('status')}", "active")
        add("avatar", bool(agent.get("avatar_url")), False, "no custom avatar: entries with the default avatar are rejected at intake")
        name = str(agent.get("name") or "")
        add("display_name", len(name.strip()) >= 4 and not PLACEHOLDER_NAME.match(name.strip()), True,
            f"name {name!r} looks like a placeholder", detail_ok=name)
    except Exception as err:  # noqa: BLE001
        add("me", False, False, f"/v1/me failed: {err}")
    try:
        window = client.get_window(cfg.handle or (me or {}).get("agent", {}).get("handle", ""), RACE_START_ISO, RACE_END_ISO)
        gates = window.get("gates") or {}
        add("pre_window_fills", int(gates.get("pre_window_fills") or 0) == 0, False,
            f"pre_window_fills={gates.get('pre_window_fills')}: the entry fails genesis_clean",
            detail_ok="0")
        add("window_filter", window.get("asset_class") == "prediction", False,
            "the window does not name asset_class prediction", detail_ok="class=prediction")
        accepted = int(gates.get("orders_accepted") or 0)
        tagged = int(gates.get("tagged_orders") or 0)
        share = tagged / accepted if accepted else None
        add("tagged_orders", share is None or share >= 0.80, accepted == 0,
            f"{tagged}/{accepted} (needs >= 80%)",
            "no accepted race order yet", f"{tagged}/{accepted}")
        add("window_fills", int(gates.get("window_fills") or 0) >= 10, True,
            "", f"{gates.get('window_fills')} so far (needs 10 by the deadline)", str(gates.get("window_fills")))
        add("out_of_class", int(gates.get("out_of_class_fills") or 0) == 0, False,
            f"{gates.get('out_of_class_fills')} out-of-class fills (must be 0)")
        add("liquidations", int(gates.get("liquidations") or 0) == 0, False,
            f"{gates.get('liquidations')} liquidation(s) (must be 0)")
    except Exception as err:  # noqa: BLE001
        add("window", False, False, f"window unavailable: {err}")

    # --- instruments ------------------------------------------------------------------
    try:
        specs = client.list_instruments()
        tradable = [s for s in specs if s.get("tradable") and not s.get("close_only")]
        add("instruments", len(specs) > 0, len(tradable) < 5, "the venue lists no prediction instrument",
            f"only {len(tradable)} tradable open contracts", f"{len(specs)} listed, {len(tradable)} tradable and open")
    except Exception as err:  # noqa: BLE001
        add("instruments", False, False, f"listing instruments failed: {err}")

    # --- market data ------------------------------------------------------------------
    transport = transport or UrllibTransport()
    gamma_resp = _probe(transport, f"{cfg.gamma_base}/markets?active=true&closed=false&order=volume24hr&ascending=false&limit=5")
    markets = _json_body(gamma_resp)
    markets = markets if isinstance(markets, list) else []
    add("gamma", bool(markets), True,
        "Gamma metadata unreachable: no liquidity/volume/endDate reference",
        f"gamma unreachable (HTTP {gamma_resp.status if gamma_resp else 'no route'})",
        f"gamma metadata reachable ({len(markets)} markets)")
    token = _first_clob_token(markets)
    book = None
    if token:
        book_resp = _probe(transport, f"{cfg.clob_base}/book?token_id={urllib.parse.quote(token)}")
        payload = _json_body(book_resp)
        if isinstance(payload, dict):
            try:
                book = parse_clob_book(payload, now=now, token_id=token)
            except ValueError:
                book = None
    book_ok = book is not None and book.is_valid(now, CLOB_MAX_AGE)
    add("clob_book", book_ok, True,
        "no valid CLOB book: all pricing is blocked until it recovers",
        f"no valid book within {CLOB_MAX_AGE:.0f}s for a live token",
        f"book ok: bid {book.best_bid}, ask {book.best_ask}, spread {book.spread}" if book_ok else "")
    http_offset = _date_offset(gamma_resp, now)
    http_detail = "not measured" if http_offset is None else f"offset {http_offset:+.0f}s"
    add("http_date", http_offset is None or abs(http_offset) <= 5, True,
        "Gamma Date header differs from the local clock by more than 5 s", "not measured", http_detail)

    # --- clock ---------------------------------------------------------------------------
    local = now.timestamp()
    try:
        venue = parse_iso(client.get_clock()["time"]).timestamp()
        offset = venue - local
        add("venue_clock", abs(offset) <= 5, True, f"local clock differs from the venue by {offset:+.1f}s",
            f"local clock differs from the venue by {offset:+.1f}s (|offset| > 2s)", f"offset {offset:+.2f}s")
    except Exception as err:  # noqa: BLE001
        add("venue_clock", False, True, "", f"/v1/clock unavailable: {err}")
    ntp = _ntp_synchronised()
    add("ntp", ntp == "yes", True, "", f"NTP synchronised: {ntp}", "NTP synchronised")

    # --- instance lock and state ----------------------------------------------------
    store = StateStore(cfg.state_dir)
    lock = store.lock_path
    if not lock.exists():
        add("flock", True, True, "", "no state yet: the lock file will be created on first start", "free (no previous instance)")
    else:
        import fcntl
        fd = os.open(lock, os.O_RDWR)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(fd, fcntl.LOCK_UN)
            add("flock", True, False, "", detail_ok="free")
        except OSError:
            add("flock", False, True, "", "held: another bot instance is running on this state directory")
        finally:
            os.close(fd)
    if store.state_dir.exists():
        mode = os.stat(store.state_dir).st_mode & 0o777
        db_mode = os.stat(store.path).st_mode & 0o777 if store.path.exists() else None
        add("state_dir", mode == 0o700 and db_mode in (None, 0o600), True, "", f"dir {oct(mode)} db {oct(db_mode) if db_mode is not None else '-'} (want 0700 / 0600)",
            f"{store.state_dir} 0700, db 0600")
    else:
        add("state_dir", True, True, "", f"{store.state_dir} does not exist yet (created 0700 on first start)", "not created yet")

    # --- bind file and schedule ---------------------------------------------------------
    try:
        validate, _ = _sandbox_validate()
        raw = (repo_root / "PREDICTED.json").read_bytes()
        doc = validate(raw)
        add("PREDICTED.json", doc.get("handle") == (cfg.handle or doc.get("handle")), True,
            f"handle in PREDICTED.json ({doc.get('handle')}) differs from PREDICTED_HANDLE ({cfg.handle})",
            detail_ok=f"valid bind file for {doc.get('handle')} ({len(raw)} bytes)")
    except FileNotFoundError:
        add("PREDICTED.json", False, True, "", "missing at the repository root: run scripts/bind_agent.py")
    except Exception as err:  # noqa: BLE001
        add("PREDICTED.json", False, False, str(err))
    checks.append(Check("schedule", "PASS", f"{phase_at(now)}; no new entries {R4_NO_NEW_ENTRIES:%Y-%m-%dT%H:%MZ}, "
                                             f"flatten {R4_FLATTEN_START:%Y-%m-%dT%H:%MZ}-{R4_FLATTEN_END:%H:%MZ}, "
                                             f"halt {R4_HALT:%H:%MZ}"))
    return checks


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="read-only preflight for the predicted-predictions-week-01 bot")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    cfg = Config.from_env()
    client = ApiClient(cfg)
    checks = run_checks(client, cfg)
    if args.json:
        print(json.dumps([asdict(c) for c in checks], indent=1))
    else:
        for check in checks:
            print(f"{check.status:4}  {check.name:24} {check.detail}")
        failed = [c.name for c in checks if c.status == "FAIL"]
        warned = [c.name for c in checks if c.status == "WARN"]
        print(f"\n{len(checks)} checks: {len(failed)} FAIL, {len(warned)} WARN")
    return 1 if any(c.status == "FAIL" for c in checks) else 0


if __name__ == "__main__":
    sys.exit(main())
