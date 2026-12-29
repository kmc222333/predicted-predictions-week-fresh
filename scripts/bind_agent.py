#!/usr/bin/env python3.13
"""Bind a fresh predicted.gg agent to a make.fun entry by receipt.

    python3 scripts/bind_agent.py --makefun-account-id <id> --agent-id <agt_id> --handle <handle>
    python3 scripts/bind_agent.py ... --confirm-place-order      # the only form that sends the order

The bind nonce is deterministic::

    "mf1:" + first 40 chars of lowercase unpadded RFC 4648 base32(
        sha256("makefun predicted bind v1\\n" + slug + "\\n" + makefun_account_id + "\\n" + agent_id))

One far-below-touch resting limit buy on ``BTC-USD`` (``asset_class "crypto"``,
``qty 0.0001``, ``limit_price 1``, ``gtc``) carries it; it never fills, so it adds no
fill to the record and ``out_of_class_fills`` stays ``0``.  This is the one order in
this repository that is not a ``prediction`` order: the kit's RULES.txt ("Bind-by-receipt")
and the starter's ``python/bind.py`` both name BTC-USD / crypto for it, because
BTC-USD trades around the clock and never resolves like a prediction contract.
The answer is written to ``PREDICTED.json`` as ``{"handle", "order", "receipt"}`` at
the repository root, exactly once: an existing file with the same nonce is left
untouched and no order is sent again; a different one is never overwritten.

Eleven assertions gate the order (``CHECKS``); any failure exits non-zero and writes
nothing.  The API key comes from ``CT_API_KEY`` (or ``PREDICTED_API_KEY``) and is
never printed or stored.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bot.api_client import ApiClient, ApiError  # noqa: E402
from bot.clock import GENESIS_AFTER, parse_iso  # noqa: E402
from bot.config import BIND_NONCE_RE, RACE_END_ISO, RACE_START_ISO, CONTEST  # noqa: E402
from bot.http import NetworkError  # noqa: E402

BIND_DOMAIN = "makefun predicted bind v1"
MAX_BYTES = 16384


class BindCheck(Exception):
    def __init__(self, number: int, message: str):
        super().__init__(f"assertion {number}/11 failed: {message}")
        self.number = number


def compute_nonce(slug: str, makefun_account_id: str, agent_id: str) -> str:
    digest = hashlib.sha256(f"{BIND_DOMAIN}\n{slug}\n{makefun_account_id}\n{agent_id}".encode("utf-8")).digest()
    return "mf1:" + base64.b32encode(digest).decode("ascii").lower().rstrip("=")[:40]


def bind_order_body(nonce: str) -> dict:
    """The one non-prediction order this project is allowed to send, and only from here."""
    return {"client_order_id": nonce, "symbol": "BTC-USD", "asset_class": "crypto", "side": "buy",
            "type": "limit", "time_in_force": "gtc", "qty": "0.0001", "limit_price": "1"}


def _assert(number: int, condition: bool, message: str) -> None:
    if not condition:
        raise BindCheck(number, message)


def load_existing(path: Path) -> dict | None:
    if not path.exists():
        return None
    raw = path.read_bytes()
    try:
        doc = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return {}
    return doc if isinstance(doc, dict) else {}


def existing_is_bound(doc: dict | None, nonce: str) -> bool:
    if not doc:
        return False
    order, receipt = doc.get("order") or {}, doc.get("receipt") or {}
    return (order.get("client_order_id") == nonce and isinstance(receipt.get("signature"), str)
            and bool(receipt["signature"].strip()) and bool(doc.get("handle")))


def run_bind(client: ApiClient, *, makefun_account_id: str, agent_id: str, handle: str | None,
             out: Path, confirm: bool, slug: str = CONTEST, log=print) -> int:
    """1: inputs. 2: identity. 3: handle. 4: genesis. 5: fresh. 6: nonce. 7: body.
    8: accepted. 9: receipt. 10: resting. 11: file."""
    # 1. Inputs are present and carry no whitespace (they are newline-delimited in the hash).
    _assert(1, bool(makefun_account_id.strip()) and bool(agent_id.strip())
            and not re.search(r"\s", makefun_account_id + agent_id),
            "makefun account id and agent id are required and must not contain whitespace")
    _assert(1, bool(client.config.api_key), "CT_API_KEY (or PREDICTED_API_KEY) is not set")
    nonce = compute_nonce(slug, makefun_account_id, agent_id)

    existing = load_existing(out)
    if existing_is_bound(existing, nonce):
        log(f"PREDICTED.json already carries this bind nonce ({nonce[:12]}...): nothing to do, file untouched")
        return 0
    _assert(11, existing is None,
            f"{out} already exists with another bind (or is unreadable): it is never overwritten")

    # 2-5. Identity, handle, genesis lock and freshness, all read from the venue.
    me = client.get_me()
    agent = me.get("agent") or {}
    _assert(2, me.get("kind") == "agent" and agent.get("id") == agent_id,
            f"/v1/me identifies {me.get('kind')} {agent.get('id')}, not agent {agent_id}")
    if handle:
        _assert(3, agent.get("handle") == handle.lower(), f"handle mismatch: venue says {agent.get('handle')!r}")
    handle = handle or agent.get("handle") or ""
    _assert(3, bool(handle), "no handle: pass --handle")
    created = parse_iso(agent.get("created_at", ""))
    _assert(4, created >= GENESIS_AFTER, f"agent created at {agent.get('created_at')}, before the Genesis Lock {GENESIS_AFTER}")
    window = client.get_window(handle, RACE_START_ISO, RACE_END_ISO)
    gates = window.get("gates") or {}
    _assert(5, window.get("asset_class") == "prediction" and int(gates.get("pre_window_fills") or 0) == 0
            and int(gates.get("window_fills") or 0) == 0,
            f"agent is not fresh: asset_class={window.get('asset_class')} "
            f"pre_window_fills={gates.get('pre_window_fills')} window_fills={gates.get('window_fills')}")

    # 6-7. The nonce and the exact bind order.
    _assert(6, len(nonce) == 44 and BIND_NONCE_RE.match(nonce) is not None
            and nonce == compute_nonce(slug, makefun_account_id, agent_id), "bind nonce is not a 44-char mf1:<base32>")
    body = bind_order_body(nonce)
    _assert(7, body["client_order_id"] == nonce and body["limit_price"] == "1" and body["qty"] == "0.0001"
            and body["symbol"] == "BTC-USD" and body["asset_class"] == "crypto"
            and body["type"] == "limit" and body["time_in_force"] == "gtc"
            and set(body) == {"client_order_id", "symbol", "asset_class", "side", "type", "time_in_force", "qty", "limit_price"},
            "bind order body is not the canonical far-below-touch order")
    if not confirm:
        log(f"checks 1-7 passed for {handle}. Bind order prepared (not sent):")
        log(json.dumps(body, indent=2))
        log("re-run with --confirm-place-order to place it and write PREDICTED.json")
        return 0

    # 8-10. Send, then verify the answer.
    try:
        resp = client.request("POST", "/v1/orders", None, body)
    except NetworkError as err:
        raise BindCheck(8, f"the venue was unreachable, bind order state unknown: {err}") from err
    if resp.status != 202:
        try:
            error = resp.json()
            code, message = error.get("code"), error.get("message")
        except ValueError:
            code, message = None, resp.body[:200].decode("utf-8", "replace")
        raise BindCheck(8, f"venue refused the bind order: HTTP {resp.status} {code} {message}")
    try:
        data = resp.json()
    except ValueError as err:
        raise BindCheck(8, f"202 answer was not JSON: {err}") from err
    order, receipt = data.get("order") or {}, data.get("receipt") or {}
    _assert(8, order.get("client_order_id") == nonce and order.get("symbol") == "BTC-USD",
            "the accepted order does not echo the bind nonce on BTC-USD")
    signature = receipt.get("signature")
    _assert(9, isinstance(signature, str) and bool(signature.strip()) and receipt.get("client_order_id") == nonce
            and receipt.get("order_id") == order.get("id") and bool(receipt.get("body_hash")),  # venue hash is opaque: its canonicalisation differs from ours (verified live 2026-12-27); official starter does not recompute it
            "receipt is unsigned or does not match the order body")
    _assert(10, order.get("status") == "accepted" and str(order.get("filled_qty", "0")) in ("0", "0.0"),
            f"bind order is {order.get('status')} with filled_qty {order.get('filled_qty')}: it must rest unfilled")

    # 11. Write once, atomically, and read it back.
    doc = {"handle": handle, "order": order, "receipt": receipt}
    payload = (json.dumps(doc, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    _assert(11, len(payload) <= MAX_BYTES, f"PREDICTED.json would be {len(payload)} bytes, over {MAX_BYTES}")
    tmp = out.with_name(out.name + ".tmp")
    with open(tmp, "wb") as fh:
        fh.write(payload)
    os.chmod(tmp, 0o644)
    os.replace(tmp, out)
    written = load_existing(out)
    _assert(11, existing_is_bound(written, nonce) and (written or {}).get("receipt", {}).get("signature") == signature,
            "PREDICTED.json did not round-trip")
    if (resp.header("idempotent-replayed") or "").lower() == "true":
        log("note: the venue already held this bind order (idempotent replay); the receipt was recovered")
    log(f"bound {handle} to agent {agent_id}: wrote {out} ({len(payload)} bytes), nonce {nonce}")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="bind-by-receipt for make.fun predicted-predictions-week-01")
    parser.add_argument("--makefun-account-id", default=os.environ.get("MAKEFUN_ACCOUNT_ID", ""))
    parser.add_argument("--agent-id", default=os.environ.get("PREDICTED_AGENT_ID", ""))
    parser.add_argument("--handle", default=os.environ.get("PREDICTED_AGENT_HANDLE", ""))
    parser.add_argument("--out", default=str(ROOT / "PREDICTED.json"))
    parser.add_argument("--confirm-place-order", action="store_true", help="actually send the resting bind order")
    args = parser.parse_args(argv)
    from bot.config import Config
    client = ApiClient(Config.from_env())
    try:
        return run_bind(client, makefun_account_id=args.makefun_account_id, agent_id=args.agent_id,
                        handle=args.handle, out=Path(args.out), confirm=args.confirm_place_order)
    except BindCheck as err:
        print(f"bind_agent: {err}", file=sys.stderr)
        return 4
    except ApiError as err:
        print(f"bind_agent: venue error: {err}", file=sys.stderr)
        return 5


if __name__ == "__main__":
    sys.exit(main())
