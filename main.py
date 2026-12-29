#!/usr/bin/env python3.13
"""Sandbox entrypoint for predicted-predictions-week-01.

Runs as:  python3.13 -P -s main.py

This file is physically isolated from ``bot/``: it imports nothing but the
standard library, opens no network connection, reads no secret, writes no
timestamp and no random value.  Its only job is to validate
``$MAKEFUN_BOT_DIR/PREDICTED.json`` and copy the validated bytes,
verbatim and deterministically, to ``$MAKEFUN_OUTPUT_DIR/PREDICTED.json``
with mode 0644.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys

MAX_BYTES = 16384
OUTPUT_MODE = 0o644

# Order ids this entrypoint accepts.  The dotted form is the competition tag
# ``mf1.<commit8>.<n>``; the colon form is the base32 binding nonce used by
# the same organiser.  Both are accepted so a valid binding is never refused
# by the sandbox; tighten here once the kit's RULES name one form only.
TAG_DOTTED = re.compile(r"^mf1\.[0-9a-f]{8}\.[0-9]+$")
TAG_NONCE = re.compile(r"^mf1:[a-z2-7]{40}$")
HANDLE_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,30}[a-z0-9])?$")
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
COMMIT8_RE = re.compile(r"^[0-9a-f]{8}$")


class ValidationError(Exception):
    """The binding file is not fit to be shown to the grader."""


def _is_tagged(client_order_id: object) -> bool:
    return isinstance(client_order_id, str) and bool(
        TAG_DOTTED.match(client_order_id) or TAG_NONCE.match(client_order_id)
    )


def validate_document(raw: bytes, expected_commit8: str | None = None) -> dict:
    """Return the parsed document or raise :class:`ValidationError`."""
    if not raw:
        raise ValidationError("PREDICTED.json is empty")
    if len(raw) > MAX_BYTES:
        raise ValidationError(f"PREDICTED.json is {len(raw)} bytes, limit is {MAX_BYTES}")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValidationError(f"PREDICTED.json is not valid UTF-8: {exc}") from exc
    try:
        doc = json.loads(text)
    except ValueError as exc:
        raise ValidationError(f"PREDICTED.json is not valid JSON: {exc}") from exc
    if not isinstance(doc, dict):
        raise ValidationError("PREDICTED.json must be a JSON object")

    handle = doc.get("handle")
    if not isinstance(handle, str) or not handle.strip():
        raise ValidationError("handle is missing or empty")
    if not HANDLE_RE.match(handle):
        raise ValidationError("handle has unexpected characters")

    order = doc.get("order")
    if not isinstance(order, dict):
        raise ValidationError("order is missing or not an object")
    client_order_id = order.get("client_order_id")
    if not _is_tagged(client_order_id):
        raise ValidationError("order.client_order_id is not a tagged competition id")
    if TAG_DOTTED.match(client_order_id) and "asset_class" in order and order["asset_class"] != "prediction":
        # A dotted race order is always a prediction contract.  The nonce-form bind
        # order is exempt: the kit's RULES.txt and the starter's PREDICTED.json
        # template bind with BTC-USD / asset_class "crypto" (a resting far-below-touch
        # limit that never fills, so out_of_class_fills stays 0).
        raise ValidationError("order.asset_class must be 'prediction'")
    if expected_commit8 and TAG_DOTTED.match(client_order_id):
        if client_order_id.split(".")[1] != expected_commit8:
            raise ValidationError("order.client_order_id does not carry RACE_COMMIT8")

    receipt = doc.get("receipt")
    if not isinstance(receipt, dict):
        raise ValidationError("receipt is missing or not an object")
    signature = receipt.get("signature")
    if not isinstance(signature, str) or not signature.strip():
        raise ValidationError("receipt.signature is missing or empty")
    receipt_id = receipt.get("client_order_id")
    if receipt_id is not None and receipt_id != client_order_id:
        raise ValidationError("receipt.client_order_id does not match order.client_order_id")
    body_hash = receipt.get("body_hash")
    if body_hash is not None and not (
        isinstance(body_hash, str) and HEX64_RE.match(body_hash)
    ):
        raise ValidationError("receipt.body_hash is not a sha-256 hex digest")
    return doc


def _expected_commit8() -> str | None:
    value = os.environ.get("RACE_COMMIT8", "").strip().lower()
    return value if COMMIT8_RE.match(value) else None


def run(bot_dir: str, output_dir: str, expected_commit8: str | None) -> tuple[str, str]:
    src = os.path.join(bot_dir, "PREDICTED.json")
    with open(src, "rb") as fh:
        raw = fh.read(MAX_BYTES + 1)
    validate_document(raw, expected_commit8)
    # Copy the validated bytes exactly: no re-serialisation, no reordering.
    payload = raw
    os.makedirs(output_dir, exist_ok=True)
    tmp_path = os.path.join(output_dir, ".PREDICTED.json.tmp")
    fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, OUTPUT_MODE)
    try:
        os.fchmod(fd, OUTPUT_MODE)
        with os.fdopen(fd, "wb") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
    except BaseException:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise
    dst = os.path.join(output_dir, "PREDICTED.json")
    os.replace(tmp_path, dst)
    os.chmod(dst, OUTPUT_MODE)
    return dst, hashlib.sha256(payload).hexdigest()


def main(argv: list[str]) -> int:
    bot_dir = os.environ.get("MAKEFUN_BOT_DIR", "/bot")
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        dst, digest = run(bot_dir, output_dir, _expected_commit8())
    except (ValidationError, OSError) as exc:
        print(f"main.py: refusing to publish PREDICTED.json: {exc}", file=sys.stderr)
        return 1
    print(f"PREDICTED.json ok -> {dst} sha256={digest}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
