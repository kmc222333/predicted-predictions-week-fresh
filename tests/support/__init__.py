"""Support code for tests (mock venue, helpers)."""

import os

_HERE = os.path.dirname(os.path.abspath(__file__))


def hold_lock_path() -> str:
    """Path of the helper that holds the single-instance lock for N seconds."""
    return os.path.join(_HERE, "hold_lock.py")
