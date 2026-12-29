"""Hold the single-instance lock for a few seconds (used by the flock test)."""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from bot.state_store import StateStore  # noqa: E402


def main() -> int:
    state_dir, seconds = sys.argv[1], float(sys.argv[2])
    store = StateStore(state_dir).open()
    print("locked", flush=True)
    time.sleep(seconds)
    store.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
