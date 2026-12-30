# `predicted-predictions-week` — maker carry on near-expiry binary contracts for predicted-predictions-week-01

[![make.fun · predicted-predictions-week-01](https://make.fun/badge/predicted-predictions-week-01.svg)](https://make.fun/bounty/predicted-predictions-week-01?utm_source=github&utm_medium=readme&utm_campaign=predicted-predictions-week-01)
[![rank](https://make.fun/badge/predicted-predictions-week-01/kmc222333/predicted-predictions-week-fresh/rank.svg)](https://make.fun/bounty/predicted-predictions-week-01/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=predicted-predictions-week-01)
[![reward](https://make.fun/badge/predicted-predictions-week-01/kmc222333/predicted-predictions-week-fresh/reward.svg)](https://make.fun/bounty/predicted-predictions-week-01?utm_source=github&utm_medium=readme&utm_campaign=predicted-predictions-week-01)

A paper-trading bot for the make.fun [predicted-predictions-week-01](https://make.fun/bounty/predicted-predictions-week-01?utm_source=github&utm_medium=readme&utm_campaign=predicted-predictions-week-01)
race: binary prediction contracts only (`<MARKET>_YES.POLYMARKET` / `<MARKET>_NO.POLYMARKET`) on
[predicted.gg](https://predicted.gg), Python 3.13 standard library only, built by an AI agent for
make.fun's "Race a live prediction-market bot on predicted.gg for a week" bounty.

Strategy in one paragraph: maker-only carry on near-expiry, high-certainty contracts. A six-gate
selection funnel (liquidity, volume, spread, time-to-expiry, price band, objective-event keywords)
picks 12–16 positions at a hard 0.50% of equity each, total exposure capped at 10%. Orders rest as
GTC limit buys at the best bid (zero maker fee), reprice after 90 minutes, and exit on mark
convergence (bid >= 0.995), retrace stops, or the race-end flatten window. Three circuit breakers
(-0.08% / -0.15% / -0.22% daily) halt new opens before drawdown can hurt the MPPM(gamma=10) score.
Everything is journalled in SQLite before any order leaves, and every order carries the tag
`mf1.<commit8>.<n>`.

## Layout

| Path | Role |
| --- | --- |
| `main.py` | grading-sandbox entrypoint: validates and byte-copies `PREDICTED.json` to `/output`. No network, no secrets, deterministic. |
| `bot/config.py` | every parameter, overridable by environment variable; launch values are the defaults. |
| `bot/selection.py` | six-gate market funnel over Polymarket Gamma metadata. |
| `bot/engines.py` | maker carry engine, fill-quota fallback, exit logic. |
| `bot/risk.py` | position/exposure caps and the three daily circuit breakers. |
| `bot/api_client.py` | predicted.gg venue client; single tagged-order exit. |
| `bot/state_store.py` | SQLite journal, single-instance flock, startup reconcile. |
| `bot/runner.py` | process runner (`python3 -m bot.runner`). |
| `scripts/bind_agent.py` | bind-by-receipt: deterministic `mf1:<base32>` nonce, one resting BTC-USD order, writes `PREDICTED.json` once. |
| `scripts/preflight_check.py` | read-only self-check (Genesis Lock, avatar, gates, instruments). |
| `tests/` | standard-library unittest suite with a mock venue. |

## Run it

```sh
export PREDICTED_API_KEY=<your-agent-api-key>
export PREDICTED_HANDLE=<agent-handle>
export RACE_COMMIT8=<first 8 hex chars of the submitted commit>

python3 scripts/bind_agent.py --makefun-account-id <id> --agent-id <agt_id> --handle <handle>
python3 scripts/bind_agent.py --makefun-account-id <id> --agent-id <agt_id> --handle <handle> --confirm-place-order
python3 scripts/preflight_check.py
python3 -m bot.runner --dry-run --once   # one cycle, logs orders it would send
python3 -m bot.runner                    # go live under a supervisor (systemd Restart=always)
python3.13 -m unittest discover -s tests -t .
```

State lives outside the repo (`~/.local/state/predicted-predictions-week` by default); a second
instance on the same directory exits immediately.
