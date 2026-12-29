"""Clock/calendar phases, config loading and MPPM."""

from __future__ import annotations

import math
import unittest
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

from bot import clock as clk
from bot import config as cfg
from bot import metrics, num
from bot.clock import SimClock, phase_at


class TestWindowCalendar(unittest.TestCase):
    def test_window_is_eight_utc_calendar_days(self):
        days = clk.window_days()
        self.assertEqual(
            days,
            ["2026-12-26", "2026-12-27", "2026-12-28", "2026-12-29",
             "2026-12-30", "2026-12-31", "2027-01-01", "2027-01-02"],
        )
        self.assertEqual(len(days), 8)
        self.assertEqual(cfg.WINDOW_END - cfg.WINDOW_START, timedelta(days=7))

    def test_phase_boundaries(self):
        cases = [
            ("2026-12-26T23:46:59Z", clk.PRE_WINDOW),
            ("2026-12-26T23:47:00Z", clk.TRADING),
            ("2026-12-29T18:00:00Z", clk.TRADING),
            ("2027-01-02T20:59:59Z", clk.TRADING),
            ("2027-01-02T21:00:00Z", clk.NO_NEW_ENTRY),
            ("2027-01-02T21:59:59Z", clk.NO_NEW_ENTRY),
            ("2027-01-02T22:00:00Z", clk.FLATTEN),
            ("2027-01-02T22:29:59Z", clk.FLATTEN),
            ("2027-01-02T22:30:00Z", clk.FLATTEN_RETRY),
            ("2027-01-02T23:29:59Z", clk.FLATTEN_RETRY),
            ("2027-01-02T23:30:00Z", clk.HALTED),
            ("2027-01-02T23:47:00Z", clk.HALTED),
        ]
        for text, expected in cases:
            with self.subTest(at=text):
                self.assertEqual(phase_at(clk.parse_iso(text)), expected)
                self.assertEqual(clk.new_entries_allowed(clk.parse_iso(text)), expected == clk.TRADING)

    def test_in_window_and_engine_c_gate(self):
        self.assertFalse(clk.in_window(clk.parse_iso("2026-12-26T23:46:59Z")))
        self.assertTrue(clk.in_window(clk.parse_iso("2026-12-26T23:47:00Z")))
        self.assertTrue(clk.in_window(clk.parse_iso("2027-01-02T23:46:59Z")))
        self.assertFalse(clk.in_window(clk.parse_iso("2027-01-02T23:47:00Z")))
        self.assertFalse(clk.engine_c_active(clk.parse_iso("2026-12-29T17:59:59Z")))
        self.assertTrue(clk.engine_c_active(clk.parse_iso("2026-12-29T18:00:00Z")))
        self.assertFalse(clk.engine_c_active(clk.parse_iso("2027-01-03T00:00:00Z")))

    def test_naive_datetimes_are_refused(self):
        with self.assertRaises(ValueError):
            phase_at(datetime(2026, 12, 27))
        with self.assertRaises(ValueError):
            SimClock(datetime(2026, 12, 27))

    def test_non_utc_inputs_are_converted(self):
        ist = timezone(timedelta(hours=5, minutes=30))
        local = datetime(2026, 12, 27, 5, 17, 0, tzinfo=ist)  # 23:47Z on the 26th
        self.assertEqual(phase_at(local), clk.TRADING)
        self.assertEqual(clk.utc_day(local), "2026-12-26")

    def test_sim_clock_sleep_advances_virtual_time(self):
        sim = SimClock(clk.parse_iso("2026-12-26T23:40:00Z"))
        self.assertEqual(phase_at(sim.now()), clk.PRE_WINDOW)
        sim.sleep(7 * 60)
        self.assertEqual(sim.now(), cfg.WINDOW_START)
        self.assertEqual(sim.monotonic(), 420.0)
        self.assertEqual(sim.sleep_calls, 1)


class TestConfig(unittest.TestCase):
    def test_from_env_reads_key_commit_and_overrides(self):
        env = {
            "CT_API_KEY": " ct_sk_example ",
            "RACE_COMMIT8": "1A2B3C4D",
            "BOT_STATE_DIR": "/tmp/pw-state",
            "PREDICTED_HANDLE": "steady-desk",
            "PREDICTED_API_BASE": "http://127.0.0.1:9/",
        }
        config = cfg.Config.from_env(env)
        self.assertTrue(config.has_credentials)
        self.assertEqual(config.commit8, "1a2b3c4d")
        self.assertEqual(config.api_base, "http://127.0.0.1:9")
        self.assertEqual(config.handle, "steady-desk")
        self.assertNotIn("ct_sk_example", repr(config))
        self.assertNotIn("ct_sk_example", str(config.public_dict()))
        self.assertIn("commit8", config.public_dict())

    def test_bad_commit_refused(self):
        with self.assertRaises(ValueError):
            cfg.Config.from_env({"RACE_COMMIT8": "nothex"})
        with self.assertRaises(ValueError):
            cfg.Config.from_env({"RACE_COMMIT8": "1234567"})

    def test_defaults_need_no_env(self):
        config = cfg.Config.from_env({})
        self.assertFalse(config.has_credentials)
        self.assertIsNone(config.api_key)
        self.assertEqual(
            config.state_dir,
            Path("~/.local/state/predicted-predictions-week").expanduser(),
        )
        self.assertEqual(config.max_workers, 8)
        self.assertEqual(config.limit_per_contract, Decimal("0.005"))
        self.assertEqual(config.limit_per_cluster, Decimal("0.010"))
        self.assertEqual(config.limit_total, Decimal("0.14"))
        self.assertEqual(config.limit_per_day_new, Decimal("0.07"))
        self.assertEqual(config.after_tier3_total, Decimal("0.05"))
        self.assertEqual(config.band_low, Decimal("0.930"))
        self.assertEqual(config.band_high, Decimal("0.975"))
        self.assertEqual(config.maker_min_net_return, Decimal("0.020"))
        self.assertEqual(config.repost_min_interval, 1800.0)
        self.assertEqual(config.max_candidates, 24)
        self.assertEqual(config.order_timeout, 5400.0)

    def test_key_alt_env(self):
        self.assertEqual(cfg.Config.from_env({"PREDICTED_API_KEY": "k"}).api_key, "k")


class TestNum(unittest.TestCase):
    def test_floor_and_ceil_step(self):
        self.assertEqual(num.floor_step(Decimal("0.9567"), Decimal("0.001")), Decimal("0.956"))
        self.assertEqual(num.ceil_step(Decimal("0.9561"), Decimal("0.001")), Decimal("0.957"))
        self.assertEqual(num.floor_step(Decimal("0.999"), Decimal("0.01")), Decimal("0.99"))
        self.assertEqual(num.floor_step(Decimal("123.456"), Decimal("0.01")), Decimal("123.45"))
        self.assertEqual(num.floor_step(Decimal("0.999"), Decimal("1")), Decimal("0"))
        self.assertEqual(num.floor_step(Decimal("-0.004"), Decimal("0.01")), Decimal("-0.01"))
        self.assertEqual(num.round_step(Decimal("0.9565"), Decimal("0.001")), Decimal("0.957"))
        with self.assertRaises(ValueError):
            num.floor_step(Decimal("1"), Decimal("0"))

    def test_fmt_has_no_exponent(self):
        self.assertEqual(num.fmt(Decimal("1E+1")), "10")
        self.assertEqual(num.fmt(Decimal("0.0100")), "0.01")
        self.assertEqual(num.fmt(Decimal("-0.000")), "0")
        self.assertEqual(num.fmt(Decimal("5"), 2), "5")
        self.assertEqual(num.fmt(Decimal("0.5"), 4), "0.5")

    def test_dec_rejects_junk(self):
        self.assertIsNone(num.dec("abc"))
        self.assertIsNone(num.dec(None))
        self.assertIsNone(num.dec(True))
        self.assertIsNone(num.dec("NaN"))
        self.assertEqual(num.dec(" 0.95 "), Decimal("0.95"))
        self.assertEqual(num.dec(0.95), Decimal("0.95"))
        with self.assertRaises(TypeError):
            num.D(True)

    def test_is_multiple_of(self):
        self.assertTrue(num.is_multiple_of(Decimal("0.95"), Decimal("0.01")))
        self.assertFalse(num.is_multiple_of(Decimal("0.955"), Decimal("0.01")))


class TestMPPM(unittest.TestCase):
    def _exact(self, returns, rfs, days=365.0):
        # Exact rational reference: per-split ((1+r)/(1+rf))^-9, then the mean.
        total = sum(
            ((Fraction(1) + Fraction(r)) / (Fraction(1) + Fraction(rf))) ** (-9)
            for r, rf in zip(returns, rfs)
        )
        mean = total / len(returns)
        return (days / -9.0) * math.log(float(mean))

    def test_matches_exact_rational_computation(self):
        returns = [0.0003, -0.0001, 0.0002, 0.0, 0.0004, 0.0001, -0.00005, 0.00025]
        rfs = [0.000117] * 8
        expected = self._exact(returns, rfs)
        actual = metrics.mppm_gamma10(returns, rfs)
        self.assertAlmostEqual(actual, expected, delta=1e-9)
        self.assertGreater(actual, 0.0)

    def test_flat_days_with_positive_rf_score_negative(self):
        rfs = [0.000117] * 8
        value = metrics.mppm_gamma10([0.0] * 8, rfs)
        self.assertAlmostEqual(value, self._exact([0.0] * 8, rfs), delta=1e-9)
        self.assertLess(value, 0.0)
        # The cost of a flat day is about rf * 365 per year.
        self.assertAlmostEqual(value, -365 * 0.000117, delta=2e-4)

    def test_monotone_in_returns_and_punishes_variance(self):
        rfs = [0.0] * 8
        steady = metrics.mppm_gamma10([0.001] * 8, rfs)
        lucky = metrics.mppm_gamma10([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.008], rfs)
        self.assertGreater(steady, lucky)
        self.assertGreater(metrics.mppm_gamma10([0.002] * 8, rfs), steady)
        # the -1% day dominates: (0.99)^-9 outweighs eight small gains
        mixed = metrics.mppm_gamma10([0.001, 0.001, -0.01, 0.001, 0.001, 0.001, 0.001, 0.001], rfs)
        self.assertLess(mixed, 0.0)

    def test_total_loss_and_bad_inputs(self):
        self.assertEqual(metrics.mppm_gamma10([-1.0, 0.0]), -math.inf)
        self.assertEqual(metrics.mppm_gamma10([]), 0.0)
        with self.assertRaises(ValueError):
            metrics.mppm_gamma10([0.1, 0.2], [0.0])
        with self.assertRaises(ValueError):
            metrics.mppm([0.1], [0.0], gamma=1.0)

    def test_drawdown_and_returns(self):
        equity = ["100000", "100050", "100020", "100090", "100000", "100100"]
        self.assertAlmostEqual(metrics.max_drawdown(equity), 1 - 100000 / 100090, places=12)
        self.assertAlmostEqual(metrics.total_return(equity), 0.001, places=12)
        self.assertEqual(metrics.max_drawdown([]), 0.0)
        self.assertEqual(metrics.daily_returns(equity)[0], 100050 / 100000 - 1)
        with self.assertRaises(ValueError):
            metrics.daily_returns([0, 1])


if __name__ == "__main__":
    unittest.main()
