import pickle
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from momentum_strategy.backtest import StalePriceError, backtest
from momentum_strategy.config import make_default_config
from momentum_strategy.data import (
    download_data,
    load_local_ohlcv,
    validate_point_in_time_data,
)
from momentum_strategy.indicators import add_indicators
from momentum_strategy.performance import calculate_performance
from momentum_strategy.signals import get_triggered_stop_order, rank_stocks
from momentum_strategy.universe import (
    UniverseCoverageError,
    get_backtest_universe,
)


def make_rankable_rows(dates, close=100.0):
    return pd.DataFrame(
        {
            "Open": close,
            "High": close + 1,
            "Low": close - 1,
            "Close": close,
            "Volume": 1_000_000.0,
            "MA20": close - 5,
            "MA50": close - 10,
            "MA200": close - 20,
            "R20": 0.20,
            "R60": 0.20,
            "R120": 0.20,
            "RVOL5": 2.0,
            "ATR14": 2.0,
            "ATR14_Prior": 2.0,
            "ATR_Pct": 0.02,
            "RSI14": 60.0,
            "AvgDollarVol20": 100_000_000.0,
        },
        index=pd.DatetimeIndex(dates),
    )


def make_market_rows(dates):
    frame = make_rankable_rows(dates)
    frame["R20"] = 0.0
    frame["R60"] = 0.0
    return frame


class PointInTimeUniverseTests(unittest.TestCase):
    def test_historical_membership_excludes_future_nasdaq100_additions(self):
        config = make_default_config()
        config.UNIVERSE = "NASDAQ100"
        universe = get_backtest_universe(
            config,
            "2024-09-01",
            "2025-01-10",
        )

        self.assertNotIn("APP", universe.tickers_as_of("2024-09-03"))
        self.assertIn("APP", universe.tickers_as_of("2024-11-18"))
        self.assertNotIn("MSTR", universe.tickers_as_of("2024-10-03"))
        self.assertNotIn("PLTR", universe.tickers_as_of("2024-10-03"))
        self.assertIn("MSTR", universe.tickers_as_of("2024-12-23"))
        self.assertIn("PLTR", universe.tickers_as_of("2024-12-23"))
        self.assertIn("APP", list(universe))
        self.assertIsNotNone(pickle.loads(pickle.dumps(universe)))

    def test_historical_membership_fails_outside_verified_coverage(self):
        config = make_default_config()
        config.UNIVERSE = "NASDAQ100"

        with self.assertRaises(UniverseCoverageError):
            get_backtest_universe(config, "2014-12-31", "2015-01-03")

    def test_ranker_uses_membership_on_the_signal_date(self):
        config = make_default_config()
        config.UNIVERSE = "NASDAQ100"
        config.MIN_PRICE = 1
        config.MIN_AVG_DOLLAR_VOLUME = 1
        before = pd.Timestamp("2024-09-03")
        admitted = pd.Timestamp("2024-11-18")
        dates = [before, admitted]
        universe = get_backtest_universe(
            config,
            before,
            admitted + pd.Timedelta(days=1),
        )
        market = make_market_rows(dates)
        app = make_rankable_rows(dates)
        data = {config.MARKET_TICKER: market, "APP": app}

        before_scores = rank_stocks(config, data, universe, market, before)
        admitted_scores = rank_stocks(config, data, universe, market, admitted)

        self.assertNotIn("APP", before_scores["Ticker"].tolist())
        self.assertIn("APP", admitted_scores["Ticker"].tolist())

    def test_index_backtest_rejects_plain_current_constituent_list(self):
        config = make_default_config()
        config.UNIVERSE = "NASDAQ100"
        date = pd.Timestamp("2024-01-02")
        market = make_market_rows([date])

        with self.assertRaisesRegex(ValueError, "point-in-time"):
            backtest(
                config,
                {config.MARKET_TICKER: market},
                ["AAPL"],
                date,
                date + pd.Timedelta(days=1),
            )


class StopIntegrityTests(unittest.TestCase):
    def test_indicator_exposes_only_prior_session_atr_for_intraday_stops(self):
        dates = pd.bdate_range("2026-01-02", periods=20)
        close = pd.Series(np.linspace(100, 120, len(dates)), index=dates)
        raw = pd.DataFrame(
            {
                "Open": close,
                "High": close + 2,
                "Low": close - 2,
                "Close": close,
                "Volume": 1_000_000,
            }
        )

        enriched = add_indicators({"AAA": raw})["AAA"]

        pd.testing.assert_series_equal(
            enriched["ATR14_Prior"],
            enriched["ATR14"].shift(1),
            check_names=False,
        )

    def test_incomplete_bar_cannot_create_a_finite_atr(self):
        dates = pd.bdate_range("2026-01-02", periods=25)
        close = pd.Series(np.linspace(100, 120, len(dates)), index=dates)
        raw = pd.DataFrame(
            {
                "Open": close,
                "High": close + 2,
                "Low": close - 2,
                "Close": close,
                "Volume": 1_000_000,
            }
        )
        incomplete_date = dates[18]
        raw.loc[incomplete_date, "High"] = np.nan

        enriched = add_indicators({"AAA": raw})["AAA"]

        self.assertTrue(pd.isna(enriched.loc[incomplete_date, "ATR14"]))
        self.assertTrue(
            pd.isna(enriched.loc[dates[19], "ATR14_Prior"])
        )

    def test_stop_trigger_uses_prior_atr_not_same_day_atr(self):
        config = make_default_config()
        config.SLIPPAGE = 0.0
        config.USE_ATR_STOPS = True
        config.STOP_MODE = "ATR_ONLY"
        config.STOP_ATR_MULTIPLIER = 10.0
        config.TRAILING_ATR_MULTIPLIER = 1.0
        position = {
            "entry_price": 100.0,
            "entry_atr": 5.0,
            "highest_close": 100.0,
        }
        current_session = pd.Series(
            {"Open": 100.0, "Low": 94.0, "ATR14": 50.0}
        )

        reason, _, stop_price = get_triggered_stop_order(
            config,
            position,
            current_session,
            prior_atr=5.0,
        )

        self.assertEqual(reason, "Trailing Stop")
        self.assertEqual(stop_price, 95.0)

    def test_public_stop_helper_defaults_to_prior_atr_column(self):
        config = make_default_config()
        config.SLIPPAGE = 0.0
        config.USE_ATR_STOPS = True
        config.STOP_MODE = "ATR_ONLY"
        config.STOP_ATR_MULTIPLIER = 10.0
        config.TRAILING_ATR_MULTIPLIER = 1.0
        position = {
            "entry_price": 100.0,
            "entry_atr": 5.0,
            "highest_close": 100.0,
        }
        current_session = pd.Series(
            {
                "Open": 100.0,
                "Low": 94.0,
                "ATR14": 50.0,
                "ATR14_Prior": 5.0,
            }
        )

        reason, _, stop_price = get_triggered_stop_order(
            config,
            position,
            current_session,
        )

        self.assertEqual(reason, "Trailing Stop")
        self.assertEqual(stop_price, 95.0)

    def test_trailing_stop_can_rise_but_never_loosen(self):
        config = make_default_config()
        config.SLIPPAGE = 0.0
        config.USE_ATR_STOPS = True
        config.STOP_MODE = "ATR_ONLY"
        config.STOP_ATR_MULTIPLIER = 10.0
        config.TRAILING_ATR_MULTIPLIER = 1.0
        position = {
            "entry_price": 100.0,
            "entry_atr": 5.0,
            "highest_close": 120.0,
        }

        first = pd.Series({"Open": 120.0, "Low": 119.0})
        self.assertIsNone(
            get_triggered_stop_order(config, position, first, prior_atr=5.0)
        )
        self.assertEqual(position["trailing_stop_price"], 115.0)

        position["highest_close"] = 130.0
        second = pd.Series({"Open": 130.0, "Low": 120.0})
        self.assertIsNone(
            get_triggered_stop_order(config, position, second, prior_atr=20.0)
        )
        self.assertEqual(position["trailing_stop_price"], 115.0)

        position["highest_close"] = 140.0
        third = pd.Series({"Open": 140.0, "Low": 136.0})
        self.assertIsNone(
            get_triggered_stop_order(config, position, third, prior_atr=5.0)
        )
        self.assertEqual(position["trailing_stop_price"], 135.0)

    def test_backtest_stop_uses_prior_atr_column_end_to_end(self):
        config = make_default_config()
        config.UNIVERSE = "CUSTOM"
        config.TICKERS = ["AAA"]
        config.MAX_HOLDINGS = 1
        config.MAX_POSITION_WEIGHT = 1.0
        config.ALLOW_FRACTIONAL_SHARES = True
        config.SLIPPAGE = 0.0
        config.USE_ATR_STOPS = True
        config.STOP_MODE = "ATR_ONLY"
        config.STOP_ATR_MULTIPLIER = 10.0
        config.TRAILING_ATR_MULTIPLIER = 1.0
        config.MIN_PRICE = 1
        config.MIN_AVG_DOLLAR_VOLUME = 1
        dates = pd.bdate_range("2026-01-05", periods=5)
        market = make_market_rows(dates)
        stock = make_rankable_rows(dates)
        stock["ATR14"] = [5.0, 5.0, 50.0, 50.0, 50.0]
        stock["ATR14_Prior"] = [np.nan, 5.0, 5.0, 50.0, 50.0]
        stock.loc[dates[2], "Low"] = 94.0

        _, trades = backtest(
            config,
            {config.MARKET_TICKER: market, "AAA": stock},
            ["AAA"],
            dates[0],
            dates[-1] + pd.Timedelta(days=1),
        )

        same_day = trades.loc[trades["Date"] == dates[2], "Action"].tolist()
        self.assertEqual(same_day, ["BUY", "SELL"])
        sell = trades[trades["Action"] == "SELL"].iloc[0]
        self.assertEqual(sell["Reason"], "Trailing Stop")
        self.assertEqual(sell["StopPrice"], 95.0)


class MissingPriceIntegrityTests(unittest.TestCase):
    def make_backtest_inputs(self, missing_dates):
        config = make_default_config()
        config.UNIVERSE = "CUSTOM"
        config.TICKERS = ["AAA"]
        config.MAX_HOLDINGS = 1
        config.MAX_POSITION_WEIGHT = 1.0
        config.ALLOW_FRACTIONAL_SHARES = True
        config.SLIPPAGE = 0.0
        config.USE_ATR_STOPS = False
        config.STOP_LOSS_PCT = 0.99
        config.TRAILING_STOP_PCT = 0.99
        config.MIN_PRICE = 1
        config.MIN_AVG_DOLLAR_VOLUME = 1
        dates = pd.bdate_range("2026-01-05", periods=6)
        market = make_market_rows(dates)
        stock_dates = [date for date in dates if date not in set(missing_dates)]
        stock = make_rankable_rows(stock_dates)
        return config, dates, {config.MARKET_TICKER: market, "AAA": stock}

    def test_missing_close_carries_last_mark_and_flags_staleness(self):
        dates = pd.bdate_range("2026-01-05", periods=6)
        config, dates, data = self.make_backtest_inputs({dates[3]})

        equity, _ = backtest(
            config,
            data,
            ["AAA"],
            dates[0],
            dates[-1] + pd.Timedelta(days=1),
        )

        self.assertAlmostEqual(equity.loc[dates[3], "PortfolioValue"], 10_000.0)
        self.assertEqual(equity.loc[dates[3], "NumStalePositions"], 1)
        self.assertEqual(equity.loc[dates[3], "StalePositions"], "AAA")
        self.assertEqual(equity.loc[dates[4], "NumStalePositions"], 0)

    def test_prolonged_missing_price_fails_instead_of_hiding_position(self):
        dates = pd.bdate_range("2026-01-05", periods=6)
        config, dates, data = self.make_backtest_inputs({dates[3], dates[4]})
        config.MAX_STALE_PRICE_SESSIONS = 1

        with self.assertRaisesRegex(StalePriceError, "AAA.*2 consecutive"):
            backtest(
                config,
                data,
                ["AAA"],
                dates[0],
                dates[-1] + pd.Timedelta(days=1),
            )

    def test_partial_stop_quote_counts_as_stale_even_with_valid_close(self):
        config, dates, data = self.make_backtest_inputs(set())
        data["AAA"].loc[dates[3], "High"] = np.nan

        equity, _ = backtest(
            config,
            data,
            ["AAA"],
            dates[0],
            dates[-1] + pd.Timedelta(days=1),
        )

        self.assertEqual(equity.loc[dates[3], "NumStalePositions"], 1)
        self.assertEqual(equity.loc[dates[3], "StalePositions"], "AAA")
        self.assertEqual(equity.loc[dates[4], "NumStalePositions"], 0)

    def test_repeated_partial_stop_quotes_fail_closed(self):
        config, dates, data = self.make_backtest_inputs(set())
        config.MAX_STALE_PRICE_SESSIONS = 1
        data["AAA"].loc[[dates[3], dates[4]], "Low"] = np.nan

        with self.assertRaisesRegex(StalePriceError, "AAA.*2 consecutive"):
            backtest(
                config,
                data,
                ["AAA"],
                dates[0],
                dates[-1] + pd.Timedelta(days=1),
            )

    def test_invalid_benchmark_close_cannot_erase_a_session(self):
        config, dates, data = self.make_backtest_inputs(set())
        data[config.MARKET_TICKER].loc[dates[3], "Close"] = np.nan

        with self.assertRaisesRegex(
            StalePriceError,
            "QQQ has no valid close.*2026-01-08",
        ):
            backtest(
                config,
                data,
                ["AAA"],
                dates[0],
                dates[-1] + pd.Timedelta(days=1),
            )

    def test_absent_benchmark_row_cannot_erase_an_observed_stock_session(self):
        config, dates, data = self.make_backtest_inputs(set())
        config.COMPARISON_BENCHMARK_TICKERS = []
        data[config.MARKET_TICKER] = data[config.MARKET_TICKER].drop(
            index=dates[3]
        )

        with self.assertRaisesRegex(
            StalePriceError,
            "QQQ has no valid close.*2026-01-08",
        ):
            backtest(
                config,
                data,
                ["AAA"],
                dates[0],
                dates[-1] + pd.Timedelta(days=1),
            )

    def test_sell_waits_for_next_valid_open_instead_of_disappearing(self):
        config, dates, data = self.make_backtest_inputs(set())
        stock = data["AAA"]
        stock.loc[dates[2]:, "RSI14"] = 40.0
        stock.loc[dates[3], "Open"] = np.nan
        stock.loc[dates[4], "Open"] = 80.0

        _, trades = backtest(
            config,
            data,
            ["AAA"],
            dates[0],
            dates[-1] + pd.Timedelta(days=1),
        )

        sells = trades[trades["Action"] == "SELL"]
        self.assertEqual(sells.iloc[0]["Date"], dates[4])
        self.assertEqual(sells.iloc[0]["Reason"], "Failed Filter")
        self.assertEqual(sells.iloc[0]["Price"], 80.0)

    def test_point_in_time_candidate_data_cannot_vanish_silently(self):
        dates = pd.bdate_range("2026-01-05", periods=3)

        class FakePointInTimeUniverse:
            is_point_in_time = True
            start = dates[0]
            end_exclusive = dates[-1] + pd.Timedelta(days=1)

            @staticmethod
            def tickers_as_of(_date):
                return ("AAA",)

        config = make_default_config()
        config.MAX_STALE_PRICE_SESSIONS = 1
        market = make_market_rows(dates)
        stock = make_rankable_rows([dates[0]])

        with self.assertRaisesRegex(ValueError, "AAA exceeded 1"):
            validate_point_in_time_data(
                config,
                FakePointInTimeUniverse(),
                {config.MARKET_TICKER: market, "AAA": stock},
            )

    def test_local_delisted_ticker_file_is_loaded_and_date_filtered(self):
        with TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "AAA.csv"
            pd.DataFrame(
                {
                    "Date": ["2026-01-05", "2026-01-06", "2026-01-07"],
                    "Open": [10.0, 11.0, 12.0],
                    "High": [11.0, 12.0, 13.0],
                    "Low": [9.0, 10.0, 11.0],
                    "Close": [10.5, 11.5, 12.5],
                    "Volume": [1000, 1100, 1200],
                }
            ).to_csv(path, index=False)

            frame = load_local_ohlcv(
                tmpdir,
                "AAA",
                start="2026-01-06",
                end="2026-01-07",
            )

        self.assertEqual(frame.index.tolist(), [pd.Timestamp("2026-01-06")])
        self.assertEqual(frame.iloc[0]["Close"], 11.5)

    @patch("momentum_strategy.data.yf.download")
    def test_verified_ticker_alias_keeps_predecessor_as_logical_symbol(
        self,
        mock_download,
    ):
        dates = pd.bdate_range("2021-01-04", periods=2)
        vendor_frame = make_rankable_rows(dates)[
            ["Open", "High", "Low", "Close", "Volume"]
        ]
        mock_download.return_value = pd.concat(
            {"META": vendor_frame, "QQQ": vendor_frame},
            axis=1,
        )
        config = make_default_config()
        config.UNIVERSE = "CUSTOM"
        config.COMPARISON_BENCHMARK_TICKERS = []
        config.HISTORICAL_PRICE_DATA_DIR = None
        config.DATA_TICKER_ALIASES = {"FB": "META"}

        data = download_data(
            config,
            ["FB"],
            start=dates[0],
            end=dates[-1] + pd.Timedelta(days=1),
            progress=False,
        )

        requested = mock_download.call_args.args[0]
        self.assertIn("META", requested)
        self.assertNotIn("FB", requested)
        self.assertIn("FB", data)
        pd.testing.assert_series_equal(
            data["FB"]["Close"],
            vendor_frame["Close"],
            check_names=False,
            check_freq=False,
        )


class PerformanceIntegrityTests(unittest.TestCase):
    def test_drawdown_includes_loss_from_initial_capital(self):
        dates = pd.bdate_range("2026-01-05", periods=3)
        equity = pd.DataFrame(
            {"PortfolioValue": [100.0, 90.0, 95.0]},
            index=dates,
        )

        metrics, drawdown = calculate_performance(equity, initial_capital=100.0)

        self.assertEqual(drawdown.loc[dates[0]], 0.0)
        self.assertAlmostEqual(drawdown.loc[dates[1]], -0.10)
        self.assertAlmostEqual(metrics["Max Drawdown"], -0.10)

    def test_performance_rejects_missing_observations(self):
        dates = pd.bdate_range("2026-01-05", periods=3)
        equity = pd.DataFrame(
            {"PortfolioValue": [100.0, np.nan, 95.0]},
            index=dates,
        )

        with self.assertRaisesRegex(ValueError, "cannot be silently removed"):
            calculate_performance(equity, initial_capital=100.0)


if __name__ == "__main__":
    unittest.main()
