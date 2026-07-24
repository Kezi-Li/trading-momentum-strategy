import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from momentum_strategy.backtest import backtest
from momentum_strategy.config import (
    format_parameter_for_display,
    make_default_config,
)
from momentum_strategy.indicators import add_indicators, compute_atr, compute_rsi
from momentum_strategy.live import (
    LiveConfig,
    generate_stop_orders,
    generate_rebalance_orders,
    get_live_cooldown_tickers,
    holdings_to_positions,
    load_current_holdings,
    load_live_selected_parameters,
    load_latest_sell_dates,
    save_live_exit_state,
    save_live_position_state,
)
from momentum_strategy.signals import (
    TRAILING_STOP_COLUMN,
    TRAILING_STOP_STATE_KEY,
    calculate_buy_shares,
    calculate_stop_prices,
    evaluate_rebalance_exit,
    get_buy_candidate_tickers,
    get_position_holding_days,
    get_triggered_stop_order,
)
from momentum_strategy.trade_journal import (
    load_account_state,
    load_holdings,
    record_cash,
    record_trade,
    save_holdings,
)
from momentum_strategy.tuning import (
    effective_parameter_grid,
    iter_effective_parameter_grid,
    iter_tuning_candidates,
    test_fold_parameters_on_final_period,
)
from momentum_strategy.universe import (
    extract_constituent_tickers,
    nasdaq100_tickers_from_api_payload,
)
from record_live_trade import build_stop_order_summary, infer_entry_atr
from strategy_settings import CONFIG
from tune_live_parameters import get_live_data_end_date, get_live_tuning_window


def make_price_data(start="2023-01-02", end="2026-05-01", multiplier=1.0):
    dates = pd.bdate_range(start, end)
    close = pd.Series(np.linspace(100, 180, len(dates)) * multiplier, index=dates)

    return pd.DataFrame(
        {
            "Open": close * 0.999,
            "High": close * 1.01,
            "Low": close * 0.99,
            "Close": close,
            "Volume": 1_000_000,
        }
    )


class StrategyCoreTests(unittest.TestCase):
    def test_shared_settings_config_is_importable(self):
        self.assertEqual(CONFIG.MARKET_TICKER, "QQQ")
        self.assertGreater(CONFIG.INITIAL_CAPITAL, 0)

    def test_nasdaq100_api_payload_extracts_symbols(self):
        payload = {
            "data": {
                "data": {
                    "rows": [
                        {"symbol": "AAPL"},
                        {"symbol": "BRK.B"},
                        {"symbol": ""},
                    ]
                }
            }
        }

        tickers = nasdaq100_tickers_from_api_payload(payload, min_count=2)

        self.assertEqual(tickers, ["AAPL", "BRK.B"])

    def test_constituent_table_promotes_symbol_header_row(self):
        table = pd.DataFrame(
            [
                ["Symbol", "Company Name"],
                ["AAPL", "APPLE INC."],
                ["MSFT", "MICROSOFT CORP."],
            ]
        )

        tickers = extract_constituent_tickers([table], "test", min_count=2)

        self.assertEqual(tickers, ["AAPL", "MSFT"])

    def test_constituent_table_extracts_wikipedia_ticker_column(self):
        table = pd.DataFrame(
            {
                "Ticker": ["GOOGL", "GOOG"],
                "Company": ["Alphabet Class A", "Alphabet Class C"],
            }
        )

        tickers = extract_constituent_tickers([table], "test", min_count=2)

        self.assertEqual(tickers, ["GOOGL", "GOOG"])

    def test_live_tuning_window_defaults_to_recent_training_years(self):
        config = make_default_config()
        config.END_DATE = "2026-06-03"
        config.LIVE_TUNING_END_DATE = config.END_DATE
        config.LIVE_TUNING_TRAIN_YEARS = 2

        train_start, train_end = get_live_tuning_window(config)

        self.assertEqual(train_start, pd.Timestamp("2024-06-03"))
        self.assertEqual(train_end, pd.Timestamp("2026-06-03"))

    def test_live_tuning_download_end_covers_live_tuning_end(self):
        config = make_default_config()
        config.END_DATE = "2026-06-03"
        train_end = pd.Timestamp("2026-06-04")

        self.assertEqual(get_live_data_end_date(config, train_end), "2026-06-04")

    def test_buy_shares_floor_to_integer(self):
        config = make_default_config()
        config.ALLOW_FRACTIONAL_SHARES = False

        shares = calculate_buy_shares(
            config,
            target_position_value=1_000,
            buy_price=123,
            available_cash=10_000,
        )

        self.assertEqual(shares, 8.0)

    def test_buy_candidates_can_auto_fill_beyond_max_holdings(self):
        config = make_default_config()
        config.MAX_HOLDINGS = 2
        scores = pd.DataFrame({"Ticker": ["AAA", "BBB", "CCC", "DDD"]})

        config.AUTO_FILL_COOLDOWN_SLOTS = False
        self.assertEqual(get_buy_candidate_tickers(config, scores), ["AAA", "BBB"])

        config.AUTO_FILL_COOLDOWN_SLOTS = True
        self.assertEqual(
            get_buy_candidate_tickers(config, scores),
            ["AAA", "BBB", "CCC", "DDD"],
        )

    def test_apply_parameters_parses_boolean_strings(self):
        config = make_default_config()

        config.apply_parameters({"AUTO_FILL_COOLDOWN_SLOTS": "True"})
        self.assertTrue(config.AUTO_FILL_COOLDOWN_SLOTS)

        config.apply_parameters({"AUTO_FILL_COOLDOWN_SLOTS": "False"})
        self.assertFalse(config.AUTO_FILL_COOLDOWN_SLOTS)

        config.apply_parameters({"STOP_MODE": "atr_only"})
        self.assertEqual(config.STOP_MODE, "ATR_ONLY")

    def test_atr_stop_mode_choice_configures_stop_mode_grid(self):
        config = make_default_config()

        config.set_atr_stop_modes("ATR_CAPPED")
        self.assertEqual(config.STOP_MODE, "ATR_CAPPED")
        self.assertEqual(config.PARAMETER_GRID["STOP_MODE"], ["ATR_CAPPED"])

        config.set_atr_stop_modes("ATR_Only")
        self.assertEqual(config.STOP_MODE, "ATR_ONLY")
        self.assertEqual(config.PARAMETER_GRID["STOP_MODE"], ["ATR_ONLY"])

        config.set_atr_stop_modes("BOTH")
        self.assertEqual(config.STOP_MODE, "ATR_CAPPED")
        self.assertEqual(config.PARAMETER_GRID["STOP_MODE"], ["ATR_CAPPED", "ATR_ONLY"])

    def test_atr_only_parameter_summary_marks_percentage_caps_inactive(self):
        config = make_default_config()
        config.USE_ATR_STOPS = True
        config.STOP_MODE = "ATR_ONLY"

        rendered = format_parameter_for_display(
            config,
            "MAX_STOP_LOSS_PCT",
            "12.00%",
        )

        self.assertIn("inactive for ATR_ONLY", rendered)
        self.assertIn("ATR_CAPPED", rendered)

        config.STOP_MODE = "ATR_CAPPED"
        self.assertEqual(
            format_parameter_for_display(
                config,
                "MAX_STOP_LOSS_PCT",
                "12.00%",
            ),
            "12.00%",
        )

    def test_atr_only_grid_collapses_inactive_cap_dimensions(self):
        config = make_default_config()
        config.USE_ATR_STOPS = True
        config.PARAMETER_GRID["USE_ATR_STOPS"] = [True]
        config.PARAMETER_GRID["STOP_MODE"] = ["ATR_ONLY"]
        config.PARAMETER_GRID["MAX_STOP_LOSS_PCT"] = [0.08, 0.12]
        config.PARAMETER_GRID["MAX_TRAILING_STOP_PCT"] = [0.10, 0.15]

        grid = effective_parameter_grid(config)

        self.assertEqual(grid["MAX_STOP_LOSS_PCT"], [config.MAX_STOP_LOSS_PCT])
        self.assertEqual(
            grid["MAX_TRAILING_STOP_PCT"],
            [config.MAX_TRAILING_STOP_PCT],
        )

    def test_exit_control_parameters_are_tunable(self):
        config = make_default_config()

        self.assertIn("MIN_HOLD_DAYS", config.PARAMETER_GRID)
        self.assertIn(config.MIN_HOLD_DAYS, config.PARAMETER_GRID["MIN_HOLD_DAYS"])
        self.assertIn("FAILED_FILTER_CONFIRM_DAYS", config.PARAMETER_GRID)
        self.assertIn(
            config.FAILED_FILTER_CONFIRM_DAYS,
            config.PARAMETER_GRID["FAILED_FILTER_CONFIRM_DAYS"],
        )
        self.assertIn("LET_WINNERS_RUN_ABOVE_MA20", config.PARAMETER_GRID)
        self.assertIn(
            config.LET_WINNERS_RUN_ABOVE_MA20,
            config.PARAMETER_GRID["LET_WINNERS_RUN_ABOVE_MA20"],
        )
        self.assertEqual(config.MIN_HOLD_DAYS, 0)
        self.assertEqual(config.FAILED_FILTER_CONFIRM_DAYS, 1)
        self.assertFalse(config.LET_WINNERS_RUN_ABOVE_MA20)
        self.assertIn("MIN_HOLD_DAYS", config.current_parameters())
        self.assertIn("FAILED_FILTER_CONFIRM_DAYS", config.current_parameters())
        self.assertIn("LET_WINNERS_RUN_ABOVE_MA20", config.current_parameters())
        self.assertIn("MAX_TRAILING_STOP_PCT", config.PARAMETER_GRID)
        self.assertIn(
            config.MAX_TRAILING_STOP_PCT,
            config.PARAMETER_GRID["MAX_TRAILING_STOP_PCT"],
        )
        self.assertEqual(config.MAX_TRAILING_STOP_PCT, 0.15)
        self.assertIn("MAX_TRAILING_STOP_PCT", config.current_parameters())

    def test_disabled_atr_stops_collapse_atr_tuning_dimensions(self):
        config = make_default_config()
        config.USE_ATR_STOPS = False
        config.PARAMETER_GRID = {
            "MAX_HOLDINGS": [5],
            "STOP_LOSS_PCT": [0.06, 0.08],
            "TRAILING_STOP_PCT": [0.10, 0.15],
            "USE_ATR_STOPS": [False],
            "STOP_ATR_MULTIPLIER": [2.5, 3.0],
            "TRAILING_ATR_MULTIPLIER": [3.0, 3.5],
            "MAX_STOP_LOSS_PCT": [0.12, 0.15],
            "MAX_TRAILING_STOP_PCT": [0.12, 0.15],
            "STOP_MODE": ["ATR_CAPPED"],
            "COOLDOWN_DAYS": [0],
            "AUTO_FILL_COOLDOWN_SLOTS": [False],
            "MIN_AVG_DOLLAR_VOLUME": [20_000_000],
        }
        config.FACTOR_WEIGHT_GRID = [config.FACTOR_WEIGHT_GRID[0]]

        effective_grid = effective_parameter_grid(config)

        self.assertEqual(effective_grid["USE_ATR_STOPS"], [False])
        self.assertEqual(effective_grid["STOP_ATR_MULTIPLIER"], [2.5])
        self.assertEqual(effective_grid["TRAILING_ATR_MULTIPLIER"], [3.0])
        self.assertEqual(effective_grid["MAX_STOP_LOSS_PCT"], [0.12])
        self.assertEqual(effective_grid["MAX_TRAILING_STOP_PCT"], [0.15])
        self.assertEqual(effective_grid["STOP_MODE"], ["ATR_CAPPED"])
        self.assertEqual(len(list(iter_tuning_candidates(config))), 4)

    def test_atr_capped_stops_collapse_percent_tuning_dimensions(self):
        config = make_default_config()
        config.USE_ATR_STOPS = True
        config.PARAMETER_GRID = {
            "MAX_HOLDINGS": [5],
            "STOP_LOSS_PCT": [0.06, 0.08],
            "TRAILING_STOP_PCT": [0.10, 0.15],
            "USE_ATR_STOPS": [True],
            "STOP_ATR_MULTIPLIER": [2.5],
            "TRAILING_ATR_MULTIPLIER": [3.0],
            "MAX_STOP_LOSS_PCT": [0.12],
            "MAX_TRAILING_STOP_PCT": [0.12, 0.15],
            "STOP_MODE": ["ATR_CAPPED"],
            "COOLDOWN_DAYS": [0],
            "AUTO_FILL_COOLDOWN_SLOTS": [False],
            "MIN_AVG_DOLLAR_VOLUME": [20_000_000],
        }
        config.FACTOR_WEIGHT_GRID = [config.FACTOR_WEIGHT_GRID[0]]

        effective_grid = effective_parameter_grid(config)

        self.assertEqual(effective_grid["STOP_LOSS_PCT"], [0.06])
        self.assertEqual(effective_grid["TRAILING_STOP_PCT"], [0.15])
        self.assertEqual(effective_grid["MAX_TRAILING_STOP_PCT"], [0.12, 0.15])
        self.assertEqual(len(list(iter_tuning_candidates(config))), 2)

    def test_mixed_atr_modes_collapse_percent_stops_only_when_ignored(self):
        config = make_default_config()
        config.USE_ATR_STOPS = True
        config.PARAMETER_GRID = {
            "MAX_HOLDINGS": [5],
            "STOP_LOSS_PCT": [0.06, 0.08],
            "TRAILING_STOP_PCT": [0.10, 0.15],
            "USE_ATR_STOPS": [True],
            "STOP_ATR_MULTIPLIER": [2.5],
            "TRAILING_ATR_MULTIPLIER": [3.0],
            "MAX_STOP_LOSS_PCT": [0.12, 0.15],
            "MAX_TRAILING_STOP_PCT": [0.12, 0.15],
            "STOP_MODE": ["ATR_CAPPED", "WIDER"],
            "COOLDOWN_DAYS": [0],
            "AUTO_FILL_COOLDOWN_SLOTS": [False],
            "MIN_AVG_DOLLAR_VOLUME": [20_000_000],
        }
        config.FACTOR_WEIGHT_GRID = [config.FACTOR_WEIGHT_GRID[0]]

        strategy_params = list(iter_effective_parameter_grid(config))
        atr_capped_params = [
            params for params in strategy_params if params["STOP_MODE"] == "ATR_CAPPED"
        ]
        wider_params = [
            params for params in strategy_params if params["STOP_MODE"] == "WIDER"
        ]

        self.assertEqual(len(atr_capped_params), 4)
        self.assertEqual(len(wider_params), 4)
        self.assertEqual(len(list(iter_tuning_candidates(config))), 8)

    def test_failed_filter_confirmation_delays_exit_until_streak_is_met(self):
        config = make_default_config()
        config.FAILED_FILTER_CONFIRM_DAYS = 2
        dates = pd.bdate_range("2026-01-05", periods=2)
        data = {
            "AAA": pd.DataFrame(
                {
                    "Close": [110.0, 109.0],
                    "MA20": [115.0, 114.0],
                    "RSI14": [40.0, 40.0],
                },
                index=dates,
            )
        }
        position = {
            "entry_price": 100.0,
            "entry_date": dates[0],
            "failed_filter_days": 0,
        }
        empty_scores = pd.DataFrame(columns=["Ticker", "Rank"])

        first_decision = evaluate_rebalance_exit(
            config,
            data,
            empty_scores,
            "AAA",
            position,
            dates[0],
        )
        position["failed_filter_days"] = first_decision["FailedFilterDays"]
        second_decision = evaluate_rebalance_exit(
            config,
            data,
            empty_scores,
            "AAA",
            position,
            dates[1],
        )

        self.assertFalse(first_decision["ShouldSell"])
        self.assertEqual(first_decision["FailedFilterDays"], 1)
        self.assertIn("Confirmation", first_decision["BlockedReason"])
        self.assertTrue(second_decision["ShouldSell"])
        self.assertEqual(second_decision["Reason"], "Failed Filter")
        self.assertEqual(second_decision["FailedFilterDays"], 2)
        self.assertIn("RSI14 < 50", second_decision["FailedCriteria"])
        self.assertIn("Close", second_decision)
        self.assertIn("UnrealizedReturnPct", second_decision)

    def test_rank_dropped_exit_debug_includes_rank_score_and_criteria(self):
        config = make_default_config()
        date = pd.Timestamp("2026-01-05")
        data = {
            "AAA": pd.DataFrame(
                {
                    "Close": [115.0],
                    "MA20": [100.0],
                    "MA50": [95.0],
                    "MA200": [80.0],
                    "RSI14": [60.0],
                    "R20": [0.20],
                    "R60": [0.20],
                    "R120": [0.20],
                    "RVOL5": [2.0],
                    "ATR_Pct": [0.01],
                    "AvgDollarVol20": [100_000_000.0],
                },
                index=[date],
            )
        }
        market_df = pd.DataFrame({"R20": [0.10]}, index=[date])
        scores = pd.DataFrame({"Ticker": ["AAA"], "Rank": [21], "Score": [0.42]})
        position = {"entry_price": 100.0, "entry_date": date}

        decision = evaluate_rebalance_exit(
            config,
            data,
            scores,
            "AAA",
            position,
            date,
            market_df=market_df,
        )

        self.assertTrue(decision["ShouldSell"])
        self.assertEqual(decision["Reason"], "Rank Dropped")
        self.assertEqual(decision["FailedCriteria"], "Rank > SELL_RANK_THRESHOLD")
        self.assertEqual(decision["RankAtExit"], 21)
        self.assertAlmostEqual(decision["ScoreAtExit"], 0.42)
        self.assertAlmostEqual(decision["RS20"], 0.10)
        self.assertAlmostEqual(decision["UnrealizedReturnPct"], 0.15)

    def test_exit_filter_pass_resets_failed_filter_streak(self):
        config = make_default_config()
        date = pd.Timestamp("2026-01-05")
        data = {
            "AAA": pd.DataFrame(
                {"Close": [110.0], "MA20": [100.0], "RSI14": [60.0]},
                index=[date],
            )
        }
        scores = pd.DataFrame({"Ticker": ["AAA"], "Rank": [1]})
        position = {"entry_price": 100.0, "failed_filter_days": 3}

        decision = evaluate_rebalance_exit(
            config,
            data,
            scores,
            "AAA",
            position,
            date,
        )

        self.assertFalse(decision["ShouldSell"])
        self.assertEqual(decision["FailedFilterDays"], 0)

    def test_let_winners_run_blocks_failed_filter_and_rank_dropped_exits(self):
        config = make_default_config()
        config.LET_WINNERS_RUN_ABOVE_MA20 = True
        date = pd.Timestamp("2026-01-05")
        data = {
            "AAA": pd.DataFrame(
                {"Close": [120.0], "MA20": [110.0], "RSI14": [55.0]},
                index=[date],
            )
        }
        position = {"entry_price": 100.0, "failed_filter_days": 0}

        failed_decision = evaluate_rebalance_exit(
            config,
            data,
            pd.DataFrame(columns=["Ticker", "Rank"]),
            "AAA",
            position,
            date,
        )
        rank_decision = evaluate_rebalance_exit(
            config,
            data,
            pd.DataFrame({"Ticker": ["AAA"], "Rank": [21]}),
            "AAA",
            position,
            date,
        )

        self.assertFalse(failed_decision["ShouldSell"])
        self.assertIn("Winner Above MA20", failed_decision["BlockedReason"])
        self.assertFalse(rank_decision["ShouldSell"])
        self.assertIn("Winner Above MA20", rank_decision["BlockedReason"])

    def test_min_hold_blocks_failed_filter_and_rank_dropped_exits(self):
        config = make_default_config()
        config.MIN_HOLD_DAYS = 3
        date = pd.Timestamp("2026-01-05")
        data = {
            "AAA": pd.DataFrame(
                {"Close": [90.0], "MA20": [100.0], "RSI14": [40.0]},
                index=[date],
            )
        }
        position = {"entry_price": 100.0, "entry_index": 10, "failed_filter_days": 0}

        failed_decision = evaluate_rebalance_exit(
            config,
            data,
            pd.DataFrame(columns=["Ticker", "Rank"]),
            "AAA",
            position,
            date,
            date_index=11,
        )
        rank_decision = evaluate_rebalance_exit(
            config,
            data,
            pd.DataFrame({"Ticker": ["AAA"], "Rank": [21]}),
            "AAA",
            position,
            date,
            date_index=11,
        )

        self.assertFalse(failed_decision["ShouldSell"])
        self.assertIn("Min Hold", failed_decision["BlockedReason"])
        self.assertFalse(rank_decision["ShouldSell"])
        self.assertIn("Min Hold", rank_decision["BlockedReason"])

    def test_malformed_live_entry_date_uses_safe_holding_days_fallback(self):
        config = make_default_config()
        config.MIN_HOLD_DAYS = 3

        holding_days = get_position_holding_days(
            config,
            {"entry_date": "YYYY-MM-DD"},
            date=pd.Timestamp("2026-07-21"),
        )

        self.assertEqual(holding_days, 3)

    def test_stop_order_uses_stop_price_or_gap_open(self):
        config = make_default_config()
        config.USE_ATR_STOPS = False
        position = {"entry_price": 100.0, "highest_close": 120.0}
        row = pd.Series({"Open": 90.0, "Low": 89.0})

        reason, sell_price, stop_price = get_triggered_stop_order(
            config,
            position,
            row,
        )

        self.assertEqual(reason, "Trailing Stop")
        self.assertAlmostEqual(stop_price, 102.0)
        self.assertAlmostEqual(sell_price, 90.0 * (1 - config.SLIPPAGE))

    def test_atr_capped_stop_prices_cap_initial_stop_distance(self):
        config = make_default_config()
        config.USE_ATR_STOPS = True
        config.STOP_MODE = "ATR_CAPPED"
        config.STOP_ATR_MULTIPLIER = 3.0
        config.TRAILING_ATR_MULTIPLIER = 2.0
        config.MAX_STOP_LOSS_PCT = 0.10
        config.MAX_TRAILING_STOP_PCT = 0.20
        position = {
            "entry_price": 100.0,
            "entry_atr": 8.0,
            "highest_close": 130.0,
        }
        row = pd.Series({"ATR14": 10.0})

        stop_prices = calculate_stop_prices(
            config,
            position,
            row,
            prior_atr=row["ATR14"],
        )

        self.assertAlmostEqual(stop_prices["Stop Loss"], 90.0)
        self.assertAlmostEqual(stop_prices["Trailing Stop"], 110.0)

    def test_atr_only_stop_prices_do_not_claim_to_use_percentage_caps(self):
        config = make_default_config()
        config.USE_ATR_STOPS = True
        config.STOP_MODE = "ATR_ONLY"
        config.STOP_ATR_MULTIPLIER = 3.0
        config.TRAILING_ATR_MULTIPLIER = 3.0
        position = {
            "entry_price": 100.0,
            "entry_atr": 8.0,
            "highest_close": 120.0,
        }
        row = pd.Series({"ATR14": 10.0})

        first = calculate_stop_prices(
            config,
            position,
            row,
            prior_atr=row["ATR14"],
        )
        config.MAX_STOP_LOSS_PCT = 0.01
        config.MAX_TRAILING_STOP_PCT = 0.01
        second = calculate_stop_prices(
            config,
            position,
            row,
            prior_atr=row["ATR14"],
        )

        self.assertEqual(first, second)
        self.assertEqual(first["Stop Loss"], 76.0)
        self.assertEqual(first["Trailing Stop"], 90.0)

    def test_atr_capped_stop_prices_cap_trailing_stop_distance(self):
        config = make_default_config()
        config.USE_ATR_STOPS = True
        config.STOP_MODE = "ATR_CAPPED"
        config.TRAILING_ATR_MULTIPLIER = 4.0
        config.MAX_TRAILING_STOP_PCT = 0.12
        position = {
            "entry_price": 100.0,
            "entry_atr": 4.0,
            "highest_close": 150.0,
        }
        row = pd.Series({"ATR14": 10.0})

        stop_prices = calculate_stop_prices(
            config,
            position,
            row,
            prior_atr=row["ATR14"],
        )

        self.assertAlmostEqual(stop_prices["Trailing Stop"], 132.0)

    def test_wider_and_tighter_stop_modes_for_long_positions(self):
        config = make_default_config()
        config.USE_ATR_STOPS = True
        config.STOP_ATR_MULTIPLIER = 3.0
        config.TRAILING_ATR_MULTIPLIER = 3.0
        config.STOP_LOSS_PCT = 0.08
        config.TRAILING_STOP_PCT = 0.10
        position = {
            "entry_price": 100.0,
            "entry_atr": 5.0,
            "highest_close": 120.0,
        }
        row = pd.Series({"ATR14": 4.0})

        config.STOP_MODE = "WIDER"
        wider_prices = calculate_stop_prices(
            config,
            position,
            row,
            prior_atr=row["ATR14"],
        )
        self.assertAlmostEqual(wider_prices["Stop Loss"], 85.0)
        self.assertAlmostEqual(wider_prices["Trailing Stop"], 108.0)

        config.STOP_MODE = "TIGHTER"
        tighter_prices = calculate_stop_prices(
            config,
            position,
            row,
            prior_atr=row["ATR14"],
        )
        self.assertAlmostEqual(tighter_prices["Stop Loss"], 92.0)
        self.assertAlmostEqual(tighter_prices["Trailing Stop"], 108.0)

    def test_cooldown_blocks_rebuy_after_stop_sell(self):
        config = make_default_config()
        config.UNIVERSE = "CUSTOM"
        config.MARKET_TICKER = "QQQ"
        config.TICKERS = ["AAA"]
        config.MAX_HOLDINGS = 1
        config.MAX_POSITION_WEIGHT = 1.0
        config.ALLOW_FRACTIONAL_SHARES = True
        config.SLIPPAGE = 0.0
        config.STOP_LOSS_PCT = 0.50
        config.TRAILING_STOP_PCT = 0.10
        config.COOLDOWN_DAYS = 1
        config.MIN_PRICE = 1
        config.MIN_AVG_DOLLAR_VOLUME = 1

        dates = pd.bdate_range("2023-01-02", periods=6)

        market_df = pd.DataFrame(
            {
                "Open": 100.0,
                "High": 101.0,
                "Low": 99.0,
                "Close": 100.0,
                "MA20": 95.0,
                "MA50": 90.0,
                "MA200": 80.0,
                "R20": 0.0,
                "R60": 0.0,
            },
            index=dates,
        )
        stock_df = pd.DataFrame(
            {
                "Open": 100.0,
                "High": 101.0,
                "Low": [99.0, 99.0, 80.0, 99.0, 99.0, 99.0],
                "Close": 100.0,
                "MA20": 95.0,
                "MA50": 90.0,
                "MA200": 80.0,
                "R20": 0.20,
                "R60": 0.20,
                "R120": 0.20,
                "RVOL5": 2.0,
                "ATR14": 1.0,
                "ATR_Pct": 0.01,
                "RSI14": 60.0,
                "AvgDollarVol20": 100_000_000.0,
            },
            index=dates,
        )

        _, trades = backtest(
            config,
            {config.MARKET_TICKER: market_df, "AAA": stock_df},
            ["AAA"],
            dates[0],
            dates[-1] + pd.Timedelta(days=1),
        )

        buy_dates = trades.loc[trades["Action"] == "BUY", "Date"].tolist()
        self.assertEqual(buy_dates, [dates[2], dates[4]])

    def test_backtest_failed_filter_confirmation_delays_sell_execution(self):
        config = make_default_config()
        config.UNIVERSE = "CUSTOM"
        config.MARKET_TICKER = "QQQ"
        config.TICKERS = ["AAA"]
        config.MAX_HOLDINGS = 1
        config.MAX_POSITION_WEIGHT = 1.0
        config.ALLOW_FRACTIONAL_SHARES = True
        config.SLIPPAGE = 0.0
        config.USE_ATR_STOPS = False
        config.STOP_LOSS_PCT = 0.90
        config.TRAILING_STOP_PCT = 0.90
        config.FAILED_FILTER_CONFIRM_DAYS = 2
        config.MIN_PRICE = 1
        config.MIN_AVG_DOLLAR_VOLUME = 1

        dates = pd.bdate_range("2026-01-05", periods=5)
        market_df = pd.DataFrame(
            {
                "Open": 100.0,
                "High": 101.0,
                "Low": 99.0,
                "Close": 100.0,
                "MA20": 95.0,
                "MA50": 90.0,
                "MA200": 80.0,
                "R20": 0.0,
                "R60": 0.0,
            },
            index=dates,
        )
        stock_df = pd.DataFrame(
            {
                "Open": 100.0,
                "High": 101.0,
                "Low": 99.0,
                "Close": 100.0,
                "MA20": 95.0,
                "MA50": 90.0,
                "MA200": 80.0,
                "R20": 0.20,
                "R60": 0.20,
                "R120": 0.20,
                "RVOL5": 2.0,
                "ATR14": 1.0,
                "ATR_Pct": 0.01,
                "RSI14": [60.0, 60.0, 40.0, 40.0, 40.0],
                "AvgDollarVol20": 100_000_000.0,
            },
            index=dates,
        )

        _, trades = backtest(
            config,
            {config.MARKET_TICKER: market_df, "AAA": stock_df},
            ["AAA"],
            dates[0],
            dates[-1] + pd.Timedelta(days=1),
        )

        sell_trades = trades[trades["Action"] == "SELL"]
        self.assertEqual(sell_trades.iloc[0]["Date"], dates[4])
        self.assertEqual(sell_trades.iloc[0]["Reason"], "Failed Filter")
        self.assertEqual(sell_trades.iloc[0]["FailedFilterDays"], 2)
        self.assertIn("RSI14 < 50", sell_trades.iloc[0]["FailedCriteria"])
        self.assertIn("RankAtExit", sell_trades.columns)
        self.assertIn("ScoreAtExit", sell_trades.columns)
        self.assertIn("Close", sell_trades.columns)
        self.assertIn("UnrealizedReturnPct", sell_trades.columns)

    def test_live_rebalance_sell_orders_include_exit_debug_columns(self):
        config = make_default_config()
        config.MIN_PRICE = 1
        config.MIN_AVG_DOLLAR_VOLUME = 1
        config.SLIPPAGE = 0.0
        date = pd.Timestamp("2026-01-05")
        market_df = pd.DataFrame(
            {
                "Close": [100.0],
                "MA50": [90.0],
                "MA200": [80.0],
                "R20": [0.0],
                "R60": [0.0],
            },
            index=[date],
        )
        stock_df = pd.DataFrame(
            {
                "Close": [100.0],
                "MA20": [95.0],
                "MA50": [90.0],
                "MA200": [80.0],
                "R20": [0.20],
                "R60": [0.20],
                "R120": [0.20],
                "RVOL5": [2.0],
                "ATR14": [1.0],
                "ATR_Pct": [0.01],
                "RSI14": [40.0],
                "AvgDollarVol20": [100_000_000.0],
            },
            index=[date],
        )

        with TemporaryDirectory() as tmpdir:
            live_config = LiveConfig(
                LIVE_RANKINGS_FILE=Path(tmpdir) / "live_rankings.csv",
            )
            orders, _, _ = generate_rebalance_orders(
                config,
                live_config,
                {config.MARKET_TICKER: market_df, "AAA": stock_df},
                ["AAA"],
                {
                    "AAA": {
                        "shares": 1.0,
                        "entry_price": 90.0,
                        "entry_date": date,
                        "highest_close": 100.0,
                        "failed_filter_days": 0,
                    }
                },
                cash=0.0,
                signal_date=date,
            )

        sell_order = orders[0]
        self.assertEqual(sell_order["Reason"], "Failed Filter")
        self.assertIn("RSI14 < 50", sell_order["FailedCriteria"])
        self.assertIn("RankAtExit", sell_order)
        self.assertIn("ScoreAtExit", sell_order)
        self.assertEqual(sell_order["Close"], 100.0)
        self.assertAlmostEqual(sell_order["UnrealizedReturnPct"], 100.0 / 90.0 - 1)

    def test_live_cooldown_reads_trade_ledger_type_column(self):
        config = make_default_config()
        config.COOLDOWN_DAYS = 5

        with TemporaryDirectory() as tmpdir:
            live_dir = Path(tmpdir)
            live_config = LiveConfig(
                TRADE_LEDGER_FILE=live_dir / "trade_ledger.csv",
            )
            pd.DataFrame(
                [
                    {"Date": "2026-06-03", "Type": "BUY", "Ticker": "MRVL"},
                    {"Date": "2026-06-04", "Type": "SELL", "Ticker": "MRVL"},
                    {"Date": "2026-06-03", "Type": "BUY", "Ticker": "MU"},
                    {"Date": "2026-06-04", "Type": "SELL", "Ticker": "MU"},
                    {"Date": "2026-06-03", "Type": "BUY", "Ticker": "ARM"},
                ]
            ).to_csv(live_config.TRADE_LEDGER_FILE, index=False)

            latest_sell_dates = load_latest_sell_dates(live_config)
            market_df = pd.DataFrame(index=pd.bdate_range("2026-06-03", periods=8))
            cooldown_tickers = get_live_cooldown_tickers(
                config,
                market_df,
                latest_sell_dates,
                pd.Timestamp("2026-06-04"),
            )

        self.assertEqual(cooldown_tickers, {"MRVL", "MU"})

    def test_live_exit_state_persists_failed_filter_debug_columns(self):
        with TemporaryDirectory() as tmpdir:
            live_dir = Path(tmpdir)
            live_config = LiveConfig(
                HOLDINGS_FILE=live_dir / "current_holdings.csv",
            )
            pd.DataFrame(
                [
                    {
                        "Ticker": "AAA",
                        "Shares": 1.0,
                        "EntryPrice": 100.0,
                        "EntryATR": 5.0,
                        "EntryDate": "2026-01-02",
                        "HighestClose": 110.0,
                        "LastPrice": 109.0,
                        "LastUpdated": "2026-01-02",
                        "FailedFilterDays": 0,
                        "LastExitRawReason": "",
                        "LastExitBlockedReason": "",
                        "LastExitChecked": "",
                    }
                ]
            ).to_csv(live_config.HOLDINGS_FILE, index=False)

            save_live_exit_state(
                live_config,
                {
                    "AAA": {
                        "failed_filter_days": 2,
                        "_last_exit_raw_reason": "Failed Filter",
                        "_last_exit_blocked_reason": "Winner Above MA20",
                    }
                },
                pd.Timestamp("2026-01-05"),
            )
            holdings = pd.read_csv(live_config.HOLDINGS_FILE)

        self.assertEqual(holdings.iloc[0]["FailedFilterDays"], 2)
        self.assertEqual(holdings.iloc[0]["LastExitRawReason"], "Failed Filter")
        self.assertEqual(
            holdings.iloc[0]["LastExitBlockedReason"],
            "Winner Above MA20",
        )
        self.assertEqual(holdings.iloc[0]["LastExitChecked"], "2026-01-05")

    def test_live_trailing_stop_persists_and_never_moves_backward(self):
        config = make_default_config()
        config.USE_ATR_STOPS = True
        config.STOP_MODE = "ATR_ONLY"
        config.STOP_ATR_MULTIPLIER = 10.0
        config.TRAILING_ATR_MULTIPLIER = 1.0
        config.SLIPPAGE = 0.0

        with TemporaryDirectory() as tmpdir:
            live_config = LiveConfig(
                HOLDINGS_FILE=Path(tmpdir) / "current_holdings.csv",
            )
            # Legacy files have no TrailingStopPrice column. Loading and the
            # first state save migrate them without discarding the position.
            pd.DataFrame(
                [
                    {
                        "Ticker": "AAA",
                        "Shares": 1.0,
                        "EntryPrice": 100.0,
                        "EntryATR": 5.0,
                        "EntryDate": "2026-01-02",
                        "HighestClose": 120.0,
                        "FailedFilterDays": 0,
                    }
                ]
            ).to_csv(live_config.HOLDINGS_FILE, index=False)

            def run_stop_update(date, close, atr):
                holdings = load_current_holdings(live_config)
                positions = holdings_to_positions(holdings)
                stock = pd.DataFrame(
                    {"Close": [close], "ATR14": [atr]},
                    index=[date],
                )
                generate_stop_orders(
                    config,
                    {"AAA": stock},
                    positions,
                    date,
                )
                save_live_position_state(live_config, positions)
                return positions["AAA"]

            first = run_stop_update(pd.Timestamp("2026-01-05"), 120.0, 5.0)
            self.assertEqual(first[TRAILING_STOP_STATE_KEY], 115.0)

            # Higher volatility makes the raw candidate 130 - 20 = 110,
            # but the persisted stop must remain at 115.
            second = run_stop_update(pd.Timestamp("2026-01-06"), 130.0, 20.0)
            self.assertEqual(second[TRAILING_STOP_STATE_KEY], 115.0)

            third = run_stop_update(pd.Timestamp("2026-01-07"), 135.0, 10.0)
            self.assertEqual(third[TRAILING_STOP_STATE_KEY], 125.0)

            saved = pd.read_csv(live_config.HOLDINGS_FILE)

        self.assertEqual(saved.iloc[0][TRAILING_STOP_COLUMN], 125.0)
        self.assertEqual(saved.iloc[0]["HighestClose"], 135.0)

    def test_live_holdings_reject_malformed_saved_trailing_stop(self):
        with TemporaryDirectory() as tmpdir:
            live_config = LiveConfig(
                HOLDINGS_FILE=Path(tmpdir) / "current_holdings.csv",
            )
            pd.DataFrame(
                [
                    {
                        "Ticker": "AAA",
                        "Shares": 1.0,
                        "EntryPrice": 100.0,
                        "HighestClose": 110.0,
                        TRAILING_STOP_COLUMN: "not-a-price",
                    }
                ]
            ).to_csv(live_config.HOLDINGS_FILE, index=False)

            with self.assertRaisesRegex(ValueError, "TrailingStopPrice.*AAA"):
                load_current_holdings(live_config)

    def test_loaded_atr_only_parameters_label_caps_inactive(self):
        config = make_default_config()
        with TemporaryDirectory() as tmpdir:
            live_config = LiveConfig(
                SELECTED_PARAMETERS_FILE=Path(tmpdir) / "selected.csv",
            )
            pd.DataFrame(
                [
                    {
                        "STOP_MODE": "ATR_ONLY",
                        "MAX_STOP_LOSS_PCT": 0.12,
                        "MAX_TRAILING_STOP_PCT": 0.15,
                    }
                ]
            ).to_csv(live_config.SELECTED_PARAMETERS_FILE, index=False)
            output = StringIO()
            with redirect_stdout(output):
                load_live_selected_parameters(config, live_config)

        rendered = output.getvalue()
        self.assertIn("MAX_STOP_LOSS_PCT: 0.12 (inactive for ATR_ONLY", rendered)
        self.assertIn(
            "MAX_TRAILING_STOP_PCT: 0.15 (inactive for ATR_ONLY",
            rendered,
        )

    def test_live_holdings_loader_coerces_invalid_entry_date(self):
        with TemporaryDirectory() as tmpdir:
            live_config = LiveConfig(
                HOLDINGS_FILE=Path(tmpdir) / "current_holdings.csv",
            )
            pd.DataFrame(
                [
                    {
                        "Ticker": "CRWD",
                        "Shares": 3.8,
                        "EntryPrice": 203.5638,
                        "EntryDate": "YYYY-MM-DD",
                        "HighestClose": 203.9,
                    }
                ]
            ).to_csv(live_config.HOLDINGS_FILE, index=False)

            holdings = load_current_holdings(live_config)
            positions = holdings_to_positions(holdings)

        self.assertTrue(pd.isna(positions["CRWD"]["entry_date"]))

    def test_indicators_return_expected_length(self):
        df = make_price_data(end="2023-03-31")

        self.assertEqual(len(compute_rsi(df["Close"])), len(df))
        self.assertEqual(len(compute_atr(df)), len(df))

    def test_fold_final_test_diagnostic_returns_one_row_per_fold(self):
        config = make_default_config()
        config.UNIVERSE = "CUSTOM"
        config.TICKERS = ["AAA"]
        config.MIN_AVG_DOLLAR_VOLUME = 1
        config.RUN_TUNING_IN_PARALLEL = False

        data = {
            config.MARKET_TICKER: make_price_data(multiplier=1.0),
            "AAA": make_price_data(multiplier=1.1),
        }
        data = add_indicators(data)

        walk_forward_results = pd.DataFrame(
            [
                {
                    "Fold": 1,
                    "Train Start": pd.Timestamp("2021-05-01"),
                    "Train End": pd.Timestamp("2023-05-01"),
                    "Validation Start": pd.Timestamp("2023-05-01"),
                    "Validation End": pd.Timestamp("2023-11-01"),
                    **config.current_parameters(),
                }
            ]
        )

        result = test_fold_parameters_on_final_period(
            config,
            data,
            ["AAA"],
            walk_forward_results,
        )

        self.assertEqual(len(result), 1)
        self.assertIn("Final Test CAGR", result.columns)
        self.assertIn("Final Test Benchmark CAGR", result.columns)
        self.assertIn("Final Test Excess CAGR", result.columns)

    def test_trade_journal_updates_cash_holdings_and_realized_pnl(self):
        with TemporaryDirectory() as tmpdir:
            live_dir = Path(tmpdir)
            live_config = LiveConfig(
                HOLDINGS_FILE=live_dir / "current_holdings.csv",
                ACCOUNT_STATE_FILE=live_dir / "account_state.csv",
                TRADE_LEDGER_FILE=live_dir / "trade_ledger.csv",
                ACCOUNT_SUMMARY_FILE=live_dir / "account_summary.csv",
            )

            record_cash(live_config, "DEPOSIT", 1_000, date="2026-01-02")
            record_trade(
                live_config,
                "BUY",
                "AAPL",
                4,
                100,
                date="2026-01-03",
                entry_atr=2.5,
            )
            record_trade(live_config, "SELL", "AAPL", 1, 125, date="2026-01-04")

            state = load_account_state(live_config)
            holdings = load_holdings(live_config)

            self.assertAlmostEqual(state["Cash"], 725.0)
            self.assertAlmostEqual(state["RealizedPnL"], 25.0)
            self.assertEqual(len(holdings), 1)
            self.assertAlmostEqual(holdings.iloc[0]["Shares"], 3.0)
            self.assertAlmostEqual(holdings.iloc[0]["EntryATR"], 2.5)

    def test_trade_journal_preserves_stop_on_add_and_partial_sell(self):
        with TemporaryDirectory() as tmpdir:
            live_dir = Path(tmpdir)
            live_config = LiveConfig(
                HOLDINGS_FILE=live_dir / "current_holdings.csv",
                ACCOUNT_STATE_FILE=live_dir / "account_state.csv",
                TRADE_LEDGER_FILE=live_dir / "trade_ledger.csv",
                ACCOUNT_SUMMARY_FILE=live_dir / "account_summary.csv",
            )
            record_cash(live_config, "DEPOSIT", 2_000, date="2026-01-02")
            record_trade(
                live_config,
                "BUY",
                "AAA",
                4,
                100,
                date="2026-01-03",
                entry_atr=5.0,
            )
            holdings = load_holdings(live_config)
            holdings.loc[0, TRAILING_STOP_COLUMN] = 95.0
            save_holdings(live_config, holdings)

            record_trade(
                live_config,
                "BUY",
                "AAA",
                1,
                105,
                date="2026-01-04",
                entry_atr=5.0,
            )
            record_trade(
                live_config,
                "SELL",
                "AAA",
                2,
                110,
                date="2026-01-05",
            )
            holdings = load_holdings(live_config)

        self.assertEqual(holdings.iloc[0][TRAILING_STOP_COLUMN], 95.0)
        self.assertEqual(holdings.iloc[0]["Shares"], 3.0)

    def test_trade_journal_rejects_placeholder_date(self):
        with TemporaryDirectory() as tmpdir:
            live_dir = Path(tmpdir)
            live_config = LiveConfig(
                HOLDINGS_FILE=live_dir / "current_holdings.csv",
                ACCOUNT_STATE_FILE=live_dir / "account_state.csv",
                TRADE_LEDGER_FILE=live_dir / "trade_ledger.csv",
                ACCOUNT_SUMMARY_FILE=live_dir / "account_summary.csv",
            )

            with self.assertRaisesRegex(ValueError, "YYYY-MM-DD"):
                record_cash(
                    live_config,
                    "DEPOSIT",
                    1_000,
                    date="YYYY-MM-DD",
                )
            self.assertFalse(live_config.ACCOUNT_STATE_FILE.exists())

    def test_trade_journal_can_add_to_holding_with_blank_exit_reason_columns(self):
        with TemporaryDirectory() as tmpdir:
            live_dir = Path(tmpdir)
            live_config = LiveConfig(
                HOLDINGS_FILE=live_dir / "current_holdings.csv",
                ACCOUNT_STATE_FILE=live_dir / "account_state.csv",
                TRADE_LEDGER_FILE=live_dir / "trade_ledger.csv",
                ACCOUNT_SUMMARY_FILE=live_dir / "account_summary.csv",
            )
            pd.DataFrame(
                [
                    {
                        "Ticker": "WDC",
                        "Shares": 3.0,
                        "EntryPrice": 647.37,
                        "EntryATR": 56.378564,
                        "EntryDate": "2026-06-29",
                        "HighestClose": 647.37,
                        "LastPrice": 647.37,
                        "LastUpdated": "2026-06-29",
                        "FailedFilterDays": 0,
                        "LastExitRawReason": "",
                        "LastExitBlockedReason": "",
                        "LastExitChecked": "",
                    }
                ]
            ).to_csv(live_config.HOLDINGS_FILE, index=False)

            record_trade(
                live_config,
                "BUY",
                "WDC",
                1,
                650,
                date="2026-06-30",
                entry_atr=57,
            )
            holdings = load_holdings(live_config)

        self.assertEqual(len(holdings), 1)
        self.assertAlmostEqual(holdings.iloc[0]["Shares"], 4.0)
        self.assertAlmostEqual(
            holdings.iloc[0]["EntryATR"],
            (3 * 56.378564 + 57) / 4,
        )

    def test_entry_atr_is_inferred_from_live_rankings(self):
        with TemporaryDirectory() as tmpdir:
            live_dir = Path(tmpdir)
            live_config = LiveConfig(
                LIVE_RANKINGS_FILE=live_dir / "live_rankings.csv",
                LIVE_ORDERS_FILE=live_dir / "live_orders.csv",
            )
            pd.DataFrame(
                [
                    {"Ticker": "AMD", "ATR14": 32.114565},
                    {"Ticker": "MRVL", "ATR14": 26.58888},
                ]
            ).to_csv(live_config.LIVE_RANKINGS_FILE, index=False)

            entry_atr, source = infer_entry_atr(live_config, "amd")

            self.assertAlmostEqual(entry_atr, 32.114565)
            self.assertIn("live_rankings.csv ATR14", source)

    def test_explicit_entry_atr_overrides_inferred_value(self):
        with TemporaryDirectory() as tmpdir:
            live_dir = Path(tmpdir)
            live_config = LiveConfig(
                LIVE_RANKINGS_FILE=live_dir / "live_rankings.csv",
                LIVE_ORDERS_FILE=live_dir / "live_orders.csv",
            )
            pd.DataFrame([{"Ticker": "AMD", "ATR14": 32.114565}]).to_csv(
                live_config.LIVE_RANKINGS_FILE,
                index=False,
            )

            entry_atr, source = infer_entry_atr(
                live_config,
                "AMD",
                explicit_entry_atr=40,
            )

            self.assertEqual(entry_atr, 40.0)
            self.assertEqual(source, "command line")

    def test_stop_summary_uses_current_atr_for_trailing_stop(self):
        with TemporaryDirectory() as tmpdir:
            live_dir = Path(tmpdir)
            live_config = LiveConfig(
                LIVE_RANKINGS_FILE=live_dir / "live_rankings.csv",
            )
            pd.DataFrame([{"Ticker": "AAA", "ATR14": 8.0}]).to_csv(
                live_config.LIVE_RANKINGS_FILE,
                index=False,
            )
            holdings_summary = pd.DataFrame(
                [
                    {
                        "Ticker": "AAA",
                        "Shares": 1.0,
                        "EntryPrice": 100.0,
                        "EntryATR": 5.0,
                        "HighestClose": 120.0,
                        TRAILING_STOP_COLUMN: 115.0,
                        "LastPrice": 110.0,
                    }
                ]
            )

            stop_orders = build_stop_order_summary(holdings_summary, live_config)

            self.assertAlmostEqual(stop_orders.iloc[0]["CurrentATR"], 8.0)
            self.assertAlmostEqual(
                stop_orders.iloc[0]["TrailingStopPrice"],
                max(
                    115.0,
                    120.0 - CONFIG.TRAILING_ATR_MULTIPLIER * 8.0,
                    120.0 * (1 - CONFIG.MAX_TRAILING_STOP_PCT),
                ),
            )

if __name__ == "__main__":
    unittest.main()
