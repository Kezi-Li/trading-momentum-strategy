"""
User-editable strategy settings.

Both runnable scripts import this same CONFIG object:
    python backtest_momentum_strategy.py
    python live_trading_signals.py

For the full list of defaults, see momentum_strategy/config.py.
"""

from momentum_strategy.config import make_default_config


CONFIG = make_default_config()

# ============================================================
# Dates and tuning
# ============================================================
CONFIG.DATA_START_DATE = "2019-06-01"
CONFIG.END_DATE = "2026-07-18"
CONFIG.TUNING_START_DATE = "2020-05-01"
CONFIG.TUNING_END_DATE = "2025-11-01"
CONFIG.FINAL_TEST_START_DATE = "2025-11-02"
CONFIG.FINAL_TEST_END_DATE = CONFIG.END_DATE

CONFIG.WALK_FORWARD_TRAIN_YEARS = 2
CONFIG.WALK_FORWARD_VALIDATION_MONTHS = 6
CONFIG.WALK_FORWARD_STEP_MONTHS = 6
CONFIG.RUN_TUNING_IN_PARALLEL = True
CONFIG.TUNING_WORKERS = 12

CONFIG.RUN_PARAMETER_TUNING = True
CONFIG.USE_SAVED_TUNED_PARAMETERS = False
CONFIG.OUTPUT_DIR = "outputs"
CONFIG.SELECTED_PARAMETERS_FILE = "outputs/selected_parameters.csv"
CONFIG.LIVE_TUNING_START_DATE = None

CONFIG.LIVE_TUNING_END_DATE = CONFIG.END_DATE
CONFIG.LIVE_TUNING_TRAIN_YEARS = 2
CONFIG.LIVE_TUNING_RESULTS_FILE = "outputs/live_tuning_results.csv"
CONFIG.LIVE_TUNING_TRADES_FILE = "outputs/live_tuning_strategy_trades.csv"
CONFIG.LIVE_TUNING_RETURNS_PLOT_FILE = "outputs/live_tuning_returns_vs_benchmark.png"
CONFIG.TUNING_RESULTS_FILE = "outputs/tuning_results.csv"
CONFIG.WALK_FORWARD_RESULTS_FILE = "outputs/walk_forward_results.csv"
CONFIG.FOLD_PARAMETER_FINAL_TEST_FILE = "outputs/fold_parameter_final_test_results.csv"
CONFIG.STRATEGY_EQUITY_CURVE_FILE = "outputs/strategy_equity_curve.csv"
CONFIG.STRATEGY_TRADES_FILE = "outputs/strategy_trades.csv"
CONFIG.STRATEGY_VS_BENCHMARK_PLOT_FILE = "outputs/strategy_vs_benchmark.png"
CONFIG.STRATEGY_DRAWDOWN_PLOT_FILE = "outputs/strategy_drawdown.png"

# ============================================================
# Universe and schedule
# ============================================================
CONFIG.UNIVERSE = "NASDAQ100"
# None uses the bundled, versioned point-in-time Nasdaq-100 history. Set this
# to an audited replacement JSON file when using institutional index data.
CONFIG.UNIVERSE_HISTORY_FILE = None
# Optional directory of adjusted TICKER.csv files with
# Date,Open,High,Low,Close,Volume columns. This is required for historical
# constituents that Yahoo no longer serves.
CONFIG.HISTORICAL_PRICE_DATA_DIR = "historical_prices"
# Defaults include verified Yahoo predecessor histories such as FB -> META.
# Add only true ticker/security continuities, never acquirer price series.
CONFIG.REQUIRE_COMPLETE_POINT_IN_TIME_DATA = True
CONFIG.MARKET_TICKER = "QQQ"
CONFIG.COMPARISON_BENCHMARK_TICKERS = ["SPY"]
CONFIG.REBALANCE_FREQUENCY = "DAILY"
CONFIG.REBALANCE_WEEKDAY = 4

# ============================================================
# Portfolio and risk
# ============================================================
CONFIG.INITIAL_CAPITAL = 10_000
CONFIG.MAX_HOLDINGS = 5
CONFIG.MAX_POSITION_WEIGHT = 0.20
CONFIG.ALLOW_FRACTIONAL_SHARES = True
CONFIG.SLIPPAGE = 0.001
# Carry/flag temporarily missing or partial held-position quotes for at most
# this many reference sessions, then stop for manual data resolution.
CONFIG.MAX_STALE_PRICE_SESSIONS = 5

CONFIG.STOP_LOSS_PCT = 0.06
CONFIG.TRAILING_STOP_PCT = 0.15

CONFIG.USE_ATR_STOPS = True
CONFIG.PARAMETER_GRID["USE_ATR_STOPS"] = [True]
ATR_STOP_MODE_CHOICE = "Both"  # Use "ATR_CAPPED", "ATR_ONLY", or "BOTH".
CONFIG.set_atr_stop_modes(ATR_STOP_MODE_CHOICE)

CONFIG.STOP_ATR_MULTIPLIER = 2.5
CONFIG.TRAILING_ATR_MULTIPLIER = 3.0
# These maximum percentage distances are enforced only by ATR_CAPPED.
# ATR_ONLY intentionally uses uncapped ATR distances; summaries mark the
# values inactive when that mode is selected.
CONFIG.MAX_STOP_LOSS_PCT = 0.12
CONFIG.MAX_TRAILING_STOP_PCT = 0.15
CONFIG.PARAMETER_GRID["MAX_TRAILING_STOP_PCT"] = [0.12, 0.15]
CONFIG.COOLDOWN_DAYS = 0
CONFIG.AUTO_FILL_COOLDOWN_SLOTS = True
CONFIG.SELL_RANK_THRESHOLD = 20
CONFIG.MIN_HOLD_DAYS = 0
CONFIG.FAILED_FILTER_CONFIRM_DAYS = 1
CONFIG.LET_WINNERS_RUN_ABOVE_MA20 = False

CONFIG.MIN_PRICE = 10
CONFIG.MIN_AVG_DOLLAR_VOLUME = 20_000_000

CONFIG.FULL_EXPOSURE = 1.00
CONFIG.HALF_EXPOSURE = 0.50
CONFIG.LOW_EXPOSURE = 0.00

# ============================================================
# Current factor weights
# ============================================================
CONFIG.MOMENTUM_WEIGHT = 0.35
CONFIG.TREND_WEIGHT = 0.25
CONFIG.VOLUME_WEIGHT = 0.20
CONFIG.VOLATILITY_WEIGHT = 0.10
CONFIG.RS_WEIGHT = 0.10
