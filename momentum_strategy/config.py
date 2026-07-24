from copy import deepcopy
from dataclasses import dataclass, field


DEFAULT_TICKERS = [
    "AAPL", "MSFT", "NVDA", "AMZN", "META",
    "GOOGL", "TSLA", "AMD", "AVGO", "NFLX",
    "COST", "CRM", "QCOM", "ADBE", "INTC",
    "MU", "ORCL", "NOW", "SHOP", "PANW",
    "AMAT", "LRCX", "TXN", "ASML", "TSM",
]

# Yahoo keeps the predecessor's adjusted history under these successor
# symbols. These are ticker/security continuities, not mappings from an
# acquired company to the acquirer's unrelated price series.
DEFAULT_DATA_TICKER_ALIASES = {
    "FB": "META",
    "CTRP": "TCOM",
    "NLOK": "GEN",
    "WLTW": "WTW",
    "MYL": "VTRS",
}

DEFAULT_PARAMETER_GRID = {
    "MAX_HOLDINGS": [5],
    "STOP_LOSS_PCT": [0.06],
    "TRAILING_STOP_PCT": [0.08],
    "USE_ATR_STOPS": [True],
    "STOP_ATR_MULTIPLIER": [2.0, 2.5, 3.0],
    "TRAILING_ATR_MULTIPLIER": [2, 2.5, 3.0, 3.5, 4.0],
    "MAX_STOP_LOSS_PCT": [0.06, 0.08, 0.10, 0.12],
    "MAX_TRAILING_STOP_PCT": [0.08, 0.1, 0.12, 0.15, 0.18, 0.2],
    "STOP_MODE": ["ATR_CAPPED"],
    "COOLDOWN_DAYS": [0, 1, 2, 3],
    "AUTO_FILL_COOLDOWN_SLOTS": [True, False],
    "MIN_HOLD_DAYS": [0, 1, 2, 3],
    "FAILED_FILTER_CONFIRM_DAYS": [1, 2],
    "LET_WINNERS_RUN_ABOVE_MA20": [False, True],
    "MIN_AVG_DOLLAR_VOLUME": [50_000_000],
}

DEFAULT_FACTOR_WEIGHT_GRID = [
    {
        "MOMENTUM_WEIGHT": 0.35,
        "TREND_WEIGHT": 0.25,
        "VOLUME_WEIGHT": 0.20,
        "VOLATILITY_WEIGHT": 0.10,
        "RS_WEIGHT": 0.10,
    },
    {
        "MOMENTUM_WEIGHT": 0.45,
        "TREND_WEIGHT": 0.25,
        "VOLUME_WEIGHT": 0.15,
        "VOLATILITY_WEIGHT": 0.05,
        "RS_WEIGHT": 0.10,
    },
    # {
    #     "MOMENTUM_WEIGHT": 0.25,
    #     "TREND_WEIGHT": 0.40,
    #     "VOLUME_WEIGHT": 0.15,
    #     "VOLATILITY_WEIGHT": 0.10,
    #     "RS_WEIGHT": 0.10,
    # },
    {
         "MOMENTUM_WEIGHT": 0.30,
         "TREND_WEIGHT": 0.20,
         "VOLUME_WEIGHT": 0.30,
         "VOLATILITY_WEIGHT": 0.10,
         "RS_WEIGHT": 0.10,
    },
     {
         "MOMENTUM_WEIGHT": 0.30,
         "TREND_WEIGHT": 0.20,
         "VOLUME_WEIGHT": 0.15,
         "VOLATILITY_WEIGHT": 0.10,
         "RS_WEIGHT": 0.25,
    },
    # {
    #     "MOMENTUM_WEIGHT": 0.25,
    #     "TREND_WEIGHT": 0.25,
    #     "VOLUME_WEIGHT": 0.15,
    #     "VOLATILITY_WEIGHT": 0.25,
    #     "RS_WEIGHT": 0.10,
    # },
]

VALID_STOP_MODES = {"ATR_ONLY", "ATR_CAPPED", "WIDER", "TIGHTER"}
ATR_CAP_PARAMETER_NAMES = {
    "MAX_STOP_LOSS_PCT",
    "MAX_TRAILING_STOP_PCT",
}

ATR_STOP_MODE_CHOICES = {
    "ATR_CAPPED": ["ATR_CAPPED"],
    "ATR_ONLY": ["ATR_ONLY"],
    "BOTH": ["ATR_CAPPED", "ATR_ONLY"],
    "ATR_CAPPED_AND_ATR_ONLY": ["ATR_CAPPED", "ATR_ONLY"],
}

PARAMETER_NAMES = [
    "MAX_HOLDINGS",
    "STOP_LOSS_PCT",
    "TRAILING_STOP_PCT",
    "USE_ATR_STOPS",
    "STOP_ATR_MULTIPLIER",
    "TRAILING_ATR_MULTIPLIER",
    "MAX_STOP_LOSS_PCT",
    "MAX_TRAILING_STOP_PCT",
    "STOP_MODE",
    "COOLDOWN_DAYS",
    "AUTO_FILL_COOLDOWN_SLOTS",
    "SELL_RANK_THRESHOLD",
    "MIN_HOLD_DAYS",
    "FAILED_FILTER_CONFIRM_DAYS",
    "LET_WINNERS_RUN_ABOVE_MA20",
    "MIN_AVG_DOLLAR_VOLUME",
    "MOMENTUM_WEIGHT",
    "TREND_WEIGHT",
    "VOLUME_WEIGHT",
    "VOLATILITY_WEIGHT",
    "RS_WEIGHT",
]


def normalize_stop_mode(value):
    mode = str(value).strip().upper()

    if mode not in VALID_STOP_MODES:
        valid_modes = ", ".join(sorted(VALID_STOP_MODES))
        raise ValueError(f"Unknown STOP_MODE={value}. Use one of: {valid_modes}.")

    return mode


def normalize_atr_stop_mode_choice(choice):
    if isinstance(choice, str):
        normalized_choice = choice.strip().upper()
        if normalized_choice not in ATR_STOP_MODE_CHOICES:
            valid_choices = ", ".join(sorted(ATR_STOP_MODE_CHOICES))
            raise ValueError(
                f"Unknown ATR stop mode choice={choice}. "
                f"Use one of: {valid_choices}."
            )

        return ATR_STOP_MODE_CHOICES[normalized_choice].copy()

    modes = [normalize_stop_mode(value) for value in choice]
    allowed_modes = set(ATR_STOP_MODE_CHOICES["BOTH"])
    invalid_modes = [mode for mode in modes if mode not in allowed_modes]

    if invalid_modes:
        valid_modes = ", ".join(sorted(allowed_modes))
        raise ValueError(
            f"ATR stop mode choices can only include {valid_modes}. "
            f"Got: {invalid_modes}."
        )

    if not modes:
        raise ValueError("ATR stop mode choice cannot be empty.")

    return list(dict.fromkeys(modes))


def atr_percentage_caps_are_active(config):
    """Return whether the maximum percentage distances constrain ATR stops."""
    return bool(config.USE_ATR_STOPS) and config.STOP_MODE.upper() == "ATR_CAPPED"


def format_parameter_for_display(config, name, value=None):
    """Format a parameter without implying that an inactive value is enforced."""
    if value is None:
        value = getattr(config, name)

    rendered = str(value)
    if name not in ATR_CAP_PARAMETER_NAMES:
        return rendered

    if not config.USE_ATR_STOPS:
        return f"{rendered} (inactive: ATR stops are disabled)"

    if config.STOP_MODE.upper() != "ATR_CAPPED":
        return (
            f"{rendered} (inactive for {config.STOP_MODE}; "
            "enforced only by ATR_CAPPED)"
        )

    return rendered


@dataclass
class StrategyConfig:
    DATA_START_DATE: str = "2018-06-01"
    END_DATE: str = "2026-05-01"
    TUNING_START_DATE: str = "2019-05-01"
    TUNING_END_DATE: str = "2024-05-01"
    FINAL_TEST_START_DATE: str = "2024-05-02"
    FINAL_TEST_END_DATE: str = "2026-05-01"

    WALK_FORWARD_TRAIN_YEARS: int = 2
    WALK_FORWARD_VALIDATION_MONTHS: int = 6
    WALK_FORWARD_STEP_MONTHS: int = 6
    RUN_TUNING_IN_PARALLEL: bool = True
    TUNING_WORKERS: int | None = None

    RUN_PARAMETER_TUNING: bool = True
    USE_SAVED_TUNED_PARAMETERS: bool = False
    OUTPUT_DIR: str = "outputs"
    SELECTED_PARAMETERS_FILE: str = "outputs/selected_parameters.csv"
    LIVE_TUNING_START_DATE: str | None = None
    LIVE_TUNING_END_DATE: str | None = None
    LIVE_TUNING_TRAIN_YEARS: int | None = None
    LIVE_TUNING_RESULTS_FILE: str = "outputs/live_tuning_results.csv"
    LIVE_TUNING_TRADES_FILE: str = "outputs/live_tuning_strategy_trades.csv"
    LIVE_TUNING_RETURNS_PLOT_FILE: str = "outputs/live_tuning_returns_vs_benchmark.png"
    TUNING_RESULTS_FILE: str = "outputs/tuning_results.csv"
    WALK_FORWARD_RESULTS_FILE: str = "outputs/walk_forward_results.csv"
    FOLD_PARAMETER_FINAL_TEST_FILE: str = "outputs/fold_parameter_final_test_results.csv"
    STRATEGY_EQUITY_CURVE_FILE: str = "outputs/strategy_equity_curve.csv"
    STRATEGY_TRADES_FILE: str = "outputs/strategy_trades.csv"
    STRATEGY_VS_BENCHMARK_PLOT_FILE: str = "outputs/strategy_vs_benchmark.png"
    STRATEGY_DRAWDOWN_PLOT_FILE: str = "outputs/strategy_drawdown.png"

    INITIAL_CAPITAL: float = 10_000
    SHOW_PLOTS: bool = False

    MARKET_TICKER: str = "QQQ"
    COMPARISON_BENCHMARK_TICKERS: list[str] = field(
        default_factory=lambda: ["SPY"]
    )
    UNIVERSE: str = "NASDAQ100"
    TICKERS: list[str] = field(default_factory=lambda: deepcopy(DEFAULT_TICKERS))
    UNIVERSE_HISTORY_FILE: str | None = None
    HISTORICAL_PRICE_DATA_DIR: str | None = "historical_prices"
    DATA_TICKER_ALIASES: dict[str, str] = field(
        default_factory=lambda: deepcopy(DEFAULT_DATA_TICKER_ALIASES)
    )
    REQUIRE_COMPLETE_POINT_IN_TIME_DATA: bool = True
    MAX_STALE_PRICE_SESSIONS: int = 5

    REBALANCE_FREQUENCY: str = "DAILY"
    REBALANCE_WEEKDAY: int = 4

    MAX_HOLDINGS: int = 5
    MAX_POSITION_WEIGHT: float = 0.20
    ALLOW_FRACTIONAL_SHARES: bool = False
    SLIPPAGE: float = 0.001

    STOP_LOSS_PCT: float = 0.06
    TRAILING_STOP_PCT: float = 0.15
    USE_ATR_STOPS: bool = True
    STOP_ATR_MULTIPLIER: float = 2.5
    TRAILING_ATR_MULTIPLIER: float = 3.0
    MAX_STOP_LOSS_PCT: float = 0.12
    MAX_TRAILING_STOP_PCT: float = 0.15
    STOP_MODE: str = "ATR_CAPPED"
    COOLDOWN_DAYS: int = 0
    AUTO_FILL_COOLDOWN_SLOTS: bool = False
    SELL_RANK_THRESHOLD: int = 20
    MIN_HOLD_DAYS: int = 0
    FAILED_FILTER_CONFIRM_DAYS: int = 1
    LET_WINNERS_RUN_ABOVE_MA20: bool = False

    MIN_PRICE: float = 10
    MIN_AVG_DOLLAR_VOLUME: float = 20_000_000

    FULL_EXPOSURE: float = 1.00
    HALF_EXPOSURE: float = 0.50
    LOW_EXPOSURE: float = 0.00

    MOMENTUM_WEIGHT: float = 0.35
    TREND_WEIGHT: float = 0.25
    VOLUME_WEIGHT: float = 0.20
    VOLATILITY_WEIGHT: float = 0.10
    RS_WEIGHT: float = 0.10

    PARAMETER_GRID: dict[str, list[float]] = field(
        default_factory=lambda: deepcopy(DEFAULT_PARAMETER_GRID)
    )
    FACTOR_WEIGHT_GRID: list[dict[str, float]] = field(
        default_factory=lambda: deepcopy(DEFAULT_FACTOR_WEIGHT_GRID)
    )

    def copy(self):
        return deepcopy(self)

    def current_parameters(self):
        return {name: getattr(self, name) for name in PARAMETER_NAMES}

    def set_atr_stop_modes(self, choice):
        stop_modes = normalize_atr_stop_mode_choice(choice)
        self.PARAMETER_GRID["STOP_MODE"] = stop_modes
        self.STOP_MODE = stop_modes[0]

    def apply_parameters(self, params):
        for key, value in params.items():
            if not hasattr(self, key):
                raise ValueError(f"Unknown strategy parameter: {key}")

            current_value = getattr(self, key)

            if isinstance(current_value, bool):
                if isinstance(value, str):
                    normalized_value = value.strip().lower()
                    value = normalized_value in {"1", "true", "yes", "y"}
                else:
                    value = bool(value)
            elif isinstance(current_value, int):
                value = int(value)
            elif isinstance(current_value, float):
                value = float(value)
            elif key == "STOP_MODE":
                value = normalize_stop_mode(value)

            setattr(self, key, value)


def make_default_config():
    config = StrategyConfig()
    config.FINAL_TEST_END_DATE = config.END_DATE
    return config
