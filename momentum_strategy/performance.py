import numpy as np
import pandas as pd

from .backtest import backtest


TRADING_DAYS_PER_YEAR = 252


def _validate_initial_capital(initial_capital):
    try:
        initial_capital = float(initial_capital)
    except (TypeError, ValueError) as exc:
        raise ValueError("Initial capital must be a positive finite number.") from exc

    if not np.isfinite(initial_capital) or initial_capital <= 0:
        raise ValueError("Initial capital must be a positive finite number.")

    return initial_capital


def _valid_values(frame, column, label):
    if column not in frame.columns:
        raise ValueError(f"{label} is missing the required {column} column.")

    values = pd.to_numeric(frame[column], errors="coerce")
    if values.empty:
        raise ValueError(f"No valid {label.lower()} values are available.")

    invalid = ~np.isfinite(values)
    if invalid.any():
        invalid_dates = [str(value) for value in values.index[invalid][:3]]
        raise ValueError(
            f"{label} contains missing or non-finite {column} values at "
            f"{', '.join(invalid_dates)}; incomplete observations cannot be "
            "silently removed from performance calculations."
        )

    if (values <= 0).any():
        raise ValueError(f"{label} values must be positive finite numbers.")

    return values.astype(float)


def _annualized_growth(final_value, initial_capital, return_periods):
    if return_periods == 0:
        # A single unchanged observation is a valid flat result. If it differs
        # from initial capital, there is no elapsed period over which to
        # annualize the change honestly.
        if np.isclose(final_value, initial_capital):
            return 0.0
        return np.nan

    return (
        (final_value / initial_capital)
        ** (TRADING_DAYS_PER_YEAR / return_periods)
        - 1
    )


def _performance_metrics(values, initial_capital):
    daily_returns = values.pct_change(fill_method=None).dropna()
    final_value = float(values.iloc[-1])
    total_return = final_value / initial_capital - 1
    cagr = _annualized_growth(
        final_value,
        initial_capital,
        len(daily_returns),
    )

    daily_std = daily_returns.std()
    if pd.isna(daily_std) or daily_std == 0:
        sharpe = 0.0
    else:
        sharpe = (
            np.sqrt(TRADING_DAYS_PER_YEAR)
            * daily_returns.mean()
            / daily_std
        )

    # Keep the initial observation in the drawdown series. Initial capital is
    # also the starting high-water mark in case the first recorded portfolio
    # value is already below it.
    rolling_max = values.cummax().clip(lower=initial_capital)
    drawdown = values / rolling_max - 1

    results = {
        "Final Value": final_value,
        "Total Return": total_return,
        "CAGR": cagr,
        "Sharpe Ratio": float(sharpe),
        "Max Drawdown": float(drawdown.min()),
    }

    return results, drawdown, daily_returns


def calculate_performance(equity_curve, initial_capital):
    equity_curve = equity_curve.copy()
    initial_capital = _validate_initial_capital(initial_capital)
    values = _valid_values(equity_curve, "PortfolioValue", "Equity curve")
    results, drawdown, _ = _performance_metrics(values, initial_capital)
    return results, drawdown


def benchmark_performance(config, data, ticker, start_date, end_date):
    df = data[ticker].copy()
    df = df.loc[(df.index >= start_date) & (df.index < end_date)]

    if df.empty:
        raise ValueError("No benchmark data found in the evaluated backtest period.")

    initial_capital = _validate_initial_capital(config.INITIAL_CAPITAL)
    close = _valid_values(df, "Close", "Benchmark price")

    initial_price = close.iloc[0]
    df["BenchmarkValue"] = initial_capital * close / initial_price
    values = _valid_values(df, "BenchmarkValue", "Benchmark")
    results, _, daily_returns = _performance_metrics(values, initial_capital)
    df["DailyReturn"] = daily_returns.reindex(df.index)

    return df, results


def comparison_benchmark_performance(config, data, start_date, end_date):
    results = {}

    for ticker in getattr(config, "COMPARISON_BENCHMARK_TICKERS", []):
        if ticker == config.MARKET_TICKER:
            continue

        if ticker not in data:
            print(f"Warning: Comparison benchmark {ticker} is unavailable.")
            continue

        results[ticker] = benchmark_performance(
            config,
            data,
            ticker,
            start_date,
            end_date,
        )

    return results


def run_strategy_period(config, data, tickers, start_date, end_date):
    equity_curve, trades_df = backtest(config, data, tickers, start_date, end_date)
    metrics, drawdown = calculate_performance(equity_curve, config.INITIAL_CAPITAL)
    benchmark_df, benchmark_results = benchmark_performance(
        config,
        data,
        config.MARKET_TICKER,
        start_date,
        end_date,
    )

    return equity_curve, trades_df, metrics, drawdown, benchmark_df, benchmark_results
