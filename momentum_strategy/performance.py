import numpy as np
import pandas as pd

from .backtest import backtest


def calculate_performance(equity_curve, initial_capital):
    equity_curve = equity_curve.copy()
    equity_curve["DailyReturn"] = equity_curve["PortfolioValue"].pct_change()
    equity_curve = equity_curve.dropna()

    if equity_curve.empty:
        raise ValueError("Not enough equity-curve rows to calculate performance.")

    final_value = equity_curve["PortfolioValue"].iloc[-1]
    total_return = final_value / initial_capital - 1

    num_days = len(equity_curve)
    years = num_days / 252

    cagr = (final_value / initial_capital) ** (1 / years) - 1

    daily_ret = equity_curve["DailyReturn"]
    daily_std = daily_ret.std()
    if pd.isna(daily_std) or daily_std == 0:
        sharpe = 0.0
    else:
        sharpe = np.sqrt(252) * daily_ret.mean() / daily_std

    rolling_max = equity_curve["PortfolioValue"].cummax()
    drawdown = equity_curve["PortfolioValue"] / rolling_max - 1
    max_drawdown = drawdown.min()

    results = {
        "Final Value": final_value,
        "Total Return": total_return,
        "CAGR": cagr,
        "Sharpe Ratio": sharpe,
        "Max Drawdown": max_drawdown,
    }

    return results, drawdown


def benchmark_performance(config, data, ticker, start_date, end_date):
    df = data[ticker].copy()
    df = df.loc[(df.index >= start_date) & (df.index < end_date)]

    if df.empty:
        raise ValueError("No benchmark data found in the evaluated backtest period.")

    initial_price = df["Close"].iloc[0]
    df["BenchmarkValue"] = config.INITIAL_CAPITAL * df["Close"] / initial_price

    df["DailyReturn"] = df["BenchmarkValue"].pct_change()

    final_value = df["BenchmarkValue"].iloc[-1]
    total_return = final_value / config.INITIAL_CAPITAL - 1

    years = len(df) / 252
    cagr = (final_value / config.INITIAL_CAPITAL) ** (1 / years) - 1

    daily_std = df["DailyReturn"].std()
    if pd.isna(daily_std) or daily_std == 0:
        sharpe = 0.0
    else:
        sharpe = np.sqrt(252) * df["DailyReturn"].mean() / daily_std

    rolling_max = df["BenchmarkValue"].cummax()
    drawdown = df["BenchmarkValue"] / rolling_max - 1
    max_drawdown = drawdown.min()

    results = {
        "Final Value": final_value,
        "Total Return": total_return,
        "CAGR": cagr,
        "Sharpe Ratio": sharpe,
        "Max Drawdown": max_drawdown,
    }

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
