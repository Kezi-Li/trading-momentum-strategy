"""
Tune parameters for actual live trading from the most recent training window.

Run:
    python tune_live_parameters.py
"""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import pandas as pd

from momentum_strategy.config import format_parameter_for_display
from momentum_strategy.data import download_data
from momentum_strategy.indicators import add_indicators
from momentum_strategy.performance import (
    comparison_benchmark_performance,
    run_strategy_period,
)
from momentum_strategy.tuning import (
    get_tuning_mp_context,
    get_tuning_worker_count,
    init_tuning_worker,
    iter_tuning_candidates,
    select_best_parameters_on_training_window,
)
from momentum_strategy.universe import get_backtest_universe
from strategy_settings import CONFIG


def ensure_parent_dir(file_path):
    Path(file_path).parent.mkdir(parents=True, exist_ok=True)


def get_live_tuning_window(config):
    train_end = pd.Timestamp(config.LIVE_TUNING_END_DATE or config.END_DATE)

    if config.LIVE_TUNING_START_DATE:
        train_start = pd.Timestamp(config.LIVE_TUNING_START_DATE)
    else:
        train_years = config.LIVE_TUNING_TRAIN_YEARS
        if train_years is None:
            train_years = config.WALK_FORWARD_TRAIN_YEARS
        train_start = train_end - pd.DateOffset(years=train_years)

    if train_start >= train_end:
        raise ValueError(
            "Live tuning start date must be earlier than live tuning end date."
        )

    return train_start, train_end


def get_live_data_end_date(config, train_end):
    configured_end = pd.Timestamp(config.END_DATE)
    return max(configured_end, train_end).date().isoformat()


def plot_live_tuning_returns(
    config,
    equity_curve,
    benchmark_df,
    comparison_benchmarks,
    train_start,
    train_end,
):
    ensure_parent_dir(config.LIVE_TUNING_RETURNS_PLOT_FILE)

    strategy_return = equity_curve["PortfolioValue"] / config.INITIAL_CAPITAL - 1
    benchmark_return = benchmark_df["BenchmarkValue"] / config.INITIAL_CAPITAL - 1

    plt.figure(figsize=(12, 6))
    plt.plot(strategy_return.index, strategy_return, label="Strategy", linewidth=2)
    plt.plot(
        benchmark_return.index,
        benchmark_return,
        label=config.MARKET_TICKER,
        linewidth=2,
    )
    for ticker, (comparison_df, _) in comparison_benchmarks.items():
        comparison_return = (
            comparison_df["BenchmarkValue"] / config.INITIAL_CAPITAL - 1
        )
        plt.plot(
            comparison_return.index,
            comparison_return,
            label=ticker,
            linewidth=2,
        )
    plt.title(
        "Live Tuning Window Returns: "
        f"{train_start.date()} to {train_end.date()}"
    )
    plt.xlabel("Date")
    plt.ylabel("Cumulative Return")
    plt.gca().yaxis.set_major_formatter(PercentFormatter(1.0))
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(config.LIVE_TUNING_RETURNS_PLOT_FILE, dpi=150)

    if config.SHOW_PLOTS:
        plt.show()

    plt.close()


def tune_live_parameters(config):
    train_start, train_end = get_live_tuning_window(config)
    data_end_date = get_live_data_end_date(config, train_end)
    universe_tickers = get_backtest_universe(
        config,
        train_start,
        train_end,
    )

    print("Downloading data...")
    print(
        f"Universe: {config.UNIVERSE} "
        f"({len(universe_tickers)} point-in-time union tickers)"
    )
    print(f"Data download period: {config.DATA_START_DATE} to {data_end_date}")
    print(f"Live tuning window: {train_start.date()} to {train_end.date()}")

    data = download_data(
        config,
        universe_tickers,
        config.DATA_START_DATE,
        data_end_date,
    )

    print("Computing indicators...")
    data = add_indicators(data)

    candidates = list(iter_tuning_candidates(config))
    worker_count = get_tuning_worker_count(config, len(candidates))

    print(
        f"\nSelecting live parameters from {len(candidates)} candidates "
        f"on {train_start.date()} to {train_end.date()}..."
    )
    if worker_count > 1:
        print(f"Parallel tuning workers: {worker_count}")
    else:
        print("Parallel tuning disabled; running candidate search serially.")

    executor = None
    if worker_count > 1:
        executor = ProcessPoolExecutor(
            max_workers=worker_count,
            mp_context=get_tuning_mp_context(),
            initializer=init_tuning_worker,
            initargs=(config, data, universe_tickers),
        )

    try:
        best_params, best_metrics, training_rows = (
            select_best_parameters_on_training_window(
                config,
                data,
                universe_tickers,
                candidates,
                train_start,
                train_end,
                "LiveSelection",
                executor=executor,
            )
        )
    finally:
        if executor is not None:
            executor.shutdown()

    tuning_results = pd.DataFrame(training_rows).sort_values(
        "Training Score",
        ascending=False,
    )

    ensure_parent_dir(config.LIVE_TUNING_RESULTS_FILE)
    ensure_parent_dir(config.SELECTED_PARAMETERS_FILE)

    tuning_results.to_csv(config.LIVE_TUNING_RESULTS_FILE, index=False)
    pd.DataFrame([best_params]).to_csv(config.SELECTED_PARAMETERS_FILE, index=False)

    live_tuning_config = config.copy()
    live_tuning_config.apply_parameters(best_params)
    (
        equity_curve,
        trades_df,
        strategy_metrics,
        _,
        benchmark_df,
        benchmark_metrics,
    ) = run_strategy_period(
        live_tuning_config,
        data,
        universe_tickers,
        train_start,
        train_end,
    )
    comparison_benchmarks = comparison_benchmark_performance(
        live_tuning_config,
        data,
        train_start,
        train_end,
    )
    plot_live_tuning_returns(
        live_tuning_config,
        equity_curve,
        benchmark_df,
        comparison_benchmarks,
        train_start,
        train_end,
    )
    ensure_parent_dir(config.LIVE_TUNING_TRADES_FILE)
    trades_df.to_csv(config.LIVE_TUNING_TRADES_FILE, index=False)

    print("\n================ Live Trading Parameters ================")
    for key, value in best_params.items():
        print(
            f"{key}: "
            f"{format_parameter_for_display(live_tuning_config, key, value)}"
        )

    print("\n================ Live Training Performance ================")
    for key, value in strategy_metrics.items():
        if "Return" in key or "CAGR" in key or "Drawdown" in key:
            print(f"{key}: {value:.2%}")
        else:
            print(f"{key}: {value:,.2f}")
    print(f"Number of Trades: {len(trades_df)}")

    print("\n================ Live Benchmark Performance ================")
    for key, value in benchmark_metrics.items():
        if "Return" in key or "CAGR" in key or "Drawdown" in key:
            print(f"{key}: {value:.2%}")
        else:
            print(f"{key}: {value:,.2f}")
    for ticker, (_, comparison_metrics) in comparison_benchmarks.items():
        print(f"\n================ Live {ticker} Benchmark Performance ================")
        for key, value in comparison_metrics.items():
            if "Return" in key or "CAGR" in key or "Drawdown" in key:
                print(f"{key}: {value:.2%}")
            else:
                print(f"{key}: {value:,.2f}")

    print("\nSaved:")
    print(config.LIVE_TUNING_RESULTS_FILE)
    print(config.SELECTED_PARAMETERS_FILE)
    print(config.LIVE_TUNING_TRADES_FILE)
    print(config.LIVE_TUNING_RETURNS_PLOT_FILE)

    return best_params, best_metrics, tuning_results


def main():
    return tune_live_parameters(CONFIG)


if __name__ == "__main__":
    main()
