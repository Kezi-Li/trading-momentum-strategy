"""
Plot walk-forward validation returns for each fold.

Run:
    python plot_walk_forward_folds.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import pandas as pd

from momentum_strategy.indicators import add_indicators
from momentum_strategy.performance import (
    comparison_benchmark_performance,
    run_strategy_period,
)
from momentum_strategy.data import download_data
from momentum_strategy.universe import get_backtest_universe
from strategy_settings import CONFIG


PLOT_DIR = Path("outputs/walk_forward_plots")
COMBINED_PLOT_FILE = PLOT_DIR / "walk_forward_validation_returns.png"


def fold_plot_file(fold):
    return PLOT_DIR / f"fold_{int(fold):02d}_validation_returns.png"


def load_walk_forward_results():
    results_file = Path(CONFIG.WALK_FORWARD_RESULTS_FILE)
    if not results_file.exists():
        raise FileNotFoundError(
            f"{results_file} not found. Run parameter tuning first with "
            "python backtest_momentum_strategy.py"
        )

    results = pd.read_csv(results_file)
    if results.empty:
        raise ValueError(f"{results_file} is empty.")

    return results


def fold_parameters(row):
    params = {}
    for key in CONFIG.current_parameters():
        if key in row and pd.notna(row[key]):
            params[key] = row[key]

    return params


def make_return_series(equity_curve, benchmark_df, comparison_benchmarks):
    strategy_return = equity_curve["PortfolioValue"] / CONFIG.INITIAL_CAPITAL - 1
    benchmark_return = benchmark_df["BenchmarkValue"] / CONFIG.INITIAL_CAPITAL - 1
    comparison_returns = {}

    for ticker, (comparison_df, _) in comparison_benchmarks.items():
        comparison_returns[ticker] = (
            comparison_df["BenchmarkValue"] / CONFIG.INITIAL_CAPITAL - 1
        )

    return strategy_return, benchmark_return, comparison_returns


def plot_single_fold(row, strategy_return, benchmark_return, comparison_returns):
    fold = int(row["Fold"])
    validation_start = pd.Timestamp(row["Validation Start"]).date()
    validation_end = pd.Timestamp(row["Validation End"]).date()

    plt.figure(figsize=(11, 5))
    plt.plot(strategy_return.index, strategy_return, label="Strategy", linewidth=2)
    plt.plot(
        benchmark_return.index,
        benchmark_return,
        label=CONFIG.MARKET_TICKER,
        linewidth=2,
    )
    for ticker, comparison_return in comparison_returns.items():
        plt.plot(
            comparison_return.index,
            comparison_return,
            label=ticker,
            linewidth=2,
        )
    plt.title(f"Fold {fold} Validation Returns: {validation_start} to {validation_end}")
    plt.xlabel("Date")
    plt.ylabel("Cumulative Return")
    plt.gca().yaxis.set_major_formatter(PercentFormatter(1.0))
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(fold_plot_file(fold), dpi=150)
    plt.close()


def plot_combined_fold_returns(fold_returns):
    fold_count = len(fold_returns)
    fig, axes = plt.subplots(
        fold_count,
        1,
        figsize=(11, max(4, 3 * fold_count)),
        sharex=False,
    )

    if fold_count == 1:
        axes = [axes]

    for ax, fold_return in zip(axes, fold_returns):
        row, strategy_return, benchmark_return, comparison_returns = fold_return
        fold = int(row["Fold"])
        validation_start = pd.Timestamp(row["Validation Start"]).date()
        validation_end = pd.Timestamp(row["Validation End"]).date()

        ax.plot(strategy_return.index, strategy_return, label="Strategy", linewidth=2)
        ax.plot(
            benchmark_return.index,
            benchmark_return,
            label=CONFIG.MARKET_TICKER,
            linewidth=2,
        )
        for ticker, comparison_return in comparison_returns.items():
            ax.plot(
                comparison_return.index,
                comparison_return,
                label=ticker,
                linewidth=2,
            )
        ax.set_title(f"Fold {fold}: {validation_start} to {validation_end}")
        ax.set_ylabel("Return")
        ax.yaxis.set_major_formatter(PercentFormatter(1.0))
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best")

    axes[-1].set_xlabel("Date")
    fig.tight_layout()
    fig.savefig(COMBINED_PLOT_FILE, dpi=150)
    plt.close(fig)


def main():
    walk_forward_results = load_walk_forward_results()
    universe_tickers = get_backtest_universe(
        CONFIG,
        CONFIG.DATA_START_DATE,
        CONFIG.END_DATE,
    )

    print("Downloading data...")
    data = download_data(
        CONFIG,
        universe_tickers,
        CONFIG.DATA_START_DATE,
        CONFIG.END_DATE,
        progress=False,
    )

    print("Computing indicators...")
    data = add_indicators(data)

    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    fold_returns = []

    for _, row in walk_forward_results.iterrows():
        fold_config = CONFIG.copy()
        fold_config.apply_parameters(fold_parameters(row))

        validation_start = row["Validation Start"]
        validation_end = row["Validation End"]

        (
            equity_curve,
            _,
            _,
            _,
            benchmark_df,
            _,
        ) = run_strategy_period(
            fold_config,
            data,
            universe_tickers,
            validation_start,
            validation_end,
        )
        comparison_benchmarks = comparison_benchmark_performance(
            fold_config,
            data,
            validation_start,
            validation_end,
        )

        strategy_return, benchmark_return, comparison_returns = make_return_series(
            equity_curve,
            benchmark_df,
            comparison_benchmarks,
        )
        plot_single_fold(row, strategy_return, benchmark_return, comparison_returns)
        fold_returns.append(
            (row, strategy_return, benchmark_return, comparison_returns)
        )

    plot_combined_fold_returns(fold_returns)

    print(f"Saved combined fold plot: {COMBINED_PLOT_FILE}")
    for row, _, _, _ in fold_returns:
        print(f"Saved fold {int(row['Fold'])} plot: {fold_plot_file(row['Fold'])}")


if __name__ == "__main__":
    main()
