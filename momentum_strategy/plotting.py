import matplotlib.pyplot as plt
from pathlib import Path


def plot_results(config, equity_curve, benchmark_df, drawdown, comparison_benchmarks=None):
    comparison_benchmarks = comparison_benchmarks or {}

    Path(config.STRATEGY_VS_BENCHMARK_PLOT_FILE).parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    Path(config.STRATEGY_DRAWDOWN_PLOT_FILE).parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    plt.figure(figsize=(12, 6))
    plt.plot(equity_curve.index, equity_curve["PortfolioValue"], label="Strategy")
    plt.plot(
        benchmark_df.index,
        benchmark_df["BenchmarkValue"],
        label=config.MARKET_TICKER,
    )
    for ticker, (comparison_df, _) in comparison_benchmarks.items():
        plt.plot(
            comparison_df.index,
            comparison_df["BenchmarkValue"],
            label=ticker,
        )
    plt.title("Strategy vs Benchmark")
    plt.xlabel("Date")
    plt.ylabel("Portfolio Value")
    plt.legend()
    plt.grid(True)
    plt.savefig(
        config.STRATEGY_VS_BENCHMARK_PLOT_FILE,
        dpi=150,
        bbox_inches="tight",
    )
    if config.SHOW_PLOTS:
        plt.show()
    plt.close()

    plt.figure(figsize=(12, 4))
    plt.plot(drawdown.index, drawdown)
    plt.title("Strategy Drawdown")
    plt.xlabel("Date")
    plt.ylabel("Drawdown")
    plt.grid(True)
    plt.savefig(
        config.STRATEGY_DRAWDOWN_PLOT_FILE,
        dpi=150,
        bbox_inches="tight",
    )
    if config.SHOW_PLOTS:
        plt.show()
    plt.close()
