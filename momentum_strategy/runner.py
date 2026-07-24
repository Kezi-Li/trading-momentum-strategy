from pathlib import Path

from .config import format_parameter_for_display
from .data import download_data
from .indicators import add_indicators
from .performance import comparison_benchmark_performance, run_strategy_period
from .plotting import plot_results
from .tuning import (
    load_selected_parameters,
    test_fold_parameters_on_final_period,
    tune_parameters,
)
from .universe import get_backtest_universe


def ensure_parent_dir(file_path):
    Path(file_path).parent.mkdir(parents=True, exist_ok=True)


def print_metric_block(title, results):
    print(f"\n================ {title} ================")
    for key, value in results.items():
        if "Return" in key or "CAGR" in key or "Drawdown" in key:
            print(f"{key}: {value:.2%}")
        else:
            print(f"{key}: {value:,.2f}")


def run_backtest(config):
    Path(config.OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
    universe_tickers = get_backtest_universe(
        config,
        config.DATA_START_DATE,
        config.END_DATE,
    )

    print("Downloading data...")
    print(
        f"Universe: {config.UNIVERSE} "
        f"({len(universe_tickers)} point-in-time union tickers)"
    )
    print(f"Data download period: {config.DATA_START_DATE} to {config.END_DATE}")
    print(
        f"Final test period: "
        f"{config.FINAL_TEST_START_DATE} to {config.FINAL_TEST_END_DATE}"
    )
    if config.RUN_PARAMETER_TUNING:
        print(f"Tuning period: {config.TUNING_START_DATE} to {config.TUNING_END_DATE}")
        print(
            "Walk-forward settings: "
            f"{config.WALK_FORWARD_TRAIN_YEARS}y train, "
            f"{config.WALK_FORWARD_VALIDATION_MONTHS}m validation, "
            f"{config.WALK_FORWARD_STEP_MONTHS}m step"
        )
        print(
            "Parallel tuning: "
            f"{'on' if config.RUN_TUNING_IN_PARALLEL else 'off'}, "
            f"workers={config.TUNING_WORKERS if config.TUNING_WORKERS is not None else 'auto'}"
        )
    elif config.USE_SAVED_TUNED_PARAMETERS:
        print(
            "Parameter mode: load tuned parameters from "
            f"{config.SELECTED_PARAMETERS_FILE}"
        )
    else:
        print("Parameter mode: use parameter values currently set in the config")

    data = download_data(
        config,
        universe_tickers,
        config.DATA_START_DATE,
        config.END_DATE,
    )

    print("Computing indicators...")
    data = add_indicators(data)

    if config.RUN_PARAMETER_TUNING:
        best_params, tuning_results, walk_forward_results = tune_parameters(
            config,
            data,
            universe_tickers,
        )
        ensure_parent_dir(config.TUNING_RESULTS_FILE)
        ensure_parent_dir(config.WALK_FORWARD_RESULTS_FILE)
        ensure_parent_dir(config.FOLD_PARAMETER_FINAL_TEST_FILE)
        tuning_results.to_csv(config.TUNING_RESULTS_FILE, index=False)
        walk_forward_results.to_csv(
            config.WALK_FORWARD_RESULTS_FILE,
            index=False,
        )
        fold_final_test_results = test_fold_parameters_on_final_period(
            config,
            data,
            universe_tickers,
            walk_forward_results,
        )
        fold_final_test_results.to_csv(
            config.FOLD_PARAMETER_FINAL_TEST_FILE,
            index=False,
        )

        config.apply_parameters(best_params)

        print("\n================ Best Tuning Parameters ================")
        for key, value in best_params.items():
            print(f"{key}: {format_parameter_for_display(config, key, value)}")

    elif config.USE_SAVED_TUNED_PARAMETERS:
        best_params = load_selected_parameters(config)

        print("\n================ Loaded Tuned Parameters ================")
        for key, value in best_params.items():
            print(f"{key}: {format_parameter_for_display(config, key, value)}")

    else:
        best_params = config.current_parameters()

    print("\nRunning final test...")
    (
        equity_curve,
        trades_df,
        strategy_results,
        drawdown,
        benchmark_df,
        benchmark_results,
    ) = run_strategy_period(
        config,
        data,
        universe_tickers,
        config.FINAL_TEST_START_DATE,
        config.FINAL_TEST_END_DATE,
    )

    print_metric_block("Final Test Strategy Performance", strategy_results)
    print(f"Number of Trades: {len(trades_df)}")
    print_metric_block("Final Test Benchmark Performance", benchmark_results)
    comparison_benchmarks = comparison_benchmark_performance(
        config,
        data,
        config.FINAL_TEST_START_DATE,
        config.FINAL_TEST_END_DATE,
    )
    for ticker, (_, comparison_results) in comparison_benchmarks.items():
        print_metric_block(
            f"Final Test {ticker} Benchmark Performance",
            comparison_results,
        )

    print("\nRecent Trades:")
    print(trades_df.tail(20))

    ensure_parent_dir(config.STRATEGY_EQUITY_CURVE_FILE)
    ensure_parent_dir(config.STRATEGY_TRADES_FILE)
    equity_curve.to_csv(config.STRATEGY_EQUITY_CURVE_FILE)
    trades_df.to_csv(config.STRATEGY_TRADES_FILE, index=False)

    print("\nSaved:")
    if config.RUN_PARAMETER_TUNING:
        print(config.TUNING_RESULTS_FILE)
        print(config.WALK_FORWARD_RESULTS_FILE)
        print(config.FOLD_PARAMETER_FINAL_TEST_FILE)
    print(config.STRATEGY_EQUITY_CURVE_FILE)
    print(config.STRATEGY_TRADES_FILE)
    print(config.STRATEGY_VS_BENCHMARK_PLOT_FILE)
    print(config.STRATEGY_DRAWDOWN_PLOT_FILE)

    plot_results(
        config,
        equity_curve,
        benchmark_df,
        drawdown,
        comparison_benchmarks,
    )

    return {
        "best_params": best_params,
        "equity_curve": equity_curve,
        "trades": trades_df,
        "strategy_results": strategy_results,
        "benchmark_results": benchmark_results,
    }
