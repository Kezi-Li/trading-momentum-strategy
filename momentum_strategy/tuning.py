import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
import pandas as pd

from .backtest import backtest
from .performance import benchmark_performance, calculate_performance


ATR_STOP_PARAMETER_NAMES = [
    "STOP_ATR_MULTIPLIER",
    "TRAILING_ATR_MULTIPLIER",
    "MAX_STOP_LOSS_PCT",
    "MAX_TRAILING_STOP_PCT",
    "STOP_MODE",
]

PERCENT_STOP_PARAMETER_NAMES = [
    "STOP_LOSS_PCT",
    "TRAILING_STOP_PCT",
]

ATR_CAP_PARAMETER_NAMES = [
    "MAX_STOP_LOSS_PCT",
    "MAX_TRAILING_STOP_PCT",
]

ATR_PERCENT_INDEPENDENT_STOP_MODES = {"ATR_ONLY", "ATR_CAPPED"}


def iter_parameter_grid(parameter_grid):
    keys = list(parameter_grid.keys())
    value_lists = [parameter_grid[key] for key in keys]

    for values in product(*value_lists):
        yield dict(zip(keys, values))


def parameter_value_is_true(value):
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y"}

    return bool(value)


def collapse_grid_parameters(parameter_grid, parameter_names, config):
    for key in parameter_names:
        if key in parameter_grid:
            parameter_grid[key] = [getattr(config, key)]


def stop_modes_ignore_percent_stops(parameter_grid, config):
    stop_modes = parameter_grid.get("STOP_MODE", [config.STOP_MODE])

    return bool(stop_modes) and all(
        str(stop_mode).strip().upper() in ATR_PERCENT_INDEPENDENT_STOP_MODES
        for stop_mode in stop_modes
    )


def stop_modes_ignore_atr_caps(parameter_grid, config):
    stop_modes = parameter_grid.get("STOP_MODE", [config.STOP_MODE])

    return bool(stop_modes) and all(
        str(stop_mode).strip().upper() != "ATR_CAPPED"
        for stop_mode in stop_modes
    )


def parameter_combination_ignores_percent_stops(params, config):
    use_atr_stops = params.get("USE_ATR_STOPS", config.USE_ATR_STOPS)
    stop_mode = str(params.get("STOP_MODE", config.STOP_MODE)).strip().upper()

    return (
        parameter_value_is_true(use_atr_stops)
        and stop_mode in ATR_PERCENT_INDEPENDENT_STOP_MODES
    )


def parameter_combination_ignores_atr_caps(params, config):
    use_atr_stops = params.get("USE_ATR_STOPS", config.USE_ATR_STOPS)
    stop_mode = str(params.get("STOP_MODE", config.STOP_MODE)).strip().upper()

    return not (
        parameter_value_is_true(use_atr_stops)
        and stop_mode == "ATR_CAPPED"
    )


def parameter_combination_uses_atr_caps(params, config):
    return not parameter_combination_ignores_atr_caps(params, config)


def normalize_parameter_combination(params, config):
    params = params.copy()

    if parameter_combination_ignores_percent_stops(params, config):
        for key in PERCENT_STOP_PARAMETER_NAMES:
            if key in params:
                params[key] = getattr(config, key)

    if parameter_combination_ignores_atr_caps(params, config):
        for key in ATR_CAP_PARAMETER_NAMES:
            if key in params:
                params[key] = getattr(config, key)

    return params


def effective_parameter_grid(config):
    parameter_grid = {
        key: list(values)
        for key, values in config.PARAMETER_GRID.items()
    }

    # If ATR stops are disabled in the active config, do not spend tuning time
    # testing ATR stop multipliers or ATR stop modes.
    if not config.USE_ATR_STOPS:
        parameter_grid["USE_ATR_STOPS"] = [False]
        collapse_grid_parameters(parameter_grid, ATR_STOP_PARAMETER_NAMES, config)

        return parameter_grid

    use_atr_values = parameter_grid.get("USE_ATR_STOPS", [config.USE_ATR_STOPS])
    use_atr_values = list(use_atr_values)

    if use_atr_values and not any(
        parameter_value_is_true(value) for value in use_atr_values
    ):
        collapse_grid_parameters(parameter_grid, ATR_STOP_PARAMETER_NAMES, config)

    if (
        use_atr_values
        and all(parameter_value_is_true(value) for value in use_atr_values)
        and stop_modes_ignore_percent_stops(parameter_grid, config)
    ):
        collapse_grid_parameters(parameter_grid, PERCENT_STOP_PARAMETER_NAMES, config)

    # Do not build and then deduplicate a Cartesian product of cap values when
    # no selected stop mode can use those parameters.
    if stop_modes_ignore_atr_caps(parameter_grid, config):
        collapse_grid_parameters(parameter_grid, ATR_CAP_PARAMETER_NAMES, config)

    return parameter_grid


def iter_effective_parameter_grid(config):
    parameter_grid = effective_parameter_grid(config)
    parameter_keys = list(parameter_grid.keys())
    seen = set()

    for params in iter_parameter_grid(parameter_grid):
        params = normalize_parameter_combination(params, config)
        params_key = tuple((key, params[key]) for key in parameter_keys)

        if params_key in seen:
            continue

        seen.add(params_key)
        yield params


def iter_tuning_candidates(config):
    for strategy_params in iter_effective_parameter_grid(config):
        for weight_params in config.FACTOR_WEIGHT_GRID:
            yield {**strategy_params, **weight_params}


def load_selected_parameters(config, file_path=None):
    file_path = config.SELECTED_PARAMETERS_FILE if file_path is None else file_path

    try:
        selected_parameters = pd.read_csv(file_path)
    except FileNotFoundError:
        print(
            f"Warning: {file_path} not found. "
            "Using parameter values currently set in the config."
        )
        return config.current_parameters()

    if selected_parameters.empty:
        print(
            f"Warning: {file_path} is empty. "
            "Using parameter values currently set in the config."
        )
        return config.current_parameters()

    params = selected_parameters.iloc[0].dropna().to_dict()
    config.apply_parameters(params)

    return config.current_parameters()


def parameter_score(metrics):
    cagr = metrics["CAGR"]
    sharpe = metrics["Sharpe Ratio"]
    max_drawdown = metrics["Max Drawdown"]

    if np.isnan(cagr) or np.isnan(sharpe) or np.isnan(max_drawdown):
        return -np.inf

    # Reward return and risk-adjusted return, penalize drawdown.
    return cagr + 0.10 * sharpe + max_drawdown


def evaluate_parameters_on_period(config, data, tickers, params, start_date, end_date):
    candidate_config = config.copy()
    candidate_config.apply_parameters(params)
    equity_curve, trades_df = backtest(
        candidate_config,
        data,
        tickers,
        start_date,
        end_date,
    )
    metrics, _ = calculate_performance(
        equity_curve,
        candidate_config.INITIAL_CAPITAL,
    )
    score = parameter_score(metrics)

    return {
        "Score": score,
        "Final Value": metrics["Final Value"],
        "Total Return": metrics["Total Return"],
        "CAGR": metrics["CAGR"],
        "Sharpe Ratio": metrics["Sharpe Ratio"],
        "Max Drawdown": metrics["Max Drawdown"],
        "Number of Trades": len(trades_df),
        "Equity Rows": len(equity_curve),
    }


def evaluate_benchmark_on_period(config, data, start_date, end_date):
    _, metrics = benchmark_performance(
        config,
        data,
        config.MARKET_TICKER,
        start_date,
        end_date,
    )

    return {
        "Final Value": metrics["Final Value"],
        "Total Return": metrics["Total Return"],
        "CAGR": metrics["CAGR"],
        "Sharpe Ratio": metrics["Sharpe Ratio"],
        "Max Drawdown": metrics["Max Drawdown"],
    }


def make_walk_forward_folds(config, data):
    market_df = data[config.MARKET_TICKER]
    available_dates = market_df.loc[
        (market_df.index >= config.TUNING_START_DATE)
        & (market_df.index < config.TUNING_END_DATE)
    ].index

    if len(available_dates) == 0:
        raise ValueError("No benchmark dates found in the tuning period.")

    tuning_start = pd.Timestamp(config.TUNING_START_DATE)
    tuning_end = pd.Timestamp(config.TUNING_END_DATE)
    train_offset = pd.DateOffset(years=config.WALK_FORWARD_TRAIN_YEARS)
    validation_offset = pd.DateOffset(
        months=config.WALK_FORWARD_VALIDATION_MONTHS
    )
    step_offset = pd.DateOffset(months=config.WALK_FORWARD_STEP_MONTHS)

    folds = []
    train_start = tuning_start

    while True:
        train_end = train_start + train_offset
        validation_start = train_end
        validation_end = validation_start + validation_offset

        if validation_start >= tuning_end:
            break

        if validation_end > tuning_end:
            validation_end = tuning_end

        validation_dates = market_df.loc[
            (market_df.index >= validation_start)
            & (market_df.index < validation_end)
        ].index

        if len(validation_dates) > 1:
            folds.append(
                {
                    "Fold": len(folds) + 1,
                    "TrainStart": train_start,
                    "TrainEnd": train_end,
                    "ValidationStart": validation_start,
                    "ValidationEnd": validation_end,
                }
            )

        train_start = train_start + step_offset

    if not folds:
        raise ValueError(
            "No walk-forward folds were created. Reduce "
            "WALK_FORWARD_TRAIN_YEARS or WALK_FORWARD_VALIDATION_MONTHS."
        )

    return folds


_TUNING_WORKER_CONFIG = None
_TUNING_WORKER_DATA = None
_TUNING_WORKER_TICKERS = None


def get_tuning_worker_count(config, candidate_count):
    if not config.RUN_TUNING_IN_PARALLEL:
        return 1

    if config.TUNING_WORKERS is None:
        workers = max(1, (os.cpu_count() or 2) - 1)
    else:
        workers = int(config.TUNING_WORKERS)

    return max(1, min(workers, candidate_count))


def get_tuning_mp_context():
    if hasattr(os, "fork"):
        return multiprocessing.get_context("fork")

    return multiprocessing.get_context("spawn")


def init_tuning_worker(config, data, tickers):
    global _TUNING_WORKER_CONFIG
    global _TUNING_WORKER_DATA
    global _TUNING_WORKER_TICKERS

    _TUNING_WORKER_CONFIG = config
    _TUNING_WORKER_DATA = data
    _TUNING_WORKER_TICKERS = tickers


def build_training_row(
    config,
    params,
    fold_label,
    candidate_number,
    train_start,
    train_end,
    metrics,
):
    return {
        **params,
        "ATR_CAPS_ACTIVE": parameter_combination_uses_atr_caps(params, config),
        "Fold": fold_label,
        "Candidate": candidate_number,
        "Train Start": train_start,
        "Train End": train_end,
        "Training Score": metrics["Score"],
        "Training Final Value": metrics["Final Value"],
        "Training Total Return": metrics["Total Return"],
        "Training CAGR": metrics["CAGR"],
        "Training Sharpe Ratio": metrics["Sharpe Ratio"],
        "Training Max Drawdown": metrics["Max Drawdown"],
        "Training Number of Trades": metrics["Number of Trades"],
        "Training Equity Rows": metrics["Equity Rows"],
    }


def evaluate_training_candidate(config, data, tickers, task):
    fold_label, candidate_number, params, train_start, train_end = task
    metrics = evaluate_parameters_on_period(
        config,
        data,
        tickers,
        params,
        train_start,
        train_end,
    )
    row = build_training_row(
        config,
        params,
        fold_label,
        candidate_number,
        train_start,
        train_end,
        metrics,
    )

    return candidate_number, params, metrics, row


def evaluate_training_candidate_worker(task):
    return evaluate_training_candidate(
        _TUNING_WORKER_CONFIG,
        _TUNING_WORKER_DATA,
        _TUNING_WORKER_TICKERS,
        task,
    )


def select_best_parameters_on_training_window(
    config,
    data,
    tickers,
    candidates,
    train_start,
    train_end,
    fold_label,
    executor=None,
):
    best_score = -np.inf
    best_params = None
    best_metrics = None

    tasks = [
        (fold_label, candidate_number, params, train_start, train_end)
        for candidate_number, params in enumerate(candidates, start=1)
    ]

    if executor is None:
        results = [
            evaluate_training_candidate(config, data, tickers, task)
            for task in tasks
        ]
    else:
        results = list(executor.map(evaluate_training_candidate_worker, tasks))

    training_rows = []

    for _, params, metrics, row in results:
        training_rows.append(row)

        if best_params is None or metrics["Score"] > best_score:
            best_score = metrics["Score"]
            best_params = params.copy()
            best_metrics = metrics

    return best_params, best_metrics, training_rows


def tune_parameters(config, data, tickers):
    tuning_rows = []
    fold_rows = []

    candidates = list(iter_tuning_candidates(config))
    folds = make_walk_forward_folds(config, data)
    worker_count = get_tuning_worker_count(config, len(candidates))

    print(
        f"\nTrue walk-forward validation with {len(candidates)} candidates "
        f"across {len(folds)} folds..."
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
            initargs=(config, data, tickers),
        )

    try:
        for fold in folds:
            selected_params, training_metrics, training_rows = (
                select_best_parameters_on_training_window(
                    config,
                    data,
                    tickers,
                    candidates,
                    fold["TrainStart"],
                    fold["TrainEnd"],
                    fold["Fold"],
                    executor=executor,
                )
            )
            tuning_rows.extend(training_rows)

            validation_metrics = evaluate_parameters_on_period(
                config,
                data,
                tickers,
                selected_params,
                fold["ValidationStart"],
                fold["ValidationEnd"],
            )
            validation_benchmark_metrics = evaluate_benchmark_on_period(
                config,
                data,
                fold["ValidationStart"],
                fold["ValidationEnd"],
            )

            fold_rows.append(
                {
                    **selected_params,
                    "ATR_CAPS_ACTIVE": parameter_combination_uses_atr_caps(
                        selected_params,
                        config,
                    ),
                    "Fold": fold["Fold"],
                    "Train Start": fold["TrainStart"],
                    "Train End": fold["TrainEnd"],
                    "Validation Start": fold["ValidationStart"],
                    "Validation End": fold["ValidationEnd"],
                    "Training Score": training_metrics["Score"],
                    "Training CAGR": training_metrics["CAGR"],
                    "Training Sharpe Ratio": training_metrics["Sharpe Ratio"],
                    "Training Max Drawdown": training_metrics["Max Drawdown"],
                    "Validation Score": validation_metrics["Score"],
                    "Validation Final Value": validation_metrics["Final Value"],
                    "Validation Total Return": validation_metrics["Total Return"],
                    "Validation CAGR": validation_metrics["CAGR"],
                    "Validation Sharpe Ratio": validation_metrics["Sharpe Ratio"],
                    "Validation Max Drawdown": validation_metrics["Max Drawdown"],
                    "Validation Benchmark Ticker": config.MARKET_TICKER,
                    "Validation Benchmark Final Value": validation_benchmark_metrics[
                        "Final Value"
                    ],
                    "Validation Benchmark Total Return": validation_benchmark_metrics[
                        "Total Return"
                    ],
                    "Validation Benchmark CAGR": validation_benchmark_metrics["CAGR"],
                    "Validation Benchmark Sharpe Ratio": validation_benchmark_metrics[
                        "Sharpe Ratio"
                    ],
                    "Validation Benchmark Max Drawdown": validation_benchmark_metrics[
                        "Max Drawdown"
                    ],
                    "Validation Excess Total Return": (
                        validation_metrics["Total Return"]
                        - validation_benchmark_metrics["Total Return"]
                    ),
                    "Validation Excess CAGR": (
                        validation_metrics["CAGR"] - validation_benchmark_metrics["CAGR"]
                    ),
                    "Validation Number of Trades": validation_metrics["Number of Trades"],
                    "Validation Equity Rows": validation_metrics["Equity Rows"],
                }
            )

            print(
                f"Fold {fold['Fold']}: "
                f"train={fold['TrainStart'].date()} to {fold['TrainEnd'].date()} "
                f"valid={fold['ValidationStart'].date()} to "
                f"{fold['ValidationEnd'].date()} "
                f"train_score={training_metrics['Score']:.4f} "
                f"valid_score={validation_metrics['Score']:.4f}"
            )

        final_train_end = pd.Timestamp(config.FINAL_TEST_START_DATE)
        final_train_start = final_train_end - pd.DateOffset(
            years=config.WALK_FORWARD_TRAIN_YEARS
        )
        best_params, final_training_metrics, final_training_rows = (
            select_best_parameters_on_training_window(
                config,
                data,
                tickers,
                candidates,
                final_train_start,
                final_train_end,
                "FinalSelection",
                executor=executor,
            )
        )
        tuning_rows.extend(final_training_rows)
    finally:
        if executor is not None:
            executor.shutdown()

    print(
        "Final-test parameters selected on training window "
        f"{final_train_start.date()} to {final_train_end.date()} "
        f"with score={final_training_metrics['Score']:.4f}"
    )

    walk_forward_results = pd.DataFrame(fold_rows)
    avg_validation_score = walk_forward_results["Validation Score"].mean()
    avg_validation_cagr = walk_forward_results["Validation CAGR"].mean()
    avg_validation_drawdown = walk_forward_results[
        "Validation Max Drawdown"
    ].mean()
    print(
        "Walk-forward validation summary: "
        f"avg_score={avg_validation_score:.4f} "
        f"avg_cagr={avg_validation_cagr:.2%} "
        f"avg_dd={avg_validation_drawdown:.2%}"
    )

    tuning_results = pd.DataFrame(tuning_rows)
    tuning_results["Fold"] = tuning_results["Fold"].astype(str)
    tuning_results = tuning_results.sort_values(
        ["Fold", "Training Score"],
        ascending=[True, False],
    )
    walk_forward_results = walk_forward_results.sort_values(
        "Fold",
        ascending=True,
    )

    return best_params, tuning_results, walk_forward_results


def test_fold_parameters_on_final_period(config, data, tickers, walk_forward_results):
    rows = []

    if walk_forward_results.empty:
        return pd.DataFrame()

    parameter_columns = list(config.current_parameters().keys())
    final_benchmark_metrics = evaluate_benchmark_on_period(
        config,
        data,
        config.FINAL_TEST_START_DATE,
        config.FINAL_TEST_END_DATE,
    )

    for _, fold_row in walk_forward_results.iterrows():
        params = {
            column: fold_row[column]
            for column in parameter_columns
            if column in fold_row and pd.notna(fold_row[column])
        }

        metrics = evaluate_parameters_on_period(
            config,
            data,
            tickers,
            params,
            config.FINAL_TEST_START_DATE,
            config.FINAL_TEST_END_DATE,
        )

        rows.append(
            {
                "Fold": fold_row["Fold"],
                "Train Start": fold_row["Train Start"],
                "Train End": fold_row["Train End"],
                "Validation Start": fold_row["Validation Start"],
                "Validation End": fold_row["Validation End"],
                **params,
                "ATR_CAPS_ACTIVE": parameter_combination_uses_atr_caps(
                    params,
                    config,
                ),
                "Final Test Score": metrics["Score"],
                "Final Test Final Value": metrics["Final Value"],
                "Final Test Total Return": metrics["Total Return"],
                "Final Test CAGR": metrics["CAGR"],
                "Final Test Sharpe Ratio": metrics["Sharpe Ratio"],
                "Final Test Max Drawdown": metrics["Max Drawdown"],
                "Final Test Benchmark Ticker": config.MARKET_TICKER,
                "Final Test Benchmark Final Value": final_benchmark_metrics[
                    "Final Value"
                ],
                "Final Test Benchmark Total Return": final_benchmark_metrics[
                    "Total Return"
                ],
                "Final Test Benchmark CAGR": final_benchmark_metrics["CAGR"],
                "Final Test Benchmark Sharpe Ratio": final_benchmark_metrics[
                    "Sharpe Ratio"
                ],
                "Final Test Benchmark Max Drawdown": final_benchmark_metrics[
                    "Max Drawdown"
                ],
                "Final Test Excess Total Return": (
                    metrics["Total Return"] - final_benchmark_metrics["Total Return"]
                ),
                "Final Test Excess CAGR": (
                    metrics["CAGR"] - final_benchmark_metrics["CAGR"]
                ),
                "Final Test Number of Trades": metrics["Number of Trades"],
                "Final Test Equity Rows": metrics["Equity Rows"],
            }
        )

    return pd.DataFrame(rows)


test_fold_parameters_on_final_period.__test__ = False
