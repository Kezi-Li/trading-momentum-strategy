"""
Backward-compatible entry point for the modular momentum strategy package.

Run the full backtest workflow:
    python backtest_momentum_strategy.py

Most implementation code now lives in momentum_strategy/ so it can be tested
and reused by the live-trading signal script.
"""

from dataclasses import fields

from momentum_strategy.backtest import backtest as _backtest
from momentum_strategy.config import StrategyConfig
from momentum_strategy.data import download_data as _download_data
from momentum_strategy.indicators import add_indicators, compute_atr, compute_rsi
from momentum_strategy.performance import (
    benchmark_performance as _benchmark_performance,
    calculate_performance as _calculate_performance,
    run_strategy_period as _run_strategy_period,
)
from momentum_strategy.plotting import plot_results as _plot_results
from momentum_strategy.runner import run_backtest
from momentum_strategy.signals import (
    calculate_buy_shares as _calculate_buy_shares,
    get_market_exposure as _get_market_exposure,
    get_triggered_stop_order as _get_triggered_stop_order,
    is_rebalance_date as _is_rebalance_date,
    rank_stocks as _rank_stocks,
)
from momentum_strategy.tuning import (
    build_training_row,
    evaluate_parameters_on_period as _evaluate_parameters_on_period,
    evaluate_training_candidate as _evaluate_training_candidate,
    get_tuning_mp_context,
    get_tuning_worker_count as _get_tuning_worker_count,
    iter_parameter_grid,
    iter_tuning_candidates as _iter_tuning_candidates,
    load_selected_parameters as _load_selected_parameters,
    make_walk_forward_folds as _make_walk_forward_folds,
    parameter_score,
    select_best_parameters_on_training_window as _select_best_parameters_on_training_window,
    test_fold_parameters_on_final_period as _test_fold_parameters_on_final_period,
    tune_parameters as _tune_parameters,
)
from momentum_strategy.universe import (
    get_backtest_universe as _get_backtest_universe,
    read_html_tables,
    to_yahoo_symbol,
)
from strategy_settings import CONFIG


def _sync_module_globals():
    for field in fields(StrategyConfig):
        globals()[field.name] = getattr(CONFIG, field.name)


_sync_module_globals()


def get_universe_tickers():
    return _get_backtest_universe(
        CONFIG,
        CONFIG.DATA_START_DATE,
        CONFIG.END_DATE,
    )


def is_rebalance_date(date):
    return _is_rebalance_date(CONFIG, date)


def calculate_buy_shares(target_position_value, buy_price, available_cash):
    return _calculate_buy_shares(
        CONFIG,
        target_position_value,
        buy_price,
        available_cash,
    )


def get_triggered_stop_order(position, row):
    return _get_triggered_stop_order(CONFIG, position, row)


def download_data(tickers, start, end):
    return _download_data(CONFIG, tickers, start, end)


def get_market_exposure(market_df, date):
    return _get_market_exposure(CONFIG, market_df, date)


def rank_stocks(data, tickers, market_df, date):
    return _rank_stocks(CONFIG, data, tickers, market_df, date)


def backtest(data, tickers, start_date, end_date):
    return _backtest(CONFIG, data, tickers, start_date, end_date)


def calculate_performance(equity_curve):
    return _calculate_performance(equity_curve, CONFIG.INITIAL_CAPITAL)


def benchmark_performance(data, ticker, start_date, end_date):
    return _benchmark_performance(CONFIG, data, ticker, start_date, end_date)


def run_strategy_period(data, tickers, start_date, end_date):
    return _run_strategy_period(CONFIG, data, tickers, start_date, end_date)


def iter_tuning_candidates():
    return _iter_tuning_candidates(CONFIG)


def apply_parameters(params):
    CONFIG.apply_parameters(params)
    _sync_module_globals()


def get_current_parameters():
    return CONFIG.current_parameters()


def load_selected_parameters(file_path=SELECTED_PARAMETERS_FILE):
    params = _load_selected_parameters(CONFIG, file_path)
    _sync_module_globals()
    return params


def evaluate_parameters_on_period(data, tickers, params, start_date, end_date):
    return _evaluate_parameters_on_period(
        CONFIG,
        data,
        tickers,
        params,
        start_date,
        end_date,
    )


def make_walk_forward_folds(data):
    return _make_walk_forward_folds(CONFIG, data)


def get_tuning_worker_count(candidate_count):
    return _get_tuning_worker_count(CONFIG, candidate_count)


def evaluate_training_candidate(data, tickers, task):
    return _evaluate_training_candidate(CONFIG, data, tickers, task)


def select_best_parameters_on_training_window(
    data,
    tickers,
    candidates,
    train_start,
    train_end,
    fold_label,
    executor=None,
):
    return _select_best_parameters_on_training_window(
        CONFIG,
        data,
        tickers,
        candidates,
        train_start,
        train_end,
        fold_label,
        executor=executor,
    )


def tune_parameters(data, tickers):
    return _tune_parameters(CONFIG, data, tickers)


def test_fold_parameters_on_final_period(data, tickers, walk_forward_results):
    return _test_fold_parameters_on_final_period(
        CONFIG,
        data,
        tickers,
        walk_forward_results,
    )


def plot_results(equity_curve, benchmark_df, drawdown):
    return _plot_results(CONFIG, equity_curve, benchmark_df, drawdown)


def main():
    result = run_backtest(CONFIG)
    _sync_module_globals()
    return result


if __name__ == "__main__":
    main()
