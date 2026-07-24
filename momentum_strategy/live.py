import datetime as dt
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import format_parameter_for_display
from .data import download_data
from .indicators import add_indicators
from .signals import (
    EXIT_DEBUG_COLUMNS,
    TRAILING_STOP_COLUMN,
    TRAILING_STOP_STATE_KEY,
    build_exit_debug,
    calculate_stop_prices,
    calculate_buy_shares,
    evaluate_rebalance_exit,
    get_buy_candidate_tickers,
    get_market_exposure,
    is_rebalance_date,
    rank_stocks,
)
from .universe import get_universe_tickers


@dataclass
class LiveConfig:
    ACCOUNT_CASH: float = 10_000.00
    HOLDINGS_FILE: Path = Path("live_trading/current_holdings.csv")
    ACCOUNT_STATE_FILE: Path = Path("live_trading/account_state.csv")
    TRADE_LEDGER_FILE: Path = Path("live_trading/trade_ledger.csv")
    ACCOUNT_SUMMARY_FILE: Path = Path("live_trading/account_summary.csv")
    LIVE_ORDERS_FILE: Path = Path("outputs/live_orders.csv")
    LIVE_RANKINGS_FILE: Path = Path("outputs/live_rankings.csv")
    SELECTED_PARAMETERS_FILE: Path = Path("outputs/selected_parameters.csv")


def create_holdings_template(live_config):
    live_config.HOLDINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
    template = pd.DataFrame(
        columns=[
            "Ticker",
            "Shares",
            "EntryPrice",
            "EntryATR",
            "EntryDate",
            "HighestClose",
            TRAILING_STOP_COLUMN,
            "LastPrice",
            "LastUpdated",
            "FailedFilterDays",
            "LastExitRawReason",
            "LastExitBlockedReason",
            "LastExitChecked",
        ]
    )
    template.to_csv(live_config.HOLDINGS_FILE, index=False)


def load_current_holdings(live_config):
    if not live_config.HOLDINGS_FILE.exists():
        create_holdings_template(live_config)
        print(
            f"Created {live_config.HOLDINGS_FILE}. No holdings loaded for this run; "
            "fill it with current positions before live use."
        )
        return pd.DataFrame(
            columns=[
                "Ticker",
                "Shares",
                "EntryPrice",
                "EntryATR",
                "EntryDate",
                "HighestClose",
                TRAILING_STOP_COLUMN,
                "FailedFilterDays",
            ]
        )

    holdings = pd.read_csv(live_config.HOLDINGS_FILE)

    required_columns = ["Ticker", "Shares", "EntryPrice", "HighestClose"]
    missing_columns = [
        column for column in required_columns if column not in holdings.columns
    ]

    if missing_columns:
        raise ValueError(
            f"{live_config.HOLDINGS_FILE} is missing required columns: "
            f"{missing_columns}"
        )

    if "EntryATR" not in holdings.columns:
        holdings["EntryATR"] = pd.NA
    if "EntryDate" not in holdings.columns:
        holdings["EntryDate"] = pd.NA
    if TRAILING_STOP_COLUMN not in holdings.columns:
        holdings[TRAILING_STOP_COLUMN] = pd.NA
    if "FailedFilterDays" not in holdings.columns:
        holdings["FailedFilterDays"] = 0

    holdings = holdings.dropna(subset=["Ticker"]).copy()
    holdings["Ticker"] = holdings["Ticker"].astype(str).str.upper().str.strip()

    raw_entry_dates = holdings["EntryDate"].astype("string").str.strip()
    parsed_entry_dates = pd.to_datetime(raw_entry_dates, errors="coerce")
    invalid_entry_dates = (
        raw_entry_dates.notna()
        & raw_entry_dates.ne("")
        & parsed_entry_dates.isna()
    )
    if invalid_entry_dates.any():
        invalid_tickers = ", ".join(
            holdings.loc[invalid_entry_dates, "Ticker"].tolist()
        )
        print(
            f"Warning: invalid EntryDate in {live_config.HOLDINGS_FILE} for "
            f"{invalid_tickers}; treating it as missing. Use YYYY-MM-DD."
        )
    holdings["EntryDate"] = parsed_entry_dates

    raw_trailing_stops = holdings[TRAILING_STOP_COLUMN].astype("string").str.strip()
    parsed_trailing_stops = pd.to_numeric(raw_trailing_stops, errors="coerce")
    invalid_trailing_stops = (
        raw_trailing_stops.notna()
        & raw_trailing_stops.ne("")
        & (parsed_trailing_stops.isna() | (parsed_trailing_stops <= 0))
    )
    if invalid_trailing_stops.any():
        invalid_tickers = ", ".join(
            holdings.loc[invalid_trailing_stops, "Ticker"].tolist()
        )
        raise ValueError(
            f"Invalid {TRAILING_STOP_COLUMN} in {live_config.HOLDINGS_FILE} "
            f"for {invalid_tickers}; use a positive price or leave it blank."
        )
    holdings[TRAILING_STOP_COLUMN] = parsed_trailing_stops

    for column in [
        "Shares",
        "EntryPrice",
        "EntryATR",
        "HighestClose",
        "FailedFilterDays",
    ]:
        holdings[column] = pd.to_numeric(holdings[column], errors="coerce")

    holdings = holdings.dropna(subset=["Shares", "EntryPrice", "HighestClose"])
    holdings["FailedFilterDays"] = holdings["FailedFilterDays"].fillna(0).astype(int)
    holdings = holdings[holdings["Shares"] > 0].copy()

    return holdings


def load_live_account_cash(live_config):
    if not live_config.ACCOUNT_STATE_FILE.exists():
        return live_config.ACCOUNT_CASH

    account_state = pd.read_csv(live_config.ACCOUNT_STATE_FILE)

    if account_state.empty or "Cash" not in account_state.columns:
        return live_config.ACCOUNT_CASH

    cash = pd.to_numeric(account_state.iloc[0]["Cash"], errors="coerce")

    if pd.isna(cash):
        return live_config.ACCOUNT_CASH

    return float(cash)


def normalize_date(value):
    timestamp = pd.Timestamp(value)

    if timestamp.tz is not None:
        timestamp = timestamp.tz_convert(None)

    return timestamp.normalize()


def load_latest_sell_dates(live_config):
    if not live_config.TRADE_LEDGER_FILE.exists():
        return {}

    ledger = pd.read_csv(live_config.TRADE_LEDGER_FILE)
    action_column = "Action" if "Action" in ledger.columns else "Type"
    required_columns = ["Date", action_column, "Ticker"]

    if ledger.empty or any(column not in ledger.columns for column in required_columns):
        return {}

    ledger = ledger.dropna(subset=required_columns).copy()
    ledger["Action"] = ledger[action_column].astype(str).str.upper().str.strip()
    ledger["Ticker"] = ledger["Ticker"].astype(str).str.upper().str.strip()
    ledger["Date"] = pd.to_datetime(ledger["Date"], errors="coerce")
    ledger = ledger.dropna(subset=["Date"])

    if ledger.empty:
        return {}

    ledger["_RowOrder"] = np.arange(len(ledger))
    latest_trades = (
        ledger.sort_values(["Ticker", "Date", "_RowOrder"])
        .groupby("Ticker", as_index=False)
        .tail(1)
    )
    latest_sells = latest_trades[latest_trades["Action"] == "SELL"]

    return {
        row["Ticker"]: normalize_date(row["Date"])
        for _, row in latest_sells.iterrows()
    }


def get_live_cooldown_tickers(
    strategy_config,
    market_df,
    latest_sell_dates,
    signal_date,
):
    cooldown_days = int(strategy_config.COOLDOWN_DAYS)

    if cooldown_days <= 0 or not latest_sell_dates:
        return set()

    signal_date = normalize_date(signal_date)
    trade_dates = pd.DatetimeIndex(
        [normalize_date(index_date) for index_date in market_df.index]
    )
    cooldown_tickers = set()

    for ticker, sell_date in latest_sell_dates.items():
        sell_date = normalize_date(sell_date)

        if sell_date >= signal_date:
            elapsed_to_signal = 0
        else:
            elapsed_to_signal = int(
                ((trade_dates > sell_date) & (trade_dates <= signal_date)).sum()
            )

        elapsed_to_next_open = elapsed_to_signal + 1

        if elapsed_to_next_open <= cooldown_days:
            cooldown_tickers.add(ticker)

    return cooldown_tickers


def holdings_to_positions(holdings):
    positions = {}

    for _, row in holdings.iterrows():
        positions[row["Ticker"]] = {
            "shares": float(row["Shares"]),
            "entry_price": float(row["EntryPrice"]),
            "entry_atr": float(row["EntryATR"]) if pd.notna(row["EntryATR"]) else np.nan,
            "entry_date": (
                row["EntryDate"]
                if "EntryDate" in row and pd.notna(row["EntryDate"])
                else pd.NA
            ),
            "highest_close": float(row["HighestClose"]),
            TRAILING_STOP_STATE_KEY: (
                float(row[TRAILING_STOP_COLUMN])
                if pd.notna(row[TRAILING_STOP_COLUMN])
                else np.nan
            ),
            "failed_filter_days": int(row["FailedFilterDays"])
            if "FailedFilterDays" in row and pd.notna(row["FailedFilterDays"])
            else 0,
        }

    return positions


def save_live_position_state(live_config, positions):
    """Persist live high-water marks and ratcheted trailing stops."""
    if not live_config.HOLDINGS_FILE.exists():
        return

    holdings = pd.read_csv(live_config.HOLDINGS_FILE)
    if holdings.empty or "Ticker" not in holdings.columns:
        return

    if "HighestClose" not in holdings.columns:
        holdings["HighestClose"] = pd.NA
    if TRAILING_STOP_COLUMN not in holdings.columns:
        holdings[TRAILING_STOP_COLUMN] = pd.NA

    holdings["Ticker"] = holdings["Ticker"].astype(str).str.upper().str.strip()

    for ticker, position in positions.items():
        mask = holdings["Ticker"] == ticker
        if not mask.any():
            continue

        highest_close = pd.to_numeric(
            position.get("highest_close"),
            errors="coerce",
        )
        trailing_stop = pd.to_numeric(
            position.get(TRAILING_STOP_STATE_KEY),
            errors="coerce",
        )
        if pd.notna(highest_close) and highest_close > 0:
            holdings.loc[mask, "HighestClose"] = float(highest_close)
        if pd.notna(trailing_stop) and trailing_stop > 0:
            holdings.loc[mask, TRAILING_STOP_COLUMN] = float(trailing_stop)

    holdings.to_csv(live_config.HOLDINGS_FILE, index=False)


def save_live_exit_state(live_config, positions, signal_date):
    if not live_config.HOLDINGS_FILE.exists():
        return

    holdings = pd.read_csv(live_config.HOLDINGS_FILE)
    if holdings.empty or "Ticker" not in holdings.columns:
        return

    for column, default in [
        ("FailedFilterDays", 0),
        ("LastExitRawReason", ""),
        ("LastExitBlockedReason", ""),
        ("LastExitChecked", ""),
    ]:
        if column not in holdings.columns:
            holdings[column] = default

    holdings["FailedFilterDays"] = (
        pd.to_numeric(holdings["FailedFilterDays"], errors="coerce")
        .fillna(0)
        .astype(int)
    )
    for column in ["LastExitRawReason", "LastExitBlockedReason", "LastExitChecked"]:
        holdings[column] = holdings[column].astype("string").fillna("")

    holdings["Ticker"] = holdings["Ticker"].astype(str).str.upper().str.strip()

    for ticker, position in positions.items():
        mask = holdings["Ticker"] == ticker
        if not mask.any():
            continue

        holdings.loc[mask, "FailedFilterDays"] = int(
            position.get("failed_filter_days", 0) or 0
        )
        holdings.loc[mask, "LastExitRawReason"] = position.get(
            "_last_exit_raw_reason",
            "",
        )
        holdings.loc[mask, "LastExitBlockedReason"] = position.get(
            "_last_exit_blocked_reason",
            "",
        )
        holdings.loc[mask, "LastExitChecked"] = (
            pd.Timestamp(signal_date).date().isoformat()
        )

    holdings.to_csv(live_config.HOLDINGS_FILE, index=False)


def load_live_selected_parameters(strategy_config, live_config):
    if not live_config.SELECTED_PARAMETERS_FILE.exists():
        print(
            f"Warning: {live_config.SELECTED_PARAMETERS_FILE} not found. "
            "Using parameter values from the strategy config."
        )
        return

    selected_parameters = pd.read_csv(live_config.SELECTED_PARAMETERS_FILE)

    if selected_parameters.empty:
        print(
            f"Warning: {live_config.SELECTED_PARAMETERS_FILE} is empty. "
            "Using parameter values from the strategy config."
        )
        return

    params = selected_parameters.iloc[0].dropna().to_dict()
    strategy_config.apply_parameters(params)

    print(f"Loaded selected parameters from {live_config.SELECTED_PARAMETERS_FILE}:")
    for key in params:
        print(
            f"  {key}: "
            f"{format_parameter_for_display(strategy_config, key)}"
        )


def get_download_end_date():
    # yfinance end dates are exclusive, so use tomorrow to include today's bar
    # when it is available after market close.
    return (dt.date.today() + dt.timedelta(days=1)).isoformat()


def get_latest_signal_date(strategy_config, data):
    market_df = data[strategy_config.MARKET_TICKER]
    return market_df.index.max()


def latest_available_price(data, ticker, signal_date, price_column):
    df = data.get(ticker)

    if df is None or signal_date not in df.index:
        return np.nan

    return float(df.loc[signal_date, price_column])


def estimate_portfolio_value(data, positions, cash, signal_date):
    portfolio_value = cash

    for ticker, position in positions.items():
        close = latest_available_price(data, ticker, signal_date, "Close")

        if np.isnan(close):
            continue

        portfolio_value += position["shares"] * close

    return portfolio_value


def generate_stop_orders(strategy_config, data, positions, signal_date):
    orders = []

    for ticker, position in positions.items():
        close = latest_available_price(data, ticker, signal_date, "Close")

        if np.isnan(close):
            continue

        highest_close = max(position["highest_close"], close)
        position_for_stop = {
            **position,
            "highest_close": highest_close,
        }
        signal_row = data[ticker].loc[signal_date]
        stop_prices = calculate_stop_prices(
            strategy_config,
            position_for_stop,
            signal_row,
            # This report is generated after signal_date has closed for
            # manual action on the next session, so signal-date ATR is the
            # prior-session ATR for the contemplated order.
            prior_atr=signal_row.get("ATR14", np.nan),
        )
        # Keep both values in the durable position state. The candidate stop
        # has already been ratcheted against any previously saved level.
        position["highest_close"] = highest_close
        position[TRAILING_STOP_STATE_KEY] = stop_prices["Trailing Stop"]

        stop_loss_triggered = close < stop_prices["Stop Loss"]
        trailing_stop_triggered = close < stop_prices["Trailing Stop"]

        stop_candidates = []

        if stop_loss_triggered:
            stop_candidates.append(("Stop Loss", stop_prices["Stop Loss"]))

        if trailing_stop_triggered:
            stop_candidates.append(("Trailing Stop", stop_prices["Trailing Stop"]))

        if stop_candidates:
            # Match the backtest: for a long position, the higher stop is hit first.
            reason, stop_price = max(stop_candidates, key=lambda item: item[1])
            exit_debug = build_exit_debug(
                strategy_config,
                data,
                pd.DataFrame(),
                ticker,
                position_for_stop,
                signal_date,
                market_df=data.get(strategy_config.MARKET_TICKER),
                failed_criteria=[f"Close < {reason}"],
            )
            order = {
                "SignalDate": signal_date,
                "ExecutionTiming": "Stop signal after close; review manually",
                "Ticker": ticker,
                "Action": "SELL",
                "Shares": position["shares"],
                "Reason": reason,
                "StopPrice": stop_price,
                "ReferenceClose": close,
                "EstimatedPriceWithSlippage": (
                    close * (1 - strategy_config.SLIPPAGE)
                ),
            }
            for column in EXIT_DEBUG_COLUMNS:
                order[column] = exit_debug.get(column)

            orders.append(order)

    return orders


def generate_rebalance_orders(
    strategy_config,
    live_config,
    data,
    tickers,
    positions,
    cash,
    signal_date,
    cooldown_tickers=None,
):
    cooldown_tickers = cooldown_tickers or set()
    market_df = data[strategy_config.MARKET_TICKER]
    exposure = get_market_exposure(strategy_config, market_df, signal_date)
    scores = rank_stocks(strategy_config, data, tickers, market_df, signal_date)
    if not scores.empty:
        scores["InCooldown"] = scores["Ticker"].isin(cooldown_tickers)

    live_config.LIVE_RANKINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
    scores.to_csv(live_config.LIVE_RANKINGS_FILE, index=False)

    orders = []

    if exposure <= 0:
        for ticker, position in positions.items():
            close = latest_available_price(data, ticker, signal_date, "Close")

            if np.isnan(close):
                continue

            exit_debug = build_exit_debug(
                strategy_config,
                data,
                scores,
                ticker,
                position,
                signal_date,
                market_df=market_df,
                failed_criteria=["Market Weak"],
            )
            position["_last_exit_raw_reason"] = "Market Weak"
            position["_last_exit_blocked_reason"] = ""
            order = {
                "SignalDate": signal_date,
                "ExecutionTiming": "Next trading day open",
                "Ticker": ticker,
                "Action": "SELL",
                "Shares": position["shares"],
                "Reason": "Market Weak",
                "RawExitReason": "Market Weak",
                "BlockedReason": "",
                "FailedFilterDays": position.get("failed_filter_days", 0),
                "ReferenceClose": close,
                "EstimatedPriceWithSlippage": (
                    close * (1 - strategy_config.SLIPPAGE)
                ),
            }
            for column in EXIT_DEBUG_COLUMNS:
                order[column] = exit_debug.get(column)

            orders.append(order)

        return orders, exposure, scores

    target_tickers = []
    if not scores.empty:
        target_tickers = get_buy_candidate_tickers(strategy_config, scores)

    sell_tickers = set()

    for ticker, position in positions.items():
        decision = evaluate_rebalance_exit(
            strategy_config,
            data,
            scores,
            ticker,
            position,
            signal_date,
            market_df=market_df,
        )
        position["failed_filter_days"] = decision["FailedFilterDays"]
        position["_last_exit_raw_reason"] = decision["RawExitReason"]
        position["_last_exit_blocked_reason"] = decision["BlockedReason"]

        if decision["ShouldSell"]:
            close = latest_available_price(data, ticker, signal_date, "Close")

            if np.isnan(close):
                continue

            sell_tickers.add(ticker)
            order = {
                "SignalDate": signal_date,
                "ExecutionTiming": "Next trading day open",
                "Ticker": ticker,
                "Action": "SELL",
                "Shares": position["shares"],
                "Reason": decision["Reason"],
                "RawExitReason": decision["RawExitReason"],
                "BlockedReason": decision["BlockedReason"],
                "FailedFilterDays": decision["FailedFilterDays"],
                "ReferenceClose": close,
                "EstimatedPriceWithSlippage": (
                    close * (1 - strategy_config.SLIPPAGE)
                ),
            }
            for column in EXIT_DEBUG_COLUMNS:
                order[column] = decision.get(column)

            orders.append(order)

    portfolio_value = estimate_portfolio_value(data, positions, cash, signal_date)
    estimated_sell_proceeds = sum(
        order["Shares"] * order["EstimatedPriceWithSlippage"]
        for order in orders
        if order["Action"] == "SELL"
    )
    available_cash = cash + estimated_sell_proceeds
    target_total_equity = portfolio_value * exposure
    target_position_value = min(
        portfolio_value * strategy_config.MAX_POSITION_WEIGHT,
        target_total_equity / strategy_config.MAX_HOLDINGS,
    )

    expected_positions_after_sells = set(positions) - sell_tickers

    for ticker in target_tickers:
        if len(expected_positions_after_sells) >= strategy_config.MAX_HOLDINGS:
            break

        if ticker in expected_positions_after_sells:
            continue

        if ticker in cooldown_tickers:
            continue

        close = latest_available_price(data, ticker, signal_date, "Close")

        if np.isnan(close) or close <= 0:
            continue

        estimated_buy_price = close * (1 + strategy_config.SLIPPAGE)
        entry_atr = data[ticker].loc[signal_date, "ATR14"]
        shares = calculate_buy_shares(
            strategy_config,
            target_position_value,
            estimated_buy_price,
            available_cash,
        )

        if shares <= 0:
            continue

        available_cash -= shares * estimated_buy_price

        orders.append(
            {
                "SignalDate": signal_date,
                "ExecutionTiming": "Next trading day open",
                "Ticker": ticker,
                "Action": "BUY",
                "Shares": shares,
                "Reason": "Top Rank",
                "EntryATR": entry_atr,
                "ReferenceClose": close,
                "EstimatedPriceWithSlippage": estimated_buy_price,
            }
        )
        expected_positions_after_sells.add(ticker)

    return orders, exposure, scores


def merge_orders(stop_orders, rebalance_orders):
    merged_orders = []
    sold_tickers = set()

    for order in stop_orders:
        merged_orders.append(order)

        if order["Action"] == "SELL":
            sold_tickers.add(order["Ticker"])

    for order in rebalance_orders:
        if order["Action"] == "SELL" and order["Ticker"] in sold_tickers:
            continue

        merged_orders.append(order)

    return merged_orders


def run_live_signals(strategy_config, live_config):
    if strategy_config.RUN_PARAMETER_TUNING:
        print(
            "Note: live trading does not rerun parameter tuning. "
            f"It will load {live_config.SELECTED_PARAMETERS_FILE} when available."
        )

    load_live_selected_parameters(strategy_config, live_config)

    universe_tickers = get_universe_tickers(strategy_config)
    holdings = load_current_holdings(live_config)
    positions = holdings_to_positions(holdings)
    account_cash = load_live_account_cash(live_config)
    latest_sell_dates = load_latest_sell_dates(live_config)

    download_end_date = get_download_end_date()

    print("Downloading latest data...")
    print(f"Universe: {strategy_config.UNIVERSE} ({len(universe_tickers)} tickers)")
    print(
        f"Data download period: "
        f"{strategy_config.DATA_START_DATE} to {download_end_date}"
    )

    data = download_data(
        strategy_config,
        universe_tickers,
        strategy_config.DATA_START_DATE,
        download_end_date,
    )
    data = add_indicators(data)

    signal_date = get_latest_signal_date(strategy_config, data)
    signal_weekday = signal_date.day_name()
    portfolio_value = estimate_portfolio_value(
        data,
        positions,
        account_cash,
        signal_date,
    )
    cooldown_tickers = get_live_cooldown_tickers(
        strategy_config,
        data[strategy_config.MARKET_TICKER],
        latest_sell_dates,
        signal_date,
    )

    print(f"Latest signal date: {signal_date.date()} ({signal_weekday})")
    print(f"Tracked cash: {account_cash:,.2f}")
    print(f"Estimated portfolio value: {portfolio_value:,.2f}")
    print(f"Current holdings loaded: {len(positions)}")
    print(
        "Max deployable exposure from position caps: "
        f"{min(1.0, strategy_config.MAX_HOLDINGS * strategy_config.MAX_POSITION_WEIGHT):.0%}"
    )
    if int(strategy_config.COOLDOWN_DAYS) > 0:
        if cooldown_tickers:
            tickers_text = ", ".join(sorted(cooldown_tickers))
            print(
                "Cooldown blocks new buys for "
                f"{strategy_config.COOLDOWN_DAYS} trading days after a sell: "
                f"{tickers_text}"
            )
        else:
            print(
                "Cooldown active: no recently sold tickers are blocked from new buys."
            )

    stop_orders = generate_stop_orders(
        strategy_config,
        data,
        positions,
        signal_date,
    )
    # This must run every signal session, not only scheduled rebalance days.
    save_live_position_state(live_config, positions)
    rebalance_orders = []

    if is_rebalance_date(strategy_config, signal_date):
        rebalance_orders, exposure, scores = generate_rebalance_orders(
            strategy_config,
            live_config,
            data,
            universe_tickers,
            positions,
            account_cash,
            signal_date,
            cooldown_tickers,
        )
        save_live_exit_state(live_config, positions, signal_date)
        print(f"Market exposure target: {exposure:.0%}")
        print(f"Saved latest rankings to {live_config.LIVE_RANKINGS_FILE}")
    else:
        print(
            "No scheduled rebalance today. "
            f"Current schedule: {strategy_config.REBALANCE_FREQUENCY}."
        )

    orders = merge_orders(stop_orders, rebalance_orders)
    orders_df = pd.DataFrame(orders)

    if orders_df.empty:
        orders_df = pd.DataFrame(
            columns=[
                "SignalDate",
                "ExecutionTiming",
                "Ticker",
                "Action",
                "Shares",
                "Reason",
                "EntryATR",
                "StopPrice",
                "RawExitReason",
                "BlockedReason",
                "FailedFilterDays",
                *EXIT_DEBUG_COLUMNS,
                "ReferenceClose",
                "EstimatedPriceWithSlippage",
            ]
        )

    for column in [
        "RawExitReason",
        "BlockedReason",
        "FailedFilterDays",
        *EXIT_DEBUG_COLUMNS,
    ]:
        if column not in orders_df.columns:
            orders_df[column] = pd.NA

    orders_df = orders_df.sort_values(["Action", "Ticker"]).reset_index(drop=True)
    live_config.LIVE_ORDERS_FILE.parent.mkdir(parents=True, exist_ok=True)
    orders_df.to_csv(live_config.LIVE_ORDERS_FILE, index=False)

    print(f"Saved live orders to {live_config.LIVE_ORDERS_FILE}")
    print("\nOrders to review:")
    print(orders_df)

    return orders_df
