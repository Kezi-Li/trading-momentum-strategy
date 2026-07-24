"""
Record real live-trading fills and cash movements.

Examples:
    python record_live_trade.py deposit 5000
    python record_live_trade.py buy AAPL 10 190.50
    python record_live_trade.py sell AAPL 5 205.25
    python record_live_trade.py summary --download-prices
"""

import argparse

import pandas as pd

from live_trading_signals import make_live_config
from momentum_strategy.config import (
    atr_percentage_caps_are_active,
    format_parameter_for_display,
)
from momentum_strategy.trade_journal import (
    build_account_summary,
    load_holdings,
    record_cash,
    record_trade,
    save_holdings,
)
from momentum_strategy.signals import (
    TRAILING_STOP_COLUMN,
    TRAILING_STOP_STATE_KEY,
    calculate_stop_prices,
)
from momentum_strategy.tuning import load_selected_parameters
from strategy_settings import CONFIG


def money_format(value):
    return f"{value:,.2f}"


def shares_format(value):
    return f"{value:,.6f}"


def pct_format(value):
    return f"{value:.2%}"


def lookup_ticker_value(file_path, ticker, value_column):
    if not file_path.exists():
        return None

    data = pd.read_csv(file_path)
    if "Ticker" not in data.columns or value_column not in data.columns:
        return None

    ticker = str(ticker).upper().strip()
    tickers = data["Ticker"].astype(str).str.upper().str.strip()
    matches = data[tickers == ticker]

    if matches.empty:
        return None

    value = pd.to_numeric(matches.iloc[0][value_column], errors="coerce")
    if pd.isna(value) or value <= 0:
        return None

    return float(value)


def infer_entry_atr(live_config, ticker, explicit_entry_atr=None):
    explicit_entry_atr = pd.to_numeric(explicit_entry_atr, errors="coerce")
    if pd.notna(explicit_entry_atr) and explicit_entry_atr > 0:
        return float(explicit_entry_atr), "command line"

    lookups = [
        (live_config.LIVE_RANKINGS_FILE, "ATR14"),
        (live_config.LIVE_ORDERS_FILE, "EntryATR"),
    ]

    for file_path, value_column in lookups:
        entry_atr = lookup_ticker_value(file_path, ticker, value_column)
        if entry_atr is not None:
            return entry_atr, f"{file_path} {value_column}"

    return None, None


def load_current_atr_values(live_config):
    if live_config is None or not live_config.LIVE_RANKINGS_FILE.exists():
        return {}

    rankings = pd.read_csv(live_config.LIVE_RANKINGS_FILE)
    if "Ticker" not in rankings.columns or "ATR14" not in rankings.columns:
        return {}

    rankings = rankings.copy()
    rankings["Ticker"] = rankings["Ticker"].astype(str).str.upper().str.strip()
    rankings["ATR14"] = pd.to_numeric(rankings["ATR14"], errors="coerce")
    rankings = rankings.dropna(subset=["Ticker", "ATR14"])
    rankings = rankings[rankings["ATR14"] > 0]

    return dict(zip(rankings["Ticker"], rankings["ATR14"]))


def build_stop_order_summary(holdings_summary, live_config=None):
    stop_orders = holdings_summary.copy()
    current_atr_values = load_current_atr_values(live_config)
    caps_active = atr_percentage_caps_are_active(CONFIG)

    stop_orders["StopATRMultiplier"] = CONFIG.STOP_ATR_MULTIPLIER
    stop_orders["TrailingATRMultiplier"] = CONFIG.TRAILING_ATR_MULTIPLIER
    stop_orders["ATRPercentageCapsActive"] = caps_active
    stop_orders["MaxStopLossPct"] = (
        CONFIG.MAX_STOP_LOSS_PCT if caps_active else pd.NA
    )
    stop_orders["MaxTrailingStopPct"] = (
        CONFIG.MAX_TRAILING_STOP_PCT if caps_active else pd.NA
    )
    stop_orders["StopMode"] = CONFIG.STOP_MODE

    for idx, row in stop_orders.iterrows():
        ticker = str(row["Ticker"]).upper().strip()
        current_atr = current_atr_values.get(ticker, row.get("EntryATR"))
        stop_orders.loc[idx, "CurrentATR"] = current_atr

        position = {
            "entry_price": row["EntryPrice"],
            "entry_atr": row.get("EntryATR"),
            "highest_close": row["HighestClose"],
            TRAILING_STOP_STATE_KEY: row.get(TRAILING_STOP_COLUMN),
        }
        current_atr = pd.to_numeric(current_atr, errors="coerce")
        atr_row = pd.Series({"ATR14": current_atr}) if pd.notna(current_atr) else None
        stop_prices = calculate_stop_prices(
            CONFIG,
            position,
            atr_row,
            # CurrentATR is from the latest completed close and the summary
            # is for the following session.
            prior_atr=current_atr,
        )
        stop_orders.loc[idx, "StopLossPrice"] = stop_prices["Stop Loss"]
        stop_orders.loc[idx, "TrailingStopPrice"] = stop_prices["Trailing Stop"]

    stop_orders["SuggestedStopPrice"] = stop_orders[
        ["StopLossPrice", "TrailingStopPrice"]
    ].max(axis=1)
    stop_orders["DistanceToStopPct"] = (
        stop_orders["LastPrice"] - stop_orders["SuggestedStopPrice"]
    ) / stop_orders["LastPrice"]
    stop_orders["OrderType"] = "STP"
    stop_orders["Action"] = "SELL"

    return stop_orders


def persist_trailing_stop_prices(live_config, stop_orders):
    """Save ratcheted stop levels displayed by the manual-order summary."""
    if live_config is None or stop_orders.empty:
        return

    holdings = load_holdings(live_config)
    if holdings.empty:
        return

    for _, row in stop_orders.iterrows():
        ticker = str(row["Ticker"]).upper().strip()
        stop_price = pd.to_numeric(row.get(TRAILING_STOP_COLUMN), errors="coerce")
        if pd.isna(stop_price) or stop_price <= 0:
            continue

        mask = holdings["Ticker"] == ticker
        if not mask.any():
            continue

        idx = holdings.index[mask][0]
        previous_stop = pd.to_numeric(
            holdings.loc[idx, TRAILING_STOP_COLUMN],
            errors="coerce",
        )
        effective_stop = (
            max(float(previous_stop), float(stop_price))
            if pd.notna(previous_stop) and previous_stop > 0
            else float(stop_price)
        )
        holdings.loc[idx, TRAILING_STOP_COLUMN] = effective_stop

    save_holdings(live_config, holdings)


def print_stop_parameter_summary():
    print("\n================ Stop Parameters ================")
    print(f"Use ATR Stops: {CONFIG.USE_ATR_STOPS}")
    print(f"Stop Mode: {CONFIG.STOP_MODE}")
    print(f"Stop ATR Multiplier: {CONFIG.STOP_ATR_MULTIPLIER:g}")
    print(f"Trailing ATR Multiplier: {CONFIG.TRAILING_ATR_MULTIPLIER:g}")
    print(
        "Max Stop Loss: "
        + format_parameter_for_display(
            CONFIG,
            "MAX_STOP_LOSS_PCT",
            f"{CONFIG.MAX_STOP_LOSS_PCT:.2%}",
        )
    )
    print(
        "Max Trailing Stop: "
        + format_parameter_for_display(
            CONFIG,
            "MAX_TRAILING_STOP_PCT",
            f"{CONFIG.MAX_TRAILING_STOP_PCT:.2%}",
        )
    )
    print(f"Fallback Stop Loss: {CONFIG.STOP_LOSS_PCT:.2%}")
    print(f"Fallback Trailing Stop: {CONFIG.TRAILING_STOP_PCT:.2%}")
    print("Current ATR Source: outputs/live_rankings.csv, fallback to EntryATR")


def print_summary(account_summary, holdings_summary, live_config=None):
    account = account_summary.iloc[0]

    print("\n================ Account Summary ================")
    print(f"Cash: {account['Cash']:,.2f}")
    print(f"Market Value: {account['MarketValue']:,.2f}")
    print(f"Portfolio Value: {account['PortfolioValue']:,.2f}")
    print(f"Net Contributions: {account['NetContributions']:,.2f}")
    print(f"Realized P&L: {account['RealizedPnL']:,.2f}")
    print(f"Unrealized P&L: {account['UnrealizedPnL']:,.2f}")
    print(f"Total P&L: {account['TotalPnL']:,.2f}")
    print(f"Total Return: {account['TotalReturnPct']:.2%}")

    if account["Cash"] < 0:
        print(
            "\nWarning: tracked cash is negative. "
            "If you added cash, record it with the deposit command."
        )

    print("\n================ Holdings ================")
    if holdings_summary.empty:
        print("No current holdings.")
    else:
        display_columns = [
            "Ticker",
            "Shares",
            "EntryPrice",
            "EntryATR",
            "HighestClose",
            TRAILING_STOP_COLUMN,
            "LastPrice",
            "CostBasis",
            "MarketValue",
            "UnrealizedPnL",
            "UnrealizedReturnPct",
        ]
        print(
            holdings_summary[display_columns].to_string(
                index=False,
                formatters={
                    "Shares": shares_format,
                    "EntryPrice": money_format,
                    "EntryATR": money_format,
                    "HighestClose": money_format,
                    TRAILING_STOP_COLUMN: money_format,
                    "LastPrice": money_format,
                    "CostBasis": money_format,
                    "MarketValue": money_format,
                    "UnrealizedPnL": money_format,
                    "UnrealizedReturnPct": pct_format,
                },
            )
        )

        print_stop_parameter_summary()

        print("\n================ Stop Orders To Set ================")
        stop_orders = build_stop_order_summary(holdings_summary, live_config)
        persist_trailing_stop_prices(live_config, stop_orders)
        stop_columns = [
            "Ticker",
            "Action",
            "Shares",
            "EntryATR",
            "CurrentATR",
            "StopLossPrice",
            "TrailingStopPrice",
            "SuggestedStopPrice",
            "DistanceToStopPct",
        ]
        print(
            stop_orders[stop_columns].to_string(
                index=False,
                formatters={
                    "Shares": shares_format,
                    "EntryATR": money_format,
                    "CurrentATR": money_format,
                    "StopLossPrice": money_format,
                    "TrailingStopPrice": money_format,
                    "SuggestedStopPrice": money_format,
                    "DistanceToStopPct": pct_format,
                },
            )
        )
        print(
            "\nSuggestedStopPrice uses the higher of the stop-loss and trailing-stop "
            "levels for a long position."
        )


def add_common_trade_args(parser):
    parser.add_argument("ticker")
    parser.add_argument("shares", type=float)
    parser.add_argument("price", type=float)
    parser.add_argument("--fee", type=float, default=0.0)
    parser.add_argument("--date", default=None)
    parser.add_argument("--note", default="")
    parser.add_argument(
        "--entry-atr",
        type=float,
        default=None,
        help="Optional ATR14 value at entry; used for ATR-based stops on buys.",
    )


def build_parser():
    parser = argparse.ArgumentParser(
        description="Update live holdings, cash, and P&L from real trades."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    buy_parser = subparsers.add_parser("buy", help="Record a buy fill.")
    add_common_trade_args(buy_parser)

    sell_parser = subparsers.add_parser("sell", help="Record a sell fill.")
    add_common_trade_args(sell_parser)

    deposit_parser = subparsers.add_parser("deposit", help="Record new cash.")
    deposit_parser.add_argument("amount", type=float)
    deposit_parser.add_argument("--date", default=None)
    deposit_parser.add_argument("--note", default="")

    withdraw_parser = subparsers.add_parser("withdraw", help="Record cash removed.")
    withdraw_parser.add_argument("amount", type=float)
    withdraw_parser.add_argument("--date", default=None)
    withdraw_parser.add_argument("--note", default="")

    summary_parser = subparsers.add_parser("summary", help="Show account summary.")
    summary_parser.add_argument(
        "--download-prices",
        action="store_true",
        help="Download latest prices from Yahoo Finance for current holdings.",
    )

    return parser


def main():
    args = build_parser().parse_args()
    live_config = make_live_config()
    load_selected_parameters(CONFIG, live_config.SELECTED_PARAMETERS_FILE)

    if args.command == "buy":
        entry_atr, entry_atr_source = infer_entry_atr(
            live_config,
            args.ticker,
            args.entry_atr,
        )
        if entry_atr_source is not None:
            print(f"Using EntryATR {entry_atr:.6f} from {entry_atr_source}.")
        else:
            print(
                "Warning: no EntryATR was found for this buy. "
                "Run live_trading_signals.py first or pass --entry-atr."
            )

        account_summary, holdings_summary = record_trade(
            live_config,
            "BUY",
            args.ticker,
            args.shares,
            args.price,
            fee=args.fee,
            date=args.date,
            note=args.note,
            entry_atr=entry_atr,
        )
    elif args.command == "sell":
        account_summary, holdings_summary = record_trade(
            live_config,
            "SELL",
            args.ticker,
            args.shares,
            args.price,
            fee=args.fee,
            date=args.date,
            note=args.note,
        )
    elif args.command == "deposit":
        account_summary, holdings_summary = record_cash(
            live_config,
            "DEPOSIT",
            args.amount,
            date=args.date,
            note=args.note,
        )
    elif args.command == "withdraw":
        account_summary, holdings_summary = record_cash(
            live_config,
            "WITHDRAW",
            args.amount,
            date=args.date,
            note=args.note,
        )
    else:
        account_summary, holdings_summary = build_account_summary(
            live_config,
            download_prices=args.download_prices,
        )

    print_summary(account_summary, holdings_summary, live_config)
    print(f"\nUpdated: {live_config.HOLDINGS_FILE}")
    print(f"Updated: {live_config.ACCOUNT_STATE_FILE}")
    print(f"Updated: {live_config.TRADE_LEDGER_FILE}")
    print(f"Updated: {live_config.ACCOUNT_SUMMARY_FILE}")


if __name__ == "__main__":
    main()
