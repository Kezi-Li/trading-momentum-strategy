"""
Entry point for live trading signal generation.

Run:
    python live_trading_signals.py
"""

from pathlib import Path

from momentum_strategy.live import LiveConfig, run_live_signals
from strategy_settings import CONFIG


# Update this before each live run. It is the uninvested cash in the account.
ACCOUNT_CASH = 10_000.00

HOLDINGS_FILE = Path("live_trading/current_holdings.csv")
ACCOUNT_STATE_FILE = Path("live_trading/account_state.csv")
TRADE_LEDGER_FILE = Path("live_trading/trade_ledger.csv")
ACCOUNT_SUMMARY_FILE = Path("live_trading/account_summary.csv")
LIVE_ORDERS_FILE = Path("outputs/live_orders.csv")
LIVE_RANKINGS_FILE = Path("outputs/live_rankings.csv")
SELECTED_PARAMETERS_FILE = Path("outputs/selected_parameters.csv")


def make_live_config():
    return LiveConfig(
        ACCOUNT_CASH=ACCOUNT_CASH,
        HOLDINGS_FILE=HOLDINGS_FILE,
        ACCOUNT_STATE_FILE=ACCOUNT_STATE_FILE,
        TRADE_LEDGER_FILE=TRADE_LEDGER_FILE,
        ACCOUNT_SUMMARY_FILE=ACCOUNT_SUMMARY_FILE,
        LIVE_ORDERS_FILE=LIVE_ORDERS_FILE,
        LIVE_RANKINGS_FILE=LIVE_RANKINGS_FILE,
        SELECTED_PARAMETERS_FILE=SELECTED_PARAMETERS_FILE,
    )


def main():
    return run_live_signals(CONFIG, make_live_config())


if __name__ == "__main__":
    main()
