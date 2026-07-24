import datetime as dt

import pandas as pd
import yfinance as yf

from .signals import TRAILING_STOP_COLUMN


HOLDING_COLUMNS = [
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

HOLDING_TEXT_COLUMNS = [
    "Ticker",
    "EntryDate",
    "LastUpdated",
    "LastExitRawReason",
    "LastExitBlockedReason",
    "LastExitChecked",
]

ACCOUNT_STATE_COLUMNS = [
    "Cash",
    "TotalDeposits",
    "TotalWithdrawals",
    "RealizedPnL",
    "LastUpdated",
]

LEDGER_COLUMNS = [
    "Date",
    "Type",
    "Ticker",
    "Shares",
    "Price",
    "Fee",
    "CashChange",
    "RealizedPnL",
    "CashAfter",
    "Note",
]


def today_string():
    return dt.date.today().isoformat()


def normalize_record_date(value):
    if value is None:
        return today_string()

    if isinstance(value, pd.Timestamp):
        if pd.isna(value):
            raise ValueError("Date must be a valid date in YYYY-MM-DD format.")
        value = value.date()
    elif isinstance(value, dt.datetime):
        value = value.date()

    if isinstance(value, dt.date):
        return value.isoformat()

    raw_value = str(value).strip()
    try:
        return dt.date.fromisoformat(raw_value).isoformat()
    except ValueError as exc:
        raise ValueError(
            f"Invalid date {raw_value!r}; use a real date in YYYY-MM-DD format."
        ) from exc


def normalize_ticker(ticker):
    return str(ticker).upper().strip()


def ensure_live_files(live_config):
    live_config.HOLDINGS_FILE.parent.mkdir(parents=True, exist_ok=True)

    if not live_config.HOLDINGS_FILE.exists():
        pd.DataFrame(columns=HOLDING_COLUMNS).to_csv(
            live_config.HOLDINGS_FILE,
            index=False,
        )

    if not live_config.ACCOUNT_STATE_FILE.exists():
        pd.DataFrame(
            [
                {
                    "Cash": 0.0,
                    "TotalDeposits": 0.0,
                    "TotalWithdrawals": 0.0,
                    "RealizedPnL": 0.0,
                    "LastUpdated": "",
                }
            ],
            columns=ACCOUNT_STATE_COLUMNS,
        ).to_csv(live_config.ACCOUNT_STATE_FILE, index=False)

    if not live_config.TRADE_LEDGER_FILE.exists():
        pd.DataFrame(columns=LEDGER_COLUMNS).to_csv(
            live_config.TRADE_LEDGER_FILE,
            index=False,
        )


def load_holdings(live_config):
    ensure_live_files(live_config)
    holdings = pd.read_csv(live_config.HOLDINGS_FILE)

    for column in HOLDING_COLUMNS:
        if column not in holdings.columns:
            holdings[column] = pd.NA

    holdings = holdings[HOLDING_COLUMNS].copy()
    holdings = holdings.dropna(subset=["Ticker"])
    holdings["Ticker"] = holdings["Ticker"].map(normalize_ticker)

    for column in HOLDING_TEXT_COLUMNS:
        holdings[column] = holdings[column].astype("object")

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
        TRAILING_STOP_COLUMN,
        "LastPrice",
        "FailedFilterDays",
    ]:
        holdings[column] = pd.to_numeric(holdings[column], errors="coerce")

    holdings["LastPrice"] = holdings["LastPrice"].fillna(holdings["EntryPrice"])
    holdings["FailedFilterDays"] = holdings["FailedFilterDays"].fillna(0).astype(int)
    holdings = holdings.dropna(subset=["Shares", "EntryPrice", "HighestClose"])
    holdings = holdings[holdings["Shares"] > 0].copy()

    return holdings.reset_index(drop=True)


def save_holdings(live_config, holdings):
    live_config.HOLDINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
    holdings = holdings.copy()

    for column in HOLDING_COLUMNS:
        if column not in holdings.columns:
            holdings[column] = pd.NA

    holdings = holdings[HOLDING_COLUMNS]
    holdings.to_csv(live_config.HOLDINGS_FILE, index=False)


def load_account_state(live_config):
    ensure_live_files(live_config)
    state = pd.read_csv(live_config.ACCOUNT_STATE_FILE)

    if state.empty:
        state = pd.DataFrame(columns=ACCOUNT_STATE_COLUMNS)
        state.loc[0] = [0.0, 0.0, 0.0, 0.0, ""]

    for column in ACCOUNT_STATE_COLUMNS:
        if column not in state.columns:
            state[column] = 0.0 if column != "LastUpdated" else ""

    state = state[ACCOUNT_STATE_COLUMNS].copy()

    for column in ["Cash", "TotalDeposits", "TotalWithdrawals", "RealizedPnL"]:
        state[column] = pd.to_numeric(state[column], errors="coerce").fillna(0.0)

    return state.iloc[0].to_dict()


def save_account_state(live_config, state):
    live_config.ACCOUNT_STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([state], columns=ACCOUNT_STATE_COLUMNS).to_csv(
        live_config.ACCOUNT_STATE_FILE,
        index=False,
    )


def append_ledger(live_config, row):
    ensure_live_files(live_config)
    ledger = pd.read_csv(live_config.TRADE_LEDGER_FILE)

    for column in LEDGER_COLUMNS:
        if column not in ledger.columns:
            ledger[column] = pd.NA

    row = {column: row.get(column, pd.NA) for column in LEDGER_COLUMNS}
    new_row = pd.DataFrame([row], columns=LEDGER_COLUMNS)
    if ledger.empty:
        ledger = new_row
    else:
        ledger = pd.concat([ledger[LEDGER_COLUMNS], new_row], ignore_index=True)
    ledger.to_csv(live_config.TRADE_LEDGER_FILE, index=False)


def record_cash(live_config, transaction_type, amount, date=None, note=""):
    if amount <= 0:
        raise ValueError("Cash amount must be positive.")

    transaction_type = transaction_type.upper()
    if transaction_type not in {"DEPOSIT", "WITHDRAW"}:
        raise ValueError("Cash transaction type must be DEPOSIT or WITHDRAW.")

    date = normalize_record_date(date)
    state = load_account_state(live_config)

    if transaction_type == "DEPOSIT":
        cash_change = amount
        state["Cash"] += amount
        state["TotalDeposits"] += amount
    else:
        cash_change = -amount
        state["Cash"] -= amount
        state["TotalWithdrawals"] += amount

    state["LastUpdated"] = date
    save_account_state(live_config, state)

    append_ledger(
        live_config,
        {
            "Date": date,
            "Type": transaction_type,
            "Ticker": "",
            "Shares": 0.0,
            "Price": 0.0,
            "Fee": 0.0,
            "CashChange": cash_change,
            "RealizedPnL": 0.0,
            "CashAfter": state["Cash"],
            "Note": note,
        },
    )

    return build_account_summary(live_config)


def record_trade(
    live_config,
    action,
    ticker,
    shares,
    price,
    fee=0.0,
    date=None,
    note="",
    entry_atr=None,
):
    action = action.upper()
    ticker = normalize_ticker(ticker)

    if action not in {"BUY", "SELL"}:
        raise ValueError("Trade action must be BUY or SELL.")

    if shares <= 0:
        raise ValueError("Shares must be positive.")

    if price <= 0:
        raise ValueError("Price must be positive.")

    if fee < 0:
        raise ValueError("Fee cannot be negative.")

    date = normalize_record_date(date)
    entry_atr = pd.to_numeric(entry_atr, errors="coerce")

    holdings = load_holdings(live_config)
    state = load_account_state(live_config)
    match = holdings["Ticker"] == ticker
    realized_pnl = 0.0

    if action == "BUY":
        trade_cost = shares * price + fee
        state["Cash"] -= trade_cost

        if match.any():
            idx = holdings.index[match][0]
            old_shares = float(holdings.loc[idx, "Shares"])
            old_entry_price = float(holdings.loc[idx, "EntryPrice"])
            new_shares = old_shares + shares
            new_cost_basis = old_shares * old_entry_price + shares * price + fee
            old_entry_atr = holdings.loc[idx, "EntryATR"]

            if pd.notna(old_entry_atr) and pd.notna(entry_atr):
                new_entry_atr = (
                    old_shares * float(old_entry_atr) + shares * float(entry_atr)
                ) / new_shares
            elif pd.notna(old_entry_atr):
                new_entry_atr = float(old_entry_atr)
            else:
                new_entry_atr = entry_atr

            holdings.loc[idx, "Shares"] = new_shares
            holdings.loc[idx, "EntryPrice"] = new_cost_basis / new_shares
            holdings.loc[idx, "EntryATR"] = new_entry_atr
            if pd.isna(holdings.loc[idx, "EntryDate"]):
                holdings.loc[idx, "EntryDate"] = date
            holdings.loc[idx, "HighestClose"] = max(
                float(holdings.loc[idx, "HighestClose"]),
                price,
            )
            holdings.loc[idx, "LastPrice"] = price
            holdings.loc[idx, "LastUpdated"] = date
            holdings.loc[idx, "FailedFilterDays"] = 0
            holdings.loc[idx, "LastExitRawReason"] = ""
            holdings.loc[idx, "LastExitBlockedReason"] = ""
            holdings.loc[idx, "LastExitChecked"] = ""
        else:
            holdings = pd.concat(
                [
                    holdings,
                    pd.DataFrame(
                        [
                            {
                                "Ticker": ticker,
                                "Shares": shares,
                                "EntryPrice": (shares * price + fee) / shares,
                                "EntryATR": entry_atr,
                                "EntryDate": date,
                                "HighestClose": price,
                                TRAILING_STOP_COLUMN: pd.NA,
                                "LastPrice": price,
                                "LastUpdated": date,
                                "FailedFilterDays": 0,
                                "LastExitRawReason": "",
                                "LastExitBlockedReason": "",
                                "LastExitChecked": "",
                            }
                        ],
                        columns=HOLDING_COLUMNS,
                    ),
                ],
                ignore_index=True,
            )

        cash_change = -trade_cost

    else:
        if not match.any():
            raise ValueError(f"Cannot sell {ticker}; it is not in current holdings.")

        idx = holdings.index[match][0]
        old_shares = float(holdings.loc[idx, "Shares"])

        if shares > old_shares:
            raise ValueError(
                f"Cannot sell {shares} shares of {ticker}; only {old_shares} held."
            )

        entry_price = float(holdings.loc[idx, "EntryPrice"])
        proceeds = shares * price - fee
        realized_pnl = (price - entry_price) * shares - fee

        state["Cash"] += proceeds
        state["RealizedPnL"] += realized_pnl

        remaining_shares = old_shares - shares
        if remaining_shares <= 1e-9:
            holdings = holdings[~match].copy()
        else:
            holdings.loc[idx, "Shares"] = remaining_shares
            holdings.loc[idx, "LastPrice"] = price
            holdings.loc[idx, "LastUpdated"] = date

        cash_change = proceeds

    state["LastUpdated"] = date
    save_holdings(live_config, holdings)
    save_account_state(live_config, state)

    append_ledger(
        live_config,
        {
            "Date": date,
            "Type": action,
            "Ticker": ticker,
            "Shares": shares,
            "Price": price,
            "Fee": fee,
            "CashChange": cash_change,
            "RealizedPnL": realized_pnl,
            "CashAfter": state["Cash"],
            "Note": note,
        },
    )

    return build_account_summary(live_config)


def download_latest_prices(tickers):
    if not tickers:
        return {}

    tickers = sorted(set(tickers))
    raw = yf.download(
        tickers,
        period="5d",
        auto_adjust=True,
        group_by="ticker",
        progress=False,
    )

    prices = {}
    if len(tickers) == 1:
        close = raw["Close"].dropna()
        if not close.empty:
            prices[tickers[0]] = float(close.iloc[-1])
        return prices

    for ticker in tickers:
        try:
            close = raw[ticker]["Close"].dropna()
        except Exception:
            continue

        if not close.empty:
            prices[ticker] = float(close.iloc[-1])

    return prices


def build_account_summary(live_config, download_prices=False):
    holdings = load_holdings(live_config)
    state = load_account_state(live_config)

    latest_prices = {}
    if download_prices and not holdings.empty:
        latest_prices = download_latest_prices(holdings["Ticker"].tolist())

    holdings_changed = False
    holding_rows = []
    for idx, row in holdings.iterrows():
        ticker = row["Ticker"]
        shares = float(row["Shares"])
        entry_price = float(row["EntryPrice"])
        entry_atr = row["EntryATR"]
        highest_close = float(row["HighestClose"])
        fallback_price = row["LastPrice"]
        if pd.isna(fallback_price):
            fallback_price = entry_price

        last_price = latest_prices.get(ticker, float(fallback_price))
        if ticker in latest_prices:
            highest_close = max(highest_close, last_price)
            holdings.loc[idx, "LastPrice"] = last_price
            holdings.loc[idx, "HighestClose"] = highest_close
            holdings.loc[idx, "LastUpdated"] = today_string()
            holdings_changed = True

        cost_basis = shares * entry_price
        market_value = shares * last_price
        unrealized_pnl = market_value - cost_basis
        unrealized_return_pct = (
            unrealized_pnl / cost_basis if cost_basis != 0 else 0.0
        )

        holding_rows.append(
            {
                "Ticker": ticker,
                "Shares": shares,
                "EntryPrice": entry_price,
                "EntryATR": entry_atr,
                "HighestClose": highest_close,
                TRAILING_STOP_COLUMN: row[TRAILING_STOP_COLUMN],
                "LastPrice": last_price,
                "CostBasis": cost_basis,
                "MarketValue": market_value,
                "UnrealizedPnL": unrealized_pnl,
                "UnrealizedReturnPct": unrealized_return_pct,
            }
        )

    if holdings_changed:
        save_holdings(live_config, holdings)

    holdings_summary = pd.DataFrame(holding_rows)
    market_value = (
        float(holdings_summary["MarketValue"].sum())
        if not holdings_summary.empty
        else 0.0
    )
    unrealized_pnl = (
        float(holdings_summary["UnrealizedPnL"].sum())
        if not holdings_summary.empty
        else 0.0
    )
    portfolio_value = state["Cash"] + market_value
    net_contributions = state["TotalDeposits"] - state["TotalWithdrawals"]
    total_pnl = portfolio_value - net_contributions
    total_return_pct = (
        total_pnl / net_contributions if net_contributions != 0 else 0.0
    )

    account_summary = pd.DataFrame(
        [
            {
                "Cash": state["Cash"],
                "MarketValue": market_value,
                "PortfolioValue": portfolio_value,
                "TotalDeposits": state["TotalDeposits"],
                "TotalWithdrawals": state["TotalWithdrawals"],
                "NetContributions": net_contributions,
                "RealizedPnL": state["RealizedPnL"],
                "UnrealizedPnL": unrealized_pnl,
                "TotalPnL": total_pnl,
                "TotalReturnPct": total_return_pct,
                "LastUpdated": state["LastUpdated"],
            }
        ]
    )

    live_config.ACCOUNT_SUMMARY_FILE.parent.mkdir(parents=True, exist_ok=True)
    account_summary.to_csv(live_config.ACCOUNT_SUMMARY_FILE, index=False)

    return account_summary, holdings_summary
