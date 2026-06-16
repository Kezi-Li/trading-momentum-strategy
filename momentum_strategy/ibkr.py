from pathlib import Path
import asyncio

import pandas as pd


ORDER_COLUMNS = [
    "SignalDate",
    "ExecutionTiming",
    "Ticker",
    "Action",
    "Shares",
    "Reason",
    "ReferenceClose",
    "EstimatedPriceWithSlippage",
]


def load_live_orders(orders_file):
    orders_file = Path(orders_file)

    if not orders_file.exists():
        raise FileNotFoundError(f"Live orders file not found: {orders_file}")

    orders = pd.read_csv(orders_file)

    missing_columns = [
        column for column in ["Ticker", "Action", "Shares"] if column not in orders
    ]
    if missing_columns:
        raise ValueError(f"{orders_file} is missing required columns: {missing_columns}")

    for column in ORDER_COLUMNS:
        if column not in orders.columns:
            orders[column] = pd.NA

    orders = orders[ORDER_COLUMNS].copy()
    orders["Ticker"] = orders["Ticker"].astype(str).str.upper().str.strip()
    orders["Action"] = orders["Action"].astype(str).str.upper().str.strip()
    orders["Shares"] = pd.to_numeric(orders["Shares"], errors="coerce")
    orders["ReferenceClose"] = pd.to_numeric(
        orders["ReferenceClose"],
        errors="coerce",
    )
    orders["EstimatedPriceWithSlippage"] = pd.to_numeric(
        orders["EstimatedPriceWithSlippage"],
        errors="coerce",
    )

    orders = orders[orders["Action"].isin(["BUY", "SELL"])]
    orders = orders.dropna(subset=["Ticker", "Shares"])
    orders = orders[orders["Shares"] > 0].copy()
    orders["Shares"] = orders["Shares"].round().astype(int)

    action_order = {"SELL": 0, "BUY": 1}
    orders["_ActionOrder"] = orders["Action"].map(action_order)
    orders = orders.sort_values(["_ActionOrder", "Ticker"]).drop(
        columns=["_ActionOrder"]
    )

    return orders.reset_index(drop=True)


def estimate_order_price(order_row):
    estimated_price = order_row.get("EstimatedPriceWithSlippage")
    reference_close = order_row.get("ReferenceClose")

    if pd.notna(estimated_price) and estimated_price > 0:
        return float(estimated_price)

    if pd.notna(reference_close) and reference_close > 0:
        return float(reference_close)

    return 0.0


def estimate_buy_notional(orders):
    total = 0.0

    for _, row in orders.iterrows():
        if row["Action"] != "BUY":
            continue

        total += row["Shares"] * estimate_order_price(row)

    return total


def import_ib_insync():
    try:
        asyncio.get_event_loop()
    except RuntimeError:
        asyncio.set_event_loop(asyncio.new_event_loop())

    try:
        from ib_insync import IB, LimitOrder, MarketOrder, Stock
    except ImportError as exc:
        raise ImportError(
            "ib_insync is required for IBKR order submission. "
            "Install it in this Python environment with: "
            "python -m pip install ib_insync"
        ) from exc

    return IB, LimitOrder, MarketOrder, Stock


def parse_float(value):
    try:
        return float(str(value).replace(",", ""))
    except (TypeError, ValueError):
        return None


def account_value(summary, account, tag, currency="USD"):
    for item in summary:
        if account and item.account != account:
            continue

        if item.tag != tag:
            continue

        if item.currency not in {currency, "BASE", ""}:
            continue

        value = parse_float(item.value)
        if value is not None:
            return value

    return None


def select_account(ib, requested_account=None):
    accounts = ib.managedAccounts()

    if requested_account:
        if requested_account not in accounts:
            raise ValueError(
                f"Requested account {requested_account} is not available. "
                f"Available accounts: {accounts}"
            )
        return requested_account

    if not accounts:
        raise ValueError("No IBKR accounts returned by TWS/IB Gateway.")

    return accounts[0]


def read_account_cash(ib, account):
    summary = ib.accountSummary()

    values = {
        "AvailableFunds": account_value(summary, account, "AvailableFunds"),
        "TotalCashValue": account_value(summary, account, "TotalCashValue"),
        "NetLiquidation": account_value(summary, account, "NetLiquidation"),
    }

    return values


def make_ib_order(order_row, order_type, outside_rth=False):
    _, LimitOrder, MarketOrder, _ = import_ib_insync()
    action = order_row["Action"]
    shares = int(order_row["Shares"])
    order_type = order_type.upper()

    if order_type == "MKT":
        order = MarketOrder(action, shares)
    elif order_type == "MOO":
        order = MarketOrder(action, shares)
        order.tif = "OPG"
    elif order_type == "LMT":
        limit_price = estimate_order_price(order_row)
        if limit_price <= 0:
            raise ValueError(
                f"Cannot create limit order for {order_row['Ticker']}; "
                "no valid estimated price was found."
            )
        order = LimitOrder(action, shares, round(limit_price, 2))
    else:
        raise ValueError("order_type must be MKT, MOO, or LMT.")

    order.outsideRth = outside_rth

    return order


def connect_ibkr(host, port, client_id, readonly=True):
    IB, _, _, _ = import_ib_insync()
    ib = IB()
    ib.connect(host, port, clientId=client_id, readonly=readonly)
    return ib


def build_stock_contract(ticker):
    _, _, _, Stock = import_ib_insync()
    return Stock(ticker, "SMART", "USD")


def preview_orders(orders, order_type):
    rows = []

    for _, order in orders.iterrows():
        rows.append(
            {
                "Ticker": order["Ticker"],
                "Action": order["Action"],
                "Shares": int(order["Shares"]),
                "OrderType": order_type.upper(),
                "EstimatedPrice": estimate_order_price(order),
                "EstimatedNotional": int(order["Shares"]) * estimate_order_price(order),
                "Reason": order["Reason"],
            }
        )

    return pd.DataFrame(rows)


def submit_orders_to_ibkr(
    ib,
    account,
    orders,
    order_type,
    outside_rth=False,
    what_if=False,
):
    submitted_rows = []

    for _, order_row in orders.iterrows():
        contract = build_stock_contract(order_row["Ticker"])
        ib.qualifyContracts(contract)

        order = make_ib_order(order_row, order_type, outside_rth=outside_rth)
        order.account = account
        order.whatIf = what_if

        trade = ib.placeOrder(contract, order)
        ib.sleep(0.5)

        submitted_rows.append(
            {
                "Ticker": order_row["Ticker"],
                "Action": order_row["Action"],
                "Shares": int(order_row["Shares"]),
                "OrderType": order.orderType,
                "TIF": order.tif,
                "WhatIf": what_if,
                "OrderId": getattr(trade.order, "orderId", pd.NA),
                "PermId": getattr(trade.order, "permId", pd.NA),
                "Status": getattr(trade.orderStatus, "status", pd.NA),
                "Reason": order_row["Reason"],
            }
        )

    return pd.DataFrame(submitted_rows)
