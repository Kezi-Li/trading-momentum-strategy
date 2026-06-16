"""
Read generated live orders and optionally submit them to IBKR TWS/IB Gateway.

Safe preview, no broker connection:
    python ibkr_submit_orders.py preview

Connect to paper TWS/Gateway and read cash, but do not place orders:
    python ibkr_submit_orders.py connect-preview

Submit what-if orders to IBKR:
    python ibkr_submit_orders.py what-if

Submit real orders; requires explicit confirmation:
    python ibkr_submit_orders.py submit --confirm-submit
"""

import argparse
from pathlib import Path

from momentum_strategy.ibkr import (
    connect_ibkr,
    estimate_buy_notional,
    load_live_orders,
    preview_orders,
    read_account_cash,
    select_account,
    submit_orders_to_ibkr,
)


DEFAULT_ORDERS_FILE = Path("outputs/live_orders.csv")
DEFAULT_PREVIEW_FILE = Path("outputs/ibkr_order_preview.csv")
DEFAULT_SUBMITTED_FILE = Path("outputs/ibkr_submitted_orders.csv")


def build_parser():
    parser = argparse.ArgumentParser(
        description="Preview or submit outputs/live_orders.csv through IBKR."
    )
    parser.add_argument(
        "mode",
        choices=["preview", "connect-preview", "what-if", "submit"],
        help="preview never connects; submit places real orders.",
    )
    parser.add_argument("--orders-file", type=Path, default=DEFAULT_ORDERS_FILE)
    parser.add_argument("--preview-file", type=Path, default=DEFAULT_PREVIEW_FILE)
    parser.add_argument("--submitted-file", type=Path, default=DEFAULT_SUBMITTED_FILE)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument(
        "--port",
        type=int,
        default=7497,
        help="Paper TWS usually uses 7497. Live TWS often uses 7496.",
    )
    parser.add_argument("--client-id", type=int, default=17)
    parser.add_argument("--account", default=None)
    parser.add_argument(
        "--order-type",
        choices=["MKT", "MOO", "LMT"],
        default="MKT",
        help="MKT=market, MOO=market-on-open using TIF OPG, LMT=limit at estimated price.",
    )
    parser.add_argument(
        "--outside-rth",
        action="store_true",
        help="Allow fills outside regular trading hours where supported.",
    )
    parser.add_argument(
        "--confirm-submit",
        action="store_true",
        help="Required with mode=submit to transmit real orders.",
    )
    parser.add_argument(
        "--skip-cash-check",
        action="store_true",
        help="Do not block buys when estimated notional exceeds AvailableFunds.",
    )

    return parser


def print_cash(cash_values):
    print("\n================ IBKR Account Cash ================")
    for key, value in cash_values.items():
        if value is None:
            print(f"{key}: unavailable")
        else:
            print(f"{key}: {value:,.2f}")


def main():
    args = build_parser().parse_args()
    orders = load_live_orders(args.orders_file)
    preview = preview_orders(orders, args.order_type)

    args.preview_file.parent.mkdir(parents=True, exist_ok=True)
    preview.to_csv(args.preview_file, index=False)

    print("\n================ Order Preview ================")
    if preview.empty:
        print("No valid BUY/SELL orders found.")
        return preview

    print(preview.to_string(index=False))
    print(f"\nSaved preview to {args.preview_file}")

    estimated_buy_notional = estimate_buy_notional(orders)
    print(f"Estimated buy notional: {estimated_buy_notional:,.2f}")

    if args.mode == "preview":
        print("\nPreview only. No IBKR connection was made.")
        return preview

    readonly = args.mode != "submit"
    ib = connect_ibkr(args.host, args.port, args.client_id, readonly=readonly)

    try:
        account = select_account(ib, args.account)
        print(f"\nConnected to IBKR account: {account}")

        cash_values = read_account_cash(ib, account)
        print_cash(cash_values)

        available_funds = cash_values.get("AvailableFunds")
        if (
            not args.skip_cash_check
            and available_funds is not None
            and estimated_buy_notional > available_funds
        ):
            raise ValueError(
                "Estimated BUY notional is greater than IBKR AvailableFunds. "
                "Reduce orders or use --skip-cash-check if you intentionally "
                "want to bypass this guard."
            )

        if args.mode == "connect-preview":
            print("\nConnected preview only. No orders were submitted.")
            return preview

        if args.mode == "submit" and not args.confirm_submit:
            raise ValueError(
                "Refusing to submit real orders without --confirm-submit."
            )

        what_if = args.mode == "what-if"
        submitted = submit_orders_to_ibkr(
            ib,
            account,
            orders,
            args.order_type,
            outside_rth=args.outside_rth,
            what_if=what_if,
        )

        args.submitted_file.parent.mkdir(parents=True, exist_ok=True)
        submitted.to_csv(args.submitted_file, index=False)

        print("\n================ IBKR Result ================")
        print(submitted.to_string(index=False))
        print(f"\nSaved result to {args.submitted_file}")

        if what_if:
            print("\nWhat-if mode only. Real orders were not transmitted.")
        else:
            print("\nOrders submitted. Review order status in TWS/IB Gateway.")

        return submitted

    finally:
        ib.disconnect()


if __name__ == "__main__":
    main()
