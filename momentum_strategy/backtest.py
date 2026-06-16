import pandas as pd

from .signals import (
    EXIT_DEBUG_COLUMNS,
    build_exit_debug,
    calculate_buy_shares,
    evaluate_rebalance_exit,
    get_buy_candidate_tickers,
    get_market_exposure,
    get_triggered_stop_order,
    is_rebalance_date,
    rank_stocks,
)


def mark_ticker_cooldown(config, cooldown_until_index, ticker, date_index):
    cooldown_days = int(config.COOLDOWN_DAYS)

    if cooldown_days <= 0:
        return

    cooldown_until_index[ticker] = max(
        cooldown_until_index.get(ticker, -1),
        date_index + cooldown_days,
    )


def is_ticker_in_cooldown(config, cooldown_until_index, ticker, date_index):
    if int(config.COOLDOWN_DAYS) <= 0:
        return False

    return date_index <= cooldown_until_index.get(ticker, -1)


def backtest(config, data, tickers, start_date, end_date):
    market_df = data[config.MARKET_TICKER]

    dates = market_df.loc[
        (market_df.index >= start_date) & (market_df.index < end_date)
    ].index

    if len(dates) == 0:
        raise ValueError("No benchmark dates found in the evaluated backtest period.")

    cash = config.INITIAL_CAPITAL
    positions = {}
    portfolio_values = []
    trades = []
    pending_rebalance = None
    cooldown_until_index = {}

    for i, date in enumerate(dates):
        if pending_rebalance is not None:
            sell_decisions = pending_rebalance["sell_decisions"]
            exposure = pending_rebalance["exposure"]
            signal_date = pending_rebalance["signal_date"]
            target_tickers = pending_rebalance["target_tickers"]

            for ticker, decision in list(sell_decisions.items()):
                if ticker not in positions:
                    continue

                df = data[ticker]

                if date not in df.index:
                    continue

                open_price = df.loc[date, "Open"]
                sell_price = open_price * (1 - config.SLIPPAGE)
                proceeds = positions[ticker]["shares"] * sell_price
                cash += proceeds

                trade = {
                    "Date": date,
                    "Ticker": ticker,
                    "Action": "SELL",
                    "Price": sell_price,
                    "Shares": positions[ticker]["shares"],
                    "Reason": decision["Reason"],
                    "SignalDate": signal_date,
                    "RawExitReason": decision.get("RawExitReason", decision["Reason"]),
                    "HoldingDays": decision.get("HoldingDays"),
                    "FailedFilterDays": decision.get("FailedFilterDays"),
                }
                for column in EXIT_DEBUG_COLUMNS:
                    trade[column] = decision.get(column)

                trades.append(trade)

                del positions[ticker]
                mark_ticker_cooldown(
                    config,
                    cooldown_until_index,
                    ticker,
                    i,
                )

            if exposure > 0:
                current_value = cash
                for ticker, pos in positions.items():
                    if date in data[ticker].index:
                        current_value += pos["shares"] * data[ticker].loc[date, "Open"]

                target_total_equity = current_value * exposure
                target_position_value = min(
                    current_value * config.MAX_POSITION_WEIGHT,
                    target_total_equity / config.MAX_HOLDINGS,
                )

                for ticker in list(target_tickers):
                    if len(positions) >= config.MAX_HOLDINGS:
                        break

                    if ticker in positions:
                        continue

                    if is_ticker_in_cooldown(
                        config,
                        cooldown_until_index,
                        ticker,
                        i,
                    ):
                        continue

                    if date not in data[ticker].index:
                        continue

                    df = data[ticker]
                    open_price = df.loc[date, "Open"]
                    atr_date = signal_date if signal_date in df.index else date
                    entry_atr = df.loc[atr_date, "ATR14"]
                    buy_price = open_price * (1 + config.SLIPPAGE)
                    shares = calculate_buy_shares(
                        config,
                        target_position_value,
                        buy_price,
                        cash,
                    )

                    if shares <= 0:
                        continue

                    cost = shares * buy_price
                    cash -= cost

                    positions[ticker] = {
                        "shares": shares,
                        "entry_price": buy_price,
                        "entry_atr": entry_atr,
                        "highest_close": open_price,
                        "entry_date": date,
                        "entry_index": i,
                        "failed_filter_days": 0,
                    }

                    trades.append({
                        "Date": date,
                        "Ticker": ticker,
                        "Action": "BUY",
                        "Price": buy_price,
                        "Shares": shares,
                        "Reason": "Top Rank",
                        "EntryATR": entry_atr,
                        "EntryDate": date,
                        "HoldingDays": 0,
                        "FailedFilterDays": 0,
                    })

            pending_rebalance = None

        if i == 0:
            portfolio_values.append({
                "Date": date,
                "PortfolioValue": cash,
                "Cash": cash,
                "NumPositions": len(positions),
            })
            continue

        for ticker, pos in list(positions.items()):
            df = data[ticker]

            if date not in df.index:
                continue

            row = df.loc[date]
            stop_order = get_triggered_stop_order(config, pos, row)

            if stop_order is not None:
                reason, sell_price, stop_price = stop_order
                proceeds = pos["shares"] * sell_price
                cash += proceeds

                exit_debug = build_exit_debug(
                    config,
                    data,
                    pd.DataFrame(),
                    ticker,
                    pos,
                    date,
                    date_index=i,
                    market_df=market_df,
                    failed_criteria=[f"Low <= {reason}"],
                )
                trade = {
                    "Date": date,
                    "Ticker": ticker,
                    "Action": "SELL",
                    "Price": sell_price,
                    "Shares": pos["shares"],
                    "Reason": reason,
                    "StopPrice": stop_price,
                    "FailedFilterDays": pos.get("failed_filter_days", 0),
                }
                for column in EXIT_DEBUG_COLUMNS:
                    trade[column] = exit_debug.get(column)

                trades.append(trade)

                del positions[ticker]
                mark_ticker_cooldown(
                    config,
                    cooldown_until_index,
                    ticker,
                    i,
                )

        # Today's close only updates future trailing-stop levels.
        for ticker, pos in list(positions.items()):
            df = data[ticker]

            if date not in df.index:
                continue

            close = df.loc[date, "Close"]
            positions[ticker]["highest_close"] = max(
                positions[ticker]["highest_close"],
                close,
            )

        if is_rebalance_date(config, date):
            exposure = get_market_exposure(config, market_df, date)
            scores = rank_stocks(config, data, tickers, market_df, date)

            if exposure <= 0:
                sell_decisions = {}
                for ticker, pos in positions.items():
                    if date not in data[ticker].index:
                        continue

                    exit_debug = build_exit_debug(
                        config,
                        data,
                        scores,
                        ticker,
                        pos,
                        date,
                        date_index=i,
                        market_df=market_df,
                        failed_criteria=["Market Weak"],
                    )
                    sell_decisions[ticker] = {
                        "ShouldSell": True,
                        "Reason": "Market Weak",
                        "RawExitReason": "Market Weak",
                        "BlockedReason": "",
                        "FailedFilterDays": pos.get("failed_filter_days", 0),
                        **exit_debug,
                    }
                target_tickers = []

            else:
                if not scores.empty:
                    target_tickers = get_buy_candidate_tickers(config, scores)
                else:
                    target_tickers = []

                sell_decisions = {}
                for ticker, pos in list(positions.items()):
                    decision = evaluate_rebalance_exit(
                        config,
                        data,
                        scores,
                        ticker,
                        pos,
                        date,
                        date_index=i,
                        market_df=market_df,
                    )
                    pos["failed_filter_days"] = decision["FailedFilterDays"]

                    if decision["ShouldSell"]:
                        sell_decisions[ticker] = decision

            pending_rebalance = {
                "signal_date": date,
                "exposure": exposure,
                "target_tickers": target_tickers,
                "sell_decisions": sell_decisions,
            }

        daily_value = cash
        for ticker, pos in positions.items():
            if date in data[ticker].index:
                daily_value += pos["shares"] * data[ticker].loc[date, "Close"]

        portfolio_values.append({
            "Date": date,
            "PortfolioValue": daily_value,
            "Cash": cash,
            "NumPositions": len(positions),
        })

    equity_curve = pd.DataFrame(portfolio_values).set_index("Date")
    trades_df = pd.DataFrame(trades)
    for column in [
        "RawExitReason",
        "BlockedReason",
        "FailedFilterDays",
        *EXIT_DEBUG_COLUMNS,
    ]:
        if column not in trades_df.columns:
            trades_df[column] = pd.NA

    return equity_curve, trades_df
