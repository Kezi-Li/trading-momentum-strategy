import numpy as np
import pandas as pd

from .data import get_reference_session_dates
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


class StalePriceError(ValueError):
    """Raised when a held position has been unpriceable for too long."""


def valid_price(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return False

    return np.isfinite(value) and value > 0


def row_on_date(data, ticker, date):
    df = data.get(ticker)
    if df is None or date not in df.index:
        return None

    row = df.loc[date]
    if isinstance(row, pd.DataFrame):
        row = row.iloc[-1]
    return row


def price_on_date(data, ticker, date, column):
    row = row_on_date(data, ticker, date)
    if row is None or column not in row.index:
        return None

    value = row[column]
    return float(value) if valid_price(value) else None


def last_valid_value_before(data, ticker, date, column):
    df = data.get(ticker)
    if df is None or column not in df.columns:
        return np.nan

    values = pd.to_numeric(df.loc[df.index < date, column], errors="coerce")
    values = values[np.isfinite(values) & (values > 0)]
    if values.empty:
        return np.nan
    return float(values.iloc[-1])


def position_value_at_open(data, ticker, position, date):
    open_price = price_on_date(data, ticker, date, "Open")
    if open_price is not None:
        return position["shares"] * open_price

    mark_price = position.get("last_mark_price", position.get("entry_price"))
    if not valid_price(mark_price):
        raise StalePriceError(
            f"Cannot value held position {ticker} on {date.date()}: "
            "no valid open or prior mark."
        )
    return position["shares"] * float(mark_price)


def update_position_mark(config, data, ticker, position, date):
    close_price = price_on_date(data, ticker, date, "Close")
    row = row_on_date(data, ticker, date)
    stop_quote_complete = bool(
        row is not None
        and valid_price(row.get("Open", np.nan))
        and valid_price(row.get("High", np.nan))
        and valid_price(row.get("Low", np.nan))
        and close_price is not None
    )

    if stop_quote_complete:
        position["last_mark_price"] = close_price
        position["last_mark_date"] = date
        position["stale_price_sessions"] = 0
        return close_price, False

    stale_sessions = int(position.get("stale_price_sessions", 0) or 0) + 1
    position["stale_price_sessions"] = stale_sessions
    # A valid close is still the best end-of-day mark, even when an incomplete
    # bar makes the session unusable for stop/ATR simulation. Such a partial
    # quote remains flagged and counts toward the fail-closed threshold.
    if close_price is not None:
        position["last_mark_price"] = close_price
        position["last_mark_date"] = date
        mark_price = close_price
    else:
        mark_price = position.get("last_mark_price", position.get("entry_price"))
    max_stale_sessions = int(getattr(config, "MAX_STALE_PRICE_SESSIONS", 5))

    if max_stale_sessions < 0:
        raise ValueError("MAX_STALE_PRICE_SESSIONS cannot be negative.")

    if not valid_price(mark_price):
        raise StalePriceError(
            f"Cannot value held position {ticker} on {date.date()}: "
            "no valid close or prior mark."
        )

    if stale_sessions > max_stale_sessions:
        raise StalePriceError(
            f"Held position {ticker} has incomplete stop/mark data for "
            f"{stale_sessions} consecutive reference sessions as of "
            f"{date.date()} (limit: "
            f"{max_stale_sessions}). Resolve the halt, delisting, symbol "
            "change, or data-vendor gap before trusting this backtest."
        )

    return float(mark_price), True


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
    if (
        str(config.UNIVERSE).strip().upper() != "CUSTOM"
        and not hasattr(tickers, "tickers_as_of")
    ):
        raise ValueError(
            "Historical index backtests require a date-aware point-in-time "
            "universe. Build it with get_backtest_universe(); current "
            "constituents cannot be used as a historical ticker list."
        )

    market_df = data[config.MARKET_TICKER]

    dates = get_reference_session_dates(
        config,
        data,
        start_date,
        end_date,
    )

    if len(dates) == 0:
        raise ValueError("No benchmark dates found in the evaluated backtest period.")

    cash = config.INITIAL_CAPITAL
    positions = {}
    portfolio_values = []
    trades = []
    pending_rebalance = None
    deferred_sell_decisions = {}
    cooldown_until_index = {}

    for i, date in enumerate(dates):
        if price_on_date(data, config.MARKET_TICKER, date, "Close") is None:
            raise StalePriceError(
                f"Required benchmark {config.MARKET_TICKER} has no valid close "
                f"on reference session {date.date()}. The session "
                "cannot be removed or treated as a market-weak signal; repair "
                "the market data before running this backtest."
            )

        exposure = None
        signal_date = None
        target_tickers = []

        if pending_rebalance is not None:
            sell_decisions = pending_rebalance["sell_decisions"]
            exposure = pending_rebalance["exposure"]
            signal_date = pending_rebalance["signal_date"]
            target_tickers = pending_rebalance["target_tickers"]

            for ticker, decision in sell_decisions.items():
                if ticker in positions and ticker not in deferred_sell_decisions:
                    deferred_sell_decisions[ticker] = {
                        "decision": decision,
                        "signal_date": signal_date,
                    }

        # A missing quote cannot be treated as a fill. Keep the sell pending
        # and execute it at the first later session with a valid opening price.
        for ticker, pending_sell in list(deferred_sell_decisions.items()):
            if ticker not in positions:
                del deferred_sell_decisions[ticker]
                continue

            open_price = price_on_date(data, ticker, date, "Open")
            if open_price is None:
                continue

            decision = pending_sell["decision"]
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
                "SignalDate": pending_sell["signal_date"],
                "RawExitReason": decision.get("RawExitReason", decision["Reason"]),
                "HoldingDays": decision.get("HoldingDays"),
                "FailedFilterDays": decision.get("FailedFilterDays"),
            }
            for column in EXIT_DEBUG_COLUMNS:
                trade[column] = decision.get(column)

            trades.append(trade)
            del positions[ticker]
            del deferred_sell_decisions[ticker]
            mark_ticker_cooldown(
                config,
                cooldown_until_index,
                ticker,
                i,
            )

        if pending_rebalance is not None:
            if exposure is not None and exposure > 0:
                current_value = cash
                for ticker, pos in positions.items():
                    current_value += position_value_at_open(
                        data,
                        ticker,
                        pos,
                        date,
                    )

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

                    open_price = price_on_date(data, ticker, date, "Open")
                    if open_price is None:
                        continue

                    signal_row = row_on_date(data, ticker, signal_date)
                    entry_atr = (
                        signal_row.get("ATR14", np.nan)
                        if signal_row is not None
                        else np.nan
                    )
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
                        "last_mark_price": buy_price,
                        "last_mark_date": date,
                        "stale_price_sessions": 0,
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
                "NumStalePositions": 0,
                "StalePositions": "",
            })
            continue

        for ticker, pos in list(positions.items()):
            row = row_on_date(data, ticker, date)
            if (
                row is None
                or not valid_price(row.get("Open", np.nan))
                or not valid_price(row.get("Low", np.nan))
            ):
                continue

            # The session-t low can only be tested against a stop whose ATR
            # was known before session t opened.
            prior_atr = row.get("ATR14_Prior", np.nan)
            if not valid_price(prior_atr):
                prior_atr = last_valid_value_before(
                    data,
                    ticker,
                    date,
                    "ATR14",
                )
            stop_order = get_triggered_stop_order(
                config,
                pos,
                row,
                prior_atr=prior_atr,
            )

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
                deferred_sell_decisions.pop(ticker, None)
                mark_ticker_cooldown(
                    config,
                    cooldown_until_index,
                    ticker,
                    i,
                )

        # Today's close only updates future trailing-stop levels.
        for ticker, pos in list(positions.items()):
            close = price_on_date(data, ticker, date, "Close")
            if close is None:
                continue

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
                    # A missing vendor row is not a failed strategy filter.
                    # Carry the mark and wait for valid data instead of
                    # incrementing confirmation counters or fabricating an
                    # exit signal.
                    if price_on_date(data, ticker, date, "Close") is None:
                        continue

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
        stale_tickers = []
        for ticker, pos in positions.items():
            mark_price, is_stale = update_position_mark(
                config,
                data,
                ticker,
                pos,
                date,
            )
            daily_value += pos["shares"] * mark_price
            if is_stale:
                stale_tickers.append(ticker)

        portfolio_values.append({
            "Date": date,
            "PortfolioValue": daily_value,
            "Cash": cash,
            "NumPositions": len(positions),
            "NumStalePositions": len(stale_tickers),
            "StalePositions": ";".join(sorted(stale_tickers)),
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
