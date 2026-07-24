import numpy as np
import pandas as pd


FILTER_EXIT_REASONS = {"Failed Filter", "Rank Dropped"}
TRAILING_STOP_STATE_KEY = "trailing_stop_price"
TRAILING_STOP_COLUMN = "TrailingStopPrice"

EXIT_DEBUG_COLUMNS = [
    "FailedCriteria",
    "RankAtExit",
    "ScoreAtExit",
    "Close",
    "MA20",
    "MA50",
    "RSI14",
    "RS20",
    "UnrealizedReturnPct",
    "HoldingDays",
]

RANKING_FILTER_COLUMNS = [
    "Close",
    "MA20",
    "MA50",
    "MA200",
    "R20",
    "R60",
    "R120",
    "RVOL5",
    "ATR_Pct",
    "RSI14",
    "AvgDollarVol20",
]


def is_rebalance_date(config, date):
    frequency = config.REBALANCE_FREQUENCY.upper().strip()

    if frequency == "DAILY":
        return True

    if frequency == "WEEKLY":
        return date.weekday() == config.REBALANCE_WEEKDAY

    raise ValueError(
        f"Unknown REBALANCE_FREQUENCY={config.REBALANCE_FREQUENCY}. "
        "Use DAILY or WEEKLY."
    )


def calculate_buy_shares(config, target_position_value, buy_price, available_cash):
    if buy_price <= 0:
        return 0.0

    max_position_shares = target_position_value / buy_price
    max_cash_shares = available_cash / buy_price
    shares = min(max_position_shares, max_cash_shares)

    if not config.ALLOW_FRACTIONAL_SHARES:
        shares = np.floor(shares)

    return float(shares)


def get_buy_candidate_tickers(config, scores):
    if scores.empty:
        return []

    if config.AUTO_FILL_COOLDOWN_SLOTS:
        return scores["Ticker"].tolist()

    return scores.head(config.MAX_HOLDINGS)["Ticker"].tolist()


def is_valid_price(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return False

    return np.isfinite(value) and value > 0


def row_value(row, column):
    if row is None:
        return np.nan

    return row.get(column, np.nan)


def get_position_atr(position, row=None, prior_atr=None):
    """Return entry ATR and the ATR that is valid for the stop decision.

    ``prior_atr`` is intentionally explicit: callers checking a stop during
    session t should pass the ATR calculated through session t-1.  If it is
    omitted, only ``ATR14_Prior`` is read from ``row``; silently falling back
    to the current session's ATR would introduce look-ahead bias.
    """
    entry_atr = position.get("entry_atr", np.nan)
    stop_atr = (
        prior_atr
        if prior_atr is not None
        else row_value(row, "ATR14_Prior")
    )

    if is_valid_price(entry_atr):
        return (
            float(entry_atr),
            float(stop_atr) if is_valid_price(stop_atr) else float(entry_atr),
        )

    if is_valid_price(stop_atr):
        return float(stop_atr), float(stop_atr)

    return np.nan, np.nan


def get_sell_rank_threshold(config):
    return int(getattr(config, "SELL_RANK_THRESHOLD", 20))


def calculate_percentage_stop_prices(config, position):
    stop_loss_price = position["entry_price"] * (1 - config.STOP_LOSS_PCT)
    trailing_stop_price = position["highest_close"] * (1 - config.TRAILING_STOP_PCT)

    return {
        "Stop Loss": stop_loss_price,
        "Trailing Stop": trailing_stop_price,
    }


def calculate_atr_stop_prices(config, position, row=None, prior_atr=None):
    entry_atr, stop_atr = get_position_atr(
        position,
        row,
        prior_atr=prior_atr,
    )

    if not is_valid_price(entry_atr) or not is_valid_price(stop_atr):
        return calculate_percentage_stop_prices(config, position)

    stop_loss_price = (
        position["entry_price"] - config.STOP_ATR_MULTIPLIER * entry_atr
    )
    trailing_stop_price = (
        position["highest_close"] - config.TRAILING_ATR_MULTIPLIER * stop_atr
    )

    if config.STOP_MODE.upper() == "ATR_CAPPED":
        max_stop_loss_price = position["entry_price"] * (1 - config.MAX_STOP_LOSS_PCT)
        max_trailing_stop_price = position["highest_close"] * (
            1 - config.MAX_TRAILING_STOP_PCT
        )
        stop_loss_price = max(stop_loss_price, max_stop_loss_price)
        trailing_stop_price = max(trailing_stop_price, max_trailing_stop_price)

    return {
        "Stop Loss": stop_loss_price,
        "Trailing Stop": trailing_stop_price,
    }


def combine_stop_price(mode, percent_price, atr_price):
    mode = mode.upper()

    if mode in {"ATR_ONLY", "ATR_CAPPED"}:
        return atr_price

    if mode == "WIDER":
        # For a long position, the lower stop gives the trade more room.
        return min(percent_price, atr_price)

    if mode == "TIGHTER":
        # For a long position, the higher stop exits sooner.
        return max(percent_price, atr_price)

    raise ValueError(
        f"Unknown STOP_MODE={mode}. Use ATR_ONLY, ATR_CAPPED, WIDER, or TIGHTER."
    )


def calculate_stop_prices(
    config,
    position,
    row=None,
    prior_atr=None,
    previous_trailing_stop=None,
):
    """Calculate long stop prices using only explicitly available inputs.

    When a previous trailing-stop value is supplied (or stored on the
    position), the returned trailing stop is ratcheted: it can rise but can
    never decrease.
    """
    percent_prices = calculate_percentage_stop_prices(config, position)

    if not config.USE_ATR_STOPS:
        stop_prices = percent_prices
    else:
        atr_prices = calculate_atr_stop_prices(
            config,
            position,
            row,
            prior_atr=prior_atr,
        )

        stop_prices = {
            reason: combine_stop_price(
                config.STOP_MODE,
                percent_prices[reason],
                atr_prices[reason],
            )
            for reason in percent_prices
        }

    if previous_trailing_stop is None:
        previous_trailing_stop = position.get(TRAILING_STOP_STATE_KEY, np.nan)

    if is_valid_price(previous_trailing_stop):
        stop_prices["Trailing Stop"] = max(
            stop_prices["Trailing Stop"],
            float(previous_trailing_stop),
        )

    return stop_prices


def get_triggered_stop_order(
    config,
    position,
    row,
    prior_atr=None,
    previous_trailing_stop=None,
):
    stop_candidates = []
    stop_prices = calculate_stop_prices(
        config,
        position,
        row,
        prior_atr=prior_atr,
        previous_trailing_stop=previous_trailing_stop,
    )

    stop_loss_price = stop_prices["Stop Loss"]
    trailing_stop_price = stop_prices["Trailing Stop"]

    # The backtest passes a mutable position dictionary. Persisting the level
    # here guarantees that the next session cannot loosen the trailing stop.
    position[TRAILING_STOP_STATE_KEY] = trailing_stop_price

    if row["Low"] <= stop_loss_price:
        stop_candidates.append(("Stop Loss", stop_loss_price))

    if row["Low"] <= trailing_stop_price:
        stop_candidates.append(("Trailing Stop", trailing_stop_price))

    if not stop_candidates:
        return None

    # For a long position, the higher stop would be hit first as price falls.
    reason, stop_price = max(stop_candidates, key=lambda item: item[1])

    # If price gaps below the stop, a stop-market order is filled near the open.
    execution_base_price = min(row["Open"], stop_price)
    sell_price = execution_base_price * (1 - config.SLIPPAGE)

    return reason, sell_price, stop_price


def get_position_holding_days(
    config,
    position,
    date=None,
    date_index=None,
    market_df=None,
):
    fallback_holding_days = max(0, int(getattr(config, "MIN_HOLD_DAYS", 0)))
    entry_index = position.get("entry_index")

    if entry_index is not None and date_index is not None and pd.notna(entry_index):
        return max(0, int(date_index) - int(entry_index))

    entry_date = position.get("entry_date")
    if entry_date is not None and pd.notna(entry_date) and date is not None:
        entry_date = pd.to_datetime(entry_date, errors="coerce")
        if pd.isna(entry_date):
            return fallback_holding_days

        entry_date = pd.Timestamp(entry_date).normalize()
        current_date = pd.Timestamp(date).normalize()

        if market_df is not None:
            trade_dates = pd.DatetimeIndex(
                [
                    pd.Timestamp(index_date).normalize()
                    for index_date in market_df.index
                ]
            )
            return int(
                ((trade_dates > entry_date) & (trade_dates <= current_date)).sum()
            )

        return max(0, (current_date - entry_date).days)

    return fallback_holding_days


def get_position_row(data, ticker, date):
    df = data.get(ticker)

    if df is None or date not in df.index:
        return None

    return df.loc[date]


def get_ranked_ticker_rank(scores, ticker):
    if scores.empty or "Ticker" not in scores.columns:
        return None

    ticker_rows = scores.loc[scores["Ticker"] == ticker]
    if ticker_rows.empty:
        return None

    return ticker_rows["Rank"].iloc[0]


def get_ranked_ticker_value(scores, ticker, column):
    if scores.empty or "Ticker" not in scores.columns or column not in scores.columns:
        return np.nan

    ticker_rows = scores.loc[scores["Ticker"] == ticker]
    if ticker_rows.empty:
        return np.nan

    return ticker_rows[column].iloc[0]


def get_raw_rebalance_exit_reason(config, data, scores, ticker, date):
    ticker_rank = get_ranked_ticker_rank(scores, ticker)

    if ticker_rank is None:
        return "Failed Filter"

    row = get_position_row(data, ticker, date)
    if row is None:
        return "Failed Filter"

    close = row["Close"]

    if ticker_rank > get_sell_rank_threshold(config):
        return "Rank Dropped"

    if close < row["MA20"]:
        return "Below MA20"

    if row["RSI14"] < 45:
        return "RSI Weak"

    return ""


def get_relative_strength_20(row, market_df, date):
    if row is None or market_df is None or date not in market_df.index:
        return np.nan

    r20 = row_value(row, "R20")
    market_r20 = row_value(market_df.loc[date], "R20")

    if pd.isna(r20) or pd.isna(market_r20):
        return np.nan

    return float(r20 - market_r20)


def get_failed_exit_criteria(config, data, scores, ticker, date, market_df=None):
    criteria = []
    row = get_position_row(data, ticker, date)
    ticker_rank = get_ranked_ticker_rank(scores, ticker)

    if row is None:
        return ["Not in top candidates"]

    if ticker_rank is None:
        criteria.append("Not in top candidates")

    missing_columns = [
        column
        for column in RANKING_FILTER_COLUMNS
        if column not in row.index or pd.isna(row[column])
    ]
    if missing_columns:
        criteria.append("Missing indicator data")

    close = row_value(row, "Close")
    ma20 = row_value(row, "MA20")
    ma50 = row_value(row, "MA50")
    rsi14 = row_value(row, "RSI14")
    avg_dollar_volume = row_value(row, "AvgDollarVol20")
    rs20 = get_relative_strength_20(row, market_df, date)

    if pd.notna(close) and close < config.MIN_PRICE:
        criteria.append("Close < MIN_PRICE")

    if (
        pd.notna(avg_dollar_volume)
        and avg_dollar_volume < config.MIN_AVG_DOLLAR_VOLUME
    ):
        criteria.append("AvgDollarVol20 < MIN_AVG_DOLLAR_VOLUME")

    if pd.notna(close) and pd.notna(ma20) and close < ma20:
        criteria.append("Close < MA20")

    if pd.notna(close) and pd.notna(ma50) and close < ma50:
        criteria.append("Close < MA50")

    if pd.notna(ma20) and pd.notna(ma50) and ma20 < ma50:
        criteria.append("MA20 < MA50")

    if pd.notna(rsi14) and rsi14 < 50:
        criteria.append("RSI14 < 50")

    if pd.notna(rs20) and rs20 < 0:
        criteria.append("RS20 < 0")

    if ticker_rank is not None and ticker_rank > get_sell_rank_threshold(config):
        criteria.append("Rank > SELL_RANK_THRESHOLD")

    return criteria


def build_exit_debug(
    config,
    data,
    scores,
    ticker,
    position,
    date,
    date_index=None,
    market_df=None,
    failed_criteria=None,
):
    row = get_position_row(data, ticker, date)
    close = row_value(row, "Close")
    entry_price = position.get("entry_price")

    unrealized_return_pct = np.nan
    if is_valid_price(close) and is_valid_price(entry_price):
        unrealized_return_pct = close / float(entry_price) - 1

    if failed_criteria is None:
        failed_criteria = []

    return {
        "FailedCriteria": "; ".join(failed_criteria),
        "RankAtExit": get_ranked_ticker_value(scores, ticker, "Rank"),
        "ScoreAtExit": get_ranked_ticker_value(scores, ticker, "Score"),
        "Close": close,
        "MA20": row_value(row, "MA20"),
        "MA50": row_value(row, "MA50"),
        "RSI14": row_value(row, "RSI14"),
        "RS20": get_relative_strength_20(row, market_df, date),
        "UnrealizedReturnPct": unrealized_return_pct,
        "HoldingDays": get_position_holding_days(
            config,
            position,
            date=date,
            date_index=date_index,
            market_df=market_df,
        ),
    }


def position_is_profitable_above_ma20(position, row):
    if row is None:
        return False

    close = row_value(row, "Close")
    ma20 = row_value(row, "MA20")
    entry_price = position.get("entry_price")

    return (
        is_valid_price(close)
        and is_valid_price(ma20)
        and is_valid_price(entry_price)
        and close > entry_price
        and close > ma20
    )


def evaluate_rebalance_exit(
    config,
    data,
    scores,
    ticker,
    position,
    date,
    date_index=None,
    market_df=None,
):
    raw_reason = get_raw_rebalance_exit_reason(config, data, scores, ticker, date)
    previous_failed_days = int(position.get("failed_filter_days", 0) or 0)
    failed_filter_days = (
        previous_failed_days + 1 if raw_reason == "Failed Filter" else 0
    )
    holding_days = get_position_holding_days(
        config,
        position,
        date=date,
        date_index=date_index,
        market_df=market_df,
    )

    should_sell = bool(raw_reason)
    blocked_reasons = []

    if raw_reason in FILTER_EXIT_REASONS:
        min_hold_days = int(getattr(config, "MIN_HOLD_DAYS", 0))
        if holding_days < min_hold_days:
            should_sell = False
            blocked_reasons.append("Min Hold")

        confirm_days = int(getattr(config, "FAILED_FILTER_CONFIRM_DAYS", 1))
        if raw_reason == "Failed Filter" and failed_filter_days < confirm_days:
            should_sell = False
            blocked_reasons.append("Failed Filter Confirmation")

        row = get_position_row(data, ticker, date)
        if (
            bool(getattr(config, "LET_WINNERS_RUN_ABOVE_MA20", False))
            and position_is_profitable_above_ma20(position, row)
        ):
            should_sell = False
            blocked_reasons.append("Winner Above MA20")

    failed_criteria = []
    if raw_reason:
        failed_criteria = get_failed_exit_criteria(
            config,
            data,
            scores,
            ticker,
            date,
            market_df=market_df,
        )
    exit_debug = build_exit_debug(
        config,
        data,
        scores,
        ticker,
        position,
        date,
        date_index=date_index,
        market_df=market_df,
        failed_criteria=failed_criteria,
    )

    return {
        "ShouldSell": should_sell,
        "Reason": raw_reason if should_sell else "",
        "RawExitReason": raw_reason,
        "BlockedReason": "; ".join(blocked_reasons),
        "FailedFilterDays": failed_filter_days,
        **exit_debug,
    }


def get_market_exposure(config, market_df, date):
    """Determine total portfolio exposure based on QQQ trend."""
    if date not in market_df.index:
        return 0.0

    row = market_df.loc[date]

    if np.isnan(row["MA50"]) or np.isnan(row["MA200"]):
        return 0.0

    close = row["Close"]
    ma50 = row["MA50"]
    ma200 = row["MA200"]

    if close > ma50 and close > ma200:
        return config.FULL_EXPOSURE
    elif close > ma200 and close < ma50:
        return config.HALF_EXPOSURE
    else:
        return config.LOW_EXPOSURE


def rank_stocks(config, data, tickers, market_df, date):
    """Calculate factor scores for all stocks on a given date."""
    rows = []

    if date not in market_df.index:
        return pd.DataFrame()

    market_r20 = market_df.loc[date, "R20"]
    market_r60 = market_df.loc[date, "R60"]

    if hasattr(tickers, "tickers_as_of"):
        eligible_tickers = tickers.tickers_as_of(date)
    else:
        eligible_tickers = tickers

    for ticker in eligible_tickers:
        df = data.get(ticker)

        if df is None or date not in df.index:
            continue

        row = df.loc[date]

        required_cols = [
            "Close", "MA20", "MA50", "MA200",
            "R20", "R60", "R120",
            "RVOL5", "ATR_Pct", "RSI14",
            "AvgDollarVol20",
        ]

        if row[required_cols].isna().any():
            continue

        close = row["Close"]

        if close < config.MIN_PRICE:
            continue

        if row["AvgDollarVol20"] < config.MIN_AVG_DOLLAR_VOLUME:
            continue

        if close < row["MA20"]:
            continue

        if close < row["MA50"]:
            continue

        if row["MA20"] < row["MA50"]:
            continue

        if row["RSI14"] < 50:
            continue

        rs20 = row["R20"] - market_r20
        rs60 = row["R60"] - market_r60

        if rs20 < 0:
            continue

        momentum = 0.5 * row["R20"] + 0.3 * row["R60"] + 0.2 * row["R120"]

        trend = (
            0.4 * (close / row["MA20"] - 1)
            + 0.4 * (row["MA20"] / row["MA50"] - 1)
            + 0.2 * (row["MA50"] / row["MA200"] - 1)
        )

        volume = row["RVOL5"]
        volatility = -row["ATR_Pct"]
        relative_strength = 0.6 * rs20 + 0.4 * rs60

        rows.append({
            "Ticker": ticker,
            "Momentum": momentum,
            "Trend": trend,
            "Volume": volume,
            "Volatility": volatility,
            "RS": relative_strength,
            "Close": close,
            "ATR14": row["ATR14"],
            "RSI14": row["RSI14"],
        })

    score_columns = [
        "Ticker", "Momentum", "Trend", "Volume", "Volatility", "RS",
        "Close", "ATR14", "RSI14",
    ]
    scores = pd.DataFrame(rows)

    if scores.empty:
        return pd.DataFrame(columns=score_columns)

    for col in ["Momentum", "Trend", "Volume", "Volatility", "RS"]:
        scores[col + "_Rank"] = scores[col].rank(pct=True)

    scores["Score"] = (
        config.MOMENTUM_WEIGHT * scores["Momentum_Rank"]
        + config.TREND_WEIGHT * scores["Trend_Rank"]
        + config.VOLUME_WEIGHT * scores["Volume_Rank"]
        + config.VOLATILITY_WEIGHT * scores["Volatility_Rank"]
        + config.RS_WEIGHT * scores["RS_Rank"]
    )

    scores = scores.sort_values("Score", ascending=False).reset_index(drop=True)
    scores["Rank"] = scores.index + 1

    return scores
