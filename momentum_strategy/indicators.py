import numpy as np
import pandas as pd


def compute_rsi(close, window=14):
    delta = close.diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1 / window,
        adjust=False,
        min_periods=window,
    ).mean()
    avg_loss = loss.ewm(
        alpha=1 / window,
        adjust=False,
        min_periods=window,
    ).mean()

    rs = avg_gain / avg_loss
    rsi = 100 - 100 / (1 + rs)

    return rsi


def compute_atr(df, window=14):
    high = df["High"]
    low = df["Low"]
    close = df["Close"]

    prev_close = close.shift(1)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()

    components = pd.concat([tr1, tr2, tr3], axis=1)
    complete_bar = (
        np.isfinite(high)
        & np.isfinite(low)
        & np.isfinite(close)
        & np.isfinite(prev_close)
        & (high > 0)
        & (low > 0)
        & (close > 0)
        & (prev_close > 0)
        & (high >= low)
    )
    true_range = components.max(axis=1, skipna=False).where(complete_bar)

    atr = true_range.ewm(
        alpha=1 / window,
        adjust=False,
        min_periods=window,
    ).mean()
    # EWM otherwise carries its previous value across a NaN true range. Keep
    # the affected session explicitly invalid so ATR14_Prior cannot consume a
    # partially observed bar on the next session.
    return atr.where(complete_bar)


def add_indicators(data):
    """Add all indicators needed for ranking and filtering."""
    for ticker, df in data.items():
        df = df.copy()
        df["MA20"] = df["Close"].rolling(20).mean()
        df["MA50"] = df["Close"].rolling(50).mean()
        df["MA200"] = df["Close"].rolling(200).mean()

        df["R20"] = df["Close"] / df["Close"].shift(20) - 1
        df["R60"] = df["Close"] / df["Close"].shift(60) - 1
        df["R120"] = df["Close"] / df["Close"].shift(120) - 1

        df["AvgVol20"] = df["Volume"].rolling(20).mean()
        df["AvgDollarVol20"] = df["AvgVol20"] * df["Close"]

        df["RVOL5"] = df["Volume"].rolling(5).mean() / df["AvgVol20"]

        df["ATR14"] = compute_atr(df, 14)
        # ATR14 contains information from the current session.  Keep the
        # previous completed session's value alongside it so intraday stop
        # checks can use only information that was known before the session
        # opened.
        df["ATR14_Prior"] = df["ATR14"].shift(1)
        df["ATR_Pct"] = df["ATR14"] / df["Close"]

        df["RSI14"] = compute_rsi(df["Close"], 14)

        data[ticker] = df

    return data
