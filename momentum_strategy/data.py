import yfinance as yf


def download_data(config, tickers, start=None, end=None, progress=True):
    """
    Download OHLCV data from Yahoo Finance.

    Returns:
        dict[str, pandas.DataFrame]: data[ticker] has Open, High, Low, Close,
        and Volume columns.
    """
    start = config.DATA_START_DATE if start is None else start
    end = config.END_DATE if end is None else end
    comparison_tickers = getattr(config, "COMPARISON_BENCHMARK_TICKERS", [])
    all_tickers = sorted(
        set(list(tickers) + [config.MARKET_TICKER] + list(comparison_tickers))
    )

    raw = yf.download(
        all_tickers,
        start=start,
        end=end,
        auto_adjust=True,
        group_by="ticker",
        progress=progress,
    )

    data = {}

    for ticker in all_tickers:
        try:
            df = raw[ticker].copy()
            df = df[["Open", "High", "Low", "Close", "Volume"]]
            df = df.dropna()
            data[ticker] = df
        except Exception:
            print(f"Warning: Failed to download {ticker}")

    if config.MARKET_TICKER not in data:
        raise ValueError(
            f"Failed to download required market ticker {config.MARKET_TICKER}."
        )

    downloaded_stock_count = len([ticker for ticker in tickers if ticker in data])
    if downloaded_stock_count == 0:
        raise ValueError("Failed to download any stock data for the selected universe.")

    return data
