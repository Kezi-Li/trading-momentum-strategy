from io import StringIO
from urllib.request import Request, urlopen

import pandas as pd


def to_yahoo_symbol(symbol):
    """Convert symbols like BRK.B to Yahoo Finance format BRK-B."""
    return symbol.replace(".", "-").strip()


def read_html_tables(url):
    request = Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urlopen(request) as response:
        html = response.read().decode("utf-8")

    return pd.read_html(StringIO(html))


def get_universe_tickers(config):
    if config.UNIVERSE == "CUSTOM":
        tickers = config.TICKERS

    elif config.UNIVERSE == "NASDAQ100":
        tables = read_html_tables("https://en.wikipedia.org/wiki/Nasdaq-100")
        constituents = next(
            table for table in tables
            if {"Ticker", "Company"}.issubset(table.columns)
        )
        tickers = constituents["Ticker"].tolist()

    elif config.UNIVERSE == "SP500":
        tables = read_html_tables(
            "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
        )
        constituents = tables[0]
        tickers = constituents["Symbol"].tolist()

    else:
        raise ValueError(
            f"Unknown UNIVERSE={config.UNIVERSE}. Use CUSTOM, NASDAQ100, or SP500."
        )

    tickers = [to_yahoo_symbol(ticker) for ticker in tickers]
    tickers = sorted(set(tickers) - {config.MARKET_TICKER})

    if not tickers:
        raise ValueError("Ticker universe is empty.")

    return tickers
