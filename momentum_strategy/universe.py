import json
import re
from io import StringIO
from urllib.request import Request, urlopen

import pandas as pd


NASDAQ100_API_URL = "https://api.nasdaq.com/api/quote/list-type/nasdaq100"
NASDAQ100_COMPANIES_URL = (
    "https://www.nasdaq.com/solutions/global-indexes/nasdaq-100/companies"
)
NASDAQ100_WIKIPEDIA_URL = "https://en.wikipedia.org/wiki/Nasdaq-100"
SP500_WIKIPEDIA_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"

TICKER_COLUMN_NAMES = {"symbol", "ticker"}
COMPANY_COLUMN_NAMES = {"company", "company name", "security", "name"}


def to_yahoo_symbol(symbol):
    """Convert symbols like BRK.B to Yahoo Finance format BRK-B."""
    symbol = str(symbol).replace("\xa0", " ")
    symbol = re.sub(r"\[[^\]]+\]", "", symbol)
    return symbol.replace(".", "-").strip()


def read_json(url):
    request = Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0",
            "Accept": "application/json, text/plain, */*",
            "Origin": "https://www.nasdaq.com",
            "Referer": "https://www.nasdaq.com/",
        },
    )
    with urlopen(request, timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))


def read_html_tables(url):
    request = Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urlopen(request, timeout=30) as response:
        html = response.read().decode("utf-8")

    return pd.read_html(StringIO(html))


def clean_column_name(column):
    if isinstance(column, tuple):
        column = " ".join(
            str(part)
            for part in column
            if str(part) and not str(part).startswith("Unnamed")
        )

    column = str(column).replace("\xa0", " ")
    return re.sub(r"\s+", " ", column).strip()


def normalized_column_name(column):
    column = clean_column_name(column).lower()
    return re.sub(r"[^a-z0-9]+", " ", column).strip()


def find_column(columns, candidates):
    for column in columns:
        if normalized_column_name(column) in candidates:
            return column

    return None


def normalize_constituent_table(table):
    normalized = table.copy()
    normalized.columns = [clean_column_name(column) for column in normalized.columns]

    if find_column(normalized.columns, TICKER_COLUMN_NAMES) is not None:
        return normalized

    if normalized.empty:
        return normalized

    first_row = [clean_column_name(value) for value in normalized.iloc[0].tolist()]
    if any(normalized_column_name(value) in TICKER_COLUMN_NAMES for value in first_row):
        normalized = normalized.iloc[1:].copy()
        normalized.columns = first_row

    return normalized


def clean_ticker_values(values):
    tickers = []

    for value in values:
        if pd.isna(value):
            continue

        ticker = clean_column_name(value)
        ticker = re.sub(r"\[[^\]]+\]", "", ticker).strip()

        if not ticker or normalized_column_name(ticker) in TICKER_COLUMN_NAMES:
            continue

        tickers.append(ticker)

    return tickers


def extract_constituent_tickers(tables, source_name, min_count=50):
    table_summaries = []

    for table in tables:
        table = normalize_constituent_table(table)
        columns = list(table.columns)
        table_summaries.append(f"{columns} rows={len(table)}")

        ticker_column = find_column(columns, TICKER_COLUMN_NAMES)
        company_column = find_column(columns, COMPANY_COLUMN_NAMES)

        if ticker_column is None or company_column is None:
            continue

        tickers = clean_ticker_values(table[ticker_column])
        if len(tickers) >= min_count:
            return tickers

    summaries = "; ".join(table_summaries[:8])
    raise ValueError(
        f"Could not find a constituent table in {source_name}. "
        f"Parsed table summaries: {summaries}"
    )


def nasdaq100_tickers_from_api_payload(payload, min_count=50):
    data = payload.get("data", {})
    rows = data.get("data", {}).get("rows", data.get("rows", []))
    tickers = clean_ticker_values(
        row.get("symbol") for row in rows if isinstance(row, dict)
    )

    if len(tickers) < min_count:
        raise ValueError(f"Nasdaq API returned only {len(tickers)} tickers.")

    return tickers


def get_nasdaq100_tickers():
    source_loaders = [
        (
            "Nasdaq API",
            lambda: nasdaq100_tickers_from_api_payload(read_json(NASDAQ100_API_URL)),
        ),
        (
            "Nasdaq companies page",
            lambda: extract_constituent_tickers(
                read_html_tables(NASDAQ100_COMPANIES_URL),
                "Nasdaq companies page",
            ),
        ),
        (
            "Wikipedia Nasdaq-100 page",
            lambda: extract_constituent_tickers(
                read_html_tables(NASDAQ100_WIKIPEDIA_URL),
                "Wikipedia Nasdaq-100 page",
            ),
        ),
    ]
    errors = []

    for source_name, load_tickers in source_loaders:
        try:
            return load_tickers()
        except Exception as exc:
            errors.append(f"{source_name}: {exc}")

    raise ValueError(
        "Could not load NASDAQ100 ticker universe from known sources. "
        + " | ".join(errors)
    )


def get_universe_tickers(config):
    if config.UNIVERSE == "CUSTOM":
        tickers = config.TICKERS

    elif config.UNIVERSE == "NASDAQ100":
        tickers = get_nasdaq100_tickers()

    elif config.UNIVERSE == "SP500":
        tickers = extract_constituent_tickers(
            read_html_tables(SP500_WIKIPEDIA_URL),
            "Wikipedia S&P 500 page",
            min_count=400,
        )

    else:
        raise ValueError(
            f"Unknown UNIVERSE={config.UNIVERSE}. Use CUSTOM, NASDAQ100, or SP500."
        )

    tickers = [to_yahoo_symbol(ticker) for ticker in tickers]
    tickers = sorted(set(tickers) - {config.MARKET_TICKER})

    if not tickers:
        raise ValueError("Ticker universe is empty.")

    return tickers
