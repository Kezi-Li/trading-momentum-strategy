from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf


OHLCV_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]


def normalize_ohlcv_frame(df, start=None, end=None):
    missing_columns = [column for column in OHLCV_COLUMNS if column not in df]
    if missing_columns:
        raise ValueError(f"missing required columns: {missing_columns}")

    normalized = df[OHLCV_COLUMNS].copy()
    for column in OHLCV_COLUMNS:
        normalized[column] = pd.to_numeric(normalized[column], errors="coerce")

    index = pd.to_datetime(normalized.index, errors="coerce")
    valid_index = ~pd.isna(index)
    normalized = normalized.loc[valid_index].copy()
    index = pd.DatetimeIndex(index[valid_index])
    if index.tz is not None:
        index = index.tz_localize(None)
    normalized.index = index.normalize()

    if start is not None:
        normalized = normalized.loc[normalized.index >= pd.Timestamp(start)]
    if end is not None:
        normalized = normalized.loc[normalized.index < pd.Timestamp(end)]

    # Keep partial and missing sessions. Ranking/trading code decides which
    # fields are usable, while the backtest can carry the last valid mark for
    # a temporarily halted or missing quote.
    normalized = normalized.dropna(how="all", subset=OHLCV_COLUMNS)
    normalized = normalized[~normalized.index.duplicated(keep="last")].sort_index()
    if normalized.empty:
        raise ValueError("no usable OHLCV rows")

    return normalized


def load_local_ohlcv(data_dir, ticker, start=None, end=None):
    if not data_dir:
        return None

    path = Path(data_dir) / f"{ticker}.csv"
    if not path.is_file():
        return None

    frame = pd.read_csv(path)
    if "Date" not in frame.columns:
        raise ValueError(f"{path} is missing the required Date column.")

    frame = frame.set_index("Date")
    try:
        return normalize_ohlcv_frame(frame, start=start, end=end)
    except ValueError as exc:
        raise ValueError(f"Invalid local price file {path}: {exc}") from exc


def has_usable_ohlcv_row(data, ticker, date):
    df = data.get(ticker)
    if df is None or date not in df.index:
        return False

    row = df.loc[date]
    if isinstance(row, pd.DataFrame):
        row = row.iloc[-1]
    values = pd.to_numeric(row.reindex(OHLCV_COLUMNS), errors="coerce")
    return bool(np.isfinite(values).all() and (values > 0).all())


def get_reference_session_dates(config, data, start, end_exclusive):
    """Return every observed session in the market or traded-security data.

    Price validity is intentionally not used to construct the calendar.  A
    missing benchmark row must not make an otherwise observed session vanish
    from stop checks, stale-price accounting, or coverage validation.  The
    backtest separately requires a valid primary-benchmark close on every date
    returned here, so a stray or inconsistent date fails closed.
    """
    session_dates = pd.DatetimeIndex([])

    for frame in data.values():
        if frame is None or frame.empty:
            continue
        session_dates = session_dates.union(pd.DatetimeIndex(frame.index))

    start_date = pd.Timestamp(start)
    end_date = pd.Timestamp(end_exclusive)
    session_dates = session_dates[
        (session_dates >= start_date) & (session_dates < end_date)
    ]
    return session_dates.sort_values().unique()


def validate_point_in_time_data(config, universe, data):
    """Fail when dated members are silently absent from the market data."""
    if not getattr(universe, "is_point_in_time", False):
        return

    dates = get_reference_session_dates(
        config,
        data,
        universe.start,
        universe.end_exclusive,
    )
    if len(dates) == 0:
        raise ValueError(
            "No reference-market sessions are available for point-in-time "
            "coverage validation."
        )
    max_gap = int(getattr(config, "MAX_STALE_PRICE_SESSIONS", 5))
    if max_gap < 0:
        raise ValueError("MAX_STALE_PRICE_SESSIONS cannot be negative.")

    consecutive_missing = {}
    seen_usable = set()
    violations = []
    eligible_tickers = set()
    prior_eligible = set()

    for date in dates:
        current_eligible = set(universe.tickers_as_of(date))
        for ticker in prior_eligible - current_eligible:
            consecutive_missing[ticker] = 0

        for ticker in current_eligible:
            eligible_tickers.add(ticker)
            if has_usable_ohlcv_row(data, ticker, date):
                consecutive_missing[ticker] = 0
                seen_usable.add(ticker)
                continue

            missing_count = consecutive_missing.get(ticker, 0) + 1
            consecutive_missing[ticker] = missing_count
            if missing_count == max_gap + 1:
                violations.append((ticker, date, missing_count))
        prior_eligible = current_eligible

    never_usable = sorted(eligible_tickers - seen_usable)
    if not violations and not never_usable:
        return

    details = []
    if never_usable:
        details.append(
            "no eligible-session OHLCV for " + ", ".join(never_usable[:15])
        )
    if violations:
        ticker, date, count = violations[0]
        details.append(
            f"{ticker} exceeded {max_gap} consecutive missing eligible "
            f"sessions on {date.date()}"
        )

    raise ValueError(
        "Point-in-time constituent data failed coverage validation: "
        + "; ".join(details)
        + ". Resolve ticker mappings, delistings, halts, or vendor gaps before "
        "running the backtest."
    )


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
    requested_stock_tickers = sorted(set(tickers))
    all_tickers = sorted(
        set(
            requested_stock_tickers
            + [config.MARKET_TICKER]
            + list(comparison_tickers)
        )
    )

    data = {}
    local_data_dir = getattr(config, "HISTORICAL_PRICE_DATA_DIR", None)
    aliases = {
        str(ticker).upper().strip(): str(vendor_ticker).upper().strip()
        for ticker, vendor_ticker in getattr(
            config,
            "DATA_TICKER_ALIASES",
            {},
        ).items()
    }
    vendor_symbol_by_ticker = {}

    for ticker in all_tickers:
        try:
            local_frame = load_local_ohlcv(
                local_data_dir,
                ticker,
                start=start,
                end=end,
            )
        except Exception as exc:
            raise ValueError(f"Failed to load local data for {ticker}: {exc}") from exc

        if local_frame is not None:
            data[ticker] = local_frame
        else:
            vendor_symbol_by_ticker[ticker] = aliases.get(ticker, ticker)

    vendor_tickers = sorted(set(vendor_symbol_by_ticker.values()))
    if vendor_tickers:
        raw = yf.download(
            vendor_tickers,
            start=start,
            end=end,
            auto_adjust=True,
            group_by="ticker",
            progress=progress,
        )

        multi_ticker_result = isinstance(raw.columns, pd.MultiIndex)
        for ticker, vendor_ticker in vendor_symbol_by_ticker.items():
            try:
                vendor_frame = (
                    raw[vendor_ticker].copy()
                    if multi_ticker_result
                    else raw.copy()
                )
                data[ticker] = normalize_ohlcv_frame(
                    vendor_frame,
                    start=start,
                    end=end,
                )
            except Exception as exc:
                alias_text = (
                    f" via vendor symbol {vendor_ticker}"
                    if vendor_ticker != ticker
                    else ""
                )
                print(f"Warning: Failed to download {ticker}{alias_text}: {exc}")

    if config.MARKET_TICKER not in data:
        raise ValueError(
            f"Failed to download required market ticker {config.MARKET_TICKER}."
        )

    downloaded_stock_count = len(
        [ticker for ticker in requested_stock_tickers if ticker in data]
    )
    if downloaded_stock_count == 0:
        raise ValueError("Failed to download any stock data for the selected universe.")

    missing_tickers = [
        ticker for ticker in requested_stock_tickers if ticker not in data
    ]
    if (
        getattr(tickers, "is_point_in_time", False)
        and getattr(config, "REQUIRE_COMPLETE_POINT_IN_TIME_DATA", True)
        and missing_tickers
    ):
        preview = ", ".join(missing_tickers[:20])
        suffix = "" if len(missing_tickers) <= 20 else ", ..."
        raise ValueError(
            "Point-in-time backtest data is incomplete. Missing OHLCV history "
            f"for {len(missing_tickers)} universe ticker(s): {preview}{suffix}. "
            "Provide adjusted per-ticker CSVs through HISTORICAL_PRICE_DATA_DIR "
            "or an explicit DATA_TICKER_ALIASES mapping; the backtest will not "
            "silently drop historical members."
        )

    if getattr(config, "REQUIRE_COMPLETE_POINT_IN_TIME_DATA", True):
        validate_point_in_time_data(config, tickers, data)

    return data
