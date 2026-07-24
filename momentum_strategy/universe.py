import json
import re
from dataclasses import dataclass, field
from io import StringIO
from pathlib import Path
from urllib.request import Request, urlopen

import pandas as pd


NASDAQ100_API_URL = "https://api.nasdaq.com/api/quote/list-type/nasdaq100"
NASDAQ100_COMPANIES_URL = (
    "https://www.nasdaq.com/solutions/global-indexes/nasdaq-100/companies"
)
NASDAQ100_WIKIPEDIA_URL = "https://en.wikipedia.org/wiki/Nasdaq-100"
SP500_WIKIPEDIA_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"

NASDAQ100_HISTORY_FILE = (
    Path(__file__).resolve().parent
    / "datasets"
    / "nasdaq100_membership.json"
)

TICKER_COLUMN_NAMES = {"symbol", "ticker"}
COMPANY_COLUMN_NAMES = {"company", "company name", "security", "name"}
TICKER_PATTERN = re.compile(r"^[A-Z0-9][A-Z0-9.\-^=]*$")


class UniverseHistoryError(ValueError):
    """Raised when local point-in-time universe data is invalid or unavailable."""


class UniverseCoverageError(UniverseHistoryError):
    """Raised when a requested date falls outside verified history coverage."""


def to_yahoo_symbol(symbol):
    """Convert symbols like BRK.B to Yahoo Finance format BRK-B."""
    symbol = str(symbol).replace("\xa0", " ")
    symbol = re.sub(r"\[[^\]]+\]", "", symbol)
    return symbol.replace(".", "-").strip()


def normalize_session_date(value, field_name="date"):
    """Return a normalized, timezone-naive trading-session date."""
    try:
        result = pd.Timestamp(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise UniverseHistoryError(
            f"Invalid {field_name}={value!r}; expected a calendar date."
        ) from exc

    if pd.isna(result):
        raise UniverseHistoryError(
            f"Invalid {field_name}={value!r}; expected a calendar date."
        )

    if result.tzinfo is not None:
        # Membership is defined by the supplied exchange-session date, not by
        # converting the timestamp to another timezone.
        result = result.tz_localize(None)

    return result.normalize()


@dataclass(frozen=True)
class MembershipInterval:
    ticker: str
    effective_from: pd.Timestamp
    effective_to_exclusive: pd.Timestamp


@dataclass(frozen=True)
class PointInTimeUniverse:
    """Immutable local index membership history with strict coverage checks."""

    name: str
    coverage_start: pd.Timestamp
    coverage_end: pd.Timestamp
    intervals: tuple[MembershipInterval, ...]
    source_version: str = ""
    expected_member_count_range: tuple[int, int] | None = None

    @classmethod
    def from_json(cls, path):
        path = Path(path)
        if not path.is_file():
            raise UniverseHistoryError(
                f"Point-in-time universe file does not exist: {path}. "
                "Historical backtests will not fall back to current constituents."
            )

        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise UniverseHistoryError(
                f"Could not read point-in-time universe file {path}: {exc}"
            ) from exc

        if not isinstance(payload, dict) or payload.get("schema_version") != 1:
            raise UniverseHistoryError(
                f"Unsupported point-in-time universe schema in {path}; "
                "expected schema_version=1."
            )

        name = str(payload.get("universe", "")).strip().upper()
        if not name:
            raise UniverseHistoryError(f"Universe name is missing from {path}.")

        coverage = payload.get("coverage")
        if not isinstance(coverage, dict):
            raise UniverseHistoryError(f"Coverage metadata is missing from {path}.")

        coverage_start = normalize_session_date(
            coverage.get("start"), "coverage.start"
        )
        coverage_end = normalize_session_date(coverage.get("end"), "coverage.end")
        if coverage_start > coverage_end:
            raise UniverseHistoryError(
                f"Coverage start is after coverage end in {path}."
            )

        count_range = payload.get("expected_member_count_range")
        expected_range = None
        if count_range is not None:
            if (
                not isinstance(count_range, list)
                or len(count_range) != 2
                or not all(isinstance(value, int) for value in count_range)
                or count_range[0] < 1
                or count_range[0] > count_range[1]
            ):
                raise UniverseHistoryError(
                    f"Invalid expected_member_count_range in {path}."
                )
            expected_range = (count_range[0], count_range[1])

        raw_intervals = payload.get("intervals")
        if not isinstance(raw_intervals, list) or not raw_intervals:
            raise UniverseHistoryError(f"Membership intervals are missing from {path}.")

        intervals = []
        seen_intervals = set()
        for row_number, row in enumerate(raw_intervals, start=1):
            if not isinstance(row, list) or len(row) != 3:
                raise UniverseHistoryError(
                    f"Invalid interval row {row_number} in {path}; expected "
                    "[ticker, effective_from, effective_to_exclusive]."
                )

            ticker = str(row[0]).strip().upper()
            if not TICKER_PATTERN.fullmatch(ticker):
                raise UniverseHistoryError(
                    f"Invalid ticker {row[0]!r} in interval row {row_number} of {path}."
                )

            effective_from = normalize_session_date(
                row[1], f"interval[{row_number}].effective_from"
            )
            effective_to = normalize_session_date(
                row[2], f"interval[{row_number}].effective_to_exclusive"
            )
            if effective_from >= effective_to:
                raise UniverseHistoryError(
                    f"Interval row {row_number} in {path} has a non-positive range."
                )
            if effective_from < coverage_start:
                raise UniverseHistoryError(
                    f"Interval row {row_number} in {path} starts before coverage."
                )
            if effective_to > coverage_end + pd.Timedelta(days=1):
                raise UniverseHistoryError(
                    f"Interval row {row_number} in {path} ends after coverage."
                )

            interval_key = (ticker, effective_from, effective_to)
            if interval_key in seen_intervals:
                raise UniverseHistoryError(
                    f"Duplicate interval for {ticker} in {path}."
                )
            seen_intervals.add(interval_key)
            intervals.append(
                MembershipInterval(ticker, effective_from, effective_to)
            )

        intervals.sort(key=lambda item: (item.ticker, item.effective_from))
        previous_by_ticker = {}
        for interval in intervals:
            previous = previous_by_ticker.get(interval.ticker)
            if previous is not None and interval.effective_from < previous:
                raise UniverseHistoryError(
                    f"Overlapping membership intervals for {interval.ticker} in {path}."
                )
            previous_by_ticker[interval.ticker] = interval.effective_to_exclusive

        universe = cls(
            name=name,
            coverage_start=coverage_start,
            coverage_end=coverage_end,
            intervals=tuple(intervals),
            source_version=str(payload.get("source_version", "")).strip(),
            expected_member_count_range=expected_range,
        )
        universe._validate_member_counts(path)
        return universe

    def _checked_date(self, value, field_name="date"):
        session_date = normalize_session_date(value, field_name)
        if not self.coverage_start <= session_date <= self.coverage_end:
            raise UniverseCoverageError(
                f"{self.name} point-in-time history covers "
                f"{self.coverage_start.date()} through {self.coverage_end.date()}, "
                f"but {session_date.date()} was requested. Update the local history "
                "file; current constituents will not be substituted."
            )
        return session_date

    def _tickers_without_coverage_check(self, session_date):
        return sorted(
            interval.ticker
            for interval in self.intervals
            if interval.effective_from <= session_date
            < interval.effective_to_exclusive
        )

    def _validate_member_counts(self, path):
        if self.expected_member_count_range is None:
            return

        minimum, maximum = self.expected_member_count_range
        check_dates = {self.coverage_start, self.coverage_end}
        for interval in self.intervals:
            if self.coverage_start <= interval.effective_from <= self.coverage_end:
                check_dates.add(interval.effective_from)
            final_member_date = interval.effective_to_exclusive - pd.Timedelta(days=1)
            if self.coverage_start <= final_member_date <= self.coverage_end:
                check_dates.add(final_member_date)

        for session_date in sorted(check_dates):
            count = len(self._tickers_without_coverage_check(session_date))
            if not minimum <= count <= maximum:
                raise UniverseHistoryError(
                    f"Membership count {count} on {session_date.date()} in {path} "
                    f"is outside the declared range {minimum}-{maximum}."
                )

    def tickers_as_of(self, as_of):
        """Return sorted members effective on an exchange-session date."""
        session_date = self._checked_date(as_of, "as_of")
        tickers = self._tickers_without_coverage_check(session_date)
        if not tickers:
            raise UniverseHistoryError(
                f"No {self.name} constituents found for {session_date.date()}."
            )
        return tickers

    def tickers_for_period(self, start, end_exclusive):
        """Return the union of members in the half-open period ``[start, end)``."""
        start_date = self._checked_date(start, "start")
        end_date = normalize_session_date(end_exclusive, "end_exclusive")
        latest_end = self.coverage_end + pd.Timedelta(days=1)
        if not self.coverage_start < end_date <= latest_end:
            raise UniverseCoverageError(
                f"{self.name} point-in-time history can evaluate periods ending "
                f"no later than {latest_end.date()} (exclusive), but "
                f"{end_date.date()} was requested. Update the local history file; "
                "current constituents will not be substituted."
            )
        if start_date >= end_date:
            raise UniverseHistoryError(
                "Universe period start must be before its exclusive end."
            )

        return sorted(
            {
                interval.ticker
                for interval in self.intervals
                if interval.effective_from < end_date
                and interval.effective_to_exclusive > start_date
            }
        )

    def membership_by_date(self, dates):
        """Return immutable membership sets keyed by normalized session date."""
        result = {}
        for value in dates:
            session_date = self._checked_date(value, "date")
            result[session_date] = frozenset(
                self._tickers_without_coverage_check(session_date)
            )
        return result

    def contains(self, ticker, as_of):
        ticker = str(ticker).strip().upper()
        return ticker in self.tickers_as_of(as_of)


@dataclass(frozen=True)
class BacktestUniverse:
    """Iterable download union with date-specific eligibility for ranking."""

    name: str
    all_tickers: tuple[str, ...]
    start: pd.Timestamp
    end_exclusive: pd.Timestamp
    history: PointInTimeUniverse | None = None
    _membership_cache: dict = field(
        default_factory=dict,
        init=False,
        repr=False,
        compare=False,
    )

    def __iter__(self):
        return iter(self.all_tickers)

    def __len__(self):
        return len(self.all_tickers)

    @property
    def is_point_in_time(self):
        return self.history is not None

    def tickers_as_of(self, as_of):
        session_date = normalize_session_date(as_of, "as_of")
        if not self.start <= session_date < self.end_exclusive:
            raise UniverseCoverageError(
                f"Backtest universe period is [{self.start.date()}, "
                f"{self.end_exclusive.date()}), but {session_date.date()} "
                "was requested."
            )

        if self.history is None:
            return self.all_tickers

        cached = self._membership_cache.get(session_date)
        if cached is not None:
            return cached

        allowed = set(self.all_tickers)
        tickers = tuple(sorted(
            ticker
            for ticker in (
                to_yahoo_symbol(value)
                for value in self.history.tickers_as_of(session_date)
            )
            if ticker in allowed
        ))
        self._membership_cache[session_date] = tickers
        return tickers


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


def _history_file_for_config(config, history_file=None):
    if history_file is not None:
        return Path(history_file)

    configured_path = getattr(config, "UNIVERSE_HISTORY_FILE", None)
    if configured_path:
        return Path(configured_path)

    return NASDAQ100_HISTORY_FILE


def load_point_in_time_universe(config=None, history_file=None):
    """Load and validate an immutable local membership-history file."""
    if config is not None and str(config.UNIVERSE).strip().upper() != "NASDAQ100":
        raise UniverseHistoryError(
            "Bundled point-in-time membership is available only for NASDAQ100. "
            "Use a static CUSTOM universe or supply an audited history implementation "
            "for another index; today's constituents will not be substituted."
        )

    path = (
        _history_file_for_config(config, history_file)
        if config is not None
        else Path(history_file or NASDAQ100_HISTORY_FILE)
    )
    universe = PointInTimeUniverse.from_json(path)
    if universe.name != "NASDAQ100":
        raise UniverseHistoryError(
            f"Expected NASDAQ100 history in {path}, found {universe.name!r}."
        )
    return universe


def _normalize_config_tickers(config, tickers):
    normalized = [to_yahoo_symbol(ticker) for ticker in tickers]
    market_ticker = to_yahoo_symbol(config.MARKET_TICKER)
    normalized = sorted(set(normalized) - {market_ticker})
    if not normalized:
        raise ValueError("Ticker universe is empty.")
    return normalized


def get_universe_tickers_as_of(config, as_of, history_file=None):
    """Return members known for ``as_of`` without consulting a live web source."""
    universe_name = str(config.UNIVERSE).strip().upper()
    if universe_name == "CUSTOM":
        return _normalize_config_tickers(config, config.TICKERS)
    if universe_name != "NASDAQ100":
        raise UniverseHistoryError(
            f"No point-in-time membership history is configured for "
            f"UNIVERSE={config.UNIVERSE!r}. Historical backtests will not use "
            "today's constituents."
        )

    history = load_point_in_time_universe(config, history_file)
    return _normalize_config_tickers(config, history.tickers_as_of(as_of))


def get_universe_tickers_for_period(
    config,
    start,
    end_exclusive,
    history_file=None,
):
    """Return every ticker eligible in the half-open period ``[start, end)``."""
    universe_name = str(config.UNIVERSE).strip().upper()
    if universe_name == "CUSTOM":
        start_date = normalize_session_date(start, "start")
        end_date = normalize_session_date(end_exclusive, "end_exclusive")
        if start_date >= end_date:
            raise UniverseHistoryError(
                "Universe period start must be before its exclusive end."
            )
        return _normalize_config_tickers(config, config.TICKERS)
    if universe_name != "NASDAQ100":
        raise UniverseHistoryError(
            f"No point-in-time membership history is configured for "
            f"UNIVERSE={config.UNIVERSE!r}. Historical backtests will not use "
            "today's constituents."
        )

    history = load_point_in_time_universe(config, history_file)
    return _normalize_config_tickers(
        config,
        history.tickers_for_period(start, end_exclusive),
    )


def get_universe_membership_by_date(config, dates, history_file=None):
    """Return normalized date -> immutable eligible-ticker set for a backtest."""
    universe_name = str(config.UNIVERSE).strip().upper()
    if universe_name == "CUSTOM":
        tickers = frozenset(_normalize_config_tickers(config, config.TICKERS))
        return {
            normalize_session_date(value, "date"): tickers
            for value in dates
        }
    if universe_name != "NASDAQ100":
        raise UniverseHistoryError(
            f"No point-in-time membership history is configured for "
            f"UNIVERSE={config.UNIVERSE!r}. Historical backtests will not use "
            "today's constituents."
        )

    history = load_point_in_time_universe(config, history_file)
    membership = history.membership_by_date(dates)
    market_ticker = to_yahoo_symbol(config.MARKET_TICKER)
    return {
        session_date: frozenset(
            to_yahoo_symbol(ticker)
            for ticker in tickers
            if to_yahoo_symbol(ticker) != market_ticker
        )
        for session_date, tickers in membership.items()
    }


def get_backtest_universe(config, start, end_exclusive, history_file=None):
    """Build a historical universe that is iterable and date-aware.

    Iteration yields the union needed for one data download. ``tickers_as_of``
    returns only securities that were eligible on a specific signal date.
    """
    start_date = normalize_session_date(start, "start")
    end_date = normalize_session_date(end_exclusive, "end_exclusive")
    if start_date >= end_date:
        raise UniverseHistoryError(
            "Universe period start must be before its exclusive end."
        )

    universe_name = str(config.UNIVERSE).strip().upper()
    if universe_name == "CUSTOM":
        tickers = tuple(_normalize_config_tickers(config, config.TICKERS))
        return BacktestUniverse(
            name=universe_name,
            all_tickers=tickers,
            start=start_date,
            end_exclusive=end_date,
        )

    if universe_name != "NASDAQ100":
        raise UniverseHistoryError(
            f"No point-in-time membership history is configured for "
            f"UNIVERSE={config.UNIVERSE!r}. Historical backtests will not use "
            "today's constituents."
        )

    history = load_point_in_time_universe(config, history_file)
    tickers = tuple(
        _normalize_config_tickers(
            config,
            history.tickers_for_period(start_date, end_date),
        )
    )
    return BacktestUniverse(
        name=universe_name,
        all_tickers=tickers,
        start=start_date,
        end_exclusive=end_date,
        history=history,
    )


def get_universe_tickers(config, as_of=None, history_file=None):
    """Return current/live members, or local point-in-time members with ``as_of``."""
    if as_of is not None:
        return get_universe_tickers_as_of(config, as_of, history_file)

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

    return _normalize_config_tickers(config, tickers)
