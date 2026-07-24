# Historical price overrides

Place adjusted daily price files for delisted or otherwise unavailable
historical constituents in this directory. Use one file per point-in-time
ticker, for example `ALXN.csv`, with this schema:

```text
Date,Open,High,Low,Close,Volume
2020-01-02,108.10,109.72,107.64,109.43,1032456
```

Requirements:

- `Date` must identify the exchange session.
- OHLC prices must already be split- and dividend-adjusted consistently with
  the other backtest data.
- Values must describe the historical constituent itself. Do not substitute
  an acquiring company's price series.
- Licensed CSV files are ignored by Git; this README remains tracked.

The backtest loads these files before requesting remaining symbols from Yahoo
Finance and validates their coverage against the dated universe membership.
