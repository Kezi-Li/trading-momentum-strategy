# Point-in-time universe data

`nasdaq100_membership.json` contains reconstructed Nasdaq-100 security
membership intervals for research backtests. Each interval is encoded as:

```text
[ticker, effective_from_inclusive, effective_to_exclusive]
```

Coverage is deliberately strict. Code must reject a date before `coverage.start`
or after `coverage.end`; it must never substitute today's constituents for an
uncovered historical date.

The history was reconstructed from the MIT-licensed
[`nasdaq-100-ticker-history`](https://github.com/jmccarrell/n100tickers)
dataset at the commit recorded in the JSON, then checked and extended using the
Nasdaq source URLs also recorded there. It is not an official licensed daily
constituent archive. Replace it with an audited vendor dataset when that level
of assurance is required.

When updating the file:

1. Add every addition, removal, ticker change, and temporary constituent event.
2. Extend `coverage.end` only through a date that has actually been checked.
3. Keep the last active intervals' exclusive end at one calendar day after the
   declared coverage end.
4. Record immutable source URLs, versions, or hashes in `sources` and
   `source_version`.
5. Load the file with `PointInTimeUniverse.from_json` to run schema, overlap,
   coverage, and constituent-count checks.

The upstream attribution and license are in
`LICENSE.nasdaq100-history.txt`.
