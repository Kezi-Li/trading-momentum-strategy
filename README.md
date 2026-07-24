# Momentum Trading Backtest

This project is organized around a reusable `momentum_strategy` package and two
small scripts:

- `backtest_momentum_strategy.py`: runs tuning, walk-forward diagnostics, final
  backtest, plots, and CSV exports.
- `live_trading_signals.py`: creates live trading order suggestions from the
  same strategy logic.
- `strategy_settings.py`: edit dates, universe, risk settings, and tuning mode.

## Run

Install packages:

```bash
pip install -r requirements.txt
```

Run the backtest:

```bash
python backtest_momentum_strategy.py
```

Historical Nasdaq-100 runs use the versioned point-in-time membership file in
`momentum_strategy/datasets/`; they never substitute today's constituents.
The bundled reconstruction covers 2015-01-01 through 2026-07-21 and records
its sources and license beside the data. A request outside that coverage fails
until the history is updated. Set `CONFIG.UNIVERSE_HISTORY_FILE` to use an
audited replacement. The downloader also fails if a historical member is
entirely missing instead of silently excluding it.

Yahoo no longer serves several acquired or delisted historical constituents.
Supply adjusted files as `TICKER.csv` under
`CONFIG.HISTORICAL_PRICE_DATA_DIR`, with columns
`Date,Open,High,Low,Close,Volume`. `CONFIG.DATA_TICKER_ALIASES` may be used for
a verified ticker-only rename whose replacement symbol contains the same full
price history; do not map an acquired company to the acquirer's unrelated
price series. Missing or prolonged-gap data causes a hard error by default.

Intraday stops use ATR known through the preceding session. Long trailing
stops are persisted in both simulated positions and
`live_trading/current_holdings.csv`; they can only move upward, even when ATR
rises. `MAX_STOP_LOSS_PCT` and `MAX_TRAILING_STOP_PCT` are enforced only by
`STOP_MODE=ATR_CAPPED`. Under `ATR_ONLY`, summaries label them inactive. A
temporarily missing or partial position quote is marked stale in the equity
curve; the latest valid close is used when available, otherwise the last valid
mark is carried. After `CONFIG.MAX_STALE_PRICE_SESSIONS`, the run stops so a
halt, delisting, symbol change, or vendor gap can be resolved explicitly. A
missing benchmark close fails immediately because that session cannot safely
be erased or interpreted as a weak-market signal.

Backtest tuning saves diagnostics and final-test outputs, but it does not update
`outputs/selected_parameters.csv`.

Tune the parameter file used for actual live trading from the latest live
training window. This also saves a live tuning return plot against the
benchmark and comparison benchmarks such as SPY, plus the selected strategy's
live tuning trades:

```bash
python tune_live_parameters.py
```

Plot walk-forward validation returns by fold:

```bash
python plot_walk_forward_folds.py
```

Run live signal generation:

```bash
python live_trading_signals.py
```

Review `outputs/live_orders.csv` and enter approved orders manually with your
broker. After they fill, record the actual quantities, prices, and fees with
`record_live_trade.py` so the next signal run uses the correct portfolio state.

Record real trades and cash movements:

```bash
python record_live_trade.py deposit 5000
python record_live_trade.py buy AAPL 10 190.50
python record_live_trade.py sell AAPL 5 205.25
python record_live_trade.py summary
```

The summary prints suggested `SELL STP` levels for current holdings. Use
`--download-prices` after the close to refresh last prices and tracked highest
closes before reviewing stop orders:

```bash
python record_live_trade.py summary --download-prices
```

`CONFIG.COOLDOWN_DAYS` controls how many trading sessions a ticker must wait
after a SELL before the strategy can buy it again. Live signals use
`live_trading/trade_ledger.csv` to apply the same cooldown to real orders.
`CONFIG.AUTO_FILL_COOLDOWN_SLOTS` controls whether the strategy may use lower
ranked stocks to fill slots blocked by cooldown.
When `CONFIG.USE_ATR_STOPS` is enabled, stop-loss and trailing-stop prices use
ATR-based stop calculations. New live buys can record the entry ATR with:

```bash
python record_live_trade.py buy AAPL 10 190.50 --entry-atr 4.25
```

Before the first live run, record your actual starting cash once:

```bash
python record_live_trade.py deposit YOUR_CASH_AMOUNT
```

Run tests:

```bash
python -m unittest discover -s tests
```

## Project Layout

- `strategy_settings.py`: user-editable settings shared by backtest and live runs.
- `live_trading/current_holdings.csv`: account holdings input for live trading.
- `record_live_trade.py`: updates live holdings, cash, trade ledger, and P&L.
- `momentum_strategy/config.py`: strategy settings and tunable parameters.
- `momentum_strategy/data.py`: market-data loading and coverage validation.
- `momentum_strategy/universe.py`: current and point-in-time universe selection.
- `momentum_strategy/datasets/`: versioned membership history and provenance.
- `historical_prices/`: optional local adjusted data for unavailable tickers.
- `momentum_strategy/indicators.py`: RSI, ATR, moving averages, returns, volume.
- `momentum_strategy/signals.py`: ranking, exposure, rebalance, stop logic.
- `momentum_strategy/backtest.py`: portfolio simulation engine.
- `momentum_strategy/performance.py`: strategy and benchmark metrics.
- `momentum_strategy/tuning.py`: walk-forward tuning and diagnostics.
- `momentum_strategy/live.py`: live holdings, rankings, and order generation.
- `momentum_strategy/runner.py`: end-to-end backtest workflow.

Generated CSV and PNG files are written to `outputs/`. Live account input/state
is stored in `live_trading/`.

Live trading state files:

- `live_trading/current_holdings.csv`: current positions used by live signals.
- `live_trading/account_state.csv`: tracked cash, deposits, withdrawals, and realized P&L.
- `live_trading/trade_ledger.csv`: every buy, sell, deposit, and withdrawal.
- `live_trading/account_summary.csv`: latest account-level P&L summary.

Manual execution workflow:

1. After the market session is complete, run `python live_trading_signals.py`.
2. Inspect `outputs/live_orders.csv`, including its signal date, action, quantity,
   reason, and intended execution timing.
3. Enter only the approved orders manually with your broker.
4. Record every actual fill with `record_live_trade.py buy ...` or
   `record_live_trade.py sell ...`, using the filled quantity, price, fee, and date.
5. Run `python record_live_trade.py summary --download-prices` after the close to
   refresh account values and suggested stop levels.
